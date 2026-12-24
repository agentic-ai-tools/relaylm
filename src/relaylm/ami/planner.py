"""Where each part of a model lives (GPU, RAM, NVMe), under named policies.

Pure functions: every input is an argument, nothing is read or started here.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from relaylm.ami.analyzer import ModelArchitecture
from relaylm.ami.estimator import Estimate, History, estimate
from relaylm.ami.profiler import MemoryTopology
from relaylm.models.selector import MIN_CONTEXT_TOKENS, SAFETY_MARGIN

POLICIES = ("all-gpu", "gpu-layers", "ram-resident", "stream-experts")
# Disks too slow, or too far away, to stream experts from.
_NO_STREAM_KINDS = {"hdd", "network", "windows-mount"}


@dataclass(frozen=True)
class Plan:
    policy: str
    context: int
    # (part, tier, GB): part is "resident", "experts" or "kv"; a part split
    # across tiers (gpu-layers) has one entry per tier.
    placements: tuple[tuple[str, str, float], ...]
    # RAM holding recently used experts, for stream-experts.
    cache_gb: float = 0.0
    gpu_layers: int = 0

    def tier_gb(self, tier: str) -> float:
        used = sum(gb for _, t, gb in self.placements if t == tier)
        return used + (self.cache_gb if tier == "ram" else 0.0)

    def tier_of(self, part: str) -> str | None:
        tiers = [(gb, t) for p, t, gb in self.placements if p == part]
        return max(tiers)[1] if tiers else None


@dataclass(frozen=True)
class _Sizes:
    resident: float
    experts: float
    kv: float
    gpu: float
    ram: float

    @property
    def weights(self) -> float:
        return self.resident + self.experts


def _sizes(arch: ModelArchitecture, topo: MemoryTopology, context: int) -> _Sizes:
    share = arch.resident_params_b / arch.total_params_b if arch.total_params_b else 1
    resident = arch.weights_gb * share
    gpu = topo.gpus[0].vram_free_gb if topo.gpus else 0.0  # GPU 0, as pick_backend
    # No disk budget: experts stream from the model's own files, which take no
    # new space; whether they must be downloaded is fit's report (FS-005.3.15).
    return _Sizes(
        resident=resident,
        experts=arch.weights_gb - resident,
        kv=arch.kv_bytes_per_token() * context / 1e9,
        gpu=gpu * SAFETY_MARGIN,
        ram=topo.ram_free_gb * SAFETY_MARGIN,
    )


def _all_gpu(
    arch: ModelArchitecture, s: _Sizes, topo: MemoryTopology, ctx: int
) -> Plan | None:
    if s.weights + s.kv > s.gpu:
        return None
    parts = (("resident", "gpu", s.resident), ("experts", "gpu", s.experts))
    return Plan("all-gpu", ctx, (*parts, ("kv", "gpu", s.kv)))


def _gpu_layers(
    arch: ModelArchitecture, s: _Sizes, topo: MemoryTopology, ctx: int
) -> Plan | None:
    if not arch.num_layers or s.gpu <= s.kv:
        return None
    per_layer = s.weights / arch.num_layers
    n = int((s.gpu - s.kv) / per_layer)
    # 0 layers is ram-resident; all of them is all-gpu.
    if not 0 < n < arch.num_layers:
        return None
    frac = n / arch.num_layers
    if s.weights * (1 - frac) > s.ram:
        return None
    return Plan(
        "gpu-layers",
        ctx,
        (
            ("resident", "gpu", s.resident * frac),
            ("experts", "gpu", s.experts * frac),
            ("resident", "ram", s.resident * (1 - frac)),
            ("experts", "ram", s.experts * (1 - frac)),
            ("kv", "gpu", s.kv),
        ),
        gpu_layers=n,
    )


def _ram_resident(
    arch: ModelArchitecture, s: _Sizes, topo: MemoryTopology, ctx: int
) -> Plan | None:
    if s.weights + s.kv > s.ram:
        return None
    parts = (("resident", "ram", s.resident), ("experts", "ram", s.experts))
    return Plan("ram-resident", ctx, (*parts, ("kv", "ram", s.kv)))


def _stream_experts(
    arch: ModelArchitecture, s: _Sizes, topo: MemoryTopology, ctx: int
) -> Plan | None:
    if not arch.is_moe or topo.storage.kind in _NO_STREAM_KINDS:
        return None
    if s.resident + s.kv <= s.gpu:
        hot = "gpu"
        ram_left = s.ram
    elif s.resident + s.kv <= s.ram:
        hot = "ram"
        ram_left = s.ram - s.resident - s.kv
    else:
        return None
    return Plan(
        "stream-experts",
        ctx,
        (
            ("resident", hot, s.resident),
            ("kv", hot, s.kv),
            ("experts", "nvme", s.experts),
        ),
        cache_gb=min(ram_left, s.experts),
    )


_POLICY_FUNCS: dict[str, Callable[..., Plan | None]] = {
    "all-gpu": _all_gpu,
    "gpu-layers": _gpu_layers,
    "ram-resident": _ram_resident,
    "stream-experts": _stream_experts,
}


def plan_policies(
    arch: ModelArchitecture, topo: MemoryTopology, context: int
) -> dict[str, Plan | None]:
    """Each policy's plan, or None where it does not fit, in POLICIES order."""
    s = _sizes(arch, topo, context)
    return {name: _POLICY_FUNCS[name](arch, s, topo, context) for name in POLICIES}


def rank(plan: Plan, est: Estimate | None) -> tuple[int, float]:
    """Orders plans (FS-005.3.34): by a speed that can be trusted, then by one
    counted from stream events that nothing can check, then, for an unknown
    speed (FS-005.3.27), by the policy order."""
    if est is None:
        return 0, -POLICIES.index(plan.policy)
    if est.trusted_tps is None:
        return 1, est.decode_tps[0]
    return 2, est.trusted_tps


def plan_best(
    arch: ModelArchitecture,
    topo: MemoryTopology,
    context: int,
    history: History | None = None,
) -> tuple[Plan, Estimate | None] | None:
    """The plan with the best low speed; a tie goes to the earlier policy.
    Without an estimate when its speed is unknown; None when no plan fits."""
    best: tuple[Plan, Estimate | None] | None = None
    for plan in plan_policies(arch, topo, context).values():
        if plan is None:
            continue
        est = estimate(plan, arch, topo, history)
        if best is None or rank(plan, est) > rank(*best):
            best = (plan, est)
    return best


Row = tuple[ModelArchitecture, Plan | None, Estimate | None]


def _enough_context(arch: ModelArchitecture, plan: Plan) -> bool:
    # max_context 0 means the card did not say.
    return min(plan.context, arch.max_context or plan.context) >= MIN_CONTEXT_TOKENS


def is_useful(row: Row, min_tps: float) -> bool:
    arch, plan, est = row
    if plan is None or est is None or not _enough_context(arch, plan):
        return False
    return (est.trusted_tps or est.decode_tps[0]) >= min_tps


def largest_useful(rows: Sequence[Row], min_tps: float) -> Row | None:
    """The useful row with the most total parameters; a tie goes to the faster."""
    useful = [r for r in rows if is_useful(r, min_tps)]
    if not useful:
        return None
    return max(useful, key=lambda r: (r[0].total_params_b, rank(r[1], r[2])))  # type: ignore[arg-type]


def largest_speed_unknown(rows: Sequence[Row]) -> Row | None:
    """The largest row that has a plan but no speed (FS-005.3.30)."""
    unknown = [r for r in rows if r[1] and r[2] is None and _enough_context(r[0], r[1])]
    return max(unknown, key=lambda r: r[0].total_params_b, default=None)

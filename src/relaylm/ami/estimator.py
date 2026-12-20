"""Predicted decode speed of a plan, from the bytes each token reads.

Pure functions: every input is an argument, nothing is read or started here.
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

from relaylm.ami.analyzer import ModelArchitecture
from relaylm.ami.profiler import MemoryTopology

if TYPE_CHECKING:
    from relaylm.ami.planner import Plan

# Share of the active experts found in the RAM cache: none for the low bound,
# up to half for the high one.
LOW_HIT_RATE = 0.0
HIGH_HIT_RATE = 0.5


class History(Protocol):
    def lookup(
        self, arch: ModelArchitecture, plan: "Plan", topology: MemoryTopology
    ) -> float | None: ...


@dataclass(frozen=True)
class Estimate:
    decode_tps: tuple[float, float]  # (low, high) tokens per second
    load_s: float | None
    basis: str  # "modeled" or "measured"


def _bandwidth(topo: MemoryTopology, tier: str) -> float | None:
    if tier == "gpu":
        return topo.gpus[0].mem_bandwidth_gbs.value if topo.gpus else None
    if tier == "ram":
        return topo.ram_bandwidth_gbs.value
    return topo.storage.seq_read_gbs.value


def _seconds_per_token(reads: dict[str, float], topo: MemoryTopology) -> float | None:
    total = 0.0
    for tier, gb in reads.items():
        if gb <= 0:
            continue
        bw = _bandwidth(topo, tier)
        if not bw:
            return None
        total += gb / bw
    return total or None


def estimate(
    plan: "Plan",
    arch: ModelArchitecture,
    topology: MemoryTopology,
    history: History | None = None,
) -> Estimate | None:
    """Decode speed range and load time; None when a needed bandwidth is unknown.

    shortcut: decode is modeled as memory-bound, with no compute or overlap
    term, and fixed cache hit rates; measured runs (FS-007) correct it.
    """
    # The KV cache starts empty, so only weights are read from disk at load.
    loaded = sum(
        gb
        for part, tier, gb in plan.placements
        if tier in ("gpu", "ram") and part != "kv"
    )
    seq = topology.storage.seq_read_gbs.value
    load_s = loaded / seq if seq else None
    if history is not None and (measured := history.lookup(arch, plan, topology)):
        return Estimate((measured, measured), load_s, "measured")

    # Each token reads every resident weight, the KV cache, and its experts.
    expert_share = arch.experts_per_token / arch.num_experts if arch.is_moe else 1.0
    reads = {"gpu": 0.0, "ram": 0.0, "nvme": 0.0}
    streamed = 0.0
    for part, tier, gb in plan.placements:
        read = gb * (expert_share if part == "experts" else 1.0)
        if tier == "nvme":
            streamed += read
        else:
            reads[tier] += read
    expert_gb = sum(
        gb for p, t, gb in plan.placements if p == "experts" and t == "nvme"
    )
    # The cache can only hit as often as the share of experts it holds.
    best_hit = min(HIGH_HIT_RATE, plan.cache_gb / expert_gb) if expert_gb else 0.0
    speeds = []
    for hit in (LOW_HIT_RATE, best_hit):
        tier_reads = {**reads}
        tier_reads["ram"] += streamed * hit
        tier_reads["nvme"] += streamed * (1 - hit)
        secs = _seconds_per_token(tier_reads, topology)
        if secs is None:
            return None
        speeds.append(1 / secs)
    return Estimate((speeds[0], speeds[1]), load_s, "modeled")

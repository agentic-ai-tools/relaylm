"""Predicted decode speed of a plan, from the bytes each token reads.

Pure functions: every input is an argument, nothing is read or started here.
"""

import math
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Protocol

from relaylm.ami.analyzer import ModelArchitecture
from relaylm.ami.profiler import Measure, MemoryTopology, StorageInfo

if TYPE_CHECKING:
    from relaylm.ami.planner import Plan

# Bump when the model below changes, so old runs stop calibrating it.
ESTIMATOR_VERSION = 4
# The low bound has a cold cache, as when `fit --start` measures a fresh start.
# Routing is skewed, so a warm cache holding a share s of the experts hits more
# often than s; until a run measures it, the high bound assumes twice as often.
SKEW = 2.0
MAX_HIT_RATE = 0.95
READ_THREADS = 8  # Colibrì reads experts with 8 threads
# shortcut: an expert read as 3 slices (gate, up, down), as Colibrì reads a GGUF
# in link mode; pass the backend's slice count when another layout runs.
READ_SLICES = 3
# With no block figure, random block reads are taken as half the sequential.
UNMEASURED_SHARE = 0.5
# Memory bandwidths, published or probed, are peaks; decode reads at this share
# of them, low and high (FS-005.3.20).
DECODE_EFFICIENCY = (0.6, 0.85)


@dataclass(frozen=True)
class Calibration:
    """Corrections measured on this hardware (FS-007.3.15)."""

    ratio: float | None = None  # measured / modeled decode speed
    io_scale: float | None = None  # measured / modeled disk wait
    compute_s_per_b: float | None = None  # compute seconds per billion params


class History(Protocol):
    def lookup(
        self, arch: ModelArchitecture, plan: "Plan", topology: MemoryTopology
    ) -> float | None: ...

    def counted_events(
        self, arch: ModelArchitecture, plan: "Plan", topology: MemoryTopology
    ) -> bool:
        """Whether `lookup`'s speed counted stream events, not tokens."""
        ...

    def calibration(
        self, plan: "Plan", topology: MemoryTopology
    ) -> Calibration | None: ...


@dataclass(frozen=True)
class Estimate:
    # (low, high) tokens per second with an empty context, as benchmarks measure.
    decode_tps: tuple[float, float]
    load_s: float | None
    basis: str  # "modeled", "calibrated" or "measured"
    assumed: tuple[str, ...] = ()  # what makes the figure less certain
    io_s: float = 0.0  # modeled disk seconds per token of `low`, uncalibrated
    # The range before calibration or measurement: what telemetry compares with.
    modeled_tps: tuple[float, float] | None = None
    # `low` once the context is full; None for a measured speed.
    full_context_tps: float | None = None
    # `low` had this speed not been counted from stream events; None for a
    # reliable speed, or when a bandwidth it needs is unknown.
    unmeasured_tps: float | None = None

    @property
    def low_confidence(self) -> bool:
        """Measured, but counted from stream events, not tokens (FS-007.3.31)."""
        return "stream_events" in self.assumed

    @property
    def trusted_tps(self) -> float | None:
        """The speed to rank and judge by (FS-005.3.34): `low`, which a speed
        counted from events can only bring down; None when nothing checks it."""
        if not self.low_confidence:
            return self.decode_tps[0]
        if self.unmeasured_tps is None:
            return None
        return min(self.decode_tps[0], self.unmeasured_tps)


def _bandwidth(topo: MemoryTopology, tier: str) -> Measure:
    if tier == "gpu":
        return topo.gpus[0].mem_bandwidth_gbs if topo.gpus else Measure(None, "unknown")
    return topo.ram_bandwidth_gbs


def _seconds(
    reads: dict[str, float], topo: MemoryTopology, efficiency: float
) -> float | None:
    total = 0.0
    for tier, gb in reads.items():
        if gb <= 0:
            continue
        bw = _bandwidth(topo, tier)
        if not bw.value:
            return None
        total += gb / (bw.value * efficiency)
    return total


def block_read_gbs(storage: StorageInfo, read_bytes: float) -> float | None:
    """The 8-thread block read at `read_bytes`, interpolated in log size
    between measured sizes and held flat outside them."""
    points = sorted(
        (block, m.value)
        for (block, threads), m in storage.block_read_gbs.items()
        if threads == READ_THREADS and m.value
    )
    if not points:
        return None
    if read_bytes <= points[0][0]:
        return points[0][1]
    for (b0, g0), (b1, g1) in zip(points, points[1:], strict=False):
        if read_bytes <= b1:
            return g0 + (g1 - g0) * math.log(read_bytes / b0) / math.log(b1 / b0)
    return points[-1][1]


def estimate(
    plan: "Plan",
    arch: ModelArchitecture,
    topology: MemoryTopology,
    history: History | None = None,
) -> Estimate | None:
    """Decode speed range and load time; None when a needed bandwidth is unknown.

    Low: uniform routing, no overlap of disk reads with the rest. High: skewed
    routing, full overlap. Measured runs (FS-007) correct both.
    """
    # The KV cache starts empty, so only weights are read from disk at load.
    loaded = sum(
        gb
        for part, tier, gb in plan.placements
        if tier in ("gpu", "ram") and part != "kv"
    )
    seq = topology.storage.seq_read_gbs.value
    load_s = loaded / seq if seq else None
    measured = history.lookup(arch, plan, topology) if history is not None else None
    events = (
        history is not None
        and bool(measured)
        and history.counted_events(arch, plan, topology)
    )
    # A reliable speed needs no calibration; the model is still kept for telemetry.
    reliable = measured and not events
    modeled = _model(plan, arch, topology, None if reliable else history)
    if measured:
        return Estimate(
            (measured, measured),
            load_s,
            "measured",
            (modeled.assumed if modeled else ())
            + (("stream_events",) if events else ()),
            modeled.io_s if modeled else 0.0,
            modeled.modeled_tps if modeled else None,
            unmeasured_tps=modeled.decode_tps[0] if events and modeled else None,
        )
    return replace(modeled, load_s=load_s) if modeled else None


def _model(
    plan: "Plan",
    arch: ModelArchitecture,
    topology: MemoryTopology,
    history: History | None,
) -> Estimate | None:
    seq = topology.storage.seq_read_gbs.value
    # Each token reads every resident weight, its experts, and the KV cache as
    # far as it is filled: not at all in the range, all of it at full context.
    expert_share = arch.experts_per_token / arch.num_experts if arch.is_moe else 1.0
    reads = {"gpu": 0.0, "ram": 0.0}
    kv = {"gpu": 0.0, "ram": 0.0}
    streamed = 0.0
    for part, tier, gb in plan.placements:
        read = gb * (expert_share if part == "experts" else 1.0)
        if part == "kv":
            kv[tier] += read
        elif tier == "nvme":
            streamed += read
        else:
            reads[tier] += read
    low_s, high_s = (_seconds(reads, topology, e) for e in DECODE_EFFICIENCY)
    kv_s = _seconds(kv, topology, DECODE_EFFICIENCY[0])
    if low_s is None or high_s is None or kv_s is None:
        return None
    other = (low_s, high_s)
    assumed: list[str] = []
    gpu_tag = {"nominal": "nominal_gpu_bandwidth", "assumed": "gpu_bandwidth"}
    if reads["gpu"] > 0 and (tag := gpu_tag.get(_bandwidth(topology, "gpu").source)):
        assumed.append(tag)
    if arch.bits_source == "assumed":
        assumed.append("quant_bits")
    hits = (0.0, 0.0)
    disk_gbs = 1.0
    if streamed:
        expert_gb = sum(
            gb for p, t, gb in plan.placements if p == "experts" and t == "nvme"
        )
        share = min(1.0, plan.cache_gb / expert_gb)
        hits = (0.0, max(share, min(MAX_HIT_RATE, SKEW * share)))
        assumed.append("hit_rate_skew")
        found = block_read_gbs(topology.storage, arch.expert_read_bytes(READ_SLICES))
        if found is None:
            if not seq:
                return None
            found = seq * UNMEASURED_SHARE
            assumed.append("block_read")
        disk_gbs = found
    ram_bw = topology.ram_bandwidth_gbs.value
    if streamed and any(hits) and not ram_bw:
        return None

    terms = terms_of(other, streamed, hits, disk_gbs, ram_bw)
    raw = _speeds(terms, 1.0, 0.0)
    if raw is None:
        return None
    io_low = terms[0][1]
    cal = history.calibration(plan, topology) if history is not None else None
    basis, speeds = "modeled", raw
    # 0 is a measurement (no disk wait), not a missing one.
    if cal and (cal.io_scale is not None or cal.compute_s_per_b is not None):
        compute = arch.active_params_b * (cal.compute_s_per_b or 0.0)
        io_scale = 1.0 if cal.io_scale is None else cal.io_scale
        calibrated = _speeds(terms, io_scale, compute)
        if calibrated is None:
            return None
        basis, speeds = "calibrated", calibrated
    elif cal and cal.ratio:
        basis, speeds = "calibrated", (raw[0] * cal.ratio, raw[1] * cal.ratio)
        kv_s /= cal.ratio
    full = 1 / (1 / speeds[0] + kv_s)
    return Estimate(speeds, None, basis, tuple(assumed), io_low, raw, full)


Terms = tuple[tuple[float, float], tuple[float, float]]  # (rest, io) low, high


def terms_of(
    other: tuple[float, float],
    streamed: float,
    hits: tuple[float, float],
    disk_gbs: float,
    ram_bw: float | None,
) -> Terms:
    """Seconds a token reading memory and reading disk, at the low and high
    hit rates; cached experts are read from RAM."""

    def at(rest: float, hit: float, ram_bw: float | None) -> tuple[float, float]:
        cached = streamed * hit / ram_bw if hit and ram_bw else 0.0
        return rest + cached, streamed * (1 - hit) / disk_gbs

    low, high = DECODE_EFFICIENCY  # cached experts are RAM reads too
    if ram_bw:
        return at(other[0], hits[0], ram_bw * low), at(other[1], hits[1], ram_bw * high)
    return at(other[0], hits[0], None), at(other[1], hits[1], None)


def _speeds(
    terms: Terms, io_scale: float, compute: float
) -> tuple[float, float] | None:
    """Low: no overlap of disk reads with the rest. High: full overlap.
    Measured compute already holds the RAM reads, so it replaces, not adds."""
    (rest_low, io_low), (rest_high, io_high) = terms
    low_s = max(rest_low, compute) + io_low * io_scale
    high_s = max(rest_high, compute, io_high * io_scale)
    return (1 / low_s, 1 / high_s) if low_s and high_s else None

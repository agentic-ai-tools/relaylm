import builtins
import math
import random
import socket
import subprocess
from dataclasses import replace

import pytest

from relaylm.ami.analyzer import ModelArchitecture
from relaylm.ami.estimator import Calibration, Estimate, estimate
from relaylm.ami.planner import (
    POLICIES,
    Plan,
    largest_useful,
    plan_best,
    plan_policies,
    rank,
)
from relaylm.ami.profiler import GpuInfo, Measure, MemoryTopology, StorageInfo
from relaylm.models.selector import MIN_CONTEXT_TOKENS, SAFETY_MARGIN

CTX = MIN_CONTEXT_TOKENS


def arch(name="m", total=7.0, resident=None, experts=0, per_token=0, bits=4.0,
         layers=32, kv_heads=8, head_dim=128) -> ModelArchitecture:  # fmt: skip
    resident = total if resident is None else resident
    expert = total - resident
    active = resident + (expert * per_token / experts if experts else 0)
    return ModelArchitecture(
        name=name,
        is_moe=experts > 1,
        total_params_b=total,
        active_params_b=active,
        num_experts=experts,
        experts_per_token=per_token,
        shared_experts=0,
        resident_params_b=resident,
        expert_params_b=expert,
        num_layers=layers,
        hidden_size=4096,
        num_kv_heads=kv_heads,
        head_dim=head_dim,
        max_context=131072,
        quant=("test", bits),
        weights_gb=total * bits / 8,
        approximate=False,
    )


def topo(vram=8.0, ram=32.0, disk=1000.0, kind="nvme", seq=5.0, ram_bw=50.0,
         gpu_bw=448.0, blocks=None, gpu_src="nominal") -> MemoryTopology:  # fmt: skip
    gpus = []
    if vram:
        gpus.append(
            GpuInfo("GPU", vram, vram, 8.6, Measure(gpu_bw, gpu_src), 4, 16,
                    Measure(31.5, "nominal"))
        )  # fmt: skip
    seq_m = Measure(seq, "measured") if seq else Measure(None, "unknown")
    if blocks is None:  # a profiled disk: block reads as fast as sequential
        blocks = {(b, 8): seq_m for b in (256 << 10, 4 << 20, 16 << 20)} if seq else {}
    return MemoryTopology(
        cpu_model="cpu",
        cpu_cores=8,
        ram_total_gb=ram,
        ram_free_gb=ram,
        ram_bandwidth_gbs=Measure(ram_bw, "measured"),
        gpus=gpus,
        storage=StorageInfo(kind, seq_m, Measure(1e5, "measured"), disk, blocks),
    )


DENSE_7B = arch("dense-7b", total=7.0)  # 3.5 GB at 4 bits
MOE_700B = arch("moe-700b", total=700.0, resident=20.0, experts=256, per_token=8)
DENSE_70B_FP16 = arch("dense-70b", total=70.0, bits=16.0)


# FS-005.6.1
def test_dense_model_gets_a_gpu_plan():
    plans = plan_policies(DENSE_7B, topo(), CTX)
    assert plans["all-gpu"] is not None
    big = arch("dense-14b", total=14.0, bits=8.0)  # 14 GB: half fits in VRAM
    plans = plan_policies(big, topo(), CTX)
    assert plans["all-gpu"] is None
    assert plans["gpu-layers"] is not None
    assert 0 < plans["gpu-layers"].gpu_layers < big.num_layers


# FS-005.6.1
def test_huge_moe_only_streams_experts():
    plans = plan_policies(MOE_700B, topo(), CTX)
    assert [p for p, plan in plans.items() if plan] == ["stream-experts"]
    plan = plans["stream-experts"]
    assert plan.tier_of("experts") == "nvme"
    assert plan.tier_of("resident") == "ram"  # 10 GB does not fit an 8 GB card


# FS-005.6.1
def test_dense_bigger_than_memory_has_no_plan():
    assert all(p is None for p in plan_policies(DENSE_70B_FP16, topo(), CTX).values())
    assert plan_best(DENSE_70B_FP16, topo(), CTX) is None


# FS-005.6.1
def test_dense_never_streams():
    assert plan_policies(DENSE_7B, topo(), CTX)["stream-experts"] is None


# FS-005.6.11
@pytest.mark.parametrize("model", [DENSE_7B, MOE_700B, arch(total=14.0, bits=8.0)])
@pytest.mark.parametrize("t", [topo(), topo(vram=0), topo(vram=24, ram=64)])
def test_plans_stay_within_budgets(model, t):
    budgets = {
        "gpu": (t.gpus[0].vram_free_gb if t.gpus else 0) * SAFETY_MARGIN,
        "ram": t.ram_free_gb * SAFETY_MARGIN,
    }
    for plan in plan_policies(model, t, CTX).values():
        if plan is None:
            continue
        for tier, budget in budgets.items():
            assert plan.tier_gb(tier) <= budget + 1e-9, (plan.policy, tier)


# FS-005.6.11
@pytest.mark.parametrize("kind", ["hdd", "network", "windows-mount"])
def test_slow_disks_do_not_stream(kind):
    assert plan_policies(MOE_700B, topo(kind=kind), CTX)["stream-experts"] is None


class Ran:
    """A history that measured every plan at 3 tok/s."""

    def lookup(self, arch, plan, topology):
        return 3.0

    def counted_events(self, arch, plan, topology):
        return False

    def calibration(self, plan, topology):
        return None


# FS-005.6.23
def test_unknown_read_speed_streams_at_an_unknown_speed():
    t = topo(seq=None)
    plan = plan_policies(MOE_700B, t, CTX)["stream-experts"]
    assert plan is not None
    assert estimate(plan, MOE_700B, t) is None
    ran = estimate(plan, MOE_700B, t, Ran())
    assert ran.decode_tps == (3.0, 3.0) and ran.basis == "measured"


# FS-005.6.3
def test_modeled_speed_is_bytes_over_bandwidth():
    # 10 GB of weights in RAM, no KV cache, RAM at 50 GB/s read at 0.6-0.85.
    model = arch(total=10.0, bits=8.0, kv_heads=0)
    plan = plan_policies(model, topo(vram=0, ram=64, ram_bw=50.0), CTX)["ram-resident"]
    est = estimate(plan, model, topo(vram=0, ram=64, ram_bw=50.0))
    assert est.decode_tps == pytest.approx((3.0, 4.25))
    assert est.basis == "modeled"
    assert est.load_s == pytest.approx(10.0 / 5.0)


# FS-005.6.3
def test_load_time_skips_the_kv_cache():
    model = arch(total=10.0, bits=8.0)
    t = topo(vram=0, ram=64, ram_bw=50.0)
    plan = plan_policies(model, t, CTX)["ram-resident"]
    assert plan.tier_gb("ram") > 10.0  # the KV cache is placed in RAM too
    assert estimate(plan, model, t).load_s == pytest.approx(10.0 / 5.0)


def blocks(gbs=2.0, small=None) -> dict:
    """8-thread block reads at `gbs`, the 256 KiB one at `small` if given."""
    sizes = {256 << 10: small or gbs, 4 << 20: gbs, 16 << 20: gbs}
    return {(b, 8): Measure(v, "measured") for b, v in sizes.items()}


STREAM = replace(MOE_700B, num_kv_heads=0)


def streaming(model=STREAM, **kw):
    t = topo(vram=0, **{"ram": 32, "seq": 5.0, "ram_bw": 50.0, **kw})
    return plan_policies(model, t, CTX)["stream-experts"], t


# FS-005.6.14
def test_streaming_matches_a_hand_computation():
    plan, t = streaming(blocks=blocks(2.0))
    low, high = estimate(plan, STREAM, t).decode_tps
    resident = STREAM.weights_gb * 20 / 700
    experts = STREAM.weights_gb - resident
    streamed = experts * 8 / 256
    s = plan.cache_gb / experts
    h = max(s, min(0.95, 2 * s))
    assert 0 < s < 1
    # Low: the cache starts empty, as when `fit --start` measures it.
    lo_bw, hi_bw = 50 * 0.6, 50 * 0.85  # RAM at decode efficiency
    assert low == pytest.approx(1 / (resident / lo_bw + streamed / 2.0))
    assert high == pytest.approx(
        1 / max(resident / hi_bw + streamed * h / hi_bw, streamed * (1 - h) / 2.0)
    )


# FS-005.6.14
def test_faster_block_reads_raise_both_bounds():
    speeds = []
    for gbs in (1.0, 2.0, 4.0):
        plan, t = streaming(blocks=blocks(gbs))
        speeds.append(estimate(plan, STREAM, t).decode_tps)
    assert speeds[0][0] < speeds[1][0] < speeds[2][0]
    assert speeds[0][1] < speeds[1][1] < speeds[2][1]


# FS-005.6.14
def test_small_reads_on_a_latency_bound_disk_are_slower_than_sequential():
    small = arch("small-experts", total=30.0, resident=1.5, experts=512,
                 per_token=8, layers=48, kv_heads=0)  # fmt: skip
    assert small.expert_read_bytes(3) < 1 << 20
    plan, slow = streaming(small, ram=8, blocks=blocks(5.0, small=1.0))
    _, flat = streaming(small, ram=8, blocks=blocks(5.0))
    assert (
        estimate(plan, small, slow).decode_tps[0]
        < estimate(plan, small, flat).decode_tps[0]
    )


# FS-005.6.14
def test_a_bigger_cache_raises_the_high_bound_only():
    plan, t = streaming(blocks=blocks(2.0))
    experts = plan.tier_gb("nvme")
    ests = [
        estimate(replace(plan, cache_gb=experts * f), STREAM, t)
        for f in (0.0, 0.25, 1.0)
    ]
    assert ests[0].decode_tps[0] == ests[1].decode_tps[0] == ests[2].decode_tps[0]
    assert ests[0].decode_tps[1] < ests[1].decode_tps[1] < ests[2].decode_tps[1]
    resident = STREAM.weights_gb * 20 / 700
    streamed = experts * 8 / 256
    # A full cache leaves no disk read in the high bound.
    hi_bw = 50 * 0.85
    assert ests[2].decode_tps[1] == pytest.approx(1 / ((resident + streamed) / hi_bw))


# FS-005.6.14
def test_low_never_exceeds_high():
    rng = random.Random(7)
    for _ in range(200):
        nvme = rng.uniform(0.2, 12)
        t_kw = {
            "seq": nvme,
            "ram_bw": rng.uniform(nvme, 200),
            "ram": rng.uniform(16, 256),
        }
        sizes = {b: rng.uniform(0.1, nvme) for b in (256 << 10, 4 << 20, 16 << 20)}
        t_kw["blocks"] = {(b, 8): Measure(v, "measured") for b, v in sizes.items()}
        plan, t = streaming(**t_kw)
        low, high = estimate(plan, STREAM, t).decode_tps
        assert low <= high * (1 + 1e-9)


# FS-005.6.14
def test_without_block_figures_half_the_sequential_read_is_assumed():
    plan, t = streaming(blocks={})
    _, assumed_t = streaming(blocks=blocks(2.5))
    est = estimate(plan, STREAM, t)
    assert "block_read" in est.assumed and "hit_rate_skew" in est.assumed
    assert est.decode_tps == pytest.approx(estimate(plan, STREAM, assumed_t).decode_tps)


def test_dense_plans_assume_nothing():
    t = topo(gpu_src="measured")
    plan = plan_policies(DENSE_7B, t, CTX)["all-gpu"]
    est = estimate(plan, DENSE_7B, t)
    assert est.assumed == () and est.io_s == 0
    assert est.decode_tps[1] / est.decode_tps[0] == pytest.approx(0.85 / 0.6)


class Calibrated:
    def __init__(self, cal):
        self.cal = cal

    def lookup(self, arch, plan, topology):
        return None

    def calibration(self, plan, topology):
        return self.cal


# FS-005.6.15
def test_a_ratio_scales_both_bounds():
    plan, t = streaming(blocks=blocks(2.0))
    base = estimate(plan, STREAM, t)
    est = estimate(plan, STREAM, t, Calibrated(Calibration(ratio=2.0)))
    assert est.basis == "calibrated"
    assert est.decode_tps == pytest.approx(tuple(2 * v for v in base.decode_tps))
    assert est.io_s == base.io_s
    assert est.modeled_tps == pytest.approx(base.decode_tps)


# FS-005.6.15
def test_measured_disk_and_compute_terms():
    plan, t = streaming(blocks=blocks(2.0))
    base = estimate(plan, STREAM, t)
    cal = Calibration(io_scale=2.0, compute_s_per_b=0.01)
    est = estimate(plan, STREAM, t, Calibrated(cal))
    assert est.basis == "calibrated"
    compute = STREAM.active_params_b * 0.01
    other_low = 1 / base.decode_tps[0] - base.io_s
    assert compute > other_low  # measured compute replaces the modeled reads
    assert 1 / est.decode_tps[0] == pytest.approx(compute + 2 * base.io_s)
    assert est.decode_tps[1] < base.decode_tps[1]


# FS-005.6.15
def test_compute_faster_than_the_memory_reads_changes_nothing_but_disk():
    # On a CPU, matmul time is the RAM read time: it is not added on top.
    plan, t = streaming(blocks=blocks(2.0))
    base = estimate(plan, STREAM, t)
    cal = Calibration(io_scale=1.0, compute_s_per_b=0.0001)
    assert estimate(plan, STREAM, t, Calibrated(cal)).decode_tps == pytest.approx(
        base.decode_tps
    )


# FS-005.6.15
def test_no_calibration_stays_modeled():
    plan, t = streaming(blocks=blocks(2.0))
    est = estimate(plan, STREAM, t, Calibrated(None))
    assert est.basis == "modeled"
    assert math.isclose(est.decode_tps[0], estimate(plan, STREAM, t).decode_tps[0])


# FS-005.6.3
def test_unknown_bandwidth_gives_no_estimate():
    t = replace(topo(), ram_bandwidth_gbs=Measure(None, "unknown"))
    plan = plan_policies(DENSE_7B, topo(), CTX)["ram-resident"]
    assert estimate(plan, DENSE_7B, t) is None


# FS-005.6.4
def test_best_plan_wins_and_ties_go_to_earlier_policy():
    best = plan_best(DENSE_7B, topo(), CTX)
    assert best is not None and best[0].policy == "all-gpu"
    # Same bandwidth everywhere: equal speeds, so the first policy wins.
    t = topo(gpu_bw=50.0, ram_bw=50.0, gpu_src="measured")
    assert plan_best(DENSE_7B, t, CTX)[0].policy == POLICIES[0]


# FS-005.6.5
def test_history_replaces_the_model():
    class History:
        def lookup(self, arch, plan, topology):
            return 3.2

        def counted_events(self, arch, plan, topology):
            return False

        def calibration(self, plan, topology):
            raise AssertionError("a measured speed needs no calibration")

    t = topo()
    plan = plan_policies(DENSE_7B, t, CTX)["all-gpu"]
    measured = estimate(plan, DENSE_7B, t, history=History())
    assert measured.decode_tps == (3.2, 3.2) and measured.basis == "measured"
    assert measured.modeled_tps == estimate(plan, DENSE_7B, t).decode_tps
    assert estimate(plan, DENSE_7B, t).basis == "modeled"


# FS-005.6.6
def test_planner_and_estimator_are_pure(monkeypatch):
    def refuse(*a, **k):
        raise AssertionError("I/O in a pure function")

    monkeypatch.setattr(builtins, "open", refuse)
    monkeypatch.setattr(socket, "socket", refuse)
    monkeypatch.setattr(subprocess, "Popen", refuse)
    for model in (DENSE_7B, MOE_700B):
        best = plan_best(model, topo(), CTX)
        assert best is not None
        assert estimate(best[0], model, topo()) is not None


def est(tps: float) -> Estimate:
    return Estimate((tps, tps * 1.5), 10.0, "modeled")


def plan_for(model: ModelArchitecture, ctx: int = CTX) -> Plan:
    return Plan("ram-resident", ctx, (("resident", "ram", 1.0),), 0.0)


# FS-005.6.7
def test_largest_useful_model():
    big = arch("moe-700b", total=700.0)
    mid = arch("dense-70b", total=70.0)
    rows = [
        (DENSE_7B, plan_for(DENSE_7B), est(40)),
        (mid, plan_for(mid), est(1.5)),
        (big, plan_for(big), est(2.4)),
        (arch("no-plan", total=2000.0), None, None),
    ]
    assert largest_useful(rows, 2.0)[0].name == "moe-700b"
    assert largest_useful(rows, 5.0)[0].name == "dense-7b"
    assert largest_useful(rows, 50.0) is None


# FS-005.6.7
def test_short_context_is_not_useful():
    short = replace(arch("short", total=100.0), max_context=8192)
    rows = [
        (short, plan_for(short), est(40)),
        (DENSE_7B, plan_for(DENSE_7B, ctx=CTX // 2), est(40)),
    ]
    assert largest_useful(rows, 2.0) is None


# FS-005.6.7
def test_tie_on_size_goes_to_faster():
    a, b = arch("a", total=30.0), arch("b", total=30.0)
    rows = [(a, plan_for(a), est(3)), (b, plan_for(b), est(9))]
    assert largest_useful(rows, 2.0)[0].name == "b"


def events(tps: float, unmeasured: float | None) -> Estimate:
    """A speed counted from stream events, beside what it would be without."""
    tags = ("stream_events",)
    return Estimate((tps, tps), 10.0, "measured", tags, unmeasured_tps=unmeasured)


# FS-005.6.32
def test_a_speed_counted_from_events_only_lowers_a_rank():
    p = plan_for(DENSE_7B)
    assert rank(p, events(100.0, 40.0)) == rank(p, est(40))
    assert rank(p, events(20.0, 40.0)) == rank(p, est(20))
    assert rank(p, est(1)) > rank(p, events(100.0, None)) > rank(p, None)
    a, b = arch("a", total=30.0), arch("b", total=30.0)
    rows = [(a, p, events(100.0, 3.0)), (b, p, est(9))]
    assert largest_useful(rows, 2.0)[0].name == "b"


# FS-005.6.32
def test_an_inflated_event_count_does_not_make_a_model_useful():
    p = plan_for(DENSE_7B)
    big, small = arch("big", total=70.0), arch("small", total=7.0)
    rows = [(big, p, events(30.0, 0.5)), (small, p, est(40))]
    assert largest_useful(rows, 2.0)[0].name == "small"
    rows[0] = (big, p, events(30.0, None))  # nothing to check it with
    assert largest_useful(rows, 2.0)[0].name == "big"


# FS-005.6.32
def test_an_event_count_is_checked_against_the_calibrated_model():
    class Events(Ran):
        def counted_events(self, arch, plan, topology):
            return True

        def calibration(self, plan, topology):
            return Calibration(ratio=0.5)

    t = topo()
    plan = plan_policies(DENSE_7B, t, CTX)["all-gpu"]
    raw = estimate(plan, DENSE_7B, t)
    got = estimate(plan, DENSE_7B, t, Events())
    assert got.decode_tps == (3.0, 3.0) and got.low_confidence
    assert got.unmeasured_tps == pytest.approx(raw.decode_tps[0] / 2)
    assert got.modeled_tps == raw.decode_tps and got.full_context_tps is None
    assert estimate(plan, DENSE_7B, t, Ran()).unmeasured_tps is None


# FS-005.6.35
def test_only_the_first_gpu_is_planned():
    one = topo(vram=8.0)
    two = replace(one, gpus=[*one.gpus, *topo(vram=24.0).gpus])
    for model in (DENSE_7B, MOE_700B, arch("dense-30b", total=30.0)):
        assert plan_policies(model, two, CTX) == plan_policies(model, one, CTX)


# FS-005.6.11
def test_a_model_on_disk_streams_with_little_free_space():
    # The experts are read where the files are; they take no new space.
    plan = plan_policies(MOE_700B, topo(disk=10.0), CTX)["stream-experts"]
    assert plan is not None and plan.tier_gb("nvme") > 10.0


# FS-005.6.15
def test_a_measured_zero_disk_wait_removes_the_disk_term():
    plan, t = streaming(blocks=blocks(2.0))
    base = estimate(plan, STREAM, t)
    est = estimate(plan, STREAM, t, Calibrated(Calibration(io_scale=0.0)))
    assert est.basis == "calibrated"
    assert 1 / est.decode_tps[0] == pytest.approx(1 / base.decode_tps[0] - base.io_s)


# FS-005.6.17
def test_a_spec_sheet_gpu_is_read_at_decode_efficiency():
    plan = Plan("all-gpu", CTX, (("resident", "gpu", 10.0),))
    model = arch(total=20.0, bits=4.0)  # 10 GB
    est = estimate(plan, model, topo(gpu_bw=1008.0))
    assert est.decode_tps == pytest.approx((60.48, 85.68))
    assert "nominal_gpu_bandwidth" in est.assumed
    est = estimate(plan, model, topo(gpu_bw=1008.0, gpu_src="measured"))
    assert est.decode_tps == pytest.approx((60.48, 85.68))  # a probe is a peak too
    assert est.assumed == ()
    guessed = topo(gpu_bw=250.0, gpu_src="assumed")
    assert "gpu_bandwidth" in estimate(plan, model, guessed).assumed


# FS-005.6.17
def test_assumed_bits_are_named():
    plan = Plan("ram-resident", CTX, (("resident", "ram", 3.5),))
    model = replace(DENSE_7B, bits_source="assumed")
    assert "quant_bits" in estimate(plan, model, topo()).assumed
    assert "quant_bits" not in estimate(plan, DENSE_7B, topo()).assumed


# FS-005.6.17
def test_a_spec_sheet_gpu_still_beats_slower_measured_ram():
    # Measured RAM is a peak read too: 200 GB/s RAM never outruns a 288 GB/s GPU.
    t = topo(vram=16.0, ram=64.0, gpu_bw=288.0, ram_bw=200.0)
    assert plan_best(DENSE_7B, t, CTX)[0].policy == "all-gpu"


# FS-005.6.21
def test_the_range_is_for_an_empty_context():
    # 0.64 GB of weights beside a 2 GB KV cache, as benchmarked at 46-51 tok/s.
    small = arch("small", total=0.64, bits=8.0)
    t = topo(vram=0, ram_bw=50.0)
    plan = plan_policies(small, t, CTX)["ram-resident"]
    kv = small.kv_bytes_per_token() * CTX / 1e9
    est = estimate(plan, small, t)
    assert est.decode_tps == pytest.approx((30 / 0.64, 42.5 / 0.64))
    assert est.full_context_tps == pytest.approx(30 / (0.64 + kv))
    assert est.modeled_tps == est.decode_tps  # what a benchmark compares with
    row = (small, plan, est)
    assert est.full_context_tps < 20 < est.decode_tps[0]
    assert largest_useful([row], 20.0) == row


# FS-005.6.21
def test_full_context_follows_the_calibration():
    small = arch("small", total=0.64, bits=8.0)
    t = topo(vram=0, ram_bw=50.0)
    plan = plan_policies(small, t, CTX)["ram-resident"]
    base = estimate(plan, small, t)
    scaled = estimate(plan, small, t, Calibrated(Calibration(ratio=2.0)))
    assert scaled.full_context_tps == pytest.approx(2 * base.full_context_tps)
    # Compute measured on short prompts holds no KV read, so that adds on top.
    cal = Calibration(compute_s_per_b=0.1)
    est = estimate(plan, small, t, Calibrated(cal))
    kv_s = 1 / base.full_context_tps - 1 / base.decode_tps[0]
    assert 1 / est.full_context_tps == pytest.approx(0.064 + kv_s)


# FS-005.6.24
def test_plans_without_an_estimate_still_fit():
    unknown = topo(ram_bw=None, gpu_bw=None)
    plan, none = plan_best(DENSE_7B, unknown, CTX)
    assert plan.policy == "all-gpu" and none is None
    plan, known = plan_best(DENSE_7B, topo(gpu_bw=None), CTX)
    assert plan.policy == "ram-resident" and known is not None
    assert plan_best(DENSE_70B_FP16, unknown, CTX) is None

import json
import os
import sys
from dataclasses import replace

import pytest

from relaylm.ami import telemetry
from relaylm.ami.planner import Plan
from relaylm.router.policy import resolve_local_tiers

from .test_ami_planner import arch, topo

CTX = 16384
KEYS = {
    "schema", "timestamp", "hardware", "model", "backend", "policy", "context",
    "decode_tps", "ttft_s", "peak_ram_gb", "peak_vram_gb", "outcome",
    "token_source", "completion_tokens",
}  # fmt: skip


@pytest.fixture
def log_dir(monkeypatch, tmp_path):
    monkeypatch.setattr(telemetry, "CONFIG_DIR", tmp_path)
    return tmp_path


def _event(tps, policy="ram-resident", outcome="ok"):
    return {
        "hardware": "hw", "model": "org/M", "backend": "llamacpp",
        "policy": policy, "context": CTX, "decode_tps": tps, "ttft_s": 0.5,
        "outcome": outcome,
    }  # fmt: skip


# FS-007.6.1
def test_record_writes_one_json_line_and_rotates(log_dir):
    telemetry.record(_event(3.0))
    line = json.loads((log_dir / "telemetry.jsonl").read_text())
    assert set(line) == KEYS
    assert line["peak_ram_gb"] is None and line["outcome"] == "ok"
    assert not any(k in line for k in ("prompt", "reply", "text"))
    if sys.platform != "win32":
        assert (log_dir / "telemetry.jsonl").stat().st_mode & 0o777 == 0o600
    (log_dir / "telemetry.jsonl").write_bytes(b"x" * telemetry.MAX_BYTES)
    telemetry.record(_event(4.0))
    assert (log_dir / "telemetry.jsonl.1").stat().st_size == telemetry.MAX_BYTES
    assert (log_dir / "telemetry.jsonl").stat().st_size < 1000


# FS-007.6.2
def test_lookup_takes_the_median_of_the_last_five(log_dir):
    for tps in (1, 2, 3, 4, 5, 6):
        telemetry.record(_event(float(tps)))
    telemetry.record(_event(100.0, outcome="failed_start"))
    model = arch("org/M")
    machine = replace(topo(), key="hw")
    plan = Plan("ram-resident", CTX, (("resident", "ram", 4.0),))
    assert telemetry.TelemetryHistory("llamacpp").lookup(model, plan, machine) == 4
    assert telemetry.TelemetryHistory("vllm").lookup(model, plan, machine) is None
    other = Plan("all-gpu", CTX, (("resident", "gpu", 4.0),))
    assert telemetry.TelemetryHistory("llamacpp").lookup(model, other, machine) is None


# FS-007.6.10
def test_exact_token_counts_win_over_event_counts(log_dir):
    model = arch("org/M")
    machine = replace(topo(), key="hw")
    plan = Plan("ram-resident", CTX, (("resident", "ram", 4.0),))
    telemetry.record(_event(10.0))  # an old line: no token source
    history = telemetry.TelemetryHistory("llamacpp")
    assert history.lookup(model, plan, machine) == 10
    args = (["org/M"], "hw", "llamacpp", "ram-resident")
    assert telemetry.latest_speed(*args) == 10
    telemetry.record({**_event(30.0), "token_source": "usage"})
    telemetry.record({**_event(12.0), "token_source": "stream_events"})
    history = telemetry.TelemetryHistory("llamacpp")
    assert history.lookup(model, plan, machine) == 30
    assert telemetry.latest_speed(*args) == 30


# FS-007.6.1
def test_local_model_paths_are_not_logged(log_dir, tmp_path):
    folder = tmp_path / "home" / "alice" / "colibri-models" / "qwen36"
    folder.mkdir(parents=True)
    telemetry.record({**_event(7.0), "model": str(folder)})
    line = (log_dir / "telemetry.jsonl").read_text()
    assert "alice" not in line and json.loads(line)["model"] == "qwen36"
    plan = Plan("ram-resident", CTX, (("resident", "ram", 4.0),))
    machine = replace(topo(), key="hw")
    history = telemetry.TelemetryHistory("llamacpp")
    assert history.lookup(arch(str(folder)), plan, machine) == 7


# FS-002.6.3
@pytest.mark.parametrize(
    "tps, local",
    [(6.0, ["SIMPLE", "MEDIUM", "COMPLEX"]), (3.0, ["SIMPLE"]), (1.0, [])],
)
def test_recorded_speed_decides_the_local_tiers(log_dir, tps, local):
    big = arch("org/Big-700B", total=700.0, resident=20.0, experts=256, per_token=8)
    plan = Plan("stream-experts", CTX, (("experts", "nvme", 340.0),), cache_gb=6.0)
    machine = replace(topo(), key="hw")
    telemetry.record(
        {**_event(tps, policy="stream-experts"), "model": big.name, "hardware": "hw"}
    )
    measured = telemetry.TelemetryHistory("llamacpp").lookup(big, plan, machine)
    assert measured == tps
    assert resolve_local_tiers({}, big.total_params_b, False, measured) == local


# FS-007.6.7
def test_write_error_is_one_warning(log_dir, capsys, monkeypatch):
    blocker = log_dir / "file"
    blocker.write_text("")
    # A file as the parent folder: every write fails, on any OS and as root.
    monkeypatch.setattr(telemetry, "CONFIG_DIR", blocker / "sub")
    telemetry.record(_event(1.0))
    assert capsys.readouterr().err.count("Warning") == 1


# FS-007.6.7
def test_clear_removes_both_files(log_dir):
    (log_dir / "telemetry.jsonl").write_text("{}\n")
    (log_dir / "telemetry.jsonl.1").write_text("{}\n")
    telemetry.clear()
    assert not os.listdir(log_dir)


def _run(model="org/A", tps=4.0, predicted=(1.0, 3.0), version=None, **extra):
    from relaylm.ami.estimator import ESTIMATOR_VERSION

    return (
        _event(tps)
        | {
            "model": model,
            "predicted_tps": list(predicted),
            "modeled_io_s": 0.5,
            "active_params_b": 10.0,
            "estimator_version": version or ESTIMATOR_VERSION,
            "token_source": "usage",
        }
        | extra
    )


def _cal(hardware="hw", backend="llamacpp"):
    plan = Plan("ram-resident", CTX, (("resident", "ram", 4.0),))
    machine = replace(topo(), key=hardware)
    return telemetry.TelemetryHistory(backend).calibration(plan, machine)


# FS-007.6.11
def test_record_keeps_the_prediction_and_no_text(log_dir):
    telemetry.record(_run(io_s_per_token=0.2, compute_s_per_token=0.1))
    line = json.loads((log_dir / "telemetry.jsonl").read_text())
    assert line["predicted_tps"] == [1.0, 3.0]
    assert (line["modeled_io_s"], line["active_params_b"]) == (0.5, 10.0)
    assert (line["io_s_per_token"], line["compute_s_per_token"]) == (0.2, 0.1)
    assert set(line) - KEYS == {
        "predicted_tps", "modeled_io_s", "active_params_b", "estimator_version",
        "io_s_per_token", "compute_s_per_token",
    }  # fmt: skip


# FS-007.6.21
def test_a_run_limited_by_overhead_does_not_correct_other_models(log_dir):
    telemetry.record(_run(tps=31.0, predicted=(80.0, 120.0)))
    assert _cal() is None
    telemetry.record(_run(tps=60.0, predicted=(80.0, 120.0)))
    assert _cal().ratio == pytest.approx(0.6)


# FS-007.6.12
def test_calibration_ratio_from_another_model(log_dir):
    telemetry.record(_run(tps=4.0, predicted=(1.0, 3.0)))  # twice the midpoint
    cal = _cal()
    assert cal.ratio == pytest.approx(2.0)
    assert cal.io_scale is None and cal.compute_s_per_b is None


# FS-007.6.12
def test_calibration_from_measured_disk_and_compute(log_dir):
    telemetry.record(_run(io_s_per_token=1.0, compute_s_per_token=0.2))
    cal = _cal()
    assert cal.io_scale == pytest.approx(2.0)  # 1.0 measured / 0.5 modeled
    assert cal.compute_s_per_b == pytest.approx(0.02)
    assert cal.ratio is None


# FS-007.6.12
def test_calibration_ignores_other_hardware_and_estimators(log_dir):
    telemetry.record(_run(version=1))
    telemetry.record(_run() | {"hardware": "other"})
    telemetry.record(_run() | {"outcome": "too_slow"})
    telemetry.record(_event(4.0))  # a line from before predictions were kept
    assert _cal() is None
    assert _cal(backend="colibri") is None


# FS-007.6.12
def test_a_measured_zero_disk_wait_is_kept(log_dir):
    telemetry.record(_run(io_s_per_token=0.0))
    assert _cal().io_scale == 0.0


PLAN = Plan("ram-resident", CTX, (("resident", "ram", 4.0),))
MACHINE = replace(topo(), key="hw")
MODEL = arch("org/M")  # quant "test"


def _history(backend="llamacpp", version=None):
    return telemetry.TelemetryHistory(backend, lambda policy: version)


def _aged(log_dir, days):
    """Backdate every logged line by `days`."""
    from datetime import UTC, datetime, timedelta

    path = log_dir / "telemetry.jsonl"
    when = (datetime.now(UTC) - timedelta(days=days)).isoformat(timespec="seconds")
    lines = [
        json.loads(ln) | {"timestamp": when} for ln in path.read_text().splitlines()
    ]
    path.write_text("".join(json.dumps(ln) + "\n" for ln in lines))


# FS-007.6.14
def test_backends_never_share_history(log_dir):
    telemetry.record(_event(40.0) | {"backend": "vllm"})
    telemetry.record(_event(2.0) | {"backend": "colibri"})
    assert _history("vllm").lookup(MODEL, PLAN, MACHINE) == 40
    assert _history("colibri").lookup(MODEL, PLAN, MACHINE) == 2
    telemetry.record(_run(tps=4.0) | {"backend": "vllm"})
    assert _cal(backend="vllm").ratio == pytest.approx(2.0)
    assert _cal(backend="colibri") is None


# FS-007.6.15
def test_another_engine_version_is_never_used(log_dir):
    telemetry.record(_event(10.0) | {"backend_version": "A"})
    assert _history(version="B").lookup(MODEL, PLAN, MACHINE) is None
    telemetry.record(_event(5.0))  # an old line: no version
    assert _history(version="B").lookup(MODEL, PLAN, MACHINE) == 5
    telemetry.record(_event(7.0) | {"backend_version": "B"})
    assert _history(version="B").lookup(MODEL, PLAN, MACHINE) == 7
    assert _history(version=None).lookup(MODEL, PLAN, MACHINE) == 7  # median 5,7,10


# FS-007.6.15
def test_calibration_keeps_to_the_engine_version(log_dir):
    telemetry.record(_run(backend_version="A"))
    plan, machine = PLAN, MACHINE
    assert _history(version="B").calibration(plan, machine) is None
    assert _history(version="A").calibration(plan, machine).ratio == pytest.approx(2)


# FS-007.6.16
def test_other_hardware_is_never_used(log_dir):
    telemetry.record(_event(10.0) | {"hardware": "other"})
    telemetry.record(_run() | {"hardware": "other"})
    assert _history().lookup(MODEL, PLAN, MACHINE) is None
    assert _history().calibration(PLAN, MACHINE) is None


# FS-007.6.17
@pytest.mark.parametrize(
    ("fields", "matches"),
    [
        ({"quant": "test"}, True),
        ({}, True),  # recorded before quant was
        ({"quant": "Q4_K_M"}, False),
        ({"context": CTX // 2}, False),
    ],
)
def test_quant_and_context_must_match(log_dir, fields, matches):
    telemetry.record(_event(9.0) | fields)
    found = _history().lookup(MODEL, PLAN, MACHINE)
    assert found == (9.0 if matches else None)


# FS-007.6.17
@pytest.mark.parametrize(
    ("recorded", "matches"), [(8.0, True), (12.4, True), (7.0, False), (None, True)]
)
def test_stream_cache_within_a_quarter_matches(log_dir, recorded, matches):
    plan = Plan("stream-experts", CTX, (("experts", "nvme", 100.0),), cache_gb=10.0)
    telemetry.record(_event(1.5, policy="stream-experts") | {"cache_gb": recorded})
    found = _history().lookup(MODEL, plan, MACHINE)
    assert found == (1.5 if matches else None)


# FS-007.6.17
def test_an_incompatible_run_still_calibrates(log_dir):
    from relaylm.ami.estimator import estimate

    telemetry.record(_run(model="org/M") | {"quant": "Q4_K_M"})
    est = estimate(PLAN, MODEL, MACHINE, _history())
    assert est.basis == "calibrated"


# FS-007.6.24
def test_missing_or_unusable_history_is_modeled(log_dir):
    from relaylm.ami.estimator import estimate

    assert estimate(PLAN, MODEL, MACHINE, _history()).basis == "modeled"
    (log_dir / "telemetry.jsonl").write_text("not json\n")
    telemetry.record(_run(outcome="failed_start"))
    telemetry.record({"model": "org/M", "decode_tps": 50.0, "outcome": "ok",
                      "hardware": "hw"})  # a `relaylm bench` line  # fmt: skip
    assert _history().lookup(MODEL, PLAN, MACHINE) is None
    assert estimate(PLAN, MODEL, MACHINE, _history()).basis == "modeled"


# FS-007.6.24
def test_a_too_slow_run_measures_its_own_plan_only(log_dir):
    from relaylm.ami.estimator import estimate

    slow = _run(tps=0.5, model="org/M", io_s_per_token=1.0, compute_s_per_token=0.2)
    telemetry.record(slow | {"outcome": "too_slow"})
    est = estimate(PLAN, MODEL, MACHINE, _history())
    assert est.basis == "measured" and est.decode_tps == (0.5, 0.5)
    assert _history().calibration(PLAN, MACHINE) is None
    assert estimate(PLAN, arch("org/B"), MACHINE, _history()).basis == "modeled"
    args = (["org/M"], "hw", "llamacpp", "ram-resident")
    assert telemetry.latest_speed(*args) is None  # routing keeps to ok runs
    # One slow run, a busy machine say, is outvoted by the others.
    telemetry.record(_event(6.0) | {"token_source": "usage"})
    telemetry.record(_event(6.0) | {"token_source": "usage"})
    assert _history().lookup(MODEL, PLAN, MACHINE) == 6.0


# FS-007.6.24
@pytest.mark.parametrize(("days", "used"), [(30, True), (91, False)])
def test_old_runs_are_skipped(log_dir, days, used):
    telemetry.record(_run(tps=6.0))
    _aged(log_dir, days)
    assert (_history().lookup(arch("org/A"), PLAN, MACHINE) == 6.0) is used
    assert (_history().calibration(PLAN, MACHINE) is not None) is used
    args = (["org/A"], "hw", "llamacpp", "ram-resident")
    assert (telemetry.latest_speed(*args) == 6.0) is used


# FS-007.6.19
def test_latest_speed_keeps_to_the_engine_version(log_dir):
    telemetry.record(_event(6.0) | {"backend_version": "A"})
    args = (["org/M"], "hw", "llamacpp", "ram-resident")
    assert telemetry.latest_speed(*args, version="A") == 6.0
    assert telemetry.latest_speed(*args, version="B") is None
    assert telemetry.latest_speed(*args) == 6.0


# FS-007.6.23
def test_a_new_probe_version_keeps_measured_speeds(log_dir):
    telemetry.record(_run(tps=6.0, model="org/M") | {"hardware": "v1|CPU|GPU|7"})
    now = replace(topo(), key="v2|CPU|GPU|7")
    assert _history().lookup(MODEL, PLAN, now) == 6.0
    args = (["org/M"], now.key, "llamacpp", "ram-resident")
    assert telemetry.latest_speed(*args) == 6.0
    # It was predicted from the old probe's figures: no correction for new ones.
    assert _history().calibration(PLAN, now) is None
    same = replace(now, key="v1|CPU|GPU|7")
    assert _history().calibration(PLAN, same) is not None
    for other in ("v2|CPU|GPU|8", "v2|CPU|7", "v2|v1|CPU|GPU|7"):
        assert _history().lookup(MODEL, PLAN, replace(now, key=other)) is None


# FS-007.6.23
def test_a_line_without_a_readable_key_is_skipped(log_dir):
    telemetry.record(_event(6.0) | {"hardware": None})
    telemetry.record(_event(6.0) | {"hardware": 5})
    assert _history().lookup(MODEL, PLAN, MACHINE) is None


# FS-007.6.25
@pytest.mark.parametrize(
    ("source", "tags"),
    [("usage", ()), ("server_timings", ()), ("stream_events", ("stream_events",)),
     (None, ("stream_events",))],
)  # fmt: skip
def test_a_speed_counted_from_events_says_so(log_dir, source, tags):
    from relaylm.ami.estimator import estimate

    telemetry.record(_event(6.0) | {"token_source": source})
    est = estimate(PLAN, MODEL, MACHINE, _history())
    assert est.basis == "measured" and est.assumed == tags
    telemetry.record(_event(5.0) | {"token_source": "usage"})  # an exact run wins
    est = estimate(PLAN, MODEL, MACHINE, _history())
    assert est.assumed == () and est.decode_tps[0] in (5.0, 5.5)


# FS-007.6.28
@pytest.mark.parametrize("source", ["stream_events", None])
def test_a_speed_counted_from_events_corrects_no_other_model(log_dir, source):
    telemetry.record(_run(token_source=source))
    assert _cal() is None
    # The engine's own per-turn figures do not depend on how tokens were counted.
    telemetry.record(
        _run(token_source=source, io_s_per_token=1.0, compute_s_per_token=0.2)
    )
    cal = _cal()
    assert cal.io_scale == pytest.approx(2.0)
    assert cal.compute_s_per_b == pytest.approx(0.02)


# FS-007.6.28
def test_event_counts_do_not_push_out_a_reliable_ratio(log_dir):
    telemetry.record(_run(tps=4.0, token_source="server_timings"))
    for _ in range(5):
        telemetry.record(_run(tps=1.0, token_source="stream_events"))
    assert _cal().ratio == pytest.approx(2.0)


# FS-013.6.8
def test_a_run_with_other_settings_predicts_nothing_for_setups(log_dir):
    model = arch("org/M")
    machine = replace(topo(), key="hw")
    plan = Plan("ram-resident", CTX, (("resident", "ram", 4.0),))
    telemetry.record(_event(10.0))  # an old line, without settings
    tried = {**_event(30.0), "workload": "coding", "settings": {"kv_cache": "f16"}}
    telemetry.record(tried)
    telemetry.record({**tried, "outcome": "failed_start", "decode_tps": None})
    history = telemetry.TelemetryHistory("llamacpp")
    assert history.lookup(model, plan, machine) == 10
    args = (["org/M"], "hw", "llamacpp", "ram-resident")
    assert telemetry.latest_speed(*args) == 10
    assert telemetry.latest_speed(*args, settings={"kv_cache": "f16"}) == 30
    assert telemetry.latest_speed(*args, settings={"ubatch": 2048}) is None
    assert not telemetry.failed_last("org/M", "hw")

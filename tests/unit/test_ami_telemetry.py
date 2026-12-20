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
    assert telemetry.TelemetryHistory().lookup(model, plan, machine) == 4
    assert telemetry.TelemetryHistory("vllm").lookup(model, plan, machine) is None
    other = Plan("all-gpu", CTX, (("resident", "gpu", 4.0),))
    assert telemetry.TelemetryHistory().lookup(model, other, machine) is None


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
    assert telemetry.TelemetryHistory().lookup(arch(str(folder)), plan, machine) == 7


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

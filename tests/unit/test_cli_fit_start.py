import dataclasses
import json
import subprocess
import time
from unittest.mock import MagicMock, patch

import pytest
from typer.testing import CliRunner

from relaylm.ami import backends, bench, endpoints, estimator, profiler, telemetry
from relaylm.ami.backends import base, colibri
from relaylm.ami.planner import plan_policies
from relaylm.cli import app as cli
from relaylm.cli.app import app
from relaylm.router import litellm

from .test_ami_bench import streaming_server
from .test_ami_planner import arch, topo

runner = CliRunner()
CTX = 16384


class Stub:
    """A backend that runs `policies`; `fail` makes its start raise."""

    def __init__(self, name, policies, url="http://127.0.0.1:1/v1", fail=False):
        self.name, self.policies, self.url, self.fail = name, policies, url, fail
        self.started, self.stopped, self.plan = False, False, None
        self.ep = None  # what served() reports once started

    def capabilities(self):
        return base.Capabilities(tuple(self.policies), True, 0)

    def can_run(self, arch, plan):
        return None if plan.policy in self.policies else "no"

    def configure(self, arch, plan):
        self.plan = plan
        return base.LaunchSpec([self.name], {}, 1)

    def start(self, launch):
        if self.fail or not base.answers(self.url):
            raise RuntimeError(f"{self.name} did not become healthy")
        self.started = True

    def health(self):
        return self.started

    def stop(self):
        self.stopped = True

    def endpoint(self):
        return self.url

    def version(self, policy):
        return None

    def served(self):
        return self.ep if self.started else None


@pytest.fixture
def machine(monkeypatch, tmp_path):
    monkeypatch.setattr(telemetry, "CONFIG_DIR", tmp_path)
    monkeypatch.setattr(
        profiler, "profile_topology", lambda d, refresh=False: topo(vram=24, ram=64)
    )
    monkeypatch.setattr("relaylm.config.loader.load_config", lambda: {})
    small = arch("org/Small-7B", total=7.0)
    monkeypatch.setattr("relaylm.ami.analyzer.analyze", lambda n, **k: small)
    return tmp_path


def _use(monkeypatch, *stubs):
    by_name = {s.name: s for s in stubs}
    for name in ("vllm", "llamacpp", "colibri"):
        by_name.setdefault(name, Stub(name, []))
    monkeypatch.setattr(backends, "get_backend", lambda n, model_dir=None: by_name[n])


def _fit_start(machine):
    return runner.invoke(
        app, ["fit", "org/Small-7B", "--start", "--model-dir", str(machine)]
    )


def _outcomes(machine):
    lines = (machine / "telemetry.jsonl").read_text().splitlines()
    return [json.loads(line)["outcome"] for line in lines]


def _fixed_estimate(monkeypatch, low):
    est = estimator.Estimate((low, low * 1.5), 10.0, "modeled")
    monkeypatch.setattr(estimator, "estimate", lambda *a, **k: est)


# FS-007.6.4
def test_slow_server_is_too_slow(machine, monkeypatch):
    srv = streaming_server(tokens=32, first_s=0.1, decode_s=1.0, usage=32)
    try:
        url = f"http://127.0.0.1:{srv.server_port}/v1"
        _use(monkeypatch, Stub("vllm", ["all-gpu"], url))
        _fixed_estimate(monkeypatch, 80.0)  # 31 is under 40% of 80
        result = _fit_start(machine)
    finally:
        srv.shutdown()
    assert result.exit_code == 1, result.output
    assert _outcomes(machine) == ["too_slow"]


# FS-007.6.31
@pytest.mark.parametrize("unmeasured", [40.0, None])
def test_an_event_count_sets_no_bar_for_a_later_run(machine, monkeypatch, unmeasured):
    _use(monkeypatch, Stub("vllm", ["all-gpu"], "http://a/v1"))
    monkeypatch.setattr(base, "answers", lambda url: True)
    tags = ("stream_events",)
    est = estimator.Estimate(
        (100.0, 100.0), 10.0, "measured", tags, unmeasured_tps=unmeasured
    )
    monkeypatch.setattr(estimator, "estimate", lambda *a, **k: est)
    _speeds(monkeypatch, {"http://a/v1": 31.0})  # under half of 100, not of 40
    result = _fit_start(machine)
    assert result.exit_code == 0, result.output
    assert _outcomes(machine) == ["ok"]


# FS-007.6.31
def test_a_speed_nothing_can_check_leaves_the_minimum_as_the_bar(machine, monkeypatch):
    stub = Stub("vllm", ["all-gpu"], "http://a/v1")
    _use(monkeypatch, stub)
    monkeypatch.setattr(base, "answers", lambda url: True)
    est = estimator.Estimate((100.0, 100.0), 10.0, "measured", ("stream_events",))
    monkeypatch.setattr(estimator, "estimate", lambda *a, **k: est)
    _speeds(monkeypatch, {"http://a/v1": 0.1})
    result = _fit_start(machine)
    assert result.exit_code == 1 and "Under the minimum" in result.output
    assert _outcomes(machine) == ["ok"]  # still a measurement


# FS-007.6.20
def test_a_small_model_under_its_empty_context_range_is_kept(machine, monkeypatch):
    _use(monkeypatch, Stub("vllm", ["all-gpu"], "http://a/v1"))
    monkeypatch.setattr(base, "answers", lambda url: True)
    est = estimator.Estimate((80.0, 120.0), 10.0, "modeled", full_context_tps=40.0)
    monkeypatch.setattr(estimator, "estimate", lambda *a, **k: est)
    _speeds(monkeypatch, {"http://a/v1": 31.0})
    assert _fit_start(machine).exit_code == 0
    assert _outcomes(machine) == ["ok"]


# FS-007.6.4
def test_server_that_never_answers_is_failed_start(machine, monkeypatch):
    srv = streaming_server(models=False)
    try:
        url = f"http://127.0.0.1:{srv.server_port}/v1"
        _use(monkeypatch, Stub("vllm", ["all-gpu"], url))
        result = _fit_start(machine)
    finally:
        srv.shutdown()
    assert result.exit_code == 1
    assert _outcomes(machine) == ["failed_start"]
    assert "Traceback" not in result.output


def _speeds(monkeypatch, by_url, source="usage"):
    def run(url, tokens=128, timeout=600):
        return bench.BenchResult("m", 0.2, by_url[url], source, 128)

    monkeypatch.setattr(bench, "run", run)


# FS-007.6.5
def test_falls_back_to_the_third_plan(machine, monkeypatch):
    slow = Stub("vllm", ["all-gpu"], "http://slow/v1")
    # Equal estimates: the tie order (vllm, llamacpp, colibri) sets the attempts.
    broken = Stub("llamacpp", ["all-gpu"], "http://broken/v1", fail=True)
    good = Stub("colibri", ["ram-resident"], "http://good/v1")
    monkeypatch.setattr(base, "answers", lambda url: True)
    _use(monkeypatch, slow, broken, good)
    _fixed_estimate(monkeypatch, 20.0)
    _speeds(monkeypatch, {"http://slow/v1": 5.0, "http://good/v1": 25.0})
    result = _fit_start(machine)
    assert result.exit_code == 0, result.output
    assert good.started and not good.stopped
    assert slow.stopped and broken.stopped
    assert _outcomes(machine) == ["too_slow", "failed_start", "ok"]
    assert "http://good/v1" in result.output


# FS-007.6.5
def test_all_attempts_fail(machine, monkeypatch):
    stubs = [
        Stub("vllm", ["all-gpu"], "http://a/v1"),
        Stub("llamacpp", ["all-gpu", "ram-resident"], "http://b/v1", fail=True),
    ]
    monkeypatch.setattr(base, "answers", lambda url: True)
    _use(monkeypatch, *stubs)
    _fixed_estimate(monkeypatch, 20.0)
    _speeds(monkeypatch, {"http://a/v1": 1.0})
    result = _fit_start(machine)
    assert result.exit_code == 1
    assert _outcomes(machine) == ["too_slow", "failed_start", "failed_start"]
    assert "vllm (all-gpu): too_slow at 1.0 tok/s" in result.output
    assert "llamacpp (all-gpu): failed_start" in result.output
    assert "llamacpp (ram-resident): failed_start" in result.output


# FS-007.6.6
def test_start_plans_from_a_fresh_read(machine, monkeypatch):
    moe = arch("org/MoE-30B", total=30.0, resident=3.0, experts=128, per_token=8)
    monkeypatch.setattr("relaylm.ami.analyzer.analyze", lambda n, **k: moe)
    reads = iter([topo(vram=0, ram=64), topo(vram=0, ram=12)])
    monkeypatch.setattr(
        profiler, "profile_topology", lambda d, refresh=False: next(reads)
    )
    every = ["all-gpu", "gpu-layers", "ram-resident", "stream-experts"]
    stub = Stub("vllm", every)
    monkeypatch.setattr(base, "answers", lambda url: True)
    _use(monkeypatch, stub)
    _speeds(monkeypatch, {stub.url: 1000.0})
    result = _fit_start(machine)
    assert result.exit_code == 0, result.output
    fresh = plan_policies(moe, topo(vram=0, ram=12), CTX)
    assert stub.plan == fresh[stub.plan.policy]
    assert stub.plan != plan_policies(moe, topo(vram=0, ram=64), CTX)[stub.plan.policy]


# FS-007.6.7
def test_unwritable_log_still_starts(machine, monkeypatch, capsys):
    blocker = machine / "file"
    blocker.write_text("")
    monkeypatch.setattr(telemetry, "CONFIG_DIR", blocker / "sub")
    stub = Stub("vllm", ["all-gpu"])
    monkeypatch.setattr(base, "answers", lambda url: True)
    _use(monkeypatch, stub)
    _speeds(monkeypatch, {stub.url: 1000.0})
    result = _fit_start(machine)
    assert result.exit_code == 0, result.output
    assert stub.started
    assert result.output.count("telemetry not saved") == 1


# FS-007.6.32
@pytest.mark.parametrize("during", ["start", "measuring"])
def test_ctrl_c_stops_the_server_it_started(machine, monkeypatch, during):
    # `stop` finds only registered servers, and this one never gets that far.
    stub = Stub("vllm", ["all-gpu"], "http://a/v1")
    _use(monkeypatch, stub)
    monkeypatch.setattr(base, "answers", lambda url: True)

    def interrupt(*args, **kwargs):
        raise KeyboardInterrupt

    if during == "start":
        stub.start = interrupt
    else:
        monkeypatch.setattr(bench, "run", interrupt)
    result = _fit_start(machine)
    assert result.exit_code != 0
    assert stub.stopped


BIG = "org/Big-700B"


@pytest.fixture
def routed(machine, monkeypatch):
    """A LiteLLM router serving BIG, with an Anthropic key, and a stub router."""
    from relaylm.providers.keychain import store_key

    store_key("relaylm-anthropic", "sk-ant-test")
    config = {
        "container_runtime": "podman",
        "models": [{"name": BIG}],
        "router": {"type": "litellm", "port": 4100, "vllm_port": 8000},
        "providers": {
            "anthropic": {"enabled": True, "keychain_service": "relaylm-anthropic"}
        },
        "fallback": {"order": ["anthropic"]},
    }
    monkeypatch.setattr("relaylm.config.loader.load_config", lambda: config)
    monkeypatch.setattr("relaylm.config.loader.save_config", lambda c: None)
    big = arch(BIG, total=700.0, resident=20.0, experts=256, per_token=8)
    monkeypatch.setattr("relaylm.ami.analyzer.analyze", lambda n, **k: big)
    monkeypatch.setattr(
        "relaylm.ami.planner.largest_useful", lambda rows, min_tps: rows[0]
    )
    router = MagicMock()
    router.reconcile.return_value = ("rid", False)
    router.wait_until_ready.return_value = True
    router.endpoint_url = "http://127.0.0.1:4100/v1"
    monkeypatch.setattr("relaylm.router.litellm.LiteLLMManager", lambda *a, **k: router)
    monkeypatch.setattr("relaylm.container.vllm.running_context", lambda rt: 16384)
    monkeypatch.setattr(
        "relaylm.agents.detector.run_autoconfig", lambda: MagicMock(summary="")
    )
    monkeypatch.setattr(base, "answers", lambda url: True)
    monkeypatch.setattr(endpoints, "CONFIG_DIR", machine)
    # Every registered server answers with its own model id unless a test says not.
    monkeypatch.setattr(endpoints, "served_id", lambda url: UP.get(url))
    UP.clear()
    return config, router


UP: dict[str, str] = {}
GATEWAY_URL = "http://10.89.0.1:8001/v1"


def _ep(backend="colibri", model=BIG, url=GATEWAY_URL, started=None, **kw):
    started = time.time() if started is None else started
    UP[url] = model
    return endpoints.InferenceEndpoint(
        backend, model, model, url, url, 32768, 700.0, started, **kw
    )


def _started(monkeypatch, served, name="llamacpp", fail=False):
    policies = ["all-gpu", "gpu-layers", "ram-resident", "stream-experts"]
    stub = Stub(name, policies, fail=fail)
    stub.ep = served
    _use(monkeypatch, stub)
    _fixed_estimate(monkeypatch, 5.0)
    _speeds(monkeypatch, {stub.url: 6.0})
    return runner.invoke(app, ["fit", BIG, "--start"])


def _local(router):
    litellm_config, _ = router.reconcile.call_args.args
    by_name = {m["model_name"]: m for m in litellm_config["model_list"]}
    return by_name["local"]["litellm_params"], by_name


# FS-008.6.6
# FS-008.6.7
def test_fit_start_refreshes_the_router_from_the_measured_speed(routed, monkeypatch):
    _, router = routed
    result = _started(monkeypatch, served=_ep("llamacpp"))
    assert result.exit_code == 0, result.output
    router.remove.assert_called_once()
    litellm_config, _ = router.reconcile.call_args.args
    tiers = litellm_config["model_list"][-1]["litellm_params"][
        "complexity_router_config"
    ]["tiers"]
    assert tiers["SIMPLE"] == tiers["MEDIUM"] == tiers["COMPLEX"] == "local-auto"
    assert tiers["REASONING"] == "anthropic"
    speed = result.output.index("Local model: 6.0 tok/s (measured)")
    assert speed < result.output.index("Routing:")


# FS-008.6.6
def test_fit_start_bad_override_keeps_the_router(routed, monkeypatch):
    config, router = routed
    config["routing"] = {"local_tiers": "SIMPLE"}
    result = _started(monkeypatch, served=_ep("llamacpp"))
    assert result.exit_code == 1
    assert "routing.local_tiers" in result.output
    router.remove.assert_not_called()


SETUP = "Qwen/Qwen3-14B"


# FS-010.6.1
# FS-010.6.4
def test_colibri_start_becomes_the_routed_model(routed, monkeypatch):
    config, router = routed
    config["models"] = [{"name": SETUP}]
    result = _started(monkeypatch, served=_ep(), name="colibri")
    assert result.exit_code == 0, result.output
    assert [e.backend for e in endpoints.load()] == ["colibri"]
    local, by_name = _local(router)
    assert local == {"model": f"hosted_vllm/{BIG}", "api_base": GATEWAY_URL}
    # Setup's model, from config.yml, stays reachable by its name.
    assert by_name[SETUP]["litellm_params"]["api_base"] == (
        "http://relaylm-vllm:8000/v1"
    )
    assert "Local model: 6.0 tok/s (measured)" in result.output


# FS-010.6.7
def test_unreachable_colibri_runs_but_is_not_routed(routed, monkeypatch):
    _, router = routed
    stub_reason = "no gateway for the relaylm network"
    monkeypatch.setattr(Stub, "unroutable", stub_reason, raising=False)
    served = dataclasses.replace(_ep(), router_url=None)
    result = _started(monkeypatch, served=served, name="colibri")
    assert result.exit_code == 0, result.output
    assert f"The router cannot reach it: {stub_reason}" in result.output
    assert endpoints.load() == [served]
    router.reconcile.assert_not_called()


# FS-010.6.2
def test_failed_colibri_start_registers_nothing(routed, monkeypatch):
    _, router = routed
    result = _started(monkeypatch, served=_ep(), name="colibri", fail=True)
    assert result.exit_code == 1
    assert endpoints.load() == []
    router.remove.assert_not_called()
    router.reconcile.assert_not_called()


# FS-010.6.3
def test_dead_endpoint_is_dropped_at_the_next_build(routed, monkeypatch, capsys):
    config, router = routed
    config["models"] = [{"name": SETUP}]
    endpoints.register(_ep(pid=4242))
    del UP[GATEWAY_URL]  # Colibrì died
    monkeypatch.setattr(colibri, "is_ours", lambda pid: True)
    assert cli._refresh_router(config, None)  # as `providers add` does
    assert endpoints.load() == []
    assert f"Dropped {BIG} on colibri: it no longer answers." in capsys.readouterr().out
    local, _ = _local(router)
    assert local["api_base"] == "http://relaylm-vllm:8000/v1"


# FS-010.6.6
@pytest.mark.parametrize("ours", [True, False])
def test_restart_keeps_a_running_colibri(routed, monkeypatch, ours):
    config, router = routed
    config["models"] = [{"name": SETUP}]
    endpoints.register(_ep(pid=4242))
    monkeypatch.setattr(colibri, "is_ours", lambda pid: ours)
    stub = Stub("colibri", [])
    _use(monkeypatch, stub)
    assert cli._refresh_router(config, None)
    assert not stub.started  # a rebuild never starts a server
    kept = [e.backend for e in endpoints.load()]
    assert kept == (["colibri"] if ours else [])


# FS-010.6.5
def test_stop_removes_colibri_and_keeps_setup(routed, monkeypatch):
    config, router = routed
    config["models"] = [{"name": SETUP}]
    url = "http://127.0.0.1:8000/v1"
    endpoints.register(_ep("vllm", SETUP, url, started=1.0))
    endpoints.register(_ep(pid=4242))
    monkeypatch.setattr(colibri, "is_ours", lambda pid: True)
    stub = Stub("colibri", [])
    _use(monkeypatch, stub)
    result = runner.invoke(app, ["stop"])
    assert result.exit_code == 0, result.output
    assert stub.stopped
    assert [e.backend for e in endpoints.load()] == ["vllm"]
    assert f"{SETUP} was started by `relaylm setup`; it keeps running." in (
        result.output
    )
    local, by_name = _local(router)
    assert local["api_base"] == url
    assert BIG not in by_name


# FS-010.6.10
def test_fit_start_saves_which_server_its_speed_is_for(routed, monkeypatch):
    config, _ = routed
    result = _started(monkeypatch, served=_ep(), name="colibri")
    assert result.exit_code == 0, result.output
    assert config["router"]["local_tok_s"] == 6.0
    assert config["router"]["local_tok_s_for"] == GATEWAY_URL


# FS-010.6.10
@pytest.mark.parametrize("how", ["stop", "died"])
def test_a_gone_servers_speed_never_routes_setups_model(routed, monkeypatch, how):
    # Colibrì's measured speed must not pick the tiers for setup's model.
    config, _ = routed
    config["models"] = [{"name": SETUP}]
    config["router"].update(local_tok_s=0.5, local_tok_s_for=GATEWAY_URL)
    endpoints.register(_ep(pid=4242))
    monkeypatch.setattr(colibri, "is_ours", lambda pid: how == "stop")
    _use(monkeypatch, Stub("colibri", []))
    with patch(
        "relaylm.router.litellm.router_inputs", wraps=litellm.router_inputs
    ) as spy:
        if how == "stop":
            assert runner.invoke(app, ["stop"]).exit_code == 0
        else:
            del UP[GATEWAY_URL]
            assert cli._refresh_router(config, config["router"]["local_tok_s"])
    assert spy.call_args.kwargs["predicted_tok_s"] is None
    assert spy.call_args.kwargs["api_base"] == "http://relaylm-vllm:8000/v1"


# FS-010.6.10
@pytest.mark.parametrize("saved_for", [None, "http://127.0.0.1:8000/v1"])
def test_setups_own_speed_is_still_reused(routed, saved_for):
    # None: a config from before FS-010, when the speed was always setup's.
    config, _ = routed
    config["models"] = [{"name": SETUP}]
    config["router"].update(local_tok_s=6.0, local_tok_s_for=saved_for)
    with patch(
        "relaylm.router.litellm.router_inputs", wraps=litellm.router_inputs
    ) as spy:
        assert cli._refresh_router(config, 6.0)
    assert spy.call_args.kwargs["predicted_tok_s"] == 6.0


def test_stop_with_nothing_registered(routed):
    _, router = routed
    result = runner.invoke(app, ["stop"])
    assert result.exit_code == 0
    assert "Nothing that relaylm fit --start started is running." in result.output
    router.reconcile.assert_not_called()


# FS-006.6.20
def test_fit_and_start_agree(machine, monkeypatch):
    stubs = [Stub("vllm", ["ram-resident"]), Stub("llamacpp", ["all-gpu"])]
    monkeypatch.setattr(base, "answers", lambda url: True)
    _use(monkeypatch, *stubs)
    _speeds(monkeypatch, {stubs[0].url: 1000.0})
    fit = runner.invoke(app, ["fit", "org/Small-7B", "--model-dir", str(machine)])
    result = _fit_start(machine)
    assert result.exit_code == 0, result.output
    line = next(ln for ln in fit.output.splitlines() if ln.startswith("Largest"))
    assert line.startswith("Largest useful model: org/Small-7B on llamacpp, all-gpu")
    assert "Starting org/Small-7B on llamacpp (all-gpu)..." in result.output


# FS-006.6.21
def test_no_backend_for_anything(machine, monkeypatch):
    _use(monkeypatch)  # every backend refuses every plan
    fit = runner.invoke(app, ["fit", "org/Small-7B", "--model-dir", str(machine)])
    assert fit.exit_code == 0
    assert "No model is useful on this machine" in fit.output
    result = _fit_start(machine)
    assert result.exit_code == 1
    assert "No backend can run org/Small-7B:" in result.output
    assert "  vllm: no" in result.output and "  colibri: no" in result.output
    assert "Traceback" not in result.output


# FS-006.6.21
def test_runnable_only_below_the_minimum(machine, monkeypatch):
    # all-gpu would be fast, but the only backend runs ram-resident, too slowly.
    slow = {"ami": {"min_tokens_per_s": 20}}
    monkeypatch.setattr("relaylm.config.loader.load_config", lambda: slow)
    _use(monkeypatch, Stub("vllm", ["ram-resident"]))
    fit = runner.invoke(app, ["fit", "org/Small-7B", "--model-dir", str(machine)])
    assert fit.exit_code == 0, fit.output
    assert "Largest model this hardware fits: org/Small-7B, all-gpu" in fit.output
    assert "runs it only as ram-resident" in fit.output
    assert "see its row" not in fit.output
    result = _fit_start(machine)
    assert result.exit_code == 1
    assert "No backend can run" not in result.output


# FS-007.6.7
def test_telemetry_clear_command(machine):
    (machine / "telemetry.jsonl").write_text("{}\n")
    (machine / "telemetry.jsonl.1").write_text("{}\n")
    result = runner.invoke(app, ["telemetry", "clear"])
    assert result.exit_code == 0, result.output
    assert not (machine / "telemetry.jsonl").exists()
    assert not (machine / "telemetry.jsonl.1").exists()


# FS-005.6.12: setup finds the speed fit --start logged on the model's disk
def test_logged_speed_uses_the_disk_the_model_is_on(monkeypatch, tmp_path):
    from relaylm.ami import artifacts
    from relaylm.cli import app as cli

    monkeypatch.setattr(telemetry, "CONFIG_DIR", tmp_path)
    config = {"ami": {"model_dir": str(tmp_path)}}
    monkeypatch.setattr("relaylm.config.loader.load_config", lambda: config)
    files = tmp_path / "other" / "snapshot"
    files.mkdir(parents=True)
    monkeypatch.setattr(
        artifacts, "local_artifact", lambda n, roots: files if "AWQ" in n else None
    )
    monkeypatch.setattr(profiler, "device", lambda p: 2 if "other" in str(p) else 1)
    monkeypatch.setattr(profiler, "_names", lambda: [])
    telemetry.record(
        {
            "hardware": profiler.hardware_key(files),
            "model": "Qwen/Qwen3-8B-AWQ",
            "backend": "vllm",
            "policy": "all-gpu",
            "decode_tps": 40.0,
            "outcome": "ok",
        }
    )
    assert cli._logged_speed("Qwen/Qwen3-8B-AWQ", "vllm", gpu=True) == 40.0


# FS-006.6.42
def test_folder_without_weights_is_never_started(machine, monkeypatch):
    log = machine / "coli.log"
    coli = machine / "coli"
    coli.write_text(
        "#!/usr/bin/env python3\nimport sys\n"
        f"print(*sys.argv[1:], file=open({str(log)!r}, 'a'))\n"
        "print('colibri 2.4.0')\n"
    )
    coli.chmod(0o755)
    folder = machine / "glm-weightless"
    folder.mkdir()
    (folder / "config.json").write_text(json.dumps({"model_type": "glm"}))
    model = arch(str(folder), total=7.0)
    monkeypatch.setattr("relaylm.ami.analyzer.analyze", lambda n, **k: model)
    monkeypatch.setattr(colibri, "find_coli", lambda config: coli)
    backend = colibri.ColibriBackend(config={})
    _use(monkeypatch, backend)
    args = ["fit", str(folder), "--model-dir", str(machine)]
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.output
    assert "no model weights" in result.output
    row = json.loads(runner.invoke(app, [*args, "--json"]).output)["models"][0]
    assert row["on_disk"] is False and row["backend"] is None
    result = runner.invoke(app, [*args, "--start"])
    assert result.exit_code == 1 and "Traceback" not in result.output
    assert set(log.read_text().splitlines()) == {"--version"}


class Profiled(Stub):
    """A Colibrì-like stub whose `/profile` gains `turns` during the benchmark."""

    def __init__(self, *a, before=None, after=None, **k):
        super().__init__(*a, **k)
        self.profiles = iter([before, after])

    def turn_profile(self):
        return next(self.profiles)


def _turn(tokens, wait, matmul):
    return {
        "completion_tokens": tokens,
        "expert_wait_s": wait,
        "expert_matmul_s": matmul,
        "attention_s": 0.5,
        "lm_head_s": 0.5,
    }


def _last_line(machine):
    return json.loads((machine / "telemetry.jsonl").read_text().splitlines()[-1])


# FS-007.6.11, FS-007.6.13
def test_start_records_the_prediction_and_disk_and_compute_time(machine, monkeypatch):
    old = _turn(100, 99.0, 99.0)
    new = [_turn(10, 1.0, 2.0), _turn(10, 2.0, 2.0), _turn(20, 3.0, 4.0)]
    stub = Profiled(
        "colibri", ["all-gpu"],
        before={"seq": 1, "turns": [old]},
        after={"seq": 4, "turns": [old, *new]},
    )  # fmt: skip
    monkeypatch.setattr(base, "answers", lambda url: True)
    _use(monkeypatch, stub)
    _speeds(monkeypatch, {stub.url: 1000.0})
    result = _fit_start(machine)
    assert result.exit_code == 0, result.output
    line = _last_line(machine)
    assert len(line["predicted_tps"]) == 2
    assert line["estimator_version"] == estimator.ESTIMATOR_VERSION
    assert line["active_params_b"] == 7.0 and "modeled_io_s" in line
    assert line["io_s_per_token"] == pytest.approx(6.0 / 40)
    assert line["compute_s_per_token"] == pytest.approx((8.0 + 3.0) / 40)


# FS-007.6.13
@pytest.mark.parametrize(
    ("before", "after"),
    [
        (None, None),  # /profile failed
        ({"seq": 2, "turns": [_turn(1, 1, 1)]}, {"seq": 2, "turns": [_turn(1, 1, 1)]}),
        ({"seq": 0, "turns": []}, {"seq": 1, "turns": [{"completion_tokens": 3}]}),
    ],
)
def test_no_profile_figures_still_starts(machine, monkeypatch, before, after):
    stub = Profiled("colibri", ["all-gpu"], before=before, after=after)
    monkeypatch.setattr(base, "answers", lambda url: True)
    _use(monkeypatch, stub)
    _speeds(monkeypatch, {stub.url: 1000.0})
    assert _fit_start(machine).exit_code == 0
    line = _last_line(machine)
    assert line["outcome"] == "ok"
    assert "io_s_per_token" not in line and "compute_s_per_token" not in line


# FS-006.6.28: an untested Colibrì release is started, with a warning
def test_untested_colibri_version_warns(machine, monkeypatch):
    good = Stub("colibri", ["ram-resident"], "http://good/v1")
    good.version_warning = lambda: "Colibrì 3.0.0 is newer than 2.4.0"
    good.chosen = lambda: "Using Colibrì at /opt/coli: it is on PATH."
    monkeypatch.setattr(base, "answers", lambda url: True)
    _use(monkeypatch, good)
    _fixed_estimate(monkeypatch, 20.0)
    _speeds(monkeypatch, {"http://good/v1": 25.0})
    result = _fit_start(machine)
    assert result.exit_code == 0, result.output
    assert "Warning: Colibrì 3.0.0 is newer than 2.4.0" in result.output
    assert "Using Colibrì at /opt/coli: it is on PATH." in result.output


NO_RAM_SPEED = topo(vram=0, ram=64, ram_bw=None)


def _topology(monkeypatch, t):
    monkeypatch.setattr(profiler, "profile_topology", lambda d, refresh=False: t)


def _ran(backend, policy, tps):
    telemetry.record({"hardware": "", "model": "org/Small-7B", "backend": backend,
                      "policy": policy, "context": CTX, "decode_tps": tps,
                      "outcome": "ok", "token_source": "usage"})  # fmt: skip


def _row(machine):
    args = ["fit", "org/Small-7B", "--json", "--model-dir", str(machine)]
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.output
    return json.loads(result.output)["models"][0]


# FS-006.6.56
@pytest.mark.parametrize(
    "t, policies, run, want",
    [
        (NO_RAM_SPEED, {"colibri": "ram-resident"}, 7.5, "colibri"),
        (NO_RAM_SPEED, {"vllm": "ram-resident", "colibri": "ram-resident"}, None,
         "vllm"),
        (topo(), {"vllm": "all-gpu", "colibri": "ram-resident"}, 500.0, "colibri"),
        (topo(), {"vllm": "gpu-layers"}, None, None),
        (topo(), {}, None, None),
    ],
)  # fmt: skip
def test_fit_and_start_decide_alike(machine, monkeypatch, t, policies, run, want):
    _topology(monkeypatch, t)
    monkeypatch.setattr(base, "answers", lambda url: True)
    stubs = [Stub(n, [p]) for n, p in policies.items()]
    _use(monkeypatch, *stubs)
    _speeds(monkeypatch, {"http://127.0.0.1:1/v1": 1000.0})
    if run:
        _ran("colibri", "ram-resident", run)
    row = _row(machine)
    result = _fit_start(machine)
    assert row["backend"] == want
    if want:
        assert result.exit_code == 0, result.output
        starts = [ln for ln in result.output.splitlines() if ln.startswith("Starting")]
        assert starts == [f"Starting org/Small-7B on {want} ({row['policy']})..."]
    else:
        assert result.exit_code == 1 and "Starting" not in result.output
        assert "No backend can run org/Small-7B:" in result.output
        assert "  colibri: no" in result.output


# FS-006.3.34
def test_no_backend_is_explained_without_a_speed(machine, monkeypatch):
    _topology(monkeypatch, NO_RAM_SPEED)
    _use(monkeypatch)
    result = _fit_start(machine)
    assert result.exit_code == 1
    assert "No backend can run org/Small-7B:" in result.output


# FS-006.6.57
def test_a_known_useful_model_starts_before_an_unknown_one(machine, monkeypatch):
    models = {m.name: m for m in (arch("small", total=7.0), arch("mid", total=30.0))}
    monkeypatch.setattr("relaylm.ami.analyzer.analyze", lambda n, **k: models[n])
    _topology(monkeypatch, topo(vram=8, ram=64, ram_bw=None))
    monkeypatch.setattr(base, "answers", lambda url: True)
    _use(monkeypatch, Stub("vllm", ["all-gpu"]), Stub("colibri", ["ram-resident"]))
    _speeds(monkeypatch, {"http://127.0.0.1:1/v1": 1000.0})

    def start(*names):
        args = ["fit", *names, "--start", "--model-dir", str(machine)]
        return runner.invoke(app, args).output

    both = start("small", "mid")
    assert "Starting small on vllm (all-gpu)..." in both and "Starting mid" not in both
    alone = start("mid")
    assert "The speed of mid is unknown; starting it to measure it." in alone
    assert "Starting mid on colibri (ram-resident)..." in alone


# FS-007.6.22
def test_a_start_of_unknown_speed_is_a_measurement(machine, monkeypatch):
    _topology(monkeypatch, NO_RAM_SPEED)
    monkeypatch.setattr(base, "answers", lambda url: True)
    routed = []
    monkeypatch.setattr(cli, "_route_started", lambda b, tps, **k: routed.append(tps))
    stub = Stub("vllm", ["ram-resident"])
    _use(monkeypatch, stub)
    _speeds(monkeypatch, {stub.url: 5.0})
    result = _fit_start(machine)
    assert result.exit_code == 0, result.output
    assert stub.started and not stub.stopped and routed == [5.0]
    assert _outcomes(machine) == ["ok"]
    assert "predicted_tps" not in _last_line(machine)
    assert "modeled_io_s" not in _last_line(machine)


# FS-007.6.22
def test_an_unknown_speed_under_the_minimum_is_stopped_and_kept(machine, monkeypatch):
    _topology(monkeypatch, NO_RAM_SPEED)
    monkeypatch.setattr(base, "answers", lambda url: True)
    routed = []
    monkeypatch.setattr(cli, "_route_started", lambda b, tps, **k: routed.append(tps))
    slow = Stub("vllm", ["ram-resident"], "http://slow/v1")
    good = Stub("colibri", ["ram-resident"], "http://good/v1")
    _use(monkeypatch, slow, good)
    _speeds(monkeypatch, {"http://slow/v1": 1.5, "http://good/v1": 5.0})
    result = _fit_start(machine)
    assert result.exit_code == 0, result.output
    assert "Under the minimum at 1.5 tok/s (minimum 2); stopping it." in result.output
    assert slow.stopped and good.started and routed == [5.0]
    assert _outcomes(machine) == ["ok", "ok"]
    only = Stub("vllm", ["ram-resident"], "http://slow/v1")
    _use(monkeypatch, only)
    row = _row(machine)
    assert row["decode_tps"] == [1.5, 1.5] and row["basis"] == "measured"
    assert row["useful"] is False
    assert _fit_start(machine).exit_code == 1 and not only.started


# FS-007.6.24
def test_a_plan_that_ran_too_slow_is_ranked_by_that_speed(machine, monkeypatch):
    monkeypatch.setattr(base, "answers", lambda url: True)
    policies = ["all-gpu"]
    slow = Stub("vllm", policies, "http://slow/v1")
    good = Stub("llamacpp", policies, "http://good/v1")
    _use(monkeypatch, slow, good)
    _speeds(monkeypatch, {"http://slow/v1": 3.0, "http://good/v1": 1000.0})
    assert _row(machine)["backend"] == "vllm"  # modeled alike: vLLM comes first
    assert _fit_start(machine).exit_code == 0
    assert _outcomes(machine) == ["too_slow", "ok"]
    assert _row(machine)["backend"] == "llamacpp"
    _use(monkeypatch, slow)
    row = _row(machine)
    assert (row["decode_tps"], row["basis"]) == ([3.0, 3.0], "measured")


# FS-006.6.58
def test_a_model_that_failed_to_start_gives_way_to_the_next(machine, monkeypatch):
    models = {m.name: m for m in (arch("small", total=7.0), arch("mid", total=30.0))}
    monkeypatch.setattr("relaylm.ami.analyzer.analyze", lambda n, **k: models[n])
    _topology(monkeypatch, topo(vram=0, ram=64, ram_bw=None))
    monkeypatch.setattr(base, "answers", lambda url: True)
    _speeds(monkeypatch, {"http://127.0.0.1:1/v1": 1000.0})

    def start(*names, fail=False):
        _use(monkeypatch, Stub("vllm", ["ram-resident"], fail=fail))
        args = ["fit", *names, "--start", "--model-dir", str(machine)]
        return runner.invoke(app, args).output

    assert "Starting mid" in start("small", "mid", fail=True)
    again = start("small", "mid")
    assert "mid did not start last time" in again
    assert "Starting small" in again and "Starting mid" not in again
    assert "Starting mid" in start("mid")  # named alone, it is tried again


# FS-007.6.29
def test_a_server_that_cannot_be_timed_keeps_running(routed, monkeypatch):
    config, _ = routed
    # The last model on this URL left its speed behind.
    config["router"].update(local_tok_s=0.5, local_tok_s_for=GATEWAY_URL)
    srv = streaming_server(tokens=1, first_s=0, usage=100)
    stub = Stub("colibri", ["stream-experts"], f"http://127.0.0.1:{srv.server_port}/v1")
    stub.ep = _ep()
    _use(monkeypatch, stub)
    _fixed_estimate(monkeypatch, 5.0)
    try:
        with patch(
            "relaylm.router.litellm.router_inputs", wraps=litellm.router_inputs
        ) as spy:
            result = runner.invoke(app, ["fit", BIG, "--start"])
    finally:
        srv.shutdown()
    assert result.exit_code == 0, result.output
    assert stub.started and not stub.stopped
    assert "speed could not be measured" in result.output
    line = _last_line(telemetry.CONFIG_DIR)
    assert line["outcome"] == "unmeasured" and line["decode_tps"] is None
    # FS-008.6.10
    assert spy.call_args.kwargs["predicted_tok_s"] is None
    assert not {"local_tok_s", "local_tok_s_for"} & set(config["router"])


# FS-007.6.29
def test_a_server_that_answers_with_an_error_is_a_failed_start(machine, monkeypatch):
    error = {"error": {"message": "engine died"}}
    srv = streaming_server(script=[(0, error), (0, "[DONE]")])
    stub = Stub("vllm", ["all-gpu"], f"http://127.0.0.1:{srv.server_port}/v1")
    _use(monkeypatch, stub)
    try:
        result = _fit_start(machine)
    finally:
        srv.shutdown()
    assert result.exit_code == 1 and stub.stopped
    assert _outcomes(machine) == ["failed_start"]
    assert "engine died" in result.output


# FS-007.6.30
@pytest.mark.parametrize("known", [True, False], ids=["too-slow", "under-minimum"])
def test_a_speed_counted_from_events_never_stops_a_start(machine, monkeypatch, known):
    monkeypatch.setattr(base, "answers", lambda url: True)
    if known:
        _fixed_estimate(monkeypatch, 20.0)
    else:
        _topology(monkeypatch, NO_RAM_SPEED)
    stub = Stub("vllm", ["ram-resident"])
    _use(monkeypatch, stub)
    _speeds(monkeypatch, {stub.url: 1.5}, source="stream_events")
    result = _fit_start(machine)
    assert result.exit_code == 0, result.output
    assert stub.started and not stub.stopped and _outcomes(machine) == ["ok"]
    assert "the speed is only estimated, so it keeps running" in result.output


# FS-008.6.10
@pytest.mark.parametrize("logged", [True, False])
def test_an_event_count_does_not_replace_a_reliable_speed(routed, monkeypatch, logged):
    config, _ = routed
    stub = Stub("colibri", ["stream-experts"])
    stub.ep = _ep()
    _use(monkeypatch, stub)
    if logged:
        _speeds(monkeypatch, {stub.url: 30.0})
        assert runner.invoke(app, ["fit", BIG, "--start"]).exit_code == 0
    _speeds(monkeypatch, {stub.url: 4.0}, source="stream_events")
    result = runner.invoke(app, ["fit", BIG, "--start"])
    assert result.exit_code == 0, result.output
    said = "30.0 tok/s (measured)" if logged else "4.0 tok/s (estimated)"
    assert f"Local model: {said}" in result.output
    assert config["router"]["local_tok_s"] == (30.0 if logged else 4.0)
    args = ([BIG], topo().key, "colibri", "stream-experts")
    assert telemetry.latest_speed(*args) == (30.0 if logged else 4.0)


# FS-010.6.2
def test_every_kept_server_is_registered(routed, monkeypatch):
    config, router = routed
    config["router"] = {"type": "none"}
    assert _started(monkeypatch, served=_ep()).exit_code == 0
    assert [e.host_url for e in endpoints.load()] == [GATEWAY_URL]
    router.reconcile.assert_not_called()

    # Unreachable for the router: kept for `stop`, never routed.
    config["router"] = {"type": "litellm", "port": 4100, "vllm_port": 8000}
    config["models"] = [{"name": SETUP}]
    lost = dataclasses.replace(_ep(url="http://127.0.0.1:8001/v1"), router_url=None)
    endpoints.unregister(endpoints.load())
    result = _started(monkeypatch, served=lost, name="colibri")
    assert "The router cannot reach it" in result.output
    router.reconcile.assert_not_called()
    assert cli._refresh_router(config, None)
    assert endpoints.load() == [lost]
    assert BIG not in _local(router)[1]

    # A bad setting stops the router update, not the record.
    endpoints.unregister([lost])
    config["routing"] = {"local_tiers": "SIMPLE"}
    assert _started(monkeypatch, served=_ep()).exit_code == 1
    assert [e.host_url for e in endpoints.load()] == [GATEWAY_URL]


# FS-010.6.5
def test_a_failed_stop_is_reported_and_kept(routed, monkeypatch):
    config, router = routed
    config["container_runtime"] = None  # as a native install saves it
    ep = _ep("vllm", container_id="c1", runtime="podman")
    endpoints.register(ep)
    calls = []

    def docker(cmd, code, err):
        calls.append(cmd[:2])
        return subprocess.CompletedProcess(cmd, code, "", err)

    monkeypatch.setattr(subprocess, "run", lambda c, **k: docker(c, 1, "daemon down"))
    result = runner.invoke(app, ["stop"])
    assert result.exit_code == 1
    assert "daemon down" in result.output and "Stopped" not in result.output
    assert endpoints.load() == [ep]
    router.reconcile.assert_not_called()
    assert calls == [["podman", "stop"], ["podman", "rm"]]

    monkeypatch.setattr(subprocess, "run", lambda c, **k: docker(c, 0, ""))
    monkeypatch.setattr(cli, "_refresh_router", lambda *a: True)
    assert runner.invoke(app, ["stop"]).exit_code == 0
    assert endpoints.load() == []


def test_a_failed_router_download_keeps_the_running_router(routed):
    config, router = routed
    router.ensure_image.side_effect = RuntimeError("offline")
    assert not cli._refresh_router(config, None)
    router.remove.assert_not_called()


# FS-010.6.5
def test_stop_refuses_a_backend_it_does_not_know():
    result = runner.invoke(app, ["stop", "vlm"])
    assert result.exit_code == 2
    assert "Unknown backend 'vlm'; known: vllm, llamacpp, colibri" in result.output

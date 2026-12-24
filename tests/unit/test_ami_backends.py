import ast
import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from relaylm.ami import backends, bench, profiler, telemetry
from relaylm.ami.backends import base, colibri
from relaylm.ami.backends import vllm as vllm_backend
from relaylm.ami.planner import Plan
from relaylm.cli.app import app
from relaylm.container.vllm import (
    ManagedContainer,
    VLLMManager,
    VLLMOverrides,
    _tool_args,
    build_llamacpp_args,
)
from relaylm.hardware.detector import HardwareProfile
from relaylm.models.registry import find

from .test_ami_artifacts import safetensors
from .test_ami_planner import arch, topo

runner = CliRunner()
CTX = 16384


# FS-006.6.1
def test_registry_has_three_backends_with_full_interface():
    members = ["capabilities", "can_run", "configure", "start", "health", "stop"]
    for name in ("vllm", "llamacpp", "colibri"):
        b = backends.get_backend(name)
        assert b.name == name
        for member in [*members, "endpoint"]:
            assert callable(getattr(b, member))
        assert isinstance(b.capabilities(), base.Capabilities)


# FS-006.6.1
@pytest.mark.parametrize("unknown", ["nope", "cloud"])
def test_unknown_backend_names_the_known_ones(unknown):
    with pytest.raises(ValueError) as err:
        backends.get_backend(unknown)
    assert "known: vllm, llamacpp, colibri" in str(err.value)


@pytest.fixture
def podman(monkeypatch):
    monkeypatch.setattr(vllm_backend, "detect_runtime", lambda prefer=None: "podman")


# FS-006.6.2
def test_vllm_adapter_matches_setup(podman):
    spec = find("Qwen/Qwen3-8B-AWQ")
    model = arch(spec.name, total=spec.params_b)
    plan = Plan("all-gpu", CTX, (("resident", "gpu", spec.weights_gb),))
    b = backends.get_backend("vllm")
    assert b.can_run(model, plan) is None
    launch = b.configure(model, plan)
    assert launch.args == _tool_args(spec.name)
    manager = VLLMManager(runtime="podman", backend="vllm", gpu=True)
    assert launch.signature == manager._signature([spec], True, VLLMOverrides())


# FS-006.6.2
@pytest.mark.parametrize("policy,gpu", [("all-gpu", True), ("ram-resident", False)])
def test_llamacpp_adapter_matches_setup(podman, policy, gpu):
    spec = find("Qwen/Qwen3-8B")
    model = arch(f"{spec.name} {spec.gguf_quant}", total=spec.params_b)
    plan = Plan(policy, CTX, (("resident", "gpu" if gpu else "ram", 4.7),))
    b = backends.get_backend("llamacpp")
    assert b.can_run(model, plan) is None
    launch = b.configure(model, plan)
    overrides = VLLMOverrides(max_model_len=CTX)
    assert launch.args == build_llamacpp_args([spec], gpu=gpu, overrides=overrides).args
    manager = VLLMManager(runtime="podman", backend="llamacpp", gpu=gpu)
    assert launch.signature == manager._signature([spec], gpu, overrides)


# FS-006.6.2
def test_llamacpp_adapter_matches_setup_with_a_cloud_provider(podman):
    # Setup then names no context and llama.cpp gets 16k: the same server.
    spec = find("Qwen/Qwen3-8B")
    plan = Plan("all-gpu", CTX, (("resident", "gpu", 4.7),))
    launch = backends.get_backend("llamacpp").configure(
        arch(f"{spec.name} {spec.gguf_quant}", total=spec.params_b), plan
    )
    manager = VLLMManager(runtime="podman", backend="llamacpp", gpu=True)
    assert launch.signature == manager._signature([spec], True, VLLMOverrides())
    longer = VLLMOverrides(max_model_len=2 * CTX)
    assert launch.signature != manager._signature([spec], True, longer)
    # vLLM without a context sizes it from free VRAM: never the same server.
    vllm = VLLMManager(runtime="podman", backend="vllm", gpu=True)
    fixed = VLLMOverrides(max_model_len=CTX)
    assert vllm._signature([spec], True, fixed) != vllm._signature(
        [spec], True, VLLMOverrides()
    )


# FS-006.6.60
def test_backends_use_the_runtime_setup_saved(monkeypatch):
    monkeypatch.setattr(
        "relaylm.config.loader.load_config", lambda: {"container_runtime": "docker"}
    )
    monkeypatch.setattr(vllm_backend, "detect_runtime", lambda prefer=None: prefer)
    vllm_backend._runtime.cache_clear()
    try:
        assert backends.get_backend("vllm").runtime == "docker"
    finally:
        vllm_backend._runtime.cache_clear()


# FS-006.6.61
def test_fit_and_bench_use_the_port_setup_saved(podman, monkeypatch):
    monkeypatch.setattr(
        "relaylm.config.loader.load_config",
        lambda: {"container_runtime": "podman", "router": {"vllm_port": 9000}},
    )
    spec = find("Qwen/Qwen3-8B-AWQ")
    b = backends.get_backend("vllm")
    assert b.endpoint() == "http://127.0.0.1:9000/v1"
    plan = Plan("all-gpu", CTX, (("resident", "gpu", spec.weights_gb),))
    launch = b.configure(arch(spec.name, total=spec.params_b), plan)
    setups = VLLMManager(runtime="podman", port=9000, backend="vllm", gpu=True)
    assert launch.port == 9000
    assert launch.signature == setups._signature([spec], True, VLLMOverrides())

    seen = []

    def run(url, tokens):
        seen.append(url)
        raise RuntimeError("stop here")

    monkeypatch.setattr(bench, "run", run)
    runner.invoke(app, ["bench"])
    assert seen == ["http://127.0.0.1:9000/v1"]


# FS-006.6.2
def test_start_never_replaces_setups_server(podman, monkeypatch):
    spec = find("Qwen/Qwen3-8B-AWQ")
    plan = Plan("all-gpu", CTX, (("resident", "gpu", spec.weights_gb),))
    b = backends.get_backend("vllm")
    launch = b.configure(arch(spec.name, total=spec.params_b), plan)
    setups = ManagedContainer(id="c1", status="running", signature="other")
    monkeypatch.setattr(VLLMManager, "find_existing", lambda self: [setups])
    calls = []
    monkeypatch.setattr(VLLMManager, "reconcile", lambda *a, **k: calls.append(a))
    with pytest.raises(RuntimeError, match="stop it first"):
        b.start(launch)
    assert calls == []


# FS-007.6.5
@pytest.mark.parametrize("reused", [True, False])
def test_stop_removes_only_a_container_it_created(podman, monkeypatch, reused):
    spec = find("Qwen/Qwen3-8B-AWQ")
    plan = Plan("all-gpu", CTX, (("resident", "gpu", spec.weights_gb),))
    b = backends.get_backend("vllm")
    launch = b.configure(arch(spec.name, total=spec.params_b), plan)
    monkeypatch.setattr(vllm_backend, "detect", lambda: HardwareProfile(32.0, 8))
    monkeypatch.setattr(VLLMManager, "find_existing", lambda self: [])
    monkeypatch.setattr(
        VLLMManager, "reconcile", lambda self, *a, **k: ("c1", reused, None)
    )
    monkeypatch.setattr(VLLMManager, "wait_until_ready", lambda self, **k: True)
    removed = []
    monkeypatch.setattr(VLLMManager, "shutdown", lambda self, cid: removed.append(cid))
    b.start(launch)
    b.stop()
    assert removed == ([] if reused else ["c1"])


# FS-006.6.2
def test_container_adapters_refuse_what_setup_cannot_run(podman, monkeypatch):
    plan = Plan("gpu-layers", CTX, (("resident", "gpu", 2.0),), gpu_layers=10)
    llama = backends.get_backend("llamacpp")
    assert "gpu-layers" in llama.can_run(arch("Qwen/Qwen3-8B Q4_K_M"), plan)
    ok = Plan("all-gpu", CTX, (("resident", "gpu", 6.1),))
    assert "registry" in llama.can_run(arch("org/Unknown"), ok)
    monkeypatch.setattr(vllm_backend, "detect_runtime", lambda prefer=None: None)
    monkeypatch.setattr(vllm_backend.shutil, "which", lambda n: None)
    vllm = backends.get_backend("vllm")
    assert "Podman or Docker" in vllm.can_run(arch("Qwen/Qwen3-8B-AWQ"), ok)


# FS-006.6.8
def test_only_backends_control_engines():
    src = Path(backends.__file__).parents[1]
    for name in ("planner.py", "estimator.py", "analyzer.py"):
        tree = ast.parse((src / name).read_text(encoding="utf-8"))
        imported = {
            alias.name
            for node in ast.walk(tree)
            if isinstance(node, ast.Import | ast.ImportFrom)
            for alias in node.names
        } | {
            node.module
            for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom) and node.module
        }
        assert "subprocess" not in imported, name
    # The profiler runs nvidia-smi and waits for it; it never starts an engine.
    tree = ast.parse((src / "profiler.py").read_text(encoding="utf-8"))
    calls = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert "Popen" not in calls


class StubBackend:
    def __init__(self, name, policies):
        self.name, self.policies, self.started = name, policies, False

    def capabilities(self):
        return base.Capabilities(tuple(self.policies), False, True, 0)

    def can_run(self, arch, plan):
        return None if plan.policy in self.policies else "no"

    def configure(self, arch, plan):
        return base.LaunchSpec([self.name], {}, 1)

    def start(self, launch):
        self.started = True

    def health(self):
        return True

    def served(self):
        return None

    def stop(self):
        pass

    def endpoint(self):
        return f"http://127.0.0.1:1/{self.name}/v1"

    def version(self, policy):
        return None


@pytest.fixture
def machine(monkeypatch, tmp_path):
    monkeypatch.setattr(
        profiler, "profile_topology", lambda d, refresh=False: topo(vram=24, ram=64)
    )
    monkeypatch.setattr("relaylm.config.loader.load_config", lambda: {})
    small = arch("org/Small-7B", total=7.0)
    monkeypatch.setattr("relaylm.ami.analyzer.analyze", lambda n, **k: small)
    # FS-007 benchmarks every start: fast enough here, logged to tmp.
    monkeypatch.setattr(telemetry, "CONFIG_DIR", tmp_path)
    monkeypatch.setattr(
        bench, "run", lambda url, tokens=128: bench.BenchResult("m", 0.1, 1e6)
    )
    return tmp_path


def _stubs(monkeypatch, **policies):
    stubs = {n: StubBackend(n, p) for n, p in policies.items()}
    monkeypatch.setattr(backends, "get_backend", lambda n, model_dir=None: stubs[n])
    return stubs


# FS-006.6.9
def test_fit_start_picks_the_fastest_backend(machine, monkeypatch):
    stubs = _stubs(
        monkeypatch,
        vllm=["ram-resident"],
        llamacpp=["all-gpu"],
        colibri=["ram-resident"],
    )
    result = runner.invoke(
        app, ["fit", "org/Small-7B", "--start", "--model-dir", str(machine)]
    )
    assert result.exit_code == 0, result.output
    assert stubs["llamacpp"].started and not stubs["vllm"].started
    assert "http://127.0.0.1:1/llamacpp/v1" in result.output


# FS-006.6.9
def test_fit_start_tie_goes_to_vllm(machine, monkeypatch):
    every = ["all-gpu", "gpu-layers", "ram-resident", "stream-experts"]
    stubs = _stubs(monkeypatch, vllm=every, llamacpp=every, colibri=every)
    result = runner.invoke(
        app, ["fit", "org/Small-7B", "--start", "--model-dir", str(machine)]
    )
    assert result.exit_code == 0, result.output
    assert stubs["vllm"].started
    assert not stubs["llamacpp"].started and not stubs["colibri"].started


# FS-006.6.7
def test_fit_start_without_coli(machine, monkeypatch, tmp_path):
    model_dir = tmp_path / "qwen3 moe"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(json.dumps({"model_type": "qwen3_moe"}))
    big = arch(str(model_dir), total=700.0, resident=20.0, experts=256, per_token=8)
    monkeypatch.setattr("relaylm.ami.analyzer.analyze", lambda n, **k: big)
    monkeypatch.setattr(
        profiler, "profile_topology", lambda d, refresh=False: topo(vram=0, ram=32)
    )
    slow_ok = {"ami": {"min_tokens_per_s": 0.01}}
    monkeypatch.setattr("relaylm.config.loader.load_config", lambda: slow_ok)
    monkeypatch.setattr(colibri, "find_coli", lambda config: None)
    monkeypatch.setattr(colibri.sys, "platform", "linux")
    monkeypatch.setattr(vllm_backend, "detect_runtime", lambda prefer=None: "podman")
    touched = []
    for fn in ("run_container", "remove_container"):
        monkeypatch.setattr(
            f"relaylm.container.vllm.{fn}", lambda *a, **k: touched.append(fn)
        )
    result = runner.invoke(
        app,
        ["fit", str(model_dir), "--start", "--model-dir", str(machine)],
        catch_exceptions=False,
    )
    assert result.exit_code == 1
    assert "coli was not found" in result.output
    assert colibri.INSTALL_COMMAND in result.output
    assert "Traceback" not in result.output
    assert touched == []


# FS-006.6.18
def test_installed_but_unavailable(monkeypatch):
    monkeypatch.setattr(vllm_backend, "detect_runtime", lambda prefer=None: None)
    monkeypatch.setattr(vllm_backend.shutil, "which", lambda n: f"/usr/bin/{n}")
    small = arch("Qwen/Qwen3-8B-AWQ", total=8.0)
    plan = Plan("all-gpu", CTX, (("resident", "gpu", 5.0),))
    why = backends.get_backend("vllm").can_run(small, plan)
    assert "podman is installed but not running" in why
    monkeypatch.setattr(vllm_backend.shutil, "which", lambda n: None)
    assert "no container runtime" in backends.get_backend("vllm").can_run(small, plan)
    monkeypatch.setattr(colibri, "find_coli", lambda config: Path("/usr/bin/coli"))
    monkeypatch.setattr(colibri.sys, "platform", "win32")
    stream = Plan("stream-experts", CTX, (("experts", "nvme", 9.0),))
    why = colibri.ColibriBackend(config={}).can_run(small, stream)
    assert "Linux and WSL2" in why


class _ShortContext(StubBackend):
    def capabilities(self):
        return base.Capabilities(tuple(self.policies), False, True, 4096)


# FS-006.6.21
def test_pick_refuses_a_context_over_the_backend_limit():
    every = ["all-gpu", "gpu-layers", "ram-resident", "stream-experts"]
    engines = [(_ShortContext("vllm", every), None)]
    choice, reasons = backends.pick(arch("m", total=7.0), topo(vram=24), CTX, engines)
    assert choice is None
    assert reasons == {"vllm": "at most 4096 tokens of context"}
    engines.append((StubBackend("llamacpp", ["all-gpu"]), None))
    choice, reasons = backends.pick(arch("m", total=7.0), topo(vram=24), CTX, engines)
    assert choice is not None and choice[0].name == "llamacpp"
    assert choice[1].policy == "all-gpu" and set(reasons) == {"vllm"}


def test_container_runtime_is_probed_once(monkeypatch):
    calls = []
    monkeypatch.setattr(
        vllm_backend, "detect_runtime", lambda prefer=None: calls.append(1) or "podman"
    )
    assert [backends.get_backend(n).runtime for n in ("vllm", "llamacpp")] == [
        "podman",
        "podman",
    ]
    assert calls == [1]  # `podman info` once for both container backends


# FS-006.6.22
def test_storage_needs_differ_by_backend(podman, monkeypatch, tmp_path):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.delenv("HF_HUB_CACHE", raising=False)
    monkeypatch.delenv("HF_HOME", raising=False)

    class Usage:
        free = 2e9

    monkeypatch.setattr(vllm_backend.shutil, "disk_usage", lambda p: Usage)
    monkeypatch.setattr(colibri, "find_coli", lambda config: Path("/usr/bin/coli"))
    monkeypatch.setattr(
        colibri.ColibriBackend, "_version_line", lambda self: "colibri 2.4.0"
    )
    monkeypatch.setattr(colibri.sys, "platform", "linux")
    spec = find("Qwen/Qwen3-8B-AWQ")
    model = arch(spec.name, total=spec.params_b)
    plan = Plan("ram-resident", CTX, (("resident", "ram", spec.weights_gb),))
    gpu_plan = Plan("all-gpu", CTX, (("resident", "gpu", spec.weights_gb),))
    vllm, coli = backends.get_backend("vllm"), colibri.ColibriBackend(config={})
    why = vllm.can_run(model, gpu_plan)
    assert f"vllm must download {spec.weights_gb:.0f} GB" in why
    assert "2 GB is free" in why
    assert "no copy of" in coli.can_run(model, plan)
    hub = tmp_path / ".cache" / "huggingface" / "hub"
    snap = hub / "models--Qwen--Qwen3-8B-AWQ" / "snapshots" / "abc"
    snap.mkdir(parents=True)
    (snap / "config.json").write_text(json.dumps({"model_type": "qwen3"}))
    (snap / "qwen36_meta.json").write_text("{}")  # as Colibrì's converter writes
    # FS-006.6.41: a config alone is not a download
    assert f"vllm must download {spec.weights_gb:.0f} GB" in vllm.can_run(
        model, gpu_plan
    )
    safetensors(snap / "model.safetensors")
    assert vllm.can_run(model, gpu_plan) is None  # cached: nothing to download
    assert coli.can_run(model, plan) is None


# FS-006.6.22
def test_llamacpp_finds_its_cached_gguf(podman, monkeypatch, tmp_path):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)

    class Usage:
        free = 1e9

    monkeypatch.setattr(vllm_backend.shutil, "disk_usage", lambda p: Usage)
    spec = find("Qwen/Qwen3-8B")
    model = arch(f"{spec.name} {spec.gguf_quant}", total=spec.params_b)
    plan = Plan("all-gpu", CTX, (("resident", "gpu", spec.gguf_gb),))
    llama = backends.get_backend("llamacpp")
    assert f"llamacpp must download {spec.gguf_gb:.0f} GB" in llama.can_run(model, plan)
    cache = tmp_path / ".cache" / "huggingface" / "llama.cpp"
    cache.mkdir(parents=True)
    (cache / "Qwen_Qwen3-8B-GGUF_Qwen3-8B-Q4_K_M.gguf").write_text("GGUF")
    assert llama.can_run(model, plan) is None


# FS-007.6.13
def test_turn_profile_reads_colibri_profile(monkeypatch, tmp_path):
    seen = []

    def fake_json(url, body=None, timeout=30):
        seen.append((url, timeout))
        return {"seq": 2, "turns": [{"completion_tokens": 4}]}

    monkeypatch.setattr(colibri, "_json", fake_json)
    b = colibri.ColibriBackend(config={}, port=8123)
    assert b.turn_profile() == {"seq": 2, "turns": [{"completion_tokens": 4}]}
    assert seen == [("http://127.0.0.1:8123/profile", 5)]

    def down(url, body=None, timeout=30):
        raise OSError("refused")

    monkeypatch.setattr(colibri, "_json", down)
    assert b.turn_profile() is None
    monkeypatch.setattr(colibri, "_json", lambda *a, **k: ["not", "a", "dict"])
    assert b.turn_profile() is None


# FS-007.6.19
def test_container_version_is_the_image_of_the_policy(monkeypatch):
    from relaylm.container import vllm as images

    calls = []

    def image_id(runtime, image):
        calls.append(image)
        return {images.LLAMACPP_CUDA_IMAGE: "sha256:cuda"}.get(image)

    monkeypatch.setattr(vllm_backend, "_runtime", lambda: "podman")
    monkeypatch.setattr(vllm_backend, "image_id", image_id)
    llama = vllm_backend.ContainerBackend("llamacpp")
    assert llama.version("all-gpu") == "sha256:cuda"
    assert llama.version("all-gpu") == "sha256:cuda"
    assert llama.version("ram-resident") is None  # CPU image not pulled
    assert calls == [images.LLAMACPP_CUDA_IMAGE, images.LLAMACPP_IMAGE]
    monkeypatch.setattr(vllm_backend, "_runtime", lambda: None)
    assert vllm_backend.ContainerBackend("vllm").version("all-gpu") is None


# FS-007.6.19
@pytest.mark.parametrize(
    ("out", "version"),
    [("colibri 1.4.2\n", "1.4.2"), ("colibri unknown\n", None), ("", None)],
)
def test_colibri_version(monkeypatch, tmp_path, out, version):
    import subprocess

    seen = []

    def run(args, **kw):
        seen.append((args, kw.get("timeout")))
        return subprocess.CompletedProcess(args, 0, out, "")

    monkeypatch.setattr(colibri, "find_coli", lambda config: tmp_path / "coli")
    monkeypatch.setattr(colibri.subprocess, "run", run)
    b = colibri.ColibriBackend(config={})
    assert b.version("stream-experts") == version
    b.version("ram-resident")
    assert seen == [([str(tmp_path / "coli"), "--version"], 5)]


def test_colibri_version_when_coli_fails(monkeypatch, tmp_path):
    def boom(*a, **k):
        raise OSError("no such file")

    monkeypatch.setattr(colibri, "find_coli", lambda config: tmp_path / "coli")
    monkeypatch.setattr(colibri.subprocess, "run", boom)
    assert colibri.ColibriBackend(config={}).version("stream-experts") is None
    monkeypatch.setattr(colibri, "find_coli", lambda config: None)
    assert colibri.ColibriBackend(config={}).version("stream-experts") is None


UNKNOWN = {"ram_bw": None, "gpu_bw": None}  # no bandwidth, so no estimate


def _ran(backend, policy, tps, model="m", source="usage"):
    telemetry.record({"hardware": "", "model": model, "backend": backend,
                      "policy": policy, "context": CTX, "decode_tps": tps,
                      "outcome": "ok", "token_source": source})  # fmt: skip


def _pick(t, *engines):
    pairs = [(StubBackend(n, p), telemetry.TelemetryHistory(n)) for n, p in engines]
    return backends.pick(arch("m", total=7.0), t, CTX, pairs)


@pytest.fixture
def log(monkeypatch, tmp_path):
    monkeypatch.setattr(telemetry, "CONFIG_DIR", tmp_path)


# FS-006.6.53
def test_an_unknown_speed_is_no_refusal(log):
    t = topo(**UNKNOWN)
    ram, every = ["ram-resident"], ["all-gpu", "ram-resident"]
    (b, plan, est), why = _pick(t, ("vllm", ram), ("colibri", ram), ("llamacpp", []))
    assert (b.name, plan.policy, est) == ("vllm", "ram-resident", None)
    assert why == {"llamacpp": "no"}
    (b, plan, _), _ = _pick(t, ("vllm", ram), ("llamacpp", every))
    assert (b.name, plan.policy) == ("llamacpp", "all-gpu")
    _ran("colibri", "ram-resident", 1.0)
    (b, _, est), _ = _pick(t, ("vllm", every), ("colibri", ram))
    assert b.name == "colibri" and est.basis == "measured"


# FS-006.6.54
@pytest.mark.parametrize("order", [1, -1])
def test_the_fastest_measured_backend_wins(log, order):
    _ran("vllm", "ram-resident", 4.0)
    _ran("colibri", "ram-resident", 9.0)
    ram = ["ram-resident"]
    engines = [("vllm", ram), ("colibri", ram)][::order]
    (b, _, est), _ = _pick(topo(**UNKNOWN), *engines)
    assert b.name == "colibri" and est.decode_tps == (9.0, 9.0)
    (_, _, est), _ = _pick(topo(**UNKNOWN), ("vllm", ram))
    assert est.decode_tps == (4.0, 4.0)
    # 3.5 GB a token at 60% of 35 GB/s is 6 tok/s.
    slow_ram = topo(vram=0, ram_bw=35.0)
    (_, _, est), _ = _pick(slow_ram, ("llamacpp", ram))
    assert est.decode_tps[0] == pytest.approx(6.0)
    (b, _, _), _ = _pick(slow_ram, ("llamacpp", ram), *engines)
    assert b.name == "colibri"


# FS-006.6.55
def test_a_run_of_another_policy_does_not_make_a_plan_executable(log):
    _ran("vllm", "all-gpu", 50.0)
    choice, why = _pick(topo(vram=0), ("vllm", ["all-gpu"]))  # only RAM fits it
    assert choice is None and why == {"vllm": "no"}


GPU, RAM = ["all-gpu"], ["ram-resident"]


# FS-005.6.32
@pytest.mark.parametrize("order", [1, -1])
def test_an_event_count_never_lifts_a_backend_over_a_better_model(log, order):
    # Modeled: 76.8 tok/s on the GPU, 8.6 in RAM.
    engines = [("vllm", GPU), ("colibri", RAM)][::order]
    _ran("colibri", "ram-resident", 500.0, source="stream_events")
    (b, _, est), _ = _pick(topo(), *engines)
    assert b.name == "vllm" and est.basis == "modeled"
    _ran("colibri", "ram-resident", 500.0)  # the same figure from counted tokens
    (b, _, est), _ = _pick(topo(), *engines)
    assert b.name == "colibri" and est.decode_tps == (500.0, 500.0)


# FS-005.6.32
@pytest.mark.parametrize("order", [1, -1])
def test_a_modeled_speed_is_not_better_for_being_modeled(log, order):
    engines = [("vllm", GPU), ("colibri", RAM)][::order]
    _ran("vllm", "all-gpu", 500.0, source="stream_events")
    (b, _, est), _ = _pick(topo(), *engines)
    assert b.name == "vllm"  # still 76.8 against 8.6
    assert est.decode_tps == (500.0, 500.0) and est.low_confidence
    _ran("vllm", "all-gpu", 5.0)  # a reliable run under the other's model
    (b, _, est), _ = _pick(topo(), *engines)
    assert b.name == "colibri" and est.basis == "modeled"


# FS-005.6.33
@pytest.mark.parametrize("order", [1, -1])
def test_an_event_count_nothing_can_check(log, order):
    t = topo(**UNKNOWN)
    engines = [("vllm", RAM), ("colibri", RAM)][::order]
    _ran("colibri", "ram-resident", 50.0, source=None)  # an old line has no source
    (b, _, est), _ = _pick(t, *engines)
    assert b.name == "colibri" and est.low_confidence  # better than no figure
    _ran("vllm", "ram-resident", 4.0)
    (b, _, est), _ = _pick(t, *engines)
    assert b.name == "vllm" and not est.low_confidence


# FS-005.6.34
@pytest.mark.parametrize("source", ["usage", "stream_events", "no run"])
def test_equal_speed_and_confidence_keep_the_engine_order(log, source):
    names = ("vllm", "llamacpp", "colibri")
    for name in names if source != "no run" else ():
        _ran(name, "ram-resident", 5.0, source=source)
    for order in (names, names[::-1]):
        for _ in range(3):
            (b, _, _), _ = _pick(topo(vram=0), *((n, RAM) for n in order))
            assert b.name == order[0]

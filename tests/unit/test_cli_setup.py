import json
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from typer.testing import CliRunner, Result

from relaylm.ami.backends.colibri import Installed, UnusableError
from relaylm.cli.app import app
from relaylm.config.loader import load_config, save_config
from relaylm.container.vllm import ManagedContainer, ResolvedVLLMArgs
from relaylm.hardware.detector import HardwareProfile
from relaylm.providers.keychain import store_key

runner = CliRunner()


@pytest.fixture(autouse=True)
def _no_model_server(monkeypatch: pytest.MonkeyPatch) -> None:
    """No server answers in these tests; a refused probe costs 2 s on Windows."""
    monkeypatch.setattr("relaylm.ami.endpoints.served_id", lambda url: None)


HW = HardwareProfile(
    ram_gb=32.0,
    cpu_cores=8,
    has_nvidia_gpu=True,
    gpu_vram_gb=[24.0],
    gpu_vram_free_gb=[22.0],
)


def _manager(existing: list[ManagedContainer] | None = None) -> MagicMock:
    m = MagicMock()
    m.find_existing.return_value = existing or []
    m.held_memory_gb.return_value = None
    m.serves_gguf.return_value = False
    m.serves_profile.return_value = False
    m.reconcile.return_value = (
        "cid",
        False,
        ResolvedVLLMArgs([], 0.9, 4096, 1, 16.4, 3.0, 2.0),
    )
    m.wait_until_ready.return_value = True
    m.endpoint_url = "http://127.0.0.1:9000/v1"
    return m


def _router() -> MagicMock:
    r = MagicMock()
    r.reconcile.return_value = ("rid", False)
    r.wait_until_ready.return_value = True
    r.endpoint_url = "http://127.0.0.1:4000/v1"
    return r


def _run(
    args: list[str],
    manager: MagicMock,
    hw: HardwareProfile = HW,
    access: str | Callable[[str, str | None], str] = "ok",
    router: MagicMock | None = None,
    autoconfig: MagicMock | None = None,
    cloud: bool = False,
    cmd: tuple[str, ...] = ("setup", "--yes"),
    limits: tuple[float | None, int | None] = (None, None),
    detect_runtime: Callable[..., str | None] = lambda prefer=None: "docker",
) -> tuple[Result, MagicMock]:
    check = access if callable(access) else (lambda *_: access)
    router = router or _router()
    with (
        patch("relaylm.router.litellm.LiteLLMManager", return_value=router),
        patch("relaylm.container.runtime.ensure_network"),
        patch("relaylm.models.access.check_access", side_effect=check),
        patch("relaylm.hardware.detector.detect", return_value=hw),
        patch("relaylm.container.runtime.detect_runtime", detect_runtime),
        patch("relaylm.container.runtime.runtime_limits", return_value=limits),
        patch("relaylm.container.vllm.VLLMManager", return_value=manager) as cls,
        patch("relaylm.container.vllm.running_context", return_value=16384),
        patch("relaylm.router.litellm.has_cloud_provider", return_value=cloud),
        patch(
            "relaylm.agents.detector.run_autoconfig",
            autoconfig or MagicMock(return_value=MagicMock(summary="agents")),
        ),
    ):
        result = runner.invoke(app, [*cmd, *args])
    return result, cls


def test_setup_uses_port_and_saves_it() -> None:
    manager = _manager()
    result, ctor = _run(["--port", "9000"], manager)
    assert result.exit_code == 0, result.output
    assert ctor.call_args.kwargs["port"] == 9000
    saved = load_config()["router"]
    assert saved["vllm_port"] == 9000
    assert saved["type"] == "litellm"
    assert saved["port"] == 4000
    # No cloud provider: auto can only use the local window.
    assert saved["context"] == saved["auto_context"] == 16384


def test_setup_starts_router_by_default() -> None:
    router = _router()
    result, _ = _run([], _manager(), router=router)
    assert result.exit_code == 0, result.output
    router.reconcile.assert_called_once()
    assert "relaylm-auto" in result.output
    assert "API key for the router: sk-" in result.output
    assert "Router ready at http://127.0.0.1:4000/v1" in result.output


# FS-011.6.30
@pytest.mark.parametrize(
    ("platform", "args", "cmd", "installs"),
    [
        ("win32", [], ("setup", "--yes"), True),
        ("win32", ["--team"], ("setup", "--yes"), False),
        ("win32", [], ("cloud", "setup", "--yes"), False),
        ("linux", [], ("setup", "--yes"), False),
    ],
)
def test_setup_installs_colibri_on_windows(
    monkeypatch: pytest.MonkeyPatch,
    platform: str,
    args: list[str],
    cmd: tuple[str, ...],
    installs: bool,
) -> None:
    save_config({"version": 1})  # not the team setup of the case before
    monkeypatch.setattr("relaylm.cli.app.sys.platform", platform)
    install = "relaylm.ami.backends.colibri.install_release"
    with patch(install, return_value=Installed("2.4.0", None)) as installed:
        result, _ = _run(args, _manager(), cmd=cmd)
    assert result.exit_code == 0, result.output
    assert installed.called is installs
    assert ("Installed Colibrì" in result.output) is installs


# FS-011.6.34: a choice for one run, which the other setups take and ignore
@pytest.mark.parametrize(
    ("platform", "args", "says"),
    [
        ("win32", ["--yes"], True),
        ("win32", ["--non-interactive"], True),
        ("win32", ["--yes", "--team"], False),  # installs none anyway
        ("linux", ["--yes"], False),  # WSL2 too
    ],
)
def test_no_colibri_skips_the_install(
    monkeypatch: pytest.MonkeyPatch, platform: str, args: list[str], says: bool
) -> None:
    save_config({"version": 1})
    monkeypatch.setattr("relaylm.cli.app.sys.platform", platform)
    install = "relaylm.ami.backends.colibri.install_release"
    with patch(install, return_value=Installed("2.4.0", None)) as installed:
        result, _ = _run([*args, "--no-colibri"], _manager(), cmd=("setup",))
        assert result.exit_code == 0, result.output
        assert not installed.called
        assert ("Skipped installing Colibrì (--no-colibri)" in result.output) is says
        assert "Setup complete!" in result.output
        assert "colibri" not in str(load_config()).lower()
        _run([], _manager())  # without it, all is as before
        assert installed.called is (platform == "win32")


# FS-011.6.30
def test_setup_succeeds_without_colibri(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("relaylm.cli.app.sys.platform", "win32")
    install = "relaylm.ami.backends.colibri.install_release"
    with patch(install, side_effect=RuntimeError("no internet")):
        result, _ = _run([], _manager())
    assert result.exit_code == 0, result.output
    assert "Setup complete!" in result.output
    assert "Colibrì was not installed: no internet" in result.stderr
    assert "--no-colibri" in result.stderr


# FS-011.6.31
def test_setup_succeeds_when_colibri_does_not_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("relaylm.cli.app.sys.platform", "win32")
    install = "relaylm.ami.backends.colibri.install_release"
    with patch(install, side_effect=UnusableError("the engine is blocked")):
        result, _ = _run([], _manager())
    assert result.exit_code == 0, result.output
    assert "Setup complete!" in result.output
    assert "unpacked, but it does not work: the engine is blocked" in result.stderr
    assert "Installed Colibrì" not in result.output


# FS-011.6.31
@pytest.mark.parametrize(
    "no_cuda, says",
    [(None, "can use the GPU"), ("no driver", "runs without CUDA here: no driver")],
)
def test_setup_says_whether_colibri_can_use_the_gpu(
    monkeypatch: pytest.MonkeyPatch, no_cuda: str | None, says: str
) -> None:
    monkeypatch.setattr("relaylm.cli.app.sys.platform", "win32")
    install = "relaylm.ami.backends.colibri.install_release"
    with patch(install, return_value=Installed("2.4.0", no_cuda)):
        result, _ = _run([], _manager())
    assert "Installed Colibrì 2.4.0" in result.output
    assert says in result.output


# FS-011.6.32
@pytest.mark.parametrize("new", [Installed("2.4.0", "no GPU"), None])
def test_setup_names_the_colibri_in_use(
    monkeypatch: pytest.MonkeyPatch, new: Installed | None
) -> None:
    monkeypatch.setattr("relaylm.cli.app.sys.platform", "win32")
    colibri = "relaylm.ami.backends.colibri"
    with (
        patch(f"{colibri}.install_release", return_value=new),
        patch(f"{colibri}.select", return_value=(Path("some/coli"), "no GPU")),
    ):
        result, _ = _run([], _manager())
    assert f"Using Colibrì at {Path('some/coli')}: no GPU." in result.output


def test_setup_warns_loudly_about_plaintext_keys() -> None:
    # The tests run with no credential manager, as on headless Linux or WSL2.
    result, _ = _run([], _manager())
    assert result.exit_code == 0, result.output
    assert "plain text" in result.stderr
    assert "relaylm-router" in result.stderr


def test_cloud_setup_never_prints_the_router_key() -> None:
    # Only `cloud run`'s proxy uses it, and it reads the key itself.
    from relaylm.router.litellm import master_key

    result, _ = _run([], _manager(), cmd=("cloud", "setup", "--yes"))
    assert result.exit_code == 0, result.output
    assert master_key() not in result.output
    assert "API key for the router" not in result.output


def test_setup_router_none_removes_router_and_uses_vllm() -> None:
    router = _router()
    result, _ = _run(["--router", "none", "--port", "9000"], _manager(), router=router)
    assert result.exit_code == 0, result.output
    router.reconcile.assert_not_called()
    router.remove.assert_called_once()
    assert load_config()["router"]["port"] == 9000
    assert "Router ready at http://127.0.0.1:9000/v1" in result.output


def test_autoconfig_runs_after_router_config_is_saved() -> None:
    seen: list[int] = []

    def _autoconfig() -> MagicMock:
        seen.append(load_config()["router"]["port"])
        return MagicMock(summary="agents")

    autoconfig = MagicMock(side_effect=_autoconfig)
    result, _ = _run(["--router-port", "4123"], _manager(), autoconfig=autoconfig)
    assert result.exit_code == 0, result.output
    assert seen == [4123]


def test_cloud_setup_starts_router_without_touching_agents() -> None:
    router = _router()
    autoconfig = MagicMock()
    result, _ = _run(
        [],
        _manager(),
        router=router,
        autoconfig=autoconfig,
        cmd=("cloud", "setup", "--yes"),
    )
    assert result.exit_code == 0, result.output
    router.reconcile.assert_called_once()
    autoconfig.assert_not_called()
    assert load_config()["router"]["type"] == "litellm"
    assert "autoconfig" not in result.output
    assert "relaylm cloud run --target local" in result.output


def test_setup_rejects_unknown_router() -> None:
    manager = _manager()
    result, _ = _run(["--router", "bogus"], manager)
    assert result.exit_code == 2
    manager.reconcile.assert_not_called()


def test_setup_fails_when_router_does_not_start() -> None:
    router = _router()
    router.reconcile.side_effect = RuntimeError("pull failed")
    result, _ = _run([], _manager(), router=router)
    assert result.exit_code == 1
    assert "pull failed" in result.output


def test_setup_rejects_multiple_models() -> None:
    result, _ = _run(["--models", "Qwen/Qwen3-0.6B,Qwen/Qwen3-14B"], _manager())
    assert result.exit_code == 2


def test_setup_exits_cleanly_without_runtime() -> None:
    with (
        patch("relaylm.cli.app.sys.platform", "linux"),  # Windows goes on without
        patch("relaylm.hardware.detector.detect", return_value=HW),
        patch("relaylm.container.runtime.detect_runtime", return_value=None),
    ):
        result = runner.invoke(app, ["setup"])
    assert result.exit_code == 1
    assert "Install Podman" in result.output
    assert result.exception is None or isinstance(result.exception, SystemExit)


def test_rerun_with_running_container_keeps_saved_model() -> None:
    # Our container holds the VRAM: only 2 GB free, nothing would "fit".
    save_config({"models": [{"name": "Qwen/Qwen3-8B"}]})
    busy = HardwareProfile(
        ram_gb=32.0,
        cpu_cores=8,
        has_nvidia_gpu=True,
        gpu_vram_gb=[24.0],
        gpu_vram_free_gb=[2.0],
    )
    manager = _manager([ManagedContainer("cid", "running", "sig")])
    manager.reconcile.return_value = ("cid", True, None)
    result, _ = _run([], manager, hw=busy)
    assert result.exit_code == 0, result.output
    specs = manager.reconcile.call_args.kwargs["specs"]
    assert [s.name for s in specs] == ["Qwen/Qwen3-8B"]


def test_gated_model_fails_fast_with_steps() -> None:
    manager = _manager()
    result, _ = _run(
        ["--models", "meta-llama/Llama-3.2-1B-Instruct"], manager, access="gated"
    )
    assert result.exit_code == 1
    assert "huggingface.co/meta-llama/Llama-3.2-1B-Instruct" in result.output
    manager.reconcile.assert_not_called()


def test_missing_model_fails_fast() -> None:
    manager = _manager()
    result, _ = _run(["--models", "nobody/NoSuchModel"], manager, access="missing")
    assert result.exit_code == 2
    manager.reconcile.assert_not_called()


def test_auto_selection_skips_gated_models() -> None:
    from relaylm.models.selector import select_model

    best = select_model(HW)
    assert best is not None
    manager = _manager()
    result, _ = _run(
        [],
        manager,
        access=lambda name, _tok: "gated" if name == best.name else "ok",
    )
    assert result.exit_code == 0, result.output
    chosen = manager.reconcile.call_args.kwargs["specs"][0].name
    assert chosen != best.name
    assert f"Skipping {best.name}" in result.output


def test_providers_add_recreates_router_so_new_key_applies() -> None:
    save_config(
        {
            "container_runtime": "podman",
            "models": [{"name": "Qwen/Qwen3-8B"}],
            "router": {"type": "litellm", "port": 4100, "vllm_port": 8000},
        }
    )
    router = _router()
    router.reconcile.return_value = ("rid", True)
    with patch("relaylm.router.litellm.LiteLLMManager", return_value=router) as cls:
        result = runner.invoke(
            app, ["providers", "add", "anthropic", "--key", "sk-new", "--yes"]
        )
    assert result.exit_code == 0, result.output
    assert cls.call_args.args == ("podman",)
    assert cls.call_args.kwargs == {"port": 4100, "host": "127.0.0.1", "workers": None}
    router.remove.assert_called_once()
    litellm_config, env = router.reconcile.call_args.args
    assert env["ANTHROPIC_API_KEY"] == "sk-new"
    tiers = litellm_config["model_list"][-1]["litellm_params"][
        "complexity_router_config"
    ]["tiers"]
    assert tiers["COMPLEX"] == "anthropic"


def test_providers_remove_drops_it_from_config_and_router() -> None:
    save_config(
        {
            "container_runtime": "podman",
            "models": [{"name": "Qwen/Qwen3-8B"}],
            "router": {"type": "litellm", "port": 4100, "vllm_port": 8000},
        }
    )
    router = _router()
    router.reconcile.return_value = ("rid", True)
    with patch("relaylm.router.litellm.LiteLLMManager", return_value=router):
        runner.invoke(app, ["providers", "add", "openai", "--key", "sk-o", "--yes"])
        result = runner.invoke(app, ["providers", "remove", "openai"])
    assert result.exit_code == 0, result.output
    assert "openai" not in load_config().get("providers", {})
    assert "openai" not in load_config()["fallback"]["order"]
    _, env = router.reconcile.call_args.args
    assert "OPENAI_API_KEY" not in env
    assert runner.invoke(app, ["providers", "remove", "nope"]).exit_code == 2


def test_setup_explains_why_container_exited(fresh_config: None) -> None:
    manager = _manager()
    manager.wait_until_ready.return_value = False
    with (
        patch("relaylm.container.runtime.container_status", return_value="exited"),
        patch(
            "relaylm.container.runtime.container_logs",
            return_value="OSError: You are trying to access a gated repo.\n",
        ),
    ):
        result, _ = _run(["--models", "Qwen/Qwen3-0.6B"], manager)
    assert result.exit_code == 1
    assert "gated model" in result.output


def test_router_none_removes_claude_code_env(tmp_path) -> None:
    import json

    from relaylm.agents import claude_code

    settings = tmp_path / "settings.json"
    env = claude_code.env_block("http://127.0.0.1:4000/v1", "sk-k")
    settings.write_text(json.dumps({"env": {**env, "FOO": "1"}}))
    save_config({"agents": {"claude-code": {"config_file": str(settings)}}})
    result, _ = _run(["--router", "none"], _manager())
    assert result.exit_code == 0, result.output
    assert json.loads(settings.read_text()) == {"env": {"FOO": "1"}}


LAPTOP = HardwareProfile(ram_gb=14.0, cpu_cores=4, ram_available_gb=9.0)


def test_cpu_setup_uses_llamacpp() -> None:
    manager = _manager()
    result, cls = _run([], manager, hw=LAPTOP)
    assert result.exit_code == 0, result.output
    assert cls.call_args.kwargs["backend"] == "llamacpp"
    assert cls.call_args.kwargs["gpu"] is False
    assert "no NVIDIA GPU" in result.output
    specs = manager.reconcile.call_args.kwargs["specs"]
    assert [s.name for s in specs] == ["Qwen/Qwen3-4B"]


def test_small_gpu_uses_llamacpp_big_gpu_vllm() -> None:
    small = HardwareProfile(
        ram_gb=32.0,
        cpu_cores=8,
        has_nvidia_gpu=True,
        gpu_vram_gb=[8.0],
        gpu_vram_free_gb=[7.5],
    )
    _, cls = _run([], _manager(), hw=small)
    assert cls.call_args.kwargs["backend"] == "llamacpp"
    assert cls.call_args.kwargs["gpu"] is True
    _, cls = _run([], _manager(), hw=HW)
    assert cls.call_args.kwargs["backend"] == "vllm"


def test_llamacpp_on_gpu_prints_no_vllm_budget() -> None:
    # llama.cpp has no GPU utilization share (util=0.0): no "0.00 GB" budget.
    small = HardwareProfile(
        ram_gb=32.0,
        cpu_cores=8,
        has_nvidia_gpu=True,
        gpu_vram_gb=[8.0],
        gpu_vram_free_gb=[6.2],
    )
    manager = _manager()
    manager.reconcile.return_value = (
        "cid",
        False,
        ResolvedVLLMArgs([], 0.0, 16384, 1, 5.0, 0.6, 1.2),
    )
    result, _ = _run([], manager, hw=small)
    assert result.exit_code == 0, result.output
    assert "GPU budget" not in result.output
    assert "Runtime allocation: weights 5.0 GB" in result.output
    assert "all layers on GPU" in result.output


def test_providers_list_command_name() -> None:
    result = runner.invoke(app, ["providers", "list"])
    assert result.exit_code == 0, result.output


def test_llamacpp_probes_gguf_file() -> None:
    probed: list[tuple[str, ...]] = []

    def check(*args: str) -> str:
        probed.append(args)
        return "ok"

    result, _ = _run(["--models", "Qwen/Qwen3-4B"], _manager(), hw=LAPTOP, access=check)
    assert result.exit_code == 0, result.output
    assert probed == [("Qwen/Qwen3-4B-GGUF", None, "Qwen3-4B-Q4_K_M.gguf")]


def test_llamacpp_rejects_model_without_gguf() -> None:
    manager = _manager()
    result, _ = _run(
        ["--models", "meta-llama/Llama-3.2-3B-Instruct"], manager, hw=LAPTOP
    )
    assert result.exit_code == 2
    assert "Qwen/Qwen3-4B" in result.output
    manager.reconcile.assert_not_called()


def test_saved_non_gguf_model_is_reselected_on_llamacpp() -> None:
    save_config({"models": [{"name": "mistralai/Mistral-7B-Instruct-v0.3"}]})
    manager = _manager([ManagedContainer("cid", "running", "sig")])
    result, _ = _run([], manager, hw=LAPTOP)
    assert result.exit_code == 0, result.output
    specs = manager.reconcile.call_args.kwargs["specs"]
    assert [s.name for s in specs] == ["Qwen/Qwen3-4B"]


def _card_8gb(free: float) -> HardwareProfile:
    return HardwareProfile(
        ram_gb=32.0,
        cpu_cores=8,
        has_nvidia_gpu=True,
        gpu_vram_gb=[8.0],
        gpu_vram_free_gb=[free],
    )


def test_rerun_counts_our_container_and_switches_to_bigger() -> None:
    # llama.cpp serving 4B holds ~4 GB; with it counted, 8B fits.
    save_config({"models": [{"name": "Qwen/Qwen3-4B"}]})
    manager = _manager([ManagedContainer("cid", "running", "sig")])
    manager.held_memory_gb.return_value = 3.97
    result, _ = _run([], manager, hw=_card_8gb(2.9), cloud=True)
    assert result.exit_code == 0, result.output
    specs = manager.reconcile.call_args.kwargs["specs"]
    assert [s.name for s in specs] == ["Qwen/Qwen3-8B"]
    assert "switching from Qwen/Qwen3-4B to Qwen/Qwen3-8B" in result.output


def test_rerun_keeps_model_when_nothing_bigger_fits() -> None:
    save_config({"models": [{"name": "Qwen/Qwen3-4B"}]})
    manager = _manager([ManagedContainer("cid", "running", "sig")])
    manager.held_memory_gb.return_value = 3.97
    result, _ = _run([], manager, hw=_card_8gb(0.5))
    assert result.exit_code == 0, result.output
    specs = manager.reconcile.call_args.kwargs["specs"]
    assert [s.name for s in specs] == ["Qwen/Qwen3-4B"]
    assert "keeping the configured model" in result.output


def test_a_named_model_keeps_its_context() -> None:
    """What our own server holds is free for the one that replaces it."""
    save_config({"models": [{"name": "Qwen/Qwen3-4B"}]})
    manager = _manager([ManagedContainer("cid", "running", "sig")])
    manager.held_memory_gb.return_value = 5.2
    result, _ = _run(["--models", "Qwen/Qwen3-4B"], manager, hw=_card_8gb(0.8))
    assert result.exit_code == 0, result.output
    overrides = manager.reconcile.call_args.kwargs["overrides"]
    assert overrides.max_model_len == 32768


def test_rerun_on_cpu_counts_container_ram() -> None:
    # 1.7B saved on a 4-core laptop; its RAM back makes 4B fit.
    save_config({"models": [{"name": "Qwen/Qwen3-1.7B"}]})
    manager = _manager([ManagedContainer("cid", "running", "sig")])
    manager.held_memory_gb.return_value = 3.1
    hw = HardwareProfile(ram_gb=14.0, cpu_cores=4, ram_available_gb=2.0)
    result, _ = _run([], manager, hw=hw, cloud=True)
    assert result.exit_code == 0, result.output
    specs = manager.reconcile.call_args.kwargs["specs"]
    assert [s.name for s in specs] == ["Qwen/Qwen3-4B"]


def test_rerun_on_vllm_switches_to_awq() -> None:
    # 24 GB card: our vLLM 0.6B holds 0.3 x 24 GB.
    save_config({"models": [{"name": "Qwen/Qwen3-0.6B"}]})
    manager = _manager([ManagedContainer("cid", "running", "sig")])
    manager.held_memory_gb.return_value = 7.2
    busy = HardwareProfile(
        ram_gb=64.0,
        cpu_cores=8,
        has_nvidia_gpu=True,
        gpu_vram_gb=[24.0],
        gpu_vram_free_gb=[14.8],
    )
    result, _ = _run([], manager, hw=busy)
    assert result.exit_code == 0, result.output
    specs = manager.reconcile.call_args.kwargs["specs"]
    assert [s.name for s in specs] == ["Qwen/Qwen3-14B-AWQ"]


def test_small_model_prints_agent_warning() -> None:
    result, _ = _run(["--models", "Qwen/Qwen3-0.6B"], _manager())
    assert result.exit_code == 0, result.output
    assert "under 3B parameters" in result.output


def test_no_warning_for_4b() -> None:
    result, _ = _run(["--models", "Qwen/Qwen3-4B"], _manager())
    assert result.exit_code == 0, result.output
    assert "under 3B" not in result.output


def _context(manager: MagicMock) -> int | None:
    return manager.reconcile.call_args.kwargs["overrides"].max_model_len


def test_local_only_sizes_for_32k_context() -> None:
    # RTX 3060 Ti, no cloud key: 8B fits only at 16k, 4B fits at 32k.
    manager = _manager()
    result, _ = _run([], manager, hw=_card_8gb(6.9))
    assert result.exit_code == 0, result.output
    assert manager.reconcile.call_args.kwargs["specs"][0].name == "Qwen/Qwen3-4B"
    assert _context(manager) == 32768
    assert "32k context" in result.output


def test_with_cloud_keeps_16k_sizing() -> None:
    manager = _manager()
    result, _ = _run([], manager, hw=_card_8gb(6.9), cloud=True)
    assert result.exit_code == 0, result.output
    assert manager.reconcile.call_args.kwargs["specs"][0].name == "Qwen/Qwen3-8B"
    assert _context(manager) is None  # llama.cpp default, 16384


def test_local_only_falls_back_to_16k_when_nothing_fits_32k() -> None:
    # 4.5 GB free: 4B fits at 16k (3.97 GiB) but not at 32k (5.16).
    manager = _manager()
    result, _ = _run([], manager, hw=_card_8gb(4.5))
    assert result.exit_code == 0, result.output
    assert manager.reconcile.call_args.kwargs["specs"][0].name == "Qwen/Qwen3-4B"
    assert _context(manager) is None


def test_router_none_counts_as_local_only() -> None:
    manager = _manager()
    result, _ = _run(["--router", "none"], manager, hw=_card_8gb(6.9), cloud=True)
    assert result.exit_code == 0, result.output
    assert _context(manager) == 32768


def test_explicit_max_model_len_wins() -> None:
    manager = _manager()
    result, _ = _run(["--max-model-len", "8192"], manager, hw=_card_8gb(6.9))
    assert result.exit_code == 0, result.output
    assert _context(manager) == 8192
    assert "32k context" not in result.output


def test_cpu_laptop_local_only_gets_4b_at_32k() -> None:
    manager = _manager()
    hw = HardwareProfile(ram_gb=14.0, cpu_cores=4, ram_available_gb=9.0)
    result, _ = _run([], manager, hw=hw)
    assert result.exit_code == 0, result.output
    assert manager.reconcile.call_args.kwargs["specs"][0].name == "Qwen/Qwen3-4B"
    assert _context(manager) == 32768


TEAM_HW = HardwareProfile(
    ram_gb=512.0,
    cpu_cores=32,
    has_nvidia_gpu=True,
    gpu_vram_gb=[80.0, 80.0],
    gpu_vram_free_gb=[79.0, 79.0],
    gpu_compute_cap=9.0,
)


def test_native_needs_team() -> None:
    result, _ = _run(["--native"], _manager())
    assert result.exit_code == 2
    assert "--team" in result.output


def test_team_needs_router() -> None:
    result, _ = _run(["--team", "--router", "none"], _manager())
    assert result.exit_code == 2


def test_team_sizes_for_all_gpus_and_exposes_only_router() -> None:
    manager = _manager()
    windows = {"context": 32768, "auto_context": 32768}
    with patch(
        "relaylm.cli.app._start_router",
        return_value=("http://127.0.0.1:4000/v1", windows),
    ) as start:
        result, _ = _run(["--team"], manager, hw=TEAM_HW)
    assert result.exit_code == 0, result.output
    overrides = manager.reconcile.call_args.kwargs["overrides"]
    assert overrides.team is True
    assert overrides.tensor_parallel_size == 2
    fresh = start.call_args.kwargs.pop("fresh")  # FS-010.3.6: setup registers
    assert (fresh.backend, fresh.router_url) == ("vllm", "http://relaylm-vllm:8000/v1")
    assert start.call_args.kwargs == {
        "host": "0.0.0.0",
        "workers": 8,
        "team": True,
        "on_gpu": True,  # FS-001.3.7: vLLM always runs on the GPU
        "predicted_tok_s": None,  # FS-008.3.8: no speed logged
        "replace": [],
    }
    # Autoconfig is for developer machines, not the shared server.
    assert "agents" not in result.stdout  # the summary; warnings go to stderr
    saved = load_config()
    assert saved["mode"] == "team"
    assert saved["install"] == "container"
    assert saved["router"]["host"] == "0.0.0.0"
    assert '/v1/chat/completions -H "Authorization: Bearer ' in result.output


def _run_native(
    hw: HardwareProfile, active: bool, etc: Path
) -> tuple[Result, MagicMock]:
    install = MagicMock()
    with (
        patch("relaylm.native.preflight"),
        patch("relaylm.native.vllm_active", return_value=active),
        patch("relaylm.native.install", install),
        patch("relaylm.native.ETC", etc),
    ):
        result, _ = _run(["--team", "--native"], _manager(), hw=hw)
    return result, install


def test_native_installs_services_with_saved_token(tmp_path: Path) -> None:
    # sudo drops HF_TOKEN; the token from the last install must survive.
    (tmp_path / "env").write_text("HF_TOKEN=hf_saved\nLITELLM_MASTER_KEY=sk-x\n")
    result, install = _run_native(TEAM_HW, active=False, etc=tmp_path)
    assert result.exit_code == 0, result.output
    args, litellm_config, env = install.call_args.args
    assert env["HF_TOKEN"] == "hf_saved"
    assert litellm_config["model_list"][0]["litellm_params"]["api_base"] == (
        "http://127.0.0.1:8000/v1"
    )
    assert install.call_args.kwargs["bind"] == "0.0.0.0"
    assert load_config()["install"] == "native"


def test_native_rerun_counts_running_vllm_share_as_free(tmp_path: Path) -> None:
    # vLLM holds 90% of each GPU and config.yml (other HOME) has no model:
    # setup must not shrink the server to whatever fits in the leftover 8 GB.
    busy = HardwareProfile(
        ram_gb=512.0,
        cpu_cores=32,
        has_nvidia_gpu=True,
        gpu_vram_gb=[80.0, 80.0],
        gpu_vram_free_gb=[7.0, 7.0],
        gpu_compute_cap=9.0,
    )
    result, install = _run_native(busy, active=True, etc=tmp_path)
    assert result.exit_code == 0, result.output
    vllm_args = install.call_args.args[0]
    assert vllm_args[vllm_args.index("--model") + 1] == "Qwen/Qwen3-32B"


def test_providers_add_warns_that_a_typed_key_is_in_shell_history() -> None:
    save_config({})
    with patch("relaylm.cli.app.os.isatty", return_value=True):
        result = runner.invoke(
            app, ["providers", "add", "anthropic", "--key", "sk-typed", "--yes"]
        )
    assert result.exit_code == 0, result.output
    assert "shell history" in result.stderr
    assert "plain text" in result.stderr  # and where the key went


def test_cpu_model_is_sized_for_the_runtimes_vm() -> None:
    # macOS: containers get the VM's memory, whatever the Mac has.
    mac = HardwareProfile(ram_gb=16.0, cpu_cores=8, ram_available_gb=14.0)
    whole, _ = _run([], _manager(), hw=mac)
    vm, _ = _run([], _manager(), hw=mac, limits=(4.0, 4))
    assert vm.exit_code == 0, vm.output
    assert "docker gives containers 4.0 GB of RAM" in vm.output
    picked = [line for line in vm.output.splitlines() if "Selected models" in line]
    assert picked and picked[0] not in whole.output  # a smaller model
    assert mac.ram_gb == 16.0  # the detected profile is left alone


def test_pick_model_keeps_a_running_model_it_cannot_measure() -> None:
    # A llama.cpp container whose arguments can't be read: held is None.
    from relaylm.cli.app import _pick_model
    from relaylm.models.registry import find

    current = find("Qwen/Qwen3-4B")
    chosen, hw, note = _pick_model(
        HW,
        backend="llamacpp",
        contexts=[16384],
        tp=1,
        current=current,
        held=None,
        is_available=lambda _spec: True,
        label="llama.cpp",
    )
    assert chosen is current and hw is HW
    assert note == "llama.cpp is already running; keeping the configured model."


# FS-001 Capability-based router tiers: CLI acceptance criteria.
GPU_14B_CONFIG = {
    "container_runtime": "podman",
    "models": [{"name": "Qwen/Qwen3-14B-AWQ"}],
    "router": {"type": "litellm", "port": 4100, "vllm_port": 8000},
    "providers": {
        "anthropic": {"enabled": True, "keychain_service": "relaylm-anthropic"}
    },
}
SIMPLE_SPLIT = "Routing: SIMPLE local; MEDIUM, COMPLEX, REASONING -> anthropic"


@pytest.fixture
def fs001_config() -> Iterator[None]:
    """Shared temp home: put the config back so overrides don't leak."""
    before = load_config()
    store_key("relaylm-anthropic", "sk-ant-test")
    yield
    save_config(before)


def _router_inputs_spy() -> Any:
    from relaylm.router import litellm

    return patch.object(litellm, "router_inputs", wraps=litellm.router_inputs)


@pytest.mark.parametrize("reused", [False, True])
def test_fs001_6_7_setup_prints_routing_line(fs001_config: None, reused: bool) -> None:
    # FS-001.6.7 (verifies FS-001.3.8): routing line on new and reused router.
    # FS-001.6.6 (verifies FS-001.3.7): CPU setup passes on_gpu=False.
    save_config({"providers": GPU_14B_CONFIG["providers"]})
    router = _router()
    router.reconcile.return_value = ("rid", reused)
    with _router_inputs_spy() as spy:
        result, _ = _run([], _manager(), hw=LAPTOP, router=router, cloud=True)
    assert result.exit_code == 0, result.output
    assert spy.call_args.kwargs["on_gpu"] is False
    assert SIMPLE_SPLIT in result.output


def _log_speed(
    model: str,
    hardware: str = "hw",
    backend: str | None = "llamacpp",
    policy: str = "ram-resident",
) -> None:
    from relaylm.ami import telemetry

    telemetry.record(
        {
            "hardware": hardware,
            "model": model,
            "backend": backend,
            "policy": policy,
            "decode_tps": 6.0,
            "outcome": "ok",
        }
    )


@pytest.fixture
def speed_log(tmp_path: Path) -> Iterator[Path]:
    from relaylm.ami import profiler, telemetry

    with (
        patch.object(telemetry, "CONFIG_DIR", tmp_path),
        patch.object(profiler, "hardware_key", return_value="hw"),
    ):
        yield tmp_path


# FS-008.6.7
def test_setup_without_a_logged_speed_prints_no_speed(
    fs001_config: None, speed_log: Path
) -> None:
    save_config({"providers": GPU_14B_CONFIG["providers"]})
    with _router_inputs_spy() as spy:
        result, _ = _run([], _manager(), hw=LAPTOP, router=_router(), cloud=True)
    assert result.exit_code == 0, result.output
    assert spy.call_args.kwargs["predicted_tok_s"] is None
    assert "Local model:" not in result.output


# FS-008.6.9
@pytest.mark.parametrize("saved", [6.0, None])
def test_provider_refresh_reuses_the_saved_speed(
    fs001_config: None, speed_log: Path, saved: float | None
) -> None:
    # A logged speed for the model is ignored: only the saved one counts.
    _log_speed("Qwen/Qwen3-14B-AWQ", backend="vllm", policy="all-gpu")
    router_cfg = {**GPU_14B_CONFIG["router"]}
    if saved is not None:
        router_cfg["local_tok_s"] = saved
    save_config({**GPU_14B_CONFIG, "router": router_cfg})
    router = _router()
    with (
        patch("relaylm.router.litellm.LiteLLMManager", return_value=router),
        patch("relaylm.hardware.detector.detect", return_value=LAPTOP),
        patch("relaylm.container.vllm.running_context", return_value=16384),
        _router_inputs_spy() as spy,
    ):
        result = runner.invoke(
            app, ["providers", "add", "anthropic", "--key", "sk-ant-test", "--yes"]
        )
    assert result.exit_code == 0, result.output
    assert spy.call_args.kwargs["predicted_tok_s"] == saved
    assert ("Local model: 6.0 tok/s (measured)" in result.output) == bool(saved)
    assert load_config()["router"].get("local_tok_s") == saved


# FS-008.6.9
@pytest.mark.parametrize(
    "change, expected",
    [
        ({}, 6.0),
        ({"backend": "vllm"}, None),  # another backend
        ({"policy": "all-gpu"}, None),  # a GPU run never decides for CPU
        ({"hardware": "other-machine"}, None),
        ({"backend": None}, None),  # `relaylm bench`
        ({"model": "Qwen/Qwen3-0.6B"}, None),
    ],
)
def test_setup_reuses_only_a_matching_logged_speed(
    fs001_config: None, speed_log: Path, change: dict, expected: Any
) -> None:
    save_config({"providers": GPU_14B_CONFIG["providers"]})
    with _router_inputs_spy() as spy:
        _run([], _manager(), hw=LAPTOP, router=_router(), cloud=True)
    # LAPTOP has no GPU: setup serves its model with llama.cpp on the CPU.
    _log_speed(**{"model": spy.call_args.kwargs["local_model"], **change})
    with _router_inputs_spy() as spy:
        result, _ = _run([], _manager(), hw=LAPTOP, router=_router(), cloud=True)
    assert result.exit_code == 0, result.output
    assert spy.call_args.kwargs["predicted_tok_s"] == expected
    assert load_config()["router"].get("local_tok_s") == expected


def test_fs001_6_6_provider_refresh_without_gpu(fs001_config: None) -> None:
    # FS-001.6.6 (verifies FS-001.3.7): the provider-add refresh detects the
    # device itself; without a GPU a 14B model gets the SIMPLE split.
    save_config(GPU_14B_CONFIG)
    router = _router()
    with (
        patch("relaylm.router.litellm.LiteLLMManager", return_value=router),
        patch("relaylm.hardware.detector.detect", return_value=LAPTOP),
        patch("relaylm.container.vllm.running_context", return_value=16384),
        _router_inputs_spy() as spy,
    ):
        result = runner.invoke(
            app, ["providers", "add", "anthropic", "--key", "sk-ant-test", "--yes"]
        )
    assert result.exit_code == 0, result.output
    assert spy.call_args.kwargs["on_gpu"] is False
    litellm_config, _ = router.reconcile.call_args.args
    tiers = litellm_config["model_list"][-1]["litellm_params"][
        "complexity_router_config"
    ]["tiers"]
    assert tiers["SIMPLE"] == "local-auto"
    assert tiers["MEDIUM"] == tiers["COMPLEX"] == tiers["REASONING"] == "anthropic"


def test_fs001_6_10_setup_rejects_bad_override_before_containers(
    fs001_config: None,
) -> None:
    # FS-001.6.10 (verifies FS-001.3.10): invalid override stops setup before
    # any container is started or changed.
    save_config({"routing": {"local_tiers": "SIMPLE"}})
    manager = _manager()
    router = _router()
    with patch("relaylm.container.runtime.run_container") as run:
        result, _ = _run([], manager, router=router)
    assert result.exit_code != 0
    assert "routing.local_tiers" in result.output
    manager.reconcile.assert_not_called()
    router.reconcile.assert_not_called()
    run.assert_not_called()


def test_fs001_6_10_provider_refresh_rejects_before_remove(
    fs001_config: None,
) -> None:
    # FS-001.6.10 (verifies FS-001.3.10): invalid override stops the refresh
    # before the running router is removed.
    save_config({**GPU_14B_CONFIG, "routing": {"local_tiers": "SIMPLE"}})
    router = _router()
    with patch("relaylm.router.litellm.LiteLLMManager", return_value=router):
        result = runner.invoke(
            app, ["providers", "add", "anthropic", "--key", "sk-ant-test", "--yes"]
        )
    assert result.exit_code != 0
    assert "routing.local_tiers" in result.output
    router.remove.assert_not_called()


def test_setup_rejects_bad_complex_keywords_before_containers(
    fs001_config: None,
) -> None:
    # A config typo fails before the (slow) model download, not at the router.
    save_config({"routing": {"complex_keywords": "refactor"}})
    manager = _manager()
    result, _ = _run([], manager)
    assert result.exit_code != 0
    assert "routing.complex_keywords" in result.output
    manager.reconcile.assert_not_called()


@pytest.fixture
def fresh_config() -> Iterator[None]:
    """Shared temp home: start empty and leave nothing behind."""
    before = load_config()
    save_config({})
    yield
    save_config(before)


def _setup_with_runtimes(
    args: list[str], working: tuple[str, ...]
) -> tuple[Result, MagicMock]:
    """`_run`, but detecting the runtime for real among the `working` ones."""
    from relaylm.container import runtime

    with patch.object(runtime, "_works", lambda name: name in working):
        return _run(args, _manager(), detect_runtime=runtime.detect_runtime)


def test_rerun_keeps_the_saved_ports_and_runtime(fresh_config: None) -> None:
    first = ["--port", "9000", "--router-port", "4100", "--runtime", "docker"]
    _run(first, _manager())
    result, ctor = _setup_with_runtimes([], ("podman", "docker"))
    assert result.exit_code == 0, result.output
    assert ctor.call_args.kwargs["port"] == 9000
    assert ctor.call_args.kwargs["runtime"] == "docker"
    saved = load_config()
    assert (saved["router"]["vllm_port"], saved["router"]["port"]) == (9000, 4100)
    assert saved["container_runtime"] == "docker"
    # An option given now still wins.
    result, ctor = _setup_with_runtimes(["--port", "9100"], ("podman", "docker"))
    assert ctor.call_args.kwargs["port"] == 9100


def test_rerun_falls_back_when_the_saved_runtime_is_gone(
    fresh_config: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("relaylm.cli.app.sys.platform", "linux")  # else it stops
    _run(["--runtime", "docker"], _manager())
    result, ctor = _setup_with_runtimes([], ("podman",))
    assert result.exit_code == 0, result.output
    assert ctor.call_args.kwargs["runtime"] == "podman"


def test_team_rerun_keeps_the_saved_bind_address(fresh_config: None) -> None:
    _run(["--team", "--bind", "10.0.0.5"], _manager(), hw=TEAM_HW)
    result, _ = _run(["--team"], _manager(), hw=TEAM_HW)
    assert result.exit_code == 0, result.output
    assert load_config()["router"]["host"] == "10.0.0.5"


def test_a_single_user_address_is_no_team_bind_address(fresh_config: None) -> None:
    _run([], _manager())
    result, _ = _run(["--team"], _manager(), hw=TEAM_HW)
    assert result.exit_code == 0, result.output
    assert load_config()["router"]["host"] == "0.0.0.0"


@pytest.mark.parametrize("cmd", [("setup", "--yes"), ("cloud", "setup", "--yes")])
def test_the_router_gets_its_own_port_after_router_none(
    fresh_config: None, cmd: tuple[str, ...]
) -> None:
    _run(["--router", "none"], _manager())
    assert load_config()["router"]["port"] == 8000  # where agents connect
    result, _ = _run([], _manager(), cmd=cmd)
    assert result.exit_code == 0, result.output
    router = load_config()["router"]
    assert (router["vllm_port"], router["port"]) == (8000, 4000)


def test_setup_refuses_one_port_for_two_servers(fresh_config: None) -> None:
    manager = _manager()
    result, _ = _run(["--port", "4000"], manager)
    assert result.exit_code == 2
    assert "--router-port" in result.output
    manager.reconcile.assert_not_called()


def test_router_none_undoes_opencode_too(fresh_config: None, tmp_path: Path) -> None:
    import json

    from relaylm.agents import opencode

    path = tmp_path / "opencode.json"
    path.write_text('{"theme": "dark"}')
    with patch.object(opencode, "config_path", return_value=path):
        opencode.apply("http://127.0.0.1:4000/v1", "sk-x")
    assert "relaylm" in path.read_text()
    save_config(
        {
            "agents": {"opencode": {"config_file": str(path)}},
            "router": {"type": "litellm", "port": 4000},
        }
    )
    result, _ = _run(["--router", "none"], _manager())
    assert result.exit_code == 0, result.output
    left = json.loads(path.read_text())
    assert left["theme"] == "dark"
    assert "model" not in left and "relaylm" not in path.read_text()
    assert "agents" not in load_config()


def test_router_none_names_an_agent_file_it_cannot_edit(
    fresh_config: None, tmp_path: Path
) -> None:
    path = tmp_path / "opencode.jsonc"
    path.write_text('{\n  // mine\n  "model": "relaylm/local"\n}')
    entry = {"config_file": str(path)}
    save_config({"agents": {"opencode": entry}})
    result, _ = _run(["--router", "none"], _manager())
    assert result.exit_code == 0, result.output
    assert str(path) in result.stderr.replace("\n", "")
    assert load_config()["agents"]["opencode"] == entry  # tried again next time


@pytest.mark.parametrize("agents", [{}, {"opencode": {"detected": True}}])
def test_a_router_rebuild_touches_only_agents_set_up_before(
    fresh_config: None, agents: dict[str, Any]
) -> None:
    # FS-010.6.11, FR-001: `cloud setup` must leave agent config alone, and so must the
    # rebuilds that `providers add`, `stop` and `fit --start` do later.
    from relaylm.cli import app as cli

    config = {"router": {"type": "litellm", "port": 4000}, "agents": agents}
    save_config(config)
    autoconfig = MagicMock(return_value=MagicMock(summary="agents"))
    with (
        patch("relaylm.router.litellm.LiteLLMManager", return_value=_router()),
        patch("relaylm.hardware.detector.detect", return_value=HW),
        patch.object(cli, "_start_router", return_value=("http://x/v1", {})),
        patch("relaylm.agents.detector.run_autoconfig", autoconfig),
    ):
        assert cli._refresh_router(config, None)
    assert autoconfig.called == bool(agents)


# FS-012.6.13
@pytest.mark.parametrize(
    ("free", "total", "args", "backend"),
    [
        (7.5, 8.0, [], "llamacpp"),
        (7.5, 8.0, ["--backend", "vllm"], "vllm"),
        (22.0, 24.0, [], "vllm"),
        (22.0, 24.0, ["--backend", "llamacpp"], "llamacpp"),
    ],
)
def test_backend_overrides_the_vram_rule_for_one_run(
    fresh_config: None, free: float, total: float, args: list[str], backend: str
) -> None:
    hw = HardwareProfile(32.0, 8, True, [total], [free], gpu_compute_cap=8.6)
    result, ctor = _run(args, _manager(), hw=hw, cloud=True)
    assert result.exit_code == 0, result.output
    assert ctor.call_args.kwargs["backend"] == backend
    assert ("--backend" in result.output) is bool(args)
    result, ctor = _run([], _manager(), hw=hw, cloud=True)
    rule = "vllm" if total >= 24 else "llamacpp"
    assert ctor.call_args.kwargs["backend"] == rule


# FS-012.6.13
@pytest.mark.parametrize(
    ("args", "gpu", "message"),
    [
        (["--backend", "ollama"], True, "--backend must be"),
        (["--backend", "llamacpp", "--team"], True, "--team serves with vLLM"),
        (["--backend", "vllm"], False, "needs an NVIDIA GPU"),
    ],
)
def test_backend_that_cannot_serve_is_refused(
    args: list[str], gpu: bool, message: str
) -> None:
    hw = HW if gpu else HardwareProfile(ram_gb=32.0, cpu_cores=8)
    manager = _manager()
    result, _ = _run(args, manager, hw=hw)
    assert result.exit_code == 2, result.output
    assert message in result.output
    manager.reconcile.assert_not_called()


# FS-012.6.13
def test_backend_vllm_is_refused_without_containers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("relaylm.cli.app.sys.platform", "win32")
    manager = _manager()
    result, _ = _run(["--backend", "vllm", "--runtime", "none"], manager)
    assert result.exit_code == 2, result.output
    assert "needs Docker or Podman" in result.output
    manager.reconcile.assert_not_called()


# FS-012.6.14
def test_vllm_does_not_keep_a_model_that_only_fits_as_gguf(
    fresh_config: None,
) -> None:
    hw = HardwareProfile(32.0, 8, True, [8.0], [7.5], gpu_compute_cap=8.6)
    save_config({**load_config(), "models": [{"name": "Qwen/Qwen3-8B"}]})
    manager = _manager([ManagedContainer("c1", "running", "sig")])
    manager.held_memory_gb.return_value = 6.0
    manager.serves_gguf.return_value = True
    result, _ = _run(["--backend", "vllm"], manager, hw=hw, cloud=True)
    assert result.exit_code == 0, result.output
    assert manager.reconcile.call_args.kwargs["specs"][0].name == "Qwen/Qwen3-4B-AWQ"


# FS-013.6.18
def test_local_only_is_saved_before_the_router_and_stays(fs001_config: None) -> None:
    def names(spy: Any) -> str:
        cfg = spy.call_args.args[0]
        auto = next(m for m in cfg["model_list"] if m["model_name"] == "relaylm-auto")
        return json.dumps([auto, cfg["router_settings"]])

    save_config({"providers": GPU_14B_CONFIG["providers"]})
    router = _router()
    result, _ = _run(["--local-only"], _manager(), router=router, cloud=True)
    assert result.exit_code == 0, result.output
    assert "Local only: relaylm-auto sends no prompt" in result.output
    assert "Local only: aiming for a 32k context" in result.output
    assert "anthropic" not in names(router.reconcile)
    saved = load_config()
    assert saved["routing"]["local_only"] is True
    # What relaylm-auto takes is what the local model takes.
    assert saved["router"]["auto_context"] == 16384

    router = _router()
    result, _ = _run([], _manager(), router=router, cloud=True)
    assert "Local only:" in result.output
    assert "anthropic" not in names(router.reconcile)

    router = _router()
    result, _ = _run(["--no-local-only"], _manager(), router=router, cloud=True)
    assert "Local only:" not in result.output
    assert "anthropic" in names(router.reconcile)
    assert load_config()["routing"]["local_only"] is False

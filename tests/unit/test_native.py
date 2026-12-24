from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from relaylm import native


def test_vllm_stays_on_loopback_and_litellm_on_bind() -> None:
    v = native.vllm_unit(["--model", "Qwen/Qwen3-32B"], 8000)
    assert "--host 127.0.0.1 --port 8000" in v
    assert "EnvironmentFile=/etc/relaylm/vllm.env" in v
    lt = native.litellm_unit("0.0.0.0", 4000, 4)
    assert "--host 0.0.0.0 --port 4000 --num_workers 4" in lt
    assert "Requires=relaylm-vllm.service" in lt


def test_env_file_rejects_newline_injection() -> None:
    assert native.env_file({"B": "2", "A": "1"}) == "A=1\nB=2\n"
    with pytest.raises(ValueError):
        native.env_file({"KEY": "x\nEVIL=1"})


def test_preflight_requires_linux() -> None:
    with patch.object(native.sys, "platform", "win32"):
        with pytest.raises(RuntimeError, match="Linux"):
            native.preflight()


def test_preflight_requires_root() -> None:
    with (
        patch.object(native.sys, "platform", "linux"),
        patch.object(native.os, "geteuid", create=True, return_value=1000),
    ):
        with pytest.raises(RuntimeError, match="sudo"):
            native.preflight()


def _install(
    tmp_path: Path,
    run: MagicMock,
    installed: bool,
    env: dict[str, str] | None = None,
) -> None:
    pins = {"vllm": native.VLLM_VERSION, "litellm": native.LITELLM_VERSION}

    def versions(venv: Path, package: str) -> str | None:
        return pins[package] if installed else None

    with (
        patch.object(native, "_ensure_user"),
        patch.object(native, "_installed", side_effect=versions),
        patch.object(native, "_run", run),
        patch.object(native, "_wait", return_value=True),
        patch.object(native, "ETC", tmp_path / "etc"),
        patch.object(native, "UNIT_DIR", tmp_path / "units"),
        patch.object(native.shutil, "which", return_value=None),
    ):
        native.install(
            ["--model", "m"],
            {"model_list": []},
            env or {"LITELLM_MASTER_KEY": "sk-x"},
            bind="0.0.0.0",
            router_port=4000,
            vllm_port=8000,
            workers=2,
        )


def _cmds(run: MagicMock) -> list[list[str]]:
    return [c.args[0] for c in run.call_args_list]


def test_first_install_then_rerun_is_a_no_op(tmp_path: Path) -> None:
    first = MagicMock()
    _install(tmp_path, first, installed=False)
    cmds = _cmds(first)
    assert any("pip" in c[0] and c[-1] == f"vllm=={native.VLLM_VERSION}" for c in cmds)
    assert any(c[-1] == f"litellm[proxy]=={native.LITELLM_VERSION}" for c in cmds)
    assert ["systemctl", "restart", "relaylm-vllm", "relaylm-litellm"] in cmds
    assert (tmp_path / "units" / "relaylm-vllm.service").exists()

    again = MagicMock()
    _install(tmp_path, again, installed=True)
    cmds = _cmds(again)
    assert not any("pip" in c[0] or "venv" in c for c in cmds)
    assert not any(c[:2] == ["systemctl", "restart"] for c in cmds)


def test_saved_env_reads_last_install(tmp_path: Path) -> None:
    with patch.object(native, "ETC", tmp_path):
        assert native.saved_env("HF_TOKEN") is None
        (tmp_path / "env").write_text("A=1\nHF_TOKEN=hf_x=y\n")
        assert native.saved_env("HF_TOKEN") == "hf_x=y"


def test_new_cloud_key_restarts_only_litellm(tmp_path: Path) -> None:
    env = {"LITELLM_MASTER_KEY": "sk-x", "HF_TOKEN": "hf_x"}
    _install(tmp_path, MagicMock(), installed=False, env=env)
    assert (tmp_path / "etc" / "vllm.env").read_text() == "HF_TOKEN=hf_x\n"
    assert "HF_TOKEN" not in (tmp_path / "etc" / "env").read_text()

    again = MagicMock()
    env = {**env, "OPENAI_API_KEY": "sk-o"}
    _install(tmp_path, again, installed=True, env=env)
    assert ["systemctl", "restart", "relaylm-litellm"] in _cmds(again)


def test_wait_stops_when_unit_restarts() -> None:
    restarts = iter([0, 1])
    with (
        patch.object(native.urllib.request, "urlopen", side_effect=OSError),
        patch.object(native, "_restarts", side_effect=lambda _u: next(restarts)),
        patch.object(native.subprocess, "run", return_value=MagicMock(returncode=1)),
        patch.object(native.time, "sleep") as sleep,
    ):
        assert native._wait("http://127.0.0.1:8000/v1/models", "u", 5) is False
    sleep.assert_not_called()


def test_a_failed_install_restarts_the_services_next_time(tmp_path: Path) -> None:
    _install(tmp_path, MagicMock(), installed=False)

    def fail(cmd: list[str]) -> None:
        if cmd[:2] == ["systemctl", "daemon-reload"]:
            raise native.subprocess.CalledProcessError(1, cmd, stderr="busy")

    env = {"LITELLM_MASTER_KEY": "sk-new"}
    with pytest.raises(RuntimeError, match="busy"):
        _install(tmp_path, MagicMock(side_effect=fail), installed=True, env=env)
    # The files are already as wanted, but the running services are not.
    again = MagicMock()
    _install(tmp_path, again, installed=True, env=env)
    assert ["systemctl", "restart", "relaylm-vllm", "relaylm-litellm"] in _cmds(again)
    last = MagicMock()
    _install(tmp_path, last, installed=True, env=env)
    assert not any(c[:2] == ["systemctl", "restart"] for c in _cmds(last))

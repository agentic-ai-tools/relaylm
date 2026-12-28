"""FS-012: the model cache belongs to the user, not to root."""

import json
import os
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from relaylm.container import runtime, vllm
from relaylm.models.registry import find

DONE = MagicMock(returncode=0, stdout="cid\n", stderr="")
SPEC = find("Qwen/Qwen3-4B")
assert SPEC


def _info(system: str = "Ubuntu 24.04", *options: str) -> MagicMock:
    listed = json.dumps(["name=seccomp,profile=builtin", *options])
    return MagicMock(returncode=0, stdout=f"{system}|{listed}\n", stderr="")


@pytest.fixture
def linux_user(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(runtime.sys, "platform", "linux")
    monkeypatch.setattr(os, "getuid", lambda: 4321, raising=False)
    monkeypatch.setattr(os, "getgid", lambda: 99, raising=False)
    monkeypatch.setattr(runtime, "is_wsl2", lambda: False)


# FS-012.6.1
@pytest.mark.parametrize(
    ("info", "wsl", "user"),
    [
        (_info(), False, "4321:99"),
        (_info(), True, "4321:99"),
        (_info("Docker Desktop"), True, "4321:99"),
        (_info("Docker Desktop"), False, None),
        (_info("Ubuntu 24.04", "name=rootless"), False, None),
        (_info("Ubuntu 24.04", "name=userns"), False, None),
    ],
)
def test_who_the_container_runs_as(
    linux_user: None,
    monkeypatch: pytest.MonkeyPatch,
    info: MagicMock,
    wsl: bool,
    user: str | None,
) -> None:
    monkeypatch.setattr(runtime, "is_wsl2", lambda: wsl)
    with patch.object(runtime, "_call", return_value=info):
        assert runtime.host_user("docker") == user


# FS-012.6.1
def test_nothing_is_asked_where_the_user_is_never_set(
    linux_user: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    with patch.object(runtime, "_call", side_effect=AssertionError):
        assert runtime.host_user("podman") is None
        assert runtime.host_user(runtime.PROCESS) is None
        monkeypatch.setattr(os, "getuid", lambda: 0, raising=False)
        assert runtime.host_user("docker") is None
        for platform in ("win32", "darwin"):
            monkeypatch.setattr(runtime.sys, "platform", platform)
            assert runtime.host_user("docker") is None


# FS-012.6.1
def test_an_unknown_engine_is_an_error_not_a_guess(linux_user: None) -> None:
    down = MagicMock(returncode=1, stdout="", stderr="Cannot connect")
    with patch.object(runtime, "_call", return_value=down):
        with pytest.raises(RuntimeError, match="Cannot connect"):
            runtime.host_user("docker")


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    monkeypatch.setattr(vllm.Path, "home", lambda: tmp_path)
    with patch.object(vllm, "ensure_network"):
        yield tmp_path


def _start(backend: str, user: str | None) -> list[list[str]]:
    """The container commands of one start."""
    with (
        patch.object(vllm, "host_user", return_value=user),
        patch("subprocess.run", return_value=DONE) as run,
    ):
        manager = vllm.VLLMManager("docker", backend=backend)  # type: ignore[arg-type]
        manager.start_container([SPEC], gpu=True, total_vram_gb=8, free_vram_gb=8)
    _start.env = run.call_args.kwargs["env"]  # type: ignore[attr-defined]
    return [c.args[0] for c in run.call_args_list]


# FS-012.6.2, FS-012.6.3
@pytest.mark.parametrize("backend", ["vllm", "llamacpp"])
def test_the_run_command(
    home: Path, monkeypatch: pytest.MonkeyPatch, backend: str
) -> None:
    _root_owns(monkeypatch)  # nothing; on Windows every file reports uid 0
    cache = home / ".cache" / "huggingface"
    (cmd,) = _start(backend, "4321:99")
    assert cache.is_dir()  # else Docker makes it, as root
    assert cmd[cmd.index("-v") + 1] == f"{cache}:/hf"
    assert cmd[cmd.index("--user") + 1] == "4321:99"
    assert "HOME=/tmp" in cmd and "USER=relaylm" in cmd
    env = _start.env  # type: ignore[attr-defined]
    # The Docker CLI finds its own settings through HOME.
    assert env.get("HOME") == os.environ.get("HOME")
    assert env["HF_HOME"] == "/hf"
    if backend == "llamacpp":
        assert env["LLAMA_CACHE"] == "/hf/llama.cpp"

    (cmd,) = _start(backend, None)
    assert "--user" not in cmd and "HOME=/tmp" not in cmd
    assert cmd[cmd.index("-v") + 1] == f"{cache}:/hf"


def _root_owns(monkeypatch: pytest.MonkeyPatch, *paths: Path) -> None:
    monkeypatch.setattr(runtime, "_is_roots", lambda p: Path(p) in paths)


# FS-012.6.3
def test_a_root_owned_cache_is_given_back_first(
    home: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    cache = home / ".cache" / "huggingface"
    blob = cache / "hub" / "blob"
    blob.parent.mkdir(parents=True)
    blob.touch()
    _root_owns(monkeypatch, blob)
    repair, run = _start("llamacpp", "4321:99")
    assert repair[:2] == ["docker", "run"] and "--rm" in repair
    assert repair[repair.index("--network") + 1] == "none"
    assert repair[repair.index("-v") + 1] == f"{cache}:/hf"
    assert repair[-5:] == [
        vllm.LLAMACPP_CUDA_IMAGE,
        "-hR",
        "--from=0",
        "4321:99",
        "/hf",
    ]
    assert "-d" in run
    assert "belonged to root" in capsys.readouterr().err
    # Without a user, root in the container is the user: nothing to repair.
    assert len(_start("llamacpp", None)) == 1


# FS-012.6.3
def test_a_cache_folder_docker_made_is_given_back_but_not_its_content(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (home / ".cache").mkdir()
    _root_owns(monkeypatch, home / ".cache")
    repair, _ = _start("llamacpp", "4321:99")
    assert repair[repair.index("-v") + 1] == f"{home / '.cache'}:/hf"
    assert repair[-4] == "-h"


# FS-012.6.3
def test_a_failed_repair_names_the_command(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache = home / ".cache" / "huggingface"
    cache.mkdir(parents=True)
    _root_owns(monkeypatch, cache)
    failed = MagicMock(returncode=1, stdout="", stderr="Read-only file system")
    with patch("subprocess.run", return_value=failed):
        with pytest.raises(RuntimeError, match="sudo chown") as error:
            runtime.own_cache("docker", "img", "4321:99", cache)
    assert "Read-only" in str(error.value) and str(cache) in str(error.value)

    blocked = home / "file"
    blocked.touch()
    with pytest.raises(RuntimeError, match="sudo chown"):
        runtime.own_cache("docker", "img", "4321:99", blocked / "huggingface")


# FS-012.6.4
def test_only_a_set_user_changes_the_signature() -> None:
    def signature(user: str | None) -> str:
        with patch.object(vllm, "host_user", return_value=user):
            return vllm.VLLMManager("docker")._signature([SPEC], True, None)

    assert signature("4321:99") != signature(None)
    assert signature("4321:99") != signature("1000:1000")


# FS-012.6.4
def test_the_question_says_why_a_root_server_is_replaced() -> None:
    with patch.object(vllm, "host_user", return_value="4321:99"):
        manager = vllm.VLLMManager("docker")
        old = manager._signature([SPEC], True, None, as_root=True)
        for signature, why in ((old, True), ("other", False)):
            asked = MagicMock(return_value=False)
            rows = [("c1", "running", signature)]
            with (
                patch.object(vllm, "list_managed_containers", return_value=rows),
                pytest.raises(RuntimeError, match="Refusing"),
            ):
                manager.reconcile(
                    [SPEC],
                    gpu=True,
                    total_vram_gb=8,
                    free_vram_gb=lambda: 8,
                    confirm=asked,
                )
            assert ("runs as root" in asked.call_args.args[0]) is why

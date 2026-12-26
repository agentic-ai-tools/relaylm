"""FS-011.3.12, FS-011.3.13: containers of another RelayLM install."""

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from typer.testing import CliRunner

from relaylm.cli.app import app
from relaylm.container import runtime, vllm
from relaylm.container.runtime import Foreign, foreign_containers
from relaylm.models.registry import find
from relaylm.router import litellm

from .test_cli_setup import _manager, _router, _run

runner = CliRunner()
THEIRS = Foreign(
    "f1", "true", "llama.cpp:x", "/home/someone/.cache/huggingface", (8000,)
)


@pytest.fixture(autouse=True)
def _me(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(runtime, "owner_id", lambda: "me")


def _docker(rows: list[str], binds: dict[str, str]) -> object:
    """A fake runtime: `ps` prints `rows`, `inspect` the mounts of an id."""

    def run(cmd: list[str], *_: object, **__: object) -> MagicMock:
        if cmd[1] == "ps":
            return MagicMock(returncode=0, stdout="\n".join(rows), stderr="")
        assert cmd[1] == "inspect", cmd  # nothing else may run
        return MagicMock(returncode=0, stdout=binds[cmd[-1]] + "\n", stderr="")

    return patch("subprocess.run", side_effect=run)


HOME_BIND = f'["{Path.home().as_posix()}/.cache/huggingface:/root/.cache/huggingface"]'
OTHER_BIND = '["/home/someone/.cache/huggingface:/root/.cache/huggingface"]'
PORT = "127.0.0.1:8000->8000/tcp"


# FS-011.6.7
@pytest.mark.parametrize(
    ("owner", "binds", "ours"),
    [
        ("me", OTHER_BIND, True),
        ("you", HOME_BIND, False),
        ("", HOME_BIND, True),  # from before the label
        ("", OTHER_BIND, False),
        ("", "null", True),  # no host path says nothing
    ],
)
def test_whose_container_it_is(owner: str, binds: str, ours: bool) -> None:
    row = f"c1|running|sig|true|{owner}|llama.cpp:x|{PORT}"
    with _docker([row], {"c1": binds}):  # type: ignore[attr-defined]
        mine = runtime.list_managed_containers("docker")
        theirs = foreign_containers("docker")
    assert [c[0] for c in mine] == (["c1"] if ours else [])
    assert [f.id for f in theirs] == ([] if ours else ["c1"])
    if theirs and not owner:
        assert theirs[0] == Foreign(
            "c1", "true", "llama.cpp:x", "/home/someone/.cache/huggingface", (8000,)
        )


def test_windows_paths_are_compared_without_case(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(runtime.Path, "home", lambda: Path(r"C:\Users\Me"))
    monkeypatch.setattr(runtime.os.path, "normcase", lambda p: p.lower())
    assert runtime._outside_home(r"c:\users\me\.cache\hf:/root/x") is None
    other = r"C:\Users\Mel\.cache:/root/x:ro"
    assert runtime._outside_home(other) == r"C:\Users\Mel\.cache"


def test_a_stopped_foreign_container_is_no_concern() -> None:
    row = f"c1|exited|sig|true|you|llama.cpp:x|{PORT}"
    with _docker([row], {}):  # type: ignore[attr-defined]
        assert foreign_containers("docker") == []
        assert runtime.list_managed_containers("docker") == []


def test_owner_id_is_made_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from relaylm.config import loader

    monkeypatch.setattr(loader, "CONFIG_DIR", tmp_path / "cfg")
    first = loader.owner_id()
    assert len(first) == 16 and loader.owner_id() == first
    assert (tmp_path / "cfg" / "owner-id").read_text().strip() == first


# FS-011.6.7
def test_setup_names_them_and_a_refusal_changes_nothing() -> None:
    manager, router = _manager(), _router()
    with patch("relaylm.container.runtime.foreign_containers", return_value=[THEIRS]):
        result, _ = _run([], manager, router=router, cmd=("setup",))
    assert result.exit_code == 1, result.output
    assert "llama.cpp:x" in result.output
    assert "/home/someone/.cache/huggingface" in result.output
    manager.reconcile.assert_not_called()
    router.reconcile.assert_not_called()


# FS-011.6.7
def test_setup_yes_replaces_them() -> None:
    manager, router = _manager(), _router()
    their_router = Foreign("r1", "router", "litellm:x", "", (4000,))
    found = [THEIRS, their_router]
    with patch("relaylm.container.runtime.foreign_containers", return_value=found):
        result, _ = _run([], manager, router=router)
    assert result.exit_code == 0, result.output
    assert (manager.replace, router.replace) == (["f1"], ["r1"])


def test_memory_of_a_server_to_replace_counts_as_free() -> None:
    spec = find("Qwen/Qwen3-8B")
    assert spec and spec.gguf
    m = vllm.VLLMManager("docker", backend="llamacpp")
    m.replace = ["f1"]
    args = ["--hf-file", spec.gguf_repo_file[1], "-c", "16384"]
    with (
        patch.object(m, "find_existing", return_value=[]),
        patch.object(vllm, "container_args", return_value=args),
    ):
        assert m.held_memory_gb(None, 8.0) == spec.gguf_runtime_gb(16384)


def test_replaced_only_after_the_download() -> None:
    spec = find("Qwen/Qwen3-8B")
    assert spec
    m = vllm.VLLMManager("docker", backend="llamacpp")
    m.replace = ["f1"]
    steps: list[str] = []
    with (
        patch.object(m, "find_existing", return_value=[]),
        patch.object(m, "ensure_image", side_effect=lambda **_: steps.append("image")),
        patch.object(m, "shutdown", side_effect=lambda c: steps.append(c)),
        patch.object(m, "start_container", return_value=("new", None)),
        patch.object(vllm, "check_foreign") as check,
    ):
        m.reconcile([spec], total_vram_gb=8, free_vram_gb=lambda: 8)
    assert steps == ["image", "f1"]
    check.assert_called_once()


# FS-011.6.7
def test_a_start_leaves_them_alone_and_names_the_holder() -> None:
    spec = find("Qwen/Qwen3-8B")
    assert spec
    m = vllm.VLLMManager("docker", backend="llamacpp", port=9000)
    with (
        patch.object(m, "find_existing", return_value=[]),
        patch.object(m, "shutdown") as shutdown,
        patch.object(m, "ensure_image") as image,
        patch.object(runtime, "foreign_containers", return_value=[THEIRS]),
        # Even on another port: both would answer to the router's one name.
        pytest.raises(RuntimeError, match="another RelayLM install.*llama.cpp:x"),
    ):
        m.reconcile([spec], total_vram_gb=8, free_vram_gb=lambda: 8)
    shutdown.assert_not_called()
    image.assert_not_called()


def test_a_router_minds_only_its_own_port() -> None:
    theirs = Foreign("r1", "router", "litellm:x", "/home/x/litellm.yml", (4000,))
    with patch.object(runtime, "foreign_containers", return_value=[theirs]):
        litellm.LiteLLMManager("docker", port=4001).check_port()
        with pytest.raises(RuntimeError, match="port 4000"):
            litellm.LiteLLMManager("docker", port=4000).check_port()
        mgr = litellm.LiteLLMManager("docker", port=4000)
        mgr.replace = ["r1"]
        mgr.check_port()


def test_stop_does_not_see_them() -> None:
    result = runner.invoke(app, ["stop"])
    assert result.exit_code == 0
    assert "Nothing" in result.output


# FS-011.6.4
def test_a_plan_over_the_runtimes_memory_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from relaylm.ami.backends import vllm as backend

    monkeypatch.setattr(backend, "_runtime", lambda: "docker")
    monkeypatch.setattr(backend, "_runtime_ram_gb", lambda: 8.0)
    b = backend.ContainerBackend("llamacpp")
    monkeypatch.setattr(b, "_download_problem", lambda spec: None)
    arch = MagicMock()
    arch.name = "Qwen/Qwen3-8B"
    plan = MagicMock(policy="ram-resident")
    plan.tier_gb.return_value = 20.0
    assert b.can_run(arch, plan) == (
        "docker gives containers 8 GB of RAM; this plan needs 20 GB"
    )
    plan.tier_gb.return_value = 6.0
    assert b.can_run(arch, plan) is None

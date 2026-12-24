import os
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from typer.testing import CliRunner

from relaylm import native
from relaylm.cli.app import app
from relaylm.cloud.env import cloud_env
from relaylm.container import runtime
from relaylm.netproxy import proxy_env, signature

PROXY = "http://proxy.corp:3128"


def test_no_proxy_set_means_nothing_added() -> None:
    assert proxy_env({"NO_PROXY": "corp.local"}) == {}
    assert signature({}) == ""


def test_proxy_passed_in_both_cases_with_loopback_bypassed() -> None:
    env = proxy_env(
        {"https_proxy": PROXY, "NO_PROXY": "corp.local,localhost"}, ["relaylm-vllm"]
    )
    assert env["HTTPS_PROXY"] == env["https_proxy"] == PROXY
    assert (
        env["NO_PROXY"]
        == env["no_proxy"]
        == ("corp.local,localhost,127.0.0.1,::1,relaylm-vllm")
    )
    assert "HTTP_PROXY" not in env


def test_signature_hides_the_proxy_url() -> None:
    tag = signature({"HTTPS_PROXY": "http://user:secret@proxy:3128"})
    assert tag.startswith("proxy=") and "secret" not in tag
    assert tag != signature({"HTTPS_PROXY": "http://other:3128"})


@pytest.fixture
def proxied(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("NO_PROXY", "no_proxy", "https_proxy"):
        monkeypatch.delenv(name, raising=False)  # restored after the test
    monkeypatch.setenv("HTTPS_PROXY", PROXY)  # after: Windows names ignore case


def test_cli_keeps_its_own_loopback_calls_off_the_proxy(proxied: None) -> None:
    CliRunner().invoke(app, ["cloud", "instructions"])
    assert "127.0.0.1" in os.environ["NO_PROXY"].split(",")
    assert os.environ["HTTPS_PROXY"] == PROXY  # internet calls still use it


def test_containers_get_the_proxy_and_reach_the_model_directly(
    proxied: None,
) -> None:
    done = MagicMock(returncode=0, stdout="cid\n", stderr="")
    with patch("subprocess.run", return_value=done) as run:
        runtime.run_container("docker", "img", env={"HF_TOKEN": "hf"})
    cmd = run.call_args.args[0]
    assert PROXY not in " ".join(cmd)  # values travel in the env, not argv
    names = [cmd[i + 1] for i, a in enumerate(cmd) if a == "-e"]
    assert {"HF_TOKEN", "HTTPS_PROXY", "https_proxy", "NO_PROXY"} <= set(names)
    sent = run.call_args.kwargs["env"]
    assert "relaylm-vllm" in sent["no_proxy"].split(",")


def test_app_reaches_the_loopback_proxy_directly(tmp_path: Path) -> None:
    env = cloud_env({"HTTPS_PROXY": PROXY, "AWS_PROFILE": "p"}, 1, home=tmp_path)
    assert "127.0.0.1" in env["NO_PROXY"].split(",")
    assert "HTTPS_PROXY" not in env  # the shell has it; never printed by `cloud env`
    assert "NO_PROXY" not in cloud_env({"AWS_PROFILE": "p"}, 1, home=tmp_path)


def _install(tmp_path: Path, environ: dict[str, str]) -> None:
    with (
        patch.dict(os.environ, environ),
        patch.object(native, "_ensure_user"),
        patch.object(native, "_installed", return_value=None),
        patch.object(native, "_run"),
        patch.object(native, "_wait", return_value=True),
        patch.object(native, "ETC", tmp_path / "etc"),
        patch.object(native, "UNIT_DIR", tmp_path / "units"),
        patch.object(native.shutil, "which", return_value=None),
    ):
        native.install(
            ["--model", "m"],
            {"model_list": []},
            {"LITELLM_MASTER_KEY": "sk-x"},
            bind="0.0.0.0",
            router_port=4000,
            vllm_port=8000,
            workers=1,
        )


def test_native_services_keep_the_proxy_across_a_plain_sudo_rerun(
    tmp_path: Path, proxied: None
) -> None:
    _install(tmp_path, {})
    for name in ("vllm.env", "env"):
        assert f"HTTPS_PROXY={PROXY}" in (tmp_path / "etc" / name).read_text()
    # sudo without --preserve-env drops the proxy: keep last time's.
    with patch.dict(os.environ):
        for name in ("HTTPS_PROXY", "NO_PROXY", "no_proxy"):
            os.environ.pop(name, None)
        _install(tmp_path, {})
    assert f"HTTPS_PROXY={PROXY}" in (tmp_path / "etc" / "env").read_text()


def test_containers_started_without_the_proxy_are_replaced(proxied: None) -> None:
    import yaml

    from relaylm.container import vllm
    from relaylm.models.registry import ModelSpec
    from relaylm.router import litellm

    spec = ModelSpec(
        name="Qwen/Qwen3-0.6B", params_b=0.6, hidden_size=1024, num_layers=28
    )
    m = vllm.VLLMManager(runtime="docker")
    with_proxy = m._signature([spec], True, None)
    with patch.dict(os.environ, {"HTTPS_PROXY": ""}):
        assert m._signature([spec], True, None) != with_proxy

    cfg = {"model_list": []}
    old = litellm.config_signature(
        yaml.safe_dump(cfg, sort_keys=True), litellm.ROUTER_IMAGE, 4000
    )
    done = MagicMock(returncode=0, stdout="new\n", stderr="")
    with (
        patch.object(
            litellm, "list_managed_containers", return_value=[("c", "running", old)]
        ),
        patch.object(litellm, "remove_container"),
        patch.object(litellm, "ensure_network"),
        patch("relaylm.container.runtime.image_exists", return_value=True),
        patch.object(litellm, "run_container", return_value=done),
    ):
        assert litellm.LiteLLMManager("docker").reconcile(cfg, {}) == ("new", False)

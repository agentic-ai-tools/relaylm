"""End-to-end: real OpenCode -> real LiteLLM router -> fake backends.

Checks that the OpenCode config autoconfig writes works with the installed
OpenCode, and that the router sends simple prompts to the local model and
complex ones to the cloud provider. Both upstreams are one stub container
(tests/e2e/stub_backend.py) whose reply names the backend it was reached as,
so no GPU or cloud key is needed.

Opt-in, needs docker and opencode on PATH:
    RELAYLM_E2E=1 pytest tests/e2e -v
"""

import json
import os
import shutil
import subprocess
import urllib.error
import urllib.request
from collections.abc import Iterator
from pathlib import Path

import pytest

from relaylm.agents import opencode as opencode_cfg
from relaylm.config.loader import load_config, save_config
from relaylm.container.runtime import ensure_network
from relaylm.providers.manager import ProviderManager
from relaylm.router import litellm
from relaylm.router.policy import DEFAULT_COMPLEX_KEYWORDS

pytestmark = [
    pytest.mark.e2e,
    pytest.mark.skipif(
        os.environ.get("RELAYLM_E2E") != "1", reason="set RELAYLM_E2E=1 to run"
    ),
]

RT = "docker"
PORT = 4011  # not the default 4000, so a real router's port stays free
NET = "relaylm-e2e"  # own network: a real vLLM on "relaylm" is never touched
STUB_IMAGE = "python:3.12-alpine"
STUB = Path(__file__).with_name("stub_backend.py")
CONTEXT = 16384
# A "simple" prompt longer than the local limit (~11k tokens).
LONG_SIMPLE = "Reply with the single word hello. " + "The sky is blue today. " * 3000

SIMPLE = "Reply with the single word hello."
# A keyword prompt takes the lowest tier that goes to the cloud (FS-001.3.5).
CLOUD_TIER = "MEDIUM"
CUSTOM_WORD = "flibbertigibbet"  # user-added keyword, not in the defaults
COMPLEX = (
    "Design a lock-free concurrent hash map in Rust. Prove step by step that "
    "every operation is linearizable, analyze the amortized time complexity "
    "of resizing, and compare the trade-offs against a sharded mutex design. "
    "Then write the full implementation with unit tests."
)


def _docker(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [RT, *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=600,
        check=False,
    )


@pytest.fixture(scope="module")
def router_key() -> Iterator[str]:
    if shutil.which(RT) is None or shutil.which("opencode") is None:
        pytest.skip("needs docker and opencode on PATH")
    mp = pytest.MonkeyPatch()
    mp.setattr(litellm, "NETWORK", NET)
    # Own label, so reconcile/remove never touch a real router container.
    mp.setattr(litellm, "_ROLE", "router-e2e")
    ensure_network(RT, NET)
    stub = _docker(
        "run", "-d", "--label", "relaylm.e2e=true",
        "--network", NET,
        "--network-alias", litellm.VLLM_ALIAS,
        "--network-alias", "relaylm-cloud-stub",
        "-v", f"{STUB}:/stub.py:ro",
        STUB_IMAGE, "python", "/stub.py",
    )  # fmt: skip
    assert stub.returncode == 0, stub.stderr
    stub_id = stub.stdout.strip()

    ProviderManager().add_provider(
        "openai",
        "sk-fake",
        base_url="http://relaylm-cloud-stub:8000/v1",
        model="stub-cloud",
    )
    config = load_config()
    config["routing"] = {"complex_keywords": [*DEFAULT_COMPLEX_KEYWORDS, CUSTOM_WORD]}
    save_config(config)
    # Same window setup gives a real local model, so OpenCode's own prompt
    # (~9k tokens) must still fit under the local limit.
    cfg, env = litellm.router_inputs("stub-local", load_config(), CONTEXT)
    mgr = litellm.LiteLLMManager(RT, port=PORT)
    try:
        cid, _ = mgr.reconcile(cfg, env)
        assert mgr.wait_until_ready(cid), _docker("logs", cid).stderr[-3000:]
        yield env["LITELLM_MASTER_KEY"]
    finally:
        if os.environ.get("RELAYLM_E2E_LOGS") == "1":
            for cid, *_ in mgr._existing():
                logs = _docker("logs", cid)
                print("\n--- router logs ---\n" + logs.stdout + logs.stderr)
        mgr.remove()
        # Later tests share this config: don't leave a cloud provider behind.
        ProviderManager().remove_provider("openai")
        _docker("rm", "-f", stub_id)
        _docker("network", "rm", NET)
        mp.undo()


def _opencode(prompt: str, key: str, workdir: Path) -> str:
    # The config `relaylm setup` writes, in a scratch XDG_CONFIG_HOME.
    xdg = workdir / "xdg"
    mp = pytest.MonkeyPatch()
    mp.setenv("XDG_CONFIG_HOME", str(xdg))
    try:
        written = opencode_cfg.apply(f"http://127.0.0.1:{PORT}/v1", key)
    finally:
        mp.undo()
    assert written.status == "written", written
    opencode = shutil.which("opencode")
    assert opencode is not None
    result = subprocess.run(
        [
            opencode,
            "run",
            "--standalone",
            "--archived",
            "--title",
            "relaylm-e2e",
            "-m",
            f"relaylm/{litellm.AUTO_MODEL}",
            prompt,
        ],  # fmt: skip
        cwd=workdir,
        env={**os.environ, "XDG_CONFIG_HOME": str(xdg)},
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=600,
        check=False,
    )
    return result.stdout + result.stderr


def test_router_rejects_requests_without_key(router_key: str) -> None:
    req = urllib.request.Request(
        f"http://127.0.0.1:{PORT}/v1/chat/completions",
        data=json.dumps(
            {
                "model": litellm.AUTO_MODEL,
                "messages": [{"role": "user", "content": "hi"}],
            }
        ).encode(),
        headers={"Content-Type": "application/json"},
    )
    with pytest.raises(urllib.error.HTTPError) as err:
        urllib.request.urlopen(req, timeout=30)
    assert err.value.code in (401, 403)


@pytest.mark.parametrize(
    ("prompt", "model_name", "tier"),
    [
        (SIMPLE, "hosted_vllm/stub-local", "SIMPLE"),
        (COMPLEX, "openai/stub-cloud", CLOUD_TIER),
    ],
)
def test_response_headers_show_route(
    router_key: str, prompt: str, model_name: str, tier: str
) -> None:
    # The setup guides tell users to read these headers; the body's "model"
    # field only echoes "relaylm-auto".
    req = urllib.request.Request(
        f"http://127.0.0.1:{PORT}/v1/chat/completions",
        data=json.dumps(
            {
                "model": litellm.AUTO_MODEL,
                "messages": [{"role": "user", "content": prompt}],
            }
        ).encode(),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {router_key}",
        },
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        assert resp.headers["x-litellm-model-name"] == model_name
        assert resp.headers["x-litellm-complexity-router-tier"] == tier


def test_anthropic_messages_endpoint_routes_and_reports(router_key: str) -> None:
    # Claude Code talks to /v1/messages; docs/setup-claude-code.md checks these.
    req = urllib.request.Request(
        f"http://127.0.0.1:{PORT}/v1/messages",
        data=json.dumps(
            {
                "model": litellm.AUTO_MODEL,
                "max_tokens": 50,
                "messages": [{"role": "user", "content": COMPLEX}],
            }
        ).encode(),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {router_key}",
            "anthropic-version": "2023-06-01",
        },
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        body = json.loads(resp.read())
        assert resp.headers["x-litellm-complexity-router-tier"] == CLOUD_TIER
        assert resp.headers["x-litellm-model-name"] == "openai/stub-cloud"
    assert "ROUTED-CLOUD" in json.dumps(body)


def test_simple_prompt_routes_local(router_key: str, tmp_path: Path) -> None:
    out = _opencode(SIMPLE, router_key, tmp_path)
    assert "ROUTED-LOCAL" in out, out[-3000:]
    assert "ROUTED-CLOUD" not in out, out[-3000:]


def test_complex_prompt_routes_cloud(router_key: str, tmp_path: Path) -> None:
    out = _opencode(COMPLEX, router_key, tmp_path)
    assert "ROUTED-CLOUD" in out, out[-3000:]


def test_user_configured_keyword_routes_cloud(router_key: str, tmp_path: Path) -> None:
    out = _opencode(f"Say the word {CUSTOM_WORD} back to me.", router_key, tmp_path)
    assert "ROUTED-CLOUD" in out, out[-3000:]


def _chat(key: str, model: str, content: str) -> urllib.request.Request:
    return urllib.request.Request(
        f"http://127.0.0.1:{PORT}/v1/chat/completions",
        data=json.dumps(
            {"model": model, "messages": [{"role": "user", "content": content}]}
        ).encode(),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
    )


def test_long_simple_prompt_overflows_to_cloud(router_key: str) -> None:
    with urllib.request.urlopen(
        _chat(router_key, litellm.AUTO_MODEL, LONG_SIMPLE), timeout=60
    ) as resp:
        body = resp.read().decode()
        assert resp.headers["x-litellm-model-name"] == "openai/stub-cloud"
    assert "ROUTED-CLOUD" in body


def test_long_prompt_to_local_is_refused(router_key: str) -> None:
    with pytest.raises(urllib.error.HTTPError) as err:
        urllib.request.urlopen(
            _chat(router_key, litellm.LOCAL_MODEL, LONG_SIMPLE), timeout=60
        )
    body = err.value.read().decode()
    assert err.value.code == 400, body
    assert "ROUTED-CLOUD" not in body

"""`relaylm cloud run` and `serve`: route an app's model calls per process.

Targets: `local` (the local model answers), `bedrock` (forwarded to AWS with
the developer's session, still through the proxy) and `direct` (no proxy, and
any RelayLM setting removed: exactly production). The variables live only in
the child's environment and no file is written (FR-009).
"""

import os
import shutil
import subprocess
import threading
from collections.abc import Mapping, Sequence
from typing import Any

from relaylm.cloud.env import cloud_env, strip_env
from relaylm.cloud.log import CallLog
from relaylm.cloud.proxy import Proxy
from relaylm.httpcheck import http_ok
from relaylm.sandbox_relay import wait

# The shared team server's router key, kept apart from this machine's own.
TEAM_KEY_SERVICE = "relaylm-team-server"


def router_target(config: Mapping[str, Any]) -> tuple[str, str]:
    """(router URL, API key) from RelayLM's config, or RuntimeError: the shared
    team server set by `cloud setup --server`, else this machine's router."""
    from relaylm.providers.keychain import get_key
    from relaylm.router.litellm import ROUTER_PORT, local_host, master_key

    if server := (config.get("cloud") or {}).get("server"):
        key = get_key(TEAM_KEY_SERVICE)
        if not key:
            raise RuntimeError(
                f"No API key is stored for the shared server {server}. "
                f"Run `relaylm cloud setup --server {server}` again."
            )
        return server, key
    router = config.get("router") or {}
    if router.get("type") != "litellm":
        raise RuntimeError(
            "The local cloud stack needs RelayLM's LiteLLM router. "
            "Run `relaylm cloud setup` first."
        )
    host = local_host(router.get("host", "127.0.0.1"))
    return f"http://{host}:{router.get('port', ROUTER_PORT)}", master_key()


def router_ready(url: str) -> bool:
    return http_ok(f"{url}/health/liveliness", timeout=3)


def server_url(url: str) -> str:
    """A router's base URL, given as setup prints it (often ending in /v1)."""
    return url.strip().rstrip("/").removesuffix("/v1")


def server_accepts(url: str, key: str) -> bool:
    """True when the router at `url` accepts `key` (a 401 says it doesn't)."""
    return http_ok(f"{url}/v1/models", timeout=10, key=key)


def make_proxy(
    config: Mapping[str, Any],
    target: str,
    port: int = 0,
    log: CallLog | None = None,
) -> Proxy:
    """The proxy for `local` or `bedrock`. RuntimeError when the target can't
    work (router down, no AWS session); OSError when `port` is taken."""
    if target == "bedrock":
        from relaylm.cloud.forward import Forwarder

        fwd = Forwarder.from_env(strip_env(os.environ))
        return Proxy(port=port, forwarder=fwd, log=log)
    url, key = router_target(config)
    if not router_ready(url):
        raise RuntimeError(
            f"RelayLM's router is not answering at {url}. "
            "Run `relaylm cloud setup` first."
        )
    return Proxy(url, key, port=port, log=log)


def _child(cmd: Sequence[str], env: Mapping[str, str]) -> int:
    # Windows looks for a bare name next to RelayLM's own python.exe before
    # PATH, so `python` would skip an active venv: find it on the child's PATH.
    argv = [shutil.which(cmd[0], path=env.get("PATH")) or cmd[0], *cmd[1:]]
    with subprocess.Popen(argv, env=dict(env)) as child:
        return wait(child)


def run(
    cmd: Sequence[str],
    config: Mapping[str, Any],
    *,
    target: str = "local",
    openai: bool = False,
    log: CallLog | None = None,
    sandbox: bool = False,
) -> int:
    """Run `cmd` on `target`, in the sandbox if asked; return its exit code.

    Raises RuntimeError when the target isn't ready, FileNotFoundError when
    `cmd` doesn't exist.
    """
    # Settings left in this shell by `cloud env` must not leak into any target.
    base = strip_env(os.environ)
    if target == "direct":
        if sandbox:
            raise RuntimeError(
                "--sandbox does not work with --target direct, which needs your "
                "AWS credentials inside."
            )
        return _child(cmd, base)
    if sandbox:
        from relaylm import sandbox as box

        proxy = make_proxy(config, target, log=log)
        return box.run(cmd, proxy, box.Options(), openai=openai)
    with make_proxy(config, target, log=log) as port:
        return _child(cmd, {**base, **cloud_env(base, port, openai=openai)})


def serve(proxy: Proxy) -> None:
    """Serve until interrupted (Ctrl-C)."""
    with proxy:
        try:
            threading.Event().wait()
        except KeyboardInterrupt:
            pass

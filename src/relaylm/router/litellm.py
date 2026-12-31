"""LiteLLM proxy as the prompt router: easy prompts stay local, hard ones go
to the first configured cloud provider. Stand-in until the Rust router ships.
"""

import hashlib
import json
import os
import secrets
import time
import urllib.error
import urllib.request
from collections.abc import Sequence
from typing import Any

import yaml

from relaylm import netproxy
from relaylm.ami.endpoints import InferenceEndpoint
from relaylm.config.loader import CONFIG_DIR, owner_id
from relaylm.container.runtime import (
    CONFIG_LABEL,
    MANAGED_LABEL,
    OWNER_LABEL,
    check_foreign,
    container_status,
    ensure_image,
    ensure_network,
    list_managed_containers,
    remove_container,
    run_container,
)
from relaylm.container.vllm import (
    CONTAINER_PORT,
    NETWORK,
    VLLM_ALIAS,
)
from relaylm.engines import PROCESS
from relaylm.httpcheck import http_ok
from relaylm.models.selector import resolve_specs
from relaylm.providers.keychain import get_key, store_key
from relaylm.providers.manager import DEFAULT_MODELS, DEFAULT_URLS
from relaylm.router.policy import TIERS, complex_keywords, resolve_local_tiers

ROUTERS = ("litellm", "none")
# Pinned: the auto-router config keys are still beta upstream (since v1.94).
ROUTER_IMAGE = "ghcr.io/berriai/litellm:v1.108.9"
ROUTER_PORT = 4000
AUTO_MODEL = "relaylm-auto"
LOCAL_MODEL = "local"
# The auto router's own name for the local server: only it overflows to the
# cloud, so a request for `local` never leaves the machine.
_LOCAL_AUTO = "local-auto"
# Room kept for the reply. Agents are told the same output limit.
OUTPUT_RESERVE_TOKENS = 4096


# shortcut: window assumed for a cloud model LiteLLM doesn't know (custom name
# or base URL); ask the provider's /models endpoint if users hit it.
DEFAULT_CLOUD_WINDOW = 128_000


def cloud_models(litellm_config: dict[str, Any]) -> list[str]:
    """Names of the cloud providers in a config from build_litellm_config."""
    ours = ("hosted_vllm/", "auto_router/")  # local servers and the auto router
    return [
        m["model_name"]
        for m in litellm_config["model_list"]
        if not m["litellm_params"]["model"].startswith(ours)
    ]


def cloud_window(base_url: str, key: str, names: list[str]) -> int:
    """Smallest input window among the cloud models, from the router's
    /model/info. Unknown models count as DEFAULT_CLOUD_WINDOW."""
    known: dict[str, int] = {}
    req = urllib.request.Request(
        f"{base_url.removesuffix('/v1')}/model/info",
        headers={"Authorization": f"Bearer {key}"},
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            for m in json.load(resp).get("data", []):
                window = (m.get("model_info") or {}).get("max_input_tokens")
                if isinstance(window, int) and window > 0:
                    known[m.get("model_name")] = window
    except (urllib.error.URLError, OSError, ValueError):
        pass
    return min(known.get(n, DEFAULT_CLOUD_WINDOW) for n in names)


def output_reserve(context_tokens: int) -> int:
    """Tokens kept for the reply: at most half, so a small context still
    takes a prompt."""
    return min(OUTPUT_RESERVE_TOKENS, context_tokens // 2)


def local_input_limit(context_tokens: int) -> int:
    # 10% margin: LiteLLM counts with its own tokenizer, not the model's.
    return int((context_tokens - output_reserve(context_tokens)) * 0.9)


CONFIG_FILE = CONFIG_DIR / "router" / "litellm.yml"
# Distinct value: VLLMManager.reconcile removes every relaylm.managed=true.
_ROLE = "router"
_MASTER_KEY_SERVICE = "relaylm-router"
CONTAINER_API_BASE = f"http://{VLLM_ALIAS}:{CONTAINER_PORT}/v1"
LOOPBACK = "127.0.0.1"


def num_workers(cpu_cores: int) -> int:
    """LiteLLM proxy workers: the proxy is light, leave CPU for tokenization."""
    return max(1, min(8, cpu_cores // 4))


def local_host(bind: str) -> str:
    """Where this machine reaches a server listening on `bind`."""
    if bind in ("0.0.0.0", "::", LOOPBACK):
        return LOOPBACK
    return f"[{bind}]" if ":" in bind else bind  # IPv6 needs brackets in a URL


def build_litellm_config(
    local_model: str,
    providers: dict[str, dict[str, Any]],
    order: list[str],
    keywords: list[str] | None = None,
    context_tokens: int | None = None,
    *,
    api_base: str = CONTAINER_API_BASE,
    team: bool = False,
    local_tiers: Sequence[str] = ("SIMPLE", "MEDIUM"),
    others: Sequence[InferenceEndpoint] = (),
    local_only: bool = False,
) -> dict[str, Any]:
    """LiteLLM proxy config. `providers` holds only those with a usable key.

    `others`: further local servers, each reachable by its model name
    (FS-010.3.8); the local model above is the primary one.

    `local_tiers` stay on the local model; the rest go to the first cloud
    provider (all tiers stay local without one).

    With `context_tokens` (the local server's window), prompts too long for
    it are refused before they reach it; `relaylm-auto` sends those to the
    cloud instead.

    `local_only`: `relaylm-auto` never uses a cloud model, not even as a
    fallback; those stay reachable by their own names (FS-013.3.44).
    """
    local: dict[str, Any] = {
        "litellm_params": {
            "model": f"hosted_vllm/{local_model}",
            "api_base": api_base,
        },
    }
    if context_tokens:
        local["model_info"] = {"max_input_tokens": local_input_limit(context_tokens)}
    model_list: list[dict[str, Any]] = [{"model_name": LOCAL_MODEL, **local}]
    clouds: list[str] = []
    for name in dict.fromkeys([*order, *providers]):
        cfg = providers.get(name)
        if cfg is None or name not in DEFAULT_MODELS:
            continue
        params = {
            "model": f"{name}/{cfg.get('model') or DEFAULT_MODELS[name]}",
            "api_key": f"os.environ/{name.upper()}_API_KEY",
        }
        base_url = cfg.get("base_url")
        if base_url and base_url != DEFAULT_URLS[name]:
            params["api_base"] = base_url
        model_list.append({"model_name": name, "litellm_params": params})
        clouds.append(name)
    for ep in others:
        taken = {m["model_name"] for m in model_list} | {_LOCAL_AUTO, AUTO_MODEL}
        if ep.model not in taken:
            other = {"model": f"hosted_vllm/{ep.model_id}", "api_base": ep.router_url}
            model_list.append({"model_name": ep.model, "litellm_params": other})

    if local_only:
        clouds = []
    cloud = clouds[0] if clouds else None
    easy = LOCAL_MODEL
    router_settings: dict[str, Any] = {}
    if context_tokens:
        router_settings["enable_pre_call_checks"] = True
        if clouds:
            easy = _LOCAL_AUTO
            model_list.append({"model_name": _LOCAL_AUTO, **local})
            router_settings["context_window_fallbacks"] = [{_LOCAL_AUTO: clouds}]
            # A dead local server must not break relaylm-auto (FS-010.3.9).
            router_settings["fallbacks"] = [{_LOCAL_AUTO: list(clouds)}]
    tiers = {t: cloud if cloud and t not in local_tiers else easy for t in TIERS}
    router_config: dict[str, Any] = {"tiers": tiers}
    lowest_cloud = next((t for t in TIERS if cloud and tiers[t] == cloud), None)
    if lowest_cloud and keywords:
        router_config["keyword_tier_rules"] = [
            {"tier": lowest_cloud, "keywords": keywords}
        ]
    model_list.append(
        {
            "model_name": AUTO_MODEL,
            "litellm_params": {
                "model": "auto_router/complexity_router",
                "complexity_router_config": router_config,
                "complexity_router_default_model": tiers["SIMPLE"],
            },
        }
    )
    litellm_settings: dict[str, Any] = {
        # Claude Code's /v1/messages would otherwise reach "openai" providers
        # via the Responses API, which OpenAI-compatible hosts (OpenRouter,
        # vLLM-style servers) may lack; chat completions works everywhere.
        "use_chat_completions_url_for_anthropic_messages": True,
    }
    if team:
        # Long generations wait behind a full batch on a shared server.
        litellm_settings["request_timeout"] = 600
    return {
        "model_list": model_list,
        **({"router_settings": router_settings} if router_settings else {}),
        # The router spends cloud credits, so other local users need the key.
        "general_settings": {"master_key": "os.environ/LITELLM_MASTER_KEY"},
        "litellm_settings": litellm_settings,
    }


def master_key() -> str:
    """The router's API key: created once, then kept in the keychain."""
    key = get_key(_MASTER_KEY_SERVICE)
    if key is None:
        key = "sk-" + secrets.token_urlsafe(24)  # LiteLLM wants the sk- prefix
        store_key(_MASTER_KEY_SERVICE, key)
    return key


def _usable_providers(config: dict[str, Any]) -> dict[str, tuple[dict[str, Any], str]]:
    """Enabled cloud providers that have a key in the keychain."""
    out: dict[str, tuple[dict[str, Any], str]] = {}
    for name, cfg in config.get("providers", {}).items():
        if not cfg.get("enabled", False) or name not in DEFAULT_MODELS:
            continue
        key = get_key(cfg.get("keychain_service", f"relaylm-{name}"))
        if key is not None:
            out[name] = (cfg, key)
    return out


def is_local_only(config: dict[str, Any]) -> bool:
    """Whether `relaylm-auto` must keep prompts on this machine. A value that is
    neither true nor false counts as true: a typo must not send prompts away."""
    return (config.get("routing") or {}).get("local_only", False) is not False


def auto_uses_cloud(litellm_config: dict[str, Any]) -> bool:
    """Whether `relaylm-auto` can send a prompt to a cloud model."""
    clouds = cloud_models(litellm_config)
    auto = next(
        m for m in litellm_config["model_list"] if m["model_name"] == AUTO_MODEL
    )
    tiers = auto["litellm_params"]["complexity_router_config"]["tiers"]
    fallbacks = litellm_config.get("router_settings", {}).get("fallbacks")
    return bool(clouds) and (
        bool(fallbacks) or not {*clouds}.isdisjoint(tiers.values())
    )


def has_cloud_provider(config: dict[str, Any]) -> bool:
    return bool(_usable_providers(config))


def router_inputs(
    local_model: str,
    config: dict[str, Any],
    context_tokens: int | None = None,
    *,
    api_base: str = CONTAINER_API_BASE,
    on_gpu: bool = True,
    predicted_tok_s: float | None = None,
    params_b: float | None = None,
    others: Sequence[InferenceEndpoint] = (),
) -> tuple[dict[str, Any], dict[str, str]]:
    """(litellm config, container env with API keys) from relaylm's config.

    `on_gpu`: whether the local model runs on a GPU; with its size it picks
    which complexity tiers stay local. `predicted_tok_s`, when known, picks
    them by size and speed instead.
    """
    usable: dict[str, dict[str, Any]] = {}
    env: dict[str, str] = {"LITELLM_MASTER_KEY": master_key()}
    for name, (cfg, key) in _usable_providers(config).items():
        usable[name] = cfg
        env[f"{name.upper()}_API_KEY"] = key
    order = config.get("fallback", {}).get("order", [])
    keywords = complex_keywords(config)
    if params_b is None:
        params_b = resolve_specs([local_model])[0].params_b
    cfg = build_litellm_config(
        local_model,
        usable,
        order,
        keywords,
        context_tokens,
        api_base=api_base,
        team=config.get("mode") == "team",
        local_tiers=resolve_local_tiers(config, params_b, on_gpu, predicted_tok_s),
        others=others,
        local_only=is_local_only(config),
    )
    return cfg, env


def routing_line(litellm_config: dict[str, Any]) -> str | None:
    """`Routing: ... local; ... -> <provider>` for setup output, or None
    without a cloud provider (everything is local then)."""
    clouds = cloud_models(litellm_config)
    if not clouds:
        return None
    if not auto_uses_cloud(litellm_config):
        return (
            f"Routing: {AUTO_MODEL} stays on this machine; {', '.join(clouds)} only "
            "for who asks for it by name"
        )
    auto = next(
        m for m in litellm_config["model_list"] if m["model_name"] == AUTO_MODEL
    )
    tiers = auto["litellm_params"]["complexity_router_config"]["tiers"]
    local = [t for t in TIERS if tiers[t] != clouds[0]]
    remote = [t for t in TIERS if tiers[t] == clouds[0]]
    parts = []
    if local:
        parts.append(f"{', '.join(local)} local")
    if remote:
        parts.append(f"{', '.join(remote)} -> {clouds[0]}")
    return "Routing: " + "; ".join(parts)


def config_signature(config_text: str, image: str, port: int) -> str:
    # Key values are passed via env and never hashed, like HF_TOKEN for vLLM.
    blob = f"{image}|{port}|{config_text}".encode()
    return hashlib.sha1(blob, usedforsecurity=False).hexdigest()[:12]


class LiteLLMManager:
    def __init__(
        self,
        runtime: str,
        port: int = ROUTER_PORT,
        host: str = LOOPBACK,
        workers: int | None = None,
    ):
        self.runtime = runtime
        self.port = port
        self.image = ROUTER_IMAGE
        self.host = host
        self.workers = workers
        # Containers of another install the user agreed to replace.
        self.replace: list[str] = []

    @property
    def endpoint_url(self) -> str:
        return f"http://{local_host(self.host)}:{self.port}/v1"

    def _existing(self) -> list[tuple[str, str, str]]:
        return list_managed_containers(self.runtime, label=f"{MANAGED_LABEL}={_ROLE}")

    def reconcile(
        self, litellm_config: dict[str, Any], env: dict[str, str]
    ) -> tuple[str, bool]:
        """Reuse a running router with the same config, else recreate it.

        Returns (container_id, reused).
        """
        text = yaml.safe_dump(litellm_config, sort_keys=True)
        extra_args = ["--config", "/app/config.yaml", "--port", str(ROUTER_PORT)]
        if self.workers:
            extra_args += ["--num_workers", str(self.workers)]
        sig_text = text
        if self.host != LOOPBACK or self.workers:
            # Only team mode adds these, so single-user signatures stay put.
            sig_text += f"|{self.host}|{self.workers}"
        if proxy := netproxy.signature(os.environ):
            sig_text += f"|{proxy}"  # only behind a proxy, so others stay put
        sig = config_signature(sig_text, self.image, self.port)
        CONFIG_FILE.parent.mkdir(parents=True, exist_ok=True)
        CONFIG_FILE.write_text(text, encoding="utf-8")

        if self.runtime == PROCESS:
            env = {**env, "PYTHONUTF8": "1"}  # it reads its own files as UTF-8
            extra_args = ["--config", str(CONFIG_FILE), "--host", self.host]
            extra_args += ["--port", str(self.port)]

        existing = self._existing()
        match = next(
            (cid for cid, st, s in existing if st == "running" and s == sig), None
        )
        if match is None:
            self.check_port()
            self.ensure_image()
        for cid in [*(cid for cid, _, _ in existing), *self.replace]:
            if cid != match:
                remove_container(self.runtime, cid)
        if match is not None:
            return match, True

        ensure_network(self.runtime, NETWORK)
        result = run_container(
            runtime=self.runtime,
            image=self.image,
            ports={self.port: ROUTER_PORT},
            volumes=[f"{CONFIG_FILE}:/app/config.yaml:ro"],
            env=env,
            extra_args=extra_args,
            labels={
                MANAGED_LABEL: _ROLE,
                CONFIG_LABEL: sig,
                OWNER_LABEL: owner_id(),
            },
            network=NETWORK,
            host=self.host,
        )
        if result.returncode != 0:
            raise RuntimeError(
                f"Failed to start router container: {result.stderr.strip()}"
            )
        return (result.stdout or "").strip(), False

    def check_port(self) -> None:
        """RuntimeError when another install holds the port. Call it before
        removing a running router, like `ensure_image`."""
        check_foreign(self.runtime, self.port, models=False, agreed=self.replace)

    def ensure_image(self) -> None:
        """Pull the router image if it is missing. Call it before removing a
        running router, so a failed download leaves that one running."""
        ensure_image(self.runtime, self.image)

    def remove(self) -> None:
        for cid in [*(cid for cid, _, _ in self._existing()), *self.replace]:
            remove_container(self.runtime, cid)

    def wait_until_ready(
        self, container_id: str, timeout: float = 180.0, poll_interval: float = 2.0
    ) -> bool:
        url = f"http://{local_host(self.host)}:{self.port}/health/liveliness"
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if http_ok(url):
                return True
            if container_status(self.runtime, container_id) in ("exited", "dead"):
                return False
            time.sleep(poll_interval)
        return False

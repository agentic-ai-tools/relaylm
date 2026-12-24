"""Add the RelayLM provider to OpenCode's global config."""

import json
import os
from pathlib import Path
from typing import Any

from relaylm.agents import jsonfile
from relaylm.models.selector import MIN_CONTEXT_TOKENS
from relaylm.router.litellm import AUTO_MODEL, LOCAL_MODEL, output_reserve
from relaylm.schemas.autoconfig import AgentConfigResult

NAME = "opencode"
PROVIDER = "relaylm"
DEFAULT_MODEL = f"{PROVIDER}/{AUTO_MODEL}"


def config_path() -> Path:
    """OpenCode reads ``~/.config/opencode`` on every OS, Windows included."""
    xdg = os.environ.get("XDG_CONFIG_HOME")
    base = (Path(xdg) if xdg else Path.home() / ".config") / "opencode"
    if not xdg:
        win_home = jsonfile.wsl_windows_home("opencode", ".config/opencode")
        if win_home is not None:
            base = win_home / ".config" / "opencode"
    for name in ("opencode.jsonc", "opencode.json"):
        if (base / name).exists():
            return base / name
    return base / "opencode.json"


LOCAL = f"{PROVIDER}/{LOCAL_MODEL}"


def provider_block(
    url: str,
    key: str,
    context: int = MIN_CONTEXT_TOKENS,
    auto_context: int = MIN_CONTEXT_TOKENS,
) -> dict[str, Any]:
    """Each model's window, so OpenCode compacts before it overflows: the
    local model's, and for auto the cloud's (it sends long prompts there)."""

    def limit(window: int) -> dict[str, int]:
        return {"context": window, "output": output_reserve(window)}

    return {
        "npm": "@ai-sdk/openai-compatible",
        "name": "RelayLM",
        "options": {"baseURL": url, "apiKey": key},
        "models": {
            AUTO_MODEL: {"name": "RelayLM auto", "limit": limit(auto_context)},
            LOCAL_MODEL: {"name": "RelayLM local", "limit": limit(context)},
        },
    }


def _ours(value: object) -> bool:
    return value is None or str(value).startswith(f"{PROVIDER}/")


def apply(
    url: str,
    key: str,
    set_default: bool = False,
    context: int = MIN_CONTEXT_TOKENS,
    auto_context: int = MIN_CONTEXT_TOKENS,
) -> AgentConfigResult:
    """Add the provider. Unless the user picked other models: default to auto
    when it can reach a cloud model (else local), and use local for titles."""
    path = config_path()
    data = jsonfile.read(path)
    block = provider_block(url, key, context, auto_context)
    wanted: dict[str, Any] = {"provider": {PROVIDER: block}}
    default = DEFAULT_MODEL if auto_context > context else LOCAL
    if set_default or _ours((data or {}).get("model")):
        wanted["model"] = DEFAULT_MODEL if set_default else default
    if _ours((data or {}).get("small_model")):
        wanted["small_model"] = LOCAL
    if data is None:
        return AgentConfigResult(
            agent=NAME,
            status="manual",
            path=path,
            snippet=json.dumps(wanted, indent=2),
        )
    new = {"$schema": "https://opencode.ai/config.json", **data}
    new["provider"] = {**data.get("provider", {}), **wanted["provider"]}
    for k in ("model", "small_model"):
        if k in wanted:
            new[k] = wanted[k]
    if new == data:
        return AgentConfigResult(agent=NAME, status="unchanged", path=path)
    saved = jsonfile.write(path, new, NAME)
    return AgentConfigResult(agent=NAME, status="written", path=path, backup=saved)


def remove(path: Path, backup: Path | None = None) -> None:
    """Undo ``apply`` and nothing else: what it set goes back to its value in
    `backup` (the file before RelayLM), else is deleted."""
    data = jsonfile.read(path)
    if not data:
        return
    old = (jsonfile.read(backup) if backup else None) or {}
    providers = data.get("provider", {})
    providers.pop(PROVIDER, None)
    if PROVIDER in old.get("provider", {}):
        providers[PROVIDER] = old["provider"][PROVIDER]
    for k in ("model", "small_model"):
        if k in data and _ours(data[k]):  # not one the user picked since
            if k in old:
                data[k] = old[k]
            else:
                del data[k]
    jsonfile.write(path, data, NAME)

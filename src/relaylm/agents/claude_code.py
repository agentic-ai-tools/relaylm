"""Point Claude Code's user settings at the RelayLM router (opt-in)."""

import json
from pathlib import Path

from relaylm.agents import jsonfile
from relaylm.router.litellm import AUTO_MODEL
from relaylm.schemas.autoconfig import AgentConfigResult

NAME = "claude-code"
MODEL_KEYS = (
    "ANTHROPIC_MODEL",
    "ANTHROPIC_DEFAULT_HAIKU_MODEL",
    "ANTHROPIC_DEFAULT_SONNET_MODEL",
    "ANTHROPIC_DEFAULT_OPUS_MODEL",
    "CLAUDE_CODE_SUBAGENT_MODEL",
)
ENV_KEYS = ("ANTHROPIC_BASE_URL", "ANTHROPIC_AUTH_TOKEN", *MODEL_KEYS)


def settings_path() -> Path:
    base = Path.home() / ".claude"
    win_home = jsonfile.wsl_windows_home("claude", ".claude")
    return (win_home / ".claude" if win_home else base) / "settings.json"


def env_block(url: str, key: str) -> dict[str, str]:
    """``url`` is the router's OpenAI URL; Claude Code wants it without /v1."""
    return {
        "ANTHROPIC_BASE_URL": url.removesuffix("/v1"),
        "ANTHROPIC_AUTH_TOKEN": key,
        **dict.fromkeys(MODEL_KEYS, AUTO_MODEL),
    }


def routed() -> bool:
    """Whether the settings still hold what `apply` wrote."""
    path = settings_path()
    if jsonfile.blocked(path):  # comments since: `apply` says what to paste
        return True
    env = (jsonfile.read(path) or {}).get("env") or {}
    return "ANTHROPIC_BASE_URL" in env and env.get("ANTHROPIC_MODEL") == AUTO_MODEL


def apply(url: str, key: str) -> AgentConfigResult:
    path = settings_path()
    data = jsonfile.read(path)
    env = env_block(url, key)
    if data is None:
        return AgentConfigResult(
            agent=NAME,
            status="manual",
            path=path,
            snippet=json.dumps({"env": env}, indent=2),
        )
    new = {**data, "env": {**data.get("env", {}), **env}}
    if new == data:
        return AgentConfigResult(agent=NAME, status="unchanged", path=path)
    saved = jsonfile.write(path, new, NAME)
    return AgentConfigResult(agent=NAME, status="written", path=path, backup=saved)


def remove(path: Path | None = None, backup: Path | None = None) -> bool:
    """Undo exactly RelayLM's env keys: back to their values in `backup` (the
    file before RelayLM), else deleted. True if the file changed."""
    path = path or settings_path()
    data = jsonfile.read(path)
    env = (data or {}).get("env", {})
    if data is None or not any(k in env for k in ENV_KEYS):
        return False
    old = ((jsonfile.read(backup) if backup else None) or {}).get("env", {})
    data["env"] = {k: v for k, v in env.items() if k not in ENV_KEYS}
    data["env"].update({k: old[k] for k in ENV_KEYS if k in old})
    jsonfile.write(path, data, NAME)
    return True

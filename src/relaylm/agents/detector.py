import copy
import functools
import os
import re
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

from relaylm.config.backup import create_backup
from relaylm.config.loader import load_config, save_config
from relaylm.platform import is_wsl2
from relaylm.schemas.autoconfig import (
    AgentConfigResult,
    AutoconfigResult,
    CodingAgent,
    ConfigBackup,
    ConfigChange,
    RevertResult,
)

# config.yml key: the `agents` section as the first autoconfig found it.
PRE_AUTOCONFIG = "pre_autoconfig"


def _wslpath_to_unix(win_path: str) -> Path | None:
    try:
        result = subprocess.run(
            ["wslpath", "-u", win_path],
            capture_output=True,
            text=True,
            timeout=2,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    converted = result.stdout.strip()
    return Path(converted) if converted else None


def _wslpath_to_windows(unix_path: str) -> str | None:
    try:
        result = subprocess.run(
            ["wslpath", "-w", unix_path],
            capture_output=True,
            text=True,
            timeout=2,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() or None


_VERSION_RE = re.compile(r"\d+\.\d+(?:\.\d+)?(?:[-+][\w.\-]+)?")


def _version_invocation(executable: str) -> list[str] | None:
    """Return argv for ``<executable> --version``.

    Windows batch shims (``.cmd``/``.bat``) can't be exec'd directly from
    inside WSL2; route them through ``cmd.exe`` with a translated Windows
    path. Returns ``None`` when no viable invocation could be built.
    """
    p = Path(executable)
    if is_wsl2() and p.suffix.lower() in {".cmd", ".bat"}:
        win_path = _wslpath_to_windows(executable)
        if win_path is None:
            return None
        return ["cmd.exe", "/c", win_path, "--version"]
    return [executable, "--version"]


@functools.lru_cache(maxsize=8)
def _executable_version(executable: str) -> str | None:
    argv = _version_invocation(executable)
    if argv is None:
        return None
    try:
        result = subprocess.run(
            argv,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    text = f"{result.stdout or ''} {result.stderr or ''}".strip()
    match = _VERSION_RE.search(text)
    return match.group(0) if match else None


@functools.lru_cache(maxsize=8)
def _windows_native_version(bin_name: str) -> str | None:
    """WSL2-only fallback: let Windows resolve ``bin_name`` via its own PATH
    and run ``--version`` through ``cmd.exe``. Catches native-installer
    placements that wouldn't appear under ``%APPDATA%\\npm``.
    """
    if not is_wsl2():
        return None
    try:
        result = subprocess.run(
            ["cmd.exe", "/c", f"{bin_name} --version"],
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    text = f"{result.stdout or ''} {result.stderr or ''}".strip()
    match = _VERSION_RE.search(text)
    return match.group(0) if match else None


def _agent_version(bin_name: str, install_path: str | None) -> str | None:
    if install_path:
        p = Path(install_path)
        if p.suffix.lower() in {".cmd", ".exe", ".bat", ""} and p.is_file():
            v = _executable_version(str(p))
            if v:
                return v
    found = shutil.which(bin_name)
    if found:
        v = _executable_version(found)
        if v:
            return v
    win_home = _wsl2_windows_home()
    if win_home is not None:
        npm_globals = win_home / "AppData" / "Roaming" / "npm"
        for cand in (npm_globals / f"{bin_name}.cmd", npm_globals / bin_name):
            if cand.is_file():
                v = _executable_version(str(cand))
                if v:
                    return v
    return _windows_native_version(bin_name)


def _wsl2_windows_home() -> Path | None:
    if not is_wsl2():
        return None
    win_userprofile = os.environ.get("USERPROFILE")
    if win_userprofile:
        path = _wslpath_to_unix(win_userprofile)
        if path is not None and path.exists():
            return path
    try:
        result = subprocess.run(
            ["cmd.exe", "/c", "echo %USERPROFILE%"],
            capture_output=True,
            text=True,
            timeout=2,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    win_path = result.stdout.strip()
    if not win_path:
        return None
    path = _wslpath_to_unix(win_path)
    if path is not None and path.exists():
        return path
    return None


def _detect_claude_code() -> CodingAgent:
    settings = Path.home() / ".claude" / "settings.json"
    if settings.exists():
        path = str(settings)
        return CodingAgent(
            name="claude-code",
            display_name="Claude Code",
            detected=True,
            detected_via="config",
            install_path=path,
            version=_agent_version("claude", path),
        )
    shim = shutil.which("claude")
    if shim:
        return CodingAgent(
            name="claude-code",
            display_name="Claude Code",
            detected=True,
            detected_via="path",
            install_path=shim,
            version=_agent_version("claude", shim),
        )
    win_home = _wsl2_windows_home()
    if win_home is not None:
        npm_globals = win_home / "AppData" / "Roaming" / "npm"
        for win_path in (
            win_home / ".claude" / "settings.json",
            npm_globals / "claude.cmd",
            npm_globals / "claude",
        ):
            if win_path.exists():
                path = str(win_path)
                return CodingAgent(
                    name="claude-code",
                    display_name="Claude Code",
                    detected=True,
                    detected_via="wsl-windows-host",
                    install_path=path,
                    version=_agent_version("claude", path),
                )
    return CodingAgent(
        name="claude-code",
        display_name="Claude Code",
        detected=False,
    )


_OPENCODE_CONFIG_NAMES = ("opencode.json", "opencode.jsonc")


def _opencode_config_candidates() -> list[Path]:
    home = Path.home()
    xdg_env = os.environ.get("XDG_CONFIG_HOME")
    # OpenCode uses ~/.config/opencode on every OS, Windows included.
    bases = [Path(xdg_env) if xdg_env else home / ".config"]
    if sys.platform == "win32":
        appdata_env = os.environ.get("APPDATA")
        bases.append(Path(appdata_env) if appdata_env else home / "AppData" / "Roaming")
    elif sys.platform == "darwin":
        bases.append(home / "Library" / "Application Support")
    return [b / "opencode" / name for b in bases for name in _OPENCODE_CONFIG_NAMES]


def _detect_opencode() -> CodingAgent:
    for candidate in _opencode_config_candidates():
        if candidate.exists():
            path = str(candidate)
            return CodingAgent(
                name="opencode",
                display_name="OpenCode",
                detected=True,
                detected_via="config",
                install_path=path,
                version=_agent_version("opencode", path),
            )
    shim = shutil.which("opencode")
    if shim:
        return CodingAgent(
            name="opencode",
            display_name="OpenCode",
            detected=True,
            detected_via="path",
            install_path=shim,
            version=_agent_version("opencode", shim),
        )
    win_home = _wsl2_windows_home()
    if win_home is not None:
        appdata = win_home / "AppData" / "Roaming"
        npm_globals = appdata / "npm"
        for win_path in (
            *(win_home / ".config" / "opencode" / n for n in _OPENCODE_CONFIG_NAMES),
            *(appdata / "opencode" / n for n in _OPENCODE_CONFIG_NAMES),
            npm_globals / "opencode.cmd",
            npm_globals / "opencode",
        ):
            if win_path.exists():
                path = str(win_path)
                return CodingAgent(
                    name="opencode",
                    display_name="OpenCode",
                    detected=True,
                    detected_via="wsl-windows-host",
                    install_path=path,
                    version=_agent_version("opencode", path),
                )
    return CodingAgent(
        name="opencode",
        display_name="OpenCode",
        detected=False,
    )


def detect_agents() -> list[CodingAgent]:
    return [_detect_opencode(), _detect_claude_code()]


def _build_changes(detected: list[CodingAgent], timestamp: str) -> list[ConfigChange]:
    changes: list[ConfigChange] = []
    for agent in detected:
        if not agent.detected:
            continue
        changes.append(
            ConfigChange(
                path=f"agents.{agent.name}",
                operation="added",
                value={
                    "detected": True,
                    "version": agent.version,
                    "install_path": agent.install_path,
                    "detected_via": agent.detected_via,
                    "configured_at": timestamp,
                },
            )
        )
    return changes


_AGENT_HELP_URLS = {
    "opencode": "https://opencode.ai",
    "claude-code": "https://docs.anthropic.com/en/docs/claude-code/overview",
}


def _agent_config_lines(results: list[AgentConfigResult]) -> str:
    names = {"opencode": "OpenCode", "claude-code": "Claude Code"}
    lines = []
    for r in results:
        name = names[r.agent]
        if r.status == "manual":
            lines.append(
                f"  {name}: {r.path} has comments, so RelayLM left it alone. "
                f"Add this to it:\n{r.snippet}"
            )
        elif r.status == "unchanged":
            lines.append(f"  {name}: already configured ({r.path})")
        elif r.agent == "opencode":
            lines.append(f"  {name}: added provider relaylm ({r.path})")
        else:
            lines.append(f"  {name}: routed through relaylm ({r.path})")
    return "\n".join(lines)


def _configure_agent_files(
    config: dict[str, Any],
    detected: list[CodingAgent],
    claude_code_flag: bool,
    set_default: bool,
    dry_run: bool,
) -> tuple[list[AgentConfigResult], list[str]]:
    """Write the router into agent config files; return results and, on dry
    run, the files that would be written instead."""
    from relaylm.agents import claude_code, opencode
    from relaylm.models.selector import MIN_CONTEXT_TOKENS
    from relaylm.router.litellm import local_host, master_key

    router = config.get("router", {})
    if router.get("type") != "litellm":
        return [], []
    host = local_host(router.get("host", "127.0.0.1"))
    url = f"http://{host}:{router.get('port', 4000)}/v1"
    want_opencode = any(a.name == "opencode" for a in detected)
    if dry_run:
        files = [str(opencode.config_path())] if want_opencode else []
        if claude_code_flag:
            files.append(str(claude_code.settings_path()))
        return [], files
    key = master_key()
    results = []
    if want_opencode:
        results.append(
            opencode.apply(
                url,
                key,
                set_default=set_default,
                context=router.get("context", MIN_CONTEXT_TOKENS),
                auto_context=router.get("auto_context", MIN_CONTEXT_TOKENS),
            )
        )
    if claude_code_flag:
        results.append(claude_code.apply(url, key))
    return results, []


def run_autoconfig(
    dry_run: bool = False, claude_code: bool = False, set_default: bool = False
) -> AutoconfigResult:
    """Detect supported coding agents, record them under ``agents.<name>`` in
    ``~/.config/relaylm/config.yml`` and, when the LiteLLM router is set up,
    add it to OpenCode's config (and Claude Code's with ``claude_code``).
    Re-running clobbers hand-edits to the ``agents`` keys; use
    ``relaylm autoconfig revert`` to restore the prior config.
    """
    agents = detect_agents()
    detected = [a for a in agents if a.detected]

    if not detected and not claude_code:
        summary = (
            "No supported coding agents detected.\n\nRelayLM currently supports:\n"
        )
        for a in agents:
            url = _AGENT_HELP_URLS.get(a.name, "")
            summary += f"  \u2022 {a.display_name}  \u2014  {url}\n"
        summary += (
            "\nInstall one of these agents and re-run `relaylm autoconfig`.\n"
            "No changes were made to your configuration."
        )
        return AutoconfigResult(agents=agents, summary=summary)

    timestamp = datetime.now().strftime("%Y%m%dT%H%M%S")
    changes = _build_changes(detected, timestamp)

    backup = None
    backup_path = None
    config = load_config()
    agent_results, would_write = _configure_agent_files(
        config, detected, claude_code, set_default, dry_run
    )
    if not dry_run:
        backup_path = create_backup()
        if backup_path:
            backup = ConfigBackup(
                file_path=backup_path,
                timestamp=timestamp,
                reason="autoconfig-pre-write",
            )

        # Autoconfig changes only `agents`; revert puts back the section as
        # the first run found it, leaving later edits (providers) alone.
        config.setdefault(
            PRE_AUTOCONFIG, {"agents": copy.deepcopy(config.get("agents"))}
        )
        agents_config = config.setdefault("agents", {})
        previous = dict(agents_config)
        for change in changes:
            name = change.path.split(".", 1)[1]
            # Merge: an agent not configured this run keeps its file and backup.
            agents_config[name] = {**(agents_config.get(name) or {}), **change.value}
        for r in agent_results:
            if r.status == "manual":
                continue
            entry = agents_config.setdefault(r.agent, {})
            old = previous.get(r.agent, {})
            entry["config_file"] = str(r.path)
            # Keep the first backup: it holds the file as it was before RelayLM.
            if old.get("config_file") == str(r.path) and "backup_file" in old:
                entry["backup_file"] = old["backup_file"]
            elif r.backup is not None:
                entry["backup_file"] = str(r.backup)
        save_config(config)

    detected_lines = "\n".join(
        f"  \u2705 {a.display_name}"
        + (f" ({a.version})" if a.version else "")
        + (f" \u2014  {a.install_path}" if a.install_path else "")
        for a in detected
    )
    change_lines = "\n".join(f"  + {c.path} = {c.value}" for c in changes)
    if would_write:
        change_lines += "\n" + "\n".join(
            f"  ~ {f} (route through relaylm)" for f in would_write
        )
    if agent_results:
        change_lines += "\n\nAgent config files:\n" + _agent_config_lines(agent_results)

    if dry_run:
        header = "Dry run \u2014 no changes applied."
        backup_line = (
            "\nA backup of ~/.config/relaylm/config.yml would be created "
            "before writing."
        )
        changes_label = "Changes that would be made to relaylm config:"
        footer = "\nRe-run without --dry-run to apply these changes."
    else:
        header = "Autoconfig complete."
        backup_line = (
            f"\nBackup saved: {backup_path}"
            if backup_path
            else "\nNo backup needed (new config created)."
        )
        changes_label = "Changes made to relaylm config:"
        footer = (
            "\nTo test:\n"
            "  relaylm providers list\n\n"
            "To revert:\n"
            "  relaylm autoconfig revert"
        )

    summary = (
        f"{header}\n\n"
        f"Detected agents:\n{detected_lines}\n\n"
        f"{changes_label}\n{change_lines}"
        f"{backup_line}\n"
        f"{footer}"
    )

    return AutoconfigResult(
        agents=agents,
        changes=changes,
        backup=backup,
        summary=summary,
    )


def revert_agent_files(agents: dict[str, Any]) -> dict[str, Any]:
    """Undo only what RelayLM wrote into each agent file: edits the developer
    made since are kept. Returns the entries whose file cannot be edited."""
    from relaylm.agents import claude_code, jsonfile, opencode

    skipped = {}
    for name, entry in agents.items():
        target = entry.get("config_file") if isinstance(entry, dict) else None
        if not target:
            continue
        if jsonfile.blocked(Path(target)):
            skipped[name] = entry
            continue
        saved = entry.get("backup_file")
        backup = Path(saved) if saved else None  # a missing file reads as {}
        if name == "opencode":
            opencode.remove(Path(target), backup)
        elif name == "claude-code":
            claude_code.remove(Path(target), backup)
    return skipped


def revert_autoconfig() -> RevertResult:
    from relaylm.agents.jsonfile import BY_HAND

    config = load_config()
    pre = config.get(PRE_AUTOCONFIG)
    if pre is None and not config.get("agents"):
        return RevertResult(
            success=False,
            message="No autoconfig backup found. Run `relaylm autoconfig` first.",
        )
    if skipped := revert_agent_files(config.get("agents") or {}):
        config["agents"] = skipped  # so the next revert tries these again
        save_config(config)
        files = ", ".join(e["config_file"] for e in skipped.values())
        return RevertResult(
            success=False,
            message=f"Could not edit {files}: {BY_HAND}, "
            "then run `relaylm autoconfig revert` again.",
        )
    config.pop(PRE_AUTOCONFIG, None)
    # Configs from before PRE_AUTOCONFIG existed: no agents section is the undo.
    previous = (pre or {}).get("agents")
    if previous:
        config["agents"] = previous
    else:
        config.pop("agents", None)
    save_config(config)
    return RevertResult(
        success=True,
        message="Agent settings restored to how they were before `relaylm autoconfig`.",
    )

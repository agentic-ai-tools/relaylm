"""Read, back up and write an agent's JSON config without losing data."""

import json
import os
import shutil
import stat
from datetime import datetime
from pathlib import Path
from typing import Any

from relaylm.config import backup
from relaylm.config.loader import load_config
from relaylm.schemas.autoconfig import AgentConfigResult


def has_comments(text: str) -> bool:
    """True if ``text`` has ``//`` or ``/* */`` comments outside strings."""
    in_str = escaped = False
    for i, ch in enumerate(text):
        if in_str:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_str = False
        elif ch == '"':
            in_str = True
        elif ch == "/" and text[i + 1 : i + 2] in ("/", "*"):
            return True
    return False


def read(path: Path) -> dict[str, Any] | None:
    """The file as a dict; {} if missing or empty; None if it is unsafe to
    rewrite (comments, trailing commas, not an object)."""
    if not path.exists():
        return {}
    text = path.read_text(encoding="utf-8")
    if not text.strip():
        return {}
    if has_comments(text):
        return None
    try:
        data = json.loads(text)
    except ValueError:
        return None
    return data if isinstance(data, dict) else None


def blocked(path: Path) -> bool:
    """True when `path` holds RelayLM settings that `read` finds unsafe to edit."""
    return read(path) is None and '"relaylm' in path.read_text(encoding="utf-8")


BY_HAND = (
    "it has comments, is not plain JSON or is read-only. Delete the settings "
    "that mention relaylm by hand (for Claude Code, also ANTHROPIC_BASE_URL and "
    "ANTHROPIC_AUTH_TOKEN)"
)


def write(path: Path, data: dict[str, Any], name: str) -> Path | None:
    """Back up ``path`` (if it exists), then write ``data`` atomically.
    Returns the backup path."""
    path = path.resolve()  # a link (dotfiles) stays one: write what it points to
    saved = None
    # The file holds the router key: keep its mode, owner-only when new.
    mode = stat.S_IMODE(path.stat().st_mode) if path.exists() else 0o600
    if path.exists():
        backup.BACKUP_DIR.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%dT%H%M%S")
        saved = backup._unique_path(backup.BACKUP_DIR / f"{name}-{ts}.json")
        shutil.copy2(path, saved)
        _prune(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, mode)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(json.dumps(data, indent=2) + "\n")
    os.chmod(tmp, mode)  # umask, or a tmp left by an earlier crash
    os.replace(tmp, path)
    return saved


def update(
    path: Path, old: dict[str, Any], new: dict[str, Any], name: str
) -> AgentConfigResult:
    """Write ``new`` unless the file, holding ``old``, already says so."""
    if new == old:
        return AgentConfigResult(agent=name, status="unchanged", path=path)
    saved = write(path, new, name)
    return AgentConfigResult(agent=name, status="written", path=path, backup=saved)


def _prune(name: str) -> None:
    """Keep the newest backups of ``name``, and the one revert restores from."""
    entry = (load_config().get("agents") or {}).get(name)
    first = entry.get("backup_file") if isinstance(entry, dict) else None
    old = sorted(backup.BACKUP_DIR.glob(f"{name}-*.json"))[: -backup.KEEP_BACKUPS]
    for path in old:
        if first is None or path != Path(first):
            path.unlink()


def wsl_windows_home(bin_name: str, config_dir: str) -> Path | None:
    """Under WSL2, the Windows home when only the Windows install of
    ``bin_name`` is present; else None. ``config_dir`` is relative to home."""
    # detector imports us
    from relaylm.agents.detector import _wsl2_windows_home, npm_shims

    found = shutil.which(bin_name)
    if (Path.home() / config_dir).exists() or (found and not found.startswith("/mnt/")):
        return None
    win_home = _wsl2_windows_home()
    if win_home is None:
        return None
    windows_install = (
        found
        or (win_home / config_dir).exists()
        or any(shim.exists() for shim in npm_shims(win_home, bin_name))
    )
    return win_home if windows_install else None

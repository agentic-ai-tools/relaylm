"""Read, back up and write an agent's JSON config without losing data."""

import json
import os
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

from relaylm.config import backup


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


def write(path: Path, data: dict[str, Any], name: str) -> Path | None:
    """Back up ``path`` (if it exists), then write ``data`` atomically.
    Returns the backup path."""
    saved = None
    if path.exists():
        backup.BACKUP_DIR.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%dT%H%M%S")
        saved = backup._unique_path(backup.BACKUP_DIR / f"{name}-{ts}.json")
        shutil.copy2(path, saved)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return saved


def wsl_windows_home(bin_name: str, config_dir: str) -> Path | None:
    """Under WSL2, the Windows home when only the Windows install of
    ``bin_name`` is present; else None. ``config_dir`` is relative to home."""
    from relaylm.agents.detector import _wsl2_windows_home  # detector imports us

    found = shutil.which(bin_name)
    if (Path.home() / config_dir).exists() or (found and not found.startswith("/mnt/")):
        return None
    win_home = _wsl2_windows_home()
    if win_home is None:
        return None
    npm = win_home / "AppData" / "Roaming" / "npm"
    windows_install = (
        found
        or (win_home / config_dir).exists()
        or (npm / f"{bin_name}.cmd").exists()
        or (npm / bin_name).exists()
    )
    return win_home if windows_install else None

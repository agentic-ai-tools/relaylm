import os
import secrets
from pathlib import Path
from typing import Any

import yaml

CONFIG_DIR = Path.home() / ".config" / "relaylm"
CONFIG_PATH = CONFIG_DIR / "config.yml"


def get_config_path() -> Path:
    return CONFIG_PATH


def load_config() -> dict[str, Any]:
    if not CONFIG_PATH.exists():
        return {}
    with open(CONFIG_PATH, encoding="utf-8") as f:
        try:
            result = yaml.safe_load(f)
        except (yaml.YAMLError, UnicodeDecodeError) as exc:
            mark = getattr(exc, "problem_mark", None)
            where = f" (line {mark.line + 1})" if mark else ""
            # Every command reads this file first, and none can go on without it.
            raise SystemExit(
                f"Error: {CONFIG_PATH} is not valid YAML{where}. Fix it by hand, "
                f"or copy back a backup from {CONFIG_DIR / 'backups'}."
            ) from exc
        return result if isinstance(result, dict) else {}


def save_config(config: dict[str, Any]) -> None:
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    # Write then rename, so a crash never leaves a half-written config.
    tmp = CONFIG_PATH.with_suffix(".yml.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        yaml.dump(config, f, default_flow_style=False)
    os.replace(tmp, CONFIG_PATH)


def owner_id() -> str:
    """This install's id, made once: it marks the containers that are ours
    where several installs share one container runtime (FS-011.3.12)."""
    path = CONFIG_DIR / "owner-id"
    try:
        if made := path.read_text(encoding="utf-8").strip():
            return made
    except OSError:
        pass
    new = secrets.token_hex(8)
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    path.write_text(new + "\n", encoding="utf-8")
    return new

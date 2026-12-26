import contextlib
import os
import stat
import sys
from pathlib import Path

try:
    import keyring as _keyring_module
except ImportError:
    _keyring_module = None  # type: ignore[assignment]

KEYCHAIN_FALLBACK_DIR = Path.home() / ".config" / "relaylm" / "secrets"


def _ensure_fallback_dir() -> None:
    KEYCHAIN_FALLBACK_DIR.mkdir(parents=True, exist_ok=True)
    os.chmod(KEYCHAIN_FALLBACK_DIR, stat.S_IRUSR | stat.S_IWUSR | stat.S_IXUSR)


DOCS_URL = (
    "https://github.com/agentic-ai-tools/relaylm/blob/main/docs/guide.md"
    "#managing-secrets"
)


def _to_keyring(service: str, key: str) -> bool:
    """True once the system credential manager holds `key`."""
    if _keyring_module is None:
        return False
    try:
        _keyring_module.set_password(service, "api_key", key)
        return bool(_keyring_module.get_password(service, "api_key") == key)
    except Exception:
        return False


def store_key(service: str, key: str) -> None:
    """Keep `key` in the system credential manager, or else in an owner-only
    file; `plaintext_warning` tells the developer about the file. RuntimeError
    when the manager keeps an older key, which `get_key` would go on using."""
    key_path = KEYCHAIN_FALLBACK_DIR / service
    if _to_keyring(service, key):
        key_path.unlink(missing_ok=True)  # an older plaintext copy
        return
    if _keyring_module is not None:
        with contextlib.suppress(Exception):
            _keyring_module.delete_password(service, "api_key")
        old = None
        with contextlib.suppress(Exception):
            old = _keyring_module.get_password(service, "api_key")
        if old is not None and old != key:
            raise RuntimeError(
                f"The system credential manager kept the old key for {service}. "
                "Unlock it, or delete that entry there, and try again."
            )
    _ensure_fallback_dir()
    # Create owner-only from the start (no world-readable window).
    fd = os.open(key_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(key)
    os.chmod(key_path, stat.S_IRUSR | stat.S_IWUSR)  # file may predate this code


def plaintext_keys() -> list[Path]:
    if not KEYCHAIN_FALLBACK_DIR.is_dir():
        return []
    return sorted(p for p in KEYCHAIN_FALLBACK_DIR.iterdir() if p.is_file())


def migrate() -> list[str]:
    """Move plaintext keys into the credential manager where it works now."""
    moved = []
    for path in plaintext_keys():
        if _to_keyring(path.name, path.read_text(encoding="utf-8").strip()):
            path.unlink()
            moved.append(path.name)
    return moved


def _fix() -> str:
    from relaylm.platform import is_wsl2

    if sys.platform == "darwin" or sys.platform == "win32":
        return "The system keychain refused them: check that it is unlocked."
    if is_wsl2():
        return (
            "WSL2 has no credential manager by default: set up a Secret "
            "Service keyring, or keep coding agents away from these files."
        )
    return (
        "Install and unlock a Secret Service keyring (GNOME Keyring or "
        "KWallet), or keep coding agents away from these files."
    )


def plaintext_warning() -> str | None:
    """A warning naming the keys kept in plain text, or None if there are none."""
    paths = plaintext_keys()
    if not paths:
        return None
    files = "".join(f"\n  {p}" for p in paths)
    return (
        "WARNING: these API keys are stored in plain text. Any program that "
        f"runs as you can read them, including coding agents:{files}\n"
        f"{_fix()} RelayLM moves them into the credential manager once one "
        f"works. Best practices: {DOCS_URL}"
    )


def get_key(service: str) -> str | None:
    if _keyring_module is not None:
        try:
            result = _keyring_module.get_password(service, "api_key")
            if result is not None:
                return result
        except Exception:
            pass
    key_path = KEYCHAIN_FALLBACK_DIR / service
    if key_path.exists():
        return key_path.read_text(encoding="utf-8").strip()
    return None


def delete_key(service: str) -> None:
    """Delete `key` from both places; RuntimeError when the manager keeps it."""
    if _keyring_module is not None:
        try:
            _keyring_module.delete_password(service, "api_key")
        except Exception:
            pass
    (KEYCHAIN_FALLBACK_DIR / service).unlink(missing_ok=True)
    if get_key(service) is not None:
        raise RuntimeError(
            f"The system credential manager kept the key for {service}. "
            "Unlock it, or delete that entry there, and try again."
        )

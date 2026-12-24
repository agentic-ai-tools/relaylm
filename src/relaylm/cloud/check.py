"""`relaylm cloud check`: find RelayLM settings in files that would ship.

Production never uses RelayLM, so a committed RelayLM endpoint, placeholder
key or marker is a bug (FR-009c). The rules match what `cloud env` prints,
in the forms it is usually pasted as: .env, export, YAML, JSON, Dockerfile
ENV, PowerShell.
"""

import os
import re
import subprocess
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

from relaylm.cloud.env import ENDPOINTS, KEY_PREFIX, MARKER

_ENDPOINT = re.compile(
    rf"({'|'.join(ENDPOINTS)})"
    r"[\"']?\s*(?:[:=]\s*)?[\"']?https?://(?:127\.\d|localhost\b|\[::1\])"
)
_MARKER = re.compile(rf"\b{MARKER}\b")
_SKIP_DIRS = {".git", ".venv", "venv", "node_modules", "__pycache__", ".tox", "dist"}
_MAX_BYTES = 5 * 1024 * 1024


@dataclass(frozen=True)
class Hit:
    path: Path
    line: int
    reason: str


def _line_reasons(text: str) -> Iterator[str]:
    if KEY_PREFIX in text:
        yield "RelayLM placeholder key"
    if match := _ENDPOINT.search(text):
        yield f"{match.group(1)} points at a loopback address (RelayLM)"
    if _MARKER.search(text):
        yield f"RelayLM marker variable {MARKER}"


def _files(root: Path) -> Iterator[Path]:
    """Tracked files in a git work tree; every file otherwise, minus vendored dirs."""
    try:
        out = subprocess.run(
            ["git", "-C", str(root), "ls-files", "-z"],
            capture_output=True,
            check=True,
        ).stdout
        names = [n for n in out.decode().split("\0") if n]
        yield from (root / n for n in names)
        return
    except (OSError, subprocess.CalledProcessError):
        pass
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in _SKIP_DIRS]
        yield from (Path(dirpath) / f for f in filenames)


def _scan_file(path: Path) -> Iterator[Hit]:
    try:
        if path.stat().st_size > _MAX_BYTES:
            return
        data = path.read_bytes()
    except OSError:
        return  # deleted from the work tree, unreadable: nothing that can ship
    if b"\0" in data[:8192]:
        return  # binary
    for number, text in enumerate(data.decode(errors="replace").splitlines(), 1):
        for reason in _line_reasons(text):
            yield Hit(path, number, reason)


def scan(paths: Iterable[Path]) -> list[Hit]:
    """Every RelayLM setting in `paths` (files as given, directories walked)."""
    hits: list[Hit] = []
    for path in paths:
        files = _files(path) if path.is_dir() else [path]
        for file in files:
            hits.extend(_scan_file(file))
    return hits

"""The model servers RelayLM started, as the router needs them (FS-010).

Imports no backend and no router: both sides depend on this module only."""

import json
import os
import tempfile
import urllib.request
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from relaylm import process
from relaylm.config.loader import CONFIG_DIR
from relaylm.httpcheck import UNANSWERED


@dataclass(frozen=True)
class InferenceEndpoint:
    backend: str
    model: str  # the name RelayLM knows the model by
    model_id: str  # the first id the server lists at /v1/models
    host_url: str  # the OpenAI URL as this machine reaches it
    router_url: str | None  # as the router reaches it; None: it cannot
    context: int | None
    params_b: float | None
    started_at: float
    pid: int | None = None
    container_id: str | None = None  # only a container fit --start created
    runtime: str | None = None  # the program running that container
    pid_started: int | None = None  # when `pid` was created; Windows only


def _file() -> Path:
    return CONFIG_DIR / "endpoints.json"


def load() -> list[InferenceEndpoint]:
    """The registry; unreadable or malformed reads as empty."""
    try:
        return [
            InferenceEndpoint(**r)
            for r in json.loads(_file().read_text(encoding="utf-8"))
        ]
    except (OSError, ValueError, TypeError):
        return []


def _record(ep: InferenceEndpoint) -> dict[str, Any]:
    record = asdict(ep)
    if ep.pid_started is None:
        del record["pid_started"]  # an older version would reject the registry
    return record


def _save(records: Iterable[InferenceEndpoint]) -> None:
    path = _file()
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump([_record(r) for r in records], f, indent=2)
        os.replace(tmp, path)
    except BaseException:
        os.unlink(tmp)
        raise


def register(ep: InferenceEndpoint) -> None:
    """Store `ep`, replacing any record at the same URL."""
    _save([*(r for r in load() if r.host_url != ep.host_url), ep])


def unregister(gone: Iterable[InferenceEndpoint]) -> None:
    urls = {g.host_url for g in gone}
    _save(r for r in load() if r.host_url not in urls)


def served_id(url: str) -> str | None:
    """The first model id an OpenAI URL lists, or None when it does not answer."""
    try:
        with urllib.request.urlopen(f"{url}/models", timeout=5) as resp:
            return str(json.load(resp)["data"][0]["id"])
    except (*UNANSWERED, LookupError, TypeError):
        return None


def live(
    records: Iterable[InferenceEndpoint], pid_ok: Callable[[int], bool]
) -> tuple[list[InferenceEndpoint], list[InferenceEndpoint]]:
    """(records still serving their model, the rest); a record with a pid also
    needs that process to still be its server, so a recycled pid is never ours:
    by its creation time where there is one, else as `pid_ok` says."""

    def same(r: InferenceEndpoint) -> bool:
        if r.pid is None:
            return True
        if r.pid_started is not None:
            return process.started_at(r.pid) == r.pid_started
        return pid_ok(r.pid)

    kept: list[InferenceEndpoint] = []
    dropped: list[InferenceEndpoint] = []
    for r in records:
        up = served_id(r.host_url) == r.model_id and same(r)
        (kept if up else dropped).append(r)
    return kept, dropped


def primary(records: Iterable[InferenceEndpoint]) -> InferenceEndpoint:
    """The most recently started endpoint: it serves `local` (FS-010.3.8)."""
    return max(records, key=lambda r: r.started_at)

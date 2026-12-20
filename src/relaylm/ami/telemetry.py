"""What plans achieved on this machine: a local JSON-lines log, never sent.

Each line holds the hardware key, model, backend, policy, context, speeds,
how the tokens were counted, and outcome. No prompt or reply text is ever
recorded.
"""

import contextlib
import json
import os
import statistics
import sys
from collections.abc import Iterable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from relaylm.ami.analyzer import ModelArchitecture
from relaylm.ami.estimator import ESTIMATOR_VERSION, Calibration
from relaylm.ami.planner import Plan
from relaylm.ami.profiler import MemoryTopology
from relaylm.config.loader import CONFIG_DIR

SCHEMA = 1
LOG = "telemetry.jsonl"
MAX_BYTES = 10 * 1024 * 1024
_FIELDS = (
    "hardware", "model", "backend", "policy", "context",
    "decode_tps", "ttft_s", "outcome", "token_source", "completion_tokens",
)  # fmt: skip
# Written only when known: what was predicted, and the backend's own timings.
_OPTIONAL = (
    "predicted_tps", "modeled_io_s", "active_params_b", "estimator_version",
    "io_s_per_token", "compute_s_per_token",
)  # fmt: skip
# Speeds from counted tokens; others (and old lines) counted stream events.
_EXACT = ("server_timings", "usage")


def _exact_first(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The events with exact token counts when there are any, else all."""
    return [e for e in events if e.get("token_source") in _EXACT] or events


def model_id(name: str | None) -> str | None:
    """A local model's folder or file name, never its path (which names the user)."""
    if name and Path(name).expanduser().exists():
        return Path(name).expanduser().name
    return name


def record(event: Mapping[str, Any]) -> None:
    """Append one event; a failed write warns once and never stops a start."""
    doc = {
        "schema": SCHEMA,
        "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
        **{k: event.get(k) for k in _FIELDS},
        "model": model_id(event.get("model")),
        # No backend reports peak memory yet.
        "peak_ram_gb": event.get("peak_ram_gb"),
        "peak_vram_gb": event.get("peak_vram_gb"),
        **{k: event[k] for k in _OPTIONAL if event.get(k) is not None},
    }
    line = (json.dumps(doc) + "\n").encode()
    path = CONFIG_DIR / LOG
    try:
        CONFIG_DIR.mkdir(parents=True, exist_ok=True)
        if path.exists() and path.stat().st_size + len(line) > MAX_BYTES:
            os.replace(path, CONFIG_DIR / f"{LOG}.1")
        fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
        with os.fdopen(fd, "ab") as f:
            f.write(line)
    except OSError as exc:
        print(f"Warning: telemetry not saved ({exc})", file=sys.stderr)


def clear() -> None:
    for name in (LOG, f"{LOG}.1"):
        with contextlib.suppress(FileNotFoundError):
            (CONFIG_DIR / name).unlink()


def _events() -> list[dict[str, Any]]:
    try:
        lines = (CONFIG_DIR / LOG).read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    events = []
    for line in lines:
        with contextlib.suppress(ValueError):
            if isinstance(doc := json.loads(line), dict):
                events.append(doc)
    return events


def latest_speed(
    models: Iterable[str], hardware: str, backend: str, policy: str
) -> float | None:
    """The newest `ok` decode speed of any of `models` run on this hardware
    by `backend` with `policy`, exact counts first; bench events (no backend)
    never match."""
    names = {model_id(m) for m in models}
    matches = [
        e
        for e in _events()
        if e.get("outcome") == "ok"
        and e.get("hardware") == hardware
        and e.get("model") in names
        and e.get("backend") == backend
        and e.get("policy") == policy
        and isinstance(e.get("decode_tps"), int | float)
    ]
    return float(_exact_first(matches)[-1]["decode_tps"]) if matches else None


class TelemetryHistory:
    """Measured speeds for `estimate`; `backend=None` matches any backend."""

    def __init__(self, backend: str | None = None) -> None:
        self.backend = backend
        self._events: list[dict[str, Any]] | None = None

    def _ok(self) -> list[dict[str, Any]]:
        if self._events is None:  # read once: fit looks up every catalog row
            self._events = [e for e in _events() if e.get("outcome") == "ok"]
        return self._events

    def lookup(
        self, arch: ModelArchitecture, plan: Plan, topology: MemoryTopology
    ) -> float | None:
        want: dict[str, Any] = {
            "hardware": topology.key,
            "model": model_id(arch.name),
            "policy": plan.policy,
            "context": plan.context,
        }
        if self.backend is not None:
            want["backend"] = self.backend
        matches = [
            e
            for e in self._ok()
            if all(e.get(k) == v for k, v in want.items())
            and isinstance(e.get("decode_tps"), int | float)
        ]
        speeds = [e["decode_tps"] for e in _exact_first(matches)]
        return float(statistics.median(speeds[-5:])) if speeds else None

    def calibration(self, plan: Plan, topology: MemoryTopology) -> Calibration | None:
        """Corrections from this hardware's last 5 runs of the policy, any model
        (FS-007.3.15); None without one."""
        want = {
            "hardware": topology.key,
            "policy": plan.policy,
            "estimator_version": ESTIMATOR_VERSION,
        }
        if self.backend is not None:
            want["backend"] = self.backend
        runs = _exact_first(
            [e for e in self._ok() if all(e.get(k) == v for k, v in want.items())]
        )[-5:]

        def median(num: str, den: str) -> float | None:
            ratios = [
                e[num] / e[den]
                for e in runs
                if _number(e.get(num)) and _number(e.get(den)) and e[den] > 0
            ]
            return float(statistics.median(ratios)) if ratios else None

        io_scale = median("io_s_per_token", "modeled_io_s")
        compute = median("compute_s_per_token", "active_params_b")
        # 0 is a measurement (no disk wait), not a missing one.
        if io_scale is not None or compute is not None:
            return Calibration(io_scale=io_scale, compute_s_per_b=compute)
        ratios = [
            e["decode_tps"] / (sum(p) / 2)
            for e in runs
            if _number(e.get("decode_tps"))
            and isinstance(p := e.get("predicted_tps"), list)
            and len(p) == 2
            and all(map(_number, p))
            and sum(p) > 0
        ]
        ratio = float(statistics.median(ratios)) if ratios else None
        return Calibration(ratio=ratio) if ratio else None


def _number(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool)

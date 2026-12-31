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
from collections.abc import Callable, Collection, Iterable, Mapping
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from relaylm.ami.analyzer import ModelArchitecture
from relaylm.ami.estimator import ESTIMATOR_VERSION, Calibration
from relaylm.ami.planner import Plan
from relaylm.ami.profiler import MemoryTopology, machine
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
    "io_s_per_token", "compute_s_per_token", "backend_version", "quant", "cache_gb",
    # From `relaylm optimize`: what it measured for, and the engine settings that
    # are not setup's, such as {"ubatch": 2048} (FS-013.3.28).
    "workload", "settings",
)  # fmt: skip
# Older runs never predict a plan (FS-007.3.17); they stay in the file.
MAX_AGE_DAYS = 90
# A stream-experts run predicts a plan whose RAM expert cache is this close.
CACHE_TOLERANCE = 0.25
# Speeds from counted tokens; others (and old lines) counted stream events.
_EXACT = ("server_timings", "usage")


def _exact_first(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The events with exact token counts when there are any, else all."""
    return [e for e in events if e.get("token_source") in _EXACT] or events


def model_id(name: str | None) -> str | None:
    """A local model's folder or file name, never its path (which names the user)."""
    if name and os.path.exists(local := os.path.expanduser(name)):
        return Path(local).name
    return name


def record(event: Mapping[str, Any]) -> None:
    """Append one event; a failed write warns once and never stops a start."""
    doc = {
        "schema": SCHEMA,
        "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
        **{k: event.get(k) for k in _FIELDS},
        "model": model_id(event.get("model")),
        # Only `relaylm optimize` measures peak VRAM.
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


def _when(event: Mapping[str, Any]) -> datetime | None:
    try:
        at = datetime.fromisoformat(event["timestamp"])
    except (KeyError, TypeError, ValueError):
        return None
    return at if at.tzinfo else at.replace(tzinfo=UTC)


def _usable(
    events: Iterable[dict[str, Any]],
    want: Mapping[str, Any],
    version: str | None,
    fits: Callable[[dict[str, Any]], bool] = lambda e: True,
    outcomes: Collection[str] = ("ok",),
    settings: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Runs with one of `outcomes` matching `want` and `fits`, with exactly
    these engine `settings` (None: setup's own), at most MAX_AGE_DAYS old, of
    `version` when it is known (runs that recorded none only when none of
    `version` match) (FS-007.3.17)."""
    cutoff = datetime.now(UTC) - timedelta(days=MAX_AGE_DAYS)
    runs = [
        e
        for e in events
        if e.get("outcome") in outcomes
        and _number(e.get("decode_tps"))
        and all(e.get(k) == v for k, v in want.items())
        and (e.get("settings") or {}) == (settings or {})
        and (at := _when(e)) is not None
        and at >= cutoff
        and fits(e)
    ]
    if version is not None:
        runs = [e for e in runs if e.get("backend_version") == version] or [
            e for e in runs if e.get("backend_version") is None
        ]
    return runs


def _same_machine(event: Mapping[str, Any], key: str) -> bool:
    """Whatever the probe version: a new probe does not change what a run
    measured (FS-007.3.25)."""
    logged = event.get("hardware")
    return isinstance(logged, str) and machine(logged) == machine(key)


def latest_speed(
    models: Iterable[str],
    hardware: str,
    backend: str,
    policy: str,
    version: str | None = None,
    settings: Mapping[str, Any] | None = None,
) -> float | None:
    """The newest usable decode speed (FS-007.3.21) of any of `models` run on
    this hardware by `backend` with `policy` and `settings`; bench events (no
    backend) never match."""
    names = {model_id(m) for m in models}
    want = {"backend": backend, "policy": policy}

    def fits(e: dict[str, Any]) -> bool:
        return e.get("model") in names and _same_machine(e, hardware)

    runs = _exact_first(_usable(_events(), want, version, fits, settings=settings))
    return float(runs[-1]["decode_tps"]) if runs else None


def failed_last(model: str, hardware: str) -> bool:
    """Whether the newest start of `model` on this machine never became ready."""
    cutoff = datetime.now(UTC) - timedelta(days=MAX_AGE_DAYS)
    outcomes = [
        e.get("outcome")
        for e in _events()
        if e.get("model") == model_id(model)
        and e.get("backend")
        and not e.get("settings")  # setup starts it without them
        and _same_machine(e, hardware)
        and (at := _when(e)) is not None
        and at >= cutoff
    ]
    return outcomes[-1:] == ["failed_start"]


class TelemetryHistory:
    """One backend's measured speeds for `estimate`; never pooled (FS-007.3.17)."""

    def __init__(
        self, backend: str, version: Callable[[str], str | None] | None = None
    ) -> None:
        self.backend = backend
        self.version = version  # the engine version a policy runs, or None
        self._events: list[dict[str, Any]] | None = None

    def _runs(
        self,
        plan: Plan,
        want: Mapping[str, Any],
        fits: Callable[[dict[str, Any]], bool] = lambda e: True,
        outcomes: Collection[str] = ("ok",),
    ) -> list[dict[str, Any]]:
        if self._events is None:  # read once: fit looks up every catalog row
            self._events = _events()
        version = self.version(plan.policy) if self.version else None
        want = {"backend": self.backend, "policy": plan.policy, **want}
        return _usable(self._events, want, version, fits, outcomes)

    def _measured(
        self, arch: ModelArchitecture, plan: Plan, topology: MemoryTopology
    ) -> list[dict[str, Any]]:
        """The last 5 runs that measured this very plan."""

        def fits(e: dict[str, Any]) -> bool:
            if not _same_machine(e, topology.key):
                return False
            quant, cache = e.get("quant"), e.get("cache_gb")
            if quant is not None and quant != arch.quant[0]:
                return False
            if plan.policy != "stream-experts" or not isinstance(cache, int | float):
                return True
            return bool(abs(cache - plan.cache_gb) <= CACHE_TOLERANCE * plan.cache_gb)

        want = {"model": model_id(arch.name), "context": plan.context}
        # A run stopped as too slow measured this plan too (FS-007.3.26).
        return _exact_first(self._runs(plan, want, fits, ("ok", "too_slow")))[-5:]

    def lookup(
        self, arch: ModelArchitecture, plan: Plan, topology: MemoryTopology
    ) -> float | None:
        speeds = [e["decode_tps"] for e in self._measured(arch, plan, topology)]
        return float(statistics.median(speeds)) if speeds else None

    def counted_events(
        self, arch: ModelArchitecture, plan: Plan, topology: MemoryTopology
    ) -> bool:
        runs = self._measured(arch, plan, topology)
        return any(e.get("token_source") not in _EXACT for e in runs)

    def calibration(self, plan: Plan, topology: MemoryTopology) -> Calibration | None:
        """Corrections from this backend's last 5 usable runs of the policy on
        this hardware, any model (FS-007.3.18); None without one. The whole key
        must match: a prediction rests on the figures of its probe version."""
        want = {"hardware": topology.key, "estimator_version": ESTIMATOR_VERSION}
        usable = self._runs(plan, want)
        runs = usable[-5:]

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
        # An inexact speed says too little to correct other models (FS-007.3.33).
        ratios = [
            e["decode_tps"] / (sum(p) / 2)
            for e in [e for e in usable if e.get("token_source") in _EXACT][-5:]
            if _number(e.get("decode_tps"))
            and isinstance(p := e.get("predicted_tps"), list)
            and len(p) == 2
            and all(map(_number, p))
            and sum(p) > 0
            # Engine overhead held it back, not bandwidth: true of that model only.
            and e["decode_tps"] >= p[0] / 2
        ]
        ratio = float(statistics.median(ratios)) if ratios else None
        return Calibration(ratio=ratio) if ratio else None


def _number(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool)

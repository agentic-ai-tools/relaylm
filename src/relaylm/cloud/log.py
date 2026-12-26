"""The call log: one JSON line per model call the proxy handled (FR-010).

Records hold the requested model, target, tokens, latency, stop reason, a
bad-JSON flag (structured output that doesn't parse: the schema itself is not
checked), ignored settings and the error code; prompt and reply text only with
capture on. `relaylm cloud log` summarizes a run, with estimated
Bedrock cost when the developer supplies a price file (FR-014).
"""

import json
import os
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from relaylm.config.loader import CONFIG_DIR

# shortcut: no rotation; the file grows until deleted. Fine on a dev machine,
# add rotation if logs get large.
LOG_FILE = CONFIG_DIR / "cloud" / "calls.jsonl"
_PROFILE_PREFIXES = ("us.", "eu.", "apac.", "global.", "jp.", "au.", "ca.", "us-gov.")


def _json(raw: bytes) -> Any:
    try:
        return json.loads(raw)
    except (ValueError, UnicodeDecodeError):
        return None


def _wants_schema(api: str, request: Mapping[str, Any]) -> bool:
    if api == "converse":
        fmt = request.get("outputConfig", {}).get("textFormat", {})
        return bool(fmt.get("type") == "json_schema")
    if api == "messages":
        return "format" in (request.get("output_config") or {})
    if api == "openai":
        return (request.get("response_format") or {}).get("type") == "json_schema"
    return False


def _text(api: str, reply: Mapping[str, Any]) -> str | None:
    if api == "converse":
        blocks = reply.get("output", {}).get("message", {}).get("content", [])
        texts = [b["text"] for b in blocks if "text" in b]
    elif api == "messages":
        texts = [b["text"] for b in reply.get("content", []) if b.get("type") == "text"]
    else:
        choices = reply.get("choices") or [{}]
        content = (choices[0].get("message") or {}).get("content")
        texts = [content] if isinstance(content, str) else []
    return "".join(texts) if texts else None


def _error(status: int, reply: Any, headers: Mapping[str, str]) -> str | None:
    if status < 400:
        return None
    lower = {k.lower(): v for k, v in headers.items()}
    if code := lower.get("x-amzn-errortype"):
        return code.split(":", 1)[0]
    if isinstance(reply, dict) and isinstance(reply.get("error"), dict):
        return str(reply["error"].get("type") or reply["error"].get("code") or status)
    return str(status)


def summarize(
    api: str,
    model: str | None,
    request: Mapping[str, Any] | None,
    status: int,
    raw_reply: bytes,
    headers: Mapping[str, str],
) -> dict[str, Any]:
    """The record fields for one call, from its Converse, Messages or OpenAI shape."""
    request = request or {}
    reply = _json(raw_reply)
    usage = (reply.get("usage") if isinstance(reply, dict) else None) or {}
    stop = None
    if isinstance(reply, dict):
        stop = reply.get("stopReason") or reply.get("stop_reason")
        if stop is None and reply.get("choices"):
            stop = reply["choices"][0].get("finish_reason")
    miss = False
    if status < 400 and isinstance(reply, dict) and _wants_schema(api, request):
        text = _text(api, reply)
        miss = text is not None and _json(text.encode()) is None
    inp = usage.get(
        "inputTokens", usage.get("input_tokens", usage.get("prompt_tokens"))
    )
    out = usage.get(
        "outputTokens", usage.get("output_tokens", usage.get("completion_tokens"))
    )
    return {
        "api": api,
        "model": model or request.get("model"),
        "status": status,
        "input_tokens": inp,
        "output_tokens": out,
        "stop": stop,
        "bad_json": miss,
        "error": _error(status, reply, headers),
    }


@dataclass
class CallLog:
    path: Path
    run: str
    target: str
    served: str | None = None
    capture: bool = False
    records: list[dict[str, Any]] = field(default_factory=list)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def write(
        self,
        fields: Mapping[str, Any],
        *,
        latency_ms: int,
        ignored: list[str] | None = None,
        request: bytes | None = None,
        reply: bytes | None = None,
    ) -> None:
        record = {
            "run": self.run,
            "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "target": self.target,
            "served": self.served if self.target == "local" else fields.get("model"),
            **fields,
            "latency_ms": latency_ms,
        }
        if ignored:
            record["ignored"] = ignored
        line_record = record
        if self.capture:  # text goes to the file only: `serve` runs for days
            line_record = {
                **record,
                "prompt": (request or b"").decode(errors="replace"),
                "reply": (reply or b"").decode(errors="replace"),
            }
        line = json.dumps(line_record) + "\n"
        with self._lock:
            self.records.append(record)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            # One small append per call: parallel runs don't interleave lines.
            fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
            with os.fdopen(fd, "a", encoding="utf-8") as f:
                f.write(line)


def read(path: Path = LOG_FILE) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    records = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            records.append(json.loads(line))
        except ValueError:
            continue  # a torn line from a crash: skip it, keep the rest
    return records


@dataclass(frozen=True)
class Prices:
    """Model id -> (input, output) USD per 1,000 tokens."""

    table: Mapping[str, tuple[float, float]]

    def cost(self, model: str, inp: int, out: int) -> float | None:
        rates = self.table.get(model)
        if rates is None and model.startswith(_PROFILE_PREFIXES):
            rates = self.table.get(model.split(".", 1)[1])  # inference profile id
        if rates is None:
            return None
        return (inp * rates[0] + out * rates[1]) / 1000


def load_prices(path: Path) -> Prices:
    """Read `model: {input: x, output: y}` (USD per 1k tokens); ValueError if bad."""
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:
        raise ValueError(f"{path} is not valid YAML: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"{path} must hold `model-id: {{input: x, output: y}}` lines")
    table = {}
    for model, rates in data.items():
        try:
            table[str(model)] = (float(rates["input"]), float(rates["output"]))
        except (TypeError, KeyError, ValueError) as exc:
            raise ValueError(
                f"{path}: {model} needs numeric `input` and `output` "
                "(USD per 1k tokens)"
            ) from exc
    return Prices(table)


def _plural(n: int, word: str) -> str:
    return f"{n} {word}{'' if n == 1 else 'es' if word.endswith('s') else 's'}"


def render(
    records: list[dict[str, Any]], prices: Prices | None, calls: bool = False
) -> str:
    """A per-(target, model) summary, optionally preceded by every call."""
    lines = []
    if calls:
        for r in records:
            flags = " ".join(
                f
                for f, on in (
                    ("bad-json", r.get("bad_json")),
                    (f"error={r.get('error')}", r.get("error")),
                    ("ignored=" + ",".join(r.get("ignored", [])), r.get("ignored")),
                )
                if on
            )
            lines.append(
                f"{r.get('time', '')}  {r.get('target', ''):7} {r.get('api', ''):9} "
                f"{r.get('model') or '?'}  {r.get('input_tokens') or 0} in / "
                f"{r.get('output_tokens') or 0} out  {r.get('latency_ms', 0)} ms  "
                f"{r.get('stop') or ''} {flags}".rstrip()
            )
        lines.append("")
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for r in records:
        groups.setdefault((r.get("target", "?"), r.get("model") or "?"), []).append(r)
    for (target, model), rows in groups.items():
        inp = sum(r.get("input_tokens") or 0 for r in rows)
        out = sum(r.get("output_tokens") or 0 for r in rows)
        avg = sum(r.get("latency_ms", 0) for r in rows) // len(rows)
        parts = [
            f"{target:7} {model}",
            _plural(len(rows), "call"),
            f"{inp} in / {out} out tokens",
            f"avg {avg} ms",
        ]
        if misses := sum(1 for r in rows if r.get("bad_json")):
            parts.append(f"{misses} bad JSON")
        if errors := sum(1 for r in rows if r.get("error")):
            parts.append(_plural(errors, "error"))
        if prices is not None:
            cost = prices.cost(model, inp, out)
            verb = "avoided" if target == "local" else "spent"
            parts.append("cost unknown" if cost is None else f"est. ${cost:.2f} {verb}")
        lines.append("  ".join(parts))
    lines.append(f"Total: {_plural(len(records), 'call')}")
    return "\n".join(lines) + "\n"


def one_line(log: CallLog, exit_code: int = 0) -> str:
    """What a run did, printed when `cloud run` finishes."""
    rows = log.records
    if not rows and exit_code:
        return (
            f"RelayLM: the command exited with code {exit_code} before making "
            f"any model call (run {log.run})."
        )
    if not rows:
        return (
            f"RelayLM: no model calls were routed (run {log.run}). Does the app's "
            "SDK read AWS_ENDPOINT_URL_BEDROCK_RUNTIME or "
            "ANTHROPIC_BEDROCK_MANTLE_BASE_URL?"
        )
    inp = sum(r.get("input_tokens") or 0 for r in rows)
    out = sum(r.get("output_tokens") or 0 for r in rows)
    extras = [
        _plural(n, word)
        for n, word in (
            (sum(1 for r in rows if r.get("bad_json")), "bad JSON"),
            (sum(1 for r in rows if r.get("error")), "error"),
        )
        if n
    ]
    served = f", served by {log.served}" if log.target == "local" and log.served else ""
    return (
        f"RelayLM ({log.target}{served}): {_plural(len(rows), 'call')}, "
        f"{inp} in / {out} "
        f"out tokens{''.join(', ' + e for e in extras)}. "
        f"Details: relaylm cloud log --run {log.run}"
    )

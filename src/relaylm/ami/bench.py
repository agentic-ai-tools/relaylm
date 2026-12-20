"""Measure a running OpenAI-compatible server: time to first token and decode
speed, from fixed prompts in this file. No user data is sent.

An SSE event is not a token: engines batch tokens per event and proxies split
them. Tokens are counted from the server's own figures when it gives them.
"""

import http.client
import json
import statistics
import time
import urllib.request
from dataclasses import dataclass
from typing import Any

from relaylm.ami.backends.base import _json

PROMPTS = (
    "Write a Python function that returns the n-th Fibonacci number.",
    "Explain in plain words how a hash table works.",
    "List European capital cities, one per line.",
)
# Token sources, most exact first; `stream_events` counts events as tokens.
SOURCES = ("server_timings", "usage", "stream_events")


@dataclass(frozen=True)
class BenchResult:
    model: str
    ttft_s: float
    decode_tps: float
    token_source: str = "stream_events"
    completion_tokens: int | None = None


def _count(value: Any) -> float | None:
    """A positive number from a server's JSON, else None."""
    ok = isinstance(value, int | float) and not isinstance(value, bool) and value > 0
    return float(value) if ok else None


def _one(
    url: str, model: str, prompt: str, tokens: int, timeout: float
) -> tuple[float, float, str, int]:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": tokens,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(
        f"{url}/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    start = time.perf_counter()
    times = []
    usage: dict[str, Any] = {}
    timings: dict[str, Any] = {}
    done = reasoned = False
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.strip()
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                done = True
                break
            chunk = json.loads(data)
            # The usage chunk has no choices; llama.cpp adds its own timings.
            if isinstance(u := chunk.get("usage"), dict):
                usage = u
            if isinstance(t := chunk.get("timings"), dict):
                timings = t
            choices = chunk.get("choices") or [{}]
            delta = choices[0].get("delta") or {}
            # Reasoning models stream their thinking first; it is decode too.
            thought = any(delta.get(k) for k in ("reasoning_content", "reasoning"))
            reasoned = reasoned or thought
            if thought or delta.get("content"):
                times.append(time.perf_counter())
    if not done:
        raise ValueError("the stream ended before [DONE]")
    events = len(times)
    if events < 2 or times[-1] == times[0]:
        raise ValueError(f"the server streamed {events} chunks")
    ttft = times[0] - start
    predicted, ms = (
        _count(timings.get("predicted_n")),
        _count(timings.get("predicted_ms")),
    )
    if predicted and ms:
        return ttft, predicted / ms * 1000, "server_timings", int(predicted)
    n, source = events, "stream_events"
    used = usage.get("completion_tokens")
    details = usage.get("completion_tokens_details")
    # Thinking the server counted but never streamed took no time in the window.
    if not reasoned and isinstance(details, dict):
        hidden = details.get("reasoning_tokens")
        if isinstance(used, int) and isinstance(hidden, int):
            used -= hidden
    if isinstance(used, int) and _count(used):
        n, source = used, "usage"
    # The first event's tokens came before the window; n/events estimates them.
    return ttft, n * (events - 1) / events / (times[-1] - times[0]), source, n


def run(url: str, tokens: int = 128, timeout: float = 600) -> BenchResult:
    """Median time to first token and decode speed over the fixed prompts."""
    try:
        model = str(_json(f"{url}/models")["data"][0]["id"])
        runs = [_one(url, model, p, tokens, timeout) for p in PROMPTS]
    except (
        OSError,
        http.client.HTTPException,  # a stream cut mid-chunk: IncompleteRead
        ValueError,
        KeyError,
        IndexError,
        TypeError,
        AttributeError,
    ) as exc:
        raise RuntimeError(f"benchmark failed: {exc}") from exc
    return BenchResult(
        model,
        statistics.median(r[0] for r in runs),
        statistics.median(r[1] for r in runs),
        max((r[2] for r in runs), key=SOURCES.index),  # the weakest source
        int(statistics.median(r[3] for r in runs)),
    )

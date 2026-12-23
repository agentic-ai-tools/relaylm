"""Measure a running OpenAI-compatible server: time to first token and decode
speed, from fixed prompts in this file. No user data is sent.

An SSE event is not a token: engines batch tokens per event and proxies split
them. Tokens are counted from the server's own figures when it gives them.
"""

import http.client
import json
import math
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
# Text that arrives faster than this was buffered: its timing says nothing.
MIN_WINDOW_S = 0.1


class UnmeasurableError(RuntimeError):
    """The server answered in full, but nothing times its decode (FS-007.3.30)."""


@dataclass(frozen=True)
class BenchResult:
    model: str
    ttft_s: float
    decode_tps: float
    token_source: str = "stream_events"
    completion_tokens: int | None = None


def _count(value: Any) -> float | None:
    """A finite positive number from a server's JSON, else None."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return float(value) if value > 0 and math.isfinite(value) else None


def _one(
    url: str, model: str, prompt: str, tokens: int, timeout: float
) -> tuple[float, float, str, int] | None:
    """Time to first token, decode speed, token source and token count; None
    when the reply is complete but nothing times it."""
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
    sizes = []  # characters of generated text in each event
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
            # vLLM ends a failed reply with an error event, then [DONE].
            if error := chunk.get("error"):
                said = error.get("message") if isinstance(error, dict) else error
                raise ValueError(f"the server sent an error: {said}")
            # The usage chunk has no choices; llama.cpp adds its own timings.
            if isinstance(u := chunk.get("usage"), dict):
                usage = u
            if isinstance(t := chunk.get("timings"), dict):
                timings = t
            choices = chunk.get("choices") or [{}]
            delta = choices[0].get("delta") or {}
            # Reasoning models stream their thinking first; it is decode too.
            thought = delta.get("reasoning_content") or delta.get("reasoning") or ""
            reasoned = reasoned or bool(thought)
            if text := thought + (delta.get("content") or ""):
                times.append(time.perf_counter())
                sizes.append(len(text))
    if not done:
        raise ValueError("the stream ended before [DONE]")
    events = len(times)
    if not events:
        raise ValueError("the server sent no text")
    ttft = times[0] - start
    predicted, ms = (
        _count(timings.get("predicted_n")),
        _count(timings.get("predicted_ms")),
    )
    # llama.cpp's clock starts at the first token, so that one is not timed.
    if predicted and predicted >= 2 and ms:
        return ttft, (predicted - 1) / ms * 1000, "server_timings", int(predicted)
    window = times[-1] - times[0]
    if events < 2 or window < MIN_WINDOW_S:
        return None
    used = usage.get("completion_tokens")
    details = usage.get("completion_tokens_details")
    # Thinking the server counted but never streamed took no time in the window.
    if not reasoned and isinstance(details, dict):
        hidden = details.get("reasoning_tokens")
        if isinstance(used, int) and isinstance(hidden, int) and 0 <= hidden <= used:
            used -= hidden
    if isinstance(used, int) and _count(used):
        # The first event's tokens came before the window; its share of the
        # text estimates them, as events can hold very different numbers.
        return ttft, used * (1 - sizes[0] / sum(sizes)) / window, "usage", used
    return ttft, (events - 1) / window, "stream_events", events


def run(url: str, tokens: int = 128, timeout: float = 600) -> BenchResult:
    """Median time to first token and decode speed over the fixed prompts that
    could be timed; `UnmeasurableError` when none could."""
    try:
        model = str(_json(f"{url}/models")["data"][0]["id"])
        found = [_one(url, model, p, tokens, timeout) for p in PROMPTS]
    except (
        OSError,
        http.client.HTTPException,  # a stream cut mid-chunk: IncompleteRead
        ValueError,
        KeyError,
        IndexError,
        TypeError,
        AttributeError,
        OverflowError,  # an integer too large for a float
    ) as exc:
        raise RuntimeError(f"benchmark failed: {exc}") from exc
    runs = [r for r in found if r]
    if not runs:
        raise UnmeasurableError(
            "benchmark failed: each reply came at once, without the server's timings"
        )
    return BenchResult(
        model,
        statistics.median(r[0] for r in runs),
        statistics.median(r[1] for r in runs),
        max((r[2] for r in runs), key=SOURCES.index),  # the weakest source
        int(statistics.median(r[3] for r in runs)),
    )

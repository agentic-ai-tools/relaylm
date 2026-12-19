"""Measure a running OpenAI-compatible server: time to first token and decode
speed, from fixed prompts in this file. No user data is sent."""

import json
import statistics
import time
import urllib.request
from dataclasses import dataclass

from relaylm.ami.backends.base import _json

PROMPTS = (
    "Write a Python function that returns the n-th Fibonacci number.",
    "Explain in plain words how a hash table works.",
    "List European capital cities, one per line.",
)


@dataclass(frozen=True)
class BenchResult:
    model: str
    ttft_s: float
    decode_tps: float


def _one(
    url: str, model: str, prompt: str, tokens: int, timeout: float
) -> tuple[float, float]:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": tokens,
        "temperature": 0,
        "stream": True,
    }
    req = urllib.request.Request(
        f"{url}/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    start = time.perf_counter()
    times = []
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.strip()
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            choices = json.loads(data).get("choices") or [{}]
            delta = choices[0].get("delta") or {}
            # Reasoning models stream their thinking first; it is decode too.
            if any(delta.get(k) for k in ("content", "reasoning_content", "reasoning")):
                times.append(time.perf_counter())
    if len(times) < 2:
        raise ValueError(f"the server streamed {len(times)} tokens")
    return times[0] - start, (len(times) - 1) / (times[-1] - times[0])


def run(url: str, tokens: int = 128, timeout: float = 600) -> BenchResult:
    """Median time to first token and decode speed over the fixed prompts."""
    try:
        model = str(_json(f"{url}/models")["data"][0]["id"])
        runs = [_one(url, model, p, tokens, timeout) for p in PROMPTS]
    except (
        OSError,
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
    )

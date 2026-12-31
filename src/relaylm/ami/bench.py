"""Measure a running OpenAI-compatible server: time to first token and decode
speed, from fixed prompts in this file. No user data is sent.

An SSE event is not a token: engines batch tokens per event and proxies split
them. Tokens are counted from the server's own figures when it gives them.
"""

import http.client
import json
import math
import random
import statistics
import time
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from relaylm.ami.backends.base import _json

PROMPTS = (
    "Write a Python function that returns the n-th Fibonacci number.",
    "Explain in plain words how a hash table works.",
    "List European capital cities, one per line.",
)
_WORDS = (
    "about after again air all and animal answer any ask back because before big "
    "book boy build call can change city close come country cut day different do "
    "draw earth eat end every eye face family far farm father feet few find first "
    "follow food form four from game girl give good great group grow hand hard "
    "head hear help here high home house idea keep kind land large last late learn "
    "leave letter life light line list little live long look make man many mean "
    "men mile more most mother mountain move much music name near need never next "
    "night number off often old open other over own page paper part people place "
    "plant play point problem put question quick read real right river road run "
    "same say school sea second see sentence set she should show side small some "
    "song soon sound spell stand start state still stop story study such sun take "
    "talk tell thing think three time together too tree turn two under until use "
    "very walk want watch water way well what when where which while white why "
    "will with word work world write year young"
).split()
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
    speeds: tuple[float, ...] = ()  # decode speed of each prompt

    @property
    def confidence(self) -> str:
        """How far to trust the speed (FS-013.3.27)."""
        if self.token_source == "stream_events":
            return "Low"
        close = all(abs(s / self.decode_tps - 1) <= 0.1 for s in self.speeds)
        return "High" if close and len(self.speeds) == len(PROMPTS) else "Medium"


def long_prompts(tokens: int) -> tuple[str, ...]:
    """As many prompts as `PROMPTS`, of about `tokens` tokens each. They differ
    from their first word, so no server answers from its prompt cache."""
    out = []
    for i in range(len(PROMPTS)):
        # Not for security: the same text on every run and every machine.
        words = random.Random(i).choices(_WORDS, k=tokens)  # nosec B311
        words[0] = _WORDS[i]
        lines = (" ".join(words[n : n + 20]) for n in range(0, tokens, 20))
        out.append("\n".join(lines) + "\n\nWrite a long story with these words.")
    return tuple(out)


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


def run(
    url: str,
    tokens: int = 128,
    timeout: float = 600,
    prompts: Sequence[str] | None = None,
    give_up_s: float = math.inf,
    give_up_tps: float = 0.0,
) -> BenchResult:
    """Median time to first token and decode speed over the prompts (the fixed
    ones by default) that could be timed; `UnmeasurableError` when none could.
    The rest is not sent once a first token took longer than `give_up_s`, or a
    reply came slower than `give_up_tps`."""
    try:
        model = str(_json(f"{url}/models")["data"][0]["id"])
        found = []
        for prompt in PROMPTS if prompts is None else prompts:
            found.append(_one(url, model, prompt, tokens, timeout))
            last = found[-1]
            if last and (last[0] > give_up_s or last[1] < give_up_tps):
                break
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
        tuple(r[1] for r in runs),
    )

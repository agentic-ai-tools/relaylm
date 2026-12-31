import http.server
import json
import re
import threading
import time

import pytest
from typer.testing import CliRunner

from relaylm.ami import bench, profiler, telemetry
from relaylm.cli.app import app

runner = CliRunner()


def streaming_server(
    tokens=128,
    first_s=0.5,
    decode_s=4.0,
    models=True,
    usage=None,
    timings=None,
    reasoning=0,
    role_first=False,
    done=True,
    drop=False,
    script=None,
):
    """A fake OpenAI server: after `first_s`, `tokens` chunks over `decode_s`.

    `usage` and `timings` go in a final chunk; the first `reasoning` chunks
    carry `reasoning_content`; `drop` cuts the chunked body mid-chunk.
    `script` replaces all of that with (wait, document) pairs.
    """
    seen = []

    class H(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_GET(self):
            if not models:
                self.send_error(503)
                return
            body = json.dumps({"data": [{"id": "fake/model"}]}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def send(self, doc):
            data = f"data: {doc if isinstance(doc, str) else json.dumps(doc)}\n\n"
            if drop:
                self.wfile.write(f"{len(data):x}\r\n{data}\r\n".encode())
            else:
                self.wfile.write(data.encode())
            self.wfile.flush()

        def do_POST(self):
            seen.append(
                json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            )
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            if drop:
                self.send_header("Transfer-Encoding", "chunked")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            if script is not None:
                for wait, doc in script:
                    time.sleep(wait)
                    self.send(doc)
                return
            if role_first:
                self.send({"choices": [{"delta": {"role": "assistant"}}]})
            time.sleep(first_s)
            for i in range(tokens):
                if i:
                    time.sleep(decode_s / tokens)
                key = "reasoning_content" if i < reasoning else "content"
                self.send({"choices": [{"delta": {key: "tok"}}]})
            if drop:
                self.wfile.write(b"100\r\ndata: {")  # promises 256 bytes, sends 7
                self.wfile.flush()
                return
            if usage is not None or timings is not None:
                # A number or text is the token count; anything else is sent as is.
                raw = isinstance(usage, list | dict)
                final = {
                    "choices": [],
                    "usage": usage if raw else {"completion_tokens": usage},
                }
                if timings is not None:
                    final["timings"] = timings
                self.send(final)
            if done:
                self.send("[DONE]")

        def log_message(self, *a):
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    srv.seen = seen
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


ERROR = {"error": {"message": "engine died", "code": 500}}


def _text(text, key="content"):
    return {"choices": [{"delta": {key: text}}]}


def _final(tokens=None, timings=None, hidden=None):
    """The last chunks: usage and timings when given, then [DONE]."""
    doc = {"choices": []}
    if tokens is not None:
        doc["usage"] = {"completion_tokens": tokens}
        if hidden is not None:
            doc["usage"]["completion_tokens_details"] = {"reasoning_tokens": hidden}
    if timings:
        doc["timings"] = {"predicted_n": timings[0], "predicted_ms": timings[1]}
    return [(0, doc), (0, "[DONE]")]


def measure(how=None, **kw):
    """bench.run against a fake server; one prompt keeps each test short."""
    srv = streaming_server(**kw)
    try:
        url = f"http://127.0.0.1:{srv.server_port}/v1"
        return bench.run(url, **(how or {})), srv.seen
    finally:
        srv.shutdown()


@pytest.fixture
def log_dir(monkeypatch, tmp_path):
    monkeypatch.setattr(telemetry, "CONFIG_DIR", tmp_path)
    monkeypatch.setattr(profiler, "hardware_key", lambda d: "hw")

    def no_probe(d, refresh=False):
        raise AssertionError("bench must not run the disk and RAM probe")

    monkeypatch.setattr(profiler, "profile_topology", no_probe)
    monkeypatch.setattr("relaylm.config.loader.load_config", lambda: {})
    return tmp_path


@pytest.fixture
def one_prompt(monkeypatch):
    monkeypatch.setattr(bench, "PROMPTS", bench.PROMPTS[:1])


# FS-007.6.26
def test_usage_counts_tokens_when_one_event_holds_several(one_prompt):
    result, seen = measure(tokens=32, first_s=0, decode_s=1.0, usage=128)
    assert seen[0]["stream_options"] == {"include_usage": True}
    assert result.token_source == "usage" and result.completion_tokens == 128
    assert 96 <= result.decode_tps <= 140
    events, _ = measure(tokens=32, first_s=0, decode_s=1.0)
    assert events.token_source == "stream_events" and events.completion_tokens == 32
    assert 24 <= events.decode_tps <= 36


# FS-007.6.26
def test_usage_counts_tokens_when_events_split_them(one_prompt):
    # Gaps of ~30 ms or more, so a late sleep on a busy machine is a small error.
    result, _ = measure(tokens=64, first_s=0, decode_s=2.0, usage=32)
    assert result.token_source == "usage"
    assert 12 <= result.decode_tps <= 18  # 16, and never 32


# FS-007.6.26
@pytest.mark.parametrize(
    "usage, source, low, high",
    [(64, "usage", 48, 72), (0, "stream_events", 24, 36),
     ("x", "stream_events", 24, 36), ([5], "stream_events", 24, 36)],
)  # fmt: skip
def test_usage_wins_over_event_count_unless_invalid(
    one_prompt, usage, source, low, high
):
    result, _ = measure(tokens=32, first_s=0, decode_s=1.0, usage=usage)
    assert result.token_source == source
    assert low <= result.decode_tps <= high


# FS-007.6.26
def test_hidden_reasoning_tokens_are_not_decode(one_prompt):
    hidden = {
        "completion_tokens": 96,
        "completion_tokens_details": {"reasoning_tokens": 64},
    }
    result, _ = measure(tokens=32, first_s=0, decode_s=1.0, usage=hidden)
    assert result.completion_tokens == 32  # the streamed answer only
    assert 24 <= result.decode_tps <= 36
    # Streamed reasoning was timed, so its tokens stay in the count.
    shown, _ = measure(tokens=32, first_s=0, decode_s=1.0, usage=hidden, reasoning=8)
    assert shown.completion_tokens == 96


# FS-007.6.26
def test_server_timings_win_and_ttft_is_measured(one_prompt):
    result, _ = measure(tokens=32, first_s=0.5, decode_s=1.0, usage=128)
    assert 0.45 <= result.ttft_s <= 0.8
    assert 96 <= result.decode_tps <= 140
    timed, _ = measure(
        tokens=32, first_s=0, decode_s=0.3, usage=64,
        timings={"predicted_n": 64, "predicted_ms": 500.0},
    )  # fmt: skip
    assert timed.token_source == "server_timings" and timed.completion_tokens == 64
    assert timed.decode_tps == 126.0  # the first of the 64 was not timed


# FS-007.6.26
def test_reasoning_counts_as_decode_and_starts_the_ttft(one_prompt):
    result, _ = measure(
        tokens=20, first_s=0.3, decode_s=0.5, reasoning=10, role_first=True
    )
    assert 0.25 <= result.ttft_s <= 0.5  # the role-only chunk is not a token
    assert result.completion_tokens == 20


# FS-007.6.26
@pytest.mark.parametrize("usage", [100, None])
def test_server_timings_measure_a_one_event_reply(one_prompt, usage):
    result, _ = measure(script=[(0, _text("x" * 400)), *_final(usage, (100, 2000.0))])
    assert result.token_source == "server_timings" and result.completion_tokens == 100
    assert result.decode_tps == 49.5


# FS-007.6.26
@pytest.mark.parametrize(
    "timings", [(1, 0.001), (float("inf"), 5.0), (64, float("inf")), (64, 0), ("x", 5)]
)
def test_unusable_timings_fall_to_the_next_source(one_prompt, timings):
    script = [(0, _text("ab")), (0.25, _text("cd")), (0.25, _text("ef"))]
    result, _ = measure(script=[*script, *_final(6, timings)])
    assert result.token_source == "usage" and result.completion_tokens == 6
    assert 6 <= result.decode_tps <= 8.5  # 4 of the 6 tokens in half a second
    counted, _ = measure(script=[*script, *_final(float("inf"), timings)])
    assert counted.token_source == "stream_events"


# FS-007.6.26
@pytest.mark.parametrize("key", ["content", "reasoning"])
@pytest.mark.parametrize(
    "script, low, high",
    [
        ([(0, 4), (1.0, 396)], 85, 100),  # 1 token, then 99 in a second
        ([(0, 360)] + [(0.1, 4)] * 10, 8, 10.5),  # 90 tokens, then 10
    ],
    ids=["small-first", "large-first"],
)
def test_uneven_events_are_timed_by_their_text(one_prompt, key, script, low, high):
    events = [(wait, _text("x" * n, key)) for wait, n in script]
    result, _ = measure(script=[*events, *_final(100)])
    assert result.token_source == "usage"
    assert low <= result.decode_tps <= high


# FS-007.6.26
@pytest.mark.parametrize("hidden", [-64, 97, "x"])
def test_an_impossible_reasoning_count_is_ignored(one_prompt, hidden):
    script = [(0, _text("ab")), (0.2, _text("cd"))]
    result, _ = measure(script=[*script, *_final(96, hidden=hidden)])
    assert result.token_source == "usage" and result.completion_tokens == 96


# FS-007.6.27
def test_a_count_too_large_for_a_float_fails_cleanly(one_prompt):
    with pytest.raises(RuntimeError, match="benchmark failed"):
        measure(script=[(0, _text("a")), *_final(1, (10**400, 5.0))])


# FS-007.6.27
def test_an_unmeasurable_prompt_is_left_out(monkeypatch):
    runs = iter([(0.1, 30.0, "usage", 100), None, (0.3, 40.0, "usage", 120)])
    monkeypatch.setattr(bench, "_json", lambda u: {"data": [{"id": "m"}]})
    monkeypatch.setattr(bench, "_one", lambda *a: next(runs))
    assert bench.run("http://x/v1").decode_tps == 35.0
    monkeypatch.setattr(bench, "_one", lambda *a: None)
    with pytest.raises(bench.UnmeasurableError, match="benchmark failed"):
        bench.run("http://x/v1")


# FS-007.6.26
def test_the_weakest_token_source_labels_the_median(monkeypatch):
    runs = iter([
        (0.1, 30.0, "usage", 100), (0.2, 20.0, "stream_events", 90),
        (0.3, 40.0, "server_timings", 120),
    ])  # fmt: skip
    monkeypatch.setattr(bench, "_json", lambda u: {"data": [{"id": "m"}]})
    monkeypatch.setattr(bench, "_one", lambda *a: next(runs))
    result = bench.run("http://x/v1")
    assert (result.ttft_s, result.decode_tps) == (0.2, 30.0)
    assert result.token_source == "stream_events" and result.completion_tokens == 100


# FS-007.6.27
@pytest.mark.parametrize(
    "kw",
    [
        {"tokens": 0},
        {"tokens": 1},
        {"tokens": 1, "usage": 100},
        {"tokens": 32, "decode_s": 0, "usage": 128},
        {"done": False},
        {"drop": True},
        {"script": [(0, _text("a")), (0.2, _text("b")), (0, ERROR), (0, "[DONE]")]},
    ],
    ids=[
        "empty",
        "one-event",
        "one-event-usage",
        "burst",
        "no-done",
        "dropped",
        "error-event",
    ],  # fmt: skip
)
def test_empty_or_interrupted_streams_fail_cleanly(log_dir, monkeypatch, kw):
    monkeypatch.setattr(bench, "PROMPTS", bench.PROMPTS[:1])
    srv = streaming_server(**{"first_s": 0, "decode_s": 0.2, "tokens": 8, **kw})
    try:
        url = f"http://127.0.0.1:{srv.server_port}/v1"
        result = runner.invoke(app, ["bench", "--url", url])
    finally:
        srv.shutdown()
    assert result.exit_code == 1, result.output
    assert "benchmark failed" in result.output
    assert result.exception is None or isinstance(result.exception, SystemExit)
    assert not (log_dir / "telemetry.jsonl").exists()


# FS-007.6.3
def test_bench_reports_ttft_and_decode_speed(log_dir, monkeypatch):
    # One prompt is enough to check the timing; three would take 13.5 s.
    monkeypatch.setattr(bench, "PROMPTS", bench.PROMPTS[:1])
    srv = streaming_server()
    try:
        url = f"http://127.0.0.1:{srv.server_port}/v1"
        result = runner.invoke(app, ["bench", "--url", url])
    finally:
        srv.shutdown()
    assert result.exit_code == 0, result.output
    ttft = float(re.search(r"first token: ([\d.]+) s", result.output)[1])
    tps = float(re.search(r"Decode: ([\d.]+) tok/s", result.output)[1])
    assert 0.45 <= ttft <= 0.8
    assert 28 <= tps <= 34
    assert "(estimated from 128 stream events)" in result.output  # no usage sent
    lines = (log_dir / "telemetry.jsonl").read_text().splitlines()
    assert len(lines) == 1
    event = json.loads(lines[0])
    assert event["model"] == "fake/model" and event["hardware"] == "hw"
    assert event["backend"] is None and event["outcome"] == "ok"
    assert event["token_source"] == "stream_events"
    assert event["completion_tokens"] == 128


# FS-007.6.3
def test_bench_without_a_server_fails_cleanly(log_dir):
    result = runner.invoke(app, ["bench", "--url", "http://127.0.0.1:9/v1"])
    assert result.exit_code == 1
    assert "Traceback" not in result.output
    assert not (log_dir / "telemetry.jsonl").exists()


# FS-013.6.7
def test_long_prompts_have_the_length_and_differ_at_once():
    prompts = bench.long_prompts(8000)
    assert len(prompts) == 3
    assert all(8000 <= len(p.split()) <= 8010 for p in prompts)
    assert len({p.split()[0] for p in prompts}) == 3
    assert prompts == bench.long_prompts(8000)


# FS-013.6.7
def test_given_prompts_are_sent_instead_of_the_fixed_ones():
    how = {"prompts": ("one", "two")}
    result, seen = measure(how, tokens=8, first_s=0, decode_s=0.4)
    assert [b["messages"][0]["content"] for b in seen] == ["one", "two"]
    assert len(result.speeds) == 2


# FS-013.6.7
@pytest.mark.parametrize("limit", [{"give_up_s": 0.1}, {"give_up_tps": 1000}])
def test_a_reply_far_too_slow_ends_the_benchmark(limit):
    result, seen = measure(limit, tokens=8, first_s=0.3, decode_s=0.4)
    assert len(seen) == 1 and result.confidence != "High"


# FS-013.6.7
@pytest.mark.parametrize(
    ("source", "speeds", "confidence"),
    [
        ("server_timings", (95.0, 100.0, 109.0), "High"),
        ("usage", (95.0, 100.0, 109.0), "High"),
        ("server_timings", (95.0, 100.0, 112.0), "Medium"),
        ("server_timings", (100.0,), "Medium"),
        ("stream_events", (100.0, 100.0, 100.0), "Low"),
    ],
)
def test_confidence(source, speeds, confidence):
    result = bench.BenchResult("m", 1.0, 100.0, source, 128, speeds)
    assert result.confidence == confidence

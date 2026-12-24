import json
import os
from pathlib import Path

import pytest

from relaylm.cloud.log import (
    CallLog,
    load_prices,
    one_line,
    read,
    render,
    summarize,
)


def _converse_reply(text: str = '{"a": 1}') -> bytes:
    return json.dumps(
        {
            "output": {"message": {"content": [{"text": text}]}},
            "stopReason": "end_turn",
            "usage": {"inputTokens": 10, "outputTokens": 4, "totalTokens": 14},
        }
    ).encode()


SCHEMA_REQUEST = {
    "outputConfig": {"textFormat": {"type": "json_schema", "structure": {}}}
}


class TestSummarize:
    def test_converse(self) -> None:
        rec = summarize("converse", "deepseek.v3.2", {}, 200, _converse_reply(), {})
        assert rec == {
            "api": "converse",
            "model": "deepseek.v3.2",
            "status": 200,
            "input_tokens": 10,
            "output_tokens": 4,
            "stop": "end_turn",
            "bad_json": False,
            "error": None,
        }

    def test_converse_bad_json(self) -> None:
        rec = summarize(
            "converse", "m", SCHEMA_REQUEST, 200, _converse_reply("nope"), {}
        )
        assert rec["bad_json"] is True

    def test_messages(self) -> None:
        request = {
            "model": "anthropic.claude-sonnet-5-5",
            "output_config": {"format": {"type": "json_schema"}},
        }
        reply = {
            "content": [{"type": "text", "text": "not json"}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 7, "output_tokens": 2},
        }
        rec = summarize("messages", None, request, 200, json.dumps(reply).encode(), {})
        assert rec["model"] == "anthropic.claude-sonnet-5-5"
        assert (rec["input_tokens"], rec["output_tokens"]) == (7, 2)
        assert rec["bad_json"] is True

    def test_openai(self) -> None:
        request = {"model": "gpt", "response_format": {"type": "json_schema"}}
        reply = {
            "choices": [{"message": {"content": '{"ok": 1}'}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 1},
        }
        rec = summarize("openai", None, request, 200, json.dumps(reply).encode(), {})
        assert (rec["input_tokens"], rec["stop"], rec["bad_json"]) == (
            3,
            "stop",
            False,
        )

    def test_bedrock_error_header(self) -> None:
        headers = {"x-amzn-ErrorType": "AccessDeniedException:http://x/"}
        rec = summarize("converse", "m", {}, 403, b'{"message": "no"}', headers)
        assert rec["error"] == "AccessDeniedException"
        assert rec["input_tokens"] is None

    def test_router_error_body(self) -> None:
        body = json.dumps({"type": "error", "error": {"type": "invalid_request_error"}})
        rec = summarize("messages", None, {"model": "m"}, 400, body.encode(), {})
        assert rec["error"] == "invalid_request_error"

    def test_stream_or_binary_reply_has_no_tokens(self) -> None:
        rec = summarize("converse-stream", "m", {}, 200, b"\x00\x01binary", {})
        assert rec["input_tokens"] is None
        assert rec["error"] is None


def test_log_appends_and_reads_back(tmp_path: Path) -> None:
    path = tmp_path / "calls.jsonl"
    log = CallLog(path, run="r1", target="local", served="Qwen/Qwen3-8B")
    log.write({"api": "converse", "model": "m", "input_tokens": 1}, latency_ms=5)
    log.write({"api": "converse", "model": "m", "input_tokens": 2}, latency_ms=6)
    records = read(path)
    assert [r["input_tokens"] for r in records] == [1, 2]
    assert records[0]["run"] == "r1"
    assert records[0]["target"] == "local"
    assert records[0]["served"] == "Qwen/Qwen3-8B"
    assert records[0]["latency_ms"] == 5
    assert "prompt" not in records[0]
    assert log.records == records


def test_capture_stores_text_only_when_asked(tmp_path: Path) -> None:
    log = CallLog(tmp_path / "c.jsonl", run="r", target="local", capture=True)
    log.write({"api": "converse"}, latency_ms=1, request=b'{"q": 1}', reply=b"{}")
    rec = read(tmp_path / "c.jsonl")[0]
    assert rec["prompt"] == '{"q": 1}'
    assert rec["reply"] == "{}"
    assert "prompt" not in log.records[0]  # not held in memory for the run


@pytest.mark.skipif(os.name == "nt", reason="POSIX file modes")
def test_log_file_is_private(tmp_path: Path) -> None:
    path = tmp_path / "c.jsonl"
    CallLog(path, run="r", target="local").write({}, latency_ms=1)
    assert path.stat().st_mode & 0o777 == 0o600


def test_prices_strip_inference_profile_prefix(tmp_path: Path) -> None:
    path = tmp_path / "prices.yml"
    path.write_text("amazon.nova-2-lite-v1:0: {input: 0.5, output: 2.0}\n")
    prices = load_prices(path)
    assert prices.cost("us.amazon.nova-2-lite-v1:0", 1000, 500) == pytest.approx(1.5)
    assert prices.cost("deepseek.v3.2", 1000, 500) is None


def _records() -> list[dict]:
    base = {"run": "r1", "time": "2026-12-08T10:00:00", "status": 200, "error": None}
    return [
        {**base, "target": "local", "api": "converse", "model": "deepseek.v3.2",
         "input_tokens": 1000, "output_tokens": 500, "latency_ms": 100,
         "stop": "end_turn", "bad_json": False},
        {**base, "target": "local", "api": "converse", "model": "deepseek.v3.2",
         "input_tokens": 1000, "output_tokens": 500, "latency_ms": 300,
         "stop": "end_turn", "bad_json": True},
        {**base, "target": "local", "api": "messages", "model": "claude",
         "input_tokens": 10, "output_tokens": 5, "latency_ms": 50,
         "stop": "end_turn", "bad_json": False},
    ]  # fmt: skip


def test_render_summary_with_costs(tmp_path: Path) -> None:
    path = tmp_path / "prices.yml"
    path.write_text("deepseek.v3.2: {input: 0.62, output: 1.85}\n")
    text = render(_records(), load_prices(path))
    assert "deepseek.v3.2" in text
    assert "2 calls" in text
    assert "1 bad JSON" in text
    assert "$3.09" in text  # (2 x 1000 x 0.62 + 2 x 500 x 1.85) / 1000
    assert "cost unknown" in text  # claude has no price: unknown, never $0


def test_render_without_prices_shows_no_cost() -> None:
    text = render(_records(), None)
    assert "$" not in text
    assert "3 calls" in text  # the total line


def test_valid_json_that_breaks_the_schema_is_not_flagged() -> None:
    # Only parsing is checked: the field's name must not promise more.
    rec = summarize(
        "converse", "m", SCHEMA_REQUEST, 200, _converse_reply('{"a": "x"}'), {}
    )
    assert rec["bad_json"] is False
    assert "schema_miss" not in rec


def _log(records: list[dict]) -> CallLog:
    log = CallLog(Path("unused"), run="r1", target="local", served="Qwen/Qwen3-4B")
    log.records.extend(records)
    return log


def test_one_line_blames_the_command_when_it_failed() -> None:
    text = one_line(_log([]), exit_code=1)
    assert "exited with code 1" in text
    assert "SDK" not in text


def test_one_line_suspects_the_sdk_when_the_command_succeeded() -> None:
    text = one_line(_log([]), exit_code=0)
    assert "AWS_ENDPOINT_URL_BEDROCK_RUNTIME" in text


def test_one_line_names_the_served_model() -> None:
    text = one_line(_log(_records()), exit_code=0)
    assert "Qwen/Qwen3-4B" in text
    assert "1 bad JSON" in text


@pytest.mark.parametrize("text", ["- a list\n", "model: {input: 1\n"])
def test_a_price_file_of_the_wrong_shape_is_a_clear_error(
    tmp_path: Path, text: str
) -> None:
    path = tmp_path / "prices.yml"
    path.write_text(text)
    with pytest.raises(ValueError, match="prices.yml"):
        load_prices(path)

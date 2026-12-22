"""The real AWS SDK against the proxy, configured only by `cloud_env` (FR-002).

A stub router stands in for LiteLLM: it records each request and answers
with a canned chat completion, so no model or container is needed.
"""

import json
import os
import socket
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

boto3 = pytest.importorskip("boto3")
from botocore.exceptions import ClientError  # noqa: E402

from relaylm.cloud.env import cloud_env  # noqa: E402
from relaylm.cloud.proxy import Proxy  # noqa: E402

anthropic = pytest.importorskip("anthropic")

SCHEMA = {"type": "object", "properties": {"answer": {"type": "string"}}}


class StubRouter:
    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        self.status = 200
        self.reply: dict[str, Any] = {
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": '{"answer": "ok"}'},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 9, "completion_tokens": 3, "total_tokens": 12},
        }
        self.messages_reply: dict[str, Any] = {
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": "local",
            "content": [{"type": "text", "text": '{"answer": "ok"}'}],
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "usage": {"input_tokens": 7, "output_tokens": 2},
        }
        stub = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args: Any) -> None:
                pass

            def _send(self, status: int, obj: Any) -> None:
                body = json.dumps(obj).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:
                if self.path == "/v1/models":
                    stub.requests.append({"path": self.path, "auth": self._auth()})
                    self._send(200, {"object": "list", "data": [{"id": "local"}]})
                else:
                    self._send(200, "I'm alive!")

            def _auth(self) -> str | None:
                return self.headers.get("Authorization")

            def do_POST(self) -> None:
                n = int(self.headers.get("Content-Length") or 0)
                stub.requests.append(
                    {
                        "path": self.path,
                        "auth": self._auth(),
                        "x-api-key": self.headers.get("x-api-key"),
                        "anthropic-version": self.headers.get("anthropic-version"),
                        "body": json.loads(self.rfile.read(n)),
                    }
                )
                messages = self.path == "/v1/messages"
                self._send(stub.status, stub.messages_reply if messages else stub.reply)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(
            target=self.server.serve_forever, args=(0.05,), daemon=True
        ).start()


@pytest.fixture
def router() -> Iterator[StubRouter]:
    stub = StubRouter()
    yield stub
    stub.server.shutdown()


@pytest.fixture
def client(
    router: StubRouter, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> Iterator[Any]:
    # A developer machine with no AWS setup at all.
    for name in list(os.environ):
        if name.startswith("AWS_"):
            monkeypatch.delenv(name)
    with Proxy(router.url, key="sk-master") as port:
        for name, value in cloud_env({}, port, home=tmp_path).items():
            monkeypatch.setenv(name, value)
        # One attempt, as d3-forge-evaluate configures: no retry backoff in tests.
        monkeypatch.setenv("AWS_MAX_ATTEMPTS", "1")
        # No endpoint, region or credentials in code: the app stays unchanged.
        yield boto3.client("bedrock-runtime")


def _converse(client: Any, **extra: Any) -> Any:
    return client.converse(
        modelId="us.amazon.nova-2-lite-v1:0",
        system=[{"text": "JSON only."}],
        messages=[{"role": "user", "content": [{"text": "Say ok"}]}],
        inferenceConfig={"maxTokens": 100},
        **extra,
    )


def test_converse_with_json_schema(client: Any, router: StubRouter) -> None:
    fmt = {
        "textFormat": {
            "type": "json_schema",
            "structure": {"jsonSchema": {"name": "r", "schema": json.dumps(SCHEMA)}},
        }
    }
    resp = _converse(client, outputConfig=fmt)
    assert resp["output"]["message"]["content"] == [{"text": '{"answer": "ok"}'}]
    assert resp["stopReason"] == "end_turn"
    assert resp["usage"] == {"inputTokens": 9, "outputTokens": 3, "totalTokens": 12}
    sent = router.requests[0]
    assert sent["path"] == "/v1/chat/completions"
    assert sent["auth"] == "Bearer sk-master"
    assert sent["body"]["model"] == "local"
    assert sent["body"]["response_format"]["json_schema"]["schema"] == SCHEMA


@pytest.mark.parametrize("profile", [{}, {"AWS_PROFILE": "dev"}])
def test_converse_works_for_an_sso_only_developer(
    profile: dict[str, str],
    router: StubRouter,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # The usual developer: SSO profiles, no default profile, no live session,
    # maybe with AWS_PROFILE left set: the placeholder keys must still win.
    for name in list(os.environ):
        if name.startswith("AWS_"):
            monkeypatch.delenv(name)
    (tmp_path / ".aws").mkdir()
    config = tmp_path / ".aws" / "config"
    config.write_text(
        "[sso-session corp]\nsso_start_url = https://corp.awsapps.com/start\n"
        "sso_region = us-east-1\n\n[profile dev]\nsso_session = corp\n"
        "sso_account_id = 111111111111\nsso_role_name = Dev\n"
    )
    files = {
        "AWS_CONFIG_FILE": str(config),
        "AWS_SHARED_CREDENTIALS_FILE": str(tmp_path / ".aws" / "credentials"),
        "AWS_MAX_ATTEMPTS": "1",
        **profile,
    }
    for name, value in files.items():
        monkeypatch.setenv(name, value)
    with Proxy(router.url, key="sk-master") as port:
        for name, value in cloud_env(files, port, home=tmp_path).items():
            monkeypatch.setenv(name, value)
        # A new session: boto3.client reuses one that read an earlier config.
        reply = _converse(boto3.session.Session().client("bedrock-runtime"))
    assert reply["output"]["message"]["content"][0]["text"] == '{"answer": "ok"}'


def test_converse_with_forced_tool(client: Any, router: StubRouter) -> None:
    call = {
        "id": "call_1",
        "type": "function",
        "function": {"name": "reply", "arguments": '{"answer": "ok"}'},
    }
    router.reply["choices"][0]["message"] = {"role": "assistant", "tool_calls": [call]}
    router.reply["choices"][0]["finish_reason"] = "tool_calls"
    spec = {"toolSpec": {"name": "reply", "inputSchema": {"json": SCHEMA}}}
    resp = _converse(
        client,
        toolConfig={"tools": [spec], "toolChoice": {"tool": {"name": "reply"}}},
    )
    use = resp["output"]["message"]["content"][0]["toolUse"]
    assert (use["name"], use["input"]) == ("reply", {"answer": "ok"})
    assert resp["stopReason"] == "tool_use"


def test_context_overflow_is_bedrocks_validation_error(
    client: Any, router: StubRouter
) -> None:
    router.status = 400
    router.reply = {"error": {"message": "maximum context length is 32768 tokens"}}
    with pytest.raises(ClientError) as err:
        _converse(client)
    assert err.value.response["Error"]["Code"] == "ValidationException"
    assert "32768" in err.value.response["Error"]["Message"]


def test_streaming_is_refused_clearly(client: Any) -> None:
    with pytest.raises(ClientError) as err:
        client.converse_stream(
            modelId="deepseek.v3.2",
            messages=[{"role": "user", "content": [{"text": "x"}]}],
        )
    assert err.value.response["Error"]["Code"] == "ValidationException"
    assert "not supported" in err.value.response["Error"]["Message"]


def test_router_down_is_service_unavailable(client: Any, router: StubRouter) -> None:
    router.server.shutdown()
    router.server.server_close()
    with pytest.raises(ClientError) as err:
        _converse(client)
    assert err.value.response["Error"]["Code"] == "ServiceUnavailableException"


@pytest.fixture
def mantle_env(
    router: StubRouter, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> Iterator[int]:
    """A developer with an SSO profile that has expired (it doesn't exist)."""
    for name in list(os.environ):
        if name.startswith(("AWS_", "ANTHROPIC_", "OPENAI_")):
            monkeypatch.delenv(name)
    base = {"AWS_PROFILE": "expired-sso"}
    monkeypatch.setenv("AWS_PROFILE", "expired-sso")
    with Proxy(router.url, key="sk-master") as port:
        for name, value in cloud_env(base, port, home=tmp_path, openai=True).items():
            monkeypatch.setenv(name, value)
        yield port


def test_mantle_messages_reach_the_local_model(
    mantle_env: int, router: StubRouter
) -> None:
    # As d3-forge-evaluate builds it: only the region in code.
    client = anthropic.AnthropicBedrockMantle(aws_region="us-east-1", max_retries=0)
    fmt = {"format": {"type": "json_schema", "schema": SCHEMA}}
    reply = client.messages.create(
        model="anthropic.claude-sonnet-5-5",
        max_tokens=100,
        system="JSON only.",
        messages=[{"role": "user", "content": "Say ok"}],
        output_config=fmt,
    )
    assert reply.content[0].text == '{"answer": "ok"}'
    assert (reply.usage.input_tokens, reply.usage.output_tokens) == (7, 2)
    sent = router.requests[0]
    assert sent["path"] == "/v1/messages"
    assert sent["auth"] == "Bearer sk-master"  # the placeholder never reaches it
    assert sent["x-api-key"] is None
    assert sent["anthropic-version"]
    assert sent["body"]["model"] == "local"
    assert sent["body"]["output_config"] == fmt


def test_mantle_counts_every_input_token_when_no_cache_was_asked(
    mantle_env: int, router: StubRouter
) -> None:
    # llama.cpp's prompt cache hit: the router reports most tokens as cached.
    router.messages_reply["usage"] = {
        "input_tokens": 1,
        "cache_read_input_tokens": 34,
        "output_tokens": 2,
    }
    client = anthropic.AnthropicBedrockMantle(aws_region="us-east-1", max_retries=0)
    reply = client.messages.create(
        model="anthropic.claude-sonnet-5-5",
        max_tokens=10,
        messages=[{"role": "user", "content": "Say ok"}],
    )
    assert reply.usage.input_tokens == 35
    assert not reply.usage.cache_read_input_tokens


def test_mantle_router_down_is_an_api_error(
    mantle_env: int, router: StubRouter
) -> None:
    router.server.shutdown()
    router.server.server_close()
    client = anthropic.AnthropicBedrockMantle(aws_region="us-east-1", max_retries=0)
    with pytest.raises(anthropic.APIStatusError) as err:
        client.messages.create(
            model="anthropic.claude-sonnet-5-5",
            max_tokens=10,
            messages=[{"role": "user", "content": "x"}],
        )
    assert err.value.status_code == 503
    assert "router" in str(err.value)


def test_router_errors_on_mantle_pass_through(
    mantle_env: int, router: StubRouter
) -> None:
    router.status = 400
    router.messages_reply = {
        "type": "error",
        "error": {"type": "invalid_request_error", "message": "bad thing"},
    }
    client = anthropic.AnthropicBedrockMantle(aws_region="us-east-1", max_retries=0)
    with pytest.raises(anthropic.BadRequestError) as err:
        client.messages.create(
            model="m", max_tokens=10, messages=[{"role": "user", "content": "x"}]
        )
    assert "bad thing" in str(err.value)


def _openai(port: int, path: str, body: dict[str, Any] | None = None) -> Any:
    req = urllib.request.Request(
        f"{os.environ['OPENAI_BASE_URL']}{path}",
        data=json.dumps(body).encode() if body is not None else None,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}",
        },
    )
    with urllib.request.urlopen(req, timeout=10) as resp:
        return json.loads(resp.read())


def test_openai_route_reaches_the_local_model(
    mantle_env: int, router: StubRouter
) -> None:
    body = {
        "model": "openai.gpt-oss-120b-1:0",
        "messages": [{"role": "user", "content": "x"}],
    }
    reply = _openai(mantle_env, "/chat/completions", body)
    assert reply["choices"][0]["message"]["content"] == '{"answer": "ok"}'
    sent = router.requests[0]
    assert sent["path"] == "/v1/chat/completions"
    assert sent["auth"] == "Bearer sk-master"
    assert sent["body"]["model"] == "local"
    assert _openai(mantle_env, "/models")["data"] == [{"id": "local"}]


@pytest.mark.parametrize(
    "headers",
    [
        {"Host": "rebound.example:{port}"},  # DNS rebinding: the page's own name
        {"Origin": "https://any.example"},  # a cross-site fetch
    ],
)
def test_browser_requests_are_refused(
    headers: dict[str, str], router: StubRouter
) -> None:
    with Proxy(router.url, key="sk-master") as port:
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/openai/v1/chat/completions",
            data=b'{"messages": []}',
            headers={k: v.format(port=port) for k, v in headers.items()},
        )
        with pytest.raises(urllib.error.HTTPError) as err:
            urllib.request.urlopen(req, timeout=10)
    assert err.value.code == 403
    assert router.requests == []  # nothing reached the model


def test_a_refusal_arrives_when_the_body_comes_late(router: StubRouter) -> None:
    # Windows drops the reply when a connection closes with input unread.
    with (
        Proxy(router.url, key="sk-master") as port,
        socket.create_connection(("127.0.0.1", port), timeout=10) as conn,
    ):
        conn.sendall(
            b"POST /openai/v1/chat/completions HTTP/1.1\r\n"
            b"Host: rebound.example\r\nContent-Length: 16\r\n\r\n"
        )
        time.sleep(0.1)
        conn.sendall(b'{"messages": []}')
        time.sleep(0.1)
        assert b" 403 " in conn.recv(4096)
    assert router.requests == []


def test_bedrock_target_forwards_resigned_and_returns_bedrocks_reply(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from relaylm.cloud.forward import Forwarder
    from tests.unit.test_cloud_forward import StubBedrock

    for name in list(os.environ):
        if name.startswith(("AWS_", "ANTHROPIC_")):
            monkeypatch.delenv(name)
    # The developer's real (here: static) credentials.
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "AKIDEXAMPLE")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "secret")
    monkeypatch.setenv("AWS_DEFAULT_REGION", "us-east-1")  # what botocore reads
    monkeypatch.setenv("AWS_MAX_ATTEMPTS", "1")
    aws = StubBedrock()
    aws.body = json.dumps(
        {
            "output": {"message": {"role": "assistant", "content": [{"text": "real"}]}},
            "stopReason": "end_turn",
            "usage": {"inputTokens": 5, "outputTokens": 1, "totalTokens": 6},
            "metrics": {"latencyMs": 99},
        }
    ).encode()
    fwd = Forwarder.from_env(dict(os.environ))
    fwd.hosts = {"bedrock": aws.url, "bedrock-mantle": aws.url}
    try:
        with Proxy(forwarder=fwd) as port:
            env = cloud_env(dict(os.environ), port, home=tmp_path)
            assert "AWS_ACCESS_KEY_ID" not in env  # real credentials kept
            for name, value in env.items():
                monkeypatch.setenv(name, value)
            resp = boto3.client("bedrock-runtime").converse(
                modelId="deepseek.v3.2",
                messages=[{"role": "user", "content": [{"text": "hi"}]}],
            )
    finally:
        aws.server.shutdown()
    assert resp["output"]["message"]["content"] == [{"text": "real"}]
    assert resp["metrics"]["latencyMs"] == 99  # Bedrock's own reply, untouched
    seen = aws.seen[0]
    assert seen["path"] == "/model/deepseek.v3.2/converse"
    assert "/us-east-1/bedrock/aws4_request" in seen["headers"]["authorization"]


def test_calls_are_logged_without_text(
    router: StubRouter, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from relaylm.cloud.log import CallLog, read

    for name in list(os.environ):
        if name.startswith(("AWS_", "ANTHROPIC_")):
            monkeypatch.delenv(name)
    path = tmp_path / "calls.jsonl"
    log = CallLog(path, run="t1", target="local", served="Qwen/Qwen3-8B")
    router.reply["choices"][0]["message"]["content"] = "not json"
    with Proxy(router.url, key="sk-master", log=log) as port:
        for name, value in cloud_env({}, port, home=tmp_path).items():
            monkeypatch.setenv(name, value)
        monkeypatch.setenv("AWS_MAX_ATTEMPTS", "1")
        fmt = {
            "textFormat": {
                "type": "json_schema",
                "structure": {
                    "jsonSchema": {"name": "r", "schema": json.dumps(SCHEMA)}
                },
            }
        }
        _converse(
            boto3.client("bedrock-runtime"),
            outputConfig=fmt,
            guardrailConfig={"guardrailIdentifier": "g", "guardrailVersion": "1"},
        )
        mantle = anthropic.AnthropicBedrockMantle(aws_region="us-east-1", max_retries=0)
        mantle.messages.create(
            model="anthropic.claude-sonnet-5-5",
            max_tokens=10,
            messages=[{"role": "user", "content": "x"}],
        )
    converse_rec, messages_rec = read(path)
    assert converse_rec["model"] == "us.amazon.nova-2-lite-v1:0"
    assert converse_rec["served"] == "Qwen/Qwen3-8B"
    assert (converse_rec["input_tokens"], converse_rec["output_tokens"]) == (9, 3)
    assert converse_rec["bad_json"] is True
    assert converse_rec["ignored"] == ["guardrailConfig"]
    assert messages_rec["api"] == "messages"
    assert messages_rec["model"] == "anthropic.claude-sonnet-5-5"
    assert messages_rec["input_tokens"] == 7
    assert "prompt" not in converse_rec and "reply" not in converse_rec
    assert "Say ok" not in path.read_text()  # no prompt text without --capture

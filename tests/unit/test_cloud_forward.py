"""`--target bedrock`: calls go to AWS unchanged, re-signed with the developer's
session. A stub stands in for Bedrock and records what arrives."""

import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("botocore")

from relaylm.cloud.env import PLACEHOLDER  # noqa: E402
from relaylm.cloud.forward import Forwarder  # noqa: E402

KEYS = {"AWS_ACCESS_KEY_ID": "AKIDEXAMPLE", "AWS_SECRET_ACCESS_KEY": "secret"}


class StubBedrock:
    def __init__(self) -> None:
        self.seen: list[dict[str, Any]] = []
        self.status = 200
        self.headers = {"Content-Type": "application/json", "x-amzn-RequestId": "r1"}
        self.body = b'{"output": {}}'
        stub = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args: Any) -> None:
                pass

            def _handle(self) -> None:
                n = int(self.headers.get("Content-Length") or 0)
                stub.seen.append(
                    {
                        "method": self.command,
                        "path": self.path,
                        "headers": {k.lower(): v for k, v in self.headers.items()},
                        "raw": self.rfile.read(n),
                    }
                )
                self.send_response(stub.status)
                for k, v in stub.headers.items():
                    self.send_header(k, v)
                self.send_header("Content-Length", str(len(stub.body)))
                self.end_headers()
                self.wfile.write(stub.body)

            def do_GET(self) -> None:
                self._handle()

            def do_POST(self) -> None:
                self._handle()

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(
            target=self.server.serve_forever, args=(0.05,), daemon=True
        ).start()


@pytest.fixture
def bedrock(monkeypatch: pytest.MonkeyPatch) -> Iterator[StubBedrock]:
    for k, v in KEYS.items():
        monkeypatch.setenv(k, v)
    monkeypatch.delenv("AWS_PROFILE", raising=False)
    stub = StubBedrock()
    yield stub
    stub.server.shutdown()


def _forwarder(stub: StubBedrock, env: dict[str, str]) -> Forwarder:
    fwd = Forwarder.from_env(env)
    fwd.hosts = {"bedrock": stub.url, "bedrock-mantle": stub.url}  # tests only
    return fwd


def test_hosts_follow_the_region() -> None:
    fwd = Forwarder("eu-west-1", bearer="tok")
    assert fwd.target("/model/m/converse") == (
        "https://bedrock-runtime.eu-west-1.amazonaws.com/model/m/converse",
        "bedrock",
    )
    assert fwd.target("/anthropic/v1/messages") == (
        "https://bedrock-mantle.eu-west-1.api.aws/anthropic/v1/messages",
        "bedrock-mantle",
    )
    assert fwd.target("/openai/v1/chat/completions")[1] == "bedrock-mantle"


def test_sigv4_resigned_body_unchanged(bedrock: StubBedrock) -> None:
    fwd = _forwarder(bedrock, {**KEYS, "AWS_REGION": "us-west-2"})
    raw = b'{"messages": [{"role": "user", "content": [{"text": "hi"}]}]}'
    incoming = {
        "Authorization": "AWS4-HMAC-SHA256 Credential=relaylm-local-placeholder/x",
        "X-Amz-Date": "20200101T000000Z",
        "Content-Type": "application/json",
        "x-api-key": PLACEHOLDER,
    }
    status, body, headers = fwd.send(
        "POST", "/model/deepseek.v3.2/converse", raw, incoming
    )
    assert (status, body) == (200, b'{"output": {}}')
    assert headers["x-amzn-RequestId"] == "r1"
    seen = bedrock.seen[0]
    assert seen["path"] == "/model/deepseek.v3.2/converse"
    assert seen["raw"] == raw  # byte for byte
    auth = seen["headers"]["authorization"]
    assert auth.startswith("AWS4-HMAC-SHA256 Credential=AKIDEXAMPLE/")
    assert "/us-west-2/bedrock/aws4_request" in auth
    assert seen["headers"]["x-amz-date"] != "20200101T000000Z"
    assert "x-api-key" not in seen["headers"]


def test_mantle_signed_for_its_own_service(bedrock: StubBedrock) -> None:
    fwd = _forwarder(bedrock, {**KEYS, "AWS_REGION": "us-east-1"})
    headers = {"anthropic-version": "2023-06-01", "Content-Type": "application/json"}
    fwd.send("POST", "/anthropic/v1/messages", b"{}", headers)
    seen = bedrock.seen[0]
    assert "/us-east-1/bedrock-mantle/aws4_request" in seen["headers"]["authorization"]
    assert seen["headers"]["anthropic-version"] == "2023-06-01"


def test_developers_bearer_token_is_used_as_is(bedrock: StubBedrock) -> None:
    env = {"AWS_BEARER_TOKEN_BEDROCK": "bedrock-key", "AWS_REGION": "us-east-1"}
    fwd = _forwarder(bedrock, env)
    fwd.send("POST", "/model/m/converse", b"{}", {"Authorization": "Bearer x"})
    assert bedrock.seen[0]["headers"]["authorization"] == "Bearer bedrock-key"


def test_bedrock_errors_pass_through_unchanged(bedrock: StubBedrock) -> None:
    bedrock.status = 403
    bedrock.headers = {
        "Content-Type": "application/json",
        "x-amzn-ErrorType": "AccessDeniedException:http://internal/",
    }
    bedrock.body = json.dumps({"message": "not allowed"}).encode()
    fwd = _forwarder(bedrock, {**KEYS, "AWS_REGION": "us-east-1"})
    status, body, headers = fwd.send("POST", "/model/m/converse", b"{}", {})
    assert status == 403
    assert json.loads(body) == {"message": "not allowed"}
    assert headers["x-amzn-ErrorType"].startswith("AccessDeniedException")


def test_bedrock_unreachable_is_not_answered_locally(bedrock: StubBedrock) -> None:
    fwd = _forwarder(bedrock, {**KEYS, "AWS_REGION": "us-east-1"})
    bedrock.server.shutdown()
    bedrock.server.server_close()
    status, body, headers = fwd.send("POST", "/model/m/converse", b"{}", {})
    assert status == 503
    assert headers["x-amzn-ErrorType"] == "ServiceUnavailableException"
    assert b"Bedrock" in body


def test_no_region_is_a_clear_error(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("AWS_REGION", "AWS_DEFAULT_REGION", "AWS_PROFILE", "AWS_CONFIG_FILE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("AWS_CONFIG_FILE", "/nonexistent")
    with pytest.raises(RuntimeError, match="region"):
        Forwarder.from_env({"AWS_BEARER_TOKEN_BEDROCK": "t"})


def test_profile_follows_botocores_order(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    for name in ("AWS_REGION", "AWS_DEFAULT_REGION", "AWS_PROFILE"):
        monkeypatch.delenv(name, raising=False)
    config = tmp_path / "config"
    config.write_text(
        "[profile a]\nregion = eu-west-1\n[profile b]\nregion = us-west-2\n"
    )
    monkeypatch.setenv("AWS_CONFIG_FILE", str(config))
    env = {
        "AWS_BEARER_TOKEN_BEDROCK": "t",
        "AWS_DEFAULT_PROFILE": "a",  # botocore reads this one first
        "AWS_PROFILE": "b",
    }
    assert Forwarder.from_env(env).region == "eu-west-1"


def test_placeholder_or_missing_credentials_are_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", PLACEHOLDER)
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", PLACEHOLDER)
    with pytest.raises(RuntimeError, match="AWS credentials"):
        Forwarder.from_env({"AWS_REGION": "us-east-1"})


def test_a_reply_cut_off_midway_is_an_error_reply(
    bedrock: StubBedrock, monkeypatch: pytest.MonkeyPatch
) -> None:
    import http.client

    def cut(self: http.client.HTTPResponse, amt: int | None = None) -> bytes:
        raise http.client.IncompleteRead(b"{", 99)

    monkeypatch.setattr(http.client.HTTPResponse, "read", cut)
    status, body, _ = _forwarder(bedrock, KEYS | {"AWS_REGION": "us-east-1"}).send(
        "POST", "/model/m/converse", b"{}", {}
    )
    assert status == 503
    assert b"not reachable" in body

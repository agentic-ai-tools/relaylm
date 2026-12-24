"""A loopback HTTP server that answers Bedrock Converse calls with the local model.

It checks no identity, so it never listens off this machine (FR-003), and it
refuses browsers, which can still reach loopback. Each
request is translated to a chat completion on RelayLM's router, and the reply
is translated back.
"""

import http.client
import json
import re
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Mapping
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import TracebackType
from typing import Any
from urllib.parse import unquote

from relaylm.cloud import converse
from relaylm.cloud.env import LOOPBACK
from relaylm.cloud.errors import BedrockError, from_upstream, validation
from relaylm.cloud.forward import Forwarder
from relaylm.cloud.log import CallLog, summarize

_ROUTE = re.compile(r"^/model/(?P<model>[^/]+)/(?P<op>[a-z-]+)$")
# Long generations queue behind other test workers on one local GPU.
DEFAULT_TIMEOUT = 600.0
# Mantle's Anthropic Messages API and its OpenAI-compatible API: the router
# already speaks both, so these are forwarded rather than translated.
_FORWARDED = {"/anthropic/v1/": "anthropic", "/openai/v1/": "openai"}
_PASS_HEADERS = {"anthropic-version", "anthropic-beta", "accept"}
# The server writes these itself for the reply it sends back.
_HOP = {"content-length", "transfer-encoding", "connection", "date", "server"}


class Proxy:
    """`with Proxy(router_url, key) as port:` serves until the block ends."""

    def __init__(
        self,
        router_url: str = "",
        key: str = "",
        *,
        port: int = 0,
        timeout: float = DEFAULT_TIMEOUT,
        forwarder: Forwarder | None = None,
        log: CallLog | None = None,
    ) -> None:
        """Answers locally through the router, or, given a `forwarder`, sends
        every call to Bedrock instead. Each call goes to `log` when given.
        OSError when `port` is taken."""
        self.router_url = router_url.rstrip("/")
        self.key = key
        self.timeout = timeout
        self.forwarder = forwarder
        self.log = log
        self.server = ThreadingHTTPServer((LOOPBACK, port), _handler(self))
        self.server.daemon_threads = True

    @property
    def port(self) -> int:
        return int(self.server.server_address[1])

    def __enter__(self) -> int:
        threading.Thread(
            target=self.server.serve_forever, args=(0.05,), daemon=True
        ).start()  # short poll: shutdown returns quickly
        return self.port

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.server.shutdown()
        self.server.server_close()

    def converse(self, body: dict[str, Any]) -> tuple[converse.Reply, list[str]]:
        """The local model's Converse reply, and the settings it ignored."""
        try:
            request, ignored = converse.to_openai(body)
        except _MALFORMED as exc:
            raise validation(f"The request body is malformed: {exc!r}.") from exc
        structured = "response_format" in request
        started = time.monotonic()
        completion = self._chat(request)
        latency = int((time.monotonic() - started) * 1000)
        try:
            return converse.from_openai(completion, latency, structured), ignored
        except _MALFORMED as exc:
            raise _bad_reply() from exc

    def record(
        self,
        path: str,
        raw: bytes,
        status: int,
        reply: bytes,
        headers: Mapping[str, str],
        started: float,
        *,
        ignored: list[str] | None = None,
        bad_json: bool | None = None,
    ) -> None:
        if self.log is None:
            return
        api, model = _describe(path)
        request = _parse(raw)
        fields = summarize(api, model, request, status, reply, headers)
        if bad_json is not None:
            fields["bad_json"] = bad_json  # the translator knows better
        latency = int((time.monotonic() - started) * 1000)
        self.log.write(
            fields, latency_ms=latency, ignored=ignored, request=raw, reply=reply
        )

    def forward(
        self, method: str, path: str, raw: bytes, headers: Mapping[str, str]
    ) -> tuple[int, bytes, str] | None:
        """Pass a Messages or OpenAI call to the router as `local`.

        Returns (status, body, content type), router errors included as they
        are, or None when the router can't be reached.
        """
        data = None
        if raw:
            body = json.loads(raw)
            if isinstance(body, dict) and "model" in body:
                body["model"] = converse.LOCAL_MODEL  # every model id is the local one
            data = json.dumps(body).encode()
        send = {"Authorization": f"Bearer {self.key}"}  # never the app's own key
        if data is not None:
            send["Content-Type"] = "application/json"
        send.update({k: v for k, v in headers.items() if k.lower() in _PASS_HEADERS})
        req = urllib.request.Request(
            f"{self.router_url}{path}", data=data, headers=send, method=method
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                ctype = resp.headers.get("Content-Type", "application/json")
                reply = resp.read()
                if path.endswith("/messages") and b"cache_control" not in raw:
                    reply = _uncached(reply)
                return resp.status, reply, ctype
        except urllib.error.HTTPError as exc:
            ctype = exc.headers.get("Content-Type", "application/json")
            return exc.code, exc.read(), ctype
        except (OSError, http.client.HTTPException):  # down, or cut off mid-reply
            return None

    def _chat(self, request: dict[str, Any]) -> dict[str, Any]:
        req = urllib.request.Request(
            f"{self.router_url}/v1/chat/completions",
            data=json.dumps(request).encode(),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.key}",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                result: dict[str, Any] = json.loads(resp.read())
                return result
        except urllib.error.HTTPError as exc:
            raise from_upstream(exc.code, exc.read().decode(errors="replace")) from exc
        except TimeoutError as exc:
            raise BedrockError(
                408, "ModelTimeoutException", "The local model took too long."
            ) from exc
        except (urllib.error.URLError, ConnectionError, OSError) as exc:
            raise BedrockError(
                503,
                "ServiceUnavailableException",
                "RelayLM's router is not reachable. Is `relaylm setup` running?",
            ) from exc
        except (ValueError, http.client.HTTPException) as exc:
            raise _bad_reply() from exc


# What reading JSON of an unexpected shape raises.
_MALFORMED = (AttributeError, LookupError, TypeError, ValueError)


def _bad_reply() -> BedrockError:
    return BedrockError(
        502,
        "InternalServerException",
        "RelayLM's router sent a reply that is not a chat completion.",
    )


_MAX_REFUSED_BYTES = 1 << 20  # read of a request that is refused anyway
_CACHE_FIELDS = ("cache_read_input_tokens", "cache_creation_input_tokens")


def _uncached(reply: bytes) -> bytes:
    """A Messages reply with the local server's prompt-cache hits counted as
    input, as Bedrock counts them when the request asked for no caching.

    shortcut: JSON replies only; a streamed reply keeps the router's counts.
    Rewrite its message_start event if streaming apps need exact counts.
    """
    body = _parse(reply)
    usage = body.get("usage") if body else None
    if not isinstance(usage, dict) or not any(usage.get(f) for f in _CACHE_FIELDS):
        return reply
    usage["input_tokens"] = (usage.get("input_tokens") or 0) + sum(
        usage.pop(f, None) or 0 for f in _CACHE_FIELDS
    )
    return json.dumps(body).encode()


def _parse(raw: bytes) -> dict[str, Any] | None:
    try:
        body = json.loads(raw) if raw else None
    except ValueError:
        return None
    return body if isinstance(body, dict) else None


def _describe(path: str) -> tuple[str, str | None]:
    """(API, requested model) for a proxy path; the model may be in the body."""
    path = path.split("?", 1)[0]
    if match := _ROUTE.match(path):
        return match["op"], unquote(match["model"])
    if path.startswith("/anthropic/"):
        return ("messages" if path.endswith("/messages") else "anthropic"), None
    if path.startswith("/openai/"):
        return "openai", None
    return path, None


def _handler(proxy: Proxy) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args: Any) -> None:
            pass  # the call log (not stderr) is where calls are recorded

        def _send(self, status: int, body: bytes, headers: dict[str, str]) -> None:
            self.send_response(status)
            for name, value in headers.items():
                self.send_header(name, value)
            self.send_header("Content-Length", str(len(body)))
            try:
                self.end_headers()
                self.wfile.write(body)
            except ConnectionError:
                # The app stopped waiting (boto3 does after 60 s); the call was
                # still made, so the caller goes on to log it.
                self.close_connection = True

        def _bedrock(self, fwd: Forwarder, method: str) -> None:
            raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            started = time.monotonic()
            status, body, headers = fwd.send(
                method, self.path, raw, dict(self.headers.items())
            )
            kept = {k: v for k, v in headers.items() if k.lower() not in _HOP}
            self._send(status, body, kept)
            if method == "POST":
                proxy.record(self.path, raw, status, body, headers, started)

        def _forward(self, method: str) -> bool:
            """Handle a Messages or OpenAI path; False when it is neither."""
            path = self.path.split("?", 1)[0]
            api = next((a for p, a in _FORWARDED.items() if path.startswith(p)), None)
            if api is None:
                return False
            raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            router_path = "/v1/" + path.split("/v1/", 1)[1]
            started = time.monotonic()
            try:
                result = proxy.forward(
                    method, router_path, raw, dict(self.headers.items())
                )
            except ValueError:
                self._api_error(api, 400, "The request body is not valid JSON.")
                return True
            if result is None:
                status, body = self._api_error(
                    api,
                    503,
                    "RelayLM's router is not reachable. Is `relaylm setup` running?",
                )
            else:
                status, body, ctype = result
                self._send(status, body, {"Content-Type": ctype})
            if method == "POST":
                proxy.record(self.path, raw, status, body, {}, started)
            return True

        def _api_error(self, api: str, status: int, message: str) -> tuple[int, bytes]:
            if api == "anthropic":
                kind = "api_error" if status >= 500 else "invalid_request_error"
                obj: dict[str, Any] = {
                    "type": "error",
                    "error": {"type": kind, "message": message},
                }
            else:
                obj = {"error": {"message": message, "type": "api_error", "code": None}}
            body = json.dumps(obj).encode()
            self._send(status, body, {"Content-Type": "application/json"})
            return status, body

        def _from_browser(self) -> bool:
            """Refuse web pages, which can reach loopback too (DNS rebinding
            gives them the wrong Host). SDKs send our Host and no Origin."""
            hosts = {f"{LOOPBACK}:{proxy.port}", f"localhost:{proxy.port}"}
            if self.headers.get("Host") in hosts and "Origin" not in self.headers:
                return False
            err = BedrockError(
                403,
                "AccessDeniedException",
                "The RelayLM proxy answers only local SDK calls, not browsers.",
            )
            # Windows drops the reply when a connection closes with input unread.
            length = int(self.headers.get("Content-Length") or 0)
            self.rfile.read(max(0, min(length, _MAX_REFUSED_BYTES)))
            self._send(err.status, err.body(), err.headers())
            return True

        def do_GET(self) -> None:
            if self._from_browser():
                return
            if proxy.forwarder:
                self._bedrock(proxy.forwarder, "GET")
            elif not self._forward("GET"):
                err = BedrockError(
                    404,
                    "UnknownOperationException",
                    f"{self.path} is not served by the RelayLM local stack.",
                )
                self._send(err.status, err.body(), err.headers())

        def do_POST(self) -> None:
            if self._from_browser():
                return
            if proxy.forwarder:
                self._bedrock(proxy.forwarder, "POST")
                return
            if self._forward("POST"):
                return
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(length)
            started = time.monotonic()
            try:
                match = _ROUTE.match(self.path.split("?", 1)[0])
                if match is None:
                    raise BedrockError(
                        404,
                        "UnknownOperationException",
                        f"{self.path} is not served by the RelayLM local stack.",
                    )
                if match["op"] != "converse":
                    raise validation(
                        f"{match['op']} is not supported by the RelayLM local stack "
                        "(Converse only)."
                    )
                try:
                    body = json.loads(raw or b"{}")
                except ValueError as exc:
                    raise validation("The request body is not valid JSON.") from exc
                reply, ignored = proxy.converse(body)  # every model id is the local one
            except BedrockError as err:
                self._send(err.status, err.body(), err.headers())
                proxy.record(
                    self.path, raw, err.status, err.body(), err.headers(), started
                )
                return
            out = json.dumps(reply.body).encode()
            self._send(200, out, {"Content-Type": "application/json"})
            proxy.record(
                self.path,
                raw,
                200,
                out,
                {},
                started,
                ignored=ignored,
                bad_json=reply.bad_json,
            )

    return Handler

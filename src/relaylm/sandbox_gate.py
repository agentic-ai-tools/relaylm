"""The sandbox's only way out: model calls, and HTTPS to the allowed hosts.

Whatever arrives here is untrusted. Each connection carries one request. A
model call is taken apart and sent on as a new request, with RelayLM's own key
and only the headers and paths named below. `CONNECT` opens a tunnel to port
443 of a host in the allow list, at an address checked to be public.
"""

import contextlib
import ipaddress
import json
import re
import socket
import threading
import urllib.error
import urllib.request
from collections.abc import Collection
from http.server import BaseHTTPRequestHandler
from typing import Any

MODEL_PATHS = frozenset(
    f"/v1/{p}"
    for p in (
        "chat/completions", "completions", "responses", "messages",
        "messages/count_tokens", "embeddings", "models",
    )
)  # fmt: skip
_BEDROCK = re.compile(r"/model/[^/]+/[a-z-]+")
_MANTLE = ("/anthropic", "/openai")
_HEADERS = {"accept", "anthropic-beta", "anthropic-version", "content-type"}
_HOP = {"connection", "content-length", "date", "server", "transfer-encoding"}
HOST = re.compile(r"(?=.{1,253}$)([a-z0-9_]([a-z0-9_-]{0,61}[a-z0-9_])?\.)+[a-z0-9-]+")
_MAX_BODY = 64 << 20
_MODEL_TIMEOUT_S = 600.0
_CONNECT_TIMEOUT_S = 15.0
_MAX_REFUSED = 100  # hosts to remember: a program can ask for any number

# Fields whose URL the router, a provider or the model server would fetch from
# outside the sandbox, past the allow list.
_FETCHED = {
    "audio_url", "file_id", "file_url", "image_url", "server_url", "video_url",
}  # fmt: skip
_URL = re.compile(r"\s*[a-z][a-z0-9+.-]*://", re.IGNORECASE)


def allowed(host: str, hosts: Collection[str]) -> bool:
    """`hosts` holds names, and `*.` with a domain for the names under it."""
    parents = (host[i + 1 :] for i, c in enumerate(host) if c == ".")
    return host in hosts or any(f"*.{p}" in hosts for p in parents)


def _public(address: str) -> bool:
    ip = ipaddress.ip_address(address)
    ip = getattr(ip, "ipv4_mapped", None) or ip
    return ip.is_global and not ip.is_multicast


def fetches_url(value: Any) -> bool:
    """True when a request body asks someone outside to fetch a URL."""
    if isinstance(value, list):
        return any(fetches_url(v) for v in value)
    if not isinstance(value, dict):
        return False
    # A tool call's own arguments are only text to the model.
    tool = value.get("type") == "tool_use" or "toolUseId" in value
    if value.get("type") == "url" and _URL.match(str(value.get("url"))):
        return True
    for name, inner in value.items():
        if tool and name == "input":
            continue
        if name in _FETCHED:
            url = inner.get("url") if isinstance(inner, dict) else inner
            if isinstance(url, str) and _URL.match(url):
                return True
        if fetches_url(inner):
            return True
    return False


class Gate:
    """What one sandbox may reach. `router` is (URL, key) for `/v1` calls, None
    without them; `bedrock` the URL of the Bedrock emulation."""

    def __init__(
        self, hosts: Collection[str], router: tuple[str, str] | None, bedrock: str
    ) -> None:
        self.hosts = hosts
        self.router = router
        self.bedrock = bedrock
        self.refused: dict[str, str] = {}  # host: why

    def target(self, path: str) -> tuple[str, str | None] | None:
        """(URL, key) that serves `path`; None when the sandbox may not use it."""
        if path in MODEL_PATHS:
            return self.router
        model = any(path.removeprefix(p) in MODEL_PATHS for p in _MANTLE)
        if model or _BEDROCK.fullmatch(path):
            return self.bedrock, None
        return None

    def refuse(self, host: str, why: str) -> str:
        if len(self.refused) < _MAX_REFUSED:
            self.refused[host] = why
        return f"The RelayLM sandbox does not allow {host}: {why}."

    def connect(self, target: str) -> socket.socket:
        """A connection to `host:443`; PermissionError when it is not allowed,
        OSError when it fails."""
        name, _, port = target.rpartition(":")
        host = name.lower().removesuffix(".")
        if not HOST.fullmatch(host) or host.rsplit(".", 1)[1].isdigit():
            shown = host if re.fullmatch(r"[\w.:\[\]-]{1,80}", host, re.A) else "?"
            raise PermissionError(self.refuse(shown, "it is not a host name"))
        if port != "443":
            shown = port if port.isascii() and port.isdigit() else "?"
            raise PermissionError(
                self.refuse(f"{host}:{shown[:5]}", "only port 443 is open")
            )
        if not allowed(host, self.hosts):
            raise PermissionError(self.refuse(host, "it is not in the allow list"))
        # shortcut: a network that needs a corporate proxy has no route here;
        # tunnel through HTTPS_PROXY when someone needs it.
        found = socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)
        addresses = [str(info[4][0]) for info in found]
        if not addresses or not all(map(_public, addresses)):
            raise PermissionError(self.refuse(host, "it has a private address"))
        problem = OSError("no address")
        for address in addresses:  # the ones checked, not the name again
            try:
                return socket.create_connection((address, 443), _CONNECT_TIMEOUT_S)
            except OSError as exc:
                problem = exc
        raise problem

    def serve(self, sock: socket.socket) -> None:
        """Answer the one request on `sock`."""
        with contextlib.suppress(OSError), sock:
            _Handler(sock, ("sandbox", 0), self)  # type: ignore[arg-type]


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: Gate  # type: ignore[assignment]

    def log_message(self, *args: Any) -> None:
        pass

    def _error(self, status: int, message: str) -> None:
        body = json.dumps({"error": {"message": message, "type": "sandbox"}}).encode()
        self.close_connection = True
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)

    def do_CONNECT(self) -> None:
        self.close_connection = True
        try:
            upstream = self.server.connect(self.path)
        except PermissionError as exc:
            self._error(403, str(exc))
            return
        except OSError as exc:
            self._error(502, f"Connecting to {self.path} failed: {exc}")
            return
        with upstream:
            upstream.settimeout(None)
            self.send_response(200)
            self.end_headers()

            def up() -> None:
                with contextlib.suppress(OSError):
                    while data := self.rfile.read1(65536):
                        upstream.sendall(data)
                    upstream.shutdown(socket.SHUT_WR)

            sending = threading.Thread(target=up, daemon=True)
            sending.start()
            with contextlib.suppress(OSError):
                while data := upstream.recv(65536):
                    self.connection.sendall(data)
            with contextlib.suppress(OSError):
                self.connection.shutdown(socket.SHUT_RDWR)
            sending.join()

    def do_GET(self) -> None:
        self._model(None)

    def do_POST(self) -> None:
        length = self.headers.get("Content-Length") or ""
        if "Transfer-Encoding" in self.headers or not length.isdecimal():
            self._error(411, "The RelayLM sandbox needs a Content-Length.")
            return
        if int(length) > _MAX_BODY:
            self._error(413, "The request is too large for the RelayLM sandbox.")
            return
        try:
            body = json.loads(self.rfile.read(int(length)) or b"{}")
            fetches = fetches_url(body)
        except (ValueError, RecursionError):
            self._error(400, "The request body is not valid JSON.")
            return
        if fetches:
            self._error(
                400,
                "The RelayLM sandbox does not let a model call fetch a URL. "
                "Send the content itself (a data: URL or base64).",
            )
            return
        # Written anew, so what was checked is what the router reads.
        self._model(json.dumps(body).encode())

    def _model(self, data: bytes | None) -> None:
        path = self.path.partition("?")[0]
        target = self.server.target(path)
        if target is None:
            self._error(403, "The RelayLM sandbox allows model calls and HTTPS only.")
            return
        url, key = target
        headers = {k: v for k, v in self.headers.items() if k.lower() in _HEADERS}
        if key:
            headers["Authorization"] = f"Bearer {key}"
        request = urllib.request.Request(url + path, data=data, headers=headers)
        self.close_connection = True
        try:
            reply = urllib.request.urlopen(request, timeout=_MODEL_TIMEOUT_S)
        except urllib.error.HTTPError as exc:
            reply = exc
        except (OSError, ValueError) as exc:
            self._error(502, f"RelayLM's router did not answer: {exc}")
            return
        with reply:
            self.send_response(reply.status)
            for name, value in reply.headers.items():
                if name.lower() not in _HOP:
                    self.send_header(name, value)
            self.send_header("Connection", "close")
            self.end_headers()
            while chunk := reply.read1(65536):  # streamed as it comes
                self.wfile.write(chunk)

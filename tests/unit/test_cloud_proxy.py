"""The proxy answers in Bedrock's shape whatever it is sent (no AWS SDK needed)."""

import http.client
import json
import os
import socket
import struct
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from relaylm.cloud.log import CallLog
from relaylm.cloud.proxy import Proxy

# struct linger: on, 0 seconds (two shorts on Windows, two ints elsewhere).
LINGER_0 = struct.pack("hh" if os.name == "nt" else "ii", 1, 0)


def _post(body, router_reply=b"{}"):
    class Router(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(200)
            self.send_header("Content-Length", str(len(router_reply)))
            self.end_headers()
            self.wfile.write(router_reply)

        def log_message(self, *args):
            pass

    router = HTTPServer(("127.0.0.1", 0), Router)
    threading.Thread(target=router.serve_forever, args=(0.05,), daemon=True).start()
    try:
        with Proxy(f"http://127.0.0.1:{router.server_port}", "k") as port:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
            conn.request("POST", "/model/m/converse", json.dumps(body))
            resp = conn.getresponse()
            return resp.status, json.loads(resp.read())["message"]
    finally:
        router.shutdown()
        router.server_close()


@pytest.mark.parametrize(
    "body",
    [
        [1],
        {"messages": "hi"},
        {"messages": [{"role": "user", "content": [{"toolResult": {"content": []}}]}]},
        {"messages": [{"role": "user", "content": [{"toolUse": {"name": "f"}}]}]},
    ],
)
def test_a_malformed_request_is_a_400(body):
    assert _post(body)[0] == 400


@pytest.mark.parametrize("reply", [b"<html>", b"[]", b'{"choices": []}'])
def test_a_bad_router_reply_is_a_502(reply):
    ok = {"messages": [{"role": "user", "content": [{"text": "hi"}]}]}
    status, message = _post(ok, reply)
    assert status == 502 and "router" in message


@pytest.mark.parametrize("path", ["/model/m/converse", "/anthropic/v1/messages"])
def test_a_call_the_app_gave_up_on_is_still_logged(path, tmp_path, capfd):
    """boto3 stops waiting after 60 s by default; a local model can take longer."""
    asked, gone = threading.Event(), threading.Event()
    reply = {"choices": [{"message": {"content": "x" * 100_000}}]}

    class Router(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            asked.set()
            gone.wait(10)
            body = json.dumps(reply).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    router = HTTPServer(("127.0.0.1", 0), Router)
    threading.Thread(target=router.serve_forever, args=(0.05,), daemon=True).start()
    log = CallLog(tmp_path / "calls.jsonl", run="r", target="local")
    body = {"messages": [{"role": "user", "content": [{"text": "hi"}]}]}
    try:
        with Proxy(f"http://127.0.0.1:{router.server_port}", "k", log=log) as port:
            app = socket.create_connection(("127.0.0.1", port))
            raw = json.dumps(body).encode()
            head = f"POST {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n"
            app.sendall(f"{head}Content-Length: {len(raw)}\r\n\r\n".encode() + raw)
            assert asked.wait(10)
            # Closed with a reset, as a client that timed out may do.
            app.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, LINGER_0)
            app.close()
            gone.set()
            deadline = time.monotonic() + 5
            while not log.records and time.monotonic() < deadline:
                time.sleep(0.02)
    finally:
        router.shutdown()
        router.server_close()
    assert [r["status"] for r in log.records] == [200]
    assert "Traceback" not in capfd.readouterr().err

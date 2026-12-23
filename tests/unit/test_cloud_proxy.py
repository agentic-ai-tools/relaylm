"""The proxy answers in Bedrock's shape whatever it is sent (no AWS SDK needed)."""

import http.client
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from relaylm.cloud.proxy import Proxy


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

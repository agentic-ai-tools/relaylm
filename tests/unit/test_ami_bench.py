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


def streaming_server(tokens=128, first_s=0.5, decode_s=4.0, models=True):
    """A fake OpenAI server: after `first_s`, `tokens` chunks over `decode_s`."""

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

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Connection", "close")
            self.end_headers()
            time.sleep(first_s)
            for i in range(tokens):
                if i:
                    time.sleep(decode_s / tokens)
                chunk = {"choices": [{"delta": {"content": "tok"}}]}
                self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                self.wfile.flush()
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
            self.close_connection = True

        def log_message(self, *a):
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


@pytest.fixture
def log_dir(monkeypatch, tmp_path):
    monkeypatch.setattr(telemetry, "CONFIG_DIR", tmp_path)
    monkeypatch.setattr(profiler, "hardware_key", lambda d: "hw")

    def no_probe(d, refresh=False):
        raise AssertionError("bench must not run the disk and RAM probe")

    monkeypatch.setattr(profiler, "profile_topology", no_probe)
    monkeypatch.setattr("relaylm.config.loader.load_config", lambda: {})
    return tmp_path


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
    lines = (log_dir / "telemetry.jsonl").read_text().splitlines()
    assert len(lines) == 1
    event = json.loads(lines[0])
    assert event["model"] == "fake/model" and event["hardware"] == "hw"
    assert event["backend"] is None and event["outcome"] == "ok"


# FS-007.6.3
def test_bench_without_a_server_fails_cleanly(log_dir):
    result = runner.invoke(app, ["bench", "--url", "http://127.0.0.1:9/v1"])
    assert result.exit_code == 1
    assert "Traceback" not in result.output
    assert not (log_dir / "telemetry.jsonl").exists()

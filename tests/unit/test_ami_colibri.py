import http.server
import json
import os
import socket
import stat
import subprocess
import sys
import threading

import pytest

from relaylm.ami.backends import base, colibri
from relaylm.ami.planner import Plan

from .test_ami_planner import arch

# Colibrì runs as a host process on Linux and WSL2; native Windows is deferred.
pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="POSIX processes")

CTX = 16384
STREAM = Plan(
    "stream-experts",
    CTX,
    (("resident", "ram", 18.2), ("experts", "nvme", 390.0), ("kv", "ram", 1.1)),
    cache_gb=6.0,
)

FAKE_COLI = """#!/usr/bin/env python3
import http.server, json, os, signal, sys, tempfile, time
args = sys.argv[1:]
port = int(args[args.index("--port") + 1])
pidfile = os.path.join(tempfile.gettempdir(), f"coli-serve-{port}.pid")
if args[0] == "stop":
    with open(pidfile) as f:
        os.kill(int(f.read().split()[0]), signal.SIGTERM)
    sys.exit(0)
with open(pidfile, "w") as f:
    f.write(f"{os.getpid()}\\n")
print("loading experts", flush=True)
time.sleep(2)
class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        body = json.dumps({"data": [{"id": "fake"}]}).encode()
        self.send_response(200)
        self.end_headers()
        self.wfile.write(body)
    def log_message(self, *a):
        pass
http.server.HTTPServer(("127.0.0.1", port), H).serve_forever()
"""


def _executable(path, text="#!/bin/sh\n"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _model_dir(tmp_path, model_type="qwen3_moe"):
    d = tmp_path / "my models" / "qwen3"
    d.mkdir(parents=True)
    (d / "config.json").write_text(json.dumps({"model_type": model_type}))
    return d


# FS-006.6.3
def test_finder_order(monkeypatch, tmp_path):
    on_path = _executable(tmp_path / "bin" / "coli")
    monkeypatch.setenv("PATH", str(on_path.parent))
    monkeypatch.setattr(colibri.Path, "home", lambda: tmp_path / "home")
    assert colibri.find_coli({}) == on_path
    configured = _executable(tmp_path / "opt" / "coli")
    config = {"ami": {"colibri": {"path": str(configured)}}}
    assert colibri.find_coli(config) == configured
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    assert colibri.find_coli({}) is None
    cloned = _executable(tmp_path / "home" / "colibri" / "c" / "coli")
    assert colibri.find_coli({}) == cloned


# FS-006.6.3
def test_can_run_reasons(monkeypatch, tmp_path):
    model = arch(str(_model_dir(tmp_path)), total=700.0, resident=20.0,
                 experts=256, per_token=8)  # fmt: skip
    monkeypatch.setattr(colibri, "find_coli", lambda config: None)
    b = colibri.ColibriBackend(config={})
    assert "coli" in b.can_run(model, STREAM)
    monkeypatch.setattr(colibri, "find_coli", lambda config: tmp_path / "coli")
    b = colibri.ColibriBackend(config={})
    assert b.can_run(model, STREAM) is None
    layers = Plan("gpu-layers", CTX, (("resident", "gpu", 2.0),), gpu_layers=4)
    assert "gpu-layers" in b.can_run(model, layers)
    assert "local model folder" in b.can_run(arch("org/Hub-Model"), STREAM)
    other = arch(str(_model_dir(tmp_path / "x", "llama")))
    assert "local model folder" in b.can_run(other, STREAM)


# FS-006.6.4
def test_colibri_args(tmp_path):
    model_dir = tmp_path / "my models; rm -rf ~"
    args = colibri.colibri_args(STREAM, model_dir, 8001)
    # Flags of `coli serve` in Colibrì v2.4.0 (c/coli, main()).
    assert args == [
        "serve", "--model", str(model_dir), "--host", "127.0.0.1",
        "--port", "8001", "--ram", "26", "--ctx", str(CTX), "--gpu", "none",
    ]  # fmt: skip
    parts = (("resident", "gpu", 7.5), ("experts", "nvme", 390.0))
    gpu = Plan("stream-experts", CTX, parts, cache_gb=4.0)
    assert colibri.colibri_args(gpu, model_dir, 8001)[-4:] == [
        "--gpu", "0", "--vram", "7.5"
    ]  # fmt: skip


@pytest.fixture
def fake(monkeypatch, tmp_path):
    monkeypatch.setattr(colibri, "CONFIG_DIR", tmp_path / "config")
    coli = _executable(tmp_path / "bin" / "coli", FAKE_COLI)
    monkeypatch.setattr(colibri, "find_coli", lambda config: coli)
    b = colibri.ColibriBackend(config={}, port=_free_port())
    yield b
    b.stop()


# FS-006.6.5
def test_start_waits_for_health_and_stop_ends_it(fake, tmp_path):
    model = arch(str(_model_dir(tmp_path)))
    ticks = []
    fake.start(fake.configure(model, STREAM), on_tick=ticks.append, poll=0.2)
    assert fake.health()
    pid = int((tmp_path / "config" / "colibri.pid").read_text())
    assert ticks and "loading experts" in ticks[-1]
    fake.stop()
    assert not fake.health()
    assert not (tmp_path / "config" / "colibri.pid").exists()
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)


# FS-006.6.5
def test_restart_replaces_our_old_server(fake, tmp_path):
    launch = fake.configure(arch(str(_model_dir(tmp_path))), STREAM)
    fake.start(launch, poll=0.2)
    old = int((tmp_path / "config" / "colibri.pid").read_text())
    fake.start(launch, poll=0.2)
    assert int((tmp_path / "config" / "colibri.pid").read_text()) != old
    with pytest.raises(ProcessLookupError):
        os.kill(old, 0)


# FS-006.6.5
def test_start_refuses_a_port_held_by_another_server(monkeypatch, tmp_path):
    monkeypatch.setattr(colibri, "CONFIG_DIR", tmp_path / "config")
    monkeypatch.setattr(colibri, "find_coli", lambda config: tmp_path / "coli")
    srv = _server({"content": "hi"})
    try:
        b = colibri.ColibriBackend(config={}, port=srv.server_port)
        with pytest.raises(RuntimeError, match="in use"):
            b.start(b.configure(arch(str(_model_dir(tmp_path))), STREAM))
        assert not (tmp_path / "config" / "colibri.pid").exists()
    finally:
        srv.shutdown()


def test_stop_ends_our_own_server_without_proc(fake, tmp_path, monkeypatch):
    """macOS has no /proc to identify the process: our own child is still ours."""
    fake.start(fake.configure(arch(str(_model_dir(tmp_path))), STREAM), poll=0.2)
    monkeypatch.setattr(colibri, "_is_coli_serve", lambda pid: False)
    fake.stop()
    assert not fake.health()
    assert not (tmp_path / "config" / "colibri.pid").exists()


# FS-006.6.5
def test_stop_ignores_a_pid_that_is_not_coli(fake, tmp_path):
    other = subprocess.Popen(["sleep", "30"])
    try:
        (tmp_path / "config").mkdir(parents=True)
        (tmp_path / "config" / "colibri.pid").write_text(str(other.pid))
        fake.stop()
        assert other.poll() is None
    finally:
        other.kill()
        other.wait()


def _server(reply):
    class H(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self._send({"data": [{"id": "m"}]})

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            self._send({"choices": [{"message": reply}]})

        def _send(self, doc):
            body = json.dumps(doc).encode()
            self.send_response(200)
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass

    srv = http.server.HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


# FS-006.6.6
def test_tool_probe_and_refusal(monkeypatch):
    call = {"tool_calls": [{"type": "function", "function": {"name": "get_weather"}}]}
    srv = _server({"role": "assistant", "content": None, **call})
    url = f"http://127.0.0.1:{srv.server_port}/v1"
    assert base.probe_tool_calls(url) is True
    srv.shutdown()
    srv = _server({"role": "assistant", "content": "It is sunny."})
    url = f"http://127.0.0.1:{srv.server_port}/v1"
    assert base.probe_tool_calls(url) is False
    srv.shutdown()
    monkeypatch.setattr(colibri, "find_coli", lambda config: None)
    b = colibri.ColibriBackend(config={})
    assert b.capabilities().tool_calls is False
    assert base.agent_refusal(b) == "colibri cannot make tool calls"

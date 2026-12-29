import http.server
import json
import os
import socket
import stat
import subprocess
import sys
import threading
import time

import pytest

from relaylm import engines, process
from relaylm.ami.backends import base, colibri
from relaylm.ami.backends.colibri import install_release  # before conftest's patch
from relaylm.ami.planner import Plan

from .test_ami_artifacts import safetensors
from .test_ami_planner import arch

WINDOWS = sys.platform == "win32"
needs_gateway = pytest.mark.skipif(WINDOWS, reason="no gateway to bind on Windows")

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
if args == ["--version"]:
    sys.exit(print("colibri 2.4.0"))
if args[0] == "doctor":
    sys.exit(0)  # no report: the version's model types decide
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
host = args[args.index("--host") + 1]
http.server.HTTPServer((host, port), H).serve_forever()
"""


def _executable(path, text="#!/bin/sh\n"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


def _pid(tmp_path):
    return int((tmp_path / "config" / "colibri.pid").read_text().split()[0])


def _gone(pid):
    if WINDOWS:  # os.kill(pid, 0) sends Ctrl-C there
        return process.started_at(pid) is None
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    return False


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _model_dir(tmp_path, model_type="qwen3_moe", meta=True, **config):
    """A model folder; `meta`: as Colibrì's converter writes it."""
    d = tmp_path / "my models" / "qwen3"
    d.mkdir(parents=True)
    (d / "config.json").write_text(json.dumps({"model_type": model_type, **config}))
    safetensors(d / "model.safetensors")
    if meta:
        (d / "qwen36_meta.json").write_text("{}")
    return d


NATIVE = ["full_attention" if i % 4 == 3 else "linear_attention" for i in range(8)]


# FS-006.6.30: a folder the qwen36 engine refuses is never planned on Colibrì
@pytest.mark.parametrize(
    "model_type, meta, config, refused",
    [
        ("qwen3_moe", False, {}, "GGUF"),  # a raw Qwen3 download
        ("qwen3", False, {"layer_types": ["full_attention"] * 8}, "GGUF"),
        ("qwen3_moe", True, {}, None),  # converted
        ("qwen3_5_moe", False, {"layer_types": NATIVE}, None),  # Qwen3.6 as shipped
        ("qwen3_5_moe", False, {"layer_types": NATIVE, "quantization": {}}, "MLX"),
        ("glm", False, {}, None),  # another engine: not this rule
    ],
)
def test_raw_folder_the_engine_refuses(
    monkeypatch, tmp_path, model_type, meta, config, refused
):
    b = _backend(monkeypatch, tmp_path)
    model = arch(str(_model_dir(tmp_path, model_type, meta, **config)))
    why = b.can_run(model, STREAM)
    if refused is None:
        assert why is None
    else:
        assert refused in why and "my models" in why


# FS-006.6.3
def test_finder_order(monkeypatch, tmp_path):
    on_path = _executable(tmp_path / "bin" / "coli")
    _executable(tmp_path / "bin" / "coli.cmd")  # beside it in every release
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
# FS-006.6.19: a supported folder, refused for the gpu-layers policy
def test_can_run_reasons(monkeypatch, tmp_path):
    model = arch(str(_model_dir(tmp_path)), total=700.0, resident=20.0,
                 experts=256, per_token=8)  # fmt: skip
    monkeypatch.setattr(colibri, "find_coli", lambda config: None)
    b = colibri.ColibriBackend(config={})
    assert "coli" in b.can_run(model, STREAM)
    coli = _executable(tmp_path / "bin" / "coli", FAKE_IMPORT)
    monkeypatch.setattr(colibri, "find_coli", lambda config: coli)
    b = colibri.ColibriBackend(config={})
    assert b.can_run(model, STREAM) is None
    layers = Plan("gpu-layers", CTX, (("resident", "gpu", 2.0),))
    assert "gpu-layers" in b.can_run(model, layers)


def _backend(monkeypatch, tmp_path, coli=None):
    monkeypatch.setattr(colibri, "CONFIG_DIR", tmp_path / "config")
    coli = coli or _executable(tmp_path / "bin" / "coli", FAKE_IMPORT)
    monkeypatch.setattr(colibri, "find_coli", lambda config: coli)
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hub"))
    monkeypatch.delenv("HF_HOME", raising=False)
    monkeypatch.setattr(colibri.Path, "home", lambda: tmp_path / "home")
    return colibri.ColibriBackend(config={}, port=_free_port())


def _model_arg(launch):
    return launch.args[launch.args.index("--model") + 1]


# FS-006.6.11
def test_hub_id_runs_from_its_cached_snapshot(monkeypatch, tmp_path):
    b = _backend(monkeypatch, tmp_path)
    snap = tmp_path / "hub" / "models--Qwen--Qwen3.6-35B-A3B" / "snapshots" / "abc"
    snap.mkdir(parents=True)
    config = {"model_type": "qwen3_5_moe", "layer_types": NATIVE}
    (snap / "config.json").write_text(json.dumps(config))
    safetensors(snap / "model.safetensors")
    model = arch("Qwen/Qwen3.6-35B-A3B")
    assert b.can_run(model, STREAM) is None
    assert _model_arg(b.configure(model, STREAM)) == str(snap)


# FS-006.6.12, FS-006.6.15
def test_unrunnable_models_name_why(monkeypatch, tmp_path):
    b = _backend(monkeypatch, tmp_path)
    missing = b.can_run(arch("org/Hub-Model"), STREAM)
    assert "org/Hub-Model" in missing and "hf download org/Hub-Model" in missing
    assert str(tmp_path / "hub") in missing
    llama = arch(str(_model_dir(tmp_path / "x", "llama")))
    assert "'llama'" in b.can_run(llama, STREAM)
    (tmp_path / "w.safetensors").write_text("")
    assert "w.safetensors" in b.can_run(arch(str(tmp_path / "w.safetensors")), STREAM)
    with pytest.raises(ValueError, match="llama"):
        b.configure(llama, STREAM)


# `coli --version`, `coli doctor --json` and `coli import`, as v2.4.0 answers them.
FAKE_IMPORT = """#!/usr/bin/env python3
import json, os, sys
args = sys.argv[1:]
if args == ["--version"]:
    print(os.environ.get("COLI_VERSION", "colibri 2.4.0"))
    sys.exit(int(os.environ.get("COLI_VERSION_RC", "0")))
if args[0] == "doctor":
    with open(os.environ.get("DOCTOR_LOG", os.devnull), "a") as f:
        f.write(" ".join(args) + "\\n")
    print(os.environ.get("DOCTOR_JSON", ""))
    sys.exit(0)
if args[0] == "build":
    with open(os.environ.get("BUILD_LOG", os.devnull), "a") as f:
        f.write(" ".join(args) + "\\n")
    print("make -C c qwen36")
    if os.environ.get("BUILD_FAIL"):
        print("fatal error: omp.h: No such file or directory", file=sys.stderr)
        sys.exit(2)
    sys.exit(0)
with open(os.environ.get("IMPORT_LOG", os.devnull), "a") as f:
    f.write(" ".join(args) + "\\n")
if os.environ.get("IMPORT_FAIL"):
    os.makedirs(args[args.index("--out") + 1])
    print("unknown GGUF architecture: foo", file=sys.stderr)
    sys.exit(1)
out = args[args.index("--out") + 1]
os.makedirs(out, exist_ok=True)  # as tools/gguf_import.py does
with open(os.path.join(out, "config.json"), "w") as f:
    source = {"source": sys.argv[2]}
    json.dump({"model_type": "qwen3_moe", "colibri_gguf": source}, f)
with open(os.path.join(out, "gguf.json"), "w") as f:
    json.dump({"gguf": sys.argv[2]}, f)
"""


# FS-006.6.13
def test_gguf_is_imported_once(monkeypatch, tmp_path):
    coli = _executable(tmp_path / "bin" / "coli", FAKE_IMPORT)
    monkeypatch.setenv("IMPORT_LOG", str(tmp_path / "imports.log"))
    b = _backend(monkeypatch, tmp_path, coli)
    gguf = tmp_path / "m-Q4_K_M.gguf"
    gguf.write_text("GGUF")
    model = arch(str(gguf))
    assert b.can_run(model, STREAM) is None
    folder = _model_arg(b.configure(model, STREAM))
    assert folder.startswith(str(tmp_path / "config" / "colibri"))
    assert folder.endswith(".colibri")
    assert _model_arg(b.configure(model, STREAM)) == folder
    log = (tmp_path / "imports.log").read_text().splitlines()
    assert log == [f"import {gguf} --out {folder}"]


def _user_import(folder, source, gguf):
    """What `coli import` of `source` leaves; `gguf` is the file it reads."""
    folder.mkdir(exist_ok=True)
    config = {"model_type": "qwen3_moe", "colibri_gguf": {"source": str(source)}}
    (folder / "config.json").write_text(json.dumps(config))
    (folder / "gguf.json").write_text(json.dumps({"gguf": gguf}))
    return folder


# FS-006.6.51
def test_an_import_the_user_made_is_used(monkeypatch, tmp_path):
    monkeypatch.setenv("IMPORT_LOG", str(tmp_path / "imports.log"))
    b = _backend(monkeypatch, tmp_path)
    parts = [tmp_path / f"m-Q4_K_M-0000{i}-of-00002.gguf" for i in (1, 2)]
    for path in (*parts, tmp_path / "v1.5.gguf"):
        path.write_text("GGUF")
    # `coli import` leaves the part number out of the folder's name.
    for gguf, name in ((parts[0], "m-Q4_K_M"), (tmp_path / "v1.5.gguf", "v1.5")):
        folder = _user_import(tmp_path / f"{name}.colibri", gguf, str(gguf))
        assert _model_arg(b.configure(arch(str(gguf)), STREAM)) == str(folder)
    # `--mode copy` names the copy it wrote in the folder, not the GGUF.
    gguf = tmp_path / "v1.5.gguf"
    (folder / "model.colibri.gguf").write_text("GGUF")
    _user_import(folder, gguf, "model.colibri.gguf")
    assert _model_arg(b.configure(arch(str(gguf)), STREAM)) == str(folder)
    assert not (tmp_path / "imports.log").exists()


# FS-006.6.52
def test_an_import_of_another_gguf_is_not_used(monkeypatch, tmp_path):
    coli = _executable(tmp_path / "bin" / "coli", FAKE_IMPORT)
    b = _backend(monkeypatch, tmp_path, coli)
    whole = tmp_path / "m.gguf"
    parts = [tmp_path / f"m-0000{i}-of-00002.gguf" for i in (1, 2)]
    for path in (whole, *parts):
        path.write_text("GGUF")
    # Both names give m.colibri.
    folder = _user_import(tmp_path / "m.colibri", whole, str(whole))
    assert _model_arg(b.configure(arch(str(whole)), STREAM)) == str(folder)
    ours = _model_arg(b.configure(arch(str(parts[0])), STREAM))
    assert ours.startswith(str(tmp_path / "config" / "colibri"))
    with open(os.path.join(ours, "gguf.json")) as f:
        assert json.load(f)["gguf"] == str(parts[0])


# FS-006.6.14
def test_failed_import_leaves_nothing(monkeypatch, tmp_path):
    coli = _executable(tmp_path / "bin" / "coli", FAKE_IMPORT)
    monkeypatch.setenv("IMPORT_LOG", str(tmp_path / "imports.log"))
    monkeypatch.setenv("IMPORT_FAIL", "1")
    b = _backend(monkeypatch, tmp_path, coli)
    gguf = tmp_path / "m.gguf"
    gguf.write_text("GGUF")
    with pytest.raises(RuntimeError, match="unknown GGUF architecture"):
        b.configure(arch(str(gguf)), STREAM)
    assert list((tmp_path / "config" / "colibri").iterdir()) == []
    assert not (tmp_path / "config" / "colibri.pid").exists()


# FS-006.6.40
def test_interrupted_import_is_imported_again(monkeypatch, tmp_path):
    monkeypatch.setenv("IMPORT_LOG", str(tmp_path / "imports.log"))
    b = _backend(monkeypatch, tmp_path)
    gguf = tmp_path / "m.gguf"
    gguf.write_text("GGUF")
    model = arch(str(gguf))
    folder = colibri.Path(_model_arg(b.configure(model, STREAM)))
    (folder / "gguf.json").unlink()  # written last: the import did not finish
    assert _model_arg(b.configure(model, STREAM)) == str(folder)
    assert len((tmp_path / "imports.log").read_text().splitlines()) == 2
    gguf.unlink()
    why = b.can_run(arch(str(folder)), STREAM)
    assert "m.gguf" in why and "missing" in why


# FS-006.6.40, FS-006.6.37
def test_incomplete_model_says_what_to_do(monkeypatch, tmp_path):
    b = _backend(monkeypatch, tmp_path)
    folder = _model_dir(tmp_path, "glm")
    (folder / "model.safetensors").unlink()
    why = b.can_run(arch(str(folder)), STREAM)
    assert "no model weights" in why and "pass another copy" in why
    assert "hf download" not in why
    (folder / "pytorch_model.bin").write_text("x")
    assert "PyTorch .bin weights" in b.can_run(arch(str(folder)), STREAM)
    snap = tmp_path / "hub" / "models--org--m" / "snapshots" / "abc"
    snap.mkdir(parents=True)
    (snap / "config.json").write_text(json.dumps({"model_type": "glm"}))
    why = b.can_run(arch("org/m"), STREAM)
    assert "no model weights" in why and "`hf download org/m`" in why


# FS-006.6.47
def test_recovery_advice_fetches_what_is_missing(monkeypatch, tmp_path):
    b = _backend(monkeypatch, tmp_path)

    def snapshot(repo, *files):
        snap = tmp_path / "hub" / f"models--{repo.replace('/', '--')}/snapshots/abc"
        for name in files:
            (snap / name).parent.mkdir(parents=True, exist_ok=True)
            (snap / name).write_text("GGUF")

    snapshot("org/m-GGUF", "Q4/m-Q4_K_M-00001-of-00003.gguf", "config.json")
    why = b.can_run(arch("org/m-GGUF/Q4/m-Q4_K_M-00001-of-00003.gguf"), STREAM)
    assert '`hf download org/m-GGUF --include "Q4/m-Q4_K_M-*-of-00003.gguf"`' in why
    # The catalog names a registry GGUF by its base model; the file is elsewhere.
    snapshot("Qwen/Qwen3-8B-GGUF", "Qwen3-8B-Q4_K_M-00001-of-00002.gguf")
    why = b.can_run(arch("Qwen/Qwen3-8B Q4_K_M"), STREAM)
    assert '`hf download Qwen/Qwen3-8B-GGUF --include "*Q4_K_M*"`' in why
    # Nothing is missing: name the file, never download the whole repo.
    why = b.can_run(arch("org/m-GGUF"), STREAM)
    assert "GGUF file" in why and "hf download" not in why
    local = tmp_path / "ggufs"
    local.mkdir()
    (local / "m.gguf").write_text("GGUF")
    why = b.can_run(arch(str(local)), STREAM)
    assert "GGUF file" in why and "restore" not in why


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
    pid = _pid(tmp_path)
    assert ticks and "loading experts" in ticks[-1]
    fake.stop()
    assert not fake.health()
    assert not (tmp_path / "config" / "colibri.pid").exists()
    assert _gone(pid)


# FS-006.6.5
def test_restart_replaces_our_old_server(fake, tmp_path):
    launch = fake.configure(arch(str(_model_dir(tmp_path))), STREAM)
    fake.start(launch, poll=0.2)
    old = _pid(tmp_path)
    fake.start(launch, poll=0.2)
    assert _pid(tmp_path) != old
    assert _gone(old)


# FS-006.6.5
def test_start_refuses_a_port_held_by_another_server(monkeypatch, tmp_path):
    monkeypatch.setattr(colibri, "CONFIG_DIR", tmp_path / "config")
    coli = _executable(tmp_path / "bin" / "coli", FAKE_IMPORT)
    monkeypatch.setattr(colibri, "find_coli", lambda config: coli)
    srv = _server({"content": "hi"})
    try:
        b = colibri.ColibriBackend(config={}, port=srv.server_port)
        with pytest.raises(RuntimeError, match="in use"):
            b.start(b.configure(arch(str(_model_dir(tmp_path))), STREAM))
        assert not (tmp_path / "config" / "colibri.pid").exists()
    finally:
        srv.shutdown()


def test_stop_ends_our_own_server_without_proc(fake, tmp_path, monkeypatch):
    """An ended child has no command line in /proc: it is still ours to reap."""
    fake.start(fake.configure(arch(str(_model_dir(tmp_path))), STREAM), poll=0.2)
    monkeypatch.setattr(colibri, "is_ours", lambda pid: False)
    fake.stop()
    assert not fake.health()
    assert not (tmp_path / "config" / "colibri.pid").exists()


# FS-006.6.5
def test_stop_ignores_a_pid_that_is_not_coli(fake, tmp_path):
    other = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        (tmp_path / "config").mkdir(parents=True)
        # On Windows the pid is right and the process is not the recorded one.
        for record in (f"{other.pid}", f"{other.pid} 1"):
            (tmp_path / "config" / "colibri.pid").write_text(record)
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


def _version_backend(monkeypatch, tmp_path, out, rc=0):
    monkeypatch.setenv("COLI_VERSION", out or " ")  # Windows drops an empty one
    monkeypatch.setenv("COLI_VERSION_RC", str(rc))
    return _backend(monkeypatch, tmp_path)


# FS-006.6.23: supported, older and unreadable versions
@pytest.mark.parametrize(
    ("out", "rc", "why"),
    [
        ("colibri 2.4.0", 0, None),
        ("colibri v2.4.0", 0, None),
        ("colibri 2.4.1", 0, None),
        ("colibri 2.3.1", 0, "Colibrì 2.3.1 is older than 2.4.0"),
        ("colibri unknown", 0, "could not read Colibrì's version"),
        ("Colibri engine, build 7", 0, "could not read Colibrì's version"),
        ("", 0, "could not read Colibrì's version"),
        ("colibri 2.4.0", 1, "could not read Colibrì's version"),
    ],
)
def test_version_gate(monkeypatch, tmp_path, out, rc, why):
    b = _version_backend(monkeypatch, tmp_path, out, rc)
    reason = b.can_run(arch(str(_model_dir(tmp_path))), STREAM)
    assert reason is None if why is None else why in reason
    if why:
        with pytest.raises(ValueError, match="Colibrì"):
            b.configure(arch(str(tmp_path / "my models" / "qwen3")), STREAM)


# FS-006.6.24: a missing coli is still refused before any version check
def test_missing_coli_names_coli_not_version(monkeypatch, tmp_path):
    monkeypatch.setattr(colibri, "find_coli", lambda config: None)
    b = colibri.ColibriBackend(config={})
    assert "coli was not found" in b.can_run(arch(str(_model_dir(tmp_path))), STREAM)
    assert b.version("stream-experts") is None


# FS-006.6.25: architectures of v2.4.0
@pytest.mark.parametrize("model_type", ["qwen3_moe", "deepseek_v4", "glm", "kimi_k3"])
def test_supported_architectures(monkeypatch, tmp_path, model_type):
    b = _backend(monkeypatch, tmp_path)
    assert b.can_run(arch(str(_model_dir(tmp_path, model_type))), STREAM) is None


def test_unsupported_architecture_names_type_and_version(monkeypatch, tmp_path):
    b = _backend(monkeypatch, tmp_path)
    why = b.can_run(arch(str(_model_dir(tmp_path, "llama"))), STREAM)
    assert "'llama'" in why and "2.4.0" in why


# FS-006.6.26: each version runs its own row; an untested one the newest
def test_capabilities_differ_by_version(monkeypatch, tmp_path):
    monkeypatch.setattr(colibri, "MODEL_TYPES", {
        (2, 4, 0): frozenset({"qwen3_moe"}),
        (2, 6, 0): frozenset({"qwen3_moe", "newfam"}),
    })  # fmt: skip
    folder = _model_dir(tmp_path, "newfam")
    for out, runs in [("colibri 2.5.9", False), ("colibri 2.6.0", True),
                      ("colibri 3.0.0", True)]:  # fmt: skip
        monkeypatch.setenv("COLI_VERSION", out)
        b = _backend(monkeypatch, tmp_path)
        why = b.can_run(arch(str(folder)), STREAM)
        assert (why is None) is runs, (out, why)
        if not runs:
            assert "2.5.9" in why and "'newfam'" in why
    assert b.version_warning() == (
        "Colibrì 3.0.0 is newer than 2.6.0, the newest release RelayLM has tested"
    )
    assert b.version_warning() is None  # once per backend
    assert _backend(monkeypatch, tmp_path).version_warning() is not None
    monkeypatch.setenv("COLI_VERSION", "colibri 2.6.0")
    assert _backend(monkeypatch, tmp_path).version_warning() is None


def _doctor_report(status, summary, engine="pass"):
    check = {"id": "model.family", "status": status, "summary": summary}
    summary = "engine is not built" if engine == "fail" else "ready"
    built = {"id": "engine.binary", "status": engine, "summary": summary}
    report = {"schema_version": 1, "status": "error", "model": "m",
              "mode": "standard", "checks": [check, built], "plan": None}  # fmt: skip
    return json.dumps(report)


# FS-006.6.29: RelayLM builds the engine Colibrì's doctor says is missing
def test_missing_engine_is_built_at_configure(monkeypatch, tmp_path):
    monkeypatch.setenv("BUILD_LOG", str(tmp_path / "build.log"))
    b = _backend(monkeypatch, tmp_path)
    (tmp_path / "bin" / "Makefile").touch()  # a source checkout
    model = arch(str(_model_dir(tmp_path)))
    monkeypatch.setenv("DOCTOR_JSON", _doctor_report("pass", "Qwen", engine="fail"))
    assert _model_arg(b.configure(model, STREAM)).endswith("qwen3")
    folder = tmp_path / "my models" / "qwen3"
    assert (tmp_path / "build.log").read_text().splitlines() == [
        f"build --model {folder}"
    ]
    assert "make -C c qwen36" in (tmp_path / "config" / "colibri.log").read_text()
    monkeypatch.setenv("DOCTOR_JSON", _doctor_report("pass", "Qwen"))
    b.configure(model, STREAM)  # built: no second build
    assert len((tmp_path / "build.log").read_text().splitlines()) == 1


# FS-006.6.29
def test_failed_engine_build_says_why(monkeypatch, tmp_path):
    monkeypatch.setenv("BUILD_FAIL", "1")
    b = _backend(monkeypatch, tmp_path)
    (tmp_path / "bin" / "Makefile").touch()  # a source checkout
    model = arch(str(_model_dir(tmp_path)))
    monkeypatch.setenv("DOCTOR_JSON", _doctor_report("pass", "Qwen", engine="fail"))
    with pytest.raises(RuntimeError, match="omp.h: No such file") as err:
        b.configure(model, STREAM)
    assert "colibri.log" in str(err.value)
    monkeypatch.setenv("BUILD_LOG", str(tmp_path / "build.log"))
    with pytest.raises(RuntimeError, match="omp.h"):
        b.configure(model, STREAM)  # the next plan: no second try
    assert not (tmp_path / "build.log").exists()
    assert not (tmp_path / "config" / "colibri.pid").exists()


# FS-006.6.27: `coli doctor` can refuse a model the version's row accepts
def test_doctor_verdict_at_configure(monkeypatch, tmp_path):
    monkeypatch.setenv("DOCTOR_LOG", str(tmp_path / "doctor.log"))
    b = _backend(monkeypatch, tmp_path)
    model = arch(str(_model_dir(tmp_path)))
    monkeypatch.setenv("DOCTOR_JSON", _doctor_report("fail", "unknown family qwen3"))
    assert b.can_run(model, STREAM) is None  # fit's listing reads no doctor
    with pytest.raises(ValueError, match="unknown family qwen3"):
        b.configure(model, STREAM)
    log = (tmp_path / "doctor.log").read_text().splitlines()
    assert log == [
        f"doctor --json --model {tmp_path / 'my models' / 'qwen3'} "
        f"--ram 26 --ctx {CTX} --gpu none"
    ]
    for report in [_doctor_report("pass", "Qwen family is registered"),
                   _doctor_report("skip", "needs config"), "not json", "",
                   json.dumps({"schema_version": 2, "checks": []}),
                   json.dumps({"schema_version": 1, "checks": ["odd"]})]:  # fmt: skip
        monkeypatch.setenv("DOCTOR_JSON", report)
        assert _model_arg(b.configure(model, STREAM)).endswith("qwen3"), report


ROUTED = {"container_runtime": "podman", "router": {"type": "litellm"}}


def _routed(monkeypatch, tmp_path, gateway):
    monkeypatch.setattr(colibri, "CONFIG_DIR", tmp_path / "config")
    coli = _executable(tmp_path / "bin" / "coli", FAKE_COLI)
    monkeypatch.setattr(colibri, "find_coli", lambda config: coli)
    monkeypatch.setattr(colibri, "network_gateway", lambda rt, name: gateway)
    return colibri.ColibriBackend(config=ROUTED, port=_free_port())


# FS-010.6.7
# FS-010.6.1
@needs_gateway
def test_container_router_reaches_colibri_on_the_gateway(monkeypatch, tmp_path):
    b = _routed(monkeypatch, tmp_path, "127.0.0.2")  # bindable on Linux
    model = arch(str(_model_dir(tmp_path)), total=235.0)
    assert b.served() is None
    try:
        launch = b.configure(model, STREAM)
        assert launch.args[launch.args.index("--host") + 1] == "127.0.0.2"
        b.start(launch, poll=0.2)
        ep = b.served()
    finally:
        b.stop()
    url = f"http://127.0.0.2:{b.port}/v1"
    assert (ep.backend, ep.model_id, ep.host_url, ep.router_url) == (
        "colibri",
        "fake",
        url,
        url,
    )
    assert (ep.context, ep.params_b, ep.container_id) == (CTX, 235.0, None)
    assert ep.pid and b.unroutable is None


# FS-010.6.7
@needs_gateway
@pytest.mark.parametrize("gateway", [None, "203.0.113.7"])  # none, not on host
def test_no_usable_gateway_keeps_loopback(monkeypatch, tmp_path, gateway):
    # No coli to ask: `stop` waits this long before it ends the server itself.
    monkeypatch.setattr(colibri, "_STOP_WAIT_S", 1.0)
    b = _routed(monkeypatch, tmp_path, gateway)
    launch = b.configure(arch(str(_model_dir(tmp_path))), STREAM)
    assert launch.args[launch.args.index("--host") + 1] == "127.0.0.1"
    assert "relaylm container network" in b.unroutable
    try:
        b.start(launch, poll=0.2)
        ep = b.served()
        b.coli = None  # uninstalled since: `stop` must still end the server
    finally:
        b.stop()
    assert ep.router_url is None and ep.pid  # registered, but never routed
    assert not colibri.is_ours(ep.pid)


windows_only = pytest.mark.skipif(not WINDOWS, reason="native Windows")


# FS-011.6.13
@windows_only
@pytest.mark.parametrize("reaches", [True, False])
def test_windows_router_url_is_asked_from_the_container(monkeypatch, tmp_path, reaches):
    b = _routed(monkeypatch, tmp_path, "172.18.0.1")
    inside = f"http://host.containers.internal:{b.port}/v1"
    answer = (inside, None) if reaches else (None, "no answer")
    monkeypatch.setattr(colibri, "host_url", lambda rt, port: answer)
    launch = b.configure(arch(str(_model_dir(tmp_path))), STREAM)
    assert launch.args[launch.args.index("--host") + 1] == "127.0.0.1"
    assert launch.args[-2:] == ["--allowed-host", "host.containers.internal"]
    try:
        b.start(launch, poll=0.2)
        ep = b.served()
    finally:
        b.stop()
    assert (ep.router_url, b.unroutable) == answer
    assert ep.host_url == f"http://127.0.0.1:{b.port}/v1"
    assert ep.pid_started and process.started_at(ep.pid) is None


# FS-011.6.13: cmd.exe would read & and % as its own
@windows_only
def test_odd_model_path_arrives_unchanged(monkeypatch, tmp_path):
    monkeypatch.setenv("DOCTOR_LOG", str(tmp_path / "doctor.log"))
    release = tmp_path / "colibri & 100%"
    _executable(release / "coli", FAKE_IMPORT)
    _executable(release / "coli.cmd", "@exit 9")
    b = _backend(monkeypatch, tmp_path, release / "coli")
    monkeypatch.undo()
    monkeypatch.setenv("DOCTOR_LOG", str(tmp_path / "doctor.log"))
    for named in (release, release / "coli.cmd", release / "coli"):
        config = {"ami": {"colibri": {"path": str(named)}}}
        assert colibri.find_coli(config) == release / "coli"
    odd = _model_dir(tmp_path / "a & b %PATH% ^c")
    launch = b.configure(arch(str(odd)), STREAM)
    assert launch.args[:2] == [sys.executable, str(release / "coli")]
    assert f"--model {odd} --ram" in (tmp_path / "doctor.log").read_text()


# FS-011.6.13
@windows_only
def test_cuda_note(monkeypatch, tmp_path):
    b = _backend(monkeypatch, tmp_path)
    note = b.gpu_note(8.6)
    assert "colibri-v2.4.0-windows-x86_64-cuda.zip" in note
    assert str(tmp_path / "bin") in note
    assert b.gpu_note(7.5) is None and b.gpu_note(None) is None
    (tmp_path / "bin" / "coli_cuda.dll").touch()
    assert b.gpu_note(8.6) is None


# FS-011.6.13
@windows_only
def test_release_without_the_engine_names_its_archive(monkeypatch, tmp_path):
    model = arch(str(_model_dir(tmp_path)))
    b = _backend(monkeypatch, tmp_path)
    monkeypatch.setenv("DOCTOR_JSON", _doctor_report("pass", "Qwen", engine="fail"))
    with pytest.raises(RuntimeError, match="v2.4.0-windows-x86_64.zip"):
        b.configure(model, STREAM)
    # The copy that setup installed: setup gets it again.
    monkeypatch.setattr(engines, "ENGINES", tmp_path / "engines")
    ours = _executable(colibri._release_folder("cpu") / "coli", FAKE_IMPORT)
    b = _backend(monkeypatch, tmp_path, ours)
    with pytest.raises(RuntimeError, match="delete that folder.*relaylm setup"):
        b.configure(model, STREAM)


# FS-011.6.13
@windows_only
def test_install_help_names_setup():
    assert "relaylm setup" in colibri.install_help()


# FS-011.6.30
def test_setup_installs_the_newest_tested_release():
    assert colibri.RELEASE == max(colibri.MODEL_TYPES)


def _unpacked(target, without=()):
    """The files of a release that the check after an install looks for."""
    for name in {*colibri._RELEASE_FILES, "coli_cuda.dll"} - {*without}:
        _executable(target / name)


def _fake_runs(monkeypatch, **answers):
    """Stand in for every program the check runs: `version`, `engine` and `cuda`
    are an (exit code, output) or an exception; returns the calls."""
    answers = {
        "version": (0, "colibri 2.4.0\n"),
        "engine": (1, "started without a model"),
        "cuda": (0, ""),
        **answers,
    }
    calls = []

    def run(cmd, **kwargs):
        calls.append((cmd, kwargs))
        kind = "version" if "--version" in cmd else "cuda" if "-c" in cmd else "engine"
        answer = answers[kind]
        if isinstance(answer, Exception):
            raise answer
        return subprocess.CompletedProcess(cmd, answer[0], answer[1], "")

    monkeypatch.setattr(colibri.subprocess, "run", run)
    return calls


@pytest.fixture
def setup_release(monkeypatch, tmp_path):
    """`install_release` with the download, and the machine's own, replaced:
    call it with the GPU's compute capability and the files that go missing."""
    monkeypatch.setattr(engines, "ENGINES", tmp_path / "engines")
    monkeypatch.setattr(colibri.Path, "home", lambda: tmp_path / "home")
    monkeypatch.setattr(colibri.shutil, "which", lambda name: None)
    monkeypatch.setattr("relaylm.config.loader.load_config", dict)
    downloads = []

    def go(cap=0.0, without=()):
        def install(archives, target, progress, tries):
            downloads.append(target)
            _unpacked(target, without)

        monkeypatch.setattr(engines, "install", install)
        monkeypatch.setattr(colibri, "cuda_capability", lambda: cap)
        return install_release(None)

    go.downloads = downloads
    return go


# FS-011.6.31
def test_an_install_is_run_before_it_counts(monkeypatch, setup_release):
    monkeypatch.setenv("SNAP", "a model the engine would load")
    calls = _fake_runs(monkeypatch)
    assert setup_release(cap=8.6) == colibri.Installed("2.4.0", None)
    folder = colibri._release_folder("cuda")
    commands = [cmd for cmd, _ in calls]
    assert commands.count([*colibri.ColibriBackend({})._cmd, "--version"]) == 1
    engine = next(kw for cmd, kw in calls if cmd == [str(folder / "colibri.exe")])
    assert "SNAP" not in engine["env"]
    # The next setup checks it again, and downloads nothing.
    calls.clear()
    assert setup_release(cap=8.6) is None
    assert calls and setup_release.downloads == [folder]


# FS-011.6.31
@pytest.mark.parametrize("gone", ["coli", "colibri.exe", "qwen36.exe"])
def test_a_missing_file_is_named_and_installed_again(monkeypatch, setup_release, gone):
    calls = _fake_runs(monkeypatch)
    with pytest.raises(colibri.UnusableError, match=f"{gone} is missing.*[Aa]ntivirus"):
        setup_release(without=[gone])
    assert not calls
    assert setup_release() is not None  # the next setup repairs it
    assert len(setup_release.downloads) == 2


# FS-011.6.31: without it the GPU is not used, so the next setup gets it again
def test_a_lost_cuda_engine_is_installed_again(monkeypatch, setup_release):
    _fake_runs(monkeypatch)
    lost = setup_release(8.6, without=["coli_cuda.dll"])
    assert "coli_cuda.dll is missing" in lost.no_cuda
    assert setup_release(8.6) == colibri.Installed("2.4.0", None)
    assert setup_release(8.6) is None
    assert len(setup_release.downloads) == 2


# FS-011.6.31: the check itself, on a file that is no DLL
@windows_only
def test_the_cuda_check_runs(tmp_path):
    (tmp_path / "coli_cuda.dll").write_text("junk")
    assert "WinError 193" in colibri._no_cuda(tmp_path)


# FS-011.6.31
@pytest.mark.parametrize(
    "answers, why",
    [
        ({"version": OSError("no such program")}, "no such program"),
        ({"version": subprocess.TimeoutExpired("coli", 30)}, "no result after 30 s"),
        ({"version": (1, "ImportError: boom")}, "ImportError: boom"),
        ({"version": (0, "hello")}, "could not read Colibrì's version.*hello"),
        ({"version": (0, "")}, "could not read Colibrì's version"),
        ({"version": (0, "colibri 2.3.9")}, "2.3.9 is older than 2.4.0"),
        ({"engine": OSError("not a program")}, "colibri.exe.*not a program"),
        ({"engine": subprocess.TimeoutExpired("x", 30)}, "colibri.exe.*30"),
        ({"engine": (0xC0000135, "")}, "DLL.*0xC0000135"),
        ({"engine": (0xC000001D, "")}, "CPU.*0xC000001D"),
        ({"engine": (0xC0000005, "")}, "0xC0000005"),
    ],
)
def test_a_release_that_does_not_run_is_unusable(
    monkeypatch, setup_release, answers, why
):
    _fake_runs(monkeypatch, **answers)
    for _ in range(2):  # the next setup says so again, without a download
        with pytest.raises(colibri.UnusableError, match=why) as failed:
            setup_release()
        assert str(colibri._release_folder("cpu")) in str(failed.value)
    assert len(setup_release.downloads) == 1


# FS-011.6.31
def test_a_blocked_engine_names_application_control(monkeypatch, setup_release):
    blocked = OSError("blocked")
    blocked.winerror = 4551
    _fake_runs(monkeypatch, engine=blocked)
    with pytest.raises(colibri.UnusableError, match="application control"):
        setup_release()


# FS-011.6.31: no GPU, or one that does not work, leaves a good install
@pytest.mark.parametrize(
    "cap, without, answers, why",
    [
        (0.0, [], {}, "no NVIDIA GPU"),
        (None, [], {}, "does not say"),
        (7.5, [], {}, "no NVIDIA GPU"),
        (8.6, ["coli_cuda.dll"], {}, "coli_cuda.dll is missing"),
        (8.6, [], {"cuda": (1, "cuInit: 100")}, "cuInit: 100"),
        (8.6, [], {"cuda": subprocess.TimeoutExpired("x", 30)}, "no result after"),
    ],
)
def test_an_install_without_a_gpu_is_valid(
    monkeypatch, setup_release, cap, without, answers, why
):
    calls = _fake_runs(monkeypatch, **answers)
    installed = setup_release(cap, without)
    assert installed.version == "2.4.0" and why in installed.no_cuda
    if not answers:
        assert not any("-c" in cmd for cmd, _ in calls)


# FS-011.6.31
def test_the_users_own_colibri_is_not_touched(monkeypatch, setup_release, tmp_path):
    own = _executable(tmp_path / "home" / "colibri" / "c" / "coli", "theirs")
    calls = _fake_runs(monkeypatch)
    assert setup_release() is None
    assert not setup_release.downloads
    assert own.read_text() == "theirs" and list(own.parent.iterdir()) == [own]
    assert all(cmd[-1] == "--version" for cmd, _ in calls)


# FS-011.6.32: the hardware picks the release, whatever else is installed
@pytest.mark.parametrize(
    "cap, there, picked, why",
    [
        (8.6, ("cpu", "cuda"), "cuda", "compute capability 8.6"),
        (8.0, ("cpu", "cuda"), "cuda", "compute capability 8.0"),
        (7.5, ("cpu", "cuda"), "cpu", "no NVIDIA GPU of compute capability 8.0"),
        (0.0, ("cpu", "cuda"), "cpu", "no NVIDIA GPU"),  # CPU-only, or no driver
        (None, ("cpu", "cuda"), "cpu", "does not say"),  # the one that runs anywhere
        (8.6, ("cuda",), "cuda", "compute capability 8.6"),
        (0.0, ("cuda",), None, "no NVIDIA GPU"),
        (None, ("cuda",), "cuda", "does not say"),
        (8.6, ("cpu",), "cpu", "`relaylm setup` installs the CUDA release"),
        (0.0, ("cpu",), "cpu", "no NVIDIA GPU"),
        (None, ("cpu",), "cpu", "does not say"),
        (8.6, (), None, "none is installed"),
    ],
)
def test_the_gpu_picks_the_release(monkeypatch, setup_release, cap, there, picked, why):
    monkeypatch.setattr(colibri, "cuda_capability", lambda: cap)
    for kind in there:
        _unpacked(colibri._release_folder(kind))
    coli, reason = colibri.select({})
    assert coli == (picked and colibri._release_folder(picked) / "coli")
    assert colibri.find_coli({}) == coli and why in reason
    # Setup agrees: it downloads only when the release that fits is not there.
    _fake_runs(monkeypatch)
    setup_release(cap)
    if picked and "setup" not in reason:
        assert not setup_release.downloads
        assert colibri.find_coli({}) == coli
    else:
        fits = colibri._release_folder("cuda" if cap == 8.6 else "cpu")
        assert setup_release.downloads == [fits]
        assert colibri.find_coli({}) == fits / "coli"


# FS-011.6.32: another card between two setups; nothing is deleted or got twice
def test_a_changed_gpu_changes_the_release(monkeypatch, setup_release):
    _fake_runs(monkeypatch)
    cuda, cpu = (colibri._release_folder(k) for k in ("cuda", "cpu"))
    for cap, picked, downloads in (
        (8.6, cuda, [cuda]),
        (7.5, cpu, [cuda, cpu]),
        (None, cpu, [cuda, cpu]),
        (8.6, cuda, [cuda, cpu]),
        (0.0, cpu, [cuda, cpu]),
    ):
        setup_release(cap)
        assert setup_release.downloads == downloads
        assert colibri.find_coli({}) == picked / "coli"
        assert colibri.ColibriBackend({}).coli == picked / "coli"
    assert (cuda / "coli").is_file()


# FS-011.6.32: the user's own goes first, whatever the hardware and the releases
@pytest.mark.parametrize("cap", [8.6, 0.0, None])
def test_the_users_own_goes_before_any_release(
    monkeypatch, setup_release, tmp_path, cap
):
    for kind in ("cpu", "cuda"):
        _unpacked(colibri._release_folder(kind))
    on_path = _executable(tmp_path / "bin" / "coli", "theirs")
    monkeypatch.setattr(colibri.shutil, "which", lambda name: str(on_path))
    calls = _fake_runs(monkeypatch)
    assert setup_release(cap) is None
    assert colibri.select({}) == (on_path, "it is on PATH")
    configured = _executable(tmp_path / "opt" / "coli", "theirs")
    config = {"ami": {"colibri": {"path": str(configured)}}}
    monkeypatch.setattr("relaylm.config.loader.load_config", lambda: config)
    assert setup_release(cap) is None
    assert colibri.select(config) == (configured, "ami.colibri.path names it")
    # A path to a release that does not fit is the user's choice too.
    config["ami"]["colibri"]["path"] = str(colibri._release_folder("cuda") / "coli")
    assert setup_release(cap) is None
    assert colibri.find_coli(config).parent == colibri._release_folder("cuda")
    assert not setup_release.downloads
    assert all(cmd[-1] == "--version" for cmd, _ in calls)


# FS-011.6.32
@pytest.mark.parametrize("cuda", [True, False])
def test_help_names_a_release_that_does_not_fit(monkeypatch, setup_release, cuda):
    monkeypatch.setattr(colibri.sys, "platform", "win32")
    if cuda:
        _unpacked(colibri._release_folder("cuda"))
    assert ("CUDA release, which" in colibri.install_help()) is cuda
    assert "`relaylm setup` installs" in colibri.install_help()


# FS-011.6.32: unpacking CUDA by hand is for the user's own copy
def test_the_cuda_note_sends_a_release_to_setup(monkeypatch, setup_release):
    _unpacked(colibri._release_folder("cpu"), ["coli_cuda.dll"])
    _fake_runs(monkeypatch)
    monkeypatch.setattr(colibri.sys, "platform", "win32")
    note = colibri.ColibriBackend({}).gpu_note(8.6)
    assert "relaylm setup" in note and ".zip" not in note


# FS-011.6.30
@windows_only
def test_setup_installs_the_release_that_fits_the_gpu(monkeypatch, tmp_path):
    monkeypatch.setattr(engines, "ENGINES", tmp_path / "engines")
    monkeypatch.setattr(colibri.Path, "home", lambda: tmp_path / "home")
    monkeypatch.setenv("PATH", str(tmp_path / "bin"))
    monkeypatch.setattr("relaylm.config.loader.load_config", dict)
    got = []

    def install(archives, target, progress, tries):
        got.append([a.url.rsplit("/", 1)[1] for a in archives])
        _unpacked(target)

    monkeypatch.setattr(engines, "install", install)
    _fake_runs(monkeypatch)
    plain, cuda = (
        "colibri-v2.4.0-windows-x86_64.zip",
        "colibri-v2.4.0-windows-x86_64-cuda.zip",
    )
    monkeypatch.setattr(colibri, "cuda_capability", lambda: 7.5)
    assert install_release(None) and not install_release(None)
    assert got == [[plain]]
    without = colibri.find_coli({})
    # A newer card since: its engines go over the plain ones, in a new folder.
    monkeypatch.setattr(colibri, "cuda_capability", lambda: 8.6)
    assert install_release(None) and not install_release(None)
    assert got[1:] == [[plain, cuda]]
    assert colibri.find_coli({}) not in (None, without)
    # The user's own Colibrì goes first, and then nothing is downloaded.
    monkeypatch.undo()
    monkeypatch.setattr(colibri.Path, "home", lambda: tmp_path / "home")
    monkeypatch.setenv("PATH", str(tmp_path / "bin"))
    monkeypatch.setattr("relaylm.config.loader.load_config", dict)
    monkeypatch.setattr(engines, "install", install)
    monkeypatch.setattr(engines, "ENGINES", tmp_path / "other")
    own = _executable(tmp_path / "bin" / "coli", FAKE_COLI)
    _executable(tmp_path / "bin" / "coli.cmd")
    assert not install_release(None) and colibri.find_coli({}) == own
    # One RelayLM cannot use is named, not passed over in silence.
    own.write_text(FAKE_COLI.replace("2.4.0", "2.3.0"))
    with pytest.raises(RuntimeError, match="2.3.0 is older than 2.4.0"):
        install_release(None)
    assert len(got) == 2


# FS-011.6.10
def test_a_whole_process_tree_ends(tmp_path):
    """The server's own child, as coli's engine is, does not stay behind."""
    code = (
        "import subprocess, sys, time\n"
        "c = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
        "print(c.pid, flush=True)\n"
        "time.sleep(60)"
    )
    log = tmp_path / "log"
    with log.open("wb") as out:
        p = process.start([sys.executable, "-c", code], out, os.environ)
    try:
        while not log.read_text().strip():
            time.sleep(0.1)
        child = int(log.read_text())
        assert not _gone(child)
    finally:
        process.end(p.pid, force=True)
        p.wait(10)
    deadline = time.monotonic() + 10
    while not _gone(child) and time.monotonic() < deadline:
        time.sleep(0.1)
    assert _gone(child)


# FS-011.6.10
@windows_only
def test_a_server_that_does_not_end_stays_recorded(fake, tmp_path, monkeypatch):
    fake.start(fake.configure(arch(str(_model_dir(tmp_path))), STREAM), poll=0.2)
    monkeypatch.setattr(colibri, "_STOP_WAIT_S", 0.5)
    monkeypatch.setattr(process, "end", lambda pid, force: None)
    coli, fake.coli = fake.coli, None
    with pytest.raises(RuntimeError, match="did not end"):
        fake.stop()
    assert _pid(tmp_path)
    monkeypatch.undo()
    monkeypatch.setattr(colibri, "CONFIG_DIR", tmp_path / "config")
    fake.coli = coli

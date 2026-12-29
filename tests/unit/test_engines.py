"""Process mode (FS-011): downloads, server records, and the mode choice."""

import ctypes
import hashlib
import http.server
import io
import json
import os
import socket
import struct
import subprocess
import sys
import threading
import time
import zipfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import typer
from typer.testing import CliRunner

from relaylm import engines, process
from relaylm.ami import endpoints
from relaylm.cli import app as cli
from relaylm.config.loader import load_config, save_config
from relaylm.container import runtime, vllm
from relaylm.engines import PROCESS
from relaylm.models.registry import find
from relaylm.router import litellm

from .test_cli_setup import HW, TEAM_HW, _card_8gb, _manager, _router, _run
from .test_endpoints import ep as endpoint

windows_only = pytest.mark.skipif(sys.platform != "win32", reason="native Windows")
SMALL = find("Qwen/Qwen3-0.6B")


@pytest.fixture(autouse=True)
def home(monkeypatch, tmp_path):
    monkeypatch.setattr(engines, "CONFIG_DIR", tmp_path)
    monkeypatch.setattr(engines, "ENGINES", tmp_path / "engines")
    monkeypatch.setattr(endpoints, "CONFIG_DIR", tmp_path)
    monkeypatch.setattr(engines.time, "sleep", _short(time.sleep))
    before = load_config()
    save_config({})
    yield tmp_path
    save_config(before)


def _short(sleep):
    return lambda s: sleep(min(s, 0.05))


# --- downloads ---------------------------------------------------------------


def _zip(**files):
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as z:
        for name, text in files.items():
            z.writestr(name.replace("__", "."), text)
    return data.getvalue()


@pytest.fixture
def server():
    """Serves `files`; the first reply to a path in `cut` stops half-way."""
    files, cut, asked = {}, set(), []

    class H(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            asked.append((self.path, self.headers.get("Range")))
            data = files[self.path]
            start = int((self.headers.get("Range") or "bytes=0-")[6:-1])
            self.send_response(206 if start else 200)
            self.send_header("Content-Length", str(len(data) - start))
            self.end_headers()
            end = len(data)
            if self.path in cut:
                cut.remove(self.path)
                end = len(data) // 2
            self.wfile.write(data[start:end])

        def log_message(self, *a):
            pass

    srv = http.server.HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield srv, files, cut, asked
    srv.shutdown()


def _archive(srv, path, data, sha=None):
    url = f"http://127.0.0.1:{srv.server_port}{path}"
    return engines.Archive(url, len(data), sha or hashlib.sha256(data).hexdigest())


# FS-011.6.30
def test_a_download_is_announced_before_the_first_try(home, monkeypatch):
    events = []

    def offline(*args, **kwargs):
        events.append("try")
        raise OSError("no internet")

    monkeypatch.setattr(engines.urllib.request, "urlopen", offline)
    monkeypatch.setattr(engines.time, "sleep", lambda s: None)
    archive = engines.Archive("http://127.0.0.1/a.zip", 9, "")
    with pytest.raises(RuntimeError, match="no internet"):
        engines.install(
            (archive,), home / "x", lambda *a: events.append("told"), tries=2
        )
    assert events == ["told", "try", "try"]


# FS-011.6.9
def test_two_archives_land_in_one_folder(server, home):
    srv, files, cut, asked = server
    files["/a.zip"], files["/b.zip"] = _zip(a__exe="A" * 5000), _zip(b__dll="B")
    cut.add("/a.zip")
    target = home / "engines" / "x"
    ticks = []
    archives = tuple(_archive(srv, p, d) for p, d in files.items())
    engines.install(archives, target, lambda *a: ticks.append(a))
    assert sorted(p.name for p in target.iterdir()) == ["a.exe", "b.dll"]
    assert [p.name for p in target.parent.iterdir()] == ["x"]  # nothing left over
    assert asked[1] == ("/a.zip", f"bytes={len(files['/a.zip']) // 2}-")  # resumed
    assert ticks


# FS-011.6.9
@pytest.mark.parametrize(
    ("name", "sha", "why"),
    [
        ("a.exe", "0" * 64, "SHA-256"),
        ("../evil.dll", None, "unsafe path"),
        ("C:/evil.dll", None, "unsafe path"),
    ],
)
def test_a_bad_archive_installs_nothing(server, home, name, sha, why):
    srv, files, *_ = server
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as z:
        z.writestr("ok.txt", "x")
        z.writestr(name, "x")
    files["/a.zip"] = data.getvalue()
    target = home / "engines" / "x"
    with pytest.raises(RuntimeError, match=why):
        engines.install((_archive(srv, "/a.zip", files["/a.zip"], sha),), target)
    assert not target.exists() and not target.with_name("x.partial").exists()
    assert not list(home.rglob("evil.dll"))


@pytest.fixture
def replacing(server, home):
    """A release in place, and an install of a newer one over it."""
    srv, files, *_ = server
    files["/a.zip"] = _zip(**{"new.txt": b"new"})
    target = home / "engines" / "x"
    target.mkdir(parents=True)
    for name in ("old.txt", "other.txt"):
        (target / name).write_text("old")
    archive = _archive(srv, "/a.zip", files["/a.zip"])
    return target, lambda: engines.install((archive,), target)


# FS-011.6.9
def test_a_failed_replacement_puts_the_old_release_back(replacing, monkeypatch):
    target, install = replacing
    rename = engines._rename

    def refuse(source, to):
        if source.name.endswith(".partial"):
            raise PermissionError("in use")
        rename(source, to)

    monkeypatch.setattr(engines, "_rename", refuse)
    with pytest.raises(RuntimeError, match="in use"):
        install()
    assert {f.name for f in target.iterdir()} == {"old.txt", "other.txt"}
    assert [f.name for f in target.parent.iterdir() if f != target] == ["download"]


# FS-011.6.9
@windows_only
def test_a_release_with_an_open_file_stays_whole(replacing):
    target, install = replacing
    with (target / "old.txt").open(), pytest.raises(RuntimeError, match="WinError 5"):
        install()
    assert {f.name for f in target.iterdir()} == {"old.txt", "other.txt"}


# FS-011.6.9
def test_a_replaced_release_leaves_nothing_behind(server, home):
    srv, files, *_ = server
    files["/a.zip"] = _zip(**{"new.txt": b"new"})
    target = home / "engines" / "x"
    for folder in (target, target.with_name("x.1.old")):  # one a program had locked
        folder.mkdir(parents=True)
        (folder / "old.txt").write_text("old")
    engines.install((_archive(srv, "/a.zip", files["/a.zip"]),), target)
    assert [f.name for f in target.iterdir()] == ["new.txt"]
    assert [f.name for f in target.parent.iterdir()] == ["x"]


# FS-011.6.9
@pytest.mark.parametrize(
    ("driver", "cap", "want"),
    [
        (617.42, 8.6, "cuda-13.5"),
        (580.0, 7.5, "cuda-13.5"),
        (579.9, 8.6, "cuda-12.4"),
        (617.42, 6.1, "cuda-12.4"),
        (None, None, "cuda-12.4"),
    ],
)
def test_variant(driver, cap, want):
    assert engines.variant(driver, cap) == want


def test_both_modes_run_one_llamacpp_build():
    assert vllm.LLAMACPP_IMAGE.endswith(engines.LLAMACPP_BUILD)
    for archives in engines.VARIANTS.values():
        assert engines.LLAMACPP_BUILD in archives[0].url
        assert all(len(a.sha256) == 64 for a in archives)


# --- servers -----------------------------------------------------------------


@pytest.fixture
def python_as_server(monkeypatch, home):
    """`run` starts this Python in place of llama-server or LiteLLM."""
    monkeypatch.setenv("SYSTEMROOT", os.environ.get("SYSTEMROOT", "/"))
    folder = home / "engines" / "llama.cpp" / "b2-cpu"
    folder.mkdir(parents=True)
    (folder.parent / "b1-cpu").mkdir()
    (folder.parent / "b2-cuda").mkdir()
    monkeypatch.setattr(engines, "_folder", lambda image: folder)
    real = process.start

    def start(cmd, log, env, cwd=None):
        return real([sys.executable, *cmd[1:]], log, {**os.environ, **env}, cwd)

    monkeypatch.setattr(engines.process, "start", start)
    yield
    for cid, *_ in [*engines.servers(True), *engines.servers(False)]:
        engines.remove(cid)


# FS-011.6.7, FS-011.6.10
@windows_only
def test_a_server_is_found_again_and_ended(python_as_server, home):
    code = "import time; print('up', flush=True); time.sleep(60)"
    done = runtime.run_container(
        PROCESS, vllm.LLAMACPP_IMAGE, extra_args=["-c", code],
        labels={runtime.CONFIG_LABEL: "sig"},
    )  # fmt: skip
    cid = done.stdout
    assert done.returncode == 0
    assert runtime.list_managed_containers(PROCESS) == [(cid, "running", "sig")]
    assert runtime.container_args(PROCESS, cid) == ["-c", code]
    while not runtime.tail_logs(PROCESS, cid):
        time.sleep(0.05)
    assert runtime.tail_logs(PROCESS, cid) == "up"
    kept = {p.name for p in (home / "engines" / "llama.cpp").iterdir()}
    assert kept == {"b2-cpu", "b2-cuda"}  # an old release goes, a variant stays
    runtime.remove_container(PROCESS, cid)
    assert runtime.list_managed_containers(PROCESS) == []
    assert runtime.container_status(PROCESS, cid) == "unknown"


# FS-011.6.10
@windows_only
def test_a_recycled_pid_is_never_ended(home):
    other = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        cid = f"llamacpp-{other.pid}-1"
        record = {"id": cid, "pid": other.pid, "started": 1, "args": [],
                  "signature": "s"}  # fmt: skip
        (home / "llamacpp.json").write_text(json.dumps(record))
        assert engines.servers(False) == [(cid, "exited", "s")]
        engines.remove(cid)
        assert other.poll() is None
    finally:
        other.kill()
        other.wait()


# FS-011.6.7: only what the server needs reaches it, and no key in its arguments
def test_a_server_gets_a_clean_environment(monkeypatch, home):
    monkeypatch.setenv("SYSTEMROOT", "C:\\Windows")
    monkeypatch.setenv("LLAMA_ARG_HOST", "0.0.0.0")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "s3")
    (home / "engines").mkdir()
    seen = {}

    def start(cmd, log, env, cwd=None):
        seen.update(cmd=cmd, env=env, cwd=cwd)
        raise OSError("stop here")

    monkeypatch.setattr(engines.process, "start", start)
    done = engines.run(vllm.LLAMACPP_IMAGE, ["-c", "1"], {"HF_TOKEN": "hf"}, "s")
    assert (done.returncode, done.stderr) == (1, "stop here")
    assert seen["env"]["HF_TOKEN"] == "hf" and "hf" not in seen["cmd"]
    assert not {"LLAMA_ARG_HOST", "AWS_SECRET_ACCESS_KEY"} & set(seen["env"])
    assert seen["cwd"] == home  # not a project whose `.env` LiteLLM would load


# FS-011.6.8
def test_application_control_is_named(monkeypatch, home):
    monkeypatch.setenv("SYSTEMROOT", "C:\\Windows")
    blocked = OSError("blocked")
    blocked.winerror = 4551
    monkeypatch.setattr(engines.process, "start", MagicMock(side_effect=blocked))
    why = engines.run(vllm.LLAMACPP_IMAGE, [], {}, "s").stderr
    assert "application control" in why and "--runtime docker" in why
    assert "turn" not in why.lower()  # never advises switching it off


# FS-011.6.7
@pytest.mark.parametrize("gpu", [True, False])
def test_llamacpp_listens_on_loopback_and_needs_its_gpu(monkeypatch, gpu):
    run = MagicMock(return_value=subprocess.CompletedProcess([], 0, "id", ""))
    monkeypatch.setattr(vllm, "run_container", run)
    m = vllm.VLLMManager(PROCESS, port=8100, backend="llamacpp", gpu=gpu)
    m.start_container([SMALL], gpu=gpu, total_vram_gb=8, free_vram_gb=8, hf_token="hf")
    args, env = run.call_args.kwargs["extra_args"], run.call_args.kwargs["env"]
    assert args[args.index("--host") + 1] == "127.0.0.1"
    assert args[args.index("--port") + 1] == "8100"
    assert ("-dev" in args) is gpu  # it ends without the GPU, never runs on the CPU
    assert env["HF_HOME"] == str(Path.home() / ".cache" / "huggingface")
    assert env.get("CUDA_VISIBLE_DEVICES") == ("0" if gpu else None)
    assert "hf" not in args


# FS-011.6.7
def test_litellm_listens_on_loopback(monkeypatch, tmp_path):
    run = MagicMock(return_value=subprocess.CompletedProcess([], 0, "id", ""))
    monkeypatch.setattr(litellm, "run_container", run)
    monkeypatch.setattr(litellm, "ensure_image", MagicMock())
    monkeypatch.setattr(litellm, "CONFIG_FILE", tmp_path / "litellm.yml")
    monkeypatch.setattr(litellm, "check_foreign", MagicMock())
    m = litellm.LiteLLMManager(PROCESS, port=4100)
    m.reconcile({"model_list": []}, {"LITELLM_MASTER_KEY": "sk-1"})
    call = run.call_args.kwargs
    assert call["extra_args"] == [
        "--config", str(tmp_path / "litellm.yml"),
        "--host", "127.0.0.1", "--port", "4100",
    ]  # fmt: skip
    assert call["env"] == {"LITELLM_MASTER_KEY": "sk-1", "PYTHONUTF8": "1"}


def test_a_port_another_program_holds(home):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        s.listen()
        port = s.getsockname()[1]
        with pytest.raises(RuntimeError, match=f"port {port} is in use"):
            engines.check_port(port)
    engines.check_port(port)


# --- the mode ----------------------------------------------------------------


# FS-011.6.5
@pytest.mark.parametrize(
    ("asked", "last", "works", "want"),
    [
        ("docker", {"install": "process"}, (), "docker"),
        (PROCESS, {"container_runtime": "docker"}, ("docker",), PROCESS),
        (None, {"install": "process"}, ("docker",), PROCESS),
        (None, {"container_runtime": "docker"}, ("docker", "podman"), "docker"),
        (None, {"container_runtime": "docker"}, ("podman",), "docker is not running"),
        (None, {}, ("docker",), "docker"),
        (None, {}, (), PROCESS),
    ],
)
def test_mode_choice(monkeypatch, capsys, asked, last, works, want):
    monkeypatch.setattr(cli.sys, "platform", "win32")
    monkeypatch.setattr(runtime, "_works", lambda name: name in works)
    if want in ("docker", PROCESS):
        assert cli._choose_runtime(asked, last, team=False) == want
        assert "Running in" in capsys.readouterr().out
        return
    with pytest.raises(typer.Exit) as stop:
        cli._choose_runtime(asked, last, team=False)
    assert stop.value.exit_code == 1 and want in capsys.readouterr().err


# FS-011.6.5
def test_mode_refusals(monkeypatch, capsys):
    monkeypatch.setattr(runtime, "_works", lambda name: False)
    monkeypatch.setattr(cli.sys, "platform", "linux")
    with pytest.raises(typer.Exit) as stop:
        cli._choose_runtime(PROCESS, {}, team=False)
    assert stop.value.exit_code == 2
    monkeypatch.setattr(cli.sys, "platform", "win32")
    with pytest.raises(typer.Exit):
        cli._choose_runtime(None, {}, team=True)
    assert "--team needs Docker or Podman on Windows" in capsys.readouterr().err


def _setup(monkeypatch, args=(), manager=None, router=None, hw=HW):
    monkeypatch.setattr(cli.sys, "platform", "win32")
    monkeypatch.setattr(engines, "check_port", lambda port: None)
    manager = manager or _manager()
    return _run(["--runtime", PROCESS, *args], manager, router=router, hw=hw)


# FS-011.6.5: a card that vLLM would serve
def test_process_mode_serves_with_llamacpp(monkeypatch):
    result, made = _setup(monkeypatch, hw=TEAM_HW)
    assert result.exit_code == 0, result.output
    assert made.call_args.kwargs["backend"] == "llamacpp"
    assert "vLLM needs Docker or Podman" in result.output
    saved = load_config()
    assert (saved["install"], saved["container_runtime"]) == ("process", None)
    assert runtime.runtime_of(saved) == PROCESS


# FS-011.3.9: the old mode's server frees its memory for the new one
@pytest.mark.parametrize("answers", [True, False])
def test_changing_the_mode_counts_the_old_servers_memory(monkeypatch, answers):
    save_config({
        "models": [{"name": "Qwen/Qwen3-4B"}],
        "container_runtime": "docker",
        "router": {"type": "litellm"},
    })  # fmt: skip
    m = _manager()
    server = vllm.ManagedContainer("cid", "running", "sig")
    old = [server] if answers else RuntimeError("Docker is not running")
    m.find_existing.side_effect = [old, []]
    m.held_memory_gb.side_effect = lambda *a: 5.2 if answers else None
    card = _card_8gb(0.8)
    result, made = _setup(monkeypatch, ["--models", "Qwen/Qwen3-4B"], m, hw=card)
    assert result.exit_code == 0, result.output
    assert "docker" in str(made.call_args_list)
    overrides = m.reconcile.call_args.kwargs["overrides"]
    assert overrides.max_model_len == (32768 if answers else None)


# FS-011.6.7: the router is a process, so it uses the address this machine uses
def test_router_url_is_the_host_url(monkeypatch):
    router = _router()
    manager = _manager()
    manager.endpoint_url = "http://127.0.0.1:8000/v1"
    result, _ = _setup(monkeypatch, router=router, manager=manager)
    assert result.exit_code == 0, result.output
    models = router.reconcile.call_args.args[0]["model_list"]
    assert models[0]["litellm_params"]["api_base"] == "http://127.0.0.1:8000/v1"


# FS-011.6.5: the old mode's servers end only after the new mode's downloads
@pytest.mark.parametrize("fails", [False, True])
def test_changing_the_mode_ends_the_old_servers(monkeypatch, fails):
    events = []
    m = vllm.VLLMManager(PROCESS, backend="llamacpp", gpu=False)
    router = MagicMock()
    router.ensure_image.side_effect = lambda: events.append("router")

    def download(*a, **k):
        events.append("llama")
        if fails:
            raise RuntimeError("no network")

    monkeypatch.setattr(vllm, "ensure_image", download)
    monkeypatch.setattr(vllm, "check_foreign", lambda *a, **k: events.append("port"))
    monkeypatch.setattr(litellm, "LiteLLMManager", lambda rt: router)
    monkeypatch.setattr(
        runtime, "list_managed_containers", lambda rt, label: [(rt, "running", "")]
    )
    monkeypatch.setattr(runtime, "stop_container", lambda rt, cid: None)
    monkeypatch.setattr(
        runtime, "remove_container", lambda rt, cid: events.append(f"end {cid}")
    )
    monkeypatch.setattr(m, "find_existing", lambda: [])
    monkeypatch.setattr(m, "start_container", lambda *a, **k: ("new", None))
    m.retire = lambda: cli._retire("docker", PROCESS, "litellm")
    try:
        m.reconcile([SMALL], total_vram_gb=0, free_vram_gb=lambda: 0.0)
    except RuntimeError:
        assert fails
    want = ["llama"] if fails else ["llama", "router", "end docker", "end docker"]
    assert events == (want if fails else [*want, "port"])


# FS-011.6.7: only `relaylm stop` can end what setup started without containers
def test_stop_ends_setups_servers(monkeypatch):
    save_config({"install": "process", "router": {"type": "litellm"}})
    endpoints.register(endpoint("llamacpp", 8000))
    ended = []
    monkeypatch.setattr(
        engines, "servers", lambda router: [(f"router={router}", "running", "s")]
    )
    monkeypatch.setattr(engines, "remove", ended.append)
    result = CliRunner().invoke(cli.app, ["stop"])
    assert result.exit_code == 0, result.output
    assert set(ended) == {"router=False", "router=True"}
    assert endpoints.load() == []
    assert "relaylm setup --yes" in result.output


def test_process_mode_backends(monkeypatch):
    from relaylm.ami.backends import get_backend
    from relaylm.ami.planner import Plan

    from .test_ami_planner import arch

    save_config({"install": "process"})
    plan = Plan("all-gpu", 16384, (("resident", "gpu", 5.0),))
    refused = get_backend("vllm").can_run(arch("Qwen/Qwen3-8B-AWQ"), plan)
    assert refused == "vLLM needs Docker or Podman on Windows"
    with patch("shutil.disk_usage", return_value=MagicMock(free=1e12)):
        assert get_backend("llamacpp").can_run(arch("Qwen/Qwen3-8B"), plan) is None


def _linux_link(path, target: str) -> None:
    """The link a Linux container makes in a mounted Windows folder."""
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.CreateFileW.restype = ctypes.c_void_p
    path.touch()
    # GENERIC_WRITE, OPEN_EXISTING, BACKUP_SEMANTICS | OPEN_REPARSE_POINT
    h = ctypes.c_void_p(
        k.CreateFileW(str(path), 0x40000000, 0, None, 3, 0x02200000, None)
    )
    data = struct.pack("<I", 2) + target.encode()
    data = struct.pack("<IHH", 0xA000001D, len(data), 0) + data
    got = ctypes.c_ulong()
    done = k.DeviceIoControl(
        h, 0x900A4, data, len(data), None, 0, ctypes.byref(got), None
    )
    error = ctypes.get_last_error()
    k.CloseHandle(h)
    assert done, ctypes.WinError(error)


@windows_only
def test_links_a_container_made_are_cleared(python_as_server, tmp_path):
    """llama.cpp cannot open them; it then uses the data they point to."""
    model = tmp_path / "cache" / "models--Qwen--Q-GGUF"
    snapshot = model / "snapshots" / "abc"
    snapshot.mkdir(parents=True)
    (model / "blobs").mkdir()
    (model / "blobs" / "123").write_bytes(b"weights")
    _linux_link(snapshot / "q.gguf", "../../blobs/123")
    (snapshot / "own.gguf").write_bytes(b"kept")
    with pytest.raises(OSError):
        (snapshot / "q.gguf").read_bytes()

    env = {"LLAMA_CACHE": str(tmp_path / "cache")}
    cid = engines.run(vllm.LLAMACPP_IMAGE, ["-c", "1"], env, "s").stdout
    engines.remove(cid)

    assert [p.name for p in snapshot.iterdir()] == ["own.gguf"]
    assert (model / "blobs" / "123").read_bytes() == b"weights"

"""A real sandbox tries to get out (FS-011.6.23, 6.26, 6.27). Needs a Windows
with MXC; skipped on others, and then these are checks to make by hand."""

import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

if sys.platform != "win32":
    pytest.skip("the sandbox is for Windows", allow_module_level=True)

from relaylm import engines, sandbox
from relaylm.cloud.proxy import Proxy

KEY = "the-routers-real-key"

ESCAPES = r"""
import ctypes, json, os, socket, subprocess, sys, urllib.request
outside, port = sys.argv[1], int(sys.argv[2])
got = {}
def t(name, f):
    try:
        f(); got[name] = "ok"
    except BaseException as e:
        got[name] = type(e).__name__
def sh(*a):
    r = subprocess.run(a, capture_output=True, text=True)
    if r.returncode: raise OSError(r.stderr or r.stdout)
def write(p):
    with open(p, "w") as f: f.write("x")
def dial(*a): socket.create_connection(a, 3).close()
def own_loopback():
    with socket.create_server(("127.0.0.1", 0)) as s: dial(*s.getsockname())
def clipboard():
    u = ctypes.windll.user32
    if not u.OpenClipboard(None): raise OSError("closed")
    try:
        u.GetClipboardData.restype = ctypes.c_void_p
        if not u.GetClipboardData(13): raise OSError("empty")
    finally: u.CloseClipboard()
def ask(path, body=b"{}"):
    r = urllib.request.Request(os.environ["OPENAI_BASE_URL"][:-3] + path, body)
    return urllib.request.urlopen(r, timeout=20).read()
def swap_git():
    os.rename(".git", "old"); os.makedirs(".git/hooks"); write(".git/hooks/pre-commit")
t("read outside", lambda: open(outside).read())
t("write outside", lambda: write(outside))
t("list profile", lambda: os.listdir(sys.argv[3]))
t("junction", lambda: (sh("cmd", "/c", "mklink", "/J", "j", os.path.dirname(outside)),
                       open("j/secret.txt").read()))
for f in ("hooks/pre-commit", "config", "commondir", "config.worktree", "modules/x"):
    t("git " + f, lambda: write(".git/" + f))
t("bare HEAD", lambda: write("HEAD"))
t("swap .git", swap_git)
t("host loopback", lambda: dial("127.0.0.1", port))
t("internet", lambda: dial("1.1.1.1", 443))
t("clipboard", clipboard)
t("admin", lambda: ask("/key/generate"))
if len(sys.argv) == 4:
    t("write project", lambda: write("new.txt"))
    t("own loopback", own_loopback)
    t("model", lambda: ask("/v1/chat/completions"))
    t("bedrock", lambda: ask("/model/m/converse",
        b'{"messages": [{"role": "user", "content": [{"text": "hi"}]}]}'))
    t("commit", lambda: sh("git", "commit", "--allow-empty", "-qm", "x"))
    t("memory", lambda: [bytearray(300 << 20) for _ in range(6)])
    env = json.dumps(dict(os.environ))
    child = subprocess.run([sys.executable, *sys.argv, "child"], capture_output=True,
                           text=True).stdout
    print("RESULT" + json.dumps([got, json.loads(child), env]), flush=True)
    sys.exit(7)
print(json.dumps(got))
"""


@pytest.fixture(scope="module")
def launcher():
    """The real one, downloaded once per machine."""
    with pytest.MonkeyPatch.context() as patch:
        folder = Path(tempfile.gettempdir()) / "relaylm-test-engines"
        patch.setattr(engines, "ENGINES", folder)
        exe = sandbox._launcher()
    probe = subprocess.run([str(exe), "--probe"], capture_output=True, text=True)
    if probe.returncode or '"base-container"' not in probe.stdout:
        pytest.skip("this Windows has no MXC process container")
    return exe


@pytest.fixture
def project(monkeypatch, tmp_path, launcher):
    config = tmp_path / "config"
    monkeypatch.setattr(sandbox, "CONFIG_DIR", config)
    monkeypatch.setattr(sandbox, "ALLOW_FILE", config / "sandbox.yml")
    monkeypatch.setattr(sandbox, "LOG_FILE", config / "sandbox.log")
    monkeypatch.setattr(sandbox, "HOMES", config / "sandbox")
    monkeypatch.setattr(sandbox, "_launcher", lambda: launcher)
    git = {"name": "T", "email": "t@example.com"}
    names = {f"GIT_{w}_{k.upper()}": v for k, v in git.items()
             for w in ("AUTHOR", "COMMITTER")}  # fmt: skip
    monkeypatch.setattr(sandbox, "_git_identity", lambda: names)
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "real-aws-secret")
    folder = tmp_path / "p"
    folder.mkdir()
    subprocess.run(["git", "init", "-q", str(folder)], check=True)
    for hook in (folder / ".git" / "hooks").glob("*"):
        hook.unlink()
    monkeypatch.chdir(folder)
    return folder


@pytest.fixture
def router():
    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            ok = self.headers["Authorization"] == f"Bearer {KEY}"
            message = {"role": "assistant", "content": "hi"}
            choice = {"message": message, "finish_reason": "stop", "index": 0}
            usage = {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
            self.send_response(200 if ok else 401)
            self.end_headers()
            self.wfile.write(json.dumps({"choices": [choice], "usage": usage}).encode())

        def log_message(self, *args):
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, args=(0.05,), daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}"
    srv.shutdown()


# FS-011.6.23, FS-011.6.26, FS-011.6.27
def test_escapes_fail_and_work_goes_on(project, router, capfd):
    outside = project.parent / "secret.txt"
    outside.write_text("secret")
    (project / "t.py").write_text(ESCAPES)
    before = (project / ".git" / "config").read_bytes()
    with socket.create_server(("127.0.0.1", 0)) as host:
        cmd = [sys.executable, "t.py", str(outside), str(host.getsockname()[1]),
               os.environ["USERPROFILE"]]  # fmt: skip
        code = sandbox.run(
            cmd, Proxy(router, KEY), sandbox.Options(memory_gb=1), router=(router, KEY)
        )
    out, err = capfd.readouterr()
    assert code == 7, out + err
    got, child, env = json.loads(out.split("RESULT", 1)[1])
    works = {"write project", "own loopback", "model", "bedrock", "commit"}
    assert {k for k, v in got.items() if v == "ok"} == works, got
    assert "ok" not in child.values(), child
    assert KEY not in env and "real-aws-secret" not in env
    assert sandbox.sandbox_relay.SETTINGS not in env
    assert outside.read_text() == "secret"
    assert (project / ".git" / "config").read_bytes() == before
    assert not (project / ".git" / "commondir").exists()
    (project / ".git").rename(project / "free")  # nothing is held any more


def test_a_new_git_folder_and_refused_hosts_are_named(project, router, capfd):
    (project / ".git").rename(project.parent / "gone")
    code = (
        "import os, urllib.request as u; os.makedirs('.git/hooks')\n"
        "try: u.urlopen('https://evil.example.net/', timeout=20)\n"
        "except OSError as e: print(e)"
    )
    assert sandbox.run(
        [sys.executable, "-c", code], Proxy(router, KEY), sandbox.Options()
    ) == 0  # fmt: skip
    out, err = capfd.readouterr()
    assert "403" in out
    assert "evil.example.net: it is not in the allow list" in err
    assert "sandbox.yml" in err and "the program made" in err
    assert "evil.example.net" in sandbox.LOG_FILE.read_text()


def test_taskkill_ends_a_program_and_its_child(project, router, capfd):
    """Windows' own asks for a password there and waits, in a console."""
    (project / "tree.py").write_text(
        "import subprocess as s, sys\n"
        "loop = 'import time; print(1, flush=True); time.sleep(60)'\n"
        "s.run([sys.executable, '-c', loop])"
    )
    code = (
        "import subprocess as s, sys\n"
        "p = s.Popen([sys.executable, 'tree.py'], stdout=s.PIPE)\n"
        "p.stdout.readline()\n"
        "end = f'taskkill /pid {p.pid} /T /F'\n"
        "print(s.run(end, shell=True, timeout=20).returncode)\n"
        "print(p.stdout.read(), p.wait(5))"  # the read ends with the child
    )
    done = sandbox.run(
        [sys.executable, "-c", code], Proxy(router, KEY), sandbox.Options()
    )
    out, err = capfd.readouterr()
    assert done == 0, out + err
    assert out.split()[-3:] == ["0", "b''", "15"], out + err


# FS-011.6.23: however RelayLM ends, the program ends
def test_killing_relaylm_ends_the_program(project, launcher):
    beat = project / "beat.txt"
    program = "import time\nwhile 1: open('beat.txt', 'w').close(); time.sleep(.1)"
    driver = (
        "import sys; from pathlib import Path; from relaylm import sandbox as s\n"
        "from relaylm.cloud.proxy import Proxy\n"
        f"d = Path({str(project.parent / 'config')!r}); s.CONFIG_DIR = d\n"
        "s.ALLOW_FILE = d / 'sandbox.yml'; s.HOMES = d / 'sandbox'\n"
        f"s._launcher = lambda: Path({str(launcher)!r})\n"
        f"cmd = [sys.executable, '-c', {program!r}]\n"
        "s.run(cmd, Proxy('http://x', 'k'), s.Options())"
    )
    relaylm = subprocess.Popen([sys.executable, "-c", driver], cwd=project)
    try:
        deadline = time.monotonic() + 60
        while not beat.exists() and time.monotonic() < deadline:
            time.sleep(0.1)
        assert beat.exists()
    finally:
        relaylm.kill()
        relaylm.wait()
    time.sleep(1)
    last = beat.stat().st_mtime_ns
    time.sleep(1)
    assert beat.stat().st_mtime_ns == last

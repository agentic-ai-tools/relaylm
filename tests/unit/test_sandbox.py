"""The sandbox's policy and gate, without a container (FS-011.3.37 to 3.49)."""

import http.client
import json
import re
import socket
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from typer.testing import CliRunner

from relaylm import engines, sandbox, sandbox_gate
from relaylm.cli import app as cli
from relaylm.cloud.run import run as cloud_run
from relaylm.sandbox_gate import Gate, allowed, fetches_url


@pytest.fixture(autouse=True)
def config_dir(monkeypatch, tmp_path):
    folder = tmp_path / "profile" / ".config" / "relaylm"
    folder.mkdir(parents=True)
    monkeypatch.setattr(sandbox, "CONFIG_DIR", folder)
    monkeypatch.setattr(sandbox, "ALLOW_FILE", folder / "sandbox.yml")
    monkeypatch.setattr(sandbox, "LOG_FILE", folder / "sandbox.log")
    monkeypatch.setattr(sandbox, "HOMES", folder / "sandbox")
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "profile")
    return folder


# --- the allow list: FS-011.6.25 ---------------------------------------------


def test_the_first_list_covers_what_relaylm_uses():
    hosts = sandbox.allow_list({"x": {"base_url": "https://llm.example.com/v1"}})
    assert "llm.example.com" in hosts
    source = "".join(
        p.read_text(encoding="utf-8") for p in Path("src/relaylm").rglob("*.py")
    )
    assert "ghcr.io/" in source
    assert "ghcr.io" in hosts
    # Pages that messages name for a person to open.
    for_people = {
        "docs.anthropic.com",
        "docs.nvidia.com",
        "nvidia.github.io",
        "opencode.ai",
        "podman.io",
    }
    used = set(re.findall(r"https://([a-z0-9.-]+\.[a-z]+)", source)) - for_people
    assert {h for h in used if not allowed(h, hosts)} == set()


def test_an_edited_list_is_kept_and_a_broken_one_stops():
    sandbox.ALLOW_FILE.write_text("allow:\n  - Example.com\n")
    assert sandbox.allow_list({}) == {"example.com"}
    assert sandbox.ALLOW_FILE.read_text() == "allow:\n  - Example.com\n"
    for bad in ("allow: [", "[]", "allow:\n - 10.0.0.1/8\n", "allow:\n - '*'\n"):
        sandbox.ALLOW_FILE.write_text(bad)
        with pytest.raises(RuntimeError, match=r"sandbox\.yml"):
            sandbox.allow_list({})


def test_allowed_names():
    hosts = {"example.com", "*.hf.co"}
    assert allowed("example.com", hosts) and allowed("a.b.hf.co", hosts)
    assert not allowed("hf.co", hosts)
    assert not allowed("www.example.com", hosts)
    assert not allowed("evilhf.co", hosts)
    assert not allowed("example.com.evil.net", hosts)


# --- the gate ----------------------------------------------------------------


@pytest.fixture
def router():
    """A router that records what reaches it."""
    seen = []

    class H(BaseHTTPRequestHandler):
        def _answer(self):
            body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            seen.append((self.path, dict(self.headers), body))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"answer")

        do_GET = do_POST = _answer  # noqa: N815

        def log_message(self, *args):
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, args=(0.05,), daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}", seen
    srv.shutdown()


def _ask(gate, raw: bytes) -> tuple[int, bytes]:
    ours, theirs = socket.socketpair()
    threading.Thread(target=gate.serve, args=(theirs,), daemon=True).start()
    with ours:
        ours.settimeout(10)
        ours.sendall(raw)
        reply = http.client.HTTPResponse(ours)
        reply.begin()
        return reply.status, reply.read()


def _post(path, body, *headers):
    data = body if isinstance(body, bytes) else json.dumps(body).encode()
    lines = [f"POST {path} HTTP/1.1", "Host: x", f"Content-Length: {len(data)}"]
    return "\r\n".join([*lines, *headers, "", ""]).encode() + data


# FS-011.6.26
def test_model_calls_get_the_routers_key(router):
    url, seen = router
    gate = Gate((), (url, "real-key"), "http://127.0.0.1:1")
    raw = _post(
        "/v1/chat/completions?api_base=x",
        {"model": "local"},
        "Authorization: Bearer mine",
        "X-Forwarded-For: 1.2.3.4",
        "anthropic-version: 1",
    )
    assert _ask(gate, raw) == (200, b"answer")
    path, headers, body = seen[0]
    sent = {k.lower(): v for k, v in headers.items()}
    assert (path, body) == ("/v1/chat/completions", b'{"model": "local"}')
    assert sent["authorization"] == "Bearer real-key"
    assert "anthropic-version" in sent and "x-forwarded-for" not in sent


# FS-011.6.26
@pytest.mark.parametrize(
    "path",
    [
        "/key/generate", "/v1/../key/generate", "/v1/%2e%2e/key/generate",
        "/config/yaml",
        "/v1/models/../../key", "//key/generate", "/openai/v1/files", "/v1/mcp/server",
        "/openai/v1/../../key/generate", "/model/a/b/converse", "http://evil.net/",
    ],
)  # fmt: skip
def test_nothing_but_model_calls_reaches_the_router(router, path):
    url, seen = router
    gate = Gate((), (url, "k"), url)
    assert _ask(gate, _post(path, {}))[0] == 403
    assert _ask(gate, f"GET {path} HTTP/1.1\r\n\r\n".encode())[0] == 403
    assert seen == []


def test_bedrock_calls_get_no_key(router):
    url, seen = router
    gate = Gate((), None, url)
    assert _ask(gate, _post("/model/m%3A0/converse", {}))[0] == 200
    assert _ask(gate, _post("/anthropic/v1/messages", {}))[0] == 200
    assert "Authorization" not in seen[0][1]
    assert _ask(gate, _post("/v1/messages", {}))[0] == 403  # no router here


def test_a_request_cannot_smuggle_another(router):
    url, seen = router
    gate = Gate((), (url, "k"), url)
    second = b"POST /key/generate HTTP/1.1\r\nContent-Length: 2\r\n\r\n{}"
    assert _ask(gate, _post("/v1/messages", {}) + second)[0] == 200
    chunked = _post("/v1/messages", {}, "Transfer-Encoding: chunked")
    assert _ask(gate, chunked)[0] == 411
    assert _ask(gate, _post("/v1/messages", b"not json"))[0] == 400
    assert _ask(gate, _post("/v1/messages", b"[" * 100_000))[0] == 400
    assert [path for path, *_ in seen] == ["/v1/messages"]


# A URL in a model call would be fetched outside, past the allow list.
@pytest.mark.parametrize(
    ("body", "fetches"),
    [
        ({"image_url": {"url": "http://192.168.0.1/"}}, True),
        ({"image_url": " HTTPS://evil.net/?q=code"}, True),
        ({"source": {"type": "url", "url": "https://evil.net/"}}, True),
        ({"mcp_servers": [{"type": "url", "url": "https://evil.net/"}]}, True),
        ({"tools": [{"type": "mcp", "server_url": "http://127.0.0.1:1"}]}, True),
        ({"file": {"file_id": "file:///C:/x"}}, True),
        ({"image_url": {"url": "data:image/png;base64,AA=="}}, False),
        ({"content": "see https://example.com"}, False),
        # An agent's earlier tool call: the model only reads it.
        ({"type": "tool_use", "input": {"image_url": "https://example.com"}}, False),
    ],
)
def test_urls_that_others_would_fetch(router, body, fetches):
    url, seen = router
    assert fetches_url({"messages": [{"content": [body]}]}) is fetches
    status = _ask(Gate((), (url, "k"), url), _post("/v1/messages", body))[0]
    assert (status, len(seen)) == ((400, 0) if fetches else (200, 1))


# FS-011.6.25
@pytest.mark.parametrize(
    ("target", "address", "why"),
    [
        ("127.0.0.1:443", None, "not a host name"),
        ("[::1]:443", None, "not a host name"),
        ("2130706433:443", None, "not a host name"),
        ("127.1:443", None, "not a host name"),
        ("localhost:443", None, "not a host name"),
        ("ok.example:80", None, "only port 443"),
        ("evil.net:443", None, "not in the allow list"),
        ("ok.example:443", "127.0.0.1", "private address"),
        ("ok.example:443", "192.168.0.1", "private address"),
        ("ok.example:443", "169.254.169.254", "private address"),
        ("ok.example:443", "::ffff:127.0.0.1", "private address"),
        ("ok.example:443", "100.64.0.1", "private address"),
    ],
)
def test_refused_hosts(monkeypatch, target, address, why):
    def resolve(host, port, **kwargs):
        assert address, "resolved a name that is not allowed"
        return [(0, 0, 0, "", ("8.8.8.8", port)), (0, 0, 0, "", (address, port))]

    monkeypatch.setattr(sandbox_gate.socket, "getaddrinfo", resolve)
    gate = Gate({"ok.example"}, None, "")
    status, body = _ask(gate, f"CONNECT {target} HTTP/1.1\r\n\r\n".encode())
    assert status == 403 and why in json.loads(body)["error"]["message"]
    assert len(gate.refused) == 1


def test_a_refused_name_cannot_write_to_the_terminal():
    gate = Gate((), None, "")
    _ask(gate, b"CONNECT \x1b[2J\x1b]0;x:443 HTTP/1.1\r\n\r\n")
    assert list(gate.refused) == ["?"]
    for i in range(300):
        gate.refuse(f"h{i}.net", "no")
    assert len(gate.refused) == 100


# FS-011.6.25
def test_an_allowed_host_gets_a_tunnel_to_the_checked_address(monkeypatch):
    echo = socket.create_server(("127.0.0.1", 0))
    asked = []

    def connect(address, timeout):
        asked.append(address)
        sock = socket.socket()
        sock.connect(echo.getsockname())
        return sock

    monkeypatch.setattr(
        sandbox_gate.socket, "getaddrinfo",
        lambda *a, **k: [(0, 0, 0, "", ("8.8.8.8", 443))],
    )  # fmt: skip
    monkeypatch.setattr(sandbox_gate.socket, "create_connection", connect)
    ours, theirs = socket.socketpair()
    gate = Gate({"*.example"}, None, "")
    threading.Thread(target=gate.serve, args=(theirs,), daemon=True).start()
    with ours, echo:
        ours.settimeout(10)
        ours.sendall(b"CONNECT A.Example.:443 HTTP/1.1\r\n\r\nearly")
        peer, _ = echo.accept()
        with peer:
            assert peer.recv(5) == b"early"
            peer.sendall(b"hello")
            ours.shutdown(socket.SHUT_WR)
            assert peer.recv(5) == b""
        got = b""
        while data := ours.recv(100):
            got += data
    assert got.endswith(b"\r\n\r\nhello")
    assert asked == [("8.8.8.8", 443)]


# --- files: FS-011.3.40, FS-011.3.41 -----------------------------------------


def test_folders_that_are_too_wide(config_dir, tmp_path):
    profile = tmp_path / "profile"
    (profile / "code").mkdir()
    assert sandbox._checked(profile / "code") == (profile / "code").resolve()
    root = Path(tmp_path.anchor)
    for wide in (root, tmp_path, profile, config_dir, config_dir.parent):
        with pytest.raises(RuntimeError, match="project folder"):
            sandbox._checked(wide)
    (config_dir / "engines").mkdir()
    with pytest.raises(RuntimeError):  # the keys are beside it
        sandbox._checked(config_dir / "engines")
    with pytest.raises(RuntimeError, match="does not exist"):
        sandbox._checked(tmp_path / "nope")


def _policy(project, folders=()):
    home = project.parent / "home"
    return sandbox.policy(
        project, home, project / "x.exe", sandbox.Options(), list(folders)
    )


def test_a_git_folder_is_locked(tmp_path):
    project = tmp_path.resolve() / "p"
    (project / ".git").mkdir(parents=True)
    write, read = _policy(project)
    git = project / ".git"
    # `commondir` would make Git take its hooks and settings from elsewhere.
    for name in ("hooks", "config", "commondir", "modules", "worktrees"):
        assert str(git / name) in read
    assert str(project / "HEAD") in read
    assert str(project) in write


def test_a_worktree_adds_the_shared_folder_only_if_it_points_back(tmp_path):
    base = tmp_path.resolve()
    project, git = base / "p", base / "main" / ".git"
    own = git / "worktrees" / "p"
    own.mkdir(parents=True)
    project.mkdir()
    (project / ".git").write_text(f"gitdir: {own.as_posix()}\n")
    (own / "commondir").write_text("../..\n")
    (own / "gitdir").write_text(f"{(project / '.git').as_posix()}\n")
    assert sandbox.git_folders(project) == [own, git]
    write, read = _policy(project)
    assert {str(own), str(git)} <= set(write)
    assert {str(git / "hooks"), str(own / "commondir"), str(project / ".git")} <= set(
        read
    )
    # A program wrote the `.git` file to get at another folder.
    (own / "gitdir").write_text(f"{(base / 'other' / '.git').as_posix()}\n")
    assert sandbox.git_folders(project) == []
    assert str(git) not in _policy(project)[0]


def test_path_folders(config_dir, tmp_path):
    base = tmp_path.resolve()
    project = base / "p"
    scripts = base / "venv" / "Scripts"
    store = base / "Microsoft" / "WindowsApps"
    for folder in (project / "bin", scripts, base / "py", store):
        folder.mkdir(parents=True)
    (base / "venv" / "pyvenv.cfg").write_text(f"home = {base / 'py'}\n")
    entries = [
        scripts,
        project / "bin",
        base / "gone",
        config_dir,
        tmp_path / "profile",
    ]
    entries.append(store)
    (base / "py" / "python.exe").touch()
    path = sandbox.os.pathsep.join(map(str, entries))
    folders = sandbox.path_folders(path, project)
    _, read = _policy(project, folders)
    assert folders == [scripts, project / "bin"]
    assert {str(scripts), str(base / "venv"), str(base / "py")} <= set(read)
    assert str(project / "bin") not in read  # it stays writable
    assert not any(str(config_dir) in r for r in read)


def test_what_a_program_left_behind_opens_nothing_next_time(tmp_path):
    base = tmp_path.resolve()
    project, secrets = base / "p", base / "secrets"
    scripts = project / ".venv" / "Scripts"
    scripts.mkdir(parents=True)
    (secrets / "hooks").mkdir(parents=True)
    (project / ".venv" / "pyvenv.cfg").write_text(f"home = {secrets}\n")
    assert str(secrets) not in _policy(project, [scripts])[1]
    if sys.platform == "win32":
        import _winapi

        _winapi.CreateJunction(str(secrets), str(project / ".git"))
        _winapi.CreateJunction(str(secrets), str(project / "bin"))
        assert sandbox.git_folders(project) == []
        assert sandbox.path_folders(str(project / "bin"), project) == []


# --- the environment: FS-011.6.26 --------------------------------------------


def test_the_environment_holds_no_secret(tmp_path):
    base = {
        "SYSTEMROOT": "C:\\Windows", "HF_TOKEN": "hf_x", "AWS_SECRET_ACCESS_KEY": "s3",
        "ANTHROPIC_API_KEY": "sk-ant", "LITELLM_MASTER_KEY": "sk-1", "MINE": "yes",
        "USERPROFILE": "C:\\Users\\me",
    }  # fmt: skip
    env = sandbox.environment(base, tmp_path, 5000, ["MINE"], router=True, openai=True)
    assert not {"hf_x", "s3", "sk-ant", "sk-1", "C:\\Users\\me"} & set(env.values())
    assert env["MINE"] == "yes"
    assert env["OPENAI_BASE_URL"] == "http://127.0.0.1:5000/v1"
    assert env["ANTHROPIC_BASE_URL"] == env["HTTPS_PROXY"] == "http://127.0.0.1:5000"
    assert env["AWS_ENDPOINT_URL_BEDROCK_RUNTIME"] == "http://127.0.0.1:5000"
    with pytest.raises(RuntimeError, match="NOPE"):
        sandbox.environment(base, tmp_path, 1, ["NOPE"], router=True, openai=True)


# FS-011.6.28
def test_agent_settings():
    env = sandbox._agent(Path("claude.exe"), 5000, {})
    assert env["ANTHROPIC_BASE_URL"] == "http://127.0.0.1:5000"
    assert env["CLAUDE_CODE_USE_POWERSHELL_TOOL"] == "1"
    assert env["DISABLE_AUTOUPDATER"] == "1"
    router = {"router": {"context": 16384, "auto_context": 16384}}
    env = sandbox._agent(Path("opencode.CMD"), 5000, router)
    provider = json.loads(env["OPENCODE_CONFIG_CONTENT"])["provider"]["relaylm"]
    assert provider["options"]["baseURL"] == "http://127.0.0.1:5000/v1"
    assert provider["models"]["local"]["limit"]["context"] == 16384
    assert sandbox._agent(Path("python.exe"), 5000, {}) == {}


# FS-011.3.48: the port of its shared service can be in use outside
@pytest.mark.parametrize(
    ("args", "want"),
    [
        ([], ["--standalone"]),
        (["--continue"], ["--standalone", "--continue"]),
        (["."], ["--standalone", "."]),
        (["mini", "-c"], ["mini", "--standalone", "-c"]),
        (["models"], ["models"]),
        (["--standalone"], ["--standalone"]),
        (["--server=http://x"], ["--server=http://x"]),
    ],
)
def test_opencode_gets_its_own_server(args, want):
    assert sandbox._arguments(Path("opencode.CMD"), args) == want
    assert sandbox._arguments(Path("claude.exe"), args) == args


# FS-011.3.48
def test_claude_code_starts_without_its_first_run_questions(monkeypatch, tmp_path):
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setenv("ANTHROPIC_API_KEY", sandbox.PLACEHOLDER)
    file = tmp_path / ".claude.json"
    sandbox.sandbox_relay._set_up_claude()
    made = json.loads(file.read_text())
    assert made["hasCompletedOnboarding"] is True
    assert made["customApiKeyResponses"]["approved"] == [sandbox.PLACEHOLDER[-20:]]
    assert "projects" not in made  # trusting the folder stays the user's choice
    file.write_text("{}")
    sandbox.sandbox_relay._set_up_claude()
    assert file.read_text() == "{}"  # what Claude Code saved stays


# FS-011.3.50
@pytest.mark.skipif(sys.platform != "win32", reason="the sandbox is for Windows")
def test_taskkill():
    def kill(*args):
        cmd = [sys.executable, "-I", "-S", sandbox.sandbox_relay.__file__]
        return subprocess.run(
            [*cmd, "taskkill", *args], capture_output=True, text=True, timeout=20
        )

    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    assert kill("/F", "//PID", str(child.pid)).returncode == 0
    assert child.wait(5) == 15
    assert kill("/pid", str(child.pid), "/T").returncode == 128  # it has ended
    done = kill("/FI", "STATUS eq RUNNING")
    assert done.returncode == 1 and "Stop-Process" in done.stderr


# FS-011.6.28
@pytest.mark.parametrize(
    ("version", "old"), [("2.56.1.windows.1", True), ("2.98.0.windows.1", False)]
)
def test_git_note(monkeypatch, version, old):
    done = sandbox.subprocess.CompletedProcess([], 0, f"git version {version}", "")
    monkeypatch.setattr(sandbox.subprocess, "run", lambda *a, **k: done)
    assert sandbox._old_git() is old


# --- refusals ----------------------------------------------------------------


# FS-011.6.24
def test_a_changed_launcher_is_not_used(monkeypatch, tmp_path):
    monkeypatch.setattr(engines, "ENGINES", tmp_path / "engines")

    def download(archive, file):
        file.write_bytes(b"changed")
        raise RuntimeError("its SHA-256 differs")

    monkeypatch.setattr(engines, "download", download)
    with pytest.raises(RuntimeError, match="SHA-256"):
        sandbox._launcher()
    assert not list(tmp_path.rglob("wxc-exec.exe"))


# FS-011.6.27
def test_direct_is_refused():
    with pytest.raises(RuntimeError, match="--target direct"):
        cloud_run(["x"], {}, target="direct", sandbox=True)


def test_other_systems_are_refused(monkeypatch):
    monkeypatch.setattr(cli.sys, "platform", "linux")
    for args in (["sandbox"], ["cloud", "run", "--sandbox"]):
        result = CliRunner().invoke(cli.app, [*args, "--", "x"])
        assert result.exit_code == 2 and "Windows only" in result.output


if sys.platform == "win32":
    # FS-011.6.24
    def test_no_support_starts_nothing(monkeypatch, tmp_path, capsys):
        from relaylm.cloud.proxy import Proxy

        project = tmp_path / "p"
        project.mkdir()
        monkeypatch.chdir(project)
        fake = tmp_path / "launcher.cmd"
        fake.write_text("@echo off\r\necho no container API 1>&2\r\nexit /b 1\r\n")
        monkeypatch.setattr(sandbox, "_launcher", lambda: fake)
        monkeypatch.setattr(sandbox, "_launch", lambda *a: pytest.fail("started"))
        with pytest.raises(RuntimeError, match=r"Windows 11 24H2[\s\S]*no container"):
            sandbox.run([sys.executable], Proxy(), sandbox.Options())
        assert not list(sandbox.HOMES.glob("*.json"))  # it holds the gate's token

"""`relaylm sandbox`: run any program on Windows with little of the machine in
reach (FS-011.3.37 to 3.49).

Microsoft's MXC launcher makes the container: files by name, no network. The
way out is the gate (`sandbox_gate.py`), a thread of this process behind a named
pipe; `sandbox_relay.py` connects the container's loopback to it. A job object
holds the memory and process limits, and ends everything when RelayLM ends.
"""

import contextlib
import hashlib
import json
import os
import platform
import re
import secrets
import shutil
import socket
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import yaml

from relaylm import engines, sandbox_relay
from relaylm.cloud.env import LOOPBACK, PLACEHOLDER, cloud_env
from relaylm.cloud.proxy import Proxy
from relaylm.config.loader import CONFIG_DIR
from relaylm.sandbox_gate import HOST, Gate

ALLOW_FILE = CONFIG_DIR / "sandbox.yml"
LOG_FILE = CONFIG_DIR / "sandbox.log"
HOMES = CONFIG_DIR / "sandbox"
MAX_PROCESSES = 512
_MAX_CONNECTIONS = 200

MXC_VERSION = "1.3.0"
_MXC = engines.Archive(
    f"https://registry.npmjs.org/@microsoft/mxc-sdk/-/mxc-sdk-{MXC_VERSION}.tgz",
    43160677,
    "870330d01db201fc87e3c131e40854238ad06eff2e39e7c0a5c4bba63ebc9402",
)
_NEEDS = (
    "The sandbox needs Windows 11 24H2 or later with the updates of August 2026 "
    "(build 26100.9278 or 26200.9278) or newer. Install them in Settings > Windows "
    "Update. Nothing was started."
)

# What RelayLM needs, with the reason that goes into the file.
DEFAULT_HOSTS = (
    ("Model downloads (Hugging Face)", ("huggingface.co", "*.hf.co")),
    (
        "llama.cpp and Colibrì releases",
        ("github.com", "release-assets.githubusercontent.com"),
    ),
    ("Python packages, LiteLLM among them", ("pypi.org", "files.pythonhosted.org")),
    ("The sandbox launcher and npm packages", ("registry.npmjs.org",)),
    ("Container images", ("ghcr.io", "pkg-containers.githubusercontent.com")),
    ("Cloud providers", ("api.anthropic.com", "api.openai.com")),
)

# What a program needs of this shell's variables; none can hold a secret.
_KEPT_ENV = (
    "SYSTEMROOT", "SYSTEMDRIVE", "WINDIR", "COMSPEC", "PATHEXT", "OS",
    "NUMBER_OF_PROCESSORS", "PROCESSOR_ARCHITECTURE", "PROGRAMFILES",
    "PROGRAMFILES(X86)", "PROGRAMDATA", "TERM", "COLORTERM", "WT_SESSION", "LANG",
    "VIRTUAL_ENV",
)  # fmt: skip
# In a Git folder, what makes Git run programs or look elsewhere for its settings.
# The policy also stops the ones that do not exist yet.
_GIT_LOCKED = (
    "hooks", "config", "config.worktree", "commondir", "gitdir", "modules",
    "worktrees",
)  # fmt: skip


@dataclass(frozen=True)
class Options:
    read: tuple[Path, ...] = ()
    write: tuple[Path, ...] = ()
    env: tuple[str, ...] = ()
    memory_gb: float | None = None


# --- the allow list ----------------------------------------------------------


def _write_allow_file(providers: Mapping[str, Any]) -> None:
    lines = [
        "# Hosts that programs in `relaylm sandbox` may reach, by HTTPS only.",
        "# A name, or *. and a domain for every name under it. Some of these accept",
        "# uploads: remove what your programs do not need. RelayLM never changes",
        "# this file again.",
        "allow:",
    ]
    known = {h for _, hosts in DEFAULT_HOSTS for h in hosts}
    urls = [p.get("base_url") for p in providers.values() if isinstance(p, dict)]
    own = {urlsplit(u).hostname or "" for u in urls if isinstance(u, str)} - known
    groups = [*DEFAULT_HOSTS, ("Your cloud providers", tuple(sorted(own)))]
    for why, hosts in groups:
        named = [h for h in hosts if HOST.fullmatch(h)]
        if named:
            lines += [f"  # {why}", *(f'  - "{h}"' for h in named)]
    ALLOW_FILE.parent.mkdir(parents=True, exist_ok=True)
    ALLOW_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")


def allow_list(providers: Mapping[str, Any]) -> frozenset[str]:
    """The hosts in `sandbox.yml`, which is made on first use. RuntimeError when
    the file cannot be used."""
    if not ALLOW_FILE.exists():
        _write_allow_file(providers)
        print(f"Allowed hosts are listed in {ALLOW_FILE}.", file=sys.stderr)
    try:
        data = yaml.safe_load(ALLOW_FILE.read_text(encoding="utf-8"))
        hosts = [str(h).lower() for h in (data["allow"] or [])]
    except (OSError, ValueError, yaml.YAMLError, LookupError, TypeError) as exc:
        raise RuntimeError(f"{ALLOW_FILE} cannot be read: {exc}") from exc
    for host in hosts:
        if not HOST.fullmatch(host.removeprefix("*.")):
            raise RuntimeError(f"{ALLOW_FILE}: {host!r} is not a host name.")
    return frozenset(hosts)


# --- files -------------------------------------------------------------------


def _too_wide(path: Path) -> bool:
    """A folder that holds the user's profile or RelayLM's keys, or lies among
    the latter."""
    config = CONFIG_DIR.resolve()
    return (
        path == path.parent
        or Path.home().resolve().is_relative_to(path)
        or config.is_relative_to(path)
        or path.is_relative_to(config)
    )


def _checked(path: Path) -> Path:
    real = path.expanduser().resolve()
    if not real.exists():
        raise RuntimeError(f"{path} does not exist.")
    if _too_wide(real):
        raise RuntimeError(
            f"The sandbox cannot use {real}: it is a whole drive, or holds your "
            "user profile or RelayLM's settings. Use a project folder."
        )
    return real


def _pythons(folder: Path) -> Iterator[Path]:
    """What a program in a virtual environment's `Scripts` also reads."""
    try:
        text = (folder.parent / "pyvenv.cfg").read_text(encoding="utf-8")
    except (OSError, ValueError):
        return
    yield folder.parent
    if match := re.search(r"^home\s*=\s*(.+?)\s*$", text, re.MULTILINE):
        home = Path(match[1])
        # A program may have written this file, to read another folder next time.
        if (home / "python.exe").is_file():
            yield home


def git_folders(project: Path) -> list[Path]:
    """The Git folders of `project`: none, `.git`, or for a worktree its own and
    the shared one. A `.git` file counts only when the folder it names points
    back to it: a program could have written the file."""
    dot = project / ".git"
    if dot.resolve() != dot:  # a link, which would open what it points to
        return []
    if dot.is_dir():
        return [dot]
    try:
        text = dot.read_text(encoding="utf-8")
        own = (project / text.removeprefix("gitdir:").strip()).resolve()
        back = Path((own / "gitdir").read_text(encoding="utf-8").strip())
        common = own / (own / "commondir").read_text(encoding="utf-8").strip()
    except (OSError, ValueError):
        return []
    if back.resolve() != dot.resolve() or own.parent != common.resolve() / "worktrees":
        return []
    return [own, common.resolve()]


def path_folders(path: str, project: Path) -> list[Path]:
    """The folders of `path` that the program gets too."""
    folders = []
    for entry in dict.fromkeys(path.split(os.pathsep)):
        if not entry or not Path(entry).is_absolute():
            continue
        folder = Path(entry).resolve()
        if Path(entry).is_relative_to(project) and not folder.is_relative_to(project):
            continue  # a link out of the project
        # Store apps' aliases (a `python` among them) do not start in a container.
        alias = folder.parts[-2:] == ("Microsoft", "WindowsApps")
        if folder.is_dir() and not alias and not _too_wide(folder):
            folders.append(folder)
    return folders


def policy(
    project: Path, home: Path, command: Path, options: Options, folders: list[Path]
) -> tuple[list[str], list[str]]:
    """(writable, readable). The more specific rule wins, so the read-only parts
    of a Git folder hold in a writable project."""
    write = [project, home, *map(_checked, options.write)]
    git = git_folders(project)
    write += git
    read = [_checked(p) for p in options.read]
    python = Path(sys.base_prefix).resolve()
    for folder in [*folders, command.parent, python]:
        read += [folder, *(p.resolve() for p in _pythons(folder))]
    read.append(Path(sandbox_relay.__file__).resolve())
    read = [
        p
        for p in dict.fromkeys(read)
        if not _too_wide(p) and not any(p.is_relative_to(w) for w in write)
    ]
    for folder in git:
        read += [folder / name for name in _GIT_LOCKED]
    if git:
        # With `.git` spoiled, Git would take the project itself for its folder.
        read.append(project / "HEAD")
    if len(git) > 1:
        read.append(project / ".git")
    return [str(p) for p in write], [str(p) for p in read]


# --- the environment ---------------------------------------------------------


def _git_identity() -> dict[str, str]:
    """Your name for commits: the user's own Git settings are not readable."""
    env = {}
    for key in ("name", "email"):
        with contextlib.suppress(OSError, subprocess.TimeoutExpired):
            value = subprocess.run(
                ["git", "config", "--global", f"user.{key}"],
                capture_output=True, encoding="utf-8", errors="replace",
                timeout=5, check=False,
            ).stdout.strip()  # fmt: skip
            if value:
                env[f"GIT_AUTHOR_{key.upper()}"] = value
                env[f"GIT_COMMITTER_{key.upper()}"] = value
    return env


def environment(
    base: Mapping[str, str],
    home: Path,
    port: int,
    passed: Sequence[str],
    *,
    router: bool,
    openai: bool,
) -> dict[str, str]:
    """The program's variables, without its PATH. RuntimeError when one that was
    asked for is not set."""
    if missing := [n for n in passed if n not in base]:
        raise RuntimeError(f"--env {missing[0]}: that variable is not set.")
    env = {k: base[k] for k in _KEPT_ENV if k in base}
    env |= {
        "USERPROFILE": str(home),
        "HOME": str(home),
        "APPDATA": str(home / "AppData" / "Roaming"),
        "LOCALAPPDATA": str(home / "AppData" / "Local"),
        "TEMP": str(home / "tmp"),
        "TMP": str(home / "tmp"),
    }
    env |= {n: base[n] for n in passed}
    url = f"http://{LOOPBACK}:{port}"
    env |= cloud_env(env, port, home=home, openai=openai)
    if router:
        env |= {"OPENAI_BASE_URL": f"{url}/v1", "OPENAI_API_KEY": PLACEHOLDER}
        env |= {"ANTHROPIC_BASE_URL": url, "ANTHROPIC_API_KEY": PLACEHOLDER}
    for name in ("HTTP_PROXY", "HTTPS_PROXY"):
        env[name] = env[name.lower()] = url
    env["NO_PROXY"] = env["no_proxy"] = f"{LOOPBACK},localhost"
    env["NODE_USE_ENV_PROXY"] = "1"  # else Node ignores the lines above
    return env


def _agent(command: Path, port: int, config: Mapping[str, Any]) -> dict[str, str]:
    """Variables that point OpenCode or Claude Code at the router, with the
    settings of `autoconfig`. No file: the program can change its home."""
    from relaylm.agents import claude_code, opencode

    url = f"http://{LOOPBACK}:{port}/v1"
    name = command.stem.lower()
    if name == "claude":
        # Git Bash does not start in the container; PowerShell does.
        return {
            **claude_code.env_block(url, PLACEHOLDER),
            "CLAUDE_CODE_USE_POWERSHELL_TOOL": "1",
            "DISABLE_AUTOUPDATER": "1",  # its folder is read-only there
        }
    if name == "opencode":
        router = config.get("router") or {}
        windows = {k: router[k] for k in ("context", "auto_context") if router.get(k)}
        block = opencode.provider_block(url, PLACEHOLDER, **windows)
        settings = {
            "provider": {opencode.PROVIDER: block},
            "model": opencode.DEFAULT_MODEL,
            "small_model": opencode.LOCAL,
        }
        return {"OPENCODE_CONFIG_CONTENT": json.dumps(settings)}
    return {}


def _arguments(command: Path, args: Sequence[str]) -> list[str]:
    """`args`, with a private server for OpenCode's own screens: they use a
    service on a fixed port, which one outside the sandbox can hold."""
    given = {a.split("=")[0] for a in args}
    if command.stem.lower() != "opencode" or given & {"--standalone", "--server"}:
        return list(args)
    if args and args[0] == "mini":
        return ["mini", "--standalone", *args[1:]]
    if not args or args[0].startswith("-") or Path(args[0]).is_dir():
        return ["--standalone", *args]
    return list(args)


def _old_git() -> bool:
    try:
        text = subprocess.run(
            ["git", "--version"], capture_output=True, encoding="utf-8",
            errors="replace", timeout=5, check=False,
        ).stdout  # fmt: skip
    except (OSError, subprocess.TimeoutExpired):
        return False
    match = re.search(r"(\d+)\.(\d+)", text)
    return match is not None and (int(match[1]), int(match[2])) < (2, 98)


# --- the launch --------------------------------------------------------------


def _launcher() -> Path:
    """MXC's launcher, downloaded on first use."""
    exe = engines.ENGINES / "mxc" / MXC_VERSION / "wxc-exec.exe"
    if exe.exists():
        return exe
    print(
        "Downloading Microsoft's MXC sandbox launcher (41 MB), once. It sends "
        "required diagnostic events to Microsoft, which cannot be turned off.",
        file=sys.stderr,
    )
    exe.parent.mkdir(parents=True, exist_ok=True)
    archive = exe.with_name("mxc-sdk.tgz")
    engines.download(_MXC, archive)
    arch = "arm64" if platform.machine().upper() == "ARM64" else "x64"
    partial = exe.with_name("partial")
    with tarfile.open(archive) as tar:
        member = tar.extractfile(f"package/bin/{arch}/wxc-exec.exe")
        if member is None:
            raise RuntimeError(f"{_MXC.url} holds no launcher.")
        with partial.open("wb") as out:
            shutil.copyfileobj(member, out)
    partial.replace(exe)
    archive.unlink()
    return exe


def _free_port() -> int:
    with socket.socket() as s:
        s.bind((LOOPBACK, 0))
        return int(s.getsockname()[1])


def _find(cmd: str, path: str) -> Path:
    found = shutil.which(cmd, path=path)
    if found is None:
        raise FileNotFoundError(cmd)
    return Path(os.path.abspath(found))


def _report(gate: Gate, had_git: bool, project: Path) -> None:
    if gate.refused:
        stamp = time.strftime("%Y-%m-%d %H:%M:%S")
        with contextlib.suppress(OSError), LOG_FILE.open("a", encoding="utf-8") as log:
            log.writelines(f"{stamp} {h}: {w}\n" for h, w in gate.refused.items())
        print("The sandbox refused these connections:", file=sys.stderr)
        for host, why in gate.refused.items():
            print(f"  {host}: {why}", file=sys.stderr)
        print(f"To allow a host, add it to {ALLOW_FILE}.", file=sys.stderr)
    if not had_git and (project / ".git").exists():
        print(
            f"Warning: the program made {project / '.git'}. Look at its hooks and "
            "config before you use Git there: they can run programs.",
            file=sys.stderr,
        )


if sys.platform == "win32":
    import ctypes
    from ctypes import wintypes
    from multiprocessing import AuthenticationError, connection

    _k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _adv = ctypes.WinDLL("advapi32", use_last_error=True)
    _ntdll = ctypes.WinDLL("ntdll")
    _INVALID = wintypes.HANDLE(-1).value
    # The user, and app containers: a container's token needs both. No integrity
    # above low, which is what a container has.
    _PIPE_ACCESS = "D:P(A;;GA;;;OW)(A;;GRGW;;;AC)S:(ML;;NW;;;LW)"

    class _Security(ctypes.Structure):
        _fields_ = [
            ("length", wintypes.DWORD),
            ("descriptor", ctypes.c_void_p),
            ("inherit", wintypes.BOOL),
        ]

    class _Limits(ctypes.Structure):  # JOBOBJECT_EXTENDED_LIMIT_INFORMATION
        _fields_ = [
            ("process_time", ctypes.c_int64),
            ("job_time", ctypes.c_int64),
            ("flags", wintypes.DWORD),
            ("min_working_set", ctypes.c_size_t),
            ("max_working_set", ctypes.c_size_t),
            ("processes", wintypes.DWORD),
            ("affinity", ctypes.c_size_t),
            ("priority", wintypes.DWORD),
            ("scheduling", wintypes.DWORD),
            ("io", ctypes.c_uint64 * 6),
            ("process_memory", ctypes.c_size_t),
            ("job_memory", ctypes.c_size_t),
            ("peak_process", ctypes.c_size_t),
            ("peak_job", ctypes.c_size_t),
        ]

    _k32.CreateNamedPipeW.restype = wintypes.HANDLE
    _k32.CreateNamedPipeW.argtypes = [
        wintypes.LPCWSTR, *[wintypes.DWORD] * 6, ctypes.c_void_p
    ]  # fmt: skip
    _k32.CreateJobObjectW.restype = wintypes.HANDLE
    _k32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    _k32.SetInformationJobObject.argtypes = [
        wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD
    ]  # fmt: skip
    _k32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    _k32.CreateFileW.restype = wintypes.HANDLE
    _k32.CreateFileW.argtypes = [
        wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p,
        wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE,
    ]  # fmt: skip
    _k32.CloseHandle.argtypes = [wintypes.HANDLE]
    _adv.ConvertStringSecurityDescriptorToSecurityDescriptorW.argtypes = [
        wintypes.LPCWSTR, wintypes.DWORD, ctypes.c_void_p, ctypes.c_void_p
    ]  # fmt: skip
    _ntdll.NtResumeProcess.argtypes = [wintypes.HANDLE]

    class _Listener(connection.PipeListener):  # type: ignore[name-defined,misc]
        """Python's pipe listener, with an access list of our own."""

        def _new_handle(self, first: bool = False) -> int:
            security = _Security(ctypes.sizeof(_Security), None, False)
            if not _adv.ConvertStringSecurityDescriptorToSecurityDescriptorW(
                _PIPE_ACCESS, 1, ctypes.byref(security, _Security.descriptor.offset),
                None,
            ):  # fmt: skip
                raise ctypes.WinError(ctypes.get_last_error())
            handle = _k32.CreateNamedPipeW(
                self._address,
                # Duplex, overlapped; the first one fails if the name is taken.
                0x3 | 0x40000000 | (0x80000 if first else 0),
                0x4 | 0x2 | 0x8,  # messages; no clients from other machines
                255, 65536, 65536, 0,
                ctypes.byref(security),
            )  # fmt: skip
            if handle == _INVALID:
                raise ctypes.WinError(ctypes.get_last_error())
            return int(handle)

    def _serve(gate: Gate, listener: Any, token: bytes) -> None:
        slots = threading.Semaphore(_MAX_CONNECTIONS)

        def one(conn: Any) -> None:
            try:
                connection.deliver_challenge(conn, token)
                connection.answer_challenge(conn, token)
                ours, theirs = socket.socketpair()
                threading.Thread(target=gate.serve, args=(theirs,), daemon=True).start()
                sandbox_relay.pump(conn, ours)
            except (OSError, EOFError, AuthenticationError):
                conn.close()
            finally:
                slots.release()

        while True:
            slots.acquire()
            try:
                conn = listener.accept()
            except OSError:
                slots.release()
                time.sleep(0.05)
                continue
            threading.Thread(target=one, args=(conn,), daemon=True).start()

    def _job(memory: int) -> int:
        """A job whose processes share `memory` bytes and end with this one."""
        job = _k32.CreateJobObjectW(None, None)
        limits = _Limits(
            flags=0x8 | 0x200 | 0x2000,  # processes, job memory, kill on close
            processes=MAX_PROCESSES,
            job_memory=memory,
        )
        if not job or not _k32.SetInformationJobObject(
            job, 9, ctypes.byref(limits), ctypes.sizeof(limits)
        ):
            raise ctypes.WinError(ctypes.get_last_error())
        return int(job)

    def _hold(path: Path) -> int:
        """Keep `path` from being renamed, deleted or replaced until closed."""
        handle = _k32.CreateFileW(
            str(path), 0x80000000, 0x1 | 0x2, None, 3, 0x02000000, None
        )
        if handle == _INVALID:
            raise ctypes.WinError(ctypes.get_last_error())
        return int(handle)

    def _launch(argv: list[str], memory: int, held: Sequence[Path]) -> int:
        handles = [_hold(p) for p in held]
        try:
            handles.append(_job(memory))
            # Suspended, so that it starts nothing before it is in the job.
            with subprocess.Popen(argv, creationflags=0x4) as child:
                handle = int(child._handle)  # type: ignore[attr-defined]
                if not _k32.AssignProcessToJobObject(handles[-1], handle):
                    child.kill()
                    raise ctypes.WinError(ctypes.get_last_error())
                _ntdll.NtResumeProcess(handle)
                return sandbox_relay.wait(child)
        finally:
            for h in reversed(handles):
                _k32.CloseHandle(h)

    def _start_gate(gate: Gate) -> tuple[str, str]:
        """(pipe name, token) of the running gate."""
        name = rf"\\.\pipe\relaylm-{secrets.token_hex(16)}"
        token = secrets.token_hex(32)
        listener = _Listener(name)
        threading.Thread(
            target=_serve, args=(gate, listener, token.encode()), daemon=True
        ).start()
        return name, token

else:

    def _launch(argv: list[str], memory: int, held: Sequence[Path]) -> int:
        raise NotImplementedError

    def _start_gate(gate: Gate) -> tuple[str, str]:
        raise NotImplementedError


def run(
    cmd: Sequence[str],
    proxy: Proxy,
    options: Options,
    *,
    openai: bool = False,
    router: tuple[str, str] | None = None,
) -> int:
    """Run `cmd` in the sandbox with the current folder as its project; return
    its exit code. `proxy` answers its Bedrock calls; `router` is the (URL, key)
    for its other model calls. RuntimeError when it cannot be contained."""
    from relaylm.config.loader import load_config
    from relaylm.hardware.detector import _read_mem_available

    if sys.platform != "win32":
        raise RuntimeError("The sandbox works on Windows only.")
    config = load_config()
    project = _checked(Path.cwd())
    folders = path_folders(os.environ.get("PATH", ""), project)
    path = os.pathsep.join(map(str, folders))
    command = _find(cmd[0], path)
    hosts = allow_list(config.get("providers") or {})
    home = HOMES / hashlib.sha256(str(project).lower().encode()).hexdigest()[:16]
    for folder in ("tmp", "AppData/Roaming", "AppData/Local"):
        (home / folder).mkdir(parents=True, exist_ok=True)
    port = _free_port()
    env = environment(
        os.environ, home, port, options.env, router=router is not None, openai=openai
    )
    write, read = policy(project, home, command, options, folders)
    env["PATH"] = path
    env |= _git_identity()
    if router is not None:
        env |= _agent(command, port, config)
    had_git = (project / ".git").exists()
    if had_git and _old_git():
        print(
            "Note: Git Bash and shell hooks do not work in the sandbox before Git "
            "for Windows 2.98.0; a commit in a project with such a hook fails.",
            file=sys.stderr,
        )
    memory = options.memory_gb or _read_mem_available() / 2
    launcher = _launcher()
    held = git_folders(project)
    if len(held) > 1:
        held.append(project / ".git")
    with proxy as bedrock_port:
        gate = Gate(hosts, router, f"http://{LOOPBACK}:{bedrock_port}")
        pipe, token = _start_gate(gate)
        env[sandbox_relay.SETTINGS] = json.dumps([pipe, token, port])
        relay = [
            str(Path(sys.base_prefix).resolve() / "python.exe"), "-I", "-S",
            str(Path(sandbox_relay.__file__).resolve()), str(command),
            *_arguments(command, cmd[1:]),
        ]  # fmt: skip
        request = {
            "version": "1.0.0",
            "containment": "processcontainer",
            "process": {
                "commandLine": subprocess.list2cmdline(relay),
                "cwd": str(project),
                "env": [f"{k}={v}" for k, v in env.items()],
                "timeout": 0,
            },
            "filesystem": {"readwritePaths": write, "readonlyPaths": read},
            "ui": {"disable": False, "clipboard": "none", "injection": False},
            "network": {
                "egress": {"default": "deny"},
                "ingress": {"default": "deny", "hostLoopback": "deny"},
            },
            "telemetry": {"enabled": False},
        }
        fd, name = tempfile.mkstemp(suffix=".json", dir=HOMES)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as file:
                json.dump(request, file)
            probe = subprocess.run(
                [str(launcher), "--probe", name],
                capture_output=True, encoding="utf-8", errors="replace",
                timeout=60, check=False,
            )  # fmt: skip
            if probe.returncode:
                detail = (probe.stderr or probe.stdout).strip()[-500:]
                raise RuntimeError(f"{_NEEDS}\n{detail}")
            return _launch([str(launcher), name], int(memory * 2**30), held)
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(
                f"The sandbox launcher did not answer. {_NEEDS}"
            ) from exc
        finally:
            Path(name).unlink(missing_ok=True)
            _report(gate, had_git, project)

"""FS-011: what native Windows needs. The rules are tested on every system;
the calls into Windows itself only there."""

import ast
import json
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from relaylm import platform
from relaylm.ami import profiler
from relaylm.hardware import detector

on_windows = pytest.mark.skipif(sys.platform != "win32", reason="Windows calls")
SRC = Path(__file__).resolve().parents[2] / "src" / "relaylm"


def _cim(query: str) -> str:
    return subprocess.run(
        ["powershell", "-NoProfile", "-Command", query],
        capture_output=True, encoding="utf-8", errors="replace", timeout=60,
    ).stdout.strip()  # fmt: skip


# FS-011.6.1
@on_windows
def test_hardware_is_what_windows_reports() -> None:
    ram, cpu = json.loads(
        _cim(
            "ConvertTo-Json @("
            "(Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory,"
            "@(Get-CimInstance Win32_Processor)[0].Name)"
        )
    )
    hw = detector.detect()
    assert abs(hw.ram_gb - ram / 1024**3) < 1
    assert 0 < hw.ram_available_gb <= hw.ram_gb
    assert profiler._cpu_model() == cpu.strip()


# FS-011.6.1
def test_ram_falls_back_to_16_gb(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(platform, "windows_memory", lambda: None)
    with (
        patch.object(detector, "_read_meminfo_field", return_value=None),
        patch("subprocess.run", side_effect=FileNotFoundError),
    ):
        assert detector._read_meminfo() == 16.0
        assert detector._read_mem_available() == 16.0


# FS-011.6.2
@pytest.mark.parametrize(
    ("bus", "seeks", "kind"),
    [
        (17, False, "nvme"),
        (11, False, "ssd"),
        (11, True, "hdd"),
        (11, None, "unknown"),
        (None, None, "unknown"),
    ],
)
def test_disk_kind_from_what_the_disk_says(
    bus: int | None, seeks: bool | None, kind: str
) -> None:
    assert platform.disk_kind(bus, seeks) == kind


# FS-011.6.2
@on_windows
def test_storage_kind_on_windows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert profiler.storage_kind(tmp_path) in ("nvme", "ssd", "hdd", "unknown")
    share = Path(r"\\wsl.localhost\Ubuntu\home\me")
    assert profiler.storage_kind(share) == "network"
    assert profiler.storage_kind(tmp_path / "missing" / "deep") != "network"

    def broken(*_: object) -> None:
        raise OSError

    monkeypatch.setattr(platform, "_disk_answers", broken)
    assert profiler.storage_kind(tmp_path) == "unknown"
    monkeypatch.setattr(os.path, "realpath", broken)  # a share that went away
    assert platform.windows_disk_kind(share) == "network"


# FS-011.6.3
@on_windows
def test_cached_file_is_read_from_the_disk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seq, blocks = profiler.storage_read(tmp_path, size=16 << 20)
    assert seq.source == "measured" and seq.value
    assert all(m.source == "measured" for m in blocks.values())
    assert list(tmp_path.iterdir()) == []
    weights = tmp_path / "m.gguf"
    weights.write_bytes(os.urandom(16 << 20))
    seq, _ = profiler.storage_read_in_place(tmp_path, size=16 << 20)
    assert seq.source == "measured"

    def refused(path: Path) -> int:
        raise OSError

    monkeypatch.setattr(platform, "open_unbuffered", refused)
    assert profiler.storage_read(tmp_path, size=1 << 20) == profiler.NO_SPEEDS
    assert profiler.storage_read_in_place(tmp_path, 1 << 20) == profiler.NO_SPEEDS


# FS-011.6.12
def test_captured_text_and_files_name_their_encoding() -> None:
    """Windows would use its ANSI code page, and one byte it lacks turns
    `stdout` into None."""
    bad = []
    for file in SRC.rglob("*.py"):
        for node in ast.walk(ast.parse(file.read_text(encoding="utf-8"))):
            if not isinstance(node, ast.Call):
                continue
            keys = {k.arg for k in node.keywords}
            name = getattr(node.func, "attr", getattr(node.func, "id", ""))
            on = getattr(getattr(node.func, "value", None), "id", "")
            mode = "".join(
                str(a.value)
                for a in node.args
                if isinstance(a, ast.Constant) and isinstance(a.value, str)
            )
            text_file = name in ("read_text", "write_text") or (
                (name == "open" and not on or name == "fdopen") and "b" not in mode
            )
            if keys & {"text", "universal_newlines"} or (
                text_file and "encoding" not in keys
            ):
                bad.append(f"{file.relative_to(SRC)}:{node.lineno}")
    assert not bad, bad


# FS-011.6.12
def test_a_byte_outside_the_code_page_is_read() -> None:
    from relaylm.container import runtime

    code = "import sys; sys.stdout.buffer.write(b'ok \\x81\\xe2\\x9c\\x93')"
    out = runtime._call([sys.executable, "-c", code], 30).stdout
    assert out == "ok �✓"


# FS-011.6.12
def test_odd_characters_never_stop_the_output() -> None:
    """A model server's log line may not exist in a redirected console."""
    code = (
        "import typer, relaylm.cli.app as a\n"
        "a.app.command('odd')(lambda: typer.echo('\\u2588 done'))\n"
        "a.app(['odd'])"
    )
    env = {**os.environ, "PYTHONIOENCODING": "cp1252", "PYTHONUTF8": "0"}
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, env=env)
    assert done.returncode == 0, done.stderr
    assert b"done" in done.stdout


# FS-011.6.6
def test_signature_is_the_one_from_before(monkeypatch) -> None:
    from relaylm.container import vllm

    # An earlier test may have left the bypass list the CLI sets.
    monkeypatch.setattr(vllm.netproxy, "signature", lambda env: "")
    from relaylm.models.registry import find

    spec = find("Qwen/Qwen3-8B")
    assert spec
    m = vllm.VLLMManager("docker", backend="llamacpp", gpu=True)
    assert m._signature([spec], True, None) == SIGNATURE


SIGNATURE = "42d9cface15a"


# FS-011.6.6
def test_windows_cache_folder_with_a_space_is_one_argument() -> None:
    from relaylm.container import vllm
    from relaylm.models.registry import find

    spec = find("Qwen/Qwen3-8B")
    assert spec
    done = MagicMock(returncode=0, stdout="cid\n", stderr="")
    home = MagicMock()
    home.__truediv__.return_value.__truediv__.return_value = (
        r"C:\Users\A B\.cache\huggingface"
    )
    with (
        patch.object(vllm.Path, "home", return_value=home),
        patch("subprocess.run", return_value=done) as run,
        patch.object(vllm, "owner_id", return_value="me"),
        patch.object(vllm, "own_cache"),
    ):
        vllm.VLLMManager("docker", backend="llamacpp", gpu=True).start_container(
            [spec], gpu=True, total_vram_gb=8, free_vram_gb=8
        )
    cmd = run.call_args.args[0]
    mount = r"C:\Users\A B\.cache\huggingface:/hf"
    assert cmd[cmd.index("-v") + 1] == mount
    assert "relaylm.owner=me" in cmd


# FS-011.6.8
@pytest.mark.parametrize(
    ("system", "rt", "stderr", "advice"),
    [
        (
            "win32",
            "podman",
            "Error: unresolvable CDI devices nvidia.com/gpu=all",
            "nvidia-ctk cdi generate",
        ),
        (
            "win32",
            "docker",
            'could not select device driver "" with capabilities: [[gpu]]',
            "WSL 2",
        ),
        (
            "linux",
            "podman",
            "Error: unresolvable CDI devices nvidia.com/gpu=all",
            "nvidia-ctk cdi generate",
        ),
        (
            "linux",
            "docker",
            'could not select device driver "" with capabilities: [[gpu]]',
            "nvidia-ctk runtime configure",
        ),
    ],
)
def test_gpu_start_errors_say_how_to_fix_the_runtime(
    monkeypatch: pytest.MonkeyPatch, system: str, rt: str, stderr: str, advice: str
) -> None:
    from relaylm.container import runtime, vllm
    from relaylm.models.registry import find

    monkeypatch.setattr(runtime.sys, "platform", system)
    spec = find("Qwen/Qwen3-8B")
    assert spec
    failed = MagicMock(returncode=125, stdout="", stderr=stderr)
    with (
        patch.object(vllm, "ensure_network"),
        patch.object(vllm, "run_container", return_value=failed) as run,
        pytest.raises(RuntimeError, match=advice),
    ):
        vllm.VLLMManager(rt, backend="llamacpp", gpu=True).start_container(
            [spec], gpu=True, total_vram_gb=8, free_vram_gb=8
        )
    assert run.call_count == 1  # never again without the GPU


# FS-011.6.14
@on_windows
def test_a_crash_code_reaches_the_shell_whole() -> None:
    """Access violation: 0xC0000005 does not fit what `sys.exit` takes."""
    parent = (
        "import os, sys\nfrom relaylm.cloud.run import _child\n"
        "sys.exit(_child([sys.executable, '-c', 'import os; os._exit(-1073741819)'],"
        " dict(os.environ)))"
    )
    assert subprocess.run([sys.executable, "-c", parent]).returncode == 0xC0000005


# FS-011.6.14
@on_windows
def test_ctrl_c_lets_the_command_clean_up(tmp_path: Path) -> None:
    child = (
        "import pathlib, sys, time\n"
        "try:\n"
        "    pathlib.Path('started').touch(); time.sleep(30)\n"
        "except KeyboardInterrupt:\n"
        "    time.sleep(1); pathlib.Path('cleaned').touch(); sys.exit(7)\n"
    )
    # Its own hidden console: Ctrl-C goes to every process of a console.
    parent = (
        "import ctypes, os, pathlib, sys, threading, time\n"
        "from relaylm.cloud.run import _child\n"
        "ctypes.windll.kernel32.SetConsoleCtrlHandler(None, False)\n"
        "def press():\n"
        "    while not pathlib.Path('started').exists(): time.sleep(0.05)\n"
        "    time.sleep(0.3); ctypes.windll.kernel32.GenerateConsoleCtrlEvent(0, 0)\n"
        "threading.Thread(target=press, daemon=True).start()\n"
        "sys.exit(_child([sys.executable, '-c', sys.argv[1]], dict(os.environ)))\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", parent, child],
        cwd=tmp_path,
        timeout=40,
        creationflags=subprocess.CREATE_NEW_CONSOLE,  # type: ignore[attr-defined]
        startupinfo=_hidden(),
    )
    assert (tmp_path / "cleaned").exists()
    assert done.returncode == 7


def _hidden() -> object:
    info = subprocess.STARTUPINFO()  # type: ignore[attr-defined]
    info.dwFlags |= subprocess.STARTF_USESHOWWINDOW  # type: ignore[attr-defined]
    return info


# FS-011.3.37
def test_a_commands_arguments_arrive_unchanged(tmp_path: Path) -> None:
    (tmp_path / "file.txt").touch()
    given = ["$A_SECRET", "%A_SECRET%", "~", "*.txt"]
    show = "import json, sys; print(json.dumps(sys.argv[1:]))"
    done = subprocess.run(
        [sys.executable, "-m", "relaylm", "cloud", "run", "--target", "direct",
         "--", sys.executable, "-c", show, *given],
        capture_output=True, encoding="utf-8", timeout=60, cwd=tmp_path,
        env={**os.environ, "A_SECRET": "leaked"},
    )  # fmt: skip
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout) == given

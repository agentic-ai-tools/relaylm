"""Host processes RelayLM starts: detached from the terminal, recognised by a
later command, and stopped with everything they started."""

import contextlib
import os
import signal
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import BinaryIO

if sys.platform == "win32":
    import ctypes
    from ctypes import wintypes

    _k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _k32.OpenProcess.restype = wintypes.HANDLE
    _k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    _k32.CloseHandle.argtypes = [wintypes.HANDLE]
    _k32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    _k32.GetProcessTimes.argtypes = [
        wintypes.HANDLE, *[ctypes.POINTER(wintypes.FILETIME)] * 4
    ]  # fmt: skip
    # Inherited by what we start: a missing DLL ends a server that has no window,
    # and does not leave it waiting behind an error dialog.
    _k32.SetErrorMode(0x1 | 0x2)  # FAILCRITICALERRORS, NOGPFAULTERRORBOX
    _QUERY_AND_WAIT = 0x1000 | 0x00100000  # QUERY_LIMITED_INFORMATION, SYNCHRONIZE
    _WAIT_TIMEOUT = 0x102

    def start(
        args: Sequence[str],
        log: BinaryIO,
        env: Mapping[str, str],
        cwd: Path | None = None,
    ) -> "subprocess.Popen[bytes]":
        """Start `args` with its output in `log`; it outlives this command and
        its terminal."""
        # A console of its own that shows no window. Without any console, each
        # program the server starts would open a window.
        flags = subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP

        def popen(more: int) -> "subprocess.Popen[bytes]":
            return subprocess.Popen(
                args,
                stdout=log,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                env=dict(env),
                cwd=cwd,
                creationflags=flags | more,
            )

        try:
            # Some terminals end every process of their job when they close.
            return popen(subprocess.CREATE_BREAKAWAY_FROM_JOB)
        except PermissionError:  # this job does not let go of its processes
            return popen(0)

    def started_at(pid: int) -> int | None:
        """When the running process `pid` was created; None when none runs. With
        the pid it names one process: Windows gives pids out again."""
        handle = _k32.OpenProcess(_QUERY_AND_WAIT, False, pid)
        if not handle:
            return None
        try:
            if _k32.WaitForSingleObject(handle, 0) != _WAIT_TIMEOUT:
                return None  # ended, but someone still holds a handle
            made, *rest = (wintypes.FILETIME() for _ in range(4))
            if not _k32.GetProcessTimes(handle, made, *rest):
                return None
            return (made.dwHighDateTime << 32) | made.dwLowDateTime
        finally:
            _k32.CloseHandle(handle)

    def end(pid: int, force: bool) -> None:
        """End `pid` and every process under it."""
        # The full path: Windows looks in the current folder before System32.
        taskkill = Path(os.environ["SYSTEMROOT"], "System32", "taskkill.exe")
        with contextlib.suppress(OSError, subprocess.TimeoutExpired):
            subprocess.run(
                [str(taskkill), "/PID", str(pid), "/T", "/F"],
                capture_output=True,
                timeout=30,
                check=False,
            )

else:

    def start(
        args: Sequence[str],
        log: BinaryIO,
        env: Mapping[str, str],
        cwd: Path | None = None,
    ) -> "subprocess.Popen[bytes]":
        """Start `args` with its output in `log`; it outlives this command and
        its terminal."""
        # Its own session, so ^C here does not reach it.
        return subprocess.Popen(
            args,
            stdout=log,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            env=dict(env),
            cwd=cwd,
            start_new_session=True,
        )

    def started_at(pid: int) -> int | None:
        """None: here a process is recognised by its command line."""
        return None

    def end(pid: int, force: bool) -> None:
        """End `pid` and every process under it."""
        with contextlib.suppress(ProcessLookupError):
            os.killpg(pid, signal.SIGKILL if force else signal.SIGTERM)

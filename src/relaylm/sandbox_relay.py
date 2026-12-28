"""The part of the sandbox that runs inside it, started by `sandbox.py`.

The container has no network, only its own loopback. This listens there, hands
every connection to RelayLM's gate through a named pipe, and runs the command.
Standard library only: nothing else of RelayLM is readable inside.

It is also the program's `taskkill`: Windows' own is refused in a container, and
in a console then asks for a password and waits.
"""

import contextlib
import json
import os
import signal
import socket
import subprocess
import sys
import threading
from typing import Any

SETTINGS = "RELAYLM_SANDBOX_GATE"  # pipe name, token and port, for this file only


def pump(conn: Any, sock: socket.socket) -> None:
    """Copy bytes between a pipe connection and `sock` until both sides have
    ended. An empty message says that a side has no more to send."""

    def up() -> None:
        with contextlib.suppress(OSError):
            while data := sock.recv(65536):
                conn.send_bytes(data)
        with contextlib.suppress(OSError):
            conn.send_bytes(b"")

    sending = threading.Thread(target=up, daemon=True)
    sending.start()
    how = socket.SHUT_RDWR
    with contextlib.suppress(OSError, EOFError):
        while data := conn.recv_bytes():
            sock.sendall(data)
        how = socket.SHUT_WR
    with contextlib.suppress(OSError):
        sock.shutdown(how)
    sending.join()
    conn.close()
    sock.close()


def wait(child: "subprocess.Popen[bytes]") -> int:
    """The child's exit code, as a shell gives it; Ctrl-C is the child's."""
    while True:
        try:
            code = child.wait()
            break
        except KeyboardInterrupt:
            continue  # the terminal sent it Ctrl-C too: let it clean up
    if code > 0x7FFFFFFF:  # a Windows crash code, more than sys.exit() takes
        return code - (1 << 32)
    return code if code >= 0 else 128 - code  # ended by a signal


def _processes() -> list[tuple[int, int, str]]:
    """(pid, parent, name) of each process that the container shows."""
    found: list[tuple[int, int, str]] = []
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes as w

        class Entry(ctypes.Structure):  # PROCESSENTRY32W
            _fields_ = [
                ("size", w.DWORD), ("usage", w.DWORD), ("pid", w.DWORD),
                ("heap", ctypes.c_size_t), ("module", w.DWORD), ("threads", w.DWORD),
                ("parent", w.DWORD), ("priority", w.LONG), ("flags", w.DWORD),
                ("name", w.WCHAR * 260),
            ]  # fmt: skip

        k32 = ctypes.WinDLL("kernel32")
        k32.CreateToolhelp32Snapshot.restype = w.HANDLE
        snapshot = w.HANDLE(k32.CreateToolhelp32Snapshot(2, 0))
        entry = Entry(size=ctypes.sizeof(Entry))
        more = k32.Process32FirstW(snapshot, ctypes.byref(entry))
        while more:
            found.append((entry.pid, entry.parent, entry.name))
            more = k32.Process32NextW(snapshot, ctypes.byref(entry))
        k32.CloseHandle(snapshot)
    return found


def taskkill(args: list[str]) -> int:
    """`taskkill` with /PID, /IM, /T and /F, always by force."""
    pids: list[int] = []
    running = _processes()
    words = iter(args)
    tree = False
    for word in words:
        option = "/" + word.lstrip("/-").lower()
        value = next(words, "") if option in ("/pid", "/im") else ""
        if option == "/pid" and value.isdigit():
            pids.append(int(value))
        elif option == "/im" and value:
            pids += [p for p, _, name in running if name.lower() == value.lower()]
        elif option == "/t":
            tree = True
        elif option != "/f":
            print(
                f"ERROR: the sandbox's taskkill does not know {word} {value}. It has "
                "/PID, /IM, /T and /F; PowerShell's Stop-Process works too.",
                file=sys.stderr,
            )
            return 1
    if tree:
        for pid in pids:  # grows while it runs
            pids += [p for p, parent, _ in running if parent == pid and p not in pids]
    ended = 0
    for pid in pids:
        try:
            os.kill(pid, signal.SIGTERM)  # TerminateProcess on Windows
        except OSError:
            print(f'ERROR: The process "{pid}" was not ended.', file=sys.stderr)
        else:
            ended += 1
            print(f"SUCCESS: The process with PID {pid} has been terminated.")
    return 0 if ended else 128


def _own_taskkill() -> None:
    """Put `taskkill` above first in the program's PATH."""
    folder = os.path.join(os.environ["USERPROFILE"], "relaylm-bin")
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, "taskkill.cmd"), "w", encoding="oem") as file:
        file.write(f'@"{sys.executable}" -I -S "{__file__}" taskkill %*\n')
    os.environ["PATH"] = folder + os.pathsep + os.environ.get("PATH", "")


def _set_up_claude() -> None:
    """Answer Claude Code's first-run questions in the sandbox's own home, which
    is new for each project. One is about the router's placeholder key."""
    made = {
        "hasCompletedOnboarding": True,
        "customApiKeyResponses": {
            "approved": [os.environ["ANTHROPIC_API_KEY"][-20:]],
            "rejected": [],
        },
    }
    path = os.path.join(os.environ["USERPROFILE"], ".claude.json")
    with (
        contextlib.suppress(FileExistsError),
        open(path, "x", encoding="utf-8") as file,
    ):
        json.dump(made, file)


def main() -> int:
    if sys.argv[1] == "taskkill":  # a program to run is a full path
        return taskkill(sys.argv[2:])
    from multiprocessing.connection import Client

    _own_taskkill()
    name = os.path.splitext(os.path.basename(sys.argv[1]))[0].lower()
    if name == "claude" and "ANTHROPIC_API_KEY" in os.environ:
        _set_up_claude()
    pipe, token, port = json.loads(os.environ.pop(SETTINGS))

    def connect(sock: socket.socket) -> None:
        try:
            conn = Client(pipe, "AF_PIPE", authkey=token.encode())
        except Exception:  # the gate has gone, or is full
            sock.close()
            return
        pump(conn, sock)

    server = socket.create_server(("127.0.0.1", port))

    def listen() -> None:
        while True:
            sock, _ = server.accept()
            threading.Thread(target=connect, args=(sock,), daemon=True).start()

    threading.Thread(target=listen, daemon=True).start()
    try:
        child = subprocess.Popen(sys.argv[1:])
    except OSError as exc:
        print(f"Error: cannot run {sys.argv[1]}: {exc}", file=sys.stderr)
        return 126
    return wait(child)


if __name__ == "__main__":
    sys.exit(main())

"""The part of the sandbox that runs inside it, started by `sandbox.py`.

The container has no network, only its own loopback. This listens there, hands
every connection to RelayLM's gate through a named pipe, and runs the command.
Standard library only: nothing else of RelayLM is readable inside.
"""

import contextlib
import json
import os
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


def main() -> int:
    from multiprocessing.connection import Client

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

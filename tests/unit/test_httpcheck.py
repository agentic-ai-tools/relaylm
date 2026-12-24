"""Another program on the port (here: SSH) means "not ready", never a crash."""

import socket
import threading
from unittest.mock import patch

import pytest

from relaylm import native
from relaylm.ami.backends import base
from relaylm.ami.endpoints import served_id
from relaylm.cloud import run
from relaylm.container.vllm import VLLMManager
from relaylm.router.litellm import LiteLLMManager


@pytest.fixture
def ssh_port():
    with socket.create_server(("127.0.0.1", 0)) as server:

        def serve() -> None:
            while True:
                try:
                    conn, _ = server.accept()
                except OSError:  # closed: the test is over
                    return
                with conn:
                    conn.recv(4096)
                    conn.sendall(b"SSH-2.0-OpenSSH_9.6\r\n")

        threading.Thread(target=serve, daemon=True).start()
        yield server.getsockname()[1]


@pytest.mark.parametrize(
    "probe",
    [
        base.answers,
        run.router_ready,
        lambda url: run.server_accepts(url, "key"),
        served_id,
    ],
    ids=["answers", "router_ready", "server_accepts", "served_id"],
)
def test_probe_of_a_non_http_port_is_false(ssh_port, probe):
    assert not probe(f"http://127.0.0.1:{ssh_port}")


def test_waits_on_a_non_http_port_end_not_ready(ssh_port):
    vllm = VLLMManager(runtime="docker", port=ssh_port)
    assert not vllm.wait_until_ready(timeout=0.2, poll_interval=0.05)
    with patch("relaylm.router.litellm.container_status", return_value="exited"):
        assert not LiteLLMManager("docker", port=ssh_port).wait_until_ready("cid")
    with (
        patch.object(native, "_restarts", side_effect=[0, 1]),
        patch.object(native.subprocess, "run") as systemctl,
    ):
        systemctl.return_value.returncode = 1  # not failed; a restart ends the wait
        assert not native._wait(f"http://127.0.0.1:{ssh_port}", "unit", 5)

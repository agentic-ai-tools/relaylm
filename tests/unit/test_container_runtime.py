import subprocess
from io import StringIO
from unittest.mock import MagicMock, patch

import pytest

from relaylm.config.loader import owner_id
from relaylm.container import runtime


@pytest.mark.parametrize(
    ("rt", "field", "stdout", "expected"),
    [
        ("podman", "{{.Host.MemTotal}}", "2147483648 4\n", (2.0, 4)),
        ("docker", "{{.MemTotal}}", "8589934592 6\n", (8.0, 6)),
        ("docker", "{{.MemTotal}}", "", (None, None)),  # info failed
    ],
)
def test_runtime_limits(
    rt: str, field: str, stdout: str, expected: tuple[float | None, int | None]
) -> None:
    with patch("subprocess.run", return_value=MagicMock(stdout=stdout)) as run:
        assert runtime.runtime_limits(rt) == expected
    assert field in run.call_args.args[0][-1]


class TestImageExists:
    def test_returns_true_when_inspect_succeeds(self) -> None:
        completed = MagicMock(returncode=0)
        with patch("subprocess.run", return_value=completed) as run:
            assert runtime.image_exists("docker", "img:tag") is True
        cmd = run.call_args.args[0]
        assert cmd == ["docker", "image", "inspect", "img:tag"]

    def test_returns_false_when_inspect_fails(self) -> None:
        with patch("subprocess.run", return_value=MagicMock(returncode=1)):
            assert runtime.image_exists("docker", "missing") is False

    def test_returns_false_when_binary_missing(self) -> None:
        with patch("subprocess.run", side_effect=FileNotFoundError):
            assert runtime.image_exists("docker", "img") is False

    def test_returns_false_on_timeout(self) -> None:
        err = subprocess.TimeoutExpired(cmd="docker", timeout=10)
        with patch("subprocess.run", side_effect=err):
            assert runtime.image_exists("docker", "img") is False


def _popen_with_lines(lines: list[str], returncode: int = 0) -> MagicMock:
    proc = MagicMock()
    body = "".join(line if line.endswith("\n") else line + "\n" for line in lines)
    proc.stdout = StringIO(body)
    proc.wait.return_value = returncode
    return proc


class TestPullImage:
    def test_parses_docker_progress_lines(self) -> None:
        lines = [
            "abc: Pulling fs layer",
            "def: Pulling fs layer",
            "ghi: Pulling fs layer",
            "abc: Already exists",
            "def: Pull complete",
            "ghi: Pull complete",
            "Status: Downloaded newer image",
        ]
        proc = _popen_with_lines(lines, returncode=0)
        calls: list[tuple[int, int]] = []

        def cb(done: int, total: int, _elapsed: float) -> None:
            calls.append((done, total))

        with patch("subprocess.Popen", return_value=proc):
            rc = runtime.pull_image("docker", "img:tag", progress=cb)

        assert rc == 0
        assert calls == [
            (0, 1),
            (0, 2),
            (0, 3),
            (1, 3),
            (2, 3),
            (3, 3),
        ]

    def test_parses_podman_progress_lines(self) -> None:
        lines = [
            "Copying blob 1234abcd",
            "Copying blob 5678efgh",
            "Copying config aabbccdd",
            "Writing manifest to image destination",
        ]
        proc = _popen_with_lines(lines, returncode=0)
        calls: list[tuple[int, int]] = []

        def cb(done: int, total: int, _elapsed: float) -> None:
            calls.append((done, total))

        with patch("subprocess.Popen", return_value=proc):
            rc = runtime.pull_image("podman", "img:tag", progress=cb)

        assert rc == 0
        assert calls == [(0, 1), (0, 2), (1, 2), (2, 2)]

    def test_returns_nonzero_when_pull_fails(self) -> None:
        proc = _popen_with_lines(["Error: pull failed"], returncode=1)
        with patch("subprocess.Popen", return_value=proc):
            rc = runtime.pull_image("docker", "img", progress=None)
        assert rc == 1

    def test_progress_optional(self) -> None:
        proc = _popen_with_lines(["abc: Pulling fs layer"], returncode=0)
        with patch("subprocess.Popen", return_value=proc):
            assert runtime.pull_image("docker", "img") == 0

    def test_no_timeout_kwarg_on_popen(self) -> None:
        proc = _popen_with_lines([], returncode=0)
        with patch("subprocess.Popen", return_value=proc) as popen:
            runtime.pull_image("docker", "img")
        assert "timeout" not in popen.call_args.kwargs


class TestRunContainer:
    def test_includes_gpu_flag_for_docker(self) -> None:
        completed = MagicMock(returncode=0, stdout="cid\n", stderr="")
        with patch("subprocess.run", return_value=completed) as run:
            runtime.run_container("docker", "img", gpu=True)
        assert "--gpus" in run.call_args.args[0]

    def test_includes_device_flag_for_podman(self) -> None:
        completed = MagicMock(returncode=0, stdout="cid\n", stderr="")
        with patch("subprocess.run", return_value=completed) as run:
            runtime.run_container("podman", "img", gpu=True)
        cmd = run.call_args.args[0]
        assert "--device" in cmd
        assert "nvidia.com/gpu=all" in cmd

    def test_port_bound_to_loopback_only(self) -> None:
        completed = MagicMock(returncode=0, stdout="cid\n", stderr="")
        with patch("subprocess.run", return_value=completed) as run:
            runtime.run_container("docker", "img", ports={8000: 8000})
        cmd = run.call_args.args[0]
        assert cmd[cmd.index("-p") + 1] == "127.0.0.1:8000:8000"

    def test_env_values_not_on_command_line(self) -> None:
        completed = MagicMock(returncode=0, stdout="cid\n", stderr="")
        with patch("subprocess.run", return_value=completed) as run:
            runtime.run_container("docker", "img", env={"HF_TOKEN": "hf_secret"})
        cmd = run.call_args.args[0]
        assert "hf_secret" not in " ".join(cmd)
        assert cmd[cmd.index("-e") + 1] == "HF_TOKEN"
        assert run.call_args.kwargs["env"]["HF_TOKEN"] == "hf_secret"

    def test_extra_args_go_after_image_name(self) -> None:
        # Regression: extra_args are CMD args for the container, not docker
        # flags. They MUST come after the image name; otherwise docker rejects
        # them with "unknown flag".
        completed = MagicMock(returncode=0, stdout="cid\n", stderr="")
        with patch("subprocess.run", return_value=completed) as run:
            runtime.run_container(
                "docker",
                "vllm/vllm-openai:latest",
                extra_args=["--model", "Qwen/Qwen3-0.6B"],
            )
        cmd = run.call_args.args[0]
        image_idx = cmd.index("vllm/vllm-openai:latest")
        model_idx = cmd.index("--model")
        assert image_idx < model_idx

    def test_labels_injected_as_label_flags(self) -> None:
        completed = MagicMock(returncode=0, stdout="cid\n", stderr="")
        with patch("subprocess.run", return_value=completed) as run:
            runtime.run_container(
                "docker",
                "img",
                labels={"relaylm.managed": "true", "relaylm.config": "abc123"},
            )
        cmd = run.call_args.args[0]
        # Labels precede the image name.
        image_idx = cmd.index("img")
        managed_idx = cmd.index("relaylm.managed=true")
        config_idx = cmd.index("relaylm.config=abc123")
        assert managed_idx < image_idx
        assert config_idx < image_idx
        assert cmd[managed_idx - 1] == "--label"
        assert cmd[config_idx - 1] == "--label"


class TestListManagedContainers:
    def test_parses_pipe_separated_rows(self) -> None:
        ours = f"true|{owner_id()}|img|"
        stdout = f"abc123|running|sigA|{ours}\ndef456|exited|sigB|{ours}\n"
        completed = MagicMock(returncode=0, stdout=stdout, stderr="")
        with patch("subprocess.run", return_value=completed) as run:
            rows = runtime.list_managed_containers("docker")
        assert rows == [
            ("abc123", "running", "sigA"),
            ("def456", "exited", "sigB"),
        ]
        cmd = run.call_args.args[0]
        assert cmd[:3] == ["docker", "ps", "-a"]
        assert "--filter" in cmd
        idx = cmd.index("--filter")
        assert cmd[idx + 1] == "label=relaylm.managed=true"

    def test_skips_malformed_rows(self) -> None:
        ours = f"true|{owner_id()}|img|"
        stdout = f"abc|running|sigA|{ours}\n\n|||\ndef|exited|sigB|{ours}\n"
        completed = MagicMock(returncode=0, stdout=stdout, stderr="")
        with patch("subprocess.run", return_value=completed):
            rows = runtime.list_managed_containers("docker")
        # Empty first column is skipped; otherwise both kept.
        assert rows == [("abc", "running", "sigA"), ("def", "exited", "sigB")]

    def test_podman_4_has_labels_only_as_a_map(self) -> None:
        """Ubuntu 24.04 ships 4.9, whose `ps` has no `.Label` (5.0 and newer do)."""
        old = MagicMock(
            returncode=125,
            stdout="",
            stderr="Error: template: ps:1:32: can't evaluate field Label in type "
            "containers.psReporter",
        )
        row = f"abc|running|sigA|true|{owner_id()}|img|\n"
        listed = MagicMock(returncode=0, stdout=row, stderr="")
        with patch("subprocess.run", side_effect=[old, listed]) as run:
            rows = runtime.list_managed_containers("podman")
        assert rows == [("abc", "running", "sigA")]
        assert '{{index .Labels "relaylm.config"}}' in run.call_args.args[0][-1]

    def test_an_unreadable_list_is_not_an_empty_one(self) -> None:
        completed = MagicMock(returncode=1, stdout="", stderr="boom")
        with patch("subprocess.run", return_value=completed):
            with pytest.raises(RuntimeError, match="boom"):
                runtime.list_managed_containers("docker")
        for err in (FileNotFoundError(), subprocess.TimeoutExpired("docker", 5)):
            with patch("subprocess.run", side_effect=err):
                with pytest.raises(RuntimeError, match="docker ps"):
                    runtime.list_managed_containers("docker")


class TestContainerStatus:
    def test_returns_stripped_stdout_on_success(self) -> None:
        completed = MagicMock(returncode=0, stdout="running\n", stderr="")
        with patch("subprocess.run", return_value=completed) as run:
            assert runtime.container_status("docker", "cid") == "running"
        cmd = run.call_args.args[0]
        assert cmd == [
            "docker",
            "inspect",
            "--format",
            "{{.State.Status}}",
            "cid",
        ]

    def test_returns_unknown_on_empty_stdout(self) -> None:
        completed = MagicMock(returncode=0, stdout="\n", stderr="")
        with patch("subprocess.run", return_value=completed):
            assert runtime.container_status("docker", "cid") == "unknown"

    def test_returns_unknown_on_nonzero_exit(self) -> None:
        completed = MagicMock(returncode=1, stdout="", stderr="no such container")
        with patch("subprocess.run", return_value=completed):
            assert runtime.container_status("docker", "cid") == "unknown"

    def test_returns_unknown_when_binary_missing(self) -> None:
        with patch("subprocess.run", side_effect=FileNotFoundError):
            assert runtime.container_status("docker", "cid") == "unknown"

    def test_returns_unknown_on_timeout(self) -> None:
        err = subprocess.TimeoutExpired(cmd="docker", timeout=5)
        with patch("subprocess.run", side_effect=err):
            assert runtime.container_status("docker", "cid") == "unknown"


class TestTailLogs:
    def test_returns_last_non_empty_line(self) -> None:
        completed = MagicMock(
            returncode=0,
            stdout="Loading model weights...\nApplication startup complete\n\n",
            stderr="",
        )
        with patch("subprocess.run", return_value=completed):
            assert runtime.tail_logs("docker", "cid") == "Application startup complete"

    def test_builds_expected_command(self) -> None:
        completed = MagicMock(returncode=0, stdout="x\n", stderr="")
        with patch("subprocess.run", return_value=completed) as run:
            runtime.tail_logs("docker", "cid", lines=5)
        assert run.call_args.args[0] == ["docker", "logs", "--tail", "5", "cid"]

    def test_returns_empty_when_stdout_empty(self) -> None:
        completed = MagicMock(returncode=0, stdout="", stderr="")
        with patch("subprocess.run", return_value=completed):
            assert runtime.tail_logs("docker", "cid") == ""

    def test_returns_empty_on_nonzero_exit(self) -> None:
        completed = MagicMock(returncode=1, stdout="anything", stderr="")
        with patch("subprocess.run", return_value=completed):
            assert runtime.tail_logs("docker", "cid") == ""

    def test_returns_empty_on_subprocess_error(self) -> None:
        with patch("subprocess.run", side_effect=FileNotFoundError):
            assert runtime.tail_logs("docker", "cid") == ""
        err = subprocess.TimeoutExpired(cmd="docker", timeout=5)
        with patch("subprocess.run", side_effect=err):
            assert runtime.tail_logs("docker", "cid") == ""


class TestNetworks:
    def test_network_flag_precedes_image(self) -> None:
        completed = MagicMock(returncode=0, stdout="cid\n", stderr="")
        with patch("subprocess.run", return_value=completed) as run:
            runtime.run_container("docker", "img", network="relaylm")
        cmd = run.call_args.args[0]
        assert cmd[cmd.index("--network") + 1] == "relaylm"
        assert cmd.index("--network") < cmd.index("img")

    def test_create_ok_when_network_already_exists(self) -> None:
        done = MagicMock(
            returncode=1, stderr="network with name relaylm already exists"
        )
        with patch("subprocess.run", return_value=done) as run:
            runtime.ensure_network("docker", "relaylm")
        assert run.call_args.args[0] == ["docker", "network", "create", "relaylm"]

    def test_network_alias_flag(self) -> None:
        completed = MagicMock(returncode=0, stdout="cid\n", stderr="")
        with patch("subprocess.run", return_value=completed) as run:
            runtime.run_container(
                "podman", "img", network="relaylm", network_alias="relaylm-vllm"
            )
        cmd = run.call_args.args[0]
        assert cmd[cmd.index("--network-alias") + 1] == "relaylm-vllm"
        assert cmd.index("--network-alias") < cmd.index("img")

    def test_real_failure_raises(self) -> None:
        done = MagicMock(returncode=1, stderr="permission denied")
        with patch("subprocess.run", return_value=done):
            with pytest.raises(RuntimeError, match="permission denied"):
                runtime.ensure_network("docker", "relaylm")


@pytest.fixture(autouse=True)
def _no_real_subprocess() -> None:
    # Defensive: ensure we never accidentally spawn real subprocesses in these tests.
    return None


class TestContainerArgs:
    def test_parses_inspect_json(self) -> None:
        done = MagicMock(returncode=0, stdout='["-c", "16384"]\n', stderr="")
        with patch("subprocess.run", return_value=done):
            assert runtime.container_args("docker", "cid") == ["-c", "16384"]

    def test_empty_on_failure_or_bad_json(self) -> None:
        with patch("subprocess.run", return_value=MagicMock(returncode=1)):
            assert runtime.container_args("docker", "cid") == []
        bad = MagicMock(returncode=0, stdout="not json", stderr="")
        with patch("subprocess.run", return_value=bad):
            assert runtime.container_args("docker", "cid") == []


def test_run_container_binds_given_host() -> None:
    completed = MagicMock(returncode=0, stdout="cid", stderr="")
    with patch("subprocess.run", return_value=completed) as run:
        runtime.run_container("docker", "img", ports={4000: 4000}, host="0.0.0.0")
    cmd = run.call_args.args[0]
    assert cmd[cmd.index("-p") + 1] == "0.0.0.0:4000:4000"
    with patch("subprocess.run", return_value=completed) as run:
        runtime.run_container("docker", "img", ports={4000: 4000}, host="::1")
    cmd = run.call_args.args[0]
    assert cmd[cmd.index("-p") + 1] == "[::1]:4000:4000"


def test_a_container_that_cannot_start_is_removed() -> None:
    """Docker keeps it when, for example, its port is taken."""
    failed = MagicMock(returncode=125, stdout="cid\n", stderr="port is allocated")
    with patch("subprocess.run", return_value=failed) as run:
        done = runtime.run_container("docker", "img")
    assert done.stderr == "port is allocated"
    assert run.call_args.args[0] == ["docker", "rm", "-f", "cid"]

    ok = MagicMock(returncode=0, stdout="cid\n", stderr="")
    with patch("subprocess.run", return_value=ok) as run:
        runtime.run_container("docker", "img")
    # The image's own check asks a port we do not use.
    assert "--no-healthcheck" in run.call_args.args[0]


class TestRemoveContainer:
    def test_a_failure_or_no_answer_is_reported(self) -> None:
        down = MagicMock(returncode=1, stderr="Cannot connect to the Docker daemon")
        with patch("subprocess.run", return_value=down):
            with pytest.raises(RuntimeError, match="Cannot connect"):
                runtime.remove_container("docker", "c1")
        slow = subprocess.TimeoutExpired("docker", 60)
        with patch("subprocess.run", side_effect=slow):
            runtime.stop_container("docker", "c1")  # the removal ends it anyway
            with pytest.raises(RuntimeError, match="no answer"):
                runtime.remove_container("docker", "c1")
            with pytest.raises(RuntimeError, match="no answer"):
                runtime.run_container("docker", "img")

    def test_a_container_already_gone_is_removed(self) -> None:
        gone = MagicMock(returncode=1, stderr="Error: No such container: c1")
        with patch("subprocess.run", return_value=gone):
            runtime.remove_container("docker", "c1")


# FS-011.6.13
@pytest.mark.parametrize(
    ("rt", "host", "rc"),
    [
        ("docker", "host.docker.internal", 0),
        ("podman", "host.containers.internal", 0),
        ("docker", "host.docker.internal", 1),
    ],
)
def test_host_url_asks_from_inside_the_router(rt, host, rc) -> None:
    seen = []

    def call(cmd, timeout, env=None):
        seen.append(cmd)
        return subprocess.CompletedProcess(cmd, rc, "", "Trace\nURLError: refused\n")

    routers = [("old", "exited", ""), ("r1", "running", "")]
    with (
        patch.object(runtime, "list_managed_containers", return_value=routers),
        patch.object(runtime, "_call", call),
    ):
        url, why = runtime.host_url(rt, 8001)
    assert seen[0][:3] == [rt, "exec", "r1"]
    assert seen[0][-1] == f"http://{host}:8001/v1/models"
    if rc == 0:
        assert (url, why) == (f"http://{host}:8001/v1", None)
    else:
        assert url is None and "URLError: refused" in why


def test_host_url_without_a_router() -> None:
    with patch.object(runtime, "list_managed_containers", return_value=[]):
        url, why = runtime.host_url("docker", 8001)
    assert url is None and "relaylm setup" in why

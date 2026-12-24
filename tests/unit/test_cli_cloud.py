import json
import os
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from typer.testing import CliRunner, Result

from relaylm.cli.app import app
from relaylm.config.loader import CONFIG_DIR, save_config
from relaylm.router.litellm import master_key

runner = CliRunner()

# Exits 3 only when routed to a loopback proxy, so the test sees the env.
CHILD = [
    sys.executable,
    "-c",
    "import os, sys; "
    "url = os.environ.get('AWS_ENDPOINT_URL_BEDROCK_RUNTIME', ''); "
    "sys.exit(3 if url.startswith('http://127.0.0.1:') else 9)",
]


def _litellm_config() -> None:
    save_config({"router": {"type": "litellm", "host": "127.0.0.1", "port": 4000}})
    master_key()  # setup creates it before the router runs


def test_run_passes_the_childs_exit_code_and_leaves_nothing_behind() -> None:
    _litellm_config()
    before = set(CONFIG_DIR.rglob("*"))
    with patch("relaylm.cloud.run.router_ready", return_value=True):
        result = runner.invoke(app, ["cloud", "run", "--target", "local", "--", *CHILD])
    assert result.exit_code == 3, result.output
    assert "AWS_ENDPOINT_URL_BEDROCK_RUNTIME" not in os.environ
    assert set(CONFIG_DIR.rglob("*")) == before  # no file written


def test_run_without_a_router_says_what_to_do() -> None:
    _litellm_config()
    with patch("relaylm.cloud.run.router_ready", return_value=False):
        result = runner.invoke(app, ["cloud", "run", "--", *CHILD])
    assert result.exit_code == 1
    assert "relaylm cloud setup" in result.output


def test_run_needs_the_litellm_router() -> None:
    save_config({"router": {"type": "none", "port": 8000}})
    result = runner.invoke(app, ["cloud", "run", "--", *CHILD])
    assert result.exit_code == 1
    assert "router" in result.output


def test_unknown_command_exits_127() -> None:
    _litellm_config()
    with patch("relaylm.cloud.run.router_ready", return_value=True):
        result = runner.invoke(app, ["cloud", "run", "--", "no-such-command-xyz"])
    assert result.exit_code == 127
    assert "no-such-command-xyz" in result.output


def test_unsupported_target_is_rejected() -> None:
    result = runner.invoke(app, ["cloud", "run", "--target", "moon", "--", *CHILD])
    assert result.exit_code == 2


def test_openai_flag_routes_the_openai_sdk_too() -> None:
    _litellm_config()
    child = [
        sys.executable,
        "-c",
        "import os, sys; "
        "url = os.environ.get('OPENAI_BASE_URL', ''); "
        "sys.exit(4 if url.endswith('/openai/v1') else 9)",
    ]
    with patch("relaylm.cloud.run.router_ready", return_value=True):
        plain = runner.invoke(app, ["cloud", "run", "--", *child])
        routed = runner.invoke(app, ["cloud", "run", "--openai", "--", *child])
    assert (plain.exit_code, routed.exit_code) == (9, 4)


def test_direct_removes_relaylm_settings_and_needs_no_router(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Left over from `eval "$(relaylm cloud env)"` in this shell.
    monkeypatch.setenv("AWS_ENDPOINT_URL_BEDROCK_RUNTIME", "http://127.0.0.1:4100")
    save_config({"router": {"type": "none"}})
    child = [
        sys.executable,
        "-c",
        "import os, sys; "
        "sys.exit(5 if 'AWS_ENDPOINT_URL_BEDROCK_RUNTIME' not in os.environ else 9)",
    ]
    result = runner.invoke(app, ["cloud", "run", "--target", "direct", "--", *child])
    assert result.exit_code == 5, result.output


def test_bedrock_without_credentials_fails_before_the_command(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def refuse(env: object) -> None:
        raise RuntimeError("No AWS credentials found. Run `aws sso login`.")

    monkeypatch.setattr("relaylm.cloud.forward.Forwarder.from_env", refuse)
    result = runner.invoke(app, ["cloud", "run", "--target", "bedrock", "--", *CHILD])
    assert result.exit_code == 1
    assert "aws sso login" in result.output


def test_env_prints_lines_for_the_shell_and_unset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("AWS_PROFILE", "dev")  # real setup: no placeholder creds
    result = runner.invoke(app, ["cloud", "env", "--shell", "bash", "--port", "4100"])
    assert result.exit_code == 0
    assert "export AWS_ENDPOINT_URL_BEDROCK_RUNTIME='http://127.0.0.1:4100'" in (
        result.stdout
    )
    assert "AWS_ACCESS_KEY_ID" not in result.stdout
    assert "relaylm cloud check" in result.stderr  # the do-not-commit warning
    # Unset only what RelayLM set in this shell, never the developer's own.
    monkeypatch.setenv("AWS_ENDPOINT_URL_BEDROCK_RUNTIME", "http://127.0.0.1:4100")
    unset = runner.invoke(app, ["cloud", "env", "--shell", "powershell", "--unset"])
    assert unset.stdout == (
        "Remove-Item Env:AWS_ENDPOINT_URL_BEDROCK_RUNTIME "
        "-ErrorAction SilentlyContinue\n"
    )


def test_serve_reports_a_busy_port() -> None:
    import socket

    with socket.socket() as taken:
        taken.bind(("127.0.0.1", 0))
        taken.listen()
        port = taken.getsockname()[1]
        _litellm_config()
        with patch("relaylm.cloud.run.router_ready", return_value=True):
            result = runner.invoke(app, ["cloud", "serve", "--port", str(port)])
    assert result.exit_code == 1
    assert str(port) in result.output
    assert "--port" in result.output


def test_run_ends_with_a_summary_that_flags_zero_calls() -> None:
    _litellm_config()
    with patch("relaylm.cloud.run.router_ready", return_value=True):
        result = runner.invoke(app, ["cloud", "run", "--", *CHILD])
    # CHILD makes no model call and exits 3: the command, not the SDK, is blamed.
    assert "exited with code 3" in result.stderr


def _log_records() -> None:
    from relaylm.cloud.log import LOG_FILE

    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    rows = [
        {"run": "old", "target": "local", "model": "m0", "input_tokens": 1,
         "output_tokens": 1, "latency_ms": 1},
        {"run": "new", "target": "local", "model": "deepseek.v3.2",
         "input_tokens": 1000, "output_tokens": 1000, "latency_ms": 10,
         "bad_json": True},
    ]  # fmt: skip
    LOG_FILE.write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_log_shows_the_last_run_by_default(tmp_path: Path) -> None:
    _log_records()
    result = runner.invoke(app, ["cloud", "log"])
    assert result.exit_code == 0, result.output
    assert "deepseek.v3.2" in result.stdout
    assert "m0" not in result.stdout
    everything = runner.invoke(app, ["cloud", "log", "--run", "all"])
    assert "m0" in everything.stdout


def test_log_with_prices(tmp_path: Path) -> None:
    _log_records()
    prices = tmp_path / "prices.yml"
    prices.write_text("deepseek.v3.2: {input: 1.0, output: 2.0}\n")
    result = runner.invoke(app, ["cloud", "log", "--prices", str(prices)])
    assert "est. $3.00 avoided" in result.stdout


def test_log_when_empty() -> None:
    from relaylm.cloud.log import LOG_FILE

    LOG_FILE.unlink(missing_ok=True)
    result = runner.invoke(app, ["cloud", "log"])
    assert result.exit_code == 0
    assert "No calls logged" in result.output


def _cloud_setup(
    args: list[str], ready: bool, accepts: bool = True, key: str = "sk-team"
) -> tuple[Result, MagicMock]:
    setup = MagicMock()
    with (
        patch("relaylm.cloud.run.router_ready", return_value=ready),
        patch("relaylm.cloud.run.server_accepts", return_value=accepts),
        patch("relaylm.cli.app._run_setup", setup),
    ):
        result = runner.invoke(app, ["cloud", "setup", *args], input=f"{key}\n")
    return result, setup


def test_cloud_setup_reuses_a_running_router() -> None:
    save_config({"router": {"type": "litellm", "host": "127.0.0.1", "port": 4100}})
    result, setup = _cloud_setup([], ready=True)
    assert result.exit_code == 0, result.output
    setup.assert_not_called()
    assert "already running at http://127.0.0.1:4100" in result.output


def test_cloud_setup_never_reconfigures_a_stopped_team_server() -> None:
    save_config(
        {"mode": "team", "router": {"type": "litellm", "host": "0.0.0.0", "port": 4000}}
    )
    result, setup = _cloud_setup([], ready=False)
    assert result.exit_code == 1
    setup.assert_not_called()
    assert "relaylm setup --team" in result.output


def test_cloud_setup_leaves_agents_alone() -> None:
    save_config({"router": {"type": "litellm", "port": 4100, "vllm_port": 8100}})
    result, setup = _cloud_setup(["--yes"], ready=False)
    assert result.exit_code == 0, result.output
    # No ports: setup reuses the saved ones by itself.
    setup.assert_called_once_with(yes=True, agents=False)


def test_cloud_setup_server_uses_a_shared_team_server() -> None:
    from relaylm.cloud.run import router_target
    from relaylm.config.loader import load_config

    _litellm_config()
    result, setup = _cloud_setup(["--server", "http://gpu01:4000/v1/"], ready=True)
    assert result.exit_code == 0, result.output
    setup.assert_not_called()
    assert "sk-team" not in result.output
    assert router_target(load_config()) == ("http://gpu01:4000", "sk-team")


def test_cloud_setup_server_rejects_a_bad_key_and_saves_nothing() -> None:
    from relaylm.config.loader import load_config

    _litellm_config()
    result, _ = _cloud_setup(
        ["--server", "http://gpu01:4000"], ready=True, accepts=False
    )
    assert result.exit_code == 1
    assert "rejected" in result.output
    assert "cloud" not in load_config()


def test_cloud_setup_server_must_answer() -> None:
    result, _ = _cloud_setup(["--server", "http://gpu01:4000"], ready=False)
    assert result.exit_code == 1
    assert "http://gpu01:4000" in result.output


def test_plain_cloud_setup_switches_back_to_the_local_model() -> None:
    from relaylm.config.loader import load_config

    save_config(
        {
            "router": {"type": "litellm", "host": "127.0.0.1", "port": 4000},
            "cloud": {"server": "http://gpu01:4000"},
        }
    )
    result, setup = _cloud_setup([], ready=True)
    assert result.exit_code == 0, result.output
    assert "cloud" not in load_config()
    assert "already running at http://127.0.0.1:4000" in result.output


def test_child_runs_the_command_found_on_the_childs_path(tmp_path: Path) -> None:
    # Windows looks next to RelayLM's own python.exe before PATH: the venv's
    # python must win when the child's PATH puts it first.
    from relaylm.cloud.run import _child

    name = "relaylm-probe"
    exe = tmp_path / (name + (".bat" if os.name == "nt" else ""))
    exe.write_text("exit 0\n")
    exe.chmod(0o755)
    popen = MagicMock()
    popen.return_value.__enter__.return_value.wait.return_value = 0
    with patch("relaylm.cloud.run.subprocess.Popen", popen):
        _child([name, "-x"], {"PATH": str(tmp_path)})
    argv = popen.call_args.args[0]
    assert Path(argv[0]).resolve() == exe.resolve()
    assert argv[1:] == ["-x"]


@pytest.mark.skipif(os.name == "nt", reason="sends a POSIX signal")
def test_ctrl_c_lets_the_command_clean_up(tmp_path: Path) -> None:
    """The terminal sends Ctrl-C to the command too: `cloud run` waits for it."""
    import signal
    import subprocess
    import time

    child = (
        "import pathlib, sys, time\n"
        "try:\n"
        "    pathlib.Path('started').touch(); time.sleep(30)\n"
        "except KeyboardInterrupt:\n"
        "    time.sleep(1); pathlib.Path('cleaned').touch(); sys.exit(7)\n"
    )
    parent = (
        "import os, signal, sys\n"
        "signal.signal(signal.SIGINT, signal.default_int_handler)\n"
        "from relaylm.cloud.run import _child\n"
        "sys.exit(_child([sys.executable, '-c', sys.argv[1]], dict(os.environ)))\n"
    )
    proc = subprocess.Popen(
        [sys.executable, "-c", parent, child], cwd=tmp_path, start_new_session=True
    )
    deadline = time.monotonic() + 15
    while not (tmp_path / "started").exists() and time.monotonic() < deadline:
        time.sleep(0.05)
    os.killpg(proc.pid, signal.SIGINT)
    assert proc.wait(timeout=15) == 7
    assert (tmp_path / "cleaned").exists()


@pytest.mark.skipif(os.name == "nt", reason="POSIX exit codes")
def test_a_command_ended_by_a_signal_exits_as_in_a_shell() -> None:
    from relaylm.cloud.run import _child

    kill = "import os; os.kill(os.getpid(), 15)"
    assert _child([sys.executable, "-c", kill], dict(os.environ)) == 128 + 15


def test_a_command_that_cannot_run_is_a_clear_error() -> None:
    with patch(
        "relaylm.cloud.run.subprocess.Popen",
        side_effect=PermissionError(13, "Permission denied"),
    ):
        result = runner.invoke(
            app, ["cloud", "run", "--target", "direct", "--", "./script"]
        )
    assert result.exit_code == 126  # as a shell says
    assert "cannot run ./script" in result.output

from pathlib import Path

from relaylm.schemas.autoconfig import (
    AgentConfigResult,
    AutoconfigResult,
    CodingAgent,
    ConfigBackup,
    ConfigChange,
    RevertResult,
)


class TestAutoconfigResult:
    def test_default_summary_is_empty_string(self):
        result = AutoconfigResult(agents=[])
        assert result.summary == ""

    def test_with_detected_agents(self):
        agents = [
            CodingAgent(name="opencode", display_name="OpenCode", detected=True),
        ]
        result = AutoconfigResult(agents=agents)
        assert len(result.agents) == 1

    def test_with_backup(self):
        result = AutoconfigResult(
            agents=[],
            backup=ConfigBackup(
                file_path="/tmp/backup.yml",
                timestamp="20260515T120000",
                reason="autoconfig-pre-write",
            ),
        )
        assert result.backup is not None
        assert result.backup.reason == "autoconfig-pre-write"


class TestConfigChange:
    def test_fields(self):
        change = ConfigChange(
            path="agents.opencode", operation="added", value={"key": "val"}
        )
        assert change.path == "agents.opencode"
        assert change.operation == "added"


class TestCodingAgent:
    def test_detected_defaults(self):
        agent = CodingAgent(name="test", display_name="Test", detected=True)
        assert agent.version is None
        assert agent.install_path is None
        assert agent.detected_via is None

    def test_not_detected(self):
        agent = CodingAgent(name="test", display_name="Test", detected=False)
        assert not agent.detected


class TestRevertResult:
    def test_success(self):
        result = RevertResult(success=True, message="Restored")
        assert result.success
        assert result.message == "Restored"

    def test_failure(self):
        result = RevertResult(success=False, message="No backup found")
        assert not result.success


import json  # noqa: E402

import pytest  # noqa: E402

from relaylm.agents import detector  # noqa: E402
from relaylm.config.backup import create_backup  # noqa: E402
from relaylm.config.loader import load_config, save_config  # noqa: E402


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
    cfg_dir = tmp_path / ".config" / "relaylm"
    for mod in ("loader", "backup"):
        monkeypatch.setattr(f"relaylm.config.{mod}.CONFIG_DIR", cfg_dir)
        monkeypatch.setattr(f"relaylm.config.{mod}.CONFIG_PATH", cfg_dir / "config.yml")
    monkeypatch.setattr("relaylm.config.backup.BACKUP_DIR", cfg_dir / "backups")
    monkeypatch.setattr(
        detector,
        "detect_agents",
        lambda: [CodingAgent(name="opencode", display_name="OpenCode", detected=True)],
    )
    monkeypatch.setattr("relaylm.agents.detector._wsl2_windows_home", lambda: None)
    monkeypatch.setattr("relaylm.router.litellm.master_key", lambda: "sk-k")
    return tmp_path


def _router(port: int = 4001) -> None:
    save_config({"router": {"type": "litellm", "host": "127.0.0.1", "port": port}})


def _oc(home):
    return home / ".config" / "opencode" / "opencode.json"


class TestAgentFiles:
    def test_no_router_writes_no_agent_files(self, env):
        detector.run_autoconfig()
        assert not _oc(env).exists()

    def test_router_none_writes_no_agent_files(self, env):
        save_config({"router": {"type": "none", "port": 8000}})
        detector.run_autoconfig()
        assert not _oc(env).exists()

    def test_litellm_router_configures_opencode_with_its_port(self, env):
        _router(4001)
        result = detector.run_autoconfig()
        opts = json.loads(_oc(env).read_text())["provider"]["relaylm"]["options"]
        assert opts == {"baseURL": "http://127.0.0.1:4001/v1", "apiKey": "sk-k"}
        assert load_config()["agents"]["opencode"]["config_file"] == str(_oc(env))
        assert "added provider relaylm" in result.summary
        assert not (env / ".claude" / "settings.json").exists()

    def test_dry_run_writes_nothing(self, env):
        _router()
        result = detector.run_autoconfig(dry_run=True, claude_code=True)
        assert not _oc(env).exists()
        assert str(_oc(env)) in result.summary
        assert "settings.json" in result.summary

    def test_claude_code_only_with_flag(self, env):
        _router()
        detector.run_autoconfig(claude_code=True)
        settings = json.loads((env / ".claude" / "settings.json").read_text())
        assert settings["env"]["ANTHROPIC_BASE_URL"] == "http://127.0.0.1:4001"

    def test_revert_restores_agent_files(self, env):
        _router()
        oc = _oc(env)
        oc.parent.mkdir(parents=True)
        oc.write_bytes(b'{"model": "a/b"}')
        cc = env / ".claude" / "settings.json"
        cc.parent.mkdir()
        cc.write_bytes(b'{"theme": "dark"}')
        detector.run_autoconfig(claude_code=True)
        detector.run_autoconfig(claude_code=True)  # rerun must keep first backup
        assert oc.read_bytes() != b'{"model": "a/b"}'
        assert detector.revert_autoconfig().success
        reverted = json.loads(oc.read_text())
        assert reverted["model"] == "a/b"
        assert "relaylm" not in reverted["provider"]
        assert json.loads(cc.read_text()) == {"theme": "dark", "env": {}}

    def test_revert_keeps_later_edits_and_restores_overwritten_values(self, env):
        _router()
        cc = env / ".claude" / "settings.json"
        cc.parent.mkdir()
        cc.write_text('{"env": {"ANTHROPIC_MODEL": "mine"}}')
        detector.run_autoconfig(claude_code=True)
        settings = json.loads(cc.read_text())
        settings["permissions"] = {"allow": ["Bash(ls)"]}  # edited after autoconfig
        cc.write_text(json.dumps(settings))
        detector.revert_autoconfig()
        assert json.loads(cc.read_text()) == {
            "env": {"ANTHROPIC_MODEL": "mine"},
            "permissions": {"allow": ["Bash(ls)"]},
        }

    def test_revert_says_when_a_file_cannot_be_edited(self, env):
        _router()
        detector.run_autoconfig(claude_code=True)
        oc, cc = _oc(env), env / ".claude" / "settings.json"
        plain = oc.read_text()
        oc.write_text("// mine\n" + plain)
        result = detector.revert_autoconfig()
        assert not result.success and str(oc) in result.message
        assert "ANTHROPIC_BASE_URL" not in cc.read_text()  # the other one is done
        assert list(load_config()["agents"]) == ["opencode"]
        oc.write_text('// mine\n{"theme": "dark"}')  # cleaned up by hand
        assert detector.revert_autoconfig().success
        assert "agents" not in load_config()

    def test_revert_undoes_only_autoconfig_in_relaylm_config(self, env):
        _router()
        detector.run_autoconfig()
        config = load_config()
        config["providers"] = {"anthropic": {"enabled": True}}  # added later
        save_config(config)
        create_backup()  # as `providers add` and `setup` do
        assert detector.revert_autoconfig().success
        config = load_config()
        assert "agents" not in config and detector.PRE_AUTOCONFIG not in config
        assert config["providers"] == {"anthropic": {"enabled": True}}
        assert not detector.revert_autoconfig().success  # nothing left to undo

    def test_revert_after_a_plain_rerun_still_undoes_claude_code(
        self, env, monkeypatch
    ):
        _router()
        monkeypatch.setattr(
            detector,
            "detect_agents",
            lambda: [
                CodingAgent(name="opencode", display_name="OpenCode", detected=True),
                CodingAgent(name="claude-code", display_name="CC", detected=True),
            ],
        )
        detector.run_autoconfig(claude_code=True)
        detector.run_autoconfig()  # what `relaylm setup` runs: no --claude-code
        assert detector.revert_autoconfig().success
        settings = json.loads((env / ".claude" / "settings.json").read_text())
        assert settings["env"] == {}

    def test_revert_removes_keys_from_files_relaylm_created(self, env):
        _router()
        detector.run_autoconfig(claude_code=True)
        detector.revert_autoconfig()
        assert json.loads(_oc(env).read_text())["provider"] == {}
        settings = json.loads((env / ".claude" / "settings.json").read_text())
        assert settings["env"] == {}


def test_refusing_without_a_prompt_prints_no_second_error() -> None:
    from unittest.mock import patch

    from typer.testing import CliRunner

    from relaylm.cli.app import app

    found = [CodingAgent(name="opencode", display_name="OpenCode", detected=True)]
    with patch("relaylm.agents.detector.detect_agents", return_value=found):
        result = CliRunner().invoke(app, ["autoconfig"])
    assert result.exit_code == 1
    assert "Refusing to apply" in result.output
    assert "Error during autoconfig" not in result.output


@pytest.mark.parametrize(
    ("host", "url"),
    [
        ("0.0.0.0", "http://127.0.0.1:4000/v1"),
        ("::", "http://127.0.0.1:4000/v1"),
        ("fd00::5", "http://[fd00::5]:4000/v1"),
    ],
)
def test_agents_get_an_address_they_can_open(host: str, url: str) -> None:
    from unittest.mock import patch

    from relaylm.agents import detector

    found = [CodingAgent(name="opencode", display_name="OpenCode", detected=True)]
    config = {"router": {"type": "litellm", "host": host, "port": 4000}}
    with patch("relaylm.agents.opencode.apply") as apply:
        detector._configure_agent_files(config, found, False, False, False)
    assert apply.call_args.args[0] == url


def test_an_agent_file_that_cannot_be_written_is_reported(tmp_path: Path) -> None:
    """A read-only settings file (Nix) must not hide what was written before it."""
    from unittest.mock import patch

    from relaylm.agents import detector
    from relaylm.config.loader import load_config, save_config

    save_config({"router": {"type": "litellm", "host": "127.0.0.1", "port": 4000}})
    found = [CodingAgent(name="opencode", display_name="OpenCode", detected=True)]
    written = AgentConfigResult(
        agent="opencode",
        status="written",
        path=tmp_path / "opencode.json",
        backup=tmp_path / "before.json",
    )
    with (
        patch.object(detector, "detect_agents", return_value=found),
        patch("relaylm.agents.opencode.apply", return_value=written),
        patch(
            "relaylm.agents.claude_code.apply",
            side_effect=PermissionError(13, "Read-only", "settings.json"),
        ),
    ):
        summary = detector.run_autoconfig(claude_code=True).summary
    assert "could not write" in summary
    assert "settings.json" in summary
    agents = load_config()["agents"]
    assert agents["opencode"]["backup_file"] == str(tmp_path / "before.json")
    assert "config_file" not in agents.get("claude-code", {})
    save_config({})


def test_revert_keeps_the_entry_of_a_file_it_cannot_write(tmp_path: Path) -> None:
    from unittest.mock import patch

    from relaylm.agents import detector

    entries = {
        "opencode": {"config_file": str(tmp_path / "opencode.json")},
        "claude-code": {"config_file": str(tmp_path / "settings.json")},
    }
    with (
        patch("relaylm.agents.opencode.remove", side_effect=PermissionError("ro")),
        patch("relaylm.agents.claude_code.remove") as remove,
    ):
        skipped = detector.revert_agent_files(entries)
    assert skipped == {"opencode": entries["opencode"]}
    remove.assert_called_once()


def test_a_moved_router_is_followed_by_claude_code(env) -> None:
    """`setup --router-port 4001` left Claude Code, opted in before, on 4000."""
    settings = env / ".claude" / "settings.json"
    settings.parent.mkdir(parents=True, exist_ok=True)
    settings.write_text("{}")

    def base_url() -> str | None:
        return json.loads(settings.read_text()).get("env", {}).get("ANTHROPIC_BASE_URL")

    def move_to(port: int) -> None:
        config = load_config()
        config["router"] = {"type": "litellm", "host": "127.0.0.1", "port": port}
        save_config(config)

    move_to(4000)
    detector.run_autoconfig()
    assert base_url() is None  # opt-in
    detector.run_autoconfig(claude_code=True)
    move_to(4001)
    detector.run_autoconfig()
    assert base_url() == "http://127.0.0.1:4001"
    settings.write_text("{}")  # undone by hand: stays undone
    detector.run_autoconfig()
    assert base_url() is None


def test_a_moved_router_is_named_when_claude_settings_have_comments(env) -> None:
    settings = env / ".claude" / "settings.json"
    settings.parent.mkdir(parents=True, exist_ok=True)
    save_config({"router": {"type": "litellm", "host": "127.0.0.1", "port": 4000}})
    detector.run_autoconfig(claude_code=True)
    settings.write_text("// mine\n" + settings.read_text())
    config = load_config()
    config["router"]["port"] = 4001
    save_config(config)
    summary = detector.run_autoconfig().summary
    assert "has comments, so RelayLM left it alone" in summary
    assert '"ANTHROPIC_BASE_URL": "http://127.0.0.1:4001"' in summary

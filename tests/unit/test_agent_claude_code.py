import json
import stat
import sys

import pytest

from relaylm.agents import claude_code, jsonfile
from relaylm.config.backup import KEEP_BACKUPS

URL, KEY = "http://127.0.0.1:4000/v1", "sk-test"


@pytest.fixture
def settings(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setattr("relaylm.agents.detector._wsl2_windows_home", lambda: None)
    monkeypatch.setattr("relaylm.config.backup.BACKUP_DIR", tmp_path / "backups")
    path = tmp_path / ".claude" / "settings.json"
    path.parent.mkdir()
    path.write_text(json.dumps({"theme": "dark", "env": {"FOO": "1"}}))
    return path


def test_merge_keeps_other_keys_and_backs_up(settings):
    original = settings.read_text()
    r = claude_code.apply(URL, KEY)
    data = json.loads(settings.read_text())
    assert r.path == settings and r.status == "written"
    assert data["theme"] == "dark" and data["env"]["FOO"] == "1"
    assert data["env"]["ANTHROPIC_BASE_URL"] == "http://127.0.0.1:4000"
    assert data["env"]["ANTHROPIC_AUTH_TOKEN"] == KEY
    assert all(data["env"][k] == "relaylm-auto" for k in claude_code.MODEL_KEYS)
    assert r.backup is not None and r.backup.read_text() == original
    assert claude_code.apply(URL, KEY).status == "unchanged"


def test_remove_deletes_only_relaylm_keys(settings):
    claude_code.apply(URL, KEY)
    assert claude_code.remove() is True
    assert json.loads(settings.read_text()) == {"theme": "dark", "env": {"FOO": "1"}}
    assert claude_code.remove() is False


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX file modes")
def test_write_keeps_the_key_owner_only(tmp_path):
    path = tmp_path / "settings.json"
    path.write_text("{}")
    path.chmod(0o600)
    jsonfile.write(path, {"env": {"ANTHROPIC_AUTH_TOKEN": KEY}}, claude_code.NAME)
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    new = tmp_path / "new" / "settings.json"
    jsonfile.write(new, {"env": {"ANTHROPIC_AUTH_TOKEN": KEY}}, claude_code.NAME)
    assert stat.S_IMODE(new.stat().st_mode) == 0o600


def test_write_prunes_old_backups_but_keeps_the_one_revert_needs(
    settings, tmp_path, monkeypatch
):
    backups = tmp_path / "backups"
    backups.mkdir()
    for i in range(15):
        (backups / f"claude-code-20000101T0000{i:02d}.json").write_text("{}")
    first = backups / "claude-code-20000101T000000.json"
    agents = {"agents": {claude_code.NAME: {"backup_file": str(first)}}}
    monkeypatch.setattr(jsonfile, "load_config", lambda: agents)
    saved = jsonfile.write(settings, {"env": {}}, claude_code.NAME)
    left = sorted(backups.glob("claude-code-*.json"))
    assert first in left and saved in left
    assert len(left) == KEEP_BACKUPS + 1

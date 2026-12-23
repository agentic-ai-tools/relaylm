import json

import pytest

from relaylm.agents import opencode
from relaylm.agents.jsonfile import has_comments

URL, KEY = "http://127.0.0.1:4000/v1", "sk-test"


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
    monkeypatch.setattr("relaylm.agents.detector._wsl2_windows_home", lambda: None)
    monkeypatch.setattr("relaylm.config.backup.BACKUP_DIR", tmp_path / "backups")
    return tmp_path


def _cfg(home):
    return home / ".config" / "opencode"


def test_creates_new_file(home):
    r = opencode.apply(URL, KEY)
    assert r.status == "written" and r.backup is None
    data = json.loads(r.path.read_text())
    assert r.path == _cfg(home) / "opencode.json"
    assert data["provider"]["relaylm"] == opencode.provider_block(URL, KEY)
    # No cloud (auto window = local window): default to local, titles too.
    assert data["model"] == data["small_model"] == "relaylm/local"


def test_keeps_other_providers_and_keys_and_backs_up(home):
    path = _cfg(home) / "opencode.json"
    path.parent.mkdir(parents=True)
    original = '{"model": "x/y", "provider": {"other": {"npm": "z"}}}'
    path.write_text(original)
    r = opencode.apply(URL, KEY)
    data = json.loads(path.read_text())
    assert data["model"] == "x/y"
    assert data["provider"]["other"] == {"npm": "z"}
    assert "relaylm" in data["provider"]
    assert r.backup is not None and r.backup.read_text() == original


def test_second_run_writes_nothing(home):
    opencode.apply(URL, KEY)
    r = opencode.apply(URL, KEY)
    assert r.status == "unchanged"
    assert not (home / "backups").exists()


def test_jsonc_with_comments_is_left_alone(home):
    path = _cfg(home) / "opencode.jsonc"
    path.parent.mkdir(parents=True)
    original = '{\n  // my settings\n  "model": "x/y"\n}\n'
    path.write_text(original)
    r = opencode.apply(URL, KEY)
    assert r.status == "manual" and r.path == path
    assert '"relaylm"' in r.snippet
    assert path.read_text() == original


def test_set_default_sets_model(home):
    r = opencode.apply(URL, KEY, set_default=True)
    assert json.loads(r.path.read_text())["model"] == "relaylm/relaylm-auto"


def test_remove_undoes_apply(home):
    r = opencode.apply(URL, KEY, set_default=True)
    opencode.remove(r.path)
    data = json.loads(r.path.read_text())
    assert data["provider"] == {} and "model" not in data


def test_config_path_prefers_jsonc_then_json(home):
    base = _cfg(home)
    assert opencode.config_path() == base / "opencode.json"
    base.mkdir(parents=True)
    (base / "opencode.json").write_text("{}")
    assert opencode.config_path() == base / "opencode.json"
    (base / "opencode.jsonc").write_text("{}")
    assert opencode.config_path() == base / "opencode.jsonc"


def test_config_path_respects_xdg(home, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(home / "xdg"))
    assert opencode.config_path() == home / "xdg" / "opencode" / "opencode.json"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ('{"a": "http://x/*y*/"}', False),
        ('{"a": "say \\"//\\" ok"}', False),
        ('{"a": 1} // trailing', True),
        ('{/* c */ "a": 1}', True),
        ("{}", False),
    ],
)
def test_has_comments(text, expected):
    assert has_comments(text) is expected


class TestWsl2:
    @pytest.fixture
    def win_home(self, home, monkeypatch):
        win = home / "win"
        win.mkdir()
        monkeypatch.setattr("relaylm.agents.detector._wsl2_windows_home", lambda: win)
        monkeypatch.setattr("relaylm.agents.jsonfile.shutil.which", lambda _: None)
        return win

    def test_no_windows_install_uses_linux_path(self, home, win_home):
        assert opencode.config_path() == _cfg(home) / "opencode.json"

    def test_windows_only_install_uses_windows_path(self, win_home):
        (win_home / ".config" / "opencode").mkdir(parents=True)
        assert opencode.config_path() == win_home / ".config/opencode/opencode.json"

    def test_windows_npm_shim_counts_as_install(self, win_home):
        npm = win_home / "AppData" / "Roaming" / "npm"
        npm.mkdir(parents=True)
        (npm / "opencode.cmd").write_text("")
        assert opencode.config_path() == win_home / ".config/opencode/opencode.json"

    def test_linux_install_wins(self, home, win_home):
        (win_home / ".config" / "opencode").mkdir(parents=True)
        _cfg(home).mkdir(parents=True)
        assert opencode.config_path() == _cfg(home) / "opencode.json"


def test_provider_offers_local_with_context_limit() -> None:
    models = opencode.provider_block(URL, KEY)["models"]
    assert set(models) == {"relaylm-auto", "local"}
    for m in models.values():
        assert m["limit"]["context"] == 16384
        assert m["limit"]["output"] < m["limit"]["context"]


def test_limits_and_default_follow_the_windows(home):
    r = opencode.apply(URL, KEY, context=32768, auto_context=1_000_000)
    data = json.loads(r.path.read_text())
    models = data["provider"]["relaylm"]["models"]
    assert models["local"]["limit"]["context"] == 32768
    assert models["relaylm-auto"]["limit"]["context"] == 1_000_000
    assert data["model"] == "relaylm/relaylm-auto"
    assert data["small_model"] == "relaylm/local"


def test_user_models_are_kept(home):
    path = _cfg(home) / "opencode.json"
    path.parent.mkdir(parents=True)
    path.write_text('{"model": "x/y", "small_model": "x/tiny"}')
    opencode.apply(URL, KEY, auto_context=1_000_000)
    data = json.loads(path.read_text())
    assert data["model"] == "x/y" and data["small_model"] == "x/tiny"


def test_our_default_moves_with_cloud(home):
    opencode.apply(URL, KEY)  # no cloud: local
    r = opencode.apply(URL, KEY, auto_context=1_000_000)
    assert json.loads(r.path.read_text())["model"] == "relaylm/relaylm-auto"


def test_a_linked_file_stays_a_link(home):
    real = home / "dotfiles" / "opencode.json"
    real.parent.mkdir()
    real.write_text("{}")
    link = _cfg(home) / "opencode.json"
    link.parent.mkdir(parents=True)
    try:
        link.symlink_to(real)
    except OSError:
        pytest.skip("this Windows account may not create links")
    opencode.apply(URL, KEY)
    assert link.is_symlink()
    assert "relaylm" in json.loads(real.read_text())["provider"]

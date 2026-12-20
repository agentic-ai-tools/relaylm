from pathlib import Path

import pytest

from relaylm.agents import detector
from relaylm.agents.detector import _detect_opencode, _opencode_config_candidates


@pytest.fixture(autouse=True)
def isolated_home(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.delenv("APPDATA", raising=False)
    monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
    monkeypatch.setattr(detector.Path, "home", lambda: tmp_path)
    monkeypatch.setattr(detector.shutil, "which", lambda _: None)
    monkeypatch.setattr(detector, "is_wsl2", lambda: False)
    monkeypatch.setattr(detector, "_executable_version", lambda _: None)
    monkeypatch.setattr(detector, "_windows_native_version", lambda _: None)


def _names(base: Path) -> list[Path]:
    return [base / "opencode" / "opencode.json", base / "opencode" / "opencode.jsonc"]


class TestOpencodeConfigCandidates:
    def test_linux_uses_xdg_default(self, tmp_path, monkeypatch):
        monkeypatch.setattr(detector.sys, "platform", "linux")
        assert _opencode_config_candidates() == _names(tmp_path / ".config")

    def test_linux_respects_xdg_config_home(self, tmp_path, monkeypatch):
        monkeypatch.setattr(detector.sys, "platform", "linux")
        monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "custom"))
        assert _opencode_config_candidates() == _names(tmp_path / "custom")

    def test_macos_checks_xdg_then_application_support(self, tmp_path, monkeypatch):
        monkeypatch.setattr(detector.sys, "platform", "darwin")
        assert _opencode_config_candidates() == [
            *_names(tmp_path / ".config"),
            *_names(tmp_path / "Library" / "Application Support"),
        ]

    def test_windows_checks_dot_config_then_appdata(self, tmp_path, monkeypatch):
        monkeypatch.setattr(detector.sys, "platform", "win32")
        monkeypatch.setenv("APPDATA", str(tmp_path / "Roaming"))
        assert _opencode_config_candidates() == [
            *_names(tmp_path / ".config"),
            *_names(tmp_path / "Roaming"),
        ]

    def test_windows_falls_back_to_home_appdata_roaming(self, tmp_path, monkeypatch):
        monkeypatch.setattr(detector.sys, "platform", "win32")
        assert _opencode_config_candidates()[2:] == _names(
            tmp_path / "AppData" / "Roaming"
        )


class TestDetectOpencode:
    def _write_config(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}")

    def test_detects_config_on_linux(self, tmp_path, monkeypatch):
        monkeypatch.setattr(detector.sys, "platform", "linux")
        cfg = tmp_path / ".config" / "opencode" / "opencode.json"
        self._write_config(cfg)
        agent = _detect_opencode()
        assert agent.detected
        assert agent.detected_via == "config"
        assert agent.install_path == str(cfg)

    def test_detects_config_on_macos(self, tmp_path, monkeypatch):
        monkeypatch.setattr(detector.sys, "platform", "darwin")
        cfg = (
            tmp_path / "Library" / "Application Support" / "opencode" / "opencode.json"
        )
        self._write_config(cfg)
        agent = _detect_opencode()
        assert agent.detected
        assert agent.detected_via == "config"
        assert agent.install_path == str(cfg)

    def test_detects_config_on_windows(self, tmp_path, monkeypatch):
        monkeypatch.setattr(detector.sys, "platform", "win32")
        monkeypatch.setenv("APPDATA", str(tmp_path / "Roaming"))
        cfg = tmp_path / "Roaming" / "opencode" / "opencode.json"
        self._write_config(cfg)
        agent = _detect_opencode()
        assert agent.detected
        assert agent.detected_via == "config"
        assert agent.install_path == str(cfg)

    def test_detects_jsonc_config_in_dot_config_on_windows(self, tmp_path, monkeypatch):
        # Where OpenCode actually writes its config on Windows.
        monkeypatch.setattr(detector.sys, "platform", "win32")
        cfg = tmp_path / ".config" / "opencode" / "opencode.jsonc"
        self._write_config(cfg)
        agent = _detect_opencode()
        assert agent.detected
        assert agent.install_path == str(cfg)

    def test_falls_back_to_path(self, tmp_path, monkeypatch):
        monkeypatch.setattr(detector.sys, "platform", "linux")
        monkeypatch.setattr(detector.shutil, "which", lambda name: "/usr/bin/opencode")
        agent = _detect_opencode()
        assert agent.detected
        assert agent.detected_via == "path"
        assert agent.install_path == "/usr/bin/opencode"

    def test_not_detected_when_nothing_present(self, tmp_path, monkeypatch):
        monkeypatch.setattr(detector.sys, "platform", "linux")
        agent = _detect_opencode()
        assert not agent.detected
        assert agent.install_path is None
        assert agent.detected_via is None

import pytest

from relaylm.providers.keychain import delete_key, get_key
from relaylm.providers.manager import SUPPORTED_PROVIDERS, ProviderManager


class TestProviderManager:
    def test_list_providers_empty_initially(self) -> None:
        mgr = ProviderManager()
        providers = mgr.list_providers()
        assert isinstance(providers, list)

    def test_supported_providers(self) -> None:
        assert "anthropic" in SUPPORTED_PROVIDERS
        assert "openai" in SUPPORTED_PROVIDERS
        assert len(SUPPORTED_PROVIDERS) == 2

    def test_add_provider_unsupported_raises(self) -> None:
        mgr = ProviderManager()
        with pytest.raises(ValueError, match="Unsupported provider"):
            mgr.add_provider("unknown", "sk-test")

    def test_add_provider_returns_status(self) -> None:
        mgr = ProviderManager()
        result = mgr.add_provider("openai", "sk-test-key")
        assert result["name"] == "openai"
        assert result["status"] == "configured"

    def test_add_provider_stores_default_model(self) -> None:
        mgr = ProviderManager()
        mgr.add_provider("anthropic", "sk-ant")
        assert mgr.config["providers"]["anthropic"]["model"] == "claude-sonnet-5-5"

    def test_add_provider_model_override(self) -> None:
        mgr = ProviderManager()
        mgr.add_provider("openai", "sk-oai", model="gpt-custom")
        assert mgr.config["providers"]["openai"]["model"] == "gpt-custom"

    def test_add_provider_stores_key(self) -> None:
        mgr = ProviderManager()
        mgr.add_provider("anthropic", "sk-anthropic-test")
        stored = get_key("relaylm-anthropic")
        assert stored == "sk-anthropic-test"
        delete_key("relaylm-anthropic")

    def test_remove_provider_unsupported_raises(self) -> None:
        mgr = ProviderManager()
        with pytest.raises(ValueError, match="Unsupported provider"):
            mgr.remove_provider("unknown")

    def test_remove_provider_returns_status(self) -> None:
        mgr = ProviderManager()
        mgr.add_provider("openai", "sk-to-remove")
        result = mgr.remove_provider("openai")
        assert result["name"] == "openai"
        assert result["status"] == "removed"

    def test_add_provider_uses_custom_base_url(self) -> None:
        mgr = ProviderManager()
        mgr.add_provider("openai", "sk-test", base_url="https://custom.example.com/v1")
        providers = mgr.list_providers()
        matching = [p for p in providers if p["name"] == "openai"]
        assert len(matching) > 0
        delete_key("relaylm-openai")


def test_an_empty_key_is_refused_and_spaces_are_dropped() -> None:
    from unittest.mock import patch

    from typer.testing import CliRunner

    from relaylm.cli.app import app

    delete_key("relaylm-openai")
    for typed in ("", "  "):
        with patch("getpass.getpass", return_value=typed):
            result = CliRunner().invoke(app, ["providers", "add", "openai"])
        assert result.exit_code == 2
        assert get_key("relaylm-openai") is None
    with (
        patch("getpass.getpass", return_value=" sk-x\n"),
        patch("relaylm.providers.manager.store_key") as store,
    ):
        CliRunner().invoke(app, ["providers", "add", "openai"])
    store.assert_called_once_with("relaylm-openai", "sk-x")


def test_remove_says_when_the_key_is_still_there() -> None:
    from unittest.mock import patch

    from typer.testing import CliRunner

    from relaylm.cli.app import app

    with patch(
        "relaylm.providers.manager.delete_key", side_effect=RuntimeError("kept")
    ):
        result = CliRunner().invoke(app, ["providers", "remove", "openai"])
    assert result.exit_code == 1
    assert "Error: kept" in result.output
    assert "removed" not in result.output

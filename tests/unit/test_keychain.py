import pytest

from relaylm.providers.keychain import delete_key, get_key, store_key

TEST_SERVICE = "test-relaylm-unittest"


class TestKeychainWrapper:
    def test_store_and_get_key(self) -> None:
        store_key(TEST_SERVICE, "test-api-key-123")
        result = get_key(TEST_SERVICE)
        assert result == "test-api-key-123"

    def test_get_missing_key(self) -> None:
        result = get_key("nonexistent-service-xyz")
        assert result is None

    def test_delete_key(self) -> None:
        store_key(TEST_SERVICE, "delete-me")
        delete_key(TEST_SERVICE)
        result = get_key(TEST_SERVICE)
        assert result is None

    def test_store_overwrites(self) -> None:
        store_key(TEST_SERVICE, "first-key")
        store_key(TEST_SERVICE, "second-key")
        result = get_key(TEST_SERVICE)
        assert result == "second-key"

    def test_delete_nonexistent_key(self) -> None:
        delete_key("nonexistent-service-xyz")


class _Vault:
    """A working credential manager, for tests."""

    def __init__(self) -> None:
        self.items: dict[tuple[str, str], str] = {}

    def set_password(self, service: str, user: str, key: str) -> None:
        self.items[service, user] = key

    def get_password(self, service: str, user: str) -> str | None:
        return self.items.get((service, user))

    def delete_password(self, service: str, user: str) -> None:
        self.items.pop((service, user), None)


@pytest.fixture
def own_dir(tmp_path, monkeypatch) -> None:
    from relaylm.providers import keychain

    monkeypatch.setattr(keychain, "KEYCHAIN_FALLBACK_DIR", tmp_path / "secrets")


def test_without_a_credential_manager_keys_are_listed_as_plaintext(own_dir) -> None:
    from relaylm.providers import keychain

    store_key(TEST_SERVICE, "k")
    assert keychain.KEYCHAIN_FALLBACK_DIR / TEST_SERVICE in keychain.plaintext_keys()
    delete_key(TEST_SERVICE)
    assert keychain.plaintext_keys() == []


def test_plaintext_keys_move_once_a_credential_manager_works(
    own_dir, monkeypatch
) -> None:
    from relaylm.providers import keychain

    store_key(TEST_SERVICE, "k")  # no credential manager: a plaintext file
    vault = _Vault()
    monkeypatch.setattr(keychain, "_keyring_module", vault)
    assert keychain.migrate() == [TEST_SERVICE]
    assert keychain.plaintext_keys() == []
    assert get_key(TEST_SERVICE) == "k"
    delete_key(TEST_SERVICE)


def test_warning_names_the_files_and_the_risk_to_agents(own_dir) -> None:
    from relaylm.providers import keychain

    store_key(TEST_SERVICE, "k")
    text = keychain.plaintext_warning()
    assert text is not None
    assert TEST_SERVICE in text
    assert "coding agents" in text
    assert "#managing-secrets" in text
    delete_key(TEST_SERVICE)
    assert keychain.plaintext_warning() is None


class _ReadOnlyVault(_Vault):
    def set_password(self, service: str, user: str, key: str) -> None:
        raise RuntimeError("denied")


def test_a_refused_write_never_leaves_the_old_key_in_use(own_dir, monkeypatch) -> None:
    from relaylm.providers import keychain

    vault = _ReadOnlyVault()
    vault.items[TEST_SERVICE, "api_key"] = "old"
    monkeypatch.setattr(keychain, "_keyring_module", vault)
    store_key(TEST_SERVICE, "new")
    assert get_key(TEST_SERVICE) == "new"

    vault.items[TEST_SERVICE, "api_key"] = "old"
    monkeypatch.setattr(vault, "delete_password", vault.set_password, raising=False)
    with pytest.raises(RuntimeError, match="kept the old key"):
        store_key(TEST_SERVICE, "newer")


def test_a_key_the_manager_keeps_is_not_reported_deleted(own_dir, monkeypatch) -> None:
    from relaylm.providers import keychain

    vault = _ReadOnlyVault()
    vault.items[TEST_SERVICE, "api_key"] = "k"
    monkeypatch.setattr(vault, "delete_password", vault.set_password, raising=False)
    monkeypatch.setattr(keychain, "_keyring_module", vault)
    with pytest.raises(RuntimeError, match="kept the key"):
        delete_key(TEST_SERVICE)

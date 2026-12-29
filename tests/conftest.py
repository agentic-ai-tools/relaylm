import os
import sys
import sysconfig
import tempfile
from pathlib import Path
from unittest.mock import patch

# Must run before any relaylm import: config/keychain paths are computed from
# the home directory at import time. Without this, tests overwrite the
# developer's real ~/.config/relaylm and system keychain entries.
_test_home = tempfile.mkdtemp(prefix="relaylm-test-home-")
os.environ["HOME"] = _test_home
os.environ["USERPROFILE"] = _test_home
# Keychain calls fail, so keys land in the file fallback under the temp home.
os.environ["PYTHON_KEYRING_BACKEND"] = "keyring.backends.fail.Keyring"
# A proxy on the machine running the tests would change container signatures.
for _name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY"):
    os.environ.pop(_name, None)
    os.environ.pop(_name.lower(), None)

# Python loads its build settings once, by platform name: not while a test fakes it.
sysconfig.get_config_vars()

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest  # noqa: E402

from relaylm.ami.backends import vllm as _vllm_backend  # noqa: E402
from relaylm.config.loader import CONFIG_DIR  # noqa: E402

assert str(CONFIG_DIR).startswith(_test_home), "tests must not touch the real home"


@pytest.fixture(autouse=True)
def _fresh_container_runtime():
    """The runtime probe is cached per process; each test patches its own."""
    caches = (_vllm_backend._runtime, _vllm_backend._runtime_ram_gb)
    for cached in caches:
        cached.cache_clear()
    yield
    for cached in caches:
        cached.cache_clear()


@pytest.fixture(autouse=True)
def _no_other_install(request):
    """No test sees the containers another RelayLM runs on this machine."""
    if "foreign" in request.path.name:
        yield
        return
    with patch("relaylm.container.runtime.foreign_containers", return_value=[]):
        yield


@pytest.fixture(autouse=True)
def _container_root_is_the_user():
    """No test asks the machine's Docker whether its root is the host's."""
    with patch("relaylm.container.vllm.host_user", return_value=None):
        yield


@pytest.fixture(autouse=True)
def _no_colibri_download():
    """No setup in these tests downloads the real Colibrì release."""
    with patch("relaylm.ami.backends.colibri.install_release", return_value=None):
        yield


@pytest.fixture(autouse=True)
def _no_real_gpu_picks_a_colibri():
    """Which release of Colibrì fits never depends on this machine's GPU."""
    with patch("relaylm.ami.backends.colibri.cuda_capability", return_value=0.0):
        yield


@pytest.fixture(autouse=True)
def _empty_endpoint_registry():
    """endpoints.json lives in the shared temp home: no test sees another's."""
    (CONFIG_DIR / "endpoints.json").unlink(missing_ok=True)
    yield
    (CONFIG_DIR / "endpoints.json").unlink(missing_ok=True)


@pytest.fixture
def isolated_home(tmp_path, monkeypatch):
    """An empty home with no agent installed and no WSL2."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.delenv("APPDATA", raising=False)
    monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
    config_dir = tmp_path / ".config" / "relaylm"
    config_path = config_dir / "config.yml"
    backup_dir = config_dir / "backups"
    monkeypatch.setattr("relaylm.config.loader.CONFIG_DIR", config_dir)
    monkeypatch.setattr("relaylm.config.loader.CONFIG_PATH", config_path)
    monkeypatch.setattr("relaylm.config.backup.CONFIG_DIR", config_dir)
    monkeypatch.setattr("relaylm.config.backup.CONFIG_PATH", config_path)
    monkeypatch.setattr("relaylm.config.backup.BACKUP_DIR", backup_dir)
    monkeypatch.setattr("relaylm.agents.detector.Path.home", lambda: tmp_path)
    monkeypatch.setattr("relaylm.agents.detector.shutil.which", lambda _: None)
    monkeypatch.setattr("relaylm.agents.detector.is_wsl2", lambda: False)
    monkeypatch.setattr("relaylm.agents.detector._executable_version", lambda _: None)
    monkeypatch.setattr(
        "relaylm.agents.detector._windows_native_version", lambda _: None
    )

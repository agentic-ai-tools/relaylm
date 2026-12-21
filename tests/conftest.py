import os
import sys
import tempfile
from pathlib import Path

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

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest  # noqa: E402

from relaylm.ami.backends import vllm as _vllm_backend  # noqa: E402
from relaylm.config.loader import CONFIG_DIR  # noqa: E402

assert str(CONFIG_DIR).startswith(_test_home), "tests must not touch the real home"


@pytest.fixture(autouse=True)
def _fresh_container_runtime():
    """The runtime probe is cached per process; each test patches its own."""
    _vllm_backend._runtime.cache_clear()
    yield
    _vllm_backend._runtime.cache_clear()


@pytest.fixture(autouse=True)
def _empty_endpoint_registry():
    """endpoints.json lives in the shared temp home: no test sees another's."""
    (CONFIG_DIR / "endpoints.json").unlink(missing_ok=True)
    yield
    (CONFIG_DIR / "endpoints.json").unlink(missing_ok=True)

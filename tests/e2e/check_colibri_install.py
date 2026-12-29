"""What `relaylm setup` did with Colibrì on Windows, checked on disk: setup
succeeds without it, so its exit code says nothing (FS-011.6.33).

    python tests/e2e/check_colibri_install.py <first setup's output> <the next's>
"""

import sys
from pathlib import Path

from relaylm.ami.backends import colibri
from relaylm.config.loader import load_config

NOT_DOWNLOADED = "Colibrì was not installed: Downloading "


def problem(first: str, again: str) -> str | None:
    """Why the install is not as the outputs of two setups in a row say."""
    coli, _ = colibri.select(load_config())
    if NOT_DOWNLOADED in first and NOT_DOWNLOADED in again:
        return f"{coli} is there after a failed download" if coli else None
    installed = again if NOT_DOWNLOADED in first else first
    if "Installed Colibrì" not in installed:
        return "setup did not install Colibrì"
    if installed is first and "Downloading Colibrì" in again:
        return "the second setup downloaded Colibrì again"
    if coli is None:
        return "setup says it installed Colibrì, but none is found"
    if f"Using Colibrì at {coli}:" not in again:
        return f"setup does not name {coli}, the one that is used"
    try:
        version = colibri._check_release(coli.parent)
    except colibri.UnusableError as exc:
        return str(exc)
    if version != ".".join(map(str, colibri.RELEASE)):
        return f"{coli} is version {version}, not the one setup installs"
    return None


if __name__ == "__main__":
    outputs = [Path(p).read_text(encoding="utf-8") for p in sys.argv[1:3]]
    if why := problem(*outputs):
        sys.exit(f"::error::{why}")
    if all(NOT_DOWNLOADED in o for o in outputs):
        print("::warning::Colibrì could not be downloaded: its install is unchecked")
    else:
        print("Colibrì is installed and runs.")

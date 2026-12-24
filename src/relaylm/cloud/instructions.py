"""`relaylm cloud instructions`: setup steps for a coding agent (FR-015).

The text ships with the package, so the APIs and commands it names match the
installed version. It never holds an endpoint or key, so a file it is written
into still passes `relaylm cloud check` (FR-015a).
"""

from importlib.resources import files
from pathlib import Path

from relaylm._buildinfo import package_version

START = "<!-- relaylm:cloud-instructions:start -->"
END = "<!-- relaylm:cloud-instructions:end -->"


def render() -> str:
    text = (files("relaylm.cloud") / "instructions.md").read_text(encoding="utf-8")
    return text.replace("{version}", package_version())


def write(path: Path) -> None:
    """Add the instructions to `path` as one marked section, replacing it if present."""
    section = f"{START}\n{render()}{END}"
    raw = path.read_bytes().decode("utf-8") if path.exists() else ""
    text = raw.replace("\r\n", "\n")
    head, start, rest = text.partition(START)
    if start:
        _, end, tail = rest.partition(END)
        if not end:
            raise ValueError(f"{path} has {START} but no {END}; fix it by hand.")
        text = head + section + tail
    else:
        text = (text.rstrip("\n") + "\n\n" if text.strip() else "") + section + "\n"
    # In the file's own line endings, or every line of it would show as changed.
    newline = "\r\n" if "\r\n" in raw else "\n"
    path.write_bytes(text.replace("\n", newline).encode("utf-8"))

from pathlib import Path

from typer.testing import CliRunner

from relaylm._buildinfo import package_version
from relaylm.cli.app import app
from relaylm.cloud.check import scan
from relaylm.cloud.instructions import END, START, render, write

runner = CliRunner()


def test_render_names_version_and_six_steps_in_order() -> None:
    text = render()
    assert package_version() in text
    steps = [
        "List every model call site",
        "standard environment variable",
        "Never write RelayLM",
        "relaylm cloud check",
        "--target local|bedrock|direct",
        "Verify with one real call",
    ]
    positions = [text.index(s) for s in steps]
    assert positions == sorted(positions)
    for api in ("Converse", "Mantle Messages", "OpenAI-compatible", "InvokeModel"):
        assert api in text


def test_render_covers_what_a_real_project_needed() -> None:
    # Gaps a coding agent hit wiring up a real project with 0.4.0.
    text = render()
    assert "every Bedrock model id" in text  # which ids run locally
    assert "ask the developer to run `relaylm cloud setup`" in text
    assert f"relaylm=={package_version()}" in text  # CI install, pinned
    assert "AWS_REGION" in text  # app-read variables are not set for it
    assert "stub" in text  # docs show the command that makes real calls


def test_rendered_text_passes_check(tmp_path: Path) -> None:
    path = tmp_path / "AGENTS.md"
    path.write_text(render())
    assert scan([path]) == []


def test_write_is_idempotent_and_keeps_the_rest(tmp_path: Path) -> None:
    path = tmp_path / "AGENTS.md"
    path.write_text("# Project\n\nKeep this.\n")
    write(path)
    first = path.read_text()
    write(path)
    second = path.read_text()
    assert first == second
    assert second.startswith("# Project\n\nKeep this.\n")
    assert second.count(START) == second.count(END) == 1
    assert scan([path]) == []


def test_write_replaces_an_old_section_in_place(tmp_path: Path) -> None:
    path = tmp_path / "CLAUDE.md"
    path.write_text(f"before\n\n{START}\nold text\n{END}\n\nafter\n")
    write(path)
    text = path.read_text()
    assert "old text" not in text
    assert text.startswith("before\n\n" + START)
    assert text.endswith(END + "\n\nafter\n")


def test_write_creates_a_missing_file(tmp_path: Path) -> None:
    path = tmp_path / "AGENTS.md"
    write(path)
    assert path.read_text().startswith(START)


def test_cli_prints_and_writes(tmp_path: Path) -> None:
    printed = runner.invoke(app, ["cloud", "instructions"])
    assert printed.exit_code == 0
    assert "relaylm cloud check" in printed.stdout
    target = tmp_path / "AGENTS.md"
    written = runner.invoke(app, ["cloud", "instructions", "--write", str(target)])
    assert written.exit_code == 0
    assert START in target.read_text()


def test_write_keeps_the_files_line_endings(tmp_path: Path) -> None:
    for before in (b"# Mine\nx\n", b"# Mine\r\nx\r\n"):
        path = tmp_path / "AGENTS.md"
        path.write_bytes(before)
        write(path)
        after = path.read_bytes()
        assert after.startswith(before)
        crlf = after.count(b"\r\n")
        assert crlf == (after.count(b"\n") if b"\r" in before else 0)

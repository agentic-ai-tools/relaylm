"""`relaylm setup` installing Colibrì (FS-011.6.33): from the pinned archives to
what is on disk and what the user reads. Only the network and the GPU are replaced;
on Windows the release's programs really run. No test needs the internet or a GPU.

How a download resumes and which archive paths are refused: test_engines.py. Each
way a release can fail its check: test_ami_colibri.py."""

import dataclasses
import hashlib
import io
import os
import re
import shutil
import sys
import zipfile
from pathlib import Path

import pytest

from relaylm import engines
from relaylm.ami.backends import colibri
from relaylm.ami.backends.colibri import install_release  # before conftest's patch
from relaylm.config.loader import load_config, save_config

from ..e2e.check_colibri_install import problem
from .test_ami_colibri import _fake_runs
from .test_cli_setup import _manager, _run

WINDOWS = sys.platform == "win32"
windows_only = pytest.mark.skipif(not WINDOWS, reason="runs Windows programs")

PAGE = "https://github.com/JustVugg/colibri/releases/download/v2.4.0/"
PLAIN = f"{PAGE}colibri-v2.4.0-windows-x86_64.zip"
CUDA = f"{PAGE}colibri-v2.4.0-windows-x86_64-cuda.zip"
LAUNCHER = "print('colibri 2.4.0')\n"
ENGINES = (
    "colibri", "deepseek_v4", "deepseek_v41", "glm53", "inkling", "kimi_k3",
    "mimo", "olmoe", "qwen36", "qwen38",
)  # fmt: skip


def _program() -> bytes:
    """A program that starts and ends with an error, as an engine without a model."""
    if not WINDOWS:
        return b"a program"
    return Path(os.environ["SYSTEMROOT"], "System32", "where.exe").read_bytes()


def _files(kind: str) -> dict[str, bytes]:
    """What the archive of that kind holds; the CUDA one replaces engines."""
    files = {f"{name}.exe": kind.encode() for name in ENGINES}
    files["colibri.exe"] = _program()
    if kind == "cuda":
        return files | {"coli_cuda.dll": b"no real DLL"}
    scripts = ("coli", "family_registry.py", "openai_server.py")
    return files | dict.fromkeys(scripts, LAUNCHER.encode())


class Machine:
    """The release page, the GPU, and the engines folder of one Windows PC."""

    def __init__(self, monkeypatch, folder):
        self._patch = monkeypatch
        self.releases = folder / "engines" / "colibri"
        self.asked: list[str] = []  # each URL that was downloaded
        self.pages: dict[str, bytes] = {}
        self.publish("plain", _files("plain"))
        self.publish("cuda", _files("cuda"))

    def publish(self, kind, content, sha256=None):
        """Put an archive online, pinned by its hash or by `sha256`; `content`: its
        files, or its bytes."""
        if isinstance(content, dict):
            data = io.BytesIO()
            with zipfile.ZipFile(data, "w") as z:
                for name, text in content.items():
                    z.writestr(name, text)
            content = data.getvalue()
        name, url = {"plain": ("_PLAIN", PLAIN), "cuda": ("_CUDA", CUDA)}[kind]
        self.pages[url] = content
        pin = dataclasses.replace(
            getattr(colibri, name),  # its URL stays the real one
            size=len(content),
            sha256=sha256 or hashlib.sha256(content).hexdigest(),
        )
        self._patch.setattr(colibri, name, pin)

    def urlopen(self, request, timeout=None):
        if isinstance(request, str):  # setup asks whether a server of its own runs
            raise OSError("connection refused")
        self.asked.append(request.full_url)
        page = self.pages.get(request.full_url)
        if page is None:
            raise OSError("no internet")
        reply = io.BytesIO(page)
        reply.status = 200
        return reply

    def setup(self, cap=0.0, *args):
        """`relaylm setup` with that GPU and those options; whatever Colibrì does,
        it succeeds and the model server and the config are set up."""
        self._patch.setattr(colibri, "cuda_capability", lambda: cap)
        manager = _manager()
        result, _ = _run([*args], manager)
        assert result.exit_code == 0, result.output
        assert "Setup complete!" in result.output
        assert manager.reconcile.called and load_config()["router"]
        return result.output

    def folder(self, kind):
        return self.releases / f"2.4.0-{kind}"

    def installed(self):
        """Every folder under the managed one, half-done ones too."""
        if not self.releases.exists():
            return set()
        return {f.name for f in self.releases.iterdir() if f.name != "download"}


@pytest.fixture
def machine(monkeypatch, tmp_path):
    which = shutil.which
    monkeypatch.setattr("relaylm.cli.app.sys.platform", "win32")
    monkeypatch.setattr(engines, "ENGINES", tmp_path / "engines")
    monkeypatch.setattr(engines.time, "sleep", lambda s: None)
    monkeypatch.setattr(colibri, "install_release", install_release)
    monkeypatch.setattr(colibri.Path, "home", lambda: tmp_path / "home")
    monkeypatch.setattr(
        colibri.shutil, "which", lambda n, *a, **k: n != "coli" and which(n) or None
    )
    if not WINDOWS:
        _fake_runs(monkeypatch)
    it = Machine(monkeypatch, tmp_path)
    monkeypatch.setattr(engines.urllib.request, "urlopen", it.urlopen)
    before = load_config()
    save_config({"version": 1})
    yield it
    save_config(before)


def _tree(folder):
    return {
        f.relative_to(folder): (f.stat().st_mtime_ns, f.read_bytes())
        for f in folder.rglob("*")
        if f.is_file()
    }


@pytest.mark.parametrize(
    "cap, urls, kind",
    [
        (None, [PLAIN], "cpu"),  # nvidia-smi gives no answer
        (0.0, [PLAIN], "cpu"),
        (7.5, [PLAIN], "cpu"),
        (8.0, [PLAIN, CUDA], "cuda"),
        (12.0, [PLAIN, CUDA], "cuda"),
    ],
)
def test_the_gpu_decides_what_is_installed(machine, cap, urls, kind):
    output = machine.setup(cap)
    assert machine.asked == urls
    assert machine.installed() == {f"2.4.0-{kind}"}
    folder = machine.folder(kind)
    expected = _files("plain") | (_files("cuda") if kind == "cuda" else {})
    assert {n: (folder / n).read_bytes() for n in expected} == expected
    assert "Installed Colibrì 2.4.0" in output
    assert f"Using Colibrì at {folder / 'coli'}:" in output


@pytest.mark.parametrize("cap, kind", [(0.0, "cpu"), (8.6, "cuda")])
def test_another_setup_changes_nothing(machine, cap, kind):
    first = machine.setup(cap)
    before, asked = _tree(machine.folder(kind)), list(machine.asked)
    machine.pages.clear()  # a download would fail now
    again = machine.setup(cap)
    assert machine.asked == asked
    assert _tree(machine.folder(kind)).items() >= before.items()
    assert "Downloading Colibrì" not in again and "Warning: Colibrì" not in again
    assert problem(first, again) is None


def test_a_swapped_card_gets_its_release_and_keeps_the_other(machine):
    for cap, kind, downloads in (
        (8.6, "cuda", 2),
        (0.0, "cpu", 3),
        (8.6, "cuda", 3),
        (None, "cpu", 3),
    ):
        output = machine.setup(cap)
        assert f"Using Colibrì at {machine.folder(kind) / 'coli'}:" in output
        assert len(machine.asked) == downloads
    assert machine.installed() == {"2.4.0-cuda", "2.4.0-cpu"}


# A setup that failed leaves nothing behind that stops the next one.
@pytest.mark.parametrize(
    "archive, content, sha256, why",
    [
        ("plain", None, "0" * 64, "SHA-256"),
        ("cuda", None, "0" * 64, "SHA-256"),
        ("plain", b"not a zip file", None, "Unpacking"),
        ("cuda", b"not a zip file", None, "Unpacking"),
        ("plain", "offline", None, "Downloading .* failed: no internet"),
        ("cuda", "offline", None, "Downloading .* failed: no internet"),
    ],
)
def test_a_failed_install_leaves_no_release(machine, archive, content, sha256, why):
    if content == "offline":
        del machine.pages[{"plain": PLAIN, "cuda": CUDA}[archive]]
    else:
        machine.publish(archive, content or _files(archive), sha256)
    output = machine.setup(8.6)
    assert re.search(f"Warning: Colibrì was not installed: .*{why}", output)
    assert "Installed Colibrì" not in output and "Using Colibrì" not in output
    assert not machine.installed()
    machine.publish(archive, _files(archive))
    assert "Installed Colibrì" in machine.setup(8.6)
    assert machine.installed() == {"2.4.0-cuda"}


def test_a_release_without_its_engine_is_not_called_installed(machine):
    files = _files("plain")
    del files["colibri.exe"]
    machine.publish("plain", files)
    output = machine.setup()
    assert "it does not work: colibri.exe is missing" in output
    assert "Installed Colibrì" not in output
    assert problem(output, output) == "setup did not install Colibrì"
    machine.publish("plain", _files("plain"))
    assert "Installed Colibrì" in machine.setup()


# The real Windows, not a stand-in, refuses these.
@windows_only
@pytest.mark.parametrize(
    "name, content, why",
    [
        ("colibri.exe", b"no program", "colibri.exe did not run"),
        ("coli", b"raise SystemExit('broken launcher')", "broken launcher"),
        ("coli", b"print('colibri 2.3.9')", "2.3.9 is older than 2.4.0"),
    ],
)
def test_a_release_that_does_not_run_is_not_called_installed(
    machine, name, content, why
):
    machine.publish("plain", _files("plain") | {name: content})
    output = machine.setup()
    assert why in output and "Installed Colibrì" not in output
    again = machine.setup()
    assert why in again and len(machine.asked) == 1
    # The check in CI sees it too, even if setup claimed success.
    claim = f"Installed Colibrì\nUsing Colibrì at {machine.folder('cpu') / 'coli'}:"
    assert why in problem(claim, claim)


@pytest.mark.parametrize("cap", [0.0, 8.6])
@pytest.mark.parametrize("found_by", ["config", "PATH", "clone"])
def test_the_users_own_colibri_stays_as_it_is(
    machine, monkeypatch, tmp_path, found_by, cap
):
    folder = tmp_path / "home" / "colibri" / "c"
    if found_by != "clone":
        folder = tmp_path / "their own"
    folder.mkdir(parents=True)
    own = folder / "coli"
    own.write_text(LAUNCHER)
    if found_by == "config":
        save_config({"version": 1, "ami": {"colibri": {"path": str(own)}}})
    if found_by == "PATH":
        monkeypatch.setattr(colibri.shutil, "which", lambda n, *a, **k: str(own))
    before = _tree(folder)
    output = machine.setup(cap)
    assert f"Using Colibrì at {own}:" in output
    assert _tree(folder) == before
    assert not machine.asked and not machine.installed()


@windows_only
def test_the_users_own_old_colibri_is_named_and_kept(machine, tmp_path):
    own = tmp_path / "home" / "colibri" / "c" / "coli"
    own.parent.mkdir(parents=True)
    own.write_text("print('colibri 2.3.0')")
    output = machine.setup()
    assert "2.3.0 is older than 2.4.0" in output and str(own) in output
    assert own.read_text() == "print('colibri 2.3.0')"
    assert not machine.asked and not machine.installed()


# FS-011.6.34
def test_no_colibri_leaves_everything_as_it_is(machine, tmp_path):
    output = machine.setup(8.6, "--no-colibri")
    assert "Skipped installing Colibrì" in output
    assert not machine.asked and not machine.installed()
    # Not even a release that needs a repair, or that the GPU no longer fits.
    machine.setup(8.6)
    (machine.folder("cuda") / "qwen36.exe").unlink()
    own = tmp_path / "home" / "colibri" / "c" / "coli"
    own.parent.mkdir(parents=True)
    own.write_text("theirs")
    before, asked = _tree(tmp_path), list(machine.asked)
    for cap in (8.6, 0.0):
        assert "Warning: Colibrì" not in machine.setup(cap, "--no-colibri")
    assert _tree(tmp_path) == before and machine.asked == asked
    assert colibri.find_coli({}) == own  # what `fit` uses does not change


# --- the check the end-to-end job in CI makes ---------------------------------


def test_ci_tells_a_broken_install_from_no_internet(machine):
    good = machine.setup()
    again = machine.setup()
    assert problem(good, again) is None
    assert "downloaded Colibrì again" in problem(good, good)
    assert problem("Setup complete!", again) == "setup did not install Colibrì"
    (machine.folder("cpu") / "qwen36.exe").unlink()
    assert "qwen36.exe is missing" in problem(good, again)
    shutil.rmtree(machine.folder("cpu"))
    assert "none is found" in problem(good, again)
    # No internet is no fault of ours; that the next setup made up for it, neither.
    machine.pages.clear()
    offline = machine.setup()
    assert problem(offline, offline) is None
    assert problem(offline, "SHA-256") == "setup did not install Colibrì"
    machine.publish("plain", _files("plain"))
    late = machine.setup()
    assert problem(offline, late) is None

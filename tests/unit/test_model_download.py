"""GGUF files are loaded only when they are the ones the registry names."""

import hashlib
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from relaylm import engines
from relaylm.models import download
from relaylm.models.registry import GgufFile, ModelSpec, find

GOOD = b"the real model"


@pytest.fixture
def spec(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> ModelSpec:
    monkeypatch.setattr(download, "cache_dir", lambda: tmp_path)
    base = find("Qwen/Qwen3-4B")
    assert base is not None
    name = base.gguf_repo_file[1]
    file = GgufFile(name, len(GOOD), hashlib.sha256(GOOD).hexdigest())
    return replace(base, gguf_files=(file,))


def _serve(monkeypatch: pytest.MonkeyPatch, data: bytes = GOOD) -> list[Any]:
    """Downloads end with `data`; the checks of `engines.download` stay real."""
    asked = []
    real = engines.download

    def fake(archive: Any, file: Path, tell: Any, tries: int) -> None:
        asked.append(archive)
        file.write_bytes(data)
        real(archive, file, tell, 1)

    monkeypatch.setattr(engines, "download", fake)
    return asked


def _hub_copy(root: Path, spec: ModelSpec, data: bytes) -> Path:
    repo, name = spec.gguf_repo_file
    path = root / "hub" / f"models--{repo.replace('/', '--')}" / "snapshots/abc" / name
    path.parent.mkdir(parents=True)
    path.write_bytes(data)
    return path


# FS-013.6.10
def test_downloads_the_pinned_commit(
    spec: ModelSpec, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked = _serve(monkeypatch)
    assert not download.on_disk(spec)
    assert download.missing_bytes(spec) == len(GOOD)
    path = download.fetch(spec)
    assert (tmp_path / path).read_bytes() == GOOD
    assert f"/resolve/{spec.gguf_commit}/" in asked[0].url
    assert path in download.names(spec) and download.on_disk(spec)
    assert download.missing_bytes(spec) == 0
    assert download.fetch(spec) == path and len(asked) == 1


def test_uses_a_checked_copy_of_the_hugging_face_cache(
    spec: ModelSpec, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked = _serve(monkeypatch)
    copy = _hub_copy(tmp_path, spec, GOOD)
    assert tmp_path / download.fetch(spec) == copy and not asked


def test_a_copy_that_differs_is_not_used(
    spec: ModelSpec, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked = _serve(monkeypatch)
    copy = _hub_copy(tmp_path, spec, b"x" * len(GOOD))
    assert tmp_path / download.fetch(spec) != copy
    assert len(asked) == 1 and copy.exists()


def test_a_download_that_differs_is_refused(
    spec: ModelSpec, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _serve(monkeypatch, b"x" * len(GOOD))
    with pytest.raises(RuntimeError, match="SHA-256 differs"):
        download.fetch(spec)
    assert not list(tmp_path.rglob("*.gguf*"))


def test_a_full_disk_is_refused_before_the_download(
    spec: ModelSpec, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked = _serve(monkeypatch)
    monkeypatch.setattr(download, "free_bytes", lambda: 3)
    with pytest.raises(RuntimeError, match="is free"):
        download.fetch(spec)
    assert not asked

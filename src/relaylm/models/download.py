"""GGUF files that `relaylm optimize` chose: found on this disk or downloaded,
and loaded only when they are exactly the file the registry names (FS-013.3.36).
"""

import hashlib
import os
import shutil
from collections.abc import Callable, Iterator
from pathlib import Path
from urllib.parse import quote

from relaylm import engines
from relaylm.models.registry import GgufFile, ModelSpec

HUB = "https://huggingface.co"
Tell = Callable[[int], None]


def cache_dir() -> Path:
    """The model cache, which the servers' containers mount."""
    return Path.home() / ".cache" / "huggingface"


def gguf_file(spec: ModelSpec) -> GgufFile:
    """The size and hash of the file `spec` is served from."""
    name = spec.gguf_repo_file[1]
    return next(f for f in spec.gguf_files if f.name == name)


def _target(spec: ModelSpec) -> Path:
    """Where we put it: in the layout of a Hugging Face cache, so `fit` finds it."""
    repo, name = spec.gguf_repo_file
    folder = f"models--{repo.replace('/', '--')}"
    return cache_dir() / "llama.cpp" / folder / "snapshots" / spec.gguf_commit / name


def _partial(target: Path) -> Path:
    return target.with_name(target.name + ".partial")


def _copies(spec: ModelSpec) -> Iterator[Path]:
    """Files on disk with its name and size, ours first."""
    repo, name = spec.gguf_repo_file
    size = gguf_file(spec).size
    folder = f"models--{repo.replace('/', '--')}"
    found = [_target(spec)]
    for root in ("llama.cpp", "hub"):
        found += sorted((cache_dir() / root / folder / "snapshots").glob(f"*/{name}"))
    for path in dict.fromkeys(found):
        try:
            if path.stat().st_size == size:
                yield path
        except OSError:  # not there, or a link this system cannot follow
            continue


def names(spec: ModelSpec) -> list[str]:
    """Paths inside the cache where a server may have got it from."""
    paths = [_target(spec), *_copies(spec)]
    return [p.relative_to(cache_dir()).as_posix() for p in dict.fromkeys(paths)]


def on_disk(spec: ModelSpec) -> bool:
    return next(_copies(spec), None) is not None


def missing_bytes(spec: ModelSpec) -> int:
    """What is still to download."""
    if on_disk(spec):
        return 0
    partial = _partial(_target(spec))
    have = partial.stat().st_size if partial.exists() else 0
    return max(0, gguf_file(spec).size - have)


def free_bytes() -> int:
    """Free space on the cache's disk; the cache may not exist yet."""
    cache = cache_dir()
    return shutil.disk_usage(
        next(p for p in (cache, *cache.parents) if p.exists())
    ).free


def fetch(spec: ModelSpec, tell: Tell = lambda done: None) -> str:
    """Path inside the cache of the checked file, downloaded when it is not here.
    RuntimeError when it cannot be had, or is not the file it should be."""
    file = gguf_file(spec)
    for path in _copies(spec):
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() == file.sha256:
                return path.relative_to(cache_dir()).as_posix()
    target = _target(spec)
    partial = _partial(target)
    need = file.size - (partial.stat().st_size if partial.exists() else 0)
    if need > (free := free_bytes()):
        raise RuntimeError(
            f"{file.name} needs {need / 1e9:.1f} GB more in {cache_dir()}, and "
            f"{free / 1e9:.1f} GB is free"
        )
    repo = spec.gguf_repo_file[0]
    url = f"{HUB}/{repo}/resolve/{spec.gguf_commit}/{quote(file.name)}"
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        # Tried often: each try goes on where the last one stopped.
        archive = engines.Archive(url, file.size, file.sha256)
        engines.download(archive, partial, tell, tries=20)
        os.replace(partial, target)
    except OSError as exc:
        raise RuntimeError(f"{target} cannot be written: {exc}") from exc
    return target.relative_to(cache_dir()).as_posix()

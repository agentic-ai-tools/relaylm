"""Where a model's files are on this machine, for engines that need them on
disk (Colibrì). Reads folders only: no network, no subprocess (FS-006.3.11)."""

import json
import os
import re
from collections.abc import Iterator, Sequence
from pathlib import Path

from relaylm.models.registry import find

_SPLIT = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$")


def search_roots(model_dir: Path | None = None) -> list[Path]:
    """Folders searched, in order: the model folder, then the Hugging Face caches."""
    hf = Path.home() / ".cache" / "huggingface"
    roots = [model_dir, model_dir / "hub" if model_dir else None]
    if hub_cache := os.environ.get("HF_HUB_CACHE"):
        roots.append(Path(hub_cache))
    if hf_home := os.environ.get("HF_HOME"):
        roots.append(Path(hf_home) / "hub")
    roots += [hf / "hub", hf / "llama.cpp"]
    return list(dict.fromkeys(r.expanduser() for r in roots if r))


def local_artifact(model: str, roots: Sequence[Path]) -> Path | None:
    """The folder or GGUF file of `model` on disk, or None.

    `model` is a local path, `org/repo`, `org/repo/file.gguf`, or a catalog
    GGUF entry `org/repo QUANT`.
    """
    local = Path(model).expanduser()
    if local.exists():
        return local
    name, _, quant = model.partition(" ")
    if quant and (spec := find(name)) and spec.gguf:
        name = spec.gguf.rsplit("/", 1)[0]  # the catalog's "<model> <quant>"
    parts = name.split("/")
    if len(parts) < 2:
        return None
    org, repo, file = parts[0], parts[1], "/".join(parts[2:])
    for root in roots:
        for snap in _snapshots(root / f"models--{org}--{repo}"):
            if file:
                if (snap / file).is_file() and _parts_present(snap / file):
                    return snap / file
            elif quant:
                if gguf := _gguf(snap.rglob("*.gguf"), quant):
                    return gguf
            elif (snap / "config.json").is_file() and _weights_present(snap):
                return snap
        if quant and (gguf := _gguf(root.glob(f"{org}_{repo}_*.gguf"), quant)):
            return gguf  # llama.cpp's own download cache
    return None


def _snapshots(repo_dir: Path) -> Iterator[Path]:
    """The snapshot refs/main names first, then the rest, newest first."""
    try:
        main = (repo_dir / "refs" / "main").read_text().strip()
    except OSError:
        main = ""
    snaps = repo_dir / "snapshots"
    if main and (snaps / main).is_dir():
        yield snaps / main
    try:
        rest = [p for p in snaps.iterdir() if p.is_dir() and p.name != main]
    except OSError:
        return
    yield from sorted(rest, key=lambda p: p.stat().st_mtime, reverse=True)


def _gguf(files: Iterator[Path], quant: str) -> Path | None:
    """The single or first-part GGUF whose name carries `quant`, when complete."""
    for f in sorted(files):
        if quant.lower() not in f.name.lower():
            continue
        split = _SPLIT.search(f.name)
        if (not split or split.group(1) == "00001") and _parts_present(f):
            return f
    return None


def _parts_present(gguf: Path) -> bool:
    split = _SPLIT.search(gguf.name)
    if not split:
        return True
    total, stem = int(split.group(2)), gguf.name[: split.start()]
    return all(
        (gguf.parent / f"{stem}-{i:05d}-of-{total:05d}.gguf").is_file()
        for i in range(1, total + 1)
    )


def _weights_present(snap: Path) -> bool:
    """False when the index lists a weight file the download has not finished."""
    try:
        index = json.loads((snap / "model.safetensors.index.json").read_text())
        files = set((index.get("weight_map") or {}).values())
    except FileNotFoundError:
        return True
    except (OSError, ValueError, AttributeError):
        return False
    return all((snap / f).is_file() for f in files)

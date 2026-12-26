"""Where a model's files are on this machine, for engines that need them on
disk (Colibrì), and whether they are all there. Reads folders and file headers
only: no network, no subprocess (FS-006.3.11, FS-006.3.26)."""

import json
import os
import re
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path
from typing import Any

from relaylm.models.registry import find

# "of 00000" is no split: every split has a first part.
_SPLIT = re.compile(r"-(\d{5})-of-(?!00000)(\d{5})\.gguf$")
_NUMBERED = re.compile(r"(.+)-(\d+)-of-(\d+)\.(?:safetensors|bin)")
# Weight files of a model folder, and the index that lists them.
_LAYOUTS = (
    ("*.safetensors", "model.safetensors.index.json"),
    ("pytorch_model*.bin", "pytorch_model.bin.index.json"),
)
# Ends the reasons where nothing is missing, so no download would help.
NAME_A_FILE = "name the GGUF file or model folder to run"
_MAX_HEADER = 512 << 20  # Colibrì's own limit for a safetensors header


def search_roots(model_dir: Path | None = None) -> list[Path]:
    """Folders searched, in order: the model folder, then the Hugging Face caches."""
    hf = Path.home() / ".cache" / "huggingface"
    roots = [model_dir, model_dir / "hub" if model_dir else None]
    if hub_cache := os.environ.get("HF_HUB_CACHE"):
        roots.append(Path(hub_cache))
    if hf_home := os.environ.get("HF_HOME"):
        roots.append(Path(hf_home) / "hub")
    roots += [hf / "hub", hf / "llama.cpp"]
    return list(dict.fromkeys(Path(os.path.expanduser(r)) for r in roots if r))


def local_artifact(model: str, roots: Sequence[Path]) -> Path | None:
    """The folder or GGUF file of `model` on disk when complete, or None."""
    return find_artifact(model, roots)[0]


def find_artifact(model: str, roots: Sequence[Path]) -> tuple[Path | None, str | None]:
    """(the complete folder or GGUF file of `model`, None), or (None, why the
    first match on disk is not usable; None when there is no match).

    `model` is a local path, `org/repo`, `org/repo/file.gguf`, or a catalog
    GGUF entry `org/repo QUANT`.
    """
    why = None
    # Unlike Path.expanduser, leaves `~nobody/x` as it is instead of raising.
    local = Path(os.path.expanduser(model))
    if os.path.exists(local):  # unlike Path.exists, never raises
        local = first_part(local)
        why = problem(local, _split_dirs())
        if why is None:
            return local, None
    for found in _cached(model, roots):
        bad = problem(found)
        if bad is None:
            return found, None
        why = why or bad
    return None, why


def _split_dirs() -> list[Path]:
    """The drives Colibrì reads the shards of one model from."""
    named = re.split(r"[;,]", os.environ.get("COLI_MODEL_DIRS", ""))
    return [Path(d.strip()) for d in named if d.strip()]


def hub_name(model: str) -> tuple[str, str]:
    """(the Hub name holding `model`'s files, the quantization it asks for)."""
    name, _, quant = model.partition(" ")
    if quant and (spec := find(name)) and spec.gguf:
        name = spec.gguf.rsplit("/", 1)[0]  # the catalog's "<model> <quant>"
    return name, quant


def _cached(model: str, roots: Sequence[Path]) -> Iterator[Path]:
    """What the caches hold under this name, complete or not, best first."""
    name, quant = hub_name(model)
    parts = name.split("/")
    if len(parts) < 2:
        return
    org, repo, file = parts[0], parts[1], "/".join(parts[2:])
    for root in roots:
        for snap in _snapshots(root / f"models--{org}--{repo}"):
            if file:
                if os.path.isfile(snap / file):
                    yield first_part(snap / file)
            elif quant:
                yield from _ggufs(snap.rglob("*.gguf"), quant)
            elif os.path.isfile(snap / "config.json"):
                yield snap
        if quant:  # llama.cpp's own download cache
            yield from _ggufs(root.glob(f"{org}_{repo}_*.gguf"), quant)


def _snapshots(repo_dir: Path) -> Iterator[Path]:
    """The snapshot refs/main names first, then the rest, newest first."""
    try:
        main = (repo_dir / "refs" / "main").read_text(encoding="utf-8").strip()
    except OSError:
        main = ""
    snaps = repo_dir / "snapshots"
    if main and os.path.isdir(snaps / main):
        yield snaps / main
    try:
        rest = [p for p in snaps.iterdir() if p.is_dir() and p.name != main]
    except OSError:
        return
    yield from sorted(rest, key=lambda p: p.stat().st_mtime, reverse=True)


def _ggufs(files: Iterable[Path], quant: str) -> Iterable[Path]:
    """The GGUFs whose name carries `quant`, a split one as its first part."""
    named = (f for f in sorted(files) if quant.lower() in f.name.lower())
    return dict.fromkeys(first_part(f) for f in named)


def first_part(path: Path) -> Path:
    """The first part of a split GGUF, whose header describes the whole model;
    any other path as it is."""
    if not _SPLIT.search(path.name):
        return path  # `.` and `/` have no name to replace
    return path.with_name(_SPLIT.sub(r"-00001-of-\2.gguf", path.name))


def every_part(name: str) -> str | None:
    """A pattern for all parts of a split GGUF, or None for any other name."""
    return _SPLIT.sub(r"-*-of-\2.gguf", name) if _SPLIT.search(name) else None


def problem(path: Path, elsewhere: Sequence[Path] = ()) -> str | None:
    """Why `path` is not a complete model folder or GGUF file, or None.

    `elsewhere`: more folders that may hold its safetensors files."""
    try:
        if path.is_dir():
            os.listdir(path)  # raises when the folder may not be read
            return _folder_problem(path, elsewhere)
        if path.suffix != ".gguf":
            return f"{path} is not a model folder or a GGUF file; {NAME_A_FILE}"
        return _gguf_problem(path, path)
    except OSError:
        return f"{path} cannot be read"


def gguf_parts(gguf: Path) -> list[Path]:
    """Every part a split GGUF's name calls for, in order; else the file alone."""
    split = _SPLIT.search(gguf.name)
    if not split:
        return [gguf]
    stem, total = gguf.name[: split.start()], int(split[2])
    return [
        gguf.with_name(f"{stem}-{i:05d}-of-{total:05d}.gguf")
        for i in range(1, total + 1)
    ]


def _gguf_problem(gguf: Path, where: Path) -> str | None:
    parts = gguf_parts(gguf)
    if len(parts) > 1 and not parts[-1].is_file() and _has_table(parts):
        parts.pop()
    return _files_problem(where, parts)


def _has_table(parts: Sequence[Path]) -> bool:
    """Whether the n-gram table `coli import` would link as the last part is
    this model's. It takes the only table there, or the BF16 one of several,
    and does not check whose it is."""
    folder = parts[0].parent
    patterns = ("*ngram*.gguf", "ngram/*ngram*.gguf")
    # It follows links first, and a Hugging Face cache links to hash-named files.
    found = {t.resolve(): t for p in patterns for t in folder.glob(p)}
    tables = [
        found[real]
        for real in sorted(found)
        if len(found) == 1 or "bf16" in real.name.lower()
    ]
    if not tables:
        return False
    # Named <model>-ngram-<quant>.gguf, for parts named <model>-<build>-0000n-...
    model = tables[0].name.lower().rpartition("ngram")[0].rstrip("-_.")
    if not model or not re.match(re.escape(model) + r"[-_.]", parts[0].name.lower()):
        return False
    # The last of as many parts, of a split holding as many tensors in all.
    n, (number, count, tensors) = len(parts), _split_keys(tables[0])
    return (
        (number, count) == (n - 1, n)
        and tensors is not None
        and _split_keys(parts[0])[1:] == (n, tensors)
    )


def _split_keys(gguf: Path) -> tuple[Any, Any, Any]:
    """The part number (from 0), part count and tensor count of the whole split
    that a GGUF header declares; None for each one it does not."""
    from relaylm.ami.analyzer import read_gguf  # the analyzer imports this module

    try:
        with gguf.open("rb") as f:
            meta = read_gguf(f)["meta"]
    except (OSError, EOFError, ValueError, OverflowError, MemoryError):
        meta = {}
    return (
        meta.get("split.no"),
        meta.get("split.count"),
        meta.get("split.tensors.count"),
    )


def _folder_problem(folder: Path, elsewhere: Sequence[Path]) -> str | None:
    link = folder / "gguf.json"  # `coli import` writes it last
    if link.is_file():
        try:
            named = json.loads(link.read_text(encoding="utf-8"))["gguf"]
            return _gguf_problem(folder / named, folder)
        except (OSError, ValueError, LookupError, TypeError):
            return f"{link} cannot be read"
    for pattern, index in _LAYOUTS:
        present = {f.name: f for f in folder.glob(pattern)}
        try:
            listed = _listed(folder / index)
        except (OSError, ValueError, TypeError, AttributeError):
            return f"{folder / index} cannot be read"
        files = [_locate(folder / name, elsewhere) for name in listed]
        # Colibrì's converter names its shards out-*; an index that lists none
        # of the files beside them is the source checkpoint's.
        converted = any(n.startswith("out-") for n in present)
        if files and not (converted and not any(f.is_file() for f in files)):
            return _files_problem(folder, files)
        if present:
            return _numbers_problem(folder, present, elsewhere) or _files_problem(
                folder, list(present.values())
            )
    if any(folder.glob("*.gguf")) or any(folder.glob("*/*.gguf")):
        return f"{folder} holds GGUF files, not a model folder; {NAME_A_FILE}"
    return f"{folder} has no model weights (.safetensors files or a GGUF)"


def _locate(path: Path, elsewhere: Sequence[Path]) -> Path:
    """`path`, or the file of that name on another drive when it is not there."""
    copies = (d / path.name for d in elsewhere)
    return next((f for f in (path, *copies) if os.path.isfile(f)), path)


def _listed(index: Path) -> list[str]:
    """The weight files an index names; none when there is no index."""
    try:
        weight_map = json.loads(index.read_text(encoding="utf-8")).get("weight_map")
    except FileNotFoundError:
        return []
    names = set((weight_map or {}).values())
    if not all(isinstance(n, str) for n in names):
        raise ValueError("a file name is not text")
    return sorted(names)


def _numbers_problem(
    folder: Path, names: Iterable[str], elsewhere: Sequence[Path]
) -> str | None:
    """Why a `<stem>-<n>-of-<total>` sequence is not exactly 1 to total, or 0 to
    total - 1. `elsewhere` may supply numbers missing in the folder."""
    found: dict[tuple[str, int], set[int]] = {}
    more: dict[tuple[str, int], set[int]] = {}
    for name in names:
        if m := _NUMBERED.fullmatch(name):
            found.setdefault((m[1], int(m[3])), set()).add(int(m[2]))
    for f in (f for d in elsewhere for f in d.glob("*.safetensors")):
        m = _NUMBERED.fullmatch(f.name)
        if m and (m[1], int(m[3])) in found and _file_problem(f) is None:
            more.setdefault((m[1], int(m[3])), set()).add(int(m[2]))
    for (stem, total), here in found.items():
        have = here | more.get((stem, total), set())
        from_0 = 0 in have and total not in here
        want = range(total) if from_0 else range(1, total + 1)
        if missing := total - sum(n in want for n in have):
            first = next(n for n in want if n not in have)
            return (
                f"{folder} is incomplete: {missing} of {total} weight files "
                f"missing ({stem}-*, first number {first})"
            )
        if any(n not in want for n in here):
            return f"{folder} has files {stem}-* numbered outside the {total} declared"
    return None


def _files_problem(where: Path, files: Sequence[Path]) -> str | None:
    missing = [f for f in files if not f.is_file()]
    if missing:
        return (
            f"{where} is incomplete: {len(missing)} of {len(files)} "
            f"weight files missing, first {missing[0].name}"
        )
    return next((why for f in files if (why := _file_problem(f))), None)


def _file_problem(path: Path) -> str | None:
    """Why a weight file is not whole, from its header and size alone.
    shortcut: a GGUF cut after its first bytes passes; read its tensor table
    when users hit that before the engine says so."""
    try:
        size = path.stat().st_size
        with path.open("rb") as f:
            if path.suffix == ".gguf":
                return None if f.read(4) == b"GGUF" else f"{path} is not a GGUF file"
            needed = 1
            if path.suffix == ".safetensors":
                length = int.from_bytes(f.read(8), "little")
                needed = 8 + length
                if size >= needed and length <= _MAX_HEADER:
                    header = json.loads(f.read(length))
                    ends = (
                        t["data_offsets"][1]
                        for name, t in header.items()
                        if name != "__metadata__"
                    )
                    needed += max(ends, default=0)
                elif size >= needed:
                    return f"{path} cannot be read"
    except (OSError, ValueError, LookupError, TypeError, AttributeError):
        return f"{path} cannot be read"
    return f"{path} is cut short" if size < needed else None

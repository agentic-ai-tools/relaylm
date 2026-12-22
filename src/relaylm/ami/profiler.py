"""Hardware memory topology: the numbers out-of-core planning needs.

`detect()` stays the fast path; this adds slower measurements (RAM and disk
speed) on top of it, cached so they run rarely.
"""

import contextlib
import ctypes
import json
import os
import platform
import random
import re
import shutil
import subprocess
import sys
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path, PurePosixPath
from typing import Any, TypeVar

from relaylm.ami.gpu_table import GPU_BANDWIDTH_GBS, UNLISTED_NVIDIA_GBS
from relaylm.config.loader import CONFIG_DIR
from relaylm.hardware.detector import _nvidia_smi_path, detect
from relaylm.platform import is_wsl2

T = TypeVar("T")

_CPUINFO = Path("/proc/cpuinfo")
_PROC_MOUNTS = Path("/proc/mounts")
_NETWORK_FS = {"nfs", "nfs4", "cifs", "smb3", "9p", "fuse.sshfs"}

RAM_PROBE_BYTES = 256 * (1 << 20)
# shortcut: 8 threads fill a desktop's 2 memory channels (an i9-12900K peaked
# at 4), not a server's 8-12; raise it when servers run CPU plans.
_RAM_PROBE_THREADS = 8
_PROBE_VERSION = "v2"
STORAGE_PROBE_BYTES = 1 << 30
CACHE_FILE = "hardware.json"
CACHE_MAX_AGE_S = 30 * 86400
LINKS_FILE = "gpu_links.json"
# Slower than this and the machine was busy, so the numbers are not kept.
_MAX_CACHEABLE_PROBE_S = 20.0
_STORAGE_PROBE_LIMIT_S = 10.0
# Flush this often while writing: one fsync of the whole file could block for
# minutes on a slow disk, out of reach of the limit above.
_SYNC_EVERY = 64 * (1 << 20)
_RAND_READS = 4000
_RAND_BUDGET_S = 2.0
# Engines read experts as blocks of a size the model sets, several at once
# (Colibrì reads with 8 threads); the estimator interpolates between sizes.
BLOCK_SIZES = (256 << 10, 4 << 20, 16 << 20)
BLOCK_THREADS = (1, 8)
_BLOCK_BUDGET_S = 0.75
# GB/s per PCIe lane after encoding overhead, by generation.
_PCIE_LANE_GBS = {1: 0.25, 2: 0.5, 3: 0.985, 4: 1.969, 5: 3.938, 6: 7.563}


@dataclass(frozen=True)
class Measure:
    value: float | None
    # "measured", "nominal" (a published figure), "assumed" (a guess) or "unknown"
    source: str


UNKNOWN = Measure(None, "unknown")


@dataclass(frozen=True)
class GpuInfo:
    name: str
    vram_total_gb: float
    vram_free_gb: float
    compute_cap: float | None
    mem_bandwidth_gbs: Measure
    pcie_gen: int | None
    pcie_width: int | None
    pcie_bandwidth_gbs: Measure


@dataclass(frozen=True)
class StorageInfo:
    kind: str
    seq_read_gbs: Measure
    rand_read_iops: Measure
    free_gb: float
    # GB/s by (block bytes, threads), random offsets aligned to the block.
    block_read_gbs: dict[tuple[int, int], Measure] = field(default_factory=dict)


Blocks = dict[tuple[int, int], Measure]
Speeds = tuple[Measure, Measure, Blocks]  # sequential, 4 KiB IOPS, blocks
NO_SPEEDS: Speeds = (UNKNOWN, UNKNOWN, {})
# The probe hit its time limit: at best this fast, never "unknown", or a hard
# disk would be offered for streaming (WSL2 cannot tell its kind).
TOO_SLOW: Speeds = (
    Measure(STORAGE_PROBE_BYTES / _STORAGE_PROBE_LIMIT_S / 1e9, "assumed"),
    UNKNOWN,
    {},
)


@dataclass(frozen=True)
class MemoryTopology:
    cpu_model: str
    cpu_cores: int
    ram_total_gb: float
    ram_free_gb: float
    ram_bandwidth_gbs: Measure
    gpus: list[GpuInfo] = field(default_factory=list)
    storage: StorageInfo = field(
        default_factory=lambda: StorageInfo("unknown", UNKNOWN, UNKNOWN, 0.0)
    )
    key: str = ""  # the probe cache key: telemetry's hardware signature


def _cpu_model() -> str:
    # On Linux, platform.processor() only gives the architecture.
    try:
        for line in _CPUINFO.read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine() or "unknown"


def _memchr() -> Callable[[int, int, int], int | None]:
    # CDLL(None) is the running process, which always has libc loaded;
    # find_library misses it on NixOS and musl.
    libc = ctypes.CDLL(None) if os.name == "posix" else ctypes.cdll.msvcrt
    fn = libc.memchr
    fn.restype = ctypes.c_void_p
    fn.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t]
    return fn


def ram_bandwidth(clock: Callable[[], float] = time.perf_counter) -> Measure:
    """Read bandwidth, which is what decode needs.

    memchr for an absent byte reads the whole buffer at memory speed, and a
    ctypes call releases the GIL, so the threads read in parallel; one thread
    reaches well under half of a desktop's bandwidth."""
    memchr = _memchr()
    # Filled first: the first touch of new memory costs more than the read.
    buf = bytearray(b"\x01") * RAM_PROBE_BYTES
    base = ctypes.addressof((ctypes.c_char * RAM_PROBE_BYTES).from_buffer(buf))
    n = min(os.cpu_count() or 1, _RAM_PROBE_THREADS)
    step = RAM_PROBE_BYTES // n
    times = []
    with ThreadPoolExecutor(n) as pool:
        for _ in range(3):
            start = clock()
            list(pool.map(lambda i: memchr(base + i * step, 0, step), range(n)))
            times.append(clock() - start)
    best = min(times)
    if best <= 0:
        return UNKNOWN
    return Measure(n * step / best / 1e9, "measured")


def pcie_bandwidth(gen: int | None, width: int | None) -> Measure:
    if gen not in _PCIE_LANE_GBS or not width:
        return UNKNOWN
    return Measure(round(_PCIE_LANE_GBS[gen] * width, 1), "nominal")


def gpu_bandwidth(name: str) -> Measure:
    if value := GPU_BANDWIDTH_GBS.get(name):
        return Measure(value, "nominal")
    # Every named GPU comes from nvidia-smi; old cards are named "Tesla ...".
    return UNKNOWN if name == "unknown" else Measure(UNLISTED_NVIDIA_GBS, "assumed")


def _gpu_links() -> list[tuple[str, int | None, int | None]]:
    """(name, PCIe generation, PCIe width) per GPU. Its own query: old drivers
    reject some fields, and that must not hide the GPU.

    The maximum generation, because an idle GPU drops its link to Gen1."""
    binary = _nvidia_smi_path()
    if binary is None:
        return []
    out = subprocess.run(
        [
            binary,
            "--query-gpu=name,pcie.link.gen.max,pcie.link.width.current",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        timeout=10,
        check=True,
    ).stdout
    rows = []
    for line in out.strip().splitlines():
        name, gen, width = (p.strip() for p in line.split(",")[:3])
        rows.append(
            (name, int(gen) if gen.isdigit() else None,
             int(width) if width.isdigit() else None)
        )  # fmt: skip
    return rows


def _fs_type(path: Path) -> str:
    """Filesystem type of the mount holding `path`; "" without /proc/mounts."""
    try:
        lines = _PROC_MOUNTS.read_text().splitlines()
    except OSError:
        return ""
    target = PurePosixPath(path.resolve().as_posix())
    best, fs_type = -1, ""
    for line in lines:
        _, mount, kind = line.split()[:3]
        mount = mount.replace("\\040", " ")
        # >=: of two mounts on one directory, the later one is visible.
        if target.is_relative_to(mount) and len(mount) >= best:
            best, fs_type = len(mount), kind
    return fs_type


def storage_kind(model_dir: Path) -> str:
    parts = PurePosixPath(model_dir.as_posix()).parts
    if is_wsl2():
        if parts[:2] == ("/", "mnt") and len(parts) > 2 and len(parts[2]) == 1:
            return "windows-mount"
    if _fs_type(model_dir) in _NETWORK_FS:
        return "network"
    # WSL2 flags every virtual disk as rotational, so the flag says nothing.
    if is_wsl2():
        return "unknown"
    # shortcut: Linux sysfs only; other systems report unknown, and the planner
    # then goes by the measured read speed alone.
    dev = os.stat(model_dir).st_dev
    sys_dev = Path(f"/sys/dev/block/{os.major(dev)}:{os.minor(dev)}")
    if not sys_dev.exists():
        return "unknown"
    real = sys_dev.resolve()
    for node in (real, real.parent):
        rot = node / "queue" / "rotational"
        if rot.exists():
            if node.name.startswith("nvme"):
                return "nvme"
            return "hdd" if rot.read_text().strip() == "1" else "ssd"
    return "unknown"


def _check_deadline(deadline: float) -> None:
    if time.perf_counter() > deadline:
        raise TimeoutError("storage probe took too long")


def _drop_cache(fd: int) -> None:
    if fadvise := getattr(os, "posix_fadvise", None):
        fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)


def _read_at(fd: int, offset: int, n: int) -> bytes:
    # Not os.pread: native Windows has none. One fd per thread keeps it safe.
    os.lseek(fd, offset, os.SEEK_SET)
    return os.read(fd, n)


def _block_read(
    path: Path, size: int, block: int, threads: int, deadline: float
) -> Measure:
    """GB/s reading `block`-sized pieces of the first `size` bytes at random
    aligned offsets, `threads` at once, each piece at most once."""
    budget = min(_BLOCK_BUDGET_S, deadline - time.perf_counter())
    offsets = [i * block for i in range(size // block)]
    # A probe cut short measures thread start-up more than the disk.
    if budget < _BLOCK_BUDGET_S / 2 or not offsets:
        return UNKNOWN
    random.Random(block * threads).shuffle(offsets)
    todo = iter(offsets)  # next() on a list iterator is atomic under the GIL

    def worker() -> int:
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_BINARY", 0))
        done = 0
        try:
            while time.perf_counter() - start < budget:
                offset = next(todo, None)
                if offset is None:
                    break
                done += len(_read_at(fd, offset, block))
        finally:
            os.close(fd)
        return done

    fd = os.open(path, os.O_RDONLY)
    try:
        _drop_cache(fd)
    finally:
        os.close(fd)
    start = time.perf_counter()
    with ThreadPoolExecutor(threads) as pool:
        total = sum(pool.map(lambda _: worker(), range(threads)))
    elapsed = time.perf_counter() - start
    return Measure(total / elapsed / 1e9, "measured") if total and elapsed else UNKNOWN


def _timed_reads(path: Path, size: int, deadline: float) -> Speeds:
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_BINARY", 0))
    try:
        _drop_cache(fd)
        start = time.perf_counter()
        read = 0
        while read < size and (chunk := os.read(fd, min(1 << 20, size - read))):
            read += len(chunk)
            _check_deadline(deadline)
        seq = Measure(read / (time.perf_counter() - start) / 1e9, "measured")
        _drop_cache(fd)
        rng = random.Random(0)
        blocks = max(size // 4096, 1)
        start = time.perf_counter()
        n = 0
        while n < _RAND_READS and time.perf_counter() - start < _RAND_BUDGET_S:
            _read_at(fd, rng.randrange(blocks) * 4096, 4096)
            n += 1
        iops = Measure(n / (time.perf_counter() - start), "measured")
    finally:
        os.close(fd)
    # Past the deadline a block probe is unknown; the figures above stay.
    by_block = {
        (b, t): _block_read(path, size, b, t, deadline)
        for b in BLOCK_SIZES
        for t in BLOCK_THREADS
    }
    return seq, iops, by_block


def _writable_on_same_disk(model_dir: Path) -> Path | None:
    """model_dir, or its nearest writable parent on the same disk: model
    containers often create the Hugging Face cache as root."""
    dev = os.stat(model_dir).st_dev
    for d in (model_dir, *model_dir.resolve().parents):
        if os.stat(d).st_dev != dev:
            return None
        if os.access(d, os.W_OK):
            return d
    return None


def _model_file(model_dir: Path, size: int) -> Path | None:
    """The largest weights file in model_dir, when it holds at least `size`."""
    files = [
        f.resolve()
        for pattern in ("*.gguf", "*.safetensors")
        for f in model_dir.glob(pattern)
        if f.is_file()
    ]
    biggest = max(files, key=lambda f: f.stat().st_size, default=None)
    return biggest if biggest and biggest.stat().st_size >= size else None


def _no_page_cache_bypass(size: int) -> bool:
    # Without a way to drop the page cache a file that fits in RAM reads back
    # from memory, which says nothing about the disk.
    return not hasattr(os, "posix_fadvise") and size < detect().ram_available_gb * 1e9


class _IoVec(ctypes.Structure):
    _fields_ = [("base", ctypes.c_void_p), ("len", ctypes.c_size_t)]


_RWF_NOWAIT = 8  # Linux: read only what is in the page cache


def _in_memory(path: Path, size: int) -> bool:
    """Whether pages of the file stay in memory after a cache drop, as those
    another program maps do: reading them says nothing about the disk."""
    if sys.platform != "linux":
        return False
    # Not os.preadv: uv's Python builds have it without the flag.
    preadv2 = getattr(ctypes.CDLL(None), "preadv2", None)
    if preadv2 is None:
        return False
    preadv2.restype = ctypes.c_ssize_t
    byte = ctypes.create_string_buffer(1)
    vec = ctypes.byref(_IoVec(ctypes.addressof(byte), 1))
    fd = os.open(path, os.O_RDONLY)
    try:
        _drop_cache(fd)
        offsets = (ctypes.c_int64(i * size // 64) for i in range(64))
        return any(preadv2(fd, vec, 1, at, _RWF_NOWAIT) > 0 for at in offsets)
    finally:
        os.close(fd)


def storage_read_in_place(model_dir: Path, size: int = STORAGE_PROBE_BYTES) -> Speeds:
    """Disk speeds (FS-003.3.15) from the model's own largest file, writing
    nothing: for a model on a disk too full for the probe file."""
    existing = _model_file(model_dir, size)
    if existing is None or _no_page_cache_bypass(size):
        return NO_SPEEDS
    try:
        if _in_memory(existing, size):
            return NO_SPEEDS
        return _timed_reads(
            existing, size, time.perf_counter() + _STORAGE_PROBE_LIMIT_S
        )
    except TimeoutError:
        return TOO_SLOW
    except OSError:
        return NO_SPEEDS


def read_in_place(topo: MemoryTopology, folder: Path) -> MemoryTopology | None:
    """`topo` with its disk's speed read from a model file in `folder`; None
    when no file there can tell."""
    seq, iops, by_block = _safe(lambda: storage_read_in_place(folder), NO_SPEEDS)
    if seq.value is None:
        return None
    storage = replace(
        topo.storage, seq_read_gbs=seq, rand_read_iops=iops, block_read_gbs=by_block
    )
    return replace(topo, storage=storage)


def storage_read(model_dir: Path, size: int = STORAGE_PROBE_BYTES) -> Speeds:
    """Disk speeds (FS-003.3.15) from a temporary file in model_dir."""
    if shutil.disk_usage(model_dir).free < 2 * (1 << 30) + size:
        return NO_SPEEDS
    if _no_page_cache_bypass(size):
        return NO_SPEEDS
    probe_dir = _writable_on_same_disk(model_dir)
    if probe_dir is None:
        return NO_SPEEDS
    path = probe_dir / f".relaylm-probe-{os.getpid()}.tmp"
    deadline = time.perf_counter() + _STORAGE_PROBE_LIMIT_S
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "wb") as f:
            block = os.urandom(1 << 20)
            for start in range(0, size, _SYNC_EVERY):
                for _ in range(start, min(start + _SYNC_EVERY, size), len(block)):
                    f.write(block)
                f.flush()
                os.fsync(f.fileno())
                _check_deadline(deadline)
        return _timed_reads(path, size, deadline)
    except TimeoutError:
        return TOO_SLOW
    except OSError:
        return NO_SPEEDS
    finally:
        path.unlink(missing_ok=True)


def _safe(fn: Callable[[], T], default: T) -> T:
    try:
        return fn()
    except Exception:  # noqa: BLE001 - a probe must never stop setup
        return default


def _cache_key(model_dir: Path, gpu_names: list[str]) -> str:
    dev = device(model_dir)
    # Bump the version when a probe changes, so old results are measured again.
    return "|".join([_PROBE_VERSION, _cpu_model(), *gpu_names, str(dev)])


def machine(key: str) -> str:
    """A hardware key without its probe version: what a measured speed depends on."""
    return re.sub(r"^v\d+\|", "", key)


def _cache_entries() -> dict[str, Any]:
    """Entries by key; one per disk. The old one-entry file reads as empty."""
    try:
        entries = json.loads((CONFIG_DIR / CACHE_FILE).read_text())["entries"]
        return entries if isinstance(entries, dict) else {}
    except (OSError, ValueError, KeyError, TypeError):
        return {}


def _block_key(block: int, threads: int) -> str:
    return f"{block}x{threads}"


# An entry missing any of these is measured again (FS-003.3.16).
_CACHED = ("ram", "seq", "iops") + tuple(
    _block_key(b, t) for b in BLOCK_SIZES for t in BLOCK_THREADS
)


def _load_cache(key: str) -> dict[str, float] | None:
    try:
        entry = _cache_entries()[key]
        if time.time() - entry["at"] < CACHE_MAX_AGE_S:
            return {k: float(entry["values"][k]) for k in _CACHED}
    except (KeyError, ValueError, TypeError):
        pass
    return None


def _save_cache(key: str, values: dict[str, float]) -> None:
    entries = _cache_entries()
    entries[key] = {"at": time.time(), "values": values}
    try:
        CONFIG_DIR.mkdir(parents=True, exist_ok=True)
        (CONFIG_DIR / CACHE_FILE).write_text(json.dumps({"entries": entries}))
    except OSError:
        pass


def device(path: Path) -> int:
    """The storage device holding `path`; 0 when it cannot be read."""
    return _safe(lambda: os.stat(path).st_dev, 0)


def _links() -> list[tuple[str, int | None, int | None]]:
    """The GPUs' links, or the last ones read when nvidia-smi fails: the GPU
    names are in the hardware key, so one failure would hide every logged run."""
    path = CONFIG_DIR / LINKS_FILE
    none: list[tuple[str, int | None, int | None]] = []
    last = _safe(lambda: [(n, g, w) for n, g, w in json.loads(path.read_text())], none)
    try:
        links = _gpu_links()
    except Exception:  # noqa: BLE001 - a probe must never stop setup
        return last
    if links and links != last:
        with contextlib.suppress(OSError):
            CONFIG_DIR.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(links))
    return links


def hardware_key(model_dir: Path) -> str:
    """The probe cache key, without probing: telemetry's hardware signature."""
    return _cache_key(model_dir, [n for n, _, _ in _links()])


def profile_topology(model_dir: Path, refresh: bool = False) -> MemoryTopology:
    hw = detect()
    links = _links()
    key = _cache_key(model_dir, [n for n, _, _ in links])
    cached = None if refresh else _load_cache(key)
    if cached is not None:
        ram_bw, seq, iops = (
            Measure(cached[k], "measured") for k in ("ram", "seq", "iops")
        )
        # 0 marks a block probe the time limit cut off.
        by_block = {
            (b, t): Measure(v, "measured")
            if (v := cached[_block_key(b, t)])
            else UNKNOWN
            for b in BLOCK_SIZES
            for t in BLOCK_THREADS
        }
    else:
        # Up to ~10 s on a slow disk; stderr keeps JSON output clean.
        print("Measuring RAM and disk speed (once)...", file=sys.stderr)
        start = time.monotonic()
        ram_bw = _safe(ram_bandwidth, UNKNOWN)
        seq, iops, by_block = _safe(lambda: storage_read(model_dir), NO_SPEEDS)
        in_time = time.monotonic() - start <= _MAX_CACHEABLE_PROBE_S
        if seq.value is None:
            # A full disk: read the model's own file. Pages another program has
            # mapped stay in memory and read too fast, so this is never cached.
            seq, iops, by_block = _safe(
                lambda: storage_read_in_place(model_dir), NO_SPEEDS
            )
            in_time = False
        values = {"ram": ram_bw.value, "seq": seq.value, "iops": iops.value}
        known = {k: v for k, v in values.items() if v is not None}
        # A failure may be temporary (a full disk), so it is tried again; a
        # block probe the limit cut off is kept as 0, so a slow disk is
        # measured once.
        if in_time and len(known) == len(values):
            blocks = {
                _block_key(b, t): by_block.get((b, t), UNKNOWN).value or 0.0
                for b in BLOCK_SIZES
                for t in BLOCK_THREADS
            }
            _save_cache(key, known | blocks)
    gpus = []
    for i, total in enumerate(hw.gpu_vram_gb):
        name, gen, width = links[i] if i < len(links) else ("unknown", None, None)
        gpus.append(
            GpuInfo(
                name=name,
                vram_total_gb=total,
                vram_free_gb=hw.gpu_vram_free_gb[i],
                compute_cap=hw.gpu_compute_cap if i == 0 else None,
                mem_bandwidth_gbs=gpu_bandwidth(name),
                pcie_gen=gen,
                pcie_width=width,
                pcie_bandwidth_gbs=pcie_bandwidth(gen, width),
            )
        )
    kind = _safe(lambda: storage_kind(model_dir), "unknown")
    free = _safe(lambda: shutil.disk_usage(model_dir).free / 1e9, 0.0)
    return MemoryTopology(
        cpu_model=_cpu_model(),
        cpu_cores=hw.cpu_cores,
        ram_total_gb=hw.ram_gb,
        ram_free_gb=hw.ram_available_gb,
        ram_bandwidth_gbs=ram_bw,
        gpus=gpus,
        storage=StorageInfo(kind, seq, iops, free, by_block),
        key=key,
    )

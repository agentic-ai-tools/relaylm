import json
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from relaylm.ami import profiler
from relaylm.ami.profiler import Measure, MemoryTopology, profile_topology
from relaylm.hardware.detector import HardwareProfile

REAL_STORAGE_READ = profiler.storage_read
UNKNOWN = Measure(None, "unknown")
NONE = (UNKNOWN, UNKNOWN, {})
BLOCKS = {
    (b, t): Measure(2.0, "measured")
    for b in profiler.BLOCK_SIZES
    for t in profiler.BLOCK_THREADS
}


@pytest.fixture
def stubbed(monkeypatch, tmp_path):
    """Hardware and every probe stubbed; the calls are counted."""
    calls = {"ram": 0, "storage": 0}
    monkeypatch.setattr(profiler, "CONFIG_DIR", tmp_path / "cfg")
    monkeypatch.setattr(
        profiler,
        "detect",
        lambda: HardwareProfile(
            ram_gb=32,
            cpu_cores=8,
            has_nvidia_gpu=True,
            gpu_vram_gb=[8.0],
            gpu_vram_free_gb=[7.0],
            ram_available_gb=20.0,
            gpu_compute_cap=8.6,
        ),
    )
    monkeypatch.setattr(profiler, "_cpu_model", lambda: "Test CPU")
    monkeypatch.setattr(
        profiler, "_gpu_links", lambda: [("NVIDIA GeForce RTX 3060 Ti", 4, 16)]
    )

    def ram():
        calls["ram"] += 1
        return Measure(40.0, "measured")

    def storage(model_dir):
        calls["storage"] += 1
        return Measure(5.0, "measured"), Measure(400000.0, "measured"), BLOCKS

    monkeypatch.setattr(profiler, "ram_bandwidth", ram)
    monkeypatch.setattr(profiler, "storage_read", storage)
    monkeypatch.setattr(profiler, "storage_kind", lambda d: "nvme")
    # The real free space changes between two calls whenever a program writes.
    monkeypatch.setattr(
        profiler.shutil, "disk_usage", lambda p: SimpleNamespace(free=1e11)
    )
    return calls


# FS-003.6.1
def test_all_fields_present(stubbed, tmp_path):
    t = profile_topology(tmp_path)
    assert isinstance(t, MemoryTopology)
    assert t.cpu_model == "Test CPU" and t.cpu_cores == 8
    assert t.ram_total_gb == 32 and t.ram_free_gb == 20.0
    assert t.ram_bandwidth_gbs == Measure(40.0, "measured")
    g = t.gpus[0]
    assert g.name == "NVIDIA GeForce RTX 3060 Ti"
    assert (g.vram_total_gb, g.vram_free_gb, g.compute_cap) == (8.0, 7.0, 8.6)
    assert g.mem_bandwidth_gbs.source == "nominal"
    assert (g.pcie_gen, g.pcie_width) == (4, 16)
    assert t.storage.kind == "nvme"
    assert t.storage.seq_read_gbs == Measure(5.0, "measured")
    assert t.storage.rand_read_iops == Measure(400000.0, "measured")
    assert t.storage.free_gb > 0


# FS-003.6.1
def test_failing_probes_give_unknown(stubbed, monkeypatch, tmp_path):
    def boom(*a, **k):
        raise OSError("probe failed")

    monkeypatch.setattr(profiler, "ram_bandwidth", boom)
    monkeypatch.setattr(profiler, "storage_read", boom)
    monkeypatch.setattr(profiler, "storage_kind", boom)
    monkeypatch.setattr(profiler, "_gpu_links", boom)
    t = profile_topology(tmp_path, refresh=True)
    assert t.ram_bandwidth_gbs == UNKNOWN
    assert t.storage.seq_read_gbs == UNKNOWN
    assert t.storage.rand_read_iops == UNKNOWN
    assert t.storage.kind == "unknown"
    assert t.gpus[0].pcie_bandwidth_gbs == UNKNOWN


# FS-003.6.10
def test_storage_probe_removes_file_on_failure(tmp_path, monkeypatch):
    def boom(*a, **k):
        raise OSError("read failed")

    monkeypatch.setattr(profiler, "_timed_reads", boom)
    assert profiler.storage_read(tmp_path, size=1 << 20) == NONE
    assert list(tmp_path.iterdir()) == []


# FS-003.6.10
def test_storage_probe_skipped_when_disk_is_tight(tmp_path, monkeypatch):
    class Usage:
        free = 3 * (1 << 30) - 1  # under 2 GiB + a 1 GiB file

    monkeypatch.setattr(profiler.shutil, "disk_usage", lambda p: Usage)
    assert profiler.storage_read(tmp_path) == NONE
    assert list(tmp_path.iterdir()) == []


# FS-003.6.10
@pytest.mark.skipif(
    not hasattr(os, "posix_fadvise"), reason="cannot drop the page cache here"
)
def test_storage_probe_measures_and_cleans_up(tmp_path):
    seq, iops, _ = profiler.storage_read(tmp_path, size=1 << 20)
    assert seq.source == iops.source == "measured"
    assert seq.value > 0 and iops.value > 0
    assert list(tmp_path.iterdir()) == []


# FS-003.6.10
def test_storage_probe_gives_up_at_the_deadline(tmp_path, monkeypatch):
    ticks = iter(range(0, 10_000, 6))  # every look at the clock costs 6 s
    monkeypatch.setattr(profiler.time, "perf_counter", lambda: next(ticks))
    monkeypatch.setattr(profiler.os, "posix_fadvise", lambda *a: None, raising=False)
    written = []
    monkeypatch.setattr(profiler.os, "fsync", written.append)
    assert profiler.storage_read(tmp_path, size=1 << 30) == profiler.TOO_SLOW
    assert len(written) <= 2  # stopped long before the whole 1 GiB
    assert list(tmp_path.iterdir()) == []


# FS-003.6.3
def test_ram_bandwidth_uses_clock_and_big_buffer():
    ticks = iter([0.0, 2.0, 2.0, 3.0, 3.0, 7.0])  # copies of 2 s, 1 s and 4 s
    m = profiler.ram_bandwidth(clock=lambda: next(ticks))
    assert m.source == "measured"
    # Whole buffer over the best round, within the bytes lost to thread split.
    assert m.value == pytest.approx(profiler.RAM_PROBE_BYTES / 1.0 / 1e9, rel=1e-6)
    assert profiler.RAM_PROBE_BYTES >= 256 * (1 << 20)


# FS-003.6.3
def test_ram_bandwidth_real_run():
    # Runs the native scan: any machine reads RAM faster than 1 GB/s.
    m = profiler.ram_bandwidth()
    assert m.source == "measured" and m.value > 1.0


# FS-003.6.17
def test_gpu_bandwidth_and_pcie():
    assert profiler.pcie_bandwidth(4, 16) == Measure(31.5, "nominal")
    assert profiler.pcie_bandwidth(None, 16) == UNKNOWN
    m = profiler.gpu_bandwidth("NVIDIA GeForce RTX 3060 Ti")
    assert m.source == "nominal" and m.value > 0
    laptop = profiler.gpu_bandwidth("NVIDIA GeForce RTX 4060 Laptop GPU")
    assert laptop == Measure(250.0, "assumed")
    assert profiler.gpu_bandwidth("Tesla P40") == Measure(250.0, "assumed")
    assert profiler.gpu_bandwidth("unknown") == UNKNOWN


# FS-003.6.12
def test_pcie_generation_is_the_maximum_not_the_idle_one(monkeypatch):
    # An idle RTX 3060 Ti in a Gen4 slot reports gen.current 1, gen.max 4.
    values = {
        "name": "NVIDIA GeForce RTX 3060 Ti",
        "pcie.link.gen.current": "1",
        "pcie.link.gen.max": "4",
        "pcie.link.width.current": "16",
    }

    def run(cmd, **kwargs):
        query = next(a for a in cmd if a.startswith("--query-gpu="))
        row = ", ".join(values[f] for f in query.split("=")[1].split(","))
        return subprocess.CompletedProcess(cmd, 0, stdout=row + "\n")

    monkeypatch.setattr(profiler, "_nvidia_smi_path", lambda: "nvidia-smi")
    monkeypatch.setattr(profiler.subprocess, "run", run)
    assert profiler._gpu_links() == [("NVIDIA GeForce RTX 3060 Ti", 4, 16)]


# FS-003.6.1
def test_cpu_model_comes_from_cpuinfo(monkeypatch, tmp_path):
    info = tmp_path / "cpuinfo"
    info.write_text("processor\t: 0\nmodel name\t: Intel Core i7-12700K\n")
    monkeypatch.setattr(profiler, "_CPUINFO", info)
    assert profiler._cpu_model() == "Intel Core i7-12700K"
    monkeypatch.setattr(profiler, "_CPUINFO", tmp_path / "missing")
    assert profiler._cpu_model()


# FS-003.6.5
def test_wsl_windows_mount(monkeypatch):
    monkeypatch.setattr(profiler, "is_wsl2", lambda: True)
    assert profiler.storage_kind(Path("/mnt/c/models")) == "windows-mount"
    assert profiler.storage_kind(Path("/mnt/data/models")) != "windows-mount"


# FS-003.6.5
def test_wsl_virtual_disk_is_not_called_hdd(monkeypatch, tmp_path):
    # WSL2 sets the rotational flag on every virtual disk, SSD-backed or not.
    monkeypatch.setattr(profiler, "is_wsl2", lambda: True)
    assert profiler.storage_kind(tmp_path) == "unknown"


# FS-003.6.5
def test_network_mount(monkeypatch, tmp_path):
    mounts = tmp_path / "mounts"
    share = tmp_path.resolve() / "my share"
    share.mkdir()
    root = tmp_path.resolve().as_posix()
    escaped = share.as_posix().replace(" ", "\\040")
    mounts.write_text(f"/dev/sda1 {root} ext4 rw 0 0\nnas:/m {escaped} nfs4 rw 0 0\n")
    monkeypatch.setattr(profiler, "_PROC_MOUNTS", mounts)
    monkeypatch.setattr(profiler, "is_wsl2", lambda: True)
    assert profiler.storage_kind(share) == "network"
    assert profiler.storage_kind(tmp_path) == "unknown"


# FS-003.6.6
def test_cache_reuse_live_values_and_refresh(stubbed, monkeypatch, tmp_path):
    profile_topology(tmp_path)
    assert stubbed == {"ram": 1, "storage": 1}
    monkeypatch.setattr(
        profiler,
        "detect",
        lambda: HardwareProfile(
            ram_gb=32, cpu_cores=8, ram_available_gb=11.0,
            has_nvidia_gpu=True, gpu_vram_gb=[8.0], gpu_vram_free_gb=[2.0],
        ),
    )  # fmt: skip
    t = profile_topology(tmp_path)
    assert stubbed == {"ram": 1, "storage": 1}  # no probe ran
    assert t.ram_free_gb == 11.0 and t.gpus[0].vram_free_gb == 2.0
    assert t.ram_bandwidth_gbs == Measure(40.0, "measured")
    profile_topology(tmp_path, refresh=True)
    assert stubbed == {"ram": 2, "storage": 2}


# FS-003.6.6
def test_cache_ignored_for_other_gpu_and_when_old(stubbed, monkeypatch, tmp_path):
    profile_topology(tmp_path)
    monkeypatch.setattr(profiler, "_gpu_links", lambda: [("Other GPU", 4, 16)])
    profile_topology(tmp_path)
    assert stubbed["ram"] == 2
    path = tmp_path / "cfg" / "hardware.json"
    data = json.loads(path.read_text())
    for entry in data["entries"].values():
        entry["at"] = time.time() - 31 * 86400
    path.write_text(json.dumps(data))
    profile_topology(tmp_path)
    assert stubbed["ram"] == 3


# FS-003.6.6
def test_slow_probe_is_not_cached(stubbed, monkeypatch, tmp_path):
    ticks = iter([0.0, 100.0] + [100.0] * 10)
    monkeypatch.setattr(profiler.time, "monotonic", lambda: next(ticks))
    profile_topology(tmp_path)
    assert not (tmp_path / "cfg" / "hardware.json").exists()


# FS-003.6.6
def test_failed_probe_is_not_cached(stubbed, monkeypatch, tmp_path):
    works = profiler.storage_read
    monkeypatch.setattr(profiler, "storage_read", lambda d: NONE)
    assert profile_topology(tmp_path).storage.seq_read_gbs == UNKNOWN
    monkeypatch.setattr(profiler, "storage_read", works)
    assert profile_topology(tmp_path).storage.seq_read_gbs.value == 5.0


# FS-003.6.6
@pytest.mark.parametrize("values", [{}, {"ram": None, "seq": 1, "iops": 1}, []])
def test_damaged_cache_is_ignored(stubbed, tmp_path, values):
    profile_topology(tmp_path)
    path = tmp_path / "cfg" / "hardware.json"
    data = json.loads(path.read_text())
    for entry in data["entries"].values():
        entry["values"] = values
    path.write_text(json.dumps(data))
    assert profile_topology(tmp_path).ram_bandwidth_gbs.value == 40.0
    assert stubbed["ram"] == 2


def _pread(fd, n, offset):  # os.pread is POSIX-only
    os.lseek(fd, offset, os.SEEK_SET)
    return os.read(fd, n)


# FS-003.6.9
def test_storage_probe_uses_a_writable_parent_on_the_same_disk(tmp_path, monkeypatch):
    # Model containers often create ~/.cache/huggingface as root.
    locked = tmp_path / "huggingface"
    locked.mkdir()
    real_access = os.access
    monkeypatch.setattr(
        profiler.os,
        "access",
        lambda p, mode: False if Path(p) == locked else real_access(p, mode),
    )
    used = []
    real_reads = profiler._timed_reads

    def spy(path, size, deadline):
        used.append(path.parent)
        return real_reads(path, size, deadline)

    monkeypatch.setattr(profiler, "_timed_reads", spy)
    monkeypatch.setattr(profiler.os, "posix_fadvise", lambda *a: None, raising=False)
    monkeypatch.setattr(profiler.os, "POSIX_FADV_DONTNEED", 4, raising=False)
    monkeypatch.setattr(profiler.os, "pread", _pread, raising=False)
    profiler.storage_read(locked, size=1 << 20)
    assert used == [tmp_path]
    assert list(tmp_path.iterdir()) == [locked]


# FS-003.6.13
def test_two_disks_keep_their_own_cache_entries(stubbed, monkeypatch, tmp_path):
    monkeypatch.setattr(profiler, "_cache_key", lambda d, gpus: str(d))
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    for d in ("a", "b", "a", "b"):
        profile_topology(tmp_path / d)
    assert stubbed["storage"] == 2


def test_old_one_entry_cache_is_measured_again(stubbed, tmp_path):
    path = tmp_path / "cfg" / "hardware.json"
    path.parent.mkdir()
    key = profiler._cache_key(tmp_path, ["NVIDIA GeForce RTX 3060 Ti"])
    values = {"ram": 1.0, "seq": 1.0, "iops": 1.0}
    path.write_text(json.dumps({"key": key, "at": time.time(), "values": values}))
    assert profile_topology(tmp_path).ram_bandwidth_gbs.value == 40.0


def _tight(monkeypatch):
    class Usage:
        free = 2 << 30  # under 2 GiB + any probe file

    monkeypatch.setattr(profiler.shutil, "disk_usage", lambda p: Usage)


# FS-003.6.14
@pytest.mark.skipif(
    not hasattr(os, "posix_fadvise"), reason="cannot drop the page cache here"
)
def test_tight_disk_reads_the_model_file_instead(tmp_path, monkeypatch):
    _tight(monkeypatch)
    weights = tmp_path / "model-00001-of-00002.safetensors"
    body = b"\0" * (1 << 20) + b"\xff" * (2 << 20)  # 0xff only past the probe
    weights.write_bytes(body)
    (tmp_path / "config.json").write_text("{}")
    read = []
    real_read = os.read

    def spy(fd, n):
        read.append(real_read(fd, n))
        return read[-1]

    monkeypatch.setattr(profiler.os, "read", spy)
    monkeypatch.setattr(profiler, "_in_memory", lambda path, size: False)
    assert profiler.storage_read(tmp_path, size=1 << 20) == NONE
    seq, iops, _ = profiler.storage_read_in_place(tmp_path, size=1 << 20)
    assert seq.source == iops.source == "measured"
    assert not any(b"\xff" in r for r in read)  # stops at the probe size
    assert weights.read_bytes() == body
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "config.json",
        weights.name,
    ]


# FS-003.6.14
def test_tight_disk_without_a_big_model_file_is_unknown(tmp_path, monkeypatch):
    _tight(monkeypatch)
    (tmp_path / "small.gguf").write_bytes(b"x" * 1024)
    assert profiler.storage_read_in_place(tmp_path, size=1 << 20) == NONE
    assert [p.name for p in tmp_path.iterdir()] == ["small.gguf"]


# FS-003.6.14
def test_in_place_figures_are_used_but_not_cached(stubbed, monkeypatch, tmp_path):
    # Pages another program maps stay in memory, so a read of the model file
    # can be too fast: it is not kept for 30 days.
    monkeypatch.setattr(profiler, "storage_read", lambda d: NONE)
    calls = []

    def in_place(d):
        calls.append(d)
        return Measure(3.0, "measured"), Measure(1000.0, "measured"), BLOCKS

    monkeypatch.setattr(profiler, "storage_read_in_place", in_place)
    assert profile_topology(tmp_path).storage.seq_read_gbs.value == 3.0
    assert not (tmp_path / "cfg" / "hardware.json").exists()
    profile_topology(tmp_path)
    assert len(calls) == 2


def _file(tmp_path: Path, size: int) -> Path:
    path = tmp_path / "probe.bin"
    path.write_bytes(os.urandom(size))
    return path


# FS-003.6.15
def test_block_probe_measures_without_pread(tmp_path, monkeypatch):
    monkeypatch.delattr(profiler.os, "pread", raising=False)
    size = 16 << 20
    seq, iops, blocks = profiler._timed_reads(
        _file(tmp_path, size), size, time.perf_counter() + 60
    )
    assert seq.source == iops.source == "measured"
    assert set(blocks) == set(BLOCKS)
    assert all(m.source == "measured" and m.value > 0 for m in blocks.values())


# FS-003.6.15
@pytest.mark.parametrize("threads", profiler.BLOCK_THREADS)
def test_block_probe_reads_each_offset_once(tmp_path, monkeypatch, threads):
    seeks = []
    real_seek = os.lseek
    monkeypatch.setattr(
        profiler.os, "lseek", lambda fd, o, w: seeks.append(o) or real_seek(fd, o, w)
    )
    block = profiler.BLOCK_SIZES[0]
    m = profiler._block_read(
        _file(tmp_path, 4 << 20), 4 << 20, block, threads, time.perf_counter() + 60
    )
    assert m.source == "measured"
    assert len(seeks) == len(set(seeks)) == (4 << 20) // block
    assert all(o % block == 0 for o in seeks)


# FS-003.6.15
def test_late_block_probes_are_unknown_and_the_rest_kept(tmp_path, monkeypatch):
    monkeypatch.setattr(profiler, "_RAND_BUDGET_S", 0.3)
    monkeypatch.setattr(profiler, "_RAND_READS", 10**9)
    size = 1 << 20
    # The 4 KiB probe runs 0.3 s, so the deadline is past when blocks start.
    seq, iops, blocks = profiler._timed_reads(
        _file(tmp_path, size), size, time.perf_counter() + 0.2
    )
    assert seq.source == iops.source == "measured"
    assert blocks and all(m == UNKNOWN for m in blocks.values())


# FS-003.6.16
def test_cache_without_block_figures_is_measured_again(stubbed, tmp_path):
    profile_topology(tmp_path)
    path = tmp_path / "cfg" / "hardware.json"
    data = json.loads(path.read_text())
    (key,) = data["entries"]
    data["entries"][key]["values"] = {"ram": 1.0, "seq": 1.0, "iops": 1.0}
    path.write_text(json.dumps(data))
    t = profile_topology(tmp_path)
    assert stubbed["storage"] == 2
    assert t.storage.block_read_gbs == BLOCKS
    assert list(json.loads(path.read_text())["entries"]) == [key]


def test_block_figures_come_back_from_the_cache(stubbed, tmp_path):
    profile_topology(tmp_path)
    assert profile_topology(tmp_path).storage.block_read_gbs == BLOCKS
    assert stubbed["storage"] == 1


# FS-003.6.15
def test_a_block_probe_left_too_little_time_is_unknown(tmp_path):
    path = _file(tmp_path, 1 << 20)
    soon = time.perf_counter() + profiler._BLOCK_BUDGET_S / 4
    assert profiler._block_read(path, 1 << 20, 256 << 10, 1, soon) == UNKNOWN


# FS-003.6.16
def test_slow_disk_with_cut_block_probes_is_measured_once(
    stubbed, monkeypatch, tmp_path
):
    def slow(model_dir):
        stubbed["storage"] += 1
        cut = {k: (m if k[0] == profiler.BLOCK_SIZES[0] else UNKNOWN)
               for k, m in BLOCKS.items()}  # fmt: skip
        return Measure(0.2, "measured"), Measure(5000.0, "measured"), cut

    monkeypatch.setattr(profiler, "storage_read", slow)
    first = profile_topology(tmp_path).storage.block_read_gbs
    again = profile_topology(tmp_path).storage.block_read_gbs
    assert stubbed["storage"] == 1
    assert again == first
    assert again[(profiler.BLOCK_SIZES[-1], 8)] == UNKNOWN


# FS-003.6.18
def test_a_failed_gpu_query_keeps_the_hardware_key(stubbed, monkeypatch, tmp_path):
    before = profile_topology(tmp_path)

    def boom():
        raise subprocess.TimeoutExpired("nvidia-smi", 10)

    monkeypatch.setattr(profiler, "_gpu_links", boom)
    after = profile_topology(tmp_path)
    assert after == before  # the key, the GPU's name and its bandwidth
    assert profiler.hardware_key(tmp_path) == before.key
    assert stubbed == {"ram": 1, "storage": 1}  # the cached figures still match
    # A query that works wins, also when it finds no GPU.
    monkeypatch.setattr(profiler, "_gpu_links", lambda: [("Other GPU", 4, 16)])
    assert "Other GPU" in profiler.hardware_key(tmp_path)
    monkeypatch.setattr(profiler, "_gpu_links", lambda: [])
    assert "GPU" not in profiler.hardware_key(tmp_path)


# FS-003.6.18
@pytest.mark.parametrize("text", ["[]", "not json", "[1]", "{}"])
def test_damaged_gpu_names_are_ignored(stubbed, monkeypatch, tmp_path, text):
    def boom():
        raise OSError

    monkeypatch.setattr(profiler, "_gpu_links", boom)
    (tmp_path / "cfg").mkdir()
    (tmp_path / "cfg" / "gpu_links.json").write_text(text)
    assert profile_topology(tmp_path).gpus[0].name == "unknown"


# FS-003.6.19
def test_a_disk_past_the_time_limit_is_slow_not_unknown(stubbed, monkeypatch, tmp_path):
    def slow(*a, **k):
        raise TimeoutError("storage probe took too long")

    monkeypatch.setattr(profiler, "_no_page_cache_bypass", lambda size: False)
    monkeypatch.setattr(profiler, "_timed_reads", slow)
    speeds = REAL_STORAGE_READ(tmp_path, size=1 << 20)
    assert speeds == profiler.TOO_SLOW and list(tmp_path.iterdir()) == []
    assert 0 < speeds[0].value < 0.2 and speeds[0].source == "assumed"
    monkeypatch.setattr(profiler, "storage_read", lambda d: profiler.TOO_SLOW)
    assert profile_topology(tmp_path).storage.seq_read_gbs == speeds[0]
    assert not (tmp_path / "cfg" / "hardware.json").exists()  # tried again


# FS-003.6.20
def test_a_model_file_held_in_memory_is_not_timed(monkeypatch, tmp_path):
    (tmp_path / "m.gguf").write_bytes(b"x" * (1 << 20))
    monkeypatch.setattr(profiler, "_no_page_cache_bypass", lambda size: False)
    monkeypatch.setattr(profiler, "_in_memory", lambda path, size: True)
    assert profiler.storage_read_in_place(tmp_path, size=1 << 20) == NONE


# FS-003.6.20
@pytest.mark.skipif(sys.platform != "linux", reason="Linux only")
def test_pages_another_program_maps_are_seen(tmp_path):
    import mmap

    path = tmp_path / "m.gguf"
    with path.open("wb") as f:
        f.write(b"x" * (1 << 20))
        f.flush()
        os.fsync(f.fileno())
    with path.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as m:
        assert sum(m[::4096]) and profiler._in_memory(path, 1 << 20)


# FS-005.6.31
def test_an_unreadable_model_folder_gives_no_speed(monkeypatch, tmp_path):
    from .test_ami_planner import topo

    def denied(*a):
        raise PermissionError

    monkeypatch.setattr(profiler, "_model_file", denied)
    assert profiler.read_in_place(topo(seq=None), tmp_path) is None

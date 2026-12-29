import functools
import os
import shutil
import subprocess
from pathlib import Path

from relaylm import platform

_WSL_NVIDIA_SMI = "/usr/lib/wsl/lib/nvidia-smi"
# nvidia-smi's exit codes for: no such device, no driver, no driver library.
_NO_GPU = (6, 9, 12)


def _nvidia_smi_path() -> str | None:
    """Locate nvidia-smi, preferring PATH and falling back to the WSL2 location.

    WSL2 with the Windows-side NVIDIA CUDA driver exposes nvidia-smi at
    /usr/lib/wsl/lib/nvidia-smi, but distros don't always add it to PATH.
    """
    found = shutil.which("nvidia-smi")
    if found:
        return found
    if Path(_WSL_NVIDIA_SMI).exists():
        return _WSL_NVIDIA_SMI
    return None


class HardwareProfile:
    def __init__(
        self,
        ram_gb: float,
        cpu_cores: int,
        has_nvidia_gpu: bool = False,
        gpu_vram_gb: list[float] | None = None,
        gpu_vram_free_gb: list[float] | None = None,
        ram_available_gb: float | None = None,
        gpu_compute_cap: float | None = None,
    ):
        self.ram_gb = ram_gb
        # Free RAM right now; llama.cpp on CPU sizes against this, not the total.
        self.ram_available_gb = (
            ram_available_gb if ram_available_gb is not None else ram_gb
        )
        self.cpu_cores = cpu_cores
        self.has_nvidia_gpu = has_nvidia_gpu
        # GPU 0's CUDA compute capability; None when nvidia-smi can't report it.
        self.gpu_compute_cap = gpu_compute_cap
        self.gpu_vram_gb = gpu_vram_gb or []
        # If free wasn't reported, fall back to total (best-effort).
        self.gpu_vram_free_gb = (
            gpu_vram_free_gb if gpu_vram_free_gb is not None else list(self.gpu_vram_gb)
        )

    # vLLM runs on GPU 0 (nvidia-smi order, see CUDA_DEVICE_ORDER in vllm.py),
    # so size for that card, not the biggest one.
    @property
    def primary_gpu_vram_gb(self) -> float:
        return self.gpu_vram_gb[0] if self.gpu_vram_gb else 0.0

    @property
    def primary_gpu_vram_free_gb(self) -> float:
        return self.gpu_vram_free_gb[0] if self.gpu_vram_free_gb else 0.0

    def __repr__(self) -> str:
        return (
            f"HardwareProfile(ram={self.ram_gb}GB "
            f"({self.ram_available_gb}GB available), cpu={self.cpu_cores} cores, "
            f"nvidia={self.has_nvidia_gpu}, compute_cap={self.gpu_compute_cap}, "
            f"vram_total={self.gpu_vram_gb}, vram_free={self.gpu_vram_free_gb})"
        )


def _read_meminfo() -> float:
    if memory := platform.windows_memory():
        return round(memory[0] / 1024**3, 1)
    return _read_meminfo_field("MemTotal:") or _read_sysctl_mem()


def _read_mem_available() -> float:
    """Free RAM incl. reclaimable cache; total where the system does not say."""
    if memory := platform.windows_memory():
        return round(memory[1] / 1024**3, 1)
    return _read_meminfo_field("MemAvailable:") or _read_meminfo()


def _read_meminfo_field(field: str) -> float | None:
    try:
        with open("/proc/meminfo", encoding="utf-8") as f:
            for line in f:
                if line.startswith(field):
                    kb = int(line.split()[1])
                    return round(kb / 1024 / 1024, 1)
    except FileNotFoundError:
        pass
    return None


def _read_sysctl_mem() -> float:
    try:
        result = subprocess.run(
            ["sysctl", "-n", "hw.memsize"],
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=5,
        )
        if result.returncode == 0:
            return round(int(result.stdout.strip()) / 1024**3, 1)
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass
    return 16.0


def _read_cpu_cores() -> int:
    try:
        return os.cpu_count() or 4
    except NotImplementedError:
        return 4


def _detect_nvidia_gpu() -> tuple[bool, list[float], list[float]]:
    """Return (present, vram_total_gb, vram_free_gb) per GPU."""
    binary = _nvidia_smi_path()
    if binary is None:
        return (False, [], [])
    try:
        result = subprocess.run(
            [
                binary,
                "--query-gpu=memory.total,memory.free",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
        )
        if result.returncode == 0:
            totals: list[float] = []
            frees: list[float] = []
            for line in result.stdout.strip().splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) < 2 or not parts[0]:
                    continue
                totals.append(round(int(parts[0]) / 1024, 1))
                frees.append(round(int(parts[1]) / 1024, 1))
            return (len(totals) > 0, totals, frees)
    except (FileNotFoundError, subprocess.TimeoutExpired, ValueError):
        pass
    return (False, [], [])


def _gpu_compute_cap() -> float | None:
    """GPU 0's compute capability, e.g. 8.6. Separate query: drivers older
    than 510 reject the field, and that must not hide the GPU itself."""
    return gpu_query("compute_cap")


def gpu_query(field: str) -> float | None:
    """A number `nvidia-smi` knows about GPU 0; None when it does not say."""
    return _ask_gpu(field)[0]


def _ask_gpu(field: str) -> tuple[float | None, bool]:
    """(the number, or None; whether it is certain that no NVIDIA GPU works)."""
    binary = _nvidia_smi_path()
    if binary is None:
        return None, True
    try:
        result = subprocess.run(
            [binary, f"--query-gpu={field}", "--format=csv,noheader"],
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
        )
        if result.returncode == 0:
            return float(result.stdout.strip().splitlines()[0]), False
        return None, result.returncode in _NO_GPU
    except (OSError, subprocess.TimeoutExpired, ValueError, IndexError):
        return None, False


@functools.cache
def cuda_capability() -> float | None:
    """GPU 0's compute capability; 0.0 when no NVIDIA GPU works here, and None
    when that cannot be told. Asked once, so one command has one answer."""
    cap, no_gpu = _ask_gpu("compute_cap")
    return 0.0 if no_gpu else cap


def detect() -> HardwareProfile:
    ram_gb = _read_meminfo()
    cpu_cores = _read_cpu_cores()
    has_nvidia, vram_total, vram_free = _detect_nvidia_gpu()
    return HardwareProfile(
        ram_gb=ram_gb,
        cpu_cores=cpu_cores,
        has_nvidia_gpu=has_nvidia,
        gpu_vram_gb=vram_total,
        gpu_vram_free_gb=vram_free,
        ram_available_gb=_read_mem_available(),
        gpu_compute_cap=_gpu_compute_cap() if has_nvidia else None,
    )

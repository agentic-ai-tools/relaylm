"""WSL2 detection, and the Windows calls the rest of RelayLM needs.

Stdlib-only. Safe to import from any layer.
"""

import os
import sys
from functools import lru_cache
from pathlib import Path

_PROC_VERSION = Path("/proc/version")
_RUN_WSL = Path("/run/WSL")


@lru_cache(maxsize=1)
def is_wsl2() -> bool:
    """Return True when running inside a WSL2 distro.

    WSL2 exposes /run/WSL (absent on WSL1). As a secondary signal we look for
    "microsoft" in /proc/version, which both WSL1 and WSL2 set — gated by
    WSL_INTEROP to exclude WSL1.
    """
    if _RUN_WSL.is_dir():
        return True
    if os.environ.get("WSL_INTEROP") and _proc_version_mentions_microsoft():
        return True
    return False


def wsl_distro_name() -> str | None:
    """Return the WSL distro name (e.g. "Ubuntu-22.04") if set."""
    name = os.environ.get("WSL_DISTRO_NAME")
    return name or None


def _proc_version_mentions_microsoft() -> bool:
    try:
        content = _PROC_VERSION.read_text(encoding="utf-8")
    except (FileNotFoundError, PermissionError, OSError):
        return False
    return "microsoft" in content.lower()


_BUS_NVME = 17  # STORAGE_BUS_TYPE


def disk_kind(bus: int | None, seeks: bool | None) -> str:
    """The kind of a disk from its bus type and whether seeking costs it time."""
    if bus == _BUS_NVME:
        return "nvme"
    if seeks is None:
        return "unknown"
    return "hdd" if seeks else "ssd"


if sys.platform == "win32":
    import ctypes
    import msvcrt
    import winreg
    from ctypes import wintypes

    _k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _k32.CreateFileW.restype = wintypes.HANDLE
    _k32.CreateFileW.argtypes = [
        wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID,
        wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE,
    ]  # fmt: skip
    _k32.CloseHandle.argtypes = [wintypes.HANDLE]
    _k32.DeviceIoControl.argtypes = [
        wintypes.HANDLE, wintypes.DWORD, wintypes.LPVOID, wintypes.DWORD,
        wintypes.LPVOID, wintypes.DWORD, wintypes.LPDWORD, wintypes.LPVOID,
    ]  # fmt: skip
    _INVALID_HANDLE = wintypes.HANDLE(-1).value
    _GENERIC_READ = 0x80000000
    _SHARE_ALL = 7
    _OPEN_EXISTING = 3
    _FILE_FLAG_NO_BUFFERING = 0x20000000
    _IOCTL_STORAGE_QUERY_PROPERTY = 0x002D1400
    _DEVICE_PROPERTY, _SEEK_PENALTY_PROPERTY = 0, 7
    _DRIVE_REMOTE = 4

    class _MemoryStatus(ctypes.Structure):
        _fields_ = [
            ("length", wintypes.DWORD),
            ("load", wintypes.DWORD),
            ("total", ctypes.c_uint64),
            ("available", ctypes.c_uint64),
            ("rest", ctypes.c_uint64 * 5),
        ]

    def windows_memory() -> tuple[int, int] | None:
        """(total, available) bytes of RAM; None when Windows does not say."""
        status = _MemoryStatus(length=ctypes.sizeof(_MemoryStatus))
        if not _k32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return None
        return status.total, status.available

    def windows_cpu_name() -> str | None:
        path = r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, path) as key:
                name = winreg.QueryValueEx(key, "ProcessorNameString")[0]
        except OSError:
            return None
        return str(name).strip() or None

    def _open(path: str, access: int, flags: int = 0) -> int:
        handle = _k32.CreateFileW(
            path, access, _SHARE_ALL, None, _OPEN_EXISTING, flags, None
        )
        if handle is None or handle == _INVALID_HANDLE:
            raise ctypes.WinError(ctypes.get_last_error())
        return int(handle)

    def open_unbuffered(path: Path) -> int:
        """A descriptor that reads `path` past the page cache. Its buffers,
        offsets and lengths must be whole sectors."""
        handle = _open(str(path), _GENERIC_READ, _FILE_FLAG_NO_BUFFERING)
        return msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY)

    def _disk_answers(volume: str) -> tuple[int | None, bool | None]:
        """(bus type, whether seeks cost time) of the disk under `volume`. No
        administrator rights: the handle asks for no access at all."""
        handle = _open(volume, 0)

        def ask(prop: int) -> bytes | None:
            query = (ctypes.c_uint32 * 3)(prop, 0, 0)
            out = ctypes.create_string_buffer(1024)
            size = wintypes.DWORD()
            done = _k32.DeviceIoControl(
                handle, _IOCTL_STORAGE_QUERY_PROPERTY, query, ctypes.sizeof(query),
                out, len(out), ctypes.byref(size), None,
            )  # fmt: skip
            return out.raw[: size.value] if done else None

        try:
            device, seek = ask(_DEVICE_PROPERTY), ask(_SEEK_PENALTY_PROPERTY)
        finally:
            _k32.CloseHandle(handle)
        # STORAGE_DEVICE_DESCRIPTOR.BusType; DEVICE_SEEK_PENALTY_DESCRIPTOR's flag.
        bus = int.from_bytes(device[28:32], "little") if device else None
        return bus, bool(seek[8]) if seek and len(seek) > 8 else None

    def windows_disk_kind(path: Path) -> str:
        """`network`, `nvme`, `ssd`, `hdd` or `unknown` for the disk of `path`."""
        try:
            full = os.path.realpath(path)
        except OSError:  # for example a network share that went away
            full = os.path.abspath(path)
        if full.startswith("\\\\") and not full.startswith("\\\\?\\"):
            return "network"
        root = ctypes.create_unicode_buffer(1024)
        volume = ctypes.create_unicode_buffer(64)
        if not _k32.GetVolumePathNameW(full, root, len(root)):
            return "unknown"
        if _k32.GetDriveTypeW(root) == _DRIVE_REMOTE:
            return "network"
        # By volume, not drive letter: a disk can be mounted in a folder.
        if not _k32.GetVolumeNameForVolumeMountPointW(root, volume, len(volume)):
            return "unknown"
        try:
            return disk_kind(*_disk_answers(volume.value.rstrip("\\")))
        except OSError:
            return "unknown"

else:

    def windows_memory() -> tuple[int, int] | None:
        return None

    def windows_cpu_name() -> str | None:
        return None

    def open_unbuffered(path: Path) -> int:
        raise OSError("Windows only")

    def windows_disk_kind(path: Path) -> str:
        return "unknown"

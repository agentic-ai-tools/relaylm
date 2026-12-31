"""Colibrì (github.com/JustVugg/colibri): out-of-core MoE engine, run as a
host process. On Windows `relaylm setup` installs its release; elsewhere RelayLM
finds an installed `coli`. Models must be on disk: it never downloads them."""

import contextlib
import hashlib
import ipaddress
import json
import math
import os
import re
import shutil
import socket
import subprocess
import sys
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from relaylm import engines, process
from relaylm.ami import artifacts
from relaylm.ami.analyzer import ModelArchitecture
from relaylm.ami.backends.base import (
    Capabilities,
    LaunchSpec,
    _json,
    answers,
    probe_tool_calls,
)
from relaylm.ami.endpoints import InferenceEndpoint, served_id
from relaylm.ami.planner import Plan
from relaylm.config.loader import CONFIG_DIR
from relaylm.container.runtime import host_name, host_url, network_gateway
from relaylm.container.vllm import NETWORK
from relaylm.hardware.detector import cuda_capability

# The oldest release whose `coli serve` flags this adapter follows (FS-006.3.21).
MIN_VERSION = (2, 4, 0)
INSTALL_COMMAND = (
    "git clone https://github.com/JustVugg/colibri && cd colibri && ./start-here.sh"
)
_RELEASES = "https://github.com/JustVugg/colibri/releases/download"
# Colibrì's own default is 8000, the port of RelayLM's vLLM/llama.cpp server.
COLIBRI_PORT = 8001
LOOPBACK = "127.0.0.1"
POLICIES = ("stream-experts", "ram-resident")
# config.json model_type values of the text models each tested release runs
# (its c/family_registry.py); coli picks its engine from this field. A release
# uses the row of the newest tested release not newer than it (FS-006.3.21).
MODEL_TYPES: dict[tuple[int, int, int], frozenset[str]] = {(2, 4, 0): frozenset({
    "glm5_next", "glm5_next_text", "glm_moe_dsa", "glm5_moe", "glm",
    "mistral_large4", "inkling_mm_model", "inkling", "inkling2", "inkling2_text",
    "inkling2_loop", "inkling2_loop_text", "kimi_k3", "kimi_linear", "kimi_k31",
    "olmoe", "qwen3_5_moe", "qwen3_5_moe_text", "qwen3_5", "qwen3_5_text",
    "qwen3_moe", "qwen3", "flint", "muse_spark", "lfm3", "lfm3_vl",
    "qwen4_exp", "qwen4_exp_text", "qwen4_moe", "qwen4_moe_text",
    "deepseek_v4", "deepseek_v41", "deepseek_v41_text", "mimo_v2",
})}  # fmt: skip
# `coli --version` prints `colibri <x.y.z>` (argparse, c/coli).
_VERSION = re.compile(r"colibri v?(\d+)\.(\d+)\.(\d+)\S*")
_READY_TIMEOUT_S = 600.0
_DOCTOR_TIMEOUT_S = 30.0
_CHECK_TIMEOUT_S = 30.0  # a virus scanner reads a new program before it starts
_IMPORT_TIMEOUT_S = 600.0
_BUILD_TIMEOUT_S = 1800.0
_STOP_WAIT_S = 10.0


def _dotted(version: tuple[int, int, int]) -> str:
    return ".".join(map(str, version))


def _archive(version: tuple[int, int, int], cuda: bool = False) -> str:
    """The URL of a release's Windows archive. The CUDA one holds only the CUDA
    engines and their DLLs, to unpack over the other."""
    tag = f"v{_dotted(version)}"
    variant = "-cuda" if cuda else ""
    return f"{_RELEASES}/{tag}/colibri-{tag}-windows-x86_64{variant}.zip"


# What `setup` installs on Windows: the newest release in MODEL_TYPES.
RELEASE = (2, 4, 0)
_PLAIN = engines.Archive(
    _archive(RELEASE),
    23516233,
    "7ca472458bb8770c10f3cc6aebda528a9af97e92fc5dcce2c547a831612a5bd0",
)
_CUDA = engines.Archive(
    _archive(RELEASE, cuda=True),
    93451261,
    "1bb0f3ace32143b065bd07184d8a32d958c401c075325916d49ba791053454b3",
)
_CUDA_MIN_CAP = 8.0  # RTX 30 series; what `coli_cuda.dll` runs on
# The launcher and the engines of the text models, in both archives.
_RELEASE_FILES = ("coli", "family_registry.py", "openai_server.py", *(
    f"{engine}.exe" for engine in (
        "colibri", "deepseek_v4", "deepseek_v41", "glm53", "inkling", "kimi_k3",
        "mimo", "olmoe", "qwen36", "qwen38",
    )
))  # fmt: skip
# Windows gives these exit codes to a program it could not run.
_CRASHED = 0xC0000000
_CRASHES = {
    0xC0000135: "a DLL it needs is missing",
    0xC000001D: "this CPU lacks an instruction it uses",
}
# Loads Colibrì's CUDA engine and starts the NVIDIA driver, or says why not.
_CUDA_CHECK = (
    "import ctypes, sys\n"
    "ctypes.WinDLL(sys.argv[1])\n"
    "error = ctypes.WinDLL('nvcuda.dll').cuInit(0)\n"
    "sys.exit(f'the NVIDIA driver gives error {error}' if error else 0)"
)


@dataclass(frozen=True)
class Installed:
    """A release that `setup` installed and that runs."""

    version: str
    no_cuda: str | None  # why it cannot use the GPU through CUDA


class UnusableError(RuntimeError):
    """The release is downloaded and unpacked, but does not work."""


def _release_folder(kind: str) -> Path:
    return engines.ENGINES / "colibri" / f"{_dotted(RELEASE)}-{kind}"


def _is_release(coli: Path | None) -> bool:
    """Whether `setup` installed this `coli`."""
    return coli in [_release_folder(kind) / "coli" for kind in ("cuda", "cpu")]


def _fitting() -> tuple[str, str]:
    """The kind of release that fits this machine's GPU, and why."""
    cap = cuda_capability()
    if cap is None:
        # The plain one runs anywhere; a CUDA one alone is no reason to download.
        there = [k for k in ("cpu", "cuda") if (_release_folder(k) / "coli").is_file()]
        return (there or ["cpu"])[0], "nvidia-smi does not say which GPU this is"
    if cap >= _CUDA_MIN_CAP:
        return "cuda", f"the GPU has compute capability {cap}"
    return "cpu", f"no NVIDIA GPU of compute capability {_CUDA_MIN_CAP} or higher found"


def _pick_release() -> tuple[Path | None, str]:
    """The `coli` that `setup` installed and that fits the GPU, and why that one.
    The plain release runs on any GPU, the CUDA one only where it fits."""
    if not any((_release_folder(k) / "coli").is_file() for k in ("cpu", "cuda")):
        return None, "none is installed"
    kind, why = _fitting()
    coli = _release_folder(kind) / "coli"
    if coli.is_file():
        return coli, why
    plain = _release_folder("cpu") / "coli"
    if plain.is_file():
        return plain, f"{why}, but `relaylm setup` installs the CUDA release for it"
    return None, why


def install_release(
    progress: Callable[[int, int, float], None] | None,
) -> Installed | None:
    """Install the Windows release that fits the GPU and check that it runs; None
    when it, or a Colibrì of the user's own, was there. RuntimeError when that
    fails, or when RelayLM cannot use the user's own; UnusableError when the installed
    release does not work."""
    from relaylm.config.loader import load_config

    config = load_config()
    if own := _own_coli(config)[0]:
        if why := ColibriBackend(config)._installed()[1]:
            raise RuntimeError(f"{why}. Or remove {own}, and setup installs its own.")
        return None
    kind, why = _fitting()
    target = _release_folder(kind)
    no_dll = kind == "cuda" and not (target / "coli_cuda.dll").is_file()
    if not _missing(target) and not no_dll:
        _check_release(target)
        return None
    # In this order: the CUDA engines replace the plain ones.
    # Few tries: nothing waits for it, and the next setup goes on from there.
    archives = (_PLAIN, _CUDA) if kind == "cuda" else (_PLAIN,)
    engines.install(archives, target, progress, tries=2)
    version = _check_release(target)
    return Installed(version, _no_cuda(target) if kind == "cuda" else why)


def _missing(folder: Path) -> list[str]:
    return [name for name in _RELEASE_FILES if not (folder / name).is_file()]


def _check_release(folder: Path) -> str:
    """The version of the release in `folder`; UnusableError when it does not work.
    `coli` is a Python script, so an engine is started too."""
    if missing := _missing(folder):
        raise UnusableError(
            f"{', '.join(missing)} is missing from {folder}. Antivirus software may "
            "have removed it: allow that folder, then run `relaylm setup`."
        )
    again = f"delete {folder} and run `relaylm setup`"
    coli = ColibriBackend({"ami": {"colibri": {"path": str(folder / "coli")}}})
    try:
        ran, why, output = coli._run_coli(_CHECK_TIMEOUT_S, "--version")
    except OSError as exc:
        ran, why, output = False, str(exc), ""
    if not ran:
        raise UnusableError(f"`coli --version` failed: {why}. To replace it, {again}.")
    coli._version_out = ((output.splitlines() or [""])[0],)  # not a second run
    version, problem = coli._installed()
    if problem:
        raise UnusableError(f"{problem}. To replace it, {again}.")
    if problem := _engine_problem(folder / "colibri.exe"):
        raise UnusableError(f"{problem}. If antivirus software blocks it, allow it; "
                       f"to replace it, {again}.")  # fmt: skip
    return _dotted(version)


def _engine_problem(engine: Path) -> str | None:
    """Why Windows cannot run `engine`. Without a model it ends at once, with an
    error of its own, which is fine here."""
    # Only these variables: SNAP, for one, would make it load a model.
    kept = (*engines._KEPT_ENV, "PATH")
    try:
        done = subprocess.run(
            [str(engine)],
            capture_output=True,
            stdin=subprocess.DEVNULL,
            env={k: os.environ[k] for k in kept if k in os.environ},
            timeout=_CHECK_TIMEOUT_S,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        if getattr(exc, "winerror", None) in engines._BLOCKED:
            return f"Windows application control does not allow {engine}"
        return f"{engine} did not run: {exc}"
    if done.returncode < _CRASHED:
        return None
    why = _CRASHES.get(done.returncode, "it crashed")
    return f"{engine} did not run: {why} (exit code 0x{done.returncode:08X})"


def _no_cuda(folder: Path) -> str | None:
    """Why the CUDA release in `folder` cannot use the GPU, or None."""
    dll = folder / "coli_cuda.dll"
    if not dll.is_file():
        return (
            f"{dll} is missing. Antivirus software may have removed it: allow that "
            "folder, then run `relaylm setup`"
        )
    try:  # in a process of its own, which a broken driver may take down
        works, why, _ = _run(
            [sys.executable, "-I", "-c", _CUDA_CHECK, str(dll)], _CHECK_TIMEOUT_S
        )
    except OSError as exc:
        works, why = False, str(exc)
    return None if works else f"{why}. Updating the NVIDIA driver may help"


def _run(cmd: list[str], timeout: float) -> tuple[bool, str, str]:
    """Run a command: (exited 0, its last line, all output)."""
    try:
        done = subprocess.run(
            cmd,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            stdin=subprocess.DEVNULL,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return False, f"no result after {timeout:.0f} s", ""
    output = done.stdout + done.stderr
    lines = output.strip().splitlines()
    why = lines[-1] if lines else f"exit code {done.returncode}"
    return done.returncode == 0, why, output


def install_help() -> str:
    """How to get Colibrì."""
    if sys.platform != "win32":
        return f"Install Colibrì with: {INSTALL_COMMAND}"
    if (_release_folder("cuda") / "coli").is_file():  # and yet not picked
        return (
            "The Colibrì installed here is the CUDA release, which this machine's "
            "GPU cannot use. `relaylm setup` installs the one that fits."
        )
    return "`relaylm setup` installs Colibrì."


def find_coli(config: Mapping[str, Any]) -> Path | None:
    return select(config)[0]


def select(config: Mapping[str, Any]) -> tuple[Path | None, str]:
    """The `coli` to use, and why: the user's own, then the release `setup`
    installed that fits the GPU."""
    own, why = _own_coli(config)
    return (own, why) if own else _pick_release()


def chosen(config: Mapping[str, Any]) -> str | None:
    """One line on which `coli` is used, and why; None without one."""
    coli, why = select(config)
    return f"Using Colibrì at {coli}: {why}." if coli else None


def _own_coli(config: Mapping[str, Any]) -> tuple[Path | None, str]:
    """`ami.colibri.path`, then PATH, then a clone in ~/colibri."""
    configured = ((config.get("ami") or {}).get("colibri") or {}).get("path")
    if configured:
        path = Path(os.path.expanduser(configured))
        if sys.platform == "win32" and path.is_dir():
            path /= "coli"  # an unpacked release
        if path.is_file():
            return _script(path), "ami.colibri.path names it"
    if found := shutil.which("coli"):
        return _script(Path(found)), "it is on PATH"
    cloned = Path.home() / "colibri" / "c" / "coli"
    return (cloned, "it is in ~/colibri") if cloned.is_file() else (None, "")


def _script(path: Path) -> Path:
    """The Python script beside a `coli.cmd`, which `cmd.exe` would run, reading
    `&` and `%` in a model's path as its own."""
    return path.with_suffix("") if path.suffix.lower() == ".cmd" else path


def _made_from(folder: Path, gguf: Path) -> bool:
    """Whether `coli import` made `folder` from `gguf`: `m.gguf` and a split
    `m-00001-of-00002.gguf` share a folder name."""
    try:
        config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        # Not gguf.json: `--mode copy` names its own copy there.
        source = Path(config["colibri_gguf"]["source"])
    except (OSError, ValueError, LookupError, TypeError):
        return False
    return source.resolve() == gguf.resolve()


def _model_type(model_dir: Path) -> str | None:
    try:
        config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        return str(config["model_type"]).lower()
    except (OSError, ValueError, KeyError, TypeError):
        return None


# The model types the qwen36 engine runs (c/family_registry.py, v2.4.0).
_QWEN36_TYPES = frozenset({
    "qwen3_5_moe", "qwen3_5_moe_text", "qwen3_5", "qwen3_5_text", "qwen3_moe",
    "qwen3", "flint", "muse_spark", "lfm3", "lfm3_vl",
})  # fmt: skip


def _format_reason(model_dir: Path, model_type: str) -> str | None:
    """Why the qwen36 engine refuses this folder at load, as its config check
    does (c/qwen36.c, v2.4.0); None for a folder a Colibrì tool wrote."""
    if model_type not in _QWEN36_TYPES or any(
        (model_dir / f).exists() for f in ("qwen36_meta.json", "gguf.json")
    ):
        return None
    try:
        config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None  # _model_type already refused it
    get = (" Get a GGUF of it and pass the file (RelayLM imports it), or convert "
           "it with Colibrì's converter.")  # fmt: skip
    if isinstance(config.get("quantization"), dict) or "mlx_export" in config:
        return f"{model_dir} is an MLX checkpoint, which Colibrì does not read.{get}"
    kinds = config.get("layer_types")
    native = isinstance(kinds, list) and kinds == [
        "full_attention" if i % 4 == 3 else "linear_attention"
        for i in range(len(kinds))
    ]
    if not native:
        return (
            f"{model_dir} is a {model_type} download as published, which "
            f"Colibrì reads only as a GGUF or after conversion.{get}"
        )
    return None


def _parse_version(line: str | None) -> tuple[int, int, int] | None:
    found = _VERSION.fullmatch((line or "").strip())
    return (int(found[1]), int(found[2]), int(found[3])) if found else None


def _download_hint(name: str) -> str:
    """The `hf download` command for a Hub name, or a plain hint for a path."""
    repo, quant = artifacts.hub_name(name)
    parts = repo.split("/")
    if len(parts) < 2 or name.startswith(("/", ".", "~")):
        return "Colibrì's `coli setup`"
    repo_id, file = "/".join(parts[:2]), "/".join(parts[2:])
    if file:
        if all_parts := artifacts.every_part(file):
            return f'hf download {repo_id} --include "{all_parts}"'
        return f"hf download {repo_id} {file}"
    if quant:
        return f'hf download {repo_id} --include "*{quant}*"'
    return f"hf download {repo_id}"


def _budget_args(plan: Plan) -> list[str]:
    """The plan's budgets, as `coli serve` and `coli doctor` both take them."""
    # Colibrì sizes its expert cache from the RAM budget.
    args = ["--ram", str(math.ceil(plan.tier_gb("ram"))), "--ctx", str(plan.context)]
    gpu = plan.tier_gb("gpu")
    return args + (["--gpu", "0", "--vram", f"{gpu:.1f}"] if gpu else ["--gpu", "none"])


def colibri_args(
    plan: Plan, model_dir: Path, port: int, host: str = LOOPBACK
) -> list[str]:
    """`coli serve` arguments for a plan; a list, never a shell string."""
    return [
        "serve", "--model", str(model_dir), "--host", host,
        "--port", str(port), *_budget_args(plan),
    ]  # fmt: skip


def _bindable(address: str) -> bool:
    """True when `address` is a private address of this host."""
    try:
        if not ipaddress.ip_address(address).is_private:
            return False
        with socket.socket() as s:
            s.bind((address, 0))
        return True
    except (OSError, ValueError):
        return False


def bind_host(config: Mapping[str, Any]) -> tuple[str, str | None]:
    """Where `coli serve` listens, and why the router cannot reach it, if so.

    A container router reaches the host on the gateway of RelayLM's own
    container network, never on a LAN address (FS-010.3.4)."""
    router = config.get("router") or {}
    runtime = config.get("container_runtime")
    if sys.platform == "win32":  # no gateway to bind; see `_router_url`
        return LOOPBACK, None
    if router.get("type") != "litellm" or config.get("install") == "native":
        return LOOPBACK, None
    gateway = network_gateway(runtime, NETWORK) if runtime else None
    if gateway and _bindable(gateway):
        return gateway, None
    return LOOPBACK, (
        f"this host cannot listen on the gateway of the {NETWORK} container "
        f"network ({gateway or 'none found'}); run `relaylm setup` first"
    )


def is_ours(pid: int) -> bool:
    """Whether `pid` is still a `coli serve`, and not a recycled pid."""
    try:
        raw = Path(f"/proc/{pid}/cmdline").read_bytes()
    except OSError:
        return False
    # `coli` is a Python script, so the command line is `python3 .../coli serve`.
    args = raw.decode(errors="replace").split("\0")
    return "serve" in args and any(Path(a).name == "coli" for a in args)


class ColibriBackend:
    name = "colibri"

    def __init__(
        self,
        config: Mapping[str, Any] | None = None,
        port: int = COLIBRI_PORT,
        model_dir: Path | None = None,
    ) -> None:
        if config is None:
            from relaylm.config.loader import load_config

            config = load_config()
        self.config = config
        self.coli = find_coli(config)
        self.port = port
        self.host = LOOPBACK
        self.unroutable: str | None = None  # why the router cannot reach it
        self._serving: tuple[str, int, float] | None = None  # model, context, size
        self._served: InferenceEndpoint | None = None
        named = model_dir or (config.get("ami") or {}).get("model_dir")
        self.roots = artifacts.search_roots(Path(named) if named else None)
        self._tool_calls = False
        self._proc: subprocess.Popen[bytes] | None = None
        self._started: int | None = None  # when it was created, on Windows
        self._version_out: tuple[str | None] | None = None  # read once
        self._warned = False
        self._failed_builds: dict[Path, str] = {}  # one try per model per run

    @property
    def _pid_file(self) -> Path:
        return CONFIG_DIR / "colibri.pid"

    @property
    def _args_file(self) -> Path:
        return CONFIG_DIR / "colibri.args.json"

    @property
    def _log(self) -> Path:
        return CONFIG_DIR / "colibri.log"

    def capabilities(self) -> Capabilities:
        return Capabilities(POLICIES, self._tool_calls, 0)

    def can_run(self, arch: ModelArchitecture, plan: Plan) -> str | None:
        if sys.platform not in ("linux", "win32"):  # how `stop` finds the server
            return "Colibrì runs on Linux, WSL2 and Windows only"
        if self.coli is None:
            return "coli was not found (set ami.colibri.path or install Colibrì)"
        if plan.policy not in POLICIES:
            return f"colibri does not run the {plan.policy} policy"
        return self._installed()[1] or self._model(arch.name)[1]

    @property
    def _cmd(self) -> list[str]:
        """How to run `coli`: a Python script, which Windows cannot start."""
        python = [sys.executable] if sys.platform == "win32" else []
        return [*python, str(self.coli)]

    def gpu_note(self, compute_cap: float | None) -> str | None:
        """What to unpack when a GPU could run Colibrì's CUDA engines and they
        are not there (FS-011.3.30)."""
        if (
            sys.platform != "win32"
            or self.coli is None
            or (compute_cap or 0) < _CUDA_MIN_CAP
            or (self.coli.parent / "coli_cuda.dll").exists()
        ):
            return None
        found, why = self._installed()
        if why:
            return None  # `can_run` reports it
        if _is_release(self.coli):
            return (
                "Colibrì runs without CUDA here. `relaylm setup` installs what it "
                "needs to use the GPU"
            )
        return (
            "Colibrì runs without CUDA here. To use the GPU, unpack "
            f"{_archive(found, cuda=True)} into {self.coli.parent}"
        )

    def _installed(self) -> tuple[tuple[int, int, int], str | None]:
        """The installed version, and why RelayLM cannot use it (FS-006.3.21)."""
        line = self._version_line()
        found = _parse_version(line)
        if found is None:
            got = repr(line[:80]) if line else "no output"
            return (0, 0, 0), (
                f"could not read Colibrì's version from `coli --version` (got {got})"
            )
        if found < MIN_VERSION:
            return found, (
                f"Colibrì {_dotted(found)} is older than {_dotted(MIN_VERSION)}, "
                "the oldest RelayLM supports; update it"
            )
        return found, None

    def _type_reason(self, model_type: str | None, name: str) -> str | None:
        """Why the installed release does not run this model type, or None."""
        found, why = self._installed()
        if why:
            return why
        row = max(v for v in MODEL_TYPES if v <= found)
        if model_type in MODEL_TYPES[row]:
            return None
        return (
            f"Colibrì {_dotted(found)} does not run model type {model_type!r} ({name})"
        )

    def chosen(self) -> str | None:
        """Which `coli` runs, and why that one (FS-011.3.52)."""
        return chosen(self.config)

    def version_warning(self) -> str | None:
        """Once per backend: the installed release is newer than any tested."""
        found = _parse_version(self._version_line())
        newest = max(MODEL_TYPES)
        if self._warned or found is None or found <= newest:
            return None
        self._warned = True
        return (
            f"Colibrì {_dotted(found)} is newer than {_dotted(newest)}, "
            "the newest release RelayLM has tested"
        )

    def _model(self, name: str) -> tuple[Path | None, str | None]:
        """(the folder, or a GGUF still to import, to run; why not)."""
        found, problem = artifacts.find_artifact(name, self.roots)
        if problem:
            if problem.endswith(artifacts.NAME_A_FILE):
                return None, problem
            if os.path.exists(os.path.expanduser(name)):
                return None, f"{problem}; restore its files or pass another copy"
            return None, (
                f"{problem}; an unfinished download resumes with "
                f"`{_download_hint(name)}`"
            )
        if found is None:
            return None, (
                f"no copy of {name} on this machine (looked in "
                f"{', '.join(map(str, self.roots))}); get it with "
                f"`{_download_hint(name)}`, or pass its folder or GGUF file"
            )
        if found.is_file():
            imported = next(
                (
                    d
                    for d in self._imports(found)
                    if artifacts.problem(d) is None and _made_from(d, found)
                ),
                None,
            )
            if imported is None:
                return found, None  # configure imports it
            found = imported
        if any(found.glob("pytorch_model*.bin")) and not (
            any(found.glob("*.safetensors")) or (found / "gguf.json").is_file()
        ):
            return None, (
                f"{found} has PyTorch .bin weights, which Colibrì does not read"
            )
        model_type = _model_type(found)
        if model_type is None:
            return None, f"{found} has no config.json with a model_type"
        if why := self._type_reason(model_type, name) or _format_reason(
            found, model_type
        ):
            return None, why
        return found, None

    def _imports(self, gguf: Path) -> tuple[Path, Path]:
        """Where `coli import` puts its folder by default, then where we do."""
        tag = hashlib.sha256(str(gguf.resolve()).encode()).hexdigest()[:8]
        stem = re.sub(r"(-00001-of-\d{5})?\.gguf$", "", gguf.name)  # as coli does
        return gguf.with_name(f"{stem}.colibri"), (
            CONFIG_DIR / "colibri" / f"{gguf.stem}-{tag}.colibri"
        )

    def _run_coli(self, timeout: float, *args: str) -> tuple[bool, str, str]:
        """Run a long `coli` command: (exited 0, its last line, all output)."""
        return _run([*self._cmd, *args], timeout)

    def _import(self, gguf: Path) -> Path:
        """`coli import` the GGUF into our folder; the weights stay in the GGUF."""
        out = self._imports(gguf)[1]
        out.parent.mkdir(parents=True, exist_ok=True)
        ok, why, _ = self._run_coli(
            _IMPORT_TIMEOUT_S, "import", str(gguf), "--out", str(out)
        )
        ok = ok and out.is_dir()
        if not ok:
            shutil.rmtree(out, ignore_errors=True)  # a partial import is ours
            raise RuntimeError(f"coli import of {gguf.name} failed: {why}")
        return out

    def configure(self, arch: ModelArchitecture, plan: Plan) -> LaunchSpec:
        if reason := self.can_run(arch, plan):
            raise ValueError(reason)
        model, why = self._model(arch.name)
        if model is None:  # removed since can_run looked
            raise ValueError(why)
        if model.is_file():
            model = self._import(model)
            # The import names the model type; refuse one Colibrì cannot run.
            if why := self._type_reason(_model_type(model), arch.name):
                raise ValueError(why)
        why, unbuilt = self._doctor(model, plan)
        if why:
            raise ValueError(f"Colibrì's doctor refuses {arch.name}: {why}")
        if unbuilt:
            self._build(model, arch.name)
        self.host, self.unroutable = bind_host(self.config)
        self._serving = (arch.name, plan.context, arch.total_params_b)
        args = colibri_args(plan, model, self.port, self.host)
        runtime = self.config.get("container_runtime")
        if sys.platform == "win32" and runtime:
            # It answers 403 to names it was not told, against DNS rebinding.
            args += ["--allowed-host", host_name(runtime)]
        return LaunchSpec([*self._cmd, *args], {}, self.port)

    def _doctor(self, model: Path, plan: Plan) -> tuple[str | None, bool]:
        """Why `coli doctor` says Colibrì cannot run the model's family (None
        when it passes or gives no verdict we can read, FS-006.3.22), and
        whether it says the family's engine is not built (FS-006.3.24)."""
        cmd = [*self._cmd, "doctor", "--json", "--model", str(model)]
        try:
            done = subprocess.run(
                [*cmd, *_budget_args(plan)],
                capture_output=True,
                encoding="utf-8",
                errors="replace",
                stdin=subprocess.DEVNULL,
                timeout=_DOCTOR_TIMEOUT_S,
                check=False,  # it exits 1 when any check fails, not only ours
            )
            report = json.loads(done.stdout)
            if report["schema_version"] != 1:
                return None, False
            status = {c["id"]: c for c in report["checks"]}
            unbuilt = status.get("engine.binary", {}).get("status") == "fail"
            family = status["model.family"]
            if family["status"] != "fail":
                return None, unbuilt
            return str(family.get("summary") or "unknown model family"), False
        except (OSError, subprocess.SubprocessError, ValueError, LookupError,
                TypeError, AttributeError):  # fmt: skip
            return None, False

    def _build(self, model: Path, name: str) -> None:
        """`coli build` the engine of the model's family (FS-006.3.24), its
        output in the server log."""
        if model in self._failed_builds:
            raise RuntimeError(self._failed_builds[model])
        if sys.platform == "win32" and self.coli is not None:
            folder = self.coli.parent
            if not (folder / "Makefile").exists():  # a release: nothing to build
                fix = f"unpack {_archive(self._installed()[0])} into it again"
                if _is_release(self.coli):
                    fix = "delete that folder and run `relaylm setup`"
                raise RuntimeError(
                    f"Colibrì's engine for {name} is missing from {folder}; {fix}"
                )
        # shortcut: plain `make`, so a CPU engine; build for CUDA when Colibrì's
        # own backend choice (coli setup --backend) is reachable without setup.
        print(f"Building Colibrì's engine for {name}, once; this takes minutes.")
        self._log.parent.mkdir(parents=True, exist_ok=True)
        with self._log.open("a", encoding="utf-8") as log:
            ok, why, output = self._run_coli(
                _BUILD_TIMEOUT_S, "build", "--model", str(model)
            )
            log.write(output)
        if not ok:
            why = f"coli build for {name} failed: {why} (full output in {self._log})"
            self._failed_builds[model] = why
            raise RuntimeError(why)

    def start(
        self,
        launch: LaunchSpec,
        on_tick: Callable[[str], None] | None = None,
        poll: float = 3.0,
    ) -> None:
        # An earlier server of ours would answer the health check in place of
        # the new one; a server we did not start keeps the port, so refuse.
        self.stop()
        if self.health():
            raise RuntimeError(f"port {self.port} is in use by another server")
        CONFIG_DIR.mkdir(parents=True, exist_ok=True)
        with self._log.open("ab") as log:
            env = {**os.environ, **launch.env}
            self._proc = process.start(launch.args, log, env)
        self._started = process.started_at(self._proc.pid)
        record = f"{self._proc.pid} {self._started or ''}".strip()
        self._pid_file.write_text(record, encoding="utf-8")
        self._args_file.write_text(json.dumps(launch.args), encoding="utf-8")
        deadline = time.monotonic() + _READY_TIMEOUT_S
        while time.monotonic() < deadline and self._proc.poll() is None:
            if self.health():
                self._tool_calls = probe_tool_calls(self.endpoint())
                self._register(self._proc.pid)
                return
            if on_tick is not None:
                on_tick(self._last_log_line())
            time.sleep(poll)
        last = self._last_log_line()
        self.stop()
        raise RuntimeError(f"coli did not start: {last or 'no output'}")

    def resume(self, was: InferenceEndpoint) -> InferenceEndpoint:
        """Start the server that served `was` again, with the arguments it had;
        its new record. RuntimeError when that fails."""
        try:
            args = json.loads(self._args_file.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise RuntimeError("its arguments were not saved") from exc
        self.host = urlsplit(was.host_url).hostname or LOOPBACK
        self._serving = None
        self.start(LaunchSpec(args, {}, self.port))
        pid = self._proc.pid if self._proc else None
        return replace(was, pid=pid, pid_started=self._started)

    def _register(self, pid: int) -> None:
        if self._serving is None:
            return
        name, context, params_b = self._serving
        url = self.endpoint()
        # Without a router now, a later one runs in a container: no loopback.
        routed = (self.config.get("router") or {}).get("type") == "litellm"
        router_url = url if routed and not self.unroutable else None
        runtime = self.config.get("container_runtime")
        if router_url and runtime and sys.platform == "win32":
            router_url, self.unroutable = host_url(runtime, self.port)
        self._served = InferenceEndpoint(
            self.name, name, served_id(url) or name, url, router_url,
            context, params_b, time.time(), pid, pid_started=self._started,
        )  # fmt: skip

    def served(self) -> InferenceEndpoint | None:
        return self._served

    def _last_log_line(self) -> str:
        try:
            lines = (
                self._log.read_text(encoding="utf-8", errors="replace")
                .strip()
                .splitlines()
            )
        except OSError:
            return ""
        return lines[-1] if lines else ""

    def health(self) -> bool:
        return answers(self.endpoint())

    def stop(self) -> None:
        """Stops the coli serve we started, and nothing else."""
        self._served = None
        try:
            record = self._pid_file.read_text(encoding="utf-8").split()
            pid, started = int(record[0]), int(record[1]) if record[1:] else None
        except (OSError, ValueError, IndexError):
            return
        if self._alive(pid, started):
            # coli's own stop also ends its engine, which a plain kill orphans.
            if self.coli is not None:
                with contextlib.suppress(OSError, subprocess.TimeoutExpired):
                    subprocess.run(
                        [*self._cmd, "stop", "--port", str(self.port)],
                        capture_output=True,
                        timeout=60,
                        check=False,
                    )
            for force in (False, True):
                if not self._wait_gone(pid, started):
                    process.end(pid, force)
            if not self._wait_gone(pid, started):
                raise RuntimeError(f"process {pid} did not end")
        if self._proc is not None:
            self._proc.wait(timeout=_STOP_WAIT_S)  # reap it
            self._proc = None
        self._pid_file.unlink(missing_ok=True)

    def _alive(self, pid: int, started: int | None) -> bool:
        if self._proc is not None and self._proc.pid == pid:
            return self._proc.poll() is None  # our child: this also reaps it
        if started is not None:
            return process.started_at(pid) == started
        return is_ours(pid)

    def _wait_gone(self, pid: int, started: int | None) -> bool:
        deadline = time.monotonic() + _STOP_WAIT_S
        while self._alive(pid, started) and time.monotonic() < deadline:
            time.sleep(0.2)
        return not self._alive(pid, started)

    def endpoint(self) -> str:
        return f"http://{self.host}:{self.port}/v1"

    def version(self, policy: str) -> str | None:
        """From `coli --version` ("colibri <version>") (FS-007.3.20)."""
        words = (self._version_line() or "").split()
        found = words[1] if len(words) > 1 else None
        return None if found in (None, "unknown") else found

    def _version_line(self) -> str | None:
        """The first line `coli --version` prints, read once; None on failure."""
        if self._version_out is None:
            self._version_out = (self._read_version(),)
        return self._version_out[0]

    def _read_version(self) -> str | None:
        if self.coli is None:
            return None
        try:
            done = subprocess.run(
                [*self._cmd, "--version"],
                capture_output=True,
                encoding="utf-8",
                errors="replace",
                timeout=5,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        if done.returncode != 0:
            return None
        return (done.stdout.splitlines() or [""])[0]

    def turn_profile(self) -> dict[str, Any] | None:
        """Colibrì's per-turn timings (`GET /profile`), or None (FS-007.3.16)."""
        try:
            doc = _json(f"http://{self.host}:{self.port}/profile", timeout=5)
        except (OSError, ValueError):
            return None
        return doc if isinstance(doc, dict) else None

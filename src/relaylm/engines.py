"""The model server and the router as Windows processes (FS-011).

`container/runtime.py` calls this module when the runtime is `PROCESS`, so the
code above it treats both modes alike. Here a container is a process, its id
names the pid and its creation time, and an image is a pinned release that is
downloaded into `engines` in the config directory.
"""

import functools
import hashlib
import json
import os
import random
import shutil
import socket
import subprocess
import time
import urllib.request
import zipfile
from collections.abc import Callable
from dataclasses import dataclass
from http.client import HTTPException
from pathlib import Path
from typing import Any

from relaylm import process
from relaylm.config.loader import CONFIG_DIR
from relaylm.hardware.detector import gpu_query
from relaylm.netproxy import proxy_env

PROCESS = "none"  # the runtime's name in `--runtime none`
ENGINES = CONFIG_DIR / "engines"
MODEL_SERVER, ROUTER = "llamacpp", "litellm"
LLAMACPP_BUILD = "b13043"
# The language models this build runs, from its src/llama-arch.cpp. Read them
# again when the pin moves.
LLAMACPP_ARCHITECTURES = frozenset(
    """
    afmoe apertus arcee arctic arwkv7 baichuan bailingmoe bailingmoe2
    bailingmoe3 beam bitnet bloom chameleon chatglm clef clef-omni clover_moe
    codeshell cogvlm cohere2 cohere2moe command-r dbrx deci deepseek deepseek2
    deepseek32 deepseek4 deepseek41 domynedge dots1 dots3note dream ergo
    ernie4_5 ernie4_5-moe exaone exaone-moe exaone4 falcon falcon-h1 flint gemma
    gemma2 gemma3 gemma3n gemma4 glm-dsa glm4 glm4moe glm5-next gpt-oss gpt2
    gptj gptneox granite granite_swa granitehybrid granitemoe graniteswitch grok
    grovemoe hrm_text hunyuan-dense hunyuan-moe hunyuan_vl hy_v3 hy_v4
    hy_v4_flash inkling2 inkling2_loop internlm2 jais jais2 jamba k2-horizon
    kimi-k3 kimi-k31 kimi-linear kolibri1 laguna lfm2 lfm2moe lfm3 limite llada
    llada-moe llama llama4 maincoder maion-coder mamba mamba2 maple mellum
    metis16 mimo2 minicpm minicpm3 minicpm5_moe minimax-01 minimax-m2 minimax-m3
    mistral-large4 mistral3 mistral4 mpt muse-glimmer muse-spark nanbeige
    nemotron nemotron_h nemotron_h_moe olmo olmo2 olmoe openelm orion
    pangu-embedded phi2 phi3 phimoe plamo plamo2 plamo3 plm qwen qwen2 qwen2moe
    qwen2vl qwen3 qwen35 qwen35moe qwen3moe qwen3next qwen3vl qwen3vlmoe
    qwen4exp raon1 refact ricursive rnd1 rwkv6 rwkv6qwen2 rwkv7 seed_oss
    sensenova_u1 smallthinker smollm3 spark2_5 stablelm starcoder starcoder2
    step35 t5 talkie vllm-decision2 xing4_0 xverse zaya1
    """.split()
)
_LLAMACPP_URL = "https://github.com/ggml-org/llama.cpp/releases/download/"
_MB = 1 << 20
_STOP_WAIT_S = 15.0
# CreateProcess errors of Smart App Control, WDAC and AppLocker.
_BLOCKED = (1260, 4551)
_LINUX_LINK = 0xA000001D  # IO_REPARSE_TAG_LX_SYMLINK
# All a server gets of this shell's variables, as in a container: others can
# change its settings (`LLAMA_ARG_*`) or hold secrets it does not need.
_KEPT_ENV = (
    "SYSTEMROOT", "SYSTEMDRIVE", "TEMP", "TMP", "USERPROFILE", "LOCALAPPDATA",
    "APPDATA", "PROGRAMDATA", "COMSPEC", "NUMBER_OF_PROCESSORS",
    "PROCESSOR_ARCHITECTURE",
)  # fmt: skip


@dataclass(frozen=True)
class Archive:
    url: str
    size: int
    sha256: str


def _llamacpp(name: str, size: int, sha256: str) -> Archive:
    return Archive(f"{_LLAMACPP_URL}{LLAMACPP_BUILD}/{name}", size, sha256)


# A build and, for a GPU, its CUDA runtime, so no CUDA toolkit is needed.
VARIANTS = {
    "cpu": (
        _llamacpp(
            f"llama-{LLAMACPP_BUILD}-bin-win-cpu-x64.zip",
            25633911,
            "cda6bd83045242f4d1490bc7ff7bf44720db61e71175d23a67c7a86cc5d57886",
        ),
    ),
    "cuda-12.4": (
        _llamacpp(
            f"llama-{LLAMACPP_BUILD}-bin-win-cuda-12.4-x64.zip",
            376353870,
            "a43b0335fbd77dcd1849db01d797c85069dd355114be7fc679371eab8f955cd3",
        ),
        _llamacpp(
            "cudart-llama-bin-win-cuda-12.4-x64.zip",
            391443627,
            "8c79a9b226de4b3cacfd1f83d24f962d0773be79f1e7b75c6af4ded7e32ae1d6",
        ),
    ),
    "cuda-13.5": (
        _llamacpp(
            f"llama-{LLAMACPP_BUILD}-bin-win-cuda-13.5-x64.zip",
            235212254,
            "93391c3da27e339f6a882453da2c00a21aee18ab0e82e672c3af387afde6b242",
        ),
        _llamacpp(
            "cudart-llama-bin-win-cuda-13.5-x64.zip",
            426314199,
            "c2bf4cc202bfbaaa7a0b75f5082457c3811326947bb216059b72839d844e9cba",
        ),
    ),
}


def variant(driver: float | None, compute_cap: float | None) -> str:
    """The CUDA build for an NVIDIA GPU: 13.5 needs a new driver and card."""
    new = (driver or 0) >= 580 and (compute_cap or 0) >= 7.5
    return "cuda-13.5" if new else "cuda-12.4"


@functools.cache
def _this_variant() -> str:
    return variant(gpu_query("driver_version"), gpu_query("compute_cap"))


def _is_router(image: str) -> bool:
    return "litellm" in image


def _folder(image: str) -> Path:
    """Where the release `image` stands for is installed: a folder of its own,
    so a running one is never overwritten."""
    if _is_router(image):
        return ENGINES / "litellm" / image.rsplit(":v", 1)[1]
    kind = _this_variant() if "cuda" in image else "cpu"
    return ENGINES / "llama.cpp" / f"{LLAMACPP_BUILD}-{kind}"


def _program(image: str) -> Path:
    if _is_router(image):
        return _folder(image) / "Scripts" / "litellm.exe"
    return _folder(image) / "llama-server.exe"


def version(image: str) -> str | None:
    """What identifies the installed release; None when it is not installed."""
    return _folder(image).name if _program(image).exists() else None


def ensure(image: str, progress: Callable[[int, int, float], None] | None) -> bool:
    """Install what `image` stands for; True when it was there. RuntimeError
    when that fails, with nothing half installed."""
    target = _folder(image)
    if _is_router(image):
        from relaylm.native import ensure_venv

        wanted = target.name
        if version(image) is None:
            print("Installing LiteLLM for Windows, once; this takes a minute or two.")
        try:
            return not ensure_venv(
                target, "litellm", f"litellm[proxy]=={wanted}", wanted
            )
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(
                f"Installing LiteLLM failed: {(exc.stderr or '').strip()}"
            ) from exc
    if _program(image).exists():
        return True
    archives = VARIANTS[target.name.removeprefix(f"{LLAMACPP_BUILD}-")]
    install(archives, target, progress)
    return False


def install(
    archives: tuple[Archive, ...],
    target: Path,
    progress: Callable[[int, int, float], None] | None = None,
    tries: int = 6,
) -> None:
    """Download, check and unpack `archives` into `target`, which appears only
    when it is complete; until then a release already there stays whole."""
    total = sum(a.size for a in archives) // _MB
    start = time.monotonic()
    before = 0

    def tell(done: int) -> None:
        if progress is not None:
            progress((before + done) // _MB, total, time.monotonic() - start)

    tell(0)  # before the first try, which can take long without internet
    downloads = target.parent / "download"
    downloads.mkdir(parents=True, exist_ok=True)
    files = []
    for archive in archives:
        file = downloads / archive.url.rsplit("/", 1)[1]
        download(archive, file, tell, tries)
        before += archive.size
        files.append(file)
    partial = target.with_name(target.name + ".partial")
    shutil.rmtree(partial, ignore_errors=True)
    try:
        for file in files:
            _unpack(file, partial)
        # Aside, not deleted: that would spare only the files of a running program.
        old = target.with_name(f"{target.name}.{time.time_ns()}.old")
        if target.exists():
            _rename(target, old)
        try:
            _rename(partial, target)
        except OSError:
            if old.exists():
                _rename(old, target)
            raise
    except (OSError, zipfile.BadZipFile) as exc:
        raise RuntimeError(f"Unpacking into {target} failed: {exc}") from exc
    finally:
        shutil.rmtree(partial, ignore_errors=True)
    # What a running program holds stays until the next install.
    for old in target.parent.glob(f"{target.name}.*.old"):
        shutil.rmtree(old, ignore_errors=True)
    shutil.rmtree(downloads, ignore_errors=True)


def download(
    archive: Archive,
    file: Path,
    tell: Callable[[int], None] = lambda done: None,
    tries: int = 6,
) -> None:
    """Get `archive`, going on where a broken download stopped; RuntimeError
    unless the file is exactly the pinned one."""
    problem = ""
    for attempt in range(tries):
        if attempt:
            time.sleep(min(2**attempt, 20) + random.random())
        have = file.stat().st_size if file.exists() else 0
        try:
            if have < archive.size:
                headers = {"Range": f"bytes={have}-"} if have else {}
                request = urllib.request.Request(archive.url, headers=headers)
                with urllib.request.urlopen(request, timeout=30) as reply:
                    resumed = reply.status == 206
                    have = have if resumed else 0
                    with file.open("ab" if resumed else "wb") as out:
                        while chunk := reply.read(_MB):
                            out.write(chunk)
                            have += len(chunk)
                            tell(have)
        except (OSError, HTTPException) as exc:
            problem = str(exc)
            continue
        if have < archive.size:
            problem = "the connection ended early"
            continue
        with file.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() == archive.sha256:
                return
        file.unlink()
        raise RuntimeError(
            f"{archive.url} is not the file RelayLM expects (its SHA-256 differs), "
            "so it was not used."
        )
    raise RuntimeError(f"Downloading {archive.url} failed: {problem}")


def _unpack(file: Path, target: Path) -> None:
    root = target.resolve()
    with zipfile.ZipFile(file) as archive:
        for name in archive.namelist():
            if ":" in name or not (root / name).resolve().is_relative_to(root):
                raise RuntimeError(f"{file.name} holds an unsafe path: {name}")
        archive.extractall(target)


def _rename(partial: Path, target: Path) -> None:
    for wait in (0.5, 1, 2, 4, 8):
        try:
            partial.rename(target)
            return
        except PermissionError:  # a virus scanner still reads the new files
            time.sleep(wait)
    partial.rename(target)


def _record(name: str) -> Path:
    return CONFIG_DIR / f"{name}.json"


def _log(name: str) -> Path:
    return CONFIG_DIR / f"{name}.log"


def _load(cid: str) -> dict[str, Any]:
    """What `run` recorded for `cid`; empty when that process was replaced."""
    try:
        record = json.loads(_record(cid.split("-")[0]).read_text(encoding="utf-8"))
        return record if record["id"] == cid else {}
    except (OSError, ValueError, LookupError, TypeError):
        return {}


def saved(cid: str) -> tuple[list[str], str]:
    """(arguments, signature) of `cid`, for `run` to start it again."""
    record = _load(cid)
    return [str(a) for a in record.get("args", [])], str(record.get("signature", ""))


def _clear_linux_links(cache: Path) -> None:
    """Remove the links a Linux container made in the model cache: Windows
    cannot open them. llama-server then uses the data they point to, without
    another download.

    shortcut: it asks Hugging Face which file that is, so the first start
    after a change of mode needs the internet; read the link's target if that
    matters."""
    for file in cache.glob("models--*/snapshots/**/*"):
        if getattr(file.lstat(), "st_reparse_tag", 0) == _LINUX_LINK:
            file.unlink()


def run(
    image: str, args: list[str], env: dict[str, str], signature: str
) -> subprocess.CompletedProcess[str]:
    """Start the server; like `docker run`, its id is the output."""
    name = ROUTER if _is_router(image) else MODEL_SERVER
    program = _program(image)
    root = os.environ["SYSTEMROOT"]
    kept = {k: os.environ[k] for k in _KEPT_ENV if k in os.environ}
    kept["PATH"] = f"{root}\\System32;{root}"
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    cmd = [str(program), *args]
    try:
        if cache := env.get("LLAMA_CACHE"):
            _clear_linux_links(Path(cache))
        with _log(name).open("wb") as log:
            # The config directory: LiteLLM loads a `.env` from where it runs.
            p = process.start(
                cmd, log, {**kept, **proxy_env(os.environ), **env}, cwd=CONFIG_DIR
            )
    except OSError as exc:
        why = str(exc)
        if getattr(exc, "winerror", None) in _BLOCKED:
            why = (
                f"Windows application control does not allow {program}. To run "
                "RelayLM's servers in containers instead, install Docker or "
                "Podman and run `relaylm setup --runtime docker` (or podman)."
            )
        return subprocess.CompletedProcess(cmd, 1, "", why)
    started = process.started_at(p.pid) or 0
    cid = f"{name}-{p.pid}-{started}"
    record = {"id": cid, "pid": p.pid, "started": started, "args": args,
              "signature": signature}  # fmt: skip
    _record(name).write_text(json.dumps(record, indent=2), encoding="utf-8")
    folder = _folder(image)
    # Not the other variant of this release: `fit` may use the CPU one.
    release = folder.name.split("-")[0]
    for other in folder.parent.iterdir():
        if other.name.split("-")[0] != release:
            shutil.rmtree(other, ignore_errors=True)
    return subprocess.CompletedProcess(cmd, 0, cid, "")


def status(cid: str) -> str:
    record = _load(cid)
    if not record:
        return "unknown"
    alive = record["started"] and process.started_at(record["pid"]) == record["started"]
    return "running" if alive else "exited"


def servers(router: bool) -> list[tuple[str, str, str]]:
    """(id, status, signature) of the router, or of the model server."""
    try:
        file = _record(ROUTER if router else MODEL_SERVER)
        record = json.loads(file.read_text(encoding="utf-8"))
        return [(record["id"], status(record["id"]), record["signature"])]
    except (OSError, ValueError, LookupError, TypeError):
        return []


def arguments(cid: str) -> list[str]:
    return [str(a) for a in _load(cid).get("args", [])]


def logs(cid: str, lines: int) -> str:
    try:
        text = log_file(cid).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    return "\n".join(text.splitlines()[-lines:])


def log_file(cid: str) -> Path:
    return _log(cid.split("-")[0])


def remove(cid: str) -> None:
    """End the server and all it started; RuntimeError when it is still there."""
    record = _load(cid)
    if status(cid) == "running":
        process.end(record["pid"], force=True)
        deadline = time.monotonic() + _STOP_WAIT_S
        while status(cid) == "running":
            if time.monotonic() > deadline:
                raise RuntimeError(f"process {record['pid']} did not end")
            time.sleep(0.1)
    if record:
        _record(cid.split("-")[0]).unlink(missing_ok=True)


def check_port(port: int) -> None:
    """RuntimeError when a program that is not our server listens on `port`:
    it would answer in place of the server we start."""
    ours = [*servers(router=True), *servers(router=False)]
    if any(s == "running" and str(port) in arguments(cid) for cid, s, _ in ours):
        return
    if _busy(port):
        free = next(p for p in range(port + 1, 65536) if not _busy(p))
        raise RuntimeError(
            f"port {port} is in use by another program, perhaps RelayLM in WSL2 "
            f"or Docker. Stop it, or pick another port: {free} is free "
            "(`relaylm setup --port` for the model, `--router-port` for the router)."
        )


def _busy(port: int) -> bool:
    with socket.socket() as s:
        s.settimeout(1)
        if s.connect_ex(("127.0.0.1", port)) == 0:
            return True
    with socket.socket() as s:
        if exclusive := getattr(socket, "SO_EXCLUSIVEADDRUSE", None):
            s.setsockopt(socket.SOL_SOCKET, exclusive, 1)
        try:
            s.bind(("127.0.0.1", port))
        except OSError:
            return True
    return False

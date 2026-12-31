import hashlib
import json
import os
import subprocess
import time
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from functools import cached_property
from pathlib import Path, PurePath
from typing import Any

from relaylm import netproxy
from relaylm.config.loader import load_config, owner_id
from relaylm.container.runtime import (
    CACHE_MOUNT,
    CONFIG_LABEL,
    MANAGED_LABEL,
    OWNER_LABEL,
    PullProgress,
    check_foreign,
    container_args,
    container_status,
    detect_runtime,
    ensure_image,
    ensure_network,
    gpu_help,
    host_user,
    list_managed_containers,
    own_cache,
    remove_container,
    run_container,
    stop_container,
    tail_logs,
)
from relaylm.engines import LLAMACPP_BUILD, PROCESS
from relaylm.httpcheck import http_ok
from relaylm.models.access import gated_help
from relaylm.models.registry import KV_CACHE, REGISTRY, ModelSpec, tool_parser
from relaylm.models.selector import MIN_CONTEXT_TOKENS, Backend

WaitTick = Callable[[float, str | None], None]
ConfirmFn = Callable[[str], bool]
_EXITED_STATUSES = {"exited", "dead"}
_STATUS_CHECK_EVERY = 3  # ticks

# Pinned: a new engine release must not change a setup. Raise them after a test.
VLLM_VERSION = "0.34.0"
VLLM_IMAGE = f"vllm/vllm-openai:v{VLLM_VERSION}"
LLAMACPP_IMAGE = f"ghcr.io/ggml-org/llama.cpp:server-{LLAMACPP_BUILD}"
LLAMACPP_CUDA_IMAGE = f"ghcr.io/ggml-org/llama.cpp:server-cuda-{LLAMACPP_BUILD}"
# Newer llama.cpp builds ignore --reasoning-budget 0 for Qwen3 (it reasons in
# plain text instead); this turns thinking off in the chat template. An env
# var, not --reasoning off, because older cached images reject that flag.
_LLAMACPP_ENV = {"LLAMA_ARG_REASONING": "off"}
LOCAL_PORT = 8000
CONTAINER_PORT = 8000

# The router reaches the model server by this alias on this network.
NETWORK = "relaylm"
VLLM_ALIAS = "relaylm-vllm"


# Tuning constants for auto-sized memory args.
# Low floor: the selector already guarantees the model fits in free VRAM, and
# asking vLLM for more than is free makes it refuse to start.
_UTIL_MIN = 0.05
_UTIL_MAX = 0.95
_UTIL_HEADROOM = 0.95  # use 95% of free / total ratio (never 100%)
_MAX_MODEL_LEN_CAP = 32768  # hard ceiling so we don't reserve absurd KV space
_DEFAULT_MAX_NUM_SEQS = 1
# Team mode: a dedicated server, so take vLLM's own default share of VRAM.
# Fixed rather than measured, so a re-run while vLLM holds the GPU renders
# the same args and doesn't restart it.
TEAM_GPU_UTIL = 0.90
# Expected live context per request; sets how many requests share the KV cache.
_TEAM_AVG_CONTEXT = 8192
_TEAM_SEQS_MIN = 8
_TEAM_SEQS_MAX = 256


_DOWNLOAD = (
    "import sys; from huggingface_hub import snapshot_download; "
    "snapshot_download(sys.argv[1], ignore_patterns=['*.gguf', '*.pth', 'original/*'])"
)
_DOWNLOAD_S = 6 * 3600.0


def server_port(config: Mapping[str, Any]) -> int:
    """The model server's port on this machine: the last setup's, else 8000."""
    return int((config.get("router") or {}).get("vllm_port", LOCAL_PORT))


def _tool_args(model_name: str) -> list[str]:
    # Coding agents always send tool definitions; vLLM rejects them unless a
    # tool-call parser for the model family is enabled.
    parser = tool_parser(model_name)
    if parser is None:
        return []
    return ["--enable-auto-tool-choice", "--tool-call-parser", parser]


@dataclass
class VLLMOverrides:
    """Power-user overrides for the auto-computed memory args."""

    gpu_memory_utilization: float | None = None
    max_model_len: int | None = None
    max_num_seqs: int | None = None
    # Team mode: size for many users across `tensor_parallel_size` GPUs.
    # None (not False/1) so single-user container signatures stay unchanged.
    team: bool | None = None
    tensor_parallel_size: int | None = None
    # llama.cpp settings that `relaylm optimize` tries; None: as setup runs it.
    kv_cache: str | None = None  # its type, such as "f16"
    ubatch: int | None = None
    threads: int | None = None
    # llama.cpp decides what goes on the GPU, for a model that does not fit.
    placed: bool | None = None
    # Its GGUF file, checked by RelayLM, as a path inside the model cache. None:
    # llama.cpp downloads the model's file by itself.
    model_file: str | None = None


@dataclass
class ResolvedVLLMArgs:
    """Result of `build_vllm_args` — the flags plus the inputs we used."""

    args: list[str]
    util: float
    max_model_len: int
    max_num_seqs: int
    weights_gb: float
    overhead_gb: float
    kv_budget_gb: float


def _gguf_file(args: list[str]) -> str | None:
    """The name of the GGUF file a llama.cpp server runs, from its arguments."""
    for flag in ("--hf-file", "-m"):
        if flag in args[:-1]:
            return PurePath(args[args.index(flag) + 1]).name
    return None


def _measured_gpu_gb() -> float | None:
    """What the server of `relaylm optimize` holds: llama.cpp chose what went on
    the GPU, so only the measurement tells."""
    config = load_config()
    measured = (config.get("optimized") or {}).get("measured") or {}
    kept: dict[str, Any] = next(iter(config.get("models") or []), {})  # after `--reset`
    return measured.get("peak_gpu_gb") or kept.get("gpu_gb")


def _clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def build_vllm_args(
    specs: list[ModelSpec],
    *,
    total_vram_gb: float,
    free_vram_gb: float,
    overrides: VLLMOverrides | None = None,
) -> ResolvedVLLMArgs:
    """Compute vLLM CLI flags from the selected model + measured VRAM.

    One vLLM process serves one model, so only specs[0] is used.
    """
    if not specs:
        raise ValueError("build_vllm_args requires at least one ModelSpec")
    overrides = overrides or VLLMOverrides()
    primary = specs[0]
    team = bool(overrides.team)
    tp = overrides.tensor_parallel_size or 1

    if overrides.gpu_memory_utilization is not None:
        util = float(overrides.gpu_memory_utilization)
    elif team:
        util = TEAM_GPU_UTIL
    elif total_vram_gb > 0:
        util = _clamp(
            (free_vram_gb / total_vram_gb) * _UTIL_HEADROOM, _UTIL_MIN, _UTIL_MAX
        )
    else:
        util = _UTIL_MIN
    util = round(util, 2)

    # total_vram_gb is per GPU; with tensor parallel every rank gets `util` of it.
    budget_gb = total_vram_gb * util * tp
    fixed_gb = primary.min_runtime_gb(0, tp)
    kv_budget_gb = max(0.0, budget_gb - fixed_gb)
    if overrides.max_model_len is not None:
        max_model_len = int(overrides.max_model_len)
    elif primary.kv_bytes_per_token > 0 and kv_budget_gb > 0:
        auto_len = int(kv_budget_gb * 1024**3 / primary.kv_bytes_per_token)
        max_model_len = min(auto_len, _MAX_MODEL_LEN_CAP)
        # Floor to a sensible minimum so we either succeed or fall back early.
        max_model_len = max(512, max_model_len)
    else:
        max_model_len = 2048

    if overrides.max_num_seqs is not None:
        max_num_seqs = int(overrides.max_num_seqs)
    elif team and primary.kv_bytes_per_token > 0:
        kv_tokens = kv_budget_gb * 1024**3 / primary.kv_bytes_per_token
        max_num_seqs = int(
            _clamp(kv_tokens // _TEAM_AVG_CONTEXT, _TEAM_SEQS_MIN, _TEAM_SEQS_MAX)
        )
    else:
        max_num_seqs = _DEFAULT_MAX_NUM_SEQS

    args: list[str] = ["--model", primary.name]
    args.extend(
        [
            "--gpu-memory-utilization",
            f"{util:.2f}",
            "--max-model-len",
            str(max_model_len),
            "--max-num-seqs",
            str(max_num_seqs),
        ]
    )
    if tp > 1:
        args.extend(["--tensor-parallel-size", str(tp)])
    args.extend(_tool_args(primary.name))
    return ResolvedVLLMArgs(
        args=args,
        util=util,
        max_model_len=max_model_len,
        max_num_seqs=max_num_seqs,
        weights_gb=primary.weights_gb,
        overhead_gb=fixed_gb - primary.weights_gb,
        kv_budget_gb=kv_budget_gb,
    )


def build_llamacpp_args(
    specs: list[ModelSpec],
    *,
    gpu: bool,
    overrides: VLLMOverrides | None = None,
    listen: tuple[str, int] = ("0.0.0.0", CONTAINER_PORT),
    cache: str = CACHE_MOUNT,
) -> ResolvedVLLMArgs:
    """llama-server flags for the selected model's GGUF build."""
    if not specs or specs[0].gguf is None:
        raise ValueError("build_llamacpp_args requires a ModelSpec with a GGUF build")
    primary = specs[0]
    overrides = overrides or VLLMOverrides()
    ctx = int(overrides.max_model_len or MIN_CONTEXT_TOKENS)
    kv_cache = overrides.kv_cache or KV_CACHE
    repo, file = primary.gguf_repo_file
    source = ["--hf-repo", repo, "--hf-file", file]
    if overrides.model_file:
        # The alias is the name it has otherwise, and keeps the path out of it.
        source = ["-m", f"{cache}/{overrides.model_file}", "--alias", repo]
    args = [
        *source,
        "--host", listen[0],
        "--port", str(listen[1]),
        "-c", str(ctx),
        # One slot: with more, llama-server splits the context between them.
        "-np", "1",
        # Chat template from the GGUF; needed for tool calls.
        "--jinja",
        # Qwen3 thinks before answering by default; far too slow on CPU.
        "--reasoning-budget", "0",
        # 8-bit KV cache: half the memory, so 8 GB cards fit 8B (011 plan).
        "-ctk", kv_cache,
        "-ctv", kv_cache,
    ]  # fmt: skip
    if overrides.ubatch:
        args += ["-ub", str(overrides.ubatch)]
    if overrides.threads:
        args += ["-t", str(overrides.threads)]
    if gpu and not overrides.placed:
        args += ["-ngl", "999"]  # every layer on the GPU
    return ResolvedVLLMArgs(
        args=args,
        util=0.0,
        max_model_len=ctx,
        max_num_seqs=1,
        weights_gb=primary.gguf_weights_gb,
        overhead_gb=primary.gguf_runtime_gb(0) - primary.gguf_weights_gb,
        kv_budget_gb=primary.gguf_kv_gb(ctx, kv_cache),
    )


def compute_config_signature(
    *,
    model_names: list[str],
    gpu: bool,
    port: int,
    image: str,
    extra_args: list[str],
) -> str:
    """Stable 12-char SHA1 over the runtime-relevant config.

    Excludes HF_TOKEN by design — token affects only downloads, and we
    don't want secrets in Docker labels.
    """
    payload = {
        "models": sorted(model_names),
        "gpu": bool(gpu),
        "port": int(port),
        "image": image,
        "extra_args": sorted(extra_args),
    }
    blob = json.dumps(payload, sort_keys=True).encode()
    return hashlib.sha1(blob, usedforsecurity=False).hexdigest()[:12]


def running_context(runtime: str) -> int | None:
    """Context window of our running model server, read from its arguments;
    None when it cannot be read."""
    try:
        containers = list_managed_containers(runtime)
    except RuntimeError:
        return None
    for cid, status, _ in containers:
        if status != "running":
            continue
        args = container_args(runtime, cid)
        for flag in ("-c", "--max-model-len"):  # llama.cpp, vLLM
            if flag in args:
                try:
                    return int(args[args.index(flag) + 1])
                except (IndexError, ValueError):
                    return None
    return None


@dataclass(frozen=True)
class ManagedContainer:
    id: str
    status: str
    signature: str


class VLLMManager:
    """Runs the local model server: vLLM or llama.cpp (`backend`)."""

    def __init__(
        self,
        runtime: str | None = None,
        port: int = LOCAL_PORT,
        backend: Backend = "vllm",
        gpu: bool = True,
    ):
        detected = runtime or detect_runtime()
        if detected is None:
            raise RuntimeError("No container runtime found (install Podman or Docker)")
        self.runtime: str = detected
        self.port = port
        self.backend: Backend = backend
        self.label = "vLLM" if backend == "vllm" else "llama.cpp"
        if backend == "vllm":
            self.image: str = VLLM_IMAGE
        else:
            self.image = LLAMACPP_CUDA_IMAGE if gpu else LLAMACPP_IMAGE
        # Containers of another install the user agreed to replace.
        self.replace: list[str] = []
        # Ends this install's servers of the other mode, once downloads are done.
        self.retire: Callable[[], None] | None = None
        # The name the router finds it by; None for a server that only tests.
        self.alias: str | None = VLLM_ALIAS

    @cached_property
    def user(self) -> str | None:
        """The `uid:gid` the container runs as; None for the image's root."""
        return host_user(self.runtime)

    def _backend_args(self, specs: list[ModelSpec], gpu: bool) -> list[str]:
        if self.backend == "llamacpp":
            # The env is in the signature so older containers get replaced.
            env = [f"{k}={v}" for k, v in _LLAMACPP_ENV.items()]
            return [*build_llamacpp_args(specs, gpu=gpu).args, *env]
        return _tool_args(specs[0].name)

    def _signature(
        self,
        specs: list[ModelSpec],
        gpu: bool,
        overrides: VLLMOverrides | None,
        *,
        as_root: bool = False,
    ) -> str:
        # Built from inputs only, never from flags derived from free VRAM:
        # free VRAM drops while our own container runs, which would make a
        # healthy container look stale on every re-run.
        given = asdict(overrides or VLLMOverrides())
        if self.backend == "llamacpp" and given["max_model_len"] == MIN_CONTEXT_TOKENS:
            given["max_model_len"] = None  # what llama.cpp gets anyway
        if not as_root:
            given["user"] = self.user  # None leaves older signatures as they are
        user_args = [f"{k}={v}" for k, v in given.items() if v is not None]
        return compute_config_signature(
            model_names=[s.name for s in specs],
            gpu=gpu,
            port=self.port,
            image=self.image,
            # The network is in the signature so containers from before it was
            # set at start (rootless Podman can't attach them later) get replaced.
            extra_args=[
                *user_args,
                *self._backend_args(specs, gpu),
                f"net={NETWORK}",
                *filter(None, [netproxy.signature(os.environ)]),
            ],
        )

    def ensure_image(self, on_progress: PullProgress | None = None) -> bool:
        """Pull the server image if missing; True when it was already there."""
        return ensure_image(self.runtime, self.image, on_progress)

    def download(self, model: str, hf_token: str | None) -> None:
        """Put vLLM's files of `model` into the cache, with the Hugging Face
        client of vLLM's own image. RuntimeError when that fails."""
        cache = Path.home() / ".cache" / "huggingface"
        env = self.environment(False, hf_token)
        cmd = [self.runtime, "run", "--rm", "-v", f"{cache}:{CACHE_MOUNT}"]
        if self.user:
            cmd += ["--user", self.user, "-e", "HOME=/tmp"]
        env = {**netproxy.proxy_env(os.environ), **env}
        for name in env:  # names only: values would show up in `ps`
            cmd += ["-e", name]
        cmd += ["--entrypoint", "python3", self.image, "-c", _DOWNLOAD, model]
        try:
            done = subprocess.run(
                cmd, env={**os.environ, **env}, timeout=_DOWNLOAD_S, check=False
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise RuntimeError(f"downloading {model} failed: {exc}") from exc
        if done.returncode != 0:
            raise RuntimeError(f"downloading {model} failed; see the output above")

    def environment(self, gpu: bool, hf_token: str | None) -> dict[str, str]:
        """The variables the server gets."""
        cache = Path.home() / ".cache" / "huggingface"
        inside = str(cache) if self.runtime == PROCESS else CACHE_MOUNT
        env = {"HF_HOME": inside}
        if gpu:
            # Make CUDA device 0 the same GPU as nvidia-smi index 0, which
            # is the one we sized for.
            env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        if hf_token:
            env["HF_TOKEN"] = hf_token
        if self.backend == "llamacpp":
            # Same host cache folder as vLLM, so no new mount to create.
            env["LLAMA_CACHE"] = f"{inside}/llama.cpp"
            env.update(_LLAMACPP_ENV)
            if gpu:
                # llama.cpp spreads layers over every visible GPU; we sized GPU 0.
                env["CUDA_VISIBLE_DEVICES"] = "0"
        return env

    def start_container(
        self,
        specs: list[ModelSpec],
        *,
        gpu: bool = False,
        total_vram_gb: float,
        free_vram_gb: float,
        overrides: VLLMOverrides | None = None,
        hf_token: str | None = None,
    ) -> tuple[str, ResolvedVLLMArgs]:
        """Launch the model server container (detached).

        Returns (container_id, resolved_args). `resolved_args` carries the
        memory breakdown the CLI may want to echo.
        """
        cache = Path.home() / ".cache" / "huggingface"
        env = self.environment(gpu, hf_token)
        if self.backend == "llamacpp":
            resolved = build_llamacpp_args(specs, gpu=gpu, overrides=overrides)
            if self.runtime == PROCESS:
                # Loopback: it has no key, and no container keeps the LAN out.
                resolved = build_llamacpp_args(
                    specs,
                    gpu=gpu,
                    overrides=overrides,
                    listen=("127.0.0.1", self.port),
                    cache=str(cache),
                )
                if gpu:
                    # Without the GPU it then ends, and does not run on the CPU.
                    resolved.args += ["-dev", "CUDA0"]
        else:
            resolved = build_vllm_args(
                specs,
                total_vram_gb=total_vram_gb,
                free_vram_gb=free_vram_gb,
                overrides=overrides,
            )
        labels = {
            MANAGED_LABEL: "true",
            CONFIG_LABEL: self._signature(specs, gpu, overrides),
            OWNER_LABEL: owner_id(),
        }

        # Joined at start: rootless Podman's default "pasta" network can't be
        # connected to another network after the container runs.
        ensure_network(self.runtime, NETWORK)
        if self.runtime != PROCESS:
            own_cache(self.runtime, self.image, self.user, cache)
        result = run_container(
            runtime=self.runtime,
            image=self.image,
            network=NETWORK,
            network_alias=self.alias,
            ports={self.port: CONTAINER_PORT},
            volumes=[f"{cache}:{CACHE_MOUNT}"],
            user=self.user,
            gpu=gpu,
            env=env,
            extra_args=resolved.args,
            labels=labels,
        )
        if result.returncode != 0:
            raise RuntimeError(
                f"Failed to start {self.label} container: {result.stderr.strip()}"
                + (gpu_help(self.runtime, result.stderr) if gpu else "")
            )
        container_id = (result.stdout or "").strip()
        return container_id, resolved

    def find_existing(self) -> list[ManagedContainer]:
        rows = list_managed_containers(self.runtime)
        return [ManagedContainer(id=i, status=s, signature=g) for i, s, g in rows]

    def serves_gguf(self) -> bool:
        """Whether our running server is llama.cpp."""
        return any(_gguf_file(args) for args in self._running_args())

    def serves_profile(self) -> bool:
        """Whether our running server is a llama.cpp `relaylm optimize` set up."""
        return any("-m" in args for args in self._running_args())

    def _running_args(self) -> list[list[str]]:
        ids = [c.id for c in self.find_existing() if c.status == "running"]
        return [container_args(self.runtime, cid) for cid in ids]

    def held_memory_gb(
        self, spec: ModelSpec | None, total_vram_gb: float
    ) -> float | None:
        """Memory our running server holds, ours to reuse when picking again; or
        that of the one in `replace`, whose model is known by its file.

        vLLM: its `--gpu-memory-utilization` share of VRAM. llama.cpp: the
        estimate for `spec` (the saved model) at the container's `-c`. None
        when nothing runs or the arguments can't be read.
        """
        running = [c.id for c in self.find_existing() if c.status == "running"]
        for cid in running or self.replace:
            args = container_args(self.runtime, cid)
            file = _gguf_file(args)
            if file and (not running or "-m" in args):
                known = (s.with_file(f) for s in REGISTRY for f in s.gguf_files)
                spec = next((s for s in known if s.gguf_repo_file[1] == file), None)
            try:
                if "--gpu-memory-utilization" in args:
                    i = args.index("--gpu-memory-utilization")
                    return float(args[i + 1]) * total_vram_gb
                if "-m" in args and total_vram_gb and "-ngl" not in args:
                    return _measured_gpu_gb()
                if file and spec and spec.gguf is not None:
                    cache = KV_CACHE
                    if "-ctk" in args:
                        cache = args[args.index("-ctk") + 1]
                    return spec.gguf_runtime_gb(int(args[args.index("-c") + 1]), cache)
            except (IndexError, ValueError, KeyError):
                return None
        return None

    def reconcile(
        self,
        specs: list[ModelSpec],
        *,
        gpu: bool = False,
        total_vram_gb: float,
        free_vram_gb: Callable[[], float],
        overrides: VLLMOverrides | None = None,
        hf_token: str | None = None,
        assume_yes: bool = False,
        confirm: ConfirmFn | None = None,
        on_pull_progress: PullProgress | None = None,
    ) -> tuple[str, bool, ResolvedVLLMArgs | None]:
        """Reuse a matching running container or stop+recreate.

        Returns (container_id, reused, resolved_args). On reuse, image
        pull and container creation are skipped and resolved_args is None.
        On recreate, old containers are removed first and `free_vram_gb()`
        is called after that, so their memory counts as free. Raises
        RuntimeError if the user declines a needed recreate.
        """
        desired_sig = self._signature(specs, gpu, overrides)
        existing = self.find_existing()
        if self.retire is None:
            check_foreign(self.runtime, self.port, models=True, agreed=self.replace)

        match = next(
            (
                c
                for c in existing
                if c.status == "running" and c.signature == desired_sig
            ),
            None,
        )
        if match is not None:
            for c in existing:
                if c.id != match.id:
                    self.shutdown(c.id)
            for cid in self.replace:
                self.shutdown(cid)
            return (match.id, True, None)

        running_mismatch = [
            c for c in existing if c.status == "running" and c.signature != desired_sig
        ]
        if running_mismatch and not assume_yes:
            old = self._signature(specs, gpu, overrides, as_root=True)
            why = (
                "The model server runs as root and makes your model cache root-owned.\n"
                if any(c.signature == old for c in running_mismatch)
                else ""
            )
            allowed = (
                confirm(
                    f"{why}Existing model server container has different config "
                    "(models / gpu / port / tuning). Recreate? [y/N]"
                )
                if confirm is not None
                else False
            )
            if not allowed:
                raise RuntimeError(
                    "Refusing to recreate running model server container without "
                    "confirmation. "
                    "Pass --yes, or stop the existing container manually."
                )

        # First, so a failed download leaves the old server running.
        self.ensure_image(on_progress=on_pull_progress)
        if self.retire is not None:
            self.retire()
            check_foreign(self.runtime, self.port, models=True, agreed=self.replace)
        for cid in [*(c.id for c in existing), *self.replace]:
            self.shutdown(cid)

        new_id, resolved = self.start_container(
            specs,
            gpu=gpu,
            total_vram_gb=total_vram_gb,
            free_vram_gb=free_vram_gb(),
            overrides=overrides,
            hf_token=hf_token,
        )
        return (new_id, False, resolved)

    def wait_until_ready(
        self,
        timeout: float = 900.0,
        poll_interval: float = 3.0,
        container_id: str | None = None,
        on_tick: WaitTick | None = None,
    ) -> bool:
        """Poll the router's /models endpoint until it responds with HTTP 200.

        Returns True once ready, False if the deadline is exceeded or the
        container exits during startup.
        """
        url = f"{self.endpoint_url}/models"
        start = time.monotonic()
        deadline = start + timeout
        tick = 0
        while time.monotonic() < deadline:
            if http_ok(url):
                return True

            elapsed = time.monotonic() - start
            last_log: str | None = None
            if container_id is not None:
                log_line = tail_logs(self.runtime, container_id, 1)
                last_log = log_line or None
            if on_tick is not None:
                on_tick(elapsed, last_log)

            if container_id is not None and tick % _STATUS_CHECK_EVERY == 0:
                status = container_status(self.runtime, container_id)
                if status in _EXITED_STATUSES:
                    return False

            tick += 1
            time.sleep(poll_interval)
        return False

    def shutdown(self, container_id: str) -> None:
        stop_container(self.runtime, container_id)
        remove_container(self.runtime, container_id)

    @property
    def endpoint_url(self) -> str:
        return f"http://127.0.0.1:{self.port}/v1"


# Phrases from real vLLM startup failures (vllm-openai v0.34).
_GATED_MARKERS = ("gated repo",)
_MEMORY_MARKERS = (
    "out of memory",
    "kv cache is needed",
    "free memory on device",
    "error in memory profiling",
)


def explain_startup_failure(logs: str, model_id: str, has_token: bool) -> str:
    """Turn the logs of a vLLM container that died on startup into advice."""
    lowered = logs.lower()
    if any(m in lowered for m in _GATED_MARKERS):
        return gated_help(model_id, has_token)
    if any(m in lowered for m in _MEMORY_MARKERS):
        return (
            f"'{model_id}' did not fit in free GPU memory. Close other programs "
            "using the GPU, or pick a smaller model with --models."
        )
    lines = [line for line in logs.splitlines() if line.strip()][-10:]
    if not lines:
        return "The container left no logs."
    return "Last log lines:\n" + "\n".join(lines)

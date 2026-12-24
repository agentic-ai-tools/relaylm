import hashlib
import json
import os
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from relaylm import netproxy
from relaylm.container.runtime import (
    PullProgress,
    container_args,
    container_status,
    detect_runtime,
    ensure_network,
    image_exists,
    list_managed_containers,
    pull_image,
    remove_container,
    run_container,
    stop_container,
    tail_logs,
)
from relaylm.models.access import gated_help
from relaylm.models.registry import ModelSpec, tool_parser
from relaylm.models.selector import MIN_CONTEXT_TOKENS, Backend

WaitTick = Callable[[float, str | None], None]
ConfirmFn = Callable[[str], bool]
_EXITED_STATUSES = {"exited", "dead"}
_STATUS_CHECK_EVERY = 3  # ticks

# Pinned: a new engine release must not change a setup. Raise them after a test.
VLLM_VERSION = "0.34.0"
VLLM_IMAGE = f"vllm/vllm-openai:v{VLLM_VERSION}"
_LLAMACPP_BUILD = "b13043"
LLAMACPP_IMAGE = f"ghcr.io/ggml-org/llama.cpp:server-{_LLAMACPP_BUILD}"
LLAMACPP_CUDA_IMAGE = f"ghcr.io/ggml-org/llama.cpp:server-cuda-{_LLAMACPP_BUILD}"
# Newer llama.cpp builds ignore --reasoning-budget 0 for Qwen3 (it reasons in
# plain text instead); this turns thinking off in the chat template. An env
# var, not --reasoning off, because older cached images reject that flag.
_LLAMACPP_ENV = {"LLAMA_ARG_REASONING": "off"}
LOCAL_PORT = 8000
CONTAINER_PORT = 8000

# The router reaches the model server by this alias on this network.
NETWORK = "relaylm"
VLLM_ALIAS = "relaylm-vllm"

MANAGED_LABEL = "relaylm.managed"
CONFIG_LABEL = "relaylm.config"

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
) -> ResolvedVLLMArgs:
    """llama-server flags for the selected model's GGUF build."""
    if not specs or specs[0].gguf is None:
        raise ValueError("build_llamacpp_args requires a ModelSpec with a GGUF build")
    primary = specs[0]
    overrides = overrides or VLLMOverrides()
    ctx = int(overrides.max_model_len or MIN_CONTEXT_TOKENS)
    repo, file = primary.gguf_repo_file
    args = [
        "--hf-repo", repo,
        "--hf-file", file,
        "--host", "0.0.0.0",
        "--port", str(CONTAINER_PORT),
        "-c", str(ctx),
        # One slot: with more, llama-server splits the context between them.
        "-np", "1",
        # Chat template from the GGUF; needed for tool calls.
        "--jinja",
        # Qwen3 thinks before answering by default; far too slow on CPU.
        "--reasoning-budget", "0",
        # 8-bit KV cache: half the memory, so 8 GB cards fit 8B (011 plan).
        "-ctk", "q8_0",
        "-ctv", "q8_0",
    ]  # fmt: skip
    if gpu:
        args += ["-ngl", "999"]  # every layer on the GPU
    return ResolvedVLLMArgs(
        args=args,
        util=0.0,
        max_model_len=ctx,
        max_num_seqs=1,
        weights_gb=primary.gguf_weights_gb,
        overhead_gb=primary.gguf_runtime_gb(0) - primary.gguf_weights_gb,
        kv_budget_gb=primary.gguf_kv_gb(ctx),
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
        self.container_id: str | None = None

    def _backend_args(self, specs: list[ModelSpec], gpu: bool) -> list[str]:
        if self.backend == "llamacpp":
            # The env is in the signature so older containers get replaced.
            env = [f"{k}={v}" for k, v in _LLAMACPP_ENV.items()]
            return [*build_llamacpp_args(specs, gpu=gpu).args, *env]
        return _tool_args(specs[0].name)

    def _signature(
        self, specs: list[ModelSpec], gpu: bool, overrides: VLLMOverrides | None
    ) -> str:
        # Built from inputs only, never from flags derived from free VRAM:
        # free VRAM drops while our own container runs, which would make a
        # healthy container look stale on every re-run.
        user = asdict(overrides or VLLMOverrides())
        if self.backend == "llamacpp" and user["max_model_len"] == MIN_CONTEXT_TOKENS:
            user["max_model_len"] = None  # what llama.cpp gets anyway
        user_args = [f"{k}={v}" for k, v in user.items() if v is not None]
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

    def image_exists(self) -> bool:
        return image_exists(self.runtime, self.image)

    def ensure_image(self, on_progress: PullProgress | None = None) -> bool:
        """Pull the server image if it's not already present.

        Returns True when the image was already cached (no pull performed),
        False when a pull was performed. Raises RuntimeError on pull failure.
        """
        if self.image_exists():
            return True
        rc = pull_image(self.runtime, self.image, progress=on_progress)
        if rc != 0:
            raise RuntimeError(
                f"Failed to pull {self.image} (exit code {rc}). "
                f"Try `{self.runtime} pull {self.image}` manually for details."
            )
        return False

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
        env = {"HF_HOME": "/root/.cache/huggingface"}
        if gpu:
            # Make CUDA device 0 the same GPU as nvidia-smi index 0, which
            # is the one we sized for.
            env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        if hf_token:
            env["HF_TOKEN"] = hf_token
        volume = f"{Path.home() / '.cache' / 'huggingface'}:/root/.cache/huggingface"
        if self.backend == "llamacpp":
            # Same host cache folder as vLLM, so no new mount to create.
            env["LLAMA_CACHE"] = "/root/.cache/huggingface/llama.cpp"
            env.update(_LLAMACPP_ENV)
            if gpu:
                # llama.cpp spreads layers over every visible GPU; we sized GPU 0.
                env["CUDA_VISIBLE_DEVICES"] = "0"
            resolved = build_llamacpp_args(specs, gpu=gpu, overrides=overrides)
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
        }

        # Joined at start: rootless Podman's default "pasta" network can't be
        # connected to another network after the container runs.
        ensure_network(self.runtime, NETWORK)
        result = run_container(
            runtime=self.runtime,
            image=self.image,
            network=NETWORK,
            network_alias=VLLM_ALIAS,
            ports={self.port: CONTAINER_PORT},
            volumes=[volume],
            gpu=gpu,
            env=env,
            extra_args=resolved.args,
            labels=labels,
        )
        if result.returncode != 0:
            raise RuntimeError(
                f"Failed to start {self.label} container: {result.stderr.strip()}"
            )
        container_id = (result.stdout or "").strip()
        self.container_id = container_id
        return container_id, resolved

    def find_existing(self) -> list[ManagedContainer]:
        rows = list_managed_containers(self.runtime)
        return [ManagedContainer(id=i, status=s, signature=g) for i, s, g in rows]

    def held_memory_gb(self, spec: ModelSpec, total_vram_gb: float) -> float | None:
        """Memory our running server holds, ours to reuse when picking again.

        vLLM: its `--gpu-memory-utilization` share of VRAM. llama.cpp: the
        estimate for `spec` (the saved model) at the container's `-c`. None
        when nothing runs or the arguments can't be read.
        """
        for c in self.find_existing():
            if c.status != "running":
                continue
            args = container_args(self.runtime, c.id)
            try:
                if "--gpu-memory-utilization" in args:
                    i = args.index("--gpu-memory-utilization")
                    return float(args[i + 1]) * total_vram_gb
                if "--hf-file" in args and spec.gguf is not None:
                    return spec.gguf_runtime_gb(int(args[args.index("-c") + 1]))
            except (IndexError, ValueError):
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
            self.container_id = match.id
            return (match.id, True, None)

        running_mismatch = [
            c for c in existing if c.status == "running" and c.signature != desired_sig
        ]
        if running_mismatch and not assume_yes:
            allowed = (
                confirm(
                    "Existing model server container has different config "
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
        for c in existing:
            self.shutdown(c.id)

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
            try:
                with urllib.request.urlopen(url, timeout=5) as resp:
                    if 200 <= resp.status < 300:
                        return True
            except (urllib.error.URLError, ConnectionError, OSError, TimeoutError):
                pass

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

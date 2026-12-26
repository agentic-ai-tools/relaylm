"""vLLM and llama.cpp, through the container code `relaylm setup` uses.

Same arguments and signature as setup, so a running container is reused."""

import functools
import os
import shutil
import time
from pathlib import Path

from relaylm.ami import artifacts
from relaylm.ami.analyzer import ModelArchitecture
from relaylm.ami.backends.base import Capabilities, LaunchSpec, answers
from relaylm.ami.endpoints import InferenceEndpoint, served_id
from relaylm.ami.planner import Plan
from relaylm.container.runtime import detect_runtime, image_id, runtime_limits
from relaylm.container.vllm import (
    _LLAMACPP_ENV,
    _MAX_MODEL_LEN_CAP,
    CONTAINER_PORT,
    LLAMACPP_CUDA_IMAGE,
    LLAMACPP_IMAGE,
    VLLM_ALIAS,
    VLLM_IMAGE,
    VLLMManager,
    VLLMOverrides,
    _tool_args,
    build_llamacpp_args,
    running_context,
    server_port,
)
from relaylm.engines import PROCESS
from relaylm.hardware.detector import detect
from relaylm.models.registry import REGISTRY, ModelSpec

_READY_TIMEOUT_S = 900.0


@functools.cache
def _runtime() -> str | None:
    # `podman info` can take its 10 s timeout: once per process, for both backends.
    # The one setup saved: the router can only reach containers of its own runtime.
    from relaylm.config.loader import load_config

    config = load_config()
    if config.get("install") == "process":
        return PROCESS
    return detect_runtime(prefer=config.get("container_runtime"))


@functools.cache
def _runtime_ram_gb() -> float | None:
    """The RAM the runtime's containers get, asked once like the runtime."""
    runtime = _runtime()
    return runtime_limits(runtime)[0] if runtime else None


class ContainerBackend:
    def __init__(self, name: str) -> None:
        from relaylm.config.loader import load_config

        self.name = name
        self.port = server_port(load_config())
        self.llamacpp = name == "llamacpp"
        self._manager: VLLMManager | None = None
        self._start: tuple[ModelSpec, bool, VLLMOverrides] | None = None
        self._created: str | None = None
        self._served: InferenceEndpoint | None = None
        self._versions: dict[str, str | None] = {}

    @property
    def runtime(self) -> str | None:
        return _runtime()

    def capabilities(self) -> Capabilities:
        if self.llamacpp:
            return Capabilities(("all-gpu", "ram-resident"), True, 32768)
        return Capabilities(("all-gpu",), True, _MAX_MODEL_LEN_CAP)

    def _spec(self, arch: ModelArchitecture) -> ModelSpec | None:
        for spec in REGISTRY:
            if self.llamacpp and spec.gguf:
                if arch.name in (spec.name, spec.gguf_name):
                    return spec
            elif not self.llamacpp and arch.name == spec.name:
                return spec
        return None

    def can_run(self, arch: ModelArchitecture, plan: Plan) -> str | None:
        if plan.policy not in self.capabilities().policies:
            return f"{self.name} does not run the {plan.policy} policy"
        if self._spec(arch) is None:
            return f"{self.name} runs registry models only"
        if self.runtime == PROCESS and not self.llamacpp:
            return "vLLM needs Docker or Podman on Windows"
        if self.runtime is None:
            if installed := next(
                (rt for rt in ("podman", "docker") if shutil.which(rt)), None
            ):
                return (
                    f"{installed} is installed but not running "
                    f"({installed} info failed)"
                )
            return "no container runtime (install Podman or Docker)"
        limit, need = _runtime_ram_gb(), plan.tier_gb("ram")
        if limit is not None and need > limit:
            return (
                f"{self.runtime} gives containers {limit:.0f} GB of RAM; "
                f"this plan needs {need:.0f} GB"
            )
        return self._download_problem(self._spec(arch))

    def _download_problem(self, spec: ModelSpec | None) -> str | None:
        """Why the server cannot download the model: too little free space in
        the cache the containers mount. None when cached (FS-006.3.20)."""
        if spec is None:
            return None
        cache = Path.home() / ".cache" / "huggingface"
        if self.llamacpp and spec.gguf:
            name, need = spec.gguf_name, spec.gguf_gb
        else:
            name, need = spec.name, spec.weights_gb
        if artifacts.local_artifact(name, [cache / "hub", cache / "llama.cpp"]):
            return None
        # The cache may not exist yet: the download creates it on its disk.
        existing = next(p for p in (cache, *cache.parents) if p.exists())
        free = shutil.disk_usage(existing).free / 1e9
        if free >= need:
            return None
        return (
            f"{self.name} must download {need:.0f} GB into ~/.cache/huggingface; "
            f"{free:.0f} GB is free"
        )

    def configure(self, arch: ModelArchitecture, plan: Plan) -> LaunchSpec:
        spec = self._spec(arch)
        runtime = self.runtime
        if spec is None or runtime is None:
            raise ValueError(self.can_run(arch, plan) or "cannot run")
        gpu = plan.policy == "all-gpu"
        self._manager = VLLMManager(
            runtime=runtime,
            port=self.port,
            backend="llamacpp" if self.llamacpp else "vllm",
            gpu=gpu,
        )
        if self.llamacpp:
            overrides = VLLMOverrides(max_model_len=plan.context)
            args = build_llamacpp_args([spec], gpu=gpu, overrides=overrides).args
            env = dict(_LLAMACPP_ENV)
        else:
            # vLLM sizes its context from free VRAM, as setup leaves it.
            overrides = VLLMOverrides()
            args, env = _tool_args(spec.name), {}
        self._start = (spec, gpu, overrides)
        signature = self._manager._signature([spec], gpu, overrides)
        return LaunchSpec(args, env, self.port, signature)

    def start(self, launch: LaunchSpec) -> None:
        if self._manager is None or self._start is None:
            raise RuntimeError("configure() first")
        spec, gpu, overrides = self._start
        # Never replace the server `relaylm setup` runs: agents depend on it.
        if any(
            c.status == "running" and c.signature != launch.signature
            for c in self._manager.find_existing()
        ):
            raise RuntimeError(
                f"a model server with another config runs on port {self.port} "
                "(from `relaylm setup`); stop it first"
            )
        hw = detect()
        total = hw.gpu_vram_gb[0] if hw.gpu_vram_gb else 0.0
        container_id, reused, _ = self._manager.reconcile(
            [spec],
            gpu=gpu,
            total_vram_gb=total,
            free_vram_gb=lambda: detect().primary_gpu_vram_free_gb,
            overrides=overrides,
            hf_token=os.environ.get("HF_TOKEN"),
        )
        # A reused container is setup's server: stop() must leave it running.
        self._created = None if reused else container_id
        if not self._manager.wait_until_ready(
            timeout=_READY_TIMEOUT_S, container_id=container_id
        ):
            raise RuntimeError(f"{self._manager.label} did not become ready")
        self._served = InferenceEndpoint(
            self.name,
            spec.name,
            served_id(self.endpoint()) or spec.name,
            self.endpoint(),
            self.endpoint()
            if self._manager.runtime == PROCESS
            else f"http://{VLLM_ALIAS}:{CONTAINER_PORT}/v1",  # the router's network
            running_context(self._manager.runtime),
            spec.params_b,
            time.time(),
            container_id=self._created,
            runtime=self._manager.runtime,
        )

    def served(self) -> InferenceEndpoint | None:
        return self._served

    def health(self) -> bool:
        return answers(self.endpoint())

    def stop(self) -> None:
        self._served = None
        if self._manager is not None and self._created:
            self._manager.shutdown(self._created)
            self._created = None

    def version(self, policy: str) -> str | None:
        """The local ID of the image `policy` runs (FS-007.3.20), inspected once."""
        if self.llamacpp:
            image = LLAMACPP_CUDA_IMAGE if policy == "all-gpu" else LLAMACPP_IMAGE
        else:
            image = VLLM_IMAGE
        if image not in self._versions:
            runtime = self.runtime
            self._versions[image] = image_id(runtime, image) if runtime else None
        return self._versions[image]

    def endpoint(self) -> str:
        return f"http://127.0.0.1:{self.port}/v1"

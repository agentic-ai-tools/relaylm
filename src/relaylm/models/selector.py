"""Memory-aware model selection.

Picks the backend (vLLM for big GPUs, llama.cpp otherwise), then the
largest registry entry that fits in free VRAM (or free RAM without a GPU)
at a usable minimum context, leaving a safety margin for measurement drift.
"""

from collections.abc import Callable
from typing import Any, Literal

from relaylm.config.loader import load_config
from relaylm.hardware.detector import HardwareProfile
from relaylm.models.registry import (
    REGISTRY,
    ModelSpec,
    find,
    heuristic_spec,
    load_spec,
    tool_parser,
)

# Cover for short-term VRAM fluctuations between measurement and launch.
SAFETY_MARGIN = 0.90
# Coding agents need this much: OpenCode's prompt and tools alone exceed 8k.
MIN_CONTEXT_TOKENS = 16384
# With no cloud provider to take long prompts, agents need more room to edit.
LOCAL_ONLY_CONTEXT_TOKENS = 32768
# Below this, coding agents often fail to call tools; a bigger context is no
# use with a model that small.
AGENT_MIN_PARAMS_B = 3.0
# Below this much VRAM on GPU 0, a 4-bit GGUF on llama.cpp gets a bigger model
# than vLLM's fp16 weights would.
VLLM_MIN_VRAM_GB = 24.0

# vLLM's awq_marlin kernels need Ampere (sm80) or newer.
MIN_AWQ_COMPUTE_CAP = 8.0
# Team mode: shared users get the full context the vLLM cap allows.
TEAM_MIN_CONTEXT_TOKENS = 32768


def tensor_parallel_size(hardware: HardwareProfile) -> int:
    """Largest power of two <= GPU count, up to 8: what TP head counts divide."""
    n = min(len(hardware.gpu_vram_gb), 8)
    tp = 1
    while tp * 2 <= n:
        tp *= 2
    return tp


def usable_free_vram_gb(hardware: HardwareProfile, tp: int = 1) -> float:
    """Free VRAM across the first `tp` GPUs; TP splits evenly, so the
    fullest GPU sets the limit."""
    free = hardware.gpu_vram_free_gb[:tp]
    return min(free) * tp if len(free) == tp else 0.0


Backend = Literal["vllm", "llamacpp"]


def pick_backend(hardware: HardwareProfile) -> Backend:
    # Total, not free, VRAM: the choice must not flip with what else is running.
    if hardware.has_nvidia_gpu and hardware.primary_gpu_vram_gb >= VLLM_MIN_VRAM_GB:
        return "vllm"
    return "llamacpp"


def select_model(
    hardware: HardwareProfile,
    *,
    backend: Backend = "vllm",
    min_context: int = MIN_CONTEXT_TOKENS,
    is_available: Callable[[ModelSpec], bool] = lambda _spec: True,
    tp: int = 1,
) -> ModelSpec | None:
    """Return the largest available registry model that fits, or None.

    Only models vLLM can make tool calls with qualify: agents need them.

    `is_available` is only asked about models that fit, so the (network)
    access check runs for as few models as possible.
    """
    if backend == "llamacpp":
        return _select_gguf(hardware, min_context, is_available)
    free_vram_gb = usable_free_vram_gb(hardware, tp)
    if free_vram_gb <= 0:
        return None

    budget_gb = free_vram_gb * SAFETY_MARGIN
    cap = hardware.gpu_compute_cap
    no_awq = cap is not None and cap < MIN_AWQ_COMPUTE_CAP
    # Bigger model first; at equal size, higher precision first.
    candidates = sorted(
        REGISTRY, key=lambda s: (s.params_b, s.bytes_per_param), reverse=True
    )
    for spec in candidates:
        if not spec.auto:
            continue
        if spec.min_ram_gb > hardware.ram_gb or tool_parser(spec.name) is None:
            continue
        if no_awq and spec.quant == "awq":
            continue
        if spec.min_runtime_gb(min_context, tp) <= budget_gb and is_available(spec):
            return spec
    return None


def _select_gguf(
    hardware: HardwareProfile,
    min_context: int,
    is_available: Callable[[ModelSpec], bool],
) -> ModelSpec | None:
    on_gpu = hardware.has_nvidia_gpu
    free_gb = hardware.primary_gpu_vram_free_gb if on_gpu else hardware.ram_available_gb
    budget_gb = free_gb * SAFETY_MARGIN
    candidates = sorted(REGISTRY, key=lambda s: s.params_b, reverse=True)
    for spec in candidates:
        if spec.gguf is None or not spec.auto:
            continue
        # shortcut: 1B params per logical core keeps CPU prompt reading
        # bearable; replace with a measured tokens/s probe if it misjudges.
        if not on_gpu and spec.params_b > hardware.cpu_cores:
            continue
        if spec.gguf_runtime_gb(min_context) <= budget_gb and is_available(spec):
            return spec
    return None


def _saved_spec(name: str) -> ModelSpec | None:
    """The model `relaylm optimize` found and saved, when it is `name`."""
    doc = load_config().get("optimized") or {}
    try:
        return load_spec(name, doc) if doc["model"] == name else None
    except (LookupError, TypeError, ValueError):
        return None


def resolve_specs(model_ids: list[str]) -> list[ModelSpec]:
    """Resolve user-supplied HF ids to ModelSpec, falling back to heuristic."""
    out: list[ModelSpec] = []
    for raw in model_ids:
        name = raw.strip()
        if not name:
            continue
        out.append(find(name) or _saved_spec(name) or heuristic_spec(name))
    return out


def spec_to_config_entry(spec: ModelSpec) -> dict[str, Any]:
    """Render a ModelSpec for storage in `~/.config/relaylm/config.yml`."""
    return {
        "name": spec.name,
        "source": "huggingface",
    }


def validate_models(model_ids: list[str]) -> list[str]:
    invalid: list[str] = []
    for model_id in model_ids:
        model_id = model_id.strip()
        if not model_id or "/" not in model_id:
            invalid.append(model_id)
    return invalid

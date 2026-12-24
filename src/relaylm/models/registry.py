"""Curated catalog of vLLM-compatible models with real architecture
parameters, used to right-size GPU memory at setup time.

Each entry's numbers come from the model's HF `config.json`. To add a
new model, look up `hidden_size`, `num_hidden_layers`,
`num_key_value_heads` x `head_dim` (as `kv_dim`), and the parameter count;
FP16 is the assumed dtype unless the upstream model ships in a different
precision.
"""

from dataclasses import dataclass

# Per-element byte sizes for common dtypes (weights and KV cache assume
# the same dtype unless the model card says otherwise).
_BYTES_PER_PARAM: dict[str, float] = {
    "fp32": 4.0,
    "fp16": 2.0,
    "bf16": 2.0,
    "int8": 1.0,
    "int4": 0.5,
}

# vLLM's CUDA context + framework overhead (per-process, model-agnostic).
_CUDA_CONTEXT_GB = 0.5
# Empirical activation/scratch overhead during a profile pass.
_ACTIVATION_OVERHEAD_FRACTION = 0.15
# llama.cpp compute buffers + CUDA context, on top of the GGUF file and KV
# cache, in GiB. Measured 0.2-0.6 on an RTX 3060 Ti (0.6B to 8B, 16k context).
_LLAMACPP_OVERHEAD_GB = 0.6


@dataclass(frozen=True)
class ModelSpec:
    """Architectural numbers needed to right-size vLLM at startup."""

    name: str
    params_b: float
    hidden_size: int
    num_layers: int
    dtype: str = "fp16"
    min_ram_gb: float = 8.0
    # llama.cpp build: "<repo>/<file>.gguf" and its size on Hugging Face
    # (decimal GB, as the site lists it).
    gguf: str | None = None
    gguf_gb: float = 0.0
    # KV heads x head_dim (smaller than hidden_size with grouped-query attention).
    kv_dim: int = 0
    # Pre-quantized vLLM weights ("awq"), with their measured size on disk:
    # AWQ keeps embeddings and the LM head in fp16, so params x 0.5 is too low.
    quant: str | None = None
    disk_gb: float | None = None

    @property
    def bytes_per_param(self) -> float:
        return _BYTES_PER_PARAM.get(self.dtype, 2.0)

    @property
    def weights_gb(self) -> float:
        if self.disk_gb is not None:
            return self.disk_gb
        return self.params_b * self.bytes_per_param

    @property
    def overhead_gb(self) -> float:
        return _CUDA_CONTEXT_GB + _ACTIVATION_OVERHEAD_FRACTION * self.weights_gb

    @property
    def kv_bytes_per_token(self) -> int:
        # Key + value in fp16: both servers keep the KV cache in fp16 even for
        # int4 weights. Grouped-query attention makes kv_dim < hidden_size.
        return 2 * (self.kv_dim or self.hidden_size) * self.num_layers * 2

    def min_runtime_gb(self, context_tokens: int = 2048, tp: int = 1) -> float:
        """VRAM summed over `tp` GPUs; each tensor-parallel rank has a CUDA context."""
        kv_gb = (self.kv_bytes_per_token * context_tokens) / 1024**3  # GiB, as VRAM
        return self.weights_gb + self.overhead_gb + _CUDA_CONTEXT_GB * (tp - 1) + kv_gb

    @property
    def gguf_repo_file(self) -> tuple[str, str]:
        repo, _, file = (self.gguf or "").rpartition("/")
        return repo, file

    @property
    def gguf_quant(self) -> str:
        # "Qwen3-4B-Q4_K_M.gguf" -> "Q4_K_M"
        return (self.gguf or "").removesuffix(".gguf").rsplit("-", 1)[-1]

    @property
    def gguf_name(self) -> str:
        """What fit calls the llama.cpp build: "<name> <quant>"."""
        return f"{self.name} {self.gguf_quant}"

    @property
    def gguf_weights_gb(self) -> float:
        # GiB, like the VRAM and RAM figures it is compared with.
        return self.gguf_gb * 1e9 / 1024**3

    def gguf_kv_gb(self, context_tokens: int) -> float:
        # llama.cpp runs with a q8_0 KV cache: 34 bytes per 32 values.
        return self.kv_bytes_per_token * 17 / 32 * context_tokens / 1024**3

    def gguf_runtime_gb(self, context_tokens: int) -> float:
        return (
            self.gguf_weights_gb
            + self.gguf_kv_gb(context_tokens)
            + _LLAMACPP_OVERHEAD_GB
        )


# Curated registry. Numbers verified against published HF config.json
# files. Entries are ordered roughly by size for readability; selection
# logic sorts by params_b descending.
REGISTRY: tuple[ModelSpec, ...] = (
    ModelSpec(
        name="Qwen/Qwen3-0.6B",
        params_b=0.6,
        hidden_size=1024,
        num_layers=28,
        min_ram_gb=4.0,
        gguf="Qwen/Qwen3-0.6B-GGUF/Qwen3-0.6B-Q8_0.gguf",
        gguf_gb=0.6,
        kv_dim=1024,
    ),
    ModelSpec(
        name="Qwen/Qwen3-1.7B",
        params_b=1.7,
        hidden_size=2048,
        num_layers=28,
        min_ram_gb=6.0,
        gguf="Qwen/Qwen3-1.7B-GGUF/Qwen3-1.7B-Q8_0.gguf",
        gguf_gb=1.71,
        kv_dim=1024,
    ),
    ModelSpec(
        name="Qwen/Qwen3-4B",
        params_b=4.0,
        hidden_size=2560,
        num_layers=36,
        min_ram_gb=8.0,
        gguf="Qwen/Qwen3-4B-GGUF/Qwen3-4B-Q4_K_M.gguf",
        gguf_gb=2.33,
        kv_dim=1024,
    ),
    ModelSpec(
        name="Qwen/Qwen3-8B",
        params_b=8.2,
        hidden_size=4096,
        num_layers=36,
        min_ram_gb=16.0,
        gguf="Qwen/Qwen3-8B-GGUF/Qwen3-8B-Q4_K_M.gguf",
        gguf_gb=4.68,
        kv_dim=1024,
    ),
    ModelSpec(
        name="Qwen/Qwen3-14B",
        params_b=14.8,
        hidden_size=5120,
        num_layers=40,
        min_ram_gb=28.0,
        gguf="Qwen/Qwen3-14B-GGUF/Qwen3-14B-Q4_K_M.gguf",
        gguf_gb=8.38,
        kv_dim=1024,
    ),
    ModelSpec(
        name="Qwen/Qwen3-4B-AWQ",
        params_b=4.0,
        hidden_size=2560,
        num_layers=36,
        dtype="int4",
        min_ram_gb=5.2,  # disk x 1.2 + 2: vLLM loads weights through RAM
        kv_dim=1024,
        quant="awq",
        disk_gb=2.67,
    ),
    ModelSpec(
        name="Qwen/Qwen3-8B-AWQ",
        params_b=8.2,
        hidden_size=4096,
        num_layers=36,
        dtype="int4",
        min_ram_gb=9.3,  # disk x 1.2 + 2: vLLM loads weights through RAM
        kv_dim=1024,
        quant="awq",
        disk_gb=6.1,
    ),
    ModelSpec(
        name="Qwen/Qwen3-14B-AWQ",
        params_b=14.8,
        hidden_size=5120,
        num_layers=40,
        dtype="int4",
        min_ram_gb=14.0,  # disk x 1.2 + 2: vLLM loads weights through RAM
        kv_dim=1024,
        quant="awq",
        disk_gb=9.98,
    ),
    # 64 attention heads, 8 KV heads: tensor parallel 1/2/4/8 all divide.
    # No GGUF build: these are for vLLM on big or multi-GPU servers.
    ModelSpec(
        name="Qwen/Qwen3-32B",
        params_b=32.8,
        hidden_size=5120,
        num_layers=64,
        min_ram_gb=66.0,
        kv_dim=1024,
    ),
    ModelSpec(
        name="Qwen/Qwen3-32B-AWQ",
        params_b=32.8,
        hidden_size=5120,
        num_layers=64,
        dtype="int4",
        min_ram_gb=25.2,  # disk x 1.2 + 2: vLLM loads weights through RAM
        kv_dim=1024,
        quant="awq",
        disk_gb=19.33,
    ),
    ModelSpec(
        name="mistralai/Mistral-7B-Instruct-v0.3",
        params_b=7.25,
        hidden_size=4096,
        num_layers=32,
        min_ram_gb=14.0,
        kv_dim=1024,
    ),
    ModelSpec(
        name="meta-llama/Llama-3.2-1B-Instruct",
        params_b=1.24,
        hidden_size=2048,
        num_layers=16,
        min_ram_gb=4.0,
        kv_dim=512,
    ),
    ModelSpec(
        name="meta-llama/Llama-3.2-3B-Instruct",
        params_b=3.21,
        hidden_size=3072,
        num_layers=28,
        min_ram_gb=8.0,
        kv_dim=1024,
    ),
    ModelSpec(
        name="google/gemma-3-1b-it",
        params_b=1.0,
        hidden_size=1152,
        num_layers=26,
        min_ram_gb=4.0,
        kv_dim=256,
    ),
    ModelSpec(
        name="google/gemma-3-4b-it",
        params_b=4.3,
        hidden_size=2560,
        num_layers=34,
        min_ram_gb=8.0,
        kv_dim=1024,
    ),
)

# vLLM tool-call parser per model family. Gemma 3 has none in vLLM, so it
# can't serve coding agents.
_TOOL_PARSERS = (
    ("Qwen/Qwen3", "hermes"),
    ("meta-llama/Llama-3", "llama3_json"),
    ("mistralai/", "mistral"),
)


def tool_parser(name: str) -> str | None:
    for prefix, parser in _TOOL_PARSERS:
        if name.startswith(prefix):
            return parser
    return None


def find(name: str) -> ModelSpec | None:
    """Return the registry entry whose `name` matches exactly."""
    for spec in REGISTRY:
        if spec.name == name:
            return spec
    return None


def heuristic_spec(name: str) -> ModelSpec:
    """Best-effort `ModelSpec` for a model not in the registry.

    Used when the user passes `--models <hf-id>` for an unknown model.
    Conservative defaults (assumes FP16, mid-range hidden/layer counts);
    `params_b` is estimated from a number embedded in the model name
    (e.g. "...-7B-..." → 7.0). Defaults to 1.0 if no hint is found.
    """
    params_b = _params_from_name(name)
    # Conservative hidden/layer guesses scale gently with size.
    if params_b < 2:
        hidden, layers = 2048, 24
    elif params_b < 5:
        hidden, layers = 3072, 28
    elif params_b < 10:
        hidden, layers = 4096, 32
    else:
        hidden, layers = 5120, 40
    return ModelSpec(
        name=name,
        params_b=params_b,
        hidden_size=hidden,
        num_layers=layers,
        kv_dim=1024,  # 8 KV heads x 128: every GQA family in the registry
        dtype="fp16",
        min_ram_gb=max(4.0, params_b * 2),
    )


def _params_from_name(name: str) -> float:
    # Find a substring like "7B", "0.6B", "13B" — common across HF ids.
    import re

    # Mixture of experts, "8x7B": every expert is loaded. Slightly over the
    # real count (shared layers), the safe side when sizing memory.
    if m := re.search(r"(\d+)x(\d+(?:\.\d+)?)\s*[Bb]\b", name):
        return int(m.group(1)) * float(m.group(2))
    if m := re.search(r"(\d+(?:\.\d+)?)\s*[Bb]\b", name):
        return float(m.group(1))
    return 1.0

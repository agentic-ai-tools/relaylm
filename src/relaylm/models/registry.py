"""Curated catalog of vLLM-compatible models with real architecture
parameters, used to right-size GPU memory at setup time.

Each entry's numbers come from the model's HF `config.json`. To add a
new model, look up `hidden_size`, `num_hidden_layers`,
`num_key_value_heads` x `head_dim` (as `kv_dim`), and the parameter count;
FP16 is the assumed dtype unless the upstream model ships in a different
precision.
"""

from collections.abc import Mapping
from dataclasses import astuple, dataclass, replace
from typing import Any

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
# cache, in GiB. Measured 0.1-0.3 on an RTX 3060 Ti (0.6B to 8B, 16k context).
_LLAMACPP_OVERHEAD_GB = 0.3
# Bytes per value of llama.cpp's KV cache types; q8_0 packs 32 values in 34.
_KV_BYTES = {"q8_0": 34 / 32, "f16": 2.0}
KV_CACHE = "q8_0"  # the one setup uses


@dataclass(frozen=True)
class GgufFile:
    """One GGUF file of a model, as Hugging Face lists it."""

    name: str
    size: int  # bytes
    sha256: str


@dataclass(frozen=True)
class Experts:
    """What a mixture of experts adds to a model's numbers."""

    count: int
    per_token: int
    params_b: float  # in all experts together
    max_context: int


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
    # Every GGUF file `relaylm optimize` may choose, smallest first; `gguf` is
    # the first. The commit is the one the sizes and hashes were read from.
    gguf_files: tuple[GgufFile, ...] = ()
    gguf_commit: str = ""
    # KV heads x head_dim (smaller than hidden_size with grouped-query attention).
    kv_dim: int = 0
    # Pre-quantized vLLM weights ("awq"), with their measured size on disk:
    # AWQ keeps embeddings and the LM head in fp16, so params x 0.5 is too low.
    quant: str | None = None
    disk_gb: float | None = None
    experts: Experts | None = None
    coding: bool = False  # made for coding
    # False: only for who asks for it by name, and for `relaylm optimize`.
    auto: bool = True

    def with_file(self, file: GgufFile) -> "ModelSpec":
        """This model, served from another of its GGUF files."""
        repo = self.gguf_repo_file[0]
        return replace(
            self, gguf=f"{repo}/{file.name}", gguf_gb=round(file.size / 1e9, 2)
        )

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

    def gguf_kv_gb(self, context_tokens: int, cache: str = KV_CACHE) -> float:
        values = self.kv_bytes_per_token / 2 * context_tokens  # that one is fp16
        return values * _KV_BYTES[cache] / 1024**3

    def gguf_runtime_gb(self, context_tokens: int, cache: str = KV_CACHE) -> float:
        return (
            self.gguf_weights_gb
            + self.gguf_kv_gb(context_tokens, cache)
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
        gguf_gb=0.64,
        gguf_commit="23749fefcc72300e3a2ad315e1317431b06b590a",
        gguf_files=(
            GgufFile(
                "Qwen3-0.6B-Q8_0.gguf",
                639_446_688,
                "9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031",
            ),
        ),
        kv_dim=1024,
    ),
    ModelSpec(
        name="Qwen/Qwen3-1.7B",
        params_b=1.7,
        hidden_size=2048,
        num_layers=28,
        min_ram_gb=6.0,
        gguf="Qwen/Qwen3-1.7B-GGUF/Qwen3-1.7B-Q8_0.gguf",
        gguf_gb=1.83,
        gguf_commit="90862c4b9d2787eaed51d12237eafdfe7c5f6077",
        gguf_files=(
            GgufFile(
                "Qwen3-1.7B-Q8_0.gguf",
                1_834_426_016,
                "061b54daade076b5d3362dac252678d17da8c68f07560be70818cace6590cb1a",
            ),
        ),
        kv_dim=1024,
    ),
    ModelSpec(
        name="Qwen/Qwen3-4B",
        params_b=4.0,
        hidden_size=2560,
        num_layers=36,
        min_ram_gb=8.0,
        gguf="Qwen/Qwen3-4B-GGUF/Qwen3-4B-Q4_K_M.gguf",
        gguf_gb=2.5,
        gguf_commit="bc640142c66e1fdd12af0bd68f40445458f3869b",
        gguf_files=(
            GgufFile(
                "Qwen3-4B-Q4_K_M.gguf",
                2_497_280_256,
                "7485fe6f11af29433bc51cab58009521f205840f5b4ae3a32fa7f92e8534fdf5",
            ),
            GgufFile(
                "Qwen3-4B-Q5_K_M.gguf",
                2_889_513_184,
                "aca596860e8cb40af6539e3f2ea40df305f42515deac56d49c08d39a02e6533f",
            ),
            GgufFile(
                "Qwen3-4B-Q6_K.gguf",
                3_306_260_704,
                "8a08533841623c2a689763b9318d8e27b3e052ad5b38015d4be4c04fa96f68a3",
            ),
            GgufFile(
                "Qwen3-4B-Q8_0.gguf",
                4_280_404_704,
                "8c2f07f26af9747e41988551106f149b03eb9b5cb6df636027b6bf6278473300",
            ),
        ),
        kv_dim=1024,
    ),
    ModelSpec(
        name="Qwen/Qwen3-8B",
        params_b=8.2,
        hidden_size=4096,
        num_layers=36,
        min_ram_gb=16.0,
        gguf="Qwen/Qwen3-8B-GGUF/Qwen3-8B-Q4_K_M.gguf",
        gguf_gb=5.03,
        gguf_commit="7c41481f57cb95916b40956ab2f0b139b296d974",
        gguf_files=(
            GgufFile(
                "Qwen3-8B-Q4_K_M.gguf",
                5_027_783_488,
                "d98cdcbd03e17ce47681435b5150e34c1417f50b5c0019dd560e4882c5745785",
            ),
            GgufFile(
                "Qwen3-8B-Q5_K_M.gguf",
                5_851_112_224,
                "068bae163faa96ad48032daf4e071a6a28fe67d8dcc95367609c2ff165e52738",
            ),
            GgufFile(
                "Qwen3-8B-Q6_K.gguf",
                6_725_899_040,
                "cb042ccd76795a8830d6be6bd4165245847cc68e41797b13bd61aed4c2cfbce6",
            ),
            GgufFile(
                "Qwen3-8B-Q8_0.gguf",
                8_709_518_112,
                "408b955510e196121c1c375201744783b5c9a43c7956d73fc78df54c66e883d6",
            ),
        ),
        kv_dim=1024,
    ),
    ModelSpec(
        name="Qwen/Qwen3-14B",
        params_b=14.8,
        hidden_size=5120,
        num_layers=40,
        min_ram_gb=28.0,
        gguf="Qwen/Qwen3-14B-GGUF/Qwen3-14B-Q4_K_M.gguf",
        gguf_gb=9.0,
        gguf_commit="530227a7d994db8eca5ab5ced2fb692b614357fd",
        gguf_files=(
            GgufFile(
                "Qwen3-14B-Q4_K_M.gguf",
                9_001_752_960,
                "500a8806e85ee9c83f3ae08420295592451379b4f8cf2d0f41c15dffeb6b81f0",
            ),
            GgufFile(
                "Qwen3-14B-Q5_K_M.gguf",
                10_514_569_568,
                "e7c9aba1129ca2936be9eca01419d9f86af40e08caa01230d5574b34d08e3e31",
            ),
            GgufFile(
                "Qwen3-14B-Q6_K.gguf",
                12_121_937_248,
                "ec1f1d1421d7636a23e17645cac6fda39ee4b5f1f11e42eb09238089705ef699",
            ),
            GgufFile(
                "Qwen3-14B-Q8_0.gguf",
                15_698_533_728,
                "a0dfe649137410b7d82f06a209240508e218f32f5b6fd81b69d6932160cfcd9d",
            ),
        ),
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
    # From unsloth, as Qwen publishes no GGUF of them (FS-013.3.36).
    ModelSpec(
        name="Qwen/Qwen3-Coder-30B-A3B-Instruct",
        params_b=30.532122624,
        hidden_size=2048,
        num_layers=48,
        dtype="bf16",
        min_ram_gb=62.0,
        gguf="unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF/Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf",
        gguf_gb=18.56,
        gguf_commit="b17cb02dd882d5b6ab62fc777ad2995f19668350",
        gguf_files=(
            GgufFile(
                "Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf",
                18_556_689_568,
                "fadc3e5f8d42bf7e894a785b05082e47daee4df26680389817e2093056f088ad",
            ),
            GgufFile(
                "Qwen3-Coder-30B-A3B-Instruct-Q5_K_M.gguf",
                21_725_584_544,
                "4b78837bbec5ee248e4a5642bf608b6793721af41b92589e40c8da0bce58b907",
            ),
            GgufFile(
                "Qwen3-Coder-30B-A3B-Instruct-Q6_K.gguf",
                25_092_535_456,
                "100b5121d09553fb1af3b873b21fb3ec3da5c306fc5cb09bd338c48e21b10875",
            ),
            GgufFile(
                "Qwen3-Coder-30B-A3B-Instruct-Q8_0.gguf",
                32_483_935_392,
                "4ff1cff607804037bf6d2168249c570baa4e1621292b159c0e06591e0d7c3066",
            ),
        ),
        kv_dim=512,
        experts=Experts(128, 8, 28.991029248, 262144),
        coding=True,
        auto=False,
    ),
    ModelSpec(
        name="Qwen/Qwen3-30B-A3B",
        params_b=30.532122624,
        hidden_size=2048,
        num_layers=48,
        dtype="bf16",
        min_ram_gb=62.0,
        gguf="unsloth/Qwen3-30B-A3B-GGUF/Qwen3-30B-A3B-Q4_K_M.gguf",
        gguf_gb=18.56,
        gguf_commit="d5b1d57bd0b504ac62ae6c725904e96ef228dc74",
        gguf_files=(
            GgufFile(
                "Qwen3-30B-A3B-Q4_K_M.gguf",
                18_556_686_912,
                "9f1a24700a339b09c06009b729b5c809e0b64c213b8af5b711b3dbdfd0c5ba48",
            ),
            GgufFile(
                "Qwen3-30B-A3B-Q5_K_M.gguf",
                21_725_581_888,
                "908d429c894da1c3acb40203de254ea6e7837da621323f56801068346bd8f4e1",
            ),
            GgufFile(
                "Qwen3-30B-A3B-Q6_K.gguf",
                25_092_532_800,
                "fe1523ba41af72ac07343c537bd55d7cd06ad88d8e8c1b044252d08e31f80cb2",
            ),
            GgufFile(
                "Qwen3-30B-A3B-Q8_0.gguf",
                32_483_932_736,
                "a68fe7343b0c64567bde18e9292f05e9dc47f6cc4afb2225acbe74c220ff022a",
            ),
        ),
        kv_dim=512,
        experts=Experts(128, 8, 28.991029248, 40960),
        auto=False,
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


def dump_spec(spec: ModelSpec) -> dict[str, Any]:
    """A model that is not in the registry, for config.yml (FS-013.3.30)."""
    moe = spec.experts
    return {
        "params_b": spec.params_b,
        "hidden_size": spec.hidden_size,
        "num_layers": spec.num_layers,
        "kv_dim": spec.kv_dim,
        **({"experts": list(astuple(moe))} if moe else {}),
    }


def load_spec(name: str, doc: Mapping[str, Any]) -> ModelSpec:
    """The model `optimize` saved as `doc`, with its one file. LookupError,
    TypeError or ValueError when that is not all there."""
    size, gguf = doc["spec"], doc["gguf"]
    moe = size.get("experts")
    file = GgufFile(str(gguf["file"]), int(gguf["size"]), str(gguf["sha256"]))
    spec = ModelSpec(
        name=name,
        params_b=float(size["params_b"]),
        hidden_size=int(size["hidden_size"]),
        num_layers=int(size["num_layers"]),
        kv_dim=int(size["kv_dim"]),
        gguf=f"{gguf['repo']}/{file.name}",
        gguf_files=(file,),
        gguf_commit=str(gguf["commit"]),
        experts=Experts(*moe) if moe else None,
        auto=False,
    )
    return spec.with_file(file)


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

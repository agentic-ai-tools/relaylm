"""Candidate models for `relaylm fit`: the registry plus out-of-core MoE models.

The MoE entries were made with `analyze()` from each model's Hub config (on
2026-12-17), so `fit` works offline. GGUF entries assume Q4_K_M at 4.85 bits
per weight, measured on unsloth's Qwen3-30B-A3B file.
"""

from dataclasses import replace

from relaylm.ami.analyzer import ModelArchitecture
from relaylm.models.registry import REGISTRY, ModelSpec


def _moe(
    name: str,
    total: float,
    active: float,
    resident: float,
    experts: int,
    per_token: int,
    shared: int,
    layers: int,
    hidden: int,
    kv_heads: int,
    head_dim: int,
    context: int,
    quant: tuple[str, float],
    weights_gb: float,
    kv_latent_dim: int = 0,
    dense_layers: int = 0,
) -> ModelArchitecture:
    return ModelArchitecture(
        name=name,
        is_moe=True,
        total_params_b=total,
        active_params_b=active,
        num_experts=experts,
        experts_per_token=per_token,
        shared_experts=shared,
        resident_params_b=resident,
        expert_params_b=round(total - resident, 1),
        num_layers=layers,
        hidden_size=hidden,
        num_kv_heads=kv_heads,
        head_dim=head_dim,
        max_context=context,
        quant=quant,
        weights_gb=weights_gb,
        approximate=False,
        kv_latent_dim=kv_latent_dim,
        moe_layers=layers - dense_layers,
    )


Q4 = ("Q4_K_M", 4.85)

OUT_OF_CORE: tuple[ModelArchitecture, ...] = (
    _moe("unsloth/Qwen3-30B-A3B-GGUF Q4_K_M", 30.5, 3.4, 1.5, 128, 8, 0,
         48, 2048, 4, 128, 40960, Q4, 18.5),
    _moe("openai/gpt-oss-120b", 116.8, 5.8, 2.2, 128, 4, 0,
         36, 2880, 8, 64, 131072, ("mxfp4", 4.25), 65.2),
    _moe("unsloth/Qwen3-235B-A22B-GGUF Q4_K_M", 235.1, 22.2, 8.0, 128, 8, 0,
         94, 4096, 4, 128, 40960, Q4, 142.5),
    _moe("unsloth/GLM-4.5-GGUF Q4_K_M", 352.8, 33.6, 16.8, 160, 8, 1,
         92, 5120, 8, 128, 131072, Q4, 213.9, dense_layers=3),
    _moe("unsloth/DeepSeek-V3-GGUF Q4_K_M", 672.1, 38.7, 18.2, 256, 8, 1,
         61, 7168, 128, 56, 163840, Q4, 407.5, kv_latent_dim=576,
         dense_layers=3),
)  # fmt: skip


def _registry(spec: ModelSpec) -> ModelArchitecture:
    arch = ModelArchitecture.from_spec(spec)
    if not spec.gguf:
        return arch
    # The GGUF build is what setup runs through llama.cpp without a big GPU.
    return replace(
        arch,
        name=f"{spec.name} {spec.gguf_quant}",
        quant=(spec.gguf_quant, spec.gguf_gb * 8 / spec.params_b),
        weights_gb=spec.gguf_gb,
    )


def candidates() -> list[ModelArchitecture]:
    return [_registry(s) for s in REGISTRY] + list(OUT_OF_CORE)

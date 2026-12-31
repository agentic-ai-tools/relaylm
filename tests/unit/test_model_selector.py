import pytest

from relaylm.hardware.detector import HardwareProfile
from relaylm.models.registry import REGISTRY, ModelSpec
from relaylm.models.registry import find as find_spec
from relaylm.models.selector import (
    Backend,
    pick_backend,
    resolve_specs,
    select_model,
    validate_models,
)


# FS-005.6.10: AMI leaves select_model and setup as they are; these tests
# and tests/unit/test_cli_setup.py pass unchanged.
def _hardware(
    *, free_vram: float, total_vram: float, ram: float = 32.0
) -> HardwareProfile:
    return HardwareProfile(
        ram_gb=ram,
        cpu_cores=8,
        has_nvidia_gpu=True,
        gpu_vram_gb=[total_vram],
        gpu_vram_free_gb=[free_vram],
    )


class TestSelectModel:
    def test_picks_largest_fitting_model_on_24gb_card(self) -> None:
        hp = _hardware(free_vram=22.0, total_vram=24.0, ram=64.0)
        chosen = select_model(hp)
        assert chosen is not None
        # Should pick something in the 7-14B range, not a 0.6B.
        assert chosen.params_b >= 4.0

    def test_picks_small_model_on_8gb_card_with_6gb_free(self) -> None:
        hp = _hardware(free_vram=6.7, total_vram=8.0)
        chosen = select_model(hp)
        assert chosen is not None
        # 14B and 7B don't fit in 6.7 * 0.9 = 6 GB budget.
        assert chosen.params_b < 5.0

    def test_skips_unavailable_models(self) -> None:
        hp = _hardware(free_vram=22.0, total_vram=24.0, ram=64.0)
        best = select_model(hp)
        assert best is not None
        fallback = select_model(hp, is_available=lambda s: s.name != best.name)
        assert fallback is not None
        assert fallback.name != best.name
        assert fallback.params_b <= best.params_b

    def test_skips_models_without_tool_calling(self) -> None:
        # 8 GB card shared with another app: gemma-3-1b fits but can't call tools.
        # Llama-3.2-1B (gated) is unavailable, so gemma-3-1b is the biggest fit.
        hp = _hardware(free_vram=4.9, total_vram=8.0, ram=32.0)
        chosen = select_model(hp, is_available=lambda s: "llama" not in s.name)
        assert chosen is not None and chosen.name == "Qwen/Qwen3-0.6B"

    def test_returns_none_when_no_gpu(self) -> None:
        hp = HardwareProfile(ram_gb=16.0, cpu_cores=8)
        assert select_model(hp) is None

    def test_returns_none_when_vram_too_tight(self) -> None:
        hp = _hardware(free_vram=1.0, total_vram=2.0, ram=8.0)
        # Even Qwen3-0.6B needs ~2 GB runtime; 1.0 * 0.9 = 0.9 budget.
        assert select_model(hp) is None

    def test_skips_models_violating_ram_minimum(self) -> None:
        # Plenty of VRAM but tiny RAM → only small-RAM models qualify.
        hp = _hardware(free_vram=24.0, total_vram=24.0, ram=4.0)
        chosen = select_model(hp)
        assert chosen is not None
        assert chosen.min_ram_gb <= 4.0


class TestResolveSpecs:
    def test_resolves_known_name_from_registry(self) -> None:
        out = resolve_specs(["Qwen/Qwen3-0.6B"])
        assert len(out) == 1
        # Same identity as the registry entry.
        assert out[0] in REGISTRY

    def test_falls_back_to_heuristic_for_unknown_name(self) -> None:
        out = resolve_specs(["someone/UnknownModel-7B"])
        assert len(out) == 1
        spec = out[0]
        assert isinstance(spec, ModelSpec)
        assert spec.params_b == 7.0  # parsed from "7B"

    def test_skips_empty_entries(self) -> None:
        out = resolve_specs(["", "  ", "Qwen/Qwen3-0.6B"])
        assert len(out) == 1
        assert out[0].name == "Qwen/Qwen3-0.6B"


class TestValidateModels:
    def test_valid_models_pass(self) -> None:
        assert validate_models(["Qwen/Qwen3-0.6B", "mistralai/Mistral-7B"]) == []

    def test_invalid_models_are_reported(self) -> None:
        invalid = validate_models(["not-a-model", "also-bad", "", "Qwen/Qwen3-0.6B"])
        assert "not-a-model" in invalid
        assert "also-bad" in invalid
        assert "" in invalid
        assert "Qwen/Qwen3-0.6B" not in invalid

    def test_empty_model_list(self) -> None:
        assert validate_models([]) == []


def _cpu(*, available: float, cores: int = 4) -> HardwareProfile:
    return HardwareProfile(ram_gb=14.0, cpu_cores=cores, ram_available_gb=available)


class TestPickBackend:
    def test_no_gpu_uses_llamacpp(self) -> None:
        assert pick_backend(_cpu(available=9.0)) == "llamacpp"

    def test_threshold_is_24gb_of_total_vram(self) -> None:
        assert pick_backend(_hardware(free_vram=7.0, total_vram=8.0)) == "llamacpp"
        assert pick_backend(_hardware(free_vram=2.0, total_vram=23.9)) == "llamacpp"
        assert pick_backend(_hardware(free_vram=2.0, total_vram=24.0)) == "vllm"


class TestSelectGguf:
    def test_laptop_gets_4b(self) -> None:
        # i7-7600U: 4 logical cores, ~9 GB free.
        chosen = select_model(_cpu(available=9.0), backend="llamacpp")
        assert chosen is not None and chosen.name == "Qwen/Qwen3-4B"

    def test_two_cores_cap_at_1_7b(self) -> None:
        chosen = select_model(_cpu(available=9.0, cores=2), backend="llamacpp")
        assert chosen is not None and chosen.name == "Qwen/Qwen3-1.7B"

    def test_none_when_ram_too_small(self) -> None:
        assert select_model(_cpu(available=1.0), backend="llamacpp") is None

    def test_gpu_uses_free_vram_without_core_cap(self) -> None:
        hp16 = _hardware(free_vram=16.0, total_vram=16.0)
        hp8 = _hardware(free_vram=6.7, total_vram=8.0)
        chosen16 = select_model(hp16, backend="llamacpp")
        chosen8 = select_model(hp8, backend="llamacpp")
        assert chosen16 is not None and chosen16.name == "Qwen/Qwen3-14B"
        assert chosen8 is not None and chosen8.name == "Qwen/Qwen3-4B"

    def test_8b_on_8gb_card_with_idle_desktop(self) -> None:
        # RTX 3060 Ti with ~1.1 GB used by the desktop (q8_0 KV cache).
        hp = _hardware(free_vram=6.9, total_vram=8.0)
        chosen = select_model(hp, backend="llamacpp")
        assert chosen is not None and chosen.name == "Qwen/Qwen3-8B"

    def test_14b_on_12gb_card(self) -> None:
        # 10.0 GiB with a 16k context, and the 10% margin: 11.1 GiB free.
        for free, name in ((11.2, "Qwen/Qwen3-14B"), (11.0, "Qwen/Qwen3-8B")):
            hp = _hardware(free_vram=free, total_vram=12.0)
            chosen = select_model(hp, backend="llamacpp")
            assert chosen is not None and chosen.name == name

    # FS-013.6.10
    @pytest.mark.parametrize("backend", ["vllm", "llamacpp"])
    def test_the_30b_moe_models_are_never_picked(self, backend: Backend) -> None:
        # 96 GB would hold them in any precision.
        asked: list[str] = []
        select_model(
            _hardware(free_vram=96.0, total_vram=96.0),
            backend=backend,
            is_available=lambda s: asked.append(s.name) or False,
        )
        assert asked and not [n for n in asked if "A3B" in n]

    def test_only_gguf_models(self) -> None:
        seen: list[str] = []
        select_model(
            _cpu(available=64.0, cores=64),
            backend="llamacpp",
            is_available=lambda s: seen.append(s.name) or False,
        )
        assert seen and all(find_spec(n).gguf for n in seen)  # type: ignore[union-attr]


class TestAwqOnVllm:
    """AWQ entries are for vLLM, which runs on 24 GB+ cards."""

    @staticmethod
    def _card(free: float, cap: float | None = 8.6) -> HardwareProfile:
        return HardwareProfile(
            ram_gb=64.0,
            cpu_cores=16,
            has_nvidia_gpu=True,
            gpu_vram_gb=[24.0],
            gpu_vram_free_gb=[free],
            gpu_compute_cap=cap,
        )

    def test_24gb_card_gets_14b_awq(self) -> None:
        # fp16 8B needs ~21.6 GB at 16k context: over the 19.8 GB budget.
        chosen = select_model(self._card(22.0))
        assert chosen is not None and chosen.name == "Qwen/Qwen3-14B-AWQ"

    def test_pre_ampere_gpu_gets_no_awq(self) -> None:
        chosen = select_model(self._card(22.0, cap=7.5))
        assert chosen is not None and chosen.quant is None

    def test_unknown_compute_cap_allows_awq(self) -> None:
        chosen = select_model(self._card(22.0, cap=None))
        assert chosen is not None and chosen.quant == "awq"

    def test_equal_params_prefers_fp16_when_it_fits(self) -> None:
        chosen = select_model(self._card(22.0), is_available=lambda s: s.params_b <= 4)
        assert chosen is not None and chosen.name == "Qwen/Qwen3-4B"

    def test_awq_uses_measured_disk_size(self) -> None:
        spec = find_spec("Qwen/Qwen3-14B-AWQ")
        assert spec is not None and spec.weights_gb == 9.98

    def test_llamacpp_never_picks_awq(self) -> None:
        chosen = select_model(self._card(22.0), backend="llamacpp")
        assert chosen is not None and chosen.quant is None


class TestTeamSelection:
    @staticmethod
    def _gpus(free: list[float], total: float = 80.0) -> HardwareProfile:
        return HardwareProfile(
            ram_gb=512.0,
            cpu_cores=64,
            has_nvidia_gpu=True,
            gpu_vram_gb=[total] * len(free),
            gpu_vram_free_gb=free,
            gpu_compute_cap=9.0,
        )

    def test_tp_is_largest_power_of_two(self) -> None:
        from relaylm.models.selector import tensor_parallel_size

        tps = [tensor_parallel_size(self._gpus([80.0] * n)) for n in (1, 3, 4, 12)]
        assert tps == [1, 2, 4, 8]

    def test_four_big_gpus_pick_32b_fp16(self) -> None:
        hw = self._gpus([79.0] * 4)
        chosen = select_model(hw, tp=4, min_context=32768)
        assert chosen is not None and chosen.name == "Qwen/Qwen3-32B"

    def test_fullest_gpu_limits_tp_budget(self) -> None:
        # 2 × 20 GB would fit 32B AWQ; one GPU at 5 GB free makes it 2 × 5.
        assert select_model(self._gpus([20.0, 20.0], 24.0), tp=2) is not None
        small = select_model(self._gpus([20.0, 5.0], 24.0), tp=2)
        assert small is not None and small.params_b < 32

from relaylm.models.registry import (
    REGISTRY,
    ModelSpec,
    find,
    heuristic_spec,
)


class TestModelSpecMath:
    def test_weights_gb_fp16(self) -> None:
        m = ModelSpec(
            name="x", params_b=7.0, hidden_size=4096, num_layers=32, dtype="fp16"
        )
        assert m.weights_gb == 14.0  # 7B * 2 bytes/param

    def test_weights_gb_int4(self) -> None:
        m = ModelSpec(
            name="x", params_b=7.0, hidden_size=4096, num_layers=32, dtype="int4"
        )
        assert m.weights_gb == 3.5

    def test_overhead_scales_with_weights(self) -> None:
        small = ModelSpec(name="s", params_b=0.6, hidden_size=1024, num_layers=24)
        big = ModelSpec(name="b", params_b=14.0, hidden_size=5120, num_layers=40)
        assert big.overhead_gb > small.overhead_gb
        # CUDA context floor.
        assert small.overhead_gb >= 0.5

    def test_kv_bytes_per_token_scales_with_arch(self) -> None:
        small = ModelSpec(name="s", params_b=0.6, hidden_size=1024, num_layers=24)
        big = ModelSpec(name="b", params_b=7.0, hidden_size=4096, num_layers=32)
        # Bigger hidden + more layers = larger KV per token.
        assert big.kv_bytes_per_token > small.kv_bytes_per_token
        # 2 (K+V) * 1024 * 24 * 2 (fp16) = 98304 bytes for the small model.
        assert small.kv_bytes_per_token == 2 * 1024 * 24 * 2

    def test_kv_bytes_use_kv_heads_not_hidden_size(self) -> None:
        # Qwen3-4B: 2 (K+V) x 8 KV heads x 128 x 36 layers x 2 bytes.
        spec = find("Qwen/Qwen3-4B")
        assert spec is not None
        assert spec.kv_bytes_per_token == 147_456

    def test_kv_cache_is_fp16_for_int4_weights(self) -> None:
        m = ModelSpec(
            name="x", params_b=4.0, hidden_size=2560, num_layers=36, dtype="int4",
            kv_dim=1024,
        )  # fmt: skip
        assert m.kv_bytes_per_token == 147_456

    def test_heuristic_spec_assumes_gqa(self) -> None:
        assert heuristic_spec("org/Some-7B-Model").kv_dim == 1024

    def test_min_runtime_grows_with_context(self) -> None:
        m = ModelSpec(name="x", params_b=0.6, hidden_size=1024, num_layers=24)
        assert m.min_runtime_gb(2048) < m.min_runtime_gb(8192)

    def test_small_model_min_runtime_fits_8gb(self) -> None:
        m = ModelSpec(name="x", params_b=0.6, hidden_size=1024, num_layers=24)
        # Sanity: at 2048 ctx the 0.6B model should fit in ~3 GB.
        assert m.min_runtime_gb(2048) < 3.5


class TestRegistryEntries:
    def test_registry_is_non_empty(self) -> None:
        assert len(REGISTRY) >= 5

    def test_all_entries_have_realistic_numbers(self) -> None:
        for m in REGISTRY:
            assert m.params_b > 0
            assert m.hidden_size > 0
            assert 0 < m.kv_dim <= m.hidden_size
            assert m.num_layers > 0
            assert m.dtype in {"fp16", "bf16", "int8", "int4", "fp32"}
            assert m.min_ram_gb > 0


class TestFind:
    def test_returns_entry_when_known(self) -> None:
        m = find("Qwen/Qwen3-0.6B")
        assert m is not None
        assert m.params_b == 0.6

    def test_returns_none_when_unknown(self) -> None:
        assert find("nobody/UnknownModel") is None


class TestHeuristicSpec:
    def test_extracts_params_from_7b_suffix(self) -> None:
        m = heuristic_spec("someone/Foo-7B-Chat")
        assert m.params_b == 7.0

    def test_extracts_decimal_params(self) -> None:
        m = heuristic_spec("someone/Foo-0.6B")
        assert m.params_b == 0.6

    def test_mixture_of_experts_counts_every_expert(self) -> None:
        m = heuristic_spec("mistralai/Mixtral-8x7B-Instruct-v0.1")
        assert m.params_b == 56.0

    def test_defaults_when_no_size_in_name(self) -> None:
        m = heuristic_spec("someone/NoSizeHint")
        assert m.params_b == 1.0

    def test_dtype_defaults_to_fp16(self) -> None:
        m = heuristic_spec("someone/Foo-7B")
        assert m.dtype == "fp16"


class TestGgufSizing:
    # VRAM footprint measured on an RTX 3060 Ti, 16k context, q8_0 KV cache
    # (011 plan), GiB.
    MEASURED = {
        "Qwen/Qwen3-0.6B": 1.80,
        "Qwen/Qwen3-1.7B": 2.91,
        "Qwen/Qwen3-4B": 3.79,
        "Qwen/Qwen3-8B": 5.96,
    }

    def test_estimate_covers_measurement_without_wasting_much(self) -> None:
        for name, measured in self.MEASURED.items():
            spec = find(name)
            assert spec is not None
            estimate = spec.gguf_runtime_gb(16384)
            assert measured <= estimate <= measured + 0.5, name

    def test_gguf_size_is_converted_to_gib(self) -> None:
        spec = find("Qwen/Qwen3-8B")
        assert spec is not None
        assert spec.gguf_weights_gb < spec.gguf_gb  # 5.03 GB = 4.68 GiB

    # File sizes in bytes on Hugging Face, 2026-12-29 (FS-013.3.37).
    FILE_BYTES = {
        "Qwen/Qwen3-0.6B": 639_446_688,
        "Qwen/Qwen3-1.7B": 1_834_426_016,
        "Qwen/Qwen3-4B": 2_497_280_256,
        "Qwen/Qwen3-8B": 5_027_783_488,
        "Qwen/Qwen3-14B": 9_001_752_960,
    }

    def test_gguf_gb_is_the_file_size_in_decimal_gb(self) -> None:
        assert {s.name for s in REGISTRY if s.gguf} == set(self.FILE_BYTES)
        for name, size in self.FILE_BYTES.items():
            spec = find(name)
            assert spec is not None
            assert spec.gguf_gb == round(size / 1e9, 2), name

import re

from relaylm.ami import catalog
from relaylm.ami.analyzer import analyze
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


# FS-013.6.10
class TestGgufFiles:
    """The GGUF files `relaylm optimize` chooses between."""

    # Bytes on Hugging Face, 2026-12-30.
    BYTES = {
        "Qwen3-0.6B-Q8_0.gguf": 639_446_688,
        "Qwen3-1.7B-Q8_0.gguf": 1_834_426_016,
        "Qwen3-4B-Q4_K_M.gguf": 2_497_280_256,
        "Qwen3-4B-Q5_K_M.gguf": 2_889_513_184,
        "Qwen3-4B-Q6_K.gguf": 3_306_260_704,
        "Qwen3-4B-Q8_0.gguf": 4_280_404_704,
        "Qwen3-8B-Q4_K_M.gguf": 5_027_783_488,
        "Qwen3-8B-Q5_K_M.gguf": 5_851_112_224,
        "Qwen3-8B-Q6_K.gguf": 6_725_899_040,
        "Qwen3-8B-Q8_0.gguf": 8_709_518_112,
        "Qwen3-14B-Q4_K_M.gguf": 9_001_752_960,
        "Qwen3-14B-Q5_K_M.gguf": 10_514_569_568,
        "Qwen3-14B-Q6_K.gguf": 12_121_937_248,
        "Qwen3-14B-Q8_0.gguf": 15_698_533_728,
        "Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf": 18_556_689_568,
        "Qwen3-Coder-30B-A3B-Instruct-Q5_K_M.gguf": 21_725_584_544,
        "Qwen3-Coder-30B-A3B-Instruct-Q6_K.gguf": 25_092_535_456,
        "Qwen3-Coder-30B-A3B-Instruct-Q8_0.gguf": 32_483_935_392,
        "Qwen3-30B-A3B-Q4_K_M.gguf": 18_556_686_912,
        "Qwen3-30B-A3B-Q5_K_M.gguf": 21_725_581_888,
        "Qwen3-30B-A3B-Q6_K.gguf": 25_092_532_800,
        "Qwen3-30B-A3B-Q8_0.gguf": 32_483_932_736,
    }

    def test_sizes_are_those_on_hugging_face(self) -> None:
        files = {f.name: f.size for s in REGISTRY for f in s.gguf_files}
        assert files == self.BYTES

    def test_every_file_has_its_own_hash_and_a_commit(self) -> None:
        hashes = [f.sha256 for s in REGISTRY for f in s.gguf_files]
        assert len(set(hashes)) == len(hashes)
        commits = [s.gguf_commit for s in REGISTRY if s.gguf]
        assert all(re.fullmatch("[0-9a-f]{64}", h) for h in hashes)
        assert all(re.fullmatch("[0-9a-f]{40}", c) for c in commits)

    def test_the_file_setup_uses_is_the_first(self) -> None:
        for s in REGISTRY:
            assert bool(s.gguf) == bool(s.gguf_files), s.name
            if s.gguf:
                assert s.gguf_repo_file[1] == s.gguf_files[0].name
                assert s.gguf_gb == round(s.gguf_files[0].size / 1e9, 2)

    def test_with_file_changes_only_the_file(self) -> None:
        spec = find("Qwen/Qwen3-8B")
        assert spec is not None
        q6 = spec.with_file(spec.gguf_files[2])
        assert q6.gguf == "Qwen/Qwen3-8B-GGUF/Qwen3-8B-Q6_K.gguf"
        assert (q6.gguf_quant, q6.gguf_gb) == ("Q6_K", 6.73)
        assert (q6.name, q6.kv_dim) == (spec.name, spec.kv_dim)


# FS-013.6.10
class TestMixtureOfExperts:
    NAMES = ("Qwen/Qwen3-Coder-30B-A3B-Instruct", "Qwen/Qwen3-30B-A3B")

    def test_only_the_coder_is_a_coding_model(self) -> None:
        assert [s.name for s in REGISTRY if s.coding] == [self.NAMES[0]]

    def test_layout_is_that_of_the_model_card(self) -> None:
        # What `analyze` read from the Hub before they were in the registry.
        for name, context in zip(self.NAMES, (262144, 40960), strict=True):
            a = analyze(name, offline=True)
            assert a.is_moe and not a.approximate
            assert (a.num_experts, a.experts_per_token, a.moe_layers) == (128, 8, 48)
            assert round(a.active_params_b, 2) == 3.35
            assert round(a.resident_params_b, 2) == 1.54
            assert a.resident_params_b + a.expert_params_b == a.total_params_b
            assert (a.num_kv_heads, a.head_dim, a.max_context) == (4, 128, context)

    def test_fit_does_not_list_them_a_second_time(self) -> None:
        names = [m.name for m in catalog.candidates()]
        assert not [n for n in names if n.startswith(self.NAMES)]


# FS-013.6.4
def test_an_f16_cache_takes_what_it_measured() -> None:
    # Qwen3-4B, 16k context, RTX 3060 Ti: 3.9 GB with q8_0, 4.7 GB with f16.
    spec = find("Qwen/Qwen3-4B")
    assert spec is not None
    more = spec.gguf_runtime_gb(16384, "f16") - spec.gguf_runtime_gb(16384)
    assert 0.8 <= more <= 1.1

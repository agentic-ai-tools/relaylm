import io
import json
import shutil
import struct
import time
import urllib.error
from pathlib import Path

import pytest

from relaylm.ami import analyzer
from relaylm.ami.analyzer import AnalyzerError, ModelArchitecture, analyze
from relaylm.models.registry import find, heuristic_spec

FIX = Path(__file__).parent / "fixtures" / "ami"


def model_dir(tmp_path: Path, name: str, config: dict | None = None) -> Path:
    """A local model directory holding a fixture's config and index."""
    d = tmp_path / name
    d.mkdir()
    cfg = config or json.loads((FIX / f"{name}_config.json").read_text())
    (d / "config.json").write_text(json.dumps(cfg))
    index = FIX / f"{name}_index.json"
    if index.exists():
        shutil.copy(index, d / "model.safetensors.index.json")
    return d


def config(name: str, **changes) -> dict:
    cfg = json.loads((FIX / f"{name}_config.json").read_text())
    for key, value in changes.items():
        if value is None:
            cfg.pop(key, None)
        else:
            cfg[key] = value
    return cfg


@pytest.fixture
def hub(monkeypatch, tmp_path):
    """A fake Hugging Face Hub: files[repo/file] -> bytes, or an HTTP status."""
    monkeypatch.setattr(analyzer, "CONFIG_DIR", tmp_path / "cfg")
    files: dict[str, object] = {}
    calls: list[str] = []

    def urlopen(req, timeout=None):
        url = req.full_url
        calls.append(url)
        if files.get("__down__"):
            raise urllib.error.URLError("network down")
        key = url.removeprefix("https://huggingface.co/").replace("/resolve/main", "")
        body = files.get(key, 404)
        if isinstance(body, int):
            raise urllib.error.HTTPError(url, body, "err", {}, io.BytesIO())
        return io.BytesIO(body)

    def check_access(model_id, token, filename="config.json"):
        return files.get(f"__access__/{model_id}", "ok")

    monkeypatch.setattr(analyzer.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(analyzer, "check_access", check_access)
    return files, calls


def publish(files, repo: str, name: str, **changes) -> None:
    files[f"{repo}/config.json"] = json.dumps(config(name, **changes)).encode()
    index = FIX / f"{name}_index.json"
    if index.exists():
        files[f"{repo}/model.safetensors.index.json"] = index.read_bytes()


# FS-004.6.1
def test_dense_has_no_experts(tmp_path):
    a = analyze(str(model_dir(tmp_path, "dense")))
    assert isinstance(a, ModelArchitecture)
    assert a.is_moe is False
    assert (a.num_experts, a.experts_per_token, a.shared_experts) == (0, 0, 0)
    assert (a.num_layers, a.hidden_size, a.num_kv_heads, a.head_dim) == (
        32, 4096, 8, 128
    )  # fmt: skip
    assert a.max_context == 131072
    assert a.quant == ("bf16", 16.0)
    assert a.weights_gb == pytest.approx(16.06, abs=0.01)
    assert a.approximate is False


# FS-004.6.1
def test_moe_expert_counts(tmp_path):
    a = analyze(str(model_dir(tmp_path, "mla_moe")))
    assert a.is_moe is True
    assert (a.num_experts, a.experts_per_token, a.shared_experts) == (256, 8, 1)
    assert a.quant == ("fp8", 8.0)


# FS-004.6.1
@pytest.mark.parametrize("key", ["num_local_experts", "num_experts"])
def test_other_expert_keys(tmp_path, key):
    cfg = config("mla_moe", n_routed_experts=None, **{key: 8})
    a = analyze(str(model_dir(tmp_path, "mla_moe", cfg)))
    assert a.is_moe and a.num_experts == 8


# FS-004.6.2
def test_dense_active_is_total(tmp_path):
    a = analyze(str(model_dir(tmp_path, "dense")))
    assert a.active_params_b == a.total_params_b
    assert a.total_params_b == pytest.approx(8.03, abs=0.01)
    assert a.expert_params_b == 0


# FS-004.6.2
def test_moe_split(tmp_path):
    a = analyze(str(model_dir(tmp_path, "mla_moe")))
    assert a.total_params_b == pytest.approx(671.0, abs=0.1)
    assert a.active_params_b < a.total_params_b / 10
    assert a.expert_params_b + a.resident_params_b == pytest.approx(
        a.total_params_b, rel=0.01
    )
    # DeepSeek-V3 publishes 37B active.
    assert a.active_params_b == pytest.approx(37.5, abs=1.0)


# FS-004.6.2
def test_moe_count_without_index(tmp_path):
    d = model_dir(tmp_path, "mla_moe")
    (d / "model.safetensors.index.json").unlink()
    a = analyze(str(d))
    assert a.expert_params_b + a.resident_params_b == pytest.approx(
        a.total_params_b, rel=0.01
    )
    assert a.approximate is True  # MLA attention is counted as if it were GQA


# FS-004.6.3
def test_quantization_changes_param_count(tmp_path):
    awq = config("dense", quantization_config={"quant_method": "awq", "bits": 4})
    d = model_dir(tmp_path, "dense", awq)
    (d / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 4e9}})
    )
    a = analyze(str(d))
    assert a.total_params_b == pytest.approx(8.0, rel=0.01)
    assert a.quant == ("awq", 4.0)
    cfg = json.loads((d / "config.json").read_text())
    del cfg["quantization_config"], cfg["torch_dtype"]
    (d / "config.json").write_text(json.dumps(cfg))
    b = analyze(str(d))
    assert b.total_params_b == pytest.approx(8.03, abs=0.02)  # the config count
    assert b.quant[1] == pytest.approx(4.0, rel=0.01)
    assert b.bits_source == "derived"


# FS-004.6.3
def test_dense_count_without_index(tmp_path):
    d = model_dir(tmp_path, "dense")
    (d / "model.safetensors.index.json").unlink()
    a = analyze(str(d))
    assert a.total_params_b == pytest.approx(8.03, abs=0.02)
    assert a.approximate is False


# FS-004.6.4
def test_kv_bytes(tmp_path):
    dense = analyze(str(model_dir(tmp_path, "dense")))
    assert dense.kv_bytes_per_token() == 131072
    assert dense.kv_bytes_per_token(cache_bits=8) == 65536
    mla = analyze(str(model_dir(tmp_path, "mla_moe")))
    assert mla.kv_bytes_per_token() == 61 * 576 * 2


# FS-004.6.4
def test_sliding_window_is_approximate(tmp_path):
    cfg = config("dense", sliding_window=4096)
    a = analyze(str(model_dir(tmp_path, "dense", cfg)))
    assert a.kv_bytes_per_token() == 131072
    assert a.approximate is True
    off = config("dense", sliding_window=4096, use_sliding_window=False)
    (tmp_path / "off").mkdir()
    assert analyze(str(model_dir(tmp_path / "off", "dense", off))).approximate is False


# FS-004.6.5
def test_no_config_falls_back_to_heuristic(hub):
    a = analyze("someone/Mystery-7B-GGUF-only")
    assert a.approximate is True and a.is_moe is False
    assert a.total_params_b == heuristic_spec("someone/Mystery-7B-GGUF-only").params_b


# FS-004.6.5
def test_malformed_config_falls_back_to_heuristic(hub):
    files, _ = hub
    files["someone/Broken-3B/config.json"] = b"{not json"
    assert analyze("someone/Broken-3B").approximate is True


# FS-004.6.5
@pytest.mark.parametrize("access", ["gated", "missing"])
def test_gated_or_missing_repo_raises(hub, access):
    files, _ = hub
    files["__access__/org/Locked-8B"] = access
    files["org/Locked-8B/config.json"] = 401
    with pytest.raises(AnalyzerError, match="Locked-8B"):
        analyze("org/Locked-8B")


# FS-004.6.6
def test_registry_model_needs_no_network(hub):
    files, calls = hub
    files["__down__"] = True
    a = analyze("Qwen/Qwen3-14B-AWQ")
    assert calls == []
    assert a == ModelArchitecture.from_spec(find("Qwen/Qwen3-14B-AWQ"))
    assert a.is_moe is False and a.total_params_b == a.active_params_b
    assert a.quant[0] == "awq"


# FS-004.6.7
def test_cache_used_within_7_days(hub):
    files, calls = hub
    publish(files, "org/Dense-8B", "dense")
    first = analyze("org/Dense-8B")
    n = len(calls)
    assert analyze("org/Dense-8B") == first
    assert len(calls) == n


# FS-004.6.7
def test_cache_expires_after_7_days(hub):
    files, calls = hub
    publish(files, "org/Dense-8B", "dense")
    analyze("org/Dense-8B")
    path = next((analyzer.CONFIG_DIR / "models").iterdir())
    data = json.loads(path.read_text())
    data["at"] = time.time() - 8 * 86400
    path.write_text(json.dumps(data))
    n = len(calls)
    analyze("org/Dense-8B")
    assert len(calls) > n


# FS-004.6.7
def test_network_down_uses_stale_cache_or_raises(hub):
    files, _ = hub
    publish(files, "org/Dense-8B", "dense")
    first = analyze("org/Dense-8B")
    path = next((analyzer.CONFIG_DIR / "models").iterdir())
    data = json.loads(path.read_text())
    data["at"] = time.time() - 30 * 86400
    path.write_text(json.dumps(data))
    files["__down__"] = True
    assert analyze("org/Dense-8B") == first
    assert analyze("org/Dense-8B", offline=True) == first
    with pytest.raises(AnalyzerError, match="org/Never-Seen"):
        analyze("org/Never-Seen")
    with pytest.raises(AnalyzerError, match="org/Never-Seen"):
        analyze("org/Never-Seen", offline=True)


# FS-004.6.7
def test_damaged_cache_is_refetched(hub):
    files, calls = hub
    publish(files, "org/Dense-8B", "dense")
    analyze("org/Dense-8B")
    path = next((analyzer.CONFIG_DIR / "models").iterdir())
    path.write_text(json.dumps({"at": time.time(), "card": ["not", "a", "card"]}))
    n = len(calls)
    assert analyze("org/Dense-8B").total_params_b == pytest.approx(8.03, abs=0.01)
    assert len(calls) > n


# FS-004.6.1
def test_oversized_file_is_refused(hub, monkeypatch):
    files, _ = hub
    monkeypatch.setattr(analyzer, "MAX_CARD_BYTES", 100)
    publish(files, "org/Dense-8B", "dense")
    assert analyze("org/Dense-8B").approximate is True  # treated as unusable


# FS-004.6.1
def test_token_goes_only_to_the_hub(hub, monkeypatch):
    files, _ = hub
    sent = []
    real = analyzer.urllib.request.urlopen

    def spy(req, timeout=None):
        sent.append((req.full_url, req.get_header("Authorization")))
        return real(req, timeout)

    monkeypatch.setattr(analyzer.urllib.request, "urlopen", spy)
    monkeypatch.setenv("HF_TOKEN", "hf_secret")
    publish(files, "org/Dense-8B", "dense")
    analyze("org/Dense-8B")
    assert sent and all(u.startswith("https://huggingface.co/") for u, _ in sent)
    assert all(h == "Bearer hf_secret" for _, h in sent)


def gguf_bytes(arch: str, meta: dict, tensors: dict[str, list[int]]) -> bytes:
    """A minimal GGUF v3 header: metadata, then tensor infos."""

    def s(text: str) -> bytes:
        raw = text.encode()
        return struct.pack("<Q", len(raw)) + raw

    kv = {"general.architecture": arch, **meta}
    out = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kv))
    for key, value in kv.items():
        if isinstance(value, str):
            out += s(key) + struct.pack("<I", 8) + s(value)
        elif isinstance(value, list):  # array of strings, like the vocab
            out += s(key) + struct.pack("<IIQ", 9, 8, len(value))
            out += b"".join(s(v) for v in value)
        else:
            out += s(key) + struct.pack("<IQ", 10, value)
    for name, dims in tensors.items():
        out += s(name) + struct.pack("<I", len(dims))
        out += struct.pack(f"<{len(dims)}Q", *dims) + struct.pack("<IQ", 2, 0)
    return out


# FS-004.6.1
def test_gguf_moe_file(tmp_path):
    h, layers, experts = 64, 2, 4
    tensors = {"token_embd.weight": [h, 100], "output.weight": [h, 100]}
    for i in range(layers):
        tensors[f"blk.{i}.attn_q.weight"] = [h, h]
        tensors[f"blk.{i}.attn_k.weight"] = [h, 32]
        tensors[f"blk.{i}.attn_v.weight"] = [h, 32]
        tensors[f"blk.{i}.attn_output.weight"] = [h, h]
        for part in ("up", "gate", "down"):
            tensors[f"blk.{i}.ffn_{part}_exps.weight"] = [h, 16, experts]
    meta = {
        "qwen3moe.block_count": layers,
        "qwen3moe.embedding_length": h,
        "qwen3moe.attention.head_count": 4,
        "qwen3moe.attention.head_count_kv": 2,
        "qwen3moe.context_length": 32768,
        "qwen3moe.expert_count": experts,
        "qwen3moe.expert_used_count": 2,
        "general.file_type": 15,
        "tokenizer.ggml.tokens": ["a", "b", "c"],
    }
    path = tmp_path / "tiny-Q4_K_M.gguf"
    path.write_bytes(gguf_bytes("qwen3moe", meta, tensors))
    a = analyze(str(path))
    expert = 3 * h * 16 * experts * layers
    total = expert + 2 * h * 100 + layers * (2 * h * h + 2 * h * 32)
    assert a.is_moe and (a.num_experts, a.experts_per_token) == (4, 2)
    assert a.total_params_b * 1e9 == pytest.approx(total)
    assert a.expert_params_b * 1e9 == pytest.approx(expert)
    assert a.active_params_b * 1e9 == pytest.approx(total - expert + expert / 2)
    assert (a.num_kv_heads, a.head_dim, a.max_context) == (2, 16, 32768)
    assert a.quant[0] == "Q4_K_M"


# FS-004.6.3
@pytest.mark.parametrize(
    ("qcfg", "bits"),
    [
        ({"quant_method": "mxfp4"}, 4.25),
        (
            {
                "quant_method": "compressed-tensors",
                "config_groups": {"group_0": {"weights": {"num_bits": 4}}},
            },
            4.0,
        ),
    ],
)
def test_other_quantization_methods(tmp_path, qcfg, bits):
    a = analyze(
        str(model_dir(tmp_path, "dense", config("dense", quantization_config=qcfg)))
    )
    assert a.quant == (qcfg["quant_method"], bits)
    assert a.total_params_b == pytest.approx(16.06 * 8 / bits, rel=0.01)


# FS-004.6.7
def test_rate_limit_is_not_saved_as_no_card(hub):
    files, _ = hub
    files["org/Busy-14B/config.json"] = 429
    with pytest.raises(AnalyzerError, match="org/Busy-14B"):
        analyze("org/Busy-14B")
    assert not (analyzer.CONFIG_DIR / "models").exists()
    publish(files, "org/Busy-14B", "dense")
    assert analyze("org/Busy-14B").approximate is False


# FS-006.6.45
def test_a_later_hub_split_part_reads_the_first(monkeypatch):
    asked = []
    monkeypatch.setattr(
        analyzer, "_cached_card", lambda model, offline: asked.append(model)
    )
    a = analyze("org/r/Q4/m-00002-of-00003.gguf")
    assert asked == ["org/r/Q4/m-00001-of-00003.gguf"]
    assert a.name == "org/r/Q4/m-00002-of-00003.gguf"


# FS-004.6.5
def test_missing_local_gguf_is_a_clear_error(hub):
    with pytest.raises(AnalyzerError, match="models/typo.gguf"):
        analyze("models/typo.gguf")


def gguf_header(tokens: int = 3) -> bytes:
    h = 64
    tensors = {"token_embd.weight": [h, 100], "blk.0.attn_q.weight": [h, h]}
    meta = {
        "llama.block_count": 1,
        "llama.embedding_length": h,
        "llama.attention.head_count": 4,
        "general.file_type": 7,
        "tokenizer.ggml.tokens": ["t"] * tokens,
    }
    return gguf_bytes("llama", meta, tensors)


# FS-004.6.1
def test_hub_gguf_retries_a_long_header_and_reads_the_size(hub, monkeypatch):
    files, calls = hub
    header = gguf_header(tokens=50)
    monkeypatch.setattr(analyzer, "_GGUF_RANGES", (100, len(header) + 10))
    real = analyzer.urllib.request.urlopen
    ranges = []

    def ranged(req, timeout=None):
        if "Locked" in req.full_url or not req.full_url.endswith(".gguf"):
            return real(req, timeout)
        end = int(req.get_header("Range").split("-")[1])
        ranges.append(end + 1)
        resp = io.BytesIO(header[: end + 1])
        resp.headers = {"Content-Range": f"bytes 0-{end}/7700000000"}
        return resp

    monkeypatch.setattr(analyzer.urllib.request, "urlopen", ranged)
    a = analyze("org/Tiny-GGUF/tiny-Q8_0.gguf")
    assert ranges == [100, len(header) + 10]  # cut short once, then whole
    assert a.weights_gb == pytest.approx(7.7)
    assert a.quant[0] == "Q8_0"
    assert a.total_params_b * 1e9 == 64 * 100 + 64 * 64


def split_gguf() -> list[bytes]:
    """A MoE in 3 parts, as llama.cpp splits it: only the first has the details."""
    meta = {
        "qwen3moe.block_count": 2,
        "qwen3moe.embedding_length": 64,
        "qwen3moe.expert_count": 4,
        "qwen3moe.expert_used_count": 2,
        "general.file_type": 15,
    }
    tensors = [
        {"token_embd.weight": [64, 100]},
        {"blk.0.ffn_up_exps.weight": [64, 16, 4]},
        {"blk.1.ffn_up_exps.weight": [64, 16, 4], "output.weight": [64, 100]},
    ]
    return [
        gguf_bytes("qwen3moe", {**(meta if i == 0 else {}), "split.count": 3}, t)
        for i, t in enumerate(tensors)
    ]


SPLIT_TOTAL, SPLIT_EXPERTS = 2 * 6400 + 2 * 4096, 2 * 4096


# FS-004.6.10
def test_local_split_gguf_counts_every_part(tmp_path):
    parts = [tmp_path / f"m-0000{i}-of-00003.gguf" for i in (1, 2, 3)]
    for path, raw in zip(parts, split_gguf(), strict=True):
        path.write_bytes(raw + b"x" * 1000)
    size = sum(p.stat().st_size for p in parts)
    for named in parts:
        a = analyze(str(named))
        assert a.weights_gb == pytest.approx(size / 1e9)
        assert a.total_params_b * 1e9 == pytest.approx(SPLIT_TOTAL)
        assert a.expert_params_b * 1e9 == pytest.approx(SPLIT_EXPERTS)
        assert (a.is_moe, a.num_layers, a.approximate) == (True, 2, False)
    parts[2].unlink()
    a = analyze(str(parts[0]))
    assert a.approximate and a.total_params_b * 1e9 < SPLIT_TOTAL
    # Only the first part says what the model is: without it there is no answer.
    parts[0].unlink()
    with pytest.raises(AnalyzerError, match="m-00001-of-00003.gguf"):
        analyze(str(parts[1]))


# FS-004.6.10
def test_hub_split_gguf_counts_every_part(hub, monkeypatch):
    raws = split_gguf()
    asked, missing = [], set()

    def ranged(req, timeout=None):
        i = int(req.full_url.split("-0000")[1][0])
        asked.append(i)
        if i in missing:
            raise urllib.error.HTTPError(req.full_url, 404, "err", {}, io.BytesIO())
        resp = io.BytesIO(raws[i - 1])
        resp.headers = {"Content-Range": f"bytes 0-9/{i}000000000"}
        return resp

    monkeypatch.setattr(analyzer.urllib.request, "urlopen", ranged)
    name = "org/r/Q4/m-00001-of-00003.gguf"
    a = analyze(name)
    assert asked == [1, 2, 3]
    assert a.weights_gb == pytest.approx(6.0) and not a.approximate
    assert a.total_params_b * 1e9 == pytest.approx(SPLIT_TOTAL)
    assert analyze(name).weights_gb == a.weights_gb and len(asked) == 3  # cached

    # A card saved by an older RelayLM holds the first part alone: read again.
    path = analyzer._cache_path(name)
    saved = json.loads(path.read_text())
    del saved["card"]["gguf"]["parts"]
    saved["card"]["size"] = 1
    path.write_text(json.dumps(saved))
    assert analyze(name).weights_gb == a.weights_gb and len(asked) == 6

    missing.add(3)  # such as an n-gram table published apart
    b = analyze("org/other/m-00001-of-00003.gguf")
    assert b.approximate and b.weights_gb == pytest.approx(3.0)
    missing.clear()
    missing.add(2)  # the parts after a gap still count
    c = analyze("org/gap/m-00001-of-00003.gguf")
    assert c.approximate and c.weights_gb == pytest.approx(4.0)


# FS-004.6.12
def test_a_gguf_named_as_a_split_of_zero_parts_is_one_file(tmp_path, hub):
    path = tmp_path / "m-00001-of-00000.gguf"
    path.write_bytes(split_gguf()[0])
    assert analyze(str(path)).num_layers == 2
    assert analyze("org/r/m-00001-of-00000.gguf").approximate  # not on the Hub


# FS-004.6.11
@pytest.mark.parametrize("raw", [b"", b"<html>", b"GGUF\x03\x00"])
def test_damaged_local_gguf_is_a_clear_error(tmp_path, raw):
    path = tmp_path / "m.gguf"
    path.write_bytes(raw)
    with pytest.raises(AnalyzerError, match="m.gguf"):
        analyze(str(path))


# FS-004.6.3
def test_mxfp4_moe_keeps_shared_weights_at_16_bits(tmp_path):
    # Like gpt-oss: only the experts are MXFP4; attention and embeddings bf16.
    cfg = config("mla_moe", quantization_config={"quant_method": "mxfp4"})
    d = model_dir(tmp_path, "mla_moe", cfg)
    expert = 3 * 7168 * 2048 * 256 * 58
    resident = 17e9
    size = expert * 4.25 / 8 + resident * 2
    (d / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": size}})
    )
    a = analyze(str(d))
    assert a.resident_params_b == pytest.approx(17.0, rel=0.01)
    assert a.total_params_b == pytest.approx((expert + resident) / 1e9, rel=0.01)


# FS-004.6.2
def test_index_smaller_than_the_experts_is_not_trusted(tmp_path):
    # GLM-4.5's index records its parameter count where the byte size goes.
    d = model_dir(tmp_path, "mla_moe", config("mla_moe", quantization_config=None))
    (d / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 672e9}})  # 336B at 16 bits
    )
    a = analyze(str(d))
    assert a.resident_params_b > 0
    assert a.total_params_b == pytest.approx(672, rel=0.02)  # counted instead
    assert a.approximate is True


# FS-004.6.8
def test_expert_read_size(tmp_path):
    moe = analyze(str(model_dir(tmp_path, "mla_moe")))
    dense = analyze(str(model_dir(tmp_path, "dense")))
    assert moe.moe_layers == 61 - 3
    one_expert = 3 * 7168 * 2048 * moe.quant[1] / 8
    assert moe.expert_read_bytes(1) == pytest.approx(one_expert)
    assert moe.expert_read_bytes(1) == pytest.approx(3 * moe.expert_read_bytes(3))
    assert (dense.moe_layers, dense.expert_read_bytes()) == (0, 0)


def test_gguf_moe_layers_skip_leading_dense_blocks(tmp_path):
    h = 64
    tensors = {"token_embd.weight": [h, 100]}
    for i in range(3):
        for part in ("up", "gate", "down"):
            tensors[f"blk.{i}.ffn_{part}_exps.weight"] = [h, 16, 4]
    meta = {
        "deepseek2.block_count": 4,
        "deepseek2.leading_dense_block_count": 1,
        "deepseek2.embedding_length": h,
        "deepseek2.expert_count": 4,
        "deepseek2.expert_used_count": 2,
        "tokenizer.ggml.tokens": ["a"],
    }
    path = tmp_path / "tiny.gguf"
    path.write_bytes(gguf_bytes("deepseek2", meta, tensors))
    assert analyze(str(path)).moe_layers == 3


def _counted_16bit_bytes() -> float:
    """The dense fixture's config-counted parameters at 16 bits."""
    return 8.03e9 * 2


# FS-004.6.9
@pytest.mark.parametrize(
    ("qcfg", "index_bytes", "bits", "source"),
    [
        ({"quant_method": "mystery"}, _counted_16bit_bytes() / 4, 4.0, "derived"),
        ({"quant_method": "mystery"}, None, 16.0, "assumed"),
        (None, None, 16.0, "assumed"),  # no quantization_config, no dtype
        ({"quant_method": "compressed-tensors",
          "config_groups": {"a": {"weights": {"num_bits": 4}},
                            "b": {"weights": {"num_bits": 4}}}}, None, 4.0, "exact"),
        ({"quant_method": "compressed-tensors",
          "config_groups": {"a": {"weights": {"num_bits": 4}},
                            "b": {"weights": {"num_bits": 8}}}}, None, 8.0, "assumed"),
        ({"quant_method": "compressed-tensors",
          "config_groups": {"a": {"weights": {"num_bits": 4}},
                            "b": {"weights": {"num_bits": 8}}}},
         _counted_16bit_bytes() * 5 / 16, 5.0, "derived"),
    ],
)  # fmt: skip
def test_unknown_bits_are_derived_or_assumed_never_8(
    tmp_path, qcfg, index_bytes, bits, source
):
    cfg = config("dense", quantization_config=qcfg, torch_dtype=None)
    d = model_dir(tmp_path, "dense", cfg)
    index = d / "model.safetensors.index.json"
    if index_bytes is None:
        index.unlink()
    else:
        index.write_text(json.dumps({"metadata": {"total_size": index_bytes}}))
    a = analyze(str(d))
    assert a.quant[1] == pytest.approx(bits, rel=0.01)
    assert a.bits_source == source
    assert a.total_params_b == pytest.approx(8.03, abs=0.02)
    assert a.weights_gb == pytest.approx(8.03 * bits / 8, rel=0.01)


# FS-004.6.9
def test_single_file_size_derives_bits_locally(tmp_path, monkeypatch):
    cfg = config("dense", quantization_config={"quant_method": "mystery"})
    d = model_dir(tmp_path, "dense", cfg)
    (d / "model.safetensors.index.json").unlink()
    (d / "model.safetensors").write_bytes(b"")
    size = int(_counted_16bit_bytes() / 4)  # stubbed: a real file would be 4 GB
    monkeypatch.setattr(analyzer.os.path, "getsize", lambda path: size)
    a = analyze(str(d))
    assert a.bits_source == "derived"
    assert a.quant[1] == pytest.approx(4.0, rel=0.01)


# FS-004.6.9
def test_single_file_size_derives_bits_from_the_hub(hub, monkeypatch):
    files, calls = hub
    publish(files, "org/Single", "dense", quantization_config={"quant_method": "x"})
    del files["org/Single/model.safetensors.index.json"]
    real = analyzer.urllib.request.urlopen
    size = int(_counted_16bit_bytes() / 4)

    def ranged(req, timeout=None):
        if not req.full_url.endswith("/model.safetensors"):
            return real(req, timeout)
        calls.append(req.full_url)
        assert req.get_header("Range") == "bytes=0-0"
        resp = io.BytesIO(b"\0")
        resp.headers = {"Content-Range": f"bytes 0-0/{size}"}
        return resp

    monkeypatch.setattr(analyzer.urllib.request, "urlopen", ranged)
    a = analyze("org/Single")
    assert a.bits_source == "derived"
    assert a.weights_gb == pytest.approx(size / 1e9)
    assert sum(u.endswith("/model.safetensors") for u in calls) == 1


# FS-004.6.9
def test_gguf_and_declared_bits_sources(tmp_path):
    awq = config("dense", quantization_config={"quant_method": "awq", "bits": 4})
    assert analyze(str(model_dir(tmp_path, "dense", awq))).bits_source == "exact"


def test_token_is_not_carried_across_a_redirect():
    """A Hub download redirects to another host; the token stays behind."""
    import urllib.request

    req = urllib.request.Request("https://huggingface.co/x")
    analyzer._authorize(req, "hf_secret")
    assert req.get_header("Authorization") == "Bearer hf_secret"
    moved = urllib.request.HTTPRedirectHandler().redirect_request(
        req, None, 302, "Found", {}, "https://cdn.example/x"
    )
    assert moved.get_header("Authorization") is None


# FS-004.6.9
def test_a_failed_size_request_keeps_the_card(hub, monkeypatch):
    files, _ = hub
    publish(files, "org/Single", "dense", quantization_config={"quant_method": "x"})
    del files["org/Single/model.safetensors.index.json"]
    files["org/Single/model.safetensors"] = 429
    a = analyze("org/Single")
    assert a.approximate is False and a.bits_source == "assumed"

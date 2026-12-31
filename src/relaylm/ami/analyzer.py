"""Model architecture discovery: what a model costs to hold and to run.

Reads the model's own files (config.json and the safetensors index, or a GGUF
header) from a local path or the Hugging Face Hub. Never downloads weights.
"""

import contextlib
import io
import json
import os
import re
import struct
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Any

from relaylm.ami.artifacts import first_part, gguf_parts
from relaylm.config.loader import CONFIG_DIR
from relaylm.models.access import check_access, gated_help
from relaylm.models.registry import ModelSpec, find, heuristic_spec

HUB = "https://huggingface.co/"
MAX_CARD_BYTES = 5 * (1 << 20)
CACHE_MAX_AGE_S = 7 * 86400
# A GGUF header holds the vocabulary too; 8 MiB covers most, 64 MiB the rest.
_GGUF_RANGES = (8 << 20, 64 << 20)
# The later parts of a split GGUF hold no vocabulary, only tensor names.
_LATER_PART_RANGE = 1 << 20
# Every published Hub repo has this file, so it tells "no config" from "no repo".
_ALWAYS_THERE = ".gitattributes"
# shortcut: registry entries carry no context length; every one of them
# (Qwen3, Llama 3.2, Mistral 0.3, Gemma 3) supports at least this.
_REGISTRY_CONTEXT = 32768
_DTYPE_BITS = {"float32": 32.0, "bfloat16": 16.0, "float16": 16.0}
_DTYPE_NAMES = {"float32": "fp32", "bfloat16": "bf16", "float16": "fp16"}
_GGUF_FILE_TYPES = {
    0: "F32", 1: "F16", 2: "Q4_0", 7: "Q8_0", 15: "Q4_K_M", 17: "Q5_K_M",
    18: "Q6_K", 30: "BF16",
}  # fmt: skip


class AnalyzerError(Exception):
    pass


class _OfflineError(Exception):
    pass


@dataclass(frozen=True)
class ModelArchitecture:
    name: str
    is_moe: bool
    total_params_b: float
    active_params_b: float
    num_experts: int
    experts_per_token: int
    shared_experts: int
    resident_params_b: float
    expert_params_b: float
    num_layers: int
    hidden_size: int
    num_kv_heads: int
    head_dim: int
    max_context: int
    quant: tuple[str, float]  # (method, bits per weight)
    weights_gb: float
    approximate: bool
    # kv_lora_rank + qk_rope_head_dim for multi-head latent attention, else 0.
    kv_latent_dim: int = 0
    moe_layers: int = 0  # layers holding routed experts
    # Where quant's bits come from: "exact" (declared), "derived" (bytes over
    # parameters) or "assumed" (a fallback, FS-004.3.10).
    bits_source: str = "exact"

    def expert_read_bytes(self, slices: int = 3) -> float:
        """Bytes of one routed expert in one layer, over `slices`: one read
        when an engine reads its gate, up and down matrices apart."""
        # A MoE built without a layer split counts every layer as MoE.
        layers = self.moe_layers or self.num_layers
        if not self.is_moe or not self.num_experts or not layers:
            return 0.0
        one = self.expert_params_b * 1e9 / (self.num_experts * layers)
        return one * self.quant[1] / 8 / slices

    def kv_bytes_per_token(self, cache_bits: int = 16) -> int:
        if self.kv_latent_dim:
            return self.num_layers * self.kv_latent_dim * cache_bits // 8
        return 2 * self.num_layers * self.num_kv_heads * self.head_dim * cache_bits // 8

    @classmethod
    def from_spec(
        cls, spec: ModelSpec, approximate: bool = False
    ) -> "ModelArchitecture":
        kv_dim = spec.kv_dim or spec.hidden_size
        head_dim = 128 if kv_dim % 128 == 0 else kv_dim
        moe = spec.experts
        in_experts = moe.params_b if moe else 0.0
        resident = spec.params_b - in_experts
        used = in_experts * moe.per_token / moe.count if moe else 0.0
        return cls(
            name=spec.name,
            is_moe=moe is not None,
            total_params_b=spec.params_b,
            active_params_b=resident + used,
            num_experts=moe.count if moe else 0,
            experts_per_token=moe.per_token if moe else 0,
            shared_experts=0,
            resident_params_b=resident,
            expert_params_b=in_experts,
            num_layers=spec.num_layers,
            hidden_size=spec.hidden_size,
            num_kv_heads=kv_dim // head_dim,
            head_dim=head_dim,
            max_context=moe.max_context if moe else _REGISTRY_CONTEXT,
            quant=(spec.quant or spec.dtype, spec.weights_gb * 8 / spec.params_b),
            weights_gb=spec.weights_gb,
            approximate=approximate,
            moe_layers=spec.num_layers if moe else 0,
            bits_source="derived",
        )


def analyze(
    model: str, offline: bool = False, files: Path | None = None
) -> ModelArchitecture:
    """Architecture of a Hub id, a local model directory or a GGUF file.

    A Hub GGUF is named `<org>/<repo>/<file>.gguf`, as in the registry.
    `files`: where the model's files are, when the name alone does not say.
    """
    if spec := find(model):
        return ModelArchitecture.from_spec(spec)
    local = files or Path(model)
    if os.path.isfile(local) and local.suffix == ".gguf":
        return _from_gguf(model, *_local_gguf(local))
    if os.path.isdir(local):
        return _from_card(model, _local_card(local))
    # A split GGUF is saved under its first part, whichever part is named.
    head, slash, file = model.rpartition("/")
    first = f"{head}{slash}{first_part(Path(file)).name}" if file else model
    card = _cached_card(first, offline)
    if card is None:
        return ModelArchitecture.from_spec(heuristic_spec(model), approximate=True)
    if "gguf" in card:
        return _from_gguf(model, card["gguf"], card["size"])
    return _from_card(model, card)


# ---- fetching -------------------------------------------------------------


def _local_card(d: Path) -> dict[str, Any] | None:
    try:
        card = {"config": json.loads((d / "config.json").read_text(encoding="utf-8"))}
        index = d / "model.safetensors.index.json"
        card["index"] = (
            json.loads(index.read_text(encoding="utf-8")) if index.exists() else None
        )
        single = d / "model.safetensors"
        if card["index"] is None and single.exists():
            card["index"] = _sized(os.path.getsize(single))
        return card if _valid(card) else None
    except (OSError, ValueError):
        return None


def _local_gguf(path: Path) -> tuple[dict[str, Any], int]:
    """The header and size of a GGUF file, over the parts of a split one here."""
    first, *later = gguf_parts(path)
    if not os.path.isfile(first):
        raise AnalyzerError(f"{first} is missing: it holds the model's details")
    found = []
    for part in (first, *filter(os.path.isfile, later)):
        try:
            with part.open("rb") as f:
                found.append((read_gguf(f), part.stat().st_size))
        except (
            OSError,
            EOFError,
            ValueError,
            OverflowError,
            MemoryError,
        ) as exc:
            raise AnalyzerError(f"{part} cannot be read as a GGUF: {exc}") from exc
    return _joined(found)


def _joined(parts: list[tuple[dict[str, Any], int]]) -> tuple[dict[str, Any], int]:
    """One header and size for a split GGUF: the first part's metadata, and the
    tensors and bytes of them all."""
    header = {
        "meta": parts[0][0]["meta"],
        "total": sum(h["total"] for h, _ in parts),
        "experts": sum(h["experts"] for h, _ in parts),
        "parts": len(parts),
    }
    return header, sum(size for _, size in parts)


def _get(
    model: str, filename: str, limit: int, byte_range: int | None = None
) -> tuple[bytes, str] | None:
    """(body, Content-Range) of a Hub file; None when the Hub answers 4xx."""
    url = (
        f"{HUB}{urllib.parse.quote(model, safe='/')}/resolve/main/"
        f"{urllib.parse.quote(filename, safe='/')}"
    )
    req = urllib.request.Request(url)
    if token := os.environ.get("HF_TOKEN"):
        _authorize(req, token)
    if byte_range:
        req.add_header("Range", f"bytes=0-{byte_range - 1}")
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            body = resp.read(limit + 1)
            headers = getattr(resp, "headers", None)
            content_range = headers.get("Content-Range", "") if headers else ""
    except urllib.error.HTTPError as exc:
        # Only these mean "not there"; 429 and 5xx are passing trouble.
        if exc.code in (401, 403, 404):
            return None
        raise _OfflineError(str(exc)) from exc
    except (urllib.error.URLError, OSError) as exc:
        raise _OfflineError(str(exc)) from exc
    if len(body) > limit and not byte_range:
        return None  # too big to be a card: treated as unusable
    return body, content_range


def _authorize(req: urllib.request.Request, token: str) -> None:
    """The token goes to the Hub only: a download redirects to another host,
    and urllib copies ordinary headers to a redirect."""
    req.add_unredirected_header("Authorization", f"Bearer {token}")


def _fetch_card(model: str) -> dict[str, Any] | None:
    """The model's card from the Hub; None when it has no usable one."""
    if model.endswith(".gguf"):
        return _fetch_gguf(model)
    got = _get(model, "config.json", MAX_CARD_BYTES)
    if got is None:
        token = os.environ.get("HF_TOKEN")
        access = check_access(model, token, _ALWAYS_THERE)
        if access == "gated":
            raise AnalyzerError(gated_help(model, bool(token)))
        if access == "missing":
            raise AnalyzerError(
                f"'{model}' was not found on Hugging Face "
                "(check the spelling; private repos also need HF_TOKEN)."
            )
        if access == "unknown":
            raise _OfflineError(model)
        return None
    try:
        card: dict[str, Any] = {"config": json.loads(got[0])}
        index = _get(model, "model.safetensors.index.json", MAX_CARD_BYTES)
        card["index"] = json.loads(index[0]) if index else None
        if card["index"] is None:
            # One byte of a single-file checkpoint: its Content-Range holds the
            # size. Without it the bits fall back (FS-004.3.10); never an error.
            got = None
            with contextlib.suppress(_OfflineError):
                got = _get(model, "model.safetensors", 1, byte_range=1)
            total = got[1].rpartition("/")[2] if got else ""
            card["index"] = _sized(int(total)) if total.isdigit() else None
    except ValueError:
        return None
    return card if _valid(card) else None


def _fetch_gguf(model: str) -> dict[str, Any] | None:
    parts = model.split("/", 2)
    if len(parts) < 3:
        raise AnalyzerError(
            f"No GGUF file at '{model}' (a Hub GGUF is org/repo/file.gguf)."
        )
    org, repo, filename = parts
    folder, slash, file = filename.rpartition("/")
    found: list[tuple[dict[str, Any], int]] = []
    for part in gguf_parts(Path(file)):
        ranges = (_LATER_PART_RANGE, *_GGUF_RANGES) if found else _GGUF_RANGES
        got = _fetch_part(f"{org}/{repo}", f"{folder}{slash}{part.name}", ranges)
        if got:
            found.append(got)
        elif not found:
            return None  # the first part holds the model's details
    header, size = _joined(found)
    return {"gguf": header, "size": size}


def _fetch_part(
    repo: str, filename: str, ranges: tuple[int, ...]
) -> tuple[dict[str, Any], int] | None:
    """(header, file size) of one GGUF file on the Hub; None without a usable one."""
    for size in ranges:
        got = _get(repo, filename, size, byte_range=size)
        if got is None:
            return None
        body, content_range = got
        try:
            header = read_gguf(io.BytesIO(body))
        except EOFError:
            continue
        except ValueError:
            return None
        total = content_range.rpartition("/")[2]
        return header, int(total) if total.isdigit() else len(body)
    return None


def _sized(total_size: int) -> dict[str, Any]:
    """The index of a checkpoint with no index: only its size."""
    return {"metadata": {"total_size": total_size}}


def _split_count(header: dict[str, Any]) -> int:
    return int((header.get("meta") or {}).get("split.count", 1))


def _valid(card: Any) -> bool:
    gguf = card.get("gguf") if isinstance(card, dict) else None
    if isinstance(gguf, dict) and "parts" not in gguf and _split_count(gguf) > 1:
        return False  # saved before every part was counted
    return (
        isinstance(card, dict)
        and isinstance(card.get("config"), dict)
        and isinstance(card.get("index"), dict | None)
    ) or (isinstance(card, dict) and isinstance(card.get("gguf"), dict))


def _cache_path(model: str) -> Path:
    return CONFIG_DIR / "models" / (re.sub(r"[^\w.-]", "--", model) + ".json")


def _cached_card(model: str, offline: bool) -> dict[str, Any] | None:
    """The card, from the cache when fresh (or when offline), else the Hub.

    A saved None means "no usable card": the heuristic is used for it.
    """
    path = _cache_path(model)
    saved, age = False, float("inf")
    cached: dict[str, Any] | None = None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if data["card"] is None or _valid(data["card"]):
            cached, age, saved = data["card"], time.time() - float(data["at"]), True
    except (OSError, ValueError, KeyError, TypeError):
        pass
    if saved and (offline or age < CACHE_MAX_AGE_S):
        return cached
    if offline:
        raise AnalyzerError(f"No saved details for '{model}', and offline.")
    try:
        card = _fetch_card(model)
    except _OfflineError as exc:
        if saved:
            return cached
        raise AnalyzerError(
            f"Could not reach Hugging Face for '{model}', and nothing is saved."
        ) from exc
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"at": time.time(), "card": card}), encoding="utf-8")
    except OSError:
        pass
    return card


# ---- config.json ----------------------------------------------------------


def _quant(cfg: dict[str, Any]) -> tuple[str, float | None, float]:
    """(method, declared bits or None, bits to assume when none can be derived)."""
    q = cfg.get("quantization_config") or {}
    method = str(q.get("quant_method", "")).lower()
    if method in ("awq", "gptq"):
        return method, float(q.get("bits", 4)), 16.0
    if method == "fp8":
        return "fp8", 8.0, 16.0
    if method == "bitsandbytes":
        return method, 4.0 if q.get("load_in_4bit") else 8.0, 16.0
    if method == "mxfp4":
        return method, 4.25, 16.0  # 4-bit values plus one 8-bit scale per 32
    groups = q.get("config_groups") or {}
    bits = [g.get("weights", {}).get("num_bits") for g in groups.values()]
    if bits and all(isinstance(b, int) for b in bits):  # compressed-tensors
        if len(set(bits)) == 1:
            return method, float(bits[0]), 16.0
        return method, None, float(max(bits))  # mixed: never sized smaller
    if method:
        return method, None, 16.0  # unrecognized: never taken as 8 bits
    dtype = str(cfg.get("torch_dtype") or cfg.get("dtype") or "")
    if dtype in _DTYPE_BITS:
        return _DTYPE_NAMES[dtype], _DTYPE_BITS[dtype], 16.0
    return dtype or "unknown", None, 16.0


def _from_card(name: str, card: dict[str, Any] | None) -> ModelArchitecture:
    if card is None:
        return ModelArchitecture.from_spec(heuristic_spec(name), approximate=True)
    try:
        return _parse_config(name, card["config"], card.get("index"))
    except (KeyError, TypeError, ValueError, ZeroDivisionError):
        return ModelArchitecture.from_spec(heuristic_spec(name), approximate=True)


def _parse_config(
    name: str, cfg: dict[str, Any], index: dict[str, Any] | None
) -> ModelArchitecture:
    cfg = {**cfg, **cfg.get("text_config", {})}  # multimodal: the language part
    hidden = int(cfg["hidden_size"])
    layers = int(cfg["num_hidden_layers"])
    heads = int(cfg["num_attention_heads"])
    kv_heads = int(cfg.get("num_key_value_heads") or heads)
    head_dim = int(cfg.get("head_dim") or hidden // heads)
    vocab = int(cfg.get("vocab_size", 0))
    experts = int(
        cfg.get("num_local_experts")
        or cfg.get("n_routed_experts")
        or cfg.get("num_experts")
        or 0
    )
    is_moe = experts > 1
    per_token = int(cfg.get("num_experts_per_tok") or 0) if is_moe else 0
    shared = int(cfg.get("n_shared_experts") or 0) if is_moe else 0
    if not is_moe:
        experts = 0
    latent = int(cfg.get("kv_lora_rank") or 0)
    latent_dim = latent + int(cfg.get("qk_rope_head_dim") or 0) if latent else 0
    sliding = bool(cfg.get("sliding_window")) and cfg.get("use_sliding_window", True)
    approximate = bool(sliding)

    inter = int(cfg.get("intermediate_size") or 0)
    expert_inter = int(cfg.get("moe_intermediate_size") or inter)
    # shortcut: MoE layers are all but the first `first_k_dense_replace`;
    # sparse-step layouts (Qwen2-MoE's decoder_sparse_step) count as all-MoE.
    moe_layers = layers - int(cfg.get("first_k_dense_replace") or 0) if is_moe else 0
    one_expert = 3 * hidden * expert_inter
    expert_params = one_expert * experts * moe_layers

    method, declared, fallback = _quant(cfg)
    attn = 2 * hidden * heads * head_dim + 2 * hidden * kv_heads * head_dim
    shared_inter = int(cfg.get("shared_expert_intermediate_size") or 0)
    moe_mlp = expert_params / max(moe_layers, 1) + hidden * experts
    moe_mlp += shared_inter * 3 * hidden or shared * one_expert
    mlp = (layers - moe_layers) * 3 * hidden * inter + moe_layers * moe_mlp
    embed = vocab * hidden * (1 if cfg.get("tie_word_embeddings") else 2)
    counted = layers * attn + mlp + embed

    total_size = ((index or {}).get("metadata") or {}).get("total_size")
    bits_source = "exact"
    if declared is None:
        derived = float(total_size) * 8 / counted if total_size and counted else 0
        bits_source = "derived" if 1 <= derived <= 32 else "assumed"
        declared = derived if bits_source == "derived" else fallback
    quant = (method, declared)
    total = 0.0
    if total_size:
        # shortcut: one bit width for every tensor; AWQ and GPTQ keep embeddings
        # in 16 bits, so their count comes out a little high.
        total = float(total_size) * 8 / quant[1]
        if quant[0] == "mxfp4" and is_moe:
            # MXFP4 checkpoints quantize only the experts; the rest stays bf16.
            expert_bytes = expert_params * quant[1] / 8
            total = expert_params + (float(total_size) - expert_bytes) / 2
        weights_gb = float(total_size) / 1e9
    # Fewer than the experts alone: the index is wrong (GLM-4.5 records its
    # parameter count there), so count from the config instead.
    if total <= expert_params:
        # MLA attention has other shapes; the GQA count is close, not exact.
        approximate = approximate or bool(latent) or bool(total_size)
        total = counted
        weights_gb = total * quant[1] / 8 / 1e9
    resident = total - expert_params
    active = resident + per_token * one_expert * moe_layers
    return ModelArchitecture(
        name=name,
        is_moe=is_moe,
        total_params_b=total / 1e9,
        active_params_b=active / 1e9,
        num_experts=experts,
        experts_per_token=per_token,
        shared_experts=shared,
        resident_params_b=resident / 1e9,
        expert_params_b=expert_params / 1e9,
        num_layers=layers,
        hidden_size=hidden,
        num_kv_heads=kv_heads,
        head_dim=head_dim,
        max_context=int(cfg.get("max_position_embeddings") or 0),
        quant=quant,
        weights_gb=weights_gb,
        approximate=approximate,
        kv_latent_dim=latent_dim,
        moe_layers=moe_layers,
        bits_source=bits_source,
    )


# ---- GGUF -----------------------------------------------------------------


def _take(f: IO[bytes], n: int) -> bytes:
    chunk = f.read(n)
    if len(chunk) < n:
        raise EOFError("GGUF header is longer than what was read")
    return chunk


_SCALARS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?"}
_SCALARS |= {10: "Q", 11: "q", 12: "d"}


def _gguf_value(f: IO[bytes], kind: int) -> Any:
    if kind in _SCALARS:
        fmt = "<" + _SCALARS[kind]
        return struct.unpack(fmt, _take(f, struct.calcsize(fmt)))[0]
    if kind == 8:
        (n,) = struct.unpack("<Q", _take(f, 8))
        return _take(f, n).decode("utf-8", "replace")
    if kind == 9:
        item, count = struct.unpack("<IQ", _take(f, 12))
        for _ in range(count):
            _gguf_value(f, item)  # arrays (the vocabulary) are skipped
        return None
    raise ValueError(f"unknown GGUF value type {kind}")


def read_gguf(f: IO[bytes]) -> dict[str, Any]:
    """Metadata and parameter counts from a GGUF header."""
    if _take(f, 4) != b"GGUF":
        raise ValueError("not a GGUF file")
    version, n_tensors, n_kv = struct.unpack("<IQQ", _take(f, 20))
    if version < 2:
        raise ValueError("GGUF v1 is not supported")
    meta: dict[str, Any] = {}
    for _ in range(n_kv):
        key = _gguf_value(f, 8)
        (kind,) = struct.unpack("<I", _take(f, 4))
        value = _gguf_value(f, kind)
        if value is not None:
            meta[key] = value
    total = experts = 0
    for _ in range(n_tensors):
        name = _gguf_value(f, 8)
        (dims,) = struct.unpack("<I", _take(f, 4))
        count = 1
        for d in struct.unpack(f"<{dims}Q", _take(f, 8 * dims)):
            count *= d
        _take(f, 12)  # type, offset
        total += count
        if "_exps" in name:
            experts += count
    return {"meta": meta, "total": total, "experts": experts}


def _from_gguf(name: str, header: dict[str, Any], size: int) -> ModelArchitecture:
    meta = header["meta"]
    arch = meta.get("general.architecture", "")

    def key(k: str, default: int = 0) -> int:
        return int(meta.get(f"{arch}.{k}", default))

    total, expert_params = int(header["total"]), int(header["experts"])
    experts = key("expert_count")
    per_token = key("expert_used_count")
    is_moe = experts > 1
    heads = key("attention.head_count", 1)
    hidden = key("embedding_length")
    latent = key("attention.kv_lora_rank")
    rope = key("rope.dimension_count")
    resident = total - expert_params
    active = resident + (expert_params * per_token / experts if is_moe else 0)
    ftype = meta.get("general.file_type")
    method = _GGUF_FILE_TYPES.get(ftype, f"gguf-type-{ftype}")
    return ModelArchitecture(
        name=name,
        is_moe=is_moe,
        total_params_b=total / 1e9,
        active_params_b=active / 1e9,
        num_experts=experts if is_moe else 0,
        experts_per_token=per_token if is_moe else 0,
        shared_experts=key("expert_shared_count") if is_moe else 0,
        resident_params_b=resident / 1e9,
        expert_params_b=expert_params / 1e9,
        num_layers=key("block_count"),
        hidden_size=hidden,
        num_kv_heads=key("attention.head_count_kv", heads),
        head_dim=key("attention.key_length", hidden // heads),
        max_context=key("context_length"),
        quant=(method, size * 8 / total if total else 0.0),
        weights_gb=size / 1e9,
        # A part that is not there is missing from the counts.
        approximate=_split_count(header) > header.get("parts", 1),
        kv_latent_dim=latent + rope if latent else 0,
        moe_layers=key("block_count") - key("leading_dense_block_count")
        if is_moe
        else 0,
        bits_source="derived",
    )

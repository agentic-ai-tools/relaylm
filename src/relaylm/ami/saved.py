"""The configuration `relaylm optimize` found, as `optimized` in config.yml
(FS-013.3.30). It holds names, settings and figures, never a path or a prompt."""

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from relaylm.ami import profiler
from relaylm.ami.optimize import Result, Workload
from relaylm.container.vllm import VLLMOverrides
from relaylm.models.download import cache_dir, gguf_file
from relaylm.models.registry import ModelSpec, dump_spec, find, load_spec
from relaylm.models.selector import Backend

KEY = "optimized"


@dataclass(frozen=True)
class Profile:
    spec: ModelSpec
    backend: Backend
    overrides: VLLMOverrides  # without the file, which is looked up each time
    title: str  # "coding, balanced"
    tps: float
    engine_version: str | None


def machine_key(folder: Path | None = None) -> str:
    """This machine's processor and GPUs. Not the disk: Linux may number it
    differently after a restart."""
    key = profiler.machine(profiler.hardware_key(folder or cache_dir()))
    return key.rpartition("|")[0]


def overrides(r: Result, model_file: str | None = None) -> VLLMOverrides:
    """The server arguments of a tested configuration."""
    c = r.candidate
    return VLLMOverrides(
        max_model_len=c.context,
        kv_cache=r.settings.kv_cache,
        ubatch=r.settings.ubatch,
        threads=r.settings.threads,
        placed=c.placed or None,
        model_file=model_file,
    )


def dump(
    r: Result, workload: Workload, objective: str, engine_version: str | None
) -> dict[str, Any]:
    """What to save for the winner `r`."""
    c = r.candidate
    if r.bench is None:
        raise ValueError("only a measured configuration can be saved")
    engine = {
        "context": c.context,
        "kv_cache": r.settings.kv_cache,
        "ubatch": r.settings.ubatch,
        "threads": r.settings.threads,
        "placed": c.placed or None,
    }
    out: dict[str, Any] = {
        "workload": workload.name,
        "objective": objective,
        "model": c.spec.name,
        "backend": c.backend,
        **{k: v for k, v in engine.items() if v is not None},
        "measured": {
            "ttft_s": round(r.bench.ttft_s, 2),
            "decode_tps": round(r.bench.decode_tps, 1),
            "peak_gpu_gb": None if r.peak_gb is None else round(r.peak_gb, 1),
            "confidence": r.bench.confidence,
        },
        "machine": machine_key(),
        "engine_version": engine_version,
        "date": datetime.now(UTC).date().isoformat(),
    }
    if c.backend == "llamacpp":
        repo, name = c.spec.gguf_repo_file
        out["gguf"] = {
            "repo": repo,
            "file": name,
            "commit": c.spec.gguf_commit,
            "sha256": gguf_file(c.spec).sha256,
            "size": gguf_file(c.spec).size,
        }
        if find(c.spec.name) is None:  # found on Hugging Face
            out["spec"] = dump_spec(c.spec)
    return out


def load(doc: Any) -> Profile | str:
    """The saved profile, or why it cannot be used (FS-013.3.32)."""
    try:
        if doc["machine"] != machine_key():
            return "it was made on another machine"
        backend: Backend = "vllm" if doc["backend"] == "vllm" else "llamacpp"
        spec = find(doc["model"])
        if spec is None and "spec" in doc and backend == "llamacpp":
            spec = load_spec(doc["model"], doc)
        elif spec is not None and backend == "llamacpp":
            spec = _with_file(spec, doc["gguf"])
        if spec is None:
            return f"RelayLM no longer lists {doc['model']} with that file"
        made = VLLMOverrides(
            max_model_len=int(doc["context"]),
            kv_cache=doc.get("kv_cache"),
            ubatch=doc.get("ubatch"),
            threads=doc.get("threads"),
            placed=doc.get("placed"),
        )
        title = f"{doc['workload']}, {doc['objective']}"
        tps = float(doc["measured"]["decode_tps"])
        return Profile(spec, backend, made, title, tps, doc.get("engine_version"))
    except (LookupError, TypeError, ValueError, AttributeError):
        return "it cannot be read"


def _with_file(spec: ModelSpec, gguf: Mapping[str, Any]) -> ModelSpec | None:
    for file in spec.gguf_files:
        if (file.name, file.sha256) == (gguf["file"], gguf["sha256"]):
            return spec.with_file(file)
    return None

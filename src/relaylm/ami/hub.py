"""Models for a workload, found on Hugging Face when `relaylm optimize` runs
(FS-013.3.38 to FS-013.3.41).

What the Hub answers is written by strangers: names are checked against a
pattern, texts are cleaned before they are shown, and only files of known
publishers are taken. Nothing about the user or the machine is sent, and no
token.

shortcut: the publishers are a fixed list; make it configurable when users ask
for others.
"""

import io
import json
import re
import time
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from dataclasses import dataclass, replace
from http.client import HTTPException
from typing import Any

from relaylm.ami.analyzer import ModelArchitecture, _from_gguf, read_gguf
from relaylm.ami.optimize import WORKLOADS
from relaylm.engines import LLAMACPP_ARCHITECTURES
from relaylm.models.registry import (
    REGISTRY,
    Experts,
    GgufFile,
    ModelSpec,
    heuristic_spec,
)

HUB = "https://huggingface.co"
# Whose files are taken, the first one first when several have the same model.
PUBLISHERS = (
    "Qwen", "google", "tencent", "ibm-granite", "ggml-org", "unsloth", "bartowski",
)  # fmt: skip
_REPACKAGERS = ("ggml-org", "unsloth", "bartowski")
# The Hub's own tasks cover only translation and summarization; the other tags
# are the uploaders'. `chat` and `documents` are what general models are for.
TAGS: dict[str, tuple[str, ...]] = {
    "coding": ("code", "coder"),
    "evaluation": ("evaluation", "judge"),
    "red-teaming": ("red-teaming", "red-team", "cybersecurity", "security"),
    "translation": ("translation",),
    "summarization": ("summarization",),
    "clinical": ("medical", "clinical"),
    "financial": ("finance", "financial"),
    "research": ("science", "research"),
    "education": ("education", "math"),
}
LIMIT_S = 20.0  # for the whole search
_ANSWERS_IN_TEXT = {
    "text-generation", "text2text-generation", "translation", "summarization",
    "question-answering", "image-text-to-text", "any-to-any",
}  # fmt: skip
_UNCENSORED = re.compile(
    r"uncensored|abliterat|heretic|decensor|unfiltered|jailbroken|derestrict", re.I
)
_FIELDS = ("gguf", "tags", "sha", "gated", "pipeline_tag", "cardData")
_REPO = re.compile(r"[\w.-]+/[\w.-]+")
_FILE = re.compile(r"[\w.-]+-(Q4_K_M|Q5_K_M|Q6_K|Q8_0)\.gguf", re.I)
_PART = re.compile(r"-\d{5}-of-\d{5}")
# "A3B": billions of active parameters, in the names of mixtures of experts.
_ACTIVE = re.compile(r"-A(\d+(?:\.\d+)?)B(?![a-z0-9])", re.I)
_PER_SEARCH = 20
_HEADERS = 6  # models whose header is read: 8 MiB or more each
_RANGES = (8 << 20, 64 << 20)
_MAX_ANSWER = 16 << 20


class HubError(Exception):
    """Nothing could be found, and why."""


@dataclass(frozen=True)
class Found:
    """A model from the search, with what the question before a download names."""

    spec: ModelSpec
    publisher: str
    origin: str  # the model its card says it was made from, or ""
    license: str
    tag: str  # which of the workload's tags it has
    uncensored: bool

    def __str__(self) -> str:
        made = f"made from {self.origin}, " if self.origin else ""
        if not made and self.publisher in _REPACKAGERS:
            made = "maker not stated, "
        mark = "uncensored, " if self.uncensored else ""
        return (
            f"{mark}{made}files by {self.publisher}, license {self.license}, "
            f"tagged '{self.tag}' by its uploader"
        )


def _clean(text: Any, limit: int = 60) -> str:
    """Text of a stranger, fit for a terminal line."""
    return re.sub(r"[^\w .,:/+()-]", "", str(text))[:limit].strip()


class _Hub:
    """Requests that all end within one time limit."""

    def __init__(self, limit_s: float) -> None:
        self.end = time.monotonic() + limit_s

    def left(self) -> float:
        return self.end - time.monotonic()

    def get(self, path: str, first_bytes: int | None = None) -> bytes:
        left = self.left()
        if left <= 0:
            raise TimeoutError("the search took too long")
        request = urllib.request.Request(f"{HUB}/{path}")
        if first_bytes:
            request.add_header("Range", f"bytes=0-{first_bytes - 1}")
        most = first_bytes or _MAX_ANSWER
        out = bytearray()
        with urllib.request.urlopen(request, timeout=min(left, 10)) as reply:
            while len(out) < most and (chunk := reply.read(1 << 18)):
                out += chunk
                if self.left() <= 0:
                    raise TimeoutError("the search took too long")
        return bytes(out[:most])

    def models(self, publisher: str, tag: str) -> list[dict[str, Any]]:
        query = [("author", publisher), ("filter", tag), ("filter", "gguf"),
                 ("sort", "downloads"), ("direction", "-1"),
                 ("limit", str(_PER_SEARCH)),
                 *(("expand[]", f) for f in _FIELDS)]  # fmt: skip
        found = json.loads(self.get(f"api/models?{urllib.parse.urlencode(query)}"))
        return [m for m in found if isinstance(m, dict)]

    def files(self, repo: str, commit: str) -> tuple[GgufFile, ...]:
        """Its whole GGUF files in the quantizations we use, smallest first."""
        out = {}
        for f in json.loads(self.get(f"api/models/{repo}/tree/{commit}")):
            match = _FILE.fullmatch(str(f.get("path")))
            sha = str((f.get("lfs") or {}).get("oid"))
            if not match or _PART.search(f["path"]):
                continue
            if re.fullmatch(r"[0-9a-f]{64}", sha) and int(f["size"]) > 0:
                file = GgufFile(f["path"], int(f["size"]), sha)
                out[match[1].upper()] = file
        return tuple(sorted(out.values(), key=lambda f: f.size))

    def layout(self, repo: str, commit: str, file: GgufFile) -> ModelArchitecture:
        """Its size and layout, from the first bytes of the file."""
        for size in _RANGES:
            data = self.get(f"{repo}/resolve/{commit}/{file.name}", size)
            try:
                header = read_gguf(io.BytesIO(data))
            except EOFError:
                continue
            return _from_gguf(repo, header, file.size)
        raise ValueError("its header is too long")


def refusal(model: dict[str, Any], workload: str, context: int) -> str | None:
    """Why a model of the search is no candidate, or None (FS-013.3.41)."""
    try:
        return _refusal(model, workload, context)
    except (AttributeError, LookupError, TypeError, ValueError):
        return "its details are malformed"


def _refusal(model: dict[str, Any], workload: str, context: int) -> str | None:
    gguf = model.get("gguf") or {}
    tags = [str(t).lower() for t in model.get("tags") or []]
    if not _REPO.fullmatch(str(model.get("id"))):
        return "its name is odd"
    if str(model["id"]).split("/")[0] not in PUBLISHERS:
        return "its publisher is not on the list"
    if not re.fullmatch(r"[0-9a-f]{40}", str(model.get("sha"))):
        return "it names no commit"
    if model.get("gated") is not False:
        return "it needs a license step"
    if not gguf.get("chat_template"):
        return "it has no chat template"
    if WORKLOADS[workload].tools and "tools" not in str(gguf["chat_template"]):
        return "its chat template knows no tools"
    if gguf.get("architecture") not in LLAMACPP_ARCHITECTURES:
        return "llama.cpp does not know its architecture"
    if not _number(gguf.get("total")):
        return "its size is unknown"
    if not (length := _number(gguf.get("context_length"))) or length < context:
        return "its context is too short"
    if (task := model.get("pipeline_tag")) and task not in _ANSWERS_IN_TEXT:
        return "it does not answer in text"
    if {"merge", "mergekit"} & {*tags} or any(":merge:" in t for t in tags):
        return "it is a merge of several models"
    if _is_uncensored(model) and workload != "red-teaming":
        return "it is uncensored"
    return None


def _number(value: Any) -> float | None:
    good = isinstance(value, int | float) and not isinstance(value, bool)
    return float(value) if good and 0 < value < 1e15 else None


def _bases(model: dict[str, Any]) -> list[str]:
    base = (model.get("cardData") or {}).get("base_model") or []
    return [str(b) for b in (base if isinstance(base, list) else [base])]


def _is_uncensored(model: dict[str, Any]) -> bool:
    words = [model["id"], *(model.get("tags") or []), *_bases(model)]
    return any(_UNCENSORED.search(str(w)) for w in words)


def _guess(model: dict[str, Any]) -> ModelSpec:
    """Its size before its header is read, to leave out what cannot run here."""
    gguf, name = model["gguf"], str(model["id"])
    total = float(gguf["total"]) / 1e9
    spec = replace(heuristic_spec(f"x-{total:.1f}B"), name=name, params_b=total)
    active = _ACTIVE.search(name)
    if active or "moe" in str(gguf["architecture"]):
        used = min(float(active[1]) / total, 1.0) if active else 0.1
        spec = replace(
            spec, experts=Experts(1000, max(1, int(used * 1000)), total * 0.95, 0)
        )
    file = GgufFile(f"{name.split('/')[1]}-Q4_K_M.gguf", int(total * 0.61e9), "")
    first = f"{name}/{file.name}"
    return replace(spec, gguf=first, gguf_files=(file,), auto=False)


def _spec(
    repo: str, commit: str, files: Sequence[GgufFile], arch: ModelArchitecture
) -> ModelSpec:
    """The numbers the sizing code needs, as a registry entry has them."""
    if not (arch.num_layers > 0 and arch.hidden_size > 0 and arch.total_params_b > 0):
        raise ValueError("its header does not say how large it is")
    kv_dim = arch.kv_latent_dim // 2 or arch.num_kv_heads * arch.head_dim
    experts = None
    if arch.is_moe:
        experts = Experts(
            arch.num_experts,
            arch.experts_per_token,
            arch.expert_params_b,
            arch.max_context,
        )
    return ModelSpec(
        name=repo,
        params_b=round(arch.total_params_b, 2),
        hidden_size=arch.hidden_size,
        num_layers=arch.num_layers,
        gguf=f"{repo}/{files[0].name}",
        gguf_gb=round(files[0].size / 1e9, 2),
        gguf_files=tuple(files),
        gguf_commit=commit,
        kv_dim=kv_dim,
        experts=experts,
        auto=False,
    )


def _one_each(models: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Without what the registry has, and each model from one publisher only."""
    ours = {s.name for s in REGISTRY} | {s.gguf_repo_file[0] for s in REGISTRY}
    kept: dict[str, dict[str, Any]] = {}
    for m in sorted(models, key=lambda m: PUBLISHERS.index(m["id"].split("/")[0])):
        repo = str(m["id"])
        base = next(iter(_bases(m)), repo.removesuffix("-GGUF"))
        if repo not in ours and base not in ours:
            kept.setdefault(base.lower(), m)
    return list(kept.values())


def search(
    workload: str,
    context: int,
    could_run: Callable[[ModelSpec], bool],
    limit_s: float = LIMIT_S,
) -> list[Found]:
    """Models made for `workload` that `could_run` says this machine can use.
    `HubError` when the Hub does not answer in time or has none."""
    tags = TAGS.get(workload, ())
    if not tags:
        return []
    hub = _Hub(limit_s)
    pool = ThreadPoolExecutor(8)
    try:
        asked = {pool.submit(hub.models, p, t) for p in PUBLISHERS for t in tags}
        seen: dict[str, dict[str, Any]] = {}
        failed = _collect(
            asked,
            hub,
            lambda models: seen.update({str(m.get("id")): m for m in models}),
        )
        if failed and not seen:
            raise HubError(f"Hugging Face did not answer ({failed})")
        good = [m for m in seen.values() if refusal(m, workload, context) is None]
        guessed = [(m, _guess(m)) for m in _one_each(good)]
        runs = [(m, s) for m, s in guessed if could_run(s)]
        runs.sort(key=lambda r: r[1].params_b, reverse=True)
        details = {pool.submit(_look, hub, m, tags) for m, _ in runs[:_HEADERS]}
        found: list[Found] = []
        failed = _collect(details, hub, found.append)
        if not found:
            why = f" ({failed})" if failed else ""
            raise HubError(f"Hugging Face has none that fits{why}")
        return sorted(found, key=lambda f: f.spec.params_b, reverse=True)
    finally:
        pool.shutdown(wait=False, cancel_futures=True)


def _collect(asked: set[Future[Any]], hub: _Hub, take: Callable[[Any], object]) -> str:
    """Give `take` each answer that comes in time; one reason for the others."""
    failed = ""
    try:
        for done in as_completed(asked, timeout=max(0.0, hub.left())):
            try:
                take(done.result())
            except (OSError, HTTPException, ValueError, LookupError, TypeError,
                    AttributeError, ArithmeticError, EOFError) as exc:  # fmt: skip
                failed = _clean(exc, 100) or type(exc).__name__
    except TimeoutError:
        failed = "too slow"
    return failed


def _look(hub: _Hub, model: dict[str, Any], tags: Sequence[str]) -> Found:
    repo, commit = str(model["id"]), str(model["sha"])
    files = hub.files(repo, commit)
    if not files:
        raise ValueError(f"{repo} has no file of a kind RelayLM uses")
    spec = _spec(repo, commit, files, hub.layout(repo, commit, files[0]))
    publisher = repo.split("/")[0]
    has = [str(t).lower() for t in model.get("tags") or []]
    licensed = (model.get("cardData") or {}).get("license")
    return Found(
        spec,
        publisher,
        _clean(next(iter(_bases(model)), "")),
        _clean(licensed) if licensed else "not stated",
        next((t for t in tags if t in has), tags[0]),
        _is_uncensored(model),
    )

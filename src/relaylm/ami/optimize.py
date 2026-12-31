"""What `relaylm optimize` tests and which result wins (FS-013).

Pure functions. Only `search` runs anything: the `test` and `fetch` it is given.

shortcut: two settings are tried one after the other, not every combination;
search them together if they turn out to interact.
shortcut: the workloads' goals are fixed numbers chosen by judgment; make them
configurable if users disagree with them.
"""

import math
import re
import time
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

from relaylm.ami.analyzer import ModelArchitecture
from relaylm.ami.bench import BenchResult
from relaylm.ami.estimator import History, estimate
from relaylm.ami.planner import Plan
from relaylm.ami.profiler import MemoryTopology
from relaylm.models.registry import KV_CACHE, ModelSpec
from relaylm.models.selector import (
    AGENT_MIN_PARAMS_B,
    MIN_AWQ_COMPUTE_CAP,
    SAFETY_MARGIN,
    Backend,
)

OBJECTIVES = ("balanced", "quality", "speed")
MAX_TESTS = 8
MAX_TEST_S = 15 * 60.0
MAX_DOWNLOADS = 2
KEEP_BELOW = 0.95  # a step is kept when it leaves less of the turn time
UBATCH = 2048
# Enough to use a desktop's memory. In a virtual machine, Docker Desktop's too,
# llama.cpp starts one per core and they wait for each other: 3 tokens/s, not 60.
THREADS = 8
_LOOSER = 4  # how much looser `quality` takes the goals
_MADE_FOR = 1.25
_FIT_MARGIN_GB = 1.0  # what llama.cpp's --fit leaves free on the GPU


@dataclass(frozen=True)
class Workload:
    name: str
    about: str
    contexts: tuple[int, ...]  # the first that a model runs well at
    prompt: int
    reply: int
    ttft_s: float
    tps: float
    tools: bool = False  # useless without tool calls
    private: bool = False  # ask whether prompts must stay on this machine

    def goals(self, objective: str) -> tuple[float, float]:
        """(seconds to the first token, tokens a second)"""
        by = _LOOSER if objective == "quality" else 1
        return self.ttft_s * by, self.tps / by


_LONG, _SHORT, _EITHER = (32768,), (16384,), (32768, 16384)
WORKLOADS = {
    w.name: w
    for w in (
        Workload("coding", "Coding agents", _EITHER, 8000, 256, 15, 20, tools=True),
        Workload("chat", "General conversation", _SHORT, 500, 256, 2, 10),
        Workload("documents", "Questions about long texts", _LONG, 24000, 512, 60, 10),
        Workload("evaluation", "Judging the output of other models",
                 _SHORT, 4000, 256, 10, 10),
        Workload("red-teaming", "Authorized security and safety testing",
                 _SHORT, 1000, 512, 5, 10),
        Workload("translation", "Translating text", _SHORT, 1000, 1000, 5, 15),
        Workload("summarization", "Shortening long texts", _LONG, 24000, 512, 60, 10),
        Workload("clinical", "Medical texts and questions",
                 _EITHER, 8000, 512, 30, 10, private=True),
        Workload("financial", "Financial texts and questions",
                 _EITHER, 8000, 512, 30, 10, private=True),
        Workload("research", "Scientific papers and questions",
                 _LONG, 24000, 1000, 60, 10),
        Workload("education", "Teaching and exercises", _SHORT, 1000, 512, 3, 10),
    )
}  # fmt: skip


@dataclass(frozen=True)
class Settings:
    """Engine settings that differ from setup's; None: as setup runs it."""

    ubatch: int | None = None
    kv_cache: str | None = None
    threads: int | None = None


@dataclass(frozen=True)
class Candidate:
    spec: ModelSpec  # for llama.cpp, with the GGUF file it stands for
    backend: Backend
    context: int
    plan: Plan
    tps: float | None  # estimated; None: unknown
    on_disk: bool = False
    made_for: bool = False
    ours: bool = False  # made for the workload, and in RelayLM's own list
    f16_fits: bool = False  # with an f16 KV cache, in the same place
    fewer_threads: bool = False  # part of it runs on more cores than THREADS

    @property
    def placed(self) -> bool:
        """llama.cpp decides what goes on the GPU: not everything fits."""
        return self.plan.policy == "gpu-layers"

    @property
    def label(self) -> str:
        """What the telemetry log and `fit` call it."""
        return self.spec.gguf_name if self.backend == "llamacpp" else self.spec.name

    @property
    def size_gb(self) -> float:
        """The download, decimal GB."""
        spec = self.spec
        return spec.gguf_gb if self.backend == "llamacpp" else spec.weights_gb

    @property
    def quality(self) -> tuple[bool, float, float]:
        """Our own model for the workload, then by size: parameters, then bits
        per weight (FS-013.3.9)."""
        params = self.spec.params_b
        counted = params * (_MADE_FOR if self.made_for else 1)
        return self.ours, counted, self.size_gb * 8 / params


@dataclass(frozen=True)
class Result:
    candidate: Candidate
    settings: Settings
    bench: BenchResult | None = None
    tools: bool = False
    peak_gb: float | None = None
    error: str = ""
    too_slow: bool = False  # it ran, but not one prompt was done in time

    def turn_s(self, workload: Workload) -> float:
        """What the user waits for: the first token, then the whole reply."""
        if self.bench is None:
            return math.inf
        return self.bench.ttft_s + workload.reply / self.bench.decode_tps


@dataclass
class Found:
    results: list[Result] = field(default_factory=list)
    stopped: str = ""  # which limit ended the search


def matches(asked: str, name: str) -> bool:
    """Whether every part of `asked` begins a part of `name` (FS-013.3.2)."""
    wanted, parts = (
        [p for p in re.split(r"[/_-]", s.lower()) if p] for s in (asked, name)
    )
    return bool(wanted) and all(any(p.startswith(w) for p in parts) for w in wanted)


def place(
    spec: ModelSpec,
    backend: Backend,
    topo: MemoryTopology,
    context: int,
    cache: str = KV_CACHE,
) -> Plan | None:
    """Where the engine puts the model at `context`; None when it does not fit.

    Sizes and margin are the ones `setup` picks by. A model too big for the GPU
    is split as llama.cpp's --fit does: what every token reads goes first."""
    gpu = topo.gpus[0].vram_free_gb * SAFETY_MARGIN if topo.gpus else None
    ram = topo.ram_free_gb * SAFETY_MARGIN
    if backend == "vllm":
        need = spec.min_runtime_gb(context)
        weights, kv = spec.weights_gb, spec.kv_bytes_per_token * context / 1024**3
        if gpu is None or need > gpu or spec.min_ram_gb > topo.ram_total_gb:
            return None
    else:
        need = spec.gguf_runtime_gb(context, cache)
        weights, kv = spec.gguf_weights_gb, spec.gguf_kv_gb(context, cache)
    moe = spec.experts
    experts = weights * moe.params_b / spec.params_b if moe else 0.0
    parts = {"resident": weights - experts, "experts": experts, "kv": kv}
    if gpu is None:
        if need > ram:
            return None
        return Plan("ram-resident", context, _in("ram", parts))
    if need <= gpu:
        return Plan("all-gpu", context, _in("gpu", parts))
    room = max(0.0, gpu - _FIT_MARGIN_GB - (need - weights - kv))
    if experts and parts["resident"] + kv <= room:
        there = {**parts, "experts": room - parts["resident"] - kv}
    else:
        there = {k: gb * room / (weights + kv) for k, gb in parts.items()}
    rest = {k: gb - there[k] for k, gb in parts.items()}
    if sum(rest.values()) > ram:
        return None
    return Plan("gpu-layers", context, _in("gpu", there) + _in("ram", rest))


def _in(tier: str, parts: Mapping[str, float]) -> tuple[tuple[str, str, float], ...]:
    return tuple((part, tier, gb) for part, gb in parts.items() if gb > 0)


def _arch(spec: ModelSpec, backend: Backend) -> ModelArchitecture:
    arch = ModelArchitecture.from_spec(spec)
    if backend == "vllm":
        return arch
    bits = spec.gguf_gb * 8 / spec.params_b
    return replace(
        arch,
        name=spec.gguf_name,
        quant=(spec.gguf_quant, bits),
        weights_gb=spec.gguf_gb,
    )


def candidates(
    specs: Sequence[ModelSpec],
    topo: MemoryTopology,
    workload: Workload,
    engines: Sequence[Backend],
    *,
    on_disk: Callable[[Candidate], bool],
    histories: Mapping[str, History] | None = None,
    made_for: Collection[str] = (),
    named: bool = False,
) -> list[Candidate]:
    """Every model that fits, in each quantization, on the engine `setup` would
    use (`engines[0]`); on the others only with its files on disk. `topo` counts
    the memory of the servers to be paused as free. `made_for`: the names that a
    search found for this workload."""
    found = []
    for spec in specs:
        ours = spec.coding and workload.tools
        made = ours or spec.name in made_for
        builds: list[tuple[ModelSpec, Backend]] = [
            (spec.with_file(f), "llamacpp") for f in spec.gguf_files
        ]
        only_gguf = bool(builds) and not spec.auto  # FS-013.3.36
        if not only_gguf:
            builds.append((spec, "vllm"))
        for build, backend in builds:
            if backend not in engines and not only_gguf:
                continue
            c = _fitting(build, backend, topo, workload, (histories or {}).get(backend))
            if c is None:
                continue
            c = replace(c, made_for=made, ours=ours)
            c = replace(c, on_disk=on_disk(c))
            if backend == engines[0] or only_gguf or c.on_disk:
                found.append(c)
    if not named and (big := [c for c in found if _big(c)]):
        return big
    return found


def _big(c: Candidate) -> bool:
    return c.spec.params_b >= AGENT_MIN_PARAMS_B


def _fitting(
    spec: ModelSpec,
    backend: Backend,
    topo: MemoryTopology,
    workload: Workload,
    history: History | None,
) -> Candidate | None:
    """The model at the workload's first context where it meets the speed goal,
    else at the first where it fits at all."""
    arch = _arch(spec, backend)
    if not topo.gpus and arch.active_params_b > topo.cpu_cores:
        return None  # setup's rule: it reads prompts too slowly
    cap = topo.gpus[0].compute_cap if topo.gpus else None
    if spec.quant == "awq" and cap is not None and cap < MIN_AWQ_COMPUTE_CAP:
        return None
    first = None
    for context in workload.contexts:
        plan = place(spec, backend, topo, context)
        if plan is None or arch.max_context and arch.max_context < context:
            continue
        est = estimate(plan, arch, topo, history)
        f16 = place(spec, backend, topo, context, "f16")
        c = Candidate(
            spec, backend, context, plan, est.trusted_tps if est else None,
            f16_fits=f16 is not None and f16.policy == plan.policy,
            fewer_threads=plan.policy != "all-gpu" and topo.cpu_cores > THREADS,
        )  # fmt: skip
        if c.tps is not None and c.tps >= workload.tps:
            return c
        first = first or c
    return first


def shortlist(
    found: Sequence[Candidate], workload: Workload, objective: str
) -> list[Candidate]:
    """What is worth testing, the most promising first (FS-013.3.11)."""
    goal = workload.goals(objective)[1]

    def speed(c: Candidate) -> float:
        return -1.0 if c.tps is None else c.tps

    fast = [c for c in found if speed(c) >= goal]
    if not fast:
        return sorted(found, key=speed, reverse=True)[:1]
    if objective == "speed":
        return sorted(fast, key=speed, reverse=True)

    def rank(c: Candidate) -> tuple[Any, ...]:
        # Of two equal ones, not the one made for something else.
        return c.quality, c.made_for or not c.spec.coding, speed(c)

    return sorted(fast, key=rank, reverse=True)


def meets(r: Result, workload: Workload, objective: str) -> bool:
    ttft, tps = workload.goals(objective)
    return (
        _can_win(r, workload)
        and r.bench is not None
        and r.bench.ttft_s <= ttft
        and r.bench.decode_tps >= tps
    )


def _can_win(r: Result, workload: Workload) -> bool:
    return r.bench is not None and (r.tools or not workload.tools)


def missed(r: Result, workload: Workload, objective: str) -> list[str]:
    """The goals `r` misses, and by how much."""
    ttft, tps = workload.goals(objective)
    out = []
    if r.bench and r.bench.ttft_s > ttft:
        out.append(f"first token after {r.bench.ttft_s:.1f} s, goal {ttft:g} s")
    if r.bench and r.bench.decode_tps < tps:
        out.append(f"{r.bench.decode_tps:.1f} tokens/s, goal {tps:g}")
    return out


def choose(
    results: Sequence[Result], workload: Workload, objective: str
) -> Result | None:
    """The winner (FS-013.3.7 to FS-013.3.10); None when nothing can win."""
    able = [r for r in results if _can_win(r, workload)]
    exact = {r.candidate.quality for r in able if not _rough(r)}
    able = [r for r in able if not _rough(r) or r.candidate.quality not in exact]
    good = [r for r in able if meets(r, workload, objective)]
    if objective == "speed" or not good:
        return min(able, key=lambda r: r.turn_s(workload), default=None)
    return max(good, key=lambda r: (r.candidate.quality, -r.turn_s(workload)))


def _rough(r: Result) -> bool:
    return r.bench is not None and r.bench.confidence == "Low"


def search(
    order: Sequence[Candidate],
    workload: Workload,
    objective: str,
    test: Callable[[Candidate, Settings], Result],
    fetch: Callable[[Candidate], bool],
    clock: Callable[[], float] = time.monotonic,
    max_tests: int = MAX_TESTS,
) -> Found:
    """Test `order` until one meets the goals. The first is on disk by now;
    `fetch` asks for and gets another one, False when it did not."""
    found = Found()
    spent = 0.0
    downloads = 0 if order and order[0].on_disk else 1

    def run(c: Candidate, s: Settings) -> Result | None:
        nonlocal spent
        if len(found.results) >= max_tests:
            found.stopped = f"the limit of {max_tests} configurations"
        elif spent >= MAX_TEST_S:
            found.stopped = f"the limit of {MAX_TEST_S / 60:.0f} minutes of tests"
        if found.stopped:
            return None
        start = clock()
        found.results.append(test(c, s))
        spent += clock() - start
        return found.results[-1]

    for i, c in enumerate(order):
        good = any(meets(r, workload, objective) for r in found.results)
        # Ranked below one that is good enough, it can still win only on speed.
        if good and not (objective == "speed" and c.on_disk):
            continue
        if i and not c.on_disk:
            if downloads >= MAX_DOWNLOADS or found.stopped or not fetch(c):
                continue
            downloads += 1
        _steps(c, workload, run)
        if found.stopped:
            break
    return found


def _steps(
    c: Candidate,
    workload: Workload,
    run: Callable[[Candidate, Settings], Result | None],
) -> None:
    """Setup's settings, then one change at a time, each kept only when it
    shortens the turn by more than 5% (FS-013.3.14)."""
    best = run(c, Settings())
    if best is None or c.backend == "vllm" or (best.error and not best.too_slow):
        return
    changes: list[dict[str, Any]] = [{"threads": THREADS}] if c.fewer_threads else []
    changes += [{"ubatch": UBATCH}] + ([{"kv_cache": "f16"}] if c.f16_fits else [])
    for change in changes:
        r = run(c, replace(best.settings, **change))
        if r is None:
            return
        if r.turn_s(workload) < best.turn_s(workload) * KEEP_BELOW:
            best = r


def logged_settings(c: Candidate, s: Settings) -> dict[str, Any]:
    """The settings that are not setup's, for the log (FS-013.3.28)."""
    all_ = {
        "ubatch": s.ubatch,
        "kv_cache": s.kv_cache,
        "threads": s.threads,
        "placed": c.placed or None,
    }
    return {k: v for k, v in all_.items() if v is not None}

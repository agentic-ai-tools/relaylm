"""Workloads, ranking and the search of `relaylm optimize` (FS-013)."""

from collections.abc import Callable
from dataclasses import replace

import pytest

from relaylm.ami import optimize as opt
from relaylm.ami.bench import BenchResult
from relaylm.ami.profiler import GpuInfo, Measure, MemoryTopology
from relaylm.models.registry import REGISTRY, find

CODER = "Qwen/Qwen3-Coder-30B-A3B-Instruct"
SMALL = GpuInfo("NVIDIA GeForce RTX 3060 Ti", 8.0, 7.0, 8.6, Measure(448.0, "nominal"))
BIG = GpuInfo("NVIDIA GeForce RTX 4090", 24.0, 23.0, 8.9, Measure(1008.0, "nominal"))
W = opt.WORKLOADS


def _topo(gpu: GpuInfo | None = None, ram: float = 48.0) -> MemoryTopology:
    gpus = [gpu] if gpu else []
    return MemoryTopology("cpu", 16, 64.0, ram, Measure(40.0, "measured"), gpus)


def _cands(
    workload: str = "coding",
    gpu: GpuInfo | None = SMALL,
    ram: float = 48.0,
    engines: tuple[str, ...] = ("llamacpp",),
    disk: Callable[[opt.Candidate], bool] = lambda c: False,
    names: tuple[str, ...] = (),
) -> list[opt.Candidate]:
    specs = [s for s in REGISTRY if not names or s.name in names]
    return opt.candidates(
        specs, _topo(gpu, ram), W[workload], engines, on_disk=disk, named=bool(names)
    )


def _cand(name: str, quant: str = "Q4_K_M", tps: float | None = 50.0, **kw):
    spec = find(name)
    assert spec is not None
    file = next(f for f in spec.gguf_files if quant in f.name)
    base = opt.Candidate(spec.with_file(file), "llamacpp", 16384, _plan(), tps)
    return replace(base, **kw)


def _plan(policy: str = "all-gpu"):
    from relaylm.ami.planner import Plan

    return Plan(policy, 16384, ())


def _res(
    c: opt.Candidate,
    ttft: float = 1.0,
    tps: float = 50.0,
    tools: bool = True,
    source: str = "server_timings",
    settings: opt.Settings = opt.Settings(),
) -> opt.Result:
    bench = BenchResult("m", ttft, tps, source, 256, (tps, tps, tps))
    return opt.Result(c, settings, bench, tools)


# FS-013.6.1
class TestNames:
    @pytest.mark.parametrize(
        ("asked", "found"),
        [
            ("qwen-coder", {CODER}),
            ("QWEN_CODER", {CODER}),
            ("qwen3-4b", {"Qwen/Qwen3-4B", "Qwen/Qwen3-4B-AWQ"}),
            ("gemma", {"google/gemma-3-1b-it", "google/gemma-3-4b-it"}),
            ("nothing", set()),
            ("-", set()),
        ],
    )
    def test_match(self, asked: str, found: set[str]) -> None:
        assert {s.name for s in REGISTRY if opt.matches(asked, s.name)} == found


# FS-013.6.2
class TestChoose:
    small = _cand("Qwen/Qwen3-4B", "Q8_0")
    small_q4 = _cand("Qwen/Qwen3-4B")
    big = _cand("Qwen/Qwen3-14B")

    def test_each_objective_has_its_winner(self) -> None:
        results = [
            _res(self.small, 1, 60),
            _res(self.small_q4, 0.5, 90),
            _res(self.big, 40, 12),
        ]
        won = {o: opt.choose(results, W["coding"], o) for o in opt.OBJECTIVES}
        assert [won[o].candidate for o in ("balanced", "quality", "speed")] == [
            self.small,
            self.big,  # within four times looser goals
            self.small_q4,
        ]

    def test_none_meets_the_goals_so_the_shortest_turn_wins(self) -> None:
        slow, slower = _res(self.small, 20, 10), _res(self.big, 100, 5)
        won = opt.choose([slower, slow], W["coding"], "balanced")
        assert won is slow
        assert opt.missed(won, W["coding"], "balanced") == [
            "first token after 20.0 s, goal 15 s",
            "10.0 tokens/s, goal 20",
        ]

    def test_equal_quality_goes_to_the_shorter_turn(self) -> None:
        a, b = _res(self.small, 2, 30), _res(self.small, 1, 30)
        assert opt.choose([a, b], W["coding"], "balanced") is b

    def test_counted_events_never_beat_exact_tokens_of_the_same_quality(self) -> None:
        rough = _res(self.small, 0.1, 500, source="stream_events")
        exact = _res(self.small, 2, 30)
        for objective in opt.OBJECTIVES:
            assert opt.choose([rough, exact], W["coding"], objective) is exact

    def test_only_coding_needs_tool_calls(self) -> None:
        r = _res(self.small, tools=False)
        assert opt.choose([r], W["coding"], "balanced") is None
        assert opt.choose([r], W["chat"], "balanced") is r

    def test_a_failed_test_never_wins(self) -> None:
        r = opt.Result(self.small, opt.Settings(), error="out of memory")
        assert opt.choose([r], W["chat"], "speed") is None

    def test_made_for_the_workload_counts_a_quarter_more(self) -> None:
        coder, plain = _cand(CODER), _cand("Qwen/Qwen3-30B-A3B")
        made = {
            w: {
                c.spec.name: c.made_for
                for c in _cands(w, names=(CODER, "Qwen/Qwen3-30B-A3B"))
            }
            for w in ("coding", "chat")
        }
        assert made["coding"][CODER] and not made["chat"][CODER]
        assert not made["coding"]["Qwen/Qwen3-30B-A3B"]
        assert replace(coder, made_for=True).quality > plain.quality
        twice = replace(plain, spec=replace(plain.spec, params_b=61.0))
        assert replace(coder, made_for=True).quality < twice.quality

    def test_our_own_model_for_the_workload_goes_before_found_ones(self) -> None:
        coder = find(CODER)
        assert coder is not None
        found = replace(coder, name="someone/Big-35B-GGUF", params_b=35.5, coding=False)

        def first(workload: str, *specs) -> str:
            cands = opt.candidates(
                specs, _topo(BIG), W[workload], ["llamacpp"],
                on_disk=lambda c: False, made_for={found.name},
            )  # fmt: skip
            results = [_res(c) for c in cands]
            best = opt.choose(results, W[workload], "balanced")
            order = opt.shortlist(cands, W[workload], "balanced")
            assert best and best.candidate.spec.name == order[0].spec.name
            return order[0].spec.name

        assert first("coding", coder, found) == CODER
        assert first("research", coder, found) == found.name
        # Without ours, a found one still goes before a general one.
        general = find("Qwen/Qwen3-30B-A3B")
        assert general and first("coding", general, found) == found.name


# FS-013.6.3
class TestCandidates:
    def test_8_gb(self) -> None:
        order = opt.shortlist(_cands(), W["coding"], "balanced")
        assert order[0].spec.name == CODER
        assert order[0].placed and order[0].context == 32768
        assert all(c.tps and c.tps >= 20 for c in order)
        # A model that a longer context would push off the GPU gets the shorter.
        four = next(c for c in order if c.spec.gguf_name == "Qwen/Qwen3-4B Q4_K_M")
        assert not four.placed

    def test_24_gb(self) -> None:
        both = _cands(gpu=BIG, engines=("vllm",))
        names = {(c.backend, c.spec.name) for c in both}
        assert ("vllm", "Qwen/Qwen3-14B-AWQ") in names
        # No other engine runs it, so llama.cpp does, also here (FS-013.3.36).
        assert ("llamacpp", CODER) in names
        assert ("llamacpp", "Qwen/Qwen3-14B") not in names
        assert opt.shortlist(both, W["coding"], "balanced")[0].spec.name == CODER

    def test_without_a_gpu(self) -> None:
        found = _cands("chat", gpu=None)
        assert {c.plan.policy for c in found} == {"ram-resident"}
        assert opt.shortlist(found, W["chat"], "balanced")

    def test_the_other_engine_only_with_its_files(self) -> None:
        def disk(c: opt.Candidate) -> bool:
            return c.label == "Qwen/Qwen3-14B Q4_K_M"

        found = _cands(gpu=BIG, engines=("vllm", "llamacpp"), disk=disk)
        other = {c.label for c in found if c.backend == "llamacpp" and c.spec.auto}
        assert other == {"Qwen/Qwen3-14B Q4_K_M"}

    def test_memory_of_the_paused_server_is_the_callers(self) -> None:
        full = replace(SMALL, vram_free_gb=1.0)
        on_gpu = {c.label for c in _cands(gpu=full) if not c.placed}
        assert on_gpu < {c.label for c in _cands() if not c.placed}

    def test_small_models_only_when_named_or_alone(self) -> None:
        tiny = "Qwen/Qwen3-0.6B"
        assert tiny not in {c.spec.name for c in _cands("chat")}
        assert _cands("chat", names=(tiny,))
        assert {c.spec.params_b < 3 for c in _cands("chat", None, ram=2.5)} == {True}

    def test_no_context_beyond_the_models(self) -> None:
        for workload in W.values():
            for c in _cands(workload.name):
                assert c.context in workload.contexts and c.context >= 16384

    def test_nothing_fast_enough_leaves_the_fastest(self) -> None:
        a = _cand("Qwen/Qwen3-8B", tps=5.0)
        b = _cand("Qwen/Qwen3-4B", tps=9.0)
        unknown = _cand("Qwen/Qwen3-14B", tps=None)
        assert opt.shortlist([a, unknown, b], W["coding"], "balanced") == [b]
        assert opt.shortlist([unknown], W["coding"], "balanced") == [unknown]


class Clock:
    now = 0.0

    def __call__(self) -> float:
        return self.now


# FS-013.6.4
class TestSearch:
    one = _cand("Qwen/Qwen3-4B", on_disk=True)

    def _search(self, order, answer, objective="balanced", fetch=None, **kw):
        tested: list[tuple[str, opt.Settings]] = []

        def test(c: opt.Candidate, s: opt.Settings) -> opt.Result:
            tested.append((c.label, s))
            return answer(c, s)

        found = opt.search(
            order,
            W["coding"],
            objective,
            test,
            fetch or (lambda c: True),
            **kw,
        )
        return found, tested

    @pytest.mark.parametrize(("gain", "kept"), [(0.96, False), (0.94, True)])
    def test_a_step_is_kept_from_5_percent(self, gain: float, kept: bool) -> None:
        def answer(c, s):  # the turn is all first token
            return _res(c, 10 * (gain if s.ubatch else 1), 1e9, settings=s)

        _, tested = self._search([replace(self.one, f16_fits=True)], answer)
        assert [s for _, s in tested] == [
            opt.Settings(),
            opt.Settings(ubatch=2048),
            opt.Settings(ubatch=2048 if kept else None, kv_cache="f16"),
        ]

    def test_f16_only_where_it_fits_and_one_step_on_vllm(self) -> None:
        _, tested = self._search([self.one], lambda c, s: _res(c, settings=s))
        assert [s.kv_cache for _, s in tested] == [None, None]
        vllm = replace(self.one, backend="vllm")
        _, tested = self._search([vllm], lambda c, s: _res(c, settings=s))
        assert tested == [(vllm.label, opt.Settings())]

    def test_fewer_threads_first_where_the_processor_takes_part(self) -> None:
        order = [replace(self.one, fewer_threads=True)]
        _, tested = self._search(order, lambda c, s: _res(c, settings=s))
        assert [s.threads for _, s in tested] == [None, 8, None]

        def answer(c, s):  # a virtual machine: 26 threads get in each other's way
            return _res(c, tps=60 if s.threads else 3, settings=s)

        found, tested = self._search(order, answer)
        assert tested[2][1] == opt.Settings(ubatch=2048, threads=8)
        assert opt.choose(found.results, W["coding"], "balanced").settings.threads == 8

    @pytest.mark.parametrize(
        ("gpu", "cores", "fewer"),
        [(SMALL, 16, True), (SMALL, 8, False), (BIG, 16, False), (None, 16, True)],
    )
    def test_who_gets_fewer_threads(self, gpu, cores: int, fewer: bool) -> None:
        topo = replace(_topo(gpu), cpu_cores=cores)
        spec = find("Qwen/Qwen3-14B")
        found = opt.candidates(
            [spec], topo, W["chat"], ["llamacpp"], on_disk=lambda c: False, named=True
        )
        assert found and {c.fewer_threads for c in found} == {fewer}

    def test_a_failed_start_goes_on_to_the_next(self) -> None:
        bad = _cand("Qwen/Qwen3-14B", on_disk=True)

        def answer(c, s):
            return opt.Result(c, s, error="no") if c is bad else _res(c, settings=s)

        found, tested = self._search([bad, self.one], answer)
        assert [n for n, _ in tested] == [bad.label, self.one.label, self.one.label]
        assert opt.choose(found.results, W["coding"], "balanced").candidate is self.one

    def test_too_slow_to_measure_still_tries_the_next_step(self) -> None:
        def answer(c, s):
            if s.ubatch:
                return _res(c, settings=s)
            return opt.Result(c, s, error="too slow", too_slow=True)

        found, tested = self._search([self.one], answer)
        assert len(tested) == 2 and found.results[1].bench

    def test_limits(self) -> None:
        many = [replace(self.one, context=16384 + i) for i in range(9)]
        found, tested = self._search(many, lambda c, s: _res(c, 99), "speed")
        assert len(tested) == 8 and "8 configurations" in found.stopped

        clock = Clock()

        def slow(c, s):
            clock.now += 901
            return _res(c, 99)

        found, tested = self._search(many, slow, clock=clock)
        assert len(tested) == 1 and "15 minutes" in found.stopped

    def test_downloads_do_not_use_up_the_time(self) -> None:
        clock = Clock()

        def fetch(c):
            clock.now += 5000
            return True

        order = [_cand("Qwen/Qwen3-14B"), _cand("Qwen/Qwen3-8B")]
        _, tested = self._search(
            order, lambda c, s: _res(c, 99, settings=s), fetch=fetch, clock=clock
        )
        assert {n for n, _ in tested} == {c.label for c in order}

    # FS-013.6.5
    def test_at_most_two_downloads_and_only_after_a_miss(self) -> None:
        order = [
            _cand("Qwen/Qwen3-14B"),
            _cand("Qwen/Qwen3-8B"),
            _cand("Qwen/Qwen3-4B", "Q8_0"),
            self.one,
        ]
        fetched: list[str] = []

        def fetch(c):
            fetched.append(c.label)
            return True

        self._search(order, lambda c, s: _res(c, settings=s), fetch=fetch)
        assert fetched == []  # the first is there before the server stops
        _, tested = self._search(
            order, lambda c, s: _res(c, 99, settings=s), fetch=fetch
        )
        assert fetched == [order[1].label]
        assert {n for n, _ in tested} == {order[i].label for i in (0, 1, 3)}

        _, tested = self._search(
            order, lambda c, s: _res(c, 99, settings=s), fetch=lambda c: False
        )
        assert {n for n, _ in tested} == {order[0].label, self.one.label}

    def test_what_is_on_disk_is_tested_only_when_it_can_win(self) -> None:
        order = [_cand("Qwen/Qwen3-14B"), self.one]
        _, tested = self._search(order, lambda c, s: _res(c, settings=s))
        assert {n for n, _ in tested} == {order[0].label}
        _, tested = self._search(order, lambda c, s: _res(c, settings=s), "speed")
        assert {n for n, _ in tested} == {c.label for c in order}


def test_settings_name_only_what_setup_does_otherwise() -> None:
    c = _cand("Qwen/Qwen3-4B")
    assert opt.logged_settings(c, opt.Settings()) == {}
    placed = replace(c, plan=_plan("gpu-layers"))
    assert opt.logged_settings(placed, opt.Settings(ubatch=2048)) == {
        "ubatch": 2048,
        "placed": True,
    }

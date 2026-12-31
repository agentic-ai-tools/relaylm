"""`relaylm optimize`: test a few configurations on this machine, run the best
one and save it for `setup` (FS-013).

The servers that run now are paused, not removed, until the winner answers:
whatever goes wrong before that, they are started again as they were.
"""

import contextlib
import os
import signal
import sys
import threading
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

import typer

from relaylm.ami import optimize as opt
from relaylm.ami import saved

if TYPE_CHECKING:
    from relaylm.ami.endpoints import InferenceEndpoint
    from relaylm.ami.hub import Found
    from relaylm.ami.profiler import MemoryTopology
    from relaylm.container.vllm import VLLMManager
    from relaylm.hardware.detector import HardwareProfile
    from relaylm.models.registry import ModelSpec
    from relaylm.models.selector import Backend

_START_S = 900.0  # as `setup` waits
_REQUEST_S = 300.0
_PROGRESS_S = 15.0
_SETUP_TESTS = 3
_SHOWN = 5  # candidates listed before the question


def reset() -> None:
    """Forget the profile; the server that runs stays (FS-013.3.33)."""
    from relaylm.config.backup import create_backup
    from relaylm.config.loader import load_config, save_config

    config = load_config()
    if (gone := config.pop(saved.KEY, None)) is None:
        typer.echo("There is no saved configuration.")
        return
    # Its server may still run: the next `setup` must know what it holds.
    if (gb := (gone.get("measured") or {}).get("peak_gpu_gb")) and config.get("models"):
        config["models"][0]["gpu_gb"] = gb
    create_backup()
    save_config(config)
    typer.echo(
        "Removed the saved configuration. `relaylm setup` picks by itself again; "
        "until then the server runs on."
    )


def _interactive() -> bool:
    return sys.stdin.isatty()


def _refuse(message: str, code: int = 2) -> typer.Exit:
    typer.echo(f"Error: {message}", err=True)
    return typer.Exit(code=code)


def _named(asked: str | None) -> "list[ModelSpec]":
    from relaylm.models.registry import REGISTRY

    return [s for s in REGISTRY if asked is None or opt.matches(asked, s.name)]


def _unknown(asked: str) -> typer.Exit:
    from relaylm.models.registry import REGISTRY

    names = "\n".join(f"  {s.name}" for s in REGISTRY)
    return _refuse(f"no model matches '{asked}'. RelayLM knows:\n{names}")


def find_online(
    workload: opt.Workload, topo: "MemoryTopology", asked: str | None, yes: bool
) -> "dict[str, Found]":
    """Models for the workload from Hugging Face, by name; none, with one line
    that says why, when the search fails (FS-013.3.39)."""
    from relaylm.ami import hub

    if workload.name not in hub.TAGS:
        return {}

    def could_run(spec: "ModelSpec") -> bool:
        if asked is not None and not opt.matches(asked, spec.name):
            return False
        near = opt.candidates(
            [spec], topo, workload, ("llamacpp",), on_disk=lambda c: False, named=True
        )
        # The size is a guess, so what is nearly fast enough stays in.
        return any(c.tps is None or c.tps >= workload.tps * 0.7 for c in near)

    typer.echo(f"Looking for {workload.name} models on Hugging Face...")
    try:
        found = hub.search(workload.name, workload.contexts[0], could_run)
    except hub.HubError as exc:
        typer.echo(f"  {exc}. Going on with the models RelayLM knows.")
        return {}
    # `--yes` never agrees to a model without safeguards.
    kept = {f.spec.name: f for f in found if not (yes and f.uncensored)}
    typer.echo(f"  {len(kept)} may suit this machine.")
    return kept


def _agree_uncensored(found: "Found | None", c: opt.Candidate, yes: bool) -> bool:
    """A question of its own for a model without safeguards (FS-013.3.41)."""
    if found is None or not found.uncensored or c.on_disk:
        return True
    return not yes and typer.confirm(
        f"{c.spec.name} is uncensored: it was changed so that it refuses nothing. "
        "Use it only for authorized testing. Download it?",
        default=False,
    )


def ask_workload() -> str:
    """The workload the user picks; none is preselected (FS-013.3.45)."""
    typer.echo("What will you use the model for?")
    names = list(opt.WORKLOADS)
    for i, w in enumerate(opt.WORKLOADS.values(), 1):
        typer.echo(f"  {i:>2}. {w.name:<14} {w.about}")
    while True:
        answer = typer.prompt("Number or name", default="", show_default=False)
        answer = answer.strip().lower()
        if answer in names:
            return str(answer)
        if answer.isdigit() and 0 < int(answer) <= len(names):
            return names[int(answer) - 1]


def ask_first(
    workload: str | None, objective: str | None, yes: bool, by_hand: bool
) -> tuple[str, str] | None:
    """The workload and objective `setup` tunes a model for: as given, or asked
    on the first one (FS-013.3.45, FS-013.3.46). `by_hand`: the user chose the
    model, engine or context."""
    from relaylm.config.loader import load_config

    if workload is not None and by_hand:
        raise _refuse(
            "--workload chooses the model and its settings, so it does not go with "
            "--models, --backend, --max-model-len or --team. To tune a model you "
            "name: relaylm optimize --model NAME --workload " + workload
        )
    check_choice(workload, objective or "balanced")
    first = not load_config().get("models") and not (yes or by_hand)
    if workload is None and first and _interactive():
        workload = ask_workload()
        while objective is None:
            answer = typer.prompt(
                "What matters most: balanced, quality or speed", default="balanced"
            )
            objective = answer if answer in opt.OBJECTIVES else None
    if workload is None:
        if objective is not None:
            raise _refuse("--objective needs --workload")
        return None
    return workload, objective or "balanced"


def check_choice(workload: str | None, objective: str) -> None:
    """Exit code 2 for a value that does not exist."""
    if workload is not None and workload not in opt.WORKLOADS:
        raise _refuse(f"--workload must be one of {', '.join(opt.WORKLOADS)}")
    if objective not in opt.OBJECTIVES:
        raise _refuse(f"--objective must be one of {', '.join(opt.OBJECTIVES)}")


def decide_local_only(
    workload: opt.Workload, asked: bool | None, config: dict[str, Any], yes: bool
) -> bool:
    """Whether prompts must stay on this machine from now on (FS-013.3.43)."""
    from relaylm.router.litellm import has_cloud_provider, is_local_only

    if asked is not None:
        return asked
    if is_local_only(config) or not workload.private:
        return is_local_only(config)
    if yes or not has_cloud_provider(config):
        return True
    return typer.confirm(
        f"You chose {workload.name}, and a cloud provider is configured. Must "
        "prompts to relaylm-auto stay on this machine?",
        default=True,
    )


def _decide(
    workload: opt.Workload, asked: bool | None, config: dict[str, Any], yes: bool
) -> bool:
    local = decide_local_only(workload, asked, config, yes)
    if workload.private:
        typer.echo(
            "Nobody checked this model's answers for professional use: have a "
            "professional review them."
        )
    return local


def _progress(what: str) -> Callable[[int, int], None]:
    """Report (done, total) megabytes, at most every few seconds."""
    last = -_PROGRESS_S
    tty = sys.stdout.isatty()

    def tell(done: int, total: int) -> None:
        nonlocal last
        now = time.monotonic()
        if now - last < (1 if tty else _PROGRESS_S):
            return
        last = now
        line = f"  {what}: {done:,} of {total:,} MB"
        typer.echo(f"\r\033[K{line}" if tty else line, nl=not tty)

    return tell


@contextlib.contextmanager
def _uninterrupted() -> Iterator[None]:
    """Ctrl-C does nothing here: half a restore would leave no server."""
    if threading.current_thread() is not threading.main_thread():
        yield
        return
    before = signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, before)


class _PeakMemory:
    """The highest GPU memory in use while it runs, over what was in use before."""

    def __init__(self) -> None:
        self.before = self.peak = _gpu_used_gb()
        self._done = threading.Event()
        self._thread = threading.Thread(target=self._watch, daemon=True)

    def _watch(self) -> None:
        while not self._done.wait(1.0):
            if (used := _gpu_used_gb()) is not None:
                self.peak = max(self.peak or 0.0, used)

    def __enter__(self) -> "_PeakMemory":
        if self.before is not None:
            self._thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self._done.set()

    @property
    def gb(self) -> float | None:
        if self.before is None or self.peak is None:
            return None
        return max(0.0, self.peak - self.before)


def _gpu_used_gb() -> float | None:
    from relaylm.hardware.detector import detect

    hw = detect()
    if not hw.has_nvidia_gpu:
        return None
    return hw.primary_gpu_vram_gb - hw.primary_gpu_vram_free_gb


@dataclass
class _Paused:
    name: str
    stop: Callable[[], None]
    resume: Callable[[], None]


@dataclass
class Session:
    """The servers of this machine while `optimize` works on them."""

    rt: str
    port: int
    gpu: bool
    config: dict[str, Any] = field(default_factory=dict)  # as it was at the pause
    records: "list[InferenceEndpoint]" = field(default_factory=list)
    paused: list[_Paused] = field(default_factory=list)
    kept: set[str] = field(default_factory=set)  # ids of the paused servers
    router_touched: bool = False

    def manager(
        self, backend: "Backend" = "llamacpp", port: int | None = None
    ) -> "VLLMManager":
        from relaylm.container.vllm import VLLMManager

        return VLLMManager(self.rt, port or self.port, backend, self.gpu)

    def pause(self) -> None:
        """Stop what serves models here; each stays ready to be started again."""
        from relaylm.ami import endpoints
        from relaylm.config.loader import load_config

        self.config = load_config()
        self.records = endpoints.load()
        for server in self._running():
            # First, so an interrupt while it stops still brings it back.
            self.paused.append(server)
            typer.echo(f"Pausing {server.name}...")
            server.stop()

    def _running(self) -> list[_Paused]:
        from relaylm.ami import endpoints
        from relaylm.ami.backends import colibri

        found = []
        manager = self.manager()
        for c in manager.find_existing():
            self.kept.add(c.id)
            if c.status == "running":
                found.append(self._own_server(manager, c.id))
        live, _ = endpoints.live(self.records, colibri.is_ours)
        found += [self._colibri(r) for r in live if r.backend == "colibri"]
        return found

    def _own_server(self, manager: "VLLMManager", cid: str) -> _Paused:
        from relaylm import engines
        from relaylm.container import runtime

        name = "the local model server"
        if self.rt != engines.PROCESS:

            def stop() -> None:
                runtime.stop_container(self.rt, cid)
                if runtime.container_status(self.rt, cid) == "running":
                    raise RuntimeError(f"container {cid} did not stop")

            def resume() -> None:
                runtime.resume_container(self.rt, cid)
                self._wait(manager, cid)

            return _Paused(name, stop, resume)
        args, signature = engines.saved(cid)
        was = Session(self.rt, self.port, "-dev" in args).manager()
        env = was.environment(self.gpu and "-dev" in args, os.environ.get("HF_TOKEN"))

        def start() -> None:
            if engines.status(cid) == "running":
                return  # interrupted before it was stopped
            done = engines.run(was.image, args, env, signature)
            if done.returncode:
                raise RuntimeError(done.stderr.strip())
            self._wait(manager, done.stdout.strip())

        def end() -> None:
            engines.remove(cid)

        return _Paused(name, end, start)

    @staticmethod
    def _wait(manager: "VLLMManager", cid: str) -> None:
        if not manager.wait_until_ready(timeout=_START_S, container_id=cid):
            raise RuntimeError("it does not answer")

    def _colibri(self, record: "InferenceEndpoint") -> _Paused:
        from relaylm.ami.backends.colibri import ColibriBackend

        backend = ColibriBackend()

        def resume() -> None:
            from relaylm.ami import endpoints

            endpoints.register(backend.resume(record))

        return _Paused(f"{record.model} on Colibrì", backend.stop, resume)

    def _end_tests(self) -> None:
        """End every model server of ours that is not one of the paused."""
        manager = self.manager()
        for c in manager.find_existing():
            if c.id not in self.kept:
                manager.shutdown(c.id)

    def restore(self) -> None:
        """Bring back the servers, their records and the configuration."""
        from relaylm.ami import endpoints
        from relaylm.config.loader import load_config, save_config

        with _uninterrupted():
            try:
                self._end_tests()
            except (RuntimeError, OSError) as exc:
                typer.echo(f"Could not stop the test server: {exc}", err=True)
            if load_config() != self.config:
                save_config(self.config)
            endpoints.unregister(endpoints.load())
            for r in self.records:
                endpoints.register(r)
            failed = False
            for server in self.paused:
                typer.echo(f"Starting {server.name} again...")
                try:
                    server.resume()
                except (RuntimeError, OSError) as exc:
                    typer.echo(f"{server.name} did not start: {exc}", err=True)
                    failed = True
            if self.router_touched and not failed:
                failed = not _route(self.config, None)
            if failed:
                typer.echo("Run `relaylm setup` to get a server again.", err=True)
            elif self.paused:
                typer.echo("The previous server answers again.")

    def commit(self) -> None:
        """The winner serves: the paused servers are not needed any more."""
        from relaylm import engines
        from relaylm.ami import endpoints

        if self.rt != engines.PROCESS:  # there, pausing has removed it
            manager = self.manager()
            for cid in self.kept:
                try:
                    manager.shutdown(cid)
                except RuntimeError as exc:
                    typer.echo(f"Could not remove {cid}: {exc}", err=True)
        endpoints.unregister(r for r in self.records if r.host_url != self._url)

    @property
    def _url(self) -> str:
        return f"http://127.0.0.1:{self.port}/v1"


def _route(
    config: dict[str, Any],
    tps: float | None,
    fresh: "InferenceEndpoint | None" = None,
) -> bool:
    """Rebuild the router, if there is one."""
    from relaylm.cli.app import _refresh_router

    router = config.get("router") or {}
    if router.get("type") != "litellm":
        return True
    speed = tps if fresh else router.get("local_tok_s")
    return _refresh_router(config, speed, fresh=fresh)


def _free_port() -> int:
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _in_words(c: opt.Candidate, s: opt.Settings) -> str:
    extra = [f"microbatch {s.ubatch:,}"] if s.ubatch else []
    extra += [f"{s.kv_cache} KV cache"] if s.kv_cache else []
    extra += [f"{s.threads} threads"] if s.threads else []
    engine = "llama.cpp" if c.backend == "llamacpp" else "vLLM"
    return ", ".join([f"{c.label} on {engine}", *extra])


class _Bench:
    """Starts, measures and stops one configuration at a time."""

    def __init__(
        self, session: Session, workload: opt.Workload, key: str, files: dict[str, str]
    ) -> None:
        from relaylm.ami import bench

        self.session = session
        self.workload = workload
        self.key = key
        self.files = files
        self.prompts = bench.long_prompts(workload.prompt)
        self.tools: dict[str, bool] = {}

    def __call__(self, c: opt.Candidate, s: opt.Settings) -> opt.Result:
        typer.echo(f"Testing {_in_words(c, s)}...")
        r = self._run(c, s)
        if r.bench:
            typer.echo(
                f"  first token {r.bench.ttft_s:.1f} s, {r.bench.decode_tps:.1f} "
                f"tokens/s, a whole turn {r.turn_s(self.workload):.1f} s"
            )
        else:
            typer.echo(f"  failed: {r.error}")
        self._log(r)
        return r

    def _run(self, c: opt.Candidate, s: opt.Settings) -> opt.Result:
        from relaylm.ami import bench
        from relaylm.ami.backends.base import probe_tool_calls

        w = self.workload
        manager = self.session.manager(c.backend, _free_port())
        manager.alias = None  # agents' prompts must not reach it (FS-013.3.21)
        cid = None
        try:
            with _PeakMemory() as memory:
                cid = _launch(manager, c, s, self.files.get(c.label), self.session.gpu)
                found = bench.run(
                    manager.endpoint_url,
                    w.reply,
                    _REQUEST_S,
                    self.prompts,
                    give_up_s=2 * w.ttft_s,
                    give_up_tps=w.tps / 2,
                )
                if c.label not in self.tools:
                    self.tools[c.label] = probe_tool_calls(manager.endpoint_url)
            return opt.Result(c, s, found, self.tools[c.label], memory.gb)
        except (RuntimeError, OSError) as exc:
            slow = isinstance(exc.__cause__, TimeoutError)
            why = f"no answer in {_REQUEST_S / 60:.0f} minutes" if slow else str(exc)
            return opt.Result(c, s, error=why, too_slow=slow)
        finally:
            if cid:
                manager.shutdown(cid)

    def _log(self, r: opt.Result) -> None:
        from relaylm.ami import telemetry

        c, b = r.candidate, r.bench
        slow = "too_slow" if r.too_slow else "failed_start"
        telemetry.record(
            {
                "hardware": self.key,
                "model": c.label,
                "backend": c.backend,
                "policy": c.plan.policy,
                "context": c.context,
                "decode_tps": b and b.decode_tps,
                "ttft_s": b and b.ttft_s,
                "token_source": b and b.token_source,
                "completion_tokens": b and b.completion_tokens,
                "outcome": "ok" if b else slow,
                "peak_vram_gb": r.peak_gb,
                "backend_version": _version(self.session, c),
                "quant": c.spec.gguf_quant if c.backend == "llamacpp" else c.spec.quant,
                "workload": self.workload.name,
                "settings": opt.logged_settings(c, r.settings) or None,
            }
        )


def _version(session: Session, c: opt.Candidate) -> str | None:
    from relaylm.container.runtime import image_id

    return image_id(session.rt, session.manager(c.backend).image)


def _launch(
    manager: "VLLMManager",
    c: opt.Candidate,
    s: opt.Settings,
    model_file: str | None,
    gpu: bool,
) -> str:
    """Start the configuration and wait until it answers; its id. RuntimeError
    when it does not, with nothing left running."""
    from relaylm.container.runtime import container_logs, tail_logs
    from relaylm.container.vllm import explain_startup_failure
    from relaylm.hardware.detector import detect

    hw = detect()
    token = os.environ.get("HF_TOKEN")
    cid, _ = manager.start_container(
        [c.spec],
        gpu=gpu,
        total_vram_gb=hw.primary_gpu_vram_gb,
        free_vram_gb=hw.primary_gpu_vram_free_gb,
        overrides=saved.overrides(opt.Result(c, s), model_file),
        hf_token=token,
    )
    try:
        if manager.wait_until_ready(timeout=_START_S, container_id=cid):
            return cid
        if c.backend == "vllm":
            log = container_logs(manager.runtime, cid, 80)
            why = explain_startup_failure(log, c.spec.name, bool(token))
        else:
            why = tail_logs(manager.runtime, cid)
        raise RuntimeError(f"it did not start: {why or 'no output'}")
    except BaseException:
        manager.shutdown(cid)
        raise


class _Store:
    """Gets what a candidate needs onto this disk."""

    def __init__(self, session: Session) -> None:
        self.session = session
        self.files: dict[str, str] = {}

    def image_ready(self, backend: "Backend") -> bool:
        from relaylm import engines
        from relaylm.container.runtime import image_exists

        image = self.session.manager(backend).image
        if self.session.rt == engines.PROCESS:
            return engines.version(image) is not None
        return image_exists(self.session.rt, image)

    def has(self, c: opt.Candidate) -> bool:
        from relaylm.ami import artifacts
        from relaylm.models import download

        if c.backend == "llamacpp":
            return download.on_disk(c.spec)
        cache = download.cache_dir()
        return artifacts.local_artifact(c.spec.name, [cache / "hub"]) is not None

    def missing_gb(self, c: opt.Candidate) -> float:
        from relaylm.models import download

        if self.has(c):
            return 0.0
        if c.backend == "llamacpp":
            return download.missing_bytes(c.spec) / 1e9
        return c.size_gb

    def describe(self, c: opt.Candidate) -> str:
        """What must be downloaded for `c`; empty when nothing."""
        parts = [f"{gb:.1f} GB of model"] if (gb := self.missing_gb(c)) else []
        if not self.image_ready(c.backend):
            vllm = c.backend == "vllm"
            parts.append("vLLM, about 10 GB" if vllm else "llama.cpp")
        return " and ".join(parts)

    def get(self, c: opt.Candidate) -> None:
        """Download and check it; RuntimeError when that fails."""
        from relaylm import engines
        from relaylm.container.runtime import own_cache
        from relaylm.models import download

        if (need := self.missing_gb(c)) > (free := download.free_bytes() / 1e9):
            raise RuntimeError(
                f"{c.label} needs {need:.1f} GB in {download.cache_dir()}, and "
                f"{free:.1f} GB is free"
            )
        manager = self.session.manager(c.backend)
        tell = _progress("engine")
        layers = not self.session.rt == engines.PROCESS

        def pulled(done: int, total: int, elapsed: float) -> None:
            if not layers:
                tell(done, total)

        if not self.image_ready(c.backend):
            typer.echo(f"Downloading {manager.label}...")
        manager.ensure_image(on_progress=pulled)
        if layers:
            own_cache(
                manager.runtime, manager.image, manager.user, download.cache_dir()
            )
        if c.backend == "vllm":
            if not self.has(c):
                typer.echo(f"Downloading {c.label} ({need:.1f} GB)...")
                manager.download(c.spec.name, os.environ.get("HF_TOKEN"))
            return
        verb = "Downloading" if need else "Checking"
        typer.echo(f"{verb} {c.label} ({c.size_gb:.1f} GB)...")
        report = _progress(c.label)
        total = download.gguf_file(c.spec).size >> 20
        self.files[c.label] = download.fetch(
            c.spec, lambda done: report(done >> 20, total)
        )
        if sys.stdout.isatty() and need:
            typer.echo("")


def _with_paused_memory(
    session: Session, hardware: "HardwareProfile", config: dict[str, Any]
) -> "HardwareProfile":
    """`hardware` with the memory of our running server counted as free."""
    from relaylm.cli.app import _with_held
    from relaylm.models.selector import resolve_specs

    names = [m["name"] for m in config.get("models") or [] if m.get("name")]
    spec = next(iter(resolve_specs(names[:1])), None)
    held = session.manager().held_memory_gb(spec, hardware.primary_gpu_vram_gb)
    return _with_held(hardware, held, 1)


def _topology(hardware: "HardwareProfile") -> "MemoryTopology":
    """This machine's speeds, with `hardware`'s figures for what is free."""
    from relaylm.ami import profiler
    from relaylm.models.download import cache_dir

    cache_dir().mkdir(parents=True, exist_ok=True)
    topo = profiler.profile_topology(cache_dir())
    free = hardware.gpu_vram_free_gb
    gpus = [replace(g, vram_free_gb=f) for g, f in zip(topo.gpus, free)]
    return replace(
        topo,
        cpu_cores=hardware.cpu_cores,
        ram_total_gb=hardware.ram_gb,
        ram_free_gb=hardware.ram_available_gb,
        gpus=gpus if hardware.has_nvidia_gpu else [],
    )


def shortlist(
    session: Session,
    store: _Store,
    hardware: "HardwareProfile",
    topo: "MemoryTopology",
    specs: "Sequence[ModelSpec]",
    workload: opt.Workload,
    objective: str,
    named: bool,
    online: "Mapping[str, Found] | None" = None,
    yes: bool = False,
) -> list[opt.Candidate]:
    """What to test, best first, without models this user may not download."""
    from relaylm import engines
    from relaylm.cli.app import _engines
    from relaylm.models.access import check_access
    from relaylm.models.selector import pick_backend

    first = "llamacpp" if session.rt == engines.PROCESS else pick_backend(hardware)
    use: list[Backend] = [first]
    other: Backend = "llamacpp" if first == "vllm" else "vllm"
    possible = other == "llamacpp" or (session.gpu and session.rt != engines.PROCESS)
    if possible and store.image_ready(other):
        use.append(other)
    found = opt.candidates(
        [*specs, *(f.spec for f in (online or {}).values())],
        topo,
        workload,
        use,
        on_disk=store.has,
        histories={b.name: h for b, h in _engines(None)},
        made_for=online or (),
        named=named,
    )
    order = opt.shortlist(found, workload, objective)
    token = os.environ.get("HF_TOKEN")
    while order and order[0].backend == "vllm" and not order[0].on_disk:
        if check_access(order[0].spec.name, token) not in ("gated", "missing"):
            break
        found.remove(order[0])
        order = opt.shortlist(found, workload, objective)
    while order and not _agree_uncensored(
        (online or {}).get(order[0].spec.name), order[0], yes
    ):
        name = order[0].spec.name
        found = [c for c in found if c.spec.name != name]
        order = opt.shortlist(found, workload, objective)
    return order


def _announce(
    order: list[opt.Candidate],
    store: _Store,
    local_only: bool,
    config: dict[str, Any],
    online: "Mapping[str, Found]",
) -> None:
    """What will happen, before anything does (FS-013.3.17)."""
    from relaylm.router.litellm import has_cloud_provider

    typer.echo("\nTo test, the most promising first:")
    for i, c in enumerate(order[:_SHOWN], 1):
        speed = f"about {c.tps:.0f} tokens/s" if c.tps else "speed unknown"
        need = store.describe(c)
        where = f"download {need}" if need else "on this disk"
        typer.echo(
            f"  {i}. {_in_words(c, opt.Settings())}, {c.context:,} tokens of context: "
            f"{speed} by estimate, {where}"
        )
        if about := online.get(c.spec.name):
            typer.echo(f"     {about}")
    if len(order) > _SHOWN:
        typer.echo(f"  and {len(order) - _SHOWN} more")
    if len(order) > 1:
        typer.echo(
            "The next one is tested only when those before it miss a goal, and "
            "RelayLM asks before a second download."
        )
    away = (
        "While it tests, the local model is away: some minutes, at most about "
        f"{opt.MAX_TEST_S / 60:.0f} plus one start. "
    )
    router = (config.get("router") or {}).get("type")
    if not router:
        return
    if router != "litellm":
        away += "Agents get no answers until then."
    elif local_only:
        away += "Prompts to relaylm-auto fail until then: they stay on this machine."
    elif has_cloud_provider(config):
        away += "relaylm-auto sends its prompts to the cloud provider until then."
    else:
        away += "Agents get no answers until then."
    typer.echo(away)


def _table(results: Sequence[opt.Result], workload: opt.Workload) -> None:
    typer.echo("\nTested:")
    for r in results:
        name = _in_words(r.candidate, r.settings)
        if r.bench is None:
            typer.echo(f"  {name}: failed ({r.error})")
            continue
        tools = "" if r.tools else ", no tool calls"
        typer.echo(
            f"  {name}: first token {r.bench.ttft_s:.1f} s, "
            f"{r.bench.decode_tps:.1f} tokens/s, turn {r.turn_s(workload):.1f} s{tools}"
        )


def _summary(
    r: opt.Result,
    workload: opt.Workload,
    objective: str,
    topo: "MemoryTopology",
) -> None:
    from relaylm.models.registry import KV_CACHE

    c, b = r.candidate, r.bench
    if b is None:
        return
    ttft, tps = workload.goals(objective)
    gpu = topo.gpus[0] if topo.gpus else None
    hardware = f"{gpu.name}, {gpu.vram_total_gb:.0f} GB; " if gpu else ""
    llama = c.backend == "llamacpp"
    engine = ("llama.cpp / " + ("CUDA" if gpu else "CPU")) if llama else "vLLM / CUDA"
    offload = "Partial (placed by llama.cpp)" if c.placed else "Full"
    if r.peak_gb is not None:
        memory = f"{r.peak_gb:.1f} GB"
    else:
        memory = f"{c.plan.tier_gb('ram'):.1f} GB of RAM (estimated)"
    rows = [
        ("Backend", engine),
        ("Quantization", c.spec.gguf_quant if llama else c.spec.quant or c.spec.dtype),
        ("Context", f"{c.context:,}"),
        ("GPU offload", offload if gpu else "None"),
    ]
    if llama:
        rows += [
            ("KV cache", r.settings.kv_cache or KV_CACHE),
            ("Batch / microbatch", f"2,048 / {r.settings.ubatch or 512:,}"),
        ]
        if r.settings.threads:
            rows.append(("Processor threads", str(r.settings.threads)))
    rows += [
        ("Peak GPU memory" if gpu else "Memory", memory),
        (
            "First token",
            f"{b.ttft_s:.1f} s for {workload.prompt:,} tokens (goal: {ttft:g} s)",
        ),
        ("Generation speed", f"{b.decode_tps:.1f} tokens/sec (goal: {tps:g})"),
        ("Confidence", b.confidence),
    ]
    typer.echo(
        f"\nModel:      {c.spec.name} ({c.spec.params_b:.1f}B, ranked by size)\n"
        f"Hardware:   {hardware}{topo.ram_total_gb:.0f} GB RAM\n"
        f"Workload:   {workload.name}, {objective}\n\nRecommended configuration"
    )
    for name, value in rows:
        typer.echo(f"  {name + ':':<20}{value}")
    for miss in opt.missed(r, workload, objective):
        typer.echo(f"  Misses a goal: {miss}")


def _pick(
    results: list[opt.Result],
    workload: opt.Workload,
    objective: str,
    config: dict[str, Any],
    yes: bool,
) -> opt.Result | None:
    """The winner; for a model without tool calls, only if the user agrees or no
    agent is configured, or will be by the first `setup` (FS-013.3.42)."""
    from relaylm.agents.detector import detect_agents

    won = opt.choose(results, workload, objective)
    if won is None or won.tools:
        return won
    if not config.get("agents") and not any(a.detected for a in detect_agents()):
        return won
    typer.echo(
        f"\n{won.candidate.spec.name} makes no tool calls, so your coding agent "
        "will not work with the local model."
    )
    if yes or typer.confirm("Use it anyway?", default=False):
        return won
    return opt.choose([r for r in results if r.tools], workload, objective)


def _install(
    session: Session,
    won: opt.Result,
    workload: opt.Workload,
    objective: str,
    model_file: str | None,
) -> None:
    """Run the winner in place of setup's server, save it and route to it."""
    from relaylm import engines
    from relaylm.ami import endpoints
    from relaylm.cli.app import _setup_endpoint
    from relaylm.config.backup import create_backup
    from relaylm.config.loader import load_config, save_config
    from relaylm.models.selector import spec_to_config_entry
    from relaylm.router.litellm import CONTAINER_API_BASE

    c = won.candidate
    typer.echo(f"\nStarting {_in_words(c, won.settings)}...")
    manager = session.manager(c.backend)
    _launch(manager, c, won.settings, model_file, session.gpu)
    url = manager.endpoint_url
    fresh = _setup_endpoint(
        c.backend,
        c.spec,
        url,
        url if session.rt == engines.PROCESS else CONTAINER_API_BASE,
        c.context,
    )
    create_backup()
    config = load_config()
    config["models"] = [spec_to_config_entry(c.spec)]
    version = _version(session, c)
    config[saved.KEY] = saved.dump(won, workload, objective, version)
    save_config(config)
    session.router_touched = True
    if not _route(config, won.bench.decode_tps if won.bench else None, fresh):
        raise RuntimeError("the router did not start with the new model")
    endpoints.register(fresh)  # also without a router, for `relaylm stop`


def _apply_local_only(config: dict[str, Any], local_only: bool) -> None:
    """Save it and rebuild the router before the server goes away."""
    from relaylm.config.backup import create_backup
    from relaylm.config.loader import save_config
    from relaylm.router.litellm import is_local_only

    if local_only == is_local_only(config):
        return
    create_backup()
    config.setdefault("routing", {})["local_only"] = local_only
    save_config(config)
    if not _route(config, None):
        raise _refuse("the router was not updated, so nothing was tested", code=1)


def run(
    model: str | None,
    workload_name: str | None,
    objective: str,
    yes: bool,
    local_only: bool | None,
) -> None:
    """`relaylm optimize`."""
    from relaylm import engines
    from relaylm.ami import hub
    from relaylm.cli.app import _choose_runtime, _run_setup, _within_runtime
    from relaylm.config.loader import load_config
    from relaylm.container.runtime import foreign_containers
    from relaylm.container.vllm import server_port
    from relaylm.hardware.detector import detect

    check_choice(workload_name, objective)
    specs = _named(model)
    # A search may still find it, unless the workload has none.
    searched = workload_name is None or workload_name in hub.TAGS
    if model and not specs and not searched:
        raise _unknown(model)
    config = load_config()
    if config.get("mode") == "team":
        raise _refuse("`relaylm optimize` does not work in team mode.")
    if workload_name is None and (yes or not _interactive()):
        raise _refuse(f"--workload is needed: one of {', '.join(opt.WORKLOADS)}")
    rt = _choose_runtime(None, config, False)
    if rt is None:
        raise _refuse(
            "no container runtime found. Install Podman or Docker: "
            "https://podman.io/docs/installation"
        )
    workload = opt.WORKLOADS[workload_name or ask_workload()]
    local = _decide(workload, local_only, config, yes)

    hardware = detect()
    typer.echo(f"Detected hardware: {hardware}")
    if rt != engines.PROCESS:
        if theirs := [c for c in foreign_containers(rt) if c.role == "true"]:
            raise _refuse(
                f"another RelayLM install runs a model server: {theirs[0]}. Stop it "
                "there, or run `relaylm setup` here to replace it.",
                code=1,
            )
        hardware = _within_runtime(hardware, rt)
    session = Session(rt, server_port(config), hardware.has_nvidia_gpu)
    store = _Store(session)
    hardware = _with_paused_memory(session, hardware, config)
    topo = _topology(hardware)
    online = find_online(workload, topo, model, yes)
    if model and not specs and not online:
        raise _unknown(model)
    order = shortlist(
        session,
        store,
        hardware,
        topo,
        specs,
        workload,
        objective,
        model is not None,
        online,
        yes,
    )
    if not order:
        raise _refuse("no model fits this machine's free memory.", code=1)
    _announce(order, store, local, config, online)
    if not yes and not typer.confirm("Go on?", default=True):
        typer.echo("Nothing was changed.")
        return
    try:
        store.get(order[0])
    except (RuntimeError, OSError) as exc:
        raise _refuse(f"{exc}\nNothing was changed.", code=1) from exc
    _apply_local_only(config, local)

    def fetch(c: opt.Candidate) -> bool:
        need = store.describe(c)
        if not yes and not typer.confirm(
            f"No configuration meets the goals yet. Download {need} to test "
            f"{c.label} too? The local model stays away meanwhile."
            + (f" It is {about}." if (about := online.get(c.spec.name)) else ""),
            default=True,
        ):
            return False
        if not _agree_uncensored(online.get(c.spec.name), c, yes):
            return False
        try:
            store.get(c)
        except (RuntimeError, OSError) as exc:
            typer.echo(f"Skipping {c.label}: {exc}", err=True)
            return False
        return True

    done = tune(session, store, order, workload, objective, topo, fetch, yes)
    if not done:
        raise typer.Exit(code=1)
    if not config.get("router"):  # never set up: the rest of `setup`, once
        _run_setup(yes=True)
    typer.echo(
        "\nRunning now, and saved for future setups. "
        "Undo with: relaylm optimize --reset"
    )


def tune_one(
    choice: tuple[str, str],
    config: dict[str, Any],
    hardware: "HardwareProfile",
    rt: str,
    port: int,
    yes: bool,
    local_only: bool | None,
    busy: bool,
) -> None:
    """For `setup`: tune the one model that ranks first by estimate, and save it
    (FS-013.3.47). When that does not work, `setup` picks a model by itself.
    `busy`: `setup` is still to stop servers that hold the memory."""
    from relaylm.models.registry import REGISTRY

    workload, objective = opt.WORKLOADS[choice[0]], choice[1]
    local = _decide(workload, local_only, config, yes)
    _apply_local_only(config, local)

    def go_on(why: str) -> None:
        typer.echo(
            f"{why}, so setup picks a model by itself. To tune one later: "
            f"relaylm optimize --workload {workload.name}"
        )

    if busy:
        return go_on("Servers of another setup still run")
    session = Session(rt, port, hardware.has_nvidia_gpu)
    store = _Store(session)
    hardware = _with_paused_memory(session, hardware, config)
    topo = _topology(hardware)
    online = find_online(workload, topo, None, yes)
    order = shortlist(
        session,
        store,
        hardware,
        topo,
        REGISTRY,
        workload,
        objective,
        False,
        online,
        yes,
    )[:1]
    if not order:
        return go_on("No model for this workload fits the free memory")
    _announce(order, store, local, config, online)
    if not yes and not typer.confirm("Go on?", default=True):
        typer.echo("Setup stopped. No server was changed.")
        raise typer.Exit
    try:
        store.get(order[0])
        done = tune(
            session, store, order, workload, objective, topo, lambda c: False, yes,
            max_tests=_SETUP_TESTS,
        )  # fmt: skip
    except (RuntimeError, OSError) as exc:
        if isinstance(exc, typer.Exit | typer.Abort) and exc.__cause__ is None:
            raise
        return go_on("Tuning failed" if exc.__cause__ else str(exc))
    if not done:
        return go_on("No tested configuration works")
    typer.echo("`relaylm optimize` compares more models.\n")


def tune(
    session: Session,
    store: _Store,
    order: list[opt.Candidate],
    workload: opt.Workload,
    objective: str,
    topo: "MemoryTopology",
    fetch: Callable[[opt.Candidate], bool],
    yes: bool,
    max_tests: int = opt.MAX_TESTS,
) -> bool:
    """Pause, test, and run the winner; False, with the servers back as they
    were, when none could be used. Also on an error or Ctrl-C they come back."""
    from relaylm.config.loader import load_config

    try:
        session.pause()
        test = _Bench(session, workload, topo.key, store.files)

        def checked(c: opt.Candidate, s: opt.Settings) -> opt.Result:
            if c.backend == "llamacpp" and c.label not in store.files:
                try:
                    store.get(c)  # on disk: this checks its SHA-256
                except (RuntimeError, OSError) as exc:
                    return opt.Result(c, s, error=str(exc))
            return test(c, s)

        found = opt.search(
            order, workload, objective, checked, fetch, max_tests=max_tests
        )
        _table(found.results, workload)
        if found.stopped:
            typer.echo(f"The search ended at {found.stopped}.")
        won = _pick(found.results, workload, objective, load_config(), yes)
        if won is None:
            typer.echo("\nNo tested configuration can be used.", err=True)
            session.restore()
            return False
        _install(
            session, won, workload, objective, store.files.get(won.candidate.label)
        )
    except BaseException as exc:
        if isinstance(exc, KeyboardInterrupt | typer.Abort):
            typer.echo("\nStopped.", err=True)
        else:
            typer.echo(f"\nError: {exc}", err=True)
        session.restore()
        if isinstance(exc, RuntimeError | OSError) and not isinstance(exc, typer.Exit):
            raise typer.Exit(code=1) from exc
        raise
    session.commit()
    _summary(won, workload, objective, topo)
    return True


@dataclass(frozen=True)
class Use:
    """The profile, as `setup` runs it."""

    profile: saved.Profile
    overrides: Any  # VLLMOverrides, with the file


def for_setup(
    config: dict[str, Any], hardware: "HardwareProfile", rt: str, port: int
) -> Use | None:
    """The saved configuration when `setup` can run it now; else None, and why
    (FS-013.3.31, FS-013.3.32)."""
    if not (doc := config.get(saved.KEY)):
        return None
    profile = saved.load(doc)
    why = profile if isinstance(profile, str) else ""
    use = None
    if not isinstance(profile, str):
        use, why = _usable(profile, config, hardware, rt, port)
    if use is None:
        typer.echo(
            f"Not using the configuration `relaylm optimize` saved: {why}. "
            "It stays saved."
        )
        return None
    p = use.profile
    typer.echo(f"Using the configuration `relaylm optimize` saved ({p.title}).")
    from relaylm.container.runtime import image_id

    now = image_id(rt, Session(rt, port, hardware.has_nvidia_gpu)
                   .manager(p.backend).image)  # fmt: skip
    if now and p.engine_version and now != p.engine_version:
        typer.echo(
            "The engine is a newer version than the one it was measured with: "
            "`relaylm optimize` may find a better configuration."
        )
    return use


def _usable(
    p: saved.Profile,
    config: dict[str, Any],
    hardware: "HardwareProfile",
    rt: str,
    port: int,
) -> tuple[Use | None, str]:
    from relaylm import engines
    from relaylm.models import download

    if p.backend == "vllm" and (rt == engines.PROCESS or not hardware.has_nvidia_gpu):
        return None, "vLLM does not run here"
    session = Session(rt, port, hardware.has_nvidia_gpu)
    manager = session.manager(p.backend)
    llama = p.backend == "llamacpp"
    for file in download.names(p.spec) if llama else [None]:
        made = replace(p.overrides, model_file=file)
        signature = manager._signature([p.spec], session.gpu, made)
        if any(
            c.status == "running" and c.signature == signature
            for c in manager.find_existing()
        ):
            return Use(p, made), ""
    topo = _topology(_with_paused_memory(session, hardware, config))
    context = p.overrides.max_model_len or 0
    cache = {"cache": p.overrides.kv_cache} if p.overrides.kv_cache else {}
    plan = opt.place(p.spec, p.backend, topo, context, **cache)
    # Placed by llama.cpp also when all of it would fit by now.
    if plan is None or plan.policy == "gpu-layers" and not p.overrides.placed:
        return None, "it does not fit the free memory now"
    if not llama:
        return Use(p, p.overrides), ""
    c = opt.Candidate(p.spec, "llamacpp", context, plan, p.tps)
    store = _Store(session)
    try:
        store.get(c)
    except (RuntimeError, OSError) as exc:
        return None, str(exc)
    return Use(p, replace(p.overrides, model_file=store.files[c.label])), ""

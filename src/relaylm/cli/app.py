import contextlib
import copy
import functools
import getpass
import io
import os
import subprocess
import sys
import time
from dataclasses import replace
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Any

import typer
from typer.core import TyperGroup

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Sequence

    from relaylm.ami.analyzer import ModelArchitecture
    from relaylm.ami.backends import Choice
    from relaylm.ami.bench import BenchResult
    from relaylm.ami.endpoints import InferenceEndpoint
    from relaylm.ami.estimator import Estimate
    from relaylm.ami.planner import Plan, Row
    from relaylm.ami.profiler import MemoryTopology
    from relaylm.cloud.log import CallLog
    from relaylm.container.runtime import Foreign
    from relaylm.container.vllm import ResolvedVLLMArgs, VLLMManager, VLLMOverrides
    from relaylm.hardware.detector import HardwareProfile
    from relaylm.models.registry import ModelSpec
    from relaylm.models.selector import Backend

    # (arch, hardware plan, its estimate, a backend's choice, why others cannot)
    FitRow = tuple[
        ModelArchitecture, Plan | None, Estimate | None, Choice | None, dict[str, str]
    ]


def _error_exit(exc: Exception, code: int = 1) -> typer.Exit:
    """Print the error; the caller raises what this returns."""
    typer.echo(f"Error: {exc}", err=True)
    return typer.Exit(code=code)


def _version_callback(value: bool) -> None:
    if value:
        from relaylm._buildinfo import version_string

        typer.echo(version_string())
        raise typer.Exit()


class _Commands(TyperGroup):
    def main(self, *args: Any, **extra: Any) -> Any:
        # On Windows, Typer expands $VAR, %VAR%, ~ and * in every argument. What
        # follows `--` is another program's, and must not gain secrets that way.
        extra.setdefault("windows_expand_args", "--" not in sys.argv)
        return super().main(*args, **extra)


app = typer.Typer(
    name="relaylm",
    cls=_Commands,
    help="Single-command AI router environment bootstrap",
    no_args_is_help=True,
)


@app.callback()
def _main(
    version: bool = typer.Option(
        False,
        "-v",
        "--version",
        help="Show version and exit.",
        callback=_version_callback,
        is_eager=True,
    ),
) -> None:
    from relaylm.netproxy import proxy_env

    # A model server's log line can hold what a redirected console cannot.
    for stream in (sys.stdout, sys.stderr):
        if isinstance(stream, io.TextIOWrapper):
            stream.reconfigure(errors="replace")

    # Behind a proxy, our calls to the local router and model must not go
    # through it; children (containers, the app under `cloud run`) inherit.
    os.environ.update(proxy_env(os.environ))


def _secrets_check() -> None:
    """Move plaintext keys into a credential manager that now works, and warn
    visibly about any left in plain text."""
    from relaylm.providers import keychain

    for name in keychain.migrate():
        typer.echo(f"Moved the {name} key into the system credential manager.")
    warning = keychain.plaintext_warning()
    if warning:
        typer.secho(warning, fg=typer.colors.YELLOW, bold=True, err=True)


_PROGRESS_THROTTLE_SECONDS = 5.0
_WAIT_LOG_MAX_CHARS = 90


def _within_runtime(hardware: "HardwareProfile", rt: str) -> "HardwareProfile":
    """`hardware` with RAM and CPUs capped to what `rt`'s containers get."""
    from relaylm.container.runtime import runtime_limits

    mem_gb, cpus = runtime_limits(rt)
    out = copy.copy(hardware)
    if mem_gb and mem_gb < hardware.ram_gb:
        typer.echo(
            f"Note: {rt} gives containers {mem_gb:.1f} GB of RAM, so models are "
            "sized for that. Give its VM more memory for a bigger model."
        )
        out.ram_gb = mem_gb
        out.ram_available_gb = min(hardware.ram_available_gb, mem_gb)
    if cpus:
        out.cpu_cores = min(hardware.cpu_cores, cpus)
    return out


def _with_held(
    hardware: "HardwareProfile", held: float | None, tp: int
) -> "HardwareProfile":
    """The hardware with the memory our own server `held` counted as free."""
    if held is None:
        return hardware
    freed = copy.copy(hardware)
    if hardware.has_nvidia_gpu:
        # On every GPU the server is split across.
        freed.gpu_vram_free_gb = [
            min(total, free + held) if i < tp else free
            for i, (total, free) in enumerate(
                zip(hardware.gpu_vram_gb, hardware.gpu_vram_free_gb)
            )
        ]
    else:
        freed.ram_available_gb = min(hardware.ram_gb, hardware.ram_available_gb + held)
    return freed


def _pick_model(
    hardware: "HardwareProfile",
    *,
    backend: "Backend",
    contexts: list[int],
    tp: int,
    current: "ModelSpec | None",
    held: float | None,
    is_available: "Callable[[ModelSpec], bool]",
    label: str,
) -> "tuple[ModelSpec | None, HardwareProfile, str | None]":
    """(model to serve, hardware it was sized for, note to print).

    The largest model that fits at the first context in `contexts` that has
    one, counting the memory our running server `held` as free. Never smaller
    than `current`, the model that server already serves.
    """
    from relaylm.models.selector import (
        AGENT_MIN_PARAMS_B,
        MIN_CONTEXT_TOKENS,
        select_model,
    )

    keep = f"{label} is already running; keeping the configured model."
    if current is not None and held is None:
        # Our server holds memory we can't measure, so a fresh selection
        # would see too little room. Keep the model it is serving.
        return current, hardware, keep
    select_hw = _with_held(hardware, held, tp)
    chosen = None
    for ctx in contexts:
        # The bigger context only for a model agents can use.
        floor = AGENT_MIN_PARAMS_B if ctx > MIN_CONTEXT_TOKENS else 0.0

        def _usable(spec: "ModelSpec", floor: float = floor) -> bool:
            return spec.params_b >= floor and is_available(spec)

        chosen = select_model(
            select_hw, backend=backend, min_context=ctx, is_available=_usable, tp=tp
        )
        if chosen is not None:
            break
    if current is None:
        return chosen, select_hw, None
    if chosen is None or chosen.params_b <= current.params_b:
        return current, select_hw, keep
    return (
        chosen,
        select_hw,
        f"There is room for a bigger model: switching from {current.name} "
        f"to {chosen.name}.",
    )


def _check_routing(config: dict[str, Any]) -> None:
    """Fail on a bad ``routing.*`` setting before any container changes."""
    from relaylm.router.policy import complex_keywords, resolve_local_tiers

    try:
        resolve_local_tiers(config, 0.0, False)  # validates only
        complex_keywords(config)
    except ValueError as exc:
        raise _error_exit(exc) from exc


def _router_endpoints(
    config: dict[str, Any], fresh: "InferenceEndpoint | None" = None
) -> list["InferenceEndpoint"]:
    """The endpoints the router serves: live records, `fresh` (being registered
    by this command, so not checked), and setup's model from config.yml when no
    record holds it (an install from before FS-010.3.7)."""
    from relaylm.ami import endpoints
    from relaylm.ami.backends import colibri
    from relaylm.container.runtime import runtime_of
    from relaylm.container.vllm import running_context, server_port
    from relaylm.engines import PROCESS
    from relaylm.router.litellm import CONTAINER_API_BASE

    stored = [r for r in endpoints.load() if not fresh or r.host_url != fresh.host_url]
    kept, dropped = endpoints.live(stored, colibri.is_ours)
    for r in dropped:
        typer.echo(f"Dropped {r.model} on {r.backend}: it no longer answers.")
    if dropped:
        endpoints.unregister(dropped)
    if fresh:
        endpoints.register(fresh)
        kept.append(fresh)
    rt = runtime_of(config)
    if rt == PROCESS:  # the router runs on this machine, as they do
        kept = [replace(r, router_url=r.host_url) for r in kept]
    else:
        # A Windows process started while the router was one too: its container
        # cannot reach it.
        kept = [r for r in kept if not (r.pid_started and r.router_url == r.host_url)]
    kept = [r for r in kept if r.router_url]  # `stop` alone needs the others
    models = config.get("models") or []
    if models and not any(_is_setups(r) for r in kept):
        local = f"http://127.0.0.1:{server_port(config)}/v1"
        native = config.get("install") == "native"
        name = models[0]["name"]
        context = None if native else running_context(rt)
        kept.append(
            endpoints.InferenceEndpoint(
                "setup",
                name,
                name,
                local,
                local if native or rt == PROCESS else CONTAINER_API_BASE,
                context,
                None,
                0.0,
            )  # fmt: skip
        )
    return kept


def _is_setups(ep: "InferenceEndpoint") -> bool:
    """`relaylm setup`'s server: one container_id-less record of a container backend."""
    return ep.backend in ("vllm", "llamacpp", "setup") and ep.container_id is None


def _speed_is_for(router: dict[str, Any], ep: "InferenceEndpoint") -> bool:
    """Whether the saved `local_tok_s` was measured on `ep`. A config from
    before FS-010 names no server: its speed was always setup's."""
    saved_for = router.get("local_tok_s_for")
    return saved_for == ep.host_url if saved_for else _is_setups(ep)


def _router_args(eps: list["InferenceEndpoint"]) -> dict[str, Any]:
    """`router_inputs` arguments: the latest started is `local` (FS-010.3.8)."""
    from relaylm.ami import endpoints

    main = endpoints.primary(eps)
    return {
        "local_model": main.model_id,
        "context_tokens": main.context,
        "api_base": main.router_url,
        "params_b": main.params_b,
        "others": [e for e in eps if e is not main],
    }


def _choose_runtime(asked: str | None, last: dict[str, Any], team: bool) -> str | None:
    """The container runtime, or `PROCESS` to run without one on Windows (the
    order of FS-011.3.6); None when there is no way to run."""
    from relaylm.container.runtime import detect_runtime
    from relaylm.engines import PROCESS

    saved = last.get("container_runtime")
    if sys.platform != "win32":
        if asked == PROCESS:
            typer.echo("Error: --runtime none works on Windows only.", err=True)
            raise typer.Exit(code=2)
        return asked or detect_runtime(prefer=saved)
    if last.get("install") == "process":
        saved = PROCESS
    if asked:
        rt, why = asked, "--runtime"
    elif saved:
        rt, why = saved, "as at the last setup"
        if saved != PROCESS and detect_runtime(prefer=saved) != saved:
            typer.echo(
                f"{saved} is not running: start it, or pass --runtime none to run "
                "without containers.",
                err=True,
            )
            raise typer.Exit(code=1)
    elif found := detect_runtime():
        rt, why = found, f"{found} works here"
    else:
        rt, why = PROCESS, "no Docker or Podman works here"
    if rt == PROCESS and team:
        typer.echo("Error: --team needs Docker or Podman on Windows.", err=True)
        raise typer.Exit(code=1)
    mode = "Windows processes" if rt == PROCESS else "containers"
    typer.echo(f"Running in {mode} ({why}).")
    return rt


def _end_servers(rt: str, router: bool) -> bool:
    """End this install's model server or router on `rt`; False when none ran."""
    from relaylm.container.runtime import (
        MANAGED_LABEL,
        list_managed_containers,
        remove_container,
        stop_container,
    )

    role = "router" if router else "true"
    ours = list_managed_containers(rt, f"{MANAGED_LABEL}={role}")
    for cid, _, _ in ours:
        stop_container(rt, cid)
        remove_container(rt, cid)
    return any(state == "running" for _, state, _ in ours)


def _retire(before: str, rt: str, router: str) -> None:
    """End the servers of the mode this setup leaves, with the new mode's
    downloads complete (FS-011.3.9)."""
    from relaylm.engines import PROCESS
    from relaylm.router.litellm import LiteLLMManager

    if router != "none":
        LiteLLMManager(rt).ensure_image()
    typer.echo("Stopping the servers of the last setup...")
    try:
        _end_servers(before, router=False)
        _end_servers(before, router=True)
    except RuntimeError as exc:
        if before == PROCESS:
            raise
        # A runtime that does not answer runs none of them.
        typer.echo(f"Could not ask {before} for them: {exc}", err=True)


def _agree_to_replace(rt: str, yes: bool) -> list["Foreign"]:
    """Containers of another RelayLM install on `rt`, once the user agreed to
    replace them; an error exit when not (FS-011.3.13)."""
    from relaylm.container.runtime import foreign_containers

    try:
        found = foreign_containers(rt)
    except RuntimeError as exc:
        raise _error_exit(exc) from exc
    if not found:
        return []
    typer.echo(f"{rt} already runs containers of another RelayLM install:")
    for c in found:
        typer.echo(f"  {c}")
    if not yes and not typer.confirm(
        "Replace them? That install then has no server until its next setup.",
        default=False,
    ):
        typer.echo("Nothing was changed.", err=True)
        raise typer.Exit(code=1)
    return found


def _start_router(
    rt: str,
    router_port: int,
    host: str = "127.0.0.1",
    workers: int | None = None,
    team: bool = False,
    on_gpu: bool = True,
    predicted_tok_s: float | None = None,
    fresh: "InferenceEndpoint | None" = None,
    estimated: bool = False,
    replace: "Sequence[str]" = (),
) -> tuple[str, dict[str, Any]] | None:
    """Start or refresh the LiteLLM router for the live endpoints plus `fresh`.
    Return its URL and the context windows to save under ``router``
    (``context``: local model, ``auto_context``: what relaylm-auto can take),
    or None on failure. A measured `predicted_tok_s` picks the local tiers by
    speed."""
    from relaylm.ami import endpoints
    from relaylm.config.loader import load_config
    from relaylm.container.runtime import logs_hint
    from relaylm.engines import PROCESS
    from relaylm.router import litellm

    mgr = litellm.LiteLLMManager(rt, port=router_port, host=host, workers=workers)
    mgr.replace = list(replace)
    # The saved mode is from the last run; this run's flag decides.
    config = {**load_config(), "mode": "team" if team else None}
    config |= {"install": "process" if rt == PROCESS else None, "container_runtime": rt}
    try:
        eps = _router_endpoints(config, fresh)
        main = endpoints.primary(eps)
        if fresh is None and not _speed_is_for(config.get("router") or {}, main):
            predicted_tok_s = None  # measured on a server that is gone
        args = _router_args(eps)
        context = args["context_tokens"]
        litellm_config, env = litellm.router_inputs(
            config=config, on_gpu=on_gpu, predicted_tok_s=predicted_tok_s, **args
        )
        container_id, reused = mgr.reconcile(litellm_config, env)
    except (RuntimeError, ValueError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        return None
    if not reused and not mgr.wait_until_ready(container_id):
        typer.echo(
            f"Router did not become ready. Check {logs_hint(rt, container_id)}.",
            err=True,
        )
        return None
    windows = _windows(mgr.endpoint_url, litellm_config, env, context)
    saved: dict[str, Any] = {**windows}
    if predicted_tok_s is not None:
        how = "estimated" if estimated else "measured"
        typer.echo(f"Local model: {predicted_tok_s:.1f} tok/s ({how})")
        # Later rebuilds reuse it while this server stays the local model.
        saved["local_tok_s"] = predicted_tok_s
        saved["local_tok_s_for"] = main.host_url
    if line := litellm.routing_line(litellm_config):
        typer.echo(line)
    if litellm.is_local_only(config):
        typer.echo(
            "Local only: relaylm-auto sends no prompt to a cloud provider. "
            "`relaylm setup --no-local-only` lifts it."
        )
    return mgr.endpoint_url, saved


_RESTS_ON = {
    "gpu_bandwidth": "GPU bandwidth guessed",
    "nominal_gpu_bandwidth": "GPU spec sheet",
}


def _size_note(arch: "ModelArchitecture") -> list[str]:
    guessed = arch.approximate or arch.bits_source == "assumed"
    return ["size estimated"] if guessed else []


def _rests_on(arch: "ModelArchitecture", est: "Estimate") -> list[str]:
    """What a speed rests on, for the fit row (FS-005.3.21, FS-007.3.27)."""
    if est.basis == "measured":
        return ["counted from stream events"] if est.low_confidence else []
    return [_RESTS_ON[a] for a in est.assumed if a in _RESTS_ON] + _size_note(arch)


def _logged_speed(
    model: str, backend: str, gpu: bool, version: str | None = None
) -> float | None:
    """The newest speed measured for `model` as setup serves it: same backend,
    same policy, this machine. A CPU run never decides for a GPU server."""
    from relaylm.ami import profiler, telemetry
    from relaylm.models.registry import find

    spec = find(model)
    # fit names a llama.cpp model "<name> <quant>"; vLLM by its name.
    names = [model, spec.gguf_name] if spec and spec.gguf else [model]
    folder = _ami_folder(None, check=False)
    policy = "all-gpu" if gpu else "ram-resident"
    # fit --start logs a speed under the key of the disk the model is on.
    for name in names:
        key = profiler.hardware_key(_model_disk(name, folder)[0])
        tps = telemetry.latest_speed([name], key, backend, policy, version)
        if tps is not None:
            return tps
    return None


def _refresh_router(
    config: dict[str, Any],
    predicted_tok_s: float | None,
    fresh: "InferenceEndpoint | None" = None,
    estimated: bool = False,
) -> bool:
    """Rebuild the running router from `config` and the live endpoints, plus
    `fresh`; False when it did not start.

    Routing settings are checked before the running router is removed.
    """
    from relaylm.config.loader import load_config, save_config
    from relaylm.container.runtime import runtime_of
    from relaylm.hardware.detector import detect
    from relaylm.router.litellm import ROUTER_PORT, LiteLLMManager

    _check_routing(config)
    typer.echo("Updating prompt router...")
    router_cfg = config["router"]
    rt = runtime_of(config)
    router_port = router_cfg.get("port", ROUTER_PORT)
    host = router_cfg.get("host", "127.0.0.1")
    workers = router_cfg.get("workers")
    # Keys are not in the reuse signature, so a rotated key needs a new
    # container.
    old = LiteLLMManager(rt, port=router_port, host=host, workers=workers)
    try:
        old.check_port()
        old.ensure_image()
        old.remove()
    except RuntimeError as exc:
        typer.echo(f"Error: {exc}", err=True)
        return False
    started = _start_router(
        rt,
        router_port,
        host=host,
        workers=workers,
        team=config.get("mode") == "team",
        on_gpu=detect().has_nvidia_gpu,
        predicted_tok_s=predicted_tok_s,
        fresh=fresh,
        estimated=estimated,
    )
    if started is None:
        return False
    url, windows = started
    config = load_config()
    if fresh and predicted_tok_s is None:
        # The saved speed may be of the last model on this URL (FS-008.3.10).
        config["router"].pop("local_tok_s", None)
        config["router"].pop("local_tok_s_for", None)
    config["router"].update(windows)
    save_config(config)
    typer.echo(f"Router updated at {url}")
    if config.get("agents"):  # `cloud setup` and team servers set up none
        from relaylm.agents.detector import run_autoconfig

        # relaylm-auto's window just changed; agents need the new limit.
        typer.echo(run_autoconfig().summary)
    return True


def _windows(
    url: str, litellm_config: dict[str, Any], env: dict[str, str], context: int | None
) -> dict[str, int]:
    """Context windows to save under ``router`` for a running router."""
    from relaylm.models.selector import MIN_CONTEXT_TOKENS
    from relaylm.router.litellm import auto_uses_cloud, cloud_models, cloud_window

    local = context or MIN_CONTEXT_TOKENS
    clouds = cloud_models(litellm_config) if auto_uses_cloud(litellm_config) else []
    auto = cloud_window(url, env["LITELLM_MASTER_KEY"], clouds) if clouds else local
    return {"context": local, "auto_context": auto}


def _tuned(resolved: "ResolvedVLLMArgs") -> str:
    flags = (
        f"--max-model-len {resolved.max_model_len} "
        f"--max-num-seqs {resolved.max_num_seqs} "
        f"--gpu-memory-utilization {resolved.util:.2f}"
    )
    if "--tensor-parallel-size" in resolved.args:
        i = resolved.args.index("--tensor-parallel-size")
        flags += f" --tensor-parallel-size {resolved.args[i + 1]}"
    return flags


def _setup_endpoint(
    backend: str, spec: "ModelSpec", url: str, router_url: str, context: int | None
) -> "InferenceEndpoint":
    """The endpoint of the server `relaylm setup` runs (FS-010.3.6)."""
    from relaylm.ami.endpoints import InferenceEndpoint, served_id

    model_id = served_id(url) or spec.name
    return InferenceEndpoint(
        backend, spec.name, model_id, url, router_url, context, spec.params_b,
        time.time(),
    )  # fmt: skip


def _install_native(
    specs: "list[ModelSpec]",
    hardware: "HardwareProfile",
    overrides: "VLLMOverrides",
    hf_token: str | None,
    *,
    port: int,
    router_port: int,
    bind: str,
) -> tuple[str, dict[str, Any]]:
    """Install vLLM and LiteLLM as systemd services (team mode, --native).
    Return the router URL and the context windows to save under ``router``."""
    from relaylm import native as native_mod
    from relaylm.config.loader import load_config
    from relaylm.container.vllm import build_vllm_args
    from relaylm.router.litellm import local_host, num_workers, router_inputs

    native_args = build_vllm_args(
        specs,
        total_vram_gb=hardware.primary_gpu_vram_gb,
        free_vram_gb=hardware.primary_gpu_vram_free_gb,
        overrides=overrides,
    )
    typer.echo(f"Auto-tuned: {_tuned(native_args)}")
    config = {**load_config(), "mode": "team"}
    local = f"http://127.0.0.1:{port}/v1"
    # Registered before the service is up: the router is built first.
    fresh = _setup_endpoint("vllm", specs[0], local, local, native_args.max_model_len)
    litellm_config, env = router_inputs(
        config=config, **_router_args(_router_endpoints(config, fresh))
    )
    # sudo drops HF_TOKEN from the environment: keep the one from last time.
    token = hf_token or native_mod.saved_env("HF_TOKEN")
    if token:
        env["HF_TOKEN"] = token
    typer.echo(
        "Installing vLLM and LiteLLM as systemd services; the first run "
        "downloads packages and the model, which can take 15-30 minutes..."
    )
    try:
        native_mod.install(
            native_args.args,
            litellm_config,
            env,
            bind=bind,
            router_port=router_port,
            vllm_port=port,
            workers=num_workers(hardware.cpu_cores),
        )
    except (RuntimeError, ValueError) as exc:
        raise _error_exit(exc) from exc
    endpoint = f"http://{local_host(bind)}:{router_port}/v1"
    return endpoint, {
        **_windows(endpoint, litellm_config, env, native_args.max_model_len)
    }


providers_app = typer.Typer(help="Manage external AI providers")
config_app = typer.Typer(help="Manage RelayLM configuration")
app.add_typer(providers_app, name="providers")
app.add_typer(config_app, name="config")


@app.command()
def setup(
    models: str | None = typer.Option(
        None, "--models", help="Model to serve (overrides auto-detection)"
    ),
    yes: bool = typer.Option(
        False,
        "--yes",
        "--non-interactive",
        help="Auto-accept all prompts (non-interactive mode)",
    ),
    runtime: str | None = typer.Option(
        None,
        "--runtime",
        help="podman, docker, or none: Windows processes (default: the last setup's)",
    ),
    backend: str | None = typer.Option(
        None,
        "--backend",
        help="Model server for this run: vllm or llamacpp (default: vllm on "
        "GPUs with 24 GB of VRAM or more, else llamacpp)",
    ),
    port: int | None = typer.Option(
        None,
        "--port",
        help="Local model server port (default: the last setup's, else 8000)",
    ),
    router: str = typer.Option(
        "litellm",
        "--router",
        help="Prompt router: litellm (default) or none (agents use the model server).",
    ),
    router_port: int | None = typer.Option(
        None,
        "--router-port",
        help="Prompt router port (default: the last setup's, else 4000)",
    ),
    max_model_len: int | None = typer.Option(
        None,
        "--max-model-len",
        help="Advanced: override the context length (max-model-len, llama.cpp -c).",
    ),
    max_num_seqs: int | None = typer.Option(
        None,
        "--max-num-seqs",
        help="Advanced: override the default vLLM max-num-seqs (default 1).",
    ),
    gpu_memory_util: float | None = typer.Option(
        None,
        "--gpu-memory-util",
        help="Advanced: override the auto-computed vLLM gpu-memory-utilization.",
    ),
    team: bool = typer.Option(
        False,
        "--team",
        help="Shared server: LiteLLM listens on the network, vLLM is sized "
        "for many users and all GPUs.",
    ),
    native: bool = typer.Option(
        False,
        "--native",
        help="With --team on Linux: install as systemd services instead of "
        "containers (run with sudo).",
    ),
    bind: str | None = typer.Option(
        None,
        "--bind",
        help="With --team: address LiteLLM listens on (default: the last team "
        "setup's, else 0.0.0.0). vLLM stays on localhost.",
    ),
    local_only: bool | None = typer.Option(
        None,
        "--local-only/--no-local-only",
        help="Keep the prompts of relaylm-auto on this machine, also when the local "
        "model is down or the prompt is too long (default: as saved, else off). "
        "A cloud model asked for by name still works.",
    ),
    workload: str | None = typer.Option(
        None,
        "--workload",
        help="What the model is for, as in `relaylm optimize`: one model is chosen "
        "for it and tuned. The first setup asks.",
    ),
    objective: str | None = typer.Option(
        None,
        "--objective",
        help="With a workload: balanced (default), quality or speed.",
    ),
    no_colibri: bool = typer.Option(
        False,
        "--no-colibri",
        help="On Windows: don't download, check or repair Colibrì in this run. "
        "One that is already here stays, and `relaylm fit` can use it.",
    ),
) -> None:
    """Bootstrap the local AI routing environment."""
    from relaylm.cli import optimize

    choice = optimize.ask_first(
        workload, objective, yes, bool(models or backend or max_model_len or team)
    )
    _run_setup(
        models=models,
        yes=yes,
        runtime=runtime,
        engine=backend,
        port=port,
        router=router,
        router_port=router_port,
        max_model_len=max_model_len,
        max_num_seqs=max_num_seqs,
        gpu_memory_util=gpu_memory_util,
        team=team,
        native=native,
        bind=bind,
        local_only=local_only,
        choice=choice,
    )
    if sys.platform != "win32" or team:
        return
    if no_colibri:
        typer.echo("Skipped installing Colibrì (--no-colibri).")
    else:
        _install_colibri()


def _install_colibri() -> None:
    """Get Colibrì for `relaylm fit`. Last, and only a warning when it fails:
    what setup started does not need it."""
    from relaylm.ami.backends import colibri
    from relaylm.config.loader import load_config

    tty = sys.stdout.isatty()
    announced = False

    def progress(done: int, total: int, elapsed: float) -> None:
        nonlocal announced
        if not announced:
            announced = True
            typer.echo(f"Downloading Colibrì for Windows ({total} MB)...")
        if tty:
            typer.echo(f"\r\033[K  MB: {done}/{total}", nl=False)

    try:
        installed = colibri.install_release(progress)
    except colibri.UnusableError as exc:
        typer.echo(
            f"\nWarning: Colibrì was downloaded and unpacked, but it does not work: "
            f"{exc}\nWhat setup started does not need it. "
            "`relaylm setup` checks it again.",
            err=True,
        )
        return
    except (RuntimeError, OSError) as exc:
        typer.echo(
            f"\nWarning: Colibrì was not installed: {exc}\n"
            "`relaylm fit` works without it, on the other engines. "
            "Run `relaylm setup` to try again, or add `--no-colibri` to skip it.",
            err=True,
        )
        return
    if tty and announced:
        typer.echo("")
    if installed:
        typer.echo(
            f"Installed Colibrì {installed.version} and checked that it runs. "
            "`relaylm fit` can now use it."
        )
    using = colibri.chosen(load_config()) or ""
    if using:
        typer.echo(using)
    if installed is None:
        return
    if installed.no_cuda is None:
        typer.echo("Colibrì can use the GPU.")
    elif installed.no_cuda not in using:  # not just said
        typer.echo(f"Colibrì runs without CUDA here: {installed.no_cuda}.")


def _named_model(
    models: str,
    label: str,
    llamacpp: bool,
    probe: "Callable[[ModelSpec], tuple[str, str]]",
    has_token: bool,
) -> "ModelSpec":
    """The model `--models` names, or an error exit when it cannot be served."""
    from relaylm.models.access import gated_help
    from relaylm.models.registry import REGISTRY, find
    from relaylm.models.selector import resolve_specs, validate_models

    model_list = [m.strip() for m in models.split(",")]
    invalid = validate_models(model_list)
    if invalid:
        typer.echo(f"Error: Invalid model names: {invalid}", err=True)
        raise typer.Exit(code=2)
    if len(model_list) > 1:
        typer.echo(
            f"Error: {label} serves one model per process; pass a single model "
            "to --models.",
            err=True,
        )
        raise typer.Exit(code=2)
    spec = resolve_specs(model_list)[0]
    if llamacpp and spec.gguf is None:
        usable = ", ".join(s.name for s in REGISTRY if s.gguf)
        typer.echo(
            f"Error: llama.cpp needs a GGUF build of '{model_list[0]}', and "
            f"RelayLM knows none. Models it can serve: {usable}",
            err=True,
        )
        raise typer.Exit(code=2)
    if find(model_list[0]) is None:
        typer.echo(
            f"Warning: '{model_list[0]}' is not in the curated registry. "
            f"Auto-sizing will use heuristic estimates "
            f"(~{spec.params_b:.1f}B FP16). Pass --max-model-len / "
            f"--gpu-memory-util to tune if needed."
        )
    repo, access = probe(spec)
    if access == "gated":
        typer.echo("Error: " + gated_help(repo, has_token), err=True)
        raise typer.Exit(code=1)
    if access == "missing":
        typer.echo(
            f"Error: '{repo}' was not found on Hugging Face "
            "(check the spelling; private repos also need HF_TOKEN).",
            err=True,
        )
        raise typer.Exit(code=2)
    return spec


def _our_server(
    hardware: "HardwareProfile",
    managers: "list[VLLMManager]",
    *,
    backend: "Backend",
    held_share: float,
) -> "tuple[ModelSpec | None, float | None]":
    """(model, GB held) of the server this setup replaces, None when unknown.

    `managers` has the one of the last setup's mode first when the mode changes.
    It is empty for a native install, whose vLLM holds `held_share` of each GPU.
    """
    from relaylm.config.loader import load_config
    from relaylm.models.selector import resolve_specs
    from relaylm.native import vllm_active

    saved = [m["name"] for m in load_config().get("models", []) if m.get("name")]
    running = not managers and vllm_active()
    for manager in managers:
        try:
            existing = manager.find_existing()
        except RuntimeError as exc:
            if len(managers) == 1:
                raise _error_exit(exc) from exc
            continue  # reconcile reports it if this setup needs that runtime
        running = any(c.status == "running" for c in existing)
        if running:
            break
    saved_specs = resolve_specs(saved[:1])
    # A saved model without a GGUF build (e.g. from an earlier vLLM setup)
    # can't move to llama.cpp: pick afresh, reconcile replaces the container.
    saved_ok = bool(saved) and not (
        backend == "llamacpp"
        and saved_specs[0].gguf is None
        # Nor can a 4-bit GGUF that fits say the same model fits vLLM.
        or backend == "vllm"
        and running
        and bool(managers)
        and manager.serves_gguf()
        # `relaylm optimize` picked it, for settings this setup does not use.
        or running
        and bool(managers)
        and manager.serves_profile()
    )
    current = saved_specs[0] if running and saved_ok else None
    if not managers:
        # Team mode always gives vLLM this share of each GPU, so it is
        # ours to reuse, even when this run can't find the saved model.
        held = held_share * hardware.primary_gpu_vram_gb if running else None
    else:
        held = (
            manager.held_memory_gb(
                saved_specs[0] if saved else None, hardware.primary_gpu_vram_gb
            )
            if (saved and running) or (manager.replace and not running)
            else None
        )
    return current, held


def _auto_model(
    hardware: "HardwareProfile",
    *,
    backend: "Backend",
    contexts: list[int],
    tp: int,
    current: "ModelSpec | None",
    held: float | None,
    probe: "Callable[[ModelSpec], tuple[str, str]]",
    label: str,
) -> "tuple[ModelSpec, HardwareProfile]":
    """The model to serve on this hardware, and the hardware it was sized for;
    an error exit when none fits."""
    skipped: list[str] = []

    def _available(spec: "ModelSpec") -> bool:
        repo, access = probe(spec)
        if access in ("gated", "missing"):
            skipped.append(repo)
            return False
        return True

    chosen, select_hw, note = _pick_model(
        hardware,
        backend=backend,
        contexts=contexts,
        tp=tp,
        current=current,
        held=held,
        is_available=_available,
        label=label,
    )
    for name in dict.fromkeys(skipped):
        typer.echo(
            f"Skipping {name}: gated model, your account has no access. "
            f"Accept the license at https://huggingface.co/{name} "
            "and set HF_TOKEN to use it."
        )
    if note:
        typer.echo(note)
    if chosen is None:
        if hardware.has_nvidia_gpu:
            free_gb = hardware.primary_gpu_vram_free_gb
            total_gb = hardware.primary_gpu_vram_gb
            room = f"VRAM ({free_gb:.1f} GB free of {total_gb:.1f} GB total)"
        else:
            room = (
                f"RAM ({hardware.ram_available_gb:.1f} GB available "
                f"of {hardware.ram_gb:.1f} GB total)"
            )
        typer.echo(
            f"No local model fits your available {room}.\n"
            "Configure a cloud provider to use cloud inference instead:\n"
            "  relaylm providers add anthropic --key sk-ant-...\n"
            "  relaylm providers add openai    --key sk-...",
            err=True,
        )
        raise typer.Exit(code=1)
    return chosen, select_hw


def _serve_model(
    manager: "VLLMManager",
    spec: "ModelSpec",
    hardware: "HardwareProfile",
    overrides: "VLLMOverrides",
    *,
    llamacpp: bool,
    hf_token: str | None,
    assume_yes: bool,
) -> None:
    """Start or reuse the model server and wait until it answers, showing
    progress; an error exit when it does not."""
    from relaylm.container.runtime import container_logs, container_status, logs_hint
    from relaylm.container.vllm import VLLM_IMAGE, explain_startup_failure
    from relaylm.engines import PROCESS
    from relaylm.hardware.detector import detect

    label, rt = manager.label, manager.runtime
    thing = "process" if rt == PROCESS else "container"
    total_vram_gb = hardware.primary_gpu_vram_gb
    free_vram_gb = hardware.primary_gpu_vram_free_gb

    def _measure_free_vram() -> float:
        # Called after old containers are removed, so their VRAM counts as free.
        nonlocal free_vram_gb
        free_vram_gb = detect().primary_gpu_vram_free_gb
        return free_vram_gb

    typer.echo(f"Checking for existing {label} {thing}...")

    def _confirm(prompt: str) -> bool:
        return typer.confirm(prompt, default=False)

    tty = sys.stdout.isatty()
    last_emit = float("-inf")
    pull_announced = False

    def _emit(msg: str, elapsed: float) -> None:
        nonlocal last_emit
        if tty:
            typer.echo(f"\r\033[K{msg}", nl=False)
        elif elapsed - last_emit >= _PROGRESS_THROTTLE_SECONDS:
            typer.echo(msg)
            last_emit = elapsed

    def _pull_progress(done: int, total: int, elapsed: float) -> None:
        nonlocal pull_announced
        if not pull_announced:
            pull_announced = True
            typer.echo(
                f"Pulling vLLM image ({VLLM_IMAGE}, ~10 GB). "
                "First pull can take 10-30 minutes depending on your connection."
                if not llamacpp
                else f"Pulling llama.cpp image ({manager.image})."
                if rt != PROCESS
                else f"Downloading llama.cpp for Windows ({total} MB)."
            )
        mins, secs = divmod(int(elapsed), 60)
        what = "MB" if rt == PROCESS else "Pulling layers"
        _emit(
            f"  {what}: {done}/{total or '?'} (elapsed {mins}m{secs:02d}s)",
            elapsed,
        )

    def _wait_progress(elapsed: float, last_log: str | None) -> None:
        mins, secs = divmod(int(elapsed), 60)
        snippet = (last_log or "starting up...").strip()
        if len(snippet) > _WAIT_LOG_MAX_CHARS:
            snippet = snippet[: _WAIT_LOG_MAX_CHARS - 1] + "…"
        _emit(f"  Waiting for {label} ({mins}m{secs:02d}s) | {snippet}", elapsed)

    try:
        container_id, reused, resolved = manager.reconcile(
            specs=[spec],
            gpu=hardware.has_nvidia_gpu,
            total_vram_gb=total_vram_gb,
            free_vram_gb=_measure_free_vram,
            overrides=overrides,
            hf_token=hf_token,
            assume_yes=assume_yes,
            confirm=_confirm,
            on_pull_progress=_pull_progress,
        )
    except RuntimeError as exc:
        if tty:
            typer.echo("")
        raise _error_exit(exc) from exc
    if tty and pull_announced:
        typer.echo("")

    if resolved is not None:
        # vLLM only: llama.cpp has no utilization share (util is 0.0).
        if total_vram_gb > 0 and not llamacpp:
            typer.echo(
                f"GPU budget: {resolved.util * total_vram_gb:.2f} GB "
                f"({resolved.util:.0%} of {total_vram_gb:.1f} GB total, "
                f"{free_vram_gb:.1f} GB free)"
            )
        if total_vram_gb > 0:
            typer.echo(
                f"Runtime allocation: weights {resolved.weights_gb:.1f} GB + "
                f"overhead {resolved.overhead_gb:.1f} GB + "
                f"KV cache up to {resolved.kv_budget_gb:.1f} GB"
            )
        if llamacpp:
            where = "GPU" if hardware.has_nvidia_gpu else "CPU"
            typer.echo(
                f"llama.cpp: context {resolved.max_model_len} tokens, "
                f"KV cache {resolved.kv_budget_gb:.1f} GB, all layers on {where}"
            )
        else:
            typer.echo(f"Auto-tuned: {_tuned(resolved)}")

    if reused:
        typer.echo(f"Reusing existing {label} {thing}: {container_id}")
    else:
        typer.echo(f"{label} {thing} started: {container_id}")

    typer.echo(f"Waiting for {label} to load models (5-15 minutes on first run)...")
    last_emit = float("-inf")
    ready_start = time.monotonic()
    ready = manager.wait_until_ready(
        timeout=900.0,
        container_id=container_id,
        on_tick=_wait_progress,
    )
    if tty:
        typer.echo("")
    if not ready:
        status = container_status(rt, container_id)
        if status in ("exited", "dead"):
            # A Python traceback runs ~50 lines; 80 keeps the root cause.
            advice = explain_startup_failure(
                container_logs(rt, container_id, 80),
                spec.name,
                bool(hf_token),
            )
            typer.echo(
                f"{label} {thing} exited during startup (status: {status}).\n"
                f"{advice}\nFull logs: {logs_hint(rt, container_id)}",
                err=True,
            )
        else:
            typer.echo(
                f"{label} did not become ready within 15 minutes. "
                f"Check the logs: {logs_hint(rt, container_id)}",
                err=True,
            )
        raise typer.Exit(code=1)
    ready_elapsed = int(time.monotonic() - ready_start)
    typer.echo(
        f"{label} ready at {manager.endpoint_url} "
        f"(took {ready_elapsed // 60}m{ready_elapsed % 60:02d}s)"
    )


def _undo_agents(config: dict[str, Any], entries: dict[str, Any]) -> None:
    """Take the router out of the agent files in `entries`, and save `config`
    with those that could not be edited."""
    from relaylm.agents.detector import revert_agent_files
    from relaylm.agents.jsonfile import BY_HAND
    from relaylm.config.loader import save_config

    skipped_files = revert_agent_files(entries)
    for name, entry in entries.items():
        file = entry.get("config_file") if isinstance(entry, dict) else None
        if name in skipped_files:
            typer.echo(f"Could not edit {file}: {BY_HAND}.", err=True)
        elif file:
            typer.echo(f"Removed the RelayLM router from {file}")
    if skipped_files:
        config["agents"] = skipped_files  # tried again next time
    save_config(config)


def _print_router_use(endpoint: str, *, team: bool, agents: bool) -> None:
    from relaylm.router.litellm import AUTO_MODEL, master_key

    if not (agents or team):
        # `cloud setup`: only `cloud run`'s proxy uses the key, and it reads it.
        typer.echo("The router's API key is kept in your keychain.")
        return
    typer.echo(
        f"Use model '{AUTO_MODEL}' for automatic routing ('local' or a "
        "provider name to pin one).\n"
        f"API key for the router: {master_key()}"
    )
    if team:
        typer.echo(
            "On each developer's machine, point the agent at this URL and key."
            "\nTry it: "
            f"curl {endpoint}/chat/completions "
            f'-H "Authorization: Bearer {master_key()}" '
            '-H "Content-Type: application/json" '
            f'-d \'{{"model": "{AUTO_MODEL}", '
            '"messages": [{"role": "user", "content": "Hello"}]}\''
        )
    elif agents:
        typer.echo("Run `relaylm autoconfig --claude-code` to route Claude Code too.")


def _run_setup(
    *,
    models: str | None = None,
    yes: bool = False,
    runtime: str | None = None,
    engine: str | None = None,
    port: int | None = None,
    router: str = "litellm",
    router_port: int | None = None,
    max_model_len: int | None = None,
    max_num_seqs: int | None = None,
    gpu_memory_util: float | None = None,
    team: bool = False,
    native: bool = False,
    bind: str | None = None,
    agents: bool = True,
    local_only: bool | None = None,
    choice: tuple[str, str] | None = None,
) -> None:
    """`relaylm setup`. Ports, runtime and bind address not given are the last
    setup's. `agents=False`: leave the coding agents' config alone (FR-001).
    `choice`: the workload and objective to tune a model for first."""
    from relaylm.config.backup import create_backup
    from relaylm.config.loader import load_config, save_config
    from relaylm.container.runtime import image_id, runtime_of
    from relaylm.container.vllm import server_port
    from relaylm.engines import PROCESS, check_port
    from relaylm.hardware.detector import detect
    from relaylm.models.access import check_access
    from relaylm.models.registry import ModelSpec
    from relaylm.models.selector import (
        AGENT_MIN_PARAMS_B,
        LOCAL_ONLY_CONTEXT_TOKENS,
        MIN_CONTEXT_TOKENS,
        TEAM_MIN_CONTEXT_TOKENS,
        VLLM_MIN_VRAM_GB,
        Backend,
        pick_backend,
        select_model,
        spec_to_config_entry,
        tensor_parallel_size,
    )
    from relaylm.platform import is_wsl2, wsl_distro_name
    from relaylm.router.litellm import (
        ROUTER_PORT,
        ROUTERS,
        has_cloud_provider,
        is_local_only,
        num_workers,
    )

    if router not in ROUTERS:
        typer.echo(
            f"Error: --router must be one of {', '.join(ROUTERS)}, got '{router}'",
            err=True,
        )
        raise typer.Exit(code=2)
    if engine not in (None, "vllm", "llamacpp"):
        typer.echo(
            f"Error: --backend must be vllm or llamacpp, got '{engine}'", err=True
        )
        raise typer.Exit(code=2)
    if team and engine == "llamacpp":
        typer.echo("Error: --team serves with vLLM, not llama.cpp.", err=True)
        raise typer.Exit(code=2)
    if native and not team:
        typer.echo("Error: --native is only supported with --team.", err=True)
        raise typer.Exit(code=2)
    if team and router == "none":
        typer.echo(
            "Error: --team needs the LiteLLM router: it is what checks the API key.",
            err=True,
        )
        raise typer.Exit(code=2)
    last = load_config()
    last_router = last.get("router") or {}
    if port is None:
        port = server_port(last)
    if router_port is None:
        # With --router none, `port` is where agents reach the model server.
        routed = last_router.get("type") == "litellm"
        router_port = last_router.get("port", ROUTER_PORT) if routed else ROUTER_PORT
    if bind is None:
        # Outside team mode the saved host is this machine only.
        bind = last_router.get("host") if last.get("mode") == "team" else None
        bind = bind or "0.0.0.0"
    if router != "none":
        if port == router_port:
            typer.echo(
                f"Error: the model server and the router cannot both use port {port}: "
                "pass another --port or --router-port.",
                err=True,
            )
            raise typer.Exit(code=2)
        _check_routing(last)
    if local_only is not None and local_only != is_local_only(last):
        # Saved before any server starts, so that no router is built without it.
        create_backup()
        last.setdefault("routing", {})["local_only"] = local_only
        save_config(last)
    if native:
        from relaylm import native as native_mod

        try:
            native_mod.preflight()
        except RuntimeError as exc:
            raise _error_exit(exc) from exc

    on_wsl2 = is_wsl2()
    if on_wsl2:
        typer.echo(f"Detected WSL2 distro: {wsl_distro_name() or 'unknown'}")

    hardware = detect()
    typer.echo(f"Detected hardware: {hardware}")
    if on_wsl2 and not hardware.has_nvidia_gpu:
        typer.echo(
            "Note: no NVIDIA GPU detected under WSL2. If you have an NVIDIA GPU, "
            "install the Windows-side NVIDIA CUDA on WSL driver and verify "
            "`nvidia-smi` works inside this distro."
        )

    if team and not hardware.has_nvidia_gpu:
        typer.echo(
            "Error: --team serves with vLLM, which needs an NVIDIA GPU.", err=True
        )
        raise typer.Exit(code=1)
    if engine == "vllm" and not hardware.has_nvidia_gpu:
        typer.echo("Error: --backend vllm needs an NVIDIA GPU.", err=True)
        raise typer.Exit(code=2)
    tp = tensor_parallel_size(hardware) if team else 1
    workers = num_workers(hardware.cpu_cores) if team else None

    rt = None
    foreign: list[Foreign] = []
    if not native:
        rt = _choose_runtime(runtime, last, team)
    if rt is None and not native:
        wsl_hint = (
            " On WSL2: enable Docker Desktop's WSL integration for this distro, "
            "or run `sudo apt install podman` inside the distro."
            if on_wsl2
            else ""
        )
        typer.echo(
            "No container runtime found. Install Podman: "
            "https://podman.io/docs/installation" + wsl_hint,
            err=True,
        )
        raise typer.Exit(code=1)
    if engine == "vllm" and rt == PROCESS:
        typer.echo("Error: --backend vllm needs Docker or Podman on Windows.", err=True)
        raise typer.Exit(code=2)
    # The mode of the last setup, whose servers this one takes over.
    before = runtime_of(last) if last_router and rt else rt
    new_mode = before != rt and PROCESS in (before, rt)
    if rt == PROCESS and not new_mode:
        try:
            for p in (port, router_port) if router != "none" else (port,):
                check_port(p)
        except RuntimeError as exc:
            raise _error_exit(exc) from exc
    if rt is not None and rt != PROCESS:
        typer.echo(f"Using container runtime: {rt}")
        foreign = _agree_to_replace(rt, yes)
        hardware = _within_runtime(hardware, rt)

    from relaylm.container.vllm import (
        TEAM_GPU_UTIL,
        VLLMManager,
        VLLMOverrides,
    )

    # Team mode is vLLM only: it batches many users, llama.cpp serves one.
    backend: Backend = "vllm" if team else pick_backend(hardware)
    if engine:
        backend = "vllm" if engine == "vllm" else "llamacpp"
    if rt == PROCESS and backend == "vllm":
        typer.echo("vLLM needs Docker or Podman on Windows, so llama.cpp serves here.")
        backend = "llamacpp"
    saved = None
    if rt and not (models or engine or max_model_len or team):
        from relaylm.cli import optimize

        if choice:
            busy = new_mode or any(c.role == "true" for c in foreign)
            optimize.tune_one(choice, last, hardware, rt, port, yes, local_only, busy)
            last = load_config()
        saved = optimize.for_setup(last, hardware, rt, port)
        if saved:
            backend = saved.profile.backend
    llamacpp = backend == "llamacpp"
    if saved:
        why = "as `relaylm optimize` found"
    elif team:
        why = f"team mode, tensor parallel across {tp} GPU(s)"
    elif engine:
        why = "--backend, for this run"
    elif not hardware.has_nvidia_gpu:
        why = "no NVIDIA GPU"
    elif llamacpp and rt == PROCESS:
        why = f"on GPU 0 with {hardware.primary_gpu_vram_gb:.1f} GB VRAM"
    elif llamacpp:
        why = (
            f"GPU 0 has {hardware.primary_gpu_vram_gb:.1f} GB "
            f"< {VLLM_MIN_VRAM_GB:.0f} GB VRAM"
        )
    else:
        why = f"GPU 0 has {hardware.primary_gpu_vram_gb:.1f} GB VRAM"
    manager = (
        None
        if native
        else VLLMManager(
            runtime=rt, port=port, backend=backend, gpu=hardware.has_nvidia_gpu
        )
    )
    if manager:
        manager.replace = [c.id for c in foreign if c.role == "true"]
        if new_mode and rt and before:
            manager.retire = functools.partial(_retire, before, rt, router)
    label = manager.label if manager else "vLLM"
    typer.echo(f"Backend: {label} ({why})")
    if llamacpp and (gpu_memory_util is not None or max_num_seqs is not None):
        typer.echo("Note: llama.cpp ignores --gpu-memory-util and --max-num-seqs.")
    # Without a cloud provider every prompt runs locally, and agents need room
    # to edit code: prefer a 32k context over a bigger model.
    contexts = [MIN_CONTEXT_TOKENS]
    if team:
        # Shared users get the full context the vLLM cap allows.
        contexts = [TEAM_MIN_CONTEXT_TOKENS]
    elif (
        not saved
        and max_model_len is None
        and (router == "none" or is_local_only(last) or not has_cloud_provider(last))
    ):
        contexts.insert(0, LOCAL_ONLY_CONTEXT_TOKENS)
        typer.echo(
            f"{'Local only' if is_local_only(last) else 'No cloud provider'}: aiming "
            "for a "
            f"{LOCAL_ONLY_CONTEXT_TOKENS // 1024}k context if it fits, so agents "
            "have room to edit code."
        )

    def _probe(spec: ModelSpec) -> tuple[str, str]:
        """(repo, access) for the file the backend will download."""
        if llamacpp:
            repo, file = spec.gguf_repo_file
            return repo, check_access(repo, hf_token, file)
        return spec.name, check_access(spec.name, hf_token)

    hf_token = os.environ.get("HF_TOKEN")
    if not (hf_token or yes or saved):  # a saved model is on this disk
        typer.echo(
            "Hugging Face token not set. A token enables higher download "
            "rate limits and access to gated models "
            "(see https://huggingface.co/settings/tokens). Press Enter to skip."
        )
        entered = getpass.getpass("HF_TOKEN (hidden, optional): ").strip()
        hf_token = entered or None
    if hf_token:
        typer.echo("Using HF_TOKEN for Hugging Face authentication.")
    elif not saved:
        typer.echo(
            "No HF_TOKEN set — downloads will be unauthenticated and rate-limited. "
            "Set HF_TOKEN in your environment to authenticate."
        )

    managers = [manager] if manager else []
    if manager and new_mode:
        gpu = hardware.has_nvidia_gpu
        managers.insert(0, VLLMManager(before, port=port, backend=backend, gpu=gpu))
    current, held = _our_server(
        hardware,
        managers,
        backend=backend,
        held_share=gpu_memory_util or TEAM_GPU_UTIL,
    )
    if saved:
        primary, select_hw = saved.profile.spec, hardware
    elif models:
        primary = _named_model(models, label, llamacpp, _probe, bool(hf_token))
        select_hw = _with_held(hardware, held, tp)
    else:
        primary, select_hw = _auto_model(
            hardware,
            backend=backend,
            contexts=contexts,
            tp=tp,
            current=current,
            held=held,
            probe=_probe,
            label=label,
        )

    typer.echo(f"Selected models: {[primary.name]}")
    if primary.params_b < AGENT_MIN_PARAMS_B:
        typer.echo(
            f"Warning: {primary.name} has under 3B parameters, so coding agents "
            "will often fail to call tools. For agent work, add a cloud provider "
            "(`relaylm providers add ...`) and use its model, e.g. `anthropic`."
        )
    if llamacpp:
        typer.echo(
            f"  weights: {primary.gguf_weights_gb:.1f} GB ({primary.params_b}B params, "
            f"{primary.gguf_quant} GGUF)"
        )
    else:
        typer.echo(
            f"  weights: {primary.weights_gb:.1f} GB ({primary.params_b}B params, "
            f"{primary.dtype})"
        )

    use_gpu = hardware.has_nvidia_gpu
    context = max_model_len
    # vLLM fills its memory budget with context by itself; llama.cpp needs -c.
    if llamacpp and len(contexts) > 1:
        fits = select_model(
            select_hw,
            backend=backend,
            min_context=contexts[0],
            is_available=lambda s: s.name == primary.name,
        )
        if fits is not None:
            context = contexts[0]
    overrides = VLLMOverrides(
        gpu_memory_utilization=gpu_memory_util,
        max_model_len=context,
        max_num_seqs=max_num_seqs,
        # None, not False/1, so single-user container signatures stay the same.
        team=team or None,
        tensor_parallel_size=tp if tp > 1 else None,
    )
    if saved:
        overrides = replace(
            saved.overrides,
            gpu_memory_utilization=gpu_memory_util,
            max_num_seqs=max_num_seqs,
        )
    windows: dict[str, Any]
    if manager is None or rt is None:  # --native
        endpoint, windows = _install_native(
            [primary],
            hardware,
            overrides,
            hf_token,
            port=port,
            router_port=router_port,
            bind=bind,
        )
    else:
        _serve_model(
            manager,
            primary,
            hardware,
            overrides,
            llamacpp=llamacpp,
            hf_token=hf_token,
            assume_yes=yes,
        )

        from relaylm.router.litellm import LiteLLMManager

        endpoint = manager.endpoint_url
        other_routers = [c.id for c in foreign if c.role != "true"]
        if router == "none":
            try:
                old_router = LiteLLMManager(rt, port=router_port)
                old_router.replace = other_routers
                old_router.remove()
            except RuntimeError as exc:
                raise _error_exit(exc) from exc
        else:
            typer.echo("Starting prompt router (LiteLLM)...")
            from relaylm.container.vllm import running_context
            from relaylm.router.litellm import CONTAINER_API_BASE

            started = _start_router(
                rt,
                router_port,
                host=bind if team else "127.0.0.1",
                workers=workers,
                team=team,
                on_gpu=use_gpu,  # what the model server was started with
                predicted_tok_s=saved.profile.tps
                if saved
                else _logged_speed(
                    primary.name,
                    backend,
                    use_gpu,
                    image_id(rt, manager.image),  # the engine version it runs
                ),
                fresh=_setup_endpoint(
                    "llamacpp" if llamacpp else "vllm",
                    primary,
                    manager.endpoint_url,
                    manager.endpoint_url if rt == PROCESS else CONTAINER_API_BASE,
                    running_context(rt),
                ),
                replace=other_routers,
            )
            if started is None:
                raise typer.Exit(code=1)
            endpoint, windows = started

    create_backup()
    config = load_config()
    config["version"] = 1
    config["container_runtime"] = None if rt == PROCESS else rt
    config["models"] = [spec_to_config_entry(primary)]
    config.setdefault("fallback", {"order": ["local"]})
    config["router"] = {
        "type": router,
        "host": bind if team else "127.0.0.1",
        "port": port if router == "none" else router_port,
        "vllm_port": port,
    }
    if router != "none":
        config["router"].update(windows)
    if team:
        config["mode"] = "team"
        config["install"] = "native" if native else "container"
        config["router"]["workers"] = workers
    else:
        config.pop("mode", None)
        config.pop("install", None)
        if rt == PROCESS:
            config["install"] = "process"
    save_config(config)

    from relaylm.agents.detector import run_autoconfig

    if router == "none" and (entries := config.pop("agents", None)):
        _undo_agents(config, entries)
    if agents and not team:
        # After the router config is saved, so agent files get the new port.
        # A team server isn't where the coding agents run.
        typer.echo(run_autoconfig().summary)

    if team and bind in ("0.0.0.0", "::"):
        import socket

        # Teammates connect from other machines, so print a name they can use.
        endpoint = f"http://{socket.gethostname()}:{router_port}/v1"
    typer.echo("Configuration saved to ~/.config/relaylm/config.yml")
    typer.echo(f"Setup complete! Router ready at {endpoint}")
    if router != "none":
        _print_router_use(endpoint, team=team, agents=agents)
    _secrets_check()


@providers_app.command()
def add(
    name: str = typer.Argument(help="Provider name: anthropic or openai"),
    key: str | None = typer.Option(
        None, "--key", help="API key (prompts securely if omitted)"
    ),
    base_url: str | None = typer.Option(None, "--base-url", help="API base URL"),
    model: str | None = typer.Option(
        None, "--model", help="Cloud model for hard prompts (default per provider)"
    ),
    yes: bool = typer.Option(False, "--yes", help="Skip confirmation"),
) -> None:
    """Configure a new external AI provider."""
    from relaylm.providers.manager import SUPPORTED_PROVIDERS, ProviderManager

    if name not in SUPPORTED_PROVIDERS:
        typer.echo(
            f"Error: provider must be 'anthropic' or 'openai', got '{name}'", err=True
        )
        raise typer.Exit(code=2)

    if key is None and not yes:
        resolved_key = getpass.getpass(f"Enter {name} API key: ").strip()
    else:
        resolved_key = (key or "").strip()

    if not resolved_key:
        typer.echo(
            "Error: API key is required (use --key or enter when prompted)", err=True
        )
        raise typer.Exit(code=2)

    try:
        ProviderManager().add_provider(name, resolved_key, base_url, model)
    except RuntimeError as exc:
        raise _error_exit(exc) from exc
    typer.echo(f"Provider '{name}' configured.")
    if key is not None and os.isatty(0):  # typed by a person, not a script
        typer.secho(
            "WARNING: a key typed with --key stays in your shell history, where "
            "coding agents can read it. Omit --key to be prompted instead, and "
            "clear that history entry or rotate the key.",
            fg=typer.colors.YELLOW,
            bold=True,
            err=True,
        )
    _secrets_check()
    _apply_providers()


@providers_app.command("remove")
def remove_cmd(
    name: str = typer.Argument(help="Provider name: anthropic or openai"),
) -> None:
    """Remove a provider and its key; the router stops sending prompts to it."""
    from relaylm.providers.manager import SUPPORTED_PROVIDERS, ProviderManager

    if name not in SUPPORTED_PROVIDERS:
        typer.echo(
            f"Error: provider must be 'anthropic' or 'openai', got '{name}'", err=True
        )
        raise typer.Exit(code=2)
    try:
        ProviderManager().remove_provider(name)
    except RuntimeError as exc:
        raise _error_exit(exc) from exc
    typer.echo(f"Provider '{name}' removed.")
    _apply_providers()


def _apply_providers() -> None:
    """Rebuild the running router so a provider change takes effect."""
    from relaylm.config.loader import load_config

    config = load_config()
    router_cfg = config.get("router", {})
    models = config.get("models", [])
    if router_cfg.get("type") == "litellm" and models:
        if config.get("install") == "native":
            typer.echo(
                "Provider saved. Apply it with `sudo relaylm setup --team "
                "--native --yes`."
            )
            return
        # The speed setup or fit --start last routed with, if any.
        if not _refresh_router(config, router_cfg.get("local_tok_s")):
            typer.echo("Provider saved; re-run `relaylm setup` to apply.", err=True)
            raise typer.Exit(code=1)


@providers_app.command("list")
def list_cmd() -> None:
    """List configured providers."""
    from relaylm.providers.manager import ProviderManager

    mgr = ProviderManager()
    providers = mgr.list_providers()
    if not providers:
        typer.echo("No providers configured.")
        return
    for p in providers:
        key_status = "key set" if p["has_key"] else "no key"
        typer.echo(f"  {p['name']}: enabled={p['enabled']}, {key_status}")


@config_app.command()
def show() -> None:
    """Print current configuration. API keys are never stored in it."""
    from relaylm.config.loader import load_config

    config = load_config()
    if not config:
        typer.echo("No configuration found. Run 'relaylm setup' first.")
        raise typer.Exit(code=1)
    typer.echo(config)


@config_app.command()
def path() -> None:
    """Print the configuration file path."""
    from relaylm.config.loader import get_config_path

    typer.echo(str(get_config_path()))


@config_app.command()
def restore(
    timestamp: str | None = typer.Argument(None, help="Backup timestamp to restore"),
    list_backups: bool = typer.Option(False, "--list", help="List available backups"),
) -> None:
    """Restore configuration from a backup."""
    from relaylm.config.backup import list_backups as get_backups
    from relaylm.config.backup import restore_backup

    if list_backups:
        backups = get_backups()
        if not backups:
            typer.echo("No backups found.")
            return
        for b in backups:
            typer.echo(f"  {b['timestamp']}")
        return

    if timestamp is None:
        typer.echo(
            "Specify a timestamp or use --list to see available backups.", err=True
        )
        raise typer.Exit(code=2)

    result = restore_backup(timestamp)
    if result is None:
        typer.echo(f"Backup '{timestamp}' not found.", err=True)
        raise typer.Exit(code=1)
    typer.echo(f"Configuration restored from backup '{timestamp}'.")


_BLOCKED = "blocked in config.yml (ami.blocked_models)"


def _same_name(name: str) -> str:
    """One form for every name of the same model files (FS-005.3.32)."""
    from relaylm.models.registry import REGISTRY

    path = os.path.expanduser(name)
    if os.path.exists(path):
        return os.path.normcase(os.path.realpath(path))
    # llama.cpp serves a registry model's GGUF under its plain name too.
    for spec in REGISTRY:
        if spec.gguf and spec.name.casefold() == name.casefold():
            name = spec.gguf_name
    return name.casefold()


def _fit_doc(
    rows: "list[FitRow]",
    failures: list[tuple[str, str, str]],
    space: dict[str, tuple[bool, float]],
    min_tps: float,
    winner: "Row | None",
    unknown: "Row | None",
    fit_winner: "Row | None",
) -> dict[str, Any]:
    """What `relaylm fit --json` prints."""
    from relaylm.ami.planner import is_useful
    from relaylm.models.selector import MIN_CONTEXT_TOKENS

    out = []
    for arch, plan, est, choice, reasons in rows:
        on_disk, free = space[arch.name]
        row: dict[str, Any] = {
            "model": arch.name,
            "total_params_b": arch.total_params_b,
            "size_estimated": bool(_size_note(arch)),
            "on_disk": on_disk,
        }
        if not on_disk:
            row |= {"download_gb": arch.weights_gb, "free_gb": free}
        if plan is None:
            row |= {"status": "does_not_fit", "problem": "does not fit"}
        else:
            if choice:
                plan, est = choice[1], choice[2]
                row["status"] = "ok" if est else "speed_unknown"
            else:
                row |= {"status": "no_backend", "backend_problems": reasons}
            if est is None:
                row["problem"] = "not enough data"
            row |= {
                "backend": choice[0].name if choice else None,
                "policy": plan.policy,
                "decode_tps": list(est.decode_tps) if est else None,
                "full_context_tps": est.full_context_tps if est else None,
                "basis": est.basis if est else None,
                "assumed": list(est.assumed) if est else [],
                "load_s": est.load_s if est else None,
                "useful": bool(choice) and is_useful((arch, plan, est), min_tps),
                **{f"{t}_gb": plan.tier_gb(t) for t in ("gpu", "ram", "nvme")},
            }
        out.append(row)
    out += [
        {"model": name, "status": status, "problem": why}
        for name, status, why in failures
    ]
    return {
        "context": MIN_CONTEXT_TOKENS,
        "min_tokens_per_s": min_tps,
        "models": out,
        "largest_useful": winner[0].name if winner else None,
        "largest_fit": fit_winner[0].name if fit_winner else None,
        "largest_speed_unknown": unknown[0].name if unknown else None,
    }


def _print_fit(
    rows: "list[FitRow]",
    failures: list[tuple[str, str, str]],
    space: dict[str, tuple[bool, float]],
    folder: Path,
    min_tps: float,
    winner: "Row | None",
    unknown: "Row | None",
    fit_winner: "Row | None",
) -> None:
    """The table `relaylm fit` prints, and its largest models."""
    from relaylm.models.selector import MIN_CONTEXT_TOKENS

    runnable = {r[0].name: r[3] for r in rows if r[3]}
    width = max([len(r[0].name) for r in rows] + [len(f[0]) for f in failures] + [5])
    for arch, plan, est, choice, reasons in rows:
        size = f"{arch.total_params_b:.1f}B"
        note = "".join(f" ({n})" for n in _size_note(arch))
        if plan is None:
            typer.echo(f"  {arch.name:<{width}}  {size:>7}  does not fit{note}")
            continue
        if not choice:
            typer.echo(
                f"  {arch.name:<{width}}  {size:>7}  {plan.policy:<14}  "
                f"fits, but no backend can run it{note}"
            )
            for name, reason in reasons.items():
                typer.echo(f"      {name}: {reason}")
        else:
            backend, plan, est = choice
            tiers = "  ".join(
                f"{t.upper()} {plan.tier_gb(t):.1f} GB" for t in ("gpu", "ram", "nvme")
            )
            if est is None:
                speed = f"speed unknown (not enough data){note}"
            else:
                low, high = est.decode_tps
                basis = ", ".join([est.basis, *_rests_on(arch, est)])
                full = est.full_context_tps
                at_full = f", {full:.1f} at full context" if full else ""
                load = f"{est.load_s:.0f}s" if est.load_s is not None else "?"
                speed = f"{low:.1f}-{high:.1f} tok/s ({basis}){at_full}  load {load}"
            typer.echo(
                f"  {arch.name:<{width}}  {size:>7}  {plan.policy:<14}  "
                f"{backend.name:<8}  {speed}  {tiers}"
            )
        on_disk, free = space[arch.name]
        if not on_disk and arch.weights_gb > free:
            typer.echo(
                f"      not on disk: download needs {arch.weights_gb:.0f} GB, "
                f"{free:.0f} GB free in {folder}"
            )
    for name, _, why in failures:
        typer.echo(f"  {name:<{width}}  {why}")
    typer.echo("")
    if winner and winner[1] and winner[2]:
        low, high = winner[2].decode_tps
        typer.echo(
            f"Largest useful model: {winner[0].name} on "
            f"{runnable[winner[0].name][0].name}, {winner[1].policy}, "
            f"{low:.1f}-{high:.1f} tok/s"
        )
    else:
        useful = "known to be useful" if unknown else "useful"
        typer.echo(f"No model is {useful} on this machine (minimum {min_tps:g} tok/s)")
    if unknown and (not winner or unknown[0].total_params_b > winner[0].total_params_b):
        name = unknown[0].name
        backend, plan, _ = runnable[name]
        typer.echo(
            f"Largest model of unknown speed: {name} on {backend.name}, "
            f'{plan.policy} (relaylm fit "{name}" --start measures it)'
        )
    if fit_winner and fit_winner[1] and fit_winner is not winner:
        if slow := runnable.get(fit_winner[0].name):
            speed = (
                f"{slow[2].trusted_tps or slow[2].decode_tps[0]:.1f} tok/s, "
                "under the minimum"
                if slow[2]
                else "at an unknown speed"
            )
            why = f"a backend here runs it only as {slow[1].policy}, {speed}"
        else:
            why = "see its row for why it cannot run here"
        typer.echo(
            f"Largest model this hardware fits: {fit_winner[0].name}, "
            f"{fit_winner[1].policy} ({why})"
        )
    typer.echo(
        f"Context {MIN_CONTEXT_TOKENS} tokens. "
        "Prompt processing speed is not estimated."
    )


@app.command()
def fit(
    models: list[str] = typer.Argument(
        None,
        help="Models to check (Hub ids, catalog names, folders or GGUF files); "
        "default: the catalog",
    ),
    as_json: bool = typer.Option(False, "--json", help="Print one JSON document"),
    model_dir: Path | None = typer.Option(
        None, "--model-dir", help="Where models live (default: ami.model_dir)"
    ),
    start: bool = typer.Option(
        False, "--start", help="Start the largest useful model on the fastest backend"
    ),
) -> None:
    """The largest useful model this machine can run, and how fast."""
    import json

    if start and as_json:
        typer.echo("Use --start or --json, not both.", err=True)
        raise typer.Exit(code=2)

    from relaylm.ami import analyzer, artifacts, backends, catalog
    from relaylm.ami.planner import (
        largest_speed_unknown,
        largest_useful,
        plan_best,
    )
    from relaylm.config.loader import load_config
    from relaylm.models.selector import MIN_CONTEXT_TOKENS

    ami = load_config().get("ami") or {}
    try:
        min_tps = float(ami.get("min_tokens_per_s", 2.0))
    except (TypeError, ValueError):
        typer.echo("ami.min_tokens_per_s in config.yml must be a number.", err=True)
        raise typer.Exit(code=1) from None
    blocked = ami.get("blocked_models") or []
    if not isinstance(blocked, list) or not all(isinstance(b, str) for b in blocked):
        typer.echo(
            "ami.blocked_models in config.yml must be a list of model names.", err=True
        )
        raise typer.Exit(code=1)
    blocked = {_same_name(b) for b in blocked}
    from relaylm.ami import profiler

    topo = _ami_topology(model_dir)
    folder = _ami_folder(model_dir)
    by_device = {profiler.device(folder): topo}  # one probe per disk
    read: set[int] = set()  # disks whose speed was read from a model's file
    engines = _engines(model_dir)

    rows: list[FitRow] = []
    # (name, status, why) of each model that is not planned
    failures: list[tuple[str, str, str]] = []
    if models:
        archs = []
        # `<model> <quant>` names exist only in the catalog, not on the Hub.
        listed = {a.name: a for a in catalog.candidates() if " " in a.name}
        for name in models:
            if _same_name(name) in blocked:
                failures.append((name, "blocked", _BLOCKED))
                continue
            try:
                # Plan from the files that would be started: a local folder may be
                # incomplete and a cached copy used, or a later split part named.
                files = None
                if os.path.exists(os.path.expanduser(name)):
                    roots = artifacts.search_roots(folder)
                    files = artifacts.local_artifact(name, roots)
                elif name in listed:
                    archs.append(listed[name])
                    continue
                archs.append(analyzer.analyze(name, files=files))
            except analyzer.AnalyzerError as exc:
                failures.append((name, "error", str(exc)))
    else:
        archs = []
        for arch in catalog.candidates():
            if _same_name(arch.name) in blocked:
                failures.append((arch.name, "blocked", _BLOCKED))
            else:
                archs.append(arch)
    # Per model: whether its files are on disk, and the free GB where they are
    # or would be downloaded. Judged per model, never summed (FS-005.3.15).
    space: dict[str, tuple[bool, float]] = {}
    for arch in archs:
        here, on_disk = _model_topology(arch.name, folder, by_device, read)
        space[arch.name] = (on_disk, here.storage.free_gb)
        # Hardware alone: modeled, since speeds belong to a backend (FS-005.3.19).
        best = plan_best(arch, here, MIN_CONTEXT_TOKENS)
        if best is None:
            rows.append((arch, None, None, None, {}))
        else:
            choice, reasons = backends.pick(arch, here, MIN_CONTEXT_TOKENS, engines)
            rows.append((arch, *best, choice, reasons))
    # The largest model a backend here can run, and the largest the hardware fits.
    run_rows = [(r[0], r[3][1], r[3][2]) for r in rows if r[3]]
    winner = largest_useful(run_rows, min_tps)
    unknown = largest_speed_unknown(run_rows)
    fit_winner = largest_useful([r[:3] for r in rows], min_tps)
    # What a backend runs usefully fits, whatever was modeled (FS-005.3.31).
    if winner and (
        not fit_winner or winner[0].total_params_b >= fit_winner[0].total_params_b
    ):
        fit_winner = winner

    if as_json:
        doc = _fit_doc(rows, failures, space, min_tps, winner, unknown, fit_winner)
        typer.echo(json.dumps(doc, indent=2))
        return

    _print_fit(rows, failures, space, folder, min_tps, winner, unknown, fit_winner)
    cap = topo.gpus[0].compute_cap if topo.gpus else None
    for engine, _ in engines:
        gpu_note = getattr(engine, "gpu_note", None)
        if gpu_note and (note := gpu_note(cap)):
            typer.echo(f"Note: {note}")
    if start:
        chosen = winner or unknown
        if unknown and not winner:
            from relaylm.ami import telemetry

            # One that cannot start stays of unknown speed: try the next.
            untried = []
            for r in run_rows:
                here, _ = _model_topology(r[0].name, folder, by_device, read)
                if not telemetry.failed_last(r[0].name, here.key):
                    untried.append(r)
            if (other := largest_speed_unknown(untried)) and other[0] != unknown[0]:
                typer.echo(f"{unknown[0].name} did not start last time; skipping it.")
                chosen = other
        if not chosen:
            stuck = [r for r in rows if r[1] and not r[3]]
            if fit_winner:
                # A model a backend runs too slowly has no reasons to show.
                stuck = [r for r in stuck if r[0] is fit_winner[0]]
            if stuck:
                top = max(stuck, key=lambda r: r[0].total_params_b)
                _no_backend(top[0].name, top[4])
            raise typer.Exit(code=1)
        if not winner:
            typer.echo(
                f"The speed of {chosen[0].name} is unknown; starting it to measure it."
            )
        _start_on_best_backend(
            chosen[0], model_dir, MIN_CONTEXT_TOKENS, engines, min_tps
        )


@app.command()
def bench(
    url: str | None = typer.Option(
        None, "--url", help="OpenAI URL to measure (default: the local server)"
    ),
    tokens: int = typer.Option(128, "--tokens", min=1, help="Tokens per reply"),
) -> None:
    """Measure time to first token and decode speed of a running server."""
    from relaylm.ami import bench as ami_bench
    from relaylm.ami import profiler, telemetry
    from relaylm.config.loader import load_config
    from relaylm.container.vllm import server_port

    target = (url or f"http://127.0.0.1:{server_port(load_config())}/v1").rstrip("/")
    try:
        result = ami_bench.run(target, tokens)
    except RuntimeError as exc:
        typer.echo(f"{exc} ({target})", err=True)
        raise typer.Exit(code=1) from None
    typer.echo(f"Model: {result.model}")
    typer.echo(f"Time to first token: {result.ttft_s:.2f} s")
    typer.echo(f"Decode: {result.decode_tps:.1f} tok/s{_estimated(result)}")
    # Backend, policy and context are unknown here, so this never feeds plans.
    telemetry.record(
        {
            # The key alone: no disk probe for an event no plan reads.
            "hardware": profiler.hardware_key(_ami_folder(None, check=False)),
            "model": result.model,
            "decode_tps": result.decode_tps,
            "ttft_s": result.ttft_s,
            "token_source": result.token_source,
            "completion_tokens": result.completion_tokens,
            "outcome": "ok",
        }
    )


def _estimated(result: "BenchResult | None") -> str:
    """Says when a speed counted stream events because the server gave no count."""
    if (
        result is None
        or result.token_source != "stream_events"
        or result.completion_tokens is None
    ):
        return ""
    return f" (estimated from {result.completion_tokens} stream events)"


def _ami_folder(model_dir: Path | None, check: bool = True) -> Path:
    """The folder models live in; `check` creates the default or exits."""
    from relaylm.config.loader import load_config

    named = model_dir or (load_config().get("ami") or {}).get("model_dir")
    folder = Path(os.path.expanduser(named or Path.home() / ".cache" / "huggingface"))
    if not check:
        return folder
    if not named:
        folder.mkdir(parents=True, exist_ok=True)
    elif not folder.is_dir():
        # A typo must not leave an empty folder behind.
        typer.echo(f"No folder at {folder}.", err=True)
        raise typer.Exit(code=1)
    return folder


def _ami_topology(model_dir: Path | None) -> "MemoryTopology":
    """This machine's topology, measured on the folder models live in."""
    from relaylm.ami import profiler

    return profiler.profile_topology(_ami_folder(model_dir))


telemetry_app = typer.Typer(help="The local log of measured speeds")
app.add_typer(telemetry_app, name="telemetry")


@telemetry_app.command("clear")
def telemetry_clear() -> None:
    """Delete the telemetry log and its rotated copy."""
    from relaylm.ami import telemetry

    telemetry.clear()
    typer.echo("Telemetry log deleted.")


@app.command()
def stop(
    backend: str | None = typer.Argument(
        None, help="colibri, vllm or llamacpp; all by default"
    ),
) -> None:
    """Stop the servers `relaylm fit --start` started, and route without them.

    Without containers (Windows), it also stops those `relaylm setup` started."""
    from relaylm.ami import backends, endpoints
    from relaylm.config.loader import load_config
    from relaylm.container.runtime import (
        remove_container,
        runtime_of,
        stop_container,
    )
    from relaylm.engines import PROCESS

    if backend is not None:
        try:
            backends.get_backend(backend)
        except ValueError as exc:  # a typo must not read as "nothing is running"
            raise _error_exit(exc, code=2) from exc
    config = load_config()
    targets = [r for r in endpoints.load() if backend in (None, r.backend)]
    # Without containers, only this command can end what `setup` started.
    on_host = config.get("install") == "process"
    if not targets and not (on_host and backend is None):
        typer.echo("Nothing that relaylm fit --start started is running.")
        return
    gone = []
    failed = False
    for r in targets:
        try:
            if r.backend == "colibri":
                backends.get_backend("colibri").stop()
            elif r.container_id:
                # A record from before `runtime` was kept has only the config.
                rt = r.runtime or runtime_of(config)
                stop_container(rt, r.container_id)
                remove_container(rt, r.container_id)
            elif on_host:
                _end_servers(PROCESS, router=False)
            else:
                typer.echo(
                    f"{r.model} was started by `relaylm setup`; it keeps running."
                )
                continue
        except (RuntimeError, OSError, subprocess.SubprocessError) as exc:
            typer.echo(f"Could not stop {r.model} on {r.backend}: {exc}", err=True)
            failed = True  # still registered, so the next `stop` finds it
            continue
        typer.echo(f"Stopped {r.model} on {r.backend}.")
        gone.append(r)
    endpoints.unregister(gone)
    if on_host and backend is None:
        try:
            model = _end_servers(PROCESS, router=False)
            if _end_servers(PROCESS, router=True):
                typer.echo("Stopped the router.")
            elif not (model or gone):
                typer.echo("Nothing was running.")
            typer.echo("`relaylm setup --yes` starts everything again.")
        except RuntimeError as exc:
            typer.echo(f"Could not stop the router: {exc}", err=True)
            failed = True
        raise typer.Exit(code=1 if failed else 0)
    router = config.get("router") or {}
    if router.get("type") != "litellm" or not any(r.router_url for r in gone):
        pass  # the router never knew them
    elif config.get("install") == "native":
        typer.echo(_NATIVE_ADVICE)
    elif not _refresh_router(config, router.get("local_tok_s")):
        typer.echo("The router was not updated.", err=True)
        failed = True
    if failed:
        raise typer.Exit(code=1)


_START_ATTEMPTS = 3


def _route_started(backend: Any, tok_s: float | None, estimated: bool = False) -> None:
    """Register what `backend` serves, so `stop` finds it, and rebuild the router
    around it, the latest started being its local model (FS-010.3.5)."""
    from relaylm.ami import endpoints
    from relaylm.config.loader import load_config

    config = load_config()
    served = backend.served()
    if served is not None:
        endpoints.register(served)  # first: nothing below may lose the server
    if (config.get("router") or {}).get("type") != "litellm":
        return
    if served is None or served.router_url is None:
        why = getattr(backend, "unroutable", None) or "it reports no endpoint"
        typer.echo(f"The router cannot reach it: {why}.")
        return
    if config.get("install") == "native":
        typer.echo(_NATIVE_ADVICE)
    elif not _refresh_router(config, tok_s, fresh=served, estimated=estimated):
        typer.echo("The model runs, but the router was not updated.", err=True)
        raise typer.Exit(code=1)


_NATIVE_ADVICE = (
    "Apply it to the router with `sudo relaylm setup --team --native --yes`."
)


def _engines(model_dir: Path | None) -> list[tuple[Any, Any]]:
    """The local backends with their own measured speeds; the order breaks ties."""
    from relaylm.ami import backends, telemetry

    names = ("vllm", "llamacpp", "colibri")
    engines = [backends.get_backend(n, model_dir) for n in names]
    return [(b, telemetry.TelemetryHistory(b.name, b.version)) for b in engines]


def _model_disk(name: str, folder: Path) -> tuple[Path, bool]:
    """The folder holding `name`'s files, and whether they are there; a model
    not on disk is placed where it would be downloaded (FS-005.3.14)."""
    from relaylm.ami import artifacts

    where = artifacts.local_artifact(name, artifacts.search_roots(folder))
    if where is None:
        return folder, False
    return (where if where.is_dir() else where.parent), True


def _model_topology(
    name: str, folder: Path, by_device: dict[int, "MemoryTopology"], read: set[int]
) -> tuple["MemoryTopology", bool]:
    """The topology of the disk holding `name`'s files, and whether they are
    there; one probe per disk, and one read of a model's file, noted in `read`,
    when that probe could not tell the speed (FS-005.3.33)."""
    from relaylm.ami import profiler

    disk, on_disk = _model_disk(name, folder)
    dev = profiler.device(disk)
    if dev not in by_device:
        by_device[dev] = profiler.profile_topology(disk)
    topo = by_device[dev]
    if on_disk and topo.storage.seq_read_gbs.value is None and dev not in read:
        if found := profiler.read_in_place(topo, disk):
            read.add(dev)
            by_device[dev] = found
    return by_device[dev], on_disk


def _no_backend(name: str, reasons: dict[str, str]) -> None:
    from relaylm.ami.backends import colibri

    typer.echo(f"No backend can run {name}:", err=True)
    typer.echo("\n".join(f"  {n}: {r}" for n, r in reasons.items()), err=True)
    if any("coli was not found" in r for r in reasons.values()):
        typer.echo(colibri.install_help(), err=True)


def _turn_costs(before: Any, after: Any) -> dict[str, float]:
    """Disk-wait and compute seconds per token over the turns a benchmark
    added to a `/profile` (FS-007.3.16); empty when they cannot be read.
    shortcut: a turn's figures include its prompt; the benchmark's are short."""
    try:
        added = int(after["seq"]) - int(before["seq"])
        turns = after["turns"][-added:] if added > 0 else []
        tokens = sum(t["completion_tokens"] for t in turns)
        if not tokens:
            return {}
        compute = ("expert_matmul_s", "attention_s", "lm_head_s")
        return {
            "io_s_per_token": sum(t["expert_wait_s"] for t in turns) / tokens,
            "compute_s_per_token": sum(t[k] for t in turns for k in compute) / tokens,
        }
    except (KeyError, TypeError, ValueError):
        return {}


def _start_on_best_backend(
    arch: "ModelArchitecture",
    model_dir: Path | None,
    context: int,
    engines: list[tuple[Any, Any]],
    min_tps: float,
) -> None:
    """Start `arch` on the fastest backend; on a failed or slow start, stop it
    and try the next best plan, up to `_START_ATTEMPTS` in all. A plan of
    unknown speed is judged by `min_tps` (FS-007.3.24)."""
    from relaylm.ami import backends, estimator, telemetry
    from relaylm.ami import bench as ami_bench
    from relaylm.ami.backends.base import agent_refusal

    tried: set[tuple[str, str]] = set()
    attempts: list[str] = []
    for _ in range(_START_ATTEMPTS):
        # Read free RAM, VRAM and disk again: other programs may have changed them.
        topo, _ = _model_topology(arch.name, _ami_folder(model_dir), {}, set())
        pick, reasons = backends.pick(arch, topo, context, engines, tried)
        if pick is None:
            if attempts:
                break
            _no_backend(arch.name, reasons)
            raise typer.Exit(code=1)
        backend, plan, est = pick
        tried.add((backend.name, plan.policy))
        # Lenient: engine overhead, not bandwidth, limits a small model on a GPU.
        # Nor does a speed counted from events set a bar (FS-007.3.37).
        expected = (est.full_context_tps or est.trusted_tps or 0.0) if est else 0.0
        typer.echo(f"Starting {arch.name} on {backend.name} ({plan.policy})...")
        chosen = getattr(backend, "chosen", None)
        if chosen and (using := chosen()):
            typer.echo(using)
        warning = getattr(backend, "version_warning", None)
        if warning and (note := warning()):
            typer.echo(f"Warning: {note}.")
        outcome, tps, ttft, rough = "failed_start", None, None, False
        result: ami_bench.BenchResult | None = None
        costs: dict[str, float] = {}
        profile = getattr(backend, "turn_profile", None)
        try:
            backend.start(backend.configure(arch, plan))
            typer.echo("Measuring speed...")
            before = profile() if profile else None
            result = ami_bench.run(backend.endpoint())
            costs = _turn_costs(before, profile() if profile else None)
            tps, ttft = result.decode_tps, result.ttft_s
            # Counted events can be far off: they never stop it (FS-007.3.35).
            rough = result.token_source == "stream_events"
            outcome = "too_slow" if tps < expected / 2 and not rough else "ok"
        except ami_bench.UnmeasurableError as exc:
            typer.echo(f"The speed could not be measured: {exc}.")
            outcome = "unmeasured"
        except (
            RuntimeError,
            OSError,
            ValueError,
            subprocess.SubprocessError,
        ) as exc:
            typer.echo(f"{backend.name} did not start: {exc}", err=True)
        except KeyboardInterrupt:
            # Not registered yet, so `relaylm stop` could never find it.
            typer.echo(f"\nStopping {backend.name}...", err=True)
            backend.stop()
            raise
        telemetry.record(
            {
                "hardware": topo.key,
                "model": arch.name,
                "backend": backend.name,
                "policy": plan.policy,
                "context": plan.context,
                "decode_tps": tps,
                "ttft_s": ttft,
                "token_source": result and result.token_source,
                "completion_tokens": result and result.completion_tokens,
                "outcome": outcome,
                # What the model predicted, so runs can calibrate it (FS-007.3.15).
                "predicted_tps": est and est.modeled_tps and list(est.modeled_tps),
                "modeled_io_s": est and est.io_s,
                "active_params_b": arch.active_params_b,
                "estimator_version": estimator.ESTIMATOR_VERSION,
                # What identifies a comparable run (FS-007.3.19).
                "backend_version": backend.version(plan.policy),
                "quant": arch.quant[0],
                "cache_gb": plan.cache_gb,
                **costs,
            }
        )
        speed = f" at {tps:.1f} tok/s{_estimated(result)}" if result else ""
        # Still logged as ok: it is a measurement, and `fit` shows it from now on.
        under = not expected and tps is not None and tps < min_tps
        if outcome == "unmeasured" or (outcome == "ok" and (rough or not under)):
            if tps is not None and (under or tps < expected / 2):
                typer.echo(
                    f"Below the {expected or min_tps:.1f} tok/s expected, but "
                    "the speed is only estimated, so it keeps running."
                )
            typer.echo(f"Running{speed}. OpenAI URL: {backend.endpoint()}")
            if refusal := agent_refusal(backend):
                typer.echo(f"Warning: {refusal}; coding agents cannot use it.")
            logged = est if est and est.basis == "measured" else None
            if rough and logged and not logged.low_confidence:
                tps, rough = logged.decode_tps[0], False  # more reliable
            _route_started(backend, tps, estimated=rough)
            return
        if outcome == "too_slow":
            typer.echo(
                f"Too slow{speed} (expected at least {expected:.1f}); stopping it."
            )
        if under:
            typer.echo(f"Under the minimum{speed} (minimum {min_tps:g}); stopping it.")
            outcome = "under the minimum"
        try:
            backend.stop()
        except (RuntimeError, OSError, subprocess.SubprocessError) as exc:
            typer.echo(f"Could not stop {backend.name}: {exc}", err=True)
        attempts.append(f"  {backend.name} ({plan.policy}): {outcome}{speed}")
    typer.echo(f"No start of {arch.name} worked:", err=True)
    typer.echo("\n".join(attempts), err=True)
    raise typer.Exit(code=1)


@app.command("optimize")
def optimize_cmd(
    workload: str | None = typer.Option(
        None,
        "--workload",
        help="What the model is for: coding, chat, documents, evaluation, "
        "red-teaming, translation, summarization, clinical, financial, research "
        "or education. Asked when omitted.",
    ),
    objective: str = typer.Option(
        "balanced",
        "--objective",
        help="balanced: the best model that is fast enough; quality: the same, "
        "with four times looser goals; speed: the shortest wait.",
    ),
    model: str | None = typer.Option(
        None, "--model", help="Only models whose name has these parts: qwen-coder"
    ),
    yes: bool = typer.Option(
        False, "--yes", "--non-interactive", help="Accept all questions"
    ),
    local_only: bool | None = typer.Option(
        None,
        "--local-only/--no-local-only",
        help="Keep the prompts of relaylm-auto on this machine (default: as saved; "
        "clinical and financial ask).",
    ),
    reset: bool = typer.Option(
        False, "--reset", help="Forget the saved configuration, and do nothing else"
    ),
) -> None:
    """Find, run and save the best local model setup for what you do."""
    from relaylm.cli import optimize

    if reset:
        optimize.reset()
    else:
        optimize.run(model, workload, objective, yes, local_only)


@app.command()
def info() -> None:
    """Print runtime/build info — version, package location, git SHA, platform."""
    from relaylm._buildinfo import runtime_info

    rt = runtime_info()
    width = max(len(k) for k in rt)
    for key, val in rt.items():
        typer.echo(f"  {key:<{width}}  {val}")
    _secrets_check()


autoconfig_app = typer.Typer(
    help="Auto-detect and configure supported coding agents (OpenCode, Claude Code)."
)
app.add_typer(autoconfig_app, name="autoconfig")


@autoconfig_app.callback(invoke_without_command=True)
def autoconfig(
    ctx: typer.Context,
    dry_run: bool = typer.Option(
        False, "--dry-run", help="Scan and report what would change without writing"
    ),
    yes: bool = typer.Option(
        False,
        "--yes",
        "--non-interactive",
        help="Skip confirmation prompt, apply changes immediately",
    ),
    claude_code: bool = typer.Option(
        False,
        "--claude-code",
        help="Also route Claude Code through the router (edits its settings.json).",
    ),
    set_default: bool = typer.Option(
        False,
        "--set-default",
        help="Make relaylm/relaylm-auto OpenCode's default model.",
    ),
) -> None:
    from relaylm.agents.detector import run_autoconfig

    if ctx.invoked_subcommand is not None:
        return

    opts = {"claude_code": claude_code, "set_default": set_default}
    try:
        if dry_run:
            result = run_autoconfig(dry_run=True, **opts)
            typer.echo(result.summary)
            return

        if not yes:
            preview = run_autoconfig(dry_run=True, **opts)
            typer.echo(preview.summary)

            if not any(a.detected for a in preview.agents) and not claude_code:
                return

            if not sys.stdin.isatty():
                typer.echo(
                    "\nRefusing to apply changes without confirmation. "
                    "Re-run with --yes to skip the prompt.",
                    err=True,
                )
                raise typer.Exit(code=1)

            if not typer.confirm("\nApply these changes?", default=True):
                typer.echo("Aborted. No changes made.")
                return

        result = run_autoconfig(**opts)
        typer.echo(result.summary)
        _secrets_check()
        if result.failed:
            raise typer.Exit(code=1)

    except (typer.Exit, typer.Abort):
        raise  # both are RuntimeErrors: not a failure of autoconfig
    except PermissionError:
        typer.echo(
            "Error: Could not write config. "
            "Check write permissions on ~/.config/relaylm/",
            err=True,
        )
        raise typer.Exit(code=1)
    except Exception as exc:
        typer.echo(f"Error during autoconfig: {exc}", err=True)
        raise typer.Exit(code=1) from exc


@autoconfig_app.command()
def revert() -> None:
    """Undo what autoconfig wrote into relaylm config and the agent files."""
    from relaylm.agents.detector import revert_autoconfig

    result = revert_autoconfig()
    if result.success:
        typer.echo(result.message)
        return
    typer.echo(result.message, err=True)
    raise typer.Exit(code=1)


@contextlib.contextmanager
def _run_errors(cmd: list[str]) -> "Iterator[None]":
    """Exit as a shell does when `cmd` cannot be run."""
    try:
        yield
    except RuntimeError as exc:
        raise _error_exit(exc) from exc
    except FileNotFoundError as exc:
        typer.echo(f"Error: command not found: {cmd[0]}", err=True)
        raise typer.Exit(code=127) from exc
    except OSError as exc:  # e.g. a script that is not executable
        typer.echo(f"Error: cannot run {cmd[0]}: {exc}", err=True)
        raise typer.Exit(code=126) from exc


def _windows_only() -> None:
    if sys.platform != "win32":
        typer.echo("Error: the sandbox works on Windows only.", err=True)
        raise typer.Exit(code=2)


@app.command(
    context_settings={"allow_extra_args": True, "ignore_unknown_options": True},
)
def sandbox(
    cmd: list[str] = typer.Argument(..., help="The command to run, after `--`."),
    read: list[Path] = typer.Option(
        [], "--read", help="Another file or folder it may read (repeatable)."
    ),
    write: list[Path] = typer.Option(
        [], "--write", help="Another file or folder it may change (repeatable)."
    ),
    env: list[str] = typer.Option(
        [], "--env", help="Pass on this variable of your shell (repeatable)."
    ),
    memory: float | None = typer.Option(
        None, "--memory", min=0.5, help="GB for all its processes (default: half)."
    ),
) -> None:
    """Run a program with little of this machine in reach (Windows).

    It can change the current folder, call your models, and reach the hosts in
    ~/.config/relaylm/sandbox.yml. Example: relaylm sandbox -- opencode
    """
    from relaylm import sandbox as box
    from relaylm.cloud.run import make_proxy, router_target
    from relaylm.config.loader import load_config

    _windows_only()
    config = load_config()
    options = box.Options(tuple(read), tuple(write), tuple(env), memory)
    with _run_errors(cmd):
        code = box.run(
            cmd,
            make_proxy(config, "local"),
            options,
            openai=True,
            router=router_target(config),
        )
    raise typer.Exit(code=code)


cloud_app = typer.Typer(
    help="Local cloud stack: answer an app's Bedrock calls with the local model."
)
app.add_typer(cloud_app, name="cloud")


class CloudTarget(StrEnum):
    local = "local"
    bedrock = "bedrock"
    direct = "direct"


class Shell(StrEnum):
    bash = "bash"
    powershell = "powershell"


_TARGET_HELP = (
    "local: the local model answers. bedrock: forwarded to AWS with your "
    "session, still logged. direct: RelayLM out of the path, as in production."
)
_CAPTURE_HELP = "Also store prompt and reply text in the call log (off by default)."


def _call_log(target: str, capture: bool) -> "CallLog":
    import uuid

    from relaylm.cloud.log import LOG_FILE, CallLog
    from relaylm.config.loader import load_config

    models = load_config().get("models") or [{}]
    served = models[0].get("name")
    return CallLog(LOG_FILE, uuid.uuid4().hex[:8], target, served, capture)


_OPENAI_HELP = (
    "Also route the OpenAI SDK (OPENAI_BASE_URL), for apps that use "
    "Bedrock's OpenAI-compatible API."
)


_NEXT = (
    "Next, run your tests against the local model: "
    "relaylm cloud run --target local -- <test command>"
)


@cloud_app.command("setup")
def cloud_setup(
    yes: bool = typer.Option(
        False, "--yes", "--non-interactive", help="Auto-accept all prompts."
    ),
    server: str | None = typer.Option(
        None,
        "--server",
        help="Use a shared RelayLM team server instead of a model on this "
        "machine: its URL, as `relaylm setup --team` printed it. Asks for its key.",
    ),
) -> None:
    """Start the local model and router for the local cloud stack, or reuse
    the ones already running. Unlike `relaylm setup`, it leaves your coding
    agents' config alone."""
    from relaylm.cloud import run
    from relaylm.config.loader import load_config, save_config

    config = load_config()
    if server:
        _use_team_server(config, run.server_url(server))
        return
    if config.pop("cloud", None):  # switching back from a team server
        save_config(config)
    router = config.get("router") or {}
    if router.get("type") == "litellm":
        url, _ = run.router_target(config)
        # shortcut: checks LiteLLM only, not vLLM behind it; `relaylm setup`
        # restarts a stopped model.
        if run.router_ready(url):
            typer.echo(f"RelayLM is already running at {url}; using it.")
            typer.echo(_NEXT)
            _secrets_check()
            return
    if config.get("mode") == "team":
        typer.echo(
            "Error: this machine is a RelayLM team server, and it isn't answering. "
            "Start it with `relaylm setup --team` (add `--native` if it was "
            "installed that way). `relaylm cloud setup` won't turn it into a "
            "single-user setup.",
            err=True,
        )
        raise typer.Exit(code=1)
    _run_setup(yes=yes, agents=False)
    typer.echo(_NEXT)


def _use_team_server(config: dict[str, Any], url: str) -> None:
    """Point the cloud stack at a shared team server; nothing starts here."""
    from relaylm.cloud import run
    from relaylm.config.loader import save_config
    from relaylm.providers.keychain import store_key

    if not url.startswith(("http://", "https://")):
        typer.echo(f"Error: --server needs an http(s) URL, got '{url}'.", err=True)
        raise typer.Exit(code=2)
    if not run.router_ready(url):
        typer.echo(f"Error: no RelayLM server answers at {url}.", err=True)
        raise typer.Exit(code=1)
    key = typer.prompt("Team router API key", hide_input=True).strip()
    if not run.server_accepts(url, key):
        typer.echo(f"Error: the server at {url} rejected that key.", err=True)
        raise typer.Exit(code=1)
    try:
        store_key(run.TEAM_KEY_SERVICE, key)
    except RuntimeError as exc:
        raise _error_exit(exc) from exc
    save_config({**config, "cloud": {"server": url}})
    typer.echo(
        f"Using the shared RelayLM server at {url}: your app's calls reach it "
        "through a proxy on this machine. Run `relaylm cloud setup` to switch "
        "back to a local model."
    )
    typer.echo(_NEXT)
    _secrets_check()


@cloud_app.command(
    "run",
    context_settings={"allow_extra_args": True, "ignore_unknown_options": True},
)
def cloud_run(
    cmd: list[str] = typer.Argument(..., help="The command to run, after `--`."),
    target: CloudTarget = typer.Option(
        CloudTarget.local, "--target", help=_TARGET_HELP
    ),
    openai: bool = typer.Option(False, "--openai", help=_OPENAI_HELP),
    capture: bool = typer.Option(False, "--capture", help=_CAPTURE_HELP),
    sandbox: bool = typer.Option(
        False, "--sandbox", help="Windows: contain it, as `relaylm sandbox` does."
    ),
) -> None:
    """Run a command with its model calls routed to the chosen target.

    Example: relaylm cloud run --target local -- pytest -q
    """
    from relaylm.cloud.log import one_line
    from relaylm.cloud.run import run
    from relaylm.config.loader import load_config

    if sandbox:
        _windows_only()
    log = None if target == CloudTarget.direct else _call_log(target.value, capture)
    with _run_errors(cmd):
        code = run(
            cmd,
            load_config(),
            target=target.value,
            openai=openai,
            log=log,
            sandbox=sandbox,
        )
    if log is not None:
        typer.echo(one_line(log, code), err=True)
    raise typer.Exit(code=code)


_SERVE_PORT = 4100


@cloud_app.command("serve")
def cloud_serve(
    target: CloudTarget = typer.Option(
        CloudTarget.local, "--target", help=_TARGET_HELP
    ),
    port: int = typer.Option(_SERVE_PORT, "--port", help="Loopback port to listen on."),
    capture: bool = typer.Option(False, "--capture", help=_CAPTURE_HELP),
) -> None:
    """Serve the local cloud stack in the foreground, for test runners that
    `relaylm cloud run` can't wrap (an IDE's test panel)."""
    from relaylm.cloud.run import make_proxy, serve
    from relaylm.config.loader import load_config

    if target == CloudTarget.direct:
        typer.echo("Error: --target direct needs no server.", err=True)
        raise typer.Exit(code=2)
    try:
        log = _call_log(target.value, capture)
        proxy = make_proxy(load_config(), target.value, port, log)
    except RuntimeError as exc:
        raise _error_exit(exc) from exc
    except OSError as exc:
        typer.echo(
            f"Error: port {port} is in use ({exc}). Pick another with --port.",
            err=True,
        )
        raise typer.Exit(code=1) from exc
    hint = (
        f"relaylm cloud env --port {port} | Invoke-Expression"
        if os.name == "nt"
        else f'eval "$(relaylm cloud env --port {port})"'
    )
    typer.echo(
        f"Serving on http://127.0.0.1:{port} (target: {target.value}). "
        f"In the shell that runs your tests: {hint}\nPress Ctrl-C to stop."
    )
    serve(proxy)


@cloud_app.command("env")
def cloud_env_cmd(
    port: int = typer.Option(
        _SERVE_PORT, "--port", help="The port `cloud serve` uses."
    ),
    shell: Shell = typer.Option(
        Shell.powershell if os.name == "nt" else Shell.bash, "--shell"
    ),
    openai: bool = typer.Option(False, "--openai", help=_OPENAI_HELP),
    unset: bool = typer.Option(
        False, "--unset", help="Print the lines that remove RelayLM's settings."
    ),
) -> None:
    """Print the variables that route a shell to `relaylm cloud serve`.

    The target is chosen by `cloud serve --target`, not here.
    """
    from relaylm.cloud.env import (
        cloud_env,
        relaylm_vars,
        render_env,
        render_unset,
        strip_env,
    )

    if unset:
        typer.echo(render_unset(relaylm_vars(os.environ), shell.value), nl=False)
        return
    variables = cloud_env(strip_env(os.environ), port, openai=openai)
    typer.echo(render_env(variables, shell.value), nl=False)
    typer.echo(
        "Keep these lines out of committed files (.env, CI config, Dockerfiles): "
        "`relaylm cloud check` finds them.",
        err=True,
    )


@cloud_app.command("check")
def cloud_check(
    paths: list[Path] = typer.Argument(
        None, help="Files or directories to scan (default: the current directory)."
    ),
) -> None:
    """Find RelayLM endpoints, placeholder keys or markers in files that would
    ship. Exits 1 when any is found; use it as a pre-commit hook or CI step."""
    from relaylm.cloud.check import scan

    hits = scan(paths or [Path(".")])
    for hit in hits:
        typer.echo(f"{hit.path}:{hit.line}: {hit.reason}")
    if hits:
        typer.echo(
            f"{len(hits)} RelayLM setting(s) found. Remove them: use "
            "`relaylm cloud run` instead of committed settings.",
            err=True,
        )
        raise typer.Exit(code=1)
    typer.echo("No RelayLM settings found.", err=True)


@cloud_app.command("instructions")
def cloud_instructions(
    write_to: Path | None = typer.Option(
        None,
        "--write",
        help="Add them to this agent instruction file (e.g. AGENTS.md, CLAUDE.md) "
        "as one marked section, replacing it on later runs.",
    ),
) -> None:
    """Print setup instructions for a coding agent wiring a project to the
    local cloud stack."""
    from relaylm.cloud.instructions import render, write

    if write_to is None:
        typer.echo(render(), nl=False)
        return
    try:
        write(write_to)
    except (OSError, ValueError) as exc:
        raise _error_exit(exc) from exc
    typer.echo(f"Wrote RelayLM cloud instructions to {write_to}.", err=True)


@cloud_app.command("log")
def cloud_log(
    run_id: str = typer.Option(
        "last", "--run", help="A run id, `last` (default) or `all`."
    ),
    prices: Path | None = typer.Option(
        None,
        "--prices",
        help="YAML of `model-id: {input: x, output: y}` in USD per 1k tokens, "
        "to estimate the Bedrock cost avoided (local) or spent (bedrock).",
    ),
    calls: bool = typer.Option(False, "--calls", help="List every call too."),
) -> None:
    """Show what the local cloud stack's runs did."""
    from relaylm.cloud.log import load_prices, read, render

    records = read()
    if run_id == "last" and records:
        run_id = records[-1].get("run", "")
    if run_id != "all":
        records = [r for r in records if r.get("run") == run_id]
    if not records:
        typer.echo("No calls logged yet.", err=True)
        return
    try:
        table = load_prices(prices) if prices else None
    except (OSError, ValueError) as exc:
        raise _error_exit(exc) from exc
    typer.echo(render(records, table, calls), nl=False)


if __name__ == "__main__":
    app()

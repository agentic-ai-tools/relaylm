import contextlib
import json
import os
import shutil
import subprocess
import time
from collections.abc import Callable

from relaylm.netproxy import proxy_env

PullProgress = Callable[[int, int, float], None]

MANAGED_LABEL = "relaylm.managed"
CONFIG_LABEL = "relaylm.config"


def _call(
    cmd: list[str], timeout: float, env: dict[str, str] | None = None
) -> subprocess.CompletedProcess[str]:
    """Run a container command; RuntimeError when it cannot run or never
    answers, as callers already report that."""
    try:
        return subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout, env=env
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(
            f"`{cmd[0]} {cmd[1]}` got no answer in {timeout:.0f} s. "
            f"Is {cmd[0]} still starting, or busy? Try again."
        ) from exc
    except OSError as exc:
        raise RuntimeError(f"`{cmd[0]} {cmd[1]}` could not run: {exc}") from exc


def _works(name: str) -> bool:
    path = shutil.which(name)
    if path is None:
        return False
    try:
        result = subprocess.run(
            [path, "info"], capture_output=True, text=True, timeout=10
        )
    except (subprocess.TimeoutExpired, FileNotFoundError):
        return False
    return result.returncode == 0


def detect_runtime(prefer: str | None = None) -> str | None:
    """The first runtime that works: `prefer` (the one setup saved, which holds
    RelayLM's containers), then Podman, then Docker."""
    names = dict.fromkeys(filter(None, (prefer, "podman", "docker")))
    return next((name for name in names if _works(name)), None)


def runtime_limits(runtime: str) -> tuple[float | None, int | None]:
    """(RAM GiB, CPUs) the runtime's containers get. On macOS they run in a VM
    much smaller than the machine (`podman machine` defaults to 2 GB).
    (None, None) when the runtime doesn't say."""
    fmt = (
        "{{.Host.MemTotal}} {{.Host.CPUs}}"
        if runtime == "podman"
        else "{{.MemTotal}} {{.NCPU}}"
    )
    try:
        out = subprocess.run(
            [runtime, "info", "--format", fmt],
            capture_output=True,
            text=True,
            timeout=10,
        ).stdout.split()
        return round(int(out[0]) / 1024**3, 1), int(out[1])
    except (subprocess.TimeoutExpired, OSError, ValueError, IndexError):
        return None, None


def image_exists(runtime: str, image: str) -> bool:
    """Return True if the image is already present in the local store."""
    try:
        result = subprocess.run(
            [runtime, "image", "inspect", image],
            capture_output=True,
            text=True,
            timeout=10,
        )
        return result.returncode == 0
    except (subprocess.TimeoutExpired, FileNotFoundError):
        return False


def image_id(runtime: str, image: str) -> str | None:
    """The local image's ID, which changes with every pull; None if not pulled."""
    try:
        result = subprocess.run(
            [runtime, "image", "inspect", "--format", "{{.Id}}", image],
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (subprocess.TimeoutExpired, OSError):
        return None
    out = result.stdout.strip()
    return out if result.returncode == 0 and out else None


def run_container(
    runtime: str,
    image: str,
    ports: dict[int, int] | None = None,
    volumes: list[str] | None = None,
    gpu: bool = False,
    env: dict[str, str] | None = None,
    extra_args: list[str] | None = None,
    labels: dict[str, str] | None = None,
    network: str | None = None,
    network_alias: str | None = None,
    host: str = "127.0.0.1",
) -> subprocess.CompletedProcess[str]:
    cmd = [runtime, "run", "-d", "--ipc=host"]
    if network:
        cmd.extend(["--network", network])
    if network_alias:
        cmd.extend(["--network-alias", network_alias])
    if ports:
        for host_port, container_port in ports.items():
            # Loopback by default: vLLM has no auth, so never expose it to
            # the LAN. Only team mode's LiteLLM (master key) passes another host.
            h = f"[{host}]" if ":" in host else host  # IPv6, as Docker wants
            cmd.extend(["-p", f"{h}:{host_port}:{container_port}"])
    if volumes:
        for v in volumes:
            cmd.extend(["-v", v])
    if gpu and runtime == "docker":
        cmd.extend(["--gpus", "all"])
    elif gpu and runtime == "podman":
        cmd.extend(["--device", "nvidia.com/gpu=all"])
    if labels:
        for k, v in labels.items():
            cmd.extend(["--label", f"{k}={v}"])
    # Behind a proxy, model downloads and cloud calls go through it, and
    # the router still reaches the model container directly.
    env = {**proxy_env(os.environ, ["relaylm-vllm"]), **(env or {})}
    if env:
        # Pass names only; values travel via the child's environment so
        # secrets like HF_TOKEN never show up in `ps` output.
        for k in env:
            cmd.extend(["-e", k])
    cmd.append(image)
    if extra_args:
        cmd.extend(extra_args)
    return _call(cmd, 300, {**os.environ, **env})


def list_managed_containers(
    runtime: str, label: str = f"{MANAGED_LABEL}=true"
) -> list[tuple[str, str, str]]:
    """List managed containers as (id, status, config_signature) tuples.

    Raises RuntimeError when the runtime cannot tell: "no containers" would
    make the caller start a second server on a port in use.
    """
    fmt = '{{.ID}}|{{.State}}|{{.Label "' + CONFIG_LABEL + '"}}'
    cmd = [runtime, "ps", "-a", "--filter", f"label={label}", "--format", fmt]
    result = _call(cmd, 30)
    if result.returncode != 0:
        raise RuntimeError(f"`{runtime} ps` failed: {result.stderr.strip()}")
    out: list[tuple[str, str, str]] = []
    for raw in result.stdout.splitlines():
        parts = raw.strip().split("|")
        if len(parts) < 3 or not parts[0]:
            continue
        out.append((parts[0], parts[1], parts[2]))
    return out


def ensure_image(
    runtime: str, image: str, progress: PullProgress | None = None
) -> bool:
    """Pull the image if it's not already present.

    Returns True when the image was already cached (no pull performed),
    False when a pull was performed. Raises RuntimeError on pull failure.
    """
    if image_exists(runtime, image):
        return True
    rc = pull_image(runtime, image, progress=progress)
    if rc != 0:
        raise RuntimeError(
            f"Failed to pull {image} (exit code {rc}). "
            f"Try `{runtime} pull {image}` manually for details."
        )
    return False


def pull_image(
    runtime: str,
    image: str,
    progress: PullProgress | None = None,
) -> int:
    """Stream `<runtime> pull <image>` and report parsed progress.

    Yields (done, total, elapsed_seconds) to `progress` whenever a recognised
    layer-progress line is observed. No hard timeout — pulls of multi-GB
    images legitimately take 10-30 minutes. Caller handles non-zero returns.
    """
    cmd = [runtime, "pull", image]
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )

    total = 0
    done = 0
    start = time.monotonic()
    if proc.stdout is not None:
        for raw in proc.stdout:
            line = raw.rstrip()
            changed = False
            if "Pulling fs layer" in line or line.startswith("Copying blob "):
                total += 1
                changed = True
            elif (
                "Pull complete" in line
                or "Already exists" in line
                or line.startswith("Copying config ")
                or "Writing manifest" in line
            ):
                done += 1
                changed = True
            if changed and progress is not None:
                progress(done, total, time.monotonic() - start)

    return proc.wait()


def container_args(runtime: str, container_id: str) -> list[str]:
    """Return the arguments the container's entrypoint runs with, or []."""
    try:
        result = subprocess.run(
            [runtime, "inspect", "--format", "{{json .Args}}", container_id],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if result.returncode == 0:
            args = json.loads(result.stdout.strip() or "[]")
            return [str(a) for a in args] if isinstance(args, list) else []
    except (subprocess.TimeoutExpired, FileNotFoundError, json.JSONDecodeError):
        pass
    return []


def container_status(runtime: str, container_id: str) -> str:
    """Return the container's state (`running`, `exited`, ...) or `unknown`."""
    try:
        result = subprocess.run(
            [
                runtime,
                "inspect",
                "--format",
                "{{.State.Status}}",
                container_id,
            ],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if result.returncode == 0:
            return result.stdout.strip() or "unknown"
        return "unknown"
    except (subprocess.TimeoutExpired, FileNotFoundError):
        return "unknown"


def container_logs(runtime: str, container_id: str, lines: int) -> str:
    """Return the last `lines` lines of container output, or `""` on any error.

    vLLM writes startup chatter to stderr, so it is merged with stdout.
    """
    try:
        result = subprocess.run(
            [runtime, "logs", "--tail", str(lines), container_id],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=5,
        )
    except (subprocess.TimeoutExpired, FileNotFoundError):
        return ""
    return result.stdout if result.returncode == 0 else ""


def tail_logs(runtime: str, container_id: str, lines: int = 1) -> str:
    """Return the last non-empty log line from the container, or `""`."""
    for raw in reversed(container_logs(runtime, container_id, lines).splitlines()):
        if raw.strip():
            return raw.strip()
    return ""


def stop_container(runtime: str, container_id: str) -> None:
    """Ask a container to end by itself. Best effort: every caller removes it
    next, which ends it by force and reports a failure."""
    with contextlib.suppress(RuntimeError):
        _call([runtime, "stop", container_id], 30)


# rm -f of a container that is already gone, or going.
_GONE = ("no such container", "no container with", "already in progress")


def remove_container(runtime: str, container_id: str) -> None:
    """End and remove a container; RuntimeError when it may still be there."""
    result = _call([runtime, "rm", "-f", container_id], 60)
    if result.returncode != 0 and not any(g in result.stderr.lower() for g in _GONE):
        raise RuntimeError(f"`{runtime} rm` failed: {result.stderr.strip()}")


def _run_idempotent(cmd: list[str]) -> None:
    # Re-runs hit "already exists" / "already connected": that is success.
    result = _call(cmd, 30)
    if result.returncode != 0 and "already" not in result.stderr.lower():
        raise RuntimeError(f"`{' '.join(cmd)}` failed: {result.stderr.strip()}")


def ensure_network(runtime: str, name: str) -> None:
    _run_idempotent([runtime, "network", "create", name])


def network_gateway(runtime: str, name: str) -> str | None:
    """The first IPv4 gateway of a container network: the host's own address
    on that bridge (FS-010.3.4). None when there is no such network."""
    fmt = (
        "{{range .Subnets}}{{.Gateway}} {{end}}"
        if os.path.basename(runtime).startswith("podman")
        else "{{range .IPAM.Config}}{{.Gateway}} {{end}}"
    )
    try:
        result = subprocess.run(
            [runtime, "network", "inspect", "--format", fmt, name],
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (subprocess.TimeoutExpired, OSError):
        return None
    if result.returncode != 0:
        return None
    return next((g for g in result.stdout.split() if g.count(".") == 3), None)

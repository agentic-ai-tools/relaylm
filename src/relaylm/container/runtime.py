import contextlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from relaylm import engines
from relaylm.config.loader import owner_id
from relaylm.engines import PROCESS
from relaylm.netproxy import proxy_env
from relaylm.platform import is_wsl2

PullProgress = Callable[[int, int, float], None]

MANAGED_LABEL = "relaylm.managed"
CONFIG_LABEL = "relaylm.config"
OWNER_LABEL = "relaylm.owner"
# Where containers see the model cache. Not under /root: only root can enter it.
CACHE_MOUNT = "/hf"
# This machine, as a container on Windows names it: Docker, then Podman.
_HOST_NAMES = ("host.docker.internal", "host.containers.internal")


def _call(
    cmd: list[str], timeout: float, env: dict[str, str] | None = None
) -> subprocess.CompletedProcess[str]:
    """Run a container command; RuntimeError when it cannot run or never
    answers, as callers already report that."""
    try:
        return subprocess.run(
            cmd,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            env=env,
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
            [path, "info"],
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
        )
    except (subprocess.TimeoutExpired, FileNotFoundError):
        return False
    return result.returncode == 0


def detect_runtime(prefer: str | None = None) -> str | None:
    """The first runtime that works: `prefer` (the one setup saved, which holds
    RelayLM's containers), then Podman, then Docker."""
    names = dict.fromkeys(filter(None, (prefer, "podman", "docker")))
    return next((name for name in names if _works(name)), None)


def runtime_of(config: Mapping[str, Any]) -> str:
    """The runtime of the last setup, `PROCESS` when it uses none."""
    if config.get("install") == "process":
        return PROCESS
    return config.get("container_runtime") or "docker"


def runtime_limits(runtime: str) -> tuple[float | None, int | None]:
    """(RAM GiB, CPUs) the runtime's containers get. On macOS they run in a VM
    much smaller than the machine (`podman machine` defaults to 2 GB).
    (None, None) when the runtime doesn't say."""
    if runtime == PROCESS:
        return None, None
    fmt = (
        "{{.Host.MemTotal}} {{.Host.CPUs}}"
        if runtime == "podman"
        else "{{.MemTotal}} {{.NCPU}}"
    )
    try:
        out = subprocess.run(
            [runtime, "info", "--format", fmt],
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
        ).stdout.split()
        return round(int(out[0]) / 1024**3, 1), int(out[1])
    except (subprocess.TimeoutExpired, OSError, ValueError, IndexError):
        return None, None


def host_user(runtime: str) -> str | None:
    """The `uid:gid` a container must run as so that its files are the user's;
    None where its root already is the user, or a VM handles ownership.
    RuntimeError when Docker does not say: a guess could restart a good server."""
    if sys.platform != "linux":
        return None
    if Path(runtime).stem != "docker" or os.getuid() == 0:
        return None  # Podman run by a user is rootless
    fmt = "{{.OperatingSystem}}|{{json .SecurityOptions}}"
    result = _call([runtime, "info", "--format", fmt], 30)
    if result.returncode != 0:
        raise RuntimeError(f"`{runtime} info` failed: {result.stderr.strip()}")
    system, _, options = result.stdout.strip().partition("|")
    if "name=rootless" in options or "name=userns" in options:
        return None
    # In WSL2, Docker Desktop's containers write to the distro as they are.
    if system == "Docker Desktop" and not is_wsl2():
        return None
    return f"{os.getuid()}:{os.getgid()}"


def _is_roots(path: str | Path) -> bool:
    try:
        return os.lstat(path).st_uid == 0
    except FileNotFoundError:
        return False  # a download just renamed it


def _holds_roots(folder: Path) -> bool:
    return _is_roots(folder) or any(
        _is_roots(os.path.join(at, name))
        for at, folders, files in os.walk(folder)
        for name in (*folders, *files)
    )


def own_cache(runtime: str, image: str, user: str | None, cache: Path) -> None:
    """Create the model cache as this user, before Docker creates it as root.
    With `user`, first give back what earlier root containers made theirs:
    root in a container of `image` can, so it takes no sudo."""

    def give_back(folder: Path, flags: str) -> None:
        print(
            f"Giving {folder} back to your user (it belonged to root)...",
            file=sys.stderr,
        )
        cmd = [runtime, "run", "--rm", "--network", "none", "--entrypoint", "chown"]
        cmd += ["-v", f"{folder}:{CACHE_MOUNT}", image]
        # Root's entries only, and links themselves, never what they point to.
        cmd += [flags, "--from=0", str(user), CACHE_MOUNT]
        result = _call(cmd, 300)
        if result.returncode != 0:
            raise RuntimeError(result.stderr.strip())

    try:
        if user and _is_roots(cache.parent):
            give_back(cache.parent, "-h")
        cache.mkdir(parents=True, exist_ok=True)
        if user and _holds_roots(cache):
            give_back(cache, "-hR")
    except (OSError, RuntimeError) as exc:
        raise RuntimeError(
            f"The model cache {cache} is not writable by your user: {exc}\n"
            f'Fix it with: sudo mkdir -p "{cache}" && '
            f'sudo chown -R "$USER": "{cache}"'
        ) from exc


def image_exists(runtime: str, image: str) -> bool:
    """Return True if the image is already present in the local store."""
    try:
        result = subprocess.run(
            [runtime, "image", "inspect", image],
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
        )
        return result.returncode == 0
    except (subprocess.TimeoutExpired, FileNotFoundError):
        return False


def image_id(runtime: str, image: str) -> str | None:
    """The local image's ID, which changes with every pull; None if not pulled."""
    if runtime == PROCESS:
        return engines.version(image)
    try:
        result = subprocess.run(
            [runtime, "image", "inspect", "--format", "{{.Id}}", image],
            capture_output=True,
            encoding="utf-8",
            errors="replace",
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
    user: str | None = None,
) -> subprocess.CompletedProcess[str]:
    if runtime == PROCESS:
        signature = (labels or {}).get(CONFIG_LABEL, "")
        return engines.run(image, extra_args or [], env or {}, signature)
    # The llama.cpp image's health check asks port 8080, which we do not use.
    cmd = [runtime, "run", "-d", "--ipc=host", "--no-healthcheck"]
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
    if user:
        # The image may know no such user, so no home or name either. Values
        # here, not by name below: the Docker CLI itself needs the real HOME.
        cmd.extend(["--user", user, "-e", "HOME=/tmp", "-e", "USER=relaylm"])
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
    env = {**proxy_env(os.environ, ["relaylm-vllm", *_HOST_NAMES]), **(env or {})}
    if env:
        # Pass names only; values travel via the child's environment so
        # secrets like HF_TOKEN never show up in `ps` output.
        for k in env:
            cmd.extend(["-e", k])
    cmd.append(image)
    if extra_args:
        cmd.extend(extra_args)
    done = _call(cmd, 300, {**os.environ, **env})
    if done.returncode != 0 and (cid := done.stdout.strip()):
        # Created but not started, for example because its port is taken.
        with contextlib.suppress(RuntimeError):
            _call([runtime, "rm", "-f", cid], 60)
    return done


@dataclass(frozen=True)
class Foreign:
    """A running container of another RelayLM install on this runtime."""

    id: str
    role: str  # the managed label: "true" for a model server, "router"
    image: str
    mount: str  # the host path that shows whose it is; "" when only the label does
    ports: tuple[int, ...]

    def __str__(self) -> str:
        where = f", uses {self.mount}" if self.mount else ""
        return f"{self.id} ({self.image}{where})"


def _outside_home(bind: str) -> str | None:
    """The host path of a bind mount when it is outside this user's home."""
    found = re.match(r"([A-Za-z]:[\\/][^:]*|[^:]*):", bind)
    host = found[1] if found else bind
    if not re.match(r"[A-Za-z]:|/", host):
        return None  # a named volume
    home = os.path.normcase(str(Path.home())).replace("\\", "/").rstrip("/")
    path = os.path.normcase(host).replace("\\", "/")
    return None if path == home or path.startswith(home + "/") else host


def _foreign_mount(runtime: str, container_id: str) -> str | None:
    """A host path outside this home that an unlabelled container mounts."""
    result = _call(
        [runtime, "inspect", "--format", "{{json .HostConfig.Binds}}", container_id],
        30,
    )
    if result.returncode != 0:
        if any(g in result.stderr.lower() for g in _GONE):
            return None
        raise RuntimeError(f"`{runtime} inspect` failed: {result.stderr.strip()}")
    try:
        binds = json.loads(result.stdout.strip() or "null") or []
    except json.JSONDecodeError:
        return None
    return next(filter(None, map(_outside_home, map(str, binds))), None)


def _managed(
    runtime: str, label: str
) -> tuple[list[tuple[str, str, str]], list[Foreign]]:
    """(our containers, those of other installs that are not stopped).

    Raises RuntimeError when the runtime cannot tell: "no containers" would
    make the caller start a second server on a port in use.
    """
    # Podman 4 has only the map; in Docker and Podman 6 `.Labels` is text.
    for get in (".Label", "index .Labels"):
        names = (CONFIG_LABEL, MANAGED_LABEL, OWNER_LABEL)
        labels = (f'{{{{{get} "{n}"}}}}' for n in names)
        fmt = "|".join(["{{.ID}}", "{{.State}}", *labels, "{{.Image}}", "{{.Ports}}"])
        cmd = [runtime, "ps", "-a", "--filter", f"label={label}", "--format", fmt]
        result = _call(cmd, 30)
        if "can't evaluate field Label " not in result.stderr:
            break
    if result.returncode != 0:
        raise RuntimeError(f"`{runtime} ps` failed: {result.stderr.strip()}")
    ours: list[tuple[str, str, str]] = []
    theirs: list[Foreign] = []
    me = owner_id()
    for raw in result.stdout.splitlines():
        parts = raw.strip().split("|")
        if len(parts) < 7 or not parts[0]:
            continue
        cid, state, signature, role, owner, image, ports = parts[:7]
        mount = "" if owner else _foreign_mount(runtime, cid)
        if owner == me or mount is None:
            ours.append((cid, state, signature))
        elif state not in ("exited", "dead", "created"):
            published = tuple(int(p) for p in re.findall(r":(\d+)->", ports))
            theirs.append(Foreign(cid, role, image, mount, published))
    return ours, theirs


def list_managed_containers(
    runtime: str, label: str = f"{MANAGED_LABEL}=true"
) -> list[tuple[str, str, str]]:
    """This install's containers as (id, status, config_signature) tuples."""
    if runtime == PROCESS:
        return engines.servers(router=label.endswith("=router"))
    return _managed(runtime, label)[0]


def foreign_containers(runtime: str, label: str = MANAGED_LABEL) -> list[Foreign]:
    """Containers another RelayLM install runs here, such as one in WSL2."""
    if runtime == PROCESS:
        return []
    return _managed(runtime, label)[1]


def check_foreign(
    runtime: str, port: int, *, models: bool, agreed: Collection[str] = ()
) -> None:
    """RuntimeError naming the container of another install that is in the way:
    any on `port`, and for a model server any other one, since the router finds
    both under one name. Those in `agreed` are about to be replaced."""
    if runtime == PROCESS:
        return engines.check_port(port)
    for c in foreign_containers(runtime):
        if c.id not in agreed and (port in c.ports or models and c.role == "true"):
            what = f"port {port} is held by" if port in c.ports else "there is already"
            raise RuntimeError(
                f"{what} a container of another RelayLM install: {c}. Stop it "
                "there, or run `relaylm setup` here to replace it."
            )


def gpu_help(runtime: str, stderr: str) -> str:
    """How to give `runtime` the GPU, when that is why a container did not
    start; else ""."""
    text = stderr.lower()
    marks = ("cdi device", "nvidia.com/gpu", "device driver", "nvidia-container")
    if not any(m in text for m in marks):
        return ""
    if sys.platform != "win32":
        configure = (
            "sudo nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml"
            if runtime == "podman"
            else "sudo nvidia-ctk runtime configure --runtime=docker\n"
            "  sudo systemctl restart docker"
        )
        return (
            f"\n{runtime.capitalize()} cannot use the GPU yet. Install the NVIDIA "
            "Container Toolkit:\n"
            "  https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/"
            f"latest/install-guide.html\nthen run:\n  {configure}\n"
            "and `relaylm setup` again."
        )
    if runtime == "podman":
        return (
            "\nPodman's machine has no NVIDIA support yet. Run `podman machine ssh`, "
            "then in it:\n"
            "  curl -sL https://nvidia.github.io/libnvidia-container/stable/rpm/"
            "nvidia-container-toolkit.repo | sudo tee "
            "/etc/yum.repos.d/nvidia-container-toolkit.repo\n"
            "  sudo dnf install -y nvidia-container-toolkit\n"
            "  sudo nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml"
        )
    return (
        "\nDocker Desktop cannot use the GPU: turn on Settings > General > "
        "'Use the WSL 2 based engine', update the NVIDIA driver, and run "
        "`wsl --update`."
    )


def ensure_image(
    runtime: str, image: str, progress: PullProgress | None = None
) -> bool:
    """Pull the image if it's not already present.

    Returns True when the image was already cached (no pull performed),
    False when a pull was performed. Raises RuntimeError on pull failure.
    """
    if runtime == PROCESS:
        return engines.ensure(image, progress)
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
        encoding="utf-8",
        errors="replace",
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
    if runtime == PROCESS:
        return engines.arguments(container_id)
    try:
        result = subprocess.run(
            [runtime, "inspect", "--format", "{{json .Args}}", container_id],
            capture_output=True,
            encoding="utf-8",
            errors="replace",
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
    if runtime == PROCESS:
        return engines.status(container_id)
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
            encoding="utf-8",
            errors="replace",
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
    if runtime == PROCESS:
        return engines.logs(container_id, lines)
    try:
        result = subprocess.run(
            [runtime, "logs", "--tail", str(lines), container_id],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            encoding="utf-8",
            errors="replace",
            timeout=5,
        )
    except (subprocess.TimeoutExpired, FileNotFoundError):
        return ""
    return result.stdout if result.returncode == 0 else ""


def logs_hint(runtime: str, container_id: str) -> str:
    """Where the user finds the full log."""
    if runtime == PROCESS:
        return str(engines.log_file(container_id))
    return f"`{runtime} logs {container_id}`"


def tail_logs(runtime: str, container_id: str, lines: int = 1) -> str:
    """Return the last non-empty log line from the container, or `""`."""
    for raw in reversed(container_logs(runtime, container_id, lines).splitlines()):
        if raw.strip():
            return raw.strip()
    return ""


def stop_container(runtime: str, container_id: str) -> None:
    """Ask a container to end by itself. Best effort: every caller removes it
    next, which ends it by force and reports a failure."""
    if runtime == PROCESS:
        return
    with contextlib.suppress(RuntimeError):
        _call([runtime, "stop", container_id], 30)


def resume_container(runtime: str, container_id: str) -> None:
    """Start a stopped container again, with the arguments it had."""
    result = _call([runtime, "start", container_id], 300)
    if result.returncode != 0:
        raise RuntimeError(f"`{runtime} start` failed: {result.stderr.strip()}")


# rm -f of a container that is already gone, or going.
_GONE = ("no such container", "no container with", "already in progress")


def remove_container(runtime: str, container_id: str) -> None:
    """End and remove a container; RuntimeError when it may still be there."""
    if runtime == PROCESS:
        return engines.remove(container_id)
    result = _call([runtime, "rm", "-f", container_id], 60)
    if result.returncode != 0 and not any(g in result.stderr.lower() for g in _GONE):
        raise RuntimeError(f"`{runtime} rm` failed: {result.stderr.strip()}")


def _run_idempotent(cmd: list[str]) -> None:
    # Re-runs hit "already exists" / "already connected": that is success.
    result = _call(cmd, 30)
    if result.returncode != 0 and "already" not in result.stderr.lower():
        raise RuntimeError(f"`{' '.join(cmd)}` failed: {result.stderr.strip()}")


def ensure_network(runtime: str, name: str) -> None:
    if runtime == PROCESS:
        return
    _run_idempotent([runtime, "network", "create", name])


def host_name(runtime: str) -> str:
    """This machine, as a container of `runtime` names it on Windows."""
    return _HOST_NAMES[Path(runtime).stem == "podman"]


def host_url(runtime: str, port: int) -> tuple[str | None, str | None]:
    """The URL at which our router's container reaches a server on this
    machine's loopback, asked from inside it; or why it cannot (Docker Desktop
    and Podman's machine forward these names to the host)."""
    url = f"http://{host_name(runtime)}:{port}/v1"
    code = "import sys, urllib.request as r; r.urlopen(sys.argv[1], timeout=10)"
    try:
        routers = list_managed_containers(runtime, label=f"{MANAGED_LABEL}=router")
        up = [cid for cid, state, _ in routers if state == "running"]
        if not up:
            return None, "the router is not running; run `relaylm setup` first"
        cmd = [runtime, "exec", up[0], "python", "-c", code, f"{url}/models"]
        asked = _call(cmd, 30)
    except RuntimeError as exc:
        return None, str(exc)
    if asked.returncode != 0:
        lines = asked.stderr.strip().splitlines()
        return None, f"no answer at {url} from its container: {(lines or [''])[-1]}"
    return url, None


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
            encoding="utf-8",
            errors="replace",
            timeout=10,
        )
    except (subprocess.TimeoutExpired, OSError):
        return None
    if result.returncode != 0:
        return None
    return next((g for g in result.stdout.split() if g.count(".") == 3), None)

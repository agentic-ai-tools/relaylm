"""Team mode without containers: vLLM and LiteLLM in venvs, run by systemd.

Linux only, run as root. vLLM listens on loopback; only LiteLLM, which
checks the master key, listens on the bind address.
"""

import os
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import yaml

from relaylm import netproxy
from relaylm.container.vllm import VLLM_VERSION
from relaylm.httpcheck import http_ok
from relaylm.netproxy import proxy_env
from relaylm.router.litellm import LOOPBACK, ROUTER_IMAGE, local_host

USER = "relaylm"
HOME = Path("/var/lib/relaylm")
OPT = Path("/opt/relaylm")
ETC = Path("/etc/relaylm")
UNIT_DIR = Path("/etc/systemd/system")
VLLM_UNIT = "relaylm-vllm"
LITELLM_UNIT = "relaylm-litellm"
# Same LiteLLM as the container image, so both install modes behave alike.
LITELLM_VERSION = ROUTER_IMAGE.rsplit(":v", 1)[1]


def _run(cmd: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd, check=True, capture_output=True, encoding="utf-8", errors="replace"
    )


def preflight() -> None:
    """Raise RuntimeError unless this host can take a native install."""
    if not sys.platform.startswith("linux"):
        hint = " Use --team, which runs in containers." * (sys.platform == "win32")
        raise RuntimeError("--native needs Linux (systemd + NVIDIA driver)." + hint)
    if os.geteuid() != 0:  # type: ignore[attr-defined,unused-ignore]
        raise RuntimeError("--native installs system services: run it with sudo.")
    for tool in ("nvidia-smi", "systemctl"):
        if shutil.which(tool) is None:
            raise RuntimeError(f"--native needs `{tool}` on PATH.")


def saved_env(name: str) -> str | None:
    """A value from the env files of the last install, if any."""
    # env: installs from before vLLM got its own file.
    for path in (ETC / "vllm.env", ETC / "env"):
        if not path.exists():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            key, _, value = line.partition("=")
            if key == name:
                return value
    return None


def vllm_active() -> bool:
    if shutil.which("systemctl") is None:
        return False
    cmd = ["systemctl", "is-active", "--quiet", VLLM_UNIT]
    return subprocess.run(cmd, check=False).returncode == 0


def vllm_unit(vllm_args: list[str], port: int) -> str:
    exec_start = shlex.join(
        [
            (OPT / "vllm" / "bin" / "python").as_posix(),
            "-m",
            "vllm.entrypoints.openai.api_server",
            *vllm_args,
            "--host",
            LOOPBACK,  # no auth on vLLM: never off this machine
            "--port",
            str(port),
        ]
    )
    return f"""[Unit]
Description=RelayLM vLLM inference server
After=network-online.target
Wants=network-online.target

[Service]
User={USER}
EnvironmentFile={(ETC / "vllm.env").as_posix()}
Environment=HF_HOME={(HOME / "hf").as_posix()} CUDA_DEVICE_ORDER=PCI_BUS_ID
ExecStart={exec_start}
Restart=on-failure
RestartSec=10

[Install]
WantedBy=multi-user.target
"""


def litellm_unit(bind: str, port: int, workers: int) -> str:
    exec_start = shlex.join(
        [
            (OPT / "litellm" / "bin" / "litellm").as_posix(),
            "--config",
            (ETC / "litellm.yml").as_posix(),
            "--host",
            bind,
            "--port",
            str(port),
            "--num_workers",
            str(workers),
        ]
    )
    return f"""[Unit]
Description=RelayLM LiteLLM router
Requires={VLLM_UNIT}.service
After={VLLM_UNIT}.service

[Service]
User={USER}
EnvironmentFile={(ETC / "env").as_posix()}
ExecStart={exec_start}
Restart=on-failure
RestartSec=5

[Install]
WantedBy=multi-user.target
"""


def env_file(env: dict[str, str]) -> str:
    for k, v in env.items():
        # A newline would let a value inject extra variables.
        if "\n" in v or "\n" in k:
            raise ValueError(f"Environment value for {k} contains a newline.")
    return "".join(f"{k}={v}\n" for k, v in sorted(env.items()))


def _write(path: Path, text: str, mode: int) -> bool:
    """Write if different; return True when the file changed."""
    if path.exists() and path.read_text(encoding="utf-8") == text:
        os.chmod(path, mode)
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, mode)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(text)
    os.chmod(path, mode)  # file may predate this run with looser bits
    return True


def _in_venv(venv: Path, program: str) -> Path:
    if sys.platform == "win32":
        return venv / "Scripts" / f"{program}.exe"
    return venv / "bin" / program


def _installed(venv: Path, package: str) -> str | None:
    python = _in_venv(venv, "python")
    if not python.exists():
        return None
    code = f"import importlib.metadata as m; print(m.version({package!r}))"
    result = subprocess.run(
        [str(python), "-c", code],
        check=False,
        capture_output=True,
        encoding="utf-8",
        errors="replace",
    )
    return result.stdout.strip() if result.returncode == 0 else None


def ensure_venv(venv: Path, package: str, requirement: str, version: str) -> bool:
    """Install `requirement` into `venv` unless present at `version`."""
    if _installed(venv, package) == version:
        return False
    uv = shutil.which("uv")
    if uv:
        if not _in_venv(venv, "python").exists():
            _run([uv, "venv", "--seed", str(venv)])
        _run(
            [
                uv,
                "pip",
                "install",
                "--python",
                str(_in_venv(venv, "python")),
                requirement,
            ]
        )
    else:
        if not _in_venv(venv, "python").exists():
            _run([sys.executable, "-m", "venv", str(venv)])
        _run([str(_in_venv(venv, "pip")), "install", requirement])
    return True


def _ensure_user() -> None:
    if subprocess.run(["id", "-u", USER], check=False, capture_output=True).returncode:
        _run(
            [
                "useradd",
                "--system",
                "--create-home",
                "--home-dir",
                HOME.as_posix(),
                "--shell",
                "/usr/sbin/nologin",
                USER,
            ]
        )


def _restarts(unit: str) -> int:
    cmd = ["systemctl", "show", "-p", "NRestarts", "--value", unit]
    out = subprocess.run(
        cmd, check=False, capture_output=True, encoding="utf-8", errors="replace"
    ).stdout
    return int(out.strip()) if out.strip().isdigit() else 0


def _wait(url: str, unit: str, timeout: float) -> bool:
    deadline = time.monotonic() + timeout
    # Restart=on-failure never lets the unit reach "failed" (one start per
    # RestartSec stays under the start limit), so a new restart means a crash.
    restarts = _restarts(unit)
    while time.monotonic() < deadline:
        if http_ok(url):
            return True
        if subprocess.run(["systemctl", "is-failed", "--quiet", unit]).returncode == 0:
            return False
        if _restarts(unit) > restarts:
            return False
        time.sleep(5)
    return False


def install(
    vllm_args: list[str],
    litellm_config: dict[str, Any],
    env: dict[str, str],
    *,
    bind: str,
    router_port: int,
    vllm_port: int,
    workers: int,
) -> None:
    """Install or update both services, then wait until they answer.

    Idempotent: packages already at the wanted version are not reinstalled,
    and a service restarts only when its unit, config or env changed, or when
    the last install ended before its restart. Raises RuntimeError on failure.
    """
    # There until the services run what is on disk: a later run finds the files
    # as wanted, and could not tell that the old ones are still in use.
    pending = ETC / "restart-pending"
    unfinished = pending.exists()
    ETC.mkdir(parents=True, exist_ok=True)
    pending.touch()
    try:
        _ensure_user()
        new_vllm = ensure_venv(
            OPT / "vllm", "vllm", f"vllm=={VLLM_VERSION}", VLLM_VERSION
        )
        new_litellm = ensure_venv(
            OPT / "litellm",
            "litellm",
            f"litellm[proxy]=={LITELLM_VERSION}",
            LITELLM_VERSION,
        )
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(
            f"`{shlex.join(exc.cmd)}` failed:\n{(exc.stderr or '').strip()}"
        ) from exc

    # vLLM only needs the Hugging Face token: a new cloud key must not
    # restart it (minutes of model loading for the whole team).
    # sudo drops proxy variables unless preserved: keep last time's then.
    proxy = proxy_env(os.environ) or {
        k: v for k in netproxy.NAMES if (v := saved_env(k))
    }
    vllm_env = {k: v for k, v in env.items() if k == "HF_TOKEN"} | proxy
    router_env = {k: v for k, v in env.items() if k != "HF_TOKEN"} | proxy
    vllm_env_changed = _write(ETC / "vllm.env", env_file(vllm_env), 0o600)
    env_changed = _write(ETC / "env", env_file(router_env), 0o600)
    cfg_changed = _write(
        ETC / "litellm.yml", yaml.safe_dump(litellm_config, sort_keys=True), 0o644
    )
    vllm_changed = _write(
        UNIT_DIR / f"{VLLM_UNIT}.service", vllm_unit(vllm_args, vllm_port), 0o644
    )
    litellm_changed = _write(
        UNIT_DIR / f"{LITELLM_UNIT}.service",
        litellm_unit(bind, router_port, workers),
        0o644,
    )

    try:
        _run(["systemctl", "daemon-reload"])
        _run(["systemctl", "enable", VLLM_UNIT, LITELLM_UNIT])
        restart = []
        if unfinished or vllm_changed or vllm_env_changed or new_vllm:
            restart.append(VLLM_UNIT)
        if unfinished or litellm_changed or cfg_changed or env_changed or new_litellm:
            restart.append(LITELLM_UNIT)
        if restart:
            _run(["systemctl", "restart", *restart])
        pending.unlink()
        # No-op for running units; starts them after a reboot-less stop.
        _run(["systemctl", "start", VLLM_UNIT, LITELLM_UNIT])
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(
            f"`{shlex.join(exc.cmd)}` failed:\n{(exc.stderr or '').strip()}"
        ) from exc

    # First start downloads the model: allow 30 minutes.
    if not _wait(f"http://{LOOPBACK}:{vllm_port}/v1/models", VLLM_UNIT, 1800):
        raise RuntimeError(
            f"vLLM did not become ready. Check `journalctl -u {VLLM_UNIT}`."
        )
    router = f"http://{local_host(bind)}:{router_port}/health/liveliness"
    if not _wait(router, LITELLM_UNIT, 180):
        raise RuntimeError(
            f"LiteLLM did not become ready. Check `journalctl -u {LITELLM_UNIT}`."
        )

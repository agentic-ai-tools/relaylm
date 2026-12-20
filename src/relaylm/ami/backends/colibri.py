"""Colibrì (github.com/JustVugg/colibri): out-of-core MoE engine, run as a
host process. RelayLM finds an installed `coli`; it never installs Colibrì
or downloads its models."""

import contextlib
import json
import math
import os
import shutil
import signal
import subprocess
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from relaylm.ami.analyzer import ModelArchitecture
from relaylm.ami.backends.base import (
    Capabilities,
    LaunchSpec,
    answers,
    probe_tool_calls,
)
from relaylm.ami.planner import Plan
from relaylm.config.loader import CONFIG_DIR

# The release whose `coli serve` flags and model types this adapter follows.
COLIBRI_VERSION = "v2.4.0"
INSTALL_COMMAND = (
    "git clone https://github.com/JustVugg/colibri && cd colibri && ./start-here.sh"
)
# Colibrì's own default is 8000, the port of RelayLM's vLLM/llama.cpp server.
COLIBRI_PORT = 8001
POLICIES = ("stream-experts", "ram-resident")
# config.json model_type values of the text models v2.4.0 runs
# (c/family_registry.py); coli picks its engine from this field.
MODEL_TYPES = frozenset({
    "glm5_next", "glm5_next_text", "glm_moe_dsa", "glm5_moe", "glm",
    "mistral_large4", "inkling_mm_model", "inkling", "inkling2", "inkling2_text",
    "inkling2_loop", "inkling2_loop_text", "kimi_k3", "kimi_linear", "kimi_k31",
    "olmoe", "qwen3_5_moe", "qwen3_5_moe_text", "qwen3_5", "qwen3_5_text",
    "qwen3_moe", "qwen3", "flint", "muse_spark", "lfm3", "lfm3_vl",
    "qwen4_exp", "qwen4_exp_text", "qwen4_moe", "qwen4_moe_text",
    "deepseek_v4", "deepseek_v41", "deepseek_v41_text", "mimo_v2",
})  # fmt: skip
_READY_TIMEOUT_S = 600.0
_STOP_WAIT_S = 10.0


def find_coli(config: Mapping[str, Any]) -> Path | None:
    """`ami.colibri.path`, then PATH, then a clone in ~/colibri."""
    configured = ((config.get("ami") or {}).get("colibri") or {}).get("path")
    if configured and Path(configured).expanduser().is_file():
        return Path(configured).expanduser()
    if found := shutil.which("coli"):
        return Path(found)
    cloned = Path.home() / "colibri" / "c" / "coli"
    return cloned if cloned.is_file() else None


def _model_type(model_dir: Path) -> str | None:
    try:
        config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        return str(config["model_type"]).lower()
    except (OSError, ValueError, KeyError, TypeError):
        return None


def colibri_args(plan: Plan, model_dir: Path, port: int) -> list[str]:
    """`coli serve` arguments for a plan; a list, never a shell string."""
    args = [
        "serve", "--model", str(model_dir), "--host", "127.0.0.1",
        "--port", str(port),
        # Colibrì sizes its expert cache from the RAM budget.
        "--ram", str(math.ceil(plan.tier_gb("ram"))),
        "--ctx", str(plan.context),
    ]  # fmt: skip
    gpu = plan.tier_gb("gpu")
    return args + (["--gpu", "0", "--vram", f"{gpu:.1f}"] if gpu else ["--gpu", "none"])


def _is_coli_serve(pid: int) -> bool:
    try:
        raw = Path(f"/proc/{pid}/cmdline").read_bytes()
    except OSError:
        return False
    # `coli` is a Python script, so the command line is `python3 .../coli serve`.
    args = raw.decode(errors="replace").split("\0")
    return "serve" in args and any(Path(a).name == "coli" for a in args)


class ColibriBackend:
    name = "colibri"

    def __init__(
        self, config: Mapping[str, Any] | None = None, port: int = COLIBRI_PORT
    ) -> None:
        if config is None:
            from relaylm.config.loader import load_config

            config = load_config()
        self.coli = find_coli(config)
        self.port = port
        self._tool_calls = False
        self._proc: subprocess.Popen[bytes] | None = None

    @property
    def _pid_file(self) -> Path:
        return CONFIG_DIR / "colibri.pid"

    @property
    def _log(self) -> Path:
        return CONFIG_DIR / "colibri.log"

    def capabilities(self) -> Capabilities:
        return Capabilities(POLICIES, True, self._tool_calls, 0)

    def can_run(self, arch: ModelArchitecture, plan: Plan) -> str | None:
        if self.coli is None:
            return "coli was not found (set ami.colibri.path or install Colibrì)"
        if plan.policy not in POLICIES:
            return f"colibri does not run the {plan.policy} policy"
        if _model_type(Path(arch.name)) not in MODEL_TYPES:
            return (
                "Colibrì needs a local model folder it supports "
                "(`coli import <file.gguf>` or Colibrì's setup)"
            )
        return None

    def configure(self, arch: ModelArchitecture, plan: Plan) -> LaunchSpec:
        if self.coli is None:
            raise ValueError(self.can_run(arch, plan))
        args = colibri_args(plan, Path(arch.name), self.port)
        return LaunchSpec([str(self.coli), *args], {}, self.port)

    def start(
        self,
        launch: LaunchSpec,
        on_tick: Callable[[str], None] | None = None,
        poll: float = 3.0,
    ) -> None:
        # An earlier server of ours would answer the health check in place of
        # the new one; a server we did not start keeps the port, so refuse.
        self.stop()
        if self.health():
            raise RuntimeError(f"port {self.port} is in use by another server")
        CONFIG_DIR.mkdir(parents=True, exist_ok=True)
        with self._log.open("ab") as log:
            # Its own session, so it outlives this command and ^C here.
            self._proc = subprocess.Popen(
                launch.args,
                stdout=log,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                env={**os.environ, **launch.env},
                start_new_session=True,
            )
        self._pid_file.write_text(str(self._proc.pid))
        deadline = time.monotonic() + _READY_TIMEOUT_S
        while time.monotonic() < deadline and self._proc.poll() is None:
            if self.health():
                self._tool_calls = probe_tool_calls(self.endpoint())
                return
            if on_tick is not None:
                on_tick(self._last_log_line())
            time.sleep(poll)
        last = self._last_log_line()
        self.stop()
        raise RuntimeError(f"coli did not start: {last or 'no output'}")

    def _last_log_line(self) -> str:
        try:
            lines = self._log.read_text(errors="replace").strip().splitlines()
        except OSError:
            return ""
        return lines[-1] if lines else ""

    def health(self) -> bool:
        return answers(self.endpoint())

    def stop(self) -> None:
        """Stops the coli serve we started, and nothing else."""
        try:
            pid = int(self._pid_file.read_text())
        except (OSError, ValueError):
            return
        if self._alive(pid) and self.coli is not None:
            # coli's own stop also ends its engine, which a plain kill orphans.
            try:
                subprocess.run(
                    [str(self.coli), "stop", "--port", str(self.port)],
                    capture_output=True,
                    timeout=60,
                    check=False,
                )
            except subprocess.TimeoutExpired:
                pass
            for sig in (signal.SIGTERM, signal.SIGKILL):
                if not self._wait_gone(pid):
                    with contextlib.suppress(ProcessLookupError):
                        os.killpg(pid, sig)
        if self._proc is not None:
            self._proc.wait(timeout=_STOP_WAIT_S)  # reap it
            self._proc = None
        self._pid_file.unlink(missing_ok=True)

    def _alive(self, pid: int) -> bool:
        if self._proc is not None and self._proc.pid == pid:
            return self._proc.poll() is None  # our child: no /proc needed (macOS)
        return _is_coli_serve(pid)

    def _wait_gone(self, pid: int) -> bool:
        deadline = time.monotonic() + _STOP_WAIT_S
        while self._alive(pid) and time.monotonic() < deadline:
            time.sleep(0.2)
        return not self._alive(pid)

    def endpoint(self) -> str:
        return f"http://127.0.0.1:{self.port}/v1"

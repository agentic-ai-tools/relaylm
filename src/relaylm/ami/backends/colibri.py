"""Colibrì (github.com/JustVugg/colibri): out-of-core MoE engine, run as a
host process. RelayLM finds an installed `coli` and models already on disk;
it never installs Colibrì or downloads models."""

import contextlib
import hashlib
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from relaylm.ami import artifacts
from relaylm.ami.analyzer import ModelArchitecture
from relaylm.ami.backends.base import (
    Capabilities,
    LaunchSpec,
    _json,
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
_IMPORT_TIMEOUT_S = 600.0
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


def _download_hint(name: str) -> str:
    """The `hf download` command for a Hub name, or a plain hint for a path."""
    repo, _, quant = name.partition(" ")
    parts = repo.split("/")
    if len(parts) < 2 or name.startswith(("/", ".", "~")):
        return "Colibrì's `coli setup`"
    repo_id, file = "/".join(parts[:2]), "/".join(parts[2:])
    if file:
        return f"hf download {repo_id} {file}"
    if quant:
        return f'hf download {repo_id} --include "*{quant}*"'
    return f"hf download {repo_id}"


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
        self,
        config: Mapping[str, Any] | None = None,
        port: int = COLIBRI_PORT,
        model_dir: Path | None = None,
    ) -> None:
        if config is None:
            from relaylm.config.loader import load_config

            config = load_config()
        self.coli = find_coli(config)
        self.port = port
        named = model_dir or (config.get("ami") or {}).get("model_dir")
        self.roots = artifacts.search_roots(Path(named) if named else None)
        self._tool_calls = False
        self._proc: subprocess.Popen[bytes] | None = None
        self._version: tuple[str | None] | None = None  # read once

    @property
    def _pid_file(self) -> Path:
        return CONFIG_DIR / "colibri.pid"

    @property
    def _log(self) -> Path:
        return CONFIG_DIR / "colibri.log"

    def capabilities(self) -> Capabilities:
        return Capabilities(POLICIES, True, self._tool_calls, 0)

    def can_run(self, arch: ModelArchitecture, plan: Plan) -> str | None:
        if sys.platform == "win32":
            return "Colibrì runs on Linux and WSL2, not native Windows"
        if self.coli is None:
            return "coli was not found (set ami.colibri.path or install Colibrì)"
        if plan.policy not in POLICIES:
            return f"colibri does not run the {plan.policy} policy"
        return self._model(arch.name)[1]

    def _model(self, name: str) -> tuple[Path | None, str | None]:
        """(the folder, or a GGUF still to import, to run; why not)."""
        found = artifacts.local_artifact(name, self.roots)
        if found is None:
            return None, (
                f"no copy of {name} on this machine (looked in "
                f"{', '.join(map(str, self.roots))}); get it with "
                f"`{_download_hint(name)}`, or pass its folder or GGUF file"
            )
        if found.is_file():
            if found.suffix != ".gguf":
                return None, f"Colibrì runs a model folder or a GGUF file, not {found}"
            imported = next((d for d in self._imports(found) if d.is_dir()), None)
            if imported is None:
                return found, None  # configure imports it
            found = imported
        model_type = _model_type(found)
        if model_type is None:
            return None, f"{found} has no config.json with a model_type"
        if model_type not in MODEL_TYPES:
            return None, (
                f"Colibrì {COLIBRI_VERSION} does not run model type {model_type!r} "
                f"({name})"
            )
        return found, None

    def _imports(self, gguf: Path) -> tuple[Path, Path]:
        """Where `coli import` puts its folder by default, then where we do."""
        tag = hashlib.sha256(str(gguf.resolve()).encode()).hexdigest()[:8]
        return gguf.with_suffix(".colibri"), (
            CONFIG_DIR / "colibri" / f"{gguf.stem}-{tag}.colibri"
        )

    def _import(self, gguf: Path) -> Path:
        """`coli import` the GGUF into our folder; the weights stay in the GGUF."""
        out = self._imports(gguf)[1]
        out.parent.mkdir(parents=True, exist_ok=True)
        try:
            done = subprocess.run(
                [str(self.coli), "import", str(gguf), "--out", str(out)],
                capture_output=True,
                text=True,
                stdin=subprocess.DEVNULL,
                timeout=_IMPORT_TIMEOUT_S,
                check=False,
            )
            lines = (done.stdout + done.stderr).strip().splitlines()
            why = lines[-1] if lines else f"exit code {done.returncode}"
            ok = done.returncode == 0 and out.is_dir()
        except subprocess.TimeoutExpired:
            ok, why = False, f"no result after {_IMPORT_TIMEOUT_S:.0f} s"
        if not ok:
            shutil.rmtree(out, ignore_errors=True)  # a partial import is ours
            raise RuntimeError(f"coli import of {gguf.name} failed: {why}")
        return out

    def configure(self, arch: ModelArchitecture, plan: Plan) -> LaunchSpec:
        if reason := self.can_run(arch, plan):
            raise ValueError(reason)
        model, why = self._model(arch.name)
        if model is None:  # removed since can_run looked
            raise ValueError(why)
        if model.is_file():
            model = self._import(model)
            # The import names the model type; refuse one Colibrì cannot run.
            if (model_type := _model_type(model)) not in MODEL_TYPES:
                raise ValueError(
                    f"Colibrì {COLIBRI_VERSION} does not run model type "
                    f"{model_type!r} ({arch.name})"
                )
        args = colibri_args(plan, model, self.port)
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

    def version(self, policy: str) -> str | None:
        """From `coli --version` ("colibri <version>"), read once (FS-007.3.20)."""
        if self._version is None:
            self._version = (self._read_version(),)
        return self._version[0]

    def _read_version(self) -> str | None:
        if self.coli is None:
            return None
        try:
            done = subprocess.run(
                [str(self.coli), "--version"],
                capture_output=True,
                text=True,
                timeout=5,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        words = (done.stdout.splitlines() or [""])[0].split()
        found = words[1] if len(words) > 1 else None
        return None if found in (None, "unknown") else found

    def turn_profile(self) -> dict[str, Any] | None:
        """Colibrì's per-turn timings (`GET /profile`), or None (FS-007.3.16)."""
        try:
            doc = _json(f"http://127.0.0.1:{self.port}/profile", timeout=5)
        except (OSError, ValueError):
            return None
        return doc if isinstance(doc, dict) else None

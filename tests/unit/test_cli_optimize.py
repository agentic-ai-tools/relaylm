"""`relaylm optimize` against a fake container runtime (FS-013)."""

import json
from collections.abc import Callable, Iterator
from pathlib import Path
from subprocess import CompletedProcess
from typing import Any
from unittest.mock import MagicMock

import pytest
from typer.testing import CliRunner, Result

from relaylm.ami import endpoints, hub, telemetry
from relaylm.ami.bench import BenchResult
from relaylm.ami.profiler import GpuInfo, Measure, MemoryTopology, StorageInfo
from relaylm.cli.app import app
from relaylm.config.loader import CONFIG_DIR, load_config, save_config
from relaylm.container import runtime, vllm
from relaylm.hardware.detector import HardwareProfile
from relaylm.models import download
from relaylm.models.registry import GgufFile, ModelSpec
from relaylm.providers.keychain import store_key

CODER = "Qwen/Qwen3-Coder-30B-A3B-Instruct"
PEAK_GB = 5.5
URL = "http://127.0.0.1:8000/v1"
OLD_ARGS = ["--hf-file", "Qwen3-4B-Q4_K_M.gguf", "-c", "16384", "-ctk", "q8_0"]


class World:
    """One Docker with one GPU, and what `optimize` did to it, in order."""

    def __init__(self) -> None:
        self.containers: dict[str, dict[str, Any]] = {}
        self.log: list[str] = []
        self.disk: set[str] = set()
        self.images = {vllm.LLAMACPP_CUDA_IMAGE}
        self.speed: Callable[[list[str]], tuple[float, float]] = lambda args: (1, 50)
        self.tools = True
        self.agents: list[Any] = []  # installed, configured or not
        self.fail: dict[str, BaseException] = {}  # by the step it breaks
        self.start("old", OLD_ARGS, "sig", "8000", vllm.VLLM_ALIAS)

    def start(self, cid: str, args: list[str], sig: str, port: str, alias: Any) -> None:
        self.containers[cid] = dict(
            status="running", args=args, sig=sig, port=port, alias=alias
        )

    def step(self, name: str) -> None:
        self.log.append(name)
        if exc := self.fail.pop(name.split(" ")[0], None):
            raise exc

    def run(self, **kw: Any) -> CompletedProcess[str]:
        port = str(next(iter(kw["ports"])))
        kind = "serve" if port == "8000" else "test"
        self.step(f"{kind} {kw['host'] if 'host' in kw else '127.0.0.1'}")
        busy = [c for c in self.containers.values() if c["status"] == "running"]
        assert not busy, "two model servers at once"
        cid = f"c{len(self.log)}"
        sig = kw["labels"][runtime.CONFIG_LABEL]
        self.start(cid, kw["extra_args"], sig, port, kw["network_alias"])
        return CompletedProcess([], 0, cid, "")

    def stop(self, rt: str, cid: str) -> None:
        if cid in self.containers and self.containers[cid]["status"] == "running":
            self.step(f"stop {cid}" if cid == "old" else f"end {cid}")
            self.containers[cid]["status"] = "exited"

    def resume(self, rt: str, cid: str) -> None:
        self.step(f"resume {cid}")
        self.containers[cid]["status"] = "running"

    def remove(self, rt: str, cid: str) -> None:
        self.containers.pop(cid, None)

    def fetch(self, spec: Any, tell: Any = None) -> str:
        name = spec.gguf_repo_file[1]
        self.step(f"download {name}" if name not in self.disk else f"check {name}")
        self.disk.add(name)
        return f"llama.cpp/x/{name}"

    @property
    def running(self) -> dict[str, dict[str, Any]]:
        return {k: c for k, c in self.containers.items() if c["status"] == "running"}


HW = HardwareProfile(64.0, 16, True, [8.0], [4.0], 48.0, 8.6)


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> Iterator[World]:
    w = World()
    before = load_config()
    store_key("relaylm-anthropic", "sk-ant-test")
    save_config(
        {
            "container_runtime": "docker",
            "models": [{"name": "Qwen/Qwen3-4B", "source": "huggingface"}],
            "router": {"type": "litellm", "port": 4000, "vllm_port": 8000},
            "providers": {
                "anthropic": {"enabled": True, "keychain_service": "relaylm-anthropic"}
            },
            "agents": {"opencode": {"detected": True}},
        }
    )
    endpoints.register(
        endpoints.InferenceEndpoint(
            "llamacpp", "Qwen/Qwen3-4B", "old", URL, "http://relaylm-vllm:8000/v1",
            16384, 4.0, 1.0,
        )
    )  # fmt: skip

    def rows(rt: str, label: str = "") -> list[tuple[str, str, str]]:
        return [(k, c["status"], c["sig"]) for k, c in w.containers.items()]

    fakes: dict[str, Any] = {
        "run_container": w.run,
        "stop_container": w.stop,
        "remove_container": w.remove,
        "resume_container": w.resume,
        "list_managed_containers": rows,
        "container_args": lambda rt, cid: w.containers[cid]["args"],
        "container_status": lambda rt, cid: w.containers[cid]["status"],
        "container_logs": lambda *a: "",
        "tail_logs": lambda *a: "out of memory",
        "ensure_image": lambda rt, image, p=None: w.images.add(image) or True,
        "image_exists": lambda rt, image: image in w.images,
        "image_id": lambda rt, image: "engine-1",
        "ensure_network": lambda *a: None,
        "own_cache": lambda *a: None,
        "check_foreign": lambda *a, **k: None,
        "detect_runtime": lambda prefer=None: "docker",
        "runtime_limits": lambda rt: (None, None),
    }
    for name, fake in fakes.items():
        for module in (runtime, vllm):
            if hasattr(module, name):
                monkeypatch.setattr(module, name, fake)
    monkeypatch.setattr(vllm, "http_ok", lambda url: bool(w.running))
    monkeypatch.setattr("relaylm.ami.backends.vllm.image_id", lambda *a: "engine-1")
    monkeypatch.setattr(
        "relaylm.ami.backends.vllm.detect_runtime", lambda **k: "docker"
    )

    def served(url: str) -> str | None:
        here = [k for k, c in w.running.items() if f":{c['port']}/" in url]
        return here[0] if here else None

    monkeypatch.setattr(endpoints, "served_id", served)
    monkeypatch.setattr("relaylm.hardware.detector.detect", lambda: HW)
    topo = MemoryTopology(
        "cpu", 16, 64.0, 48.0, Measure(40.0, "measured"),
        [GpuInfo("RTX 3060 Ti", 8.0, 4.0, 8.6, Measure(448.0, "nominal"))],
        StorageInfo("ssd", Measure(3.0, "measured"), 500.0), "v2|cpu|gpu|1",
    )  # fmt: skip
    monkeypatch.setattr("relaylm.ami.profiler.profile_topology", lambda d: topo)
    monkeypatch.setattr("relaylm.ami.profiler.hardware_key", lambda d: topo.key)

    def bench(
        url: str,
        tokens: int,
        timeout: float,
        prompts: Any,
        give_up_s: float,
        give_up_tps=0.0,
    ):
        w.step("measure")
        (server,) = w.running.values()
        assert len(set(p[:5] for p in prompts)) == 3
        ttft, tps = w.speed(server["args"])
        return BenchResult("m", ttft, tps, "server_timings", tokens, (tps,) * 3)

    monkeypatch.setattr("relaylm.ami.bench.run", bench)
    monkeypatch.setattr("relaylm.cli.optimize._PeakMemory.gb", PEAK_GB)
    monkeypatch.setattr(
        "relaylm.ami.backends.base.probe_tool_calls", lambda url: w.tools
    )
    monkeypatch.setattr(
        download, "on_disk", lambda spec: spec.gguf_repo_file[1] in w.disk
    )
    monkeypatch.setattr(download, "fetch", w.fetch)

    def offline(*a: Any, **k: Any) -> list[hub.Found]:
        raise hub.HubError("Hugging Face did not answer (offline)")

    monkeypatch.setattr(hub, "search", offline)
    monkeypatch.setattr(download, "free_bytes", lambda: 500 * 10**9)
    monkeypatch.setattr(
        download, "names", lambda s: [f"llama.cpp/x/{s.gguf_repo_file[1]}"]
    )

    def reconcile(config: dict[str, Any], env: Any) -> tuple[str, bool]:
        w.step("router")
        w.router = config  # type: ignore[attr-defined]
        return "rid", False

    router = MagicMock()
    router.reconcile.side_effect = reconcile
    router.wait_until_ready.return_value = True
    router.endpoint_url = "http://127.0.0.1:4000/v1"
    monkeypatch.setattr("relaylm.router.litellm.LiteLLMManager", lambda *a, **k: router)
    monkeypatch.setattr("relaylm.router.litellm.cloud_window", lambda *a: 200000)
    monkeypatch.setattr(
        "relaylm.agents.detector.run_autoconfig",
        lambda **k: MagicMock(summary=f"agents {load_config()['router']['context']}"),
    )
    monkeypatch.setattr("relaylm.agents.detector.detect_agents", lambda: w.agents)
    telemetry.clear()
    yield w
    save_config(before)
    telemetry.clear()


def _optimize(*args: str, answers: str | None = None) -> Result:
    tail = [] if answers is not None else ["--yes"]
    return CliRunner().invoke(app, ["optimize", *args, *tail], input=answers)


def _tty(monkeypatch: pytest.MonkeyPatch) -> None:
    """CliRunner's input is no terminal, which `optimize` asks for."""
    monkeypatch.setattr("relaylm.cli.optimize._interactive", lambda: True)


def _unchanged(w: World, config: dict[str, Any]) -> None:
    assert list(w.running) == ["old"]
    assert w.containers["old"]["args"] == OLD_ARGS
    assert list(w.containers) == ["old"], "a test server was left behind"
    assert load_config() == config
    (record,) = endpoints.load()
    assert record.model == "Qwen/Qwen3-4B" and record.host_url == URL


# FS-013.6.1
@pytest.mark.parametrize(
    ("args", "says"),
    [
        ([], "--workload is needed"),
        (["--workload", "poetry"], "coding, chat"),
        (["--workload", "chat", "--objective", "best"], "balanced, quality, speed"),
        (["--workload", "chat", "--model", "llama-99"], "Qwen/Qwen3-14B"),
    ],
)
def test_refusals_leave_the_server_alone(
    world: World, args: list[str], says: str
) -> None:
    before = load_config()
    result = _optimize(*args)
    assert result.exit_code == 2 and says in result.output
    assert world.log == []
    _unchanged(world, before)


def test_refused_in_team_mode_and_without_a_runtime(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("relaylm.cli.app._choose_runtime", lambda *a: None)
    assert _optimize("--workload", "chat").exit_code == 2
    save_config({**load_config(), "mode": "team"})
    assert _optimize("--workload", "chat").exit_code == 2
    assert world.log == []


# FS-013.6.1, FS-013.6.5
def test_asks_for_the_workload_and_no_changes_nothing(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    _tty(monkeypatch)
    before = load_config()
    result = _optimize(answers="\n99\n1\nn\n")
    assert result.exit_code == 0, result.output
    assert "coding" in result.output and "Nothing was changed" in result.output
    assert result.output.count("Number or name") == 3
    assert "relaylm-auto sends its prompts to the cloud provider" in result.output
    assert "download 18.6 GB of model" in result.output
    assert world.log == []
    _unchanged(world, before)


# FS-013.6.5, FS-013.6.6, FS-013.6.9
def test_the_winner_replaces_the_server(world: World) -> None:
    world.speed = lambda args: (12 if "-ub" in args else 60, 24 if "-t" in args else 3)
    result = _optimize("--workload", "coding", "--model", "qwen-coder")
    assert result.exit_code == 0, result.output
    steps = [s.split(" ")[0] for s in world.log]
    assert steps[:4] == ["download", "stop", "test", "measure"]
    assert steps.index("serve") < steps.index("router")
    (server,) = world.containers.values()
    assert server["port"] == "8000" and server["alias"] == vllm.VLLM_ALIAS
    args = server["args"]
    assert args[args.index("-ub") + 1] == "2048" and "-ngl" not in args
    assert args[args.index("-t") + 1] == "8"
    assert args[args.index("-m") + 1].startswith("/")
    saved = load_config()
    assert saved["models"][0]["name"] == CODER
    profile = saved["optimized"]
    assert profile["ubatch"] == 2048 and profile["placed"] is True
    assert profile["threads"] == 8 and "threads:  8" in result.output
    assert profile["context"] == saved["router"]["context"] == 32768
    assert "agents 32768" in result.output
    assert str(Path.home()) not in json.dumps(profile)
    (record,) = endpoints.load()
    assert record.model == CODER and record.context == 32768
    assert "First token:        12.0 s for 8,000 tokens (goal: 15 s)" in result.output
    assert "Confidence:         High" in result.output

    # `setup` keeps it: same signature, so nothing restarts.
    world.log.clear()
    result = CliRunner().invoke(app, ["setup", "--yes", "--no-colibri"])
    assert result.exit_code == 0, result.output
    assert "Using the configuration `relaylm optimize` saved" in result.output
    assert not {"stop", "serve", "end"} & {s.split(" ")[0] for s in world.log}
    assert load_config()["optimized"] == profile


# FS-013.6.6
def test_test_servers_stay_out_of_reach(world: World) -> None:
    seen: list[tuple[str, Any, int]] = []
    speed = world.speed

    def look(args: list[str]) -> tuple[float, float]:
        (server,) = world.running.values()
        seen.append((server["port"], server["alias"], len(endpoints.load())))
        assert endpoints.load()[0].model == "Qwen/Qwen3-4B"
        return speed(args)

    world.speed = look
    assert _optimize("--workload", "coding").exit_code == 0
    assert seen and all(p != "8000" and a is None and n == 1 for p, a, n in seen)
    assert "test 127.0.0.1" in world.log


# FS-013.6.6: at each stage, after an error and after Ctrl-C
@pytest.mark.parametrize("exc", [RuntimeError("broken"), KeyboardInterrupt()])
@pytest.mark.parametrize("step", ["stop", "test", "measure", "end", "serve", "router"])
def test_whatever_breaks_the_old_server_comes_back(
    world: World, step: str, exc: BaseException
) -> None:
    before = {**load_config(), "optimized": {"workload": "chat"}}
    save_config(before)
    world.fail = {step: exc}
    if step in ("test", "measure") and isinstance(exc, RuntimeError):
        world.speed = lambda args: 1 / 0  # no later one works either

        def never(**kw: Any) -> CompletedProcess[str]:
            return CompletedProcess([], 1, "", "no such device")

        vllm.run_container = never  # restored by the fixture's monkeypatch
    result = _optimize("--workload", "coding")
    assert result.exit_code != 0, result.output
    assert "The previous server answers again" in result.output
    after = load_config()
    for config in (after, before):  # the router's figures may be measured again
        config.pop("router")
    save_config(after)
    _unchanged(world, before)


def test_says_so_when_the_old_server_does_not_start(world: World) -> None:
    world.fail = {"serve": RuntimeError("no"), "resume": RuntimeError("gone")}
    result = _optimize("--workload", "coding")
    assert result.exit_code == 1
    assert "did not start: gone" in result.output
    assert "Run `relaylm setup`" in result.output


# FS-013.6.5
def test_a_second_download_asks_again(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    _tty(monkeypatch)
    world.speed = lambda args: (99, 5)
    result = _optimize("--workload", "coding", answers="y\ny\n")
    assert result.exit_code == 0, result.output
    assert sum(s.startswith("download") for s in world.log) == 2
    assert "Misses a goal: first token after 99.0 s, goal 15 s" in result.output


def test_a_full_disk_is_refused(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(download, "free_bytes", lambda: 10**9)
    before = load_config()
    result = _optimize("--workload", "coding")
    assert result.exit_code == 1 and "1.0 GB is free" in result.output
    _unchanged(world, before)


# FS-013.6.18
def test_no_tool_calls_asks_only_with_an_agent(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    _tty(monkeypatch)
    world.tools = False
    world.disk |= {"Qwen3-4B-Q4_K_M.gguf"}
    result = _optimize("--workload", "chat", answers="y\nn\n")
    assert result.exit_code == 1 and "makes no tool calls" in result.output
    assert list(world.running) == ["old"]
    config = load_config()
    del config["agents"]
    save_config(config)
    result = _optimize("--workload", "chat", answers="y\n")
    assert result.exit_code == 0, result.output
    assert "makes no tool calls" not in result.output


# FS-013.6.18: the first setup configures the agents only after it
def test_no_tool_calls_warns_for_an_agent_not_configured_yet(world: World) -> None:
    config = load_config()
    del config["agents"]
    save_config(config)
    world.tools = False
    world.agents = [MagicMock(detected=False), MagicMock(detected=True)]
    result = _optimize("--workload", "chat")
    assert result.exit_code == 0, result.output
    assert "makes no tool calls" in result.output


@pytest.mark.parametrize(
    ("args", "answers", "cloud", "local"),
    [
        (["clinical"], None, True, True),
        (["clinical"], "\ny\n", True, True),
        (["financial"], "n\ny\n", True, False),
        (["clinical", "--no-local-only"], None, True, False),
        (["chat", "--local-only"], None, True, True),
        (["chat"], None, True, False),
        (["clinical"], "y\n", False, True),
    ],
)
def test_private_workloads_keep_prompts_here(
    world: World,
    monkeypatch: pytest.MonkeyPatch,
    args: list[str],
    answers: str | None,
    cloud: bool,
    local: bool,
) -> None:
    _tty(monkeypatch)
    if not cloud:
        config = load_config()
        del config["providers"]
        save_config(config)

    def names_the_cloud() -> bool:
        cfg = world.router  # type: ignore[attr-defined]
        auto = next(m for m in cfg["model_list"] if m["model_name"] == "relaylm-auto")
        return "anthropic" in json.dumps([auto, cfg["router_settings"]])

    result = _optimize("--workload", *args, answers=answers)
    assert result.exit_code == 0, result.output
    assert bool((load_config().get("routing") or {}).get("local_only")) is local
    assert names_the_cloud() is (cloud and not local)
    if local:  # the router knows before the server goes away
        steps = [s.split(" ")[0] for s in world.log]
        assert steps.index("router") < steps.index("stop")
    # It outlives another workload, `--reset` and a later setup.
    assert _optimize("--workload", "chat").exit_code == 0
    assert _optimize("--reset").exit_code == 0
    assert CliRunner().invoke(app, ["setup", "--yes", "--no-colibri"]).exit_code == 0
    assert names_the_cloud() is (cloud and not local)


# FS-013.6.8
def test_the_log_tells_tuned_runs_apart(world: World) -> None:
    assert _optimize("--workload", "coding").exit_code == 0
    lines = (CONFIG_DIR / "telemetry.jsonl").read_text(encoding="utf-8").splitlines()
    runs = [json.loads(line) for line in lines]
    assert {r["workload"] for r in runs} == {"coding"}
    assert {"placed": True, "ubatch": 2048} in [r["settings"] for r in runs]


# FS-013.6.9
class TestSetupWithTheProfile:
    @pytest.fixture(autouse=True)
    def _optimized(self, world: World) -> None:
        assert _optimize("--workload", "coding").exit_code == 0
        world.log.clear()

    def _setup(self, *args: str) -> Result:
        return CliRunner().invoke(app, ["setup", "--yes", "--no-colibri", *args])

    @pytest.mark.parametrize(
        "args",
        [["--models", "Qwen/Qwen3-4B"], ["--backend", "llamacpp"],
         ["--max-model-len", "16384"]],
    )  # fmt: skip
    def test_an_option_overrides_it(self, world: World, args: list[str]) -> None:
        result = self._setup(*args)
        assert result.exit_code == 0, result.output
        assert "Using the configuration" not in result.output
        (server,) = world.running.values()
        assert "--hf-file" in server["args"] and "Coder" not in str(server["args"])
        assert "optimized" in load_config()

    @pytest.mark.parametrize(
        ("change", "why"),
        [
            ({"machine": "another"}, "another machine"),
            ({"model": "gone/model"}, "no longer lists"),
            ({"context": None}, "cannot be read"),
        ],
    )
    def test_reasons_to_ignore_it(
        self, world: World, change: dict[str, Any], why: str
    ) -> None:
        config = load_config()
        config["optimized"].update(change)
        save_config(config)
        result = self._setup()
        assert result.exit_code == 0, result.output
        assert why in result.output and "stays saved" in result.output
        assert load_config()["optimized"] == config["optimized"]

    def test_ignored_when_its_file_cannot_be_had(
        self, world: World, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        world.containers.clear()

        def refuse(spec: Any, tell: Any = None) -> str:
            raise RuntimeError("its SHA-256 differs")

        monkeypatch.setattr(download, "fetch", refuse)
        result = self._setup()
        assert result.exit_code == 0 and "its SHA-256 differs" in result.output

    def test_starts_it_again_when_nothing_runs(self, world: World) -> None:
        (before,) = world.running.values()
        world.containers.clear()
        assert self._setup().exit_code == 0
        (after,) = world.running.values()
        assert after["args"] == before["args"] and after["sig"] == before["sig"]

    def test_a_new_engine_suggests_optimize(self, world: World) -> None:
        config = load_config()
        config["optimized"]["engine_version"] = "engine-0"
        save_config(config)
        result = self._setup()
        assert "Using the configuration" in result.output
        assert "`relaylm optimize` may find a better" in result.output

    def test_reset(self, world: World) -> None:
        servers = dict(world.running)
        result = _optimize("--reset")
        assert result.exit_code == 0 and world.running == servers
        assert "optimized" not in load_config()
        # What it holds stays known, so that `setup` does not pick too small.
        manager = vllm.VLLMManager("docker", 8000, "llamacpp", True)
        assert manager.held_memory_gb(None, 8.0) == PEAK_GB
        assert self._setup().exit_code == 0
        (server,) = world.running.values()
        assert "Coder" not in str(server["args"])
        assert "no saved configuration" in _optimize("--reset").output


def test_before_the_first_setup_it_sets_up_the_rest(world: World) -> None:
    world.containers.clear()
    save_config({})
    result = _optimize("--workload", "coding")
    assert result.exit_code == 0, result.output
    assert load_config()["router"]["type"] == "litellm"
    assert len(world.running) == 1


# FS-013.6.6, without containers
class TestProcessMode:
    @pytest.fixture
    def records(self, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
        """One model server as a Windows process, and what was done to it."""
        from relaylm import engines

        state: dict[str, Any] = {"alive": {"llamacpp-1-1"}, "started": []}
        old = (["-m", "x.gguf", "-dev", "CUDA0"], "sig")

        def run(image: str, args: list[str], env: dict[str, str], sig: str) -> Any:
            cid = f"llamacpp-{len(state['started']) + 2}-1"
            state["started"].append((image, args, env, sig))
            state["alive"].add(cid)
            return CompletedProcess([], 0, cid, "")

        monkeypatch.setattr(engines, "run", run)
        monkeypatch.setattr(engines, "saved", lambda cid: old)
        monkeypatch.setattr(
            engines,
            "status",
            lambda cid: "running" if cid in state["alive"] else "exited",
        )
        monkeypatch.setattr(engines, "remove", state["alive"].discard)
        monkeypatch.setattr(
            engines,
            "servers",
            lambda router: [(c, "running", "s") for c in state["alive"]],
        )
        monkeypatch.setattr(vllm, "http_ok", lambda url: bool(state["alive"]))
        monkeypatch.setattr("relaylm.router.litellm.LiteLLMManager", MagicMock())
        state["old"] = old
        return state

    def test_restore_runs_it_as_it_was(self, records: dict[str, Any]) -> None:
        from relaylm.cli.optimize import Session

        session = Session("none", 8000, True)
        session.pause()
        assert records["alive"] == set()
        records["alive"].add("llamacpp-99-1")  # a test server left behind
        session.restore()
        assert records["alive"] == {"llamacpp-2-1"}
        ((image, args, env, sig),) = records["started"]
        assert image == vllm.LLAMACPP_CUDA_IMAGE and (args, sig) == records["old"]
        assert env["CUDA_VISIBLE_DEVICES"] == "0" and "LLAMA_CACHE" in env

    def test_one_that_never_stopped_is_not_started_twice(
        self, records: dict[str, Any], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from relaylm import engines
        from relaylm.cli.optimize import Session

        def interrupted(cid: str) -> None:
            raise KeyboardInterrupt

        monkeypatch.setattr(engines, "remove", interrupted)
        session = Session("none", 8000, True)
        with pytest.raises(KeyboardInterrupt):
            session.pause()
        session.restore()
        assert records["started"] == [] and records["alive"] == {"llamacpp-1-1"}


def _found(name: str, uncensored: bool = False) -> hub.Found:
    file = GgufFile(f"{name}-Q4_K_M.gguf", 5 * 10**9, "a" * 64)
    spec = ModelSpec(
        name=f"bartowski/{name}-GGUF", params_b=8.0, hidden_size=4096, num_layers=36,
        gguf=f"bartowski/{name}-GGUF/{file.name}", gguf_gb=5.0, gguf_files=(file,),
        gguf_commit="b" * 40, kv_dim=1024, auto=False,
    )  # fmt: skip
    return hub.Found(spec, "bartowski", "maker/x", "mit", "security", uncensored)


# FS-013.6.17
def test_without_the_hub_the_known_models_are_used(world: World) -> None:
    result = _optimize("--workload", "coding")
    assert result.exit_code == 0, result.output
    assert "did not answer (offline). Going on with the models" in result.output
    assert load_config()["models"][0]["name"] == CODER


# FS-013.6.17
def test_a_found_model_is_named_run_and_kept_by_setup(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(hub, "search", lambda *a: [_found("Medic-8B")])
    result = _optimize("--workload", "clinical", "--model", "medic")
    assert result.exit_code == 0, result.output
    assert "made from maker/x, files by bartowski, license mit, tagged" in result.output
    config = load_config()
    assert config["models"][0]["name"] == "bartowski/Medic-8B-GGUF"
    assert config["optimized"]["spec"]["num_layers"] == 36
    world.log.clear()
    monkeypatch.setattr(hub, "search", lambda *a: 1 / 0)  # `setup` never searches
    result = CliRunner().invoke(app, ["setup", "--yes", "--no-colibri"])
    assert result.exit_code == 0, result.output
    assert not {"stop", "serve", "end"} & {s.split(" ")[0] for s in world.log}
    assert load_config()["models"][0]["name"] == "bartowski/Medic-8B-GGUF"


# FS-013.6.17
def test_uncensored_is_confirmed_by_itself_and_never_by_yes(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(hub, "search", lambda *a: [_found("Raw-8B", True)])
    args = ("--workload", "red-teaming", "--model", "raw")
    result = _optimize(*args)
    assert result.exit_code == 2 and world.log == []
    _tty(monkeypatch)
    result = _optimize(*args, answers="n\n")
    assert "is uncensored" in result.output and world.log == []
    result = _optimize(*args, answers="y\ny\n")
    assert result.exit_code == 0, result.output
    assert load_config()["models"][0]["name"] == "bartowski/Raw-8B-GGUF"


def _setup(*args: str, answers: str | None = None) -> Result:
    return CliRunner().invoke(app, ["setup", "--no-colibri", *args], input=answers)


@pytest.fixture
def fresh(world: World, monkeypatch: pytest.MonkeyPatch) -> World:
    """A machine that RelayLM was never set up on, with a user at the terminal."""
    world.containers.clear()
    endpoints.unregister(endpoints.load())
    save_config({"container_runtime": "docker"})
    _tty(monkeypatch)
    return world


# FS-013.6.19
def test_the_first_setup_asks_tunes_one_model_and_goes_on(fresh: World) -> None:
    result = _setup(answers="\n1\n\ny\n")
    assert result.exit_code == 0, result.output
    assert result.output.count("Number or name") == 2  # Enter asks again
    assert "balanced" in result.output
    steps = [s.split(" ")[0] for s in fresh.log]
    assert steps.count("download") == 1 and 1 <= steps.count("test") <= 3
    assert steps.count("serve") == 1, "setup started the tuned server again"
    config = load_config()
    assert config["optimized"]["workload"] == "coding"
    assert config["models"][0]["name"] == CODER
    assert config["router"]["type"] == "litellm"
    # A later run asks nothing and keeps it.
    fresh.log.clear()
    result = _setup()
    assert result.exit_code == 0, result.output
    assert "Number or name" not in result.output
    assert not {"stop", "serve", "test"} & {s.split(" ")[0] for s in fresh.log}


# FS-013.6.19
def test_a_missed_goal_downloads_no_second_model(fresh: World) -> None:
    fresh.speed = lambda args: (90, 3)
    result = _setup("--yes", "--workload", "coding")
    assert result.exit_code == 0, result.output
    steps = [s.split(" ")[0] for s in fresh.log]
    assert steps.count("download") == 1 and steps.count("test") <= 3
    assert "Misses a goal" in result.output
    assert "`relaylm optimize` compares more models" in result.output


# FS-013.6.19
@pytest.mark.parametrize(
    "args",
    [
        ["--yes"],
        ["--models", "Qwen/Qwen3-4B"],
        ["--backend", "llamacpp"],
        ["--max-model-len", "16384"],
    ],
)
def test_options_that_skip_the_questions(
    fresh: World, args: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HF_TOKEN", "hf_test")
    result = _setup(*args)
    assert result.exit_code == 0, result.output
    assert "Number or name" not in result.output
    assert "optimized" not in load_config()
    assert not any(s.startswith("test") for s in fresh.log)


def test_without_a_terminal_nothing_is_asked(
    fresh: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("relaylm.cli.optimize._interactive", lambda: False)
    monkeypatch.setenv("HF_TOKEN", "hf_test")
    result = _setup()
    assert result.exit_code == 0 and "Number or name" not in result.output


# FS-013.6.19
@pytest.mark.parametrize(
    ("args", "says"),
    [
        (["--workload", "chat", "--models", "x"], "relaylm optimize --model"),
        (["--workload", "chat", "--backend", "vllm"], "relaylm optimize --model"),
        (["--workload", "chat", "--max-model-len", "9"], "relaylm optimize --model"),
        (["--workload", "chat", "--team"], "relaylm optimize --model"),
        (["--workload", "poetry"], "coding, chat"),
        (["--workload", "chat", "--objective", "best"], "balanced, quality, speed"),
        (["--yes", "--objective", "speed"], "--workload"),
    ],
)
def test_setup_refuses_what_does_not_go_together(
    fresh: World, args: list[str], says: str
) -> None:
    result = _setup(*args)
    assert result.exit_code == 2 and says in result.output, result.output
    assert fresh.log == []


# FS-013.6.19
def test_setup_goes_on_when_no_step_works(fresh: World) -> None:

    def broken(args: list[str]) -> tuple[float, float]:
        raise RuntimeError("no answer")

    fresh.speed = broken
    result = _setup("--yes", "--workload", "chat")
    assert result.exit_code == 0, result.output
    assert "picks a model by itself" in result.output
    assert "optimized" not in load_config()
    assert len(fresh.running) == 1


# FS-013.6.19
def test_a_workload_on_a_later_setup_chooses_again(world: World) -> None:
    result = _setup("--yes", "--workload", "chat", "--objective", "speed")
    assert result.exit_code == 0, result.output
    profile = load_config()["optimized"]
    assert (profile["workload"], profile["objective"]) == ("chat", "speed")
    assert "stop old" in world.log


def test_ctrl_c_in_setups_tests_brings_the_old_server_back(world: World) -> None:
    before = load_config()
    world.fail = {"measure": KeyboardInterrupt()}
    assert _setup("--yes", "--workload", "chat").exit_code != 0
    _unchanged(world, before)

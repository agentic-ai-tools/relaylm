import urllib.error
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from relaylm.container import vllm
from relaylm.models.registry import REGISTRY, ModelSpec
from relaylm.models.registry import find as find_spec


@pytest.fixture(autouse=True)
def _no_network_create():
    with patch.object(vllm, "ensure_network"):
        yield


@pytest.fixture
def manager() -> vllm.VLLMManager:
    return vllm.VLLMManager(runtime="docker")


@pytest.fixture
def primary_spec() -> ModelSpec:
    return ModelSpec(
        name="Qwen/Qwen3-0.6B", params_b=0.6, hidden_size=1024, num_layers=24
    )


def _hw_inputs() -> dict[str, float]:
    return {"total_vram_gb": 8.0, "free_vram_gb": 6.7}


def _reconcile_inputs() -> dict[str, object]:
    return {"total_vram_gb": 8.0, "free_vram_gb": lambda: 6.7}


class TestConstructor:
    def test_uses_explicit_runtime(self) -> None:
        m = vllm.VLLMManager(runtime="podman")
        assert m.runtime == "podman"

    def test_falls_back_to_detect(self) -> None:
        with patch.object(vllm, "detect_runtime", return_value="docker"):
            assert vllm.VLLMManager().runtime == "docker"

    def test_raises_when_no_runtime(self) -> None:
        with patch.object(vllm, "detect_runtime", return_value=None):
            with pytest.raises(RuntimeError, match="No container runtime"):
                vllm.VLLMManager()


class TestEnsureImage:
    def test_skips_pull_when_image_cached(self, manager: vllm.VLLMManager) -> None:
        with (
            patch("relaylm.container.runtime.image_exists", return_value=True),
            patch("relaylm.container.runtime.pull_image") as pull,
        ):
            assert manager.ensure_image() is True
            pull.assert_not_called()

    def test_pulls_when_image_missing(self, manager: vllm.VLLMManager) -> None:
        with (
            patch("relaylm.container.runtime.image_exists", return_value=False),
            patch("relaylm.container.runtime.pull_image", return_value=0) as pull,
        ):
            assert manager.ensure_image() is False
            pull.assert_called_once()

    def test_raises_on_pull_failure(self, manager: vllm.VLLMManager) -> None:
        with (
            patch("relaylm.container.runtime.image_exists", return_value=False),
            patch("relaylm.container.runtime.pull_image", return_value=1),
        ):
            with pytest.raises(RuntimeError, match="exit code 1"):
                manager.ensure_image()

    def test_passes_progress_callback(self, manager: vllm.VLLMManager) -> None:
        cb = MagicMock()
        with (
            patch("relaylm.container.runtime.image_exists", return_value=False),
            patch("relaylm.container.runtime.pull_image", return_value=0) as pull,
        ):
            manager.ensure_image(on_progress=cb)
        assert pull.call_args.kwargs["progress"] is cb


class TestBuildVllmArgs:
    def test_auto_sizes_for_tight_8gb_card(self, primary_spec: ModelSpec) -> None:
        r = vllm.build_vllm_args([primary_spec], total_vram_gb=8.0, free_vram_gb=6.7)
        # Util scales with free/total, capped at 0.95.
        assert 0.70 <= r.util <= 0.95
        # 0.6B model + 4 GB KV budget = plenty of context.
        assert r.max_model_len > 2048
        assert r.max_num_seqs == 1
        # CUDA graphs on: eager mode cut decode from 117 to 45 tok/s (011 plan).
        assert "--enforce-eager" not in r.args
        # First flag emitted is the model.
        assert r.args[0:2] == ["--model", "Qwen/Qwen3-0.6B"]

    def test_auto_sizes_for_24gb_card(self) -> None:
        big = ModelSpec(name="m", params_b=7.0, hidden_size=4096, num_layers=32)
        r = vllm.build_vllm_args([big], total_vram_gb=24.0, free_vram_gb=22.0)
        # On a 24 GB card we can hit the upper util cap.
        assert r.util >= 0.85
        assert r.max_model_len <= vllm._MAX_MODEL_LEN_CAP

    def test_overrides_take_precedence(self, primary_spec: ModelSpec) -> None:
        r = vllm.build_vllm_args(
            [primary_spec],
            total_vram_gb=8.0,
            free_vram_gb=6.7,
            overrides=vllm.VLLMOverrides(
                gpu_memory_utilization=0.92,
                max_model_len=16384,
                max_num_seqs=4,
            ),
        )
        assert r.util == 0.92
        assert r.max_model_len == 16384
        assert r.max_num_seqs == 4

    def test_caps_max_model_len_at_global_ceiling(
        self, primary_spec: ModelSpec
    ) -> None:
        # Even on a giant card, don't reserve absurd KV space without an override.
        r = vllm.build_vllm_args([primary_spec], total_vram_gb=80.0, free_vram_gb=80.0)
        assert r.max_model_len <= vllm._MAX_MODEL_LEN_CAP

    def test_floors_max_model_len_at_minimum(self) -> None:
        # Massive model on small card → tiny KV budget but never below 512.
        big = ModelSpec(name="m", params_b=14.0, hidden_size=5120, num_layers=40)
        r = vllm.build_vllm_args([big], total_vram_gb=8.0, free_vram_gb=6.0)
        assert r.max_model_len >= 512

    def test_raises_on_empty_specs(self) -> None:
        with pytest.raises(ValueError, match="at least one"):
            vllm.build_vllm_args([], total_vram_gb=8.0, free_vram_gb=6.0)

    def test_util_never_exceeds_free_share(self, primary_spec: ModelSpec) -> None:
        # 24 GB card, 14 GB free: asking for more than 14 GB makes vLLM quit.
        r = vllm.build_vllm_args([primary_spec], total_vram_gb=24.0, free_vram_gb=14.0)
        assert r.util * 24.0 <= 14.0

    def test_emits_single_model_flag(self) -> None:
        a = ModelSpec(name="A", params_b=0.6, hidden_size=1024, num_layers=24)
        b = ModelSpec(name="B", params_b=0.6, hidden_size=1024, num_layers=24)
        r = vllm.build_vllm_args([a, b], total_vram_gb=8.0, free_vram_gb=6.7)
        assert r.args.count("--model") == 1

    @pytest.mark.parametrize(
        ("name", "parser"),
        [
            ("Qwen/Qwen3-0.6B", "hermes"),
            ("meta-llama/Llama-3.2-1B-Instruct", "llama3_json"),
            ("mistralai/Mistral-7B-Instruct-v0.3", "mistral"),
        ],
    )
    def test_enables_tool_calls_for_known_families(
        self, name: str, parser: str
    ) -> None:
        # Without these flags vLLM rejects every coding-agent request.
        spec = ModelSpec(name=name, params_b=0.6, hidden_size=1024, num_layers=24)
        r = vllm.build_vllm_args([spec], total_vram_gb=8.0, free_vram_gb=6.7)
        i = r.args.index("--tool-call-parser")
        assert r.args[i + 1] == parser
        assert "--enable-auto-tool-choice" in r.args

    def test_no_tool_flags_for_unknown_family(self) -> None:
        spec = ModelSpec(
            name="google/gemma-3-1b-it", params_b=1.0, hidden_size=1152, num_layers=26
        )
        r = vllm.build_vllm_args([spec], total_vram_gb=8.0, free_vram_gb=6.7)
        assert "--enable-auto-tool-choice" not in r.args


def test_tool_flags_change_signature() -> None:
    # Containers started before tool support must be recreated, not reused.
    m = vllm.VLLMManager(runtime="docker")
    qwen = ModelSpec(
        name="Qwen/Qwen3-0.6B", params_b=0.6, hidden_size=1024, num_layers=28
    )
    before = vllm.compute_config_signature(
        model_names=[qwen.name],
        gpu=True,
        port=m.port,
        image=m.image,
        extra_args=[],
    )
    assert m._signature([qwen], True, None) != before


class TestStartContainer:
    def test_returns_id_and_resolved_on_success(
        self, manager: vllm.VLLMManager, primary_spec: ModelSpec
    ) -> None:
        result = MagicMock(returncode=0, stdout="cid-123\n", stderr="")
        with patch.object(vllm, "run_container", return_value=result):
            cid, resolved = manager.start_container([primary_spec], **_hw_inputs())
        assert cid == "cid-123"
        assert resolved.max_model_len > 0

    def test_raises_with_stderr_on_failure(
        self, manager: vllm.VLLMManager, primary_spec: ModelSpec
    ) -> None:
        result = MagicMock(returncode=1, stdout="", stderr="boom")
        with patch.object(vllm, "run_container", return_value=result):
            with pytest.raises(RuntimeError, match="boom"):
                manager.start_container([primary_spec], **_hw_inputs())

    def test_passes_hf_token_to_container_env(
        self, manager: vllm.VLLMManager, primary_spec: ModelSpec
    ) -> None:
        result = MagicMock(returncode=0, stdout="cid\n", stderr="")
        with patch.object(vllm, "run_container", return_value=result) as rc:
            manager.start_container(
                [primary_spec], hf_token="hf_secret", **_hw_inputs()
            )
        assert rc.call_args.kwargs["env"]["HF_TOKEN"] == "hf_secret"

    def test_no_hf_token_when_omitted(
        self, manager: vllm.VLLMManager, primary_spec: ModelSpec
    ) -> None:
        result = MagicMock(returncode=0, stdout="cid\n", stderr="")
        with patch.object(vllm, "run_container", return_value=result) as rc:
            manager.start_container([primary_spec], **_hw_inputs())
        assert "HF_TOKEN" not in rc.call_args.kwargs["env"]

    def test_attaches_management_labels(
        self, manager: vllm.VLLMManager, primary_spec: ModelSpec
    ) -> None:
        result = MagicMock(returncode=0, stdout="cid\n", stderr="")
        with patch.object(vllm, "run_container", return_value=result) as rc:
            manager.start_container([primary_spec], gpu=True, **_hw_inputs())
        labels = rc.call_args.kwargs["labels"]
        assert labels[vllm.MANAGED_LABEL] == "true"
        assert len(labels[vllm.CONFIG_LABEL]) == 12

    def test_signature_changes_when_override_changes(
        self, manager: vllm.VLLMManager, primary_spec: ModelSpec
    ) -> None:
        result = MagicMock(returncode=0, stdout="cid\n", stderr="")
        with patch.object(vllm, "run_container", return_value=result) as rc:
            manager.start_container([primary_spec], **_hw_inputs())
            sig_default = rc.call_args.kwargs["labels"][vllm.CONFIG_LABEL]
            manager.start_container(
                [primary_spec],
                overrides=vllm.VLLMOverrides(max_model_len=2048),
                **_hw_inputs(),
            )
            sig_override = rc.call_args.kwargs["labels"][vllm.CONFIG_LABEL]
        assert sig_default != sig_override


class TestComputeConfigSignature:
    def _sig(self, **overrides: object) -> str:
        kwargs: dict[str, object] = {
            "model_names": ["a"],
            "gpu": False,
            "port": 8000,
            "image": "img:latest",
            "extra_args": ["--enforce-eager"],
        }
        kwargs.update(overrides)
        return vllm.compute_config_signature(**kwargs)  # type: ignore[arg-type]

    def test_deterministic(self) -> None:
        assert self._sig() == self._sig()

    def test_model_order_does_not_change_signature(self) -> None:
        assert self._sig(model_names=["a", "b"]) == self._sig(model_names=["b", "a"])

    def test_extra_args_order_does_not_change_signature(self) -> None:
        assert self._sig(extra_args=["--x", "--y"]) == self._sig(
            extra_args=["--y", "--x"]
        )

    def test_model_swap_changes_signature(self) -> None:
        assert self._sig(model_names=["a"]) != self._sig(model_names=["b"])

    def test_gpu_toggle_changes_signature(self) -> None:
        assert self._sig(gpu=False) != self._sig(gpu=True)

    def test_port_change_changes_signature(self) -> None:
        assert self._sig(port=8000) != self._sig(port=8080)

    def test_extra_arg_change_changes_signature(self) -> None:
        assert self._sig(extra_args=["--a"]) != self._sig(extra_args=["--b"])

    def test_signature_excludes_hf_token(self) -> None:
        with pytest.raises(TypeError):
            vllm.compute_config_signature(  # type: ignore[call-arg]
                model_names=["a"],
                gpu=False,
                port=8000,
                image="img",
                extra_args=[],
                hf_token="hf_secret",
            )


class TestFindExisting:
    def test_returns_parsed_managed_containers(self, manager: vllm.VLLMManager) -> None:
        with patch.object(
            vllm,
            "list_managed_containers",
            return_value=[("id1", "running", "sigA"), ("id2", "exited", "sigB")],
        ):
            result = manager.find_existing()
        assert result == [
            vllm.ManagedContainer(id="id1", status="running", signature="sigA"),
            vllm.ManagedContainer(id="id2", status="exited", signature="sigB"),
        ]


class TestReconcile:
    def _patches(
        self,
        manager: vllm.VLLMManager,
        existing: list[tuple[str, str, str]],
    ) -> tuple[MagicMock, MagicMock, MagicMock]:
        list_p = patch.object(vllm, "list_managed_containers", return_value=existing)
        list_p.start()
        start_p = patch.object(
            manager,
            "start_container",
            return_value=(
                "new-id",
                vllm.ResolvedVLLMArgs(
                    args=[],
                    util=0.8,
                    max_model_len=4096,
                    max_num_seqs=1,
                    weights_gb=1.2,
                    overhead_gb=0.7,
                    kv_budget_gb=4.0,
                ),
            ),
        )
        start_mock = start_p.start()
        ensure_p = patch.object(manager, "ensure_image", return_value=True)
        ensure_mock = ensure_p.start()
        shutdown_p = patch.object(manager, "shutdown")
        shutdown_mock = shutdown_p.start()
        return start_mock, ensure_mock, shutdown_mock

    def _matching_sig(self, manager: vllm.VLLMManager, primary: ModelSpec) -> str:
        # Compute the same signature reconcile will produce.
        return manager._signature([primary], False, None)

    def test_no_existing_creates_new(
        self, manager: vllm.VLLMManager, primary_spec: ModelSpec
    ) -> None:
        start, ensure, shutdown = self._patches(manager, [])
        try:
            cid, reused, _ = manager.reconcile(
                [primary_spec], assume_yes=True, **_reconcile_inputs()
            )
        finally:
            patch.stopall()
        assert (cid, reused) == ("new-id", False)
        ensure.assert_called_once()
        start.assert_called_once()
        shutdown.assert_not_called()

    def test_running_matching_signature_is_reused(
        self, manager: vllm.VLLMManager, primary_spec: ModelSpec
    ) -> None:
        sig = self._matching_sig(manager, primary_spec)
        start, ensure, shutdown = self._patches(
            manager, [("running-id", "running", sig)]
        )
        try:
            cid, reused, _ = manager.reconcile(
                [primary_spec], assume_yes=True, **_reconcile_inputs()
            )
        finally:
            patch.stopall()
        assert (cid, reused) == ("running-id", True)
        ensure.assert_not_called()
        start.assert_not_called()
        shutdown.assert_not_called()

    def test_running_mismatch_with_yes_recreates(
        self, manager: vllm.VLLMManager, primary_spec: ModelSpec
    ) -> None:
        start, ensure, shutdown = self._patches(
            manager, [("old-id", "running", "wrong-sig")]
        )
        try:
            cid, reused, _ = manager.reconcile(
                [primary_spec], assume_yes=True, **_reconcile_inputs()
            )
        finally:
            patch.stopall()
        assert (cid, reused) == ("new-id", False)
        shutdown.assert_called_once_with("old-id")
        ensure.assert_called_once()
        start.assert_called_once()

    def test_running_mismatch_declined_raises(
        self, manager: vllm.VLLMManager, primary_spec: ModelSpec
    ) -> None:
        start, ensure, shutdown = self._patches(
            manager, [("old-id", "running", "wrong-sig")]
        )
        try:
            with pytest.raises(RuntimeError, match="confirmation"):
                manager.reconcile(
                    [primary_spec],
                    assume_yes=False,
                    confirm=lambda _: False,
                    **_reconcile_inputs(),
                )
        finally:
            patch.stopall()
        shutdown.assert_not_called()
        start.assert_not_called()
        ensure.assert_not_called()

    def test_exited_container_is_cleaned_up_then_recreated(
        self, manager: vllm.VLLMManager, primary_spec: ModelSpec
    ) -> None:
        sig = self._matching_sig(manager, primary_spec)
        start, ensure, shutdown = self._patches(manager, [("dead-id", "exited", sig)])
        try:
            cid, reused, _ = manager.reconcile(
                [primary_spec], assume_yes=True, **_reconcile_inputs()
            )
        finally:
            patch.stopall()
        assert (cid, reused) == ("new-id", False)
        shutdown.assert_called_once_with("dead-id")
        ensure.assert_called_once()
        start.assert_called_once()

    def test_multiple_managed_keeps_matching_running_cleans_rest(
        self, manager: vllm.VLLMManager, primary_spec: ModelSpec
    ) -> None:
        sig = self._matching_sig(manager, primary_spec)
        start, ensure, shutdown = self._patches(
            manager,
            [
                ("keep", "running", sig),
                ("stale-exit", "exited", "other"),
                ("stale-run", "running", "other"),
            ],
        )
        try:
            cid, reused, _ = manager.reconcile(
                [primary_spec], assume_yes=True, **_reconcile_inputs()
            )
        finally:
            patch.stopall()
        assert (cid, reused) == ("keep", True)
        ensure.assert_not_called()
        start.assert_not_called()
        shutdown_ids = sorted(c.args[0] for c in shutdown.call_args_list)
        assert shutdown_ids == ["stale-exit", "stale-run"]

    def test_reuse_ignores_free_vram_drop(
        self, manager: vllm.VLLMManager, primary_spec: ModelSpec
    ) -> None:
        # Our running container holds the VRAM, so free memory is now tiny.
        # That must not make the healthy container look stale.
        sig = self._matching_sig(manager, primary_spec)
        start, ensure, shutdown = self._patches(manager, [("run", "running", sig)])
        measure = MagicMock(return_value=0.5)
        try:
            cid, reused, resolved = manager.reconcile(
                [primary_spec], assume_yes=True, total_vram_gb=8.0, free_vram_gb=measure
            )
        finally:
            patch.stopall()
        assert (cid, reused, resolved) == ("run", True, None)
        measure.assert_not_called()

    def test_measures_free_vram_after_shutdown(
        self, manager: vllm.VLLMManager, primary_spec: ModelSpec
    ) -> None:
        order: list[str] = []
        start, ensure, shutdown = self._patches(manager, [("old", "running", "x")])
        shutdown.side_effect = lambda _id: order.append("shutdown")

        def measure() -> float:
            order.append("measure")
            return 6.7

        try:
            manager.reconcile(
                [primary_spec], assume_yes=True, total_vram_gb=8.0, free_vram_gb=measure
            )
        finally:
            patch.stopall()
        assert order == ["shutdown", "measure"]
        assert start.call_args.kwargs["free_vram_gb"] == 6.7


class TestPort:
    def test_custom_port_used_for_publish_and_endpoint(
        self, primary_spec: ModelSpec
    ) -> None:
        m = vllm.VLLMManager(runtime="docker", port=9000)
        result = MagicMock(returncode=0, stdout="cid\n", stderr="")
        with patch.object(vllm, "run_container", return_value=result) as rc:
            m.start_container([primary_spec], **_hw_inputs())
        assert rc.call_args.kwargs["ports"] == {9000: vllm.CONTAINER_PORT}
        assert m.endpoint_url == "http://127.0.0.1:9000/v1"


class TestWaitUntilReady:
    def test_returns_true_on_200(self, manager: vllm.VLLMManager) -> None:
        resp = MagicMock(status=200)
        resp.__enter__ = lambda self: self
        resp.__exit__ = lambda *_: False
        with patch("urllib.request.urlopen", return_value=resp):
            assert manager.wait_until_ready(timeout=5, poll_interval=0.01) is True

    def test_returns_false_after_deadline(self, manager: vllm.VLLMManager) -> None:
        clock = {"t": 0.0}

        def fake_monotonic() -> float:
            clock["t"] += 2.0
            return clock["t"]

        with (
            patch(
                "urllib.request.urlopen",
                side_effect=urllib.error.URLError("nope"),
            ),
            patch("time.monotonic", side_effect=fake_monotonic),
            patch("time.sleep"),
        ):
            assert manager.wait_until_ready(timeout=5, poll_interval=0.01) is False

    def test_retries_on_connection_error(self, manager: vllm.VLLMManager) -> None:
        ready = MagicMock(status=200)
        ready.__enter__ = lambda self: self
        ready.__exit__ = lambda *_: False
        call_count = {"n": 0}

        def fake_urlopen(*_a: object, **_k: object) -> MagicMock:
            call_count["n"] += 1
            if call_count["n"] < 3:
                raise ConnectionError("not yet")
            return ready

        with (
            patch("urllib.request.urlopen", side_effect=fake_urlopen),
            patch("time.sleep"),
        ):
            assert manager.wait_until_ready(timeout=60, poll_interval=0.01) is True
        assert call_count["n"] == 3

    def test_on_tick_receives_elapsed_and_log_line(
        self, manager: vllm.VLLMManager
    ) -> None:
        ready = MagicMock(status=200)
        ready.__enter__ = lambda self: self
        ready.__exit__ = lambda *_: False
        urlopen_calls = {"n": 0}

        def fake_urlopen(*_a: object, **_k: object) -> MagicMock:
            urlopen_calls["n"] += 1
            if urlopen_calls["n"] < 3:
                raise urllib.error.URLError("not yet")
            return ready

        ticks: list[tuple[float, str | None]] = []
        log_lines = iter(["Loading config", "Loading model weights"])

        with (
            patch("urllib.request.urlopen", side_effect=fake_urlopen),
            patch.object(
                vllm, "tail_logs", side_effect=lambda *_a, **_k: next(log_lines)
            ),
            patch.object(vllm, "container_status", return_value="running"),
            patch("time.sleep"),
        ):
            ok = manager.wait_until_ready(
                timeout=60,
                poll_interval=0.01,
                container_id="cid",
                on_tick=lambda e, log: ticks.append((e, log)),
            )

        assert ok is True
        assert len(ticks) == 2
        assert ticks[0][1] == "Loading config"
        assert ticks[1][1] == "Loading model weights"

    def test_returns_false_fast_when_container_exited(
        self, manager: vllm.VLLMManager
    ) -> None:
        with (
            patch(
                "urllib.request.urlopen",
                side_effect=urllib.error.URLError("nope"),
            ),
            patch.object(vllm, "tail_logs", return_value="boom"),
            patch.object(vllm, "container_status", return_value="exited") as status,
            patch("time.sleep"),
        ):
            ok = manager.wait_until_ready(
                timeout=600, poll_interval=0.01, container_id="cid"
            )

        assert ok is False
        assert status.call_count == 1

    def test_status_check_is_throttled(self, manager: vllm.VLLMManager) -> None:
        urlopen_calls = {"n": 0}

        def fake_urlopen(*_a: object, **_k: object) -> MagicMock:
            urlopen_calls["n"] += 1
            if urlopen_calls["n"] < 7:
                raise urllib.error.URLError("not yet")
            ok = MagicMock(status=200)
            ok.__enter__ = lambda self: self
            ok.__exit__ = lambda *_: False
            return ok

        with (
            patch("urllib.request.urlopen", side_effect=fake_urlopen),
            patch.object(vllm, "tail_logs", return_value=""),
            patch.object(vllm, "container_status", return_value="running") as status,
            patch("time.sleep"),
        ):
            ok = manager.wait_until_ready(
                timeout=60, poll_interval=0.001, container_id="cid"
            )

        assert ok is True
        assert status.call_count == 2


class TestExplainStartupFailure:
    # Snippets captured from vllm/vllm-openai v0.34 containers that died on startup.
    GATED = (
        "OSError: You are trying to access a gated repo.\n"
        "Make sure to have access to it at https://huggingface.co/m/x.\n"
        "401 Client Error.\n"
    )
    KV_CACHE = (
        "ValueError: To serve at least one request with the model's max seq len "
        "(40960), (4.38 GiB KV cache is needed, which is larger than the "
        "available KV cache memory (3.55 GiB).\n"
        "RuntimeError: Engine core initialization failed.\n"
    )
    PROFILING = (
        "AssertionError: Error in memory profiling. Initial free memory 5.34 GiB, "
        "current free memory 5.52 GiB.\n"
    )

    def test_gated_repo(self) -> None:
        msg = vllm.explain_startup_failure(self.GATED, "m/x", has_token=False)
        assert "accept the license" in msg and "HF_TOKEN" in msg

    @pytest.mark.parametrize("logs", [KV_CACHE, PROFILING])
    def test_out_of_gpu_memory(self, logs: str) -> None:
        msg = vllm.explain_startup_failure(logs, "m/x", has_token=True)
        assert "GPU memory" in msg and "--models" in msg

    def test_unknown_error_shows_last_ten_lines(self) -> None:
        logs = "\n".join(f"line {i}" for i in range(30)) + "\n\n"
        msg = vllm.explain_startup_failure(logs, "m/x", has_token=True)
        assert "line 29" in msg and "line 20" in msg and "line 19" not in msg

    def test_no_logs(self) -> None:
        assert "no logs" in vllm.explain_startup_failure("", "m/x", has_token=True)


QWEN4B = find_spec("Qwen/Qwen3-4B")


class TestLlamaCpp:
    def test_args_on_cpu(self) -> None:
        assert QWEN4B is not None
        r = vllm.build_llamacpp_args([QWEN4B], gpu=False)
        a = r.args
        assert a[a.index("--hf-repo") + 1] == "Qwen/Qwen3-4B-GGUF"
        assert a[a.index("--hf-file") + 1] == "Qwen3-4B-Q4_K_M.gguf"
        assert a[a.index("-c") + 1] == "16384"
        assert a[a.index("--port") + 1] == str(vllm.CONTAINER_PORT)
        assert "--jinja" in a and "-ngl" not in a
        assert a[a.index("-ctk") + 1] == a[a.index("-ctv") + 1] == "q8_0"
        assert r.max_model_len == 16384
        # 2.5 GB on Hugging Face is 2.33 GiB.
        assert r.weights_gb == pytest.approx(2.33, abs=0.01)

    def test_args_on_gpu_and_context_override(self) -> None:
        assert QWEN4B is not None
        r = vllm.build_llamacpp_args(
            [QWEN4B], gpu=True, overrides=vllm.VLLMOverrides(max_model_len=8192)
        )
        assert r.args[r.args.index("-ngl") + 1] == "999"
        assert r.args[r.args.index("-c") + 1] == "8192"

    # FS-013.6.4
    def test_args_of_the_settings_optimize_tries(self) -> None:
        assert QWEN4B is not None

        def args(gpu: bool = True, **settings: Any) -> list[str]:
            given = vllm.VLLMOverrides(**settings)
            return vllm.build_llamacpp_args([QWEN4B], gpu=gpu, overrides=given).args

        plain = args()
        assert "-ub" not in plain
        assert args(ubatch=2048) == [*plain[:-2], "-ub", "2048", *plain[-2:]]
        assert args(threads=8) == [*plain[:-2], "-t", "8", *plain[-2:]]
        f16 = args(kv_cache="f16")
        assert f16[f16.index("-ctk") + 1] == f16[f16.index("-ctv") + 1] == "f16"
        # Without -ngl, llama.cpp's own --fit applies.
        assert args(placed=True) == plain[:-2]

    # FS-013.6.4
    def test_only_a_set_setting_changes_the_signature(self) -> None:
        assert QWEN4B is not None
        m = vllm.VLLMManager(runtime="docker", backend="llamacpp")

        def signature(**settings: Any) -> str:
            return m._signature([QWEN4B], True, vllm.VLLMOverrides(**settings))

        plain = m._signature([QWEN4B], True, None)
        assert signature() == plain
        given = [
            signature(**s)
            for s in (
                {"ubatch": 2048},
                {"kv_cache": "f16"},
                {"placed": True},
                {"threads": 8},
            )
        ]
        assert len({plain, *given}) == 5

    def test_rejects_model_without_gguf(self, primary_spec: ModelSpec) -> None:
        with pytest.raises(ValueError):
            vllm.build_llamacpp_args([primary_spec], gpu=False)

    @pytest.mark.parametrize(
        ("gpu", "image"),
        [(False, vllm.LLAMACPP_IMAGE), (True, vllm.LLAMACPP_CUDA_IMAGE)],
    )
    def test_start_container(self, gpu: bool, image: str) -> None:
        mgr = vllm.VLLMManager(runtime="docker", backend="llamacpp", gpu=gpu)
        assert mgr.label == "llama.cpp"
        result = MagicMock(returncode=0, stdout="cid\n", stderr="")
        with patch.object(vllm, "run_container", return_value=result) as rc:
            mgr.start_container([QWEN4B], gpu=gpu, **_hw_inputs())  # type: ignore[list-item]
        kw = rc.call_args.kwargs
        assert kw["image"] == image and kw["gpu"] is gpu
        assert kw["env"]["LLAMA_CACHE"].startswith("/hf")
        assert kw["env"]["LLAMA_ARG_REASONING"] == "off"
        assert ("CUDA_VISIBLE_DEVICES" in kw["env"]) is gpu
        assert "--hf-repo" in kw["extra_args"]

    def test_signature_differs_from_vllm(self) -> None:
        assert QWEN4B is not None
        llama = vllm.VLLMManager(runtime="docker", backend="llamacpp", gpu=True)
        v = vllm.VLLMManager(runtime="docker")
        assert llama._signature([QWEN4B], True, None) != v._signature(
            [QWEN4B], True, None
        )


def test_starts_on_router_network(
    manager: vllm.VLLMManager, primary_spec: ModelSpec
) -> None:
    result = MagicMock(returncode=0, stdout="cid\n", stderr="")
    with patch.object(vllm, "run_container", return_value=result) as rc:
        manager.start_container([primary_spec], **_hw_inputs())
    assert rc.call_args.kwargs["network"] == vllm.NETWORK
    assert rc.call_args.kwargs["network_alias"] == vllm.VLLM_ALIAS


class TestHeldMemory:
    def _held(
        self, rows: list[tuple[str, str, str]], args: list[str], total: float = 8.0
    ) -> float | None:
        m = vllm.VLLMManager(runtime="docker")
        assert QWEN4B is not None
        with (
            patch.object(vllm, "list_managed_containers", return_value=rows),
            patch.object(vllm, "container_args", return_value=args),
        ):
            return m.held_memory_gb(QWEN4B, total)

    def test_vllm_share_of_vram(self) -> None:
        args = ["--model", "Qwen/Qwen3-4B", "--gpu-memory-utilization", "0.5"]
        assert self._held([("id1", "running", "sig")], args, total=24.0) == 12.0

    def test_llamacpp_estimate_at_container_context(self) -> None:
        assert QWEN4B is not None
        args = vllm.build_llamacpp_args([QWEN4B], gpu=True).args
        held = self._held([("id1", "running", "sig")], args)
        assert held == pytest.approx(QWEN4B.gguf_runtime_gb(16384))

    def test_none_when_only_exited(self) -> None:
        args = ["--gpu-memory-utilization", "0.5"]
        assert self._held([("id1", "exited", "sig")], args) is None

    def test_none_when_args_unreadable(self) -> None:
        assert self._held([("id1", "running", "sig")], []) is None
        bad = ["--gpu-memory-utilization", "lots"]
        assert self._held([("id1", "running", "sig")], bad) is None


def test_llamacpp_signature_covers_reasoning_env() -> None:
    # Containers started before LLAMA_ARG_REASONING=off must be replaced.
    mgr = vllm.VLLMManager(runtime="docker", backend="llamacpp", gpu=True)
    assert QWEN4B is not None
    assert "LLAMA_ARG_REASONING=off" in mgr._backend_args([QWEN4B], True)


class TestRunningContext:
    def _ctx(self, rows: list[tuple[str, str, str]], args: list[str]) -> int | None:
        with (
            patch.object(vllm, "list_managed_containers", return_value=rows),
            patch.object(vllm, "container_args", return_value=args),
        ):
            return vllm.running_context("docker")

    def test_llamacpp_and_vllm_flags(self) -> None:
        running = [("id", "running", "sig")]
        assert self._ctx(running, ["--hf-file", "f", "-c", "32768"]) == 32768
        assert self._ctx(running, ["--model", "m", "--max-model-len", "9000"]) == 9000

    def test_none_when_not_running_or_unreadable(self) -> None:
        assert self._ctx([("id", "exited", "sig")], ["-c", "16384"]) is None
        assert self._ctx([("id", "running", "sig")], ["-c"]) is None
        assert self._ctx([("id", "running", "sig")], []) is None


class TestTeamArgs:
    SPEC = ModelSpec(
        name="Qwen/Qwen3-32B",
        params_b=32.8,
        hidden_size=5120,
        num_layers=64,
        kv_dim=1024,
    )

    def _team(self, **kw: object) -> vllm.ResolvedVLLMArgs:
        overrides = vllm.VLLMOverrides(team=True, tensor_parallel_size=4, **kw)  # type: ignore[arg-type]
        return vllm.build_vllm_args(
            [self.SPEC], total_vram_gb=80.0, free_vram_gb=79.0, overrides=overrides
        )

    def test_tensor_parallel_and_cuda_graphs(self) -> None:
        r = self._team()
        i = r.args.index("--tensor-parallel-size")
        assert r.args[i + 1] == "4"
        assert "--enforce-eager" not in r.args
        # Fixed share, so re-runs while vLLM holds the GPU render the same args.
        assert r.util == 0.90

    def test_batch_sized_from_kv_cache(self) -> None:
        r = self._team()
        # 4 × 72 GB budget - 65.6 GB weights leaves room for many 8k contexts.
        assert 8 < r.max_num_seqs <= 256

    def test_tiny_kv_budget_still_batches(self) -> None:
        r = vllm.build_vllm_args(
            [self.SPEC],
            total_vram_gb=80.0,
            free_vram_gb=79.0,
            overrides=vllm.VLLMOverrides(team=True),
        )
        assert r.max_num_seqs == 8

    def test_override_wins(self) -> None:
        assert self._team(max_num_seqs=3).max_num_seqs == 3

    def test_team_changes_signature_single_user_does_not(self) -> None:
        m = vllm.VLLMManager(runtime="docker")
        spec = [self.SPEC]
        assert m._signature(spec, True, None) == m._signature(
            spec, True, vllm.VLLMOverrides()
        )
        assert m._signature(spec, True, None) != m._signature(
            spec, True, vllm.VLLMOverrides(team=True)
        )


def test_a_failed_download_keeps_the_old_server() -> None:
    manager = vllm.VLLMManager(runtime="docker")
    old = vllm.ManagedContainer("old", "running", "other")
    with (
        patch.object(manager, "find_existing", return_value=[old]),
        patch.object(manager, "shutdown") as shutdown,
        patch.object(manager, "ensure_image", side_effect=RuntimeError("offline")),
        pytest.raises(RuntimeError, match="offline"),
    ):
        manager.reconcile([REGISTRY[0]], assume_yes=True, **_reconcile_inputs())
    shutdown.assert_not_called()


# FS-013.6.10
def test_a_checked_file_is_passed_by_path() -> None:
    from relaylm.container.vllm import VLLMOverrides, build_llamacpp_args
    from relaylm.models.registry import find

    spec = find("Qwen/Qwen3-4B")
    assert spec is not None
    overrides = VLLMOverrides(model_file="llama.cpp/a/b.gguf")
    args = build_llamacpp_args([spec], gpu=True, overrides=overrides, cache="/c").args
    assert args[:4] == ["-m", "/c/llama.cpp/a/b.gguf", "--alias", "Qwen/Qwen3-4B-GGUF"]
    assert "--hf-repo" not in args  # llama.cpp must not download it again

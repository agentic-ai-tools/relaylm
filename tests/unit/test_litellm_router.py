import json
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
import yaml

from relaylm.providers.keychain import store_key
from relaylm.router import litellm
from relaylm.router.policy import (
    DEFAULT_COMPLEX_KEYWORDS,
    complex_keywords,
    local_tiers,
    resolve_local_tiers,
    speed_tiers,
)


def _auto(cfg: dict) -> dict:
    auto = next(m for m in cfg["model_list"] if m["model_name"] == litellm.AUTO_MODEL)
    return auto["litellm_params"]


def _tiers(cfg: dict) -> dict:
    return _auto(cfg)["complexity_router_config"]["tiers"]


class TestBuildConfig:
    def test_no_provider_routes_everything_local(self) -> None:
        cfg = litellm.build_litellm_config("Qwen/Qwen3-8B", {}, ["local"])
        assert set(_tiers(cfg).values()) == {"local"}
        local = cfg["model_list"][0]["litellm_params"]
        assert local["model"] == "hosted_vllm/Qwen/Qwen3-8B"
        assert local["api_base"] == "http://relaylm-vllm:8000/v1"

    def test_hard_tiers_go_to_first_cloud_provider_in_order(self) -> None:
        providers = {
            "openai": {"base_url": "https://api.openai.com/v1"},
            "anthropic": {"base_url": "https://api.anthropic.com/v1"},
        }
        cfg = litellm.build_litellm_config(
            "m", providers, ["local", "anthropic", "openai"]
        )
        tiers = _tiers(cfg)
        assert tiers["SIMPLE"] == tiers["MEDIUM"] == "local"
        assert tiers["COMPLEX"] == tiers["REASONING"] == "anthropic"
        names = [m["model_name"] for m in cfg["model_list"]]
        assert names == ["local", "anthropic", "openai", "relaylm-auto"]

    def test_anthropic_messages_use_chat_completions(self) -> None:
        cfg = litellm.build_litellm_config("m", {}, [])
        assert cfg["litellm_settings"] == {
            "use_chat_completions_url_for_anthropic_messages": True
        }

    def test_default_base_url_omitted_custom_kept(self) -> None:
        providers = {
            "anthropic": {"base_url": "https://api.anthropic.com/v1"},
            "openai": {"base_url": "https://proxy.example/v1", "model": "gpt-x"},
        }
        cfg = litellm.build_litellm_config("m", providers, [])
        by_name = {m["model_name"]: m["litellm_params"] for m in cfg["model_list"]}
        assert "api_base" not in by_name["anthropic"]
        assert by_name["anthropic"]["model"] == "anthropic/claude-sonnet-5-5"
        assert by_name["anthropic"]["api_key"] == "os.environ/ANTHROPIC_API_KEY"
        assert by_name["openai"]["api_base"] == "https://proxy.example/v1"
        assert by_name["openai"]["model"] == "openai/gpt-x"


class TestRouterInputs:
    def test_skips_providers_without_key_and_never_writes_key(self) -> None:
        store_key("relaylm-anthropic", "sk-ant-secret")
        config = {
            "providers": {
                "anthropic": {"enabled": True, "keychain_service": "relaylm-anthropic"},
                "openai": {"enabled": True, "keychain_service": "relaylm-nokey"},
            },
            "fallback": {"order": ["local", "openai", "anthropic"]},
        }
        cfg, env = litellm.router_inputs("m", config)
        assert env["ANTHROPIC_API_KEY"] == "sk-ant-secret"
        assert "OPENAI_API_KEY" not in env
        assert _tiers(cfg)["COMPLEX"] == "anthropic"
        dumped = yaml.safe_dump(cfg)
        assert "sk-ant-secret" not in dumped
        assert env["LITELLM_MASTER_KEY"] not in dumped

    def test_router_requires_stable_master_key(self) -> None:
        cfg, env = litellm.router_inputs("m", {})
        key = env["LITELLM_MASTER_KEY"]
        assert key.startswith("sk-") and len(key) > 20
        assert litellm.master_key() == key
        assert cfg["general_settings"]["master_key"] == (
            "os.environ/LITELLM_MASTER_KEY"
        )


class TestSignature:
    def test_changes_with_config_not_with_keys(self) -> None:
        a = litellm.config_signature("x", "img", 4000)
        assert a == litellm.config_signature("x", "img", 4000)
        assert a != litellm.config_signature("y", "img", 4000)
        assert a != litellm.config_signature("x", "img", 4001)


@pytest.fixture
def mgr() -> litellm.LiteLLMManager:
    return litellm.LiteLLMManager("docker")


def _sig(cfg: dict) -> str:
    text = yaml.safe_dump(cfg, sort_keys=True)
    return litellm.config_signature(text, litellm.ROUTER_IMAGE, 4000)


class TestReconcile:
    CFG = {"model_list": []}

    def test_reuses_running_match_and_removes_others(
        self, mgr: litellm.LiteLLMManager
    ) -> None:
        rows = [("old", "exited", "zzz"), ("cur", "running", _sig(self.CFG))]
        with (
            patch.object(litellm, "list_managed_containers", return_value=rows),
            patch.object(litellm, "remove_container") as rm,
            patch.object(litellm, "run_container") as run,
        ):
            assert mgr.reconcile(self.CFG, {}) == ("cur", True)
        rm.assert_called_once_with("docker", "old")
        run.assert_not_called()

    def test_recreates_on_mismatch_on_network_with_key_env(
        self, mgr: litellm.LiteLLMManager
    ) -> None:
        done = MagicMock(returncode=0, stdout="new\n", stderr="")
        with (
            patch.object(
                litellm,
                "list_managed_containers",
                return_value=[("cur", "running", "stale")],
            ) as ls,
            patch.object(litellm, "remove_container") as rm,
            patch.object(litellm, "ensure_network") as net,
            patch("relaylm.container.runtime.image_exists", return_value=True),
            patch.object(litellm, "run_container", return_value=done) as run,
        ):
            assert mgr.reconcile(self.CFG, {"OPENAI_API_KEY": "k"}) == ("new", False)
        assert ls.call_args.kwargs["label"] == "relaylm.managed=router"
        rm.assert_called_once_with("docker", "cur")
        net.assert_called_once_with("docker", "relaylm")
        kw = run.call_args.kwargs
        assert kw["network"] == "relaylm"
        assert kw["env"] == {"OPENAI_API_KEY": "k"}
        assert kw["ports"] == {4000: 4000}
        assert kw["labels"]["relaylm.managed"] == "router"
        assert litellm.CONFIG_FILE.read_text() == yaml.safe_dump(
            self.CFG, sort_keys=True
        )

    def test_start_failure_raises(self, mgr: litellm.LiteLLMManager) -> None:
        done = MagicMock(returncode=1, stdout="", stderr="port in use")
        with (
            patch.object(litellm, "list_managed_containers", return_value=[]),
            patch.object(litellm, "ensure_network"),
            patch("relaylm.container.runtime.image_exists", return_value=True),
            patch.object(litellm, "run_container", return_value=done),
        ):
            with pytest.raises(RuntimeError, match="port in use"):
                mgr.reconcile(self.CFG, {})


class TestRoutingPolicy:
    CLOUD = {"openai": {"base_url": "https://api.openai.com/v1"}}

    def _rules(self, cfg: dict) -> list | None:
        auto = cfg["model_list"][-1]["litellm_params"]["complexity_router_config"]
        return auto.get("keyword_tier_rules")

    def test_defaults_apply_when_unset(self) -> None:
        keywords = complex_keywords({})
        assert "refactor" in keywords
        cfg = litellm.build_litellm_config("m", self.CLOUD, [], keywords)
        assert self._rules(cfg) == [{"tier": "COMPLEX", "keywords": keywords}]

    def test_user_list_replaces_defaults(self) -> None:
        config = {"routing": {"complex_keywords": [" banana ", "", "kiwi"]}}
        assert complex_keywords(config) == ["banana", "kiwi"]

    def test_empty_list_disables_rule(self) -> None:
        keywords = complex_keywords({"routing": {"complex_keywords": []}})
        assert keywords == []
        cfg = litellm.build_litellm_config("m", self.CLOUD, [], keywords)
        assert self._rules(cfg) is None

    def test_no_rule_without_cloud_provider(self) -> None:
        cfg = litellm.build_litellm_config("m", {}, [], ["refactor"])
        assert self._rules(cfg) is None

    def test_bad_type_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="routing.complex_keywords"):
            complex_keywords({"routing": {"complex_keywords": "refactor"}})

    def test_router_inputs_reads_user_keywords(self) -> None:
        store_key("relaylm-openai", "sk-o")
        config = {
            "providers": {
                "openai": {"enabled": True, "keychain_service": "relaylm-openai"}
            },
            "routing": {"complex_keywords": ["banana"]},
        }
        # 14B on a GPU: COMPLEX is the lowest cloud tier (FS-001.3.5).
        cfg, _ = litellm.router_inputs("Qwen/Qwen3-14B", config)
        assert self._rules(cfg) == [{"tier": "COMPLEX", "keywords": ["banana"]}]


FIXTURES = Path(__file__).parent / "fixtures"
ANTHROPIC = {"anthropic": {}}
ALL_TIERS = ["SIMPLE", "MEDIUM", "COMPLEX", "REASONING"]


class TestFS001CapabilityTiers:
    """FS-001 Capability-based router tiers, acceptance criteria 6.1-6.9."""

    def test_fs001_6_1_local_tiers_by_size_and_device(self) -> None:
        # FS-001.6.1 (verifies FS-001.3.1): split from model size and device.
        assert local_tiers(32.8, True) == ["SIMPLE", "MEDIUM", "COMPLEX"]
        assert local_tiers(14.8, True) == ["SIMPLE", "MEDIUM"]
        assert local_tiers(8.2, True) == ["SIMPLE"]
        assert local_tiers(32.8, False) == ["SIMPLE"]
        for size, gpu in [(32.8, True), (14.8, True), (8.2, True), (32.8, False)]:
            assert "REASONING" not in local_tiers(size, gpu)

    @pytest.mark.parametrize("size, gpu", [(32.8, True), (1.0, False)])
    def test_fs001_6_2_override_normalised(self, size: float, gpu: bool) -> None:
        # FS-001.6.2 (verifies FS-001.3.2): override wins whatever size/device.
        config = {"routing": {"local_tiers": ["simple", "Reasoning"]}}
        assert resolve_local_tiers(config, size, gpu) == ["SIMPLE", "REASONING"]
        empty = {"routing": {"local_tiers": []}}
        assert resolve_local_tiers(empty, size, gpu) == []

    @pytest.mark.parametrize("bad", [["FAST"], "SIMPLE"])
    def test_fs001_6_2_override_rejected(self, bad: object) -> None:
        # FS-001.6.2 (verifies FS-001.3.2): invalid override names the key.
        with pytest.raises(ValueError, match="routing.local_tiers"):
            resolve_local_tiers({"routing": {"local_tiers": bad}}, 14.8, True)

    def test_fs001_6_3_simple_only_split(self) -> None:
        # FS-001.6.3 (verifies FS-001.3.3, FS-001.3.6): SIMPLE local, rest cloud.
        cfg = litellm.build_litellm_config(
            "m", ANTHROPIC, ["anthropic"], context_tokens=16384, local_tiers=["SIMPLE"]
        )
        assert _tiers(cfg) == {
            "SIMPLE": "local-auto",
            "MEDIUM": "anthropic",
            "COMPLEX": "anthropic",
            "REASONING": "anthropic",
        }
        assert _auto(cfg)["complexity_router_default_model"] == "local-auto"

    def test_fs001_6_4_no_provider_all_local(self) -> None:
        # FS-001.6.4 (verifies FS-001.3.4): no cloud, every tier local.
        cfg = litellm.build_litellm_config("m", {}, [], ["refactor"], local_tiers=[])
        assert set(_tiers(cfg).values()) == {"local"}
        assert "keyword_tier_rules" not in _auto(cfg)["complexity_router_config"]

    @pytest.mark.parametrize(
        "local, rule_tier",
        [
            (["SIMPLE"], "MEDIUM"),
            (["SIMPLE", "MEDIUM", "COMPLEX"], "REASONING"),
            (ALL_TIERS, None),
        ],
    )
    def test_fs001_6_5_keyword_rule_targets_lowest_cloud_tier(
        self, local: list[str], rule_tier: str | None
    ) -> None:
        # FS-001.6.5 (verifies FS-001.3.5): keyword rule on lowest cloud tier.
        cfg = litellm.build_litellm_config(
            "m", ANTHROPIC, [], ["refactor"], local_tiers=local
        )
        rules = _auto(cfg)["complexity_router_config"].get("keyword_tier_rules")
        expected = (
            None
            if rule_tier is None
            else [{"tier": rule_tier, "keywords": ["refactor"]}]
        )
        assert rules == expected

    def test_fs001_6_6_router_inputs_cpu_split(self) -> None:
        # FS-001.6.6 (verifies FS-001.3.7): on_gpu=False gives the SIMPLE split.
        store_key("relaylm-anthropic", "sk-ant-test")
        config = {
            "providers": {
                "anthropic": {"enabled": True, "keychain_service": "relaylm-anthropic"}
            }
        }
        cfg, _ = litellm.router_inputs("Qwen/Qwen3-14B-AWQ", config, on_gpu=False)
        tiers = _tiers(cfg)
        assert tiers["SIMPLE"] == "local"
        assert tiers["MEDIUM"] == tiers["COMPLEX"] == tiers["REASONING"] == "anthropic"

    @pytest.mark.parametrize(
        "providers, local, line",
        [
            (
                ANTHROPIC,
                ["SIMPLE"],
                "Routing: SIMPLE local; MEDIUM, COMPLEX, REASONING -> anthropic",
            ),
            (
                ANTHROPIC,
                [],
                "Routing: SIMPLE, MEDIUM, COMPLEX, REASONING -> anthropic",
            ),
            ({}, ["SIMPLE"], None),
        ],
    )
    def test_fs001_6_7_routing_line(
        self, providers: dict, local: list[str], line: str | None
    ) -> None:
        # FS-001.6.7 (verifies FS-001.3.8): the routing line, or none w/o cloud.
        cfg = litellm.build_litellm_config(
            "m", providers, ["anthropic"], local_tiers=local
        )
        assert litellm.routing_line(cfg) == line

    def test_fs001_6_7_no_routing_line_without_usable_key(self) -> None:
        # FS-001.6.7 (verifies FS-001.3.8): configured provider, no key -> none.
        config = {
            "providers": {
                "openai": {"enabled": True, "keychain_service": "relaylm-nokey"}
            }
        }
        cfg, _ = litellm.router_inputs("Qwen/Qwen3-14B", config)
        assert litellm.routing_line(cfg) is None

    def test_fs001_6_8_14b_gpu_config_unchanged(self) -> None:
        # FS-001.6.8 (verifies FS-001.3.9): 14B on GPU is byte-identical to the
        # config generated before FS-001 (fixture captured from that code).
        cfg = litellm.build_litellm_config(
            "Qwen/Qwen3-14B-AWQ",
            ANTHROPIC,
            ["anthropic"],
            list(DEFAULT_COMPLEX_KEYWORDS),
            16384,
            local_tiers=local_tiers(14.8, True),
        )
        expected = (FIXTURES / "litellm_14b_gpu.yml").read_text(encoding="utf-8")
        assert yaml.safe_dump(cfg, sort_keys=True) == expected

    def test_fs001_6_9_default_model_follows_simple(self) -> None:
        # FS-001.6.9 (verifies FS-001.3.6): SIMPLE left out -> default is cloud.
        cfg = litellm.build_litellm_config(
            "m", ANTHROPIC, ["anthropic"], local_tiers=["COMPLEX"]
        )
        assert _auto(cfg)["complexity_router_default_model"] == "anthropic"


class TestSpeedTiers:
    # FS-008.6.1
    @pytest.mark.parametrize(
        "params_b, tok_s, expected",
        [
            (700, 2.4, ["SIMPLE"]),
            (700, 6, ["SIMPLE", "MEDIUM", "COMPLEX"]),
            (8, 40, ["SIMPLE"]),
            (14.8, 6, ["SIMPLE", "MEDIUM"]),
            (70, 1.5, []),
        ],
    )
    def test_speed_tiers(self, params_b: float, tok_s: float, expected: list) -> None:
        assert speed_tiers(params_b, tok_s) == expected

    # FS-008.6.2
    def test_resolve_order(self) -> None:
        override = {"routing": {"local_tiers": ["SIMPLE"]}}
        assert resolve_local_tiers(override, 700, False, tok_s=40) == ["SIMPLE"]
        assert resolve_local_tiers({}, 700, False, tok_s=6) == ALL_TIERS[:3]
        assert resolve_local_tiers({}, 14.8, True) == local_tiers(14.8, True)

    # FS-008.6.3
    def test_no_speed_keeps_the_fs001_config(self) -> None:
        config = {"fallback": {"order": ["anthropic"]}}
        usable = {"anthropic": ({}, "sk-test")}
        with patch.object(litellm, "_usable_providers", return_value=usable):
            cfg, _ = litellm.router_inputs(
                "Qwen/Qwen3-14B-AWQ", config, 16384, on_gpu=True, predicted_tok_s=None
            )
        expected = (FIXTURES / "litellm_14b_gpu.yml").read_text(encoding="utf-8")
        assert yaml.safe_dump(cfg, sort_keys=True) == expected


class TestLengthRouting:
    CLOUDS = {"anthropic": {}, "openai": {}}

    def _by_name(self, cfg: dict) -> dict:
        return {m["model_name"]: m for m in cfg["model_list"]}

    def test_input_limit_leaves_reply_room_and_margin(self) -> None:
        assert litellm.local_input_limit(16384) == int((16384 - 4096) * 0.9)
        assert litellm.local_input_limit(32768) > litellm.local_input_limit(16384)

    @pytest.mark.parametrize("context", [512, 2048, 4077, 4096, 6000])
    def test_a_small_context_still_leaves_room_for_a_prompt(self, context: int) -> None:
        # LiteLLM refuses every prompt over the limit: at 0 that is all of them.
        limit = litellm.local_input_limit(context)
        assert limit > context * 0.4
        assert limit + litellm.output_reserve(context) <= context

    def test_auto_overflows_to_clouds_in_order(self) -> None:
        cfg = litellm.build_litellm_config(
            "m", self.CLOUDS, ["openai", "anthropic"], context_tokens=16384
        )
        models = self._by_name(cfg)
        limit = litellm.local_input_limit(16384)
        assert models["local-auto"]["model_info"]["max_input_tokens"] == limit
        assert (
            models["local-auto"]["litellm_params"] == models["local"]["litellm_params"]
        )
        assert _tiers(cfg)["SIMPLE"] == _tiers(cfg)["MEDIUM"] == "local-auto"
        rs = cfg["router_settings"]
        assert rs["enable_pre_call_checks"] is True
        assert rs["context_window_fallbacks"] == [
            {"local-auto": ["openai", "anthropic"]}
        ]

    def test_pinned_local_never_falls_back(self) -> None:
        cfg = litellm.build_litellm_config(
            "m", self.CLOUDS, ["anthropic"], context_tokens=16384
        )
        local = self._by_name(cfg)["local"]
        assert local["model_info"]["max_input_tokens"] > 0
        rs = cfg["router_settings"]
        assert all("local" not in f for f in rs["context_window_fallbacks"])
        assert all("local" not in f for f in rs["fallbacks"])

    def test_local_only_refuses_long_prompts_without_fallback(self) -> None:
        cfg = litellm.build_litellm_config("m", {}, [], context_tokens=32768)
        assert "local-auto" not in self._by_name(cfg)
        assert set(_tiers(cfg).values()) == {"local"}
        assert cfg["router_settings"] == {"enable_pre_call_checks": True}

    def test_unknown_context_keeps_old_config(self) -> None:
        cfg = litellm.build_litellm_config("m", self.CLOUDS, ["anthropic"])
        assert "router_settings" not in cfg
        assert "model_info" not in self._by_name(cfg)["local"]


class TestCloudWindow:
    def _info(self, data: list[dict]) -> MagicMock:
        resp = MagicMock()
        resp.__enter__.return_value = resp
        resp.read.return_value = __import__("json").dumps({"data": data}).encode()
        return resp

    def test_cloud_models_excludes_ours(self) -> None:
        cfg = litellm.build_litellm_config(
            "m", {"anthropic": {}, "openai": {}}, ["anthropic"], context_tokens=16384
        )
        assert litellm.cloud_models(cfg) == ["anthropic", "openai"]

    def test_smallest_known_window(self) -> None:
        data = [
            {"model_name": "anthropic", "model_info": {"max_input_tokens": 1_000_000}},
            {"model_name": "openai", "model_info": {"max_input_tokens": 922_000}},
            {"model_name": "local", "model_info": {"max_input_tokens": 11_059}},
        ]
        with patch("urllib.request.urlopen", return_value=self._info(data)):
            got = litellm.cloud_window("http://x:4000/v1", "k", ["anthropic", "openai"])
        assert got == 922_000

    def test_unknown_or_unreachable_uses_default(self) -> None:
        data = [{"model_name": "openai", "model_info": {"max_input_tokens": None}}]
        with patch("urllib.request.urlopen", return_value=self._info(data)):
            got = litellm.cloud_window("http://x:4000/v1", "k", ["openai"])
        assert got == litellm.DEFAULT_CLOUD_WINDOW
        with patch("urllib.request.urlopen", side_effect=OSError):
            got = litellm.cloud_window("http://x:4000/v1", "k", ["openai"])
        assert got == litellm.DEFAULT_CLOUD_WINDOW


class TestTeam:
    def test_native_api_base_and_timeout(self) -> None:
        cfg, _ = litellm.router_inputs(
            "m", {"mode": "team"}, api_base="http://127.0.0.1:8000/v1"
        )
        assert cfg["model_list"][0]["litellm_params"]["api_base"] == (
            "http://127.0.0.1:8000/v1"
        )
        assert cfg["litellm_settings"]["request_timeout"] == 600

    def test_single_user_has_no_timeout(self) -> None:
        cfg = litellm.build_litellm_config("m", {}, ["local"])
        assert "request_timeout" not in cfg["litellm_settings"]

    @pytest.mark.parametrize(
        ("bind", "host"),
        [
            ("0.0.0.0", "127.0.0.1"),
            ("::", "127.0.0.1"),
            ("10.0.0.5", "10.0.0.5"),
            ("::1", "[::1]"),
        ],
    )
    def test_local_host(self, bind: str, host: str) -> None:
        assert litellm.local_host(bind) == host

    @pytest.mark.parametrize(("cores", "workers"), [(2, 1), (16, 4), (128, 8)])
    def test_num_workers(self, cores: int, workers: int) -> None:
        assert litellm.num_workers(cores) == workers

    def test_bind_host_and_workers_reach_container(self) -> None:
        mgr = litellm.LiteLLMManager("docker", host="0.0.0.0", workers=4)
        ok = MagicMock(returncode=0, stdout="rid", stderr="")
        with (
            patch.object(litellm, "list_managed_containers", return_value=[]),
            patch.object(litellm, "ensure_network"),
            patch("relaylm.container.runtime.image_exists", return_value=True),
            patch.object(litellm, "run_container", return_value=ok) as run,
        ):
            mgr.reconcile({"model_list": []}, {})
        kw = run.call_args.kwargs
        assert kw["host"] == "0.0.0.0"
        assert kw["extra_args"][-2:] == ["--num_workers", "4"]
        assert mgr.endpoint_url == "http://127.0.0.1:4000/v1"


def _ep(backend: str, port: int, model: str, started: float, url: str = "") -> Any:
    from relaylm.ami.endpoints import InferenceEndpoint

    host = f"http://127.0.0.1:{port}/v1"
    return InferenceEndpoint(
        backend, model, model, host, url or host, 32768, 700.0, started
    )


class TestEndpoints:
    CLOUDS = {"anthropic": {}}

    # FS-010.6.3
    def test_auto_falls_back_to_the_cloud_on_any_error(self) -> None:
        cfg = litellm.build_litellm_config(
            "m", self.CLOUDS, ["anthropic"], context_tokens=16384
        )
        assert cfg["router_settings"]["fallbacks"] == [{"local-auto": ["anthropic"]}]

    # FS-010.6.4
    def test_other_endpoints_reachable_by_name(self) -> None:
        other = _ep("vllm", 8000, "Qwen/Qwen3-14B", 1.0, litellm.CONTAINER_API_BASE)
        cfg, _ = litellm.router_inputs(
            "org/Big",
            {},
            32768,
            api_base="http://10.89.0.1:8001/v1",
            params_b=700.0,
            others=[other],
        )
        by_name = {m["model_name"]: m for m in cfg["model_list"]}
        assert by_name["local"]["litellm_params"] == {
            "model": "hosted_vllm/org/Big",
            "api_base": "http://10.89.0.1:8001/v1",
        }
        assert by_name["Qwen/Qwen3-14B"]["litellm_params"] == {
            "model": "hosted_vllm/Qwen/Qwen3-14B",
            "api_base": litellm.CONTAINER_API_BASE,
        }
        assert litellm.cloud_models(cfg) == []

    def test_other_endpoint_never_shadows_a_reserved_name(self) -> None:
        clash = _ep("vllm", 8000, "anthropic", 1.0)
        cfg = litellm.build_litellm_config(
            "m", {"anthropic": {}}, ["anthropic"], others=[clash]
        )
        names = [m["model_name"] for m in cfg["model_list"]]
        assert names.count("anthropic") == 1
        assert litellm.cloud_models(cfg) == ["anthropic"]

    # FS-010.6.1
    def test_known_params_skip_the_name_guess(self) -> None:
        with patch.object(litellm, "resolve_specs") as guess:
            litellm.router_inputs("org/Big", {}, 32768, params_b=700.0)
        guess.assert_not_called()


def test_a_failed_download_keeps_the_old_router(mgr: litellm.LiteLLMManager) -> None:
    rows = [("cur", "running", "stale")]
    with (
        patch.object(litellm, "list_managed_containers", return_value=rows),
        patch("relaylm.container.runtime.image_exists", return_value=False),
        patch("relaylm.container.runtime.pull_image", return_value=1),
        patch.object(litellm, "remove_container") as rm,
        pytest.raises(RuntimeError, match="Failed to pull"),
    ):
        mgr.reconcile({"model_list": []}, {})
    rm.assert_not_called()


# FS-013.6.18
class TestLocalOnly:
    @staticmethod
    def _config(value: object = True, **kw: Any) -> dict[str, Any]:
        config = {
            "providers": {"anthropic": {"enabled": True}, "openai": {"enabled": True}},
            "routing": {"local_only": value, **kw},
        }
        with patch.object(litellm, "get_key", return_value="k"):
            return litellm.router_inputs("Qwen/Qwen3-4B", config, 16384)[0]

    @pytest.mark.parametrize("value", [True, "yes", None])
    def test_auto_has_no_way_to_the_cloud(self, value: object) -> None:
        cfg = self._config(value, local_tiers=[], complex_keywords=["urgent"])
        auto = next(m for m in cfg["model_list"] if m["model_name"] == "relaylm-auto")
        used = json.dumps([auto, cfg["router_settings"]])
        assert "anthropic" not in used and "openai" not in used
        assert cfg["router_settings"] == {"enable_pre_call_checks": True}
        assert not litellm.auto_uses_cloud(cfg)
        # By their own names they still work.
        assert litellm.cloud_models(cfg) == ["anthropic", "openai"]

    def test_off_changes_nothing(self) -> None:
        cfg = self._config(False)
        assert litellm.auto_uses_cloud(cfg)
        assert cfg["router_settings"]["fallbacks"]

    def test_the_routing_line_says_so(self) -> None:
        line = litellm.routing_line(self._config())
        assert line is not None and "stays on this machine" in line

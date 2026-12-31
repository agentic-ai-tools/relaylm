"""The search for models on Hugging Face, against recorded answers, trimmed
(FS-013.6.17). Never the network."""

import io
import json
import time
import urllib.error
import urllib.parse
from collections.abc import Callable
from typing import Any

import pytest

from relaylm.ami import hub, optimize
from relaylm.models.registry import ModelSpec, dump_spec, load_spec
from tests.unit.test_ami_analyzer import gguf_bytes

SHA = "265b2e615a7dc9b06c435dc878829ad99a512ba2"
HASH = "4383ac0c3c8e476de98ff979c2a3f069f8c4fb385e7860cf2d28da896cc477c7"


def model(name: str = "tencent/HY-MT1.5-1.8B-GGUF", **changes: Any) -> dict[str, Any]:
    out: dict[str, Any] = {
        "id": name,
        "sha": SHA,
        "gated": False,
        "tags": ["gguf", "translation"],
        "pipeline_tag": "translation",
        "cardData": {},
        "gguf": {
            "total": 1791080448,
            "architecture": "hunyuan-dense",
            "context_length": 262144,
            "chat_template": "{{ messages }}",
        },
    }
    gguf = {**out["gguf"], **changes.pop("gguf", {})}
    return {**out, **changes, "gguf": gguf}


def entry(name: str, size: int = 1133080512, oid: str = HASH) -> dict[str, Any]:
    return {"type": "file", "path": name, "size": size, "lfs": {"oid": oid}}


class Hub:
    """The Hub's answers, and what it was asked."""

    def __init__(self) -> None:
        self.models: dict[str, list[dict[str, Any]]] = {}  # by publisher
        self.tree = [entry("HY-MT1.5-1.8B-Q4_K_M.gguf")]
        self.header = gguf_bytes(
            "hunyuan-dense",
            {
                f"hunyuan-dense.{k}": v
                for k, v in {
                    "block_count": 32,
                    "embedding_length": 2048,
                    "attention.head_count": 16,
                    "attention.head_count_kv": 4,
                    "attention.key_length": 128,
                    "context_length": 262144,
                }.items()
            },
            {"token_embd.weight": [2048, 874551]},
        )
        self.asked: list[Any] = []
        self.break_: Callable[[], None] = lambda: None

    def open(self, request: Any, timeout: float) -> Any:
        self.asked.append(request)
        assert 0 < timeout <= 10
        self.break_()
        url = urllib.parse.urlsplit(request.full_url)
        if url.path == "/api/models":
            query = urllib.parse.parse_qs(url.query)
            found = self.models.get(query["author"][0], [])
            return io.BytesIO(json.dumps(found).encode())
        if url.path.startswith("/api/models/"):
            assert url.path.endswith(f"/tree/{SHA}")
            return io.BytesIO(json.dumps(self.tree).encode())
        assert f"/resolve/{SHA}/" in url.path and request.get_header("Range")
        return io.BytesIO(self.header)


@pytest.fixture
def web(monkeypatch: pytest.MonkeyPatch) -> Hub:
    fake = Hub()
    monkeypatch.setattr("urllib.request.urlopen", fake.open)
    monkeypatch.setenv("HF_TOKEN", "hf_secret")
    return fake


def search(workload: str = "translation", **kw: Any) -> list[hub.Found]:
    return hub.search(workload, 16384, kw.pop("could_run", lambda s: True), **kw)


def test_every_workload_asks_each_publisher_for_its_tags(web: Hub) -> None:
    assert set(hub.TAGS) == set(optimize.WORKLOADS) - {"chat", "documents"}
    for workload, tags in hub.TAGS.items():
        web.asked.clear()
        with pytest.raises(hub.HubError, match="none"):
            search(workload)
        asked = [urllib.parse.parse_qs(r.full_url.partition("?")[2]) for r in web.asked]
        assert {(q["author"][0], *q["filter"]) for q in asked} == {
            (p, t, "gguf") for p in hub.PUBLISHERS for t in tags
        }
    web.asked.clear()
    assert search("chat") == [] and web.asked == []


def test_a_found_model_has_what_the_sizing_needs(web: Hub) -> None:
    web.models["tencent"] = [model()]
    web.tree += [entry("HY-MT1.5-1.8B-Q8_0.gguf", 1908528288), entry("README.md", 9)]
    (found,) = search()
    spec = found.spec
    assert spec.gguf_commit == SHA and spec.gguf_files[0].sha256 == HASH
    assert [f.size for f in spec.gguf_files] == [1133080512, 1908528288]
    assert (spec.num_layers, spec.hidden_size, spec.kv_dim) == (32, 2048, 512)
    assert spec.params_b == 1.79 and not spec.auto
    # No token, and nothing but the search itself.
    assert all(
        not r.get_header("Authorization") and "hf_secret" not in r.full_url
        for r in web.asked
    )


@pytest.mark.parametrize(
    ("changes", "why"),
    [
        ({"id": "tencent/x\x1b[2J"}, "name"),
        ({"id": "tencent/../x"}, "name"),
        ({"id": "stranger/x-GGUF"}, "publisher"),
        ({"sha": "main"}, "commit"),
        ({"gated": "manual"}, "license"),
        ({"gguf": {"chat_template": None}}, "chat template"),
        ({"gguf": {"architecture": "brand-new"}}, "architecture"),
        ({"gguf": {"architecture": "bert"}}, "architecture"),
        ({"gguf": {"total": "many"}}, "size"),
        ({"gguf": {"context_length": 4096}}, "context"),
        ({"pipeline_tag": "text-to-image"}, "text"),
        ({"tags": ["merge"]}, "merge"),
        ({"tags": ["base_model:merge:a/b"]}, "merge"),
        ({"id": "bartowski/x-abliterated-GGUF"}, "uncensored"),
        ({"tags": ["Heretic"]}, "uncensored"),
        ({"cardData": {"base_model": "a/b-Uncensored"}}, "uncensored"),
    ],
)
def test_reasons_to_leave_a_model_out(
    web: Hub, changes: dict[str, Any], why: str
) -> None:
    bad = model(**changes)
    assert why in (hub.refusal(bad, "translation", 16384) or "")
    web.models["tencent"] = [bad]
    with pytest.raises(hub.HubError):
        search()


def test_coding_needs_a_chat_template_that_knows_tools() -> None:
    plain, tools = model(), model(gguf={"chat_template": "{% if tools %}"})
    assert "tool" in (hub.refusal(plain, "coding", 16384) or "")
    assert hub.refusal(plain, "translation", 16384) is None
    assert hub.refusal(tools, "coding", 16384) is None


def test_the_maker_is_what_the_card_says_or_not_stated(web: Hub) -> None:
    # A card may name the model it was trained from, so "made by" would mislead.
    web.models = {
        "tencent": [model("tencent/a-GGUF")],
        "bartowski": [
            model("bartowski/b-GGUF"),
            model("bartowski/c-GGUF", cardData={"base_model": ["Qwen/Qwen2-7B"]}),
        ],
    }
    said = {f.spec.name: str(f).partition(", license")[0] for f in search()}
    assert said == {
        "tencent/a-GGUF": "files by tencent",
        "bartowski/b-GGUF": "maker not stated, files by bartowski",
        "bartowski/c-GGUF": "made from Qwen/Qwen2-7B, files by bartowski",
    }


def test_uncensored_models_only_for_red_teaming_and_labeled(web: Hub) -> None:
    web.models["bartowski"] = [
        model(
            "bartowski/a_X-Uncensored-GGUF",
            tags=["security"],
            cardData={"base_model": "a/X", "license": "mit\x1b[31m"},
        )
    ]
    (found,) = search("red-teaming")
    assert found.uncensored
    assert str(found).startswith("uncensored, made from a/X, files by bartowski, ")
    assert "license mit" in str(found)
    assert "tagged 'security'" in str(found) and "\x1b" not in str(found)


@pytest.mark.parametrize(
    "tree",
    [
        [],
        [entry("X-IQ2_M.gguf")],
        [entry("X-Q4_K_M-00001-of-00002.gguf")],
        [entry("../X-Q4_K_M.gguf")],
        [entry("X-Q4_K_M.gguf", oid="none")],
        [{"path": "X-Q4_K_M.gguf", "size": 5}],
    ],
)
def test_no_usable_file_no_candidate(web: Hub, tree: list[dict[str, Any]]) -> None:
    web.models["tencent"] = [model()]
    web.tree = tree
    with pytest.raises(hub.HubError):
        search()


def test_one_publisher_for_each_model_and_none_of_the_registry(web: Hub) -> None:
    base = {"base_model": "tencent/HY-MT1.5-1.8B"}
    web.models = {
        "tencent": [model()],
        "unsloth": [model("unsloth/HY-MT1.5-1.8B-GGUF", cardData=base)],
        "Qwen": [model("Qwen/Qwen3-4B-GGUF", cardData={"base_model": "Qwen/Qwen3-4B"})],
    }
    assert [f.spec.name for f in search()] == ["tencent/HY-MT1.5-1.8B-GGUF"]


def test_what_cannot_run_is_not_looked_at(web: Hub) -> None:
    web.models["tencent"] = [
        model(),
        model("tencent/Big-30B-A3B-GGUF", gguf={"total": 30_100_000_000}),
    ]
    seen: list[ModelSpec] = []

    def small(spec: ModelSpec) -> bool:
        seen.append(spec)
        return spec.params_b < 5

    assert len(search(could_run=small)) == 1
    big = next(s for s in seen if s.params_b > 5)
    assert big.experts and big.experts.per_token < 200
    assert not any("Big" in r.full_url for r in web.asked)


def test_down_or_slow_ends_with_a_reason(web: Hub) -> None:
    def down() -> None:
        raise urllib.error.URLError("no route")

    web.break_ = down
    with pytest.raises(hub.HubError, match="did not answer"):
        search()
    web.break_ = lambda: time.sleep(0.5)
    start = time.monotonic()
    with pytest.raises(hub.HubError, match="too slow"):
        search(limit_s=0.1)
    assert time.monotonic() - start < 0.4


def test_nonsense_answers_never_break_the_command(web: Hub) -> None:
    web.models["tencent"] = [model(), {"id": 5}]
    web.header = b"not a gguf"
    with pytest.raises(hub.HubError):
        search()
    web.models["tencent"] = [{"gguf": "x", "tags": 3, "id": "tencent/a"}]
    with pytest.raises(hub.HubError):
        search()


def test_a_found_model_survives_saving(web: Hub) -> None:
    web.models["tencent"] = [model()]
    spec = search()[0].spec
    file = spec.gguf_files[0]
    doc = {
        "spec": dump_spec(spec),
        "gguf": {
            "repo": spec.gguf_repo_file[0],
            "file": file.name,
            "commit": SHA,
            "sha256": file.sha256,
            "size": file.size,
        },
    }
    again = load_spec(spec.name, json.loads(json.dumps(doc)))
    assert again == spec
    with pytest.raises((LookupError, TypeError, ValueError)):
        load_spec("x", {"spec": {}, "gguf": {}})

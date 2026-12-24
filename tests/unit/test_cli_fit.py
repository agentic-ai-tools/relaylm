import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from relaylm.ami import analyzer, artifacts, backends, catalog, profiler, telemetry
from relaylm.ami.backends.colibri import ColibriBackend, find_coli
from relaylm.cli.app import app
from relaylm.models.selector import MIN_CONTEXT_TOKENS

from .test_ami_analyzer import gguf_bytes, gguf_header
from .test_ami_artifacts import model_dir
from .test_ami_backends import StubBackend
from .test_ami_planner import DENSE_7B, MOE_700B, arch, topo

CANDIDATES = catalog.candidates  # the real one: `machine` stubs it

runner = CliRunner()


@pytest.fixture
def machine(monkeypatch, tmp_path):
    """A stubbed machine and catalog; records the model dir it was asked for."""
    seen = {}

    def profile(model_dir, refresh=False):
        seen["model_dir"] = Path(model_dir)
        return seen.get("topo", topo())

    monkeypatch.setattr(profiler, "profile_topology", profile)
    monkeypatch.setattr(catalog, "candidates", lambda: [DENSE_7B, MOE_700B])
    monkeypatch.setattr(
        "relaylm.config.loader.load_config", lambda: seen.get("config", {})
    )
    # Backends that run the GPU and streaming plans; a test may replace them.
    seen["backends"] = {"vllm": ["all-gpu"], "colibri": ["stream-experts"]}

    def get_backend(name, model_dir=None):
        return StubBackend(name, seen["backends"].get(name, []))

    monkeypatch.setattr(backends, "get_backend", get_backend)
    seen["dir"] = tmp_path
    return seen


def _fit(machine, *args):
    return runner.invoke(app, ["fit", *args, "--model-dir", str(machine["dir"])])


# FS-005.6.8
# FS-002.6.1
def test_fit_prints_rows_and_largest(machine):
    # Streaming 10 GB of experts a token from a 5 GB/s disk is ~0.4 tok/s.
    machine["config"] = {"ami": {"min_tokens_per_s": 0.3}}
    result = runner.invoke(app, ["fit", "--model-dir", str(machine["dir"])])
    assert result.exit_code == 0, result.output
    out = result.output
    assert "dense-7b" in out and "all-gpu" in out
    assert "moe-700b" in out and "stream-experts" in out
    assert "Largest useful model: moe-700b on colibri, stream-experts," in out
    assert "tok/s" in out
    assert "Prompt processing speed is not estimated" in out


# FS-005.6.8
def test_fit_with_nothing_useful(machine):
    machine["config"] = {"ami": {"min_tokens_per_s": 10000}}
    result = runner.invoke(app, ["fit", "--model-dir", str(machine["dir"])])
    assert result.exit_code == 0
    assert "No model is useful on this machine (minimum 10000 tok/s)" in result.output


# FS-005.6.8
def test_fit_json(machine):
    # Streaming 10 GB of experts a token from a 5 GB/s disk is ~0.4 tok/s.
    machine["config"] = {"ami": {"min_tokens_per_s": 0.3}}
    result = runner.invoke(app, ["fit", "--json", "--model-dir", str(machine["dir"])])
    assert result.exit_code == 0
    data = json.loads(result.output)
    assert data["largest_useful"] == "moe-700b"
    assert {r["model"] for r in data["models"]} == {"dense-7b", "moe-700b"}
    row = next(r for r in data["models"] if r["model"] == "moe-700b")
    assert row["policy"] == "stream-experts" and row["basis"] == "modeled"
    assert "hit_rate_skew" in row["assumed"]  # FS-005.6.15
    assert row["nvme_gb"] > 0 and row["decode_tps"][0] > 0
    assert data["context"] == MIN_CONTEXT_TOKENS


# FS-005.6.8
def test_fit_named_models_and_failures(machine, monkeypatch):
    def fake_analyze(name, **k):
        if name == "org/Gone":
            raise analyzer.AnalyzerError("'org/Gone' was not found on Hugging Face")
        return arch(name, total=7.0)

    monkeypatch.setattr(analyzer, "analyze", fake_analyze)
    result = runner.invoke(
        app, ["fit", "org/Small-7B", "org/Gone", "--model-dir", str(machine["dir"])]
    )
    assert result.exit_code == 0, result.output
    assert "org/Small-7B" in result.output
    assert "org/Gone" in result.output and "not found" in result.output
    assert "dense-7b" not in result.output  # the catalog is not used


# FS-005.6.8
def test_fit_lists_does_not_fit_and_not_enough_data(machine):
    machine["topo"] = topo(vram=0, ram=8, seq=None)
    result = runner.invoke(app, ["fit", "--model-dir", str(machine["dir"])])
    assert "moe-700b" in result.output and "does not fit" in result.output
    machine["topo"] = topo(vram=0, ram=64, ram_bw=0)
    result = runner.invoke(app, ["fit", "--model-dir", str(machine["dir"])])
    assert "not enough data" in result.output


# FS-005.6.8
def test_model_dir_default_and_config(machine, monkeypatch, tmp_path):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    runner.invoke(app, ["fit"])
    assert machine["model_dir"] == tmp_path / ".cache" / "huggingface"
    (tmp_path / "models").mkdir()
    machine["config"] = {"ami": {"model_dir": str(tmp_path / "models")}}
    runner.invoke(app, ["fit"])
    assert machine["model_dir"] == tmp_path / "models"


# FS-005.6.8
def test_missing_model_dir_is_not_created(machine, tmp_path):
    typo = tmp_path / "modles"
    result = runner.invoke(app, ["fit", "--model-dir", str(typo)])
    assert result.exit_code == 1
    assert "No folder at" in result.output and not typo.exists()


# FS-005.6.8
def test_bad_min_tokens_setting(machine):
    machine["config"] = {"ami": {"min_tokens_per_s": "fast"}}
    result = runner.invoke(app, ["fit", "--model-dir", str(machine["dir"])])
    assert result.exit_code != 0
    assert "ami.min_tokens_per_s" in result.output


# FS-005.6.9
def test_catalog_works_offline(monkeypatch):
    def no_network(*a, **k):
        raise AssertionError("network used")

    monkeypatch.setattr(analyzer.urllib.request, "urlopen", no_network)
    models = catalog.candidates()
    assert any(m.is_moe and m.total_params_b > 600 for m in models)
    assert any(m.name == "Qwen/Qwen3-14B-AWQ" for m in models)
    # Registry models with a GGUF build are judged at the size setup runs.
    q8b = next(m for m in models if m.name.startswith("Qwen/Qwen3-8B "))
    assert q8b.name == "Qwen/Qwen3-8B Q4_K_M" and q8b.weights_gb == 4.68
    for m in models:
        assert m.expert_params_b + m.resident_params_b == pytest.approx(
            m.total_params_b, abs=0.2
        )
        assert 0 < m.active_params_b <= m.total_params_b


# FS-006.6.49
def test_a_name_with_an_unknown_home_is_just_a_name(machine, monkeypatch):
    name = "~no-such-user/model"

    def fake_analyze(name, **k):
        if name.startswith("~"):
            raise analyzer.AnalyzerError("was not found on Hugging Face")
        return arch(name, total=7.0)

    monkeypatch.setattr(analyzer, "analyze", fake_analyze)
    result = _fit(machine, name, "org/good")
    assert result.exit_code == 0, result.output
    assert "was not found" in result.output and "org/good" in result.output
    assert artifacts.find_artifact(name, []) == (None, None)
    assert telemetry.model_id(name) == name
    assert f"no copy of {name}" in ColibriBackend(config={})._model(name)[1]


# FS-006.6.50
def test_a_setting_with_an_unknown_home_is_a_clear_message(machine, monkeypatch):
    machine["config"] = {"ami": {"model_dir": "~no-such-user/models"}}
    result = runner.invoke(app, ["fit"])
    assert result.exit_code == 1 and isinstance(result.exception, SystemExit)
    assert "no-such-user" in result.output
    monkeypatch.setenv("HF_HOME", "~no-such-user/hf")
    assert Path("~no-such-user/hf/hub") in artifacts.search_roots()
    find_coli({"ami": {"colibri": {"path": "~no-such-user/coli"}}})  # never raises


# FS-005.6.19
@pytest.mark.parametrize(
    "name", ["unsloth/Qwen3-30B-A3B-GGUF Q4_K_M", "Qwen/Qwen3-8B Q4_K_M"]
)
def test_a_catalog_name_can_be_passed_back(machine, monkeypatch, name):
    listed = {a.name: a for a in CANDIDATES()}
    monkeypatch.setattr(catalog, "candidates", CANDIDATES)

    def no_hub(*a, **k):
        raise analyzer.AnalyzerError("was not found on Hugging Face")

    monkeypatch.setattr(analyzer, "analyze", no_hub)
    (row,) = json.loads(_fit(machine, name, "--json").output)["models"]
    assert row["model"] == name
    assert row["total_params_b"] == listed[name].total_params_b


# FS-006.6.16
def test_hardware_fit_without_a_backend(machine):
    machine["config"] = {"ami": {"min_tokens_per_s": 0.3}}
    machine["backends"] = {}
    result = _fit(machine)
    assert result.exit_code == 0, result.output
    assert "fits, but no backend can run it" in result.output
    assert "      colibri: no" in result.output
    assert "No model is useful on this machine" in result.output
    assert "Largest model this hardware fits: moe-700b, stream-experts" in result.output
    data = json.loads(_fit(machine, "--json").output)
    assert data["largest_useful"] is None and data["largest_fit"] == "moe-700b"
    row = next(r for r in data["models"] if r["model"] == "moe-700b")
    assert row["backend"] is None and row["useful"] is False
    assert row["backend_problems"]["colibri"] == "no"


# FS-006.6.17
def test_each_row_takes_the_plan_a_backend_runs(machine):
    machine["config"] = {"ami": {"min_tokens_per_s": 0.3}}
    # all-gpu is the dense model's fastest plan, but only ram-resident runs.
    machine["backends"] = {"vllm": ["ram-resident"], "colibri": ["stream-experts"]}
    result = _fit(machine)
    assert result.exit_code == 0, result.output
    dense = next(ln for ln in result.output.splitlines() if "dense-7b" in ln)
    assert "ram-resident" in dense and "vllm" in dense and "all-gpu" not in dense
    moe = next(ln for ln in result.output.splitlines() if "moe-700b" in ln)
    assert "stream-experts" in moe and "colibri" in moe
    data = json.loads(_fit(machine, "--json").output)
    assert {r["model"]: r["backend"] for r in data["models"]} == {
        "dense-7b": "vllm",
        "moe-700b": "colibri",
    }
    assert data["largest_useful"] == data["largest_fit"] == "moe-700b"


def _on_disk(monkeypatch, where):
    """Model files found at `where[name]`; a path under 'other' is another disk."""
    monkeypatch.setattr(artifacts, "local_artifact", lambda n, roots: where.get(n))
    monkeypatch.setattr(profiler, "device", lambda p: 2 if "other" in str(p) else 1)


# FS-005.6.12
def test_a_model_is_planned_on_the_disk_it_is_on(machine, monkeypatch):
    machine["config"] = {"ami": {"min_tokens_per_s": 0.3}}
    other = machine["dir"] / "other"
    _on_disk(monkeypatch, {"dense-7b": other / "dense", "moe-700b": other / "moe"})
    for d in ("dense", "moe"):
        (other / d).mkdir(parents=True)
    profiled = []

    def profile(model_dir, refresh=False):
        profiled.append(Path(model_dir))
        return topo(kind="windows-mount" if "other" in str(model_dir) else "nvme")

    monkeypatch.setattr(profiler, "profile_topology", profile)
    result = _fit(machine)
    assert result.exit_code == 0, result.output
    moe = next(ln for ln in result.output.splitlines() if "moe-700b" in ln)
    assert "does not fit" in moe  # no streaming from a Windows drive
    assert len([d for d in profiled if "other" in str(d)]) == 1  # one probe a disk


# FS-005.6.13
def test_download_space_is_judged_per_model(machine, monkeypatch):
    machine["config"] = {"ami": {"min_tokens_per_s": 0.3}}
    machine["topo"] = topo(disk=50.0)
    need = MOE_700B.weights_gb
    result = _fit(machine)
    assert result.exit_code == 0, result.output
    assert f"not on disk: download needs {need:.0f} GB, 50 GB free in" in result.output
    data = json.loads(_fit(machine, "--json").output)
    rows = {r["model"]: r for r in data["models"]}
    assert rows["moe-700b"]["on_disk"] is False
    assert rows["moe-700b"]["download_gb"] == need
    # Each model is judged alone: the 7B does not use up the space.
    assert rows["moe-700b"]["free_gb"] == rows["dense-7b"]["free_gb"] == 50.0
    assert data["largest_fit"] == "moe-700b"  # still fits the hardware
    _on_disk(monkeypatch, {"moe-700b": machine["dir"] / "moe"})
    (machine["dir"] / "moe").mkdir()
    result = _fit(machine)
    assert "not on disk" not in result.output
    rows = {r["model"]: r for r in json.loads(_fit(machine, "--json").output)["models"]}
    assert rows["moe-700b"]["on_disk"] is True and "download_gb" not in rows["moe-700b"]


# FS-005.6.16
def test_a_model_no_backend_runs_is_modeled_despite_logged_speeds(
    machine, monkeypatch, tmp_path
):
    from relaylm.ami import telemetry

    monkeypatch.setattr(telemetry, "CONFIG_DIR", tmp_path / "log")
    telemetry.record({"hardware": "", "model": "dense-7b", "backend": "vllm",
                      "policy": "all-gpu", "context": MIN_CONTEXT_TOKENS,
                      "decode_tps": 999.0, "outcome": "ok"})  # fmt: skip
    machine["backends"] = {}
    data = json.loads(_fit(machine, "--json").output)
    row = next(r for r in data["models"] if r["model"] == "dense-7b")
    assert row["basis"] == "modeled"


# FS-005.6.18
def test_fit_names_what_a_range_rests_on(machine, monkeypatch):
    from dataclasses import replace

    guessed = replace(DENSE_7B, bits_source="assumed")
    monkeypatch.setattr(catalog, "candidates", lambda: [guessed])
    out = _fit(machine).output
    row = next(ln for ln in out.splitlines() if "dense-7b" in ln)
    assert "(modeled, GPU spec sheet, size estimated)" in row


# FS-005.6.20
def test_fit_says_when_a_size_is_an_estimate(machine, monkeypatch):
    from dataclasses import replace

    short = replace(DENSE_7B, approximate=True)  # such as a split part missing
    huge = replace(arch("huge", total=90000.0), approximate=True)
    monkeypatch.setattr(catalog, "candidates", lambda: [short, huge, MOE_700B])

    def rows():
        lines = _fit(machine).output.splitlines()
        return [next(ln for ln in lines if n in ln) for n in ("dense-7b", "huge")]

    ran, too_big = rows()
    assert "(modeled, GPU spec sheet, size estimated)" in ran
    assert too_big.endswith("does not fit (size estimated)")
    data = json.loads(_fit(machine, "--json").output)["models"]
    assert [m["size_estimated"] for m in data] == [True, True, False]
    machine["backends"] = {}
    assert rows()[0].endswith("no backend can run it (size estimated)")


def _sized(result):
    assert result.exit_code == 0, result.output
    row = json.loads(result.output)["models"][0]
    return row["model"], row["total_params_b"], row["on_disk"]


# FS-006.6.45: the plan is made from the files that would be started
def test_a_later_split_part_is_sized_from_the_first(machine):
    first = machine["dir"] / "m-00001-of-00002.gguf"
    later = machine["dir"] / "m-00002-of-00002.gguf"
    first.write_bytes(gguf_header())
    later.write_bytes(gguf_bytes("", {}, {"x": [8]}))
    want = analyzer.analyze(str(first)).total_params_b
    assert _sized(_fit(machine, str(later), "--json")) == (str(later), want, True)


# FS-006.6.45
def test_a_shadowed_cached_model_is_sized_from_the_cache(machine, monkeypatch):
    monkeypatch.chdir(machine["dir"])
    Path("org/m").mkdir(parents=True)
    snap = model_dir(
        machine["dir"] / "models--org--m" / "snapshots" / "abc", "model.safetensors"
    )
    config = {"hidden_size": 4096, "num_hidden_layers": 40, "vocab_size": 32000}
    config |= {"num_attention_heads": 32, "intermediate_size": 11008}
    (snap / "config.json").write_text(json.dumps(config))
    want = analyzer.analyze(str(snap)).total_params_b
    assert want != analyzer.analyze("org/m").total_params_b
    assert _sized(_fit(machine, "org/m", "--json")) == ("org/m", want, True)


# FS-005.6.21
def test_fit_shows_the_speed_at_full_context(machine):
    out = _fit(machine, "--json").output
    row = next(r for r in json.loads(out)["models"] if r["model"] == "dense-7b")
    assert 0 < row["full_context_tps"] < row["decode_tps"][0]
    text = _fit(machine).output
    assert f"), {row['full_context_tps']:.1f} at full context  load" in text


@pytest.fixture
def ran(machine, monkeypatch):
    """Logs a run: ran(model, backend, policy, tok/s)."""
    monkeypatch.setattr(telemetry, "CONFIG_DIR", machine["dir"] / "log")

    def record(model, backend, policy, tps):
        telemetry.record({"hardware": "", "model": model, "backend": backend,
                          "policy": policy, "context": MIN_CONTEXT_TOKENS,
                          "decode_tps": tps, "outcome": "ok",
                          "token_source": "usage"})  # fmt: skip

    return record


def _json(machine, *args):
    result = _fit(machine, *args, "--json")
    assert result.exit_code == 0, result.output
    data = json.loads(result.output)
    return data, {r["model"]: r for r in data["models"]}


MID = arch("mid-30b", total=30.0)  # 15 GB: RAM, not an 8 GB GPU


# FS-005.6.22
@pytest.mark.parametrize(
    "t, model, policy",
    [
        (topo(vram=0, ram=64, ram_bw=None), "dense-7b", "ram-resident"),
        (topo(seq=None), "moe-700b", "stream-experts"),  # FS-005.6.23
    ],
)
def test_a_measured_speed_needs_no_hardware_figure(machine, ran, t, model, policy):
    machine["topo"], machine["backends"] = t, {"colibri": [policy]}
    ran(model, "colibri", policy, 7.5)
    data, rows = _json(machine)
    row = rows[model]
    assert (row["status"], row["backend"], row["basis"]) == (
        "ok",
        "colibri",
        "measured",
    )
    assert row["decode_tps"] == [7.5, 7.5] and "problem" not in row
    assert data["largest_useful"] == model
    out = _fit(machine).output
    assert f"Largest useful model: {model} on colibri, {policy}, 7.5-7.5" in out


# FS-005.6.29
def test_another_models_run_gives_no_speed(machine, ran):
    machine["topo"] = topo(vram=0, ram=64, ram_bw=None)
    machine["backends"] = {"colibri": ["ram-resident"]}
    ran("other", "colibri", "ram-resident", 7.5)
    assert _json(machine)[1]["dense-7b"]["status"] == "speed_unknown"


# FS-005.6.25
# FS-005.6.26
def test_each_status_is_told_apart(machine, monkeypatch):
    models = {m.name: m for m in (DENSE_7B, MID, MOE_700B, arch("huge", total=9e4))}

    def fake_analyze(name, **k):
        if name not in models:
            raise analyzer.AnalyzerError("was not found")
        return models[name]

    monkeypatch.setattr(analyzer, "analyze", fake_analyze)
    machine["topo"] = topo(vram=8, ram=64, ram_bw=None)
    machine["backends"] = {"vllm": ["all-gpu"], "colibri": ["ram-resident"]}
    _, rows = _json(machine, *models, "gone")
    assert {n: r["status"] for n, r in rows.items()} == {
        "dense-7b": "ok",
        "mid-30b": "speed_unknown",
        "moe-700b": "no_backend",
        "huge": "does_not_fit",
        "gone": "error",
    }
    assert {n: r.get("problem") for n, r in rows.items()} == {
        "dense-7b": None,
        "mid-30b": "not enough data",
        "moe-700b": "not enough data",
        "huge": "does not fit",
        "gone": "was not found",
    }
    mid, moe = rows["mid-30b"], rows["moe-700b"]
    assert (mid["backend"], mid["policy"]) == ("colibri", "ram-resident")
    assert mid["ram_gb"] > 15 and mid["useful"] is False and mid["assumed"] == []
    for key in ("decode_tps", "full_context_tps", "basis", "load_s"):
        assert mid[key] is None and moe[key] is None
    assert moe["backend"] is None and moe["backend_problems"]["vllm"] == "no"
    lines = _fit(machine, *models).output.splitlines()
    row = next(ln for ln in lines if "mid-30b" in ln)
    assert "speed unknown (not enough data)" in row and "colibri" in row
    at = next(i for i, ln in enumerate(lines) if "moe-700b" in ln)
    assert "fits, but no backend can run it" in lines[at]
    assert lines[at + 1] == "      vllm: no"


# FS-005.6.27
def test_the_largest_model_of_unknown_speed_is_named(machine, monkeypatch):
    from dataclasses import replace

    def use(*models):
        monkeypatch.setattr(catalog, "candidates", lambda: list(models))
        data, _ = _json(machine)
        found = data["largest_useful"], data["largest_speed_unknown"]
        return found, _fit(machine).output

    machine["topo"] = topo(vram=8, ram=64, ram_bw=None)
    machine["backends"] = {"vllm": ["all-gpu"], "colibri": ["ram-resident"]}
    line = "Largest model of unknown speed: mid-30b on colibri, ram-resident "
    hint = '(relaylm fit "mid-30b" --start measures it)'
    found, out = use(MID)
    assert found == (None, "mid-30b")
    assert "No model is known to be useful on this machine (minimum 2 tok/s)" in out
    assert line + hint in out
    found, out = use(DENSE_7B, MID)
    assert found == ("dense-7b", "mid-30b")
    assert line + hint in out
    found, out = use(replace(MID, max_context=4096))
    assert found == (None, None) and "unknown speed:" not in out
    # A useful model with more parameters: nothing to gain from measuring.
    big = arch("big-40b", total=40.0, bits=1.0)  # 5 GB, on the GPU
    found, out = use(big, MID)
    assert found == ("big-40b", "mid-30b") and "unknown speed:" not in out


# FS-005.6.28
def test_a_model_faster_than_modeled_is_the_largest_fit(machine, ran):
    ran("moe-700b", "colibri", "stream-experts", 3.0)
    data, _ = _json(machine)
    assert data["largest_useful"] == data["largest_fit"] == "moe-700b"
    assert "Largest model this hardware fits" not in _fit(machine).output


# FS-005.6.30
def test_a_blocked_model_is_never_recommended(machine, monkeypatch):
    machine["config"] = {
        "ami": {"min_tokens_per_s": 0.3, "blocked_models": ["MoE-700b"]}
    }
    data, rows = _json(machine)
    assert data["largest_useful"] == data["largest_fit"] == "dense-7b"
    assert rows["moe-700b"] == {
        "model": "moe-700b",
        "status": "blocked",
        "problem": "blocked in config.yml (ami.blocked_models)",
    }
    out = _fit(machine).output
    assert "blocked in config.yml (ami.blocked_models)" in out
    assert "Largest useful model: dense-7b" in out

    def analyze(name, **k):
        raise AssertionError(f"{name} was looked up")

    # Named, it stays blocked, without a look at the Hub, and never starts.
    monkeypatch.setattr(analyzer, "analyze", analyze)
    _, rows = _json(machine, "moe-700b")
    assert rows["moe-700b"]["status"] == "blocked"
    assert _fit(machine, "moe-700b", "--start").exit_code == 1


# FS-005.6.30
@pytest.mark.parametrize("value", ["moe-700b", [1], {"moe-700b": True}])
def test_a_malformed_block_list_is_refused(machine, value):
    machine["config"] = {"ami": {"blocked_models": value}}
    result = _fit(machine)
    assert result.exit_code == 1
    assert "ami.blocked_models in config.yml must be a list" in result.output


# FS-005.6.30
@pytest.mark.parametrize("value", [None, []])
def test_an_empty_block_list_blocks_nothing(machine, value):
    machine["config"] = {"ami": {"blocked_models": value}}
    assert _json(machine)[1]["moe-700b"]["status"] == "ok"


# FS-005.6.31
@pytest.mark.parametrize("speed", [5.0, None])
def test_a_full_disks_speed_is_read_from_a_model_on_it(machine, monkeypatch, speed):
    """`fit` profiles the model folder, whose own files are all in subfolders."""
    machine["topo"] = topo(seq=None)
    dirs = {n: machine["dir"] / n for n in ("dense-7b", "mid-30b", "moe-700b")}
    for d in dirs.values():
        d.mkdir()
    monkeypatch.setattr(catalog, "candidates", lambda: [DENSE_7B, MID, MOE_700B])
    _on_disk(monkeypatch, dirs)
    want = topo(seq=speed).storage if speed else None
    read = []

    def in_place(folder):
        read.append(folder)
        if folder == dirs["dense-7b"]:
            return profiler.NO_SPEEDS  # no file that can tell
        if want is None:
            return profiler.TOO_SLOW
        return want.seq_read_gbs, want.rand_read_iops, want.block_read_gbs

    monkeypatch.setattr(profiler, "storage_read_in_place", in_place)
    moe = _json(machine)[1]["moe-700b"]
    assert moe["status"] == "ok" and moe["useful"] is False
    assert moe["decode_tps"][0] > 0.1 if speed else moe["decode_tps"][0] < 0.01
    # One timed read per disk, of the first model with a file that can tell; a
    # disk too slow for the limit is not tried again for every model on it.
    assert read == [dirs["dense-7b"], dirs["mid-30b"]]
    read.clear()
    _on_disk(monkeypatch, {})
    assert _json(machine)[1]["moe-700b"]["status"] == "speed_unknown" and not read


# FS-007.6.25
@pytest.mark.parametrize(
    ("source", "label"),
    [("usage", "(measured)"), (None, "(measured, counted from stream events)")],
)
def test_fit_labels_a_speed_counted_from_events(machine, ran, source, label):
    telemetry.record({"hardware": "", "model": "dense-7b", "backend": "vllm",
                      "policy": "all-gpu", "context": MIN_CONTEXT_TOKENS,
                      "decode_tps": 7.5, "outcome": "ok",
                      "token_source": source})  # fmt: skip
    assert f"7.5-7.5 tok/s {label}" in _fit(machine).output
    row = _json(machine)[1]["dense-7b"]
    assert row["basis"] == "measured"
    assert ("stream_events" in row["assumed"]) is (source is None)


# FS-005.6.30
@pytest.mark.parametrize(
    ("listed", "named"),
    [
        ("Qwen/Qwen3-8B Q4_K_M", "Qwen/Qwen3-8B"),
        ("qwen/qwen3-8b", "Qwen/Qwen3-8B Q4_K_M"),
        ("{dir}/foo", "{dir}/foo/"),
        ("{dir}/foo", "{dir}/bar/../foo"),
    ],
)
def test_another_name_for_a_blocked_model_is_blocked(machine, listed, named):
    for d in ("foo", "bar"):
        (machine["dir"] / d).mkdir()
    listed, named = (n.format(dir=machine["dir"]) for n in (listed, named))
    machine["config"] = {"ami": {"blocked_models": [listed]}}
    assert _json(machine, named)[1][named]["status"] == "blocked"

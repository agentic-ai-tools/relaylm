import json
import os

import pytest

from relaylm.ami.analyzer import AnalyzerError, analyze
from relaylm.ami.artifacts import find_artifact, local_artifact, search_roots


def safetensors(path, declared=0, held=None):
    """A safetensors file declaring `declared` bytes of data and holding `held`."""
    meta = {"dtype": "U8", "shape": [declared], "data_offsets": [0, declared]}
    header = json.dumps({"__metadata__": {}, "w": meta}).encode()
    data = b"x" * (declared if held is None else held)
    path.write_bytes(len(header).to_bytes(8, "little") + header + data)
    return path


def model_dir(path, *weights, index=None):
    """A folder with a config.json, whole weight files, and an index of names."""
    path.mkdir(parents=True)
    (path / "config.json").write_text("{}")
    for name in weights:
        safetensors(path / name, 4)
    if index is not None:
        weight_map = {f"t{i}": name for i, name in enumerate(index)}
        text = json.dumps({"weight_map": weight_map})
        (path / "model.safetensors.index.json").write_text(text)
    return path


def _snapshot(
    root, repo, rev="abc", files=("config.json", "model.safetensors"), main=True
):
    repo_dir = root / f"models--{repo.replace('/', '--')}"
    snap = repo_dir / "snapshots" / rev
    for name in files:
        (snap / name).parent.mkdir(parents=True, exist_ok=True)
        if name.endswith(".safetensors"):
            safetensors(snap / name)
        else:
            (snap / name).write_text("GGUF" if name.endswith(".gguf") else "{}")
    if main:
        (repo_dir / "refs").mkdir(parents=True, exist_ok=True)
        (repo_dir / "refs" / "main").write_text(rev)
    return snap


# FS-006.6.10
def test_hub_id_resolves_to_the_main_snapshot(tmp_path):
    _snapshot(tmp_path, "Qwen/Qwen3-30B-A3B", rev="old")
    snap = _snapshot(tmp_path, "Qwen/Qwen3-30B-A3B", rev="new")
    assert local_artifact("Qwen/Qwen3-30B-A3B", [tmp_path]) == snap


# FS-006.6.10
def test_snapshot_without_refs_and_incomplete_snapshot(tmp_path):
    files = ("config.json", "model.safetensors.index.json", "a.safetensors")
    snap = _snapshot(tmp_path, "org/m", files=files, main=False)
    index = {"weight_map": {"x": "a.safetensors", "y": "b.safetensors"}}
    (snap / "model.safetensors.index.json").write_text(json.dumps(index))
    assert local_artifact("org/m", [tmp_path]) is None  # b.safetensors missing
    safetensors(snap / "b.safetensors")
    assert local_artifact("org/m", [tmp_path]) == snap


# FS-006.6.10
def test_gguf_names_resolve(tmp_path):
    files = (
        "Q4_K_M/m-Q4_K_M-00001-of-00002.gguf",
        "Q4_K_M/m-Q4_K_M-00002-of-00002.gguf",
        "m-Q8_0.gguf",
    )
    snap = _snapshot(tmp_path, "unsloth/M-GGUF", files=files)
    first = snap / files[0]
    assert local_artifact("unsloth/M-GGUF Q4_K_M", [tmp_path]) == first
    assert local_artifact("unsloth/M-GGUF/m-Q8_0.gguf", [tmp_path]) == snap / files[2]
    (snap / files[1]).unlink()
    assert local_artifact("unsloth/M-GGUF Q4_K_M", [tmp_path]) is None


# FS-006.6.10
def test_llamacpp_cache_and_local_paths(tmp_path):
    flat = tmp_path / "unsloth_M-GGUF_m-Q4_K_M.gguf"
    flat.write_text("GGUF")
    assert local_artifact("unsloth/M-GGUF Q4_K_M", [tmp_path]) == flat
    folder = model_dir(tmp_path / "my model", "model.safetensors")
    assert local_artifact(str(folder), []) == folder
    assert local_artifact("org/unknown", [tmp_path]) is None
    assert local_artifact("no-org", [tmp_path]) is None


def test_search_roots(monkeypatch, tmp_path):
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hubcache"))
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hfhome"))
    roots = search_roots(tmp_path / "models")
    assert roots[:4] == [
        tmp_path / "models",
        tmp_path / "models" / "hub",
        tmp_path / "hubcache",
        tmp_path / "hfhome" / "hub",
    ]
    assert len(roots) == len(set(roots))


def test_registry_gguf_names_find_their_gguf_repo(tmp_path):
    # The catalog names a registry GGUF "<model> <quant>"; its file lives in
    # the model's -GGUF repo.
    flat = tmp_path / "Qwen_Qwen3-8B-GGUF_Qwen3-8B-Q4_K_M.gguf"
    flat.write_text("GGUF")
    assert local_artifact("Qwen/Qwen3-8B Q4_K_M", [tmp_path]) == flat


SHARDS = ("model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors")


# FS-006.6.31
def test_folder_without_weights_is_not_a_model(tmp_path):
    only_config = model_dir(tmp_path / "config-only")
    empty = tmp_path / "empty"
    empty.mkdir()
    unrelated = tmp_path / "unrelated"
    unrelated.mkdir()
    (unrelated / "notes.txt").write_text("x")
    (unrelated / "photo.bin").write_text("x")
    for folder in (only_config, empty, unrelated):
        found, why = find_artifact(str(folder), [])
        assert found is None
        assert str(folder) in why and "no model weights" in why
    (only_config / "m-Q4_K_M.gguf").write_text("GGUF")
    assert "GGUF files" in find_artifact(str(only_config), [])[1]
    assert find_artifact("org/unknown", [tmp_path]) == (None, None)


# FS-006.6.31
def test_the_current_folder_is_a_name_too(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    assert "no model weights" in find_artifact(".", [])[1]
    safetensors(tmp_path / "model.safetensors")
    assert local_artifact(".", []) is not None


# FS-006.6.32
def test_single_file_model(tmp_path):
    folder = model_dir(tmp_path / "m", "model.safetensors")
    assert find_artifact(str(folder), []) == (folder, None)
    snap = _snapshot(tmp_path, "org/m")
    assert find_artifact("org/m", [tmp_path]) == (snap, None)


# FS-006.6.33
@pytest.mark.parametrize(
    ("weights", "index"),
    [
        (SHARDS, SHARDS),
        (SHARDS, None),
        (("model-00000-of-00002.safetensors", SHARDS[0]), None),  # counts from 0
    ],
)
def test_sharded_model(tmp_path, weights, index):
    folder = model_dir(tmp_path / "m", *weights, index=index)
    assert find_artifact(str(folder), []) == (folder, None)


# FS-006.6.34
def test_missing_shard(tmp_path):
    indexed = model_dir(tmp_path / "a", SHARDS[0], index=SHARDS)
    why = find_artifact(str(indexed), [])[1]
    assert "1 of 2 weight files missing" in why and SHARDS[1] in why
    plain = model_dir(tmp_path / "b", SHARDS[0])
    assert "1 of 2 weight files missing" in find_artifact(str(plain), [])[1]
    none_yet = model_dir(tmp_path / "c", index=SHARDS)
    assert "2 of 2 weight files missing" in find_artifact(str(none_yet), [])[1]


# FS-006.6.34
def test_index_that_says_nothing_or_cannot_be_read(tmp_path):
    folder = model_dir(tmp_path / "m", index=())
    assert "no model weights" in find_artifact(str(folder), [])[1]
    safetensors(folder / "model.safetensors")
    assert local_artifact(str(folder), []) == folder
    for text in ("{", "[]", '{"weight_map": {"t": ["a"]}}', '{"weight_map": {"t": 5}}'):
        (folder / "model.safetensors.index.json").write_text(text)
        found, why = find_artifact(str(folder), [])
        assert found is None and "index.json cannot be read" in why, text


# FS-006.6.35
def test_local_gguf(tmp_path):
    gguf = tmp_path / "m-Q4_K_M.gguf"
    gguf.write_bytes(b"GGUF\x03")
    assert find_artifact(str(gguf), []) == (gguf, None)
    for bad in ("", "<html>not found</html>"):
        gguf.write_text(bad)
        found, why = find_artifact(str(gguf), [])
        assert found is None and "is not a GGUF file" in why


# FS-006.6.36
def test_split_gguf(tmp_path):
    names = [f"m-Q4_K_M-0000{i}-of-00003.gguf" for i in (1, 2, 3)]
    snap = _snapshot(tmp_path, "org/m-GGUF", files=names)
    asked = [str(snap / names[0]), str(snap / names[1])]
    asked += ["org/m-GGUF Q4_K_M", f"org/m-GGUF/{names[1]}"]
    for name in asked:
        assert find_artifact(name, [tmp_path]) == (snap / names[0], None)
    (snap / names[2]).unlink()
    for name in asked:
        found, why = find_artifact(name, [tmp_path])
        assert found is None and names[2] in why
    # Colibrì's import links a table shipped apart as the last part.
    (snap / "ngram").mkdir()
    (snap / "ngram" / "m-ngram-BF16.gguf").write_text("GGUF")
    assert local_artifact(asked[0], []) == snap / names[0]
    (snap / names[0]).unlink()
    assert names[0] in find_artifact("org/m-GGUF Q4_K_M", [tmp_path])[1]


# FS-006.6.37
@pytest.mark.parametrize("files", [("config.json",), ("config.json", SHARDS[0])])
def test_unfinished_snapshot(tmp_path, files):
    snap = _snapshot(tmp_path, "org/m", rev="new", files=files)
    found, why = find_artifact("org/m", [tmp_path])
    assert found is None and str(snap) in why
    old = _snapshot(tmp_path, "org/m", rev="old", main=False)
    assert find_artifact("org/m", [tmp_path]) == (old, None)


# FS-006.6.37
def test_incomplete_local_folder_does_not_hide_the_cache(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    model_dir(tmp_path / "org" / "m")
    snap = _snapshot(tmp_path / "hub", "org/m")
    assert local_artifact("org/m", [tmp_path / "hub"]) == snap


# FS-006.6.38
def test_converted_folder_is_valid(tmp_path):
    # The converter skips empty shards, and the source's index may be left over.
    out = ("out-00000.safetensors", "out-00002.safetensors")
    folder = model_dir(tmp_path / "a", *out)
    assert local_artifact(str(folder), []) == folder
    folder = model_dir(tmp_path / "b", *out, index=SHARDS)
    assert local_artifact(str(folder), []) == folder


# FS-006.6.38
def test_imported_gguf_folder_is_valid_while_its_gguf_is_there(tmp_path):
    folder = model_dir(tmp_path / "m.colibri")
    gguf = tmp_path / "m.gguf"
    for target in (str(gguf), "../m.gguf"):
        gguf.write_text("GGUF")
        (folder / "gguf.json").write_text(json.dumps({"gguf": target}))
        assert local_artifact(str(folder), []) == folder
        gguf.unlink()
        found, why = find_artifact(str(folder), [])
        assert found is None and "m.gguf" in why
    (folder / "gguf.json").write_text("{}")
    assert "gguf.json cannot be read" in find_artifact(str(folder), [])[1]


# FS-006.6.38
def test_shards_split_across_drives(monkeypatch, tmp_path):
    folder = model_dir(tmp_path / "m", SHARDS[0], index=SHARDS)
    other = tmp_path / "drive2"
    other.mkdir()
    safetensors(other / SHARDS[1])
    assert local_artifact(str(folder), []) is None
    monkeypatch.setenv("COLI_MODEL_DIRS", f"{tmp_path / 'none'}; {other}")
    assert local_artifact(str(folder), []) == folder
    # vLLM reads snapshots too, and knows nothing of Colibrì's variable.
    _snapshot(tmp_path, "org/m", files=("config.json", SHARDS[0]))
    assert local_artifact("org/m", [tmp_path]) is None


# FS-006.6.48
@pytest.mark.skipif(
    not hasattr(os, "geteuid") or os.geteuid() == 0, reason="needs file permissions"
)
def test_a_locked_drive_does_not_hide_the_next(monkeypatch, tmp_path):
    folder = model_dir(tmp_path / "m", SHARDS[0], index=SHARDS)
    locked, other = tmp_path / "locked", tmp_path / "drive2"
    locked.mkdir()
    other.mkdir()
    safetensors(other / SHARDS[1])
    monkeypatch.setenv("COLI_MODEL_DIRS", f"{locked};{other}")
    locked.chmod(0)
    try:
        assert find_artifact(str(folder), []) == (folder, None)
    finally:
        locked.chmod(0o755)


# FS-006.6.38, FS-006.6.39
def test_pytorch_weights(tmp_path):
    folder = model_dir(tmp_path / "m")
    (folder / "pytorch_model.bin").write_text("x")
    assert local_artifact(str(folder), []) == folder
    (folder / "pytorch_model.bin").write_text("")
    assert "is cut short" in find_artifact(str(folder), [])[1]


# FS-006.6.39
def test_truncated_safetensors(tmp_path):
    folder = model_dir(tmp_path / "m")
    weights = safetensors(folder / "model.safetensors", declared=100, held=99)
    found, why = find_artifact(str(folder), [])
    assert found is None and "model.safetensors is cut short" in why
    safetensors(weights, declared=100, held=120)
    assert local_artifact(str(folder), []) == folder
    for raw in (b"", b"\x02\x00", b"\xff" * 8 + b"{}"):
        weights.write_bytes(raw)
        assert "is cut short" in find_artifact(str(folder), [])[1]
    weights.write_bytes((2).to_bytes(8, "little") + b"[]")
    assert "model.safetensors cannot be read" in find_artifact(str(folder), [])[1]


# FS-006.6.43: another model's shards in COLI_MODEL_DIRS change nothing
def test_other_drives_only_supply_what_the_model_calls_for(monkeypatch, tmp_path):
    drive = tmp_path / "drive2"
    drive.mkdir()
    monkeypatch.setenv("COLI_MODEL_DIRS", str(drive))
    for name in SHARDS:
        safetensors(drive / name)
    config_only = model_dir(tmp_path / "a")
    assert "no model weights" in find_artifact(str(config_only), [])[1]
    begun = model_dir(tmp_path / "b", SHARDS[0])  # no index: its names call for 2
    assert local_artifact(str(begun), []) == begun
    (drive / SHARDS[0]).unlink()
    single = model_dir(tmp_path / "c", "model.safetensors")
    assert local_artifact(str(single), []) == single


# FS-006.6.44
def test_only_a_whole_separate_table_stands_in_for_the_last_part(tmp_path):
    for i in (1, 2):
        (tmp_path / f"my-ngram-m-0000{i}-of-00003.gguf").write_text("GGUF")
    first = tmp_path / "my-ngram-m-00001-of-00003.gguf"
    assert "00003-of-00003" in find_artifact(str(first), [])[1]
    table = tmp_path / "table-ngram.gguf"
    table.write_text("")
    assert "00003-of-00003" in find_artifact(str(first), [])[1]
    table.write_text("GGUF")
    assert local_artifact(str(first), []) == first


# FS-006.6.46
@pytest.mark.skipif(
    not hasattr(os, "geteuid") or os.geteuid() == 0, reason="needs file permissions"
)
def test_unreadable_folder_is_a_reason(tmp_path):
    folder = model_dir(tmp_path / "locked" / "m", "model.safetensors")
    folder.chmod(0)
    try:
        found, why = find_artifact(str(folder), [])
        assert found is None and why == f"{folder} cannot be read"
        folder.parent.chmod(0)
        assert find_artifact(str(folder), []) == (None, None)
        with pytest.raises(AnalyzerError):
            analyze(str(folder), offline=True)
    finally:
        folder.parent.chmod(0o755)
        folder.chmod(0o755)

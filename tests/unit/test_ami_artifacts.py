import json

from relaylm.ami.artifacts import local_artifact, search_roots


def _snapshot(root, repo, rev="abc", files=("config.json",), main=True):
    repo_dir = root / f"models--{repo.replace('/', '--')}"
    snap = repo_dir / "snapshots" / rev
    for name in files:
        (snap / name).parent.mkdir(parents=True, exist_ok=True)
        (snap / name).write_text("{}")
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
    (snap / "b.safetensors").write_text("")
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
    flat.write_text("")
    assert local_artifact("unsloth/M-GGUF Q4_K_M", [tmp_path]) == flat
    folder = tmp_path / "my model"
    folder.mkdir()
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
    flat.write_text("")
    assert local_artifact("Qwen/Qwen3-8B Q4_K_M", [tmp_path]) == flat

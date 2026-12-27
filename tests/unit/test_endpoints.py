import json
from dataclasses import replace

import pytest

from relaylm.ami import endpoints
from relaylm.ami.endpoints import InferenceEndpoint


@pytest.fixture(autouse=True)
def registry(monkeypatch, tmp_path):
    monkeypatch.setattr(endpoints, "CONFIG_DIR", tmp_path)
    return tmp_path / "endpoints.json"


def ep(backend="colibri", port=8001, model="org/Big", started=2.0, pid=None):
    url = f"http://127.0.0.1:{port}/v1"
    return InferenceEndpoint(backend, model, model, url, url, 4096, 700.0, started, pid)


# FS-010.6.8
def test_same_host_url_keeps_one_record(registry):
    endpoints.register(ep(model="org/A"))
    endpoints.register(ep(model="org/B"))
    assert [e.model for e in endpoints.load()] == ["org/B"]
    assert not list(registry.parent.glob("*.tmp"))


# FS-010.6.8
def test_malformed_registry_reads_empty(registry):
    registry.write_text("{not json")
    assert endpoints.load() == []
    registry.write_text(json.dumps([{"backend": "x"}]))
    assert endpoints.load() == []


def test_unregister_by_backend(registry):
    endpoints.register(ep("vllm", 8000, started=1.0))
    endpoints.register(ep("colibri", 8001))
    endpoints.unregister([ep("colibri", 8001)])
    assert [e.backend for e in endpoints.load()] == ["vllm"]


# FS-010.6.4
def test_primary_is_the_latest_started():
    old, new = ep("vllm", 8000, started=1.0), ep("colibri", 8001, started=5.0)
    assert endpoints.primary([new, old]) == new


# FS-010.6.3
# FS-010.6.6
def test_live_keeps_answering_coli_and_drops_the_rest(monkeypatch):
    up = {"http://127.0.0.1:8001/v1": "org/Big", "http://127.0.0.1:8002/v1": "x"}
    monkeypatch.setattr(endpoints, "served_id", lambda url: up.get(url))
    alive = ep(pid=11)
    dead = ep(port=8003)  # answers nothing
    recycled = ep(port=8002, model="x", pid=12)  # pid is no longer coli
    renamed = ep(port=8002, model="org/Other")  # another model on the port
    kept, dropped = endpoints.live(
        [alive, dead, recycled, renamed], pid_ok=lambda pid: pid == 11
    )
    assert kept == [alive]
    assert dropped == [dead, recycled, renamed]


# FS-011.6.10
def test_a_recycled_pid_is_not_ours_on_windows(monkeypatch):
    monkeypatch.setattr(endpoints, "served_id", lambda url: "org/Big")
    monkeypatch.setattr(endpoints.process, "started_at", lambda pid: 500)
    ours = replace(ep(pid=11), pid_started=500)
    recycled = replace(ep(port=8002, pid=11), pid_started=400)
    kept, dropped = endpoints.live([ours, recycled], pid_ok=lambda pid: True)
    assert (kept, dropped) == ([ours], [recycled])


def test_an_older_version_can_read_the_registry(registry):
    endpoints.register(ep())
    assert "pid_started" not in registry.read_text()
    endpoints.register(replace(ep(pid=11), pid_started=500))
    assert endpoints.load()[0].pid_started == 500

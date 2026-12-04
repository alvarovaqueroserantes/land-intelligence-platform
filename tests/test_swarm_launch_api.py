"""Phase C — cockpit swarm launch API (start / stop / status).

Hermetic: the spawn primitive is mocked so no real daemon/worker starts; we
assert the *composed env* (country focus + provider + forced google land
filter), the PID-file bookkeeping, and the route status-code contract.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import src.api.swarm_service as svc
from src.api import app as api_app_module


class _FakeProc:
    def __init__(self, pid: int) -> None:
        self.pid = pid


@pytest.fixture()
def tmp_pidfiles(monkeypatch, tmp_path: Path):
    monkeypatch.setattr(svc, "LOG_DIR", tmp_path / "logs")
    monkeypatch.setattr(svc, "SWARM_PID_FILE", tmp_path / "logs" / "swarm.pid")
    monkeypatch.setattr(svc, "WORKER_PIDS_FILE", tmp_path / "logs" / "worker.pids")
    monkeypatch.setattr(svc, "REGIONS_DIR", tmp_path / "regions")
    monkeypatch.setattr(svc, "_shared_env", lambda **_: {"CLAUDE_API_KEY": "x"})
    return tmp_path


# ── env composition ─────────────────────────────────────────────────────────
def test_compose_env_applies_country_focus_and_provider(tmp_pidfiles):
    env = svc._compose_env(
        countries=["MY", "TH"],
        provider="deepseek",
        geo_provider="google",
        web_search_providers=["serper", "brave", "deepseek_ddg"],
        mode="live",
        hours=8,
    )
    assert env["REOS_SWARM_COUNTRY_ALLOWLIST"] == "MY,TH"
    assert env["REOS_SWARM_LAND_FILTER"] == "google"  # forced — allowlist needs it
    assert env["REOS_LANDINTEL_LLM_PROVIDER"] == "deepseek"
    assert env["REOS_SWARM_MODE"] == "live"
    assert env["REOS_SWARM_MAX_RUNTIME_HOURS"] == "8"
    assert env["REOS_SWARM_REGION_SOURCE"] == "global"
    # profile knobs survive (cost levers from se_asia_full)
    assert env["REOS_LANDINTEL_TIER_SCHEDULE_KM"] == "25,50"
    # inherited keys survive
    assert env["CLAUDE_API_KEY"] == "x"


# ── validation ──────────────────────────────────────────────────────────────
def test_start_rejects_empty_countries(tmp_pidfiles):
    with pytest.raises(ValueError, match="at least one country"):
        svc.start_swarm_run(countries=[], provider="claude")


def test_start_rejects_bad_provider(tmp_pidfiles):
    with pytest.raises(ValueError, match="provider"):
        svc.start_swarm_run(countries=["MY"], provider="gemini")


def test_start_rejects_bad_mode(tmp_pidfiles):
    with pytest.raises(ValueError, match="mode"):
        svc.start_swarm_run(countries=["MY"], provider="claude", mode="dry")


# ── happy path ──────────────────────────────────────────────────────────────
def test_start_spawns_and_writes_pidfiles(monkeypatch, tmp_pidfiles):
    spawned: list[list[str]] = []
    pids = iter([4242, 9999])

    def _fake_spawn(args, *, env, log_path, detached=True):
        spawned.append(args)
        return _FakeProc(next(pids))

    monkeypatch.setattr(svc, "_spawn_process", _fake_spawn)
    out = svc.start_swarm_run(countries=["MY"], provider="claude", mode="shadow", workers=1, hours=6)

    assert out["started"] is True
    assert out["workerPids"] == [4242]  # worker spawns first
    assert out["daemonPid"] == 9999
    assert out["countries"] == ["MY"]
    # worker then daemon, daemon carries --max-hours
    assert spawned[0][:2] == ["-m", "src.runtime.academy.worker"]
    assert spawned[1][:2] == ["-m", "src.runtime.swarm"]
    assert "--max-hours" in spawned[1]
    # PID files written
    assert svc.SWARM_PID_FILE.read_text().strip() == "9999"
    assert "4242" in svc.WORKER_PIDS_FILE.read_text()


def test_start_conflicts_when_already_running(monkeypatch, tmp_pidfiles):
    monkeypatch.setattr(svc, "_spawn_process", lambda *a, **k: _FakeProc(os.getpid()))
    svc.start_swarm_run(countries=["MY"], provider="claude", mode="shadow")  # writes our live pid
    with pytest.raises(ValueError, match="already active"):
        svc.start_swarm_run(countries=["TH"], provider="claude", mode="shadow")


def test_status_reflects_live_pid(tmp_pidfiles):
    svc.LOG_DIR.mkdir(parents=True, exist_ok=True)
    svc.SWARM_PID_FILE.write_text(str(os.getpid()))  # our own (live) pid
    status = svc.swarm_run_status()
    assert status["running"] is True
    assert status["daemonPid"] == os.getpid()


def test_status_safe_when_nothing_running(tmp_pidfiles):
    status = svc.swarm_run_status()
    assert status["running"] is False
    assert status["daemonPid"] is None


def test_stop_clears_pidfiles(tmp_pidfiles):
    svc.LOG_DIR.mkdir(parents=True, exist_ok=True)
    svc.SWARM_PID_FILE.write_text("123456789")  # almost-certainly-dead pid
    svc.WORKER_PIDS_FILE.write_text("987654321\n")
    out = svc.stop_swarm_run()
    assert out["stopped"] is True
    assert not svc.SWARM_PID_FILE.exists()
    assert not svc.WORKER_PIDS_FILE.exists()


# ── route contract ──────────────────────────────────────────────────────────
def test_route_start_returns_payload(monkeypatch):
    client = TestClient(api_app_module.app)
    monkeypatch.setattr(
        "src.api.swarm_service.start_swarm_run",
        lambda **kw: {"started": True, **kw},
    )
    resp = client.post("/api/v1/swarm/run", json={"countries": ["MY", "TH"], "provider": "deepseek"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["started"] is True
    assert body["countries"] == ["MY", "TH"]
    assert body["provider"] == "deepseek"


def test_route_start_conflict_maps_to_409(monkeypatch):
    client = TestClient(api_app_module.app)

    def _raise(**_):
        raise ValueError("A swarm run is already active — stop it first.")

    monkeypatch.setattr("src.api.swarm_service.start_swarm_run", _raise)
    resp = client.post("/api/v1/swarm/run", json={"countries": ["MY"]})
    assert resp.status_code == 409


def test_route_start_bad_input_maps_to_400(monkeypatch):
    client = TestClient(api_app_module.app)

    def _raise(**_):
        raise ValueError("provider must be one of ['claude', 'deepseek']")

    monkeypatch.setattr("src.api.swarm_service.start_swarm_run", _raise)
    resp = client.post("/api/v1/swarm/run", json={"countries": ["MY"]})
    assert resp.status_code == 400


def test_route_run_status(monkeypatch):
    client = TestClient(api_app_module.app)
    monkeypatch.setattr(
        "src.api.swarm_service.swarm_run_status",
        lambda: {"running": False, "daemonPid": None, "workerPids": [], "posture": {}},
    )
    resp = client.get("/api/v1/swarm/run-status")
    assert resp.status_code == 200
    assert resp.json()["running"] is False

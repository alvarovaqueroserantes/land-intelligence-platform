"""Phase 1 — discovery-integrity regression guards.

Hermetic (no network, no spend). Covers the run-log-confirmed correctness fixes:

  * run_ref uniqueness — the swarm's concurrent fan-out no longer collides on a
    bare UTC-second timestamp (12 desks in one second → one run_ref string).
  * cell_ledger atomic claim — the check→execute→mark TOCTOU gap is closed;
    concurrent runs of the same cell can't both execute; a stale claim (crashed
    worker) is reclaimable after the TTL; a ledger fault degrades to at-least-once.
  * SpatialMicrostructureAgent reads the canonical ``predictive_anchors`` key the
    orchestrator actually writes (previously a permanent no-op reading a key
    nothing set), with the legacy ``catalyst_scout`` key still accepted.
  * Google geo providers carry a fast-fail circuit — a 403/401 hard-disables the
    provider for the process (killing the observed 403 storm); transient errors
    trip a bounded cooldown after N consecutive failures; success resets it.
"""
from __future__ import annotations

import asyncio
import threading

import httpx
import pytest

from src.runtime.swarm import cell_ledger


# ── run_ref uniqueness ───────────────────────────────────────────────────────
def test_generate_run_ref_is_unique_within_same_second() -> None:
    from src.agentic_layer.land_discovery_orchestrator import _generate_run_ref

    refs = {_generate_run_ref() for _ in range(200)}
    # Bare second-resolution timestamps would collapse 200 same-second calls to a
    # handful of distinct strings; the salt guarantees uniqueness.
    assert len(refs) == 200
    assert all(len(r.split("-")) == 2 and r.split("-")[0].endswith("Z") for r in refs)


def test_generate_run_ref_unique_under_concurrency() -> None:
    from src.agentic_layer.land_discovery_orchestrator import _generate_run_ref

    out: list[str] = []
    lock = threading.Lock()

    def _worker() -> None:
        r = _generate_run_ref()
        with lock:
            out.append(r)

    threads = [threading.Thread(target=_worker) for _ in range(12)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(set(out)) == 12  # the observed 12-way fan-out no longer collides


# ── cell_ledger atomic claim (TOCTOU) ────────────────────────────────────────
def test_try_claim_grants_once_then_blocks(tmp_path) -> None:
    key = cell_ledger.cell_key(country_iso2="MY", asset_class="industrial_land", h3_cell="abc")
    assert cell_ledger.try_claim(key, state_dir=tmp_path) is True
    # A second claim while the first is in-flight loses.
    assert cell_ledger.try_claim(key, state_dir=tmp_path) is False
    # An in-progress claim is NOT a completed result.
    assert cell_ledger.get_completed(key, state_dir=tmp_path) is None


def test_try_claim_blocks_after_completion(tmp_path) -> None:
    key = cell_ledger.cell_key(country_iso2="MY", asset_class="residential_land", h3_cell="xyz")
    assert cell_ledger.try_claim(key, state_dir=tmp_path) is True
    cell_ledger.mark_completed(key, {"run_ref": "r1", "counts": {}}, state_dir=tmp_path)
    assert cell_ledger.get_completed(key, state_dir=tmp_path) is not None
    # Completed today → no re-claim.
    assert cell_ledger.try_claim(key, state_dir=tmp_path) is False


def test_try_claim_reclaims_stale_claim(tmp_path) -> None:
    key = cell_ledger.cell_key(country_iso2="TH", asset_class="commercial", h3_cell="c1")
    assert cell_ledger.try_claim(key, state_dir=tmp_path, ttl_seconds=0.0) is True
    # ttl_seconds=0 → the prior claim is immediately stale and reclaimable
    # (models a crashed worker not wedging the cell for the rest of the day).
    assert cell_ledger.try_claim(key, state_dir=tmp_path, ttl_seconds=0.0) is True


def test_try_claim_is_exclusive_under_concurrency(tmp_path) -> None:
    key = cell_ledger.cell_key(country_iso2="VN", asset_class="mixed", h3_cell="v9")
    wins: list[bool] = []
    lock = threading.Lock()
    barrier = threading.Barrier(8)

    def _worker() -> None:
        barrier.wait()  # maximise contention on the check-then-act
        won = cell_ledger.try_claim(key, state_dir=tmp_path)
        with lock:
            wins.append(won)

    threads = [threading.Thread(target=_worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sum(1 for w in wins if w) == 1  # exactly one worker executes the cell


def test_legacy_marker_without_status_reads_as_completed(tmp_path) -> None:
    # Markers written before the status field existed must still block re-runs.
    key = cell_ledger.cell_key(country_iso2="MY", asset_class="legacy", h3_cell="L1")
    path = cell_ledger._ledger_path(tmp_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('{"%s": {"run_ref": "old", "marked_at": "2026-01-01T00:00:00+00:00"}}' % key)
    assert cell_ledger.get_completed(key, state_dir=tmp_path) is not None
    assert cell_ledger.try_claim(key, state_dir=tmp_path) is False


# ── SpatialMicrostructure canonical state key ────────────────────────────────
def test_spatial_microstructure_reads_predictive_anchors() -> None:
    from src.agentic_layer.agents.spatial_microstructure import SpatialMicrostructureAgent

    anchors = [
        {"project_name": "Port A", "latitude": 1.5, "longitude": 103.7, "announced_budget_usd": 1e9},
        {"project_name": "SEZ C", "latitude": 1.4, "longitude": 20.65958, "announced_budget_usd": 2e9},
    ]
    # The orchestrator writes `predictive_anchors` (not `catalyst_scout`).
    result = asyncio.run(
        SpatialMicrostructureAgent().execute(
            {"country_iso2": "MY", "asset_class": "industrial_land", "predictive_anchors": anchors}
        )
    )
    assert result.get("skipped") is False
    assert result.get("surface") is not None
    assert len(result.get("density_seeds", [])) > 0


def test_spatial_microstructure_legacy_key_still_accepted() -> None:
    from src.agentic_layer.agents.spatial_microstructure import SpatialMicrostructureAgent

    anchors = [
        {"name": "A", "lat": 1.5, "lon": 103.7, "announced_budget_usd": 1e9},
        {"name": "B", "lat": 1.4, "lon": 20.65958, "announced_budget_usd": 2e9},
    ]
    result = asyncio.run(
        SpatialMicrostructureAgent().execute(
            {"country_iso2": "MY", "asset_class": "industrial_land", "catalyst_scout": anchors}
        )
    )
    assert result.get("skipped") is False


# ── Google geo-provider fast-fail circuit ────────────────────────────────────
class _Resp:
    def __init__(self, status_code: int) -> None:
        self.status_code = status_code

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise httpx.HTTPStatusError(
                f"HTTP {self.status_code}", request=httpx.Request("GET", "http://x"), response=self
            )

    def json(self) -> dict:
        return {"ok": True}


class _Client:
    """Minimal httpx.Client stand-in that counts calls and returns a fixed status."""

    calls = 0

    def __init__(self, status_code: int) -> None:
        self._status = status_code

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def get(self, *a, **k):
        type(self).calls += 1
        return _Resp(self._status)

    def post(self, *a, **k):
        type(self).calls += 1
        return _Resp(self._status)


@pytest.fixture(autouse=True)
def _reset_circuits():
    from src.agentic_layer.services.google_apis import reset_google_api_circuits
    from src.runtime.provider_health_emitter import reset_provider_health_emitter

    reset_google_api_circuits()
    reset_provider_health_emitter()
    yield
    reset_google_api_circuits()
    reset_provider_health_emitter()


def test_google_403_hard_disables_after_one_call(monkeypatch) -> None:
    import src.agentic_layer.services.google_apis as g

    calls = {"n": 0}

    class _Cli(_Client):
        def get(self, *a, **k):
            calls["n"] += 1
            return _Resp(403)

    monkeypatch.setattr(g.httpx, "Client", lambda *a, **k: _Cli(403))
    prov = g.GoogleSolarProvider(api_key="x")
    assert prov._get("http://x", params={}) is None  # first call: real 403
    assert prov._get("http://x", params={}) is None  # short-circuited (no HTTP)
    assert prov._get("http://x", params={}) is None
    assert calls["n"] == 1  # only the first 403 hit the network; storm is dead


def test_google_transient_uses_threshold(monkeypatch) -> None:
    import src.agentic_layer.services.google_apis as g

    monkeypatch.setenv("REOS_GOOGLE_API_CB_THRESHOLD", "3")
    calls = {"n": 0}

    class _Cli(_Client):
        def get(self, *a, **k):
            calls["n"] += 1
            return _Resp(503)  # transient

    monkeypatch.setattr(g.httpx, "Client", lambda *a, **k: _Cli(503))
    prov = g.GoogleElevationProvider(api_key="x")
    # A 503 is transient: the breaker only opens after THRESHOLD consecutive.
    for _ in range(5):
        prov._get("http://x", params={})
    # 3 calls hit the network, then the cooldown short-circuits the rest.
    assert calls["n"] == 3


def test_google_success_resets_circuit(monkeypatch) -> None:
    import src.agentic_layer.services.google_apis as g

    monkeypatch.setenv("REOS_GOOGLE_API_CB_THRESHOLD", "3")
    prov = g.GoogleElevationProvider(api_key="x")
    seq = [503, 503, 200, 503]  # success in the middle resets the counter
    idx = {"i": 0}

    class _Cli(_Client):
        def get(self, *a, **k):
            code = seq[idx["i"]]
            idx["i"] += 1
            return _Resp(code)

    monkeypatch.setattr(g.httpx, "Client", lambda *a, **k: _Cli(200))
    # 2 failures, a success (resets), then 1 failure → never reaches threshold=3.
    for _ in range(4):
        prov._get("http://x", params={})
    assert idx["i"] == 4  # all four calls hit the network; circuit never opened

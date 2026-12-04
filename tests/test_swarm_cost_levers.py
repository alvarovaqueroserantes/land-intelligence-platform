"""Phase A — cost levers + concurrency safety.

Covers the load-bearing fixes that make parallel runs safe and the
country-focus path correct:

  * ``BudgetGovernor.try_spend`` is atomic — concurrent desks can never
    overrun the daily ceiling (the gap ``can_spend``+``record`` leaves open).
  * ``RegionSampler`` serialises the visited-set read-modify-persist cycle —
    concurrent ``next_regions`` never hand out the same cell.
  * ``SwarmConfig.from_env`` fails loudly when a country allowlist is paired
    with the offline bbox land filter (it would otherwise silently walk the
    whole continent).
  * The web-evidence Top-N cap (Lever 4) assigns the tail the regional
    baseline instead of a paid Brave fetch.
  * The market-intel disk cache (Lever 1) round-trips a region's profile.
"""

from __future__ import annotations

import threading
from pathlib import Path

import pytest

from src.runtime.swarm.budget import BudgetGovernor
from src.runtime.swarm.config import SwarmConfig
from src.runtime.swarm.region_sampler import RegionSampler


# ── Lever / concurrency: atomic budget ──────────────────────────────────────
def test_try_spend_records_and_respects_ceiling(tmp_path: Path):
    gov = BudgetGovernor(daily_ceiling_units=10.0, state_dir=tmp_path)
    assert gov.try_spend(4.0) is True
    assert gov.spent_today() == 4.0
    assert gov.try_spend(7.0) is False  # would breach — not recorded
    assert gov.spent_today() == 4.0
    assert gov.try_spend(6.0) is True  # exactly fits
    assert gov.spent_today() == 10.0


def test_try_spend_rejects_non_positive(tmp_path: Path):
    gov = BudgetGovernor(daily_ceiling_units=10.0, state_dir=tmp_path)
    assert gov.try_spend(0.0) is False
    assert gov.try_spend(-1.0) is False
    assert gov.spent_today() == 0.0


def test_try_spend_is_atomic_under_threads(tmp_path: Path):
    # 20 threads each try to spend 1 unit against a ceiling of 10 → exactly 10
    # succeed and the ledger lands on the ceiling, never above it.
    gov = BudgetGovernor(daily_ceiling_units=10.0, state_dir=tmp_path)
    results: list[bool] = []
    lock = threading.Lock()
    barrier = threading.Barrier(20)

    def _worker() -> None:
        barrier.wait()
        ok = gov.try_spend(1.0)
        with lock:
            results.append(ok)

    threads = [threading.Thread(target=_worker) for _ in range(20)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert sum(results) == 10  # exactly the ceiling worth succeeded
    assert gov.spent_today() == 10.0  # never overran


# ── concurrency: region sampler lock ────────────────────────────────────────
def test_region_sampler_no_dup_under_threads(tmp_path: Path):
    import h3

    base = list(h3.get_res0_cells())
    cells: list[str] = []
    for b in base:
        cells.extend(h3.cell_to_children(b, 2))
        if len(cells) >= 40:
            break
    sampler = RegionSampler(
        state_dir=tmp_path,
        continent_order=("alpha",),
        cells_by_continent={"alpha": cells[:40]},
        seed=7,
    )
    handed_out: list[str] = []
    lock = threading.Lock()
    barrier = threading.Barrier(8)

    def _worker() -> None:
        barrier.wait()
        for region in sampler.next_regions(2):
            with lock:
                handed_out.append(region.h3_index)

    threads = [threading.Thread(target=_worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    # 8 threads × 2 = 16 cells handed out, every one distinct (no double-hand-out).
    assert len(handed_out) == len(set(handed_out)) == 16


# ── allowlist guard ─────────────────────────────────────────────────────────
def test_allowlist_with_bbox_filter_raises(monkeypatch):
    monkeypatch.setenv("REOS_SWARM_COUNTRY_ALLOWLIST", "MY,TH")
    monkeypatch.setenv("REOS_SWARM_LAND_FILTER", "bbox")
    with pytest.raises(ValueError, match="LAND_FILTER"):
        SwarmConfig.from_env()


def test_allowlist_with_google_filter_ok(monkeypatch):
    monkeypatch.setenv("REOS_SWARM_COUNTRY_ALLOWLIST", "MY,TH")
    monkeypatch.setenv("REOS_SWARM_LAND_FILTER", "google")
    cfg = SwarmConfig.from_env()
    assert cfg.country_allowlist == frozenset({"MY", "TH"})
    assert cfg.land_filter == "google"


def test_no_allowlist_with_bbox_is_fine(monkeypatch):
    monkeypatch.delenv("REOS_SWARM_COUNTRY_ALLOWLIST", raising=False)
    monkeypatch.setenv("REOS_SWARM_LAND_FILTER", "bbox")
    cfg = SwarmConfig.from_env()  # no allowlist → no guard
    assert cfg.country_allowlist == frozenset()


# ── Lever 4: web-evidence Top-N ─────────────────────────────────────────────
def test_web_evidence_top_n_assigns_baseline_to_tail(monkeypatch):
    from src.agentic_layer.land_intel_agent import LandIntelAgent

    fetched: list[str] = []

    def _fake_single(self, listing, **kwargs):
        name = str(listing.get("name", ""))
        fetched.append(name)
        return f"evidence for {name}"

    monkeypatch.setattr(LandIntelAgent, "_fetch_candidate_web_evidence", _fake_single)

    # Bypass __init__ (heavy) — exercise the method on a bare instance.
    agent = LandIntelAgent.__new__(LandIntelAgent)
    candidates = [{"name": f"cand{i}"} for i in range(10)]
    out = agent._fetch_all_candidates_web_evidence(
        candidates, location_label="Region X", testing_mode=False, top_n=3
    )
    # Top-3 got a real fetch; the 7-candidate tail got the baseline string.
    assert len(fetched) == 3
    assert out["cand0"] == "evidence for cand0"
    assert out["cand9"] == "No web evidence found, using regional heuristic baseline"
    assert sum(1 for v in out.values() if v.startswith("No web evidence")) == 7


# ── Lever 1: market-intel cache round-trip ──────────────────────────────────
def test_market_intel_cache_round_trip(monkeypatch, tmp_path):
    from src.agentic_layer.land_intel_agent import LandIntelAgent

    # Redirect the cache under tmp by monkeypatching the path builder.
    def _path(locality_label: str, country: str) -> Path:
        import hashlib

        digest = hashlib.sha256(
            f"{locality_label.strip().lower()}|{country.strip().lower()}".encode()
        ).hexdigest()[:24]
        return tmp_path / f"{digest}.json"

    monkeypatch.setattr(LandIntelAgent, "_market_intel_cache_path", staticmethod(_path))
    agent = LandIntelAgent.__new__(LandIntelAgent)

    assert agent._load_market_intel_cache("Region A", "CountryA") is None  # cold
    profile = {"locality_label": "Region A", "country": "CountryA", "result_count": 3}
    agent._store_market_intel_cache("Region A", "CountryA", profile)
    hit = agent._load_market_intel_cache("Region A", "CountryA")
    assert hit == profile


def test_market_intel_cache_disabled(monkeypatch, tmp_path):
    from src.agentic_layer.land_intel_agent import LandIntelAgent

    monkeypatch.setenv("REOS_LANDINTEL_MARKET_INTEL_CACHE", "0")
    monkeypatch.setattr(
        LandIntelAgent,
        "_market_intel_cache_path",
        staticmethod(lambda a, b: tmp_path / "x.json"),
    )
    agent = LandIntelAgent.__new__(LandIntelAgent)
    agent._store_market_intel_cache("A", "B", {"x": 1})  # no-op when disabled
    assert agent._load_market_intel_cache("A", "B") is None

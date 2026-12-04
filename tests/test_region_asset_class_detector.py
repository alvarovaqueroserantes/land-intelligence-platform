"""A2 — region asset-class detector + conductor wiring.

Hermetic: corpus tier reads the repo's discovery-keyword config; the LLM tier is
exercised with injected stub completions (no model calls, no spend).
"""

from __future__ import annotations

from dataclasses import replace

from src.runtime.swarm.conductor import SwarmConductor
from src.runtime.swarm.config import SwarmConfig
from src.runtime.swarm.region_asset_class_detector import (
    DetectedAssetClass,
    RegionAssetClassDetector,
)

KNOWN = {
    "industrial_land",
    "residential_land",
    "commercial_land",
    "agricultural_land",
    "mixed_development_land",
    "transit_oriented_land",
}


# ── corpus tier (free, deterministic) ────────────────────────────────────────


def test_corpus_tier_ranks_known_categories_with_specialists():
    det = RegionAssetClassDetector(top_k=4)
    out = det.detect(latitude=1.5, longitude=103.7, country_iso2="MY")
    assert len(out) == 4
    assert all(d.has_specialist for d in out)
    assert all(d.category in KNOWN for d in out)
    assert all(d.source == "corpus" for d in out)
    # sorted by descending priority
    assert out == sorted(out, key=lambda d: d.priority, reverse=True)


def test_corpus_tier_honours_country_priority_override():
    det = RegionAssetClassDetector(top_k=6)
    my = {
        d.category: d.priority for d in det.detect(latitude=1.5, longitude=103.7, country_iso2="MY")
    }
    # industrial_land carries an MY country_override priority (0.9) in the corpus
    assert my["industrial_land"] == 0.9


# ── LLM tier (injected) ──────────────────────────────────────────────────────


def _fake_llm(payload: str):
    calls = {"n": 0}

    def _complete(_prompt: str) -> str:
        calls["n"] += 1
        return payload

    _complete.calls = calls  # type: ignore[attr-defined]
    return _complete


def test_llm_tier_surfaces_novel_types_and_maps_canonical():
    llm = _fake_llm(
        '[{"type":"data center land","canonical":null,"rationale":"hyperscale demand"},'
        '{"type":"industrial_land","canonical":"industrial_land","rationale":"logistics"}]'
    )
    det = RegionAssetClassDetector(top_k=5, use_llm=True, llm_complete=llm)
    out = det.detect(latitude=-15.6, longitude=-47.9, country_iso2="BR", continent="south_america")
    by_cat = {d.category: d for d in out}
    assert by_cat["data_center_land"].has_specialist is False  # novel → A3
    assert by_cat["data_center_land"].source == "llm"
    assert by_cat["industrial_land"].has_specialist is True
    # corpus fills the rest (deduped)
    assert len(out) == 5


def test_llm_results_are_cached_per_country():
    llm = _fake_llm('[{"type":"industrial_land","canonical":"industrial_land"}]')
    det = RegionAssetClassDetector(top_k=3, use_llm=True, llm_complete=llm)
    det.detect(latitude=-15.0, longitude=-47.0, country_iso2="BR")
    det.detect(latitude=-10.0, longitude=-50.0, country_iso2="BR")  # same country
    assert llm.calls["n"] == 1  # cached → only one LLM call


def test_llm_garbage_falls_back_to_corpus():
    det = RegionAssetClassDetector(top_k=4, use_llm=True, llm_complete=_fake_llm("not json at all"))
    out = det.detect(latitude=48.8, longitude=2.3, country_iso2="FR")
    assert len(out) == 4
    assert all(d.source == "corpus" for d in out)  # fell back, no crash


def test_detected_to_dict_shape():
    d = DetectedAssetClass(category="industrial_land", priority=0.9, has_specialist=True, source="corpus")
    payload = d.to_dict()
    assert payload["category"] == "industrial_land"
    assert payload["hasSpecialist"] is True
    assert payload["source"] == "corpus"


# ── conductor integration ─────────────────────────────────────────────────────


class _StubKG:
    def get_hints_for_geography(self, *, country_iso2=None, asset_class=None):
        return []


def test_conductor_detection_off_keeps_fixed_asset_classes(tmp_path):
    cfg = replace(SwarmConfig(enabled=True, asset_classes=("industrial_land",), runtime_dir=tmp_path))
    cycle = SwarmConductor(cfg, kg_store=_StubKG()).run_cycle()
    assert {r.asset_class for r in cycle.reports} == {"industrial_land"}
    assert cycle.unsupported_types == []


def test_conductor_detection_on_runs_supported_and_queues_unsupported(tmp_path):
    llm = _fake_llm(
        '[{"type":"data_center_land","canonical":null},'
        '{"type":"logistics_hub_land","canonical":null},'
        '{"type":"industrial_land","canonical":"industrial_land"}]'
    )
    detector = RegionAssetClassDetector(top_k=4, use_llm=True, llm_complete=llm)
    cfg = replace(
        SwarmConfig(enabled=True, runtime_dir=tmp_path, country_iso2="BR"),
        type_detection=True,
    )
    cycle = SwarmConductor(cfg, kg_store=_StubKG(), type_detector=detector).run_cycle()
    ran = {r.asset_class for r in cycle.reports}
    assert "industrial_land" in ran  # supported detected type ran
    assert ran <= KNOWN  # only specialist-backed types ran
    # novel types surfaced for A3
    assert "data_center_land" in cycle.unsupported_types
    assert "logistics_hub_land" in cycle.unsupported_types
    assert "unsupportedTypes" in cycle.to_dict()

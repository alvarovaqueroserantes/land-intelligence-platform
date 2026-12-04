"""Spec 2, Tier-1 item 5 — A2 RegionAssetClassDetector any-country validation.

Proves the region asset-class detector:
  • ranks asset classes for MY (known SE-Asia country),
  • ranks asset classes for an UNSEEN country (BR) and falls back cleanly to
    the corpus tier on garbage / no-LLM,
  • surfaces unsupported (novel) asset classes for A3 dynamic creation.

Hermetic: corpus tier reads the repo config; the LLM tier is exercised with
injected stub completions (no model calls, no spend).
"""
from __future__ import annotations

from src.agentic_layer.specialists._factory import reset_factory_cache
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


def _fake_llm(payload: str):
    calls = {"n": 0}

    def _complete(_prompt: str) -> str:
        calls["n"] += 1
        return payload

    _complete.calls = calls  # type: ignore[attr-defined]
    return _complete


# ── MY (known SE-Asia country) ────────────────────────────────────────────────


def test_detector_ranks_asset_classes_for_my():
    reset_factory_cache()
    det = RegionAssetClassDetector(top_k=4)
    out = det.detect(latitude=1.5, longitude=103.7, country_iso2="MY")
    assert len(out) == 4
    assert all(isinstance(d, DetectedAssetClass) for d in out)
    assert all(d.has_specialist for d in out)
    assert all(d.category in KNOWN for d in out)
    # descending priority
    assert out == sorted(out, key=lambda d: d.priority, reverse=True)
    # MY country-override priority is honoured (industrial_land = 0.9)
    by_cat = {
        d.category: d.priority
        for d in RegionAssetClassDetector(top_k=6).detect(
            latitude=1.5, longitude=103.7, country_iso2="MY"
        )
    }
    assert by_cat["industrial_land"] == 0.9


# ── Unseen country (BR) ───────────────────────────────────────────────────────


def test_detector_ranks_asset_classes_for_unseen_country_corpus_only():
    """No LLM → corpus tier still ranks the supported classes for BR."""
    reset_factory_cache()
    det = RegionAssetClassDetector(top_k=4)
    out = det.detect(latitude=-15.6, longitude=-47.9, country_iso2="BR")
    assert len(out) == 4
    assert all(d.has_specialist for d in out)
    assert all(d.source == "corpus" for d in out)
    assert all(d.category in KNOWN for d in out)


def test_detector_unseen_country_falls_back_on_garbage_llm():
    """A garbage LLM reply must not crash — falls back to the corpus ranking."""
    reset_factory_cache()
    det = RegionAssetClassDetector(top_k=4, use_llm=True, llm_complete=_fake_llm("not json"))
    out = det.detect(latitude=-15.6, longitude=-47.9, country_iso2="BR")
    assert len(out) == 4
    assert all(d.source == "corpus" for d in out)


def test_detector_surfaces_unsupported_types_for_a3():
    """A region-aware LLM may name a novel asset class with no specialist —
    it must be surfaced (has_specialist=False) so A3 can create an expert."""
    reset_factory_cache()
    llm = _fake_llm(
        '[{"type":"data center land","canonical":null,"rationale":"hyperscale demand"},'
        '{"type":"logistics_hub_land","canonical":null,"rationale":"port growth"},'
        '{"type":"industrial_land","canonical":"industrial_land","rationale":"existing"}]'
    )
    det = RegionAssetClassDetector(top_k=6, use_llm=True, llm_complete=llm)
    out = det.detect(latitude=-15.6, longitude=-47.9, country_iso2="BR", continent="south_america")
    by_cat = {d.category: d for d in out}
    # novel asset classes surfaced for A3
    assert by_cat["data_center_land"].has_specialist is False
    assert by_cat["data_center_land"].source == "llm"
    assert by_cat["logistics_hub_land"].has_specialist is False
    # canonical one is supported
    assert by_cat["industrial_land"].has_specialist is True


def test_detector_llm_cached_per_country():
    reset_factory_cache()
    llm = _fake_llm('[{"type":"industrial_land","canonical":"industrial_land"}]')
    det = RegionAssetClassDetector(top_k=3, use_llm=True, llm_complete=llm)
    det.detect(latitude=-15.0, longitude=-47.0, country_iso2="BR")
    det.detect(latitude=-10.0, longitude=-50.0, country_iso2="BR")  # same country
    assert llm.calls["n"] == 1  # one cached LLM call


def test_detected_asset_class_dict_shape_for_cockpit():
    d = DetectedAssetClass(
        category="data_center_land", priority=0.8, has_specialist=False, source="llm",
        rationale="hyperscale demand",
    )
    payload = d.to_dict()
    assert payload["category"] == "data_center_land"
    assert payload["hasSpecialist"] is False
    assert payload["source"] == "llm"
    assert payload["rationale"] == "hyperscale demand"

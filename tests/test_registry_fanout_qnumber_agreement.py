"""S2 — RegistryFanOut universal-ID consensus tests.

When two registries return the same Wikidata Q-number / LEI / OC-ID,
the validator awards a confidence bonus even if the gdv values
diverge slightly. The unified-ID set propagates to FanOutVerdict so
downstream callers (KG persistence) can store cross-source ID
agreement.
"""
from __future__ import annotations

from typing import Any

import pytest

from src.agentic_layer.specialists.enrichers._base import PublicRegistryEnricher
from src.agentic_layer.specialists.enrichers.registry_fanout import (
    RegistryFanOut,
)


class _AlphaEnricher(PublicRegistryEnricher):
    """Test enricher #1 — distinct class so `source_tag()` produces a
    distinct tag (the validator counts agreement per-source, not
    per-instance)."""
    def __init__(self, proxy: dict[str, Any] | None) -> None:
        self._proxy = proxy

    def lookup(self, candidate: dict[str, Any]) -> dict[str, Any] | None:  # noqa: ARG002
        return self._proxy


class _BetaEnricher(PublicRegistryEnricher):
    """Test enricher #2 — distinct class."""
    def __init__(self, proxy: dict[str, Any] | None) -> None:
        self._proxy = proxy

    def lookup(self, candidate: dict[str, Any]) -> dict[str, Any] | None:  # noqa: ARG002
        return self._proxy


def _alpha(proxy: dict[str, Any] | None) -> _AlphaEnricher:
    return _AlphaEnricher(proxy)


def _beta(proxy: dict[str, Any] | None) -> _BetaEnricher:
    return _BetaEnricher(proxy)


def _fanout_with_enrichers(enrichers: list[tuple[PublicRegistryEnricher, str | None]]) -> RegistryFanOut:
    """Build a fanout with a custom enricher list, bypassing the
    module-level _ENRICHERS so test isolation is clean."""
    return RegistryFanOut(enrichers=enrichers)


def _example_site_candidate() -> dict[str, Any]:
    return {
        "company_name": "PeerC Example Site",
        "lat": 1.7, "lon": 20.65958,
        "category": "industrial_land",
    }


# ── QID-only agreement (no gdv in second hit) ──────────────────────────


def test_qid_appears_in_unified_ids_when_only_one_source_emits_it():
    a = _alpha({
        "estimated_gdv": 12000.0,
        "wikidata_qid": "Q1684141",
        "registry_source": "alpha",
    })
    b = _beta({
        "estimated_gdv": 12500.0,
        "registry_source": "beta",
    })

    fanout = _fanout_with_enrichers([(a, "industrial_land"), (b, "industrial_land")])
    verdict = fanout.lookup(_example_site_candidate())
    assert verdict.unified_ids.get("wikidata_qid") == "Q1684141"


# ── QID agreement → confidence bonus ───────────────────────────────────────


def test_two_sources_same_qid_triggers_id_agreement_bonus():
    """When both sources emit the same Q-number, id_agreement_count
    should be 2 and confidence gets +0.05 boost."""
    a = _alpha({
        "estimated_gdv": 12000.0,
        "wikidata_qid": "Q1684141",
        "registry_source": "alpha",
    })
    b = _beta({
        "estimated_gdv": 12100.0,
        "wikidata_qid": "Q1684141",
        "registry_source": "beta",
    })

    fanout = _fanout_with_enrichers([(a, "industrial_land"), (b, "industrial_land")])
    verdict = fanout.lookup(_example_site_candidate())

    assert verdict.id_agreement_count == 2
    assert verdict.unified_ids["wikidata_qid"] == "Q1684141"
    # Both agree within ±15 % so confidence base = 0.80; QID-bonus → 0.85.
    assert verdict.confidence == pytest.approx(0.85, abs=0.01)
    assert any("universal_id_consensus" in w for w in verdict.warnings)


def test_distinct_qids_no_consensus_no_bonus():
    a = _alpha({
        "estimated_gdv": 12000.0,
        "wikidata_qid": "Q1684141",
        "registry_source": "alpha",
    })
    b = _beta({
        "estimated_gdv": 12100.0,
        "wikidata_qid": "Q_other_op",   # different Q-number
        "registry_source": "beta",
    })

    fanout = _fanout_with_enrichers([(a, "industrial_land"), (b, "industrial_land")])
    verdict = fanout.lookup(_example_site_candidate())

    assert verdict.id_agreement_count == 0
    # Both Q-numbers present in unified_ids → setdefault preserves first
    assert "wikidata_qid" in verdict.unified_ids
    # No bonus: confidence stays at base 0.80
    assert verdict.confidence == pytest.approx(0.80, abs=0.01)
    assert not any("universal_id_consensus" in w for w in verdict.warnings)


# ── LEI agreement also works ───────────────────────────────────────────────


def test_two_sources_same_lei_triggers_bonus():
    a = _alpha({
        "estimated_gdv": 1500.0,
        "gleif_lei": "549300T9Y4QH4FHWVB68",
        "registry_source": "alpha",
    })
    b = _beta({
        "estimated_gdv": 1550.0,
        "gleif_lei": "549300T9Y4QH4FHWVB68",
        "registry_source": "beta",
    })

    fanout = _fanout_with_enrichers([(a, "industrial_land"), (b, "industrial_land")])
    verdict = fanout.lookup(_example_site_candidate())

    assert verdict.id_agreement_count == 2
    assert verdict.unified_ids["gleif_lei"] == "549300T9Y4QH4FHWVB68"


# ── No IDs at all → empty unified_ids, zero agreement ─────────────────────


def test_no_universal_ids_returns_empty_dict():
    a = _alpha({
        "estimated_gdv": 12000.0,
        "registry_source": "alpha",
    })
    b = _beta({
        "estimated_gdv": 12100.0,
        "registry_source": "beta",
    })

    fanout = _fanout_with_enrichers([(a, "industrial_land"), (b, "industrial_land")])
    verdict = fanout.lookup(_example_site_candidate())

    assert verdict.unified_ids == {}
    assert verdict.id_agreement_count == 0


# ── Backwards compatibility: existing tests not exercising IDs still pass ──


def test_legacy_proxy_without_ids_doesnt_break_fanout():
    """A registry that emits a size proxy but no universal IDs still
    produces a valid FanOutVerdict with empty `unified_ids`."""
    legacy = _alpha({
        "estimated_gdv": 12000.0,
        "size_proxy": 45,
        "registry_source": "legacy registry",
    })
    fanout = _fanout_with_enrichers([(legacy, "industrial_land")])
    verdict = fanout.lookup(_example_site_candidate())

    assert verdict.gdv is not None
    assert verdict.unified_ids == {}

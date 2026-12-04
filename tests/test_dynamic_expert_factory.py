"""A3 — dynamic expert creation (the platform creates its own specialist).

Hermetic: `generated_dir()` is redirected to a per-test tmp dir, and the corpus
+ factory caches are reset around each test, so nothing touches the repo's real
config or leaks between tests. No network / no spend (LLM tier is stubbed).
"""

from __future__ import annotations

from dataclasses import replace

import pytest

from src.agentic_layer.config import keyword_corpus
from src.agentic_layer.specialists._factory import (
    get_specialist_for,
    is_supported_asset_class,
    reset_factory_cache,
    supported_asset_classes,
)
from src.agentic_layer.specialists.dynamic_factory import ExpertFactory
from src.runtime.swarm.conductor import SwarmConductor
from src.runtime.swarm.config import SwarmConfig
from src.runtime.swarm.region_asset_class_detector import RegionAssetClassDetector


@pytest.fixture
def gen_dir(tmp_path, monkeypatch):
    d = tmp_path / "generated"
    monkeypatch.setattr(keyword_corpus, "generated_dir", lambda: d)
    keyword_corpus.reset_cache()
    reset_factory_cache()
    yield d
    keyword_corpus.reset_cache()
    reset_factory_cache()


# ── factory ─────────────────────────────────────────────────────────────────


def test_template_create_persists_and_resolves(gen_dir):
    assert is_supported_asset_class("data_center_land") is False
    spec = ExpertFactory().create("data center land", region_context={"country": "BR"})
    assert spec is not None
    assert spec.category == "data_center_land"  # snake_cased
    assert (gen_dir / "data_center_land.yaml").exists()
    # now resolvable everywhere
    assert is_supported_asset_class("data_center_land") is True
    assert "data_center_land" in supported_asset_classes()
    specialist = get_specialist_for("data_center_land")
    assert type(specialist).__name__ == "GenericLandSpecialist"


def test_factory_never_shadows_canonical(gen_dir):
    assert ExpertFactory().create("industrial_land") is None
    assert not (gen_dir / "industrial_land.yaml").exists()


def test_factory_is_idempotent(gen_dir):
    assert ExpertFactory().create("logistics_hub_land") is not None
    assert ExpertFactory().create("logistics_hub_land") is None  # already generated


def test_llm_draft_used_and_guardrailed(gen_dir):
    # The factory keeps the stable scalar-slot field names (asset_role +
    # *_gdv) but they now carry a development posture and a GDV (gross
    # development value), not a legacy asset role / volume.
    def fake_llm(_prompt):
        return (
            '{"synonyms":["edge data hub","hyperscale plot"],"asset_role":"greenfield",'
            '"osm_tags":["landuse=commercial"],"nace_codes":["68.10"],'
            '"scaled_estimate_gdv":12000000,"min_gdv":1000000,'
            '"max_gdv":999999999999,"rationale":"hyperscale demand"}'
        )

    spec = ExpertFactory(use_llm=True, llm_complete=fake_llm).create("data_center_land")
    assert spec.source == "llm"
    assert "edge data hub" in spec.synonyms
    assert spec.asset_role == "greenfield"  # development posture
    # insane max GDV clamped to the global ceiling
    assert spec.bound_max_gdv <= 5_000_000_000.0
    assert (
        spec.bound_min_gdv <= spec.scaled_estimate_gdv <= spec.bound_max_gdv
    )


def test_generated_specialist_estimates(gen_dir):
    # `scaled_estimate_gdv` is the stable scalar slot — it now carries a
    # representative GDV for the asset class, and the evidence scanner reads an
    # explicit numeric land signal from the candidate's evidence.
    def fake_llm(_prompt):
        return '{"synonyms":["hub plot"],"scaled_estimate_gdv":900,"min_gdv":50,"max_gdv":8000}'

    ExpertFactory(use_llm=True, llm_complete=fake_llm).create("logistics_hub_land")
    sp = get_specialist_for("logistics_hub_land")
    # no evidence → scaled estimate (clamped into band)
    v = sp.estimate_land_value({"company_name": "Devco X"}, evidence_items=[])
    assert v.estimated_gdv == 900.0
    assert v.tier.value == "scaled_estimate"
    # explicit evidence → Tier-1 cited (40 t/day = 1200, within band)
    v2 = sp.estimate_land_value({}, evidence_items=[{"snippet": "about 40 t/day", "url": "http://x"}])
    assert v2.estimated_gdv == 1200.0
    assert v2.tier.value == "web_evidence_cited"


# ── conductor self-extension ─────────────────────────────────────────────────


class _KG:
    def get_hints_for_geography(self, *, country_iso2=None, asset_class=None):
        return []


def test_conductor_auto_creates_expert_then_runs_it_next_cycle(gen_dir, tmp_path):
    def fake_llm(_prompt):
        return '[{"type":"data_center_land","canonical":null},{"type":"industrial_land","canonical":"industrial_land"}]'

    detector = RegionAssetClassDetector(top_k=3, use_llm=True, llm_complete=fake_llm)
    cfg = replace(
        SwarmConfig(enabled=True, runtime_dir=tmp_path / "rt", country_iso2="BR"),
        type_detection=True,
        auto_create_experts=True,
    )
    cond = SwarmConductor(cfg, kg_store=_KG(), type_detector=detector)

    c1 = cond.run_cycle()
    assert "data_center_land" in c1.unsupported_types
    assert "data_center_land" in c1.created_experts
    assert "data_center_land" not in {r.asset_class for r in c1.reports}

    # Same (cached) detector — the conductor re-checks support LIVE, so the
    # now-generated expert runs this cycle and is no longer unsupported.
    c2 = cond.run_cycle()
    assert "data_center_land" in {r.asset_class for r in c2.reports}
    assert c2.unsupported_types == []
    assert "createdExperts" in c2.to_dict()

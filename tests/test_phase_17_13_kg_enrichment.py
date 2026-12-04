"""Phase 17.13 — Knowledge-Graph enrichment regressions.

  17.13-A  KGStore singleton auto-seeds from the reference inventory on
           first creation: ~202 inventory rows become KG entities with
           coords + volume_gdv_known.
  17.13-B  `KGEntity` carries industry_code / lat / lon / address /
           locality / region / volume_gdv_known / source_ids. The
           entity-resolver upsert path propagates these from each
           candidate's `location_identity` instead of dropping them.
  17.13-C  `scripts/kg_visualize.py` is importable and exposes the
           documented CLI surface.
  17.13-D  `step_telemetry["kg_inject"]` carries the per-run KG growth
           metrics (upserted_entities/edges, links_attached, before/after
           counts, deltas) so operators can see KG growth at-a-glance.
"""
from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest


# ---------------------------------------------------------------------------
# 17.13-B — KGEntity schema carries industry_code / coords / address
# ---------------------------------------------------------------------------


def test_kgentity_accepts_new_metadata_fields() -> None:
    """The schema must accept the operator-grade metadata fields without
    raising. `extra="forbid"` means a typo is a hard failure — these
    must be real fields, not arbitrary kwargs."""
    from src.agentic_layer.schemas.knowledge_graph import KGEntity, derive_entity_id

    ent = KGEntity(
        entity_id=derive_entity_id(country_iso2="MY", canonical_name="Test Mill"),
        canonical_name="Test Mill",
        entity_type="company",
        country_iso2="MY",
        asset_class="industrial_land",
        industry_code="10.41",
        industry_label="Prime land mill",
        latitude=1.5,
        longitude=103.7,
        address_line="Lot 123, Jln Industri",
        locality="Example Site",
        region="Region A",
        volume_gdv_known=120.5,
        source_ids=["inv:prime_land_mills:001", "brightdata:mill-1234"],
    )
    s = ent.to_serializable()
    assert s["industry_code"] == "10.41"
    assert s["latitude"] == 1.5
    assert s["longitude"] == 103.7
    assert s["volume_gdv_known"] == 120.5
    assert s["source_ids"] == ["inv:prime_land_mills:001", "brightdata:mill-1234"]


def test_build_entity_for_name_propagates_candidate_metadata() -> None:
    """The entity-resolver's `_build_entity_for_name` helper must pull
    industry_code / lat / lon / address from `candidate.location_identity`
    and the top-level `lat`/`lon`/`location_label` fields when present."""
    from src.agentic_layer.services.kg_store import KGUpserter
    from src.agentic_layer.schemas.knowledge_graph import normalize_canonical_name

    candidate = {
        "candidate_id": "brightdata:maps_provider:example_poultry-capital-berhad:1.98:103.10",
        "lat": 9.919274,
        "lon": 20.72337,
        "location_label": "Lot PTD25740, Batu 4, Jln Air Hitam, 83700 Example Town, Region A",
        "location_identity": {
            "country_iso2": "MY",
            "industry_code": "01.47",
            "industry_label": "Residential development",
            "address_line": "Lot PTD25740, Batu 4, Jln Air Hitam",
            "locality": "Example Town",
            "region": "Region A",
        },
        "category": "secondary",
        "source_type": "inventory_grounded",
        "volume_gdv": 12.5,
    }
    cand_lookup = {normalize_canonical_name("Example Poultry Co Capital Berhad"): candidate}

    entity = KGUpserter._build_entity_for_name(
        "Example Poultry Co Capital Berhad",
        country_iso2=None,
        cand_lookup=cand_lookup,
    )

    assert entity.industry_code == "01.47"
    assert entity.industry_label == "Residential development"
    assert entity.latitude == pytest.approx(9.919274)
    assert entity.longitude == pytest.approx(20.72337)
    assert entity.address_line and "PTD25740" in entity.address_line
    assert entity.locality == "Example Town"
    assert entity.region == "Region A"
    # Inventory-grounded → volume_gdv_known must propagate.
    assert entity.volume_gdv_known == pytest.approx(12.5)
    assert "brightdata:maps_provider" in entity.source_ids[0]
    assert entity.country_iso2 == "MY"
    assert entity.asset_class == "secondary"


def test_build_entity_strips_unknown_locality_and_region() -> None:
    """When `location_identity.locality / region == 'Unknown'`, the
    entity should record None (not the literal string 'Unknown')."""
    from src.agentic_layer.services.kg_store import KGUpserter
    from src.agentic_layer.schemas.knowledge_graph import normalize_canonical_name

    candidate = {
        "candidate_id": "x", "lat": 1.5, "lon": 103.7,
        "location_identity": {
            "country_iso2": "MY",
            "locality": "Unknown",
            "region": "Unknown",
        },
        "category": "industrial_land",
    }
    cand_lookup = {normalize_canonical_name("Foo"): candidate}
    entity = KGUpserter._build_entity_for_name("Foo", country_iso2="MY", cand_lookup=cand_lookup)
    assert entity.locality is None
    assert entity.region is None


def test_upsert_entity_merge_preserves_richer_metadata(tmp_path) -> None:
    """When the same entity is observed twice — first with bare metadata,
    then with rich location identity — the merge must preserve the
    richer values, not overwrite them with the bare observation."""
    from src.agentic_layer.services.kg_store import KGStore
    from src.agentic_layer.schemas.knowledge_graph import KGEntity, derive_entity_id

    store = KGStore(store_path=tmp_path / "kg.json")
    eid = derive_entity_id(country_iso2="MY", canonical_name="Acme Mill")

    # First observation — sparse.
    bare = KGEntity(
        entity_id=eid, canonical_name="Acme Mill", entity_type="company",
        country_iso2="MY", asset_class="industrial_land",
    )
    store.upsert_entity(bare, run_ref="run-1")

    # Second observation — full metadata.
    rich = KGEntity(
        entity_id=eid, canonical_name="Acme Mill", entity_type="company",
        country_iso2="MY", asset_class="industrial_land",
        industry_code="10.41", latitude=1.5, longitude=103.7,
        address_line="Lot 1, Jln Industri", locality="Example Site", region="Region A",
        volume_gdv_known=88.0, source_ids=["inv:001"],
    )
    merged = store.upsert_entity(rich, run_ref="run-2")
    assert merged.industry_code == "10.41"
    assert merged.latitude == 1.5
    assert merged.volume_gdv_known == 88.0
    assert "inv:001" in merged.source_ids

    # Third observation — sparse again. Merge must NOT erase the rich data.
    bare_again = KGEntity(
        entity_id=eid, canonical_name="Acme Mill", entity_type="company",
        country_iso2="MY", asset_class="industrial_land",
    )
    merged2 = store.upsert_entity(bare_again, run_ref="run-3")
    assert merged2.industry_code == "10.41", (
        "Phase 17.13-B — sparse re-observation must NOT clobber existing rich metadata."
    )
    assert merged2.latitude == 1.5
    assert merged2.volume_gdv_known == 88.0


# ---------------------------------------------------------------------------
# 17.13-A — KG inventory seed
# ---------------------------------------------------------------------------


def test_seed_kg_from_inventory_upserts_known_facilities(tmp_path) -> None:
    """Seed the KG from a populated land reference inventory and confirm
    that ≥ 100 entities get upserted with valid metadata.

    The packaged inventory asset ships empty by design (a fresh project KG
    starts empty — commit f84ade73), so this exercises the seed mechanism
    against an explicit populated land inventory that uses the land-native
    ``primary_sources``/``secondary_sources`` section names."""
    from src.agentic_layer.services.kg_store import KGStore
    from src.agentic_layer.services.kg_inventory_seed import seed_kg_from_inventory

    primary_sources = [
        {
            "source_id": f"parcel:primary:{i:03d}",
            "name": f"Industrial Land Parcel {i:03d}",
            "lat": 1.5 + i * 0.001,
            "lon": 103.7 + i * 0.001,
            "country": "CountryA",
            "volume_gdv": 100.0 + i,
        }
        for i in range(120)
    ]
    secondary_sources = [
        {
            "source_id": f"parcel:secondary:{i:03d}",
            "name": f"Residential Land Parcel {i:03d}",
            "lat": 2.0 + i * 0.001,
            "lon": 104.0 + i * 0.001,
            "country": "CountryA",
            "volume_gdv": 50.0 + i,
        }
        for i in range(60)
    ]
    inv = {
        "schema_version": "land-inventory.v1",
        "primary_sources": primary_sources,
        "secondary_sources": secondary_sources,
    }
    inv_path = tmp_path / "land_inventory.json"
    inv_path.write_text(json.dumps(inv), encoding="utf-8")

    store = KGStore(store_path=tmp_path / "kg.json")
    assert store.entity_count() == 0

    counts = seed_kg_from_inventory(store, inventory_path=inv_path)

    assert counts["rows_read"] >= 150, (
        "Phase 17.13-A — the land inventory should ship 150+ rows; got "
        f"{counts['rows_read']}"
    )
    assert counts["upserted"] >= 100, (
        f"Phase 17.13-A — expected ≥ 100 inventory entities upserted; got {counts['upserted']}"
    )
    # Every upserted entity must carry country + asset_class + coords.
    cnt = 0
    for ent in store._entities.values():
        if ent.first_seen_run_ref == "reference_inventory_seed":
            assert ent.country_iso2, "All inventory entities must have country_iso2"
            assert ent.asset_class, "All inventory entities must have asset_class"
            assert ent.latitude is not None and ent.longitude is not None
            cnt += 1
    assert cnt >= 100


def test_seed_kg_is_idempotent(tmp_path) -> None:
    """Re-seeding a KG that already has the inventory must not duplicate
    entities (entity_id is deterministic via canonical_name + country)."""
    from src.agentic_layer.services.kg_store import KGStore
    from src.agentic_layer.services.kg_inventory_seed import seed_kg_from_inventory

    store = KGStore(store_path=tmp_path / "kg.json")
    counts1 = seed_kg_from_inventory(store)
    n1 = store.entity_count()
    counts2 = seed_kg_from_inventory(store)
    n2 = store.entity_count()
    assert n1 == n2, "Re-seed must not duplicate entities (deterministic entity_id)."
    assert counts1["upserted"] == counts2["upserted"]


def test_seed_skips_rows_without_coordinates(tmp_path) -> None:
    """An inventory row without lat/lon is useless as a spatial-resolver
    seed and must be skipped (counted in `skipped_no_coords`)."""
    import tempfile
    from src.agentic_layer.services.kg_store import KGStore
    from src.agentic_layer.services.kg_inventory_seed import seed_kg_from_inventory

    inv = {
        "schema_version": "1",
        "primary_sources": [
            {"source_id": "real-1", "name": "Real Parcel", "lat": 1.5, "lon": 103.7, "country": "CountryA", "volume_gdv": 100},
            {"source_id": "no-coords", "name": "No Coords Parcel", "country": "CountryA"},
            {"source_id": "no-name", "lat": 1.5, "lon": 103.7, "country": "CountryA"},
        ],
    }
    inv_path = tmp_path / "inv.json"
    inv_path.write_text(json.dumps(inv), encoding="utf-8")
    store = KGStore(store_path=tmp_path / "kg.json")
    counts = seed_kg_from_inventory(store, inventory_path=inv_path)
    assert counts["upserted"] == 1
    assert counts["skipped_no_coords"] >= 1
    assert counts["skipped_no_name"] >= 1


def test_seed_disabled_by_env(tmp_path, monkeypatch) -> None:
    """`REOS_KG_INVENTORY_SEED_ENABLED=false` disables seeding."""
    from src.agentic_layer.services.kg_store import KGStore
    from src.agentic_layer.services.kg_inventory_seed import seed_kg_from_inventory

    monkeypatch.setenv("REOS_KG_INVENTORY_SEED_ENABLED", "false")
    store = KGStore(store_path=tmp_path / "kg.json")
    counts = seed_kg_from_inventory(store)
    assert counts["upserted"] == 0
    assert store.entity_count() == 0


def test_default_kg_store_seeds_on_first_creation(tmp_path, monkeypatch) -> None:
    """The singleton entrypoint should fire the seed exactly once on
    first creation. After that the cached singleton is returned.

    The packaged inventory ships empty by design (fresh project KG starts
    empty), so we point the seed's default inventory path at a populated
    land inventory to verify the singleton pre-warm path."""
    from src.agentic_layer.services import kg_store as kg_store_module

    # Populated land inventory for the default-seed path.
    inv = {
        "schema_version": "land-inventory.v1",
        "primary_sources": [
            {
                "source_id": f"parcel:primary:{i:03d}",
                "name": f"Industrial Land Parcel {i:03d}",
                "lat": 1.5 + i * 0.001,
                "lon": 103.7 + i * 0.001,
                "country": "CountryA",
                "volume_gdv": 100.0 + i,
            }
            for i in range(10)
        ],
    }
    inv_path = tmp_path / "reference_parcels_inventory.json"
    inv_path.write_text(json.dumps(inv), encoding="utf-8")
    monkeypatch.setattr(
        "src.spatial_metric.reference_inventory.DEFAULT_INVENTORY_PATH", inv_path
    )

    # Force the singleton to point at a temp file so we don't pollute
    # the real cache/kg_store/v1.json.
    monkeypatch.setattr(
        kg_store_module.config.Paths, "CACHE_DIR", tmp_path
    )
    kg_store_module.reset_default_kg_store()
    store = kg_store_module.get_default_kg_store()
    assert store.entity_count() > 0, (
        "Phase 17.13-A — first singleton creation must auto-seed the inventory."
    )

    # Re-getting the singleton must NOT re-seed (the stored count stays).
    store_again = kg_store_module.get_default_kg_store()
    assert store_again is store
    assert store_again.entity_count() == store.entity_count()

    kg_store_module.reset_default_kg_store()


# ---------------------------------------------------------------------------
# 17.13-C — kg_visualize CLI surface
# ---------------------------------------------------------------------------


def test_kg_visualize_script_exists_and_is_executable() -> None:
    """The CLI script must exist at the documented path and define the
    canonical functions."""
    import importlib.util

    script_path = Path(__file__).resolve().parents[1] / "scripts" / "kg_visualize.py"
    assert script_path.exists(), f"Phase 17.13-C — script missing at {script_path}"
    spec = importlib.util.spec_from_file_location("kg_visualize", script_path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    for fn in ("parse_args", "load_kg", "compute_degree", "filter_kg",
               "render_html", "render_svg", "main"):
        assert hasattr(mod, fn), f"kg_visualize.py must expose {fn}()."


def test_kg_visualize_filter_and_render(tmp_path) -> None:
    """End-to-end: build a minimal KG file, run filter_kg + render_html
    + render_svg, and verify the output paths are written and non-empty."""
    import importlib.util

    script_path = Path(__file__).resolve().parents[1] / "scripts" / "kg_visualize.py"
    spec = importlib.util.spec_from_file_location("kg_visualize", script_path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)

    kg = {
        "schema_version": "1.0.0",
        "entities": {
            "ent-A": {"entity_id": "ent-A", "canonical_name": "A", "entity_type": "company",
                      "country_iso2": "MY", "asset_class": "industrial_land",
                      "industry_code": "10.41", "latitude": 1.5, "longitude": 103.7},
            "ent-B": {"entity_id": "ent-B", "canonical_name": "B", "entity_type": "company",
                      "country_iso2": "ES", "asset_class": "residential_land"},
            "ent-C": {"entity_id": "ent-C", "canonical_name": "C", "entity_type": "company",
                      "country_iso2": "MY", "asset_class": "industrial_land"},
        },
        "edges": [
            {"edge_id": "e1", "subject_id": "ent-A", "object_id": "ent-C",
             "predicate": "COMPETES_FOR_PARCEL_WITH", "confidence": 0.7},
        ],
    }
    # `scripts/kg_visualize.py::filter_kg` is a keyword-only API whose land
    # filter parameter is `asset_class`; pass it verbatim.
    ents, edges = mod.filter_kg(kg, country=None, asset_class=None, min_degree=0)
    assert len(ents) == 3 and len(edges) == 1

    ents_my, _ = mod.filter_kg(kg, country="MY", asset_class=None, min_degree=0)
    assert len(ents_my) == 2
    assert all(e["country_iso2"] == "MY" for e in ents_my.values())

    ents_deg, _ = mod.filter_kg(kg, country=None, asset_class=None, min_degree=1)
    assert "ent-B" not in ents_deg, "min_degree filter must drop isolated nodes"

    out_html = tmp_path / "kg.html"
    out_svg = tmp_path / "kg.svg"
    deg = mod.compute_degree(edges)
    mod.render_html(ents, edges, deg, out_html)
    mod.render_svg(ents, edges, deg, out_svg)
    assert out_html.exists() and out_html.stat().st_size > 1000
    assert out_svg.exists() and out_svg.stat().st_size > 200
    html_text = out_html.read_text()
    assert "d3js.org" in html_text
    assert "A" in html_text


# ---------------------------------------------------------------------------
# 17.13-D — KG growth metrics in step_telemetry
# ---------------------------------------------------------------------------


def test_kg_inject_step_telemetry_present_in_agent_source() -> None:
    """Static-analysis lock: `build_maps_candidate_registry` must wrap the
    KG upsert call with a `step_telemetry.begin("kg_inject")` /
    `set_metrics({...})` / `commit(...)` triple. The metrics dict must
    include the documented growth counters."""
    import pathlib

    src = (
        pathlib.Path(__file__).resolve().parents[1]
        / "src" / "agentic_layer" / "land_intel_agent.py"
    ).read_text(encoding="utf-8")
    start = src.index("def build_maps_candidate_registry(")
    end = src.find("\n    def ", start + 1)
    body = src[start:end] if end > 0 else src[start:]
    assert 'begin("kg_inject")' in body
    for key in ("upserted_entities", "upserted_edges", "kg_links_attached",
                "entity_count_before", "entity_count_after",
                "entity_count_delta", "edge_count_delta"):
        assert f'"{key}"' in body, f"kg_inject metrics must include {key!r}"


def test_step_telemetry_records_kg_inject_status_and_deltas() -> None:
    """Functional: the StepTelemetry collector accepts and round-trips
    the kg_inject step shape we emit from the agent."""
    from src.agentic_layer.services.step_telemetry import StepTelemetry

    telem = StepTelemetry()
    step = telem.begin("kg_inject")
    step.set_metrics({
        "upserted_entities": 5,
        "upserted_edges": 3,
        "kg_links_attached": 18,
        "entity_count_before": 141,
        "entity_count_after": 146,
        "entity_count_delta": 5,
        "edge_count_before": 323,
        "edge_count_after": 326,
        "edge_count_delta": 3,
    })
    step.set_status("ok")
    telem.commit(step)

    snap = telem.to_dict()["kg_inject"]
    assert snap["status"] == "ok"
    assert snap["metrics"]["entity_count_delta"] == 5
    assert snap["metrics"]["kg_links_attached"] == 18


# ---------------------------------------------------------------------------
# Phase 0 - 17.12 invariants must still hold
# ---------------------------------------------------------------------------


def test_phase_invariants_still_present() -> None:
    """Spot-check that every prior phase's load-bearing token is still
    in the agent / KG store source."""
    import pathlib

    src_root = pathlib.Path(__file__).resolve().parents[1] / "src" / "agentic_layer"
    agent_src = (src_root / "land_intel_agent.py").read_text(encoding="utf-8")
    kg_src = (src_root / "services" / "kg_store.py").read_text(encoding="utf-8")

    for token in [
        "_ensure_qualify_llm",
        "_normalize_triage_name",
        "OpenAIBudgetGuard",
        "_step_telemetry",
        "clear_degraded_flag",
        "brightdata_enrichment_provider",
        "inventory_deterministic",
    ]:
        assert token in agent_src, f"Phase invariant '{token}' missing in agent."

    for token in [
        "_build_entity_for_name",
        "upsert_entity",
        "upsert_edge",
        "industry_code",
    ]:
        assert token in kg_src, f"KG store invariant '{token}' missing."

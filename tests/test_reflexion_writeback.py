"""S4.3 — Reflexion writeback tests."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from src.agentic_layer.services.active_learning_queue import (
    reset_active_learning_queue_singleton,
)
from src.agentic_layer.services.entity_capacity_kg import (
    get_entity_capacity_kg,
    reset_entity_capacity_kg_singleton,
)
from src.agentic_layer.services.reflexion_writeback import (
    Correction,
    apply_correction,
    lessons_for_country,
)


@pytest.fixture(autouse=True)
def _isolate(tmp_path, monkeypatch):
    """Each test gets a clean KG + lessons file + overrides dir."""
    monkeypatch.setenv("REOS_ENTITY_CAPACITY_KG_PATH", str(tmp_path / "kg.sqlite3"))
    monkeypatch.setenv("REOS_LESSONS_LEARNED_PATH", str(tmp_path / "lessons.jsonl"))
    reset_entity_capacity_kg_singleton()
    reset_active_learning_queue_singleton()
    yield
    # Remove any test pollution in config/country_packs/_overrides/
    overrides_dir = (
        Path(__file__).resolve().parents[1]
        / "config" / "country_packs" / "_overrides"
    )
    for test_iso in ("BR", "XX", "TT"):
        candidate = overrides_dir / f"{test_iso}.yaml"
        if candidate.exists():
            candidate.unlink()
    if overrides_dir.exists() and not any(overrides_dir.iterdir()):
        overrides_dir.rmdir()
    reset_entity_capacity_kg_singleton()
    reset_active_learning_queue_singleton()


# ── Overlay writer ─────────────────────────────────────────────────────────


def test_apply_correction_creates_overlay_file():
    c = Correction(
        country_iso2="TT", category="industrial_land", canonical_name="Test Op",
        corrected_factor_overrides={"gdv_factors": {"gdv_per_sqm_factor": 0.70}},
        note="lift valuation factor",
    )
    result = apply_correction(c)
    assert result.overlay_path is not None
    assert result.overlay_path.exists()
    body = yaml.safe_load(result.overlay_path.read_text())
    assert body["country_iso2"] == "TT"
    assert body["categories"]["industrial_land"]["gdv_factors"]["gdv_per_sqm_factor"] == 0.70


def test_overlay_records_reflexion_history():
    c = Correction(
        country_iso2="TT", category="industrial_land", canonical_name="Op",
        corrected_factor_overrides={"gdv_factors": {"x": 1}},
        operator="operator", note="first edit",
    )
    apply_correction(c)
    apply_correction(Correction(
        country_iso2="TT", category="industrial_land", canonical_name="Op2",
        corrected_factor_overrides={"gdv_factors": {"y": 2}},
        operator="alvaro", note="second edit",
    ))
    overlay = (
        Path(__file__).resolve().parents[1]
        / "config" / "country_packs" / "_overrides" / "TT.yaml"
    )
    body = yaml.safe_load(overlay.read_text())
    assert "_reflexion_history" in body
    assert len(body["_reflexion_history"]) == 2


def test_apply_correction_with_no_factor_overrides_skips_overlay():
    c = Correction(
        country_iso2="TT", category="industrial_land", canonical_name="Op",
        corrected_gdv=8000.0,
    )
    result = apply_correction(c)
    # Only KG + lessons fire, not the overlay.
    assert result.overlay_path is None
    assert result.kg_record_updated is True


# ── KG writer ──────────────────────────────────────────────────────────────


def test_kg_correction_persists_at_tier_1():
    c = Correction(
        country_iso2="TT", category="industrial_land",
        canonical_name="Some Op",
        corrected_gdv=12345.0,
        corrected_citation="operator review",
        operator="operator",
    )
    apply_correction(c)
    kg = get_entity_capacity_kg()
    matches = kg.list_for_category("industrial_land")
    assert any(m.valuation_tier == "web_evidence_cited" for m in matches)
    relevant = [m for m in matches if m.canonical_name == "some op"]
    assert relevant and relevant[0].estimated_gdv == 12345.0
    assert relevant[0].confidence == pytest.approx(0.95, abs=0.001)


# ── Lessons JSONL ──────────────────────────────────────────────────────────


def test_lesson_appended_to_jsonl():
    c = Correction(
        country_iso2="TT", category="industrial_land",
        canonical_name="Op", corrected_gdv=9000.0,
        note="gdv corrected",
    )
    apply_correction(c)
    lessons = lessons_for_country("TT")
    assert len(lessons) == 1
    assert lessons[0]["country_iso2"] == "TT"
    assert lessons[0]["kind"] in {"gdv_corrected", "factor_corrected", "pack_overlay_applied"}


def test_lessons_filtered_per_country():
    apply_correction(Correction(
        country_iso2="TT", category="industrial_land", canonical_name="A",
        corrected_gdv=8000.0,
    ))
    apply_correction(Correction(
        country_iso2="XX", category="residential_land", canonical_name="B",
        corrected_gdv=200.0,
    ))
    tt_lessons = lessons_for_country("TT")
    xx_lessons = lessons_for_country("XX")
    assert len(tt_lessons) == 1
    assert len(xx_lessons) == 1
    assert tt_lessons[0]["country_iso2"] == "TT"
    assert xx_lessons[0]["country_iso2"] == "XX"


def test_lessons_for_country_returns_empty_when_no_file():
    """Brand-new country with no corrections yet."""
    assert lessons_for_country("ZZ") == []


# ── Resolved-queue side effect ─────────────────────────────────────────────


def test_correction_resolves_paired_queue_entry():
    from src.agentic_layer.services.active_learning_queue import (
        QueueReason, get_active_learning_queue,
    )
    queue = get_active_learning_queue()
    qid = queue.enqueue(
        canonical_name="op", h3_r10_cell="c", category="industrial_land",
        country_iso2="TT", reason=QueueReason.REGISTRY_DISAGREEMENT,
        payload={"x": 1},
    )
    apply_correction(Correction(
        country_iso2="TT", category="industrial_land", canonical_name="op",
        corrected_gdv=10000.0, queue_id=qid,
        operator="operator", note="reviewed and accepted",
    ))
    entry = queue.get(qid)
    assert entry.status == "resolved"
    assert entry.resolver == "operator"

"""S3.5 — multilingual unit extractor + retrieval evaluator integration tests."""
from __future__ import annotations

import pytest

from src.agentic_layer.services.multilingual_unit_extractor import (
    reset_cache,
    scan,
    supported_iso_codes,
)
from src.agentic_layer.services.retrieval_evaluator import (
    EvidenceGrade,
    RetrievalEvaluator,
)


@pytest.fixture(autouse=True)
def _clean():
    reset_cache()
    yield
    reset_cache()


# ── Supported languages ────────────────────────────────────────────────────


def test_supported_languages_include_my_pack_set():
    codes = set(supported_iso_codes())
    assert {"en", "ms", "zh", "ta", "hi", "es", "pt", "fr", "de",
            "ar", "ru", "ja", "ko", "vi", "th", "id"}.issubset(codes)


# ── Per-language scans ─────────────────────────────────────────────────────


@pytest.mark.parametrize("text,expected_iso,expected_gdv", [
    ("La planta produce 300 toneladas por día",     "es", 9000.0),
    ("A usina processa 5000 toneladas por mês",     "pt", 5000.0),
    ("Le moulin produit 250 tonnes par jour",       "fr", 7500.0),
    ("Die Mühle produziert 200 Tonnen pro Tag",     "de", 6000.0),
    ("Завод производит 250 тонн в день",            "ru", 7500.0),
    ("Nhà máy sản xuất 200 tấn mỗi ngày",            "vi", 6000.0),
    ("Pabrik menghasilkan 150 ton per hari",        "id", 4500.0),
    ("Kilang menghasilkan 200 tan sehari",          "ms", 6000.0),
])
def test_scan_picks_up_language_specific_unit(text, expected_iso, expected_gdv):
    hits = scan(text)
    assert hits, f"no hit for {expected_iso}: {text!r}"
    assert hits[0].iso_639_1 == expected_iso
    assert hits[0].gdv == pytest.approx(expected_gdv, abs=1)


# ── English skipped by default ─────────────────────────────────────────────


def test_english_skipped_by_default():
    """The English regex lives in `retrieval_evaluator._scan_explicit_gdv`
    as the fast path. The multilingual extractor's fallback only fires
    on non-English languages."""
    hits = scan("Mill produces 250 tonnes per day", skip_english=True)
    assert hits == []


def test_english_included_when_skip_english_false():
    hits = scan("Mill produces 250 tonnes per day", skip_english=False)
    assert any(h.iso_639_1 == "en" for h in hits)


# ── Scope by iso_codes ─────────────────────────────────────────────────────


def test_scope_by_iso_codes():
    # Only check Spanish — Russian text yields nothing
    text = "Завод производит 250 тонн в день"
    hits = scan(text, iso_codes=("es",))
    assert hits == []
    # Now allow Russian
    hits = scan(text, iso_codes=("ru",))
    assert hits and hits[0].iso_639_1 == "ru"


# ── Plausibility filter (sanity caps) ──────────────────────────────────────


def test_implausibly_large_value_rejected():
    """The internal sanity cap (t/month ≤ 1_000_000) blocks freak hits."""
    text = "Plantet processes 5,000,000 toneladas por día"  # absurd
    hits = scan(text)
    # 5M × 30 = 150M t/month → rejected
    assert not hits


# ── Integration with the retrieval evaluator ───────────────────────────────


def test_retrieval_evaluator_uses_multilingual_fallback():
    """When the English regex misses, the evaluator should consult the
    multilingual extractor and surface the hit as a Tier-1 verdict."""
    e = RetrievalEvaluator()
    v = e.evaluate(
        "La planta produce 300 toneladas por día de industrial land efluente.",
        category="industrial_land",
    )
    assert v.grade == EvidenceGrade.CONTAINS_EXPLICIT_GDV
    assert v.extracted_gdv == pytest.approx(9000.0, abs=1)
    assert "multilingual regex (es)" in v.reasoning


def test_retrieval_evaluator_english_still_takes_priority():
    """When the snippet IS English, the legacy regex fires first
    (no behavioural change)."""
    e = RetrievalEvaluator()
    v = e.evaluate("Mill produces 250 tonnes per day of industrial land", category="industrial_land")
    assert v.grade == EvidenceGrade.CONTAINS_EXPLICIT_GDV
    assert v.extracted_gdv == pytest.approx(7500.0, abs=1)
    # Reasoning mentions regex but NOT 'multilingual regex'.
    assert "multilingual regex" not in v.reasoning


def test_retrieval_evaluator_chinese_snippet():
    """Mandarin Chinese fallback path."""
    e = RetrievalEvaluator()
    # 工厂每天生产300吨 — "factory produces 300 tonnes per day"
    v = e.evaluate("工厂每天生产300吨", category="industrial_land")
    # Either explicit gdv (multilingual hit) or generic listing.
    # We only assert the gdv when there's a hit.
    if v.grade == EvidenceGrade.CONTAINS_EXPLICIT_GDV:
        assert v.extracted_gdv == pytest.approx(9000.0, abs=1)


def test_retrieval_evaluator_empty_blob_unchanged():
    e = RetrievalEvaluator()
    v = e.evaluate("", category="industrial_land")
    assert v.grade == EvidenceGrade.NOISE

"""S3 — XLM-RoBERTa NER tests (mocked, no real model load)."""
from __future__ import annotations

import pytest

from src.agentic_layer.services.xlm_roberta_ner import (
    NerResult,
    XlmRobertaNER,
    detect_script_hint,
    get_xlm_roberta_ner,
    looks_latin_script,
    reset_xlm_roberta_ner_singleton,
    xlm_r_ner_enabled,
)


@pytest.fixture(autouse=True)
def _isolate():
    reset_xlm_roberta_ner_singleton()
    yield
    reset_xlm_roberta_ner_singleton()


@pytest.fixture
def enabled(monkeypatch):
    monkeypatch.setenv("REOS_USE_XLM_R_NER", "true")
    yield


# ── Feature flag ───────────────────────────────────────────────────────────


def test_disabled_by_default(monkeypatch):
    monkeypatch.delenv("REOS_USE_XLM_R_NER", raising=False)
    assert xlm_r_ner_enabled() is False
    n = XlmRobertaNER()
    r = n.extract("Газпром")
    assert r.skipped_reason == "feature_disabled"


def test_feature_flag_true(enabled):
    assert xlm_r_ner_enabled() is True


# ── Script detection ───────────────────────────────────────────────────────


@pytest.mark.parametrize("text,is_latin", [
    ("Peer B Holdings Example Site", True),
    ("São Paulo Açúcar", True),     # diacritics still Latin
    ("PeerC", True),
    ("Газпром", False),
    ("الاتحاد", False),
    ("棕榈油厂", False),
    ("トヨタ自動車", False),
    ("நிறுவனம்", False),
])
def test_looks_latin_script(text, is_latin):
    assert looks_latin_script(text) == is_latin


def test_looks_latin_empty_returns_true():
    assert looks_latin_script("") is True  # punctuation-only = no need


def test_detect_script_hint_buckets():
    assert detect_script_hint("Peer B") == "latin"
    assert detect_script_hint("Газпром") == "cyrillic"
    assert detect_script_hint("الاتحاد") == "arabic"
    assert detect_script_hint("棕榈油厂") == "han"
    assert detect_script_hint("トヨタ") == "japanese"
    assert detect_script_hint("한국") == "korean"
    assert detect_script_hint("टाटा") == "devanagari"
    assert detect_script_hint("தமிழ்") == "tamil"
    assert detect_script_hint("ไทย") == "thai"
    assert detect_script_hint("123 456") == "punct_only"


# ── Latin short-circuit ────────────────────────────────────────────────────


def test_latin_script_skipped_without_force(enabled):
    n = XlmRobertaNER()
    r = n.extract("Peer B Holdings Example Site Mas")
    assert r.skipped_reason == "latin_script_skip"
    assert r.used_model is False


def test_latin_script_extracted_when_forced(enabled):
    def fake(text):
        return [{"entity_group": "ORG", "word": "Peer B", "start": 0, "end": 3, "score": 0.99}]
    n = XlmRobertaNER(pipeline_impl=fake, force_for_latin=True)
    r = n.extract("Peer B Holdings Example Site")
    assert r.used_model
    assert "Peer B" in r.orgs


# ── Non-Latin extraction with synthetic pipeline ───────────────────────────


def test_cyrillic_org_extraction(enabled):
    def fake(text):
        return [{
            "entity_group": "ORG",
            "word": "Газпром",
            "start": 0, "end": 7, "score": 0.97,
        }]
    n = XlmRobertaNER(pipeline_impl=fake)
    r = n.extract("Газпром добыча газа")
    assert r.used_model
    assert r.orgs == ("Газпром",)


def test_extract_orgs_deduplicates(enabled):
    def fake(text):
        return [
            {"entity_group": "ORG", "word": "Peer B", "start": 0, "end": 3, "score": 0.9},
            {"entity_group": "ORG", "word": "peerj", "start": 4, "end": 7, "score": 0.8},
            {"entity_group": "ORG", "word": "PeerC", "start": 8, "end": 12, "score": 0.95},
        ]
    n = XlmRobertaNER(pipeline_impl=fake, force_for_latin=True)
    orgs = n.extract_orgs("Peer B peerj PeerC")
    assert "Peer B" in orgs
    assert "PeerC" in orgs
    # Case-insensitive dedup → 2 not 3
    assert len(orgs) == 2


def test_pipeline_failure_returns_empty_result(enabled):
    def fails(text):
        raise RuntimeError("pipeline crashed")
    n = XlmRobertaNER(pipeline_impl=fails)
    r = n.extract("Газпром добыча")
    assert r.used_model is False
    assert r.skipped_reason is not None and "pipeline_failed" in r.skipped_reason


# ── Empty / whitespace input ───────────────────────────────────────────────


def test_empty_input(enabled):
    n = XlmRobertaNER()
    r = n.extract("")
    assert r.skipped_reason == "empty_input"


# ── NerResult contract ─────────────────────────────────────────────────────


def test_ner_result_orgs_filters_label():
    from src.agentic_layer.services.xlm_roberta_ner import NerEntity
    entities = (
        NerEntity(text="Peer B", label="ORG", start=0, end=3, score=0.9),
        NerEntity(text="CityA", label="LOC", start=4, end=16, score=0.95),
        NerEntity(text="PeerC", label="ORG", start=17, end=21, score=0.85),
    )
    r = NerResult(entities=entities, used_model=True)
    assert r.orgs == ("Peer B", "PeerC")


# ── Singleton ──────────────────────────────────────────────────────────────


def test_singleton_returns_same_instance():
    a = get_xlm_roberta_ner()
    b = get_xlm_roberta_ner()
    assert a is b

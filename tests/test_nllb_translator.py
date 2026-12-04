"""S3 — NLLB translator tests (mocked, no real model load)."""
from __future__ import annotations

import pytest

from src.agentic_layer.services.nllb_translator import (
    ISO_639_1_TO_FLORES,
    NllbTranslator,
    TranslationResult,
    get_nllb_translator,
    nllb_enabled,
    reset_nllb_translator_singleton,
)


@pytest.fixture(autouse=True)
def _isolate():
    reset_nllb_translator_singleton()
    yield
    reset_nllb_translator_singleton()


@pytest.fixture
def enabled(monkeypatch):
    monkeypatch.setenv("REOS_USE_NLLB", "true")
    yield


@pytest.fixture
def disabled(monkeypatch):
    monkeypatch.setenv("REOS_USE_NLLB", "false")
    yield


# ── Feature flag ───────────────────────────────────────────────────────────


def test_disabled_by_default_passes_through(disabled):
    t = NllbTranslator()
    r = t.translate("prime land mill", target_iso_639_1="ms")
    assert isinstance(r, TranslationResult)
    assert r.text == "prime land mill"
    assert r.used_model is False
    assert r.fallback_reason == "feature_disabled"


def test_feature_flag_true(enabled):
    assert nllb_enabled() is True


# ── Empty input ────────────────────────────────────────────────────────────


def test_empty_input_returns_empty(enabled):
    t = NllbTranslator()
    r = t.translate("", target_iso_639_1="ms")
    assert r.text == ""
    assert r.fallback_reason == "empty_input"


def test_whitespace_only_input(enabled):
    t = NllbTranslator()
    r = t.translate("   ", target_iso_639_1="ms")
    assert r.fallback_reason == "empty_input"


# ── Unsupported language ───────────────────────────────────────────────────


def test_unsupported_language_passes_through(enabled):
    t = NllbTranslator()
    r = t.translate("hi", target_iso_639_1="xx")
    assert r.fallback_reason and "unsupported_language" in r.fallback_reason
    assert r.text == "hi"


# ── Synthetic translation hook ─────────────────────────────────────────────


def test_synthetic_hook_translates(enabled):
    def synth(text, src, tgt):
        return f"[{tgt}] {text}"
    t = NllbTranslator(translate_impl=synth)
    r = t.translate("prime land mill", target_iso_639_1="ms")
    assert r.used_model
    assert r.text == "[ms] prime land mill"


def test_synthetic_hook_caches_result(enabled):
    calls = {"n": 0}
    def synth(text, src, tgt):
        calls["n"] += 1
        return f"[{tgt}] {text}"
    t = NllbTranslator(translate_impl=synth)
    t.translate("prime land mill", target_iso_639_1="ms")
    t.translate("prime land mill", target_iso_639_1="ms")  # cache hit
    assert calls["n"] == 1


def test_synthetic_hook_failure_falls_back_to_passthrough(enabled):
    def fails(text, src, tgt):
        raise RuntimeError("synthetic failure")
    t = NllbTranslator(translate_impl=fails)
    r = t.translate("prime land mill", target_iso_639_1="ms")
    assert r.fallback_reason == "impl_failed"
    assert r.text == "prime land mill"


# ── Batch translation ──────────────────────────────────────────────────────


def test_translate_batch(enabled):
    def synth(text, src, tgt):
        return f"[{tgt}] {text}"
    t = NllbTranslator(translate_impl=synth)
    results = t.translate_batch(
        ["prime land", "site throughput"], target_iso_639_1="es",
    )
    assert len(results) == 2
    assert all(r.used_model for r in results)
    assert results[0].text == "[es] prime land"


# ── ISO mapping coverage ───────────────────────────────────────────────────


@pytest.mark.parametrize("iso_code", ["en", "ms", "zh", "ta", "hi", "es", "pt", "fr", "de", "ar", "ru", "ja", "ko", "vi", "th", "id"])
def test_iso_to_flores_mapping_includes_my_pack_languages(iso_code):
    assert iso_code in ISO_639_1_TO_FLORES


# ── Singleton ──────────────────────────────────────────────────────────────


def test_singleton_returns_same_instance():
    a = get_nllb_translator()
    b = get_nllb_translator()
    assert a is b


def test_reset_singleton_drops_state():
    a = get_nllb_translator()
    reset_nllb_translator_singleton()
    b = get_nllb_translator()
    assert a is not b

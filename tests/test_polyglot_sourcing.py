"""Polyglot Sourcing unit tests."""
from __future__ import annotations

from typing import Any

from src.agentic_layer.services.polyglot_sourcing import (
    ENGLISH_LANGUAGE_CODE,
    LanguageProfile,
    PolyglotSourcing,
)


class _StubLLM:
    def __init__(self, *, responses: list[str]) -> None:
        self._responses = list(responses)
        self.calls: list[str] = []

    def invoke(self, prompt: Any) -> Any:
        prompt_text = prompt if isinstance(prompt, str) else str(prompt)
        self.calls.append(prompt_text)

        class _R:
            def __init__(self, content: str) -> None:
                self.content = content

        return _R(self._responses.pop(0) if self._responses else "")


def test_resolve_language_falls_back_to_static_hint_when_no_llm() -> None:
    ps = PolyglotSourcing(llm=None)
    profile = ps.resolve_language(country="MY", region_label="Example Site")
    assert profile.code == "ms"
    assert profile.source == "static_hint"


def test_resolve_language_uses_llm_when_available() -> None:
    llm = _StubLLM(
        responses=[
            '{"code": "ca", "name": "Català", "confidence": 0.9}',
        ]
    )
    ps = PolyglotSourcing(llm=llm)
    profile = ps.resolve_language(country="ES", region_label="Barcelona")
    assert profile.code == "ca"
    assert profile.name == "Català"
    assert profile.source == "llm"
    assert profile.confidence == 0.9


def test_resolve_language_caches_per_run() -> None:
    llm = _StubLLM(
        responses=['{"code": "ms", "name": "Bahasa Melayu", "confidence": 0.85}']
    )
    ps = PolyglotSourcing(llm=llm)
    ps.resolve_language(country="MY", region_label="Example Site")
    ps.resolve_language(country="MY", region_label="Example Site")
    # Only one LLM call — the second hits the in-process cache.
    assert len(llm.calls) == 1


def test_resolve_language_falls_back_to_english_for_unknown_country() -> None:
    ps = PolyglotSourcing(llm=None)
    profile = ps.resolve_language(country="XX", region_label="???")
    assert profile.code == ENGLISH_LANGUAGE_CODE
    assert profile.source == "english_default"


def test_translate_queries_skips_english_target() -> None:
    ps = PolyglotSourcing(llm=None)
    queries = ["industrial land Sevilla"]
    out = ps.translate_queries(
        queries, target=LanguageProfile("en", "English", 1.0, "static_hint")
    )
    assert out == queries
    assert ps.telemetry.queries_translated == 0
    assert ps.telemetry.fallback_count == 0


def test_translate_queries_falls_back_when_no_llm() -> None:
    ps = PolyglotSourcing(llm=None)
    queries = ["industrial land Sevilla", "prime land mill Region A"]
    target = LanguageProfile("ms", "Bahasa Melayu", 0.9, "llm")
    out = ps.translate_queries(queries, target=target)
    assert out == queries  # fallback to English on no-LLM
    assert ps.telemetry.fallback_count == 1
    assert ps.telemetry.queries_passed_through_english == 2


def test_translate_queries_via_llm() -> None:
    llm = _StubLLM(
        responses=[
            '{"translations": ["terreno industrial Sevilla", "molino de aceite de palma Region A"]}',
        ]
    )
    ps = PolyglotSourcing(llm=llm)
    target = LanguageProfile("es", "Español", 0.95, "llm")
    out = ps.translate_queries(
        ["industrial land Sevilla", "prime land mill Region A"], target=target
    )
    assert out == ["terreno industrial Sevilla", "molino de aceite de palma Region A"]
    assert ps.telemetry.queries_translated == 2
    assert ps.telemetry.fallback_count == 0


def test_translate_queries_falls_back_on_malformed_llm_response() -> None:
    llm = _StubLLM(responses=["not json at all"])
    ps = PolyglotSourcing(llm=llm)
    target = LanguageProfile("es", "Español", 0.95, "llm")
    out = ps.translate_queries(["industrial land"], target=target)
    assert out == ["industrial land"]
    assert ps.telemetry.fallback_count == 1


def test_translate_queries_recovers_each_slot_on_partial_failure() -> None:
    """If the LLM returns the wrong number of translations, we fall back
    to the originals — never half-translate, never raise."""
    llm = _StubLLM(responses=['{"translations": ["only one"]}'])
    ps = PolyglotSourcing(llm=llm)
    target = LanguageProfile("es", "Español", 0.95, "llm")
    out = ps.translate_queries(["a", "b", "c"], target=target)
    assert out == ["a", "b", "c"]


def test_disabled_sourcing_is_no_op() -> None:
    ps = PolyglotSourcing(llm=_StubLLM(responses=[]), enabled=False)
    profile = ps.resolve_language(country="MY", region_label="Example Site")
    assert profile.code == "en"
    out = ps.translate_queries(["x"], target=profile)
    assert out == ["x"]


def test_telemetry_records_languages_seen() -> None:
    ps = PolyglotSourcing(llm=None)
    ps.resolve_language(country="MY", region_label="Example Site")
    ps.resolve_language(country="ES", region_label="Sevilla")
    ps.resolve_language(country="MY", region_label="Example Site")  # cache hit
    snap = ps.telemetry.to_dict()
    assert snap["languages_resolved"] == 2  # cache hit doesn't recount
    assert set(snap["languages_seen"]) == {"ms", "es"}


def test_llm_response_with_prose_wrapping_extracts_json() -> None:
    """Real LLMs sometimes wrap JSON in prose / code fences — the
    extractor must scan for the first balanced object."""
    llm = _StubLLM(
        responses=[
            'Sure! Here is the answer: ```json\n{"code": "vi", "name": "Tiếng Việt", "confidence": 0.8}\n```',
        ]
    )
    ps = PolyglotSourcing(llm=llm)
    profile = ps.resolve_language(country="VN", region_label="CityM")
    assert profile.code == "vi"

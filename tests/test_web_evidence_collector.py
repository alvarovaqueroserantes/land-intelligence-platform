"""Characterization tests for the web-search primitives extracted into
``WebEvidenceCollector`` (TD-006 / D-011 Phase 2, tests-first).

Written BEFORE the extraction so they pin the Brave-first / DDGS-fallback
cascade and the exponential-backoff retry. A lightweight fake agent stands in
for ``LandIntelAgent`` so the tests touch no network and no LLM.
"""
from __future__ import annotations

import pytest

import src.agentic_layer.services.web_evidence_collector as mod
from src.agentic_layer.services.web_evidence_collector import WebEvidenceCollector


class _Availability:
    def to_dict(self) -> dict[str, str]:
        return {"status": "ready", "message": ""}


class _FakeBrave:
    provider_name = "brave_search"

    def __init__(self, result: dict) -> None:
        self._result = result

    def availability(self) -> _Availability:
        return _Availability()

    def search_web(self, *, query: str, count: int) -> dict:
        return self._result


class _FakeAgent:
    def __init__(self, brave_result: dict) -> None:
        self.web_search_provider = _FakeBrave(brave_result)
        self.search_tool = None  # no LangChain DuckDuckGo fallback in tests


def _collector(brave_result: dict) -> WebEvidenceCollector:
    return WebEvidenceCollector(agent=_FakeAgent(brave_result))


def test_search_web_returns_brave_ok_with_snippet() -> None:
    wc = _collector(
        {"status": "ok", "results": [{"description": "Palm mill near Example Site"}, {"description": "land"}]}
    )
    out = wc.search_web("prime land mill", testing_mode=False)
    assert out["status"] == "ok"
    assert out["provider"] == "brave_search"
    assert out["primary_provider"] == "brave_search"
    assert "Palm mill near Example Site" in out["snippet_preview"]
    assert len(out["results"]) == 2


def test_search_web_empty_is_returned_not_fallen_back() -> None:
    # 'empty' is a terminal Brave status — the cascade returns it without
    # invoking any fallback provider.
    wc = _collector({"status": "empty", "results": []})
    out = wc.search_web("nothing here", testing_mode=False)
    assert out["status"] == "empty"
    assert out["results"] == []
    assert out["snippet_preview"] == ""


def test_backoff_returns_ok_without_sleeping(monkeypatch: pytest.MonkeyPatch) -> None:
    # Isolate the backoff wrapper from the search cascade by stubbing search_web.
    wc = _collector({"status": "ok", "results": [{"description": "x"}]})
    monkeypatch.setattr(wc, "search_web", lambda *a, **k: {"status": "ok", "results": []})

    def _no_sleep(_seconds: float) -> None:
        raise AssertionError("backoff must not sleep on a first-try success")

    monkeypatch.setattr(mod.time, "sleep", _no_sleep)
    out = wc.search_web_with_backoff("q", max_retries=3)
    assert out["status"] == "ok"


def test_backoff_retries_then_returns_error(monkeypatch: pytest.MonkeyPatch) -> None:
    wc = _collector({"status": "ok", "results": []})
    # Force every search_web attempt to report an error so the backoff retries.
    monkeypatch.setattr(wc, "search_web", lambda *a, **k: {"status": "error", "results": [], "snippet_preview": ""})
    slept: list[float] = []
    monkeypatch.setattr(mod.time, "sleep", lambda s: slept.append(s))
    out = wc.search_web_with_backoff("q", max_retries=3)
    assert out["status"] == "error"
    assert slept == [1.0, 2.0]  # two backoff sleeps before the final attempt

"""Phase 3 — LLM cassette record/replay mechanism (offline-validated).

Validates the record→replay round-trip using FakeLLM as the stand-in "real"
model (no live API). Real cassettes are recorded by the operator against live
providers; CI then replays them deterministically.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest
from pydantic import BaseModel

from src.runtime import llm_cassette as C
from tests._agent_harness import FakeLLM


@pytest.fixture(autouse=True)
def _clean():
    C.reset_cassette()
    yield
    C.reset_cassette()


def _msgs(text: str):
    return [SimpleNamespace(content=text)]


def test_off_mode_is_passthrough(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("REOS_LLM_CASSETTE_MODE", raising=False)
    inner = FakeLLM("x")
    assert C.maybe_wrap(inner, "reasoning") is inner  # identity → zero overhead


def test_record_then_replay_roundtrip(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    cassette = tmp_path / "agent.json"

    # RECORD against a fake "real" model.
    monkeypatch.setenv("REOS_LLM_CASSETTE", str(cassette))
    monkeypatch.setenv("REOS_LLM_CASSETTE_MODE", "record")
    C.reset_cassette()
    rec_model = C.maybe_wrap(FakeLLM("recorded answer"), "debate")
    out = rec_model.invoke(_msgs("question one"))
    assert out.content == "recorded answer"
    assert cassette.exists()

    # REPLAY — inner would RAISE if touched, proving the cassette is used.
    monkeypatch.setenv("REOS_LLM_CASSETTE_MODE", "replay")
    C.reset_cassette()
    replay_model = C.maybe_wrap(FakeLLM(raises=AssertionError("inner must not be called")), "debate")
    replayed = replay_model.invoke(_msgs("question one"))
    assert replayed.content == "recorded answer"


def test_replay_miss_raises(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    cassette = tmp_path / "empty.json"
    cassette.write_text("{}", encoding="utf-8")
    monkeypatch.setenv("REOS_LLM_CASSETTE", str(cassette))
    monkeypatch.setenv("REOS_LLM_CASSETTE_MODE", "replay")
    C.reset_cassette()
    model = C.maybe_wrap(FakeLLM("never used"), "debate")
    with pytest.raises(C.CassetteMiss):
        model.invoke(_msgs("unseen question"))


class _Verdict(BaseModel):
    recommendation: str
    confidence: float


def test_structured_record_then_replay(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    cassette = tmp_path / "structured.json"
    monkeypatch.setenv("REOS_LLM_CASSETTE", str(cassette))

    # RECORD a structured (Pydantic) result.
    monkeypatch.setenv("REOS_LLM_CASSETTE_MODE", "record")
    C.reset_cassette()
    rec = C.maybe_wrap(FakeLLM(structured=_Verdict(recommendation="PROCEED", confidence=0.8)), "qualify")
    structured = rec.with_structured_output(_Verdict)
    out = structured.invoke(_msgs("score this"))
    assert isinstance(out, _Verdict) and out.recommendation == "PROCEED"

    # REPLAY — reconstructs the Pydantic instance from the cassette.
    monkeypatch.setenv("REOS_LLM_CASSETTE_MODE", "replay")
    C.reset_cassette()
    rep = C.maybe_wrap(FakeLLM(raises=AssertionError("inner must not be called")), "qualify")
    replayed = rep.with_structured_output(_Verdict).invoke(_msgs("score this"))
    assert isinstance(replayed, _Verdict)
    assert replayed.recommendation == "PROCEED"
    assert replayed.confidence == 0.8

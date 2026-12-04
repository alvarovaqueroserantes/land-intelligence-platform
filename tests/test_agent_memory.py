"""Phase 4 — agent memory (long-term + core profile).

Locks: opt-in (`REOS_AGENT_MEMORY`), JSON store CRUD + keyword/recency recall,
the service's context block (core always-in-context + relevant long-term),
fail-soft when disabled, best-effort LLM extraction, and injection into the chat
stream. Storage is tmp-isolated; the LLM is faked.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from src.agentic_layer.assistant.memory.service import MemoryService
from src.agentic_layer.assistant.memory.store import MemoryStore


@pytest.fixture
def mem_on(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("REOS_AGENT_MEMORY", "1")
    monkeypatch.setenv("REOS_AGENT_MEMORY_PATH", str(tmp_path / "mem"))
    return tmp_path


# ── store CRUD + recall ─────────────────────────────────────────────────────
def test_store_add_dedupe_and_recall(mem_on) -> None:
    store = MemoryStore("project")
    store.add("Operator prefers CountryE residential_land sites", kind="long_term")
    store.add("Operator prefers CountryE residential_land sites", kind="long_term")  # dupe
    store.add("Budget for the programme is EUR 30 million", kind="long_term")
    store.add("Always answer concisely", kind="core")
    assert len(store.all()) == 3  # dedup collapsed the repeat
    assert len(store.core()) == 1

    hits = store.recall("what residential_land options in countrye", k=5)
    assert hits and hits[0].text.startswith("Operator prefers CountryE")
    # core memories are excluded from long-term recall
    assert all(h.kind == "long_term" for h in hits)


def test_store_delete_and_clear(mem_on) -> None:
    store = MemoryStore("project")
    rec = store.add("disposable note")
    assert rec is not None
    assert store.delete(rec.id) is True
    assert store.delete("missing") is False


# ── service gating + context block ──────────────────────────────────────────
def test_service_disabled_is_noop(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.delenv("REOS_AGENT_MEMORY", raising=False)
    monkeypatch.setenv("REOS_AGENT_MEMORY_PATH", str(tmp_path / "mem"))
    svc = MemoryService("project")
    assert svc.remember("x") is None
    assert svc.recall("x") == []
    assert svc.context_block("x") == ""


def test_context_block_combines_core_and_recall(mem_on) -> None:
    svc = MemoryService("project")
    svc.remember("Prefer IRR over NPV in summaries", core=True)
    svc.remember("Region A industrial land cluster is the priority basin", core=False)
    block = svc.context_block("tell me about the region_a basin")
    assert "What you remember" in block and "IRR" in block
    assert "Relevant past notes" in block and "Region A" in block


def test_extract_and_store_with_fake_llm(mem_on) -> None:
    import types

    class _FakeLLM:
        def invoke(self, _messages):
            return types.SimpleNamespace(
                content="- Operator focuses on CountryA residential_land\n- Target IRR is 15%\n  \n- ignore me too many"
            )

    svc = MemoryService("project")
    stored = svc.extract_and_store(
        [{"role": "user", "content": "we focus on CountryA residential_land, target IRR 15%"}],
        llm=_FakeLLM(),
        max_facts=3,
    )
    assert len(stored) == 3
    texts = {m.text for m in svc.store.all()}
    assert "Operator focuses on CountryA residential_land" in texts


def test_extract_disabled_when_flag_off(monkeypatch, mem_on) -> None:
    monkeypatch.setenv("REOS_AGENT_MEMORY_EXTRACT", "0")
    svc = MemoryService("project")
    assert svc.extract_and_store([{"role": "user", "content": "hi"}], llm=object()) == []


# ── chat-stream injection ───────────────────────────────────────────────────
def test_inject_memory_prepends_context(mem_on) -> None:
    from src.api.assistant_service import _inject_memory

    MemoryService("project").remember("Operator is the CFO", core=True)
    msgs = [{"role": "user", "content": "summarise the pipeline"}]
    injected = _inject_memory(msgs)
    assert injected[0]["role"] == "system" and "Operator is the CFO" in injected[0]["content"]
    assert injected[-1] == msgs[0]


def test_inject_memory_noop_when_disabled(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.delenv("REOS_AGENT_MEMORY", raising=False)
    from src.api.assistant_service import _inject_memory

    msgs = [{"role": "user", "content": "hi"}]
    assert _inject_memory(msgs) == msgs

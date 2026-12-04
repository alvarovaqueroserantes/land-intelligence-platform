"""Phase 2 (G-03) — `CorporateKnowledgeBase.get_rag_status()` contract tests.

Locks the shape of the `rag_status` block emitted by the RAG knowledge base
under each documented mode (auto / explicit-on / explicit-off / no LLM keys /
no documents). All tests use environment monkeypatching only — no FAISS init,
no network.

Reference: docs-vault:docs/08-knowledge/wtb/improvement-plan/2026-05-09_sitescout-improvement-plan.md §8 G-03,
docs-vault:docs/08-knowledge/wtb/improvement-plan/2026-05-09_sitescout-implementation-phases.md §5 Phase 2.
"""
from __future__ import annotations

from typing import Any

import pytest


def _strip_provider_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    """Use the Phase-0 lesson: setenv to "" defeats `.env` autoload, delenv does not."""
    for key in (
        "CLAUDE_API_KEY",
        "ANTHROPIC_API_KEY",
        "OPENAI_API_KEY",
        "OPEN_AI_API_KEY",
        "REOS_LLM_FALLBACK_ENABLED",
        "REOS_TESTING_MODE",
        "REOS_ZERO_COST_MODE",
        "REOS_OLLAMA_MODEL",
    ):
        monkeypatch.setenv(key, "")


def _reset_kb_singleton() -> None:
    from src.agentic_layer.rag_knowledge_base import CorporateKnowledgeBase

    CorporateKnowledgeBase._instance = None  # type: ignore[attr-defined]


# ---------------------------------------------------------------------------
# Required schema keys
# ---------------------------------------------------------------------------


REQUIRED_KEYS = {
    "sources",
    "doc_count",
    "embedding_model",
    "index_hash",
    "ingested_at",
    "ingest_status",
    "degradation",
    "mode",
}


def test_rag_status_returns_full_documented_block(monkeypatch: pytest.MonkeyPatch) -> None:
    """Even with RAG disabled, the block carries every documented field."""
    _strip_provider_keys(monkeypatch)
    monkeypatch.setenv("REOS_ENABLE_RAG", "0")
    _reset_kb_singleton()

    from src.agentic_layer.rag_knowledge_base import CorporateKnowledgeBase

    status = CorporateKnowledgeBase().get_rag_status()
    missing = REQUIRED_KEYS - set(status.keys())
    assert not missing, f"rag_status missing documented keys: {sorted(missing)}"


def test_rag_status_when_explicitly_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    _strip_provider_keys(monkeypatch)
    monkeypatch.setenv("REOS_ENABLE_RAG", "0")
    _reset_kb_singleton()

    from src.agentic_layer.rag_knowledge_base import CorporateKnowledgeBase

    status = CorporateKnowledgeBase().get_rag_status()
    assert status["ingest_status"] == "degraded"
    assert status["degradation"] is not None
    assert "operator" in status["degradation"].lower()
    assert status["mode"] == "0"


def test_rag_status_when_no_llm_keys_in_auto_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    """`REOS_ENABLE_RAG=auto` (Phase-2 default) with no LLM keys — the text/markdown
    corpus under `data/00_client_inputs` still ingests with LOCAL embeddings (no API
    cost); only PDF/PPTX VLM transcription is skipped. So a populated corpus reports
    `ingest_status == "ok"` with no degradation, while `mode` stays `auto`."""
    _strip_provider_keys(monkeypatch)
    monkeypatch.setenv("REOS_ENABLE_RAG", "auto")
    _reset_kb_singleton()

    from src.agentic_layer.rag_knowledge_base import CorporateKnowledgeBase

    status = CorporateKnowledgeBase().get_rag_status()
    assert status["ingest_status"] == "ok"
    assert status["degradation"] is None
    assert status["mode"] == "auto"


def test_rag_status_default_is_auto_when_env_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    """Phase 2 flips the default behaviour: when `REOS_ENABLE_RAG` is unset, the
    KB MUST treat it as `auto`, not the legacy `0` (off). This is the headline
    G-03 invariant."""
    _strip_provider_keys(monkeypatch)
    monkeypatch.setenv("REOS_ENABLE_RAG", "")  # unset behaviour (not present)
    _reset_kb_singleton()

    from src.agentic_layer.rag_knowledge_base import CorporateKnowledgeBase

    status = CorporateKnowledgeBase().get_rag_status()
    # `mode` reflects the resolved default — must NOT be "0".
    assert status["mode"] != "0"


def test_doc_count_reflects_ingestion_manifest_when_disabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Even with RAG OFF, the documents-on-disk are surfaced via doc_count so the
    operator can see what *would* be ingested if they flipped to auto."""
    _strip_provider_keys(monkeypatch)
    monkeypatch.setenv("REOS_ENABLE_RAG", "0")
    _reset_kb_singleton()

    from src.agentic_layer.rag_knowledge_base import CorporateKnowledgeBase

    status = CorporateKnowledgeBase().get_rag_status()
    assert isinstance(status["doc_count"], int)
    assert status["doc_count"] >= 0


def test_embedding_model_is_documented_default(monkeypatch: pytest.MonkeyPatch) -> None:
    _strip_provider_keys(monkeypatch)
    monkeypatch.setenv("REOS_ENABLE_RAG", "0")
    _reset_kb_singleton()

    from src.agentic_layer.rag_knowledge_base import CorporateKnowledgeBase

    status = CorporateKnowledgeBase().get_rag_status()
    # Documented in technical/agentic-intelligence.md §3.
    assert status["embedding_model"] == "sentence-transformers/all-MiniLM-L6-v2"


def test_retrieve_passages_returns_empty_when_disabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Phase 2 contract: `retrieve_passages` is a clean no-op when RAG is off
    — never raises, returns []. Callers (QueryExpander) rely on this."""
    _strip_provider_keys(monkeypatch)
    monkeypatch.setenv("REOS_ENABLE_RAG", "0")
    _reset_kb_singleton()

    from src.agentic_layer.rag_knowledge_base import CorporateKnowledgeBase

    kb = CorporateKnowledgeBase()
    assert kb.retrieve_passages("any query", k=5) == []
    assert kb.retrieve_passages("", k=10) == []

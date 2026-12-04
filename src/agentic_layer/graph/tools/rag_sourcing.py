"""RAG sourcing tools for the LangGraph tribunal data agent.

This module is the bridge between the tribunal nodes and the new RAG layer
(:mod:`src.agentic_layer.rag`). It preserves the legacy ``rag_search`` return
shape so existing tribunal code does not change, while routing every call
through the typed :func:`search_docs` pipeline (hybrid retrieval + optional
rerank + parent expansion + citations).

When the new corpus is empty (e.g. before first ingest) it falls back to the
legacy ``CorporateKnowledgeBase`` so existing client asset / valuation /
infraestructure FAISS indexes keep serving the tribunal.
"""
from __future__ import annotations

from typing import Any

from langchain_core.tools import tool

from src.agentic_layer.rag.tools.agent_tools import search_docs
from src.config.logger import get_logger

logger = get_logger("RAGSourcingTool")


def _legacy_result(query: str, top_k: int) -> dict[str, Any]:
    """Fallback to the legacy CorporateKnowledgeBase index at cache/faiss_index/."""
    try:
        from src.agentic_layer.rag_knowledge_base import CorporateKnowledgeBase

        kb = CorporateKnowledgeBase()
        if not getattr(kb, "enabled", False):
            return {
                "status": "disabled",
                "enabled": False,
                "query": query,
                "results": [],
                "warnings": ["RAG knowledge base is disabled or unavailable."],
            }
        limit = max(1, min(int(top_k), 10))
        docs = kb._retrieve_context_documents(query)[:limit]
        return {
            "status": "ok",
            "enabled": True,
            "source": "legacy",
            "query": query,
            "results": [
                {
                    "content": doc.page_content[:1200],
                    "metadata": dict(doc.metadata or {}),
                }
                for doc in docs
            ],
            "result_count": len(docs),
        }
    except Exception as exc:
        logger.warning("legacy rag_search fallback failed for %r: %s", query, exc)
        return {
            "status": "error",
            "enabled": False,
            "query": query,
            "results": [],
            "error": str(exc),
        }


def _new_pipeline_result(query: str, top_k: int) -> dict[str, Any] | None:
    """Run the new hybrid pipeline. Returns ``None`` if the corpus is empty."""
    try:
        result = search_docs(query, top_k=max(1, min(int(top_k), 10)))
    except Exception as exc:
        logger.warning("new rag_search pipeline failed for %r: %s", query, exc)
        return None

    if result.status == "disabled":
        return {
            "status": "disabled",
            "enabled": False,
            "query": query,
            "results": [],
            "warnings": ["RAG knowledge base is disabled (REOS_ENABLE_RAG=0)."],
        }
    if result.status == "error":
        return None
    if result.status == "ok" and not result.chunks:
        # Empty corpus or all candidates filtered out — let the caller try the legacy index.
        if result.diagnostics.get("reason") == "empty_corpus":
            return None

    return {
        "status": "ok",
        "enabled": True,
        "source": "new",
        "query": query,
        "results": [
            {
                "content": chunk.text[:1200],
                "snippet": chunk.snippet,
                "score": chunk.score,
                "citation": chunk.citation.model_dump(),
                "metadata": chunk.metadata,
            }
            for chunk in result.chunks
        ],
        "result_count": len(result.chunks),
        "diagnostics": result.diagnostics,
    }


@tool
def rag_search(query: str, top_k: int = 5) -> dict[str, Any]:
    """Search the corporate RAG knowledge base.

    Routes through the new hybrid retrieval pipeline (dense + BM25 + rerank +
    parent expansion). When the new corpus is empty, falls back to the legacy
    FAISS index so the tribunal continues to receive evidence during the
    Phase-4/Phase-5 transition.
    """
    clean_query = str(query or "").strip()
    if not clean_query:
        return {
            "status": "error",
            "enabled": False,
            "query": clean_query,
            "results": [],
            "error": "query is required",
        }

    new_result = _new_pipeline_result(clean_query, top_k)
    if new_result is not None:
        return new_result
    return _legacy_result(clean_query, top_k)

"""RAG sourcing tools for the LangGraph tribunal data agent."""
from __future__ import annotations

from typing import Any

from langchain_core.tools import tool

from src.config.logger import get_logger

logger = get_logger("RAGSourcingTool")


@tool
def rag_search(query: str, top_k: int = 5) -> dict[str, Any]:
    """Search the optional corporate RAG knowledge base.

    Args:
        query: Natural-language search query for client documents.
        top_k: Maximum number of retrieved chunks to return.

    Returns:
        Dictionary with availability status, retrieved evidence snippets, and
        any warning/error information. The tool never raises for unavailable
        RAG so the tribunal can continue deterministically.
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

    try:
        from src.agentic_layer.rag_knowledge_base import CorporateKnowledgeBase

        kb = CorporateKnowledgeBase()
        if not getattr(kb, "enabled", False):
            return {
                "status": "disabled",
                "enabled": False,
                "query": clean_query,
                "results": [],
                "warnings": ["RAG knowledge base is disabled or unavailable."],
            }

        limit = max(1, min(int(top_k), 10))
        docs = kb._retrieve_context_documents(clean_query)[:limit]
        results = [
            {
                "content": doc.page_content[:1200],
                "metadata": dict(doc.metadata or {}),
            }
            for doc in docs
        ]
        return {
            "status": "ok",
            "enabled": True,
            "query": clean_query,
            "results": results,
            "result_count": len(results),
        }
    except Exception as exc:
        logger.warning("rag_search failed for query %r: %s", clean_query, exc)
        return {
            "status": "error",
            "enabled": False,
            "query": clean_query,
            "results": [],
            "error": str(exc),
        }

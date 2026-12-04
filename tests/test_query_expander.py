"""Phase 2 (G-04) — QueryExpander unit tests.

All tests use deterministic in-memory fakes for the RAG retriever and the LLM
— no network, no FAISS load. The contract under test:

  • Live RAG path returns RAG-grounded queries with attached citations.
  • LLM-unavailable path falls back to RAG-only keyword extraction.
  • RAG-unavailable path returns the original plan (no citations).
  • Cache key `(target_bbox, asset_class, rag_index_hash, prompt_version)`
    is deterministic; cache hits skip the retriever.
  • `query_generation_mode` accurately reflects the operative tier.

Reference: docs-vault:docs/08-knowledge/wtb/improvement-plan/2026-05-09_sitescout-improvement-plan.md §8 G-04,
docs-vault:docs/08-knowledge/wtb/improvement-plan/2026-05-09_sitescout-implementation-phases.md §5.5.
"""
from __future__ import annotations

from typing import Any

import pytest

from src.agentic_layer.services.query_expander import (
    PROMPT_VERSION,
    QueryExpander,
    RAGCitation,
)


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------


class _FakeKB:
    """Minimal stand-in for `CorporateKnowledgeBase`."""

    def __init__(
        self,
        *,
        enabled: bool = True,
        passages: list[dict[str, Any]] | None = None,
        index_hash: str = "sha256:fake",
        raise_on_status: bool = False,
        raise_on_retrieve: bool = False,
    ) -> None:
        self.enabled = enabled
        self._passages = passages or []
        self._index_hash = index_hash
        self._raise_on_status = raise_on_status
        self._raise_on_retrieve = raise_on_retrieve
        self.retrieve_calls = 0

    def get_rag_status(self) -> dict[str, Any]:
        if self._raise_on_status:
            raise RuntimeError("status failure")
        return {
            "sources": ["doc1.pdf"],
            "doc_count": 1,
            "embedding_model": "fake-embedding",
            "index_hash": self._index_hash,
            "ingested_at": "2026-05-09T00:00:00Z",
            "ingest_status": "ok" if self.enabled else "degraded",
            "degradation": None if self.enabled else "fake-degraded",
            "mode": "auto",
        }

    def retrieve_passages(self, query: str, *, k: int = 5) -> list[dict[str, Any]]:
        if self._raise_on_retrieve:
            raise RuntimeError("retrieve failure")
        self.retrieve_calls += 1
        return list(self._passages)


class _FakeLLM:
    """Returns a JSON array of strings — the QueryExpander prompt contract."""

    def __init__(self, response: str | Exception | None = None) -> None:
        self._response = response
        self.invoke_calls = 0

    def invoke(self, prompt: str) -> Any:
        self.invoke_calls += 1
        if isinstance(self._response, Exception):
            raise self._response
        return self._response


def _plan(*, asset_class: str = "industrial_land", asset_role: str = "greenfield") -> dict[str, Any]:
    return {
        "version": "global_oracle_heuristic_v1",
        "status": "ready",
        "source": "deterministic_fallback",
        "knowledge_mode": "transferred_knowledge",
        "locality_label": "Test anchor",
        "anchor_site": {"lat": 1.8, "lon": 20.65958},
        "radius_km": 50.0,
        "target_bbox": {"north": 2.3, "south": 1.3, "east": 104.1, "west": 103.1},
        "location_context": {"country_code": "MY", "country": "CountryA"},
        "sector_priorities": ["industrial land", "logistics land"],
        "query_generation_mode": "deterministic_fallback",
        "targets": [
            {
                "target_id": "TEST-GREENFIELD-001",
                "asset_role": asset_role,
                "optimizer_category": asset_class,
                "reference_parcel": "Industrial land",
                "search_terms": ["prime land mill", "vegetable oil mill"],
                "maps_queries": ["prime land mill", "vegetable oil mill"],
                "rationale": "test",
            }
        ],
    }


# ---------------------------------------------------------------------------
# Live RAG + LLM path
# ---------------------------------------------------------------------------


def test_rag_grounded_path_attaches_citations_and_synonyms() -> None:
    kb = _FakeKB(
        passages=[
            {
                "doc_id": "rice_corpus.pdf",
                "chunk_id": "p7",
                "score": 0.84,
                "snippet": "Industrial land in West Bengal trades at ~700 USD/m2.",
            },
            {
                "doc_id": "olive_corpus.pdf",
                "chunk_id": "p3",
                "score": 0.72,
                "snippet": "Olive oil mill runoff is a Mediterranean industrial land analogue.",
            },
        ]
    )
    llm = _FakeLLM(response='["rice mill runoff plant", "olive oil mill runoff plant"]')
    expander = QueryExpander(kb=kb, llm=llm)

    expanded = expander.expand_plan(_plan())

    assert expanded["query_generation_mode"] == "rag_grounded_v1"
    assert expanded["query_expansion_prompt_version"] == PROMPT_VERSION
    target = expanded["targets"][0]
    assert "maps_queries_with_citations" in target
    cited_queries = target["maps_queries_with_citations"]
    # Existing queries are preserved, RAG-derived queries are appended.
    queries_text = [q["query"] for q in cited_queries]
    assert "prime land mill" in queries_text  # original preserved
    assert "rice mill runoff plant" in queries_text  # RAG-derived
    # All RAG-derived queries carry citations.
    for entry in cited_queries:
        if entry["query"] == "rice mill runoff plant":
            assert entry["rag_citations"], "RAG-derived queries must carry citations"
            cite = entry["rag_citations"][0]
            assert cite["doc_id"] == "rice_corpus.pdf"
            assert cite["score"] >= 0.0
            assert cite["snippet"]


def test_rag_grounded_path_calls_llm_exactly_once_per_target() -> None:
    kb = _FakeKB(
        passages=[
            {"doc_id": "a.pdf", "chunk_id": "1", "score": 0.9, "snippet": "prime land mill runoff"}
        ]
    )
    llm = _FakeLLM(response='["palm kernel mill"]')
    expander = QueryExpander(kb=kb, llm=llm)
    expander.expand_plan(_plan())
    assert llm.invoke_calls == 1
    assert kb.retrieve_calls == 1


# ---------------------------------------------------------------------------
# LLM-unavailable path: RAG-only keyword extraction
# ---------------------------------------------------------------------------


def test_no_llm_falls_back_to_passage_keyword_extraction() -> None:
    kb = _FakeKB(
        passages=[
            {
                "doc_id": "land.pdf",
                "chunk_id": "1",
                "score": 0.8,
                "snippet": "Vacant land plot listed; vacant land ready for development.",
            }
        ]
    )
    expander = QueryExpander(kb=kb, llm=None)
    expanded = expander.expand_plan(_plan())
    target = expanded["targets"][0]
    queries = [entry["query"] for entry in target["maps_queries_with_citations"]]
    assert "vacant land" in queries
    # RAG citations still attached even when LLM is absent.
    land_entry = next(entry for entry in target["maps_queries_with_citations"] if entry["query"] == "vacant land")
    assert land_entry["rag_citations"]


# ---------------------------------------------------------------------------
# RAG-unavailable path
# ---------------------------------------------------------------------------


def test_rag_disabled_returns_plan_with_no_new_queries() -> None:
    kb = _FakeKB(enabled=False)
    expander = QueryExpander(kb=kb, llm=_FakeLLM(response='["should-not-appear"]'))
    expanded = expander.expand_plan(_plan())
    assert expanded["query_generation_mode"] == "rag_unavailable"
    target = expanded["targets"][0]
    queries = [entry["query"] for entry in target["maps_queries_with_citations"]]
    # Original queries preserved; no RAG-derived ones.
    assert queries == ["prime land mill", "vegetable oil mill"]
    for entry in target["maps_queries_with_citations"]:
        assert entry["rag_citations"] == []


def test_kb_none_returns_unmodified_plan_shape() -> None:
    expander = QueryExpander(kb=None, llm=None)
    expanded = expander.expand_plan(_plan())
    assert expanded["query_generation_mode"] == "rag_unavailable"
    target = expanded["targets"][0]
    assert "maps_queries_with_citations" in target
    assert all(entry["rag_citations"] == [] for entry in target["maps_queries_with_citations"])


# ---------------------------------------------------------------------------
# Defensive paths
# ---------------------------------------------------------------------------


def test_status_failure_treated_as_rag_unavailable() -> None:
    kb = _FakeKB(raise_on_status=True)
    expander = QueryExpander(kb=kb, llm=_FakeLLM(response='["irrelevant"]'))
    expanded = expander.expand_plan(_plan())
    assert expanded["query_generation_mode"] == "rag_unavailable"


def test_retrieve_failure_treated_as_no_passages() -> None:
    kb = _FakeKB(raise_on_retrieve=True)
    expander = QueryExpander(kb=kb, llm=_FakeLLM(response='["irrelevant"]'))
    expanded = expander.expand_plan(_plan())
    target = expanded["targets"][0]
    # No new queries derived; existing ones preserved with empty citations.
    assert all(entry["rag_citations"] == [] for entry in target["maps_queries_with_citations"])


def test_llm_failure_falls_back_to_passage_keywords() -> None:
    kb = _FakeKB(
        passages=[
            {"doc_id": "p.pdf", "chunk_id": "1", "score": 0.9, "snippet": "industrial land"}
        ]
    )
    llm = _FakeLLM(response=RuntimeError("rate limit"))
    expander = QueryExpander(kb=kb, llm=llm)
    expanded = expander.expand_plan(_plan())
    queries = [
        entry["query"]
        for entry in expanded["targets"][0]["maps_queries_with_citations"]
    ]
    assert "industrial land" in queries


def test_malformed_llm_response_is_ignored() -> None:
    kb = _FakeKB(
        passages=[
            {"doc_id": "x.pdf", "chunk_id": "1", "score": 0.9, "snippet": "development site"}
        ]
    )
    llm = _FakeLLM(response="this is not json")
    expander = QueryExpander(kb=kb, llm=llm)
    expanded = expander.expand_plan(_plan())
    queries = [
        entry["query"]
        for entry in expanded["targets"][0]["maps_queries_with_citations"]
    ]
    # No LLM synonyms — passage-keyword fallback fires.
    assert "development site" in queries


def test_llm_response_in_code_fence_is_parsed() -> None:
    kb = _FakeKB(
        passages=[
            {"doc_id": "x.pdf", "chunk_id": "1", "score": 0.9, "snippet": "snippet"}
        ]
    )
    llm = _FakeLLM(
        response='```json\n["palm kernel mill", "edible oil refinery"]\n```'
    )
    expander = QueryExpander(kb=kb, llm=llm)
    expanded = expander.expand_plan(_plan())
    queries = [
        entry["query"]
        for entry in expanded["targets"][0]["maps_queries_with_citations"]
    ]
    assert "palm kernel mill" in queries
    assert "edible oil refinery" in queries


# ---------------------------------------------------------------------------
# Cache behaviour
# ---------------------------------------------------------------------------


def test_cache_hit_avoids_retriever_call() -> None:
    kb = _FakeKB(
        passages=[
            {"doc_id": "p.pdf", "chunk_id": "1", "score": 0.9, "snippet": "prime land mill"}
        ]
    )
    llm = _FakeLLM(response='["palm kernel mill"]')
    expander = QueryExpander(kb=kb, llm=llm)
    expander.expand_plan(_plan())
    expander.expand_plan(_plan())  # identical plan
    # First call hits the retriever, second is from cache.
    assert kb.retrieve_calls == 1
    assert llm.invoke_calls == 1


def test_cache_key_changes_with_index_hash() -> None:
    kb_v1 = _FakeKB(
        passages=[
            {"doc_id": "p.pdf", "chunk_id": "1", "score": 0.9, "snippet": "prime land mill"}
        ],
        index_hash="sha256:v1",
    )
    kb_v2 = _FakeKB(
        passages=[
            {"doc_id": "p.pdf", "chunk_id": "1", "score": 0.9, "snippet": "prime land mill"}
        ],
        index_hash="sha256:v2",
    )
    llm = _FakeLLM(response='["alpha"]')
    expander = QueryExpander(kb=kb_v1, llm=llm)
    expander.expand_plan(_plan())
    expander._kb = kb_v2  # swap underlying KB to simulate index rebuild
    expander.expand_plan(_plan())
    # Different index_hash → different cache key → second retrieval call.
    assert kb_v2.retrieve_calls == 1


# ---------------------------------------------------------------------------
# Misc
# ---------------------------------------------------------------------------


def test_rag_active_no_hits_recorded_when_passages_empty() -> None:
    kb = _FakeKB(passages=[])
    expander = QueryExpander(kb=kb, llm=_FakeLLM(response='["x"]'))
    expanded = expander.expand_plan(_plan())
    assert expanded["query_generation_mode"] == "rag_active_no_hits"


def test_empty_plan_returns_unchanged() -> None:
    expander = QueryExpander(kb=_FakeKB(), llm=_FakeLLM(response='["x"]'))
    assert expander.expand_plan({}) == {}
    assert expander.expand_plan({"targets": []}) == {"targets": []}


def test_citation_to_dict_round_trips() -> None:
    citation = RAGCitation(doc_id="d.pdf", chunk_id="c1", score=0.834, snippet="text")
    d = citation.to_dict()
    assert d["doc_id"] == "d.pdf"
    assert d["score"] == pytest.approx(0.834)


def test_existing_queries_preserved_on_rag_grounded_path() -> None:
    """The original deterministic queries must NEVER be discarded — RAG is
    additive, not a replacement."""
    kb = _FakeKB(
        passages=[
            {"doc_id": "p.pdf", "chunk_id": "1", "score": 0.9, "snippet": "rice mill"}
        ]
    )
    llm = _FakeLLM(response='["alpha", "beta"]')
    plan = _plan()
    expanded = QueryExpander(kb=kb, llm=llm).expand_plan(plan)
    derived = expanded["targets"][0]["maps_queries_with_citations"]
    queries = [entry["query"] for entry in derived]
    # Original maps_queries are present in order, then derived ones.
    assert queries[0] == "prime land mill"
    assert queries[1] == "vegetable oil mill"
    # After originals, RAG-derived queries.
    assert "alpha" in queries[2:]
    assert "beta" in queries[2:]

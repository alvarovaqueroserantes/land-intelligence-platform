"""QueryExpander — Phase 2 (G-04) RAG-grounded discovery query expansion.

Transforms a deterministic land-discovery plan (from
`land_heuristics.normalize_land_plan`) into a region-localized,
RAG-grounded plan: for each target, retrieve top-K passages from the
`CorporateKnowledgeBase`, ask the LLM to rank locally plausible land
asset-class / sector labels and emit region-localized synonyms, then attach
`rag_citations` to every query.

When RAG is unavailable or the LLM is unreachable, this service falls
through to the deterministic plan **without raising** (consistent with the
documented Claude-first fail-closed policy: refuse silently produced low-
quality output, but never crash the sweep on a quality-improvement step).

Reference: docs-vault:docs/08-knowledge/wtb/improvement-plan/2026-05-09_sitescout-improvement-plan.md §8 G-04,
docs-vault:docs/08-knowledge/wtb/improvement-plan/2026-05-09_sitescout-implementation-phases.md §5.3 B.
"""
from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass
from typing import Any, Protocol

logger = logging.getLogger(__name__)

PROMPT_VERSION = "rag_query_expander_v1"


# ---------------------------------------------------------------------------
# Protocols (duck-typed so tests can inject simple fakes)
# ---------------------------------------------------------------------------


class _RAGRetrieverProtocol(Protocol):
    """Minimal contract the expander needs from `CorporateKnowledgeBase`."""

    enabled: bool

    def get_rag_status(self) -> dict[str, Any]: ...

    def retrieve_passages(
        self, query: str, *, k: int = 5
    ) -> list[dict[str, Any]]: ...


class _LLMProtocol(Protocol):
    def invoke(self, prompt: str) -> Any: ...


# ---------------------------------------------------------------------------
# Public dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RAGCitation:
    """One reference passage that justified a generated query."""

    doc_id: str
    chunk_id: str
    score: float
    snippet: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "chunk_id": self.chunk_id,
            "score": round(float(self.score), 4),
            "snippet": self.snippet,
        }


# ---------------------------------------------------------------------------
# QueryExpander
# ---------------------------------------------------------------------------


class QueryExpander:
    """Augments a deterministic plan with RAG-grounded queries + citations.

    Constructor accepts:
      • `kb` — anything that implements `_RAGRetrieverProtocol`. May be `None`
        (treated as "RAG unavailable"); in that case the plan is returned
        unmodified except for a `rag_citations` placeholder per query.
      • `llm` — anything that implements `invoke(prompt) -> ...`. May be `None`
        (treated as "LLM unavailable"); the expander then performs RAG-only
        keyword expansion (passage tokens) without LLM-generated synonyms.

    Cache key is `(target_bbox, asset_class, rag_index_hash, prompt_version)`.
    Phase-2 cache is in-memory; Phase-5 modularization may promote to disk.
    """

    DEFAULT_TOP_K = 5
    DEFAULT_MAX_NEW_QUERIES_PER_TARGET = 6

    def __init__(
        self,
        *,
        kb: _RAGRetrieverProtocol | None,
        llm: _LLMProtocol | None,
        top_k: int = DEFAULT_TOP_K,
        max_new_queries_per_target: int = DEFAULT_MAX_NEW_QUERIES_PER_TARGET,
    ) -> None:
        self._kb = kb
        self._llm = llm
        self._top_k = max(1, int(top_k))
        self._max_new_queries = max(1, int(max_new_queries_per_target))
        self._cache: dict[str, list[dict[str, Any]]] = {}

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------

    def expand_plan(self, plan: dict[str, Any]) -> dict[str, Any]:
        """Return a new plan with RAG-grounded queries + per-query citations.

        Never raises. If the cascade fails, returns a plan whose queries
        carry `rag_citations: []` and a `query_generation_mode` of
        `"rag_unavailable"` rather than the live RAG mode.
        """
        if not isinstance(plan, dict) or not plan.get("targets"):
            return plan

        rag_status = self._safe_rag_status()
        rag_index_hash = (rag_status or {}).get("index_hash") or "no-index"
        rag_active = bool(rag_status and rag_status.get("ingest_status") == "ok")

        target_bbox = plan.get("target_bbox") or plan.get("bbox") or ""
        target_bbox_key = self._stable_bbox_key(target_bbox)

        new_targets: list[dict[str, Any]] = []
        any_rag_hit = False
        for target in plan.get("targets", []):
            if not isinstance(target, dict):
                new_targets.append(target)
                continue
            updated, target_had_rag = self._expand_target(
                target=target,
                target_bbox_key=target_bbox_key,
                rag_index_hash=rag_index_hash,
                rag_active=rag_active,
            )
            new_targets.append(updated)
            any_rag_hit = any_rag_hit or target_had_rag

        merged = dict(plan)
        merged["targets"] = new_targets
        # Capture the operative expansion mode so the registry consumer (and
        # tests) can audit it without re-deriving from the rag_status field.
        # The expander is the authority on the post-expansion mode. We do not
        # preserve the input plan's `query_generation_mode` here because that
        # would mask whether RAG was even attempted. The original mode is
        # captured under `pre_expansion_mode` for audit trails.
        merged["pre_expansion_mode"] = plan.get("query_generation_mode")
        if rag_active and any_rag_hit:
            merged["query_generation_mode"] = "rag_grounded_v1"
        elif rag_active:
            merged["query_generation_mode"] = "rag_active_no_hits"
        else:
            merged["query_generation_mode"] = "rag_unavailable"
        merged["query_expansion_prompt_version"] = PROMPT_VERSION
        return merged

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _expand_target(
        self,
        *,
        target: dict[str, Any],
        target_bbox_key: str,
        rag_index_hash: str,
        rag_active: bool,
    ) -> tuple[dict[str, Any], bool]:
        asset_class = str(target.get("optimizer_category") or "").strip().lower()
        cache_key = self._cache_key(target_bbox_key, asset_class, rag_index_hash)

        # Cache hit fast path.
        cached = self._cache.get(cache_key)
        if cached is not None:
            return self._merge_target_with_queries(target, cached, source="cache"), bool(cached)

        if not rag_active or self._kb is None:
            updated = self._merge_target_with_queries(target, [], source="rag_unavailable")
            self._cache[cache_key] = []
            return updated, False

        retrieval_query = self._compose_retrieval_query(target)
        try:
            passages = self._kb.retrieve_passages(retrieval_query, k=self._top_k) or []
        except Exception as exc:
            logger.warning("QueryExpander: retrieval failed for %r: %s", retrieval_query, exc)
            updated = self._merge_target_with_queries(target, [], source="retrieval_failed")
            self._cache[cache_key] = []
            return updated, False

        if not passages:
            updated = self._merge_target_with_queries(target, [], source="no_passages")
            self._cache[cache_key] = []
            return updated, False

        citations = [self._coerce_citation(p) for p in passages]
        # LLM expansion is best-effort. If the LLM is unavailable, derive
        # candidate queries from passage tokens only (RAG-only mode).
        llm_synonyms = self._safe_llm_synonyms(retrieval_query, passages)
        derived_queries = self._derive_queries(
            target=target,
            citations=citations,
            llm_synonyms=llm_synonyms,
        )
        self._cache[cache_key] = derived_queries
        updated = self._merge_target_with_queries(
            target, derived_queries, source="rag_grounded_v1"
        )
        return updated, bool(derived_queries)

    def _safe_rag_status(self) -> dict[str, Any] | None:
        if self._kb is None:
            return None
        try:
            status = self._kb.get_rag_status()
        except Exception as exc:
            logger.warning("QueryExpander: get_rag_status() failed: %s", exc)
            return None
        return status if isinstance(status, dict) else None

    def _safe_llm_synonyms(
        self, query: str, passages: list[dict[str, Any]]
    ) -> list[str]:
        if self._llm is None:
            return []
        prompt = self._build_synonym_prompt(query=query, passages=passages)
        try:
            from src.runtime.llm_telemetry import llm_context

            with llm_context(role="query_expansion"):
                response = self._llm.invoke(prompt)
        except Exception as exc:
            logger.warning("QueryExpander: LLM synonym call failed: %s", exc)
            return []
        return self._parse_synonyms(response)

    @staticmethod
    def _build_synonym_prompt(*, query: str, passages: list[dict[str, Any]]) -> str:
        passage_blob = "\n\n".join(
            f"[{i+1}] doc={p.get('doc_id', '?')} score={p.get('score', 0):.2f}\n{p.get('snippet', '').strip()}"
            for i, p in enumerate(passages[:5])
        )
        return (
            "You are a land-parcel-discovery query expander. Given a target query "
            "and reference passages from the project's RAG corpus, return a JSON "
            "array of up to 6 region-localized search synonyms (Google-Maps style "
            "land/property categories or vernacular names) that map to the same "
            "land asset class. Return ONLY a JSON array of strings — no prose.\n\n"
            f"Target query: {query}\n\nReference passages:\n{passage_blob}\n\n"
            "JSON array of synonyms:"
        )

    @staticmethod
    def _parse_synonyms(response: Any) -> list[str]:
        from src.runtime.llm_json import loud_extract_json

        parsed = loud_extract_json(response, expect=list, context="query_expander.synonyms")
        if not isinstance(parsed, list):
            return []
        synonyms: list[str] = []
        for item in parsed:
            cleaned = str(item).strip()
            if cleaned and cleaned not in synonyms:
                synonyms.append(cleaned)
        return synonyms

    def _derive_queries(
        self,
        *,
        target: dict[str, Any],
        citations: list[RAGCitation],
        llm_synonyms: list[str],
    ) -> list[dict[str, Any]]:
        existing_queries = [
            str(q).strip()
            for q in target.get("maps_queries", [])
            if str(q).strip()
        ]
        # Deduplicate while preserving first-occurrence order.
        new_terms: list[str] = []
        for term in llm_synonyms:
            if term and term not in existing_queries and term not in new_terms:
                new_terms.append(term)

        # If LLM didn't produce any synonyms, derive simple queries from
        # passage tokens (e.g. "vacant land" if passages mention "vacant land").
        if not new_terms:
            for citation in citations[: self._top_k]:
                snippet = citation.snippet.lower()
                for keyword in (
                    "vacant land",
                    "development site",
                    "industrial land",
                    "residential plot",
                    "commercial land",
                    "land for sale",
                    "warehouse",
                    "logistics park",
                    "brownfield site",
                ):
                    if keyword in snippet and keyword not in new_terms and keyword not in existing_queries:
                        new_terms.append(keyword)

        new_terms = new_terms[: self._max_new_queries]
        derived: list[dict[str, Any]] = []
        for term in new_terms:
            derived.append(
                {
                    "query": term,
                    "rag_citations": [c.to_dict() for c in citations[: self._top_k]],
                }
            )
        return derived

    @staticmethod
    def _merge_target_with_queries(
        target: dict[str, Any],
        derived: list[dict[str, Any]],
        *,
        source: str,
    ) -> dict[str, Any]:
        existing = list(target.get("maps_queries", []) or [])
        existing_with_citations: list[dict[str, Any]] = []
        for query in existing:
            existing_with_citations.append(
                {"query": str(query), "rag_citations": []}
            )
        for entry in derived:
            existing_with_citations.append(entry)

        # Maintain backwards-compatible plain-string maps_queries list — many
        # parts of the agent (sweep, target_for_query) consume this list as
        # plain strings. We keep both shapes:
        merged_target = dict(target)
        merged_target["maps_queries"] = [
            entry["query"] for entry in existing_with_citations
        ]
        merged_target["maps_queries_with_citations"] = existing_with_citations
        merged_target["query_expansion_source"] = source
        return merged_target

    @staticmethod
    def _coerce_citation(passage: dict[str, Any]) -> RAGCitation:
        return RAGCitation(
            doc_id=str(passage.get("doc_id") or passage.get("source") or "unknown"),
            chunk_id=str(passage.get("chunk_id") or passage.get("id") or ""),
            score=float(passage.get("score") or 0.0),
            snippet=str(passage.get("snippet") or passage.get("text") or "")[:240],
        )

    @staticmethod
    def _compose_retrieval_query(target: dict[str, Any]) -> str:
        parts = [
            str(target.get("reference_asset") or "").strip(),
            str(target.get("optimizer_category") or "").strip(),
            str(target.get("zoning") or "").strip(),
        ]
        return " ".join(p for p in parts if p) or "land parcel discovery"

    @staticmethod
    def _stable_bbox_key(bbox: Any) -> str:
        if not isinstance(bbox, dict):
            return str(bbox or "")
        return "|".join(
            f"{key}={round(float(bbox.get(key, 0.0)), 3)}"
            for key in sorted(bbox)
        )

    @staticmethod
    def _cache_key(target_bbox_key: str, asset_class: str, rag_index_hash: str) -> str:
        raw = f"{target_bbox_key}::{asset_class}::{rag_index_hash}::{PROMPT_VERSION}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

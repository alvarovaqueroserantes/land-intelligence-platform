"""Platform Assistant — tools.

Every tool is grounded in real platform data (the cross-run KG, the Corporate-KB
RAG index, the swarm telemetry) — the agent never invents facts. Tools return a
uniform ``ToolOutcome`` (observation text the synthesiser reads + an optional
renderable artifact + citations), so the agent loop and the SSE layer stay
agnostic to which tool ran.

Artifacts the frontend renders:
  * ``graph``  — ``{nodes, links}`` (a compact `react-force-graph` mini-view)
  * ``chart``  — bar/line ``{series:[{label,value}]}`` (real KG counts, not
                 LLM-emitted numbers)
  * ``report`` — ``{title, sections:[{heading, body}]}`` (LLM-authored prose)
"""

from __future__ import annotations

import logging
from typing import Any, TypedDict

logger = logging.getLogger(__name__)


class ToolOutcome(TypedDict):
    observation: str
    artifact: dict[str, Any] | None
    citations: list[dict[str, Any]]


def _outcome(
    observation: str,
    *,
    artifact: dict[str, Any] | None = None,
    citations: list[dict[str, Any]] | None = None,
) -> ToolOutcome:
    return {"observation": observation, "artifact": artifact, "citations": citations or []}


class AssistantTools:
    """The grounded toolset. Dependencies are injectable for tests (a fake KG
    store / KB / insights callable); otherwise the live platform sources are
    resolved lazily."""

    def __init__(
        self,
        *,
        kg_store: Any | None = None,
        knowledge_base: Any | None = None,
        insights_fn: Any | None = None,
    ) -> None:
        self._kg_store = kg_store
        self._kb = knowledge_base
        self._kb_resolved = knowledge_base is not None
        self._insights_fn = insights_fn

    # ── KG tools ──────────────────────────────────────────────────────────
    def kg_search(
        self,
        *,
        query: str = "",
        country: str | None = None,
        asset_class: str | None = None,
        limit: int = 20,
    ) -> ToolOutcome:
        from src.api.kg_service import kg_search

        data = kg_search(
            kg_store=self._kg_store,
            query=query,
            country=country,
            asset_class=asset_class,
            limit=min(int(limit or 20), 50),
        )
        results = data["results"]
        if not results:
            return _outcome(
                f"kg_search(query={query!r}, country={country}, asset_class={asset_class}) "
                "matched no entities."
            )
        lines = [
            f"- {r['name']} ({r.get('country') or '?'}, {r.get('assetClass') or '?'}; "
            f"degree={r['degree']}, relevance={r.get('relevance')}, "
            f"capacity={r.get('volumeTpd')} t/d)"
            for r in results
        ]
        obs = (
            f"kg_search matched {data['totalMatched']} entities "
            f"(showing {len(results)}):\n" + "\n".join(lines)
        )
        citations = [
            {"type": "entity", "id": r["id"], "label": r["name"]}
            for r in results
            if r.get("id")
        ]
        return _outcome(obs, citations=citations)

    def kg_stats(self) -> ToolOutcome:
        from src.api.kg_service import kg_stats

        s = kg_stats(kg_store=self._kg_store)
        obs = (
            f"Knowledge graph: {s['entityCount']} entities, {s['edgeCount']} edges.\n"
            f"By asset class: {s['byAssetClass']}\n"
            f"By country: {s['byCountry']}\n"
            f"By relation: {s['byPredicate']}\n"
            f"By type: {s['byEntityType']}"
        )
        return _outcome(obs)

    def kg_subgraph(
        self,
        *,
        country: str | None = None,
        asset_class: str | None = None,
        predicates: list[str] | None = None,
        min_confidence: float | None = None,
        limit: int | None = None,
    ) -> ToolOutcome:
        from src.api.kg_service import kg_graph

        data = kg_graph(
            kg_store=self._kg_store,
            country=country,
            asset_class=asset_class,
            predicates=",".join(predicates) if predicates else None,
            min_confidence=float(min_confidence or 0.0),
            limit=min(int(limit or 200), 1500),
        )
        title_bits = [b for b in (asset_class, country) if b]
        title = "Knowledge graph" + (f" — {' · '.join(title_bits)}" if title_bits else "")
        artifact = {
            "type": "graph",
            "title": title,
            "nodes": data["nodes"],
            "links": data["links"],
            "truncated": data["truncated"],
        }
        obs = (
            f"kg_subgraph returned {len(data['nodes'])} nodes / {len(data['links'])} edges "
            f"(filters: country={country}, asset_class={asset_class}, predicates={predicates}, "
            f"min_confidence={min_confidence})."
        )
        return _outcome(obs, artifact=artifact)

    def chart_kg_distribution(self, *, dimension: str = "country") -> ToolOutcome:
        from src.api.kg_service import kg_stats

        s = kg_stats(kg_store=self._kg_store)
        key = {
            "country": "byCountry",
            "assetClass": "byAssetClass",
            "predicate": "byPredicate",
            "entityType": "byEntityType",
        }.get(dimension, "byCountry")
        counts: dict[str, int] = s[key]
        series = [{"label": k, "value": v} for k, v in list(counts.items())[:12]]
        artifact = {
            "type": "chart",
            "chartKind": "bar",
            "title": f"KG entities by {dimension}",
            "series": series,
        }
        return _outcome(
            f"chart_kg_distribution({dimension}) → {len(series)} bars: {counts}",
            artifact=artifact,
        )

    def chart_kg_growth(self) -> ToolOutcome:
        from src.api.kg_service import kg_stats

        s = kg_stats(kg_store=self._kg_store)
        growth = s["growth"]
        series = [
            {"label": p["runRef"], "value": p["cumulativeNodes"]} for p in growth
        ]
        artifact = {
            "type": "chart",
            "chartKind": "line",
            "title": "Knowledge-graph growth (cumulative entities)",
            "series": series,
        }
        latest = series[-1]["value"] if series else 0
        return _outcome(
            f"chart_kg_growth → {len(series)} points, latest cumulative={latest}.",
            artifact=artifact,
        )

    # ── RAG ───────────────────────────────────────────────────────────────
    def _kb_instance(self) -> Any | None:
        if not self._kb_resolved:
            try:
                from src.agentic_layer.rag_knowledge_base import CorporateKnowledgeBase

                self._kb = CorporateKnowledgeBase()
            except Exception as exc:  # noqa: BLE001
                logger.debug("Corporate KB unavailable for the assistant: %s", exc)
                self._kb = None
            self._kb_resolved = True
        return self._kb

    def rag_retrieve(self, *, query: str, k: int = 5) -> ToolOutcome:
        kb = self._kb_instance()
        if kb is None:
            return _outcome("rag_retrieve: the Corporate knowledge base is not available.")
        try:
            passages = kb.retrieve_passages(query, k=min(int(k or 5), 10)) or []
        except Exception as exc:  # noqa: BLE001
            logger.debug("rag_retrieve failed: %s", exc)
            return _outcome(f"rag_retrieve failed: {exc}")
        if not passages:
            return _outcome(f"rag_retrieve(query={query!r}) found no passages.")
        lines: list[str] = []
        citations: list[dict[str, Any]] = []
        for p in passages:
            doc_id = str(p.get("doc_id") or p.get("chunk_id") or "doc")
            content = str(p.get("content") or "").strip().replace("\n", " ")
            lines.append(f"- [{doc_id}] {content[:400]}")
            citations.append({"type": "passage", "id": doc_id, "label": doc_id})
        return _outcome(
            f"rag_retrieve(query={query!r}) → {len(passages)} passages:\n" + "\n".join(lines),
            citations=citations,
        )

    # ── swarm status ────────────────────────────────────────────────────────
    def swarm_status(self) -> ToolOutcome:
        insights_fn = self._insights_fn
        if insights_fn is None:
            from src.runtime.swarm.insights import (
                swarm_insights as insights_fn,  # type: ignore[assignment]
            )
        try:
            data = insights_fn(limit=1)
        except Exception as exc:  # noqa: BLE001
            return _outcome(f"swarm_status unavailable: {exc}")
        latest = data.get("latest") or {}
        obs = (
            f"Swarm posture: enabled={data.get('enabled')}, mode={data.get('mode')}, "
            f"assetClasses={data.get('assetClasses')}, "
            f"cycles={data.get('cycleCount')}.\n"
            f"Latest cycle: desksRun={latest.get('desksRun')}, "
            f"regions={latest.get('cellsTotal')}, spentUsdToday={latest.get('spentUsdToday')}, "
            f"budgetRemainingUnits={latest.get('budgetRemainingUnits')}."
        )
        return _outcome(obs)

    # ── producer ──────────────────────────────────────────────────────────
    def compose_report(
        self, *, title: str, sections: list[dict[str, Any]] | None
    ) -> ToolOutcome:
        clean_sections = [
            {"heading": str(s.get("heading") or ""), "body": str(s.get("body") or "")}
            for s in (sections or [])
            if isinstance(s, dict) and (s.get("heading") or s.get("body"))
        ]
        artifact = {
            "type": "report",
            "title": title or "Report",
            "sections": clean_sections,
        }
        return _outcome(
            f"compose_report({title!r}) → {len(clean_sections)} sections.",
            artifact=artifact,
        )

    # ── map / table / code artifacts (real KG data, never invented) ─────────
    def entities_map(
        self, *, country: str | None = None, asset_class: str | None = None, limit: int | None = None
    ) -> ToolOutcome:
        """Geolocated KG entities → a `map` artifact for the cockpit MapLibre mini-map."""
        from src.api.kg_service import kg_graph

        data = kg_graph(
            kg_store=self._kg_store, country=country, asset_class=asset_class,
            limit=min(int(limit or 500), 2000),
        )
        points = [
            {
                "lat": n["lat"], "lon": n["lon"], "label": n.get("label"),
                "assetClass": n.get("assetClass"), "country": n.get("country"),
            }
            for n in data["nodes"]
            if n.get("lat") is not None and n.get("lon") is not None
        ]
        title_bits = [b for b in (asset_class, country) if b]
        artifact = {
            "type": "map",
            "title": "Sites" + (f" — {' · '.join(title_bits)}" if title_bits else ""),
            "points": points,
        }
        return _outcome(
            f"entities_map(country={country}, asset_class={asset_class}) → {len(points)} geolocated sites.",
            artifact=artifact,
        )

    def compare_entities(
        self, *, country: str | None = None, asset_class: str | None = None, limit: int | None = None
    ) -> ToolOutcome:
        """Top KG entities → a sortable `table` artifact (name/country/assetClass/degree/relevance/capacity)."""
        from src.api.kg_service import kg_search

        data = kg_search(
            kg_store=self._kg_store, country=country, asset_class=asset_class,
            limit=min(int(limit or 15), 50),
        )
        columns = [
            {"key": "name", "label": "Entity"},
            {"key": "country", "label": "Country"},
            {"key": "assetClass", "label": "Asset class"},
            {"key": "degree", "label": "Links", "align": "right"},
            {"key": "relevance", "label": "Relevance", "align": "right"},
            {"key": "volumeTpd", "label": "t/day", "align": "right"},
        ]
        rows = [
            {c["key"]: r.get(c["key"]) for c in columns} for r in data["results"]
        ]
        artifact = {"type": "table", "title": "Entity comparison", "columns": columns, "rows": rows}
        return _outcome(
            f"compare_entities(country={country}, asset_class={asset_class}) → {len(rows)} rows.",
            artifact=artifact,
        )

    def kg_query_artifact(
        self,
        *,
        country: str | None = None,
        asset_class: str | None = None,
        predicates: list[str] | None = None,
    ) -> ToolOutcome:
        """Render the Cypher the KG query corresponds to → a `code` artifact (transparency)."""
        where: list[str] = []
        if country:
            where.append(f"e.country_iso2 = '{country.upper()}'")
        if asset_class:
            where.append(f"e.asset_class = '{asset_class.lower()}'")
        rel = "|".join(p.upper() for p in predicates) if predicates else ""
        rel_clause = f"-[r:{rel}]->(o:Entity)" if rel else "-[r]->(o:Entity)"
        where_clause = ("\nWHERE " + " AND ".join(where)) if where else ""
        source = f"MATCH (e:Entity){rel_clause}{where_clause}\nRETURN e, r, o\nLIMIT 200"
        artifact = {"type": "code", "title": "KG query (Cypher)", "language": "cypher", "source": source}
        return _outcome("kg_query_artifact → generated the Cypher for this slice.", artifact=artifact)

    # ── web research ────────────────────────────────────────────────────────
    def web_search(self, *, query: str, k: int = 5) -> ToolOutcome:
        """External web search (DuckDuckGo, same lib the MCP server uses) for
        market/regulatory intel. Returns a digest + source citations."""
        try:
            from ddgs import DDGS  # type: ignore
        except Exception as exc:  # noqa: BLE001 — optional dep
            return _outcome(f"web_search unavailable: {exc}")
        try:
            with DDGS() as ddgs:
                results = list(ddgs.text(query, max_results=min(int(k or 5), 8)))
        except Exception as exc:  # noqa: BLE001
            logger.debug("web_search failed: %s", exc)
            return _outcome(f"web_search failed: {exc}")
        if not results:
            return _outcome(f"web_search(query={query!r}) found nothing.")
        lines: list[str] = []
        citations: list[dict[str, Any]] = []
        for r in results:
            title = str(r.get("title") or "result").strip()
            href = str(r.get("href") or r.get("url") or "").strip()
            body = str(r.get("body") or "").strip().replace("\n", " ")
            lines.append(f"- {title}: {body[:240]} ({href})")
            if href:
                citations.append({"type": "web", "id": href, "label": title[:80]})
        return _outcome(
            f"web_search(query={query!r}) → {len(results)} results:\n" + "\n".join(lines),
            citations=citations,
        )

    # ── MCP-backed domain simulation (via the MCP host) ──────────────────────
    def simulate_blend(
        self, *, primary_area_sqm: float | None = None, secondary_area_sqm: float | None = None
    ) -> ToolOutcome:
        """Land-assembly GDV / development-margin projection for a primary +
        secondary parcel-area mix, called through the **MCP host**
        (`simulate_site_valuation`). Real numbers, not LLM-invented; fail-soft
        when the MCP server is unavailable."""
        from src.agentic_layer.assistant.mcp_host import get_mcp_host

        args = {
            "primary_area_sqm": float(primary_area_sqm or 0.0),
            "secondary_area_sqm": float(secondary_area_sqm or 0.0),
        }
        res = get_mcp_host().call_tool("simulate_site_valuation", args)
        if not res.get("ok"):
            return _outcome(f"simulate_blend unavailable: {res.get('error')}")
        return _outcome(f"simulate_site_valuation({args}) → {res['result']}")

    def project_ci(
        self,
        *,
        site_scale: float | None = None,
        mean_access_km: float | None = None,
        market_access_km: float | None = None,
        servicing_offset_pct: float | None = None,
        secondary_use_ratio: float | None = None,
    ) -> ToolOutcome:
        """Site-development-score projection for a parcel, via the MCP host
        (`project_site_development_score`). Real deterministic numbers; fail-soft."""
        from src.agentic_layer.assistant.mcp_host import get_mcp_host

        args = {
            "site_scale": float(site_scale or 0.0),
            "mean_access_km": float(mean_access_km or 0.0),
            "market_access_km": float(market_access_km or 0.0),
            "servicing_offset_pct": float(servicing_offset_pct or 0.0),
            "secondary_use_ratio": float(secondary_use_ratio or 0.0),
        }
        res = get_mcp_host().call_tool("project_site_development_score", args)
        if not res.get("ok"):
            return _outcome(f"project_ci unavailable: {res.get('error')}")
        return _outcome(f"project_site_development_score({args}) → {res['result']}")

    def carbon_economics(
        self,
        *,
        site_scale: float | None = None,
        mean_access_km: float | None = None,
        market_access_km: float | None = None,
        servicing_offset_pct: float | None = None,
        secondary_use_ratio: float | None = None,
    ) -> ToolOutcome:
        """Development-incentive projection for a parcel, via the MCP host
        (`estimate_development_incentive`). Real numbers; fail-soft."""
        from src.agentic_layer.assistant.mcp_host import get_mcp_host

        args = {
            "site_scale": float(site_scale or 0.0),
            "mean_access_km": float(mean_access_km or 0.0),
            "market_access_km": float(market_access_km or 0.0),
            "servicing_offset_pct": float(servicing_offset_pct or 0.0),
            "secondary_use_ratio": float(secondary_use_ratio or 0.0),
        }
        res = get_mcp_host().call_tool("estimate_development_incentive", args)
        if not res.get("ok"):
            return _outcome(f"carbon_economics unavailable: {res.get('error')}")
        return _outcome(f"estimate_development_incentive({args}) → {res['result']}")

    # ── hybrid graphrag (Spec 8 Tier-2) ───────────────────────────────────
    def hybrid_graphrag_search(
        self,
        *,
        query: str = "",
        entity_type: str | None = None,
        asset_class: str | None = None,
        top_k: int = 5,
    ) -> ToolOutcome:
        """Fused graph + text + embedding retrieval for comprehensive land intelligence.

        Runs three retrieval paths (KG graph traversal, vector RAG over the
        corporate KB, and hybrid embedding search over co-located entity
        embeddings), then fuses and reranks the evidence. Gracefully degrades:
        when the flag ``REOS_HYBRID_GRAPHRAG_ENABLED`` is off, or when any
        backend is unavailable, the corresponding path is skipped."""
        from src.agentic_layer.assistant.hybrid_graphrag import (
            HybridGraphRAGRouter,
            hybrid_graphrag_enabled,
        )

        if not hybrid_graphrag_enabled():
            return _outcome(
                "hybrid_graphrag_search: disabled (REOS_HYBRID_GRAPHRAG_ENABLED=0). "
                "Enable it to fuse graph + text + embedding retrieval.",
                artifact={"type": "hybrid_graphrag", "disabled": True},
            )

        try:
            router = HybridGraphRAGRouter()
            result = router.search(
                query=query or "",
                entity_type=entity_type,
                asset_class=asset_class,
                top_k=min(int(top_k or 5), 20),
            )
        except Exception as exc:  # noqa: BLE001
            logger.debug("hybrid_graphrag_search failed: %s", exc)
            return _outcome(
                f"hybrid_graphrag_search failed: {exc}",
                artifact={"type": "hybrid_graphrag", "disabled": False, "error": str(exc)},
            )

        entities = result.get("entities") or []
        passages = result.get("passages") or []
        hybrid_matches = result.get("hybrid_matches") or []
        reranked = result.get("reranked") or []
        answer_hint = str(result.get("answer_hint") or "")
        sources = result.get("sources") or []

        # Build a compact observation the synthesiser can consume.
        lines = [answer_hint] if answer_hint else []
        if reranked:
            lines.append(f"Top fused result: {reranked[0].get('name')} ({reranked[0].get('source')}, "
                         f"score={reranked[0].get('final_score')})")
        lines.append(
            f"Breakdown: {len(entities)} KG entities, {len(passages)} passages, "
            f"{len(hybrid_matches)} hybrid matches → {len(reranked)} fused items."
        )
        obs = "\n".join(lines)

        citations: list[dict[str, Any]] = []
        for r in entities[:10]:
            citations.append(
                {"type": "entity", "id": str(r.get("id") or ""), "label": str(r.get("name") or "")}
            )
        for p in passages[:10]:
            citations.append(
                {"type": "passage", "id": str(p.get("doc_id") or ""), "label": str(p.get("doc_id") or "")}
            )

        evidence_graph = result.get("evidence_graph")
        graph_artifact = None
        if evidence_graph and (evidence_graph.get("nodes") or evidence_graph.get("links")):
            graph_artifact = {
                "type": "graph",
                "title": "Hybrid GraphRAG — evidence subgraph",
                "nodes": evidence_graph["nodes"],
                "links": evidence_graph["links"],
            }

        artifact: dict[str, Any] | None = None
        if graph_artifact:
            artifact = graph_artifact

        return _outcome(obs, artifact=artifact, citations=citations)

    def trigger_swarm_run(
        self,
        *,
        countries: list[str] | None = None,
        provider: str = "deepseek",
        mode: str = "live",
        workers: int = 1,
        hours: float = 12.0,
    ) -> ToolOutcome:
        """Start a country-scoped, model-chosen autonomous swarm run (daemon + worker(s))."""
        from src.api.swarm_service import start_swarm_run

        if not countries:
            return _outcome("trigger_swarm_run failed: countries list is required and cannot be empty.")

        try:
            res = start_swarm_run(
                countries=countries,
                provider=provider,
                mode=mode,
                workers=workers,
                hours=hours,
            )
            obs = f"trigger_swarm_run successfully started: {res.get('message')}"
            return _outcome(obs)
        except Exception as exc:
            return _outcome(f"trigger_swarm_run failed: {exc}")


__all__ = ["AssistantTools", "ToolOutcome"]

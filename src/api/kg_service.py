"""KG read API (Flow-1 Graph tab) — cross-run Knowledge Graph → graph + stats.

Turns the persistent KG (whatever backend the platform writes to — json /
postgres / neo4j) into the two payloads the cockpit ``Graph`` tab consumes:

* ``kg_graph`` — a ``{nodes, links}`` graph for ``react-force-graph``, with the
  filters that let the operator re-assemble the graph "under different
  assumptions" (country / asset class / predicate / min-confidence / since-run)
  applied **server-side**, and a ``limit`` that caps the node count (ranked by
  degree, so the most-connected nodes survive truncation) with a ``truncated``
  flag.
* ``kg_stats`` — headline counts (by asset class / country / predicate / type)
  plus a cumulative growth series derived from ``first_seen_run_ref`` so the
  cockpit can show the KG *growing* over successive runs.

Read-only and defensive: a missing / empty KG yields empty collections. Mirrors
``src/runtime/swarm/candidate_map.py`` (the GeoJSON map endpoint) so both
surfaces read the same store the platform is actually writing to. The
``{nodes, links}`` shape matches ``scripts/kg_visualize.py`` so the format is
already proven against the live KG.
"""

from __future__ import annotations

import re
from typing import Any

_TOKEN_RE = re.compile(r"[a-z0-9]+")

# Map common free-text asset-class terms to the stored canonical slugs.
_ASSET_CLASS_SYNONYMS: dict[str, str] = {
    "industrial": "industrial_land",
    "industrial land": "industrial_land",
    "industrial_land": "industrial_land",
    "logistics": "industrial_land",
    "residential": "residential_land",
    "residential land": "residential_land",
    "residential_land": "residential_land",
    "commercial": "commercial_land",
    "commercial land": "commercial_land",
    "commercial_land": "commercial_land",
    "retail": "commercial_land",
    "office": "commercial_land",
    "agricultural": "agricultural_land",
    "agricultural land": "agricultural_land",
    "agricultural_land": "agricultural_land",
    "farmland": "agricultural_land",
    "plantation": "agricultural_land",
    "mixed": "mixed_development_land",
    "mixed use": "mixed_development_land",
    "mixed development": "mixed_development_land",
    "mixed_development_land": "mixed_development_land",
    "transit": "transit_oriented_land",
    "transit oriented": "transit_oriented_land",
    "tod": "transit_oriented_land",
    "transit_oriented_land": "transit_oriented_land",
}


def _re_tokens(text: str) -> list[str]:
    return _TOKEN_RE.findall((text or "").lower())


def _coerce_iso2(country: str | None) -> str:
    """Free-text country → ISO-3166 alpha-2 (e.g. 'CountryA' → 'MY'); '' when
    unknown so the caller treats it as 'no country filter' rather than blocking."""
    if not (country or "").strip():
        return ""
    try:
        from src.agentic_layer.schemas.knowledge_graph import coerce_country_iso2

        return coerce_country_iso2(country, default="")
    except Exception:  # noqa: BLE001
        s = (country or "").strip().upper()
        return s if len(s) == 2 else ""


def _normalize_asset_class(asset_class: str | None) -> str | None:
    """Normalize a free-text asset class to a canonical slug, else lowercase."""
    s = (asset_class or "").strip().lower()
    if not s:
        return None
    return _ASSET_CLASS_SYNONYMS.get(s, s)


def _default_kg_store() -> Any | None:
    """Resolve the configured KG backend (json / postgres / neo4j)."""
    try:
        from src.agentic_layer.services.kg_store import get_default_kg_store

        return get_default_kg_store()
    except Exception:  # noqa: BLE001 — read path must never crash the API
        return None


def _collect_edges(store: Any) -> list[Any]:
    """Every KG edge, defensively.

    Prefers the backend's ``all_edges()`` (all three stores implement it); falls
    back to walking ``all_entities()`` + ``get_edges_for_entity()`` for any
    backend that predates it, de-duplicating by ``edge_id``.
    """
    all_edges = getattr(store, "all_edges", None)
    if callable(all_edges):
        try:
            return list(all_edges())
        except Exception:  # noqa: BLE001
            pass
    edges: dict[str, Any] = {}
    get_for = getattr(store, "get_edges_for_entity", None)
    entities = store.all_entities() if hasattr(store, "all_entities") else []
    if callable(get_for):
        for entity in entities:
            eid = getattr(entity, "entity_id", None)
            if not eid:
                continue
            for edge in get_for(eid) or []:
                ek = getattr(edge, "edge_id", None)
                if ek and ek not in edges:
                    edges[ek] = edge
    return list(edges.values())


def _degree_map(edges: list[Any]) -> dict[str, int]:
    """Undirected degree over ALL edges (so node size reflects true
    connectivity, not the filtered subgraph)."""
    degree: dict[str, int] = {}
    for edge in edges:
        subj = getattr(edge, "subject_id", None)
        obj = getattr(edge, "object_id", None)
        if subj:
            degree[subj] = degree.get(subj, 0) + 1
        if obj:
            degree[obj] = degree.get(obj, 0) + 1
    return degree


def _node_dict(ent: Any, degree: dict[str, int]) -> dict[str, Any]:
    """One force-graph node from a KG entity. ``region``/``locality`` are
    exposed so the cockpit can cluster + draw hull territories by region."""
    return {
        "id": getattr(ent, "entity_id", None),
        "label": getattr(ent, "canonical_name", None),
        "assetClass": getattr(ent, "asset_class", None),
        "country": getattr(ent, "country_iso2", None),
        "region": getattr(ent, "region", None),
        "locality": getattr(ent, "locality", None),
        "entityType": getattr(ent, "entity_type", None),
        "degree": degree.get(getattr(ent, "entity_id", ""), 0),
        "lat": getattr(ent, "latitude", None),
        "lon": getattr(ent, "longitude", None),
        "relevance": getattr(ent, "land_relevance_score", None),
        "confidence": getattr(ent, "confidence_score", None),
        "industryLabel": getattr(ent, "industry_label", None),
        "volumeTpd": getattr(ent, "volume_gdv_known", None),
        "firstSeenRun": getattr(ent, "first_seen_run_ref", None),
        "lastSeenRun": getattr(ent, "last_seen_run_ref", None),
    }


def _link_dict(edge: Any) -> dict[str, Any]:
    return {
        "source": getattr(edge, "subject_id", None),
        "target": getattr(edge, "object_id", None),
        "predicate": (getattr(edge, "predicate", None) or "").upper(),
        "confidence": round(float(getattr(edge, "confidence", 0.0) or 0.0), 4),
        "evidenceRunRefs": list(getattr(edge, "evidence_run_refs", None) or []),
    }


def _ego_graph(
    focus_id: str,
    entities: list[Any],
    edges: list[Any],
    degree: dict[str, int],
    store: Any,
    *,
    depth: int = 1,
) -> dict[str, Any]:
    """The neighbourhood of a single node (click-to-expand). Returns the focus
    node + every node reachable within ``depth`` hops + the edges among them —
    unfiltered, so expand always reveals the full local network. Unknown id →
    empty (nothing to expand)."""
    by_id = {getattr(e, "entity_id", None): e for e in entities}
    totals = {
        "nodes": int(store.entity_count()) if store is not None else 0,
        "edges": int(store.edge_count()) if store is not None else 0,
    }
    if focus_id not in by_id:
        return {"nodes": [], "links": [], "total": {**totals, "matchedNodes": 0},
                "truncated": False, "focus": focus_id}
    adjacency: dict[str, set[str]] = {}
    for edge in edges:
        subj = getattr(edge, "subject_id", None)
        obj = getattr(edge, "object_id", None)
        if subj and obj:
            adjacency.setdefault(subj, set()).add(obj)
            adjacency.setdefault(obj, set()).add(subj)
    keep: set[str] = {focus_id}
    frontier: set[str] = {focus_id}
    for _ in range(max(1, int(depth))):
        nxt = {n for nid in frontier for n in adjacency.get(nid, set())} - keep
        if not nxt:
            break
        keep |= nxt
        frontier = nxt
    nodes = [_node_dict(by_id[nid], degree) for nid in keep if nid in by_id]
    links = [
        _link_dict(edge)
        for edge in edges
        if getattr(edge, "subject_id", None) in keep and getattr(edge, "object_id", None) in keep
    ]
    return {"nodes": nodes, "links": links, "total": {**totals, "matchedNodes": len(nodes)},
            "truncated": False, "focus": focus_id}


def kg_graph(
    *,
    kg_store: Any | None = None,
    country: str | None = None,
    asset_class: str | None = None,
    predicates: str | None = None,
    min_confidence: float = 0.0,
    since_run: str | None = None,
    limit: int = 1500,
    focus: str | None = None,
    depth: int = 1,
) -> dict[str, Any]:
    """The cross-run KG as ``{nodes, links}`` for the cockpit Graph tab.

    All filters are optional and applied server-side. ``predicates`` is a
    comma-separated list of canonical predicate names. ``since_run`` keeps only
    nodes first seen at/after that run ref (run refs are timestamp-prefixed, so
    a lexicographic compare orders them by time). ``limit`` caps the node count;
    nodes are ranked by degree before truncation and ``truncated`` is set when
    the filtered match count exceeds the cap.

    ``focus`` switches to **ego/expand** mode: the focus node + its neighbours
    within ``depth`` hops + their interconnecting edges (unfiltered, uncapped),
    so click-to-expand always has the neighbours present.
    """
    store = kg_store if kg_store is not None else _default_kg_store()
    entities = store.all_entities() if store is not None else []
    edges = _collect_edges(store) if store is not None else []

    focus_id = (focus or "").strip() or None
    if focus_id:
        return _ego_graph(focus_id, entities, edges, _degree_map(edges), store, depth=depth)

    country_f = _coerce_iso2(country) or None
    asset_f = _normalize_asset_class(asset_class)
    pred_set = {p.strip().upper() for p in (predicates or "").split(",") if p.strip()} or None
    try:
        min_conf = min(1.0, max(0.0, float(min_confidence)))
    except (TypeError, ValueError):
        min_conf = 0.0
    since = (since_run or "").strip() or None
    cap = max(1, int(limit))

    degree = _degree_map(edges)

    selected: list[Any] = []
    for ent in entities:
        iso2 = getattr(ent, "country_iso2", None) or ""
        cat = getattr(ent, "asset_class", None) or ""
        if country_f and iso2.upper() != country_f:
            continue
        if asset_f and cat.lower() != asset_f:
            continue
        if since and (getattr(ent, "first_seen_run_ref", None) or "") < since:
            continue
        selected.append(ent)

    # Most-connected nodes survive truncation.
    selected.sort(key=lambda e: degree.get(getattr(e, "entity_id", ""), 0), reverse=True)
    matched_nodes = len(selected)
    truncated = matched_nodes > cap
    selected = selected[:cap]
    keep_ids = {getattr(e, "entity_id", None) for e in selected}

    nodes = [_node_dict(ent, degree) for ent in selected]

    links: list[dict[str, Any]] = []
    for edge in edges:
        subj = getattr(edge, "subject_id", None)
        obj = getattr(edge, "object_id", None)
        if subj not in keep_ids or obj not in keep_ids:
            continue
        pred = (getattr(edge, "predicate", None) or "").upper()
        if pred_set and pred not in pred_set:
            continue
        if float(getattr(edge, "confidence", 0.0) or 0.0) < min_conf:
            continue
        links.append(_link_dict(edge))

    return {
        "nodes": nodes,
        "links": links,
        "total": {
            "nodes": int(store.entity_count()) if store is not None else 0,
            "edges": int(store.edge_count()) if store is not None else 0,
            "matchedNodes": matched_nodes,
        },
        "truncated": truncated,
    }


def kg_stats(*, kg_store: Any | None = None) -> dict[str, Any]:
    """Headline KG stats for the Graph-tab control rail.

    Counts by asset class / country / predicate / entity-type, plus a cumulative
    ``growth`` series (one point per ``first_seen_run_ref``, runs sorted
    ascending) so the cockpit can render a "KG is growing" sparkline.
    """
    store = kg_store if kg_store is not None else _default_kg_store()
    entities = store.all_entities() if store is not None else []
    edges = _collect_edges(store) if store is not None else []

    by_asset_class: dict[str, int] = {}
    by_country: dict[str, int] = {}
    by_type: dict[str, int] = {}
    first_seen: dict[str, int] = {}
    for ent in entities:
        cat = getattr(ent, "asset_class", None) or "unknown"
        iso2 = getattr(ent, "country_iso2", None) or "??"
        etype = getattr(ent, "entity_type", None) or "unknown"
        by_asset_class[cat] = by_asset_class.get(cat, 0) + 1
        by_country[iso2] = by_country.get(iso2, 0) + 1
        by_type[etype] = by_type.get(etype, 0) + 1
        run = getattr(ent, "first_seen_run_ref", None) or "unknown"
        first_seen[run] = first_seen.get(run, 0) + 1

    by_predicate: dict[str, int] = {}
    for edge in edges:
        pred = (getattr(edge, "predicate", None) or "unknown").upper()
        by_predicate[pred] = by_predicate.get(pred, 0) + 1

    growth: list[dict[str, Any]] = []
    cumulative = 0
    for run in sorted(first_seen):
        cumulative += first_seen[run]
        growth.append({"runRef": run, "cumulativeNodes": cumulative})

    def _sorted_desc(counts: dict[str, int]) -> dict[str, int]:
        return dict(sorted(counts.items(), key=lambda kv: kv[1], reverse=True))

    return {
        "entityCount": int(store.entity_count()) if store is not None else len(entities),
        "edgeCount": int(store.edge_count()) if store is not None else len(edges),
        "byAssetClass": _sorted_desc(by_asset_class),
        "byCountry": _sorted_desc(by_country),
        "byPredicate": _sorted_desc(by_predicate),
        "byEntityType": _sorted_desc(by_type),
        "growth": growth,
    }


def kg_search(
    *,
    kg_store: Any | None = None,
    query: str = "",
    country: str | None = None,
    asset_class: str | None = None,
    limit: int = 20,
) -> dict[str, Any]:
    """Substring/facet search over KG entities for the conversational Assistant.

    Matches ``query`` against the canonical name (case-insensitive substring),
    optionally narrowed by ``country`` / ``asset_class``, ranked by degree then
    relevance so the most-connected/relevant entities come first. Returns
    compact rows (name, country, asset class, degree, relevance, capacity,
    coords) the agent can cite — never the full entity blob.
    """
    store = kg_store if kg_store is not None else _default_kg_store()
    entities = store.all_entities() if store is not None else []
    edges = _collect_edges(store) if store is not None else []
    degree = _degree_map(edges)

    q = (query or "").strip().lower()
    # Tokens of length >=3 — a verbose natural-language query becomes terms, not a
    # single substring that almost never matches a short canonical name.
    q_tokens = [t for t in _re_tokens(q) if len(t) >= 3]
    # Normalize facets to the stored canonical forms: "CountryA" -> "MY",
    # "industrial" / "industrial land" -> "industrial_land". Previously
    # "CountryA".upper() != "MY" silently matched nothing.
    country_f = _coerce_iso2(country) or None
    asset_f = _normalize_asset_class(asset_class)

    faceted: list[Any] = []
    for ent in entities:
        iso2 = getattr(ent, "country_iso2", None) or ""
        cat = getattr(ent, "asset_class", None) or ""
        if country_f and iso2.upper() != country_f:
            continue
        if asset_f and cat.lower() != asset_f:
            continue
        faceted.append(ent)

    # Query handling: prefer entities whose NAME hits a query token; but when
    # facets are given, fall back to the faceted set so a verbose query never
    # zeroes out a valid facet search (e.g. country=MY + asset_class=industrial_land).
    if q_tokens:
        name_hits = [
            e for e in faceted
            if any(tok in (getattr(e, "canonical_name", None) or "").lower() for tok in q_tokens)
        ]
        if name_hits:
            matched = name_hits
        elif country_f or asset_f:
            matched = faceted
        else:
            matched = []
    else:
        matched = faceted

    def _rank(ent: Any) -> tuple[int, float]:
        return (
            degree.get(getattr(ent, "entity_id", ""), 0),
            float(getattr(ent, "land_relevance_score", 0.0) or 0.0),
        )

    matched.sort(key=_rank, reverse=True)
    total = len(matched)
    cap = max(1, int(limit))
    results = [
        {
            "id": getattr(ent, "entity_id", None),
            "name": getattr(ent, "canonical_name", None),
            "country": getattr(ent, "country_iso2", None),
            "assetClass": getattr(ent, "asset_class", None),
            "degree": degree.get(getattr(ent, "entity_id", ""), 0),
            "relevance": getattr(ent, "land_relevance_score", None),
            "confidence": getattr(ent, "confidence_score", None),
            "volumeTpd": getattr(ent, "volume_gdv_known", None),
            "industryLabel": getattr(ent, "industry_label", None),
            "locality": getattr(ent, "locality", None),
            "lat": getattr(ent, "latitude", None),
            "lon": getattr(ent, "longitude", None),
        }
        for ent in matched[:cap]
    ]
    return {"results": results, "count": len(results), "totalMatched": total}


__all__ = ["kg_graph", "kg_stats", "kg_search"]

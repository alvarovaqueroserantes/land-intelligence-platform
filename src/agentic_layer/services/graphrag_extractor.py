"""GraphRAGExtractor — Phase 5 facade + Phase 7 (G-12) persistent KG upserter.

Phase-5 facade over the regional dossier compilation + land-relationship triplet
extraction (`_compile_regional_dossier`). The documented Platform LandIntel
predicates are:
  OWNS | LISTED_BY | ANCHORED_BY | NEAR | WITHIN | ADJACENT_TO |
  REZONING_CANDIDATE_OF.

Phase 7 (G-11 / G-12):

  • `kg_upserter`              — upserts triplets into the persistent KG
                                 store (cross-run accumulation).
  • `compile_with_kg_upsert()` — runs the existing dossier compilation and,
                                 once the structured triplets are in hand,
                                 upserts them into the KG. The agent reads
                                 the upsert summary to populate
                                 `landintel_health.kg`.

Reference: docs-vault:docs/08-knowledge/wtb/improvement-plan/2026-05-09_sitescout-improvement-plan.md §8 G-09 / G-12.
"""
from __future__ import annotations

from typing import Any

from src.agentic_layer.services.kg_store import (
    KGStore,
    KGStoreInterface,
    KGUpserter,
    get_default_kg_store,
)


class GraphRAGExtractor:
    """Phase-5 facade + Phase-7 KG upsert pass."""

    def __init__(
        self,
        *,
        agent: Any,
        kg_store: KGStoreInterface | None = None,
        entity_resolver: Any | None = None,
        override_store: Any | None = None,
    ) -> None:
        self._agent = agent
        # Phase 7 — wire the persistent KG. Default singleton lets the
        # cross-run accumulation work without per-run construction.
        self._kg_store = kg_store or get_default_kg_store()
        self._kg_upserter = KGUpserter(store=self._kg_store)
        # Phase 15 (G-22) — entity resolver. Constructed lazily so we
        # don't import `entity_resolver` at module-load time (avoids any
        # future import cycle with `kg_store`). Tests inject a custom
        # resolver; production gets the offline-default pair which
        # behaves identically to Phase 7 (deterministic floor only).
        if entity_resolver is None:
            from src.agentic_layer.services.entity_resolver import (
                EntityOverrideStore,
                EntityResolver,
            )

            resolved_override_store = override_store or EntityOverrideStore()
            entity_resolver = EntityResolver(
                kg_store=self._kg_store,
                override_store=resolved_override_store,
            )
            self._override_store = resolved_override_store
        else:
            self._override_store = override_store
        self._entity_resolver = entity_resolver
        self._kg_upserter.set_entity_resolver(entity_resolver)

    def compile_regional_dossier(
        self,
        *,
        run_ref: str,
        locality_label: str,
        regional_profile: dict[str, Any],
        qualified_candidates: list[dict[str, Any]],
        evidence_map: dict[str, str],
    ) -> tuple[str, dict[str, Any]]:
        """Build the regional dossier markdown + market_dynamics_section dict.

        Returns `(dossier_md, market_dynamics_section)` — the second element
        is the structured triplets block embedded in
        `04_agentic/maps_candidate_registry.json` and consumed by the
        Decision Room's `CompetitorKnowledgeGraph` panel.
        """
        return self._agent._compile_regional_dossier(
            run_ref=run_ref,
            locality_label=locality_label,
            regional_profile=regional_profile,
            qualified_candidates=qualified_candidates,
            evidence_map=evidence_map,
        )

    def fetch_regional_industry_profile(
        self, *, locality_label: str, country: str, testing_mode: bool = False
    ) -> dict[str, Any]:
        """Fetch the dynamic regional profile that seeds the dossier."""
        return self._agent._fetch_regional_industry_profile(
            locality_label=locality_label,
            country=country,
            testing_mode=testing_mode,
        )

    # ------------------------------------------------------------------
    # Phase 7 (G-12) — persistent KG upsert pass
    # ------------------------------------------------------------------

    @property
    def kg_store(self) -> KGStoreInterface:
        return self._kg_store

    @property
    def entity_resolver(self) -> Any:
        return self._entity_resolver

    @property
    def entity_override_store(self) -> Any | None:
        return self._override_store

    @property
    def kg_upserter(self) -> KGUpserter:
        return self._kg_upserter

    # ------------------------------------------------------------------
    # Triplet coercion — accept dict-shaped or markdown-string inputs.
    # ------------------------------------------------------------------

    # Match `(Subject) -[predicate]-> (Object)` lines anywhere in the
    # Markdown stream. Same regex as MCP `_parse_triplets`.
    _TRIPLET_LINE_RE = __import__("re").compile(
        r"\((.+?)\)\s*-\[(.+?)\]->\s*\((.+?)\)"
    )

    @classmethod
    def _coerce_triplets(
        cls, market_dynamics_section: dict[str, Any] | str | None
    ) -> list[dict[str, Any]]:
        """Coerce the dossier's market_dynamics section into a
        triplet list regardless of whether the caller passed a dict or
        a markdown string. Never raises; on any defensive miss returns
        `[]`."""
        if market_dynamics_section is None:
            return []
        # Dict path (original Phase-7 contract).
        if isinstance(market_dynamics_section, dict):
            raw = market_dynamics_section.get("triplets") or []
            return [t for t in raw if isinstance(t, dict)]
        # String path (the dossier function's actual return shape).
        if isinstance(market_dynamics_section, str):
            triplets: list[dict[str, Any]] = []
            for line in market_dynamics_section.splitlines():
                match = cls._TRIPLET_LINE_RE.search(line)
                if not match:
                    continue
                pred_raw = match.group(2).strip()
                confidence = 0.6
                if ":" in pred_raw:
                    parts = pred_raw.split(":")
                    pred_raw = parts[0].strip()
                    try:
                        confidence = float(parts[1].strip())
                    except ValueError:
                        confidence = 0.6
                triplets.append(
                    {
                        "subject": match.group(1).strip(),
                        "predicate": pred_raw,
                        "object": match.group(3).strip(),
                        "raw": match.group(0),
                        "confidence": confidence,
                    }
                )
            return triplets
        # Unknown shape — defensive no-op.
        return []

    def upsert_triplets_into_kg(
        self,
        *,
        market_dynamics_section: dict[str, Any] | str,
        run_ref: str,
        country_iso2: str | None,
        candidates: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Upsert the dossier's competitive triplets into the persistent KG.

        Historically `_compile_regional_dossier` returned a Markdown
        *string* for the market_dynamics section; the Phase-7 upserter
        was originally typed for a dict and called `.get("triplets")`,
        which silently failed in production with
        `'str' object has no attribute 'get'`.

        Phase-15-+ fix: accept both shapes. When given a dict, read
        `market_dynamics_section["triplets"]` as before. When given a
        string, parse the `(Subject) -[predicate]-> (Object)` lines via
        the same regex the MCP `_parse_triplets` tool uses. Either path
        yields the same downstream triplet list — the persistent KG and
        Phase-15 EntityResolver upsert exactly as documented.
        """
        triplets = self._coerce_triplets(market_dynamics_section)
        if not triplets:
            return {
                "upserted_entities": 0,
                "upserted_edges": 0,
                "store_index_hash": self._kg_store.store_index_hash(),
                "entity_count_after": self._kg_store.entity_count(),
                "edge_count_after": self._kg_store.edge_count(),
            }

        # Build a candidate-name → candidate dict lookup so the upserter can
        # enrich entities (country, asset_class) when triplet names
        # match a staged candidate.
        from src.agentic_layer.schemas.knowledge_graph import normalize_canonical_name

        candidates_by_canonical_name: dict[str, dict[str, Any]] = {}
        for candidate in candidates or []:
            name = (
                candidate.get("company_name")
                or (candidate.get("location_identity") or {}).get("company_name")
                or ""
            )
            key = normalize_canonical_name(name)
            if key:
                candidates_by_canonical_name[key] = candidate

        return self._kg_upserter.upsert_triplets(
            triplets,
            run_ref=run_ref,
            country_iso2=country_iso2,
            candidates_by_canonical_name=candidates_by_canonical_name,
        )

    def attach_kg_links_to_candidates(
        self,
        *,
        candidates: list[dict[str, Any]],
        country_iso2: str | None,
    ) -> int:
        """Attach `kg_links: list[KGEdgeRef]` to every candidate that has KG
        edges. Returns the number of candidates with at least one link.
        """
        from src.agentic_layer.schemas.knowledge_graph import derive_entity_id

        linked = 0
        for candidate in candidates:
            name = (
                candidate.get("company_name")
                or (candidate.get("location_identity") or {}).get("company_name")
                or ""
            )
            if not name:
                candidate["kg_links"] = []
                continue
            country = (
                (candidate.get("location_identity") or {}).get("country_iso2")
                or country_iso2
            )
            entity_id = derive_entity_id(country_iso2=country, canonical_name=name)
            edge_refs = self._kg_store.get_edge_refs_for_entity(entity_id)
            candidate["kg_links"] = [ref.to_serializable() for ref in edge_refs]
            if edge_refs:
                linked += 1
        return linked

    def get_hints_for_geography(
        self,
        *,
        country_iso2: str | None,
        asset_class: str | None = None,
    ) -> list[dict[str, Any]]:
        """Cross-run hints surfaced in `discovery_plan.kg_hints`."""
        hints = self._kg_store.get_hints_for_geography(
            country_iso2=country_iso2, asset_class=asset_class
        )
        return [hint.to_serializable() for hint in hints]

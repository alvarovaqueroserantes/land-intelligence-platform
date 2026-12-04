"""DiscoveryPlanService — Phase 5 facade + Phase 7 KG hints + Phase 8 active learning.

Phase-5 facade over the discovery-plan resolution path: deterministic
fallback → coordinate-Scout LLM plan → RAG-grounded query expansion (G-04).
The agent retains the implementation; this module publishes the typed
public interface that Phase-N+ work plugs into:

  • Phase 7 (G-12) — `attach_kg_hints()` injects cross-run KG hints.
  • Phase 8 (G-13) — `attach_active_learning_weights()` injects Thompson
                     posteriors so verified-in-the-field query patterns
                     bubble up the plan's query order.
  • Phase 11 (G-19) — country/district auto-enrichment.

Reference: docs-vault:docs/08-knowledge/wtb/improvement-plan/2026-05-09_sitescout-improvement-plan.md §8 G-09 / G-13.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from src.agentic_layer.services.country_district_context import (
    CountryDistrictContextService,
)
from src.agentic_layer.services.query_posterior_store import (
    QueryPosteriorStore,
    SQLiteQueryPosteriorStore,
    ThompsonSampler,
)
from src.config.settings import config


@dataclass(frozen=True)
class PlanResolution:
    """Outcome of `resolve()` — the resolved plan plus the rag_status block."""

    plan: dict[str, Any]
    rag_status: dict[str, Any]


class DiscoveryPlanService:
    """Phase-5 typed facade. Phase 8 lands the third real implementation
    migration: the active-learning weights live inside this facade."""

    DEFAULT_POSTERIOR_DB = "agentic_memory.db"

    def __init__(
        self,
        *,
        agent: Any,
        posterior_store: QueryPosteriorStore | None = None,
        thompson_seed: int | None = None,
        country_district_context_service: CountryDistrictContextService | None = None,
    ) -> None:
        self._agent = agent
        # Phase 8 — wire the posterior store + Thompson sampler. Default to
        # SQLite at `cache/agentic_memory.db` so the store is co-located with
        # `field_feedback`. Tests inject a fresh path via `posterior_store`.
        self._posterior_store: QueryPosteriorStore = posterior_store or SQLiteQueryPosteriorStore(
            db_path=config.Paths.CACHE_DIR / self.DEFAULT_POSTERIOR_DB
        )
        self._thompson_sampler = ThompsonSampler(
            store=self._posterior_store, seed=thompson_seed
        )
        # Phase 11 (G-19) — country/district context cache + lazy generator.
        # Uses the agent's `hunt_market` as the LLM-backed generator unless a
        # service is supplied directly (tests). The default service writes
        # under `data/04_external/synthetic_contexts/` and can degrade safely.
        self._country_district_context_service = (
            country_district_context_service
            or CountryDistrictContextService(agent=agent, enabled=True)
        )

    def resolve(
        self,
        *,
        latitude: float,
        longitude: float,
        radius_km: float,
        discovery_plan: dict[str, Any] | None = None,
        regional_profile: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Resolve a coordinate-anchored discovery plan (deterministic / Scout / RAG)."""
        return self._agent._resolve_coordinate_discovery_plan(
            latitude=float(latitude),
            longitude=float(longitude),
            radius_km=float(radius_km),
            discovery_plan=discovery_plan,
            regional_profile=regional_profile or {},
        )

    def expand_with_rag(self, plan: dict[str, Any]) -> PlanResolution:
        """Apply RAG-grounded query expansion (G-04). Returns plan + rag_status."""
        rag_status, expanded = self._agent._apply_rag_query_expansion(plan)
        return PlanResolution(plan=expanded, rag_status=rag_status)

    def default_subregions(self, anchor_lat: float, anchor_lon: float) -> list[str]:
        """Subregion labels for the agent's existing default sweep behavior."""
        return self._agent._default_subregions(anchor_lat, anchor_lon)

    # ------------------------------------------------------------------
    # Phase 7 (G-12) — KG hint surfacing
    # ------------------------------------------------------------------

    def attach_kg_hints(
        self,
        *,
        plan: dict[str, Any],
        country_iso2: str | None,
        asset_class: str | None = None,
    ) -> dict[str, Any]:
        """Attach `kg_hints` to the plan based on the persistent KG.

        The hints are pulled from the cross-run KG store via the
        `GraphRAGExtractor` (which owns the KG handle in this Phase). When
        the KG is empty (first run in a geography), `kg_hints` is `[]`.

        Returns the plan with the new key; never mutates the input dict.
        """
        try:
            extractor = getattr(self._agent, "graphrag_extractor", None)
            if extractor is None:
                return {**plan, "kg_hints": []}
            hints = extractor.get_hints_for_geography(
                country_iso2=country_iso2, asset_class=asset_class
            )
        except Exception:
            hints = []
        merged = dict(plan)
        merged["kg_hints"] = list(hints)
        return merged

    def seed_from_kg(
        self,
        *,
        country_iso2: str | None,
        asset_class: str | None = None,
    ) -> dict[str, Any]:
        """Roadmap 4.2 — explicit cross-run discovery seeding.

        Returns a structured dossier the agent's discovery loop can use to
        pre-warm candidate consideration. Each seed carries the canonical
        name, country, asset class, last-known coordinates (when
        available), and the number of prior runs that observed the
        entity. The `seed_yield` count goes into the run's
        `kg_telemetry.seed_yield` field so operators can see at a glance
        how much the cross-run KG contributed.

        Distinct from `attach_kg_hints()`: hints are *predicate-level*
        observations (e.g. "we've seen this competitor in two prior
        runs"); seeds are *entity-level* discovery candidates ready for
        the BrightData / Maps qualifier to verify.

        Returns:
            {
                "seeds": [
                    {
                        "entity_id": str,
                        "canonical_name": str,
                        "country_iso2": str | None,
                        "asset_class": str | None,
                        "latitude": float | None,
                        "longitude": float | None,
                        "address_line": str | None,
                        "industry_code": str | None,
                        "volume_gdv_known": float | None,
                        "prior_run_refs": list[str],
                        "related_run_count": int,
                    },
                    ...
                ],
                "seed_yield": int,                # total seed count
                "from_country": str | None,
                "from_category": str | None,
            }
        """
        try:
            extractor = getattr(self._agent, "graphrag_extractor", None)
            if extractor is None:
                # No extractor at all → use the process-wide default singleton.
                from src.agentic_layer.services.kg_store import get_default_kg_store
                store = get_default_kg_store()
            else:
                # The extractor exists. Honour its `kg_store` attribute even
                # when it is explicitly None — an extractor that has set
                # `kg_store = None` is signalling that the KG is intentionally
                # unavailable. Returning empty seeds is the safe behaviour.
                store = getattr(extractor, "kg_store", None)
                if store is None:
                    return {
                        "seeds": [],
                        "seed_yield": 0,
                        "from_country": country_iso2,
                        "from_category": asset_class,
                    }
        except Exception:
            return {
                "seeds": [],
                "seed_yield": 0,
                "from_country": country_iso2,
                "from_category": asset_class,
            }

        try:
            hints = store.get_hints_for_geography(
                country_iso2=country_iso2, asset_class=asset_class
            )
        except Exception:
            hints = []

        seeds: list[dict[str, Any]] = []
        for hint in hints:
            try:
                entity = store.get_entity(hint.entity_id)
            except Exception:
                entity = None
            if entity is None:
                continue
            try:
                edges = store.get_edges_for_entity(entity.entity_id)
            except Exception:
                edges = []
            prior_runs: list[str] = []
            for edge in edges:
                for run_ref in (getattr(edge, "evidence_run_refs", None) or []):
                    if run_ref and run_ref not in prior_runs:
                        prior_runs.append(run_ref)
            seeds.append({
                "entity_id": entity.entity_id,
                "canonical_name": entity.canonical_name,
                "country_iso2": entity.country_iso2,
                "asset_class": entity.asset_class,
                "latitude": entity.latitude,
                "longitude": entity.longitude,
                "address_line": entity.address_line,
                "industry_code": entity.industry_code,
                "volume_gdv_known": entity.volume_gdv_known,
                "prior_run_refs": prior_runs,
                "related_run_count": int(hint.related_run_count),
            })

        # P4 — enrich each seed with any universal IDs we have stored for
        # its canonical name. The qualify path's `_maybe_apply_kg_seed`
        # uses these to fall through to a cross-country prior verdict
        # when the canonical-name + H3 + category lookup misses. No-op
        # when EntityCapacityKG is unavailable (test contexts).
        try:
            from src.agentic_layer.services.entity_capacity_kg import (
                get_entity_capacity_kg,
            )
            ecap_kg = get_entity_capacity_kg()
        except Exception:
            ecap_kg = None
        if ecap_kg is not None:
            uid_yield = 0
            for seed in seeds:
                try:
                    uids = ecap_kg.universal_ids_for_canonical_name(
                        seed["canonical_name"],
                        category=seed.get("asset_class"),
                    )
                except Exception:
                    uids = {}
                if any(uids.values()):
                    seed["universal_ids"] = {
                        k: v for k, v in uids.items() if v
                    }
                    uid_yield += 1
        else:
            uid_yield = 0

        return {
            "seeds": seeds,
            "seed_yield": len(seeds),
            "universal_id_seed_yield": uid_yield,
            "from_country": country_iso2,
            "from_category": asset_class,
        }

    # ------------------------------------------------------------------
    # Phase 8 (G-13) — Thompson-Sampling active-learning weights
    # ------------------------------------------------------------------

    @property
    def posterior_store(self) -> QueryPosteriorStore:
        return self._posterior_store

    @property
    def thompson_sampler(self) -> ThompsonSampler:
        return self._thompson_sampler

    def attach_active_learning_weights(
        self,
        *,
        plan: dict[str, Any],
        country_iso2: str | None,
    ) -> dict[str, Any]:
        """Score each `targets[*].maps_queries` entry via Thompson Sampling.

        For every query the sampler emits `{thompson_sample, posterior_mean,
        successes, total, cold_start}`. Queries are then re-ranked
        descending by sample so verified-in-the-field patterns bubble up.
        Cold-start case (no posteriors) → uniform draws → no meaningful
        reordering, plan effectively unchanged.

        Returns a new plan dict with `targets[*].query_active_learning_weights`
        and a top-level `active_learning_summary` block. Never mutates input.
        """
        if not isinstance(plan, dict):
            return plan
        targets = plan.get("targets") or []
        if not targets:
            return plan

        provider = None  # Phase-8 leaves provider blank; per-provider posteriors land in Phase 12.
        new_targets: list[dict[str, Any]] = []
        any_observed = False
        total_queries = 0
        for target in targets:
            if not isinstance(target, dict):
                new_targets.append(target)
                continue
            queries = list(target.get("maps_queries") or [])
            asset_class = (
                str(target.get("optimizer_category") or target.get("asset_class") or "any")
                .strip()
                .lower()
            )
            scored = self._thompson_sampler.rank_queries(
                queries,
                geography=country_iso2,
                asset_class=asset_class,
                provider=provider,
            )
            total_queries += len(scored)
            for entry in scored:
                if not entry["cold_start"]:
                    any_observed = True
            updated_target = dict(target)
            updated_target["query_active_learning_weights"] = scored
            # Re-order maps_queries by Thompson sample (descending). Empty
            # input is preserved unchanged.
            if scored:
                updated_target["maps_queries"] = [entry["query"] for entry in scored]
            new_targets.append(updated_target)

        merged = dict(plan)
        merged["targets"] = new_targets
        merged["active_learning_summary"] = {
            "geography": (country_iso2 or "GLOBAL").upper() or "GLOBAL",
            "total_queries_scored": total_queries,
            "any_observed_posterior": any_observed,
            "posterior_count": self._posterior_store.posterior_count(),
        }
        return merged

    # ------------------------------------------------------------------
    # Phase 11 (G-19) — country/district context auto-enrichment
    # ------------------------------------------------------------------

    @property
    def country_district_context_service(self) -> CountryDistrictContextService:
        return self._country_district_context_service

    def attach_country_district_context(
        self,
        *,
        plan: dict[str, Any],
        country_iso2: str | None,
        district: str | None,
    ) -> dict[str, Any]:
        """Attach a `country_district_context` block to the plan.

        Looks up the (country, district) pair in the on-disk synthetic context
        cache; on miss, lazily invokes the agent's `hunt_market` to generate
        and persist a fresh per-district payload. The plan gains a single
        block with the documented shape:

            country_district_context = {
              "country_iso2": str,
              "district": str | None,
              "source": one of ALL_SOURCES,
              "cache_path_relative": str | None,
              "cache_hit": bool,
              "degradation": str | None,
              "context": dict,                 # may be {} when degraded/global
              "generated_at": str | None,
            }

        Never mutates the input plan; returns a new dict. Defensive on every
        path: invalid country, disabled service, generator failure, corrupt
        cache → plan still gets a block (the source label tells the caller).
        """
        if not isinstance(plan, dict):
            return plan
        try:
            result = self._country_district_context_service.lookup_or_generate(
                country_iso2=country_iso2 or "",
                district=district,
            )
            block = result.to_dict()
        except Exception as exc:  # last-resort guard so the plan is never lost
            block = {
                "country_iso2": (country_iso2 or "").upper(),
                "district": district,
                "source": "degraded",
                "cache_path_relative": None,
                "cache_hit": False,
                "degradation": f"unexpected: {type(exc).__name__}: {exc}",
                "context": {},
                "generated_at": None,
            }
        merged = dict(plan)
        merged["country_district_context"] = block
        return merged

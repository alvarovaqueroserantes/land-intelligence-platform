"""MapsProviderRouter — Phase 5 facade + Phase 12 cost-aware routing.

Phase-5 facade over the maps-provider selection / cascade / search logic that
lives inline on `LandIntelAgent`. The facade publishes a small, typed public
interface so:

  • Phase-12 (G-20) cost-aware routing — owned here.
  • Phase-6 (G-14) health surface — reads per-provider state from one place.
  • Tests can exercise the routing contract without instantiating the agent.

Phase 12 lands the **sixth and final Phase-5b implementation migration**:
`CostAwareRouter` lives inside this module and owns per-provider cost units,
per-`(provider, query_pattern, geography)` Beta-Bernoulli success priors,
and the run-level budget cap. The router downgrades to `overpass_osm` only
on budget exhaustion (and, when authorized by the run profile, into the
inventory fallback path).

Reference: docs-vault:docs/08-knowledge/wtb/improvement-plan/2026-05-09_sitescout-improvement-plan.md §8 G-09 / G-20,
docs-vault:docs/08-knowledge/wtb/improvement-plan/2026-05-09_sitescout-improvement-plan.md §9 (target architecture),
docs-vault:docs/08-knowledge/wtb/improvement-plan/2026-05-09_sitescout-implementation-phases.md §15 Phase 12.
"""
from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass, field
from typing import Any, Protocol

logger = logging.getLogger(__name__)


class _ProviderProtocol(Protocol):
    provider_name: str

    def availability(self) -> Any: ...


@dataclass(frozen=True)
class ProviderHealth:
    """One provider's snapshot — what the Phase-6 health surface will consume."""

    provider: str
    configured: bool
    status: str
    message: str
    strategy: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "configured": self.configured,
            "status": self.status,
            "message": self.message,
            "strategy": self.strategy,
        }


@dataclass(frozen=True)
class RouteSelection:
    """Outcome of `select()` — the chosen provider plus its strategy label."""

    provider_name: str
    strategy: str
    chain_provider_names: tuple[str, ...]


class MapsProviderRouter:
    """Phase-5 typed facade over the agent's provider routing logic.

    Constructed by `LandIntelAgent` and wired so that all internal callers
    of `_select_maps_provider`, `_candidate_maps_provider_chain`,
    `_provider_health_snapshot`, and `_search_selected_maps_provider` go
    through this object. The agent retains thin private adapters that
    delegate here so existing call sites do not all have to change at once.

    Operational decision (2026-06-04): **Google Places is primary** for
    discovery and **BrightData is retired** (off by default — see
    ``maps_provider.brightdata_retired``); Overpass is the free safety net and
    Brave supplies web evidence. The effective default cascade is
    ``[google_places, overpass]``; ``brightdata_*`` strategies remain available
    only when ``REOS_BRIGHTDATA_ENABLED=1``.
    """

    def __init__(
        self,
        *,
        agent: Any,
        cost_router: CostAwareRouter | None = None,
    ) -> None:
        # Agent ref still required for the routing-search delegations the
        # agent owns end-to-end (HTTP timeouts, payload reshape). Phase-12
        # migrates the cost-policy layer here without unwinding that.
        self._agent = agent
        # Phase 12 (G-20) — cost-aware router. Always present. Tests inject
        # a deterministic instance; production constructs the default.
        self._cost_router = cost_router or CostAwareRouter()

    # ------------------------------------------------------------------
    # Selection
    # ------------------------------------------------------------------

    def normalize_strategy(self, value: str) -> str:
        """Public surface for the strategy normalizer."""
        return self._agent._normalize_maps_provider_strategy(value)

    def candidate_chain(self, *, testing_mode: bool = False) -> list[Any]:
        """Return the ordered provider fallback chain for the current configuration.

        Phase-5b: canonical home for the cascade logic (moved verbatim from
        ``LandIntelAgent._candidate_maps_provider_chain``, which now delegates
        here). Reads provider instances + strategy from the agent.
        """
        agent = self._agent
        if testing_mode or os.getenv("REOS_TESTING_MODE") == "1":
            return [agent.overpass_provider]

        # Priority in auto mode:
        # google_places (structured, fast) → overpass (free safety net).
        # BrightData is RETIRED by default (2026-06-04): its providers report
        # `degraded` (see maps_provider.brightdata_retired) and are filtered out
        # of the chain below by the availability gate, so the effective default
        # cascade is [google_places, overpass]. The brightdata_* strategies are
        # retained as explicit opt-ins (require REOS_BRIGHTDATA_ENABLED=1).
        strategy = agent.maps_provider_strategy
        ordered: list[Any]
        if strategy == "free":
            # Free/OSM-only mode — no Google Places, no BrightData. Overpass is the
            # sole discovery provider. Selected from the frontend Geo Provider toggle.
            ordered = [agent.overpass_provider]
        elif strategy == "google_places":
            ordered = [agent.google_places_provider, agent.brightdata_dataset_provider, agent.brightdata_maps_provider, agent.overpass_provider]
        elif strategy == "brightdata_dataset":
            ordered = [agent.brightdata_dataset_provider, agent.google_places_provider, agent.brightdata_maps_provider, agent.overpass_provider]
        elif strategy == "brightdata_google_maps":
            ordered = [agent.brightdata_maps_provider, agent.brightdata_dataset_provider, agent.google_places_provider, agent.overpass_provider]
        else:
            ordered = [agent.google_places_provider, agent.brightdata_dataset_provider, agent.brightdata_maps_provider, agent.overpass_provider]

        chain: list[Any] = []
        # Skip Overpass while its 429 circuit breaker is active — every
        # call during the cooldown is a deterministic short-circuit that
        # only pollutes logs + the cost router. Cooldown is re-checked
        # at chain construction time, so the next query after the
        # breaker expires picks Overpass back up automatically.
        overpass_breaker_active = False
        try:
            from src.agentic_layer.maps_provider import OverpassMapsProvider

            overpass_breaker_active = OverpassMapsProvider.is_circuit_breaker_active()
        except Exception:
            overpass_breaker_active = False
        for provider in ordered:
            is_overpass = (
                getattr(provider, "provider_name", "")
                == agent.overpass_provider.provider_name
            )
            if is_overpass and overpass_breaker_active:
                # Don't re-add Overpass to a fresh chain while the
                # breaker is hot. Other providers in `ordered` still
                # apply normally.
                continue
            availability = provider.availability()
            if is_overpass or availability.status == "ready":
                chain.append(provider)
        if not chain:
            # All providers degraded — keep Overpass even with breaker
            # so the agent can surface the rate_limited status to the
            # operator instead of returning silently empty.
            chain.append(agent.overpass_provider)
        return chain

    def select(self) -> RouteSelection:
        """Pick the primary provider and surface a typed selection record."""
        chain = self.candidate_chain()
        provider = chain[0]
        return RouteSelection(
            provider_name=str(getattr(provider, "provider_name", "unknown")),
            strategy=str(self._agent.maps_provider_strategy),
            chain_provider_names=tuple(
                str(getattr(p, "provider_name", "unknown")) for p in chain
            ),
        )

    # ------------------------------------------------------------------
    # Health
    # ------------------------------------------------------------------

    def health_records(self) -> list[dict[str, Any]]:
        """Raw per-provider availability records.

        Phase-5b: moved verbatim from ``LandIntelAgent._provider_health_snapshot``,
        which now delegates here. ``health_snapshot`` wraps these into the typed
        ``ProviderHealth`` records the Phase-6 surface consumes.
        """
        agent = self._agent
        return [
            {**agent.google_places_provider.availability().to_dict(), "strategy": agent.google_places_provider.provider_name},
            {**agent.brightdata_dataset_provider.availability().to_dict(), "strategy": agent.brightdata_dataset_provider.provider_name},
            {**agent.brightdata_maps_provider.availability().to_dict(), "strategy": agent.brightdata_maps_provider.provider_name},
            {**agent.overpass_provider.availability().to_dict(), "strategy": agent.overpass_provider.provider_name},
        ]

    def health_snapshot(self) -> list[ProviderHealth]:
        """Per-provider health snapshot for the Phase-6 health surface."""
        records = self.health_records()
        return [
            ProviderHealth(
                provider=str(record.get("provider", "unknown")),
                configured=bool(record.get("configured", False)),
                status=str(record.get("status", "unknown")),
                message=str(record.get("message", "")),
                strategy=str(record.get("strategy", "unknown")),
            )
            for record in records
        ]

    # ------------------------------------------------------------------
    # Search dispatch
    # ------------------------------------------------------------------

    def search(
        self,
        *,
        anchor_lat: float,
        anchor_lon: float,
        radius_km: float,
        query: str,
        subregion: str,
        discovery_plan: dict[str, Any] | None = None,
        limit: int = 20,
        testing_mode: bool = False,
    ) -> dict[str, Any]:
        """Run a single keyword query through the cascade and return raw results."""
        return self._agent._search_selected_maps_provider(
            anchor_lat=anchor_lat,
            anchor_lon=anchor_lon,
            radius_km=radius_km,
            query=query,
            subregion=subregion,
            discovery_plan=discovery_plan,
            limit=limit,
            testing_mode=testing_mode,
        )

    # ------------------------------------------------------------------
    # Convenience
    # ------------------------------------------------------------------

    @property
    def primary_provider_name(self) -> str:
        return str(getattr(self._agent.maps_provider, "provider_name", "unknown"))

    @property
    def strategy(self) -> str:
        return str(self._agent.maps_provider_strategy)

    # ------------------------------------------------------------------
    # Phase 12 (G-20) — cost-aware routing surface
    # ------------------------------------------------------------------

    @property
    def cost_router(self) -> CostAwareRouter:
        return self._cost_router

    def attach_cost_telemetry(
        self, provider_health_records: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """Inject per-provider `cost_units` into the existing health records.

        The Phase-6 health emitter already reserves a `cost_units` field on
        the `_ProviderStats` dataclass. Phase 12 fills it in by attaching
        the cumulative cost actually charged by the cost-aware router for
        this run. Records for providers the router never touched get
        `cost_units=0`. Never raises; on failure returns the input
        records untouched (defensive — telemetry must not poison a sweep).
        """
        try:
            spent = self._cost_router.cost_units_snapshot()
        except Exception:
            return provider_health_records
        out: list[dict[str, Any]] = []
        for record in provider_health_records:
            if not isinstance(record, dict):
                out.append(record)
                continue
            provider = str(record.get("provider") or "unknown")
            merged = dict(record)
            merged["cost_units"] = int(spent.get(provider, 0))
            out.append(merged)
        return out


# ---------------------------------------------------------------------------
# Phase 12 (G-20) — CostAwareRouter
# ---------------------------------------------------------------------------


# Documented per-provider cost units. Higher = more expensive / slower / more
# rate-limited. The numbers don't have a unit (they're a relative dial); they
# only matter for the budget arithmetic.
#
# Operational decision (project lead, 2026-05-09): BrightData Dataset and
# BrightData Maps are the primary maps providers; Google Places is a
# fallback. The cost dial reflects "how much this provider costs the run";
# the prior-seed (below) reflects "how much we trust this provider to
# return real results before we have observed outcomes." The two are
# distinct on purpose.
DEFAULT_PROVIDER_COST_UNITS: dict[str, int] = {
    "brightdata_dataset": 5,
    "brightdata_google_maps": 3,
    "google_places": 2,
    "google_place_details": 1,
    "brave_search": 1,
    "ddgs": 0,
    "overpass_osm": 0,
    "tavily": 1,
}


# BrightData-primary prior seed (project lead direction, recorded in
# Phase-1 sign-off). The seed weights the *initial* exploration toward the
# documented production cascade. Phase 8 active-learning posteriors then
# evolve these as field outcomes accumulate, but the seed is intentionally
# asymmetric so first-run-in-a-geography behaviour matches production.
DEFAULT_PROVIDER_PRIOR_SEED: dict[str, tuple[int, int]] = {
    # (alpha, beta) — Beta-Bernoulli prior. mean = a/(a+b).
    # BrightData providers seeded ≈ 0.70 success prior so they're picked
    # ahead of Google Places when no per-(geo,pattern) data exists.
    "brightdata_dataset": (7, 3),
    "brightdata_google_maps": (7, 3),
    "google_places": (5, 5),
    "brave_search": (4, 6),
    "ddgs": (3, 7),
    "overpass_osm": (5, 5),
    "tavily": (4, 6),
}


# The terminal "free" fallback chain when budget is exhausted. Order matters:
# overpass first because it's an open data source with deterministic latency.
INVENTORY_FALLBACK_PROVIDERS: tuple[str, ...] = ("overpass_osm",)


@dataclass
class _BetaPrior:
    """Per-(provider, pattern_key, geography) Beta-Bernoulli prior."""

    alpha: float = 1.0  # successes + 1
    beta: float = 1.0  # failures + 1

    def observe(self, success: bool) -> None:
        if success:
            self.alpha += 1.0
        else:
            self.beta += 1.0

    @property
    def mean(self) -> float:
        total = self.alpha + self.beta
        return float(self.alpha / total) if total > 0.0 else 0.5

    @property
    def total(self) -> int:
        return int(round((self.alpha - 1.0) + (self.beta - 1.0)))

    @property
    def successes(self) -> int:
        return int(round(self.alpha - 1.0))

    def to_dict(self) -> dict[str, Any]:
        return {
            "alpha": float(self.alpha),
            "beta": float(self.beta),
            "mean": float(self.mean),
            "successes": self.successes,
            "total": self.total,
        }


@dataclass
class _CostLedger:
    """Cumulative per-provider spend for a single run."""

    by_provider: dict[str, int] = field(default_factory=dict)
    total: int = 0

    def charge(self, provider: str, units: int) -> None:
        if units <= 0:
            return
        self.by_provider[provider] = self.by_provider.get(provider, 0) + int(units)
        self.total += int(units)

    def snapshot(self) -> dict[str, int]:
        return dict(self.by_provider)


_QUERY_PATTERN_PUNCT_RE = re.compile(r"[^a-z0-9 ]+")
_QUERY_PATTERN_WS_RE = re.compile(r"\s+")


def normalize_query_pattern(query: str | None) -> str:
    """Reduce a free-text query to a stable lookup key.

    Lowercase, strip punctuation, collapse whitespace, take the first three
    non-empty tokens (so "industrial land Sevilla" and "industrial land near
    Sevilla" share a pattern). Tokens beyond the third are dropped because
    they're typically location modifiers that are already captured by the
    `geography` axis of the prior key.
    """
    if not query:
        return ""
    cleaned = _QUERY_PATTERN_PUNCT_RE.sub(" ", str(query).lower())
    tokens = [t for t in _QUERY_PATTERN_WS_RE.split(cleaned) if t]
    return " ".join(tokens[:3])


def normalize_geography(value: str | None) -> str:
    """Lift any geography signal to UPPER ISO-2 (or `GLOBAL` if missing)."""
    if not value:
        return "GLOBAL"
    candidate = str(value).strip().upper()
    return candidate or "GLOBAL"


class CostAwareRouter:
    """Phase 12 (G-20) cost-aware router.

    Owns three orthogonal pieces of state:
      • Per-provider `cost_units` constants (the dial that says "this
        provider is more expensive than that one").
      • Per-`(provider, pattern_key, geography)` Beta-Bernoulli priors
        (success rates per query pattern; seeded BrightData-primary).
      • A run-level cumulative cost ledger + optional budget cap.

    The router is *advisory* — the agent still drives provider selection
    and search dispatch (the cascade chain is owned by the agent). Phase 12's
    contract is:

      1. `record_query(...)` after every search so cost ledger + priors
         track the actual run.
      2. `is_budget_exhausted()` to gate further paid lookups.
      3. `inventory_fallback_chain()` to return the documented `overpass_osm`-
         only chain on exhaustion.
      4. `cost_units_snapshot()` to feed `landintel_health.per_provider`.
      5. `priors_snapshot()` for telemetry / debugging.

    `inventory_fallback_used` is set only when the run profile authorizes
    the inventory fallback path *and* the router actually needed to cross
    over (G-20 acceptance criterion 1).
    """

    def __init__(
        self,
        *,
        budget_cap: int | None = None,
        provider_cost_units: dict[str, int] | None = None,
        prior_seed: dict[str, tuple[int, int]] | None = None,
        allow_inventory_fallback: bool = True,
    ) -> None:
        self._budget_cap = (
            int(budget_cap) if budget_cap is not None and int(budget_cap) > 0 else None
        )
        self._cost_units = dict(provider_cost_units or DEFAULT_PROVIDER_COST_UNITS)
        self._priors: dict[tuple[str, str, str], _BetaPrior] = {}
        self._prior_seed = dict(prior_seed or DEFAULT_PROVIDER_PRIOR_SEED)
        self._ledger = _CostLedger()
        self._allow_inventory_fallback = bool(allow_inventory_fallback)
        self._inventory_fallback_used = False

    # ------------------------------------------------------------------
    # Configuration
    # ------------------------------------------------------------------

    @property
    def budget_cap(self) -> int | None:
        return self._budget_cap

    @property
    def allow_inventory_fallback(self) -> bool:
        return self._allow_inventory_fallback

    @property
    def inventory_fallback_used(self) -> bool:
        return self._inventory_fallback_used

    def cost_units_for(self, provider: str) -> int:
        return int(self._cost_units.get(str(provider), 1))

    # ------------------------------------------------------------------
    # Budget arithmetic
    # ------------------------------------------------------------------

    def total_spent(self) -> int:
        return int(self._ledger.total)

    def remaining_budget(self) -> int | None:
        if self._budget_cap is None:
            return None
        return max(0, self._budget_cap - self._ledger.total)

    def is_budget_exhausted(self) -> bool:
        if self._budget_cap is None:
            return False
        return self._ledger.total >= self._budget_cap

    def can_afford(self, provider: str) -> bool:
        cost = self.cost_units_for(provider)
        if cost <= 0:
            return True
        if self._budget_cap is None:
            return True
        return (self._ledger.total + cost) <= self._budget_cap

    # ------------------------------------------------------------------
    # Provider selection
    # ------------------------------------------------------------------

    def filter_chain(
        self,
        candidate_chain: list[str] | tuple[str, ...],
        *,
        query: str | None = None,
        geography: str | None = None,
    ) -> list[str]:
        """Filter + reorder a candidate provider chain by cost-aware priority.

        The agent supplies the *strategy-resolved* chain (e.g. BrightData
        primary then Google fallback). The router:
          1. Drops providers we can't afford given remaining budget.
          2. Reorders the survivors by `prior_mean / max(cost_units, 1)`
             (cost-adjusted success rate) descending.
          3. If the budget is exhausted, returns the documented inventory
             fallback chain (only when authorized).

        Free providers (`cost_units == 0`) are always affordable and are
        appended to the tail in original order so the chain still has a
        terminal fallback.
        """
        chain = [str(p) for p in candidate_chain or []]
        if not chain:
            return []
        if self.is_budget_exhausted():
            if self._allow_inventory_fallback:
                self._inventory_fallback_used = True
                return list(INVENTORY_FALLBACK_PROVIDERS)
            return []

        pattern_key = normalize_query_pattern(query)
        geo_key = normalize_geography(geography)

        affordable: list[str] = []
        free_tail: list[str] = []
        for provider in chain:
            cost = self.cost_units_for(provider)
            if cost <= 0:
                free_tail.append(provider)
                continue
            if self.can_afford(provider):
                affordable.append(provider)

        def _score(provider: str) -> float:
            cost = max(self.cost_units_for(provider), 1)
            prior = self._get_or_seed_prior(provider, pattern_key, geo_key)
            return prior.mean / float(cost)

        affordable.sort(key=_score, reverse=True)
        return affordable + free_tail

    # ------------------------------------------------------------------
    # Outcome accounting
    # ------------------------------------------------------------------

    def record_query(
        self,
        *,
        provider: str,
        query: str | None = None,
        geography: str | None = None,
        success: bool,
        results_count: int = 0,
    ) -> None:
        """Charge cost + update priors for one provider call."""
        provider_name = str(provider or "unknown")
        cost = self.cost_units_for(provider_name)
        self._ledger.charge(provider_name, cost)
        prior = self._get_or_seed_prior(
            provider_name,
            normalize_query_pattern(query),
            normalize_geography(geography),
        )
        prior.observe(bool(success) and int(results_count) > 0)

    def _get_or_seed_prior(
        self, provider: str, pattern_key: str, geo_key: str
    ) -> _BetaPrior:
        key = (provider, pattern_key, geo_key)
        prior = self._priors.get(key)
        if prior is None:
            seed = self._prior_seed.get(provider)
            if seed:
                alpha, beta = (max(int(seed[0]), 1), max(int(seed[1]), 1))
                prior = _BetaPrior(alpha=float(alpha), beta=float(beta))
            else:
                prior = _BetaPrior()
            self._priors[key] = prior
        return prior

    # ------------------------------------------------------------------
    # Snapshots / telemetry
    # ------------------------------------------------------------------

    def cost_units_snapshot(self) -> dict[str, int]:
        return self._ledger.snapshot()

    def priors_snapshot(self) -> list[dict[str, Any]]:
        return [
            {
                "provider": provider,
                "query_pattern": pattern,
                "geography": geo,
                **prior.to_dict(),
            }
            for (provider, pattern, geo), prior in sorted(self._priors.items())
        ]

    def to_dict(self) -> dict[str, Any]:
        return {
            "budget_cap": self._budget_cap,
            "total_spent": self.total_spent(),
            "remaining_budget": self.remaining_budget(),
            "is_budget_exhausted": self.is_budget_exhausted(),
            "allow_inventory_fallback": self._allow_inventory_fallback,
            "inventory_fallback_used": self._inventory_fallback_used,
            "cost_units_per_provider": dict(self._cost_units),
            "spent_by_provider": self.cost_units_snapshot(),
        }


# ---------------------------------------------------------------------------
# Inventory fallback chain (re-exported for tests)
# ---------------------------------------------------------------------------

__all__ = (
    "CostAwareRouter",
    "DEFAULT_PROVIDER_COST_UNITS",
    "DEFAULT_PROVIDER_PRIOR_SEED",
    "INVENTORY_FALLBACK_PROVIDERS",
    "MapsProviderRouter",
    "ProviderHealth",
    "RouteSelection",
    "normalize_geography",
    "normalize_query_pattern",
)

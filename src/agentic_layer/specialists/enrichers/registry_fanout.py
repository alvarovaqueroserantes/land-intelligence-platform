"""H2.A — Multi-Agent KPI Extraction style registry fan-out.

Calls every registered enricher in parallel for a single candidate and
runs a Validator step that:

  1. Resolves the conflicting size / capacity estimates across registries.
  2. When ≥ 2 registries agree within ±15 %, returns a unified verdict
     with `agreement_count` ≥ 2 and a Tier-2 confidence of 0.78.
  3. When only one registry hits, returns that registry's result with
     the standard 0.65 confidence.
  4. When registries disagree by > 15 %, returns the median and flags
     `disagreement=True` so the downstream LLM can break the tie.

The fan-out is registered through a factory (`_ENRICHER_CLASSES`) so adding a
new enricher is one line of code.

Land status: no registry enrichers ship by default — the Platform LandIntel
valuation path resolves parcels via the generic land-valuation specialist,
the universal entity resolvers (Wikidata / OpenCorporates / GLEIF / ROR) and
the Sentinel-2 size proxy, so the default fan-out is inert. This module stays
as the extension point for land-registry providers (title / cadastre / zoning
/ valuation-board); wiring one is: add the class to `_ENRICHER_CLASSES` and
declare it in the country pack's `registries` block.

Reference: Multi-Agent KPI Extraction (arXiv:2505.19197) — domain prompt
tuning + cross-source validation lifts extraction F1 +12.3 points over
single-LLM baselines.
"""
from __future__ import annotations

import statistics
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Any

from src.agentic_layer.specialists.enrichers._base import PublicRegistryEnricher
from src.config.logger import get_logger

logger = get_logger("RegistryFanOut")


# Registry of enrichers by category. New enrichers register here.
# Each entry: (instance, optional_category_filter). A None filter
# means the enricher self-filters internally (the multi-category
# zoning board and planning authority).
#
# Note: Sentinel2SizeEnricher (H3.A) is intentionally NOT in this list —
# it produces a distinct Tier (`satellite_size_proxy`) and is consulted
# separately by the H3.B ReAct loop as a fallback when hard-registry
# lookup misses. Mixing it into the consensus would let a single
# satellite signal dilute multi-registry agreement.
# No default registry enrichers ship today: the Platform LandIntel valuation path
# resolves parcels via the generic land-valuation specialist + the universal
# entity resolvers (Wikidata / OpenCorporates / GLEIF / ROR) and Sentinel-2
# size proxy. Land-registry providers (title / zoning / valuation-board) plug
# in here via `_ENRICHER_CLASSES` + `from_country_pack` when wired.
_ENRICHERS: list[tuple[PublicRegistryEnricher, str | None]] = []


@dataclass(frozen=True)
class RegistryHit:
    """A single registry's verdict for one candidate."""
    source: str
    raw: dict[str, Any]
    size_proxy: float | None
    capacity_t_per_year: float | None
    estimated_gdv: float | None
    match_method: str | None
    cert_id: str | None
    # S2 — Universal Entity Resolver IDs.
    # Optional. When two registries return the same Q-number / LEI /
    # OC ID, the validator treats them as "agreement" even if their
    # name-Jaccard scores diverge.
    universal_ids: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class FanOutVerdict:
    """Cross-registry consensus result. `gdv` is the validated
    headline number. `agreement_count` ≥ 2 means ≥ 2 registries agree
    within ±15 % — Tier-2 with bumped confidence. `disagreement` flags
    the case where registries diverge wildly and the LLM must decide.

    S2 — `unified_ids` is the merged set of universal operator IDs
    contributed by every hit. When ≥ 2 hits share the same
    Q-number / LEI / OC-ID, `id_agreement_count` reflects that — it
    acts as a *secondary* consensus signal that boosts confidence even
    when the valuation estimates diverge slightly."""
    gdv: float | None
    confidence: float
    sources: tuple[str, ...]
    hits: tuple[RegistryHit, ...]
    agreement_count: int
    disagreement: bool
    median_gdv: float | None
    citation: str | None
    warnings: tuple[str, ...] = field(default_factory=tuple)
    # S2 — Universal Entity Resolver fields.
    unified_ids: dict[str, str] = field(default_factory=dict)
    id_agreement_count: int = 0


# Slug → enricher class. Empty until land-registry providers are wired.
# `from_country_pack` iterates this and gracefully skips any pack-declared
# slug that has no class here (logs "unknown enricher").
_ENRICHER_CLASSES: dict[str, type[PublicRegistryEnricher]] = {}


class RegistryFanOut:
    """Parallel enricher fan-out + validator.

    Construction modes:

      - Default constructor → the module-level enricher list (empty until
        land-registry providers are wired).
      - `RegistryFanOut.from_country_pack(pack)` → pack-driven list of
        enrichers, used by the orchestrator once a country pack declares
        land-registry providers.
    """

    AGREEMENT_TOLERANCE = 0.15  # ±15 % band

    def __init__(
        self,
        *,
        enrichers: list[tuple[PublicRegistryEnricher, str | None]] | None = None,
    ) -> None:
        self._enrichers = enrichers if enrichers is not None else _ENRICHERS

    @classmethod
    def from_country_pack(cls, pack: Any) -> RegistryFanOut:
        """Build a fan-out whose enricher list comes from the country pack.

        Each `RegistrySpec` in the pack maps to a known enricher class via
        `_ENRICHER_CLASSES`. Unknown enricher slugs are logged and skipped
        (so a pack referencing a not-yet-wired enricher gracefully degrades).
        Per-enricher CSV path + match thresholds are passed at construction.
        """
        enrichers: list[tuple[PublicRegistryEnricher, str | None]] = []
        for reg_spec in pack.registries:
            cls_obj = _ENRICHER_CLASSES.get(reg_spec.enricher)
            if cls_obj is None:
                logger.warning(
                    "RegistryFanOut: country pack references unknown enricher %r — skipping",
                    reg_spec.enricher,
                )
                continue
            try:
                instance = cls_obj.from_registry_spec(reg_spec) \
                    if hasattr(cls_obj, "from_registry_spec") else cls_obj()
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "RegistryFanOut: could not construct %s from spec: %s",
                    reg_spec.id, exc,
                )
                continue
            # Category filter: single-category list (e.g. ['industrial_land']) → that string;
            # multi-category (None) → None.
            cat_filter: str | None = None
            if reg_spec.categories and len(reg_spec.categories) == 1:
                cat_filter = reg_spec.categories[0]
            enrichers.append((instance, cat_filter))

        return cls(enrichers=enrichers)

    def lookup(self, candidate: dict[str, Any]) -> FanOutVerdict:
        cat = (candidate.get("category") or candidate.get("optimizer_category") or "").strip().lower()
        # Filter enrichers by candidate category.
        runnable = [
            (enricher, source_tag(enricher))
            for enricher, cat_filter in self._enrichers
            if cat_filter is None or cat_filter == cat
        ]
        if not runnable:
            return FanOutVerdict(
                gdv=None,
                confidence=0.0,
                sources=(),
                hits=(),
                agreement_count=0,
                disagreement=False,
                median_gdv=None,
                citation=None,
            )

        hits: list[RegistryHit] = []
        with ThreadPoolExecutor(max_workers=len(runnable)) as pool:
            futures = {
                pool.submit(self._safe_lookup, enricher, candidate): name
                for enricher, name in runnable
            }
            for fut in as_completed(futures):
                name = futures[fut]
                try:
                    raw = fut.result()
                except Exception as exc:  # noqa: BLE001
                    logger.debug("Registry %s lookup failed: %s", name, exc)
                    continue
                if not raw:
                    continue
                hits.append(self._normalize_hit(name, raw, category=cat))

        return self._validate(hits, category=cat)

    # ── Internals ──────────────────────────────────────────────────────────

    def _safe_lookup(
        self, enricher: PublicRegistryEnricher, candidate: dict[str, Any]
    ) -> dict[str, Any] | None:
        try:
            return enricher.lookup(candidate)
        except Exception as exc:  # noqa: BLE001
            logger.debug("enricher %s.lookup raised: %s", type(enricher).__name__, exc)
            return None

    def _normalize_hit(
        self, name: str, raw: dict[str, Any], *, category: str
    ) -> RegistryHit:
        size_proxy_val = raw.get("size_proxy")
        cap_y = raw.get("capacity_t_per_year")
        est_m = raw.get("estimated_gdv")

        # Headline value: the explicit estimate, else annualised capacity / 12.
        gdv: float | None = None
        if est_m is not None:
            try:
                gdv = float(est_m)
            except (TypeError, ValueError):
                gdv = None
        if gdv is None and cap_y is not None:
            try:
                gdv = float(cap_y) / 12.0
            except (TypeError, ValueError):
                gdv = None

        # S2 — Surface any universal IDs the enricher emitted into the
        # `universal_ids` dict so the validator can use cross-ID
        # consensus (matching Q-number = agreement even if names diverge).
        universal_ids: dict[str, str] = {}
        for src_key, dst_key in (
            ("wikidata_qid",       "wikidata_qid"),
            ("opencorporates_id",  "opencorporates_id"),
            ("gleif_lei",          "gleif_lei"),
            ("ror_id",             "ror_id"),
        ):
            value = raw.get(src_key)
            if isinstance(value, str) and value:
                universal_ids[dst_key] = value

        return RegistryHit(
            source=name,
            raw=raw,
            size_proxy=_safe_float(size_proxy_val),
            capacity_t_per_year=_safe_float(cap_y),
            estimated_gdv=gdv,
            match_method=str(raw.get("match_method") or "unknown"),
            cert_id=(
                raw.get("land_registry_certificate_id")
                or raw.get("planning_authority_ref_id")
                or raw.get("zoning_board_permit_id")
                or raw.get("land_office_permit_id")
                or raw.get("license_id")
            ),
            universal_ids=universal_ids,
        )

    def _validate(
        self, hits: list[RegistryHit], *, category: str
    ) -> FanOutVerdict:
        # S2 — Universal ID consensus is computed across ALL hits
        # (even those without a gdv), so a Wikidata-only hit still
        # contributes a Q-number even when it doesn't move the gdv.
        unified_ids, id_agreement_count = self._consolidate_universal_ids(hits)

        valid = [h for h in hits if h.estimated_gdv is not None]
        if not valid:
            return FanOutVerdict(
                gdv=None,
                confidence=0.0,
                sources=tuple(h.source for h in hits),
                hits=tuple(hits),
                agreement_count=0,
                disagreement=False,
                median_gdv=None,
                citation=None,
                unified_ids=unified_ids,
                id_agreement_count=id_agreement_count,
            )

        values = [float(h.estimated_gdv) for h in valid]
        median = float(statistics.median(values))
        # Cluster hits within ±AGREEMENT_TOLERANCE of the median.
        agreement = [
            h for h, v in zip(valid, values)
            if abs(v - median) / max(median, 1e-9) <= self.AGREEMENT_TOLERANCE
        ]
        agreement_count = len(agreement)
        disagreement = bool(valid) and agreement_count < len(valid) and len(valid) >= 2

        # Confidence ladder:
        #   ≥2 sources agree within ±15 %  → 0.80 (multi-source validated)
        #   exactly 1 source               → 0.65 (single-registry Tier-2)
        #   N sources disagree             → 0.55 (median pick + LLM tiebreak)
        if agreement_count >= 2:
            confidence = 0.80
        elif len(valid) == 1:
            confidence = 0.65
        else:
            confidence = 0.55

        # Pick citation from the highest-confidence/closest hit.
        anchor_hit = min(
            agreement or valid,
            key=lambda h: abs(float(h.estimated_gdv) - median),
        )
        citation_parts = [str(h.raw.get("registry_source")) for h in (agreement or [anchor_hit])
                          if h.raw.get("registry_source")]
        if len(agreement) >= 2:
            citation = f"Multi-registry consensus: {' + '.join(citation_parts)}"
        else:
            citation = citation_parts[0] if citation_parts else None

        warnings: list[str] = []
        if disagreement:
            spread_min = min(values)
            spread_max = max(values)
            warnings.append(
                f"registry_disagreement: {len(valid)} sources span {spread_min:.0f}-{spread_max:.0f} t/month"
            )
        if len(valid) == 1:
            warnings.append("single_source: no cross-registry corroboration")

        # S2 — Universal-ID consensus bonus: when ≥ 2 hits share the
        # same Q-number (or LEI / OC-ID), bump confidence by +0.05
        # (capped at 0.95) — even if the valuation estimates diverge,
        # cross-ID agreement is independent corroboration.
        if id_agreement_count >= 2 and not disagreement:
            confidence = min(0.95, confidence + 0.05)
            warnings.append(
                f"universal_id_consensus: {id_agreement_count} sources share IDs"
            )

        return FanOutVerdict(
            gdv=median,
            confidence=confidence,
            sources=tuple(h.source for h in valid),
            hits=tuple(hits),
            agreement_count=agreement_count,
            disagreement=disagreement,
            median_gdv=median,
            citation=citation,
            warnings=tuple(warnings),
            unified_ids=unified_ids,
            id_agreement_count=id_agreement_count,
        )

    def _consolidate_universal_ids(
        self, hits: list[RegistryHit],
    ) -> tuple[dict[str, str], int]:
        """Merge universal IDs across hits + count cross-source agreement.

        Returns (`unified_ids`, `id_agreement_count`).

        `unified_ids` is the union of every distinct ID the hits emitted
        (a `dict` so callers can persist them). `id_agreement_count` is
        the number of distinct hit-sources that contributed *any* ID
        which another hit-source also contributed (i.e. cross-source
        cross-ID agreement). When ≥ 2, the validator awards a confidence
        bonus.
        """
        unified: dict[str, str] = {}
        # Track which sources contributed each (key, value) pair.
        contributors_by_id: dict[tuple[str, str], set[str]] = {}
        for h in hits:
            for key, value in (h.universal_ids or {}).items():
                if not value:
                    continue
                # First-write-wins for the merged value (defensive — most
                # registries emit the same canonical form).
                unified.setdefault(key, value)
                contributors_by_id.setdefault((key, value), set()).add(h.source)
        # A `(key, value)` pair shared by ≥ 2 distinct sources is consensus.
        agreement_sources: set[str] = set()
        for (key, value), sources in contributors_by_id.items():
            if len(sources) >= 2:
                agreement_sources.update(sources)
        return unified, len(agreement_sources)


def source_tag(enricher: PublicRegistryEnricher) -> str:
    """Short, human-friendly source tag derived from the enricher class name
    (e.g. ``GleifEnricher`` -> ``gleif``)."""
    return type(enricher).__name__.lower().replace("enricher", "")


def _safe_float(v: Any) -> float | None:
    try:
        return float(v) if v is not None else None
    except (TypeError, ValueError):
        return None


# Module-level singleton.
_fanout_singleton: RegistryFanOut | None = None


def get_registry_fanout() -> RegistryFanOut:
    global _fanout_singleton
    if _fanout_singleton is None:
        _fanout_singleton = RegistryFanOut()
    return _fanout_singleton

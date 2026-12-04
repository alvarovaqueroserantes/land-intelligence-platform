"""CandidateQualifier — Phase 5 (G-09 / TD-006) facade + Phase 6 (G-10) critique.

Phase-5 facade over the LLM batch qualification path:

  • `qualify_one()`            — single-listing LLM scoring with deterministic fallback
  • `qualify_batch()`          — chunked batch LLM scoring (10× call reduction)
  • `qualify_all_concurrent()` — thread-pool dispatch over chunks
  • `deterministic_fallback()` — zero-cost rule-based qualification

Phase 6 (G-10) — Constitutional Critique-and-Revise:

  • `critique()`               — runs the four documented hard rules and emits
                                 a `CritiqueResult` with warnings + revised
                                 fields. Pure logic; no LLM round-trip.

Phase 17.3 — `compute_evidence_strength()` decouples the critic's
"evidence envelope" from the candidate's own confidence_score, so a
candidate with rich provenance keeps its score and a sparsely-attested
candidate gets the documented downgrade.

Reference: docs-vault:docs/08-knowledge/wtb/improvement-plan/2026-05-09_sitescout-improvement-plan.md §8 G-09 / G-10.
"""
from __future__ import annotations

from typing import Any

from src.agentic_layer.services.constitutional_critic import (
    ConstitutionalCritic,
    CritiqueResult,
)


def compute_evidence_strength(
    *,
    provenance_bundle: dict[str, Any] | None,
    web_evidence: str | None = None,
    location_identity: dict[str, Any] | Any = None,
) -> float:
    """Independent estimate of how well-attested a candidate is.

    Phase 17.3 — broke the circular cap that fired on 100% of candidates.
    Phase 17.8-F — re-tuned for finer granularity. Run 20260511T152803Z
    showed all 75 candidates landing at evidence_strength = 0.70 because
    the previous coefficients (0.25 baseline + 0.10×N items capped at 5)
    saturated too quickly. The re-tune below:

      • 0.15 baseline (was 0.25) — a bare bundle doesn't tell us much
      • +0.08 per distinct evidence_item up to 6 (was +0.10 × 5)
        → spreads 0.0 → 0.48 across the typical 0-6 item range
      • +0.07 if `brave_search` item with non-empty snippet (was +0.10)
      • +0.05 if `brightdata_dataset` item present (NEW — provider-native
        evidence is independent of the brave hit)
      • +0.07 if `location_identity.company_name AND industry_code` both
        set (was +0.10)
      • +0.04 if `location_identity.address_line` is non-empty AND >= 25
        chars (NEW — proxy for a real street address vs a placeholder)
      • +0.05 if `web_evidence` is polyglot-translated `[LANGUAGE:...` (same)
      • +0.05 if `provenance_bundle.retrieval_path` lists ≥ 2 hops (NEW —
        multi-hop retrieval = stronger attestation than a single API hit)
      • +0.03 if `evidence_items` includes a `rag` source (NEW — RAG
        passage is independent of provider/brave)
      • +0.03 if `evidence_items` includes a `graphrag` source (NEW —
        triplet attestation from the KG)

    Total max: 0.15 + 0.48 + 0.07 + 0.05 + 0.07 + 0.04 + 0.05 + 0.05 + 0.03 + 0.03 = 1.02 → clamped to 1.0
    Median expected on a typical 2-item bundle with brave + identity:
      0.15 + 0.16 + 0.07 + 0.07 = 0.45 (was 0.70 — more room above and below).
    """
    strength = 0.0
    if isinstance(provenance_bundle, dict):
        strength += 0.15  # baseline: bundle exists
        evidence_items = provenance_bundle.get("evidence_items") or []
        if isinstance(evidence_items, list):
            # +0.08 per distinct evidence_item up to 6 (max +0.48).
            strength += 0.08 * min(len(evidence_items), 6)
            has_brave = False
            has_brightdata = False
            has_rag = False
            has_graphrag = False
            for item in evidence_items:
                if not isinstance(item, dict):
                    continue
                source = str(item.get("source", "")).strip().lower()
                snippet = str(item.get("snippet", "")).strip()
                if not has_brave and source == "brave_search" and snippet:
                    has_brave = True
                if not has_brightdata and source.startswith("brightdata"):
                    has_brightdata = True
                if not has_rag and source == "rag":
                    has_rag = True
                if not has_graphrag and source == "graphrag":
                    has_graphrag = True
            if has_brave:
                strength += 0.07
            if has_brightdata:
                strength += 0.05
            if has_rag:
                strength += 0.03
            if has_graphrag:
                strength += 0.03
        # Multi-hop retrieval path — stronger attestation than a single API hit.
        retrieval_path = provenance_bundle.get("retrieval_path") or []
        if isinstance(retrieval_path, list) and len(retrieval_path) >= 2:
            strength += 0.05
    # Identity richness — company_name + industry_code both present.
    if location_identity is not None:
        if isinstance(location_identity, dict):
            company = location_identity.get("company_name")
            industry = location_identity.get("industry_code")
            address = location_identity.get("address_line") or ""
        else:
            company = getattr(location_identity, "company_name", None)
            industry = getattr(location_identity, "industry_code", None)
            address = getattr(location_identity, "address_line", "") or ""
        if company and industry:
            strength += 0.07
        if isinstance(address, str) and len(address.strip()) >= 25:
            strength += 0.04
    # Polyglot translated query.
    if web_evidence and str(web_evidence).strip().startswith("[LANGUAGE:"):
        strength += 0.05
    return round(max(0.0, min(1.0, strength)), 4)


class CandidateQualifier:
    """Phase-5 typed facade. Phase-6 lands the critic as the first
    real implementation migrated into a facade body. Phase-16 (G-23)
    lands the `SeasonalityEstimator` as the qualifier's second
    Phase-5b-style migration."""

    def __init__(self, *, agent: Any) -> None:
        from src.agentic_layer.services.seasonality_estimator import (
            SeasonalityEstimator,
        )

        self._agent = agent
        self._critic = ConstitutionalCritic()
        # Phase 16 (G-23) — per-candidate demand `demand_seasonality` profile
        # (interface name kept). Pure-logic estimator; no I/O. Asset classes
        # without a documented seasonality prior receive a uniform `default`
        # profile so the registry shape is invariant.
        self._seasonality_estimator = SeasonalityEstimator()

    @property
    def seasonality_estimator(self) -> Any:
        return self._seasonality_estimator

    def qualify_one(
        self,
        listing: dict[str, Any],
        *,
        regional_profile: dict[str, Any] | None = None,
        web_evidence: str = "",
        prefer_deterministic: bool = False,
    ) -> tuple[Any, str, str | None]:
        """Single-listing qualification. Returns (qualified, scoring_mode, error_or_none)."""
        return self._agent._qualify_candidate(
            listing,
            regional_profile=regional_profile or {},
            web_evidence=web_evidence,
            prefer_deterministic=prefer_deterministic,
        )

    def qualify_batch(
        self,
        chunk: list[tuple[str, str, dict[str, Any], str]],
    ) -> list[tuple[Any, ...]]:
        """Chunked batch LLM scoring. ≤ 10 candidates per call to the LLM."""
        return self._agent._batch_qualify_candidates(chunk)

    def qualify_all_concurrent(
        self,
        candidates_with_context: list[tuple[str, str, dict[str, Any], str]],
        *,
        max_workers: int = 8,
    ) -> list[tuple[Any, ...]]:
        """Run `qualify_batch` over chunks in a thread pool."""
        return self._agent._qualify_all_candidates_concurrent(
            candidates_with_context, max_workers=max_workers
        )

    def deterministic_fallback(self, listing: dict[str, Any]) -> Any:
        """Rule-based qualification (no LLM cost, no API dependency)."""
        return self._agent._deterministic_qualification(listing)

    @staticmethod
    def is_cognitive_failure(exc: Exception) -> bool:
        """Public surface of the auth/quota detection contract."""
        from src.agentic_layer.land_intel_agent import LandIntelAgent

        return LandIntelAgent._is_cognitive_failure(exc)

    # ------------------------------------------------------------------
    # Phase 6 (G-10) — Constitutional Critique-and-Revise
    # ------------------------------------------------------------------

    def critique(
        self,
        *,
        qualified: Any,
        asset_class: str,
        provenance_bundle: dict[str, Any] | None,
        geocode_confidence: float,
        evidence_strength: float | None = None,
    ) -> CritiqueResult:
        """Run the documented four hard rules over a qualification result.

        Returns a `CritiqueResult` describing any warnings, the revised
        `confidence_score` (when downgraded), and a short reasoning note
        the agent appends to the candidate's persisted `reasoning` field.

        Pure delegation to the stateless `ConstitutionalCritic` instance
        owned by the qualifier — no LLM round-trip, no I/O.

        Phase 17.3 — pass `evidence_strength` from
        `compute_evidence_strength(...)` to break the circular cap that
        downgraded 100% of candidates in run 20260511T133008Z.
        """
        return self._critic.critique(
            qualified=qualified,
            asset_class=asset_class,
            provenance_bundle=provenance_bundle,
            geocode_confidence=float(geocode_confidence),
            evidence_strength=evidence_strength,
        )

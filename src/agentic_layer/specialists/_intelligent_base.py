"""IntelligentSpecialistAgent base class.

Drives every land-valuation specialist through a uniform 5-step agentic
pipeline:

  1. **KG-prior lookup** — query ``entity_capacity_kg`` for an existing
     record at this canonical_name / H3 cell / asset class. If a prior
     verdict exists with a stronger tier, emit a verdict that quotes the
     prior + cites the originating run.
  2. **Web-evidence Tier-1** — regex scan for an explicit numeric land
     signal (area / price). (LLM-driven parse layered above when the LLM
     is wired in by the subclass.)
  3. **Registry / enricher fan-out** — subclass-supplied list of
     enrichers (e.g. a land-registry / zoning-authority lookup).
  4. **LLM reasoning brief** — subclass returns an asset-class-specific
     instruction string; the base feeds candidate + evidence +
     enricher hits + factor block to the LLM, parses a JSON verdict +
     a McKinsey-style narrative, clamps the GDV against the price bound,
     and emits the result.
  5. **Deterministic factor floor** — last resort. Subclass implements
     ``_deterministic_estimate`` (the corpus factor-math floor, preserved
     for zero-LLM / cold-start operation).

Every step produces a row in ``LandValuationVerdict.provenance_trail`` so an
operator can see exactly which signals the verdict consumed. The
``reasoning`` field carries a 3-5 paragraph brief that replaces the
boring "Validated deterministic data" string the qualify-time LLM would
otherwise emit, so the audit log reflects the real valuation provenance.
"""
from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

from src.agentic_layer.specialists._base import (
    OVERRIDEABLE_TIERS,
    SpecialistAgent,
    ValuationTier,
    LandValuationVerdict,
)
from src.config.logger import get_logger

logger = get_logger("IntelligentSpecialist")


class IntelligentSpecialistAgent(SpecialistAgent):
    """Multi-agent style specialist with KG-prior + LLM reasoning.

    Subclasses must implement ``_deterministic_estimate`` (the legacy
    factor-math floor) and SHOULD override ``_llm_reasoning_prompt`` +
    ``_enrichers`` to surface the rich path. Everything else is
    inherited.
    """

    # Subclass class-attrs — feel free to override.
    optimizer_category: str = ""

    # Default LLM reasoning is OFF until a subclass overrides
    # ``_llm_reasoning_prompt`` to return a non-empty template. Keeps the
    # deterministic-floor behaviour untouched for subclasses that don't
    # supply an asset-class instruction string.
    enable_llm_reasoning: bool = True

    # ── Public entry point ─────────────────────────────────────────────

    def estimate_land_value(
        self,
        candidate: dict[str, Any],
        *,
        evidence_items: list[dict[str, Any]] | None = None,
        llm_verdict: dict[str, Any] | None = None,
    ) -> LandValuationVerdict:
        trail: list[dict[str, Any]] = []

        # Step 1 — KG prior. The single highest-confidence signal because
        # it summarises every previous run's verdict on this entity.
        kg_verdict = self._verdict_from_kg_prior(candidate, trail)
        if kg_verdict is not None:
            return kg_verdict

        # Step 2 — Tier-1 web evidence (regex; subclass can extend to LLM).
        explicit, citation = self._scan_evidence_for_explicit_volume(evidence_items)
        if explicit is not None:
            trail.append({
                "step": "web_evidence_tier1",
                "source": "regex_scan",
                "value_gdv": explicit,
                "citation": citation,
            })
            clamped, warnings = self._constitutional_clamp(explicit)
            reasoning = self._brief_from_evidence(
                candidate=candidate,
                value_gdv=clamped,
                citation=citation,
                evidence_items=evidence_items or [],
            )
            return LandValuationVerdict(
                estimated_gdv=clamped,
                tier=ValuationTier.WEB_EVIDENCE_CITED,
                confidence=0.85,
                citation=citation,
                method_detail="web_evidence_tier1 — explicit land-signal regex match",
                inputs={"raw_extracted_value": explicit, "raw_units": "gdv"},
                factor_block={},
                warnings=tuple(warnings),
                reasoning=reasoning,
                provenance_trail=tuple(trail),
            )

        # Step 3 — Registry / enricher fan-out (subclass-supplied).
        enricher_hit = self._consult_enrichers(candidate, trail)
        if enricher_hit is not None:
            return enricher_hit

        # Step 4 — LLM reasoning brief (when available + subclass enabled).
        llm_brief = self._llm_reasoning_estimate(
            candidate=candidate,
            evidence_items=evidence_items or [],
            trail=trail,
        )
        if llm_brief is not None:
            return llm_brief

        # Step 5 — Deterministic factor floor (legacy logic).
        floor = self._deterministic_estimate(candidate)
        trail.append({
            "step": "deterministic_factor_floor",
            "source": "corpus_yaml",
            "tier": floor.tier.value,
        })
        # Layer the trail + a brief that explains the fallback path so the
        # candidate's reasoning never looks empty even on the cold-start
        # path. The deterministic verdict's own ``reasoning`` field wins
        # if the subclass already filled one.
        reasoning = floor.reasoning or self._brief_from_deterministic(
            candidate=candidate, verdict=floor,
        )
        return LandValuationVerdict(
            estimated_gdv=floor.estimated_gdv,
            tier=floor.tier,
            confidence=floor.confidence,
            citation=floor.citation,
            method_detail=floor.method_detail,
            inputs=floor.inputs,
            factor_block=floor.factor_block,
            warnings=floor.warnings,
            reasoning=reasoning,
            provenance_trail=tuple(trail),
        )

    # ── Step 1 · KG prior ──────────────────────────────────────────────

    def _verdict_from_kg_prior(
        self,
        candidate: dict[str, Any],
        trail: list[dict[str, Any]],
    ) -> LandValuationVerdict | None:
        """Consult the persistent entity-capacity KG. When a prior run
        verified this entity, lift the verdict + cite the original run."""
        try:
            from src.agentic_layer.services.entity_capacity_kg import (
                get_entity_capacity_kg,
            )
        except Exception:
            return None
        try:
            kg = get_entity_capacity_kg()
            record = kg.seed_from_kg(candidate)
        except Exception as exc:  # noqa: BLE001
            logger.debug("KG prior lookup failed: %s", exc)
            return None
        if record is None:
            trail.append({
                "step": "kg_prior_lookup",
                "source": "entity_capacity_kg",
                "result": "miss",
            })
            return None
        if (record.valuation_tier or "") in {"", ValuationTier.NO_INFO_EXTRACTED.value}:
            trail.append({
                "step": "kg_prior_lookup",
                "source": "entity_capacity_kg",
                "result": "weak_prior_skipped",
                "prior_tier": record.valuation_tier,
            })
            return None
        trail.append({
            "step": "kg_prior_lookup",
            "source": "entity_capacity_kg",
            "result": "hit",
            "prior_tier": record.valuation_tier,
            "prior_gdv": float(record.estimated_gdv),
            "prior_run_ref": record.run_ref,
            "first_seen_utc": record.first_seen_utc,
        })
        reasoning = (
            f"**Pre-known parcel (KG prior).** This parcel was valued in a previous run "
            f"(`run_ref={record.run_ref}`, first seen {record.first_seen_utc[:10]}) at tier "
            f"`{record.valuation_tier}` with confidence {record.confidence:.2f}. The prior "
            f"verdict estimated a GDV of **{record.estimated_gdv:,.0f}** "
            f"({record.citation or 'no citation recorded'}). The platform is reusing that "
            f"verdict verbatim because the KG-prior tier outranks anything the current "
            f"evidence corpus could justify, and re-qualifying would waste tokens on a "
            f"settled valuation.\n\n"
            f"**Cross-run continuity.** Every subsequent run will continue to inherit this "
            f"verdict via the same KG-prior lookup until an operator explicitly overrides "
            f"it via the active-learning queue."
        )
        return LandValuationVerdict(
            estimated_gdv=float(record.estimated_gdv),
            tier=ValuationTier(record.valuation_tier),
            confidence=float(record.confidence),
            citation=record.citation or f"kg_prior(run_ref={record.run_ref})",
            method_detail=f"kg_prior_lookup (run_ref={record.run_ref})",
            inputs={
                "canonical_name": record.canonical_name,
                "h3_r10_cell": record.h3_r10_cell,
                "kg_sources": list(record.sources or []),
                "kg_first_seen_utc": record.first_seen_utc,
                "kg_last_seen_utc": record.last_seen_utc,
            },
            factor_block={},
            warnings=(),
            reasoning=reasoning,
            provenance_trail=tuple(trail),
        )

    # ── Step 3 · enricher fan-out (subclass overridable) ───────────────

    def _enrichers(self) -> Sequence[Any]:
        """Subclass-supplied list of PublicRegistryEnricher instances.

        The base returns an empty sequence so asset classes that don't yet
        have registry coverage still work. Subclasses override this to plug in
        land-registry / zoning-authority / cadastral lookups.
        """
        return ()

    def _consult_enrichers(
        self,
        candidate: dict[str, Any],
        trail: list[dict[str, Any]],
    ) -> LandValuationVerdict | None:
        enrichers = list(self._enrichers())
        if not enrichers:
            return None
        for enricher in enrichers:
            try:
                hit = enricher.lookup(candidate)
            except NotImplementedError:
                continue
            except Exception as exc:  # noqa: BLE001
                logger.debug("enricher %r failed: %s", enricher, exc)
                continue
            if not hit:
                continue
            # Enricher return-contract keys (`gdv` / `estimated_gdv`)
            # are kept as the stable scalar slot; the value is a GDV here.
            gdv = hit.get("gdv") or hit.get("estimated_gdv")
            if gdv is None:
                continue
            clamped, warnings = self._constitutional_clamp(float(gdv))
            trail.append({
                "step": "registry_enricher",
                "source": hit.get("registry_source", type(enricher).__name__),
                "gdv_raw": float(gdv),
                "gdv_clamped": clamped,
                "match_quality": hit.get("match_quality"),
            })
            reasoning = (
                f"**Public-registry consensus.** This parcel matched a record in "
                f"`{hit.get('registry_source', type(enricher).__name__)}` "
                f"({hit.get('match_quality', 'auto')}). The registry-derived gross "
                f"development value is **{clamped:,.0f}**, lifted from "
                f"`{hit.get('citation') or 'registry record'}`. Registry verdicts sit "
                f"above factor-based scaling because the underlying numbers come from "
                f"the official land/zoning record, not from a corpus-wide proxy."
            )
            return LandValuationVerdict(
                estimated_gdv=clamped,
                tier=ValuationTier.PUBLIC_REGISTRY_LOOKUP,
                confidence=float(hit.get("confidence", 0.7)),
                citation=str(hit.get("citation") or hit.get("registry_source") or ""),
                method_detail=f"public_registry_lookup via {type(enricher).__name__}",
                inputs={k: v for k, v in hit.items() if k != "gdv"},
                factor_block={},
                warnings=tuple(warnings),
                reasoning=reasoning,
                provenance_trail=tuple(trail),
            )
        return None

    # ── Step 4 · LLM reasoning (subclass extends) ──────────────────────

    def _llm_reasoning_prompt(self) -> str:
        """Subclass returns an asset-class-specific instruction string. The
        base prepends a uniform structure + ends with a JSON-schema
        requirement. Returning empty disables the LLM step entirely."""
        return ""

    def _llm_reasoning_estimate(
        self,
        *,
        candidate: dict[str, Any],
        evidence_items: list[dict[str, Any]],
        trail: list[dict[str, Any]],
    ) -> LandValuationVerdict | None:
        if not self.enable_llm_reasoning:
            return None
        category_prompt = self._llm_reasoning_prompt()
        if not category_prompt.strip():
            return None
        try:
            llm = self._resolve_llm()
        except Exception as exc:  # noqa: BLE001
            logger.debug("LLM reasoning unavailable: %s", exc)
            return None
        if llm is None:
            return None

        evidence_blob = self._render_evidence_blob(evidence_items)
        factors = self._factor_block()
        op_proxy = self._operator_proxy_block()
        bound = self._constitutional_bound_block()

        system_msg = (
            "You are a Senior Real-Estate Valuation Analyst specializing in land / development-site appraisal. "
            "Produce a McKinsey-style executive brief justifying a gross development value (GDV) estimate for the candidate parcel. "
            "Cite every claim against the supplied evidence or corpus factor block. "
            "Be explicit when you fall back to a regional heuristic and say so. Never invent citations.\n\n"
            "══════════════════════════════════════════════════════════════\n"
            "  CHAIN-OF-THOUGHT REASONING SEQUENCE (follow in order)\n"
            "══════════════════════════════════════════════════════════════\n"
            "Step 1 — IDENTIFY PARCEL SUB-TYPE: From the evidence and name, determine the precise sub-type "
            "(e.g., for industrial_land: logistics warehouse plot / light-industrial estate / heavy-industrial parcel). "
            "State your sub-type explicitly.\n"
            "Step 2 — SELECT FACTORS: Read the corpus factor_block below and select the matching valuation factors "
            "(price_per_sqm, permitted_far, representative area_sqm) for the sub-type. "
            "Show the calculation: area_sqm × permitted_far × price_per_sqm = estimated GDV.\n"
            "Step 3 — APPLY EVIDENCE TIER: Choose the strongest available evidence tier "
            "(web_evidence_cited > public_registry_lookup > satellite_size_proxy > industry_code_inferred > scaled_estimate > density_model).\n"
            "Step 4 — EVALUATE DEVELOPMENT SUITABILITY: State the zoning fit, key site risks "
            "(flood risk, terrain slope, access / distance-to-motorway), and any rezoning or remediation requirements.\n"
            "Step 5 — CLAMP AND JUSTIFY: Apply the price bound. If clamped, explain why the raw estimate was out-of-range.\n\n"
            f"ASSET-CLASS-SPECIFIC INSTRUCTIONS:\n{category_prompt}\n\n"
            "OUTPUT FORMAT — return ONLY a JSON object with these keys:\n"
            '  estimated_gdv: number — the GDV, clamped to the corpus price bound '
            "(the key name is the stable scalar slot; the value is a parcel valuation)\n"
            '  tier: one of {"web_evidence_cited", "public_registry_lookup", '
            '"satellite_size_proxy", "scaled_estimate", "industry_code_inferred", '
            '"density_model"}\n'
            '  confidence: float 0..1\n'
            '  citation: short string (URL or registry name)\n'
            '  reasoning: 3-5 paragraph executive brief following the 5-step sequence above (markdown allowed)\n'
            '  method_detail: 1-line summary suitable for an audit log\n'
            "DO NOT wrap the JSON in markdown fences."
        )
        # Flag-gated catalog governance: prepend the land-specialist template's
        # additive `role` (the JSON-output contract above is preserved; a full
        # override is intentionally NOT applied here). Flag OFF / empty role →
        # byte-identical.
        _defn = self._catalog_land_specialist()
        if _defn is not None and getattr(_defn, "role", ""):
            system_msg = f"{_defn.role}\n\n{system_msg}"
        # Format corpus factor_block as a human-readable table instead of opaque JSON
        def _format_factor_block(raw_factors: Any) -> str:
            if isinstance(raw_factors, dict):
                lines = ["Factor Table (from corpus):"]
                for k, v in raw_factors.items():
                    lines.append(f"  • {k}: {v}")
                return "\n".join(lines)
            return str(raw_factors)
        user_msg = json.dumps({
            "candidate": {
                "company_name": candidate.get("company_name") or candidate.get("name"),
                "asset_class": self.optimizer_category,
                "lat": candidate.get("lat"),
                "lon": candidate.get("lon"),
                "address": candidate.get("address") or candidate.get("district"),
                "matched_queries": candidate.get("matched_queries"),
            },
            "evidence": evidence_blob,
            "factor_block_table": _format_factor_block(factors),
            "default_operator_proxy": op_proxy,
            "price_bounds": bound,
        }, ensure_ascii=True, default=str)

        try:
            from langchain_core.messages import HumanMessage
            from src.agentic_layer.claude_provider import cached_system_message as _cached_sys
            raw = llm.invoke([_cached_sys(system_msg), HumanMessage(content=user_msg)])
            text = getattr(raw, "content", None) or str(raw)
        except Exception as exc:  # noqa: BLE001
            logger.debug("LLM reasoning invoke failed: %s", exc)
            return None

        payload = self._safe_json_parse(text)
        if not isinstance(payload, dict):
            return None

        try:
            gdv = float(payload.get("estimated_gdv"))
        except (TypeError, ValueError):
            return None
        if gdv <= 0:
            return None

        tier_raw = str(payload.get("tier", "scaled_estimate")).strip().lower()
        tier = ValuationTier(tier_raw) if tier_raw in {t.value for t in ValuationTier} else ValuationTier.SCALED_ESTIMATE
        clamped, warnings = self._constitutional_clamp(gdv)
        reasoning = str(payload.get("reasoning") or "").strip()
        method_detail = str(payload.get("method_detail") or "llm_reasoning_estimate")
        citation = str(payload.get("citation") or "llm_reasoning") or None
        confidence_raw = payload.get("confidence", 0.55)
        try:
            confidence = max(0.0, min(1.0, float(confidence_raw)))
        except (TypeError, ValueError):
            confidence = 0.55

        trail.append({
            "step": "llm_reasoning",
            "source": "intelligent_specialist_llm",
            "model_tier": tier.value,
            "raw_gdv": gdv,
            "gdv_clamped": clamped,
        })
        return LandValuationVerdict(
            estimated_gdv=clamped,
            tier=tier,
            confidence=confidence,
            citation=citation,
            method_detail=method_detail,
            inputs={
                "llm_raw_gdv": gdv,
                "asset_class": self.optimizer_category,
            },
            factor_block=factors,
            warnings=tuple(warnings),
            reasoning=reasoning,
            provenance_trail=tuple(trail),
        )

    # ── Step 5 · deterministic floor (subclass MUST implement) ─────────

    def _deterministic_estimate(self, candidate: dict[str, Any]) -> LandValuationVerdict:
        raise NotImplementedError(
            f"{type(self).__name__} must implement _deterministic_estimate()"
        )

    # ── Subclass-friendly helpers ──────────────────────────────────────

    @staticmethod
    def _catalog_governs_discovery() -> bool:
        from src.runtime.backbone_flags import backbone_flag_enabled

        return backbone_flag_enabled("REOS_CATALOG_GOVERNS_DISCOVERY")

    def _catalog_land_specialist(self) -> Any | None:
        """The resolved ``discovery.land_specialist`` template definition when the
        flag is on (one template governs every per-asset-class specialist), else
        None. Fail-soft — never breaks a valuation."""
        if not self._catalog_governs_discovery():
            return None
        try:
            from src.agentic_layer.assistant.swarm.registry import resolved_definition

            return resolved_definition("discovery.land_specialist")
        except Exception:  # noqa: BLE001
            return None

    def _resolve_llm(self) -> Any:
        """Resolve a chat LLM for reasoning. Subclasses can override to
        pick a specific role (e.g. a stronger model for a complex asset
        class such as mixed_development_land).

        Flag-gated catalog governance: when ``REOS_CATALOG_GOVERNS_DISCOVERY`` is
        on, the single ``discovery.land_specialist`` template's tier resolves the
        model via the unified provider layer; otherwise the legacy
        specialist-reasoning client. Flag OFF → byte-identical."""
        defn = self._catalog_land_specialist()
        if defn is not None and defn.tier:
            try:
                from src.agentic_layer.catalog.tier_map import resolve_provider_for_tier

                return resolve_provider_for_tier(
                    defn.tier, role="discovery_land_specialist"
                ).as_chat_model()
            except Exception:  # noqa: BLE001 — degrade to the legacy client
                pass
        try:
            from src.agentic_layer.services.landintel_llm_clients import (
                get_specialist_reasoning_llm,
            )
            return get_specialist_reasoning_llm()
        except Exception:
            return None

    @staticmethod
    def _render_evidence_blob(evidence_items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Trim each evidence item to a Sonnet-friendly shape — drops
        embeddings, raw HTML, etc. Extended from 12×600 to 20×2000 chars
        to exploit Haiku's 200K context window for richer signal."""
        out: list[dict[str, Any]] = []
        for item in evidence_items[:20]:  # expanded from 12 for richer signal
            snippet = (str(item.get("snippet") or "")[:2000]).strip()
            if not snippet:
                continue
            out.append({
                "source": item.get("source") or item.get("provider") or "web",
                "url": item.get("url"),
                "snippet": snippet,
            })
        return out

    @staticmethod
    def _safe_json_parse(text: str) -> Any:
        text = (text or "").strip()
        if not text:
            return None
        # Strip code fences if the LLM ignored the instruction.
        if text.startswith("```"):
            text = text.strip("`")
            # remove the language tag on the first line
            if "\n" in text:
                text = text.split("\n", 1)[1]
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            # Try to recover a JSON object substring.
            start = text.find("{")
            end = text.rfind("}")
            if 0 <= start < end:
                try:
                    return json.loads(text[start: end + 1])
                except json.JSONDecodeError:
                    return None
            return None

    def _brief_from_evidence(
        self,
        *,
        candidate: dict[str, Any],
        value_gdv: float,
        citation: str | None,
        evidence_items: list[dict[str, Any]],
    ) -> str:
        # `value_gdv` keeps the stable parameter name but carries a GDV.
        name = candidate.get("company_name") or candidate.get("name") or "this candidate"
        ev = evidence_items[0] if evidence_items else {}
        snippet = str(ev.get("snippet") or "")[:300]
        return (
            f"**Cited web-evidence verdict.** A direct valuation signal was extracted from "
            f"web evidence for **{name}** — the source explicitly states figures that "
            f"resolve to a GDV of **{value_gdv:,.0f}** ({citation or 'see snippet'}). "
            f"This is the strongest possible tier (`web_evidence_cited`) because it carries "
            f"a verifiable URL.\n\n"
            f"**Evidence snippet:** \"{snippet}…\"\n\n"
            f"**Audit trail.** The number was parsed via the corpus regex layer, then "
            f"clamped to the {self.optimizer_category} price bound. No factor "
            f"math, no operator proxy — the cited number IS the verdict."
        )

    def _brief_from_deterministic(
        self,
        *,
        candidate: dict[str, Any],
        verdict: LandValuationVerdict,
    ) -> str:
        name = candidate.get("company_name") or candidate.get("name") or "this candidate"
        gdv = verdict.estimated_gdv
        return (
            f"**Deterministic factor-scaling estimate.** Neither a KG prior nor public "
            f"registry hit nor explicit web-evidence number was available for **{name}**. "
            f"The GDV estimate of **{(f'{gdv:,.0f}' if gdv else '0')}** comes from the "
            f"`{self.optimizer_category}` factor block: "
            f"`{verdict.method_detail}`. Confidence is intentionally capped at "
            f"{verdict.confidence:.2f} until a higher-tier signal arrives — operators "
            f"should treat the number as an order-of-magnitude prior, not a sourced figure.\n\n"
            f"**Why this tier?** The platform's job here is to land *something* defensible "
            f"so the downstream optimizer + business case have a number to work with; the "
            f"active-learning queue and the next-run KG-prior loop are how this parcel "
            f"would graduate to a higher tier."
        )

    @staticmethod
    def is_overrideable(tier_value: str) -> bool:
        """Convenience for callers that need to know whether a candidate's
        existing tier should be replaced by a specialist verdict."""
        return tier_value in OVERRIDEABLE_TIERS

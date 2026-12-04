"""
20-Year Discounted Cash Flow (DCF) Calculator for Platform LandIntel
single-parcel / development mode.

Computes investor-grade IRR, NPV, payback period, and year-by-year cash flows
from the ALNS master plan output. Designed as a post-ALNS analytical layer that
does NOT touch the core mathematical objective function.

Land development timeline model (20 years):
  t=0  : ACQUISITION + entitlement Year 0 — land purchase, feasibility,
         planning submission (negative CF)
  t=1  : ENTITLEMENT / rezoning Year 1 — planning approval, detailed
         design, infrastructure works (negative CF)
  t=2  : CONSTRUCTION deployment (vertical build-out, negative CF)
  t=3..19 : SALES ABSORPTION — GDV realisation - selling/holding cost - tax
            (positive CF)

Annual revenue (sales absorption) / cost are derived by reversing the ALNS
annuity discounting at WACC=8% to produce undiscounted annual cash flow
figures for the IRR solver. The land development inputs read from the master
plan are:
  • projected_revenue_eur  → realised GDV (sales) NPV envelope
  • projected_opex_eur     → selling + holding + finance costs NPV envelope
  • capex_master_eur       → land acquisition + development (construction) cost
  • applied_tax_rate       → RPGT / corporate tax on development gains
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from src.business_case.assumptions import load_dcf_defaults, resolve_financing_scenario
from src.business_case.financing import FinancingSchedule, build_schedule, equity_eur
from src.config.logger import get_logger
from src.config.runtime import RunContext, build_legacy_run_context
from src.config.settings import read_json_file

logger = get_logger("DCFCalculator")


def _compute_irr(cash_flows: list[float]) -> float | None:
    """Compute IRR via Brent's method (robust for non-monotonic NPV curves)."""
    try:
        from scipy.optimize import brentq

        def npv_at_rate(r: float) -> float:
            return sum(cf / (1.0 + r) ** t for t, cf in enumerate(cash_flows))

        # IRR must exist between -50% and +500% for any real project
        if npv_at_rate(-0.499) * npv_at_rate(4.999) >= 0:
            # No sign change — IRR undefined (e.g., all-negative or always-positive)
            return None
        return float(brentq(npv_at_rate, -0.499, 4.999, xtol=1e-8, maxiter=1000))
    except Exception as exc:
        logger.warning("IRR computation failed: %s", exc)
        return None


def _compute_npv(cash_flows: list[float], wacc: float) -> float:
    return float(sum(cf / (1.0 + wacc) ** t for t, cf in enumerate(cash_flows)))


def _compute_payback(cash_flows: list[float]) -> float | None:
    """Return fractional payback year (first year cumulative CF ≥ 0)."""
    cumulative = 0.0
    for t, cf in enumerate(cash_flows):
        prev = cumulative
        cumulative += cf
        if cumulative >= 0.0 and t > 0:
            if cf > 0:
                fraction = -prev / cf
                return float(t) - 1.0 + fraction
            return float(t)
    return None  # never pays back within project life


class DCFCalculator:
    """Post-ALNS 20-year DCF engine. Reads master plan; writes dcf_analysis.json.

    All scalar parameters (WACC, lifespan, DEVEX schedule, CAPEX deploy year,
    ops start year, depreciation policy) are loaded from
    ``config/dcf_defaults.json`` via :func:`load_dcf_defaults`. The class
    attributes below preserve the legacy interface — they're populated from the
    config in ``__init__`` so subclasses and tests that read ``DCFCalculator.WACC``
    keep working.
    """

    # Legacy interface — populated per-instance from config at construction time.
    # These constants are the historical defaults baked into the loader fallback.
    WACC: float = 0.08
    PROJECT_LIFESPAN: int = 20
    DEVEX_FALLBACK_FRACTION: float = 0.05
    DEVEX_Y0_FRACTION: float = 0.40
    DEVEX_Y1_FRACTION: float = 0.60
    CAPEX_DEPLOY_YEAR: int = 2
    OPS_START_YEAR: int = 3

    def __init__(self, run_context: RunContext | None = None):
        self.run_context = run_context or build_legacy_run_context()
        self.master_plan_path = self.run_context.processed_dir / "site_selection_master_plan.json"
        self.sensitivity_path = self.run_context.processed_dir / "sensitivity_pareto.json"
        self.output_path = self.run_context.processed_dir / "dcf_analysis.json"

        # Externalised DCF defaults (config/dcf_defaults.json)
        dcf_cfg = load_dcf_defaults()
        self.WACC = float(dcf_cfg.get("wacc_pct", type(self).WACC))
        self.PROJECT_LIFESPAN = int(dcf_cfg.get("project_lifespan_years", type(self).PROJECT_LIFESPAN))
        devex_cfg = dcf_cfg.get("devex", {}) or {}
        self.DEVEX_FALLBACK_FRACTION = float(
            devex_cfg.get("fallback_fraction_of_capex", type(self).DEVEX_FALLBACK_FRACTION)
        )
        self.DEVEX_Y0_FRACTION = float(devex_cfg.get("year0_fraction", type(self).DEVEX_Y0_FRACTION))
        self.DEVEX_Y1_FRACTION = float(devex_cfg.get("year1_fraction", type(self).DEVEX_Y1_FRACTION))
        self.CAPEX_DEPLOY_YEAR = int(dcf_cfg.get("capex_deploy_year", type(self).CAPEX_DEPLOY_YEAR))
        self.OPS_START_YEAR = int(dcf_cfg.get("ops_start_year", type(self).OPS_START_YEAR))
        self.BASE_YEAR = int(dcf_cfg.get("base_year", 2026))
        self.STOCHASTIC_MODE = str(dcf_cfg.get("stochastic_mode", "scalar_legacy"))
        self._dcf_cfg = dcf_cfg

    # ── Internal helpers ────────────────────────────────────────────────────

    def _reverse_annuity(self, npv_value: float, wacc: float, n_years: int) -> float:
        """Back-calculate constant undiscounted annual cash flow from its NPV.

        Solves: NPV = annual × (1 - (1+wacc)^-n) / wacc
        """
        if n_years <= 0 or wacc <= 0:
            return npv_value
        annuity_factor = (1 - (1 + wacc) ** -n_years) / wacc
        return npv_value / annuity_factor if annuity_factor > 0 else 0.0

    def _load_devex_eur(self) -> float:
        """Load total DEVEX from master plan context, or fallback to zero.

        DEVEX data may come from:
        1. 'devex_context' key embedded in master plan by pipeline_orchestrator (future)
        2. Fallback: a fixed fraction of CAPEX
        We use fallback here to keep zero hard dependencies on Excel loader.
        """
        try:
            mp = read_json_file(self.master_plan_path, default={})
            devex = mp.get("devex_context", {}).get("total_devex_eur")
            if devex is not None and float(devex) > 0:
                return float(devex)
        except Exception:
            pass
        return 0.0  # No DEVEX available → caller uses fraction of CAPEX

    # ─── P9.A3 · Tier-aware financial defensibility ──────────────────────

    def _tier_share_from_registry(self) -> dict[str, Any]:
        """Read the run's approved-parcel registry and return the
        per-evidence-tier parcel-area breakdown.

        Parcel area (m²) is the land-scale quantity, and the evidence
        tier (``evidence_source`` / legacy ``valuation_tier``) is what
        scales the defensible-GDV revenue. Returns a dict with:
          • ``total_tons`` — sum of parcel ``area_sqm`` across all
            approved parcels (key name kept stable for the tier-aware
            consumer; the value is now total area, not a GDV)
          • ``tier_tons`` — per-evidence_source area totals
          • ``tier1_share`` — area fraction backed by ``web_evidence_cited``
            or ``inventory_gdv`` (the two strongest tiers)
          • ``high_confidence_share`` — area fraction backed by Tier 1,
            1.5, 2, or 2.5 (anything *citation-anchored*, including
            registry lookup + satellite confirmation)
          • ``registry_source`` — which registry file was read

        Falls back to ``{total_tons: 0, tier1_share: 0.0, ...}`` when
        no registry is available. Callers should treat
        ``tier1_share = 0`` as "no defensibility signal".
        """
        registry_candidates: list[Path] = [
            self.run_context.run_dir / "exports" / "approved_candidate_registry_enriched.json",
            self.run_context.run_dir / "04_agentic" / "approved_candidate_registry.specialists.json",
            self.run_context.run_dir / "04_agentic" / "approved_candidate_registry.json",
        ]
        registry_path: Path | None = None
        for p in registry_candidates:
            if p.is_file():
                registry_path = p
                break
        if registry_path is None:
            return {
                "total_tons": 0.0,
                "tier_tons": {},
                "tier1_share": 0.0,
                "high_confidence_share": 0.0,
                "registry_source": None,
            }
        try:
            payload = json.loads(registry_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {
                "total_tons": 0.0,
                "tier_tons": {},
                "tier1_share": 0.0,
                "high_confidence_share": 0.0,
                "registry_source": str(registry_path),
            }
        candidates = payload.get("candidates") or []
        tier_tons: dict[str, float] = {}
        total = 0.0
        for c in candidates:
            # Land: parcel area drives the defensibility weighting.
            # Accept the legacy key as a fallback so a mixed registry
            # still scores.
            tons = float(
                c.get("area_sqm")
                or c.get("estimated_gdv")
                or 0.0
            )
            if tons <= 0:
                continue
            tier = str(
                c.get("evidence_source")
                or c.get("valuation_tier")
                or "no_info_extracted"
            )
            tier_tons[tier] = tier_tons.get(tier, 0.0) + tons
            total += tons

        tier1 = {"web_evidence_cited", "inventory_gdv"}
        high_conf = tier1 | {"public_registry_lookup", "satellite_size_proxy"}
        t1 = sum(v for k, v in tier_tons.items() if k in tier1)
        hc = sum(v for k, v in tier_tons.items() if k in high_conf)
        return {
            "total_tons": round(total, 1),
            "tier_tons": {k: round(v, 1) for k, v in tier_tons.items()},
            "tier1_share": round(t1 / total, 4) if total > 0 else 0.0,
            "high_confidence_share": round(hc / total, 4) if total > 0 else 0.0,
            "registry_source": str(registry_path.relative_to(self.run_context.run_dir.parents[3]))
                if registry_path.is_relative_to(self.run_context.run_dir.parents[3])
                else str(registry_path),
        }

    def _tier_aware_irr_npv(
        self,
        *,
        capex_total_eur: float,
        annual_revenue: float,
        annual_opex: float,
        tax_rate: float,
        devex_eur: float,
        tier_share: dict[str, Any],
    ) -> dict[str, Any]:
        """P9.A3 — Produce the two-figure financial defensibility block.

        Computes:

        • ``irr_full_envelope_pct`` — the legacy IRR (every candidate's
          gdv counted equally, regardless of how it was sourced).
          This is what ``execute()`` already emits as ``irr_pct``.
        • ``irr_tier1_only_pct`` — IRR if only Tier-1 (cited)
          gdv contributed to revenue. The honest "what survives
          when we strip every uncited number" figure.
        • ``irr_high_confidence_pct`` — IRR including registry lookup +
          satellite confirmation, i.e. every tier that carries a
          verifiable external anchor.
        • ``share_tier1`` / ``share_high_confidence`` — the gdv
          shares driving each scaled revenue figure.
        """
        t1_share = float(tier_share.get("tier1_share") or 0.0)
        hc_share = float(tier_share.get("high_confidence_share") or 0.0)

        def _irr_at_revenue_scale(scale: float) -> float | None:
            cfs = self._build_cash_flows(
                capex_total_eur=capex_total_eur,
                annual_revenue=annual_revenue * scale,
                annual_opex=annual_opex,
                tax_rate=tax_rate,
                devex_eur=devex_eur,
            )
            irr = _compute_irr(cfs)
            return round(irr * 100, 2) if irr is not None else None

        def _npv_at_revenue_scale(scale: float) -> float:
            cfs = self._build_cash_flows(
                capex_total_eur=capex_total_eur,
                annual_revenue=annual_revenue * scale,
                annual_opex=annual_opex,
                tax_rate=tax_rate,
                devex_eur=devex_eur,
            )
            return round(_compute_npv(cfs, self.WACC), 0)

        return {
            "share_tier1": t1_share,
            "share_high_confidence": hc_share,
            "irr_full_envelope_pct": _irr_at_revenue_scale(1.0),
            "irr_high_confidence_pct": _irr_at_revenue_scale(hc_share),
            "irr_tier1_only_pct": _irr_at_revenue_scale(t1_share),
            "npv_full_envelope_eur": _npv_at_revenue_scale(1.0),
            "npv_high_confidence_eur": _npv_at_revenue_scale(hc_share),
            "npv_tier1_only_eur": _npv_at_revenue_scale(t1_share),
            "tier_gdv_breakdown": tier_share.get("tier_tons", {}),
            "total_gdv": tier_share.get("total_tons", 0.0),
            "registry_source": tier_share.get("registry_source"),
            "explanation": (
                "irr_full_envelope_pct treats every approved candidate's "
                "gdv as if it were equally well-sourced. "
                "irr_high_confidence_pct scales revenue by the share backed "
                "by citation, registry, or satellite (Tier 1, 1.5, 2, 2.5). "
                "irr_tier1_only_pct scales revenue by the cited-Tier-1 share "
                "alone — the strictest defensibility envelope."
            ),
        }

    # ─── End P9.A3 ───────────────────────────────────────────────────────

    def _build_cash_flows(
        self,
        capex_total_eur: float,
        annual_revenue: float,
        annual_opex: float,
        tax_rate: float,
        devex_eur: float,
    ) -> list[float]:
        """Construct the 20-year annual cash flow series.

        Land development timeline: index 0-1 = acquisition + entitlement
        (DEVEX), index 2 = construction deployment (CAPEX), index 3..19 =
        sales-absorption years (GDV realisation). Argument names are kept
        stable (``capex_total_eur`` = acquisition+development cost,
        ``annual_revenue`` = annual sales absorption, ``annual_opex`` =
        selling/holding cost, ``devex_eur`` = acquisition+entitlement
        outlay) so consumers and the financing overlay are unchanged.
        """
        if devex_eur <= 0:
            # Use a small DEVEX placeholder based on capex
            devex_eur = capex_total_eur * self.DEVEX_FALLBACK_FRACTION

        annual_gross_profit = annual_revenue - annual_opex
        annual_net_cf = annual_gross_profit * (1.0 - tax_rate)

        cash_flows: list[float] = []
        for t in range(self.PROJECT_LIFESPAN):
            if t == 0:
                cf = -(devex_eur * self.DEVEX_Y0_FRACTION)
            elif t == 1:
                cf = -(devex_eur * self.DEVEX_Y1_FRACTION)
            elif t == self.CAPEX_DEPLOY_YEAR:
                # Construction deployment year — also first (partial) sales year
                cf = -capex_total_eur + annual_net_cf * 0.5  # half-year absorption
            elif t >= self.OPS_START_YEAR:
                cf = annual_net_cf
            else:
                cf = 0.0
            cash_flows.append(cf)
        return cash_flows

    def _stochastic_irr_npv(
        self,
        cash_flows: list[float],
        annual_net_cf: float,
        pareto: dict[str, Any],
    ) -> tuple[dict[str, float], dict[str, float]]:
        """Scale cash flows by P10/P50/P90 ROI ratios to compute stochastic IRR/NPV bands.

        W9 fix: the historical reader looked up ``pareto["post_tax_roi_P50"]``
        but ``sensitivity_pareto.json`` actually nests it under
        ``post_tax_roi_pct.P50_expected``. We accept either schema and fall
        back to the central-case projection if neither key is present.
        """
        nested = pareto.get("post_tax_roi_pct", {}) or {}
        p50_roi = float(
            pareto.get("post_tax_roi_P50")
            or nested.get("P50_expected")
            or 0.0
        )
        if p50_roi <= 0:
            return (
                {"P10": 0.0, "P50": 0.0, "P90": 0.0},
                {"P10": 0.0, "P50": 0.0, "P90": 0.0},
            )

        stochastic_irr: dict[str, float] = {}
        stochastic_npv: dict[str, float] = {}
        roi_keys = [
            ("P10", "post_tax_roi_P10", "P10_pessimistic"),
            ("P50", "post_tax_roi_P50", "P50_expected"),
            ("P90", "post_tax_roi_P90", "P90_optimistic"),
        ]
        for pct_key, flat_key, nested_key in roi_keys:
            roi = float(
                pareto.get(flat_key)
                or nested.get(nested_key)
                or p50_roi
            )
            scale = roi / p50_roi if p50_roi != 0 else 1.0
            scaled_cfs = [
                cf * scale if t >= self.OPS_START_YEAR else cf
                for t, cf in enumerate(cash_flows)
            ]
            irr = _compute_irr(scaled_cfs)
            npv = _compute_npv(scaled_cfs, self.WACC)
            stochastic_irr[pct_key] = round(float(irr * 100) if irr is not None else 0.0, 2)
            stochastic_npv[pct_key] = round(npv, 0)
        return stochastic_irr, stochastic_npv

    # ── W8 — Debt/equity financing overlay ──────────────────────────────────

    def _financing_region_key(self) -> str:
        """Derive the financing-scenario key from the run context.

        Priority: provider_overrides → run_context.city_slug → "default".
        """
        rc = self.run_context
        if rc is None:
            return "default"
        overrides = getattr(rc, "provider_overrides", None) or {}
        if isinstance(overrides, dict):
            key = overrides.get("financing_terms_ref")
            if key:
                return str(key)
        slug = getattr(rc, "city_slug", "") or ""
        if slug.startswith("example_operator_example") or slug.startswith("example_town") or slug.startswith("example_park"):
            return "MY_region_a"
        return "default"

    def _build_financing_overlay(
        self,
        capex_total: float,
        project_cash_flows: list[float],
    ) -> dict[str, Any]:
        """Apply a debt-schedule overlay to the project cash flows.

        Returns a dict with project IRR, equity IRR, NPV variants, the
        debt schedule, and per-year DSCR. When debt_equity_ratio == 0
        (the default scenario) the equity_cf series equals the project
        cf series and equity IRR equals project IRR (parity gate).
        """
        scenario = resolve_financing_scenario(self._financing_region_key())
        schedule = build_schedule(
            capex_total,
            scenario=scenario,
            drawdown_year=self.CAPEX_DEPLOY_YEAR,
        )
        equity_amount = equity_eur(capex_total, scenario)

        # Build equity cash-flow series: starts at project_cf, then in the
        # debt-drawdown year we add back the debt (positive cash inflow from
        # the lender, reducing equity outlay) and subtract debt service in
        # each subsequent year.
        equity_cf: list[float] = []
        debt_service_series: list[dict[str, float]] = []
        for t, project_cf_t in enumerate(project_cash_flows):
            equity_t = project_cf_t
            interest_t = 0.0
            principal_t = 0.0
            if t == schedule.drawdown_year:
                # Cash in from lender reduces the equity outflow in CAPEX year
                equity_t += schedule.adjusted_principal
            interest_t = schedule.annual_interest(t)
            principal_t = schedule.annual_principal(t)
            # Debt service paid out from operations cash
            equity_t -= interest_t + principal_t
            equity_cf.append(equity_t)
            # DSCR = operating cash available for debt service / annual debt service
            # We approximate operating cash by project_cf when it's positive (ops years).
            if interest_t + principal_t > 0 and project_cf_t > 0:
                dscr = project_cf_t / (interest_t + principal_t)
            else:
                dscr = None
            debt_service_series.append({
                "year": t,
                "interest_eur": round(interest_t, 0),
                "principal_eur": round(principal_t, 0),
                "outstanding_eur": round(schedule.outstanding_at_start_of(t), 0),
                "dscr": round(dscr, 3) if dscr is not None else None,
            })

        equity_irr = _compute_irr(equity_cf)
        equity_npv = _compute_npv(equity_cf, self.WACC)
        dscr_values = [r["dscr"] for r in debt_service_series if r["dscr"] is not None]
        min_dscr = min(dscr_values) if dscr_values else None
        mean_dscr = sum(dscr_values) / len(dscr_values) if dscr_values else None

        return {
            "schema_version": "1.0.0",
            "scenario_key": self._financing_region_key(),
            "scenario": scenario,
            "debt_principal_eur": round(schedule.adjusted_principal, 0),
            "equity_eur": round(equity_amount, 0),
            "leverage_ratio_pct": round(scenario.get("debt_equity_ratio", 0.0) * 100, 2),
            "project_irr_pct": round(_compute_irr(project_cash_flows) * 100, 2) if _compute_irr(project_cash_flows) is not None else None,
            "equity_irr_pct": round(equity_irr * 100, 2) if equity_irr is not None else None,
            "equity_npv_at_wacc_eur": round(equity_npv, 0),
            "debt_service_coverage_ratio": {
                "min": round(min_dscr, 3) if min_dscr is not None else None,
                "mean": round(mean_dscr, 3) if mean_dscr is not None else None,
                "series": debt_service_series,
            },
            "equity_cash_flow_series": [round(v, 2) for v in equity_cf],
        }

    def _build_series(self, cash_flows: list[float], base_year: int = 2026) -> list[dict[str, Any]]:
        """Build the year-by-year annotated cash flow table for the frontend chart."""
        series: list[dict[str, Any]] = []
        cumulative_pv = 0.0
        for t, cf in enumerate(cash_flows):
            discounted = cf / (1.0 + self.WACC) ** t
            cumulative_pv += discounted
            label = str(base_year + t)
            if t == 0:
                phase = "Acquisition"
            elif t == 1:
                phase = "Entitlement"
            elif t == self.CAPEX_DEPLOY_YEAR:
                phase = "Construction"
            else:
                phase = "Sales Absorption"
            series.append({
                "year": t,
                "label": label,
                "phase": phase,
                "net_cf": round(cf, 2),
                "discounted_cf": round(discounted, 2),
                "cumulative_pv": round(cumulative_pv, 2),
            })
        return series

    # ── Public API ──────────────────────────────────────────────────────────

    def execute(self) -> dict[str, Any]:
        """Compute IRR, NPV, payback, and cash flow series. Writes dcf_analysis.json."""
        master_plan = read_json_file(self.master_plan_path, default={})
        if not master_plan:
            raise FileNotFoundError(f"Master plan not found at {self.master_plan_path}.")

        fp = dict(master_plan.get("financial_projection", {}))
        bcc = dict(master_plan.get("business_case_context", {}))
        pareto = read_json_file(self.sensitivity_path, default={}) if self.sensitivity_path.exists() else {}

        # ── Raw capex ─────────────────────────────────────────────────────
        capex_master = float(bcc.get("capex_master_eur", 25_000_000.0) or 25_000_000.0)
        pipeline_capex = float(fp.get("projected_pipeline_capex_eur", 0.0) or 0.0)
        capex_total = capex_master + pipeline_capex

        # ── Annual undiscounted revenue/opex ──────────────────────────────
        # The ALNS computes NPV values using a 20-year annuity at WACC=8%.
        # We reverse this annuity to obtain the representative undiscounted annual figure.
        npv_revenue = float(fp.get("projected_revenue_eur", 0.0) or 0.0)
        npv_opex = float(fp.get("projected_opex_eur", 0.0) or 0.0)
        annual_revenue = self._reverse_annuity(npv_revenue, self.WACC, self.PROJECT_LIFESPAN)
        annual_opex = self._reverse_annuity(npv_opex, self.WACC, self.PROJECT_LIFESPAN)

        tax_rate = float(fp.get("applied_tax_rate", 0.17) or 0.17)
        annual_gross_profit = annual_revenue - annual_opex
        annual_net_cf = annual_gross_profit * (1.0 - tax_rate)

        # ── DEVEX ─────────────────────────────────────────────────────────
        devex_eur = self._load_devex_eur()

        # ── Cash flow series ──────────────────────────────────────────────
        cash_flows = self._build_cash_flows(capex_total, annual_revenue, annual_opex, tax_rate, devex_eur)

        irr = _compute_irr(cash_flows)
        npv = _compute_npv(cash_flows, self.WACC)
        payback = _compute_payback(cash_flows)
        series = self._build_series(cash_flows, base_year=self.BASE_YEAR)

        # ── Stochastic bands ──────────────────────────────────────────────
        stochastic_irr, stochastic_npv = self._stochastic_irr_npv(cash_flows, annual_net_cf, pareto)

        # W8 — Debt/equity financing overlay (additive; legacy fields preserved)
        financing_block = self._build_financing_overlay(
            capex_total=capex_total,
            project_cash_flows=cash_flows,
        )

        # P9.A3 — Tier-aware defensibility block. Computed AFTER the
        # legacy single-figure IRR so the existing schema is preserved
        # and the new figures sit beside it as an honest counterpoint.
        tier_share = self._tier_share_from_registry()
        tier_aware = self._tier_aware_irr_npv(
            capex_total_eur=capex_total,
            annual_revenue=annual_revenue,
            annual_opex=annual_opex,
            tax_rate=tax_rate,
            devex_eur=devex_eur,
            tier_share=tier_share,
        )

        result: dict[str, Any] = {
            "schema_version": "2.1.0",   # P9.A3 — bumped from 2.0.0 to flag tier_aware addition
            "irr_pct": round(float(irr * 100), 2) if irr is not None else None,
            "npv_eur": round(npv, 0),
            "payback_years": round(payback, 1) if payback is not None else None,
            "wacc_pct": round(self.WACC * 100, 1),
            "project_lifespan_years": self.PROJECT_LIFESPAN,
            "total_capex_eur": round(capex_total, 0),
            "devex_eur": round(devex_eur if devex_eur > 0 else capex_total * self.DEVEX_FALLBACK_FRACTION, 0),
            "annual_revenue_eur": round(annual_revenue, 0),
            "annual_opex_eur": round(annual_opex, 0),
            "annual_net_cashflow_eur": round(annual_net_cf, 0),
            "applied_tax_rate": tax_rate,
            "stochastic_irr": stochastic_irr,
            "stochastic_npv": stochastic_npv,
            "cash_flow_series": series,
            "financing": financing_block,
            "tier_aware": tier_aware,
        }

        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.output_path, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
        logger.info(
            "DCF analysis complete — IRR: %.1f%%, NPV: €%.0fM, Payback: %.1f yrs",
            result["irr_pct"] or 0.0,
            (result["npv_eur"] or 0.0) / 1e6,
            result["payback_years"] or 0.0,
        )
        return result


if __name__ == "__main__":
    calc = DCFCalculator()
    calc.execute()

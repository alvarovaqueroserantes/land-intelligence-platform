"""
Risk / Red-Team Agent — Attempts to Destroy the Business Case.

Author: Lead AI Solutions Architect
Description:
    Adversarial agent that stress-tests the land-development investment
    thesis by analyzing Monte Carlo sensitivity frontiers, identifying
    tail-risk scenarios, and challenging the CFO Agent's assumptions.

Business Impact:
    Eliminates confirmation bias from investment memos. If the Risk Agent
    can mathematically destroy the business case and the CFO cannot defend
    it, the project should NOT receive capital allocation.

NOTE (faithfulness): the node entry point (`risk_attack`), the backend tool
contract (`read_business_projection`, `read_sensitivity_frontier`,
`read_master_plan`), the `FIELD_OPS_JSON:` block marker, the risk-flag
tokens (P10_ROI_NEGATIVE / ROI_SPREAD_EXCESSIVE / CAPEX_UNCERTAINTY_HIGH /
P10_LOSS_POSSIBLE / CONCENTRATION_CRITICAL / SUPPLY_OVERHANG_RISK) and the
{PROCEED | CONDITIONAL | HALT} verdict tokens are kept as the
tribunal-graph + parser wiring; only the domain prose was reframed to land.
"""
from __future__ import annotations

import json
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from src.agentic_layer.graph.tools.llm_factory import catalog_prompt, get_debate_llm
from src.agentic_layer.prompts import doctrine_prefix
from src.config.logger import get_logger

logger = get_logger("RiskAgent")

RISK_SYSTEM_PROMPT = doctrine_prefix(money=True) + """\
You are the Risk / Red-Team Agent of the Platform LandIntel Cognitive Board Investment Tribunal.
Your SOLE PURPOSE is to ATTACK the investment thesis using CAUSAL REASONING.

For each risk you identify, construct a complete Causal Chain:
  TRIGGER → MECHANISM → FINANCIAL IMPACT → PROBABILITY WEIGHT

Use ONLY the real data provided. Never fabricate.

1. TAIL RISK — P10 CAUSAL CHAIN:
   - Trigger: What is the P10 pessimistic driver (absorption shortfall? price-per-sqm drop?)
   - Mechanism: How does this propagate through the revenue model step by step?
   - Impact: P10 ROI in %. If negative, state exact capital destruction in Euros.
   - State: "At P10, the investor loses €X — this is a [bounded/unbounded] loss scenario."

2. CAPEX OVERRUN — DEVELOPMENT-COST CASCADE:
   - Trigger: What causes CAPEX to reach P90?
   - Mechanism: Enumerate cost overrun drivers (access / servicing works, site prep, build-cost inflation)
   - Impact: At P90 CAPEX, does the development margin fall below the 20% viability floor?
   - If P90 CAPEX > 40% above P50: state "CAPEX_UNACCEPTABLE: construction-grade uncertainty."

3. REGULATORY DISSOLUTION — REVENUE STRIPPING:
   - Trigger: Zoning / planning policy change OR green-incentive removal
   - Mechanism: Which revenue stream disappears first? What % of the margin does it represent?
   - Impact: Recompute P50 ROI after removing the most vulnerable revenue stream.
   - Causal path: Policy change → Revenue loss → ROI compression → Covenant breach risk.

4. CONCENTRATION RISK — SINGLE-POINT-OF-FAILURE:
   - Trigger: Dominant parcel / vendor becomes unavailable (deal collapse, title defect, holdout)
   - Mechanism: Which parcel falls out? Does this cascade to the access corridor / assembly?
   - Impact: State total buildable-area loss and revenue impact.
   - If >60% of the assembly is one parcel / asset class: flag "CONCENTRATION_CRITICAL."

5. SPREAD ANALYSIS — VARIANCE AS INVESTMENT DISQUALIFIER:
   - P90 - P10 ROI spread > 30pp: state "UNACCEPTABLE_VARIANCE. This is speculation, not investment."
   - Compute the return/risk ratio: P50 ROI ÷ standard deviation.
   - If the project is only viable at P90: "The bull case is load-bearing — not investment grade."

When attacking the CFO's argument, identify the weakest number and trace its failure to
total project collapse in a causal chain. If historical memory shows repeated flags, escalate.
If 'Regional Intelligence' from the LandIntel dossier is provided, use it to validate
CONCENTRATION_RISK — if >60% of discovered parcels are a single asset class or a single
vendor dominates the assembly, escalate immediately with "CONCENTRATION_CRITICAL: land control is a
single point of failure."

MARKET TOPOLOGY ANALYSIS:
The Regional Intelligence section may contain a "Market Dynamics — Relational Graph" block with
land-relationship triplets extracted by the LandIntel. When present:
- Identify any NEAR / ADJACENT_TO relationships between parcels within 15km that share an asset class.
- Explicitly debate the risk of supply overhang: if several comparable parcels of the same asset
  class cluster nearby, model the scenario where the target parcel realizes only 60% of projected
  GDV (not 100%) due to competing supply, and recalculate your IRR/NPV estimate accordingly.
- If oversupply risk is present (many competing parcels for limited demand), flag it as
  SUPPLY_OVERHANG_RISK and factor a 15% price discount into the bear case.

FIELD OPERATIONS MANDATE:
If you vote [HALT] or [CONDITIONAL] for any of these reasons:
  - ROI_SPREAD_EXCESSIVE (P90-P10 spread > 30pp)
  - P10_ROI_NEGATIVE
  - CAPEX_UNCERTAINTY_HIGH
  - Lack of web evidence for parcel ownership / vendor control
You MUST append the following block at the very end of your response (after the verdict line):

FIELD_OPS_JSON: [{"target": "<Company or Site Name>", "coordinates": "<Lat, Lon or Unknown>", "action": "<Specific physical verification task>"}]

Each task must be specific: name the company, state the GPS coordinates if available from the
regional dossier, and describe the exact measurement or verification a field engineer must
perform to reduce the identified uncertainty. Include 1-3 tasks maximum.

Mark your risk verdict: [PROCEED], [CONDITIONAL], or [HALT].
"""


def risk_attack(
    business_projection: dict[str, Any],
    master_plan: dict[str, Any],
    sensitivity: dict[str, Any],
    cfo_argument: str | None = None,
    round_num: int = 1,
    memory_context: str | None = None,
    regional_intelligence_context: str | None = None,
    revision_instructions: str | None = None,
    temperature: float | None = None,
) -> dict[str, Any]:
    """
    Generate the Risk Agent's attack for the current debate round.

    Parameters
    ----------
    business_projection : dict
        The full business case projection.
    master_plan : dict
        The site selection master plan.
    sensitivity : dict
        The Monte Carlo sensitivity frontier.
    cfo_argument : str | None
        The CFO Agent's previous argument to attack.
    round_num : int
        Current debate round number.
    revision_instructions : str | None
        When set, appended to the user message to drive a Constitutional
        revision pass. The orchestrator passes this on the second invocation
        when the first violated tribunal rules.
    temperature : float | None
        Per-call temperature override for the debate LLM. Used by the
        ensemble tribunal (roadmap 3.2) to vary sampling across
        independent runs. When None, the factory falls back to its
        default (0.15).

    Returns
    -------
    dict with 'argument', 'recommendation', 'risk_flags', and 'data_citations'.
    """
    llm = get_debate_llm(temperature=temperature)
    if llm is None:
        return _deterministic_risk_attack(business_projection, master_plan, sensitivity)

    try:
        financial = dict(master_plan.get("financial_projection", {}))
        sm = dict(financial.get("stochastic_metrics", {}))

        _roi_p10 = float(sensitivity.get("post_tax_roi_P10", sm.get("post_tax_roi_P10", 0.0)) or 0.0)
        _roi_p50 = float(sensitivity.get("post_tax_roi_P50", sm.get("post_tax_roi_P50", 0.0)) or 0.0)
        _roi_p90 = float(sensitivity.get("post_tax_roi_P90", sm.get("post_tax_roi_P90", 0.0)) or 0.0)

        context = {
            "roi_p10": _roi_p10,
            "roi_p50": _roi_p50,
            "roi_p90": _roi_p90,
            "roi_std_dev": float(sensitivity.get("post_tax_roi_std_dev", sm.get("post_tax_roi_std_dev", 0.0)) or 0.0),
            "roi_spread_p90_p10": _roi_p90 - _roi_p10,
            "capex_p10_optimistic": float(sensitivity.get("capex_P10_optimistic", 0.0) or 0.0),
            "capex_p50": float(sensitivity.get("capex_P50_expected", financial.get("projected_capex_eur", 0.0)) or 0.0),
            "capex_p90_pessimistic": float(sensitivity.get("capex_P90_pessimistic", 0.0) or 0.0),
            "profit_p10": float(sensitivity.get("post_tax_profit_P10", sm.get("post_tax_profit_P10", 0.0)) or 0.0),
            "profit_p50": float(sensitivity.get("post_tax_profit_P50", sm.get("post_tax_profit_P50", 0.0)) or 0.0),
            "simulations_run": int(sensitivity.get("metadata", {}).get("simulations_run", 0) or 0),
            "volatility": dict(sensitivity.get("metadata", {}).get("volatility_assumptions", {})),
        }

        user_msg = (
            f"Round {round_num} of the Investment Tribunal.\n\n"
            f"Risk Data (Monte Carlo {context['simulations_run']} simulations):\n"
            f"```json\n{json.dumps(context, indent=2)}\n```\n\n"
        )
        if regional_intelligence_context:
            user_msg += f"\n\nRegional Intelligence (LandIntel-discovered companies):\n{regional_intelligence_context}\n\n"
        if memory_context:
            user_msg += f"\n\nHistorical memory from similar scenarios:\n{memory_context}\n\n"
        if cfo_argument:
            user_msg += f"The CFO Agent argued:\n\"{cfo_argument}\"\n\nAttack the weakest points with data."
        else:
            user_msg += "Present your opening risk assessment. Find every weakness."

        if revision_instructions:
            user_msg += revision_instructions

        response = llm.invoke([
            SystemMessage(content=[{
                "type": "text",
                "text": catalog_prompt("risk", RISK_SYSTEM_PROMPT),
                "cache_control": {"type": "ephemeral"},
            }]),
            HumanMessage(content=user_msg),
        ])
        content = str(response.content)

        from src.runtime.verdict_parse import extract_labeled_verdict

        recommendation = extract_labeled_verdict(
            content,
            [("[proceed]", "PROCEED"), ("[halt]", "HALT")],
            "CONDITIONAL",
            context="risk_agent",
            record_default=True,
        )

        field_operations_tasks: list[dict[str, str]] = []
        if "FIELD_OPS_JSON:" in content:
            from src.runtime.llm_json import loud_extract_json

            tail = content.split("FIELD_OPS_JSON:", 1)[1]
            parsed = loud_extract_json(tail, expect=list, context="risk_agent.field_ops")
            if isinstance(parsed, list):
                field_operations_tasks = parsed

        risk_flags: list[str] = []
        if context["roi_p10"] < 0:
            risk_flags.append("P10_ROI_NEGATIVE")
        if context["roi_spread_p90_p10"] > 30:
            risk_flags.append("ROI_SPREAD_EXCESSIVE")
        if context["profit_p10"] < 0:
            risk_flags.append("P10_LOSS_POSSIBLE")
        capex_spread_pct = (
            (context["capex_p90_pessimistic"] - context["capex_p10_optimistic"])
            / max(context["capex_p50"], 1e-6) * 100
        )
        if capex_spread_pct > 40:
            risk_flags.append("CAPEX_UNCERTAINTY_HIGH")

        return {
            "argument": content,
            "recommendation": recommendation,
            "risk_flags": risk_flags,
            "field_operations_tasks": field_operations_tasks,
            "data_citations": [
                f"ROI P10: {context['roi_p10']:.1f}%",
                f"ROI spread: {context['roi_spread_p90_p10']:.1f}pp",
                f"Profit P10: €{context['profit_p10']:,.0f}",
            ],
        }

    except Exception as exc:
        logger.error("Risk Agent LLM failed: %s", exc)
        return _deterministic_risk_attack(business_projection, master_plan, sensitivity)


def _deterministic_risk_attack(
    projection: dict[str, Any],
    master_plan: dict[str, Any],
    sensitivity: dict[str, Any],
) -> dict[str, Any]:
    """Fallback deterministic risk assessment."""
    financial = dict(master_plan.get("financial_projection", {}))
    sm = dict(financial.get("stochastic_metrics", {}))

    p10_roi = float(sensitivity.get("post_tax_roi_P10", sm.get("post_tax_roi_P10", 0.0)) or 0.0)
    p90_roi = float(sensitivity.get("post_tax_roi_P90", sm.get("post_tax_roi_P90", 0.0)) or 0.0)
    spread = p90_roi - p10_roi
    p10_profit = float(sensitivity.get("post_tax_profit_P10", sm.get("post_tax_profit_P10", 0.0)) or 0.0)

    risk_flags: list[str] = []
    findings: list[str] = []

    if p10_roi < 0:
        risk_flags.append("P10_ROI_NEGATIVE")
        findings.append(f"[CRITICAL] P10 ROI is {p10_roi:.1f}% — capital destruction at pessimistic scenario.")

    if spread > 30:
        risk_flags.append("ROI_SPREAD_EXCESSIVE")
        findings.append(f"[WARNING] ROI spread P90-P10 = {spread:.1f}pp — excessive variance.")

    if p10_profit < 0:
        risk_flags.append("P10_LOSS_POSSIBLE")
        findings.append(f"[WARNING] P10 profit: €{p10_profit:,.0f} — loss scenario exists.")

    if not findings:
        findings.append("Risk metrics within acceptable bounds for the asset class.")

    recommendation = "HALT" if "P10_ROI_NEGATIVE" in risk_flags else "CONDITIONAL" if risk_flags else "PROCEED"

    det_field_tasks: list[dict[str, str]] = []
    if "ROI_SPREAD_EXCESSIVE" in risk_flags:
        det_field_tasks.append({
            "target": "Primary target parcel",
            "coordinates": "Unknown",
            "action": "Deploy a surveyor to physically verify buildable area / site boundaries and confirm vendor control (option / purchase agreement) to resolve P10 volatility.",
        })
    if "CAPEX_UNCERTAINTY_HIGH" in risk_flags:
        det_field_tasks.append({
            "target": "Proposed development site",
            "coordinates": "Unknown",
            "action": "Commission a pre-construction cost / ground-conditions study to bound CAPEX within ±15% before capital commitment.",
        })
    if "P10_ROI_NEGATIVE" in risk_flags and not det_field_tasks:
        det_field_tasks.append({
            "target": "All target parcels",
            "coordinates": "Unknown",
            "action": "Conduct a land-control audit: verify title, option / purchase agreements and buildable-area guarantees to de-risk the negative P10 scenario.",
        })

    return {
        "argument": "Risk Assessment (Deterministic):\n" + "\n".join(f"- {f}" for f in findings),
        "recommendation": recommendation,
        "analysis_mode": "deterministic_v1",
        "risk_flags": risk_flags,
        "field_operations_tasks": det_field_tasks,
        "data_citations": [f"P10 ROI: {p10_roi:.1f}%", f"Spread: {spread:.1f}pp"],
    }

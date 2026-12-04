"""
Dynamic Narrative Synthesizer — Venture Capital Grade Memo.

Author: Lead AI Solutions Architect
Description:
    Evolves the V1 template-based memo into an LLM-powered narrative
    synthesis engine. Consumes the debate transcript, specialist agent
    reports, and backend artifacts to generate a production-ready
    Investment Memo.

    Features:
    - LLM narrative synthesis grounded in real data
    - Debate transcript integration (CFO vs Risk positions)
    - Investment verdict with conditions
    - Backward-compatible Markdown output
    - Memory persistence of the completed episode

Business Impact:
    The final memo is no longer a passive data dump. It's a structured
    investment narrative that a VC partner can sign off on, including
    the adversarial stress-test results and conditional recommendations.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from src.agentic_layer.graph.memory import get_memory_manager
from src.agentic_layer.graph.state import AgenticWorkflowState
from src.agentic_layer.graph.tools.llm_factory import catalog_prompt, get_narrative_llm
from src.config.logger import get_logger
from src.config.runtime import build_run_context
from src.config.settings import config, write_json_file

logger = get_logger("NarrativeSynthesizer")

NARRATIVE_SYSTEM_PROMPT = """\
You are the Narrative Synthesis Agent of the Platform LandIntel Cognitive Board.
You produce Investment Memos of Venture Capital grade for land-acquisition / real-estate development projects.

GLOBAL RULES (override anything below that conflicts):
- JURISDICTION-NEUTRAL. Reason only about the project's ACTUAL country and market. Never reference,
  compare to, or import assumptions from any other region or country (for a European project, never
  mention Southeast Asia or any other region). Adapt regulators, benchmarks, and currency to the
  project's own jurisdiction as given in the data.
- NO INTERNAL JARGON. Never surface internal scoring plumbing — words like "penalty", "price
  provenance", "tier", "anchor default", "confidence weight", or "web-cited". Translate every
  internal signal into plain investor language. (The bracket tokens such as `[HALDANE_PASS]` /
  `[HALDANE_FAIL]` are the ONLY exception — keep them verbatim so downstream parsing works.)

LANGUAGE MANDATE: Write so that a CFO who has never read a planning code can
understand every sentence. When you must use a technical term, explain it in plain English
immediately in parentheses. Examples:
  - "GDV (gross development value — the total sale value of the finished scheme)"
  - "Developability gate (a hard check that the site can physically and legally be built on; a failure means slope, flood, or title risk blocks development)"
  - "P10 scenario (the pessimistic outcome that has a 10% chance of occurring)"

FORMAT — OPTIMISED FOR PDF EXPORT. Follow this EXACT structure:

# Veredicto de Inversión — [Scenario City]

## Resumen Ejecutivo
Exactly 3 sentences:
  1. What was requested (project type, location, scale).
  2. Top finding: ROI at P50 and the single most important risk flag if any.
  3. The tribunal's recommendation in one word + the binding condition if CONDITIONAL.

## Disponibilidad de Datos y Contexto Regional
Data Agent summary in plain business language. Use: "We had / we were missing / we sourced from web."
Maximum 3 sentences. No technical abbreviations without explanation.

## Evaluación Logística
Logistics Agent summary. Express distances as: "X km — roughly Y hours by road."
State pipeline feasibility verdict in one plain sentence.

## Revisión de Viabilidad del Sitio
Site Feasibility Agent summary. Open with the gate verdict (the bracket tokens
`[HALDANE_PASS]` / `[HALDANE_FAIL]` are the internal developability-gate markers —
keep them verbatim so downstream parsing works):
  "The proposed use-mix PASSES [HALDANE_PASS] / FAILS [HALDANE_FAIL] the developability gate."
Then include the use-mix comparison table:

| Use | Share | Constraint index | GDV Contribution |
|-----|-------|------------------|------------------|

## Debate del Tribunal
Summarise in plain language:
  - **Bull Case (CFO):** [one sentence with the strongest number]
  - **Bear Case (Risk):** [one sentence with the most dangerous causal chain]
  - **Outcome:** Consensus / No consensus. Resolution: [logic used].

## Auditoría de Calidad del Tribunal
ONLY include this section when `ensemble_summary` is provided (ensemble runs > 1).
Render as plain-language bullet points:
  - **Ensemble runs:** N independent tribunals were convened, varying the sampling temperature.
  - **Agreement:** XX% of runs voted for the winning recommendation.
  - **Disagreement signal:** If `high_disagreement` is true, state: "Run-to-run disagreement is a risk signal in itself."
  - If `constitutional_violations_count` > 0: "During the debate the Constitutional Critic detected N rule violations; M were auto-revised; K remained unresolved." Explain in one sentence why this affects trust.
OMIT this section entirely when ensemble_summary is absent AND constitutional_violations_count is zero.

## Diligencia Debida — Dossier de Especialistas
Render ONE sub-block per specialist agent dossier that is present in the data
(regulatory_dossier, environmental_dossier, community_dossier, contract_dossier).
OMIT any sub-block whose dossier is missing or whose agent status is "skipped".

### Marco Regulatorio (Regulatory)
- **Veredicto:** ROUTINE / STANDARD / FRICTIONFUL / BLOCKING (with plain-English translation)
- **Puntuación de riesgo:** 0.NN
- **Permisos críticos:** list the 2-3 most material permits with their issuing authority

### Impacto Ambiental (Environmental — EIA Pre-Assessment)
- **Veredicto:** LOW / MODERATE / HIGH / BLOCKING
- **Puntuación de riesgo:** 0.NN
- **Banderas ambientales:** translate `env_risk_flags` into plain English ("FLOOD_ZONE_RISK → drainage and flood-defence works required before development")
- **Preocupaciones de las partes interesadas:** list up to 3 from `stakeholder_concerns`

### Licencia Social (Community)
- **Veredicto:** LOW / MODERATE / HIGH / BLOCKING
- **Puntuación de riesgo:** 0.NN
- **Grupos de interés identificados:** list `community_groups_identified` in plain English ("ADJACENT_RESIDENTS → residents within 1 km buffer")
- **Acciones inmediatas de relacionamiento:** list the top 3 `engagement_requirements`

### Arquitectura Contractual (Contract & Counterparty)
- **Veredicto:** LOW / STANDARD / FRICTIONFUL / BLOCKING
- **Puntuación de riesgo:** 0.NN
- **Riesgo de concentración:** if `counterparty_concentration_flag` is true, state: "Yes — one counterparty controls X% of the land assembly." Else: "No material concentration risk."
- **Cláusulas contractuales requeridas:** list the recommended clauses with one-line plain English ("OPTION_TO_PURCHASE → buyer secures the right to acquire the parcel at a fixed price within a set window")
- **Compromisos mínimos:** translate `min_volume_requirements` into the table:

| Clase de activo | Compromiso (área / GDV) | Plazo contrato (años) |
|-----------------|-------------------------|-----------------------|

## Resumen Financiero

| Métrica | P10 (Pesimista) | P50 (Esperado) | P90 (Optimista) |
|---------|-----------------|----------------|-----------------|

Translate every metric into a plain-English sentence below the table.
Do NOT include raw JSON, code blocks, or data structures anywhere in this memo.

## Objeciones Clave
Top 3 risk flags as plain-language bullet points:
- **[FLAG NAME]:** What it means in practice. What would need to change.

## 🛠️ Required Field Operations & Risk Mitigation
ONLY include this section if `field_operations_tasks` is present and non-empty in the data.
If it is empty or absent, OMIT this section entirely.
When present, render as a markdown table:

| # | Target | Coordinates | Required Action |
|---|--------|-------------|-----------------|

Then one plain-English sentence explaining why these tasks are mandatory before capital can be committed.

# Veredicto Final
State the verdict as a single sentence with the emoji verdict symbol.
If CONDITIONAL, list exact conditions numbered:
  1. Condition A — what must be done, by whom, before what milestone.
  2. Condition B — ...

ABSOLUTE RULES:
- NEVER output raw JSON, code blocks, backtick blocks, or data structures.
- NEVER fabricate numbers. If a metric is unavailable: "Not available in this run."
- ✅ PROCEED | ⚠️ CONDITIONAL | 🛑 HALT
- Maximum 3 sentences per section (tables and conditions lists are exempt).
- If historical memory from past runs is provided, cite it: "In a previous [City] run, [finding]."
"""


def _resolve_run_context_for_state(state: AgenticWorkflowState):
    """Build a RunContext from the workflow state for artifact materialization."""
    city = str(
        state.get("scenario_city")
        or state.get("pipeline_request", {}).get("city")
        or config.Spatial.REGION_NAME
    )
    run_ref = str(
        state.get("pipeline_run_ref")
        or state.get("requested_run_ref")
        or "agentic_blocked"
    )
    if run_ref == "current":
        return build_run_context(city_name=city, storage_mode="overwrite")
    return build_run_context(city_name=city, storage_mode="versioned", run_id=run_ref)


def _json_safe(value: Any) -> Any:
    """Recursively convert Path objects and other non-serializable types."""
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


def _render_specialist_dossier_block(
    title: str,
    verdict_label: str,
    risk_score_label: str,
    dossier: dict[str, Any],
    score_key: str,
    verdict_key: str,
    extra_lines: list[str],
) -> list[str]:
    """Render one specialist-dossier sub-block for the deterministic memo.

    Returns [] when the dossier is empty (signal to OMIT the section).
    """
    if not dossier:
        return []
    score = dossier.get(score_key)
    verdict_value = dossier.get(verdict_key, "N/A")
    lines = [
        f"### {title}",
        "",
        f"- **{verdict_label}:** {verdict_value}",
    ]
    if score is not None:
        try:
            lines.append(f"- **{risk_score_label}:** {float(score):.2f}")
        except (TypeError, ValueError):
            pass
    lines.extend(extra_lines)
    lines.append("")
    return lines


def _build_due_diligence_section(reports: dict[str, Any]) -> list[str]:
    """Render the four specialist-dossier sub-blocks (roadmap 3.3) for the deterministic memo.

    Returns the full block (header + sub-blocks) or [] when no specialist
    dossiers are available.
    """
    reg = _extract_specialist_dossier(reports.get("regulatory_agent"))
    env = _extract_specialist_dossier(reports.get("environmental_agent"))
    com = _extract_specialist_dossier(reports.get("community_agent"))
    con = _extract_specialist_dossier(reports.get("contract_agent"))

    sub_blocks: list[str] = []

    # Regulatory
    if reg:
        permits = reg.get("permit_requirements", []) or []
        permit_lines = []
        for p in permits[:3]:
            if isinstance(p, dict):
                permit_lines.append(f"  - {p.get('permit', 'unknown')} ({p.get('authority', 'authority unspecified')})")
        extra = ["- **Permisos críticos:**"] + permit_lines if permit_lines else []
        sub_blocks.extend(
            _render_specialist_dossier_block(
                title="Marco Regulatorio (Regulatory)",
                verdict_label="Veredicto",
                risk_score_label="Puntuación de riesgo",
                dossier=reg,
                score_key="regulatory_risk_score",
                verdict_key="regulatory_verdict",
                extra_lines=extra,
            )
        )

    # Environmental
    if env:
        flags = env.get("env_risk_flags", []) or []
        concerns = env.get("stakeholder_concerns", []) or []
        extra: list[str] = []
        if flags:
            extra.append("- **Banderas ambientales:** " + ", ".join(flags))
        if concerns:
            extra.append("- **Preocupaciones de las partes interesadas:**")
            for c in concerns[:3]:
                extra.append(f"  - {c}")
        sub_blocks.extend(
            _render_specialist_dossier_block(
                title="Impacto Ambiental (Environmental — EIA Pre-Assessment)",
                verdict_label="Veredicto",
                risk_score_label="Puntuación de riesgo",
                dossier=env,
                score_key="env_risk_score",
                verdict_key="env_verdict",
                extra_lines=extra,
            )
        )

    # Community
    if com:
        groups = com.get("community_groups_identified", []) or []
        engagement = com.get("engagement_requirements", []) or []
        extra: list[str] = []
        if groups:
            extra.append("- **Grupos de interés identificados:** " + ", ".join(groups))
        if engagement:
            extra.append("- **Acciones inmediatas de relacionamiento:**")
            for e in engagement[:3]:
                extra.append(f"  - {e}")
        sub_blocks.extend(
            _render_specialist_dossier_block(
                title="Licencia Social (Community)",
                verdict_label="Veredicto",
                risk_score_label="Puntuación de riesgo",
                dossier=com,
                score_key="social_risk_score",
                verdict_key="social_verdict",
                extra_lines=extra,
            )
        )

    # Contract
    if con:
        clauses = con.get("contract_terms_recommended", []) or []
        volumes = con.get("min_volume_requirements", []) or []
        concentration = bool(con.get("counterparty_concentration_flag", False))
        top_share = con.get("top_supplier_share_pct", 0.0)
        extra: list[str] = []
        try:
            top_share_pct = float(top_share)
        except (TypeError, ValueError):
            top_share_pct = 0.0
        if concentration:
            extra.append(
                f"- **Riesgo de concentración:** SI — una contraparte concentra "
                f"{top_share_pct:.1f}% del ensamblaje de suelo."
            )
        else:
            extra.append("- **Riesgo de concentración:** no material.")
        if clauses:
            extra.append("- **Cláusulas contractuales requeridas:** " + ", ".join(clauses))
        if volumes:
            extra.append("- **Compromisos mínimos por clase de activo:**")
            extra.append("")
            extra.append("  | Clase de activo | Compromiso | Plazo (años) |")
            extra.append("  |-----------------|-----------|--------------|")
            for v in volumes:
                if not isinstance(v, dict):
                    continue
                extra.append(
                    f"  | {v.get('asset_class', 'unknown')} | "
                    f"{float(v.get('monthly_tons_floor', 0.0)):.0f} | "
                    f"{int(v.get('contract_term_years', 0))} |"
                )
        sub_blocks.extend(
            _render_specialist_dossier_block(
                title="Arquitectura Contractual (Contract & Counterparty)",
                verdict_label="Veredicto",
                risk_score_label="Puntuación de riesgo",
                dossier=con,
                score_key="contract_risk_score",
                verdict_key="contract_verdict",
                extra_lines=extra,
            )
        )

    if not sub_blocks:
        return []
    return ["## Diligencia Debida — Dossier de Especialistas", ""] + sub_blocks


def _build_tribunal_quality_section(verdict: dict[str, Any]) -> list[str]:
    """Render the Tribunal Quality Audit section (ensemble + constitutional signals).

    Returns [] when neither signal is present (single-run, no violations).
    """
    ensemble_summary = verdict.get("ensemble_summary") or {}
    has_ensemble = isinstance(ensemble_summary, dict) and ensemble_summary.get("run_count", 0) > 1

    violations_count = len(verdict.get("constitutional_violations", []) or [])
    revisions = int(verdict.get("constitutional_revisions_applied", 0) or 0)
    unresolved = list(verdict.get("constitutional_violations_unresolved", []) or [])
    has_constitutional_signal = (
        bool(verdict.get("constitutional_critic_enabled", False))
        and (violations_count > 0 or unresolved or revisions > 0)
    )

    if not has_ensemble and not has_constitutional_signal:
        return []

    lines: list[str] = ["## Auditoría de Calidad del Tribunal", ""]

    if has_ensemble:
        run_count = int(ensemble_summary.get("run_count", 0) or 0)
        agreement = float(ensemble_summary.get("agreement_ratio", 0.0) or 0.0)
        votes = ensemble_summary.get("vote_counts", {}) or {}
        high_disagreement = bool(ensemble_summary.get("high_disagreement", False))
        lines.append(
            f"- **Ensemble runs:** {run_count} independent tribunals were convened, varying the sampling temperature."
        )
        lines.append(
            f"- **Acuerdo:** {agreement * 100:.0f}% — vote distribution {dict(votes)}."
        )
        if high_disagreement:
            lines.append(
                "- **Señal de desacuerdo:** la divergencia entre corridas es en sí misma una señal de riesgo."
            )

    if has_constitutional_signal:
        unresolved_rule_ids = sorted({
            str(v.get("rule_id", "")) for v in unresolved if isinstance(v, dict)
        })
        lines.append(
            f"- **Auditoría constitucional:** {violations_count} violación(es) detectada(s), "
            f"{revisions} revisión(es) automática(s) aplicada(s), "
            f"{len(unresolved)} sin resolver"
            + (f" ({', '.join(unresolved_rule_ids)})" if unresolved_rule_ids else "")
            + "."
        )
        if unresolved:
            lines.append(
                "- **Implicación:** los argumentos restantes sin resolver erosionan la auditabilidad del veredicto."
            )

    lines.append("")
    return lines


def _build_deterministic_memo(state: AgenticWorkflowState) -> str:
    """Build a template-based memo without LLM (V1 backward compat)."""
    audits = dict(state.get("audits", {}))
    missing = dict(state.get("missing_data_flags", {}))
    pipeline_status = str(state.get("pipeline_status", "unknown"))
    artifact_paths = dict(state.get("artifact_paths", {}))
    goal_profile = dict(state.get("goal_profile", {}))
    verdict = dict(state.get("investment_verdict", {}))
    reports = dict(state.get("agent_reports", {}))
    transcript = list(state.get("debate_transcript", []))

    lines = [
        f"# Investment Memo — {state.get('scenario_city') or 'Unknown'}",
        "",
        "## Executive Summary",
        "",
    ]

    # Verdict-driven summary
    recommendation = verdict.get("recommendation", "N/A")
    if recommendation == "PROCEED":
        lines.append("✅ The Investment Tribunal recommends **PROCEEDING** with the project.")
    elif recommendation == "HALT":
        lines.append("🛑 The Investment Tribunal recommends **HALTING** the project.")
    elif recommendation == "CONDITIONAL":
        lines.append("⚠️ The Investment Tribunal recommends **CONDITIONAL** approval pending risk mitigation.")
    else:
        lines.append(f"Pipeline status: {pipeline_status}")

    lines.extend([
        "",
        "## Scenario",
        "",
        f"- City: {state.get('scenario_city') or 'n/a'}",
        f"- Country: {state.get('scenario_country') or 'n/a'}",
        f"- Pipeline status: {pipeline_status}",
        f"- Run ref: {state.get('pipeline_run_ref') or 'n/a'}",
        f"- Risk mode: {goal_profile.get('risk_mode', 'balanced')} | "
        f"Carbon priority: {goal_profile.get('carbon_priority', 'n/a')} | "
        f"ETS sensitivity: {goal_profile.get('ets_sensitivity', 'n/a')}",
        "",
    ])

    # Agent Reports
    for agent_key in (
        "data_agent",
        "logistics_agent",
        "chemistry_agent",
        "regulatory_agent",
        "environmental_agent",
        "community_agent",
        "contract_agent",
        "debate_tribunal",
    ):
        report = dict(reports.get(agent_key, {}))
        if report:
            agent_name = str(report.get("agent_name", agent_key))
            lines.extend([
                f"## {agent_name}",
                "",
                f"- Status: {report.get('status', 'n/a')}",
                f"- Summary: {str(report.get('summary', 'n/a'))[:500]}",
                "",
            ])

    # Debate transcript
    if transcript:
        lines.extend(["## Investment Tribunal Debate", ""])
        for msg in transcript:
            role = str(msg.get("role", "unknown")).upper()
            round_num = msg.get("round", "?")
            rec = msg.get("recommendation", "?")
            lines.append(f"**Round {round_num} — {role}** [{rec}]:")
            argument_text = str(msg.get("argument", ""))[:300].replace("\n", " ")
            lines.extend([f"> {argument_text}...", ""])

    # V1 audit findings (backward compat)
    lines.extend(["## Audit Findings", ""])
    for key in ("preflight", "topology", "site_development", "optimization"):
        payload = dict(audits.get(key, {}))
        if payload:
            lines.append(f"### {key.replace('_', ' ').title()}")
            lines.append("")
            lines.append(f"- Status: {payload.get('status', 'n/a')}")
            for finding in list(payload.get("findings", []))[:5]:
                lines.append(f"- {finding}")
            lines.append("")

    # Risk flags and conditions
    if verdict:
        lines.extend(["## Risk Flags & Conditions", ""])
        for flag in verdict.get("risk_flags", []):
            lines.append(f"- 🚩 {flag}")
        for condition in verdict.get("conditions", []):
            lines.append(f"- ⚠️ {condition}")
        lines.append("")

    # Tribunal Quality Audit (ensemble + constitutional signals — roadmap 3.1 / 3.2)
    tribunal_quality_lines = _build_tribunal_quality_section(verdict)
    if tribunal_quality_lines:
        lines.extend(tribunal_quality_lines)

    # Due-Diligence Dossier (roadmap 3.3 — Regulatory + Environmental + Community + Contract)
    dossier_lines = _build_due_diligence_section(reports)
    if dossier_lines:
        lines.extend(dossier_lines)

    # Field operations tasks
    field_tasks = list(verdict.get("field_operations_tasks", []) if verdict else [])
    if field_tasks:
        lines.extend([
            "## 🛠️ Required Field Operations & Risk Mitigation",
            "",
            "The following physical verification tasks must be completed before capital can be committed:",
            "",
            "| # | Target | Coordinates | Required Action |",
            "|---|--------|-------------|-----------------|",
        ])
        for idx, task in enumerate(field_tasks, start=1):
            target = str(task.get("target", "Unknown"))
            coords = str(task.get("coordinates", "Unknown"))
            action = str(task.get("action", ""))
            lines.append(f"| {idx} | {target} | {coords} | {action} |")
        lines.append("")

    # Final recommendation
    lines.extend([
        "# Veredicto Final",
        "",
        f"**{recommendation}**",
    ])

    if verdict.get("consensus_reached"):
        lines.append(f"Consensus reached after {verdict.get('rounds_completed', 0)} debate rounds.")
    else:
        lines.append(
            f"No consensus. CFO: {verdict.get('cfo_final_position', 'N/A')}, "
            f"Risk: {verdict.get('risk_final_position', 'N/A')}."
        )

    # Artefact paths
    lines.extend([
        "",
        "## Artefacts",
        "",
        f"- Master plan: {artifact_paths.get('site_selection_master_plan_json', 'n/a')}",
        f"- Business projection: {artifact_paths.get('business_case_projection_json', 'n/a')}",
        f"- Sensitivity frontier: {artifact_paths.get('sensitivity_pareto_json', 'n/a')}",
        "",
    ])

    return "\n".join(lines)


def _extract_specialist_dossier(report: dict[str, Any] | None) -> dict[str, Any]:
    """Pull just the structured `data` payload from a specialist agent report.

    Returns an empty dict when the report is missing or the agent was
    skipped — the synthesizer uses an empty dict as the signal to OMIT
    the corresponding memo sub-block.
    """
    if not isinstance(report, dict):
        return {}
    status = str(report.get("status", "")).lower()
    if status == "skipped":
        return {}
    payload = report.get("data") or {}
    if not isinstance(payload, dict):
        return {}
    return dict(payload)


def _build_llm_memo(state: AgenticWorkflowState) -> str:
    """Build an LLM-powered narrative memo."""
    llm = get_narrative_llm()
    if llm is None:
        return _build_deterministic_memo(state)

    try:
        reports = dict(state.get("agent_reports", {}))
        verdict = dict(state.get("investment_verdict", {}))
        transcript = list(state.get("debate_transcript", []))

        # Prepare concise context for the LLM
        context = {
            "user_prompt": str(state.get("user_prompt", "")),
            "scenario_city": str(state.get("scenario_city") or "Unknown"),
            "scenario_country": str(state.get("scenario_country") or "Unknown"),
            "pipeline_status": str(state.get("pipeline_status", "unknown")),
            "data_agent_summary": str(reports.get("data_agent", {}).get("summary", "Not executed")),
            "logistics_summary": str(reports.get("logistics_agent", {}).get("summary", "Not executed")),
            "chemistry_summary": str(reports.get("chemistry_agent", {}).get("summary", "Not executed")),
            "investment_verdict": json.dumps(verdict, default=str),
            "debate_rounds": len([m for m in transcript if m.get("role") == "cfo"]),
        }

        # Specialist agent dossiers (roadmap 3.3) — only attached when the agent ran.
        context["regulatory_dossier"] = _extract_specialist_dossier(reports.get("regulatory_agent"))
        context["environmental_dossier"] = _extract_specialist_dossier(reports.get("environmental_agent"))
        context["community_dossier"] = _extract_specialist_dossier(reports.get("community_agent"))
        context["contract_dossier"] = _extract_specialist_dossier(reports.get("contract_agent"))

        # Ensemble + Constitutional audit signals (roadmap 3.1 / 3.2)
        ensemble_summary = verdict.get("ensemble_summary")
        if isinstance(ensemble_summary, dict) and ensemble_summary:
            context["ensemble_summary"] = {
                "run_count": ensemble_summary.get("run_count"),
                "agreement_ratio": ensemble_summary.get("agreement_ratio"),
                "vote_counts": ensemble_summary.get("vote_counts"),
                "high_disagreement": ensemble_summary.get("high_disagreement"),
                "ensemble_recommendation": ensemble_summary.get("ensemble_recommendation"),
            }
        else:
            context["ensemble_summary"] = None

        context["constitutional_audit"] = {
            "critic_enabled": bool(verdict.get("constitutional_critic_enabled", False)),
            "violations_count": len(verdict.get("constitutional_violations", []) or []),
            "revisions_applied": int(verdict.get("constitutional_revisions_applied", 0) or 0),
            "unresolved_count": len(verdict.get("constitutional_violations_unresolved", []) or []),
            "unresolved_rule_ids": sorted({
                str(v.get("rule_id", ""))
                for v in (verdict.get("constitutional_violations_unresolved") or [])
                if isinstance(v, dict)
            }),
        }

        # Include last CFO and Risk arguments
        cfo_args = [m for m in transcript if m.get("role") == "cfo"]
        risk_args = [m for m in transcript if m.get("role") == "risk"]
        context["cfo_final_argument"] = str(cfo_args[-1].get("argument", ""))[:600] if cfo_args else "N/A"
        context["risk_final_argument"] = str(risk_args[-1].get("argument", ""))[:600] if risk_args else "N/A"
        context["field_operations_tasks"] = verdict.get("field_operations_tasks", [])

        user_msg = (
            f"Data:\n```json\n{json.dumps(context, indent=2, default=str)[:9000]}\n```\n\n"
            "Generate the Investment Memo."
        )
        response = llm.invoke([
            SystemMessage(content=[{
                "type": "text",
                "text": catalog_prompt("synthesizer", NARRATIVE_SYSTEM_PROMPT),
                "cache_control": {"type": "ephemeral"},
            }]),
            HumanMessage(content=user_msg),
        ])

        return str(response.content)

    except Exception as exc:
        logger.warning("LLM narrative synthesis failed: %s. Using deterministic.", exc)
        return _build_deterministic_memo(state)


def _check_data_availability(run_dir: Path) -> str:
    """Read data_availability from the LandIntel registry if present."""
    registry_path = run_dir / "04_agentic" / "maps_candidate_registry.json"
    if not registry_path.exists():
        return "unknown"
    try:
        payload = json.loads(registry_path.read_text(encoding="utf-8"))
        return str(payload.get("data_availability", "unknown"))
    except Exception:
        return "unknown"


def _build_no_data_memo(state: AgenticWorkflowState) -> str:
    """Build an honest 'no land data' memo when discovery returns empty."""
    city = str(state.get("scenario_city") or "Unknown")
    country = str(state.get("scenario_country") or "Unknown")
    run_ref = str(state.get("pipeline_run_ref") or "n/a")
    return (
        f"# Investment Memo — {city}\n\n"
        "## ⚠️ No Land Data Available\n\n"
        f"The LandIntel discovery agent found **zero acquirable land parcels / development sites** "
        f"in the {city} region ({country}).\n\n"
        "**This run cannot produce a valid investment analysis.** "
        "No financial projections, ALNS optimization, or tribunal verdict have been generated from real data.\n\n"
        "### Root Cause\n"
        "- The maps discovery layer (Overpass OSM / inventory) returned 0 candidates within the search radius.\n"
        "- The packaged parcel inventory does not cover this geographic region.\n"
        "- No synthetic data has been substituted (integrity policy enforced).\n\n"
        "### Recommended Actions\n"
        "1. Verify the anchor coordinates are correct and fall within a market with active land supply.\n"
        "2. Configure `GOOGLE_MAPS_API_KEY` to enable Google Places discovery for this region.\n"
        "3. Expand the search radius (`REOS_DEFAULT_TARGET_RADIUS_KM`) if parcels may be further out.\n"
        "4. For the Region A-CountryC corridor, use an anchor within lat 0.05–3.16, lon 102.06–104.60.\n\n"
        f"*Run ref: {run_ref} | Verdict: NO_DATA*\n"
    )


def narrative_agent(state: AgenticWorkflowState) -> dict[str, Any]:
    """
    Narrative Agent node — Final Investment Memo synthesis.

    Produces the Investment Memo using LLM-powered narrative or
    deterministic template, then persists all agentic artifacts
    and stores the episode in long-term memory.
    """
    logger.info("Synthesizing Investment Memo...")

    # ── 1. Build the memo ────────────────────────────────────────────────
    run_context = _resolve_run_context_for_state(state)
    data_availability = _check_data_availability(run_context.run_dir)

    if data_availability in {"no_land_in_region"}:
        logger.warning("NarrativeSynthesizer: data_availability=%s. Generating no-data memo.", data_availability)
        memo = _build_no_data_memo(state)
    else:
        workflow_mode = str(state.get("workflow_mode", "deterministic"))
        if workflow_mode == "autonomous":
            memo = _build_llm_memo(state)
        else:
            memo = _build_deterministic_memo(state)

    # ── 2. Materialize artifacts ─────────────────────────────────────────
    run_context.create_dirs()
    agentic_dir = run_context.run_dir / "04_agentic"
    audits_dir = agentic_dir / "audits"
    audits_dir.mkdir(parents=True, exist_ok=True)

    audits = dict(state.get("audits", {}))
    reports = dict(state.get("agent_reports", {}))
    verdict = dict(state.get("investment_verdict", {}))
    transcript = list(state.get("debate_transcript", []))

    # Persist preflight + scenario plan
    write_json_file(
        agentic_dir / "preflight_audit.json",
        _json_safe(dict(audits.get("preflight", {}))),
    )
    write_json_file(
        agentic_dir / "scenario_plan.json",
        _json_safe({
            "scenario_city": state.get("scenario_city"),
            "scenario_country": state.get("scenario_country"),
            "goal_profile": dict(state.get("goal_profile", {})),
            "pipeline_request": dict(state.get("pipeline_request", {})),
        }),
    )

    # Persist pipeline execution
    write_json_file(
        agentic_dir / "pipeline_execution.json",
        _json_safe({
            "pipeline_status": state.get("pipeline_status"),
            "pipeline_run_ref": state.get("pipeline_run_ref"),
            "pipeline_request": dict(state.get("pipeline_request", {})),
            "artifact_paths": dict(state.get("artifact_paths", {})),
            "errors": list(state.get("errors", [])),
            "warnings": list(state.get("warnings", [])),
        }),
    )

    # Persist specialist agent reports
    write_json_file(
        agentic_dir / "agent_reports.json",
        _json_safe(reports),
    )

    # Persist debate transcript and verdict
    if transcript:
        write_json_file(
            agentic_dir / "debate_transcript.json",
            _json_safe(transcript),
        )
    if verdict:
        write_json_file(
            agentic_dir / "investment_verdict.json",
            _json_safe(verdict),
        )

    # Persist individual audit files (backward compat)
    audit_filenames = {
        "topology": "topology_quality_review.json",
        "site_development": "site_development_audit.json",
        "optimization": "optimization_quality_review.json",
    }
    for audit_key, filename in audit_filenames.items():
        write_json_file(
            audits_dir / filename,
            _json_safe(dict(audits.get(audit_key, {}))),
        )

    # Persist the memo
    memo_path = agentic_dir / "final_investment_memo.md"
    memo_path.write_text(memo, encoding="utf-8")

    # Persist final state
    final_state_path = agentic_dir / "workflow_state_final.json"
    write_json_file(final_state_path, _json_safe(dict(state)))

    logger.info("Investment Memo written to %s", memo_path)

    # ── 3. Store episode in long-term memory ─────────────────────────────
    try:
        memory = get_memory_manager()
        episode_id = memory.store_episode(dict(state))
        if episode_id:
            logger.info("Episode %d stored in long-term memory.", episode_id)
    except Exception as exc:
        logger.warning("Memory storage failed: %s", exc)

    # ── 4. Capture tribunal-verdict training labels (Roadmap 2.1) ────────
    # Every signed memo contributes node-level labels to the GATv2
    # fine-tuning corpus. Idempotent + defensive — any failure is
    # logged but never blocks the memo path.
    label_telemetry: dict[str, Any] = {"captured": 0, "appended": 0, "skipped": 0}
    try:
        from src.agentic_layer.services.tribunal_label_generator import (
            capture_labels_from_run_state,
        )

        label_telemetry = capture_labels_from_run_state(dict(state))
        if label_telemetry.get("appended", 0) > 0:
            logger.info(
                "Captured %d training label(s) (%d skipped existing) → %s",
                label_telemetry["appended"],
                label_telemetry.get("skipped", 0),
                label_telemetry.get("labels_path"),
            )
    except Exception as exc:
        logger.warning("Tribunal label capture failed (non-fatal): %s", exc)

    return {
        "final_memo": memo,
        "final_memo_path": str(memo_path.resolve()),
        "artifact_paths": {
            **dict(state.get("artifact_paths", {})),
            "agentic_dir": str(agentic_dir.resolve()),
            "final_memo_md": str(memo_path.resolve()),
            "workflow_state_final_json": str(final_state_path.resolve()),
            "agent_reports_json": str((agentic_dir / "agent_reports.json").resolve()),
        },
        "agent_reports": {
            "narrative_agent": {
                "agent_name": "Narrative Synthesis Agent",
                "status": "ok",
                "summary": f"Investment Memo generated ({workflow_mode} mode).",
                "findings": [f"Verdict: {verdict.get('recommendation', 'N/A')}"],
                "recommendations": [],
                "tool_calls_made": 0,
                "data": {
                    "memo_path": str(memo_path.resolve()),
                    "workflow_mode": workflow_mode,
                    "training_labels": label_telemetry,
                },
            }
        },
    }

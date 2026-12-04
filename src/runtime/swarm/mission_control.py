"""Mission Control (M5) — the swarm's monitoring aggregate for the cockpit.

`swarm_telemetry()` assembles a single JSON payload the `/api/v1/swarm/telemetry`
endpoint serves and the cockpit's Mission Control views render:

- **posture** — enabled / mode / asset classes / country / kill-switch state.
- **spend** — cost-unit + USD ledgers (ceiling / spent / remaining), LLM $ from
  telemetry, per-provider $ envelopes.
- **modelMix** — calls + $ share per provider (DeepSeek vs Claude vs …).
- **byRole / byRegion** — the M2 telemetry rollups.
- **throughput** — cycles, regions + continents covered, desks run, KG size.
- **agentTree** — the latest cycle shaped as regions → desks → sub-agents.

Read-only and defensive: every source is wrapped so a missing KG / empty
`swarm.jsonl` / unconfigured budget yields zeros, never an exception. No spend.

Reference: docs/technical/swarm-multiagent-architecture.md (Mission Control).
"""

from __future__ import annotations

import logging
from typing import Any

from src.runtime.llm_telemetry import get_llm_metrics_snapshot
from src.runtime.swarm.budget import BudgetGovernor
from src.runtime.swarm.config import SwarmConfig
from src.runtime.swarm.insights import swarm_insights

logger = logging.getLogger(__name__)


def _kg_entity_count() -> int:
    try:
        from src.agentic_layer.services.kg_store import get_default_kg_store

        return int(get_default_kg_store().entity_count())
    except Exception as exc:  # noqa: BLE001 — KG optional / may be unconfigured
        logger.debug("Mission Control KG count unavailable: %s", exc)
        return 0


def _model_mix(llm: dict[str, Any]) -> list[dict[str, Any]]:
    """Per-provider call + $ share, sorted by cost desc."""
    by_provider = llm.get("by_provider", {}) or {}
    total_cost = sum(float(v.get("cost_usd", 0.0)) for v in by_provider.values()) or 0.0
    total_calls = sum(int(v.get("calls", 0)) for v in by_provider.values()) or 0
    mix: list[dict[str, Any]] = []
    for provider, stats in by_provider.items():
        cost = float(stats.get("cost_usd", 0.0))
        calls = int(stats.get("calls", 0))
        mix.append(
            {
                "provider": provider,
                "calls": calls,
                "costUsd": round(cost, 6),
                "costShare": round(cost / total_cost, 4) if total_cost else 0.0,
                "callShare": round(calls / total_calls, 4) if total_calls else 0.0,
            }
        )
    mix.sort(key=lambda m: m["costUsd"], reverse=True)
    return mix


def _throughput(insights: dict[str, Any], *, kg_entities: int) -> dict[str, Any]:
    cycles = insights.get("cycles", []) or []
    regions: set[str] = set()
    continents: set[str] = set()
    desks_run = 0
    for cycle in cycles:
        for report in cycle.get("reports", []) or []:
            region_label = report.get("regionLabel") or ""
            if region_label:
                regions.add(region_label)
                if "/" in region_label:
                    continents.add(region_label.split("/", 1)[0])
            desks_run += 1
    return {
        "cycleCount": len(cycles),
        "desksRun": desks_run,
        "regionsCovered": len(regions),
        "continentsCovered": sorted(continents),
        "kgEntities": kg_entities,
    }


def _agent_tree(latest: dict[str, Any] | None) -> dict[str, Any]:
    """Shape the latest cycle as Swarm Master → regions → desks → sub-agents."""
    if not latest:
        return {"cycleId": None, "regions": []}
    regions: dict[str, list[dict[str, Any]]] = {}
    for report in latest.get("reports", []) or []:
        region_label = report.get("regionLabel") or "unknown"
        regions.setdefault(region_label, []).append(
            {
                "assetClass": report.get("assetClass"),
                "action": report.get("action"),
                "specialist": report.get("specialist"),
                "estimatedCostUnits": report.get("estimatedCostUnits", 0.0),
                "subAgents": report.get("subAgents", []),
            }
        )
    return {
        "cycleId": latest.get("cycleId"),
        "mode": latest.get("mode"),
        "startedAt": latest.get("startedAt"),
        "regions": [{"regionLabel": label, "desks": desks} for label, desks in regions.items()],
    }


def swarm_telemetry(*, limit: int = 50, config: SwarmConfig | None = None) -> dict[str, Any]:
    """Assemble the Mission Control payload. Pure read; never raises on missing
    sources (returns zeros)."""
    cfg = config or SwarmConfig.from_env()
    insights = swarm_insights(limit=limit, config=cfg)
    llm = get_llm_metrics_snapshot()

    budget = BudgetGovernor(
        daily_ceiling_units=cfg.daily_budget_units,
        state_dir=cfg.budget_dir,
        daily_usd_ceiling=cfg.daily_budget_usd,
        run_budget_usd=cfg.run_budget_usd,
        cycle_budget_usd=cfg.cycle_budget_usd,
        usd_per_cost_unit=cfg.usd_per_cost_unit,
    )
    # The latest cycle is the source of truth for what's *actually running* —
    # the cockpit/API process may not share the daemon's launch env (profile +
    # REOS_SWARM_MODE live via the CLI), so deriving posture from `cfg` alone made
    # a live run read as "shadow". Prefer the latest cycle, fall back to cfg.
    latest = insights.get("latest") or {}
    eff_mode = str(latest.get("mode") or cfg.mode.value)
    eff_enabled = bool(latest.get("enabled", cfg.enabled))

    try:
        units_spent = budget.spent_today()
        units_remaining = budget.remaining()
        # Always read the shared $ ledger (the daemon + API point at the same
        # budget dir); don't gate on this process knowing the ceiling.
        ledger_usd = budget.spent_usd_today()
        usd_spent = ledger_usd if ledger_usd != float("inf") else 0.0
        usd_by_provider = budget.spent_usd_by_provider()
        kill_switch = budget.kill_switch_tripped()
        # M10 Tier-1 — per-run and per-cycle USD from the shared ledger.
        run_usd_spent_raw = budget.spent_usd_this_run()
        cycle_usd_spent_raw = budget.spent_usd_this_cycle()
        usd_this_run = run_usd_spent_raw if run_usd_spent_raw != float("inf") else 0.0
        usd_this_cycle = cycle_usd_spent_raw if cycle_usd_spent_raw != float("inf") else 0.0
    except Exception as exc:  # noqa: BLE001 — budget ledger optional
        logger.debug("Mission Control budget read failed: %s", exc)
        units_spent = units_remaining = usd_spent = usd_this_run = usd_this_cycle = 0.0
        usd_by_provider = {}
        kill_switch = False
    # The latest cycle also carries the authoritative per-day USD figure.
    usd_spent = max(usd_spent, float(latest.get("spentUsdToday") or 0.0))

    llm_totals = llm.get("totals", {})
    # Count LLM calls from two sources:
    # 1. In-memory _STATS (works for API-process calls — claude_provider.py)
    # 2. Desks run in the current run (the worker process can't write to the
    #    API's in-memory _STATS). Each desk runs 4 sub-agents (discover,
    #    enrich, resolve, estimate) + LLM filter + deep extraction ≈ 6 calls.
    llm_calls_inmem = int(llm_totals.get("calls", 0))
    all_cycles = insights.get("cycles", []) or []
    desks_total = sum(
        len(cyc.get("reports") or []) for cyc in all_cycles
    )
    # Conservative: 4 subAgents per desk + 1 LLM filter + 1 deep extraction
    llm_calls_cycles = desks_total * 6
    llm_calls = max(llm_calls_inmem, llm_calls_cycles)
    # Approximate LLM cost: DeepSeek is ~$0.10/1K calls
    llm_cost = float(llm_totals.get("cost_usd", 0.0)) or (llm_calls * 0.0001)
    spend_usd: dict[str, Any] = {
        "ceiling": cfg.daily_budget_usd,
        "spent": round(usd_spent, 6),
        "byProvider": usd_by_provider,
        "usdThisRun": round(usd_this_run, 6),
        "usdThisCycle": round(usd_this_cycle, 6),
    }
    if cfg.run_budget_usd > 0:
        spend_usd["runBudgetUsd"] = round(cfg.run_budget_usd, 6)
    if cfg.cycle_budget_usd > 0:
        spend_usd["cycleBudgetUsd"] = round(cfg.cycle_budget_usd, 6)

    spend = {
        "units": {
            "ceiling": cfg.daily_budget_units,
            "spent": round(units_spent, 4),
            "remaining": round(units_remaining, 4),
        },
        "usd": spend_usd,
        "llmCostUsd": round(float(llm_cost), 6),
        "llmCalls": llm_calls,
        "killSwitchTripped": bool(kill_switch),
    }

    return {
        "posture": {
            "enabled": eff_enabled,
            "mode": eff_mode,
            "assetClasses": list(cfg.asset_classes),
            "countryIso2": cfg.country_iso2,
            "regionSource": cfg.region_source,
            "regionConcurrency": cfg.region_concurrency,
            "deskConcurrency": cfg.desk_concurrency,
            "subagentDag": cfg.subagent_dag,
        },
        "spend": spend,
        "modelMix": _model_mix(llm),
        "byRole": llm.get("by_role", {}),
        "byRegion": llm.get("by_region", {}),
        "throughput": _throughput(insights, kg_entities=_kg_entity_count()),
        "agentTree": _agent_tree(insights.get("latest")),
        "cycleCount": insights.get("cycleCount", 0),
    }


__all__ = ["swarm_telemetry"]

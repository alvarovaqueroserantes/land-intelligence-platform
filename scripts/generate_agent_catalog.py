#!/usr/bin/env python
"""Generate ``config/agent_catalog.yaml`` — the unified Agent-Definitions seed.

Phase 2. Introspects the CURRENT hard-coded agent values across the three
systems and dumps them into one catalog so that, with every
``REOS_CATALOG_GOVERNS_*`` flag OFF, resolution is byte-identical to today:

* **assistant** — the swarm spine (Planner Master + workflows + agents) is copied
  verbatim from ``config/agent_registry.yaml`` (so ``get_registry()`` is
  unchanged), plus the four orchestrator specialists from
  ``assistant/specialists.py``.
* **discovery** — one definition per stage in
  ``land_discovery_orchestrator._STAGES``, its ``tier`` derived from the role its
  ``_build_llm`` uses (``triage`` → ``low``, VLM → ``medium``, deterministic
  stages → ``low``), plus the single ``discovery.land_specialist`` template.
* **tribunal** — one definition per cognitive-board node, its ``tier`` derived
  from the ``llm_factory`` getter it calls (``debate`` → ``high``, ``supervisor``
  / ``reasoning`` / ``narrative`` → ``medium``).

Every discovery / tribunal definition is dumped with ``role: ""`` and
``system_prompt: null`` — the additive prompt is empty and the code prompt is
used unchanged, which is what makes the seed byte-stable (re-running this script
reproduces the committed file) and flag-off byte-identical.

Usage::

    .venv/bin/python scripts/generate_agent_catalog.py            # write the seed
    .venv/bin/python scripts/generate_agent_catalog.py --check    # diff-only (CI)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import yaml

_ROOT = Path(__file__).resolve().parents[1]
_REGISTRY_PATH = _ROOT / "config" / "agent_registry.yaml"
_CATALOG_PATH = _ROOT / "config" / "agent_catalog.yaml"


# ── Static metadata for the (previously uncatalogued) discovery + tribunal ─────
# systems. Labels/descriptions are human copy; tiers mirror the role each agent's
# builder resolves today (introspected below against the provider-layer alias
# table so a future YAML edit to model_router.yaml keeps this honest).

# discovery stage → (label, description, autonomy, role-it-builds-its-llm-with)
# role "" means the stage builds no LLM (deterministic) — tier falls to "low".
_DISCOVERY_STAGES: dict[str, dict[str, str]] = {
    "catalyst_scout": {
        "label": "Catalyst Scout",
        "description": "Step 1 — predictive anchors from macro land-development catalysts.",
        "autonomy": "hybrid",
        "role": "triage",
    },
    "spatial_microstructure": {
        "label": "Spatial Microstructure",
        "description": "Step 1.5 — accessibility density seeds for the TDA point cloud.",
        "autonomy": "deterministic",
        "role": "",
    },
    "topology_void": {
        "label": "Topology Void Detector",
        "description": "Step 2 — persistent-homology void polygons (opportunity gaps).",
        "autonomy": "deterministic",
        "role": "",
    },
    "market_sweep": {
        "label": "Market Sweep",
        "description": "Step 3 — land-listing sweep + LLM relevance filter → candidates.",
        "autonomy": "hybrid",
        "role": "triage",
    },
    "listing_deep_extract": {
        "label": "Listing Deep Extractor",
        "description": "Step 3.5 — fetch listing pages + extract structured economics.",
        "autonomy": "hybrid",
        "role": "triage",
    },
    "coordinate_enrichment": {
        "label": "Coordinate Enricher",
        "description": "Step 5.5 — geocode candidates via Google Geocoding.",
        "autonomy": "hybrid",
        "role": "triage",
    },
    "geo_audit_vision": {
        "label": "Geo-Audit Vision",
        "description": "Step 4 — Sentinel + Claude-Vision physical multimodal geo-audit.",
        "autonomy": "hybrid",
        "role": "vlm",
    },
    "temporal_change_detector": {
        "label": "Temporal Change Detector",
        "description": "Step 6 — multi-temporal change signals on candidates.",
        "autonomy": "deterministic",
        "role": "",
    },
    "relational_kg_graft": {
        "label": "Relational KG Graft",
        "description": "Step 5 — entity resolution + graft candidates into the land KG.",
        "autonomy": "hybrid",
        "role": "triage",
    },
}

# tribunal node → (label, description, kind, autonomy, llm-getter-role)
_TRIBUNAL_BOARD: dict[str, dict[str, str]] = {
    "supervisor": {
        "label": "Tribunal Supervisor",
        "description": "Routes the cognitive board + MCTS deliberation control.",
        "kind": "orchestrator",
        "autonomy": "goal",
        "role": "supervisor",
    },
    "cfo": {
        "label": "CFO Agent",
        "description": "Adversarial debate — the bull case (proceed) grounded in DCF/GDV.",
        "kind": "subagent",
        "autonomy": "goal",
        "role": "debate",
    },
    "risk": {
        "label": "Risk Agent",
        "description": "Adversarial debate — the bear case (halt) attacking the thesis.",
        "kind": "subagent",
        "autonomy": "goal",
        "role": "debate",
    },
    "data": {
        "label": "Data Agent",
        "description": "Grounds the debate in the platform's quantitative artifacts.",
        "kind": "subagent",
        "autonomy": "hybrid",
        "role": "reasoning",
    },
    "logistics": {
        "label": "Logistics Agent",
        "description": "Corridor / access / routing due-diligence specialist.",
        "kind": "subagent",
        "autonomy": "hybrid",
        "role": "reasoning",
    },
    "neuro_logistics": {
        "label": "Neuro-Logistics Agent",
        "description": "Cognitive access-risk model (CARM) logistics reasoning.",
        "kind": "subagent",
        "autonomy": "hybrid",
        "role": "reasoning",
    },
    "chemistry": {
        "label": "Chemistry Agent",
        "description": "Feedstock / material-suitability due-diligence specialist.",
        "kind": "subagent",
        "autonomy": "hybrid",
        "role": "reasoning",
    },
    "regulatory": {
        "label": "Regulatory Agent",
        "description": "Zoning / permitting / incentive due-diligence specialist.",
        "kind": "subagent",
        "autonomy": "hybrid",
        "role": "reasoning",
    },
    "environmental": {
        "label": "Environmental Agent",
        "description": "ESG / environmental-constraint due-diligence specialist.",
        "kind": "subagent",
        "autonomy": "hybrid",
        "role": "reasoning",
    },
    "community": {
        "label": "Community Agent",
        "description": "Social-licence / community-impact due-diligence specialist.",
        "kind": "subagent",
        "autonomy": "hybrid",
        "role": "reasoning",
    },
    "contract": {
        "label": "Contract Agent",
        "description": "Tenure / contract / deal-structure due-diligence specialist.",
        "kind": "subagent",
        "autonomy": "hybrid",
        "role": "reasoning",
    },
    "synthesizer": {
        "label": "Narrative Synthesizer",
        "description": "Composes the investment-memo narrative dossier.",
        "kind": "subagent",
        "autonomy": "hybrid",
        "role": "narrative",
    },
}


def _canonical_tier(role: str) -> str:
    """Introspect a role → canonical tier via the provider-layer alias table.

    An empty role (deterministic stage that builds no LLM) → ``low`` (the
    conservative default; the tier is inert for those stages)."""
    from src.agentic_layer.catalog.tier_map import canonical_tier

    if not role:
        return "low"
    return canonical_tier(role)


def _discovery_stage_keys() -> tuple[str, ...]:
    from src.agentic_layer.land_discovery_orchestrator import _STAGES

    return tuple(_STAGES)


def _assistant_specialists() -> list[dict[str, Any]]:
    """The four orchestrator specialists (assistant/specialists.py)."""
    from src.agentic_layer.assistant.specialists import SPECIALISTS

    out: list[dict[str, Any]] = []
    for spec in SPECIALISTS.values():
        # specialists.py tiers: "reason" → medium, "premium" → high.
        tier = "high" if spec.tier == "premium" else "medium"
        out.append(
            {
                "name": spec.name,
                "label": spec.label,
                "description": spec.persona.split(". ")[0].strip() + ".",
                "kind": "subagent",
                "autonomy": "hybrid",
                "tools": list(spec.tools),
                "tier": tier,
                "role": "",
                "system_prompt": None,
            }
        )
    return out


def _discovery_stages() -> list[dict[str, Any]]:
    keys = _discovery_stage_keys()
    out: list[dict[str, Any]] = []
    for stage in keys:
        meta = _DISCOVERY_STAGES.get(stage)
        if meta is None:
            # A new stage was added without metadata — fail loudly so the seed
            # never silently drifts out of sync with `_STAGES`.
            raise SystemExit(
                f"discovery stage {stage!r} has no metadata in "
                f"generate_agent_catalog.py::_DISCOVERY_STAGES — add it."
            )
        out.append(
            {
                "name": stage,
                "stage": stage,
                "label": meta["label"],
                "description": meta["description"],
                "kind": "subagent",
                "autonomy": meta["autonomy"],
                "tier": _canonical_tier(meta["role"]),
                "role": "",
                "system_prompt": None,
            }
        )
    return out


def _discovery_specialists() -> list[dict[str, Any]]:
    """The single per-category land-valuation specialist template."""
    return [
        {
            "name": "discovery.land_specialist",
            "label": "Land Valuation Specialist (template)",
            "description": (
                "One template governing every per-asset-class land-valuation "
                "specialist (industrial/residential/commercial/agricultural/"
                "mixed/transit) — GDV / development-potential reasoning."
            ),
            "kind": "subagent",
            "autonomy": "hybrid",
            "tier": _canonical_tier("specialist_reasoning"),
            "role": "",
            "system_prompt": None,
        }
    ]


def _tribunal_board() -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for node, meta in _TRIBUNAL_BOARD.items():
        out.append(
            {
                "name": node,
                "label": meta["label"],
                "description": meta["description"],
                "kind": meta["kind"],
                "autonomy": meta["autonomy"],
                "tier": _canonical_tier(meta["role"]),
                "role": "",
                "system_prompt": None,
            }
        )
    return out


def build_catalog_document() -> dict[str, Any]:
    """Assemble the full unified catalog document (pure — no file writes)."""
    registry = yaml.safe_load(_REGISTRY_PATH.read_text(encoding="utf-8")) or {}
    return {
        "version": 1,
        # ── assistant spine (verbatim from agent_registry.yaml) ──
        "planner_master": registry.get("planner_master", {}),
        "workflows": registry.get("workflows", []),
        # ── assistant orchestrator specialists ──
        "assistant_specialists": _assistant_specialists(),
        # ── discovery ──
        "discovery_stages": _discovery_stages(),
        "discovery_specialists": _discovery_specialists(),
        # ── tribunal ──
        "tribunal_board": _tribunal_board(),
    }


_HEADER = """\
# ══════════════════════════════════════════════════════════════════════════════
# Unified Agent-Definitions Catalog (Phase 2 — additive, flag-gated).
#
# GENERATED by scripts/generate_agent_catalog.py — DO NOT EDIT BY HAND.
# Re-generate: .venv/bin/python scripts/generate_agent_catalog.py
#
# One catalog for every agent the platform runs: the conversational assistant
# swarm (planner_master + workflows + agents + assistant_specialists), the
# deterministic land-discovery stages (discovery_stages + discovery_specialists),
# and the tribunal cognitive board (tribunal_board).
#
# Byte-stability contract: discovery + tribunal definitions carry role: "" and
# system_prompt: null, so with every REOS_CATALOG_GOVERNS_* flag OFF the platform
# resolves the SAME model + SAME prompt as the legacy code paths. The assistant
# spine is copied verbatim from agent_registry.yaml, so get_registry() is
# unchanged. Operator edits are stored separately in
# data/runtime/agent_catalog_overrides.json — never here.
# ══════════════════════════════════════════════════════════════════════════════
"""


def render_yaml() -> str:
    doc = build_catalog_document()
    body = yaml.safe_dump(doc, sort_keys=False, allow_unicode=True, width=100)
    return _HEADER + body


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate the unified agent catalog seed.")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Do not write; exit non-zero if the committed seed is stale.",
    )
    args = parser.parse_args()

    rendered = render_yaml()
    if args.check:
        current = _CATALOG_PATH.read_text(encoding="utf-8") if _CATALOG_PATH.exists() else ""
        if current != rendered:
            print("config/agent_catalog.yaml is STALE — run generate_agent_catalog.py", file=sys.stderr)
            return 1
        print("config/agent_catalog.yaml is up to date.")
        return 0

    _CATALOG_PATH.write_text(rendered, encoding="utf-8")
    print(f"Wrote {_CATALOG_PATH.relative_to(_ROOT)}")
    return 0


if __name__ == "__main__":
    # Make ``src`` importable when run as a plain script.
    sys.path.insert(0, str(_ROOT))
    raise SystemExit(main())

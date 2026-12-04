"""TIM — Trajectory Intelligence Extractor.

Extracts Strategy, Recovery, and Optimization Tips from run trajectories
using LLM reasoning (T2/DeepSeek/Claude fallback).
"""
from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.agentic_layer.model_router import get_model_router
from src.config.logger import get_logger
from src.config.settings import config

logger = get_logger("Swarm.TIM")

TIPS_FILE_DEFAULT = "data/runtime/swarm/tips.jsonl"


class TrajectoryIntelligenceExtractor:
    """TIM - Extracts actionable tips from execution trajectories."""

    def __init__(self, router: Any | None = None) -> None:
        self._router = router or get_model_router()

    def _get_model(self) -> Any:
        try:
            # Estimate maps to t2_reason tier by default
            return self._router.build_for_role("estimate")
        except Exception:
            from src.agentic_layer.landintel_llm_clients import LandIntelLLMClientFactory
            return LandIntelLLMClientFactory.build_reasoning_llm()

    def _tips_path(self) -> Path:
        override = os.getenv("REOS_SWARM_TIPS_PATH")
        if override:
            return Path(override).expanduser().resolve()
        return config.Paths.BASE_DIR / TIPS_FILE_DEFAULT

    def extract_tips(
        self,
        asset_class: str,
        region_label: str,
        country_iso2: str,
        run_logs: list[dict[str, Any]],
        run_ref: str = "manual",
    ) -> list[dict[str, Any]]:
        """Analyze run logs/telemetry and extract Strategy, Recovery, and Optimization Tips."""
        if not run_logs:
            logger.info("No run logs provided for tip extraction.")
            return []

        # Filter logs for errors, RAG hits, NER matches, or general warnings to keep context clean
        relevant_events = []
        for log in run_logs:
            event = log.get("event", log.get("action", ""))
            payload = log.get("payload", log.get("notes", {}))
            if any(
                k in str(event).lower() or k in str(payload).lower()
                for k in ("error", "fail", "warn", "mismatch", "conflict", "skip", "planned")
            ):
                relevant_events.append(log)
            elif len(relevant_events) < 50:
                relevant_events.append(log)

        log_summary = json.dumps(relevant_events, indent=2, default=str)

        prompt = f"""
You are the Trajectory Intelligence Extractor (TIE) inside the Platform LandIntel spatial-planning platform.
Your task is to analyze the execution trajectory of a land asset-class discovery/planning run and extract:
1. **Strategy Tips:** Successful patterns, localized terminology, or naming conventions that improved discovery.
2. **Recovery Tips:** Solutions or recovery steps taken (or recommended) when errors, rate limits, or conflicts were encountered.
3. **Optimization Tips:** Parameter tunings, query filters, or logic changes to reduce token/API costs and improve efficiency.

Context:
- Asset class: {asset_class}
- Region: {region_label}
- Country: {country_iso2}
- Run Reference: {run_ref}

Execution Log Snippets:
```json
{log_summary}
```

Format your response as a valid JSON object containing a list of tips under a "tips" key.
Each tip MUST have:
- "kind": "strategy" | "recovery" | "optimization"
- "title": A short 3-7 word summary of the tip
- "description": A detailed explanation of the lesson and how to apply it
- "actionable_step": Concrete prompt or parameter adjustment recommendation

Return ONLY the raw JSON object, no other text or explanation.
"""
        try:
            llm = self._get_model()
            if hasattr(llm, "with_structured_output"):
                from pydantic import BaseModel, Field

                class TipItem(BaseModel):
                    kind: str = Field(description="One of: 'strategy', 'recovery', 'optimization'")
                    title: str = Field(description="Short title")
                    description: str = Field(description="Explanation of the lesson")
                    actionable_step: str = Field(description="Concrete recommendation")

                class TipsContainer(BaseModel):
                    tips: list[TipItem]

                structured_llm = llm.with_structured_output(TipsContainer)
                response = structured_llm.invoke(prompt)
                tips = [t.dict() for t in response.tips]
            else:
                response = llm.invoke(prompt)
                content = getattr(response, "content", str(response)).strip()
                if "```json" in content:
                    content = content.split("```json")[1].split("```")[0].strip()
                elif "```" in content:
                    content = content.split("```")[1].split("```")[0].strip()
                data = json.loads(content)
                tips = data.get("tips", [])

            annotated_tips = []
            for tip in tips:
                annotated = {
                    "ts": datetime.now(timezone.utc).isoformat(),
                    "country_iso2": country_iso2.upper(),
                    "region_label": region_label,
                    "asset_class": asset_class,
                    "run_ref": run_ref,
                    "kind": tip.get("kind"),
                    "title": tip.get("title"),
                    "description": tip.get("description"),
                    "actionable_step": tip.get("actionable_step"),
                }
                annotated_tips.append(annotated)
                self._save_tip(annotated)

            logger.info("Successfully extracted %d tips for %s/%s", len(annotated_tips), asset_class, region_label)
            return annotated_tips

        except Exception as exc:
            logger.exception("Failed to extract tips for %s/%s: %s", asset_class, region_label, exc)
            return []

    def _save_tip(self, tip: dict[str, Any]) -> None:
        path = self._tips_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as fp:
            fp.write(json.dumps(tip, default=str) + "\n")

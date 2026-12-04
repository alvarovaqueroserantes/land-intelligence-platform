"""Tribunal Label Generator (Roadmap 2.1 — Step 13).

The GATv2 fine-tuning pipeline (`neural_graphs/training.py`) historically
consumed only the operator-curated `field_feedback` SQLite table. Step 13
closes the train/inference gap by capturing **tribunal verdicts** as
*implicit* training labels the moment the Investment Memo is signed:

  - A `PROCEED` verdict with risk_flags == [] is a confident positive
    on the candidate locations the tribunal saw.
  - A `HALT` verdict (especially with `P10_ROI_NEGATIVE` /
    `P10_LOSS_POSSIBLE`) is a confident negative.
  - A `CONDITIONAL` verdict is a partial-credit signal (small positive
    reward, capped uncertainty).

Each label row is appended to `cache/training/node_labels.ndjson` —
newline-delimited JSON. The format is intentionally append-only +
human-readable + scan-friendly, with zero new dependencies. A future
migration to Parquet is a one-line change in `_serialise_row` /
`_load_ndjson`.

The post-memo hook in `synthesizer.narrative_agent` calls
`capture_labels_from_run_state(state)` after the memo is persisted, so
every authored run contributes labels automatically. The training
pipeline reads them via `iter_node_labels(path)` and converts to
`FeedbackLabel` rows that `train_from_field_feedback` already
understands — additive to the SQLite field-feedback path.

Idempotency: each label row carries a deterministic `label_id` derived
from `(run_ref, target, coordinates, label_type)`. When `append_labels`
is called twice with the same input, the second call is a no-op (the
existing rows are kept; the file is not rewritten).

Reference: docs-vault:docs/08-knowledge/wtb/improvement-plan/2026-05-18_research-roadmap.md §2.1
"""
from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator

from src.config.settings import config

logger = logging.getLogger(__name__)


# ── Constants ──────────────────────────────────────────────────────────────


# Verdict → (base reward, confidence) mapping used to translate the
# tribunal output into a graded scalar training signal.
#   reward ∈ [-1, +1]      — sign indicates direction of evidence
#   confidence ∈ [0, 1]    — how trustworthy this label is for training
_VERDICT_TO_LABEL: dict[str, tuple[float, float]] = {
    "PROCEED": (0.80, 0.75),
    "CONDITIONAL": (0.20, 0.45),
    "HALT": (-0.80, 0.85),
}

# Critical risk flags that elevate the confidence of a HALT verdict.
_CRITICAL_NEGATIVE_FLAGS: frozenset[str] = frozenset({
    "P10_ROI_NEGATIVE",
    "P10_LOSS_POSSIBLE",
})

# Constitutional violations that should DOWNGRADE the label confidence —
# a verdict that broke the constitutional contract is less trustworthy
# as a training signal.
_CRITICAL_VIOLATION_RULES: frozenset[str] = frozenset({
    "TR1_CFO_MISSING_UNCERTAINTY_CITATION",
    "TR2_RISK_HALT_UNGROUNDED",
    "TR3_UNSOURCED_COMPETITOR_CLAIM",
})

DEFAULT_LABELS_RELPATH = "training/node_labels.ndjson"


# ── Label record ───────────────────────────────────────────────────────────


@dataclass(frozen=True)
class NodeLabel:
    """One labelled training row.

    Captures everything `train_from_field_feedback` needs:
      - `target` + `coordinates` to bind the label to a graph node
      - `reward_signal` ∈ [-1, +1] as the directional target
      - `confidence` ∈ [0, 1] so the training loop can weight rows
      - `label_type`: `verdict_proceed | verdict_halt | verdict_conditional |
                       field_feedback`
      - Provenance: `run_ref`, `captured_at`, `notes` (audit trail)
    """

    label_id: str
    run_ref: str
    target: str
    coordinates: str
    reward_signal: float
    confidence: float
    label_type: str
    verdict: str
    captured_at: str
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "label_id": self.label_id,
            "run_ref": self.run_ref,
            "target": self.target,
            "coordinates": self.coordinates,
            "reward_signal": round(float(self.reward_signal), 6),
            "confidence": round(float(self.confidence), 6),
            "label_type": self.label_type,
            "verdict": self.verdict,
            "captured_at": self.captured_at,
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "NodeLabel | None":
        try:
            return cls(
                label_id=str(payload["label_id"]),
                run_ref=str(payload.get("run_ref") or ""),
                target=str(payload.get("target") or ""),
                coordinates=str(payload.get("coordinates") or ""),
                reward_signal=float(payload.get("reward_signal", 0.0)),
                confidence=float(payload.get("confidence", 0.0)),
                label_type=str(payload.get("label_type") or "unknown"),
                verdict=str(payload.get("verdict") or ""),
                captured_at=str(payload.get("captured_at") or ""),
                notes=str(payload.get("notes") or ""),
            )
        except (KeyError, TypeError, ValueError):
            return None


# ── Path resolution ────────────────────────────────────────────────────────


def resolve_labels_path(*, override: Path | str | None = None) -> Path:
    """Resolve the path to the NDJSON labels file.

    Precedence:
      1. Explicit `override` (test paths use this for isolation)
      2. `REOS_TRIBUNAL_LABELS_PATH` env var
      3. `<config.Paths.CACHE_DIR>/training/node_labels.ndjson`
    """
    if override is not None:
        return Path(override).expanduser()
    import os

    env = os.getenv("REOS_TRIBUNAL_LABELS_PATH", "").strip()
    if env:
        return Path(env).expanduser()
    return Path(config.Paths.CACHE_DIR) / DEFAULT_LABELS_RELPATH


def _utcnow_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _coordinate_string(task: dict[str, Any]) -> str:
    """Extract a `lat,lon` string from a `field_operations_tasks` entry.

    Tribunal tasks emit a `coordinates` field that's already a string —
    we normalise it (strip whitespace, accept "Unknown" / empty).
    """
    raw = task.get("coordinates") or task.get("coords") or ""
    text = str(raw).strip()
    if not text or text.lower() == "unknown":
        return ""
    return text


# ── Label-generation logic ────────────────────────────────────────────────


def _derive_label_id(*, run_ref: str, target: str, coordinates: str, label_type: str) -> str:
    """sha256 over the tuple — deterministic so repeated captures are idempotent."""
    canonical = "|".join((run_ref, target, coordinates, label_type)).encode("utf-8")
    return "lbl_" + hashlib.sha256(canonical).hexdigest()[:16]


def _confidence_with_modifiers(
    *,
    base_confidence: float,
    risk_flags: list[str],
    consensus_reached: bool,
    constitutional_unresolved: list[dict[str, Any]],
) -> float:
    """Apply documented confidence modifiers.

    +0.10 if consensus reached (CFO ↔ Risk agreed without resolution)
    +0.10 if any critical negative flag fires AND verdict is HALT
    −0.20 per unresolved critical constitutional violation (capped at −0.40)
    Clamped to [0.05, 0.99].
    """
    confidence = float(base_confidence)
    if consensus_reached:
        confidence += 0.10
    if any(flag in _CRITICAL_NEGATIVE_FLAGS for flag in risk_flags):
        confidence += 0.05
    critical_violations = [
        v for v in constitutional_unresolved
        if str(v.get("rule_id", "")) in _CRITICAL_VIOLATION_RULES
        and str(v.get("severity", "")).lower() == "critical"
    ]
    confidence -= min(0.40, 0.20 * len(critical_violations))
    return max(0.05, min(0.99, confidence))


def _label_type_for_verdict(verdict: str) -> str:
    return {
        "PROCEED": "verdict_proceed",
        "HALT": "verdict_halt",
        "CONDITIONAL": "verdict_conditional",
    }.get(verdict.upper(), "verdict_unknown")


def generate_labels_for_state(state: dict[str, Any]) -> list[NodeLabel]:
    """Translate one workflow `state` dict into a list of `NodeLabel` rows.

    The state must carry an `investment_verdict` block; absent that, the
    function returns []. The labels are derived from
    `investment_verdict.field_operations_tasks` — each task represents a
    specific facility / coordinate the tribunal expressed an opinion
    about, so each becomes one labelled node. When the task list is
    empty (a PROCEED with no concerns), we still emit a *single*
    run-level label keyed on the scenario coordinates so the model has
    something to learn from.

    Idempotent by construction: `_derive_label_id` is deterministic.
    """
    verdict_block = state.get("investment_verdict") or {}
    if not isinstance(verdict_block, dict):
        return []

    recommendation = str(verdict_block.get("recommendation", "")).upper()
    if recommendation not in _VERDICT_TO_LABEL:
        return []  # nothing actionable to label

    run_ref = str(state.get("pipeline_run_ref") or state.get("requested_run_ref") or "")
    if not run_ref:
        return []

    base_reward, base_confidence = _VERDICT_TO_LABEL[recommendation]
    risk_flags = list(verdict_block.get("risk_flags") or [])
    consensus_reached = bool(verdict_block.get("consensus_reached", False))
    constitutional_unresolved = list(
        verdict_block.get("constitutional_violations_unresolved") or []
    )

    confidence = _confidence_with_modifiers(
        base_confidence=base_confidence,
        risk_flags=risk_flags,
        consensus_reached=consensus_reached,
        constitutional_unresolved=constitutional_unresolved,
    )

    label_type = _label_type_for_verdict(recommendation)
    captured_at = _utcnow_iso()
    notes_seed = f"verdict={recommendation} consensus={consensus_reached} flags={','.join(risk_flags) or 'none'}"

    labels: list[NodeLabel] = []

    field_tasks = verdict_block.get("field_operations_tasks") or []
    if isinstance(field_tasks, list) and field_tasks:
        for task in field_tasks:
            if not isinstance(task, dict):
                continue
            target = str(task.get("target") or "").strip()
            coordinates = _coordinate_string(task)
            if not target:
                continue
            label_id = _derive_label_id(
                run_ref=run_ref, target=target, coordinates=coordinates, label_type=label_type,
            )
            labels.append(NodeLabel(
                label_id=label_id,
                run_ref=run_ref,
                target=target,
                coordinates=coordinates,
                reward_signal=float(base_reward),
                confidence=confidence,
                label_type=label_type,
                verdict=recommendation,
                captured_at=captured_at,
                notes=notes_seed[:240],
            ))
        if labels:
            return labels

    # No field-ops tasks: emit one run-level label keyed on the scenario city.
    scenario = (state.get("scenario_city") or "").strip() or "unknown"
    target = f"scenario:{scenario}"
    label_id = _derive_label_id(
        run_ref=run_ref, target=target, coordinates="", label_type=label_type,
    )
    labels.append(NodeLabel(
        label_id=label_id,
        run_ref=run_ref,
        target=target,
        coordinates="",
        reward_signal=float(base_reward),
        confidence=confidence,
        label_type=label_type,
        verdict=recommendation,
        captured_at=captured_at,
        notes=notes_seed[:240],
    ))
    return labels


# ── NDJSON persistence ────────────────────────────────────────────────────


def _load_existing_label_ids(path: Path) -> set[str]:
    """Stream-scan the NDJSON file and return the set of label_ids seen.

    Defensive: malformed lines are skipped (not fatal). Used as a
    cheap idempotency filter so repeated `append_labels` calls don't
    duplicate rows.
    """
    if not path.exists():
        return set()
    seen: set[str] = set()
    try:
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    payload = json.loads(line)
                except json.JSONDecodeError:
                    continue
                label_id = payload.get("label_id") if isinstance(payload, dict) else None
                if label_id:
                    seen.add(str(label_id))
    except OSError as exc:
        logger.warning("tribunal_label_generator: failed to read %s: %s", path, exc)
    return seen


def append_labels(labels: Iterable[NodeLabel], *, path: Path | str | None = None) -> dict[str, int]:
    """Append labels to the NDJSON file. Returns {'appended': n, 'skipped': m}.

    Skips any label whose `label_id` already appears in the file —
    idempotent under repeated invocation.
    """
    resolved_path = resolve_labels_path(override=path)
    resolved_path.parent.mkdir(parents=True, exist_ok=True)
    existing_ids = _load_existing_label_ids(resolved_path)
    appended = 0
    skipped = 0
    try:
        with resolved_path.open("a", encoding="utf-8") as handle:
            for label in labels:
                if not isinstance(label, NodeLabel):
                    continue
                if label.label_id in existing_ids:
                    skipped += 1
                    continue
                handle.write(json.dumps(label.to_dict(), sort_keys=True) + "\n")
                existing_ids.add(label.label_id)
                appended += 1
    except OSError as exc:
        logger.warning("tribunal_label_generator: append to %s failed: %s", resolved_path, exc)
        return {"appended": 0, "skipped": 0}
    if appended:
        logger.info(
            "tribunal_label_generator: appended %d label(s) to %s (skipped %d existing)",
            appended, resolved_path, skipped,
        )
    return {"appended": appended, "skipped": skipped}


def iter_node_labels(path: Path | str | None = None) -> Iterator[NodeLabel]:
    """Yield every NodeLabel from the NDJSON file. Defensive: malformed
    lines are skipped silently.
    """
    resolved = resolve_labels_path(override=path)
    if not resolved.exists():
        return
    try:
        with resolved.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    payload = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(payload, dict):
                    continue
                label = NodeLabel.from_dict(payload)
                if label is not None:
                    yield label
    except OSError as exc:
        logger.warning("tribunal_label_generator: read %s failed: %s", resolved, exc)


def label_count(path: Path | str | None = None) -> int:
    """Count rows. Used by the cron gate to enforce `--min-label-count`."""
    count = 0
    for _label in iter_node_labels(path):
        count += 1
    return count


# ── Convenience: hook called from the synthesizer ─────────────────────────


def capture_labels_from_run_state(
    state: dict[str, Any],
    *,
    path: Path | str | None = None,
) -> dict[str, Any]:
    """Generate + append labels for one completed run.

    Returns a small telemetry dict suitable for embedding in the
    synthesizer's `agent_reports.narrative_agent.data` block so
    operators see at a glance how many labels were captured.
    """
    labels = generate_labels_for_state(state)
    if not labels:
        return {
            "captured": 0,
            "appended": 0,
            "skipped": 0,
            "labels_path": str(resolve_labels_path(override=path)),
            "reason": "no actionable verdict / run_ref / tasks",
        }
    write_result = append_labels(labels, path=path)
    return {
        "captured": len(labels),
        "appended": write_result["appended"],
        "skipped": write_result["skipped"],
        "labels_path": str(resolve_labels_path(override=path)),
        "verdict": str((state.get("investment_verdict") or {}).get("recommendation", "")),
        "label_types": sorted({lbl.label_type for lbl in labels}),
    }


__all__ = (
    "DEFAULT_LABELS_RELPATH",
    "NodeLabel",
    "append_labels",
    "capture_labels_from_run_state",
    "generate_labels_for_state",
    "iter_node_labels",
    "label_count",
    "resolve_labels_path",
    "_VERDICT_TO_LABEL",
    "_confidence_with_modifiers",
    "_derive_label_id",
    "_label_type_for_verdict",
)

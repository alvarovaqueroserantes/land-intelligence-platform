"""S4 — Reflexion-style human correction writeback.

When an operator corrects a verdict via the S4 CLI (`scripts/approve_country_pack.py`
or a future Decision-Room UI), the correction propagates back to three
durable stores so future runs benefit immediately:

  1. **`config/country_packs/_overrides/<ISO2>.yaml`** — country-pack
     overlay file. Loaded BEFORE the approved pack by
     `services/country_pack.load_country_pack()`, so a single
     operator correction silently fixes every subsequent run in that
     country without modifying the canonical pack.
  2. **`entity_capacity_kg`** — the KG row for the corrected operator
     is upserted with the human-supplied valuation estimate (tier marked
     `web_evidence_cited` so seed-on-load picks it up immediately).
  3. **`data/.cache/lessons_learned.jsonl`** — append-only audit log
     the country-bootstrap agent reads on subsequent runs to avoid
     re-discovering corrections already approved.

Reference: *Reflexion* (Shinn et al. 2023, arXiv:2303.11366) —
verbal reinforcement learning for LLM agents. The pattern: when the
agent makes a mistake, write the lesson to a durable store; next
invocation reads it back. We adapt the pattern to operator-driven
correction (not LLM self-criticism), which is safer for the
production pipeline.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from src.agentic_layer.services.entity_capacity_kg import (
    _candidate_h3_cell,
    _canonical_name,
    get_entity_capacity_kg,
)
from src.config.logger import get_logger
from src.config.settings import config

logger = get_logger("ReflexionWriteback")


LESSONS_FILE_DEFAULT = "data/.cache/lessons_learned.jsonl"


# ── Correction payloads ────────────────────────────────────────────────────


@dataclass(frozen=True)
class Correction:
    """One operator correction event.

    TODO(land): the field `corrected_gdv` and the `valuation_tier` /
    `estimated_gdv` writes below are the kept entity-capacity-KG +
    correction-schema contract (see `test_reflexion_writeback.py`). In the
    land domain the scalar carries the operator-supplied GDV / valuation
    estimate; deep-rename when the KG schema migrates. Not operator-facing.
    """
    country_iso2: str
    category: str
    canonical_name: str
    corrected_gdv: float | None = None
    corrected_citation: str | None = None
    corrected_factor_overrides: dict[str, Any] = field(default_factory=dict)
    pack_overrides: dict[str, Any] = field(default_factory=dict)
    note: str | None = None
    operator: str = "unknown"
    queue_id: int | None = None
    run_ref: str = "manual"
    lat: float | None = None
    lon: float | None = None


@dataclass(frozen=True)
class WritebackResult:
    """What changed on disk after a correction."""
    overlay_path: Path | None
    kg_record_updated: bool
    lessons_file: Path | None
    correction: Correction
    warnings: tuple[str, ...] = field(default_factory=tuple)


# ── Public API ─────────────────────────────────────────────────────────────


def apply_correction(correction: Correction) -> WritebackResult:
    """Apply an operator correction to all three durable stores."""
    warnings: list[str] = []

    # 1. Country pack overlay.
    try:
        overlay_path = _write_overlay(correction)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Overlay write failed: %s", exc)
        warnings.append(f"overlay_write_failed:{type(exc).__name__}")
        overlay_path = None

    # 2. KG row upsert.
    kg_updated = False
    if correction.corrected_gdv is not None:
        try:
            kg_updated = _write_kg_correction(correction)
        except Exception as exc:  # noqa: BLE001
            logger.warning("KG write failed: %s", exc)
            warnings.append(f"kg_write_failed:{type(exc).__name__}")

    # 3. Lessons-learned append.
    try:
        lessons_path = _append_lesson(correction)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Lessons write failed: %s", exc)
        warnings.append(f"lessons_write_failed:{type(exc).__name__}")
        lessons_path = None

    # 4. Lessons-learned-index SQLite row (so the queue + KG share state).
    try:
        from src.agentic_layer.services.active_learning_queue import (
            get_active_learning_queue,
        )
        q = get_active_learning_queue()
        q.record_lesson(
            country_iso2=correction.country_iso2,
            category=correction.category,
            kind=_lesson_kind_for(correction),
            queue_id=correction.queue_id,
            run_ref=correction.run_ref,
            note=correction.note,
        )
        # If a queue entry was provided, mark it resolved.
        if correction.queue_id is not None:
            q.resolve(
                queue_id=correction.queue_id,
                resolver=correction.operator,
                resolution_note=correction.note
                    or f"corrected via reflexion writeback: {correction.canonical_name}",
            )
    except Exception as exc:  # noqa: BLE001
        logger.debug("lessons_learned_index write failed: %s", exc)
        warnings.append(f"lessons_index_failed:{type(exc).__name__}")

    return WritebackResult(
        overlay_path=overlay_path,
        kg_record_updated=kg_updated,
        lessons_file=lessons_path,
        correction=correction,
        warnings=tuple(warnings),
    )


# ── Overlay writer ─────────────────────────────────────────────────────────


def _overrides_path(country_iso2: str) -> Path:
    return (
        config.Paths.CONFIG_DIR
        / "country_packs"
        / "_overrides"
        / f"{country_iso2.upper()}.yaml"
    )


def _write_overlay(correction: Correction) -> Path | None:
    """Update `_overrides/<ISO2>.yaml` with the new factor / operator
    overrides. The overlay is loaded BEFORE the approved pack, so this
    is how human corrections take effect on the next run."""
    if not correction.pack_overrides and not correction.corrected_factor_overrides:
        return None
    iso = correction.country_iso2.upper()
    path = _overrides_path(iso)
    path.parent.mkdir(parents=True, exist_ok=True)

    existing: dict[str, Any] = {}
    if path.exists():
        try:
            existing = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        except Exception as exc:  # noqa: BLE001
            logger.warning("Could not parse existing overlay %s: %s", path, exc)
            existing = {}

    # Initialise required pack fields the first time we touch this overlay
    # so the loader can parse it. The values come from the approved pack
    # on load — the overlay only carries the deltas.
    if "schema_version" not in existing:
        existing["schema_version"] = "1.0.0"
    if "country_iso2" not in existing:
        existing["country_iso2"] = iso
    if "country_name" not in existing:
        existing["country_name"] = iso  # placeholder; CLI prompts can fill

    # Per-category factor overrides land under `categories.<cat>`
    if correction.corrected_factor_overrides:
        existing.setdefault("categories", {})
        cat_block = existing["categories"].setdefault(correction.category, {})
        _deep_merge(cat_block, correction.corrected_factor_overrides)

    # Pack-level overrides (e.g. currency, languages) merge at root level
    if correction.pack_overrides:
        _deep_merge(existing, correction.pack_overrides)

    existing.setdefault("_reflexion_history", []).append({
        "operator": correction.operator,
        "applied_at_utc": datetime.now(timezone.utc).isoformat(),
        "note": correction.note,
        "canonical_name": correction.canonical_name,
        "queue_id": correction.queue_id,
        "run_ref": correction.run_ref,
    })

    path.write_text(
        yaml.safe_dump(existing, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    return path


def _deep_merge(target: dict[str, Any], updates: dict[str, Any]) -> None:
    """Recursively merge `updates` into `target`. Lists are replaced
    wholesale; dicts merge key-by-key; scalars overwrite."""
    for key, value in updates.items():
        if (
            isinstance(value, dict)
            and isinstance(target.get(key), dict)
        ):
            _deep_merge(target[key], value)
        else:
            target[key] = value


# ── KG writer ──────────────────────────────────────────────────────────────


def _write_kg_correction(correction: Correction) -> bool:
    """Upsert the human-corrected valuation into the entity capacity KG.

    The corrected row is tagged `valuation_tier = web_evidence_cited`
    with confidence 0.95 so the seed-on-load path picks it up as the
    strongest available record.
    """
    if correction.corrected_gdv is None:
        return False
    candidate = {
        "company_name": correction.canonical_name,
        "name": correction.canonical_name,
        "lat": correction.lat,
        "lon": correction.lon,
    }
    canonical = _canonical_name(candidate) or correction.canonical_name
    cell = _candidate_h3_cell(candidate) or "no_h3"
    kg = get_entity_capacity_kg()
    kg.upsert(
        canonical_name=canonical,
        h3_r10_cell=cell,
        category=correction.category,
        estimated_gdv=float(correction.corrected_gdv),
        confidence=0.95,
        valuation_tier="web_evidence_cited",
        citation=correction.corrected_citation
            or f"operator correction by {correction.operator}",
        sources=["reflexion_writeback"],
        run_ref=correction.run_ref,
    )
    return True


# ── Lessons-learned JSONL writer ───────────────────────────────────────────


def _lessons_path() -> Path:
    override = os.getenv("REOS_LESSONS_LEARNED_PATH")
    if override:
        return Path(override).expanduser().resolve()
    return config.Paths.BASE_DIR / LESSONS_FILE_DEFAULT


def _append_lesson(correction: Correction) -> Path:
    """Append one JSON line per correction. Idempotent file create."""
    path = _lessons_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "applied_at_utc": datetime.now(timezone.utc).isoformat(),
        "country_iso2": correction.country_iso2,
        "category": correction.category,
        "canonical_name": correction.canonical_name,
        "corrected_gdv": correction.corrected_gdv,
        "corrected_citation": correction.corrected_citation,
        "corrected_factor_overrides": correction.corrected_factor_overrides,
        "pack_overrides": correction.pack_overrides,
        "note": correction.note,
        "operator": correction.operator,
        "queue_id": correction.queue_id,
        "run_ref": correction.run_ref,
        "kind": _lesson_kind_for(correction),
    }
    with path.open("a", encoding="utf-8") as fp:
        fp.write(json.dumps(payload, default=str) + "\n")
    return path


def _lesson_kind_for(correction: Correction) -> str:
    if correction.corrected_factor_overrides:
        return "factor_corrected"
    if correction.pack_overrides:
        return "pack_overlay_applied"
    if correction.corrected_gdv is not None:
        return "gdv_corrected"
    return "operator_note"


# ── Reading lessons back (the agent uses this) ─────────────────────────────


def lessons_for_country(country_iso2: str) -> list[dict[str, Any]]:
    """Return every JSON-line lesson for a country, oldest first."""
    path = _lessons_path()
    if not path.exists():
        return []
    iso = country_iso2.upper()
    out: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fp:
        for line in fp:
            line = line.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError:
                continue
            if (payload.get("country_iso2") or "").upper() == iso:
                out.append(payload)
    return out

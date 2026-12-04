"""Deployment-manifest loader and validator.

A *deployment* is a single operator-facing configuration of the Platform
pipeline (anchor POIs, radius, language profile, per-category quotas,
financing terms, objective mode). Each deployment lives as one YAML
file under ``config/deployments/``.

This module:
* Parses a manifest YAML.
* Validates against the JSON Schema at
  ``config/schemas/deployment_manifest.schema.json`` (best-effort —
  if ``jsonschema`` isn't installed we still parse and surface a
  warning).
* Exposes a typed :class:`DeploymentManifest` view.
* Helps the CLI / WorkflowSpec resolve manifest values into runtime
  flags.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from src.config.logger import get_logger
from src.config.settings import config

logger = get_logger("DeploymentManifest")


@dataclass(frozen=True)
class AnchorPoi:
    lat: float
    lon: float
    label: str
    id: str | None = None
    city: str | None = None
    priority: int | None = None


@dataclass(frozen=True)
class LanguageProfile:
    lang: str
    share: float


@dataclass(frozen=True)
class DiscoverySettings:
    categories_enabled: tuple[str, ...] = ()
    per_category_quotas: dict[str, int] = field(default_factory=dict)
    global_safety_ceiling: int | None = None
    quota_strategy: str = "fill_down"
    tier_schedule_km: tuple[float, ...] = (25.0, 50.0, 75.0, 100.0)
    verify_top_n: int = 20


@dataclass(frozen=True)
class FinancingSettings:
    financing_terms_ref: str = "default"
    supplier_tiers_ref: str = "default"
    business_case_assumptions_overlay: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class DeploymentManifest:
    schema_version: str
    region_id: str
    country: str
    anchor_radius_km: float
    anchor_pois: tuple[AnchorPoi, ...]
    languages: tuple[LanguageProfile, ...] = ()
    discovery: DiscoverySettings = field(default_factory=DiscoverySettings)
    financing: FinancingSettings = field(default_factory=FinancingSettings)
    objective_mode: str = "balanced"
    display: dict[str, Any] = field(default_factory=dict)
    source_path: Path | None = None

    # ── Convenience accessors ──────────────────────────────────────────

    def find_anchor(self, anchor_id_or_label: str) -> AnchorPoi | None:
        """Resolve an anchor by id or label."""
        for anchor in self.anchor_pois:
            if anchor.id and anchor.id == anchor_id_or_label:
                return anchor
            if anchor.label == anchor_id_or_label:
                return anchor
        return None

    def primary_anchor(self) -> AnchorPoi | None:
        """Return the first anchor (or the one with priority=1)."""
        ranked = sorted(
            self.anchor_pois,
            key=lambda a: a.priority if a.priority is not None else 999,
        )
        return ranked[0] if ranked else None

    def language_codes(self) -> list[str]:
        return [lp.lang for lp in self.languages]


# ── Parsers ─────────────────────────────────────────────────────────────────

def _parse_anchor(raw: dict[str, Any]) -> AnchorPoi:
    return AnchorPoi(
        lat=float(raw["lat"]),
        lon=float(raw["lon"]),
        label=str(raw["label"]),
        id=raw.get("id") if raw.get("id") else None,
        city=raw.get("city"),
        priority=raw.get("priority"),
    )


def _parse_discovery(raw: dict[str, Any] | None) -> DiscoverySettings:
    raw = raw or {}
    return DiscoverySettings(
        categories_enabled=tuple(raw.get("categories_enabled", []) or []),
        per_category_quotas=dict(raw.get("per_category_quotas", {}) or {}),
        global_safety_ceiling=raw.get("global_safety_ceiling"),
        quota_strategy=str(raw.get("quota_strategy", "fill_down")),
        tier_schedule_km=tuple(float(x) for x in (raw.get("tier_schedule_km", [25, 50, 75, 100]) or [])),
        verify_top_n=int(raw.get("verify_top_n", 20)),
    )


def _parse_financing(raw: dict[str, Any] | None) -> FinancingSettings:
    raw = raw or {}
    return FinancingSettings(
        financing_terms_ref=str(raw.get("financing_terms_ref", "default")),
        supplier_tiers_ref=str(raw.get("supplier_tiers_ref", "default")),
        business_case_assumptions_overlay=dict(raw.get("business_case_assumptions_overlay", {}) or {}),
    )


def parse_manifest(payload: dict[str, Any], *, source_path: Path | None = None) -> DeploymentManifest:
    """Pure-data parser. Raises ``ValueError`` if required keys are missing."""
    if not isinstance(payload, dict):
        raise ValueError("Deployment manifest must be a YAML mapping at the top level.")
    required = ["schema_version", "region_id", "country", "anchor_pois"]
    missing = [k for k in required if k not in payload]
    if missing:
        raise ValueError(f"Deployment manifest missing required key(s): {missing}")
    raw_anchors = payload.get("anchor_pois", []) or []
    if not isinstance(raw_anchors, list) or not raw_anchors:
        raise ValueError("Deployment manifest must list at least one anchor POI.")

    return DeploymentManifest(
        schema_version=str(payload["schema_version"]),
        region_id=str(payload["region_id"]),
        country=str(payload["country"]).upper(),
        anchor_radius_km=float(payload.get("anchor_radius_km", 100)),
        anchor_pois=tuple(_parse_anchor(a) for a in raw_anchors),
        languages=tuple(
            LanguageProfile(lang=str(lp["lang"]), share=float(lp["share"]))
            for lp in (payload.get("languages") or [])
        ),
        discovery=_parse_discovery(payload.get("discovery")),
        financing=_parse_financing(payload.get("financing")),
        objective_mode=str(payload.get("objective_mode", "balanced")),
        display=dict(payload.get("display", {}) or {}),
        source_path=source_path,
    )


def load_manifest(path: str | Path) -> DeploymentManifest:
    """Read a YAML manifest from disk and parse it."""
    p = Path(path).expanduser()
    if not p.is_absolute():
        candidates = [Path.cwd() / p, config.Paths.BASE_DIR / p]
        for candidate in candidates:
            if candidate.exists():
                p = candidate
                break
    if not p.exists():
        raise FileNotFoundError(f"Deployment manifest not found at {p}")
    payload = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    return parse_manifest(payload, source_path=p)


@lru_cache(maxsize=8)
def load_manifest_cached(path_str: str) -> DeploymentManifest:
    return load_manifest(path_str)


def manifest_schema_path() -> Path:
    return config.Paths.CONFIG_DIR / "schemas" / "deployment_manifest.schema.json"


def validate_manifest_against_schema(payload: dict[str, Any]) -> list[str]:
    """Best-effort schema validation. Returns a list of error strings
    (empty = valid). If ``jsonschema`` isn't installed, returns a single
    informational message rather than failing."""
    schema_path = manifest_schema_path()
    if not schema_path.exists():
        return [f"schema file not found at {schema_path}"]
    try:
        import json
        import jsonschema  # type: ignore
        schema = json.loads(schema_path.read_text(encoding="utf-8"))
        validator = jsonschema.Draft202012Validator(schema)
        return [
            f"{'/'.join(str(p) for p in err.absolute_path)}: {err.message}"
            for err in validator.iter_errors(payload)
        ]
    except ImportError:
        return ["[info] jsonschema not installed; skipping strict validation"]
    except Exception as exc:  # pragma: no cover - defensive
        return [f"[warn] schema validation error: {exc}"]


def reset_cache() -> None:
    load_manifest_cached.cache_clear()

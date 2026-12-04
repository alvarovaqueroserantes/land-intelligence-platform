"""W4 — Operator-input validator (pre-flight gate before Phase 0).

Runs a fast, dependency-light schema check on the contents of
``data/00_client_inputs/`` to catch broken inputs *before* the
expensive discovery + spatial pipeline kicks off. Each rule is
self-contained so the operator can read the report and fix a
single problem at a time.

Public entrypoint:
    :class:`ClientInputValidator(deployment_manifest, root_dir).validate() -> ValidationReport`
"""
from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from src.config.logger import get_logger
from src.config.settings import config

logger = get_logger("ClientInputValidator")


@dataclass
class ValidationIssue:
    severity: str   # "error" or "warning"
    rule: str
    path: str | None
    message: str

    def __str__(self) -> str:
        prefix = "ERROR" if self.severity == "error" else "WARN"
        loc = f" @ {self.path}" if self.path else ""
        return f"[{prefix}] {self.rule}{loc}: {self.message}"


@dataclass
class ValidationReport:
    issues: list[ValidationIssue] = field(default_factory=list)
    files_checked: int = 0

    @property
    def is_valid(self) -> bool:
        return not any(i.severity == "error" for i in self.issues)

    @property
    def errors(self) -> list[ValidationIssue]:
        return [i for i in self.issues if i.severity == "error"]

    @property
    def warnings(self) -> list[ValidationIssue]:
        return [i for i in self.issues if i.severity == "warning"]

    def add_error(self, rule: str, message: str, path: str | None = None) -> None:
        self.issues.append(ValidationIssue("error", rule, path, message))

    def add_warning(self, rule: str, message: str, path: str | None = None) -> None:
        self.issues.append(ValidationIssue("warning", rule, path, message))

    def to_dict(self) -> dict[str, Any]:
        return {
            "is_valid": self.is_valid,
            "files_checked": self.files_checked,
            "errors": [i.__dict__ for i in self.errors],
            "warnings": [i.__dict__ for i in self.warnings],
        }


# ── Validator ───────────────────────────────────────────────────────────────

class ClientInputValidator:
    """Pre-flight validator for ``data/00_client_inputs/``.

    Args:
        deployment_manifest: optional parsed DeploymentManifest; when
            present, lat/lon are bbox-checked against the anchors with
            a 50 km buffer.
        root_dir: override for ``data/00_client_inputs/``. Useful in
            tests; defaults to the canonical location.
    """

    REQUIRED_UML_COLUMNS = ("source_id", "name", "lat", "lon")
    UML_BBOX_BUFFER_KM = 50.0
    NON_NULL_THRESHOLD = 0.95

    def __init__(
        self,
        deployment_manifest: Any | None = None,
        root_dir: Path | None = None,
    ):
        self.manifest = deployment_manifest
        self.root = Path(root_dir) if root_dir else (config.Paths.BASE_DIR / "data" / "00_client_inputs")

    # ── Public API ─────────────────────────────────────────────────────

    def validate(self) -> ValidationReport:
        report = ValidationReport()
        self._validate_root_exists(report)
        if not report.is_valid:
            return report
        # NOTE: the "assets"/"land_valuation"/"spatial_methods" subdir names are
        # the system-wide input-directory contract (data/00_client_inputs/*). The
        # objective_mode="asset_first" enum matches the deployment-manifest schema
        # (config/schemas/deployment_manifest.schema.json).
        assets_dir = self._find_subdir("assets", report)
        valuation_dir = self._find_subdir("land_valuation", report)
        infra_dir = self._find_infra_dir(report)
        # spatial-methods corpus is optional unless a non-default objective is enabled
        spatial_methods_dir = self.root / "spatial_methods"

        self._validate_uml_csv(assets_dir, report)
        self._validate_valuation_pricing(valuation_dir, report)
        self._validate_anchors_in_inventory(assets_dir, report)
        self._validate_objective_mode_requires_spatial_methods(spatial_methods_dir, report)
        return report

    # ── Rules ──────────────────────────────────────────────────────────

    def _validate_root_exists(self, report: ValidationReport) -> None:
        if not self.root.exists() or not self.root.is_dir():
            report.add_error(
                "root_exists",
                f"client-inputs root does not exist: {self.root}",
                str(self.root),
            )

    def _find_subdir(self, name: str, report: ValidationReport) -> Path | None:
        path = self.root / name
        if not path.exists() or not path.is_dir():
            report.add_error(
                "subdir_present",
                f"required subdir '{name}/' missing under {self.root}",
                str(path),
            )
            return None
        return path

    def _find_infra_dir(self, report: ValidationReport) -> Path | None:
        # Accept the canonical land dir name plus legacy aliases
        for name in ("infrastructure_catalysts", "infrastructure", "infraestructure"):
            candidate = self.root / name
            if candidate.exists() and candidate.is_dir():
                return candidate
        report.add_warning(
            "infra_dir_missing",
            f"infrastructure (infrastructure_catalysts/) subdir not found under {self.root}; "
            "gateway features will fall back to defaults",
            str(self.root),
        )
        return None

    def _validate_uml_csv(self, assets_dir: Path | None, report: ValidationReport) -> None:
        if assets_dir is None:
            return
        uml_files = sorted(assets_dir.glob("*UML*.csv"))
        if not uml_files:
            report.add_error(
                "uml_csv_present",
                "no UML CSV (`*UML*.csv`) found under assets/",
                str(assets_dir),
            )
            return
        uml = uml_files[-1]   # newest by lexical order (date-stamped)
        report.files_checked += 1
        try:
            with uml.open("r", encoding="utf-8-sig") as fp:
                reader = csv.DictReader(fp)
                if reader.fieldnames is None:
                    report.add_error("uml_columns", "UML CSV is empty or unreadable", str(uml))
                    return
                missing = [c for c in self.REQUIRED_UML_COLUMNS if c not in reader.fieldnames]
                if missing:
                    report.add_error(
                        "uml_columns",
                        f"UML CSV missing required columns: {missing}",
                        str(uml),
                    )
                    return
                rows = list(reader)
        except Exception as exc:
            report.add_error("uml_parse", f"Could not parse UML CSV: {exc}", str(uml))
            return

        if not rows:
            report.add_warning("uml_rows", "UML CSV has zero rows", str(uml))
            return

        nonnull_lat = sum(1 for r in rows if (r.get("lat") or "").strip())
        nonnull_lon = sum(1 for r in rows if (r.get("lon") or "").strip())
        if nonnull_lat / len(rows) < self.NON_NULL_THRESHOLD:
            report.add_error(
                "uml_lat_density",
                f"only {nonnull_lat}/{len(rows)} rows have non-null lat "
                f"(< {int(self.NON_NULL_THRESHOLD * 100)}% threshold)",
                str(uml),
            )
        if nonnull_lon / len(rows) < self.NON_NULL_THRESHOLD:
            report.add_error(
                "uml_lon_density",
                f"only {nonnull_lon}/{len(rows)} rows have non-null lon",
                str(uml),
            )

        # Bbox sanity (only if we have a manifest with at least one anchor)
        if self.manifest is None or not getattr(self.manifest, "anchor_pois", None):
            return
        out_of_bbox = 0
        for row in rows:
            try:
                lat = float(row["lat"])
                lon = float(row["lon"])
            except (ValueError, KeyError):
                continue
            if not self._within_any_anchor_bbox(lat, lon, self.manifest):
                out_of_bbox += 1
        if out_of_bbox > 0:
            report.add_warning(
                "uml_bbox",
                f"{out_of_bbox}/{len(rows)} UML rows fall outside every anchor's "
                f"{self.UML_BBOX_BUFFER_KM}-km buffer",
                str(uml),
            )

    def _validate_valuation_pricing(self, valuation_dir: Path | None, report: ValidationReport) -> None:
        if valuation_dir is None:
            return
        pricing = sorted(valuation_dir.glob("*Financial_inputs*.csv"))
        if not pricing:
            report.add_warning(
                "pricing_csv_present",
                "no `*Financial_inputs*.csv` in land_valuation/; pricing will fall "
                "back to region_a_defaults in business_case_assumptions.json",
                str(valuation_dir),
            )
            return
        report.files_checked += 1
        path = pricing[-1]
        try:
            with path.open("r", encoding="utf-8-sig") as fp:
                first_lines = [next(fp, "") for _ in range(5)]
            if not any(first_lines):
                report.add_warning("pricing_csv_empty", "pricing CSV appears empty", str(path))
        except Exception as exc:
            report.add_warning("pricing_csv_parse", f"could not read pricing CSV: {exc}", str(path))

    def _validate_anchors_in_inventory(
        self, assets_dir: Path | None, report: ValidationReport
    ) -> None:
        """Soft check: every manifest anchor with an explicit id should
        resolve to a UML row or a known POI. If the id is set but the
        operator hasn't yet cross-referenced inventory, surface a warning,
        not an error (the discovery layer can still pin via candidate-id)."""
        if self.manifest is None or assets_dir is None:
            return
        uml_files = sorted(assets_dir.glob("*UML*.csv"))
        if not uml_files:
            return
        try:
            with uml_files[-1].open("r", encoding="utf-8-sig") as fp:
                reader = csv.DictReader(fp)
                uml_ids = {str(r.get("source_id", "")) for r in reader if r.get("source_id")}
        except Exception:
            return
        for anchor in getattr(self.manifest, "anchor_pois", ()):
            if not anchor.id:
                continue
            if anchor.id.startswith("uml:") and anchor.id[4:] not in uml_ids:
                report.add_warning(
                    "anchor_in_uml",
                    f"anchor id {anchor.id!r} not found in UML CSV — "
                    "pipeline will still try discovery registry first",
                    str(uml_files[-1]),
                )

    def _validate_objective_mode_requires_spatial_methods(
        self, spatial_methods_dir: Path, report: ValidationReport
    ) -> None:
        mode = getattr(self.manifest, "objective_mode", "asset_first") if self.manifest else "asset_first"
        if mode == "asset_first":
            return
        if not spatial_methods_dir.exists():
            report.add_warning(
                "spatial_methods_dir_for_objective",
                f"objective_mode={mode!r} but spatial_methods/ is missing — "
                "spatial-methods features will fall back to category priors",
                str(spatial_methods_dir),
            )

    # ── Helpers ────────────────────────────────────────────────────────

    def _within_any_anchor_bbox(self, lat: float, lon: float, manifest: Any) -> bool:
        import math

        radius_km = float(getattr(manifest, "anchor_radius_km", 100)) + self.UML_BBOX_BUFFER_KM
        for anchor in manifest.anchor_pois:
            d = self._haversine_km(lat, lon, anchor.lat, anchor.lon)
            if d <= radius_km:
                return True
        return False

    @staticmethod
    def _haversine_km(lat_a: float, lon_a: float, lat_b: float, lon_b: float) -> float:
        import math

        r = 6371.0088
        d_lat = math.radians(lat_b - lat_a)
        d_lon = math.radians(lon_b - lon_a)
        a = (
            math.sin(d_lat / 2) ** 2
            + math.cos(math.radians(lat_a)) * math.cos(math.radians(lat_b))
            * math.sin(d_lon / 2) ** 2
        )
        return 2 * r * math.asin(math.sqrt(a))


# ── CLI ─────────────────────────────────────────────────────────────────────

def main(argv: list[str] | None = None) -> int:
    import argparse
    import json

    parser = argparse.ArgumentParser(
        description="Pre-flight validator for data/00_client_inputs/."
    )
    parser.add_argument(
        "--deployment-manifest",
        default=None,
        help="Optional deployment manifest YAML; enables bbox/anchor checks.",
    )
    parser.add_argument(
        "--root", default=None, help="Override data/00_client_inputs/ root."
    )
    parser.add_argument(
        "--strict", action="store_true",
        help="Exit non-zero on any error (default: warnings are OK).",
    )
    parser.add_argument(
        "--json", action="store_true", help="Emit report as JSON."
    )
    args = parser.parse_args(argv)

    manifest = None
    if args.deployment_manifest:
        from src.config.deployment_manifest import load_manifest
        manifest = load_manifest(args.deployment_manifest)

    validator = ClientInputValidator(
        deployment_manifest=manifest,
        root_dir=Path(args.root) if args.root else None,
    )
    report = validator.validate()
    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        if report.is_valid and not report.warnings:
            print("✓ all checks green ({} files inspected)".format(report.files_checked))
        else:
            for issue in report.issues:
                print(str(issue))
            print(
                f"\n— {len(report.errors)} error(s), {len(report.warnings)} warning(s); "
                f"{report.files_checked} files inspected"
            )
    return 0 if report.is_valid or not args.strict else 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

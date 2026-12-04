"""W16 — Excel ground-truth parser (interface stub).

Per the operator's decision at the planning phase: this iteration ships only
the parser INTERFACE + the sheet-map schema. The implementation lands
once the operator provides the BC001 Excel workbook.

When the implementation is unblocked:

1. Add ``openpyxl >= 3.1`` to ``requirements.txt``.
2. Implement :class:`ExcelGroundTruthParser.extract` against the
   sheet-map JSON at ``config/excel_ground_truth_sheet_map.schema.json``.
3. Implement :class:`CrossValidationReport.diff_vs_pipeline` to emit
   the per-KPI delta report (pass/fail at the configured tolerance).
4. Wire ``--ground-truth-excel <path>`` in
   :mod:`src.pipeline_orchestrator` so every run emits a
   ``dcf_excel_diff.json`` artefact under
   ``<run_dir>/03_processed/``.

Today the CLI flag accepts a path but emits a clear "not yet wired"
warning rather than crashing — see :func:`ground_truth_status`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


GROUND_TRUTH_STATUS_NOT_AVAILABLE = (
    "Excel parity not yet wired — provide the BC001 workbook and re-enable "
    "in src/business_case/excel_ground_truth.py."
)


@dataclass(frozen=True)
class GroundTruthBundle:
    """All values extracted from one Excel workbook for cross-validation."""

    capex_eur: float | None = None
    annual_revenue_year_3_eur: float | None = None
    annual_opex_year_3_eur: float | None = None
    irr_pct: float | None = None
    npv_eur: float | None = None
    wacc_pct: float | None = None
    debt_equity_ratio: float | None = None
    cost_of_debt_pct: float | None = None
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class CrossValidationDiff:
    """One row of the side-by-side diff report."""

    kpi: str
    pipeline_value: float | None
    excel_value: float | None
    delta_abs: float | None
    delta_pct: float | None
    within_tolerance: bool
    tolerance_pct: float


@dataclass(frozen=True)
class CrossValidationReport:
    workbook_path: str
    pipeline_dcf_path: str
    tolerance_pct: float
    rows: tuple[CrossValidationDiff, ...] = ()
    all_within_tolerance: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": "1.0.0",
            "workbook_path": self.workbook_path,
            "pipeline_dcf_path": self.pipeline_dcf_path,
            "tolerance_pct": self.tolerance_pct,
            "all_within_tolerance": self.all_within_tolerance,
            "rows": [r.__dict__ for r in self.rows],
        }


class ExcelGroundTruthParser:
    """Interface stub for the BC001 workbook parser.

    Args:
        workbook_path: filesystem path to the .xlsx file.
        sheet_map: dict mapping logical KPI names (e.g. ``annual_revenue_year_3``)
            to ``(sheet_name, a1_cell)``. Defaults to
            :func:`default_sheet_map_path` if not supplied.
    """

    def __init__(
        self,
        workbook_path: str | Path,
        sheet_map: dict[str, tuple[str, str]] | None = None,
    ):
        self.workbook_path = Path(workbook_path)
        self.sheet_map = sheet_map or {}

    def extract(self) -> GroundTruthBundle:
        """Read the workbook and return a typed bundle of KPIs.

        Raises:
            NotImplementedError: until the operator provides the workbook.
        """
        raise NotImplementedError(
            GROUND_TRUTH_STATUS_NOT_AVAILABLE
            + f" (would have read: {self.workbook_path})"
        )


class CrossValidator:
    """Compares a pipeline ``dcf_analysis.json`` against an Excel ground-truth bundle."""

    DEFAULT_TOLERANCE_PCT = 0.05  # 5 %

    def diff_vs_pipeline(
        self,
        ground_truth: GroundTruthBundle,
        pipeline_dcf: dict[str, Any],
        *,
        tolerance_pct: float = DEFAULT_TOLERANCE_PCT,
    ) -> CrossValidationReport:
        raise NotImplementedError(GROUND_TRUTH_STATUS_NOT_AVAILABLE)


# ── CLI integration helper ─────────────────────────────────────────────────


def ground_truth_status(workbook_path: str | None) -> dict[str, Any]:
    """Return a status dict the orchestrator can write into the run
    manifest when ``--ground-truth-excel`` is provided.

    Today this always reports ``not_yet_wired``; when the implementation
    lands, it will report ``ok`` (with the diff filename) or ``error``.
    """
    return {
        "schema_version": "1.0.0",
        "status": "not_yet_wired",
        "requested_workbook": str(workbook_path) if workbook_path else None,
        "message": GROUND_TRUTH_STATUS_NOT_AVAILABLE,
    }

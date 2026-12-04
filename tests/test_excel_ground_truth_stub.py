"""W16 — Excel ground-truth parser interface stub tests."""
from __future__ import annotations

import pytest

from src.business_case.excel_ground_truth import (
    CrossValidator,
    ExcelGroundTruthParser,
    GROUND_TRUTH_STATUS_NOT_AVAILABLE,
    GroundTruthBundle,
    ground_truth_status,
)


def test_parser_raises_not_implemented_until_workbook_provided(tmp_path):
    parser = ExcelGroundTruthParser(tmp_path / "BC001_anywhere.xlsx")
    with pytest.raises(NotImplementedError, match="not yet wired"):
        parser.extract()


def test_cross_validator_raises_not_implemented():
    cv = CrossValidator()
    with pytest.raises(NotImplementedError, match="not yet wired"):
        cv.diff_vs_pipeline(GroundTruthBundle(), {})


def test_ground_truth_status_reports_not_wired():
    s = ground_truth_status("/tmp/somefile.xlsx")
    assert s["status"] == "not_yet_wired"
    assert s["requested_workbook"] == "/tmp/somefile.xlsx"


def test_ground_truth_status_handles_missing_path():
    s = ground_truth_status(None)
    assert s["requested_workbook"] is None
    assert "not yet wired" in s["message"]


def test_bundle_dataclass_defaults_to_none():
    b = GroundTruthBundle()
    assert b.capex_eur is None
    assert b.irr_pct is None
    assert b.extra == {}


def test_sheet_map_schema_exists():
    from pathlib import Path
    p = Path("config/schemas/excel_ground_truth_sheet_map.schema.json")
    assert p.exists()
    import json
    schema = json.loads(p.read_text(encoding="utf-8"))
    assert schema["title"] == "Excel ground-truth sheet map"
    assert "kpis" in schema["properties"]

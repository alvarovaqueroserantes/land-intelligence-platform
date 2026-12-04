"""W4 — Client input validator (pre-flight)."""
from __future__ import annotations

import textwrap
from pathlib import Path

import pytest

from src.agentic_layer.services.input_validator import (
    ClientInputValidator,
    ValidationReport,
)
from src.config.deployment_manifest import load_manifest


# ── Fixtures ────────────────────────────────────────────────────────────────

@pytest.fixture
def good_inputs(tmp_path: Path) -> Path:
    """Build a complete, valid client-inputs tree under tmp_path."""
    root = tmp_path / "00_client_inputs"
    for sub in ("assets", "land_valuation", "infrastructure_catalysts", "spatial_methods"):
        (root / sub).mkdir(parents=True)
    (root / "assets" / "0c. UML-Jan-2026.csv").write_text(
        textwrap.dedent(
            """\
            source_id,name,lat,lon,volume_gdv,category
            uml:001,Test Mill A,1.81,20.5,10,industrial_land
            uml:002,Test Mill B,1.99,103.10,8,industrial_land
            uml:003,Test Mill C,2.49,20.51192,12,industrial_land
            uml:004,Test Farm D,1.39,19.98965,3,residential_land
            """
        ),
        encoding="utf-8",
    )
    (root / "land_valuation" / "0b. Upgrading BC001 rev4 Financial_inputs.csv").write_text(
        "key,value\nelectricity_price_eur_mwh,175\n", encoding="utf-8"
    )
    return root


@pytest.fixture
def good_manifest(tmp_path: Path) -> object:
    return load_manifest("config/deployments/region_a.yaml")


# ── Happy path ──────────────────────────────────────────────────────────────

def test_validator_passes_complete_inputs(good_inputs, good_manifest):
    rv = ClientInputValidator(deployment_manifest=good_manifest, root_dir=good_inputs).validate()
    assert isinstance(rv, ValidationReport)
    assert rv.is_valid, [str(i) for i in rv.issues]
    assert rv.files_checked >= 1


def test_validator_files_checked_counts_uml_and_pricing(good_inputs, good_manifest):
    rv = ClientInputValidator(deployment_manifest=good_manifest, root_dir=good_inputs).validate()
    assert rv.files_checked >= 2  # UML + pricing


# ── Failure modes ───────────────────────────────────────────────────────────

def test_missing_root_is_error(tmp_path):
    rv = ClientInputValidator(root_dir=tmp_path / "missing").validate()
    assert not rv.is_valid
    assert any(i.rule == "root_exists" for i in rv.errors)


def test_missing_assets_subdir(tmp_path, good_manifest):
    root = tmp_path / "00_client_inputs"
    (root / "land_valuation").mkdir(parents=True)
    rv = ClientInputValidator(deployment_manifest=good_manifest, root_dir=root).validate()
    assert any(i.rule == "subdir_present" and "assets" in i.message for i in rv.errors)


def test_uml_missing_required_column(tmp_path, good_manifest):
    root = tmp_path / "00_client_inputs"
    (root / "assets").mkdir(parents=True)
    (root / "land_valuation").mkdir(parents=True)
    (root / "assets" / "0c. UML.csv").write_text(
        "source_id,lat,lon\nA,1.0,2.0\n", encoding="utf-8"
    )
    rv = ClientInputValidator(deployment_manifest=good_manifest, root_dir=root).validate()
    assert any(i.rule == "uml_columns" for i in rv.errors)


def test_uml_low_lat_density(tmp_path, good_manifest):
    root = tmp_path / "00_client_inputs"
    (root / "assets").mkdir(parents=True)
    (root / "land_valuation").mkdir(parents=True)
    (root / "assets" / "0c. UML.csv").write_text(
        "source_id,name,lat,lon\nA,Mill,1.0,2.0\nB,Mill,,3.0\nC,Mill,,4.0\n",
        encoding="utf-8",
    )
    rv = ClientInputValidator(deployment_manifest=good_manifest, root_dir=root).validate()
    assert any(i.rule == "uml_lat_density" for i in rv.errors)


def test_bbox_warning_when_uml_far_from_anchors(tmp_path, good_manifest):
    root = tmp_path / "00_client_inputs"
    (root / "assets").mkdir(parents=True)
    (root / "land_valuation").mkdir(parents=True)
    (root / "assets" / "0c. UML.csv").write_text(
        # Coordinates way outside Region A anchors
        "source_id,name,lat,lon\nA,Mill,52.0,5.0\n",
        encoding="utf-8",
    )
    rv = ClientInputValidator(deployment_manifest=good_manifest, root_dir=root).validate()
    assert rv.is_valid  # bbox issues are warnings
    assert any(i.rule == "uml_bbox" for i in rv.warnings)


# ── CLI ─────────────────────────────────────────────────────────────────────

def test_cli_runs_on_real_inputs():
    """Smoke test: the validator should run cleanly against the repo's own
    data/00_client_inputs/ tree. Warnings allowed; we only assert no crash."""
    from src.agentic_layer.services.input_validator import main
    exit_code = main(["--deployment-manifest", "config/deployments/region_a.yaml"])
    assert exit_code == 0  # default mode tolerates warnings

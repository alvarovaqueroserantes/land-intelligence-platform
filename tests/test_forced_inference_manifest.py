"""P2 — Forced-inference manifest + report-generator wiring tests."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


MANIFEST_PATH = ROOT / "config" / "deployments" / "region_a_forced_inference.yaml"
RUNNER_PATH = ROOT / "scripts" / "run_forced_inference_region_a.sh"
REPORT_SCRIPT = ROOT / "scripts" / "build_forced_inference_report.py"


def _load_report_module():
    """Import the report-generator script with sys.modules registration
    so dataclasses inside it can resolve their __module__."""
    name = "build_forced_inference_report"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, REPORT_SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)   # type: ignore[union-attr]
    return mod


# ── Manifest contract ──────────────────────────────────────────────────────


def _manifest() -> dict:
    return yaml.safe_load(MANIFEST_PATH.read_text(encoding="utf-8"))


def test_manifest_exists():
    assert MANIFEST_PATH.exists()


def test_manifest_has_hard_zero_constrained_classes():
    """P2 core invariant — the forced-inference manifest must cap
    agricultural_land and mixed_development_land to exactly zero."""
    m = _manifest()
    quotas = m["discovery"]["per_category_quotas"]
    assert quotas["agricultural_land"] == 0, "agricultural_land must be HARD ZERO in forced-inference manifest"
    assert quotas["mixed_development_land"] == 0, "mixed_development_land must be HARD ZERO in forced-inference manifest"


def test_manifest_redistributes_slots_to_core_classes():
    """The agricultural_land+mixed_development_land slots from region_a.yaml must
    redistribute into the 4 core buildable classes, not vanish."""
    m = _manifest()
    quotas = m["discovery"]["per_category_quotas"]
    core_total = sum(
        quotas[c]
        for c in ("industrial_land", "residential_land", "commercial_land", "transit_oriented_land")
    )
    # region_a.yaml's core-class sum is 150 (60+40+30+20). Forced-inference must
    # increase that to absorb the redistributed constrained-class slots.
    assert core_total > 150, (
        f"Core-class quotas should redistribute slots; got {core_total}"
    )


def test_manifest_uses_strict_quota_strategy():
    """`strict` ensures agricultural_land=0 stays 0 — fill_down would silently redistribute."""
    m = _manifest()
    assert m["discovery"]["quota_strategy"] == "strict"


def test_manifest_preserves_example_site_anchor():
    m = _manifest()
    primary = next(p for p in m["anchor_pois"] if p.get("priority") == 1)
    assert primary["lat"] == pytest.approx(10.02976, abs=1e-4)
    assert primary["lon"] == pytest.approx(20.85758, abs=1e-4)
    assert "Example Site" in primary["label"]


def test_manifest_anchor_radius_is_100_km():
    m = _manifest()
    assert m["anchor_radius_km"] == 100


def test_manifest_enables_all_six_specialist_categories():
    """Even though agricultural_land + mixed_development_land have quota=0, they
    still need to be in `categories_enabled` so the discovery agent surfaces
    them and the approval gate sees them to reject — that's the visible audit
    trail that proves the cap was applied."""
    m = _manifest()
    cats_enabled = set(m["discovery"]["categories_enabled"])
    required = {"industrial_land", "residential_land", "commercial_land",
                "agricultural_land", "mixed_development_land", "transit_oriented_land"}
    assert required <= cats_enabled


def test_manifest_validates_against_deployment_schema():
    """Light schema check — load the manifest via the deployment loader."""
    from src.config.deployment_manifest import load_manifest  # noqa: PLC0415
    m = load_manifest(MANIFEST_PATH)
    assert m.region_id == "region_a_forced_inference"
    assert m.discovery.per_category_quotas["agricultural_land"] == 0
    assert m.discovery.per_category_quotas["mixed_development_land"] == 0


# ── Runner script ──────────────────────────────────────────────────────────


def test_runner_script_exists_and_is_executable():
    assert RUNNER_PATH.exists()
    assert RUNNER_PATH.stat().st_mode & 0o111, "runner must be executable"


def test_runner_script_references_forced_inference_manifest():
    """The runner must point at the new manifest, not region_a.yaml."""
    body = RUNNER_PATH.read_text(encoding="utf-8")
    assert "region_a_forced_inference.yaml" in body
    assert "scripts/build_forced_inference_report.py" in body


# ── Report generator wiring ────────────────────────────────────────────────


def test_report_generator_exists():
    assert REPORT_SCRIPT.exists()


def test_report_generator_simulate_hard_zero_quota():
    """The simulator stamps agricultural_land + mixed_development_land rows as quota_exceeded."""
    mod = _load_report_module()

    candidates = [
        {"optimizer_category": "agricultural_land", "approval_state": "approved"},
        {"optimizer_category": "mixed_development_land", "approval_state": "approved"},
        {"optimizer_category": "industrial_land", "approval_state": "approved"},
    ]
    out = mod._simulate_hard_zero_quota(candidates)
    assert out[0]["approval_state"] == "rejected"
    assert "quota_exceeded" in out[0]["rejection_reason"]
    assert out[1]["approval_state"] == "rejected"
    # Core-class row passes through unchanged.
    assert out[2]["approval_state"] == "approved"


def test_report_generator_stats_from_candidates():
    mod = _load_report_module()

    candidates = [
        {"optimizer_category": "agricultural_land", "approval_state": "rejected",
         "rejection_reason": "quota_exceeded", "valuation_tier": "scaled_estimate"},
        {"optimizer_category": "industrial_land", "approval_state": "approved",
         "valuation_tier": "satellite_size_proxy"},
        {"optimizer_category": "industrial_land", "approval_state": "approved",
         "valuation_tier": "public_registry_lookup"},
    ]
    stats = mod._stats_from_candidates(candidates)
    assert stats["agricultural_land"].approved == 0
    assert stats["agricultural_land"].rejected == 1
    assert stats["industrial_land"].approved == 2
    assert stats["industrial_land"].rejected == 0
    assert "satellite_size_proxy" in stats["industrial_land"].approved_tiers


def test_report_generator_acceptance_checks_pass_when_criteria_met():
    mod = _load_report_module()

    PerCategoryStats = mod.PerCategoryStats
    per_cat = {
        "agricultural_land": PerCategoryStats(approved=0, rejected=10, total=10,
                                  rejection_reasons={"quota_exceeded": 10},
                                  approved_tiers={}),
        "mixed_development_land": PerCategoryStats(approved=0, rejected=5, total=5,
                                     rejection_reasons={"quota_exceeded": 5},
                                     approved_tiers={}),
        "industrial_land": PerCategoryStats(approved=2, rejected=0, total=2,
                                        rejection_reasons={},
                                        approved_tiers={"satellite_size_proxy": 2}),
        "residential_land": PerCategoryStats(approved=1, rejected=0, total=1,
                                               rejection_reasons={},
                                               approved_tiers={"public_registry_lookup": 1}),
        "commercial_land": PerCategoryStats(approved=1, rejected=0, total=1,
                                             rejection_reasons={},
                                             approved_tiers={"web_evidence_cited": 1}),
        "transit_oriented_land": PerCategoryStats(approved=1, rejected=0, total=1,
                                          rejection_reasons={},
                                          approved_tiers={"scaled_estimate": 1}),
    }
    checks = mod._build_acceptance_checks(per_cat)
    assert all(c.passed for c in checks)


def test_report_generator_acceptance_fails_when_core_classes_empty():
    mod = _load_report_module()
    PerCategoryStats = mod.PerCategoryStats

    per_cat = {
        "agricultural_land": PerCategoryStats(approved=0, rejected=200, total=200,
                                  rejection_reasons={"quota_exceeded": 200},
                                  approved_tiers={}),
        "mixed_development_land": PerCategoryStats(approved=0, rejected=33, total=33,
                                     rejection_reasons={"quota_exceeded": 33},
                                     approved_tiers={}),
        # No core-class rows — preview-mode failure case
    }
    checks = mod._build_acceptance_checks(per_cat)
    # First two pass (agricultural_land=0, mixed_development_land=0); third fails (no core-class candidates).
    assert checks[0].passed
    assert checks[1].passed
    assert not checks[2].passed

"""TD-004 — assertions that Region A-CountryC platform-identity hardcoding
has been replaced with configurable defaults / backend-supplied metadata.

Scope:
  • `BORDER_LATITUDE` is configurable via `REOS_BORDER_LATITUDE` and
    defaults to None (friction off for non-SG/MY deployments).
  • `build_site_dashboard_response` emits `scenarioId`/`cityName`/`citySlug`
    so the frontend adapter does not hardcode them.
  • The frontend adapter file no longer contains the literal Region A-CountryC
    strings as the only source of those fields (they appear only as
    documented fallbacks).
"""
from __future__ import annotations

import importlib
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# Border friction is now optional
# ---------------------------------------------------------------------------


def test_border_latitude_defaults_to_none(monkeypatch: pytest.MonkeyPatch) -> None:
    """No env var set → friction is OFF (latitude is None)."""
    monkeypatch.delenv("REOS_BORDER_LATITUDE", raising=False)
    import src.config.settings as settings_module
    importlib.reload(settings_module)
    try:
        assert settings_module.config.Hyperparameters.BORDER_LATITUDE is None
    finally:
        # Reload again with empty env to leave a clean state for sibling tests.
        importlib.reload(settings_module)


def test_border_latitude_honors_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Setting `REOS_BORDER_LATITUDE=1.465` recovers the original SG/MY behavior."""
    monkeypatch.setenv("REOS_BORDER_LATITUDE", "1.465")
    import src.config.settings as settings_module
    importlib.reload(settings_module)
    try:
        assert settings_module.config.Hyperparameters.BORDER_LATITUDE == 1.465
    finally:
        monkeypatch.delenv("REOS_BORDER_LATITUDE", raising=False)
        importlib.reload(settings_module)


def test_border_friction_multiplier_honors_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("REOS_BORDER_FRICTION_MULTIPLIER", "3.0")
    import src.config.settings as settings_module
    importlib.reload(settings_module)
    try:
        assert settings_module.config.Hyperparameters.BORDER_FRICTION_MULTIPLIER == 3.0
    finally:
        monkeypatch.delenv("REOS_BORDER_FRICTION_MULTIPLIER", raising=False)
        importlib.reload(settings_module)


# ---------------------------------------------------------------------------
# Backend response carries scenario identity (no frontend hardcode required)
# ---------------------------------------------------------------------------


def test_build_site_dashboard_response_emits_scenario_identity() -> None:
    """The dashboard response must include `scenarioId`, `cityName`, `citySlug`
    so the frontend adapter never has to hardcode them."""
    from src.api.site_service import build_site_dashboard_response

    bundle: dict = {
        "run_ref": "20260514T100000Z",
        "run_manifest": {"scenario_id": "reference_single_site_poc"},
        "run_status": {"workflow_state": "completed"},
    }
    response = build_site_dashboard_response(bundle)

    assert "scenarioId" in response
    assert "cityName" in response
    assert "citySlug" in response
    # Identity matches the registered scenario, not a hardcoded literal.
    assert response["scenarioId"] == "reference_single_site_poc"
    assert isinstance(response["cityName"], str) and response["cityName"]
    assert isinstance(response["citySlug"], str) and response["citySlug"]


def test_build_site_dashboard_response_unknown_scenario_falls_back() -> None:
    """An unknown scenario id resolves to the default scenario, not a crash."""
    from src.api.site_service import build_site_dashboard_response

    bundle: dict = {
        "run_ref": "20260514T100001Z",
        "run_manifest": {"scenario_id": "nonexistent-scenario-xyz"},
        "run_status": {},
    }
    response = build_site_dashboard_response(bundle)
    # The registry returns the default scenario definition on miss.
    assert isinstance(response["scenarioId"], str)
    assert isinstance(response["cityName"], str)


# ---------------------------------------------------------------------------
# Frontend adapter no longer hardcodes Region A-CountryC as the only source
# ---------------------------------------------------------------------------

# Obsolete wiring locks removed: test_frontend_adapter_consumes_backend_scenario_identity
# and test_frontend_dashboard_response_interface_exposes_scenario_fields guarded the
# frontend module frontend/src/lib/siteDashboardAdapter.ts removed in the /swarm cockpit
# rebrand (commit 09654e10). The backend half of TD-004 (scenario identity in
# build_site_dashboard_response) is still covered by the tests above.

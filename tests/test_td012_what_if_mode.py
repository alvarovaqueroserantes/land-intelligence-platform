"""TD-012 — what-if mode flag + optional full-rerun queue tests.

Three flavours of coverage:

  1. ``simulate_site_what_if`` always emits ``simulationMode =
     "deterministic_partial"`` plus the human-readable ``modeNotes``
     describing what the routine does and does NOT do.
  2. The orchestration flag (``fullRerun`` / ``full_rerun``) is stripped
     before the deltas are merged — it must never leak into the impact
     calculation.
  3. The FastAPI route swaps to ``queued_full_rerun`` mode when the
     request asks for it, enqueues a ``pipeline`` ``RunJob`` parented at
     the source run_ref, propagates deltas to the job payload, and
     returns the queued job (events list, idempotency key).
"""
from __future__ import annotations

from typing import Any

import pytest

from src.api.site_service import simulate_site_what_if


# ---------------------------------------------------------------------------
# `simulationMode` on the deterministic path
# ---------------------------------------------------------------------------


def _dashboard_skeleton() -> dict[str, Any]:
    return {
        "businessCase": {
            "summary": {
                "npv_eur": 12_000_000,
                "irr_pct": 18.0,
                "payback_years": 6.5,
            },
            "pricingContext": {
                "electricity_price_eur_mwh": 180.0,
                "co2_price_eur_ton": 90.0,
            },
        },
        "optimizer": {"financialProjection": {"post_tax_roi_pct": 18.0}},
        "tribunal": {"recommendation": "CONDITIONAL"},
    }


def test_simulation_mode_is_deterministic_partial() -> None:
    out = simulate_site_what_if(_dashboard_skeleton(), {})
    assert out["simulationMode"] == "deterministic_partial"


def test_mode_notes_describe_the_partial_nature() -> None:
    out = simulate_site_what_if(_dashboard_skeleton(), {})
    notes = out["modeNotes"]
    assert "Monte Carlo" in notes
    assert "ALNS" in notes
    assert "LandIntel" in notes
    # Operators need to find the escape hatch — the notes must point
    # them at `fullRerun=true`.
    assert "fullRerun" in notes


def test_full_rerun_flag_is_stripped_from_deltas() -> None:
    """The orchestration flag must not bleed into the impact maths."""
    out_with_flag = simulate_site_what_if(
        _dashboard_skeleton(),
        {"servicing_cost_delta_eur_sqm": 5.0, "fullRerun": True},
    )
    out_without_flag = simulate_site_what_if(
        _dashboard_skeleton(),
        {"servicing_cost_delta_eur_sqm": 5.0},
    )
    # Same deltas, same KPIs — the flag is a HTTP-layer concern.
    assert out_with_flag["kpis"]["npvEur"] == out_without_flag["kpis"]["npvEur"]
    assert out_with_flag["kpis"]["irrPct"] == out_without_flag["kpis"]["irrPct"]
    assert "fullRerun" not in out_with_flag["scenarioInput"]


def test_python_snake_case_flag_is_also_stripped() -> None:
    """Pydantic emits camelCase by default but some callers may pass
    snake_case — both forms must be excluded from the deltas."""
    out = simulate_site_what_if(
        _dashboard_skeleton(),
        {"capex_delta_pct": -10.0, "full_rerun": True},
    )
    assert "full_rerun" not in out["scenarioInput"]
    assert "fullRerun" not in out["scenarioInput"]
    assert out["scenarioInput"]["capex_delta_pct"] == -10.0


# ---------------------------------------------------------------------------
# Route behaviour (uses TestClient against the real FastAPI app)
# ---------------------------------------------------------------------------


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch):
    from fastapi.testclient import TestClient

    from src.api import app as app_module

    # Stub the dashboard loader so the route doesn't read from disk.
    def _fake_get_dashboard_raw(*_args, **_kwargs):
        return {
            "run_ref": "20260514T100000Z",
            "city_name": "Test City",
            "city_slug": "test_city",
            "master_plan": {"financial_projection": {}},
            "business_case_projection": {},
            "sensitivity_pareto": {},
            "topological_insights": {},
            "investment_verdict": {},
            "run_status": {},
            "run_manifest": {"scenario_id": "reference_single_site_poc"},
        }

    monkeypatch.setattr(app_module, "get_dashboard_raw", _fake_get_dashboard_raw)

    # Capture submitted jobs from the JOB_BUS without touching the
    # real LocalJsonJobBus on-disk state.
    submitted: list[Any] = []

    class _StubBus:
        def submit(self, job):
            job.status = "queued"
            submitted.append(job)
            return job

        def events(self, job_id):
            return [{"eventType": "queued", "jobId": job_id}]

    monkeypatch.setattr(app_module, "JOB_BUS", _StubBus())
    yield TestClient(app_module.app), submitted


def test_default_request_returns_deterministic_partial(client) -> None:
    test_client, submitted = client
    response = test_client.post(
        "/api/v1/site/runs/20260514T100000Z/what-if",
        json={"servicing_cost_delta_eur_sqm": 3.0},
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["simulationMode"] == "deterministic_partial"
    assert submitted == []  # no job queued on the default path


def test_full_rerun_request_queues_pipeline_job(client) -> None:
    test_client, submitted = client
    response = test_client.post(
        "/api/v1/site/runs/20260514T100000Z/what-if",
        json={
            "servicing_cost_delta_eur_sqm": 5.0,
            "capex_delta_pct": -8.0,
            "fullRerun": True,
        },
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["simulationMode"] == "queued_full_rerun"
    assert len(submitted) == 1
    job = submitted[0]
    assert job.job_type == "pipeline"
    assert job.source_run_ref == "20260514T100000Z"
    overrides = job.payload["providerOverrides"]
    assert overrides["what_if_source_run_ref"] == "20260514T100000Z"
    assert overrides["what_if_overrides"]["servicing_cost_delta_eur_sqm"] == 5.0
    assert overrides["what_if_overrides"]["capex_delta_pct"] == -8.0


def test_full_rerun_response_includes_queued_job_payload(client) -> None:
    test_client, submitted = client
    response = test_client.post(
        "/api/v1/site/runs/20260514T100000Z/what-if",
        json={"fullRerun": True},
    )
    payload = response.json()
    assert "job" in payload
    assert payload["job"]["jobType"] == "pipeline"
    assert "events" in payload
    assert payload["events"][0]["eventType"] == "queued"
    assert "Poll" in payload["modeNotes"]  # actionable next step in the notes


def test_full_rerun_propagates_idempotency_key(client) -> None:
    test_client, submitted = client
    test_client.post(
        "/api/v1/site/runs/20260514T100000Z/what-if",
        json={"fullRerun": True},
    )
    assert submitted[0].idempotency_key == "what_if_full_rerun:20260514T100000Z"


def test_full_rerun_propagates_prompt_deltas(client) -> None:
    test_client, submitted = client
    test_client.post(
        "/api/v1/site/runs/20260514T100000Z/what-if",
        json={"prompt": "What if we drop CAPEX by 15%?", "fullRerun": True},
    )
    overrides = submitted[0].payload["providerOverrides"]["what_if_overrides"]
    assert overrides.get("capex_delta_pct") == 15.0

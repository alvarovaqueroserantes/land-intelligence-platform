"""The diff's per-row valuation delta is computed server-side by the deterministic
``LandValuationSpecialist`` — never an LLM. It is reproducible and matches a
direct specialist call ("no AI calculates money")."""
from __future__ import annotations

from pathlib import Path

from src.agentic_layer.changeset import ChangeOp, ChangeSet, ChangeSetEngine
from src.agentic_layer.changeset.valuation import compute_valuation_delta
from src.agentic_layer.services.kg_store import KGStore
from src.agentic_layer.specialists.land_valuation_specialist import LandValuationSpecialist


def test_valuation_delta_is_present_and_directional(
    isolated_runtime: Path, kg_store: KGStore, seeded_entity_id: str
) -> None:
    engine = ChangeSetEngine(kg_store=kg_store)
    cs = ChangeSet(
        ops=(
            ChangeOp(verb="update", entity="kg_entity", target_id=seeded_entity_id,
                     args={"price_per_sqm": 800.0}, summary="double the price"),
        ),
        run_ref="r",
    )
    result = engine.dry_run(cs)
    assert result.ok and result.diff is not None
    valuation = result.diff.rows[0].valuation
    assert valuation is not None
    # 400 → 800 /m² doubles GDV on the same area (deterministic).
    assert valuation["gdvBefore"] is not None and valuation["gdvAfter"] is not None
    assert valuation["gdvAfter"] > valuation["gdvBefore"]


def test_valuation_delta_matches_direct_specialist_call() -> None:
    """The engine's number is exactly the specialist's number — no separate math."""
    before = {"country_iso2": "MY", "asset_class": "industrial_land", "area_sqm": 10_000.0, "price_per_sqm": 400.0}
    after = {**before, "price_per_sqm": 800.0}

    delta = compute_valuation_delta("kg_entity", before, after)
    assert delta is not None

    specialist = LandValuationSpecialist("industrial_land")
    expected_before = specialist.estimate_land_value(before)
    expected_after = specialist.estimate_land_value(after)

    assert delta["gdvBefore"] == expected_before.estimated_gdv
    assert delta["gdvAfter"] == expected_after.estimated_gdv
    assert delta["investmentScoreBefore"] == expected_before.inputs.get("investment_score")
    assert delta["investmentScoreAfter"] == expected_after.inputs.get("investment_score")


def test_valuation_delta_is_deterministic() -> None:
    before = {"country_iso2": "MY", "asset_class": "industrial_land", "area_sqm": 5_000.0, "price_per_sqm": 300.0}
    after = {**before, "area_sqm": 8_000.0}
    first = compute_valuation_delta("candidate", before, after)
    second = compute_valuation_delta("candidate", before, after)
    assert first == second


def test_valuation_delta_none_for_non_valuable_entity() -> None:
    assert compute_valuation_delta("kg_edge", {"a": 1}, {"a": 2}) is None

"""Step 13 — Tribunal label generator tests (Roadmap 2.1).

Covers:

  1. Verdict → (reward, confidence) mapping matches the documented band
  2. Confidence modifiers: consensus bonus, critical-flag bonus,
     unresolved-violation penalty, clamp
  3. `_derive_label_id` is deterministic across repeated calls
  4. `generate_labels_for_state` emits one label per field-ops task;
     falls back to a scenario-level label when the task list is empty
  5. `append_labels` is idempotent — same input twice → file is not
     duplicated; row count stays stable
  6. `iter_node_labels` round-trips through the NDJSON correctly
  7. `label_count` matches the row count
  8. `capture_labels_from_run_state` returns telemetry useable as
     synthesizer output
  9. `collect_tribunal_verdict_labels` coerces NDJSON to `FeedbackLabel`
 10. `resolve_labels_path` honours overrides and the env var
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.agentic_layer.services.tribunal_label_generator import (
    NodeLabel,
    _VERDICT_TO_LABEL,
    _confidence_with_modifiers,
    _derive_label_id,
    _label_type_for_verdict,
    append_labels,
    capture_labels_from_run_state,
    generate_labels_for_state,
    iter_node_labels,
    label_count,
    resolve_labels_path,
)


# ── Constants / mapping ────────────────────────────────────────────────────


def test_verdict_to_label_mapping_documented_values():
    """Locked-in reward × confidence triples for the three verdict tiers."""
    assert _VERDICT_TO_LABEL["PROCEED"] == (0.80, 0.75)
    assert _VERDICT_TO_LABEL["CONDITIONAL"] == (0.20, 0.45)
    assert _VERDICT_TO_LABEL["HALT"] == (-0.80, 0.85)


def test_label_type_for_verdict_returns_documented_strings():
    assert _label_type_for_verdict("PROCEED") == "verdict_proceed"
    assert _label_type_for_verdict("CONDITIONAL") == "verdict_conditional"
    assert _label_type_for_verdict("HALT") == "verdict_halt"
    assert _label_type_for_verdict("?") == "verdict_unknown"


# ── _confidence_with_modifiers ────────────────────────────────────────────


def test_confidence_no_modifiers_returns_base():
    out = _confidence_with_modifiers(
        base_confidence=0.45,
        risk_flags=[],
        consensus_reached=False,
        constitutional_unresolved=[],
    )
    assert out == pytest.approx(0.45)


def test_confidence_consensus_bumps_by_010():
    out = _confidence_with_modifiers(
        base_confidence=0.45,
        risk_flags=[],
        consensus_reached=True,
        constitutional_unresolved=[],
    )
    assert out == pytest.approx(0.55)


def test_confidence_critical_negative_flag_bumps_by_005():
    out = _confidence_with_modifiers(
        base_confidence=0.45,
        risk_flags=["P10_ROI_NEGATIVE"],
        consensus_reached=False,
        constitutional_unresolved=[],
    )
    assert out == pytest.approx(0.50)


def test_confidence_unresolved_violation_subtracts_020():
    out = _confidence_with_modifiers(
        base_confidence=0.70,
        risk_flags=[],
        consensus_reached=False,
        constitutional_unresolved=[
            {"rule_id": "TR2_RISK_HALT_UNGROUNDED", "severity": "critical"},
        ],
    )
    assert out == pytest.approx(0.50)


def test_confidence_caps_violation_penalty_at_040():
    out = _confidence_with_modifiers(
        base_confidence=0.90,
        risk_flags=[],
        consensus_reached=False,
        constitutional_unresolved=[
            {"rule_id": "TR1_CFO_MISSING_UNCERTAINTY_CITATION", "severity": "critical"},
            {"rule_id": "TR2_RISK_HALT_UNGROUNDED", "severity": "critical"},
            {"rule_id": "TR3_UNSOURCED_COMPETITOR_CLAIM", "severity": "critical"},
        ],
    )
    # 3 × 0.20 = 0.60; capped at 0.40 → 0.90 - 0.40 = 0.50
    assert out == pytest.approx(0.50)


def test_confidence_clamps_to_05_to_99():
    # Very low base + violation penalty → clamped at 0.05
    assert _confidence_with_modifiers(
        base_confidence=0.05,
        risk_flags=[],
        consensus_reached=False,
        constitutional_unresolved=[{"rule_id": "TR1_CFO_MISSING_UNCERTAINTY_CITATION", "severity": "critical"}],
    ) == 0.05
    # Very high base + bonuses → clamped at 0.99
    assert _confidence_with_modifiers(
        base_confidence=0.95,
        risk_flags=["P10_ROI_NEGATIVE"],
        consensus_reached=True,
        constitutional_unresolved=[],
    ) == pytest.approx(0.99)


def test_confidence_ignores_warning_severity_violations():
    """Only critical-severity violations dock confidence."""
    out = _confidence_with_modifiers(
        base_confidence=0.70,
        risk_flags=[],
        consensus_reached=False,
        constitutional_unresolved=[
            {"rule_id": "TR1_CFO_MISSING_UNCERTAINTY_CITATION", "severity": "warning"},
        ],
    )
    assert out == pytest.approx(0.70)


def test_confidence_ignores_unknown_rule_ids():
    out = _confidence_with_modifiers(
        base_confidence=0.70,
        risk_flags=[],
        consensus_reached=False,
        constitutional_unresolved=[
            {"rule_id": "NOT_A_REAL_RULE", "severity": "critical"},
        ],
    )
    assert out == pytest.approx(0.70)


# ── _derive_label_id ─────────────────────────────────────────────────────


def test_label_id_is_deterministic():
    a = _derive_label_id(run_ref="r1", target="t1", coordinates="2,103", label_type="verdict_proceed")
    b = _derive_label_id(run_ref="r1", target="t1", coordinates="2,103", label_type="verdict_proceed")
    assert a == b
    assert a.startswith("lbl_")


def test_label_id_differs_per_tuple():
    base = _derive_label_id(run_ref="r1", target="t1", coordinates="2,103", label_type="verdict_proceed")
    assert base != _derive_label_id(run_ref="r2", target="t1", coordinates="2,103", label_type="verdict_proceed")
    assert base != _derive_label_id(run_ref="r1", target="t2", coordinates="2,103", label_type="verdict_proceed")
    assert base != _derive_label_id(run_ref="r1", target="t1", coordinates="3,103", label_type="verdict_proceed")
    assert base != _derive_label_id(run_ref="r1", target="t1", coordinates="2,103", label_type="verdict_halt")


# ── generate_labels_for_state ────────────────────────────────────────────


def _state_with_tasks(*, recommendation: str = "CONDITIONAL", tasks: list[dict] | None = None) -> dict:
    return {
        "pipeline_run_ref": "run-A",
        "scenario_city": "CityK",
        "investment_verdict": {
            "recommendation": recommendation,
            "consensus_reached": False,
            "risk_flags": [],
            "field_operations_tasks": tasks or [],
            "constitutional_violations_unresolved": [],
        },
    }


def test_generate_labels_returns_empty_when_no_verdict():
    assert generate_labels_for_state({"pipeline_run_ref": "r1"}) == []
    assert generate_labels_for_state({"pipeline_run_ref": "r1", "investment_verdict": {}}) == []


def test_generate_labels_returns_empty_for_unknown_recommendation():
    state = _state_with_tasks(recommendation="MAYBE")
    assert generate_labels_for_state(state) == []


def test_generate_labels_returns_empty_when_no_run_ref():
    state = _state_with_tasks(tasks=[{"target": "x", "coordinates": "0,0"}])
    state["pipeline_run_ref"] = ""
    assert generate_labels_for_state(state) == []


def test_generate_labels_emits_one_per_task():
    state = _state_with_tasks(
        recommendation="PROCEED",
        tasks=[
            {"target": "Site A", "coordinates": "2.0, 21.07366"},
            {"target": "Site B", "coordinates": "2.5, 103.5"},
        ],
    )
    labels = generate_labels_for_state(state)
    assert len(labels) == 2
    assert {lbl.target for lbl in labels} == {"Site A", "Site B"}
    for lbl in labels:
        assert lbl.reward_signal == pytest.approx(0.80)
        assert lbl.label_type == "verdict_proceed"
        assert lbl.verdict == "PROCEED"
        assert lbl.run_ref == "run-A"


def test_generate_labels_skips_tasks_without_target():
    state = _state_with_tasks(
        recommendation="HALT",
        tasks=[
            {"target": "", "coordinates": "2,103"},
            {"coordinates": "2,103"},  # missing target entirely
            {"target": "Real Site", "coordinates": "2,103"},
        ],
    )
    labels = generate_labels_for_state(state)
    assert len(labels) == 1
    assert labels[0].target == "Real Site"


def test_generate_labels_coerces_unknown_coordinates_to_empty():
    state = _state_with_tasks(
        recommendation="HALT",
        tasks=[{"target": "Site X", "coordinates": "Unknown"}],
    )
    labels = generate_labels_for_state(state)
    assert labels[0].coordinates == ""


def test_generate_labels_falls_back_to_scenario_when_tasks_empty():
    state = _state_with_tasks(recommendation="PROCEED", tasks=[])
    labels = generate_labels_for_state(state)
    assert len(labels) == 1
    assert labels[0].target == "scenario:CityK"
    assert labels[0].coordinates == ""


def test_generate_labels_falls_back_when_all_tasks_invalid():
    """All tasks lack `target` → fall through to scenario-level label."""
    state = _state_with_tasks(
        recommendation="PROCEED",
        tasks=[{"coordinates": "2,103"}, {"target": ""}],
    )
    labels = generate_labels_for_state(state)
    assert len(labels) == 1
    assert labels[0].target.startswith("scenario:")


def test_generate_labels_applies_confidence_modifiers():
    state = {
        "pipeline_run_ref": "run-B",
        "scenario_city": "CityK",
        "investment_verdict": {
            "recommendation": "HALT",
            "consensus_reached": True,
            "risk_flags": ["P10_ROI_NEGATIVE"],
            "field_operations_tasks": [{"target": "X", "coordinates": "0,0"}],
            "constitutional_violations_unresolved": [],
        },
    }
    labels = generate_labels_for_state(state)
    # base 0.85 + consensus 0.10 + critical-flag 0.05 = 1.00 → clamped 0.99
    assert labels[0].confidence == pytest.approx(0.99)


# ── append_labels / iter_node_labels / label_count idempotency ────────────


def test_append_labels_writes_each_label_once(tmp_path):
    path = tmp_path / "labels.ndjson"
    state = _state_with_tasks(
        recommendation="PROCEED",
        tasks=[
            {"target": "Site A", "coordinates": "2,103"},
            {"target": "Site B", "coordinates": "2.1,103.1"},
        ],
    )
    labels = generate_labels_for_state(state)
    result = append_labels(labels, path=path)
    assert result == {"appended": 2, "skipped": 0}
    assert path.exists()
    assert label_count(path) == 2


def test_append_labels_is_idempotent(tmp_path):
    path = tmp_path / "labels.ndjson"
    labels = generate_labels_for_state(
        _state_with_tasks(
            recommendation="PROCEED",
            tasks=[{"target": "Site A", "coordinates": "2,103"}],
        )
    )
    first = append_labels(labels, path=path)
    second = append_labels(labels, path=path)
    assert first == {"appended": 1, "skipped": 0}
    assert second == {"appended": 0, "skipped": 1}
    assert label_count(path) == 1


def test_iter_node_labels_round_trips_through_ndjson(tmp_path):
    path = tmp_path / "labels.ndjson"
    labels = generate_labels_for_state(
        _state_with_tasks(
            recommendation="HALT",
            tasks=[
                {"target": "Site A", "coordinates": "2,103"},
                {"target": "Site B", "coordinates": "2.5,103.5"},
            ],
        )
    )
    append_labels(labels, path=path)
    loaded = list(iter_node_labels(path))
    assert len(loaded) == 2
    assert {l.target for l in loaded} == {"Site A", "Site B"}
    assert all(l.reward_signal == pytest.approx(-0.80) for l in loaded)


def test_iter_node_labels_skips_malformed_lines(tmp_path):
    path = tmp_path / "labels.ndjson"
    valid = generate_labels_for_state(
        _state_with_tasks(recommendation="PROCEED", tasks=[{"target": "X", "coordinates": "0,0"}])
    )[0]
    path.write_text(
        f"{json.dumps(valid.to_dict())}\n"
        "not valid json\n"
        '{"missing": "fields"}\n'
        "\n"  # blank line
        f"{json.dumps(valid.to_dict())}\n",
        encoding="utf-8",
    )
    loaded = list(iter_node_labels(path))
    # 2 valid (duplicated row), 2 garbage
    assert len(loaded) == 2


def test_label_count_returns_zero_for_missing_file(tmp_path):
    assert label_count(tmp_path / "absent.ndjson") == 0


# ── capture_labels_from_run_state telemetry ──────────────────────────────


def test_capture_returns_zero_when_no_verdict(tmp_path):
    out = capture_labels_from_run_state(
        {"pipeline_run_ref": "r1"},
        path=tmp_path / "labels.ndjson",
    )
    assert out["captured"] == 0
    assert out["appended"] == 0
    assert "no actionable verdict" in out["reason"]


def test_capture_returns_telemetry_dict(tmp_path):
    state = _state_with_tasks(
        recommendation="PROCEED",
        tasks=[{"target": "Site A", "coordinates": "2,103"}],
    )
    out = capture_labels_from_run_state(state, path=tmp_path / "labels.ndjson")
    assert out["captured"] == 1
    assert out["appended"] == 1
    assert out["skipped"] == 0
    assert out["verdict"] == "PROCEED"
    assert out["label_types"] == ["verdict_proceed"]
    assert "labels_path" in out


def test_capture_idempotent_across_repeat_calls(tmp_path):
    """The flagship Step-13 contract: capturing the same run state twice
    yields the same file. Critical for the synthesizer hook — runs
    that re-execute the narrative agent must not duplicate labels."""
    state = _state_with_tasks(
        recommendation="HALT",
        tasks=[
            {"target": "Site A", "coordinates": "2,103"},
            {"target": "Site B", "coordinates": "2.5,103.5"},
        ],
    )
    path = tmp_path / "labels.ndjson"
    capture_labels_from_run_state(state, path=path)
    capture_labels_from_run_state(state, path=path)
    assert label_count(path) == 2


# ── resolve_labels_path ──────────────────────────────────────────────────


def test_resolve_labels_path_honours_explicit_override(tmp_path):
    path = tmp_path / "custom.ndjson"
    assert resolve_labels_path(override=path) == path


def test_resolve_labels_path_honours_env_var(monkeypatch, tmp_path):
    monkeypatch.setenv("REOS_TRIBUNAL_LABELS_PATH", str(tmp_path / "env.ndjson"))
    assert resolve_labels_path() == (tmp_path / "env.ndjson")


def test_resolve_labels_path_default(monkeypatch):
    monkeypatch.delenv("REOS_TRIBUNAL_LABELS_PATH", raising=False)
    resolved = resolve_labels_path()
    assert resolved.name == "node_labels.ndjson"
    assert resolved.parent.name == "training"


# ── collect_tribunal_verdict_labels (training integration) ────────────────


def test_collect_tribunal_verdict_labels_coerces_to_feedback_label(tmp_path):
    from src.neural_graphs.training import collect_tribunal_verdict_labels

    path = tmp_path / "labels.ndjson"
    state = _state_with_tasks(
        recommendation="PROCEED",
        tasks=[{"target": "Site A", "coordinates": "2.0, 21.07366"}],
    )
    capture_labels_from_run_state(state, path=path)
    feedback = collect_tribunal_verdict_labels(path=str(path))
    assert len(feedback) == 1
    assert feedback[0].run_ref == "run-A"
    assert feedback[0].target == "Site A"
    assert feedback[0].lat == pytest.approx(2.0)
    assert feedback[0].lon == pytest.approx(21.07366)
    assert feedback[0].verified is False  # implicit label
    assert feedback[0].reward_signal == pytest.approx(0.80)


def test_collect_tribunal_verdict_labels_handles_scenario_level(tmp_path):
    """Run-level fallback labels carry no coordinates — the collector emits
    sentinel (0,0) so they don't break the resolver."""
    from src.neural_graphs.training import collect_tribunal_verdict_labels

    path = tmp_path / "labels.ndjson"
    state = _state_with_tasks(recommendation="PROCEED", tasks=[])
    capture_labels_from_run_state(state, path=path)
    feedback = collect_tribunal_verdict_labels(path=str(path))
    assert len(feedback) == 1
    assert feedback[0].lat == 0.0
    assert feedback[0].lon == 0.0
    assert feedback[0].target.startswith("scenario:")


def test_collect_tribunal_verdict_labels_min_reward_filter(tmp_path):
    """When `min_reward` is set, HALT labels (reward=-0.80) get filtered out."""
    from src.neural_graphs.training import collect_tribunal_verdict_labels

    path = tmp_path / "labels.ndjson"
    capture_labels_from_run_state(
        _state_with_tasks(recommendation="PROCEED", tasks=[{"target": "P", "coordinates": "2,103"}]),
        path=path,
    )
    capture_labels_from_run_state(
        {
            "pipeline_run_ref": "run-B",
            "scenario_city": "X",
            "investment_verdict": {
                "recommendation": "HALT",
                "consensus_reached": False,
                "risk_flags": [],
                "field_operations_tasks": [{"target": "H", "coordinates": "2,103"}],
                "constitutional_violations_unresolved": [],
            },
        },
        path=path,
    )
    feedback = collect_tribunal_verdict_labels(path=str(path), min_reward=0.0)
    targets = {f.target for f in feedback}
    assert "P" in targets
    assert "H" not in targets  # filtered out by min_reward=0.0


# ── NodeLabel from_dict defensive parsing ────────────────────────────────


def test_node_label_from_dict_happy_path():
    blob = {
        "label_id": "lbl_x",
        "run_ref": "r1",
        "target": "t1",
        "coordinates": "2,103",
        "reward_signal": 0.5,
        "confidence": 0.7,
        "label_type": "verdict_proceed",
        "verdict": "PROCEED",
        "captured_at": "2026-05-18T00:00:00+00:00",
    }
    lbl = NodeLabel.from_dict(blob)
    assert lbl is not None
    assert lbl.reward_signal == 0.5


def test_node_label_from_dict_rejects_missing_label_id():
    assert NodeLabel.from_dict({"target": "t"}) is None

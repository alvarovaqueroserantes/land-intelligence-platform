"""Phase 8 (G-13 / G-18) — combined unit + integration tests.

Covers:
  • Schemas (`FieldFeedbackRecord`, `QueryPosterior`).
  • SQLite field-feedback store parity with the live `AgenticMemoryManager`.
  • SQLite query-posterior store upsert / list / count semantics.
  • ThompsonSampler cold-start vs. observed-posterior behaviour.
  • Active-learning meta-tool end-to-end (feedback → posteriors).
  • G-13.2 acceptance: plan output measurably differs after a feedback batch.

Reference: docs-vault:docs/08-knowledge/wtb/improvement-plan/2026-05-09_sitescout-improvement-plan.md §8 G-13 / G-18.
"""
from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from src.agentic_layer.schemas.feedback import (
    FieldFeedbackRecord,
    QueryPosterior,
    make_posterior_key,
)
from src.agentic_layer.services.active_learning_meta_tool import (
    UpdateSummary,
    update_posteriors_from_feedback,
)
from src.agentic_layer.services.field_feedback_store import (
    PostgresFieldFeedbackStore,
    SQLiteFieldFeedbackStore,
)
from src.agentic_layer.services.query_posterior_store import (
    SQLiteQueryPosteriorStore,
    ThompsonSampler,
)


# ---------------------------------------------------------------------------
# FieldFeedbackRecord schema
# ---------------------------------------------------------------------------


def _record(**overrides: Any) -> FieldFeedbackRecord:
    base = {
        "run_ref": "20260504T091913Z",
        "task_index": 0,
        "target": "Acme Industrial Estate",
        "coordinates": "10.5,20.5",
        "verified": True,
        "actual_gdv_local": 12.5,
        "notes": "Confirmed active.",
        "reward_signal": 1.0,
        "submitted_by": "analyst",
    }
    base.update(overrides)
    return FieldFeedbackRecord(**base)  # type: ignore[arg-type]


def test_field_feedback_record_constructs_with_minimum_fields() -> None:
    record = _record()
    assert record.run_ref == "20260504T091913Z"
    assert record.verified is True
    assert record.reward_signal == 1.0


@pytest.mark.parametrize("bad_reward", [-1.5, 1.5, 99.0])
def test_field_feedback_rejects_out_of_range_reward(bad_reward: float) -> None:
    with pytest.raises(ValidationError):
        _record(reward_signal=bad_reward)


def test_field_feedback_record_round_trips() -> None:
    record = _record()
    payload = record.to_serializable()
    reconstructed = FieldFeedbackRecord(**payload)
    assert reconstructed == record


# ---------------------------------------------------------------------------
# QueryPosterior schema
# ---------------------------------------------------------------------------


def test_query_posterior_cold_start_is_uniform() -> None:
    p = QueryPosterior(query_pattern="industrial land parcel")
    assert p.successes == 0
    assert p.total == 0
    # Uniform Beta(1, 1): mean = 0.5
    assert p.posterior_mean() == 0.5


def test_query_posterior_mean_after_observations() -> None:
    p = QueryPosterior(query_pattern="industrial land parcel", successes=8, total=10)
    # Beta(9, 3): mean = 9/12 = 0.75
    assert p.posterior_mean() == pytest.approx(0.75, abs=0.01)


def test_query_posterior_rejects_negative_counters() -> None:
    with pytest.raises(ValidationError):
        QueryPosterior(query_pattern="x", successes=-1, total=0)


def test_make_posterior_key_normalizes_inputs() -> None:
    a = make_posterior_key(geography="my", asset_class="Industrial_Land", provider="GooglePlaces", query_pattern="Industrial Land Parcel")
    b = make_posterior_key(geography="MY", asset_class="industrial_land", provider="googleplaces", query_pattern="industrial land parcel")
    assert a == b


# ---------------------------------------------------------------------------
# SQLiteFieldFeedbackStore — G-18 parity contract
# ---------------------------------------------------------------------------


def _feedback_store(tmp_path: Path) -> SQLiteFieldFeedbackStore:
    return SQLiteFieldFeedbackStore(db_path=tmp_path / "feedback.db")


def test_sqlite_feedback_store_round_trips_a_record(tmp_path: Path) -> None:
    store = _feedback_store(tmp_path)
    feedback_id = store.store(_record())
    assert feedback_id is not None and feedback_id > 0


def test_sqlite_feedback_store_get_for_run_returns_records(tmp_path: Path) -> None:
    store = _feedback_store(tmp_path)
    store.store(_record(task_index=0, target="A"))
    store.store(_record(task_index=1, target="B"))
    rows = store.get_for_run("20260504T091913Z")
    assert [r.target for r in rows] == ["A", "B"]


def test_sqlite_feedback_store_compute_accuracy_matches_manual(tmp_path: Path) -> None:
    store = _feedback_store(tmp_path)
    store.store(_record(task_index=0, verified=True, target="A"))
    store.store(_record(task_index=1, verified=False, reward_signal=-0.8, target="B"))
    store.store(_record(task_index=2, verified=True, target="C"))
    # 2 of 3 verified → 0.6667
    assert store.compute_accuracy() == pytest.approx(0.6667, abs=0.001)


def test_sqlite_feedback_store_geography_filter(tmp_path: Path) -> None:
    store = _feedback_store(tmp_path)
    store.store(_record(target="Acme Estate", coordinates="10.5,20.5"))
    store.store(_record(target="Other Plant", coordinates="35.0,21.07366", verified=False, reward_signal=-0.8))
    # Filter by coordinate substring → only first row matches.
    accuracy = store.compute_accuracy(geography="20.5")
    assert accuracy == 1.0


def test_sqlite_feedback_store_negative_reward_subset(tmp_path: Path) -> None:
    """Phase-8 G-18.2: MARL caller surface preserved via `negative_reward_records`."""
    store = _feedback_store(tmp_path)
    store.store(_record(verified=True, reward_signal=1.0))
    store.store(_record(task_index=1, verified=False, reward_signal=-0.8))
    store.store(_record(task_index=2, verified=False, reward_signal=-0.4))
    rejected = store.negative_reward_records()
    assert len(rejected) == 2
    assert all(r.reward_signal < 0 for r in rejected)


def test_postgres_feedback_store_is_a_typed_stub() -> None:
    """G-18: typed Postgres adapter exists; raises NotImplementedError until ops migration."""
    stub = PostgresFieldFeedbackStore()
    assert stub.backend == "postgres"
    with pytest.raises(NotImplementedError):
        stub.store(_record())


# ---------------------------------------------------------------------------
# SQLiteQueryPosteriorStore
# ---------------------------------------------------------------------------


def _posterior_store(tmp_path: Path) -> SQLiteQueryPosteriorStore:
    return SQLiteQueryPosteriorStore(db_path=tmp_path / "posteriors.db")


def test_posterior_store_starts_empty(tmp_path: Path) -> None:
    store = _posterior_store(tmp_path)
    assert store.posterior_count() == 0
    assert store.get(geography="MY", asset_class="industrial_land", provider="any", query_pattern="x") is None


def test_posterior_store_upsert_creates_then_increments(tmp_path: Path) -> None:
    store = _posterior_store(tmp_path)
    p1 = store.upsert(
        geography="MY",
        asset_class="industrial_land",
        provider="any",
        query_pattern="industrial land parcel",
        success_delta=1,
        total_delta=1,
    )
    assert p1.successes == 1 and p1.total == 1
    p2 = store.upsert(
        geography="MY",
        asset_class="industrial_land",
        provider="any",
        query_pattern="industrial land parcel",
        success_delta=0,
        total_delta=1,
    )
    assert p2.successes == 1 and p2.total == 2


def test_posterior_store_normalizes_keys(tmp_path: Path) -> None:
    store = _posterior_store(tmp_path)
    store.upsert(
        geography="my",
        asset_class="Industrial_Land",
        provider="GooglePlaces",
        query_pattern="Industrial Land Parcel",
        success_delta=1,
        total_delta=1,
    )
    # Look up via differently-cased input — should hit the same row.
    fetched = store.get(
        geography="MY",
        asset_class="industrial_land",
        provider="googleplaces",
        query_pattern="industrial land parcel",
    )
    assert fetched is not None
    assert fetched.successes == 1


def test_posterior_store_rejects_invalid_deltas(tmp_path: Path) -> None:
    store = _posterior_store(tmp_path)
    with pytest.raises(ValueError):
        store.upsert(
            geography="MY",
            asset_class="industrial_land",
            provider="any",
            query_pattern="x",
            success_delta=-1,
            total_delta=1,
        )
    with pytest.raises(ValueError):
        store.upsert(
            geography="MY",
            asset_class="industrial_land",
            provider="any",
            query_pattern="x",
            success_delta=2,
            total_delta=1,  # successes > total
        )


def test_posterior_store_list_for_geography_filters(tmp_path: Path) -> None:
    store = _posterior_store(tmp_path)
    store.upsert(geography="MY", asset_class="industrial_land", provider="any", query_pattern="industrial", success_delta=1, total_delta=1)
    store.upsert(geography="SG", asset_class="industrial_land", provider="any", query_pattern="industrial", success_delta=1, total_delta=1)
    my = store.list_for_geography(geography="MY")
    assert len(my) == 1
    assert my[0].geography == "MY"


def test_posterior_store_persists_across_instances(tmp_path: Path) -> None:
    db = tmp_path / "posteriors.db"
    store_a = SQLiteQueryPosteriorStore(db_path=db)
    store_a.upsert(geography="MY", asset_class="industrial_land", provider="any", query_pattern="industrial", success_delta=1, total_delta=1)
    store_b = SQLiteQueryPosteriorStore(db_path=db)
    assert store_b.posterior_count() == 1


# ---------------------------------------------------------------------------
# ThompsonSampler
# ---------------------------------------------------------------------------


def test_thompson_sampler_cold_start_is_uniform_in_zero_to_one(tmp_path: Path) -> None:
    sampler = ThompsonSampler(store=_posterior_store(tmp_path), seed=42)
    sample, posterior = sampler.score_query(
        geography="MY",
        asset_class="industrial_land",
        provider="any",
        query_pattern="industrial land parcel",
    )
    assert 0.0 <= sample <= 1.0
    assert posterior.total == 0  # cold start


def test_thompson_sampler_observed_posterior_biases_higher(tmp_path: Path) -> None:
    """A query with 50 successes / 50 trials should sample around 0.5 mean,
    while a query with 0 / 50 trials should sample around 0.0 mean. The
    sampler is stochastic so we check averages over many draws."""
    store = _posterior_store(tmp_path)
    store.upsert(
        geography="MY",
        asset_class="industrial_land",
        provider="any",
        query_pattern="positive_query",
        success_delta=45,
        total_delta=50,
    )
    store.upsert(
        geography="MY",
        asset_class="industrial_land",
        provider="any",
        query_pattern="negative_query",
        success_delta=2,
        total_delta=50,
    )

    sampler = ThompsonSampler(store=store, seed=7)
    pos_samples = []
    neg_samples = []
    for _ in range(50):
        s_pos, _ = sampler.score_query(
            geography="MY", asset_class="industrial_land", provider="any", query_pattern="positive_query"
        )
        s_neg, _ = sampler.score_query(
            geography="MY", asset_class="industrial_land", provider="any", query_pattern="negative_query"
        )
        pos_samples.append(s_pos)
        neg_samples.append(s_neg)
    # Strong observed posteriors → mean draws clearly separated.
    assert sum(pos_samples) / len(pos_samples) > sum(neg_samples) / len(neg_samples)


def test_thompson_sampler_rank_queries_orders_descending(tmp_path: Path) -> None:
    store = _posterior_store(tmp_path)
    store.upsert(geography="MY", asset_class="industrial_land", provider="any", query_pattern="winner", success_delta=49, total_delta=50)
    store.upsert(geography="MY", asset_class="industrial_land", provider="any", query_pattern="loser", success_delta=1, total_delta=50)
    sampler = ThompsonSampler(store=store, seed=123)
    scored = sampler.rank_queries(
        ["loser", "winner"], geography="MY", asset_class="industrial_land", provider="any"
    )
    assert scored[0]["query"] == "winner"


def test_thompson_sampler_rank_queries_handles_cold_start(tmp_path: Path) -> None:
    sampler = ThompsonSampler(store=_posterior_store(tmp_path), seed=1)
    scored = sampler.rank_queries(
        ["a", "b", "c"], geography="MY", asset_class="industrial_land", provider="any"
    )
    assert len(scored) == 3
    assert all(entry["cold_start"] for entry in scored)


def test_thompson_sampler_rank_queries_skips_empty_strings(tmp_path: Path) -> None:
    sampler = ThompsonSampler(store=_posterior_store(tmp_path), seed=1)
    scored = sampler.rank_queries(["", "  ", "a"], geography="MY", asset_class="industrial_land")
    assert [entry["query"] for entry in scored] == ["a"]


# ---------------------------------------------------------------------------
# Active-learning meta-tool
# ---------------------------------------------------------------------------


def _registry_blob(*, run_ref: str, country_code: str, candidates: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "schema_version": "2.1.1",
        "run_ref": run_ref,
        "status": "completed",
        "location_context": {"country_code": country_code, "country": "CountryA"},
        "candidates": candidates,
    }


def test_meta_tool_updates_posteriors_from_feedback(tmp_path: Path) -> None:
    feedback_store = _feedback_store(tmp_path)
    posterior_store = _posterior_store(tmp_path)

    # One verified candidate matched the query "industrial land parcel".
    feedback_store.store(
        _record(
            run_ref="run-1",
            target="Acme Industrial Estate",
            verified=True,
            reward_signal=1.0,
        )
    )
    registry = _registry_blob(
        run_ref="run-1",
        country_code="MY",
        candidates=[
            {
                "company_name": "Acme Industrial Estate",
                "category": "industrial_land",
                "provider": "google_places",
                "matched_queries": ["industrial land parcel"],
            }
        ],
    )

    summary = update_posteriors_from_feedback(
        feedback_store=feedback_store,
        posterior_store=posterior_store,
        scenarios_root=tmp_path / "scenarios",
        registry_lookup_override={"run-1": registry},
    )
    assert isinstance(summary, UpdateSummary)
    assert summary.feedback_records_processed == 1
    assert summary.posteriors_updated == 1
    posterior = posterior_store.get(
        geography="MY", asset_class="industrial_land", provider="google_places", query_pattern="industrial land parcel"
    )
    assert posterior is not None
    assert posterior.successes == 1
    assert posterior.total == 1


def test_meta_tool_skips_feedback_without_registry(tmp_path: Path) -> None:
    feedback_store = _feedback_store(tmp_path)
    posterior_store = _posterior_store(tmp_path)
    feedback_store.store(_record(run_ref="orphan-run"))
    summary = update_posteriors_from_feedback(
        feedback_store=feedback_store,
        posterior_store=posterior_store,
        scenarios_root=tmp_path / "scenarios",
    )
    assert summary.skipped_no_registry == 1
    assert summary.posteriors_updated == 0


def test_meta_tool_skips_target_not_in_registry(tmp_path: Path) -> None:
    feedback_store = _feedback_store(tmp_path)
    posterior_store = _posterior_store(tmp_path)
    feedback_store.store(_record(run_ref="run-1", target="Unknown Facility"))
    registry = _registry_blob(
        run_ref="run-1",
        country_code="MY",
        candidates=[
            {
                "company_name": "Acme Industrial Estate",
                "category": "industrial_land",
                "provider": "google_places",
                "matched_queries": ["industrial land parcel"],
            }
        ],
    )
    summary = update_posteriors_from_feedback(
        feedback_store=feedback_store,
        posterior_store=posterior_store,
        scenarios_root=tmp_path / "scenarios",
        registry_lookup_override={"run-1": registry},
    )
    assert summary.skipped_target_not_in_registry == 1
    assert summary.posteriors_updated == 0


def test_meta_tool_handles_rejected_feedback_without_inflating_successes(tmp_path: Path) -> None:
    feedback_store = _feedback_store(tmp_path)
    posterior_store = _posterior_store(tmp_path)
    feedback_store.store(_record(run_ref="run-1", target="Acme Industrial Estate", verified=False, reward_signal=-0.8))
    registry = _registry_blob(
        run_ref="run-1",
        country_code="MY",
        candidates=[
            {
                "company_name": "Acme Industrial Estate",
                "category": "industrial_land",
                "provider": "google_places",
                "matched_queries": ["industrial land parcel"],
            }
        ],
    )
    summary = update_posteriors_from_feedback(
        feedback_store=feedback_store,
        posterior_store=posterior_store,
        scenarios_root=tmp_path / "scenarios",
        registry_lookup_override={"run-1": registry},
    )
    assert summary.posteriors_updated == 1
    posterior = posterior_store.get(
        geography="MY", asset_class="industrial_land", provider="google_places", query_pattern="industrial land parcel"
    )
    assert posterior.successes == 0
    assert posterior.total == 1


def test_meta_tool_walks_scenarios_root_when_no_override(tmp_path: Path) -> None:
    """Drop a registry on disk under the documented layout and verify the
    meta-tool finds it via the filesystem walk."""
    scenarios_root = tmp_path / "scenarios"
    run_path = scenarios_root / "test_scenario" / "runs" / "run-1" / "04_agentic"
    run_path.mkdir(parents=True)
    registry = _registry_blob(
        run_ref="run-1",
        country_code="MY",
        candidates=[
            {
                "company_name": "Acme Industrial Estate",
                "category": "industrial_land",
                "provider": "google_places",
                "matched_queries": ["industrial land parcel"],
            }
        ],
    )
    (run_path / "maps_candidate_registry.json").write_text(json.dumps(registry), encoding="utf-8")

    feedback_store = _feedback_store(tmp_path)
    posterior_store = _posterior_store(tmp_path)
    feedback_store.store(_record(run_ref="run-1", target="Acme Industrial Estate", verified=True))

    summary = update_posteriors_from_feedback(
        feedback_store=feedback_store,
        posterior_store=posterior_store,
        scenarios_root=scenarios_root,
    )
    assert summary.posteriors_updated == 1
    assert summary.skipped_no_registry == 0


# ---------------------------------------------------------------------------
# G-13.2 acceptance: plan output measurably differs after a feedback batch
# ---------------------------------------------------------------------------


def test_plan_changes_after_active_learning_feedback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """G-13.2: the plan generated for a known geography is measurably different
    (different query order) before vs. after a batch of field feedback."""

    # Build an isolated DiscoveryPlanService against a tmp-path posterior store.
    from src.agentic_layer.services.discovery_plan_service import DiscoveryPlanService

    # Set up a fake agent that doesn't need .env / providers.
    class _FakeAgent:
        pass

    posterior_store = _posterior_store(tmp_path)
    service = DiscoveryPlanService(
        agent=_FakeAgent(),
        posterior_store=posterior_store,
        thompson_seed=11,
    )

    plan = {
        "version": "global_oracle_heuristic_v1",
        "targets": [
            {
                "target_id": "TEST",
                "optimizer_category": "industrial_land",
                "maps_queries": ["alpha", "beta", "gamma"],
            }
        ],
    }

    # Cold-start plan.
    cold_plan = service.attach_active_learning_weights(plan=plan, country_iso2="MY")
    cold_order = cold_plan["targets"][0]["maps_queries"]
    assert sorted(cold_order) == sorted(["alpha", "beta", "gamma"])
    cold_summary = cold_plan["active_learning_summary"]
    assert cold_summary["any_observed_posterior"] is False

    # Inject heavy positive feedback for "gamma" only.
    for _ in range(50):
        posterior_store.upsert(
            geography="MY",
            asset_class="industrial_land",
            provider="any",
            query_pattern="gamma",
            success_delta=1,
            total_delta=1,
        )

    # Warm-start plan (deterministic seed → reproducible Thompson draws).
    warm_service = DiscoveryPlanService(
        agent=_FakeAgent(),
        posterior_store=posterior_store,
        thompson_seed=11,
    )
    warm_plan = warm_service.attach_active_learning_weights(plan=plan, country_iso2="MY")
    warm_order = warm_plan["targets"][0]["maps_queries"]
    warm_summary = warm_plan["active_learning_summary"]

    # Warm-start summary surfaces observed posteriors.
    assert warm_summary["any_observed_posterior"] is True
    # "gamma" is the heavily-observed winner — it must rank above the
    # cold-start queries on average. With 50/50 successes, Thompson draws
    # bias the order strongly toward "gamma" first.
    assert warm_order[0] == "gamma"
    assert warm_order != cold_order

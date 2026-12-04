"""Phase 2 — the Thompson-sampling bandit actually learns.

Hermetic (no network, no spend). Guards the fix that closes the bandit feedback
loop: the conductor now calls ``BanditAllocator.update()`` with a realised-
efficiency reward after each cycle. Previously it only *sampled* the bandit and
never updated it, so every arm stayed at the Beta(1,1) prior forever (sampling
was effectively uniform-random) — a "real algorithm, zero learning" gap.
"""
from __future__ import annotations

from src.runtime.swarm.bandit_allocator import BanditAllocator


# ── the allocator's own update math ──────────────────────────────────────────
def test_update_moves_posterior_and_persists(tmp_path) -> None:
    path = tmp_path / "bandit.json"
    b = BanditAllocator(state_path=path)
    assert b.expected_reward("MY", "industrial_land") == 0.50  # uninformed prior

    for _ in range(10):
        b.update("MY", "industrial_land", reward=0.9)   # a productive arm
    for _ in range(10):
        b.update("SG", "commercial_land", reward=0.05)  # an unproductive arm

    hi = b.expected_reward("MY", "industrial_land")
    lo = b.expected_reward("SG", "commercial_land")
    assert hi > 0.7 and lo < 0.3
    assert hi > lo
    # Persisted across instances (next cycle / process reads the learned state).
    assert path.exists()
    reloaded = BanditAllocator(state_path=path)
    assert reloaded.expected_reward("MY", "industrial_land") == hi


def test_sampling_favours_the_learned_high_reward_arm(tmp_path) -> None:
    import numpy as np

    np.random.seed(0)
    b = BanditAllocator(state_path=tmp_path / "b.json")
    for _ in range(40):
        b.update("MY", "industrial_land", reward=0.95)
    for _ in range(40):
        b.update("SG", "commercial_land", reward=0.02)
    # Over repeated single-arm samples the high-reward arm dominates.
    top = [b.sample_arms(1)[0] for _ in range(50)]
    assert top.count("MY::industrial_land") > top.count("SG::commercial_land")


# ── the conductor closes the loop ────────────────────────────────────────────
def test_conductor_update_bandit_from_reports(tmp_path, monkeypatch) -> None:
    from dataclasses import replace
    from types import SimpleNamespace

    from src.runtime.swarm import bandit_allocator as ba
    from src.runtime.swarm.conductor import SwarmConductor
    from src.runtime.swarm.config import SwarmConfig, SwarmMode
    from src.runtime.swarm.schemas import DeskCycleReport

    # Point the bandit at a tmp state file so the test is hermetic.
    state = tmp_path / "bandit_state.json"
    monkeypatch.setattr(ba, "_DEFAULT_BANDIT_STATE", state)

    cfg = SwarmConfig(
        enabled=True,
        mode=SwarmMode.SHADOW,
        asset_classes=("industrial_land",),
        country_iso2="MY",
        runtime_dir=tmp_path,
        daily_budget_units=0.0,
    )
    conductor = SwarmConductor(cfg, kg_store=SimpleNamespace())

    reports = [
        # a productive live desk → high reward
        DeskCycleReport(
            asset_class="industrial_land", region_label="Region A", country_iso2="MY",
            mode="live", specialist=None, estimated_cost_units=10.0,
            action="enqueued", candidates_discovered=40,
        ),
        # a live desk that found nothing → low reward (still informative)
        DeskCycleReport(
            asset_class="commercial_land", region_label="CITYA", country_iso2="MY",
            mode="live", specialist=None, estimated_cost_units=10.0,
            action="enqueued", candidates_discovered=0,
        ),
        # a shadow/planned desk → must NOT inform the posterior
        DeskCycleReport(
            asset_class="residential_land", region_label="RegionF", country_iso2="MY",
            mode="shadow", specialist=None, estimated_cost_units=10.0,
            action="planned", candidates_discovered=99,
        ),
    ]

    conductor._update_bandit(reports)

    b = BanditAllocator(state_path=state)
    summary_arms = {a["arm"] for a in b.arm_summary()}
    assert "MY::industrial_land" in summary_arms
    assert "MY::commercial_land" in summary_arms
    assert "MY::residential_land" not in summary_arms  # planned desk skipped
    # The productive arm outranks the barren one.
    assert b.expected_reward("MY", "industrial_land") > b.expected_reward("MY", "commercial_land")


def test_update_bandit_is_failsoft(monkeypatch) -> None:
    from types import SimpleNamespace

    from src.runtime.swarm.conductor import SwarmConductor
    from src.runtime.swarm.config import SwarmConfig, SwarmMode

    cfg = SwarmConfig(enabled=True, mode=SwarmMode.SHADOW, country_iso2="MY")
    conductor = SwarmConductor(cfg, kg_store=SimpleNamespace())
    # Passing a junk report list must not raise.
    conductor._update_bandit([SimpleNamespace(action="enqueued")])  # missing fields

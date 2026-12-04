"""Tier-3 P4.1 — Thompson-sampling bandit region allocation.

Replaces the uniform random shuffle in ``RegionSampler.next_regions()``
with a multi-armed bandit that allocates exploration budget proportional
to expected reward: ``candidates_discovered / cost_units_spent`` per
``(country, asset_class)`` arm.

Algorithm:
  - Thompson sampling (Beta-Bernoulli conjugate)
  - Prior: Beta(1, 1) per (country, asset_class) arm
  - Reward: candidates discovered / cost units spent (normalised per cycle)
  - Posterior update after each cycle (SwarmConductor._update_bandit)
  - next_arms(n): sample from posterior, pick top-n by expected reward

Flag-gated: ``REOS_SWARM_BANDIT_ALLOCATION`` (**default on**). At cold start the
arm table is empty, so ``sample_arms`` returns ``[]`` and region priority is
unchanged — the bandit only begins to reorder once ``update()`` has accumulated
outcomes, so leaving it on is safe. Set ``=0`` to force uniform exploration.
"""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

_DEFAULT_BANDIT_STATE = Path("data/runtime/swarm/bandit_state.json")


class BanditAllocator:
    """Thompson-sampling bandit over (country, asset_class) arms."""

    def __init__(self, state_path: Path | None = None) -> None:
        self._path = state_path or _DEFAULT_BANDIT_STATE
        # {arm_key: {"alpha": float, "beta": float, "total_reward": float, "n_pulls": int}}
        self._arms: dict[str, dict[str, float | int]] = {}
        self._load()

    def _load(self) -> None:
        if not self._path.exists():
            return
        try:
            self._arms = json.loads(self._path.read_text(encoding="utf-8"))
        except Exception:
            self._arms = {}

    def _save(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        try:
            self._path.write_text(json.dumps(self._arms, indent=2), encoding="utf-8")
        except OSError:
            pass

    @staticmethod
    def _key(country: str, asset_class: str) -> str:
        return f"{(country or '').upper()}::{asset_class}"

    def update(
        self,
        country: str,
        asset_class: str,
        reward: float,  # 0-1, candidates_per_unit_cost normalised
    ) -> None:
        key = self._key(country, asset_class)
        arm = self._arms.get(key, {"alpha": 1.0, "beta": 1.0, "total_reward": 0.0, "n_pulls": 0})
        # Thompson update: Beta(α + reward, β + (1 - reward))
        arm["alpha"] = float(arm.get("alpha", 1.0)) + reward
        arm["beta"] = float(arm.get("beta", 1.0)) + (1.0 - reward)
        arm["total_reward"] = float(arm.get("total_reward", 0.0)) + reward
        arm["n_pulls"] = int(arm.get("n_pulls", 0)) + 1
        self._arms[key] = arm
        self._save()

    def sample_arms(self, n: int) -> list[str]:
        """Sample n arms via Thompson sampling (highest expected reward)."""
        if not self._arms:
            return []
        scores: list[tuple[str, float]] = []
        for key, arm in self._arms.items():
            alpha = float(arm.get("alpha", 1.0))
            beta_val = float(arm.get("beta", 1.0))
            sample = float(np.random.beta(max(0.1, alpha), max(0.1, beta_val)))
            scores.append((key, sample))
        scores.sort(key=lambda x: -x[1])
        return [k for k, _ in scores[:n]]

    def expected_reward(self, country: str, asset_class: str) -> float:
        key = self._key(country, asset_class)
        arm = self._arms.get(key)
        if arm is None:
            return 0.50  # uninformed prior
        alpha = float(arm.get("alpha", 1.0))
        beta_val = float(arm.get("beta", 1.0))
        return alpha / (alpha + beta_val) if (alpha + beta_val) > 0 else 0.50

    def arm_summary(self) -> list[dict[str, Any]]:
        return [
            {
                "arm": key,
                "expected_reward": round(float(a.get("alpha", 1.0)) / (float(a.get("alpha", 1.0)) + float(a.get("beta", 1.0))), 3),
                "n_pulls": int(a.get("n_pulls", 0)),
                "total_reward": round(float(a.get("total_reward", 0.0)), 3),
            }
            for key, a in sorted(self._arms.items(), key=lambda x: -x[1].get("n_pulls", 0))
        ]


def bandit_enabled() -> bool:
    return os.getenv("REOS_SWARM_BANDIT_ALLOCATION", "1") in ("1", "true", "yes")


__all__ = ["BanditAllocator", "bandit_enabled"]

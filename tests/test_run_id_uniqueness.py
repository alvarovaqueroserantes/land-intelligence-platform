"""Run-id uniqueness — concurrent discovery pipelines must not collide.

The autonomous swarm spawns many pipeline subprocesses at once; with the old
second-precision run-id they shared a run directory and overwrote each other's
candidate registries (silent data loss). The id now carries a random suffix.
"""
from __future__ import annotations

from src.config.runtime import _default_run_id


def test_default_run_id_is_unique_across_rapid_calls():
    ids = [_default_run_id() for _ in range(100)]
    assert len(set(ids)) == 100  # no collisions even when generated in the same tick


def test_default_run_id_keeps_sortable_timestamp_prefix():
    rid = _default_run_id()
    prefix = rid.split("-")[0]  # e.g. "20260614T133650Z"
    assert prefix[:8].isdigit() and "T" in prefix and prefix.endswith("Z")
    # Two ids generated in order sort by their timestamp prefix (newest last).
    a = _default_run_id()
    b = _default_run_id()
    assert a.split("-")[0] <= b.split("-")[0]

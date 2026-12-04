"""TD-010 — RedisJobBus integration tests.

The bus is exercised against an in-memory Redis stub that implements
only the commands the bus uses (`hset`, `hget`, `lpush`, `rpush`,
`rpop`, `lrange`, `sadd`, `srem`, `smembers`, `set` with `nx`, `get`).
This lets us assert end-to-end Redis-path semantics without depending
on a running Redis server.

Coverage:
  • submit → get round-trip stores `payload` JSON.
  • Idempotency: second submit with the same key returns the existing job.
  • Priority queues: `high` is leased before `normal` is leased before `low`.
  • Worker-id is recorded on lease.
  • Events ordering matches the LocalJsonJobBus contract.
  • `cancel_run` finds every job for the run_ref via the index.
  • `update_status` moves jobs between run_refs in the index.
  • Stale index entries are cleaned up during `cancel_run`.
"""
from __future__ import annotations

from typing import Any

import pytest

from src.runtime.academy.job_bus import RedisJobBus
from src.runtime.academy.schemas import RunJob


# ---------------------------------------------------------------------------
# In-memory Redis stub
# ---------------------------------------------------------------------------


class _InMemoryRedis:
    """Implements the subset of redis-py commands the bus uses.

    All values are stored as `str` so the same code paths that handle
    decode_responses=True traffic in production traffic this stub
    cleanly.
    """

    def __init__(self) -> None:
        self.hashes: dict[str, dict[str, str]] = {}
        self.lists: dict[str, list[str]] = {}
        self.sets: dict[str, set[str]] = {}
        self.kv: dict[str, str] = {}

    # ---- Hash ops --------------------------------------------------

    def hset(self, key: str, mapping: dict[str, str]) -> int:
        bucket = self.hashes.setdefault(key, {})
        new_fields = 0
        for k, v in mapping.items():
            if k not in bucket:
                new_fields += 1
            bucket[k] = v
        return new_fields

    def hget(self, key: str, field: str) -> str | None:
        return self.hashes.get(key, {}).get(field)

    # ---- List ops --------------------------------------------------

    def lpush(self, key: str, *values: str) -> int:
        bucket = self.lists.setdefault(key, [])
        for v in values:
            bucket.insert(0, str(v))
        return len(bucket)

    def rpush(self, key: str, *values: str) -> int:
        bucket = self.lists.setdefault(key, [])
        for v in values:
            bucket.append(str(v))
        return len(bucket)

    def rpop(self, key: str) -> str | None:
        bucket = self.lists.get(key)
        if not bucket:
            return None
        return bucket.pop()

    def lrange(self, key: str, start: int, end: int) -> list[str]:
        bucket = self.lists.get(key, [])
        if end == -1:
            return list(bucket[start:])
        return list(bucket[start : end + 1])

    # ---- Set ops ---------------------------------------------------

    def sadd(self, key: str, *values: str) -> int:
        bucket = self.sets.setdefault(key, set())
        added = 0
        for v in values:
            sv = str(v)
            if sv not in bucket:
                bucket.add(sv)
                added += 1
        return added

    def srem(self, key: str, *values: str) -> int:
        bucket = self.sets.get(key)
        if not bucket:
            return 0
        removed = 0
        for v in values:
            sv = str(v)
            if sv in bucket:
                bucket.discard(sv)
                removed += 1
        return removed

    def smembers(self, key: str) -> set[str]:
        return set(self.sets.get(key, set()))

    # ---- KV ops ----------------------------------------------------

    def set(self, key: str, value: str, *, nx: bool = False, **_: Any) -> bool:
        if nx and key in self.kv:
            return False
        self.kv[key] = str(value)
        return True

    def get(self, key: str) -> str | None:
        return self.kv.get(key)


def _bus() -> tuple[RedisJobBus, _InMemoryRedis]:
    stub = _InMemoryRedis()
    bus = RedisJobBus(client=stub)
    return bus, stub


# ---------------------------------------------------------------------------
# submit / get / events
# ---------------------------------------------------------------------------


def test_submit_persists_job_payload_and_emits_queued_event() -> None:
    bus, stub = _bus()
    job = RunJob(job_type="pipeline", run_ref="run-A")
    submitted = bus.submit(job)

    fetched = bus.get(submitted.job_id)
    assert fetched is not None
    assert fetched.job_id == submitted.job_id
    assert fetched.run_ref == "run-A"

    events = bus.events(submitted.job_id)
    assert len(events) == 1
    assert events[0]["eventType"] == "queued"


def test_submit_indexes_job_by_run_ref() -> None:
    bus, stub = _bus()
    job = RunJob(job_type="pipeline", run_ref="run-A")
    submitted = bus.submit(job)
    index = stub.sets[bus._run_index_key("run-A")]
    assert submitted.job_id in index


def test_submit_skips_run_index_for_jobs_without_run_ref() -> None:
    bus, stub = _bus()
    job = RunJob(job_type="meta_tool")  # no run_ref
    bus.submit(job)
    # No `arx:runref:<ref>` keys should exist for that submit.
    assert not any(key.startswith("arx:runref:") for key in stub.sets.keys())


# ---------------------------------------------------------------------------
# Idempotency
# ---------------------------------------------------------------------------


def test_idempotency_key_deduplicates_repeat_submits() -> None:
    bus, stub = _bus()
    a = RunJob(job_type="tribunal", run_ref="r1", idempotency_key="tribunal:r1")
    first = bus.submit(a)

    b = RunJob(job_type="tribunal", run_ref="r1", idempotency_key="tribunal:r1")
    second = bus.submit(b)

    # Same job comes back from the second submit; no second queue entry.
    assert second.job_id == first.job_id
    normal_queue = stub.lists.get(bus._queue_key("normal"), [])
    assert normal_queue.count(first.job_id) == 1


def test_submits_without_idempotency_key_always_queue() -> None:
    bus, stub = _bus()
    a = bus.submit(RunJob(job_type="meta_tool"))
    b = bus.submit(RunJob(job_type="meta_tool"))
    assert a.job_id != b.job_id
    queue = stub.lists.get(bus._queue_key("normal"), [])
    assert a.job_id in queue and b.job_id in queue


# ---------------------------------------------------------------------------
# Priority queue
# ---------------------------------------------------------------------------


def test_lease_drains_high_priority_before_normal_before_low() -> None:
    bus, _ = _bus()
    low = bus.submit(RunJob(job_type="meta_tool", priority="low"))
    normal = bus.submit(RunJob(job_type="meta_tool", priority="normal"))
    high = bus.submit(RunJob(job_type="meta_tool", priority="high"))

    a = bus.lease_next(worker_id="w-1")
    b = bus.lease_next(worker_id="w-1")
    c = bus.lease_next(worker_id="w-1")
    d = bus.lease_next(worker_id="w-1")

    assert a is not None and a.job_id == high.job_id
    assert b is not None and b.job_id == normal.job_id
    assert c is not None and c.job_id == low.job_id
    assert d is None  # queue drained


def test_lease_assigns_worker_id_and_status() -> None:
    bus, _ = _bus()
    job = bus.submit(RunJob(job_type="pipeline", run_ref="run-A"))
    leased = bus.lease_next(worker_id="worker-7")
    assert leased is not None
    assert leased.lease_owner == "worker-7"
    assert leased.status == "leased"
    events = bus.events(job.job_id)
    types = [e["eventType"] for e in events]
    assert types == ["queued", "leased"]


def test_lease_skips_cancelled_jobs() -> None:
    bus, _ = _bus()
    job = bus.submit(RunJob(job_type="pipeline", run_ref="run-A"))
    bus.cancel(job.job_id)
    assert bus.lease_next(worker_id="w-1") is None


# ---------------------------------------------------------------------------
# cancel / cancel_run
# ---------------------------------------------------------------------------


def test_cancel_run_cancels_every_active_job_for_the_run() -> None:
    bus, _ = _bus()
    j1 = bus.submit(RunJob(job_type="pipeline", run_ref="run-A"))
    j2 = bus.submit(RunJob(job_type="landintel", run_ref="run-A"))
    j3 = bus.submit(RunJob(job_type="pipeline", run_ref="run-B"))

    cancelled = bus.cancel_run("run-A")
    cancelled_ids = {job.job_id for job in cancelled}

    assert cancelled_ids == {j1.job_id, j2.job_id}
    # The other run's job remains active.
    other = bus.get(j3.job_id)
    assert other is not None
    assert other.status != "cancelled"


def test_cancel_run_skips_terminal_states() -> None:
    bus, _ = _bus()
    completed = bus.submit(RunJob(job_type="pipeline", run_ref="run-A"))
    failed = bus.submit(RunJob(job_type="landintel", run_ref="run-A"))
    active = bus.submit(RunJob(job_type="tribunal", run_ref="run-A"))

    bus.update_status(completed.job_id, "completed")
    bus.update_status(failed.job_id, "failed")

    cancelled = bus.cancel_run("run-A")
    assert {job.job_id for job in cancelled} == {active.job_id}


def test_cancel_run_cleans_up_stale_index_entries() -> None:
    bus, stub = _bus()
    job = bus.submit(RunJob(job_type="pipeline", run_ref="run-A"))
    # Manually inject a stale id into the index.
    stub.sets[bus._run_index_key("run-A")].add("ghost-id-not-in-jobs")

    bus.cancel_run("run-A")
    assert "ghost-id-not-in-jobs" not in stub.sets[bus._run_index_key("run-A")]
    # Real job is cancelled.
    assert bus.get(job.job_id).status == "cancelled"


def test_cancel_run_returns_empty_when_run_ref_is_blank() -> None:
    bus, _ = _bus()
    bus.submit(RunJob(job_type="pipeline", run_ref="run-A"))
    assert bus.cancel_run("") == []


# ---------------------------------------------------------------------------
# update_status re-indexing
# ---------------------------------------------------------------------------


def test_update_status_moves_job_between_run_indices() -> None:
    bus, stub = _bus()
    job = bus.submit(RunJob(job_type="pipeline"))  # no initial run_ref
    bus.update_status(job.job_id, "running", run_ref="run-A")
    assert job.job_id in stub.sets[bus._run_index_key("run-A")]

    bus.update_status(job.job_id, "running", run_ref="run-B")
    assert job.job_id not in stub.sets.get(bus._run_index_key("run-A"), set())
    assert job.job_id in stub.sets[bus._run_index_key("run-B")]


def test_update_status_emits_event_with_message() -> None:
    bus, _ = _bus()
    job = bus.submit(RunJob(job_type="pipeline", run_ref="run-A"))
    bus.update_status(job.job_id, "running", message="Worker started")
    events = bus.events(job.job_id)
    assert events[-1]["eventType"] == "running"
    assert events[-1]["message"] == "Worker started"


def test_get_returns_none_for_unknown_job() -> None:
    bus, _ = _bus()
    assert bus.get("does-not-exist") is None


def test_cancel_returns_none_for_unknown_job() -> None:
    bus, _ = _bus()
    assert bus.cancel("ghost") is None


# ---------------------------------------------------------------------------
# Constructor
# ---------------------------------------------------------------------------


def test_constructor_rejects_missing_url_and_client() -> None:
    with pytest.raises(RuntimeError, match="redis_url or a client"):
        RedisJobBus()


def test_constructor_accepts_injected_client() -> None:
    stub = _InMemoryRedis()
    bus = RedisJobBus(client=stub)
    assert bus.client is stub

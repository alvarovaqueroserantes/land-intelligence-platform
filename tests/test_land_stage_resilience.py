"""Offline tests for Spec-1 Tier-1.2 — ``LandStageAgent.call_with_budget``.

No network, no API keys. Verifies the centralised resilience helper honours its
hard timeout + bounded retries, and records the right per-provider outcome to the
rolling :class:`ProviderHealthEmitter` so the live discovery breaker can read it.
"""
from __future__ import annotations

import asyncio

import pytest

from src.agentic_layer.agents._land_stage_base import (
    CallBudgetExceeded,
    LandStageAgent,
)
from src.runtime.provider_health_emitter import (
    get_provider_health_emitter,
    reset_provider_health_emitter,
)


class _Stage(LandStageAgent):
    _agent_name = "test_stage"

    async def execute(self, state):  # pragma: no cover - not used
        return {}


@pytest.fixture(autouse=True)
def _fresh_emitter():
    reset_provider_health_emitter()
    yield
    reset_provider_health_emitter()


def test_call_with_budget_returns_on_success_and_records_health():
    stage = _Stage()
    calls = {"n": 0}

    async def _ok():
        calls["n"] += 1
        return "value"

    async def _run():
        return await stage.call_with_budget(_ok, provider="brave", retries=2)

    assert asyncio.run(_run()) == "value"
    assert calls["n"] == 1  # success on the first attempt — no retries
    snap = get_provider_health_emitter().snapshot("brave")
    assert snap.successes == 1 and snap.failures == 0


def test_call_with_budget_retries_then_succeeds():
    stage = _Stage()
    attempts = {"n": 0}

    async def _flaky():
        attempts["n"] += 1
        if attempts["n"] < 3:
            raise RuntimeError("transient 503")
        return "ok-after-retries"

    async def _run():
        # tiny backoff so the test is fast; retries=2 ⇒ 3 attempts total
        return await stage.call_with_budget(
            _flaky, provider="google", retries=2, backoff=0.0
        )

    assert asyncio.run(_run()) == "ok-after-retries"
    assert attempts["n"] == 3
    snap = get_provider_health_emitter().snapshot("google")
    # one terminal success ⇒ exactly one health record, a success
    assert snap.successes == 1 and snap.failures == 0


def test_call_with_budget_exhausts_retries_and_raises_and_records_failure():
    stage = _Stage()
    attempts = {"n": 0}

    async def _always_fail():
        attempts["n"] += 1
        raise RuntimeError("hard down")

    async def _run():
        return await stage.call_with_budget(
            _always_fail, provider="tavily", retries=2, backoff=0.0
        )

    with pytest.raises(CallBudgetExceeded):
        asyncio.run(_run())
    assert attempts["n"] == 3  # retries=2 ⇒ 3 attempts
    snap = get_provider_health_emitter().snapshot("tavily")
    assert snap.failures == 1 and snap.successes == 0


def test_call_with_budget_honours_hard_timeout():
    stage = _Stage()
    started = {"n": 0}

    async def _hang():
        started["n"] += 1
        await asyncio.sleep(5.0)  # would block well past the timeout
        return "never"

    async def _run():
        # short timeout, no retries → must raise quickly, not hang 5s
        return await stage.call_with_budget(
            _hang, provider="sentinel", timeout=0.05, retries=0, backoff=0.0
        )

    loop = asyncio.new_event_loop()
    try:
        with pytest.raises(CallBudgetExceeded):
            loop.run_until_complete(asyncio.wait_for(_run(), timeout=2.0))
    finally:
        loop.close()
    assert started["n"] == 1
    snap = get_provider_health_emitter().snapshot("sentinel")
    assert snap.failures == 1


def test_call_with_budget_can_skip_health_recording():
    stage = _Stage()

    async def _ok():
        return 1

    async def _run():
        return await stage.call_with_budget(_ok, provider="google", record_health=False)

    assert asyncio.run(_run()) == 1
    # record_health=False ⇒ no rolling entry for the provider
    snap = get_provider_health_emitter().snapshot("google")
    assert snap.total == 0

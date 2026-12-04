"""Recursion headroom for the deep discovery stack.

Locks the fix for the production incident where every discovery cell aborted
after ``catalyst_scout`` (empty-message ``RecursionError`` from the deep
async/LangGraph/provider stack tipping past CPython's default 1000-frame limit
→ 100% provider-failure → breaker halted the DAG before ``market_sweep``).
"""

from __future__ import annotations

import sys

from src.runtime import recursion
from src.runtime.recursion import ensure_recursion_headroom


def test_raises_default_limit(monkeypatch):
    monkeypatch.setattr(sys, "setrecursionlimit", lambda n: setattr(_state, "limit", n))
    monkeypatch.setattr(sys, "getrecursionlimit", lambda: _state.limit)

    class _S:
        limit = 1000

    global _state
    _state = _S()
    ensure_recursion_headroom()
    assert _state.limit >= 5000  # bumped well above the CPython default


def test_never_lowers_an_operator_set_higher_limit(monkeypatch):
    calls: list[int] = []
    monkeypatch.setattr(sys, "getrecursionlimit", lambda: 9000)
    monkeypatch.setattr(sys, "setrecursionlimit", lambda n: calls.append(n))
    ensure_recursion_headroom()
    assert calls == []  # already above target → left untouched


def test_thread_stack_bump_is_non_fatal_when_unsupported(monkeypatch):
    """A platform that rejects a custom thread stack size must not crash the bump
    (the recursion-limit raise alone still fixes the main-thread path)."""
    monkeypatch.setattr(sys, "getrecursionlimit", lambda: 1000)
    monkeypatch.setattr(sys, "setrecursionlimit", lambda n: None)

    def _boom(*_a, **_k):
        raise RuntimeError("stack size not supported")

    monkeypatch.setattr(recursion.threading, "stack_size", _boom)
    ensure_recursion_headroom()  # must not raise


def test_real_headroom_survives_a_deep_stack():
    """End-to-end: a genuinely deep call stack (which exceeds the default 1000
    limit) can still recurse a few hundred more frames after the bump."""
    ensure_recursion_headroom()
    assert sys.getrecursionlimit() >= 5000

    def deepen(n: int) -> int:
        if n <= 0:
            return 0
        return 1 + deepen(n - 1)

    # 3000 frames would RecursionError at the default 1000 limit; now it's fine.
    assert deepen(3000) == 3000

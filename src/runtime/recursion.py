"""Process-wide recursion headroom for the deep discovery call stack.

Why this exists
---------------
The LandIntel swarm runs discovery through a *deep but finite* call stack:
asyncio → LangGraph nodes → per-agent provider / retry / circuit-breaker
wrappers → country-pack bootstrap → the LLM client (LangChain → OpenAI /
DeepSeek SDK → httpx). Empirically that base stack already sits close to
CPython's default ``sys.getrecursionlimit()`` of 1000, so the *legitimate*
extra frames of a country-pack bootstrap or a single LLM ``invoke`` tip it over
and raise a ``RecursionError`` — often with an empty message, because the
exception is constructed at the very limit.

The symptom in production: every discovery cell aborted right after
``catalyst_scout`` with ``provider[llm].failure_rate=100%`` (the empty-message
RecursionErrors counted as provider failures and tripped the breaker), so the
DAG halted before ``market_sweep`` ever ran and the whole run reported
"discovery walk exhausted" with zero candidates — for *any* country.

This is not an infinite recursion (every stage terminates in isolation and at
shallow depth), so the correct fix is to give the finite-but-deep stack
headroom rather than to hunt a non-existent cycle.

What it does
------------
- Raises the recursion limit to a safe multiple of the default. The daemon /
  worker run discovery on the main thread (an ~8 MB stack on macOS/Linux), which
  comfortably holds the target frame count.
- Enlarges the stack size of threads created *after* this call (the
  ``ThreadPoolExecutor`` behind ``asyncio.to_thread``), so recursion offloaded
  to a worker thread can't overflow a small default thread stack and segfault
  before the Python limit is reached.

Both operations are idempotent and only ever *raise* the limits — an operator
who set something higher is never clobbered.
"""

from __future__ import annotations

import sys
import threading

from src.config.logger import get_logger

logger = get_logger("Runtime.Recursion")

# The live swarm nests two event loops — the conductor's `asyncio.run` →
# `gather` over region planners → `gather` over desks → `asyncio.to_thread` →
# JobBusDiscovery's *own* `asyncio.run` → the 9-stage orchestrator. That legit
# (bounded) nesting sits around ~1000-1500 frames, right at CPython's default
# limit of 1000, so a single deep stage can tip a default interpreter over. We
# raise the ceiling to 5× the default for comfortable headroom. (This is NOT a
# workaround for unbounded recursion — the country-pack ↔ prior-ladder mutual
# recursion that used to fill the entire budget is fixed at its source in
# country_pack._provisional_pack; see that module.)
_TARGET_RECURSION_LIMIT = 5000
# 64 MiB — generous headroom for _TARGET_RECURSION_LIMIT frames on threads
# spawned after this call. Virtual, not resident, so the cost is negligible.
_TARGET_THREAD_STACK_BYTES = 64 * 1024 * 1024


def ensure_recursion_headroom() -> None:
    """Idempotently raise the recursion limit + new-thread stack size so the
    deep (but finite) discovery stack doesn't tip over CPython's default 1000
    frames. Only raises the limits; never lowers an operator-set higher value."""
    current = sys.getrecursionlimit()
    if current < _TARGET_RECURSION_LIMIT:
        sys.setrecursionlimit(_TARGET_RECURSION_LIMIT)
        logger.info(
            "Recursion limit raised %d → %d for the deep discovery stack.",
            current,
            _TARGET_RECURSION_LIMIT,
        )
    try:
        # stack_size() returns 0 when the platform default is in use.
        if 0 <= threading.stack_size() < _TARGET_THREAD_STACK_BYTES:
            threading.stack_size(_TARGET_THREAD_STACK_BYTES)
    except (ValueError, RuntimeError):
        # Some platforms reject a custom stack size (unsupported / not a
        # multiple of the page size). The recursion-limit bump alone still
        # fixes the main-thread discovery path, so this is non-fatal.
        logger.debug("threading.stack_size() unsupported here — skipping thread-stack bump.")


__all__ = ["ensure_recursion_headroom"]

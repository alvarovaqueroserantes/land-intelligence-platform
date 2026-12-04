"""CLI entry point: ``python -m src.runtime.swarm``.

Runs one Platform LandIntel Asset-Class Swarm cycle via :func:`conductor.main`. Kept
separate from ``conductor`` so the package ``__init__`` can import the
conductor without ``runpy`` re-executing it (the classic double-import
warning). An external scheduler (cron / systemd / Cloud Scheduler) invokes
this repeatedly — the always-on daemon is a later phase.
"""

from __future__ import annotations

# Load `.env` FIRST so the daemon process has the API keys + posture flags
# (GOOGLE_PLACES_API_KEY, CLAUDE_API_KEY, NEO4J_*, REOS_*). Without this the
# daemon ran key-less — the Google land filter fell back to bbox and the
# geo-enrichment pass silently no-opped. The worker + API load .env via their
# own imports; the swarm CLI needs it explicitly.
from dotenv import load_dotenv

load_dotenv()

# Give the deep async/LangGraph/provider discovery stack recursion headroom
# BEFORE the conductor runs any cell — otherwise a country-pack bootstrap or an
# LLM invoke tips past CPython's default 1000-frame limit and every cell aborts
# after catalyst_scout (empty-message RecursionError → 100% provider-failure →
# breaker halts the DAG before market_sweep). See src/runtime/recursion.py.
from src.runtime.recursion import ensure_recursion_headroom  # noqa: E402

ensure_recursion_headroom()

from src.runtime.swarm.conductor import main  # noqa: E402

raise SystemExit(main())

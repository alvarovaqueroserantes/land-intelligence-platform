"""Swarm Consolidation CLI.

Invokes the ConsolidationDaemon to compile lessons learned and TIM tips
into the LLM Wiki and perform topological pruning.
"""
from __future__ import annotations

import argparse
import sys

from src.runtime.swarm.consolidation_daemon import ConsolidationDaemon


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run overnight swarm consolidation.")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force consolidation even if no new logs/lessons are detected.",
    )
    args = parser.parse_args(argv)

    daemon = ConsolidationDaemon()
    result = daemon.run_consolidation(force=args.force)
    print(f"Consolidation completed: {result}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

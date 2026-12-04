"""TD-011 — minimal scheduler shim for the training meta-tools.

The Academy worker already understands `meta_tool` jobs (see
``src.runtime.academy.executor.execute_job``). This module is the
single import surface a cron driver uses to enqueue the documented
nightly training jobs without having to know FastAPI internals.

Typical cron entries (host `crontab`)::

    # Weekly GATv2 field-feedback retrain (Mondays 03:30 UTC).
    30 3 * * 1 cd /srv/arx && /srv/arx/.venv/bin/python -m \
        src.agentic_layer.training.scheduler enqueue_gatv2 --mode field_feedback

Both subcommands enqueue a `meta_tool` job through the active job bus.
When `REOS_ACADEMY_BUS=redis`, that's the Redis bus (TD-010); otherwise
it's the local JSON bus.

The shim is intentionally CLI-shaped so operators can run it from any
scheduler (cron, systemd timer, GitHub Actions schedule, AWS EventBridge)
without coupling the training catalogue to a specific runtime.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from typing import Any

from src.config.settings import config
from src.runtime.academy.job_bus import build_job_bus
from src.runtime.academy.schemas import RunJob


_logger = logging.getLogger("training.scheduler")


# Recognised meta-tool names (kept here so the CLI rejects typos before
# anything hits the bus).
GATV2_TOOL_NAME = "train_gatv2_encoder"


def enqueue_meta_tool(
    *,
    tool_name: str,
    payload: dict[str, Any],
    priority: str = "low",
    idempotency_key: str | None = None,
) -> RunJob:
    """Submit a single `meta_tool` job and return the queued ``RunJob``.

    The handler reads from `data/runtime/academy/` (local bus) or the
    Redis instance configured by `REOS_REDIS_URL` (Redis bus).
    """
    bus = build_job_bus(data_root=config.Paths.BASE_DIR / "data")
    job = RunJob(
        job_type="meta_tool",
        payload={"tool": tool_name, "input": payload},
        priority=priority,
        idempotency_key=idempotency_key,
    )
    return bus.submit(job)


def _cmd_enqueue_gatv2(args: argparse.Namespace) -> int:
    payload: dict[str, Any] = {"mode": args.mode}
    if args.epochs is not None:
        payload["epochs"] = int(args.epochs)
    if args.learning_rate is not None:
        payload["learning_rate"] = float(args.learning_rate)
    if args.contrastive_warmup is not None:
        payload["contrastive_warmup"] = int(args.contrastive_warmup)
    if args.min_reward is not None:
        payload["min_reward"] = float(args.min_reward)
    if args.notes:
        payload["notes"] = args.notes
    if args.no_promote:
        payload["promote_to_latest"] = False

    idempotency_key = args.idempotency_key or (
        f"gatv2:{args.mode}:{args.bucket}" if args.bucket else args.idempotency_key
    )

    job = enqueue_meta_tool(
        tool_name=GATV2_TOOL_NAME,
        payload=payload,
        priority=args.priority,
        idempotency_key=idempotency_key,
    )
    print(
        json.dumps(
            {
                "queued": True,
                "tool": GATV2_TOOL_NAME,
                "payload": payload,
                "jobId": job.job_id,
                "priority": job.priority,
                "idempotencyKey": idempotency_key,
            },
            indent=2,
        )
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="TD-011 — enqueue training meta-tool jobs onto the Academy bus.",
    )
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)

    p_gat = sub.add_parser("enqueue_gatv2", help="Queue a GATv2 training run.")
    p_gat.add_argument("--mode", choices=("synthetic", "field_feedback"), default="synthetic")
    p_gat.add_argument("--epochs", type=int, default=None)
    p_gat.add_argument("--learning-rate", type=float, default=None)
    p_gat.add_argument("--contrastive-warmup", type=int, default=None)
    p_gat.add_argument("--min-reward", type=float, default=None)
    p_gat.add_argument("--notes", default=None)
    p_gat.add_argument("--no-promote", action="store_true")
    p_gat.add_argument(
        "--priority", choices=("low", "normal", "high"), default="low",
    )
    p_gat.add_argument("--bucket", default=None)
    p_gat.add_argument("--idempotency-key", default=None)
    p_gat.set_defaults(func=_cmd_enqueue_gatv2)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s — %(message)s",
    )
    return int(args.func(args) or 0)


if __name__ == "__main__":
    sys.exit(main())

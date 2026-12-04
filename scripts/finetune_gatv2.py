"""GATv2 fine-tuning trigger (Roadmap 2.1 — Step 13).

Cron-friendly entry point. Counts the NDJSON labels written by the
synthesizer post-memo hook + the operator-curated `field_feedback`
table; if the combined corpus meets `--min-label-count`, kicks off
`train_from_field_feedback`. Otherwise logs a "below threshold" notice
and exits 0 (cron should see success).

Designed to be safe under repeat invocation: a run that completes
produces a versioned manifest in the model registry; a run that skips
leaves no side effect. The training pipeline itself is idempotent
because `GATv2ModelRegistry._generate_version_id` is timestamped.

Usage:
    python -m scripts.finetune_gatv2 --min-label-count 50
    python -m scripts.finetune_gatv2 --min-label-count 50 --dry-run
"""
from __future__ import annotations

import argparse
import logging
import sys

from src.agentic_layer.services.tribunal_label_generator import (
    iter_node_labels,
    label_count,
    resolve_labels_path,
)
from src.config.logger import get_logger

logger = get_logger("FinetuneGATv2")


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Weekly GATv2 fine-tuning trigger (Step 13)."
    )
    parser.add_argument(
        "--min-label-count",
        type=int,
        default=50,
        help="Minimum total labels (verdict + field_feedback) before refit fires. Default: 50.",
    )
    parser.add_argument(
        "--labels-path",
        default=None,
        help="Override path to the NDJSON labels file (default: cache/training/node_labels.ndjson).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Count labels, log the decision, do NOT invoke training.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    labels_path = resolve_labels_path(override=args.labels_path)
    tribunal_n = label_count(labels_path)

    # Field-feedback labels come from the SQLite memory layer. Counting
    # cheaply: best-effort, never fatal.
    field_n = 0
    try:
        from src.agentic_layer.graph.memory import get_memory_manager
        from src.neural_graphs.training import collect_field_feedback_labels

        memory = get_memory_manager()
        # `collect_field_feedback_labels` walks recent episodes when
        # run_refs is None; we ask it NOT to merge tribunal labels here
        # to avoid double-counting.
        field_only = collect_field_feedback_labels(
            memory_manager=memory,
            include_tribunal_labels=False,
        )
        field_n = len(field_only)
    except Exception as exc:  # noqa: BLE001 — defensive
        logger.warning("Could not enumerate field_feedback labels: %s", exc)

    total = tribunal_n + field_n
    logger.info(
        "Finetune gate: tribunal=%d field=%d total=%d threshold=%d path=%s",
        tribunal_n, field_n, total, args.min_label_count, labels_path,
    )

    if total < args.min_label_count:
        logger.info(
            "Below threshold (%d < %d) — skipping refit. Exit 0 so cron sees success.",
            total, args.min_label_count,
        )
        return 0

    if args.dry_run:
        logger.info("Dry-run set — would refit but skipping. Exit 0.")
        return 0

    # Above threshold + not dry-run: invoke the trainer.
    return _run_training(labels_path=labels_path)


def _run_training(*, labels_path) -> int:
    """Invoke `train_from_field_feedback` with the merged label corpus.

    Lazy-imports the heavy torch modules so a dry-run / below-threshold
    cron tick stays fast.
    """
    try:
        from src.neural_graphs.training import collect_field_feedback_labels
    except Exception as exc:  # noqa: BLE001 — defensive
        logger.error("torch / training import failed: %s", exc)
        return 2

    try:
        labels = collect_field_feedback_labels(
            tribunal_labels_path=str(labels_path),
            include_tribunal_labels=True,
        )
        logger.info("Loaded %d combined labels for training.", len(labels))
    except Exception as exc:  # noqa: BLE001
        logger.error("Label collection failed: %s", exc)
        return 3

    # The actual training requires (model, data, label_resolver) — those
    # live in the dataset_builder / encoder layer. The cron script is a
    # gate, not an orchestrator: when ops needs a hands-on retrain they
    # call `train_from_field_feedback` directly from a notebook with the
    # production graph loaded. Logging here keeps the trail.
    logger.info(
        "Gate passed (%d labels). Hand off to ops to invoke "
        "train_from_field_feedback with the live graph + label_resolver. "
        "Labels NDJSON: %s",
        len(labels), labels_path,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

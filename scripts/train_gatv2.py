"""TD-008 — CLI entry point for the GATv2 training pipeline.

Usage::

    # Synthetic / contrastive-only pretraining (no field feedback yet).
    python -m scripts.train_gatv2 synthetic --epochs 6

    # Field-feedback supervised training (requires populated
    # `field_feedback` table from TD-002).
    python -m scripts.train_gatv2 field_feedback --epochs 10 --min-reward 0.0

    # List currently-registered model versions.
    python -m scripts.train_gatv2 list

    # Prune old versions, keeping the most recent 3 (plus the
    # currently-promoted-latest one regardless of age).
    python -m scripts.train_gatv2 prune --keep 3

This script is invoked manually for the first batch and scheduled via
the Academy meta-tool from TD-011 once that wiring lands.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys

logger = logging.getLogger("train_gatv2")


def _setup_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s %(name)s — %(message)s",
    )


def cmd_list(args: argparse.Namespace) -> int:
    from src.neural_graphs.model_registry import GATv2ModelRegistry

    registry = GATv2ModelRegistry()
    latest = registry.latest_version()
    versions = registry.list_versions()
    if not versions:
        print("No GATv2 model versions registered.")
        return 0
    for version in versions:
        marker = "  ← LATEST" if version == latest else ""
        model = registry.get(version)
        if model is None:
            print(f"{version}    (manifest missing){marker}")
            continue
        m = model.manifest
        print(
            f"{version}    "
            f"src={m.training_source:<15} "
            f"samples={m.samples_seen:<5} "
            f"val_loss={m.validation_loss if m.validation_loss is not None else 'n/a':<8} "
            f"train_loss={m.train_loss_final if m.train_loss_final is not None else 'n/a'}"
            f"{marker}"
        )
    return 0


def cmd_prune(args: argparse.Namespace) -> int:
    from src.neural_graphs.model_registry import GATv2ModelRegistry

    registry = GATv2ModelRegistry()
    deleted = registry.prune(keep_latest_n=args.keep)
    if not deleted:
        print(f"No versions pruned (keep_latest_n={args.keep}).")
        return 0
    print("Deleted versions:")
    for version in deleted:
        print(f"  - {version}")
    return 0


def cmd_synthetic(args: argparse.Namespace) -> int:
    """Run the contrastive pretraining loop end-to-end and persist a version."""
    from src.config.runtime import build_legacy_run_context
    from src.neural_graphs.dataset_builder import GraphDatasetBuilder
    from src.neural_graphs.gat_encoder import PhysicsInformedGAT
    from src.neural_graphs.model_registry import GATv2ModelRegistry
    from src.neural_graphs.training import train_from_synthetic

    run_context = build_legacy_run_context()
    builder = GraphDatasetBuilder(run_context=run_context)
    data = builder.build_from_metric_graph()
    num_features = int(data.x.shape[1])
    model = PhysicsInformedGAT(num_features=num_features)

    registry = GATv2ModelRegistry()
    registered = train_from_synthetic(
        model=model,
        data=data,
        augment_fn=builder.augment_view,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        registry=registry,
        notes=args.notes,
        promote_to_latest=not args.no_promote,
    )
    print(
        json.dumps(
            {
                "version": registered.version,
                "weights": str(registered.weights_path),
                "manifest": registered.manifest.to_dict(),
            },
            indent=2,
            default=str,
        )
    )
    return 0


def cmd_field_feedback(args: argparse.Namespace) -> int:
    from src.config.runtime import build_legacy_run_context
    from src.neural_graphs.dataset_builder import GraphDatasetBuilder
    from src.neural_graphs.gat_encoder import PhysicsInformedGAT
    from src.neural_graphs.model_registry import GATv2ModelRegistry
    from src.neural_graphs.training import (
        collect_field_feedback_labels,
        nearest_node_label_resolver,
        train_from_field_feedback,
    )

    labels = collect_field_feedback_labels(min_reward=args.min_reward)
    if not labels:
        logger.error(
            "No usable field-feedback labels found (min_reward=%s). "
            "Nothing to train on.", args.min_reward,
        )
        return 1

    run_context = build_legacy_run_context()
    builder = GraphDatasetBuilder(run_context=run_context)
    data = builder.build_from_metric_graph()
    num_features = int(data.x.shape[1])
    model = PhysicsInformedGAT(num_features=num_features)

    registry = GATv2ModelRegistry()
    # Warm-start from the previous version when available so each round
    # of supervised training picks up where the last left off.
    warm = registry.load_into(model, strict=False)
    if warm is not None:
        logger.info("Warm-started from %s", warm.version)

    registered = train_from_field_feedback(
        model=model,
        data=data,
        labels=labels,
        label_resolver=nearest_node_label_resolver,
        augment_fn=builder.augment_view,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        contrastive_warmup_epochs=args.contrastive_warmup,
        registry=registry,
        notes=args.notes,
        promote_to_latest=not args.no_promote,
    )
    print(
        json.dumps(
            {
                "version": registered.version,
                "labels_used": len(labels),
                "weights": str(registered.weights_path),
                "manifest": registered.manifest.to_dict(),
            },
            indent=2,
            default=str,
        )
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="GATv2 training & versioning (TD-008).")
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)

    p_list = sub.add_parser("list", help="List registered model versions.")
    p_list.set_defaults(func=cmd_list)

    p_prune = sub.add_parser("prune", help="Keep N most recent + latest pointer.")
    p_prune.add_argument("--keep", type=int, default=5)
    p_prune.set_defaults(func=cmd_prune)

    p_synth = sub.add_parser(
        "synthetic", help="Contrastive pretraining; persists a new version.",
    )
    p_synth.add_argument("--epochs", type=int, default=6)
    p_synth.add_argument("--learning-rate", type=float, default=1e-3)
    p_synth.add_argument("--notes", default="cli synthetic")
    p_synth.add_argument(
        "--no-promote",
        action="store_true",
        help="Persist but do not advance the `latest.json` pointer.",
    )
    p_synth.set_defaults(func=cmd_synthetic)

    p_field = sub.add_parser(
        "field_feedback",
        help="Supervised training against field-verified labels.",
    )
    p_field.add_argument("--epochs", type=int, default=10)
    p_field.add_argument("--learning-rate", type=float, default=5e-4)
    p_field.add_argument("--contrastive-warmup", type=int, default=2)
    p_field.add_argument("--min-reward", type=float, default=None)
    p_field.add_argument("--notes", default="cli field_feedback")
    p_field.add_argument("--no-promote", action="store_true")
    p_field.set_defaults(func=cmd_field_feedback)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    _setup_logging(args.verbose)
    return int(args.func(args) or 0)


if __name__ == "__main__":
    sys.exit(main())

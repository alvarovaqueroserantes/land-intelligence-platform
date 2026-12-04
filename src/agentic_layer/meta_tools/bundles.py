"""Initial deterministic AWO meta-tool bundle definitions."""
from __future__ import annotations

import logging
from typing import Any

from src.agentic_layer.meta_tools.registry import MetaToolRegistry, MetaToolSpec

_logger = logging.getLogger(__name__)


def _echo_bundle(payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "status": "planned",
        "input": payload,
        "message": "Meta-tool contract is registered; production handler will bind to LandIntel and backend tools.",
    }


# ---------------------------------------------------------------------------
# TD-011 — training meta-tools
# ---------------------------------------------------------------------------
#
# The Academy worker can already process `meta_tool` job types
# (see `src.runtime.academy.executor.execute_job`). Registering training
# handlers here lets the documented nightly batch jobs land in the queue
# via the same `POST /api/v1/jobs` path every other job type uses, so
# scheduling is a thin shim over cron / triggered Academy jobs rather
# than a parallel pipeline.
#
# Training tool:
#   * train_gatv2_encoder  — wraps the TD-008 GATv2 trainer.
#
# Both return a structured dict the Academy event stream can record
# verbatim. Errors bubble up as `{"status": "failed", "error": ...}` so
# the worker's exception handler can log them without crashing the
# queue.


def _train_gatv2_encoder(payload: dict[str, Any]) -> dict[str, Any]:
    """Run the TD-008 GATv2 training pipeline.

    Payload keys:
      mode (str, default "synthetic")  — "synthetic" or "field_feedback".
      epochs (int)                      — epochs (defaults: 6 / 10).
      learning_rate (float)             — overrides the default LR.
      promote_to_latest (bool, default True) — advance `latest.json`.
      min_reward (float, optional)      — field-feedback label gate.
      contrastive_warmup (int)          — only used by field_feedback.
      notes (str)                       — recorded in the manifest.
    """
    mode = str(payload.get("mode") or "synthetic").strip().lower()
    if mode not in ("synthetic", "field_feedback"):
        return {
            "status": "failed",
            "error": f"mode must be 'synthetic' or 'field_feedback'; got {mode!r}",
        }

    try:
        from src.config.runtime import build_legacy_run_context
        from src.neural_graphs.dataset_builder import GraphDatasetBuilder
        from src.neural_graphs.gat_encoder import PhysicsInformedGAT
        from src.neural_graphs.model_registry import GATv2ModelRegistry
        from src.neural_graphs.training import (
            collect_field_feedback_labels,
            nearest_node_label_resolver,
            train_from_field_feedback,
            train_from_synthetic,
        )
    except Exception as exc:
        _logger.exception("train_gatv2_encoder could not import its dependencies.")
        return {"status": "failed", "error": f"import_error: {exc}"}

    run_context = build_legacy_run_context()
    builder = GraphDatasetBuilder(run_context=run_context)
    try:
        data = builder.build_from_metric_graph()
    except Exception as exc:
        _logger.exception("GATv2 dataset build failed.")
        return {"status": "failed", "error": f"dataset_error: {exc}"}
    num_features = int(data.x.shape[1])
    model = PhysicsInformedGAT(num_features=num_features)
    registry = GATv2ModelRegistry()
    promote = bool(payload.get("promote_to_latest", True))
    notes = str(payload.get("notes") or f"meta_tool/{mode}")

    def _resolve_int(key: str, fallback: int) -> int:
        raw = payload.get(key)
        if raw is None:
            return fallback
        return int(raw)

    def _resolve_float(key: str, fallback: float) -> float:
        raw = payload.get(key)
        if raw is None:
            return fallback
        return float(raw)

    try:
        if mode == "synthetic":
            registered = train_from_synthetic(
                model=model,
                data=data,
                augment_fn=builder.augment_view,
                epochs=_resolve_int("epochs", 6),
                learning_rate=_resolve_float("learning_rate", 1e-3),
                registry=registry,
                notes=notes,
                promote_to_latest=promote,
            )
            label_count = None
        else:
            min_reward = payload.get("min_reward")
            labels = collect_field_feedback_labels(
                min_reward=float(min_reward) if min_reward is not None else None,
            )
            if not labels:
                return {
                    "status": "skipped",
                    "reason": "no_usable_field_feedback_labels",
                    "mode": mode,
                }
            # Warm-start when possible so each round refines the previous.
            warm = registry.load_into(model, strict=False)
            registered = train_from_field_feedback(
                model=model,
                data=data,
                labels=labels,
                label_resolver=nearest_node_label_resolver,
                augment_fn=builder.augment_view,
                epochs=_resolve_int("epochs", 10),
                learning_rate=_resolve_float("learning_rate", 5e-4),
                contrastive_warmup_epochs=_resolve_int("contrastive_warmup", 2),
                registry=registry,
                notes=notes
                + (f"; warm_from={warm.version}" if warm is not None else ""),
                promote_to_latest=promote,
            )
            label_count = len(labels)
    except ValueError as exc:
        return {"status": "failed", "error": str(exc), "mode": mode}
    except Exception as exc:
        _logger.exception("GATv2 training raised.")
        return {"status": "failed", "error": str(exc), "mode": mode}

    return {
        "status": "completed",
        "mode": mode,
        "version": registered.version,
        "weights_path": str(registered.weights_path),
        "manifest": registered.manifest.to_dict(),
        **({"labels_used": label_count} if label_count is not None else {}),
    }


def build_default_registry() -> MetaToolRegistry:
    registry = MetaToolRegistry()
    registry.register(
        MetaToolSpec(
            name="site_due_diligence_bundle",
            description="Bundle site preview, provider readiness, artifact provenance, and policy warnings.",
            produced_artifacts=("site_due_diligence.json",),
        ),
        _echo_bundle,
    )
    registry.register(
        MetaToolSpec(
            name="maps_supply_sourcing_bundle",
            description="Bundle maps search, web evidence, geocoding, scoring, dedupe, and candidate staging.",
            permissions=("external_network",),
            produced_artifacts=("maps_candidate_registry.json",),
        ),
        _echo_bundle,
    )
    registry.register(
        MetaToolSpec(
            name="site_valuation_risk_bundle",
            description="Bundle developability constraints, site-development score, DCF deltas, and micro-sensitivity.",
            produced_artifacts=("site_valuation_risk.json",),
        ),
        _echo_bundle,
    )
    registry.register(
        MetaToolSpec(
            name="investment_readiness_bundle",
            description="Bundle policy, semantic audit, tribunal summary, and memo readiness.",
            produced_artifacts=("investment_readiness.json",),
        ),
        _echo_bundle,
    )
    # TD-011 — training tools registered with `internal_training` so the
    # role-policy layer (TD-001) can gate them separately from the
    # discovery/analysis bundles above.
    registry.register(
        MetaToolSpec(
            name="train_gatv2_encoder",
            description=(
                "Run the TD-008 GATv2 training pipeline. `mode=synthetic` "
                "performs contrastive pretraining; `mode=field_feedback` "
                "runs supervised training against operator field-verified "
                "ground truth. Persists a versioned weight file."
            ),
            permissions=("internal_training",),
            produced_artifacts=("gatv2_weights.pt", "gatv2_manifest.json"),
        ),
        _train_gatv2_encoder,
    )
    return registry

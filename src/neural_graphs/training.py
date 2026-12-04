"""TD-008 — GATv2 training pipeline.

The legacy ``SpatialFinancialEncoder.execute()`` cold-inits a fresh
``PhysicsInformedGAT`` and runs 4 epochs of contrastive pretraining on
every pipeline run. This module is the *separate*, *scheduled*,
*ground-truth-aware* training pipeline that produces versioned weights
which the inference path can warm-start from.

Two training entry points:

  • ``train_from_synthetic(model, data, epochs)`` — contrastive
    pretraining only. Equivalent to the legacy in-run pretrain, but
    persisted to the model registry so the next inference run can
    warm-start.

  • ``train_from_field_feedback(model, data, labels, epochs)`` —
    supervised training against field-feedback ground truth (verified
    gdv at known coordinates). The label loader pulls from the
    ``field_feedback`` table maintained by the agentic memory layer
    (TD-002).

Both entry points return a ``GATv2ModelManifest`` describing what was
trained on, what metrics were produced, and which parent weights (if
any) were warm-started.

Reference: docs-vault:docs/08-knowledge/wtb/report/2026-05-14_technical-debt.md TD-008.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any, Iterable, Mapping

from src.neural_graphs.model_registry import (
    GATv2ModelManifest,
    GATv2ModelRegistry,
    VERSION_TS_FORMAT,
    architecture_fingerprint,
    hash_dataset,
)

logger = logging.getLogger("GATv2Training")


# ---------------------------------------------------------------------------
# Label loading
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FeedbackLabel:
    """One ground-truth label from the field-feedback table.

    The encoder learns to predict ``target_score`` for a node located
    near (``lat``, ``lon``). The label is derived from the operator's
    field-verified ``actual_gdv_local`` plus the ``reward_signal``
    computed by the agentic memory layer (positive when the candidate
    was correct, negative when it was a miss).
    """

    run_ref: str
    target: str
    lat: float
    lon: float
    actual_gdv_local: float | None
    reward_signal: float
    verified: bool


def collect_field_feedback_labels(
    *,
    memory_manager: Any | None = None,
    min_reward: float | None = None,
    run_refs: Iterable[str] | None = None,
    tribunal_labels_path: str | None = None,
    include_tribunal_labels: bool = True,
) -> list[FeedbackLabel]:
    """Pull labels from the agentic memory `field_feedback` table.

    `memory_manager` is the result of `get_memory_manager()` (TD-002).
    Tests pass an in-memory stub; production picks up the default.

    Roadmap 2.1 — when `include_tribunal_labels=True` (default), this
    function also merges in the NDJSON labels written by the synthesizer
    post-memo hook. Tribunal-derived labels and operator field-feedback
    labels share the same `FeedbackLabel` shape so `train_from_field_feedback`
    consumes them uniformly.
    """
    if memory_manager is None:
        from src.agentic_layer.graph.memory import get_memory_manager

        memory_manager = get_memory_manager()

    if run_refs is None:
        run_refs = []
        # Best-effort discovery from the memory store. The store does not
        # currently expose a "list run refs" query, so callers either
        # pass the list explicitly or use recent episodes.
        try:
            episodes = memory_manager.recall_recent(limit=50)
            run_refs = [e.get("run_ref") for e in episodes if e.get("run_ref")]
        except Exception as exc:  # noqa: BLE001 — best-effort
            logger.warning("Could not enumerate recent run_refs: %s", exc)
            run_refs = []

    labels: list[FeedbackLabel] = []
    for run_ref in run_refs:
        try:
            rows = memory_manager.get_feedback_for_run(str(run_ref))
        except Exception as exc:  # noqa: BLE001
            logger.warning("get_feedback_for_run(%s) failed: %s", run_ref, exc)
            continue
        for row in rows:
            lat, lon = _parse_coords(row.get("coordinates"))
            if lat is None or lon is None:
                continue
            reward = float(row.get("reward_signal") or 0.0)
            if min_reward is not None and reward < min_reward:
                continue
            labels.append(FeedbackLabel(
                run_ref=str(row.get("run_ref") or run_ref),
                target=str(row.get("target") or ""),
                lat=lat,
                lon=lon,
                actual_gdv_local=(
                    float(row["actual_gdv_local"])
                    if row.get("actual_gdv_local") is not None
                    else None
                ),
                reward_signal=reward,
                verified=bool(row.get("verified")),
            ))

    if include_tribunal_labels:
        try:
            tribunal_labels = collect_tribunal_verdict_labels(
                path=tribunal_labels_path, min_reward=min_reward,
            )
        except Exception as exc:  # noqa: BLE001 — additive layer must never break training
            logger.warning("Tribunal-label ingestion skipped: %s", exc)
            tribunal_labels = []
        labels.extend(tribunal_labels)

    return labels


def collect_tribunal_verdict_labels(
    *,
    path: str | None = None,
    min_reward: float | None = None,
) -> list[FeedbackLabel]:
    """Read the NDJSON written by the synthesizer post-memo hook and
    coerce rows into `FeedbackLabel` so they merge cleanly into the
    training pipeline.

    The tribunal label format carries `reward_signal` in [-1, +1] and a
    separate `confidence` field; the encoder's existing loss treats
    `reward_signal` as the directional target, so the conversion is a
    field rename. Verdict-derived rows are flagged with
    `verified=False` since they're *implicit* labels — the training
    loop can weight them lower than operator-curated field_feedback.
    """
    from src.agentic_layer.services.tribunal_label_generator import iter_node_labels

    out: list[FeedbackLabel] = []
    for node_label in iter_node_labels(path):
        reward = float(node_label.reward_signal)
        if min_reward is not None and reward < min_reward:
            continue
        lat, lon = _parse_coords(node_label.coordinates)
        if lat is None or lon is None:
            # Run-level labels (`target="scenario:..."`) carry no
            # coordinates; we still emit them with sentinel coords so
            # the resolver's haversine-min path falls through to the
            # nearest graph centroid.
            lat, lon = 0.0, 0.0
        out.append(FeedbackLabel(
            run_ref=node_label.run_ref,
            target=node_label.target,
            lat=lat,
            lon=lon,
            actual_gdv_local=None,  # verdict labels carry no gdv
            reward_signal=reward,
            verified=False,  # implicit label
        ))
    return out


def _parse_coords(raw: Any) -> tuple[float | None, float | None]:
    if not raw:
        return (None, None)
    text = str(raw).replace(";", ",")
    parts = [p.strip() for p in text.split(",") if p.strip()]
    if len(parts) < 2:
        return (None, None)
    try:
        return (float(parts[0]), float(parts[1]))
    except ValueError:
        return (None, None)


# ---------------------------------------------------------------------------
# Training step (contrastive + supervised)
# ---------------------------------------------------------------------------


def _contrastive_pretrain_epoch(
    *,
    encoder: Any,
    projection_head: Any,
    data: Any,
    optimizer: Any,
    augment_fn: Any,
    temperature: float,
    epoch_seed: int,
) -> float:
    """One epoch of GraphCL-style contrastive pretraining."""
    import torch
    import torch.nn.functional as F

    encoder.train()
    projection_head.train()

    view_a = augment_fn(data, seed=epoch_seed + 11)
    view_b = augment_fn(data, seed=epoch_seed + 97)
    optimizer.zero_grad(set_to_none=True)

    def _embed(view: Any) -> torch.Tensor:
        # Roadmap 2.3 — forward `temporal_features` when the augmented view
        # carries it. The augmentation copies the static tensor only; we
        # source temporal features from the ORIGINAL view (they are
        # per-node identity, not graph-structure-dependent, so they are
        # invariant under the contrastive augmentations).
        temporal = getattr(view, "temporal_features", None)
        if temporal is None:
            temporal = getattr(data, "temporal_features", None)
        kwargs = {"temporal_features": temporal.float()} if temporal is not None else {}
        _, latent, _ = encoder(view.x.float(), view.edge_index, view.edge_attr.float(), **kwargs)
        return projection_head(latent)

    z1 = F.normalize(_embed(view_a), dim=1)
    z2 = F.normalize(_embed(view_b), dim=1)
    logits = torch.matmul(z1, z2.T) / max(temperature, 1e-6)
    labels = torch.arange(z1.shape[0], device=logits.device)
    loss = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))
    loss.backward()
    optimizer.step()
    return float(loss.detach().item())


# ---------------------------------------------------------------------------
# Public training entry points
# ---------------------------------------------------------------------------


def train_from_synthetic(
    *,
    model: Any,
    data: Any,
    augment_fn: Any,
    epochs: int = 4,
    learning_rate: float = 1e-3,
    temperature: float = 0.2,
    registry: GATv2ModelRegistry | None = None,
    run_ref: str | None = None,
    notes: str = "",
    promote_to_latest: bool = True,
) -> Any:
    """Pretrain via GraphCL contrastive learning + persist a versioned weight file.

    Returns the ``RegisteredModel`` from the registry so the caller can
    record the version id in its run manifest.
    """
    import torch
    from src.neural_graphs.gat_encoder import ContrastiveProjectionHead

    registry = registry or GATv2ModelRegistry()
    parent = registry.latest_version()
    projection_head = ContrastiveProjectionHead(hidden_dim=64)
    optimizer = torch.optim.Adam(
        list(model.parameters()) + list(projection_head.parameters()),
        lr=learning_rate,
    )

    final_loss = 0.0
    for epoch in range(epochs):
        final_loss = _contrastive_pretrain_epoch(
            encoder=model,
            projection_head=projection_head,
            data=data,
            optimizer=optimizer,
            augment_fn=augment_fn,
            temperature=temperature,
            epoch_seed=epoch,
        )

    manifest = GATv2ModelManifest(
        version=registry._generate_version_id(),  # type: ignore[attr-defined]
        created_at=time.strftime(VERSION_TS_FORMAT, time.gmtime()),
        architecture=architecture_fingerprint(model),
        num_features=int(data.x.shape[1]) if hasattr(data, "x") else 0,
        hidden_dim=64,
        heads=4,
        training_source="synthetic",
        dataset_hash=hash_dataset([data]),
        parent_version=parent,
        run_ref=run_ref,
        epochs=epochs,
        learning_rate=learning_rate,
        optimizer="Adam",
        loss_function="contrastive_infonce",
        train_loss_final=final_loss,
        validation_loss=None,
        samples_seen=epochs,
        notes=notes,
    )
    model.eval()
    return registry.save(
        state_dict=model.state_dict(),
        manifest=manifest,
        promote_to_latest=promote_to_latest,
    )


def train_from_field_feedback(
    *,
    model: Any,
    data: Any,
    labels: list[FeedbackLabel],
    label_resolver: Any,
    augment_fn: Any | None = None,
    epochs: int = 8,
    learning_rate: float = 5e-4,
    contrastive_warmup_epochs: int = 2,
    temperature: float = 0.2,
    registry: GATv2ModelRegistry | None = None,
    run_ref: str | None = None,
    notes: str = "",
    promote_to_latest: bool = True,
) -> Any:
    """Supervised training against operator field-verified ground truth.

    ``label_resolver(labels, data)`` must return ``(target_indices,
    target_scores)`` — a long tensor of node indices and a float tensor
    of target financial scores in `[0, 1]`. Centralizing this resolver
    keeps the trainer agnostic to how labels map to graph nodes.

    Performs `contrastive_warmup_epochs` of contrastive pretraining
    (if ``augment_fn`` is provided) followed by supervised MSE training
    on the labeled subset. The combined loss preserves the
    structure-aware embedding space while pulling node scores toward
    the operator-verified ground truth.
    """
    import torch
    import torch.nn.functional as F
    from src.neural_graphs.gat_encoder import ContrastiveProjectionHead

    if not labels:
        raise ValueError("train_from_field_feedback requires at least one label.")

    registry = registry or GATv2ModelRegistry()
    parent = registry.latest_version()

    target_indices, target_scores = label_resolver(labels, data)
    if target_indices.numel() == 0:
        raise ValueError(
            "label_resolver returned no usable indices; cannot run supervised training."
        )

    projection_head = ContrastiveProjectionHead(hidden_dim=64)
    optimizer = torch.optim.Adam(
        list(model.parameters()) + list(projection_head.parameters()),
        lr=learning_rate,
    )

    contrastive_loss_final = 0.0
    if augment_fn is not None and contrastive_warmup_epochs > 0:
        for epoch in range(contrastive_warmup_epochs):
            contrastive_loss_final = _contrastive_pretrain_epoch(
                encoder=model,
                projection_head=projection_head,
                data=data,
                optimizer=optimizer,
                augment_fn=augment_fn,
                temperature=temperature,
                epoch_seed=epoch,
            )

    # Supervised phase. The model emits node-level financial scores
    # in `[0, 1]`; MSE against the operator-verified targets pulls the
    # learnt scoring head toward the field-truth distribution.
    # Roadmap 2.3 — forward `temporal_features` when present so the
    # temporal head sees gradients during supervised training too.
    supervised_loss_final = 0.0
    temporal_features = getattr(data, "temporal_features", None)
    forward_kwargs: dict[str, Any] = {}
    if temporal_features is not None:
        forward_kwargs["temporal_features"] = temporal_features.float()
    model.train()
    for epoch in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        financial_scores, _, _ = model(
            data.x.float(), data.edge_index, data.edge_attr.float(), **forward_kwargs,
        )
        predicted = financial_scores.squeeze(-1).index_select(0, target_indices)
        loss = F.mse_loss(predicted, target_scores)
        loss.backward()
        optimizer.step()
        supervised_loss_final = float(loss.detach().item())

    model.eval()
    with torch.no_grad():
        financial_scores, _, _ = model(
            data.x.float(), data.edge_index, data.edge_attr.float(), **forward_kwargs,
        )
        val_pred = financial_scores.squeeze(-1).index_select(0, target_indices)
        validation_loss = float(F.l1_loss(val_pred, target_scores).item())

    manifest = GATv2ModelManifest(
        version=registry._generate_version_id(),  # type: ignore[attr-defined]
        created_at=time.strftime(VERSION_TS_FORMAT, time.gmtime()),
        architecture=architecture_fingerprint(model),
        num_features=int(data.x.shape[1]) if hasattr(data, "x") else 0,
        hidden_dim=64,
        heads=4,
        training_source="field_feedback",
        dataset_hash=hash_dataset(labels),
        parent_version=parent,
        run_ref=run_ref,
        epochs=epochs,
        learning_rate=learning_rate,
        optimizer="Adam",
        loss_function="contrastive_infonce+mse",
        train_loss_final=supervised_loss_final,
        validation_loss=validation_loss,
        samples_seen=len(labels),
        notes=notes,
        extra={
            "contrastive_warmup_epochs": contrastive_warmup_epochs,
            "contrastive_loss_final": contrastive_loss_final,
            "verified_label_fraction": (
                sum(1 for lbl in labels if lbl.verified) / max(len(labels), 1)
            ),
        },
    )
    return registry.save(
        state_dict=model.state_dict(),
        manifest=manifest,
        promote_to_latest=promote_to_latest,
    )


# ---------------------------------------------------------------------------
# Default label resolver (nearest-node by haversine)
# ---------------------------------------------------------------------------


def nearest_node_label_resolver(
    labels: list[FeedbackLabel],
    data: Any,
) -> tuple[Any, Any]:
    """Map each ``FeedbackLabel`` to its nearest graph node by haversine.

    Returns ``(indices_tensor, scores_tensor)``. Labels whose nearest
    node is further than 25 km are dropped — operator-verified ground
    truth at >25 km from any node is not a usable supervisor signal.
    """
    import math

    import torch

    if not hasattr(data, "node_coordinates"):
        # No coordinate registry on the data object; we cannot resolve.
        return (torch.empty(0, dtype=torch.long), torch.empty(0, dtype=torch.float32))

    node_coords = list(data.node_coordinates)  # list of (lat, lon)
    indices: list[int] = []
    scores: list[float] = []
    for lbl in labels:
        best_idx, best_dist = -1, float("inf")
        for idx, (node_lat, node_lon) in enumerate(node_coords):
            d = _haversine_km(lbl.lat, lbl.lon, float(node_lat), float(node_lon))
            if d < best_dist:
                best_dist, best_idx = d, idx
        if best_idx >= 0 and best_dist <= 25.0:
            indices.append(best_idx)
            scores.append(_target_score_from_label(lbl))

    return (
        torch.tensor(indices, dtype=torch.long),
        torch.tensor(scores, dtype=torch.float32),
    )


def _haversine_km(lat_a: float, lon_a: float, lat_b: float, lon_b: float) -> float:
    import math

    r = 6371.0088
    dlat = math.radians(lat_b - lat_a)
    dlon = math.radians(lon_b - lon_a)
    a = (
        math.sin(dlat / 2.0) ** 2
        + math.cos(math.radians(lat_a))
        * math.cos(math.radians(lat_b))
        * math.sin(dlon / 2.0) ** 2
    )
    return float(2.0 * r * math.asin(math.sqrt(a)))


def _target_score_from_label(lbl: FeedbackLabel) -> float:
    """Map a feedback row to a `[0, 1]` target financial score.

    Heuristic encoding (consistent with the agentic memory layer):

      • verified + positive reward  → 0.9  (high confidence: this site is real)
      • verified + neutral          → 0.7
      • unverified + neutral        → 0.5
      • verified + negative reward  → 0.2  (gdv overestimate signal)
      • rejected (-0.8 reward)      → 0.0  (no supplier at site)

    The trainer is a regressor in `[0, 1]`, so the mapping smooths the
    discrete reward signal into a target the MSE loss can optimize.
    """
    if lbl.verified and lbl.reward_signal >= 0.9:
        return 0.9
    if lbl.verified and lbl.reward_signal >= 0.0:
        return 0.7
    if lbl.verified and lbl.reward_signal < 0.0:
        return 0.2
    if lbl.reward_signal <= -0.5:
        return 0.0
    return 0.5

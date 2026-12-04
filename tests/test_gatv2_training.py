"""TD-008 — GATv2 training pipeline tests (smoke-level).

These tests exercise the training entry points without depending on a
real graph dataset: they build a 6-node toy graph, instantiate the real
`PhysicsInformedGAT` with 4 input features, run a tiny training loop,
and verify a versioned weight file gets registered with a manifest
that matches the training source.

We deliberately keep epoch counts at 1-2 to keep the suite fast — the
goal is contract verification, not convergence proofs.
"""
from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch

from src.neural_graphs.gat_encoder import PhysicsInformedGAT
from src.neural_graphs.model_registry import GATv2ModelRegistry
from src.neural_graphs.training import (
    FeedbackLabel,
    _parse_coords,
    _target_score_from_label,
    collect_field_feedback_labels,
    nearest_node_label_resolver,
    train_from_field_feedback,
    train_from_synthetic,
)


# ---------------------------------------------------------------------------
# Toy graph + augmenter
# ---------------------------------------------------------------------------


class _ToyData:
    """Minimal stand-in for `torch_geometric.data.Data`.

    The training functions only access `.x`, `.edge_index`, `.edge_attr`,
    plus the `node_coordinates` we added on top of the base Data type
    for the nearest-node label resolver.
    """

    def __init__(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor) -> None:
        self.x = x
        self.edge_index = edge_index
        self.edge_attr = edge_attr
        self.node_coordinates: list[tuple[float, float]] = []

    def cpu(self) -> "_ToyData":
        return self


def _toy_graph(num_nodes: int = 6, num_features: int = 12) -> _ToyData:
    torch.manual_seed(7)
    x = torch.rand(num_nodes, num_features)
    # Build a small directed ring so every node has an out-edge.
    src = torch.arange(num_nodes)
    dst = torch.roll(src, shifts=-1)
    edge_index = torch.stack([src, dst], dim=0)
    edge_attr = torch.ones(num_nodes, 1)
    return _ToyData(x=x, edge_index=edge_index, edge_attr=edge_attr)


def _toy_augment(data: _ToyData, *, seed: int) -> _ToyData:
    """A trivial augmenter that perturbs node features for contrastive pretraining."""
    g = torch.Generator().manual_seed(int(seed))
    noisy_x = data.x + 0.01 * torch.rand(data.x.shape, generator=g)
    return _ToyData(x=noisy_x, edge_index=data.edge_index, edge_attr=data.edge_attr)


# ---------------------------------------------------------------------------
# train_from_synthetic
# ---------------------------------------------------------------------------


def test_train_from_synthetic_persists_versioned_weights(tmp_path: Path) -> None:
    registry = GATv2ModelRegistry(root=tmp_path)
    data = _toy_graph()
    model = PhysicsInformedGAT(num_features=int(data.x.shape[1]))

    registered = train_from_synthetic(
        model=model,
        data=data,
        augment_fn=_toy_augment,
        epochs=1,
        registry=registry,
        notes="unit test",
    )
    assert registered.version in registry.list_versions()
    assert registered.weights_path.is_file()
    assert registered.manifest.training_source == "synthetic"
    assert registered.manifest.epochs == 1
    assert registered.manifest.loss_function == "contrastive_infonce"
    assert registered.manifest.samples_seen == 1


def test_train_from_synthetic_records_parent_for_warm_start(tmp_path: Path) -> None:
    registry = GATv2ModelRegistry(root=tmp_path)
    data = _toy_graph()
    model = PhysicsInformedGAT(num_features=int(data.x.shape[1]))

    first = train_from_synthetic(
        model=model, data=data, augment_fn=_toy_augment, epochs=1, registry=registry,
    )
    second = train_from_synthetic(
        model=model, data=data, augment_fn=_toy_augment, epochs=1, registry=registry,
    )
    assert second.manifest.parent_version == first.version


# ---------------------------------------------------------------------------
# train_from_field_feedback
# ---------------------------------------------------------------------------


def test_train_from_field_feedback_uses_supervised_targets(tmp_path: Path) -> None:
    """Supervised training must consume the resolver-produced targets and
    persist a manifest that records the label provenance."""
    registry = GATv2ModelRegistry(root=tmp_path)
    data = _toy_graph()
    data.node_coordinates = [(0.0 + i * 0.01, 0.0 + i * 0.01) for i in range(data.x.shape[0])]
    model = PhysicsInformedGAT(num_features=int(data.x.shape[1]))

    labels = [
        FeedbackLabel(
            run_ref="r1",
            target="Mill A",
            lat=data.node_coordinates[0][0],
            lon=data.node_coordinates[0][1],
            actual_gdv_local=12.0,
            reward_signal=1.0,
            verified=True,
        ),
        FeedbackLabel(
            run_ref="r1",
            target="Mill B",
            lat=data.node_coordinates[2][0],
            lon=data.node_coordinates[2][1],
            actual_gdv_local=None,
            reward_signal=-0.8,
            verified=False,
        ),
    ]

    registered = train_from_field_feedback(
        model=model,
        data=data,
        labels=labels,
        label_resolver=nearest_node_label_resolver,
        augment_fn=_toy_augment,
        epochs=2,
        contrastive_warmup_epochs=1,
        registry=registry,
    )
    assert registered.manifest.training_source == "field_feedback"
    assert registered.manifest.samples_seen == 2
    assert registered.manifest.loss_function == "contrastive_infonce+mse"
    assert registered.manifest.validation_loss is not None
    # Verified-fraction is encoded in the manifest extras for audit.
    assert registered.manifest.extra["verified_label_fraction"] == 0.5


def test_train_from_field_feedback_raises_on_empty_labels(tmp_path: Path) -> None:
    registry = GATv2ModelRegistry(root=tmp_path)
    data = _toy_graph()
    model = PhysicsInformedGAT(num_features=int(data.x.shape[1]))
    with pytest.raises(ValueError, match="at least one label"):
        train_from_field_feedback(
            model=model,
            data=data,
            labels=[],
            label_resolver=nearest_node_label_resolver,
            registry=registry,
        )


def test_train_from_field_feedback_raises_when_resolver_drops_all_labels(
    tmp_path: Path,
) -> None:
    """If every label is too far from any node, the resolver returns
    empty tensors and training must fail loudly rather than silently
    no-op."""
    registry = GATv2ModelRegistry(root=tmp_path)
    data = _toy_graph()
    data.node_coordinates = [(0.0, 0.0) for _ in range(data.x.shape[0])]
    model = PhysicsInformedGAT(num_features=int(data.x.shape[1]))
    labels = [
        FeedbackLabel(
            run_ref="r1",
            target="Far Site",
            lat=80.0,  # >25 km from every node
            lon=120.0,
            actual_gdv_local=None,
            reward_signal=1.0,
            verified=True,
        ),
    ]
    with pytest.raises(ValueError, match="no usable indices"):
        train_from_field_feedback(
            model=model,
            data=data,
            labels=labels,
            label_resolver=nearest_node_label_resolver,
            registry=registry,
        )


# ---------------------------------------------------------------------------
# Label loading helpers
# ---------------------------------------------------------------------------


def test_parse_coords_accepts_comma_and_semicolon() -> None:
    assert _parse_coords("1.5, 20.65958") == (1.5, 20.65958)
    assert _parse_coords("1.5; 20.65958") == (1.5, 20.65958)
    assert _parse_coords("not coords") == (None, None)
    assert _parse_coords(None) == (None, None)
    assert _parse_coords("") == (None, None)


def test_target_score_from_label_maps_verified_positive_to_high() -> None:
    label = FeedbackLabel(
        run_ref="r", target="t", lat=0, lon=0,
        actual_gdv_local=10.0, reward_signal=1.0, verified=True,
    )
    assert _target_score_from_label(label) == 0.9


def test_target_score_from_label_maps_verified_negative_to_low() -> None:
    label = FeedbackLabel(
        run_ref="r", target="t", lat=0, lon=0,
        actual_gdv_local=2.0, reward_signal=-0.4, verified=True,
    )
    assert _target_score_from_label(label) == 0.2


def test_target_score_from_label_maps_rejected_to_zero() -> None:
    label = FeedbackLabel(
        run_ref="r", target="t", lat=0, lon=0,
        actual_gdv_local=None, reward_signal=-0.8, verified=False,
    )
    assert _target_score_from_label(label) == 0.0


# ---------------------------------------------------------------------------
# Memory-manager-backed label collection (stub)
# ---------------------------------------------------------------------------


class _StubMemory:
    def __init__(self, rows: dict[str, list[dict]]) -> None:
        self._rows = rows

    def recall_recent(self, limit: int = 50) -> list[dict]:
        return [{"run_ref": ref} for ref in self._rows.keys()]

    def get_feedback_for_run(self, run_ref: str) -> list[dict]:
        return list(self._rows.get(run_ref, []))


def test_collect_field_feedback_labels_pulls_from_memory_manager() -> None:
    stub = _StubMemory({
        "run-A": [
            {
                "run_ref": "run-A",
                "target": "Mill X",
                "coordinates": "1.234, 103.456",
                "verified": 1,
                "actual_gdv_local": 8.5,
                "reward_signal": 0.95,
            },
        ],
    })
    labels = collect_field_feedback_labels(memory_manager=stub)
    assert len(labels) == 1
    assert labels[0].lat == 1.234
    assert labels[0].lon == 103.456
    assert labels[0].verified is True


def test_collect_field_feedback_labels_filters_by_min_reward() -> None:
    stub = _StubMemory({
        "run-A": [
            {"run_ref": "run-A", "target": "ok", "coordinates": "1,1", "verified": 1, "reward_signal": 0.9},
            {"run_ref": "run-A", "target": "low", "coordinates": "2,2", "verified": 0, "reward_signal": -0.4},
        ],
    })
    labels = collect_field_feedback_labels(memory_manager=stub, min_reward=0.0)
    assert len(labels) == 1
    assert labels[0].target == "ok"


def test_collect_field_feedback_labels_skips_rows_without_coords() -> None:
    stub = _StubMemory({
        "run-A": [
            {"run_ref": "run-A", "target": "no coords", "coordinates": "", "verified": 0, "reward_signal": 0.0},
            {"run_ref": "run-A", "target": "ok", "coordinates": "1,1", "verified": 1, "reward_signal": 0.9},
        ],
    })
    labels = collect_field_feedback_labels(memory_manager=stub)
    assert {lbl.target for lbl in labels} == {"ok"}

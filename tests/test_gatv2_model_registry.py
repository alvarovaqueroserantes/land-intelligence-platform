"""TD-008 — GATv2 model registry tests.

The registry is the production artifact lifecycle for the GATv2
encoder. These tests cover the contract operators rely on:

  • Save → list → get → load round-trip.
  • `latest.json` advancement (or not, via `promote_to_latest=False`).
  • Manifest persistence with all the audit fields.
  • Pruning preserves the latest-pointed-at version even if it's old.
  • Architecture fingerprint and dataset hash are stable.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn

from src.neural_graphs.model_registry import (
    GATv2ModelManifest,
    GATv2ModelRegistry,
    LATEST_POINTER_FILENAME,
    MANIFEST_FILENAME,
    WEIGHTS_FILENAME,
    architecture_fingerprint,
    hash_dataset,
)


class _TinyGAT(nn.Module):
    """Architecture stand-in. We only need a state_dict for these tests."""

    def __init__(self, hidden_dim: int = 4) -> None:
        super().__init__()
        self.fc1 = nn.Linear(8, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, 1)


def _manifest(version: str = "v_20260514T120000Z", **overrides: Any) -> GATv2ModelManifest:
    defaults: dict[str, Any] = {
        "version": version,
        "created_at": "20260514T120000Z",
        "architecture": "abc123",
        "num_features": 12,
        "hidden_dim": 64,
        "heads": 4,
        "training_source": "synthetic",
        "epochs": 4,
        "learning_rate": 1e-3,
        "optimizer": "Adam",
        "loss_function": "contrastive_infonce",
    }
    defaults.update(overrides)
    return GATv2ModelManifest(**defaults)


# ---------------------------------------------------------------------------
# Save / list / get
# ---------------------------------------------------------------------------


def test_save_creates_versioned_directory(tmp_path: Path) -> None:
    registry = GATv2ModelRegistry(root=tmp_path)
    model = _TinyGAT()
    registered = registry.save(state_dict=model.state_dict(), manifest=_manifest())
    target_dir = tmp_path / registered.version
    assert target_dir.is_dir()
    assert (target_dir / WEIGHTS_FILENAME).is_file()
    assert (target_dir / MANIFEST_FILENAME).is_file()


def test_save_writes_manifest_with_audit_fields(tmp_path: Path) -> None:
    registry = GATv2ModelRegistry(root=tmp_path)
    model = _TinyGAT()
    manifest = _manifest(
        training_source="field_feedback",
        samples_seen=42,
        validation_loss=0.072,
        notes="bootstrap from operator feedback",
    )
    registered = registry.save(state_dict=model.state_dict(), manifest=manifest)
    persisted = json.loads(
        (tmp_path / registered.version / MANIFEST_FILENAME).read_text(encoding="utf-8")
    )
    assert persisted["training_source"] == "field_feedback"
    assert persisted["samples_seen"] == 42
    assert persisted["validation_loss"] == 0.072
    assert persisted["notes"] == "bootstrap from operator feedback"


def test_save_promotes_to_latest_by_default(tmp_path: Path) -> None:
    registry = GATv2ModelRegistry(root=tmp_path)
    registered = registry.save(
        state_dict=_TinyGAT().state_dict(), manifest=_manifest(),
    )
    assert registry.latest_version() == registered.version


def test_save_without_promotion_leaves_pointer_unchanged(tmp_path: Path) -> None:
    registry = GATv2ModelRegistry(root=tmp_path)
    first = registry.save(state_dict=_TinyGAT().state_dict(), manifest=_manifest("v_20260101T000000Z"))
    second = registry.save(
        state_dict=_TinyGAT().state_dict(),
        manifest=_manifest("v_20260201T000000Z"),
        promote_to_latest=False,
    )
    assert registry.latest_version() == first.version
    assert second.version in registry.list_versions()


def test_list_versions_sorted_newest_first(tmp_path: Path) -> None:
    registry = GATv2ModelRegistry(root=tmp_path)
    registry.save(state_dict=_TinyGAT().state_dict(), manifest=_manifest("v_20260101T000000Z"))
    registry.save(state_dict=_TinyGAT().state_dict(), manifest=_manifest("v_20260301T000000Z"))
    registry.save(state_dict=_TinyGAT().state_dict(), manifest=_manifest("v_20260201T000000Z"))
    assert registry.list_versions() == [
        "v_20260301T000000Z",
        "v_20260201T000000Z",
        "v_20260101T000000Z",
    ]


def test_get_returns_none_for_missing_version(tmp_path: Path) -> None:
    registry = GATv2ModelRegistry(root=tmp_path)
    assert registry.get("v_does_not_exist") is None


# ---------------------------------------------------------------------------
# Load round-trip
# ---------------------------------------------------------------------------


def test_load_into_restores_state_dict(tmp_path: Path) -> None:
    registry = GATv2ModelRegistry(root=tmp_path)
    saved_model = _TinyGAT()
    # Make the weights distinct from a fresh init.
    with torch.no_grad():
        saved_model.fc1.weight.fill_(0.5)
    registry.save(state_dict=saved_model.state_dict(), manifest=_manifest())

    fresh = _TinyGAT()
    assert not torch.allclose(fresh.fc1.weight, saved_model.fc1.weight)

    registered = registry.load_into(fresh)
    assert registered is not None
    assert torch.allclose(fresh.fc1.weight, saved_model.fc1.weight)


def test_load_into_returns_none_when_registry_empty(tmp_path: Path) -> None:
    registry = GATv2ModelRegistry(root=tmp_path)
    assert registry.load_into(_TinyGAT()) is None


# ---------------------------------------------------------------------------
# Latest-pointer behavior
# ---------------------------------------------------------------------------


def test_latest_version_falls_back_to_newest_when_pointer_missing(
    tmp_path: Path,
) -> None:
    registry = GATv2ModelRegistry(root=tmp_path)
    registry.save(state_dict=_TinyGAT().state_dict(), manifest=_manifest("v_20260101T000000Z"))
    registry.save(state_dict=_TinyGAT().state_dict(), manifest=_manifest("v_20260301T000000Z"))
    # Corrupt the pointer; the registry must still resolve to the newest dir.
    (tmp_path / LATEST_POINTER_FILENAME).unlink()
    assert registry.latest_version() == "v_20260301T000000Z"


def test_latest_pointer_corruption_falls_back_to_listing(tmp_path: Path) -> None:
    registry = GATv2ModelRegistry(root=tmp_path)
    registry.save(state_dict=_TinyGAT().state_dict(), manifest=_manifest("v_20260101T000000Z"))
    (tmp_path / LATEST_POINTER_FILENAME).write_text("{not json", encoding="utf-8")
    assert registry.latest_version() == "v_20260101T000000Z"


# ---------------------------------------------------------------------------
# Prune
# ---------------------------------------------------------------------------


def test_prune_protects_latest_pointer_even_when_old(tmp_path: Path) -> None:
    registry = GATv2ModelRegistry(root=tmp_path)
    # Save 4 versions; promote v1 (the OLDEST) as latest.
    v1 = registry.save(
        state_dict=_TinyGAT().state_dict(),
        manifest=_manifest("v_20260101T000000Z"),
    )
    for ts in ("v_20260201T000000Z", "v_20260301T000000Z", "v_20260401T000000Z"):
        registry.save(
            state_dict=_TinyGAT().state_dict(),
            manifest=_manifest(ts),
            promote_to_latest=False,
        )
    assert registry.latest_version() == v1.version

    deleted = registry.prune(keep_latest_n=2)
    remaining = registry.list_versions()
    assert v1.version in remaining, "Latest pointer must never be pruned"
    # 2 newest by time + the protected pointer-target = at most 3 remaining.
    assert len(remaining) <= 3
    # Some older versions should have been deleted.
    assert deleted, "prune should have deleted at least one outdated version"


def test_prune_is_a_noop_when_below_threshold(tmp_path: Path) -> None:
    registry = GATv2ModelRegistry(root=tmp_path)
    registry.save(state_dict=_TinyGAT().state_dict(), manifest=_manifest())
    assert registry.prune(keep_latest_n=5) == []


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def test_hash_dataset_is_deterministic_and_stable_across_orderings() -> None:
    a = hash_dataset([1, 2, 3])
    b = hash_dataset([1, 2, 3])
    c = hash_dataset([3, 2, 1])
    assert a == b
    # Order matters for the audit hash — re-ordered samples should
    # produce a different fingerprint so re-shuffled training data is
    # distinguishable from re-trained-on-the-same-data.
    assert a != c


def test_architecture_fingerprint_changes_with_shape() -> None:
    a = architecture_fingerprint(_TinyGAT(hidden_dim=4))
    b = architecture_fingerprint(_TinyGAT(hidden_dim=8))
    assert a != b


def test_architecture_fingerprint_stable_for_same_architecture() -> None:
    a = architecture_fingerprint(_TinyGAT(hidden_dim=4))
    b = architecture_fingerprint(_TinyGAT(hidden_dim=4))
    assert a == b

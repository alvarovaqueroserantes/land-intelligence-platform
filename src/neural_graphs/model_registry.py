"""TD-008 — file-based model registry for the GATv2 encoder.

The legacy GAT runtime cold-initialized a fresh `PhysicsInformedGAT` on
every pipeline run and never persisted the weights. This module is the
production-shape registry that lets a separate training job produce a
versioned weight file and the inference job warm-start from it.

Layout on disk::

    data/models/gatv2/
      latest.json                       <- pointer to the active version
      v_20260514T143000Z/
        weights.pt                      <- state_dict (torch.save)
        manifest.json                   <- training/eval metadata
      v_20260513T091200Z/
        weights.pt
        manifest.json
      ...

The registry is intentionally small and dependency-free (only `torch`
for the weight load/save). All metadata is JSON so the manifest is
auditable by hand and trivially diffable across versions.

Reference: docs-vault:docs/08-knowledge/wtb/report/2026-05-14_technical-debt.md TD-008.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping

logger = logging.getLogger("GATv2ModelRegistry")

WEIGHTS_FILENAME = "weights.pt"
MANIFEST_FILENAME = "manifest.json"
LATEST_POINTER_FILENAME = "latest.json"
VERSION_PREFIX = "v_"
VERSION_TS_FORMAT = "%Y%m%dT%H%M%SZ"


def default_registry_root() -> Path:
    """Resolve the registry root path.

    Honours `REOS_GATV2_MODEL_ROOT` for tests / multi-tenant deployments.
    Defaults to `<repo>/data/models/gatv2` so it lives next to the rest
    of the run-native artifacts.
    """
    override = os.getenv("REOS_GATV2_MODEL_ROOT", "").strip()
    if override:
        return Path(override)
    from src.config.settings import config

    return config.Paths.BASE_DIR / "data" / "models" / "gatv2"


# ---------------------------------------------------------------------------
# Manifest
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GATv2ModelManifest:
    """Per-version manifest written alongside the weight file.

    The fields cover the four things an auditor needs to answer "is this
    weight file safe to deploy?":

      1. **Identity**: version id, created_at, architecture hash.
      2. **Training**: training source, dataset hash, epoch counts,
         hyperparameters (learning rate, optimizer, loss function).
      3. **Performance**: validation loss, MAE/MSE on the
         ground-truth labels (from field feedback or RLAIF outcomes).
      4. **Lineage**: parent version (if this is a warm-start), run_ref
         that produced the training data, optional notes.
    """

    version: str
    created_at: str
    architecture: str
    num_features: int
    hidden_dim: int
    heads: int

    training_source: str = "synthetic"  # "synthetic" | "field_feedback" | "rlaif" | "manual"
    dataset_hash: str = ""
    parent_version: str | None = None
    run_ref: str | None = None

    epochs: int = 0
    learning_rate: float = 0.0
    optimizer: str = ""
    loss_function: str = ""

    validation_loss: float | None = None
    train_loss_final: float | None = None
    samples_seen: int = 0

    notes: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "GATv2ModelManifest":
        kwargs: dict[str, Any] = {}
        for key in cls.__dataclass_fields__:
            if key in payload:
                kwargs[key] = payload[key]
        return cls(**kwargs)


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RegisteredModel:
    """A registered version (weight path + manifest)."""

    version: str
    weights_path: Path
    manifest: GATv2ModelManifest


class GATv2ModelRegistry:
    """File-based versioned registry for the GATv2 encoder."""

    def __init__(self, root: Path | None = None) -> None:
        self.root = Path(root) if root is not None else default_registry_root()
        self.root.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Version id generation
    # ------------------------------------------------------------------

    @staticmethod
    def _generate_version_id() -> str:
        return VERSION_PREFIX + time.strftime(VERSION_TS_FORMAT, time.gmtime())

    @staticmethod
    def _is_version_dir(name: str) -> bool:
        return name.startswith(VERSION_PREFIX) and bool(
            re.match(r"^v_\d{8}T\d{6}Z(-\d+)?$", name)
        )

    # ------------------------------------------------------------------
    # Save
    # ------------------------------------------------------------------

    def save(
        self,
        *,
        state_dict: Mapping[str, Any],
        manifest: GATv2ModelManifest,
        promote_to_latest: bool = True,
    ) -> RegisteredModel:
        """Persist a new model version.

        ``promote_to_latest=True`` (default) updates `latest.json` to point
        at this version. Tests / canary deployments may save with
        ``promote_to_latest=False`` to register the artifact without
        switching the inference pointer.
        """
        # Defer the torch import so this module remains importable in
        # environments without a working torch install (e.g. doc builders).
        import torch

        version = manifest.version or self._generate_version_id()
        # Handle the rare same-second collision deterministically.
        target_dir = self.root / version
        suffix = 1
        while target_dir.exists():
            suffix += 1
            target_dir = self.root / f"{version}-{suffix}"
        target_dir.mkdir(parents=True)
        weights_path = target_dir / WEIGHTS_FILENAME

        # Persist atomically: write to .tmp then rename.
        tmp_weights = weights_path.with_suffix(weights_path.suffix + ".tmp")
        torch.save(dict(state_dict), tmp_weights)
        tmp_weights.replace(weights_path)

        recorded_manifest = manifest if manifest.version == target_dir.name else GATv2ModelManifest(
            **{**manifest.to_dict(), "version": target_dir.name},
        )
        manifest_path = target_dir / MANIFEST_FILENAME
        manifest_path.write_text(
            json.dumps(recorded_manifest.to_dict(), indent=2, default=str),
            encoding="utf-8",
        )

        if promote_to_latest:
            self._update_latest_pointer(target_dir.name)

        logger.info(
            "GATv2 model %s saved (training_source=%s, samples=%d, val_loss=%s)",
            target_dir.name,
            recorded_manifest.training_source,
            recorded_manifest.samples_seen,
            recorded_manifest.validation_loss,
        )
        return RegisteredModel(
            version=target_dir.name,
            weights_path=weights_path,
            manifest=recorded_manifest,
        )

    def _update_latest_pointer(self, version: str) -> None:
        pointer_path = self.root / LATEST_POINTER_FILENAME
        pointer_path.write_text(
            json.dumps(
                {
                    "version": version,
                    "promoted_at": time.strftime(VERSION_TS_FORMAT, time.gmtime()),
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    # ------------------------------------------------------------------
    # Read
    # ------------------------------------------------------------------

    def list_versions(self) -> list[str]:
        """Sorted (newest first) list of every persisted version."""
        if not self.root.exists():
            return []
        versions = [
            entry.name
            for entry in self.root.iterdir()
            if entry.is_dir() and self._is_version_dir(entry.name)
        ]
        return sorted(versions, reverse=True)

    def latest_version(self) -> str | None:
        """The version pointed at by `latest.json`, or the most recent
        directory if the pointer is missing."""
        pointer_path = self.root / LATEST_POINTER_FILENAME
        if pointer_path.exists():
            try:
                payload = json.loads(pointer_path.read_text(encoding="utf-8"))
                version = str(payload.get("version") or "").strip()
                if version and (self.root / version).is_dir():
                    return version
            except (OSError, json.JSONDecodeError) as exc:
                logger.warning("latest.json unreadable (%s) — falling back to listing.", exc)
        versions = self.list_versions()
        return versions[0] if versions else None

    def get(self, version: str) -> RegisteredModel | None:
        directory = self.root / version
        weights = directory / WEIGHTS_FILENAME
        manifest = directory / MANIFEST_FILENAME
        if not (directory.is_dir() and weights.exists() and manifest.exists()):
            return None
        try:
            payload = json.loads(manifest.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("Manifest %s unreadable (%s)", manifest, exc)
            return None
        return RegisteredModel(
            version=version,
            weights_path=weights,
            manifest=GATv2ModelManifest.from_dict(payload),
        )

    def latest(self) -> RegisteredModel | None:
        version = self.latest_version()
        if version is None:
            return None
        return self.get(version)

    # ------------------------------------------------------------------
    # Load into a model
    # ------------------------------------------------------------------

    def load_into(self, model: Any, *, version: str | None = None, strict: bool = True) -> RegisteredModel | None:
        """Load weights into an instantiated ``nn.Module``.

        Returns the registered model (so the caller can record the
        version in its run manifest), or ``None`` when no version is
        available — the caller is then free to cold-init.
        """
        import torch

        registered = self.get(version) if version else self.latest()
        if registered is None:
            return None
        state_dict = torch.load(registered.weights_path, map_location="cpu", weights_only=True)
        model.load_state_dict(state_dict, strict=strict)
        return registered

    # ------------------------------------------------------------------
    # Maintenance
    # ------------------------------------------------------------------

    def prune(self, keep_latest_n: int = 5) -> list[str]:
        """Delete all versions except the most recent ``keep_latest_n``.

        Returns the list of deleted version ids so callers can log them.
        Does NOT delete the currently-promoted-latest version even if it
        is older than the cutoff — guarding the inference path.
        """
        versions = self.list_versions()
        if len(versions) <= keep_latest_n:
            return []
        latest = self.latest_version()
        protected = set(versions[:keep_latest_n])
        if latest is not None:
            protected.add(latest)
        deleted: list[str] = []
        for version in versions:
            if version in protected:
                continue
            target = self.root / version
            try:
                for child in target.iterdir():
                    child.unlink()
                target.rmdir()
                deleted.append(version)
            except OSError as exc:
                logger.warning("Failed to prune %s (%s)", target, exc)
        return deleted


# ---------------------------------------------------------------------------
# Helpers (used by training/inference paths)
# ---------------------------------------------------------------------------


def hash_dataset(samples: list[Any]) -> str:
    """Deterministic hash of a training dataset for the manifest.

    Used to detect "have I already trained on this data?" without
    persisting the dataset itself. Hash inputs are stringified to keep
    the function dependency-free.
    """
    hasher = hashlib.sha256()
    for sample in samples:
        hasher.update(repr(sample).encode("utf-8"))
        hasher.update(b"\n")
    return hasher.hexdigest()[:16]


def architecture_fingerprint(model: Any) -> str:
    """Short fingerprint of the model architecture (layer names + shapes).

    Different fingerprints mean the architecture changed and the weight
    file should not be loaded into the new model. Mirrors the spirit of
    `state_dict` keys but is a single string fit for the manifest.
    """
    try:
        rows = []
        for name, param in model.state_dict().items():
            rows.append(f"{name}:{tuple(param.shape)}")
        joined = "|".join(rows)
        return hashlib.sha256(joined.encode("utf-8")).hexdigest()[:16]
    except Exception:  # noqa: BLE001 — defensive; fingerprint is metadata
        return "unknown"

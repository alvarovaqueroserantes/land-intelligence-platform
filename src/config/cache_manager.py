"""Stage cache, file materialization, and artifact manifest helpers."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import shutil
from typing import Any

from src.config.settings import config, read_json_file, utc_now_iso, write_json_file


def _stable_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def hash_payload(value: Any) -> str:
    return hashlib.sha256(_stable_json(value).encode("utf-8")).hexdigest()


def fingerprint_file(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"path": str(path), "exists": False}
    stat = path.stat()
    return {
        "path": str(path),
        "exists": True,
        "size": int(stat.st_size),
        "mtime_ns": int(stat.st_mtime_ns),
    }


def safe_package_versions(package_names: list[str]) -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    try:
        from importlib.metadata import version, PackageNotFoundError
    except Exception:  # pragma: no cover
        return {name: None for name in package_names}

    for name in package_names:
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = None
    return versions


def materialize_file(src: Path, dst: Path) -> str:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    try:
        os.link(src, dst)
        return "hardlink"
    except OSError:
        shutil.copy2(src, dst)
        return "copy"


@dataclass(frozen=True)
class StageCacheEntry:
    stage_name: str
    cache_key: str
    directory: Path
    manifest_path: Path

    def artifact_path(self, filename: str) -> Path:
        return self.directory / filename


class StageCacheManager:
    def __init__(self, cache_root: Path | None = None, policy: str | None = None):
        self.cache_root = Path(cache_root or config.Paths.CACHE_DIR)
        self.policy = str(policy or config.Runtime.CACHE_POLICY).lower()
        self.cache_root.mkdir(parents=True, exist_ok=True)

    def disabled(self) -> bool:
        return self.policy == "off"

    def entry(self, stage_name: str, cache_inputs: dict[str, Any]) -> StageCacheEntry:
        key = hash_payload(cache_inputs)
        stage_dir = self.cache_root / stage_name / key
        return StageCacheEntry(
            stage_name=stage_name,
            cache_key=key,
            directory=stage_dir,
            manifest_path=stage_dir / "cache_manifest.json",
        )

    def should_refresh(self) -> bool:
        return self.policy == "refresh"

    def is_hit(self, entry: StageCacheEntry, required_files: list[str]) -> bool:
        if self.disabled() or self.should_refresh():
            return False
        if not entry.manifest_path.exists():
            return False
        return all(entry.artifact_path(name).exists() for name in required_files)

    def read_manifest(self, entry: StageCacheEntry) -> dict[str, Any]:
        return read_json_file(entry.manifest_path, default={})

    def write_manifest(
        self,
        entry: StageCacheEntry,
        *,
        cache_inputs: dict[str, Any],
        artifacts: dict[str, Path],
        extra: dict[str, Any] | None = None,
    ) -> None:
        payload = {
            "stage_name": entry.stage_name,
            "cache_key": entry.cache_key,
            "created_at": utc_now_iso(),
            "cache_inputs": cache_inputs,
            "artifacts": {name: str(path) for name, path in artifacts.items()},
        }
        if extra:
            payload.update(extra)
        write_json_file(entry.manifest_path, payload)

    def materialize_into_run(
        self,
        entry: StageCacheEntry,
        *,
        files: dict[str, Path],
    ) -> dict[str, str]:
        modes: dict[str, str] = {}
        for artifact_name, target_path in files.items():
            modes[artifact_name] = materialize_file(entry.artifact_path(artifact_name), target_path)
        return modes


def write_artifact_manifest(
    manifest_path: Path,
    *,
    produced_files: dict[str, Path],
    materialization_modes: dict[str, str],
    cache_keys: dict[str, str | None],
    stage_telemetry: dict[str, Any],
    preflight: dict[str, Any],
    accelerator: dict[str, Any],
    bottleneck_summary: dict[str, Any] | None = None,
    dag_manifest: dict[str, Any] | None = None,
) -> None:
    payload = {
        "created_at": utc_now_iso(),
        "produced_files": {name: str(path) for name, path in produced_files.items()},
        "materialization_modes": materialization_modes,
        "cache_keys": cache_keys,
        "stage_telemetry": stage_telemetry,
        "preflight": preflight,
        "accelerator": accelerator,
    }
    if bottleneck_summary is not None:
        payload["bottleneck_summary"] = bottleneck_summary
    if dag_manifest is not None:
        payload["dag_manifest"] = dag_manifest
    write_json_file(manifest_path, payload)

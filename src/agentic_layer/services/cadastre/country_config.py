"""Central cadastre-registry loader (config/cadastre_registry.yaml).

Maps ISO-2 → cadastre config so a country gets authoritative land-registry
enrichment purely by data (no per-country code). A country pack may still inline
its own ``cadastre:`` block (which wins); otherwise this shared registry is used.
"""
from __future__ import annotations

import functools
import os
from pathlib import Path
from typing import Any

import yaml

from src.config.logger import get_logger

logger = get_logger("Cadastre.Config")


def _registry_path() -> Path:
    override = os.getenv("REOS_CADASTRE_REGISTRY_PATH", "").strip()
    if override:
        return Path(override)
    return Path(__file__).resolve().parents[4] / "config" / "cadastre_registry.yaml"


@functools.lru_cache(maxsize=1)
def _load_registry() -> dict[str, dict[str, Any]]:
    path = _registry_path()
    if not path.exists():
        return {}
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except Exception as exc:  # noqa: BLE001 — a bad file must not break discovery
        logger.warning("Cadastre registry unreadable (%s) — no cadastre configs loaded.", exc)
        return {}
    return {str(k).strip().upper(): v for k, v in data.items() if isinstance(v, dict)}


def cadastre_config_for(iso2: str | None) -> dict[str, Any] | None:
    """The cadastre config for a country, or ``None`` when none is registered."""
    if not iso2:
        return None
    return _load_registry().get(str(iso2).strip().upper())


def reset_cadastre_registry_cache() -> None:
    """Test helper — drop the cached registry so a new file/env is picked up."""
    _load_registry.cache_clear()


__all__ = ["cadastre_config_for", "reset_cadastre_registry_cache"]

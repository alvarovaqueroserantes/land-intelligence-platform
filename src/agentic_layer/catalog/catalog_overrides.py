"""Persisted per-agent catalog overrides — the generalisation of the old
model-only ``agent_overrides.py``.

The developer Agent Console writes a small JSON patch per agent to tune, at
runtime and across restarts, the operator-tunable fields the catalog exposes::

    {
      "market_sweep": {"tier": "medium", "role": "Bias toward brownfield sites."},
      "report_writer": {"model": "claude-opus-4-8"}
    }

Design contract (from the Phase-2 spec):

* **Storage** — ``data/runtime/agent_catalog_overrides.json`` (env-overridable),
  a superset of the legacy ``agent_model_overrides.json`` ``{name: model}`` file.
* **Legacy fold-on-read** — the old model-only file is read too and folded in as
  ``{name: {"model": <id>}}`` so a machine mid-migration keeps its pins. The new
  file wins on conflict.
* **lru_cache discipline** — the SEED catalog is cached; overrides are NOT baked
  into that cache. They are read *fresh* at each resolution site through a tiny
  5-second TTL cache that a write busts immediately, so a cockpit edit is visible
  within seconds without re-reading the JSON on every single LLM build.
* **Fail-soft** — any read/parse error degrades to "no overrides"; any write
  error returns ``False`` and never raises. A storage hiccup can never break a
  chat turn, a discovery run, or a tribunal.
"""

from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path
from threading import Lock
from typing import Any

from src.config.settings import config

logger = logging.getLogger(__name__)

_TTL_SECONDS = 5.0
_CACHE_LOCK = Lock()
_cache: dict[str, dict[str, Any]] | None = None
_cache_ts: float = 0.0
_cache_paths: tuple[str, str] | None = None

# Fields an operator may override (identity + topology are immutable).
OVERRIDABLE_FIELDS: frozenset[str] = frozenset(
    {"model", "tier", "role", "system_prompt", "tools", "stage"}
)


def overrides_path() -> Path:
    """The unified catalog-override JSON path (env-overridable).

    Resolution keeps test isolation intact: when only the *legacy*
    ``REOS_AGENT_OVERRIDES_PATH`` is pointed at a temp dir (the existing
    console-test convention), the new file lives beside it in the same dir."""
    override = os.getenv("REOS_AGENT_CATALOG_OVERRIDES_PATH", "").strip()
    if override:
        return Path(override)
    legacy = os.getenv("REOS_AGENT_OVERRIDES_PATH", "").strip()
    if legacy:
        return Path(legacy).parent / "agent_catalog_overrides.json"
    return config.Paths.BASE_DIR / "data" / "runtime" / "agent_catalog_overrides.json"


def legacy_overrides_path() -> Path:
    """The old model-only override JSON path (folded in on read)."""
    override = os.getenv("REOS_AGENT_OVERRIDES_PATH", "").strip()
    if override:
        return Path(override)
    return config.Paths.BASE_DIR / "data" / "runtime" / "agent_model_overrides.json"


def _read_legacy() -> dict[str, dict[str, Any]]:
    path = legacy_overrides_path()
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001 — a broken legacy file must not break reads
        logger.warning("legacy agent overrides read failed: %s", exc)
        return {}
    if not isinstance(data, dict):
        return {}
    out: dict[str, dict[str, Any]] = {}
    for name, model in data.items():
        if isinstance(model, str) and model.strip():
            out[str(name)] = {"model": model.strip()}
    return out


def _read_new() -> dict[str, dict[str, Any]]:
    path = overrides_path()
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        logger.warning("agent catalog overrides read failed: %s", exc)
        return {}
    if not isinstance(data, dict):
        return {}
    out: dict[str, dict[str, Any]] = {}
    for name, patch in data.items():
        if isinstance(patch, dict):
            clean = {k: v for k, v in patch.items() if k in OVERRIDABLE_FIELDS and v is not None}
            if clean:
                out[str(name)] = clean
        elif isinstance(patch, str) and patch.strip():
            # tolerate a bare model id (forward/backward friendly)
            out[str(name)] = {"model": patch.strip()}
    return out


def _load_merged() -> dict[str, dict[str, Any]]:
    """Merge the legacy (model-only) file with the new catalog-override file.

    The legacy file is folded in **only for agents the new file does not mention
    at all** — the first write for an agent migrates its legacy fields into the
    new file (``set_override`` reads this merged view before saving), after which
    the new file is authoritative for that agent. This makes ``clear_field`` /
    ``clear_override`` durable: a cleared field is not silently re-supplied by the
    stale legacy file."""
    legacy = _read_legacy()
    new = _read_new()
    merged: dict[str, dict[str, Any]] = {}
    for name, patch in legacy.items():
        if name not in new:  # legacy folded only when the new file has no entry
            merged[name] = dict(patch)
    for name, patch in new.items():
        merged[name] = dict(patch)  # new file authoritative for its agents
    return merged


def get_all_overrides(*, force: bool = False) -> dict[str, dict[str, Any]]:
    """All overrides, merged. TTL-cached (5s) so hot resolution sites don't
    re-read the JSON on every call, yet a cockpit edit lands within seconds.

    The cache is keyed on the resolved (new, legacy) paths as well as the TTL,
    so a test that repoints the override env vars never reads a stale cache."""
    global _cache, _cache_ts, _cache_paths
    now = time.monotonic()
    paths = (str(overrides_path()), str(legacy_overrides_path()))
    with _CACHE_LOCK:
        fresh = (
            not force
            and _cache is not None
            and _cache_paths == paths
            and (now - _cache_ts) < _TTL_SECONDS
        )
        if fresh:
            return {k: dict(v) for k, v in _cache.items()}
        merged = _load_merged()
        _cache = {k: dict(v) for k, v in merged.items()}
        _cache_ts = now
        _cache_paths = paths
        return {k: dict(v) for k, v in merged.items()}


def get_override(agent_name: str) -> dict[str, Any] | None:
    """The override patch dict for one agent (fresh within the 5s TTL), or None."""
    return get_all_overrides().get((agent_name or "").strip()) or None


def _bust_cache() -> None:
    global _cache, _cache_ts, _cache_paths
    with _CACHE_LOCK:
        _cache = None
        _cache_ts = 0.0
        _cache_paths = None


def _save(data: dict[str, dict[str, Any]]) -> bool:
    """Persist the full merged override snapshot to the NEW file, then consume the
    legacy file.

    ``data`` always comes from :func:`_load_merged`, so it already contains every
    legacy entry (migrated). Once the new file is written successfully we empty the
    legacy file so a later ``clear_override`` is durable — a stale legacy pin can
    never resurrect a cleared field."""
    try:
        path = overrides_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        # Prune empty patches so a cleared agent disappears entirely.
        clean = {k: v for k, v in data.items() if v}
        path.write_text(json.dumps(clean, indent=2, sort_keys=True), encoding="utf-8")
        _consume_legacy()
        _bust_cache()
        return True
    except Exception as exc:  # noqa: BLE001
        logger.warning("agent catalog overrides write failed: %s", exc)
        return False


def _consume_legacy() -> None:
    """Empty the legacy model-only file after its entries were migrated into the
    new file (best-effort; never raises)."""
    try:
        legacy = legacy_overrides_path()
        if legacy.exists() and legacy.read_text(encoding="utf-8").strip() not in ("", "{}"):
            legacy.write_text("{}", encoding="utf-8")
    except Exception as exc:  # noqa: BLE001
        logger.debug("legacy override consume skipped: %s", exc)


def set_override(agent_name: str, patch: dict[str, Any]) -> bool:
    """Merge ``patch`` into an agent's override (only overridable, non-None fields).

    Writes to the NEW unified file (the legacy file is read-only fold-in)."""
    name = (agent_name or "").strip()
    if not name:
        return False
    clean = {k: v for k, v in (patch or {}).items() if k in OVERRIDABLE_FIELDS and v is not None}
    if not clean:
        return False
    data = _load_merged()  # merge over legacy+new so a partial edit is preserved
    current = dict(data.get(name, {}))
    current.update(clean)
    data[name] = current
    return _save(data)


def set_model(agent_name: str, model_id: str) -> bool:
    """Convenience: pin only the model (back-compat with the old console)."""
    model = (model_id or "").strip()
    if not model:
        return False
    return set_override(agent_name, {"model": model})


def clear_override(agent_name: str) -> bool:
    """Remove an agent's entire override patch. Returns False when absent."""
    name = (agent_name or "").strip()
    data = _load_merged()
    if name not in data:
        return False
    data.pop(name, None)
    return _save(data)


def clear_field(agent_name: str, field: str) -> bool:
    """Remove a single field from an agent's override (e.g. just the model pin)."""
    name = (agent_name or "").strip()
    data = _load_merged()
    patch = dict(data.get(name, {}))
    if field not in patch:
        return False
    patch.pop(field, None)
    if patch:
        data[name] = patch
    else:
        data.pop(name, None)
    return _save(data)


__all__ = [
    "OVERRIDABLE_FIELDS",
    "overrides_path",
    "legacy_overrides_path",
    "get_all_overrides",
    "get_override",
    "set_override",
    "set_model",
    "clear_override",
    "clear_field",
]

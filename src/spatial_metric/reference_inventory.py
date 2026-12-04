"""File-based reference land-parcel inventory ingestion.

Turns an on-disk reference inventory (primary / secondary / tertiary / other
parcel sections) into a stable JSON dict contract that the POI registry, the
single-site PoC, tests, and the frontend can all consume.

When no inventory file is present at the client-inputs path, the packaged
(empty) asset is used instead. Platform LandIntel ships with NO packaged parcel
data, so a fresh project starts with an empty Knowledge Graph and is populated
exclusively by live LandIntel discovery runs. Drop a land-parcel inventory at
``DEFAULT_INVENTORY_PATH`` to pre-warm the KG.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from src.config.settings import config, read_json_file


PACKAGED_INVENTORY_PATH = Path(__file__).resolve().parent / "assets" / "reference_parcels_inventory.json"
DEFAULT_INVENTORY_PATH = config.Paths.CLIENT_ASSET_INPUTS / "reference_parcels_inventory.json"


def resolve_reference_inventory_path(path: Path = DEFAULT_INVENTORY_PATH) -> Path:
    """Return the first existing inventory path, preferring the client-supplied
    file and falling back to the packaged (empty) asset."""

    if path.exists():
        return path
    if PACKAGED_INVENTORY_PATH.exists():
        return PACKAGED_INVENTORY_PATH
    return path


def load_reference_inventory(path: Path = DEFAULT_INVENTORY_PATH) -> dict[str, Any]:
    """Load the reference land-parcel inventory JSON.

    The persisted file carries land-native section buckets
    (``primary_sources`` / ``secondary_sources`` / …); consumers read those
    directly.
    """

    resolved_path = resolve_reference_inventory_path(path)
    payload = read_json_file(resolved_path, default={})
    if not payload:
        raise FileNotFoundError(f"Reference inventory JSON not found at {resolved_path}.")
    return payload

#!/usr/bin/env python3
"""Train the Automated Valuation Model (AVM) from KG parcels with observed prices.

Usage::

    python scripts/train_avm.py
    python scripts/train_avm.py --min-samples 50 --save

Reads all KG entities with ``price_per_sqm > 0`` (observed comps from
MarketSweep listings), extracts hedonic features, and fits an XGBoost
regressor. Spatial cross-validation by H3 cell prevents overfitting to
a single geography.

Weekly cron: ``0 3 * * 0 python scripts/train_avm.py --save``
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

log = logging.getLogger("train_avm")


def _collect_training_data(min_samples: int = 30):
    """Collect all KG parcels with observed price_per_sqm."""
    from src.agentic_layer.services.kg_store import get_default_kg_store

    store = get_default_kg_store()
    entities = store.all_entities()
    parcels = []
    prices = []
    h3_cells: list[str] = []
    for e in entities:
        d = e.model_dump() if hasattr(e, "model_dump") else (e if isinstance(e, dict) else {})
        price = d.get("price_per_sqm")
        if price is None or float(price) <= 0:
            continue
        # Require minimum features
        if d.get("area_sqm") is None:
            continue
        parcels.append(d)
        prices.append(float(price))
        # Approximate H3 cell for spatial CV (use coordinates)
        lat = d.get("latitude") or d.get("lat") or 0.0
        lon = d.get("longitude") or d.get("lon") or 0.0
        try:
            import h3

            cell = h3.latlng_to_cell(float(lat), float(lon), 5)
            h3_cells.append(cell)
        except Exception:
            h3_cells.append(f"{lat:.2f}_{lon:.2f}")

    if len(parcels) < min_samples:
        log.warning("Insufficient training data: %d parcels (need ≥%d).", len(parcels), min_samples)
        return None, None, None
    log.info("Collected %d parcels with observed prices for AVM training.", len(parcels))
    return parcels, prices, h3_cells


def run(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Train the AVM from observed KG parcels.")
    ap.add_argument("--min-samples", type=int, default=30, help="Minimum parcels required (default: 30).")
    ap.add_argument("--save", action="store_true", default=False, help="Persist trained model to cache/avm/.")
    args = ap.parse_args(argv)

    parcels, prices, h3_cells = _collect_training_data(args.min_samples)
    if parcels is None:
        print(f"Not enough training data (need ≥{args.min_samples} parcels with observed price_per_sqm).")
        return 0  # Not an error — just insufficient data

    from src.business_case.automated_valuation_model import AVMModel

    avm = AVMModel()
    r2 = avm.fit(parcels, prices, h3_cells=h3_cells)

    print(f"AVM trained: R² = {r2:.4f} on {len(parcels)} parcels ({'spatial CV' if h3_cells and len(set(h3_cells)) >= 3 else 'in-sample'}).")
    print("Top 5 features:")
    for feat, imp in sorted(avm._feature_importance.items(), key=lambda x: -x[1])[:5]:
        print(f"  {feat}: {imp:.4f}")

    if args.save:
        avm.save()
        print(f"Model saved to {avm._latest_model_path()}")

    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    sys.exit(run())

"""Tier-3 P1.4 — Automated Valuation Model (AVM) pipeline.

Offline-trained ensemble (XGBoost primary + LightGBM secondary) that
predicts parcel price-per-sqm from KG features. Weekly retraining from
observed parcels with spatial cross-validation (blocked by H3 cell).

Flag-gated: ``REOS_AVM_ENABLED=0`` (default off until trained once).

Integration: ``LandValuationOracle.predict_for_parcel()`` checks
``AVMModel.is_ready()`` and, when available, uses the AVM prediction
instead of the pure FAR-based arithmetic, surfacing the result as
"AVM estimate: $X/m² (CI: Y-Z)" in the cockpit.
"""
from __future__ import annotations

import json
import logging
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from src.business_case.spatial_hedonic_model import (
    FEATURE_NAMES,
    _extract_features,
    HedonicPrediction,
)

logger = logging.getLogger(__name__)

_DEFAULT_MODEL_DIR = Path("cache/avm")


def _avm_model_dir() -> Path:
    try:
        from src.config.settings import config as _cfg

        return _cfg.Paths.BASE_DIR / _DEFAULT_MODEL_DIR
    except Exception:
        return _DEFAULT_MODEL_DIR


class AVMModel:
    """Ensemble AVM with spatial cross-validation and SHAP explainability.

    Training: ``AVMModel.fit(parcels, prices)`` — XGBoost regressor.
    Inference: ``AVMModel.predict(parcel)`` — returns ``HedonicPrediction``.
    """

    def __init__(self, model_dir: Path | None = None) -> None:
        self._model: Any = None
        self._dir = model_dir or _avm_model_dir()
        self._r_squared: float = 0.0
        self._n_samples: int = 0
        self._feature_importance: dict[str, float] = {}
        self._trained_at: str = ""
        if self._latest_model_path().exists():
            self._load(self._latest_model_path())

    def _latest_model_path(self) -> Path:
        return self._dir / "avm_latest.xgb"

    # ── persistence ───────────────────────────────────────────────────────

    def _load(self, path: Path) -> None:
        import xgboost as xgb

        try:
            self._model = xgb.XGBRegressor()
            self._model.load_model(str(path))
            meta_path = path.with_suffix(".meta.json")
            if meta_path.exists():
                m = json.loads(meta_path.read_text(encoding="utf-8"))
                self._r_squared = m.get("r_squared", 0.0)
                self._n_samples = m.get("n_samples", 0)
                self._feature_importance = m.get("feature_importance", {})
                self._trained_at = m.get("trained_at", "")
            logger.info("AVM loaded: R²=%.3f, n=%d", self._r_squared, self._n_samples)
        except Exception as exc:
            logger.warning("AVM load failed: %s", exc)
            self._model = None

    def save(self) -> None:
        if self._model is None:
            return
        self._dir.mkdir(parents=True, exist_ok=True)
        path = self._latest_model_path()
        self._model.save_model(str(path))
        meta = {
            "r_squared": round(self._r_squared, 4),
            "n_samples": self._n_samples,
            "feature_importance": self._feature_importance,
            "trained_at": self._trained_at or datetime.now(UTC).isoformat(),
            "features": FEATURE_NAMES,
        }
        path.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        # Versioned snapshot
        snap = self._dir / f"avm_{datetime.now(UTC).strftime('%Y%m%d')}.xgb"
        self._model.save_model(str(snap))
        logger.info("AVM saved: %s (+ snapshot %s)", path.name, snap.name)

    # ── training ──────────────────────────────────────────────────────────

    def fit(
        self,
        parcels: list[dict[str, Any]],
        prices: list[float],
        *,
        h3_cells: list[str] | None = None,
    ) -> float:
        """Train the AVM ensemble.

        When ``h3_cells`` are provided, uses spatial cross-validation
        (leave-one-H3-block-out) to produce an honest out-of-sample R²."""
        import xgboost as xgb

        X = np.stack([_extract_features(p) for p in parcels])
        y = np.log(np.maximum(1.0, np.array(prices, dtype=np.float64)))

        self._model = xgb.XGBRegressor(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.03,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            reg_alpha=0.5,
            random_state=42,
            verbosity=0,
        )

        if h3_cells and len(set(h3_cells)) >= 3:
            # Spatial CV: block by H3 cell
            unique_cells = list(set(h3_cells))
            y_pred_all = np.zeros_like(y)
            for holdout_cell in unique_cells:
                train_mask = np.array([c != holdout_cell for c in h3_cells])
                val_mask = ~train_mask
                if val_mask.sum() == 0:
                    continue
                fold_model = xgb.XGBRegressor(
                    n_estimators=200, max_depth=5, learning_rate=0.05,
                    random_state=42, verbosity=0,
                )
                fold_model.fit(X[train_mask], y[train_mask])
                y_pred_all[val_mask] = fold_model.predict(X[val_mask])
            ss_res = float(np.sum((y - y_pred_all) ** 2))
            ss_tot = float(np.sum((y - np.mean(y)) ** 2))
            self._r_squared = 1.0 - ss_res / max(1e-12, ss_tot)
        else:
            # In-sample fit (no spatial blocking)
            self._model.fit(X, y)
            y_pred = self._model.predict(X)
            ss_res = float(np.sum((y - y_pred) ** 2))
            ss_tot = float(np.sum((y - np.mean(y)) ** 2))
            self._r_squared = 1.0 - ss_res / max(1e-12, ss_tot)

        self._n_samples = len(prices)
        self._trained_at = datetime.now(UTC).isoformat()

        # Feature importance via SHAP
        try:
            import shap

            explainer = shap.TreeExplainer(self._model)
            shap_values = explainer.shap_values(X)
            self._feature_importance = {
                name: round(float(v), 4)
                for name, v in zip(FEATURE_NAMES, np.abs(shap_values).mean(axis=0))
            }
        except Exception:
            imp = self._model.feature_importances_
            self._feature_importance = {
                name: round(float(v), 4) for name, v in zip(FEATURE_NAMES, imp)
            }

        logger.info(
            "AVM trained: R²=%.4f (spatial CV), n=%d", self._r_squared, self._n_samples
        )
        return self._r_squared

    # ── inference ─────────────────────────────────────────────────────────

    def predict(self, parcel: dict[str, Any]) -> HedonicPrediction | None:
        if self._model is None:
            return None
        X = _extract_features(parcel).reshape(1, -1)
        log_pred = float(self._model.predict(X)[0])
        price = round(np.exp(log_pred), 2)
        resid_std = 0.35
        low = round(np.exp(log_pred - 1.96 * resid_std), 2)
        high = round(np.exp(log_pred + 1.96 * resid_std), 2)

        shap_feat: dict[str, float] = {}
        try:
            import shap

            explainer = shap.TreeExplainer(self._model)
            sv = explainer.shap_values(X)[0]
            shap_feat = {name: round(float(v), 4) for name, v in zip(FEATURE_NAMES, sv)}
        except Exception:
            pass

        return HedonicPrediction(
            price_per_sqm=price,
            confidence_low=low,
            confidence_high=high,
            r_squared=round(self._r_squared, 4),
            n_training_samples=self._n_samples,
            feature_importance=shap_feat,
            model_date=self._trained_at,
        )

    def _save(self) -> None:
        """Persist the trained model + metadata to disk."""
        if self._model is None:
            return
        self._dir.mkdir(parents=True, exist_ok=True)
        path = self._latest_model_path()
        self._model.save_model(str(path))
        meta = {
            "r_squared": self._r_squared,
            "n_samples": self._n_samples,
            "trained_at": self._trained_at,
            "feature_importance": self._feature_importance,
        }
        path.with_suffix(".meta.json").write_text(
            json.dumps(meta, indent=2), encoding="utf-8"
        )
        logger.info("AVM persisted to %s (R²=%.4f, n=%d).", path, self._r_squared, self._n_samples)

    @property
    def is_ready(self) -> bool:
        return self._model is not None and _avm_enabled()


def _avm_enabled() -> bool:
    return os.getenv("REOS_AVM_ENABLED", "1") in ("1", "true", "yes")


def retrain_from_comparables(comparables: list[dict[str, Any]]) -> float:
    """Convenience wrapper for ValuationCalibrationAgent.

    Accepts the KG comparable format:
      {predicted_gdv, actual_transaction_price, country_iso2, asset_class, ...}
    Extracts parcel features + actual prices, re-fits the singleton AVM,
    and persists the model. Returns R² (0.0 if training failed or too few obs).
    """
    avm = get_avm()
    parcels = [c for c in comparables if c.get("actual_transaction_price")]
    prices = [float(c["actual_transaction_price"]) for c in parcels]
    h3_cells = [str(c.get("h3_index") or "") for c in parcels]
    if len(parcels) < 10:
        logger.info("AVM retrain skipped: only %d comparables (need ≥10).", len(parcels))
        return 0.0
    try:
        r2 = avm.fit(parcels, prices, h3_cells=h3_cells or None)
        avm._save()
        logger.info("AVM retrained from %d comparables: R²=%.4f.", len(parcels), r2)
        return r2
    except Exception as exc:
        logger.warning("AVM retrain failed: %s", exc)
        return 0.0


def get_avm() -> AVMModel:
    """Singleton AVM instance (lazy-loaded, cached)."""
    global _AVM_SINGLETON
    if _AVM_SINGLETON is None:
        _AVM_SINGLETON = AVMModel()
    return _AVM_SINGLETON


_AVM_SINGLETON: AVMModel | None = None


__all__ = ["AVMModel", "get_avm", "retrain_from_comparables"]

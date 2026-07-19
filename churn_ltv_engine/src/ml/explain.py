"""
explain.py — SHAP-based model explainability.

Provides per-prediction feature attribution so the API can return
human-readable explanations alongside churn probabilities.

Usage
-----
    from src.ml.explain import ChurnExplainer
    explainer = ChurnExplainer()
    top_features = explainer.top_features(X_row, n=5)
"""
import json
import logging
from typing import Dict, List

import joblib
import numpy as np
import pandas as pd
import shap

from src.config import settings

logger = logging.getLogger(__name__)


class ChurnExplainer:
    """
    Wrapper around SHAP TreeExplainer for the XGBoost churn model.

    Lazy-loads model and feature names on first use.
    """

    _explainer = None   # singleton SHAP explainer
    _feature_names: List[str] = []

    def __init__(self) -> None:
        self._load()

    def _load(self) -> None:
        if not settings.churn_model_path.exists():
            logger.warning("Churn model not found at %s. Train it first.", settings.churn_model_path)
            return
        model = joblib.load(settings.churn_model_path)
        self._explainer = shap.TreeExplainer(model)

        if settings.feature_names_path.exists():
            self._feature_names = joblib.load(settings.feature_names_path)
        logger.info("SHAP TreeExplainer loaded.")

    def top_features(
        self,
        X: np.ndarray,
        n: int = 5,
    ) -> List[Dict[str, float]]:
        """
        Return the top-N features driving the churn prediction for a single row.

        Parameters
        ----------
        X : shape (1, n_features)  — preprocessed feature vector
        n : number of top features to return

        Returns
        -------
        List of dicts: [{"feature": "...", "shap_value": 0.123, "direction": "increases_churn"}, ...]
        """
        if self._explainer is None:
            return []

        shap_values = self._explainer.shap_values(X)

        # For binary classification shap_values may be a list [neg_class, pos_class] or 3D numpy array
        if isinstance(shap_values, list):
            sv = shap_values[1][0]
        elif isinstance(shap_values, np.ndarray) and shap_values.ndim == 3:
            sv = shap_values[0, :, 1]
        else:
            sv = shap_values[0] if shap_values.ndim > 1 else shap_values

        # Pair feature names with SHAP values
        names = self._feature_names if self._feature_names else [f"f{i}" for i in range(len(sv))]
        pairs = sorted(zip(names, sv.tolist()), key=lambda x: abs(x[1]), reverse=True)

        result = []
        for feat, val in pairs[:n]:
            result.append({
                "feature": feat,
                "shap_value": round(val, 4),
                "direction": "increases_churn" if val > 0 else "decreases_churn",
            })
        return result

    def global_feature_importance(self, X: pd.DataFrame, n: int = 15) -> Dict[str, float]:
        """
        Compute mean absolute SHAP values over a dataset → global importance.

        Parameters
        ----------
        X : full feature DataFrame
        n : number of top features

        Returns
        -------
        Dict of {feature_name: mean_abs_shap_value}
        """
        if self._explainer is None:
            return {}

        shap_values = self._explainer.shap_values(X.values)
        if isinstance(shap_values, list):
            sv = shap_values[1]
        elif isinstance(shap_values, np.ndarray) and shap_values.ndim == 3:
            sv = shap_values[:, :, 1]
        else:
            sv = shap_values

        mean_abs = np.abs(sv).mean(axis=0)
        names = self._feature_names if self._feature_names else list(X.columns)
        pairs = sorted(zip(names, mean_abs.tolist()), key=lambda x: x[1], reverse=True)
        return {feat: round(val, 4) for feat, val in pairs[:n]}


# ── Singleton instance (lazy) ─────────────────────────────────────────────────
_explainer_instance: ChurnExplainer | None = None


def get_explainer() -> ChurnExplainer:
    """Return a module-level singleton ChurnExplainer."""
    global _explainer_instance
    if _explainer_instance is None:
        _explainer_instance = ChurnExplainer()
    return _explainer_instance

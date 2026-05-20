"""
analytics/explain.py
--------------------
Two explainability classes:
  - Explainer       : original Z-score-based explainer (preserved for /api/input)
  - SHAPExplainer   : new SHAP TreeExplainer for /api/stream_input
"""
from typing import Dict, List, Any
import numpy as np
import pandas as pd


# ═══════════════════════════════════════════════════════════════════════════
# Original Z-score explainer — keeps legacy endpoint working
# ═══════════════════════════════════════════════════════════════════════════
class Explainer:
    def __init__(self):
        from sklearn.preprocessing import StandardScaler
        self.scaler = StandardScaler()
        self.fitted = False
        self.feature_names: List[str] = []

    def fit_reference(self, X: pd.DataFrame):
        self.feature_names = list(X.columns)
        self.scaler.fit(X.values)
        self.fitted = True

    def explain(self, features: Dict[str, float], models=None) -> Dict:
        if not self.fitted or not self.feature_names:
            return {
                "top_factors": [],
                "details": {k: float(v) for k, v in features.items()},
            }
        x     = np.array([[features.get(f, 0.0) for f in self.feature_names]])
        z     = self.scaler.transform(x)[0]
        abs_z = np.abs(z)
        idxs  = np.argsort(-abs_z)[:5]
        top   = []
        for i in idxs:
            f = self.feature_names[i]
            top.append({
                "feature": f,
                "z": float(z[i]),
                "abs_z": float(abs_z[i]),
                "value": float(features.get(f, 0.0)),
            })
        return {
            "top_factors": top,
            "details": {k: float(v) for k, v in features.items()},
        }


# ═══════════════════════════════════════════════════════════════════════════
# SHAP-based explainer — powers the new /api/stream_input endpoint
# ═══════════════════════════════════════════════════════════════════════════
class SHAPExplainer:
    """
    Wraps shap.TreeExplainer to explain individual XGBoost predictions.

    Usage:
        explainer = SHAPExplainer()
        explainer.fit(xgb_model, X_background_numpy)
        result = explainer.explain_instance(feature_dict, feature_names)
    """

    def __init__(self):
        self._explainer = None
        self._feature_names: List[str] = []

    def fit(self, model: Any, X_background: np.ndarray, feature_names: List[str]) -> None:
        """
        Build a TreeExplainer from the trained XGBoost model.

        Args:
            model:          Trained XGBoost model (XGBClassifier)
            X_background:   Background dataset (numpy array, used for expected value)
            feature_names:  List of feature names matching column order in X_background
        """
        try:
            import shap  # type: ignore
        except ImportError:
            raise ImportError("Please install shap: pip install shap")

        self._feature_names = list(feature_names)
        self._explainer = shap.TreeExplainer(model, data=X_background, feature_perturbation="interventional")

    def explain_instance(
        self,
        features_dict: Dict[str, float],
        top_n: int = 5,
    ) -> List[Dict[str, Any]]:
        """
        Compute SHAP values for a single prediction instance.

        Args:
            features_dict:  Dict mapping feature name → value
            top_n:          Number of top contributors to return

        Returns:
            List of dicts: [{feature, shap_value, direction, value}, ...]
            sorted by |shap_value| descending
        """
        if self._explainer is None:
            raise RuntimeError("SHAPExplainer not fitted. Call fit() first.")

        # Build input array in correct column order
        x = np.array([[features_dict.get(f, 0.0) for f in self._feature_names]], dtype=np.float32)

        # shap_values for binary classifier: list of 2 arrays [class0, class1]
        shap_vals = self._explainer.shap_values(x)

        # For binary XGBoost, shap_values may be a 2D array (single output) or list
        if isinstance(shap_vals, list):
            # Take class-1 (positive/risk) shap values
            sv = shap_vals[1][0]
        else:
            sv = shap_vals[0]

        abs_sv = np.abs(sv)
        idxs   = np.argsort(-abs_sv)[:top_n]

        contributors = []
        for i in idxs:
            contributors.append({
                "feature":    self._feature_names[i],
                "shap_value": float(round(sv[i], 6)),
                "direction":  "increases_risk" if sv[i] > 0 else "decreases_risk",
                "value":      float(round(features_dict.get(self._feature_names[i], 0.0), 4)),
            })

        return contributors

    @property
    def is_fitted(self) -> bool:
        return self._explainer is not None

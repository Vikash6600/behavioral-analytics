"""
analytics/xgb_improved.py
--------------------------
XGBoost model training and inference.

Original functions (predict_proba_improved, train_improved_xgb) are preserved.
New additions for the streaming pipeline:
  - train_stream_xgb()     : train on streaming features
  - load_stream_model()    : load saved streaming model + metadata
  - predict_stream()       : single-instance probability for streaming endpoint
"""
import os
import json
import time
import numpy as np
import joblib
from typing import Dict, Any, List, Tuple


def _import_xgb_classifier():
    try:
        from xgboost import XGBClassifier  # type: ignore
    except Exception:
        from xgboost.sklearn import XGBClassifier  # type: ignore
    return XGBClassifier


# ═══════════════════════════════════════════════════════════════════════════
# Original training & inference (legacy endpoint — unchanged)
# ═══════════════════════════════════════════════════════════════════════════
def train_improved_xgb(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    feature_names,
    art_dir: str,
) -> Dict[str, Any]:
    XGBClassifier = _import_xgb_classifier()
    t_all_start = time.perf_counter()
    xgb = XGBClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.1,
        subsample=0.9,
        colsample_bytree=0.9,
        reg_lambda=1.0,
        n_jobs=-1,
        random_state=42,
        tree_method="hist",
        eval_metric="logloss",
    )
    xgb.fit(X_train, y_train)

    t1 = time.perf_counter()
    prob_improved = xgb.predict_proba(X_test)[:, 1]
    t_imp = time.perf_counter() - t1
    y_pred_improved = (prob_improved >= 0.5).astype(int)

    from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

    acc_i  = accuracy_score(y_test, y_pred_improved)
    prec_i, rec_i, f1_i, _ = precision_recall_fscore_support(
        y_test, y_pred_improved, average="binary", zero_division=0
    )
    cm_i = confusion_matrix(y_test, y_pred_improved).tolist()
    improve_time_sec = time.perf_counter() - t_all_start

    joblib.dump(xgb, os.path.join(art_dir, "improved_model.joblib"))
    json.dump(
        {
            "model_type": "xgb",
            "feature_names": list(feature_names),
            "params": {
                "n_estimators": 200,
                "max_depth": 4,
                "learning_rate": 0.1,
                "subsample": 0.9,
                "colsample_bytree": 0.9,
                "reg_lambda": 1.0,
                "tree_method": "hist",
            },
        },
        open(os.path.join(art_dir, "improved_meta.json"), "w"),
    )

    return {
        "prob": prob_improved,
        "y_pred": y_pred_improved,
        "avg_pred_time_ms": float((t_imp / len(X_test)) * 1000.0),
        "train_time_sec": float(improve_time_sec),
        "metrics": {
            "accuracy":  float(acc_i),
            "precision": float(prec_i),
            "recall":    float(rec_i),
            "f1":        float(f1_i),
            "confusion_matrix": cm_i,
        },
    }


def predict_proba_improved(X: np.ndarray, art_dir: str) -> np.ndarray:
    meta_path = os.path.join(art_dir, "improved_meta.json")
    if not os.path.exists(meta_path):
        raise FileNotFoundError("Improved model metadata not found")
    meta = json.load(open(meta_path, "r"))
    if meta.get("model_type") != "xgb":
        raise ValueError("Improved model is not XGBoost")
    model = joblib.load(os.path.join(art_dir, "improved_model.joblib"))
    return model.predict_proba(X)[:, 1]


# ═══════════════════════════════════════════════════════════════════════════
# Streaming model — new functions for /api/stream_input
# ═══════════════════════════════════════════════════════════════════════════
def train_stream_xgb(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    feature_names: List[str],
    art_dir: str,
) -> Dict[str, Any]:
    """
    Train XGBoost on streaming features and persist as stream_model.joblib.
    Also saves a background sample (for SHAP) as stream_background.npy.
    """
    XGBClassifier = _import_xgb_classifier()
    t_start = time.perf_counter()

    model = XGBClassifier(
        n_estimators=150,
        max_depth=4,
        learning_rate=0.1,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_lambda=1.0,
        n_jobs=-1,
        random_state=42,
        tree_method="hist",
        eval_metric="logloss",
    )
    model.fit(X_train, y_train)

    prob = model.predict_proba(X_test)[:, 1]
    y_pred = (prob >= 0.5).astype(int)

    from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

    acc  = accuracy_score(y_test, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_test, y_pred, average="binary", zero_division=0
    )
    cm = confusion_matrix(y_test, y_pred).tolist()
    train_time = time.perf_counter() - t_start

    # Persist model
    joblib.dump(model, os.path.join(art_dir, "stream_model.joblib"))

    # Save metadata
    json.dump(
        {
            "model_type": "xgb_stream",
            "feature_names": list(feature_names),
            "params": {
                "n_estimators": 150,
                "max_depth": 4,
                "learning_rate": 0.1,
            },
        },
        open(os.path.join(art_dir, "stream_meta.json"), "w"),
    )

    # Save a background sample for SHAP (up to 200 rows from training set)
    bg = X_train[:200] if len(X_train) > 200 else X_train
    np.save(os.path.join(art_dir, "stream_background.npy"), bg.astype(np.float32))

    return {
        "model": model,
        "train_time_sec": float(train_time),
        "metrics": {
            "accuracy":  float(acc),
            "precision": float(prec),
            "recall":    float(rec),
            "f1":        float(f1),
            "confusion_matrix": cm,
        },
    }


def load_stream_model(art_dir: str) -> Tuple[Any, List[str], np.ndarray]:
    """
    Load the streaming XGBoost model, feature names, and SHAP background data.

    Returns:
        (model, feature_names, X_background)
    """
    meta_path = os.path.join(art_dir, "stream_meta.json")
    model_path = os.path.join(art_dir, "stream_model.joblib")
    bg_path = os.path.join(art_dir, "stream_background.npy")

    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Streaming model not found at {model_path}\n"
            "Run: python train_stream_model.py"
        )

    meta = json.load(open(meta_path, "r"))
    model = joblib.load(model_path)
    X_bg  = np.load(bg_path).astype(np.float32) if os.path.exists(bg_path) else np.zeros((1, len(meta["feature_names"])), dtype=np.float32)

    return model, meta["feature_names"], X_bg


def predict_stream(
    features_dict: Dict[str, float],
    model: Any,
    feature_names: List[str],
) -> float:
    """
    Run a single prediction for the streaming endpoint.

    Args:
        features_dict:  Dict mapping feature name → float value
        model:          Loaded XGBoost model
        feature_names:  Feature column order the model was trained with

    Returns:
        Risk probability [0, 1]
    """
    x = np.array([[features_dict.get(f, 0.0) for f in feature_names]], dtype=np.float32)
    prob = model.predict_proba(x)[0, 1]
    return float(prob)

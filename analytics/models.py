from typing import Dict, Any
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, learning_curve
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

class ModelManager:
    def __init__(self):
        self.models: Dict[str, Any] = {}
        self.is_trained: bool = False
        self.latest_report: Dict[str, Any] = {}
        self.feature_names = None

    def _build_models(self):
        lr = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, n_jobs=None))
        ])
        rf = RandomForestClassifier(n_estimators=200, random_state=42, max_depth=None)
        svm = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", SVC(kernel='rbf', probability=True, C=1.5, gamma='scale', random_state=42))
        ])
        return {
            "LogisticRegression": lr,
            "RandomForest": rf,
            "SVM": svm
        }

    def train_and_evaluate(self, X: pd.DataFrame, y: pd.Series) -> Dict[str, Any]:
        self.feature_names = list(X.columns)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.25, random_state=42, stratify=y
        )
        models = self._build_models()
        report = {"models": {}, "comparison": []}

        for name, model in models.items():
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            y_prob = None
            try:
                y_prob = model.predict_proba(X_test)[:, 1]
            except Exception:
                # Some models may not support predict_proba
                pass

            acc = accuracy_score(y_test, y_pred)
            precision, recall, f1, _ = precision_recall_fscore_support(
                y_test, y_pred, average='binary', zero_division=0
            )
            cm = confusion_matrix(y_test, y_pred).tolist()

            # Learning curves (error trend)
            train_sizes, train_scores, test_scores = learning_curve(
                model, X, y, cv=5, scoring='accuracy', n_jobs=None,
                train_sizes=np.linspace(0.2, 1.0, 5)
            )
            train_error = (1 - train_scores).mean(axis=1).tolist()
            test_error = (1 - test_scores).mean(axis=1).tolist()

            report["models"][name] = {
                "accuracy": float(acc),
                "precision": float(precision),
                "recall": float(recall),
                "f1": float(f1),
                "confusion_matrix": cm,
                "learning_curve": {
                    "train_sizes": train_sizes.tolist(),
                    "train_error": train_error,
                    "test_error": test_error
                }
            }
            report["comparison"].append({"model": name, "accuracy": float(acc)})

        # Sort comparison by accuracy desc
        report["comparison"].sort(key=lambda d: d["accuracy"], reverse=True)

        self.models = models
        self.is_trained = True
        self.latest_report = report
        return report

    def predict_proba(self, features: Dict[str, float]) -> Dict[str, float]:
        if not self.is_trained:
            return {}
        X = np.array([[features.get(f, 0.0) for f in self.feature_names]])
        preds = {}
        for name, model in self.models.items():
            try:
                p = model.predict_proba(X)[:, 1][0]
            except Exception:
                # Fallback: convert decision_function to prob-like via logistic
                try:
                    df = model.decision_function(X)[0]
                    p = 1 / (1 + np.exp(-df))
                except Exception:
                    p = 0.5
            preds[name] = float(p)
        return preds

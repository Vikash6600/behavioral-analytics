from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
import numpy as np
import tensorflow as tf # Optional, but user asked for PyTorch LSTM?
# Prompt said: "BASELINE MODELS: ... LSTM (behavior-only)"
# I can implement a simple PyTorch LSTM baseline here to avoid TF dependency if possible, 
# or just use sklearn for non-deep and a separate PyTorch class for LSTM baseline.
# Let's use PyTorch for the LSTM baseline to keep dependencies consistent.

import torch
import torch.nn as nn
from analytics.trainer import Trainer

class SimpleLSTM(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super(SimpleLSTM, self).__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, output_dim)
        
    def forward(self, x):
        _, (h_n, _) = self.lstm(x)
        return self.fc(h_n[-1])

class BaselineManager:
    def __init__(self):
        self.models = {
            'LogisticRegression': LogisticRegression(max_iter=1000),
            'RandomForest': RandomForestClassifier(n_estimators=100),
            'XGBoost': XGBClassifier(use_label_encoder=False, eval_metric='logloss'),
        }
        self.lstm_model = None
        
    def train_sklearn(self, X_flat, y):
        results = {}
        for name, model in self.models.items():
            model.fit(X_flat, y)
            results[name] = model
        return results

    def evaluate_sklearn(self, X_flat, y, models=None):
        if models is None:
            models = self.models
        metrics = {}
        for name, model in models.items():
            preds = model.predict(X_flat)
            probs = model.predict_proba(X_flat)[:, 1] if hasattr(model, "predict_proba") else preds
            metrics[name] = {
                'accuracy': accuracy_score(y, preds),
                'f1': f1_score(y, preds, average='weighted'),
                'auc': roc_auc_score(y, probs) if len(np.unique(y)) > 1 else 0.5
            }
        return metrics

    # For LSTM Baseline, we'd need a separate train loop or reuse the Trainer
    # but the Trainer expects 2 inputs (beh, ctx).
    # I'll implement a fast training loop here for Baseline LSTM.

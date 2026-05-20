"""
Training script for XGBoost model using real social media addiction dataset
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from analytics.features import FeatureEngineer
from analytics.baselines import GitHubBaselines
from analytics.xgb_improved import train_improved_xgb
from analytics.explain import Explainer
import joblib
import json
import os
import time

# Paths
DATA_PATH = 'data/social_media_data.csv'
ART_DIR = 'artifacts'
os.makedirs(ART_DIR, exist_ok=True)

print("=" * 60)
print("TRAINING XGBOOST MODEL WITH REAL DATASET")
print("=" * 60)

# Load the dataset
print("\n[1/5] Loading dataset...")
df = pd.read_csv(DATA_PATH)
print(f"Dataset loaded: {len(df)} rows, {len(df.columns)} columns")
print(f"Columns: {list(df.columns)}")
print(f"\nFirst few rows:")
print(df.head())

# Preprocess the data
print("\n[2/5] Preprocessing data...")

# Encode categorical variables
le_gender = LabelEncoder()
le_country = LabelEncoder()
le_academic = LabelEncoder()
le_platform = LabelEncoder()
le_conflicts = LabelEncoder()

df['Gender_Encoded'] = le_gender.fit_transform(df['Gender'])
df['Country_Encoded'] = le_country.fit_transform(df['Country'])
df['Academic_Level_Encoded'] = le_academic.fit_transform(df['Academic_Level'])
df['Most_Used_Platform_Encoded'] = le_platform.fit_transform(df['Most_Used_Platform'])
df['Conflicts_Encoded'] = le_conflicts.fit_transform(df['Conflicts'])

# Create feature set (numeric features only for the model)
feature_cols = [
    'Age', 'Gender_Encoded', 'Country_Encoded', 'Academic_Level_Encoded',
    'Daily_Usage_Hours', 'Most_Used_Platform_Encoded', 'Mental_Health_Score',
    'Sleep_Hours', 'Conflicts_Encoded'
]

X = df[feature_cols].values
# Target: High addiction (score >= 7) vs Low addiction (score < 7)
y = (df['Addiction_Score'] >= 7).astype(int)

print(f"Features shape: {X.shape}")
print(f"Target distribution: {np.bincount(y)} (0=Low, 1=High)")

# Split the data
print("\n[3/5] Splitting data into train/test sets...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)
print(f"Train set: {len(X_train)} samples")
print(f"Test set: {len(X_test)} samples")

# Save the split for consistency
joblib.dump({
    'X_train': X_train, 'X_test': X_test, 
    'y_train': y_train, 'y_test': y_test
}, os.path.join(ART_DIR, 'split.joblib'))

# Train baseline model
print("\n[4/5] Training baseline models...")
t_baseline_start = time.perf_counter()

# Create a DataFrame for baseline training (it expects DataFrame)
X_train_df = pd.DataFrame(X_train, columns=feature_cols)
X_test_df = pd.DataFrame(X_test, columns=feature_cols)
y_train_series = pd.Series(y_train)
y_test_series = pd.Series(y_test)

baselines = GitHubBaselines()
baseline_report = baselines.evaluate(X_train_df, y_train_series)
t_baseline = time.perf_counter() - t_baseline_start

print(f"Selected baseline: {baseline_report.get('selected_baseline')}")
print(f"Baseline training time: {t_baseline:.2f}s")

# Save baseline model
joblib.dump(baselines.selected_model, os.path.join(ART_DIR, 'baseline_model.joblib'))
json.dump({
    "selected_baseline": baseline_report.get("selected_baseline"),
    "feature_names": feature_cols,
    "train_time_sec": t_baseline
}, open(os.path.join(ART_DIR, 'baseline_meta.json'), 'w'))

# Evaluate baseline
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

t0 = time.perf_counter()
try:
    prob_base = baselines.selected_model.predict_proba(X_test)[:, 1]
except Exception:
    try:
        dfv = baselines.selected_model.decision_function(X_test)
        prob_base = 1/(1+np.exp(-dfv))
    except Exception:
        prob_base = baselines.selected_model.predict(X_test)
t_base = time.perf_counter() - t0

y_pred_base = (prob_base >= 0.5).astype(int)
acc_b = accuracy_score(y_test, y_pred_base)
prec_b, rec_b, f1_b, _ = precision_recall_fscore_support(y_test, y_pred_base, average='binary', zero_division=0)
cm_b = confusion_matrix(y_test, y_pred_base).tolist()

print(f"\nBaseline Results:")
print(f"  Accuracy: {acc_b:.4f}")
print(f"  Precision: {prec_b:.4f}")
print(f"  Recall: {rec_b:.4f}")
print(f"  F1-Score: {f1_b:.4f}")
print(f"  Avg Prediction Time: {(t_base/len(X_test))*1000:.2f}ms")

# Save baseline metrics
json.dump({
    "selected_baseline": baseline_report.get("selected_baseline"),
    "metrics": {
        "accuracy": float(acc_b),
        "precision": float(prec_b),
        "recall": float(rec_b),
        "f1": float(f1_b),
        "confusion_matrix": cm_b,
        "avg_pred_time_ms": float((t_base/len(X_test))*1000.0),
        "train_time_sec": float(t_baseline)
    }
}, open(os.path.join(ART_DIR, 'baseline_metrics.json'), 'w'))

# Train improved XGBoost model
print("\n[5/5] Training improved XGBoost model...")
xgb_result = train_improved_xgb(X_train, y_train, X_test, y_test, feature_cols, ART_DIR)

acc_i = xgb_result["metrics"]["accuracy"]
prec_i = xgb_result["metrics"]["precision"]
rec_i = xgb_result["metrics"]["recall"]
f1_i = xgb_result["metrics"]["f1"]
cm_i = xgb_result["metrics"]["confusion_matrix"]
t_imp_avg = xgb_result["avg_pred_time_ms"]
improve_time_sec = xgb_result["train_time_sec"]

print(f"\nXGBoost Results:")
print(f"  Accuracy: {acc_i:.4f}")
print(f"  Precision: {prec_i:.4f}")
print(f"  Recall: {rec_i:.4f}")
print(f"  F1-Score: {f1_i:.4f}")
print(f"  Avg Prediction Time: {t_imp_avg:.2f}ms")
print(f"  Training Time: {improve_time_sec:.2f}s")

# Save improved metrics
json.dump({
    "baseline_metrics": {
        "accuracy": float(acc_b), "precision": float(prec_b), 
        "recall": float(rec_b), "f1": float(f1_b),
        "confusion_matrix": cm_b, 
        "avg_pred_time_ms": float((t_base/len(X_test))*1000.0)
    },
    "improved_metrics": {
        "accuracy": float(acc_i), "precision": float(prec_i), 
        "recall": float(rec_i), "f1": float(f1_i),
        "confusion_matrix": cm_i, 
        "avg_pred_time_ms": float(t_imp_avg),
        "train_time_sec": float(improve_time_sec)
    }
}, open(os.path.join(ART_DIR, 'improved_metrics.json'), 'w'))

# Print comparison
print("\n" + "=" * 60)
print("TRAINING COMPLETE - MODEL COMPARISON")
print("=" * 60)
print(f"\n{'Metric':<20} {'Baseline':<15} {'XGBoost':<15} {'Improvement':<15}")
print("-" * 65)
print(f"{'Accuracy':<20} {acc_b:<15.4f} {acc_i:<15.4f} {((acc_i-acc_b)/acc_b*100 if acc_b>0 else 0):>+14.2f}%")
print(f"{'Precision':<20} {prec_b:<15.4f} {prec_i:<15.4f} {((prec_i-prec_b)/prec_b*100 if prec_b>0 else 0):>+14.2f}%")
print(f"{'Recall':<20} {rec_b:<15.4f} {rec_i:<15.4f} {((rec_i-rec_b)/rec_b*100 if rec_b>0 else 0):>+14.2f}%")
print(f"{'F1-Score':<20} {f1_b:<15.4f} {f1_i:<15.4f} {((f1_i-f1_b)/f1_b*100 if f1_b>0 else 0):>+14.2f}%")
print(f"{'Pred Time (ms)':<20} {(t_base/len(X_test))*1000:<15.2f} {t_imp_avg:<15.2f}")
print("=" * 60)

print("\n[SUCCESS] Models saved to 'artifacts/' directory")
print("[SUCCESS] You can now use the trained models via the web interface!")
print("\nAccess the app at: http://127.0.0.1:5000")

"""
train_stream_model.py
---------------------
Train XGBoost on streaming features derived from data/app_usage_data.csv.
Saves:
  artifacts/stream_model.joblib
  artifacts/stream_meta.json
  artifacts/stream_background.npy
"""
import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from analytics.features import StreamingFeatureStore, STREAM_FEATURE_COLUMNS
from analytics.xgb_improved import train_stream_xgb

ART_DIR  = "artifacts"
DATA_PATH = "data/app_usage_data.csv"
os.makedirs(ART_DIR, exist_ok=True)

print("=" * 60)
print("TRAINING STREAMING XGBOOST MODEL")
print("=" * 60)

# ── 1. Load dataset ────────────────────────────────────────────────────────
print(f"\n[1/4] Loading {DATA_PATH}...")
df = pd.read_csv(DATA_PATH)
df = df.sort_values("timestamp").reset_index(drop=True)
print(f"      {len(df)} records, {df['user_id'].nunique()} unique users")

# ── 2. Build features via StreamingFeatureStore ────────────────────────────
print("[2/4] Building rolling-window features per user...")
store = StreamingFeatureStore()
rows  = []

for _, row in df.iterrows():
    uid   = str(row["user_id"])
    event = row.to_dict()
    features = store.update(uid, event)
    rows.append(features)

features_df = pd.DataFrame(rows, columns=STREAM_FEATURE_COLUMNS)

# ── 3. Create target label ─────────────────────────────────────────────────
# High-risk: rolling avg screen time > 45 mins AND late-night flag active
# OR: interaction velocity > 2× average AND screen time > 60 mins
y = (
    (
        (features_df["rolling_avg_screen_time_7d"] > 45) &
        (features_df["late_night_usage_flag"] == 1)
    ) |
    (
        (features_df["daily_interaction_velocity"] > 2.0) &
        (features_df["screen_time_minutes"] > 60)
    )
).astype(int)

print(f"      Label distribution: {dict(y.value_counts().items())}  (0=Low, 1=High risk)")

# ── 4. Train / test split and model training ──────────────────────────────
print("[3/4] Splitting data and training XGBoost...")
X = features_df.values.astype(np.float32)
X_train, X_test, y_train, y_test = train_test_split(
    X, y.values, test_size=0.2, random_state=42, stratify=y
)

result = train_stream_xgb(X_train, y_train, X_test, y_test, STREAM_FEATURE_COLUMNS, ART_DIR)
metrics = result["metrics"]

print("\n[4/4] Results:")
print(f"      Accuracy  : {metrics['accuracy']:.4f}")
print(f"      Precision : {metrics['precision']:.4f}")
print(f"      Recall    : {metrics['recall']:.4f}")
print(f"      F1-Score  : {metrics['f1']:.4f}")
print(f"      Train time: {result['train_time_sec']:.2f}s")

print("\n" + "=" * 60)
print("[SUCCESS] Streaming model saved to artifacts/")
print("  artifacts/stream_model.joblib")
print("  artifacts/stream_meta.json")
print("  artifacts/stream_background.npy")
print("=" * 60)

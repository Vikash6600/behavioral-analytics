"""
retrain_global.py
-----------------
Standalone script: trains XGBoost on the Global Mobile Phone Addiction Dataset
(34 columns) and saves artifacts/improved_model.joblib along with the meta file.
"""
import pandas as pd
import numpy as np
import joblib, json, os
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, roc_auc_score
from xgboost import XGBClassifier

ART_DIR   = 'artifacts'
DATA_PATH = 'data/mobile_addiction_data.csv'
os.makedirs(ART_DIR, exist_ok=True)

print("=" * 65)
print("RETRAINING XGBoost — Global Mobile Phone Addiction Dataset")
print("=" * 65)

df = pd.read_csv(DATA_PATH)
print(f"Loaded {len(df)} rows. Columns: {len(df.columns)}")

# Drop User_ID as it's not a feature
if 'User_ID' in df.columns:
    df.drop('User_ID', axis=1, inplace=True)

# Target
df['High_Risk'] = df['Self_Reported_Addiction_Level'].isin(['High', 'Severe']).astype(int)
y = df['High_Risk'].values

# Features
features = df.drop(['Self_Reported_Addiction_Level', 'High_Risk'], axis=1)

object_cols = features.select_dtypes(include=['object', 'bool']).columns.tolist()
encoders = {}
for col in object_cols:
    le = LabelEncoder()
    # Fill nan with 'Missing' just in case
    features[col] = le.fit_transform(features[col].astype(str).fillna('Missing'))
    encoders[col] = le


X = features.values.astype(float)
feature_cols = list(features.columns)

print(f"Feature shape: {X.shape}  Label dist: {np.bincount(y).tolist()}")

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)

model = XGBClassifier(
    n_estimators=200, max_depth=5, learning_rate=0.08,
    subsample=0.8, colsample_bytree=0.8, reg_lambda=1.5,
    n_jobs=-1, random_state=42, tree_method='hist', eval_metric='logloss'
)
model.fit(X_train, y_train)

probs  = model.predict_proba(X_test)[:, 1]
y_pred = (probs >= 0.5).astype(int)

acc  = accuracy_score(y_test, y_pred)
prec, rec, f1, _ = precision_recall_fscore_support(y_test, y_pred, average='binary', zero_division=0)
cm   = confusion_matrix(y_test, y_pred).tolist()
auc  = roc_auc_score(y_test, probs)

print(f"\nResults on test set ({len(X_test)} records):")
print(f"  Accuracy  : {acc:.4f}")
print(f"  Precision : {prec:.4f}")
print(f"  Recall    : {rec:.4f}")
print(f"  F1-Score  : {f1:.4f}")
print(f"  AUC-ROC   : {auc:.4f}")

# Save model, meta, and encoders
joblib.dump(model, os.path.join(ART_DIR, 'improved_model.joblib'))
joblib.dump(encoders, os.path.join(ART_DIR, 'improved_encoders.joblib'))

json.dump({
    "model_type": "xgb",
    "feature_names": feature_cols,
    "categorical_cols": object_cols,
    "params": {"n_estimators": 200, "max_depth": 5, "learning_rate": 0.08}
}, open(os.path.join(ART_DIR, 'improved_meta.json'), 'w'))

print("\n[OK] Saved artifacts/improved_model.joblib + meta + encoders")

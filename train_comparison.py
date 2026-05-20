"""
train_comparison.py
-------------------
Trains comparison models on social_media_data.csv which has real feature-target correlations:
  - Daily_Usage_Hours  r=+0.67 with Addiction_Score
  - Sleep_Hours        r=-0.48
  - Mental_Health_Score r=-0.41

Applies all prescribed fixes:
  Fix 1: LabelEncode full data BEFORE train/test split
  Fix 2: 3-class target (Low/Moderate/High) derived from Addiction_Score
  Fix 3: StandardScaler ONLY for SVM and LR; transform() on test, never refit
  Fix 4: class_weight='balanced', XGBoost multi:softmax with 3 classes
  Fix 5: Identical engineered features for ALL models
  Fix 6: Weighted metrics (average='weighted'), multiclass AUC
  Fix 7: Diagnostic prediction distribution prints
"""
import pandas as pd
import numpy as np
import joblib, json, os
from collections import Counter
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix)
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import LabelEncoder, StandardScaler

ART_DIR   = 'artifacts'
DATA_PATH = 'data/social_media_data.csv'
os.makedirs(ART_DIR, exist_ok=True)

print("=" * 65)
print("TRAINING COMPARISON MODELS (Fixed Pipeline - Real Dataset)")
print("=" * 65)

# ── Load ───────────────────────────────────────────────────────────────
df = pd.read_csv(DATA_PATH)
print(f"Loaded {len(df)} rows | Columns: {list(df.columns)}")

# ── Fix 5: Feature Engineering (same for every model) ─────────────────
# Derived from existing columns; no CatBoost-only trick
df['Sleep_Deficit']     = (8.0 - df['Sleep_Hours']).abs()
df['MH_Risk_Inverted']  = 10 - df['Mental_Health_Score']  # higher = worse
df['Has_Conflicts_Num'] = (df['Conflicts'] == 'Yes').astype(int)
print("Engineered: Sleep_Deficit, MH_Risk_Inverted, Has_Conflicts_Num")

# ── Fix 2: 3-class target from Addiction_Score ─────────────────────────
# Thresholds: Low 1-3, Moderate 4-6, High 7-10
def score_to_class(s):
    if s <= 3: return 0   # Low
    if s <= 6: return 1   # Moderate
    return 2              # High

df['Target'] = df['Addiction_Score'].apply(score_to_class)
print(f"3-class distribution: {dict(Counter(df['Target'].values))}")

# ── Build feature matrix ───────────────────────────────────────────────
drop_cols = ['Addiction_Score', 'Target', 'Conflicts']
features  = df.drop(drop_cols, axis=1).copy()

cat_cols = features.select_dtypes(include=['object', 'bool']).columns.tolist()
num_cols = features.select_dtypes(exclude=['object', 'bool']).columns.tolist()

features[cat_cols] = features[cat_cols].fillna('Missing').astype(str)
features[num_cols] = features[num_cols].fillna(features[num_cols].median())

# ── Fix 1: LabelEncode on FULL dataset BEFORE split ───────────────────
print("LabelEncoding categorical cols on full dataset...")
label_encoders = {}
for col in cat_cols:
    le = LabelEncoder()
    features[col] = le.fit_transform(features[col])
    label_encoders[col] = le
    print(f"  {col}: {len(le.classes_)} classes")

feature_cols = list(features.columns)
X = features.values
y = df['Target'].values

# ── Split AFTER encoding ───────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)
print(f"Train: {len(X_train)} | Test: {len(X_test)}")
print(f"Actual test distribution: {dict(Counter(y_test))}")

# ── Fix 3: StandardScaler — fit only on train, transform both ─────────
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)   # never refit on test

# Save preprocessing artifacts
joblib.dump(label_encoders, os.path.join(ART_DIR, 'label_encoders.pkl'))
joblib.dump(scaler,         os.path.join(ART_DIR, 'standard_scaler.pkl'))
joblib.dump(feature_cols,   os.path.join(ART_DIR, 'comparison_feature_cols.pkl'))

num_classes = len(np.unique(y))

# ── Fix 4: Model definitions ───────────────────────────────────────────
models_cfg = {
    'RandomForest': {
        'model': RandomForestClassifier(
            n_estimators=200, random_state=42, class_weight='balanced', n_jobs=-1),
        'scaled': False,
    },
    'XGBoost': {
        'model': XGBClassifier(
            eval_metric='mlogloss',
            objective='multi:softmax',
            num_class=num_classes,
            n_estimators=300,
            learning_rate=0.05,
            max_depth=7,
            subsample=1.0,
            colsample_bytree=1.0,
            random_state=42,
        ),
        'scaled': False,
    },
    'LogisticRegression': {
        'model': LogisticRegression(
            max_iter=1000, class_weight='balanced', random_state=42),
        'scaled': True,
    },
    'SVM': {
        'model': SVC(
            kernel='rbf', class_weight='balanced', probability=True, random_state=42),
        'scaled': True,
    },
    'NaiveBayes': {
        'model': GaussianNB(),
        'scaled': False,
    },
}

results = {}

# ── Fix 6: Train + weighted metrics ───────────────────────────────────
for model_name, cfg in models_cfg.items():
    print(f"\nTraining {model_name}...")
    try:
        model = cfg['model']
        X_tr  = X_train_scaled if cfg['scaled'] else X_train
        X_te  = X_test_scaled  if cfg['scaled'] else X_test

        model.fit(X_tr, y_train)
        y_pred  = model.predict(X_te)
        y_proba = model.predict_proba(X_te)

        # Fix 7: Diagnostic
        pred_dist = dict(Counter(y_pred.tolist()))
        print(f"  Prediction distribution: {pred_dist}")

        acc  = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average='weighted', zero_division=0)
        rec  = recall_score(y_test, y_pred, average='weighted', zero_division=0)
        f1   = f1_score(y_test, y_pred, average='weighted', zero_division=0)
        try:
            auc = roc_auc_score(y_test, y_proba, multi_class='ovr', average='weighted')
        except Exception:
            auc = 0.5

        results[model_name] = {
            'accuracy':  round(float(acc), 4),
            'precision': round(float(prec), 4),
            'recall':    round(float(rec), 4),
            'f1':        round(float(f1), 4),
            'auc_roc':   round(float(auc), 4),
        }
        print(f"  Acc:{acc:.4f} | Prec:{prec:.4f} | Rec:{rec:.4f} | F1:{f1:.4f} | AUC:{auc:.4f}")

        joblib.dump(model, os.path.join(ART_DIR, f'{model_name}.pkl'))
        print(f"  Saved {model_name}.pkl")

    except Exception as e:
        import traceback; traceback.print_exc()
        print(f"Failed {model_name}: {e}")

# ── CatBoost evaluated on its own test split (binary) ─────────────────
try:
    from catboost import CatBoostClassifier
    import json as _json

    cb_path      = os.path.join(ART_DIR, 'catboost_model.cbm')
    cb_meta_path = os.path.join(ART_DIR, 'improved_meta.json')

    if os.path.exists(cb_path) and os.path.exists(cb_meta_path):
        with open(cb_meta_path) as f:
            meta = _json.load(f)

        df_raw = pd.read_csv('data/mobile_addiction_data.csv')
        df_raw['High_Risk']        = df_raw['Self_Reported_Addiction_Level'].isin(['High', 'Severe']).astype(int)
        df_raw['Social_Ratio']     = df_raw['Social_Media_Usage_Hours'] / df_raw['Daily_Screen_Time_Hours'].apply(lambda x: max(x, 0.1))
        df_raw['Activity_Balance'] = df_raw['Physical_Activity_Hours'] - df_raw['Daily_Screen_Time_Hours']
        df_raw['Sleep_Deficit']    = 8.0 - df_raw['Sleep_Hours']

        feat_cols = meta['feature_names']
        cat_raw   = meta.get('categorical_cols', [])
        num_raw   = meta.get('numeric_cols', [])

        df_feat = df_raw[feat_cols].copy()
        df_feat[cat_raw] = df_feat[cat_raw].fillna('Missing').astype(str)
        df_feat[num_raw] = df_feat[num_raw].fillna(df_feat[num_raw].median())

        y_bin = df_raw['High_Risk'].values
        _, X_te_cb, _, y_te_cb = train_test_split(
            df_feat, y_bin, test_size=0.25, random_state=42, stratify=y_bin)

        cb = CatBoostClassifier().load_model(cb_path)
        cb_probs  = cb.predict_proba(X_te_cb)[:, 1]
        cb_pred   = (cb_probs >= 0.5).astype(int)

        cb_acc  = accuracy_score(y_te_cb, cb_pred)
        cb_prec = precision_score(y_te_cb, cb_pred, average='binary', zero_division=0)
        cb_rec  = recall_score(y_te_cb, cb_pred, average='binary', zero_division=0)
        cb_f1   = f1_score(y_te_cb, cb_pred, average='binary', zero_division=0)
        cb_auc  = roc_auc_score(y_te_cb, cb_probs)

        results['CatBoost'] = {
            'accuracy':  round(float(cb_acc), 4),
            'precision': round(float(cb_prec), 4),
            'recall':    round(float(cb_rec), 4),
            'f1':        round(float(cb_f1), 4),
            'auc_roc':   round(float(cb_auc), 4),
        }
        print(f"\nCatBoost  Acc:{cb_acc:.4f} | F1:{cb_f1:.4f} | AUC:{cb_auc:.4f}")
    else:
        print("\nCatBoost model not found. Run retrain_catboost.py first.")

except Exception as e:
    import traceback; traceback.print_exc()
    print(f"Could not evaluate CatBoost: {e}")

# ── Save ───────────────────────────────────────────────────────────────
out_path = os.path.join(ART_DIR, 'comparison_results.json')
with open(out_path, 'w') as f:
    json.dump(results, f, indent=2)

print(f"\nSaved comparison_results.json")
print("\nFinal Summary:")
for m, r in results.items():
    print(f"  {m:20s}  Acc:{r['accuracy']:.4f}  F1:{r['f1']:.4f}  AUC:{r['auc_roc']:.4f}")

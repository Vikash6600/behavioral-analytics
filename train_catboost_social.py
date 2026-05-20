"""train_catboost_social.py — Train CatBoost on social_media_data.csv (3-class, same split as comparison)."""
import pandas as pd, numpy as np, joblib, json, os
from collections import Counter
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from catboost import CatBoostClassifier

ART_DIR = 'artifacts'
os.makedirs(ART_DIR, exist_ok=True)

df = pd.read_csv('data/social_media_data.csv')

# Identical feature engineering to train_comparison.py
df['Sleep_Deficit']     = (8.0 - df['Sleep_Hours']).abs()
df['MH_Risk_Inverted']  = 10 - df['Mental_Health_Score']
df['Has_Conflicts_Num'] = (df['Conflicts'] == 'Yes').astype(int)

# 3-class target
def score_to_class(s):
    if s <= 3: return 0
    if s <= 6: return 1
    return 2

df['Target'] = df['Addiction_Score'].apply(score_to_class)
print('Target dist:', dict(Counter(df['Target'].values)))

drop_cols = ['Addiction_Score', 'Target', 'Conflicts']
features = df.drop(drop_cols, axis=1).copy()

cat_cols = features.select_dtypes(include=['object', 'bool']).columns.tolist()
num_cols = features.select_dtypes(exclude=['object', 'bool']).columns.tolist()
features[cat_cols] = features[cat_cols].fillna('Missing').astype(str)
features[num_cols] = features[num_cols].fillna(features[num_cols].median())

X = features
y = df['Target'].values

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
print("Train:", len(X_train), "| Test:", len(X_test))

model = CatBoostClassifier(
    iterations=300, learning_rate=0.05, depth=6,
    loss_function='MultiClass', eval_metric='Accuracy',
    random_seed=42, verbose=50
)
model.fit(X_train, y_train, cat_features=cat_cols, eval_set=(X_test, y_test), early_stopping_rounds=30)

y_pred  = model.predict(X_test).flatten()
y_proba = model.predict_proba(X_test)

print('Prediction dist:', dict(Counter(y_pred.tolist())))

acc  = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred, average='weighted', zero_division=0)
rec  = recall_score(y_test, y_pred, average='weighted', zero_division=0)
f1   = f1_score(y_test, y_pred, average='weighted', zero_division=0)
auc  = roc_auc_score(y_test, y_proba, multi_class='ovr', average='weighted')

print(f'CatBoost Social Acc:{acc:.4f} | Prec:{prec:.4f} | Rec:{rec:.4f} | F1:{f1:.4f} | AUC:{auc:.4f}')

# Patch comparison_results.json
cmp_path = os.path.join(ART_DIR, 'comparison_results.json')
if os.path.exists(cmp_path):
    with open(cmp_path) as fh:
        results = json.load(fh)
else:
    results = {}

results['CatBoost'] = {
    'accuracy':  round(float(acc), 4),
    'precision': round(float(prec), 4),
    'recall':    round(float(rec), 4),
    'f1':        round(float(f1), 4),
    'auc_roc':   round(float(auc), 4),
}

with open(cmp_path, 'w') as fh:
    json.dump(results, fh, indent=2)

print('\nUpdated comparison_results.json. Final Summary:')
for m, r in results.items():
    print(f'  {m:20s}  Acc:{r["accuracy"]:.4f}  F1:{r["f1"]:.4f}  AUC:{r["auc_roc"]:.4f}')

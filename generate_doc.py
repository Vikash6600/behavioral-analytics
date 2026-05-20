from docx import Document
from docx.shared import Pt, RGBColor, Inches
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

doc = Document()

# ── Title ──────────────────────────────────────────────────────────────────
title = doc.add_heading('Behavioral Analytics – Dataset Upload Pipeline', 0)
title.alignment = WD_ALIGN_PARAGRAPH.CENTER

subtitle = doc.add_paragraph('Step-by-Step Process: What Happens After You Upload an Excel / CSV File')
subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
subtitle.runs[0].italic = True

doc.add_paragraph('')

# ── Helper – add a numbered section heading ────────────────────────────────
def section(doc, num, title):
    h = doc.add_heading(f'Step {num} — {title}', level=1)
    return h

def bullet(doc, text, bold_part=None):
    p = doc.add_paragraph(style='List Bullet')
    if bold_part and text.startswith(bold_part):
        run_b = p.add_run(bold_part)
        run_b.bold = True
        p.add_run(text[len(bold_part):])
    else:
        p.add_run(text)

def note(doc, text):
    p = doc.add_paragraph()
    run = p.add_run(f'📝  {text}')
    run.italic = True
    run.font.color.rgb = RGBColor(0x55, 0x55, 0x55)

# ── Step 1 ─────────────────────────────────────────────────────────────────
section(doc, 1, 'File Upload  (POST /api/upload)')
bullet(doc, 'You select an Excel/CSV file in the dashboard and click Upload.')
bullet(doc, 'The file is received by the Flask server.')
bullet(doc, "The file is saved to the uploads/ folder on the server's disk.")
bullet(doc, "The server responds with the saved filepath so the frontend knows where the file lives.")

# ── Step 2 ─────────────────────────────────────────────────────────────────
section(doc, 2, 'Analysis Triggered  (POST /api/analyze)')
bullet(doc, 'The frontend sends the filepath to the /api/analyze endpoint.')
bullet(doc, 'A background thread is created so the UI does not freeze.')
bullet(doc, 'The server immediately returns { status: "started" } and the pipeline begins in the background.')

# ── Step 3 ─────────────────────────────────────────────────────────────────
section(doc, 3, 'Background Analysis Pipeline  (run_analysis_pipeline)')
doc.add_paragraph('The following sub-steps happen automatically inside the background thread:')

sub_steps = [
    ('3a.  Load & Clean',
     'DataLoader reads the file, validates that all required columns exist, sorts rows chronologically, and removes invalid/duplicate entries.'),
    ('3b.  Feature Engineering',
     'BehavioralFeatureEngineer calculates 10+ behavioral features such as night_usage, session_duration, app_switch_rate, and more.'),
    ('3c.  Label Generation',
     'If the column is_excessive is not present in the file, the system auto-creates it using proxy rules:\n'
     '        • Night usage detected  OR  Session duration > 30 minutes  →  labelled as Excessive (1)\n'
     '        • Otherwise  →  Not Excessive (0)'),
    ('3d.  Normalization',
     'The Preprocessor normalizes all feature values (fit on the training slice only to avoid data leakage).'),
    ('3e.  App Name Encoding',
     'App names (strings like "Instagram", "YouTube") are converted to integer indices using AppEncoder.'),
    ('3f.  Sliding Window Creation',
     'Data is reshaped into 10-session temporal windows. Each window becomes one training sample, preserving time order.'),
    ('3g.  Train / Test Split',
     'First 80% of windows → Training set.  Last 20% of windows → Test set.  (Temporal split – NOT random, to avoid future leakage.)'),
    ('3h.  Baseline Model Training',
     'RandomForest and XGBoost are trained on mean-pooled (flattened) windows.'),
    ('3i.  HBT-TA Deep Learning Model',
     'A custom LSTM-based model (HBT-TA) is trained for up to 5 epochs with early stopping (patience = 2 epochs).'),
    ('3j.  Evaluation',
     'Accuracy, F1-Score, and AUC-ROC are computed on the test set for all three models.'),
    ('3k.  Feedback Generation',
     'FeedbackGenerator analyses high-risk test predictions and produces human-readable behavioral insights.'),
]

for title_text, desc in sub_steps:
    p = doc.add_paragraph(style='List Number')
    run_b = p.add_run(title_text + ':  ')
    run_b.bold = True
    p.add_run(desc)

# ── Step 4 ─────────────────────────────────────────────────────────────────
section(doc, 4, 'Live Status Polling  (GET /api/status)')
bullet(doc, 'While the pipeline runs, the frontend polls /api/status every few seconds.')
bullet(doc, 'The server returns the current phase message, e.g. "Training Baseline Models…"')
status_values = [
    'idle       → waiting for a file',
    'training   → pipeline is running',
    'completed  → all steps finished successfully',
    'error      → something went wrong (error message is returned)',
]
for s in status_values:
    bullet(doc, s)

# ── Step 5 ─────────────────────────────────────────────────────────────────
section(doc, 5, 'Results Displayed on Dashboard')
doc.add_paragraph('Once status = completed, the frontend renders the full results:')
results = [
    ('Baseline Metrics', 'RandomForest and XGBoost accuracy, F1, and AUC scores.'),
    ('HBT-TA Metrics', 'Deep learning model accuracy, F1, AUC, and final loss.'),
    ('Feature Importance', 'Bar chart of the top behavioral features ranked by RandomForest importance scores.'),
    ('Feedback / Insights', 'Model-driven, human-readable text explaining risk patterns found in the data.'),
]
for name, desc in results:
    p = doc.add_paragraph(style='List Bullet')
    p.add_run(f'{name}: ').bold = True
    p.add_run(desc)

# ── Bonus – Predict Dataset flow ───────────────────────────────────────────
doc.add_paragraph('')
doc.add_heading('Bonus: Instant Prediction Mode  (POST /api/predict_dataset)', level=1)
doc.add_paragraph(
    'The dashboard also has a "Predict" tab. This flow skips training entirely and uses '
    'a pre-trained CatBoost model to score every row instantly:'
)
predict_steps = [
    'Upload CSV file (must match Kaggle social-media dataset columns).',
    'Server loads the saved CatBoost model from artifacts/catboost_model.cbm.',
    'Optional feature engineering columns are computed (Social_Ratio, Activity_Balance, Sleep_Deficit).',
    'Each row is scored → risk probability (0.0 – 1.0).',
    'Rows are categorised:  ≥ 0.70 = High  |  ≥ 0.40 = Medium  |  < 0.40 = Low.',
    'Metrics (Accuracy, Precision, Recall, F1, AUC, Confusion Matrix) and per-row results are returned to the dashboard.',
]
for s in predict_steps:
    bullet(doc, s)

# ── Save ───────────────────────────────────────────────────────────────────
out_path = 'Upload_Pipeline_Steps.docx'
doc.save(out_path)
print('Saved -> ' + out_path)

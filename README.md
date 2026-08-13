# Student Performance Predictor

A working implementation of the system described in Chapters 3 and 5 of your
project: a machine-learning pipeline that predicts a student's grade
(A/B/C/D/F) from behavioral and academic indicators, wrapped in a simple
web interface.

## What's inside

```
student_perf_app/
├── app.py                     Flask app (serves the UI + /predict API)
├── requirements.txt
├── data/
│   ├── generate_dataset.py    Builds the synthetic 1,000,000-row dataset
│   └── student_performance.csv
├── model/
│   ├── train.py                Preprocessing + trains & compares 3 models
│   ├── best_model.pkl           Trained Random Forest (deployed model)
│   ├── scaler.pkl                StandardScaler used at inference time
│   ├── label_encoder.pkl         Encodes/decodes grade labels
│   └── metrics.json              Accuracy/precision/recall/F1 for all 3 models
├── templates/
│   └── index.html
└── static/
    ├── style.css
    └── script.js
```

## How it matches your report

- **Chapter 3.2.2 (data generation):** `generate_dataset.py` builds 1,000,000
  synthetic records with `weekly_self_study_hours`, `attendance_percentage`,
  `class_participation`, and `total_score`, with grades balanced at
  18.4%–21.5% each, matching the distribution in Chapter 5.
- **Chapter 3.3 (preprocessing):** mean imputation for missing values, label
  encoding for the grade target, and standard scaling of features.
- **Chapter 3.4 (modeling):** Logistic Regression, Decision Tree, and Random
  Forest are all trained and evaluated on the same 80/20 split; Random
  Forest is deployed, consistent with Chapter 5's conclusion.
- **Chapter 3.5 (interface):** the Flask app is the "simple interface" your
  report describes — a student enters their four indicators and receives a
  predicted grade with a confidence score, plus the full probability
  breakdown across all five grades.

Full metrics for all three models (accuracy, precision, recall, F1, and
feature importances) are saved in `model/metrics.json` — pull the real
numbers from there for your Chapter 4/5 tables and screenshots rather than
using the report's placeholder figures.

## Running it locally

```bash
cd student_perf_app
pip install -r requirements.txt

# Only needed once — the CSV and trained model are already included,
# but re-run these if you want to regenerate/retrain from scratch:
python data/generate_dataset.py
python model/train.py

python app.py
```

Then open **http://127.0.0.1:5000** in your browser.

## Retraining or adjusting

- To change the dataset size, edit `N_RECORDS` in `data/generate_dataset.py`.
- To change model hyperparameters (e.g. `n_estimators`, `max_depth` for the
  Random Forest), edit `model/train.py`, then re-run it — it will overwrite
  `best_model.pkl`, `scaler.pkl`, and `metrics.json`.

## Deploying (per your Chapter 3 architecture notes)

This Flask app deploys as-is to **Render**:
1. Push this folder to a GitHub repo.
2. On Render, create a new **Web Service** from the repo.
3. Build command: `pip install -r requirements.txt`
4. Start command: `gunicorn app:app` (add `gunicorn` to `requirements.txt` first)
5. Render auto-detects the Python environment and serves on the assigned port —
   Flask's `app.run(port=5000)` line is only used for local development.

If you'd rather split the frontend onto Netlify (matching your other
projects' Flask/SQLite backend + Netlify frontend pattern), the current
`templates/index.html` would need to become a static frontend calling the
`/predict` endpoint over CORS — let me know if you want that version instead.

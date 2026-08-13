"""
Student Performance Prediction System
Flask web app that wraps the trained Random Forest model behind a
simple form: a student enters their weekly self-study hours, attendance
percentage, class participation score, and total score, and receives a
predicted grade with a confidence score.
"""

import os
import joblib
import numpy as np
import pandas as pd
from flask import Flask, render_template, request, jsonify

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "model")

app = Flask(__name__)

# Load model artifacts once at startup
model = joblib.load(os.path.join(MODEL_DIR, "best_model.pkl"))
scaler = joblib.load(os.path.join(MODEL_DIR, "scaler.pkl"))
label_encoder = joblib.load(os.path.join(MODEL_DIR, "label_encoder.pkl"))

FEATURES = ["weekly_self_study_hours", "attendance_percentage", "class_participation", "total_score"]

GRADE_MEANING = {
    "A": "Excellent performance",
    "B": "Good performance",
    "C": "Average performance",
    "D": "Below average - at risk",
    "F": "Failing - needs urgent support",
}


def validate_input(data):
    errors = []
    bounds = {
        "weekly_self_study_hours": (0, 40),
        "attendance_percentage": (0, 100),
        "class_participation": (0, 10),
        "total_score": (0, 100),
    }
    values = {}
    for field, (lo, hi) in bounds.items():
        raw = data.get(field)
        if raw is None or str(raw).strip() == "":
            errors.append(f"{field.replace('_', ' ')} is required.")
            continue
        try:
            val = float(raw)
        except ValueError:
            errors.append(f"{field.replace('_', ' ')} must be a number.")
            continue
        if not (lo <= val <= hi):
            errors.append(f"{field.replace('_', ' ')} must be between {lo} and {hi}.")
            continue
        values[field] = val
    return values, errors


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True) or request.form
    values, errors = validate_input(data)
    if errors:
        return jsonify({"success": False, "errors": errors}), 400

    X = pd.DataFrame([[values[f] for f in FEATURES]], columns=FEATURES)
    X_scaled = scaler.transform(X)

    pred_encoded = model.predict(X_scaled)[0]
    pred_grade = label_encoder.inverse_transform([pred_encoded])[0]

    probs = model.predict_proba(X_scaled)[0]
    confidence = round(float(np.max(probs)) * 100, 1)

    # Full probability breakdown per grade, for transparency
    grade_probs = {
        label_encoder.inverse_transform([i])[0]: round(float(p) * 100, 1)
        for i, p in enumerate(probs)
    }
    grade_probs = dict(sorted(grade_probs.items(), key=lambda kv: kv[1], reverse=True))

    return jsonify(
        {
            "success": True,
            "predicted_grade": pred_grade,
            "meaning": GRADE_MEANING.get(pred_grade, ""),
            "confidence": confidence,
            "grade_probabilities": grade_probs,
            "input": values,
        }
    )


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)

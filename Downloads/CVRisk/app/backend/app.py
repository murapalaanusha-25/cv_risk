# app/app.py

from flask import Flask, render_template, request, redirect, session
import joblib
import numpy as np

from utils.hrv_calculation import calculate_hrv
from utils.recommendations import generate_recommendations

app = Flask(__name__)
app.secret_key = "change_this_in_production"

scaler = joblib.load("ml/scaler.pkl")
models, weights = joblib.load("ml/ensemble.pkl")

@app.route("/dashboard", methods=["GET", "POST"])
def dashboard():
    if request.method == "POST":
        inputs = {
            "sleep_duration": float(request.form["sleep_duration"]),
            "sleep_quality": int(request.form["sleep_quality"]),
            "stress_level": int(request.form["stress_level"]),
            "smoker_cigs_per_day": int(request.form["smoker_cigs"]),
            "caffeine_cups": int(request.form["caffeine"]),
            "physical_activity_level": int(request.form["activity"]),
        }

        hrv = calculate_hrv(**inputs)

        features = list(inputs.values()) + list(hrv)
        X = scaler.transform([features])

        probs = [m.predict_proba(X)[0][1] for m in models]
        risk_score = np.dot(probs, list(weights.values()))

        risk = "Low" if risk_score < 0.33 else "Medium" if risk_score < 0.66 else "High"

        recommendations = generate_recommendations(inputs, hrv, risk)

        return render_template(
            "result.html",
            risk=risk,
            score=round(risk_score, 2),
            hrv=hrv,
            recommendations=recommendations,
        )

    return render_template("dashboard.html")

if __name__ == "__main__":
    app.run(debug=True)
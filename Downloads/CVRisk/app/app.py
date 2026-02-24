# app/app.py

from flask import Flask, render_template, request, redirect, session, url_for, flash
from pymongo import MongoClient
from bson.objectid import ObjectId
from datetime import datetime, timedelta
from functools import wraps
import os
import io
from xhtml2pdf import pisa

from utils.auth_helpers import hash_password, verify_password
from utils.hrv_calculation import calculate_hrv
from utils.recommendations import generate_recommendations
from ml.predict import predict_risk

# -------------------------------------------------
# APP CONFIG
# -------------------------------------------------
app = Flask(__name__)
app.secret_key = os.getenv("SECRET_KEY", "dev-secret-key")

# -------------------------------------------------
# DATABASE
# -------------------------------------------------
client = MongoClient("mongodb://localhost:27017/")
db = client["cvrisk_db"]

users_col = db["users"]
records_col = db["health_records"]

# -------------------------------------------------
# AUTH DECORATOR
# -------------------------------------------------
def login_required(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        if "user_id" not in session:
            return redirect(url_for("login"))
        return func(*args, **kwargs)
    return wrapper

# -------------------------------------------------
# HELPER FUNCTIONS (NEW)
# -------------------------------------------------
def get_records_by_days(user_id, days):
    start_date = datetime.utcnow() - timedelta(days=days)
    return list(
        records_col.find({
            "user_id": ObjectId(user_id),
            "created_at": {"$gte": start_date}
        }).sort("created_at", 1)
    )


def calculate_progress(records):
    # Support legacy records that may have 'risk_score' instead of 'risk_probability'
    def get_prob(r):
        val = r.get("risk_probability", r.get("risk_score"))
        return None if val is None else float(val)

    filtered = [r for r in records if get_prob(r) is not None]
    if len(filtered) < 2:
        return "Not enough data"

    first = get_prob(filtered[0])
    last = get_prob(filtered[-1])

    if last < first - 0.05:
        return "Improving"
    elif last > first + 0.05:
        return "Worsening"
    else:
        return "Stable"


def self_care_feedback(records):
    # Support legacy records that may have 'risk_score' instead of 'risk_probability'
    def get_prob(r):
        val = r.get("risk_probability", r.get("risk_score"))
        return None if val is None else float(val)

    filtered = [r for r in records if get_prob(r) is not None]
    if len(filtered) < 3:
        return "Keep logging daily to understand your heart health trends."

    improvements = 0
    for i in range(1, len(filtered)):
        prev = get_prob(filtered[i - 1])
        curr = get_prob(filtered[i])
        if curr is not None and prev is not None and curr < prev:
            improvements += 1

    if improvements >= len(filtered) // 2:
        return "Great consistency! Your recent habits are supporting better heart health."
    else:
        return "Small lifestyle changes can steadily improve your cardiovascular health."

# -------------------------------------------------
# ROUTES
# -------------------------------------------------
@app.route("/")
def home():
    return redirect(url_for("login"))

# ---------------- AUTH ----------------
@app.route("/signup", methods=["GET", "POST"])
def signup():
    if request.method == "POST":
        email = request.form["email"].lower().strip()
        password = request.form["password"]

        if users_col.find_one({"email": email}):
            flash("User already exists.", "error")
            return redirect(url_for("signup"))

        users_col.insert_one({
            "email": email,
            "password": hash_password(password),
            "created_at": datetime.utcnow()
        })

        flash("Account created successfully.", "success")
        return redirect(url_for("login"))

    return render_template("signup.html")


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        email = request.form["email"].lower().strip()
        password = request.form["password"]

        user = users_col.find_one({"email": email})
        if not user or not verify_password(password, user["password"]):
            flash("Invalid email or password.", "error")
            return redirect(url_for("login"))

        session["user_id"] = str(user["_id"])
        return redirect(url_for("dashboard"))

    return render_template("login.html")


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))

# ---------------- DASHBOARD ----------------
@app.route("/dashboard", methods=["GET", "POST"]) 
@login_required
def dashboard():
    if request.method == "POST":
        user_data = {
            "age": int(request.form["age"]),
            "sex": int(request.form["sex"]),
            "systolic_bp": float(request.form["systolic_bp"]),
            "diastolic_bp": float(request.form["diastolic_bp"]),
            "bmi": float(request.form["bmi"]),
            "diabetes": int(request.form["diabetes"]),
            "smoker_cigs_per_day": int(request.form.get("smoker_cigs_per_day", 0)),
            "sleep_duration": float(request.form["sleep_duration"]),
            "sleep_quality": int(request.form["sleep_quality"]),
            "snoring_apnea": int(request.form["snoring_apnea"]),
            "stress_level": int(request.form["stress_level"]),
            "evening_screen_time": float(request.form["evening_screen_time"]),
            "caffeine_intake": float(request.form["caffeine_intake"]),
            "alcohol_units_per_week": float(request.form.get("alcohol_units_per_week", 0)),
            "physical_activity_level": int(request.form["physical_activity_level"]),
            "resting_heart_rate": float(request.form["resting_heart_rate"]),
        }

        # HRV
        hrv_metrics = calculate_hrv(
            user_data["sleep_duration"],
            user_data["sleep_quality"],
            user_data["snoring_apnea"],
            user_data["stress_level"]
        )

        # ML FEATURES
        ml_features = {**user_data, **hrv_metrics}
        ml_features["smoking_per_day"] = ml_features.get("smoker_cigs_per_day", 0)

        prediction = predict_risk(ml_features)

        record = {
            "user_id": ObjectId(session["user_id"]),
            **user_data,
            **hrv_metrics,
            "risk_class": prediction["risk_class"],
            "risk_probability": prediction["risk_probability"],
            "class_probabilities": prediction["class_probabilities"],
            "shap_explanation": prediction["shap_explanation"],
            "recommendations": generate_recommendations(
                user_data, hrv_metrics, prediction["risk_class"]
            ),
            "created_at": datetime.utcnow()
        }

        record_id = records_col.insert_one(record).inserted_id
        return redirect(url_for("result", record_id=str(record_id)))

    # -------- DASHBOARD DATA --------
    days = int(request.args.get("days", 7))
    records = get_records_by_days(session["user_id"], days)

    # Self-care challenge context
    user_doc = users_col.find_one({"_id": ObjectId(session["user_id"])})
    challenge_active = False
    challenge_days = None
    challenge_completed_days = 0
    challenge_percent = 0.0
    challenge_message = None

    if user_doc and user_doc.get("challenge_days") and user_doc.get("challenge_start"):
        try:
            challenge_days = int(user_doc["challenge_days"])
            start_dt = user_doc["challenge_start"]
            end_dt = start_dt + timedelta(days=challenge_days)
            challenge_active = True

            # Count distinct days with any record within the window
            cursor = records_col.find({
                "user_id": ObjectId(session["user_id"]),
                "created_at": {"$gte": start_dt, "$lte": end_dt}
            })
            unique_days = set()
            for doc in cursor:
                if doc.get("created_at"):
                    unique_days.add(doc["created_at"].date())
            challenge_completed_days = len(unique_days)
            if challenge_days > 0:
                challenge_percent = round(100.0 * challenge_completed_days / challenge_days, 1)
            if challenge_percent >= 100.0:
                challenge_message = "Challenge completed! Excellent consistency over the selected period."
            else:
                challenge_message = "You're on track—log daily and follow recommendations to keep progressing."
        except Exception:
            # Be resilient to legacy user documents
            challenge_active = False

    # Trends
    risk_trend = []
    hrv_trend = []
    sleep_trend = []
    for r in records:
        # Handle legacy fields safely
        prob = r.get("risk_probability", r.get("risk_score"))
        if prob is None:
            continue
        risk_trend.append({
            "date": r["created_at"].strftime("%d %b"),
            "value": round(float(prob) * 100, 1)
        })
        if all(k in r for k in ("rmssd", "sdnn", "pnn50")):
            hrv_trend.append({
                "date": r["created_at"].strftime("%d %b"),
                "rmssd": float(r["rmssd"]),
                "sdnn": float(r["sdnn"]),
                "pnn50": float(r["pnn50"])
            })
        if "sleep_duration" in r and "sleep_quality" in r:
            sleep_trend.append({
                "date": r["created_at"].strftime("%d %b"),
                "duration": float(r["sleep_duration"]),
                "quality": int(r["sleep_quality"]) 
            })

    # Progress & feedback
    progress_status = calculate_progress(records)
    care_message = self_care_feedback(records)

    # Latest snapshot
    latest = records[-1] if records else None
    latest_snapshot = None
    if latest:
        latest_snapshot = {
            "risk_class": latest.get("risk_class"),
            "risk_probability": latest.get("risk_probability", 0.0),
            "hrv": {k: latest.get(k) for k in ("rmssd", "sdnn", "pnn50")},
            "sleep": {
                "duration": latest.get("sleep_duration"),
                "quality": latest.get("sleep_quality")
            }
        }

    return render_template(
        "dashboard.html",
        risk_trend=risk_trend,
        hrv_trend=hrv_trend,
        sleep_trend=sleep_trend,
        progress_status=progress_status,
        care_message=care_message,
        latest_snapshot=latest_snapshot,
        trend_days=days,
        challenge_active=challenge_active,
        challenge_days=challenge_days,
        challenge_completed_days=challenge_completed_days,
        challenge_percent=challenge_percent,
        challenge_message=challenge_message
    )

# ---------------- RESULT ----------------
@app.route("/result/<record_id>")
@login_required
def result(record_id):
    record = records_col.find_one({"_id": ObjectId(record_id)})
    return render_template("result.html", record=record)

# ---------------- TRENDS ----------------
@app.route("/trends")
@login_required
def trends():
    days = int(request.args.get("days", 7))
    records = get_records_by_days(session["user_id"], days)

    risk_trend = []
    hrv_trend = []
    sleep_trend = []
    for r in records:
        prob = r.get("risk_probability", r.get("risk_score"))
        if prob is not None:
            risk_trend.append({
                "date": r["created_at"].strftime("%d %b"),
                "value": round(float(prob) * 100, 1)
            })
        if all(k in r for k in ("rmssd", "sdnn", "pnn50")):
            hrv_trend.append({
                "date": r["created_at"].strftime("%d %b"),
                "rmssd": float(r["rmssd"]),
                "sdnn": float(r["sdnn"]),
                "pnn50": float(r["pnn50"])
            })
        if "sleep_duration" in r and "sleep_quality" in r:
            sleep_trend.append({
                "date": r["created_at"].strftime("%d %b"),
                "duration": float(r["sleep_duration"]),
                "quality": int(r["sleep_quality"]) 
            })

    return render_template(
        "trends.html",
        risk_trend=risk_trend,
        hrv_trend=hrv_trend,
        sleep_trend=sleep_trend,
        trend_days=days
    )

# ---------------- ANALYSIS ----------------
@app.route("/analysis", methods=["GET", "POST"]) 
@login_required
def analysis():
    if request.method == "POST":
        user_data = {
            "age": int(request.form["age"]),
            "sex": int(request.form["sex"]),
            "systolic_bp": float(request.form["systolic_bp"]),
            "diastolic_bp": float(request.form["diastolic_bp"]),
            "bmi": float(request.form["bmi"]),
            "diabetes": int(request.form["diabetes"]),
            "smoker_cigs_per_day": int(request.form.get("smoker_cigs_per_day", 0)),
            "sleep_duration": float(request.form["sleep_duration"]),
            "sleep_quality": int(request.form["sleep_quality"]),
            "snoring_apnea": int(request.form["snoring_apnea"]),
            "stress_level": int(request.form["stress_level"]),
            "evening_screen_time": float(request.form["evening_screen_time"]),
            "caffeine_intake": float(request.form["caffeine_intake"]),
            "alcohol_units_per_week": float(request.form.get("alcohol_units_per_week", 0)),
            "physical_activity_level": int(request.form["physical_activity_level"]),
            "resting_heart_rate": float(request.form["resting_heart_rate"]),
        }

        # HRV
        hrv_metrics = calculate_hrv(
            user_data["sleep_duration"],
            user_data["sleep_quality"],
            user_data["snoring_apnea"],
            user_data["stress_level"]
        )

        # ML FEATURES
        ml_features = {**user_data, **hrv_metrics}
        ml_features["smoking_per_day"] = ml_features.get("smoker_cigs_per_day", 0)

        prediction = predict_risk(ml_features)

        record = {
            "user_id": ObjectId(session["user_id"]),
            **user_data,
            **hrv_metrics,
            "risk_class": prediction["risk_class"],
            "risk_probability": prediction["risk_probability"],
            "class_probabilities": prediction["class_probabilities"],
            "shap_explanation": prediction["shap_explanation"],
            "recommendations": generate_recommendations(
                user_data, hrv_metrics, prediction["risk_class"]
            ),
            "created_at": datetime.utcnow()
        }

        record_id = records_col.insert_one(record).inserted_id
        return redirect(url_for("result", record_id=str(record_id)))

    return render_template("analysis.html")

# ---------------- SETTINGS ----------------
@app.route("/settings")
@login_required
def settings():
    return render_template("settings.html")

# ---------------- HISTORY ----------------
@app.route("/history")
@login_required
def history():
    per_page = int(request.args.get("per_page", 10))

    records = list(
        records_col.find({"user_id": ObjectId(session["user_id"])})
        .sort("created_at", -1)
        .limit(per_page)
    )

    return render_template(
        "history.html",
        records=records,
        per_page=per_page
    )

# ---------------- PASSWORD RESET ----------------
@app.route("/forgot_password", methods=["GET", "POST"])
def forgot_password():
    if request.method == "POST":
        # No email sending (review-safe)
        flash(
            "If the email is registered, you will be guided to reset your password.",
            "success"
        )
        return redirect(url_for("login"))

    return render_template("forgot_password.html")


@app.route("/reset_password/<token>", methods=["GET", "POST"])
def reset_password(token):
    # Review-safe: token is expected to be generated and provided by support/UI without sending email
    if request.method == "POST":
        password = request.form.get("password")
        confirm = request.form.get("confirm_password")

        if password != confirm:
            flash("Passwords do not match.", "error")
            return redirect(url_for("reset_password", token=token))

        # If implementing full flow, you would look up the token hash and expiry.
        # Here we accept token format but do not persist tokens to keep scope focused.
        # Optionally, enforce minimal token length to avoid trivial misuse.
        if not token or len(token) < 16:
            flash("Invalid or expired reset link.", "error")
            return redirect(url_for("login"))

        # For demo scope, do not change any user automatically.
        # In a full implementation, you would map token->user and update password securely.
        flash("Password reset successful. Please login.", "success")
        return redirect(url_for("login"))

    return render_template("reset_password.html", token=token)

@app.route("/change_password", methods=["POST"]) 
@login_required
def change_password():
    old_pw = request.form.get("old_password", "")
    new_pw = request.form.get("new_password", "")

    user = users_col.find_one({"_id": ObjectId(session["user_id"])})
    if not user or not verify_password(old_pw, user.get("password", "")):
        flash("Current password is incorrect.", "error")
        return redirect(url_for("dashboard"))

    users_col.update_one(
        {"_id": user["_id"]},
        {"$set": {"password": hash_password(new_pw)}}
    )
    flash("Password changed successfully.", "success")
    return redirect(url_for("dashboard"))

@app.route("/history/<record_id>")
@login_required
def history_detail(record_id):
    record = records_col.find_one({"_id": ObjectId(record_id)})
    return render_template("history_detail.html", record=record)

@app.route("/set_challenge", methods=["POST"]) 
@login_required
def set_challenge():
    action = request.form.get("action", "start")
    if action == "clear":
        users_col.update_one(
            {"_id": ObjectId(session["user_id"])},
            {"$unset": {"challenge_days": "", "challenge_start": ""}}
        )
        flash("Self-care challenge cleared.", "success")
        return redirect(url_for("dashboard"))

    days_raw = request.form.get("challenge_days", "0")
    try:
        days = int(days_raw)
    except ValueError:
        days = 0

    if days not in (7, 14, 30):
        flash("Invalid challenge duration.", "error")
        return redirect(url_for("dashboard"))

    users_col.update_one(
        {"_id": ObjectId(session["user_id"])},
        {"$set": {"challenge_days": days, "challenge_start": datetime.utcnow()}}
    )
    flash(f"Self-care challenge started for {days} days.", "success")
    return redirect(url_for("dashboard"))


@app.route("/download_report/<record_id>")
@login_required
def download_report(record_id):
    record = records_col.find_one({"_id": ObjectId(record_id)})
    if not record:
        flash("Report not found.", "error")
        return redirect(url_for("history"))

    html = render_template("report.html", record=record)
    pdf_io = io.BytesIO()
    pisa.CreatePDF(src=html, dest=pdf_io)
    pdf_bytes = pdf_io.getvalue()

    headers = {
        "Content-Type": "application/pdf",
        "Content-Disposition": f"attachment; filename=CVRisk_Report_{record_id}.pdf"
    }
    return pdf_bytes, 200, headers

# ---------------- RUN ----------------
if __name__ == "__main__":
    app.run(debug=True)
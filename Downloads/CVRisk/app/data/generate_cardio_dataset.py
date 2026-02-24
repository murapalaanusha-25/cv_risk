import numpy as np
import pandas as pd

np.random.seed(42)

N = 5000  # dataset size

data = []

for _ in range(N):

    age = np.random.randint(18, 80)

    sleep_duration = np.clip(np.random.normal(7, 1.2), 3.5, 9.5)
    sleep_quality = np.clip(np.random.normal(6.5, 1.8), 1, 10)
    snoring_apnea = np.random.choice([0, 1], p=[0.75, 0.25])

    stress_level = np.clip(np.random.normal(5, 2), 1, 10)

    smoking_per_day = np.random.choice(
        [0, 5, 10, 20],
        p=[0.55, 0.2, 0.15, 0.1]
    )

    alcohol_units = np.clip(np.random.normal(4, 3), 0, 20)
    physical_activity = np.clip(np.random.normal(6, 2), 1, 10)

    bmi = np.clip(np.random.normal(25, 4), 18, 40)

    systolic_bp = np.clip(np.random.normal(120, 15), 90, 190)
    diastolic_bp = np.clip(np.random.normal(80, 10), 60, 120)

    resting_hr = np.clip(np.random.normal(72, 10), 50, 110)

    # -------- HRV CALCULATION (NOT RANDOM) --------
    hrv_base = 75

    hrv_penalty = (
        (7 - sleep_duration) * 4 +
        (10 - sleep_quality) * 2 +
        stress_level * 2 +
        smoking_per_day * 0.6 +
        (resting_hr - 60) * 0.5
    )

    hrv_bonus = physical_activity * 3

    rmssd = np.clip(hrv_base - hrv_penalty + hrv_bonus, 15, 80)
    sdnn = np.clip(rmssd * 1.3, 20, 120)
    pnn50 = np.clip(rmssd * 0.45, 5, 40)

    # -------- RISK LABEL LOGIC --------
    risk_score = (
        (sleep_duration < 6) * 2 +
        (sleep_quality < 5) * 2 +
        (stress_level > 7) * 2 +
        (smoking_per_day >= 10) * 2 +
        (bmi >= 30) * 2 +
        (systolic_bp >= 140) * 3 +
        (rmssd < 30) * 3
    )

    if risk_score <= 4:
        risk_class = 0  # Low
    elif risk_score <= 9:
        risk_class = 1  # Medium
    else:
        risk_class = 2  # High

    data.append([
        age, sleep_duration, sleep_quality, snoring_apnea,
        stress_level, smoking_per_day, alcohol_units,
        physical_activity, bmi, systolic_bp, diastolic_bp,
        resting_hr, rmssd, sdnn, pnn50, risk_class
    ])

columns = [
    "age",
    "sleep_duration",
    "sleep_quality",
    "snoring_apnea",
    "stress_level",
    "smoking_per_day",
    "alcohol_units_per_week",
    "physical_activity_level",
    "bmi",
    "systolic_bp",
    "diastolic_bp",
    "resting_heart_rate",
    "rmssd",
    "sdnn",
    "pnn50",
    "risk_class"
]

df = pd.DataFrame(data, columns=columns)
df.to_csv("cardio_dataset.csv", index=False)

print("Dataset generated:", df.shape)
print(df.head())
# utils/recommendations.py

def generate_recommendations(user_data, hrv_metrics, risk_class):
    """
    Generates personalized, non-diagnostic cardiovascular recommendations
    based on lifestyle, HRV metrics, and predicted risk class.
    """

    recommendations = []

    # -------------------------
    # EXTRACT INPUTS
    # -------------------------
    sleep_duration = user_data["sleep_duration"]
    sleep_quality = user_data["sleep_quality"]
    stress_level = user_data["stress_level"]
    activity_level = user_data["physical_activity_level"]
    smoking = user_data["smoker_cigs_per_day"]

    rmssd = float(hrv_metrics["rmssd"])
    sdnn = float(hrv_metrics["sdnn"])
    pnn50 = float(hrv_metrics["pnn50"])

    # -------------------------
    # SLEEP RECOMMENDATIONS
    # -------------------------
    if sleep_duration < 7:
        recommendations.append(
            "Aim for 7–8 hours of sleep to support overnight heart recovery."
        )

    if sleep_quality < 6:
        recommendations.append(
            "Improve sleep quality by reducing late-night screen exposure and caffeine."
        )

    # -------------------------
    # STRESS & RECOVERY
    # -------------------------
    if stress_level >= 7:
        recommendations.append(
            "High stress can reduce heart rate variability. Consider breathing exercises, short walks, or mindfulness."
        )

    # -------------------------
    # PHYSICAL ACTIVITY
    # -------------------------
    if activity_level < 4:
        recommendations.append(
            "Regular moderate activity (30 minutes/day) can improve autonomic balance and HRV."
        )

    # -------------------------
    # SMOKING
    # -------------------------
    if smoking > 0:
        recommendations.append(
            "Reducing smoking can positively impact heart rhythm stability and overall cardiovascular health."
        )

    # -------------------------
    # HRV-SPECIFIC INSIGHTS
    # -------------------------
    if rmssd < 30:
        recommendations.append(
            "Low RMSSD suggests reduced recovery. Consistent sleep, stress control, and light aerobic exercise may help."
        )

    if sdnn < 50:
        recommendations.append(
            "Lower SDNN may reflect reduced adaptability to stress. Maintaining daily routines and physical activity can help."
        )

    # -------------------------
    # RISK-LEVEL GUIDANCE
    # -------------------------
    if risk_class == "High":
        recommendations.append(
            "Your current pattern indicates elevated cardiovascular risk. Consider consulting a healthcare professional for further evaluation."
        )
    elif risk_class == "Medium":
        recommendations.append(
            "Moderate risk detected. Small lifestyle improvements can significantly reduce long-term risk."
        )

    # -------------------------
    # POSITIVE FEEDBACK
    # -------------------------
    if not recommendations:
        recommendations.append(
            "Your lifestyle and recovery indicators are supporting good heart health. Maintain your current habits."
        )

    return recommendations
# utils/hrv_calculation.py

def calculate_hrv(
    sleep_duration: float,
    sleep_quality: int,
    snoring_apnea: int,
    stress_level: int
):
    """
    Derives HRV metrics (RMSSD, SDNN, pNN50) from sleep and lifestyle factors.
    Logic is physiologically inspired and bounded within clinically plausible ranges.
    """

    # -------------------------
    # BASELINE VALUES (Healthy Adult)
    # -------------------------
    rmssd = 42.0    # ms
    sdnn = 65.0     # ms
    pnn50 = 22.0    # %

    # -------------------------
    # SLEEP DURATION EFFECT
    # Optimal sleep: 7–8 hours
    # -------------------------
    if sleep_duration < 6:
        rmssd -= (6 - sleep_duration) * 3.0
    elif sleep_duration > 8:
        rmssd -= (sleep_duration - 8) * 1.0
    else:
        rmssd += 2.0

    # -------------------------
    # SLEEP QUALITY EFFECT (1–10)
    # -------------------------
    rmssd += (sleep_quality - 5) * 1.8

    # -------------------------
    # STRESS EFFECT (1–10)
    # -------------------------
    rmssd -= (stress_level - 5) * 2.5

    # -------------------------
    # SNORING / APNEA EFFECT
    # -------------------------
    if snoring_apnea == 1:
        rmssd *= 0.85
        sdnn *= 0.9

    # -------------------------
    # CLINICAL BOUNDING
    # -------------------------
    rmssd = round(max(15, min(65, rmssd)), 2)

    sdnn = round(
        max(35, min(100, rmssd * 1.6 + 5)),
        2
    )

    pnn50 = round(
        max(5, min(40, rmssd * 0.55)),
        2
    )

    return {
        "rmssd": rmssd,
        "sdnn": sdnn,
        "pnn50": pnn50
    }
# app/ml/predict.py

"""
Inference module for cardiovascular risk prediction.

Responsibilities:
- Load trained models & artifacts
- Prepare input features
- Run ensemble prediction
- Generate SHAP-based explanations
"""

import os
import joblib
import numpy as np

# -------------------------------------------------
# LOAD ARTIFACTS (ONCE)
# -------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

ensemble_path = os.path.join(BASE_DIR, "ensemble.pkl")
scaler_path = os.path.join(BASE_DIR, "scaler.pkl")
feature_path = os.path.join(BASE_DIR, "feature_order.pkl")
shap_path = os.path.join(BASE_DIR, "shap_explainer.pkl")

gb_model, lgbm_model, cat_model, ensemble_weights = joblib.load(ensemble_path)
scaler = joblib.load(scaler_path)
feature_order = joblib.load(feature_path)
shap_explainer = joblib.load(shap_path)

RISK_LABELS = ["Low", "Medium", "High"]

# Default values for optional or missing features
DEFAULT_FEATURE_VALUES = {
    # Lifestyle
    "alcohol_units_per_week": 0.0,
}

# -------------------------------------------------
# PREDICTION FUNCTION
# -------------------------------------------------
def predict_risk(user_features: dict):
    """
    Predict cardiovascular risk using weighted ensemble.

    Args:
        user_features (dict): input features matching training data

    Returns:
        dict with:
        - risk_class
        - probability
        - class_probabilities
        - shap_explanation
    """

    # -------------------------
    # FEATURE ALIGNMENT (robust to missing optional features)
    # -------------------------
    feature_values = []
    missing_keys = []
    for f in feature_order:
        if f in user_features:
            feature_values.append(user_features[f])
        elif f in DEFAULT_FEATURE_VALUES:
            feature_values.append(DEFAULT_FEATURE_VALUES[f])
        else:
            # Fallback default for any unprovided numeric feature
            feature_values.append(0.0)
            missing_keys.append(f)

    feature_vector = np.array([feature_values], dtype=float)

    # -------------------------
    # SCALING
    # -------------------------
    feature_vector_scaled = scaler.transform(feature_vector)

    # -------------------------
    # MODEL PROBABILITIES
    # Order assumed: [Low, Medium, High]
    # -------------------------
    gb_proba = gb_model.predict_proba(feature_vector_scaled)[0]
    lgbm_proba = lgbm_model.predict_proba(feature_vector_scaled)[0]
    cat_proba = cat_model.predict_proba(feature_vector_scaled)[0]

    # -------------------------
    # WEIGHTED ENSEMBLE
    # -------------------------
    final_proba = (
        ensemble_weights["gb"] * gb_proba +
        ensemble_weights["lgbm"] * lgbm_proba +
        ensemble_weights["cat"] * cat_proba
    )

    predicted_index = int(np.argmax(final_proba))
    predicted_class = RISK_LABELS[predicted_index]
    predicted_probability = float(final_proba[predicted_index])

    # -------------------------
    # SHAP EXPLANATION (LightGBM)
    # -------------------------
    shap_values = shap_explainer.shap_values(feature_vector_scaled)

    # shap_values can be a list (multiclass) or a 2D array (binary/ovr)
    if isinstance(shap_values, list):
        # Multiclass: pick the array corresponding to predicted class
        class_shap = shap_values[predicted_index][0]
    else:
        # Binary or single-output: use the first (and only) sample row
        class_shap = shap_values[0]

    # Normalize to 1D float array to avoid ambiguous comparisons in sorting
    class_shap = np.asarray(class_shap, dtype=float).reshape(-1)
    pairs = list(zip(feature_order, class_shap.tolist()))
    pairs_sorted = sorted(pairs, key=lambda x: abs(x[1]), reverse=True)[:6]
    shap_explanation = dict(pairs_sorted)

    return {
        "risk_class": predicted_class,
        "risk_probability": round(predicted_probability, 3),
        "class_probabilities": {
            "Low": round(float(final_proba[0]), 3),
            "Medium": round(float(final_proba[1]), 3),
            "High": round(float(final_proba[2]), 3),
        },
        "shap_explanation": shap_explanation
    }
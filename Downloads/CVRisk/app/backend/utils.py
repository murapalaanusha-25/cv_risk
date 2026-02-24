import numpy as np
from rules import INPUT_RANGES

def validate_input(data):
    errors = []

    for key, (low, high) in INPUT_RANGES.items():
        if key not in data:
            errors.append(f"{key} missing")
            continue

        value = data[key]

        if not (low <= value <= high):
            errors.append(f"{key} must be between {low} and {high}")

    return errors


def ensemble_predict(models, weights, X):
    gb, lgbm, cat = models

    p1 = gb.predict_proba(X)
    p2 = lgbm.predict_proba(X)
    p3 = cat.predict_proba(X)

    final_prob = (
        weights["gb"] * p1 +
        weights["lgbm"] * p2 +
        weights["cat"] * p3
    )

    return final_prob
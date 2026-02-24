# app/ml/train_model.py

"""
Model training pipeline for cardiovascular risk prediction.

Trains an ensemble of:
- Gradient Boosting
- LightGBM
- CatBoost

Artifacts saved:
- ensemble.pkl          (models + weights)
- scaler.pkl            (feature scaling)
- feature_order.pkl     (input feature reference)
- shap_explainer.pkl    (SHAP explainability)
"""

import os
import joblib
import numpy as np
import pandas as pd
import shap

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report

from sklearn.ensemble import GradientBoostingClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier

# -------------------------------------------------
# CONFIGURATION
# -------------------------------------------------
RANDOM_STATE = 42
TEST_SIZE = 0.2
RISK_CLASSES = [0, 1, 2]  # Low, Medium, High

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # app/
DATA_DIR = os.path.join(BASE_DIR, "data")
CSV_PATH = os.path.join(DATA_DIR, "cardio_dataset.csv")

MODEL_DIR = os.path.join(BASE_DIR, "ml")
os.makedirs(MODEL_DIR, exist_ok=True)

# -------------------------------------------------
# LOAD DATA
# -------------------------------------------------
print(f"Loading dataset from: {CSV_PATH}")
df = pd.read_csv(CSV_PATH)

if "risk_class" not in df.columns:
    raise ValueError("Target column 'risk_class' not found in dataset")

X = df.drop(columns=["risk_class"])
y = df["risk_class"]

print(f"Dataset shape: {df.shape}")
print(f"Feature count: {X.shape[1]}")

# -------------------------------------------------
# TRAIN / TEST SPLIT
# -------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y
)

# -------------------------------------------------
# SCALING
# -------------------------------------------------
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# -------------------------------------------------
# MODEL DEFINITIONS
# -------------------------------------------------
gb_model = GradientBoostingClassifier(random_state=RANDOM_STATE)

lgbm_model = LGBMClassifier(
    random_state=RANDOM_STATE,
    n_estimators=200,
    learning_rate=0.05
)

cat_model = CatBoostClassifier(
    random_state=RANDOM_STATE,
    verbose=0,
    depth=6,
    learning_rate=0.05
)

# -------------------------------------------------
# TRAIN MODELS
# -------------------------------------------------
print("\nTraining Gradient Boosting...")
gb_model.fit(X_train_scaled, y_train)

print("Training LightGBM...")
lgbm_model.fit(X_train_scaled, y_train)

print("Training CatBoost...")
cat_model.fit(X_train_scaled, y_train)

# -------------------------------------------------
# EVALUATION FUNCTION
# -------------------------------------------------
def evaluate_model(model, X, y, name):
    probs = model.predict_proba(X)
    y_bin = label_binarize(y, classes=RISK_CLASSES)

    auc = roc_auc_score(
        y_bin,
        probs,
        average="macro",
        multi_class="ovr"
    )

    acc = accuracy_score(y, model.predict(X))

    print(f"\n{name}")
    print(f"Accuracy: {acc:.4f}")
    print(f"ROC-AUC (macro): {auc:.4f}")
    print(classification_report(y, model.predict(X)))

    return auc

# -------------------------------------------------
# EVALUATE
# -------------------------------------------------
auc_gb = evaluate_model(gb_model, X_test_scaled, y_test, "Gradient Boosting")
auc_lgbm = evaluate_model(lgbm_model, X_test_scaled, y_test, "LightGBM")
auc_cat = evaluate_model(cat_model, X_test_scaled, y_test, "CatBoost")

# -------------------------------------------------
# ENSEMBLE WEIGHTS (AUC-BASED)
# -------------------------------------------------
total_auc = auc_gb + auc_lgbm + auc_cat

ensemble_weights = {
    "gb": auc_gb / total_auc,
    "lgbm": auc_lgbm / total_auc,
    "cat": auc_cat / total_auc
}

print("\nEnsemble weights:")
for k, v in ensemble_weights.items():
    print(f"{k}: {v:.3f}")

# -------------------------------------------------
# SAVE ARTIFACTS
# -------------------------------------------------
joblib.dump(
    (gb_model, lgbm_model, cat_model, ensemble_weights),
    os.path.join(MODEL_DIR, "ensemble.pkl")
)

joblib.dump(scaler, os.path.join(MODEL_DIR, "scaler.pkl"))
joblib.dump(list(X.columns), os.path.join(MODEL_DIR, "feature_order.pkl"))

# -------------------------------------------------
# SHAP EXPLAINER (Tree-based)
# -------------------------------------------------
shap_explainer = shap.TreeExplainer(lgbm_model)
joblib.dump(shap_explainer, os.path.join(MODEL_DIR, "shap_explainer.pkl"))

print("\nTraining completed successfully.")
print("Artifacts saved in: app/ml/")
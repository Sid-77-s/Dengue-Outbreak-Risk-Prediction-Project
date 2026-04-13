"""
ml_model.py
============
Dengue Outbreak Risk Prediction Project
-----------------------------------------
Logistic Regression baseline model for comparison with the Bayesian Network.
Trains on engineered features and evaluates with accuracy + confusion matrix.
"""

import os
import warnings
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (accuracy_score, classification_report,
                              confusion_matrix, ConfusionMatrixDisplay)

import joblib

warnings.filterwarnings("ignore")

BASE_DIR  = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "processed_dengue.csv")
OUT_DIR   = os.path.join(BASE_DIR, "outputs")
MODEL_DIR = os.path.join(BASE_DIR, "data")
os.makedirs(OUT_DIR, exist_ok=True)

# Features used for training
FEATURE_COLS = [
    "Cases", "Deaths", "DeathRate", "CaseGrowthRate",
    "MovingAvgCases", "Rainfall_mm", "Temperature_C",
    "Humidity_pct", "PopDensity", "CasesPer1000Density",
    "RegionCode", "PreviousCases"
]
TARGET_COL = "RiskLevel"
LABEL_ORDER = ["Low", "Medium", "High"]


# ─── 1. Load & Prepare ────────────────────────────────────────────────────────
def load_data(path: str):
    df = pd.read_csv(path)

    # Drop rows with NaN in features or target
    df = df.dropna(subset=FEATURE_COLS + [TARGET_COL])

    X = df[FEATURE_COLS]
    y = df[TARGET_COL]

    # Encode labels: Low=0, Medium=1, High=2
    le = LabelEncoder()
    le.fit(LABEL_ORDER)
    y_enc = le.transform(y)

    return X, y_enc, le, df


# ─── 2. Train Model ───────────────────────────────────────────────────────────
def train_model(X, y):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc  = scaler.transform(X_test)

    clf = LogisticRegression(
        max_iter=1000,
        solver="lbfgs",
        C=1.0,
        random_state=42
    )
    clf.fit(X_train_sc, y_train)

    return clf, scaler, X_test_sc, y_test


# ─── 3. Evaluate ──────────────────────────────────────────────────────────────
def evaluate_model(clf, scaler, X_test_sc, y_test, le):
    y_pred = clf.predict(X_test_sc)

    acc = accuracy_score(y_test, y_pred)
    print(f"\n📊 Logistic Regression Accuracy: {acc:.4f} ({acc*100:.1f}%)")
    print("\nClassification Report (Logistic Regression):")
    print(classification_report(y_test, y_pred,
                                 target_names=le.classes_))

    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1, 2])
    labels_str = le.classes_   # Low, Medium, High

    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Oranges",
                xticklabels=labels_str, yticklabels=labels_str)
    plt.title("Logistic Regression — Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    cm_path = os.path.join(OUT_DIR, "confusion_matrix_lr.png")
    plt.savefig(cm_path, dpi=150)
    plt.close()
    print(f"   Confusion matrix saved → outputs/confusion_matrix_lr.png")

    return acc


# ─── 4. Feature Importance ────────────────────────────────────────────────────
def plot_feature_importance(clf, scaler, le):
    """
    Plot coefficient magnitudes per class (multi-class LR).
    """
    coefs = np.abs(clf.coef_).mean(axis=0)
    feat_imp = pd.Series(coefs, index=FEATURE_COLS).sort_values(ascending=False)

    plt.figure(figsize=(9, 5))
    feat_imp.plot(kind="bar", color="#4C72B0", edgecolor="white")
    plt.title("Logistic Regression — Feature Importance (Mean |Coefficient|)")
    plt.ylabel("|Coefficient|")
    plt.xlabel("Feature")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    fi_path = os.path.join(OUT_DIR, "feature_importance_lr.png")
    plt.savefig(fi_path, dpi=150)
    plt.close()
    print(f"   Feature importance saved → outputs/feature_importance_lr.png")


# ─── 5. Save Model Artifacts ──────────────────────────────────────────────────
def save_model(clf, scaler, le):
    joblib.dump(clf,    os.path.join(MODEL_DIR, "lr_model.pkl"))
    joblib.dump(scaler, os.path.join(MODEL_DIR, "lr_scaler.pkl"))
    joblib.dump(le,     os.path.join(MODEL_DIR, "label_encoder.pkl"))
    print("\n   Model artifacts saved → data/lr_model.pkl, lr_scaler.pkl, label_encoder.pkl")


# ─── 6. Predict Single Row (used by dashboard) ────────────────────────────────
def predict_single(features_dict: dict) -> dict:
    """
    Load saved model and predict outbreak risk for a single input.
    Returns: {"risk": "Low/Medium/High", "probabilities": {...}}
    """
    clf    = joblib.load(os.path.join(MODEL_DIR, "lr_model.pkl"))
    scaler = joblib.load(os.path.join(MODEL_DIR, "lr_scaler.pkl"))
    le     = joblib.load(os.path.join(MODEL_DIR, "label_encoder.pkl"))

    row = [features_dict.get(col, 0) for col in FEATURE_COLS]
    X   = scaler.transform([row])
    pred_enc  = clf.predict(X)[0]
    pred_prob = clf.predict_proba(X)[0]

    risk       = le.inverse_transform([pred_enc])[0]
    prob_dict  = dict(zip(le.classes_, pred_prob))
    return {"risk": risk, "probabilities": prob_dict}


# ─── 7. Main ─────────────────────────────────────────────────────────────────
def run_ml_model():
    print("=" * 60)
    print("  DENGUE OUTBREAK — LOGISTIC REGRESSION BASELINE")
    print("=" * 60)

    X, y, le, df = load_data(DATA_PATH)
    print(f"[1] Dataset loaded: {len(X)} samples, {X.shape[1]} features")
    print(f"    Label distribution:\n{df[TARGET_COL].value_counts().to_string()}")

    clf, scaler, X_test_sc, y_test = train_model(X, y)
    print(f"\n[2] Model trained on {int(len(X)*0.8)} samples, evaluated on {len(y_test)}")

    acc = evaluate_model(clf, scaler, X_test_sc, y_test, le)
    plot_feature_importance(clf, scaler, le)
    save_model(clf, scaler, le)

    return clf, scaler, le, acc


if __name__ == "__main__":
    run_ml_model()

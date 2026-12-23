
import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.ensemble import IsolationForest
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parents[3]

TRAIN_PATH = ROOT / "datasets/processed/benign_train.csv"
REDUCED_PATH = ROOT / "backend/models/isolation_forest_reduced.pkl"
OUTPUT_PATH = ROOT / "backend/models/isolation_forest_final.pkl"

TARGET_FPR = 0.05

PARAMS = {
    "n_estimators": 200,
    "max_samples": "auto",
    "contamination": "auto",
    "random_state": 42,
    "n_jobs": -1
}


print("Loading benign dataset...")

df = pd.read_csv(TRAIN_PATH)

artifact = joblib.load(REDUCED_PATH)
features = artifact["features"]

X = df[features].astype(float)

if not np.isfinite(X.to_numpy()).all():
    raise ValueError("Dataset contains invalid values.")

train_data, calibration_data = train_test_split(
    X,
    test_size=0.20,
    random_state=42
)

print("Training records:", len(train_data))
print("Calibration records:", len(calibration_data))
print("Selected features:", len(features))


print("\nTraining final Isolation Forest...")

model = IsolationForest(**PARAMS)
model.fit(train_data)


print("\nCalibrating anomaly threshold...")

scores = -model.decision_function(calibration_data)
sorted_scores = np.sort(scores)

allowed_fp = int(TARGET_FPR * len(sorted_scores))

threshold = sorted_scores[
    len(sorted_scores) - allowed_fp - 1
]

observed_fpr = np.mean(scores > threshold)


final_artifact = {
    "model": model,
    "features": features,
    "threshold": float(threshold),
    "target_fpr": TARGET_FPR,
    "calibration_fpr": float(observed_fpr),
    "algorithm": "IsolationForest",
    "n_estimators": PARAMS["n_estimators"]
}

joblib.dump(final_artifact, OUTPUT_PATH)

print("\n========== FINAL MODEL ==========")
print("Algorithm:", final_artifact["algorithm"])
print("Features:", len(features))
print("Threshold:", round(threshold, 6))
print("Calibration FPR:", round(observed_fpr, 4))
print("Saved at:", OUTPUT_PATH)

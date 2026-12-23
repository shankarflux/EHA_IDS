
import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.ensemble import IsolationForest
from sklearn.model_selection import train_test_split


# -----------------------------------------
# PROJECT PATHS
# -----------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[3]

TRAIN_FILE = (
    PROJECT_ROOT / "datasets/processed/benign_train.csv"
)

MODEL_DIR = PROJECT_ROOT / "backend/models"

MODEL_FILE = (
    MODEL_DIR / "isolation_forest_calibrated.pkl"
)


# -----------------------------------------
# MODEL CONFIGURATION
# -----------------------------------------

ML_FEATURES = [
    "duration",
    "packets_toserver",
    "packets_toclient",
    "bytes_toserver",
    "bytes_toclient",
    "total_packets",
    "total_bytes",
    "average_packet_size",
    "packets_per_second",
    "bytes_per_second"
]

TARGET_FPR = 0.05


# -----------------------------------------
# CALIBRATION FUNCTION
# -----------------------------------------

def calibrate_model():

    if not TRAIN_FILE.exists():
        raise FileNotFoundError(
            f"Training dataset not found: {TRAIN_FILE}"
        )

    print("Loading benign training dataset...")

    data = pd.read_csv(TRAIN_FILE)

    X = data[ML_FEATURES].copy()

    if X.isnull().values.any():
        raise ValueError("Training data contains missing values.")

    if not np.isfinite(X.to_numpy()).all():
        raise ValueError("Training data contains invalid values.")

    print("Dataset loaded:", X.shape)

    # -------------------------------------
    # SPLIT TRAINING AND CALIBRATION DATA
    # -------------------------------------

    X_train, X_calibration = train_test_split(
        X,
        test_size=0.20,
        random_state=42
    )

    print("\nDataset split completed.")
    print("Model training samples:", len(X_train))
    print("Calibration samples:", len(X_calibration))

    # -------------------------------------
    # TRAIN NEW ISOLATION FOREST
    # -------------------------------------

    print("\nTraining calibrated Isolation Forest...")

    model = IsolationForest(
        n_estimators=200,
        max_samples="auto",
        contamination="auto",
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train)

    print("Model training completed.")

    # -------------------------------------
    # CALCULATE BENIGN ANOMALY SCORES
    # -------------------------------------

    print("\nCalculating calibration scores...")

    calibration_scores = (
        -model.decision_function(X_calibration)
    )

    # -------------------------------------
    # SELECT THRESHOLD
    # -------------------------------------

    sorted_scores = np.sort(calibration_scores)

    allowed_false_positives = int(
        TARGET_FPR * len(sorted_scores)
    )

    threshold_index = (
        len(sorted_scores)
        - allowed_false_positives
        - 1
    )

    threshold = float(
        sorted_scores[threshold_index]
    )

    calibration_predictions = (
        calibration_scores > threshold
    )

    observed_fpr = (
        calibration_predictions.sum()
        / len(calibration_scores)
    )

    print("\nThreshold calibration completed.")

    # -------------------------------------
    # SAVE MODEL AND THRESHOLD TOGETHER
    # -------------------------------------

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    artifact = {
        "model": model,
        "threshold": threshold,
        "features": ML_FEATURES,
        "target_fpr": TARGET_FPR,
        "observed_calibration_fpr": float(observed_fpr)
    }

    joblib.dump(artifact, MODEL_FILE)

    # -------------------------------------
    # DISPLAY SUMMARY
    # -------------------------------------

    print("\n========== CALIBRATION SUMMARY ==========")

    print("Algorithm: Isolation Forest")
    print("Training samples:", len(X_train))
    print("Calibration samples:", len(X_calibration))
    print("Number of trees:", model.n_estimators)

    print("Target false-positive rate:", TARGET_FPR)
    print("Selected threshold:", round(threshold, 6))

    print(
        "Observed calibration FPR:",
        f"{observed_fpr:.4%}"
    )

    print("Saved model:", MODEL_FILE)

    print("=========================================")


if __name__ == "__main__":
    calibrate_model()


import joblib
import pandas as pd

from pathlib import Path
from sklearn.ensemble import IsolationForest


# -----------------------------------------
# PROJECT PATHS
# -----------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[3]

TRAIN_FILE = (
    PROJECT_ROOT
    / "datasets/processed/benign_train.csv"
)

MODEL_DIR = PROJECT_ROOT / "backend/models"
MODEL_FILE = MODEL_DIR / "isolation_forest.pkl"


# -----------------------------------------
# FEATURES USED BY THE ML MODEL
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


# -----------------------------------------
# TRAINING FUNCTION
# -----------------------------------------

def train_model():

    print("Loading benign training dataset...")

    if not TRAIN_FILE.exists():
        raise FileNotFoundError(
            f"Training dataset not found: {TRAIN_FILE}"
        )

    data = pd.read_csv(TRAIN_FILE)

    print("Dataset loaded successfully.")
    print("Dataset shape:", data.shape)

    # Select only the ML features.
    X_train = data[ML_FEATURES].copy()

    # Check for invalid values.
    if X_train.isnull().values.any():
        raise ValueError("Training data contains missing values.")

    if not X_train.map(lambda value: pd.notna(value) and abs(value) != float("inf")).all().all():
        raise ValueError("Training data contains infinite or invalid values.")

    print("\nFeatures selected:", len(ML_FEATURES))
    print("Training samples:", len(X_train))

    # -------------------------------------
    # CREATE ISOLATION FOREST
    # -------------------------------------

    print("\nInitializing Isolation Forest...")

    model = IsolationForest(
        n_estimators=200,
        max_samples="auto",
        contamination="auto",
        random_state=42,
        n_jobs=-1
    )

    # -------------------------------------
    # TRAIN MODEL
    # -------------------------------------

    print("Training model...")

    model.fit(X_train)

    print("Model training completed.")

    # -------------------------------------
    # SAVE TRAINED MODEL
    # -------------------------------------

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, MODEL_FILE)

    print("\n========== MODEL TRAINING SUMMARY ==========")
    print("Algorithm: Isolation Forest")
    print("Training samples:", len(X_train))
    print("Features:", len(ML_FEATURES))
    print("Trees:", model.n_estimators)
    print("Model saved at:", MODEL_FILE)
    print("============================================")


if __name__ == "__main__":
    train_model()

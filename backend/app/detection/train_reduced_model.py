
import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.ensemble import IsolationForest

ROOT = Path(__file__).resolve().parents[3]

DATASET_FILE = ROOT / "datasets/processed/benign_train.csv"
MODEL_DIR = ROOT / "backend/models"

REDUCED_FEATURES = [
    "duration",
    "packets_toserver",
    "packets_toclient",
    "bytes_toserver",
    "bytes_toclient",
    "average_packet_size",
    "packets_per_second",
    "bytes_per_second"
]


def main():

    print("Loading benign training dataset...")

    data = pd.read_csv(DATASET_FILE)

    X = data[REDUCED_FEATURES].copy()

    if not np.isfinite(X.to_numpy()).all():
        raise ValueError("Invalid values found in training data.")

    print("Training records:", len(X))
    print("Number of features:", len(REDUCED_FEATURES))

    print("\nFeatures used:")

    for feature in REDUCED_FEATURES:
        print("-", feature)

    print("\nTraining reduced Isolation Forest...")

    model = IsolationForest(
        n_estimators=200,
        max_samples="auto",
        contamination="auto",
        random_state=42,
        n_jobs=-1
    )

    model.fit(X)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    model_path = MODEL_DIR / "isolation_forest_reduced.pkl"

    artifact = {
        "model": model,
        "features": REDUCED_FEATURES
    }

    joblib.dump(artifact, model_path)

    print("\nModel training completed.")
    print("Model saved at:", model_path)


if __name__ == "__main__":
    main()


import joblib
import numpy as np
import pandas as pd

from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]

DATASET_FILE = ROOT / "datasets/processed/evaluation.csv"
BASELINE_FILE = ROOT / "backend/models/isolation_forest.pkl"
CALIBRATED_FILE = ROOT / "backend/models/isolation_forest_calibrated.pkl"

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

QUANTILES = [0.50, 0.75, 0.90, 0.95, 0.99, 1.00]


def analyze_scores(label, scores, threshold):
    total = len(scores)
    detected = int((scores > threshold).sum())
    detection_rate = detected / total * 100

    print(f"\nCategory: {label}")
    print("Total records:", total)
    print(f"Detection threshold: {threshold:.6f}")
    print(f"Detected anomalies: {detected}")
    print(f"Detection rate: {detection_rate:.2f}%")

    print("\nScore distribution:")
    print(f"Mean:   {np.mean(scores):.6f}")
    print(f"Std:    {np.std(scores):.6f}")
    print(f"Min:    {np.min(scores):.6f}")

    for q in QUANTILES:
        value = np.quantile(scores, q)
        print(f"{q * 100:5.0f}th percentile: {value:.6f}")

    print(f"Max:    {np.max(scores):.6f}")


def main():
    print("Loading evaluation dataset...")
    data = pd.read_csv(DATASET_FILE)

    X = data[ML_FEATURES].copy()
    labels = data["Label"].str.strip()

    if not np.isfinite(X.to_numpy()).all():
        raise ValueError("Invalid numerical values found in evaluation data.")

    print("Evaluation records:", len(data))

    print("\nLoading models...")
    baseline = joblib.load(BASELINE_FILE)

    calibrated_artifact = joblib.load(CALIBRATED_FILE)
    calibrated = calibrated_artifact["model"]
    calibrated_threshold = calibrated_artifact["threshold"]

    if calibrated_artifact["features"] != ML_FEATURES:
        raise ValueError("Feature order mismatch.")

    print("Models loaded successfully.")

    baseline_scores = -baseline.decision_function(X)
    calibrated_scores = -calibrated.decision_function(X)

    baseline_threshold = 0.0

    print("\n==============================================")
    print("       BASELINE MODEL SCORE ANALYSIS")
    print("==============================================")

    for label in sorted(labels.unique()):
        scores = baseline_scores[labels == label]
        analyze_scores(label, scores, baseline_threshold)

    print("\n==============================================")
    print("      CALIBRATED MODEL SCORE ANALYSIS")
    print("==============================================")

    print(f"\nCalibration target FPR: "
          f"{calibrated_artifact['target_fpr']:.2%}")
    print(f"Observed calibration FPR: "
          f"{calibrated_artifact['observed_calibration_fpr']:.2%}")

    for label in sorted(labels.unique()):
        scores = calibrated_scores[labels == label]
        analyze_scores(label, scores, calibrated_threshold)

    print("\n==============================================")
    print("             ANALYSIS COMPLETED")
    print("==============================================")


if __name__ == "__main__":
    main()

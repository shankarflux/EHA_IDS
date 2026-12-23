
import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.metrics import confusion_matrix

ROOT = Path(__file__).resolve().parents[3]

DATASET_FILE = ROOT / "datasets/processed/evaluation.csv"
MODEL_FILE = ROOT / "backend/models/isolation_forest_calibrated.pkl"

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


def calculate_metrics(actual, predictions):

    tn, fp, fn, tp = confusion_matrix(
        actual, predictions, labels=[0, 1]
    ).ravel()

    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0
    fpr = fp / (fp + tn) if fp + tn else 0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    return precision, recall, f1, fpr, tp, fp


def main():

    print("Loading evaluation dataset...")
    data = pd.read_csv(DATASET_FILE)

    X = data[ML_FEATURES]
    actual = (data["Label"].str.strip() != "BENIGN").astype(int)

    print("Loading calibrated model...")
    artifact = joblib.load(MODEL_FILE)

    model = artifact["model"]
    original_threshold = artifact["threshold"]

    scores = -model.decision_function(X)

    thresholds = [
        0.000000,
        0.005000,
        0.010000,
        0.015000,
        0.020000,
        0.025000,
        0.030000,
        0.040000,
        0.050000,
        original_threshold
    ]

    print("\nOriginal calibrated threshold:", original_threshold)

    print("\n========== THRESHOLD SENSITIVITY ==========")

    print(
        f"{'Threshold':>12}"
        f"{'Precision':>12}"
        f"{'Recall':>12}"
        f"{'F1':>12}"
        f"{'FPR':>12}"
        f"{'TP':>10}"
        f"{'FP':>10}"
    )

    for threshold in thresholds:

        predictions = (scores > threshold).astype(int)

        precision, recall, f1, fpr, tp, fp = calculate_metrics(
            actual, predictions
        )

        print(
            f"{threshold:12.6f}"
            f"{precision:12.4f}"
            f"{recall:12.4f}"
            f"{f1:12.4f}"
            f"{fpr:12.4f}"
            f"{tp:10d}"
            f"{fp:10d}"
        )

    print("\n============================================")

    print("\nATTACK CATEGORY DETECTION")

    for threshold in thresholds:

        predictions = (scores > threshold).astype(int)

        print(f"\nThreshold: {threshold:.6f}")

        for label in ["FTP-Patator", "SSH-Patator"]:

            mask = data["Label"].str.strip() == label

            total = int(mask.sum())
            detected = int(predictions[mask].sum())

            rate = detected / total * 100 if total else 0

            print(
                f"{label}: {detected}/{total} "
                f"({rate:.2f}%)"
            )


if __name__ == "__main__":
    main()


import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score,
    average_precision_score
)

ROOT = Path(__file__).resolve().parents[3]

DATASET_FILE = ROOT / "datasets/processed/evaluation.csv"
BASELINE_FILE = ROOT / "backend/models/isolation_forest.pkl"
REDUCED_FILE = ROOT / "backend/models/isolation_forest_reduced.pkl"

BASELINE_FEATURES = [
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


def calculate_metrics(actual, predictions, scores):

    tn, fp, fn, tp = confusion_matrix(
        actual, predictions, labels=[0, 1]
    ).ravel()

    return {
        "accuracy": accuracy_score(actual, predictions),
        "precision": precision_score(
            actual, predictions, zero_division=0
        ),
        "recall": recall_score(
            actual, predictions, zero_division=0
        ),
        "f1": f1_score(
            actual, predictions, zero_division=0
        ),
        "fpr": fp / (fp + tn) if (fp + tn) else 0,
        "roc_auc": roc_auc_score(actual, scores),
        "average_precision": average_precision_score(
            actual, scores
        ),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp
    }


def main():

    print("Loading evaluation dataset...")

    data = pd.read_csv(DATASET_FILE)

    actual = (
        data["Label"].str.strip() != "BENIGN"
    ).astype(int)

    print("Evaluation records:", len(data))

    print("\nLoading baseline model...")

    baseline = joblib.load(BASELINE_FILE)

    X_baseline = data[BASELINE_FEATURES]

    baseline_scores = -baseline.decision_function(X_baseline)
    baseline_predictions = (
        baseline.predict(X_baseline) == -1
    ).astype(int)

    print("Loading reduced model...")

    reduced_artifact = joblib.load(REDUCED_FILE)

    reduced = reduced_artifact["model"]
    reduced_features = reduced_artifact["features"]

    X_reduced = data[reduced_features]

    if not np.isfinite(X_reduced.to_numpy()).all():
        raise ValueError("Invalid reduced feature values.")

    reduced_scores = -reduced.decision_function(X_reduced)

    reduced_predictions = (
        reduced.predict(X_reduced) == -1
    ).astype(int)

    print("Models loaded successfully.")

    baseline_metrics = calculate_metrics(
        actual, baseline_predictions, baseline_scores
    )

    reduced_metrics = calculate_metrics(
        actual, reduced_predictions, reduced_scores
    )

    metrics = [
        ("Accuracy", "accuracy"),
        ("Precision", "precision"),
        ("Recall", "recall"),
        ("F1-score", "f1"),
        ("False Positive Rate", "fpr"),
        ("ROC-AUC", "roc_auc"),
        ("Average Precision", "average_precision")
    ]

    print("\n========== FEATURE MODEL COMPARISON ==========")

    print(
        f"{'Metric':<24}"
        f"{'Baseline (10)':>16}"
        f"{'Reduced (8)':>16}"
    )

    for name, key in metrics:

        print(
            f"{name:<24}"
            f"{baseline_metrics[key]:>16.4f}"
            f"{reduced_metrics[key]:>16.4f}"
        )

    print("\n========== CONFUSION MATRICES ==========")

    for name, result in [
        ("BASELINE (10 FEATURES)", baseline_metrics),
        ("REDUCED (8 FEATURES)", reduced_metrics)
    ]:

        print(f"\n{name}")
        print("                 Predicted")
        print("                 Benign   Attack")

        print(
            f"Actual Benign    {result['tn']:6d}"
            f"   {result['fp']:6d}"
        )

        print(
            f"Actual Attack    {result['fn']:6d}"
            f"   {result['tp']:6d}"
        )

    print("\n========== CATEGORY DETECTION ==========")

    results = pd.DataFrame({
        "Label": data["Label"].str.strip(),
        "Baseline": baseline_predictions,
        "Reduced": reduced_predictions
    })

    for label, group in results.groupby("Label"):

        total = len(group)

        baseline_detected = int(group["Baseline"].sum())
        reduced_detected = int(group["Reduced"].sum())

        print(f"\nCategory: {label}")
        print("Total flows:", total)

        print(
            f"Baseline: {baseline_detected} "
            f"({baseline_detected / total:.2%})"
        )

        print(
            f"Reduced:  {reduced_detected} "
            f"({reduced_detected / total:.2%})"
        )

    print("\n============================================")


if __name__ == "__main__":
    main()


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


# -----------------------------------------
# PROJECT PATHS
# -----------------------------------------

ROOT = Path(__file__).resolve().parents[3]

DATASET_FILE = (
    ROOT / "datasets/processed/evaluation.csv"
)

BASELINE_FILE = (
    ROOT / "backend/models/isolation_forest.pkl"
)

CALIBRATED_FILE = (
    ROOT / "backend/models/isolation_forest_calibrated.pkl"
)


# -----------------------------------------
# MODEL FEATURES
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
# EVALUATION FUNCTION
# -----------------------------------------

def calculate_metrics(actual, predicted, scores):

    tn, fp, fn, tp = confusion_matrix(
        actual,
        predicted,
        labels=[0, 1]
    ).ravel()

    return {
        "accuracy": accuracy_score(actual, predicted),
        "precision": precision_score(
            actual, predicted, zero_division=0
        ),
        "recall": recall_score(
            actual, predicted, zero_division=0
        ),
        "f1": f1_score(
            actual, predicted, zero_division=0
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


# -----------------------------------------
# MAIN COMPARISON
# -----------------------------------------

def compare_models():

    print("Loading evaluation dataset...")

    data = pd.read_csv(DATASET_FILE)

    X = data[ML_FEATURES].copy()

    if not np.isfinite(X.to_numpy()).all():
        raise ValueError(
            "Evaluation data contains invalid numerical values."
        )

    actual = (
        data["Label"].str.strip() != "BENIGN"
    ).astype(int)

    print("Evaluation records:", len(X))

    # -------------------------------------
    # LOAD BASELINE MODEL
    # -------------------------------------

    print("\nLoading baseline model...")

    baseline = joblib.load(BASELINE_FILE)

    baseline_scores = (
        -baseline.decision_function(X)
    )

    baseline_predictions = (
        baseline.predict(X) == -1
    ).astype(int)

    # -------------------------------------
    # LOAD CALIBRATED MODEL
    # -------------------------------------

    print("Loading calibrated model...")

    calibrated_artifact = joblib.load(
        CALIBRATED_FILE
    )

    calibrated = calibrated_artifact["model"]

    threshold = calibrated_artifact["threshold"]

    calibrated_features = calibrated_artifact["features"]

    if calibrated_features != ML_FEATURES:
        raise ValueError(
            "Calibrated model feature order does not match."
        )

    calibrated_scores = (
        -calibrated.decision_function(X)
    )

    calibrated_predictions = (
        calibrated_scores > threshold
    ).astype(int)

    print("Models loaded successfully.")

    # -------------------------------------
    # CALCULATE METRICS
    # -------------------------------------

    baseline_metrics = calculate_metrics(
        actual,
        baseline_predictions,
        baseline_scores
    )

    calibrated_metrics = calculate_metrics(
        actual,
        calibrated_predictions,
        calibrated_scores
    )

    # -------------------------------------
    # DISPLAY COMPARISON
    # -------------------------------------

    metrics_to_display = [
        ("Accuracy", "accuracy"),
        ("Precision", "precision"),
        ("Recall", "recall"),
        ("F1-score", "f1"),
        ("False Positive Rate", "fpr"),
        ("ROC-AUC", "roc_auc"),
        ("Average Precision", "average_precision")
    ]

    print("\n========== MODEL COMPARISON ==========")

    print(f"{'Metric':<24} {'Baseline':>12} {'Calibrated':>12}")

    for name, key in metrics_to_display:

        print(
            f"{name:<24}"
            f"{baseline_metrics[key]:>12.4f}"
            f"{calibrated_metrics[key]:>12.4f}"
        )

    print("\n========== CONFUSION MATRICES ==========")

    for name, metrics in [
        ("BASELINE", baseline_metrics),
        ("CALIBRATED", calibrated_metrics)
    ]:

        print(f"\n{name}")

        print("                 Predicted")
        print("                 Benign   Attack")

        print(
            f"Actual Benign    "
            f"{metrics['tn']:6d}   {metrics['fp']:6d}"
        )

        print(
            f"Actual Attack    "
            f"{metrics['fn']:6d}   {metrics['tp']:6d}"
        )

    # -------------------------------------
    # ATTACK CATEGORY COMPARISON
    # -------------------------------------

    print("\n========== CATEGORY DETECTION ==========")

    results = pd.DataFrame({
        "Label": data["Label"],
        "Baseline": baseline_predictions,
        "Calibrated": calibrated_predictions
    })

    for label, group in results.groupby("Label"):

        total = len(group)

        baseline_detected = group["Baseline"].sum()

        calibrated_detected = group["Calibrated"].sum()

        print(f"\nCategory: {label}")
        print("Total flows:", total)

        print(
            "Baseline detected:",
            f"{baseline_detected} "
            f"({baseline_detected / total:.2%})"
        )

        print(
            "Calibrated detected:",
            f"{calibrated_detected} "
            f"({calibrated_detected / total:.2%})"
        )

    print("\n========================================")


if __name__ == "__main__":
    compare_models()

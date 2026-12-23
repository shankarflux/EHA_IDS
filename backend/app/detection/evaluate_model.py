
import joblib
import pandas as pd

from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
    average_precision_score
)


# -----------------------------------------
# PROJECT PATHS
# -----------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[3]

EVALUATION_FILE = (
    PROJECT_ROOT
    / "datasets/processed/evaluation.csv"
)

MODEL_FILE = (
    PROJECT_ROOT
    / "backend/models/isolation_forest.pkl"
)


# -----------------------------------------
# MODEL FEATURES
# Keep the same order used during training.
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


def evaluate_model():

    # -------------------------------------
    # CHECK REQUIRED FILES
    # -------------------------------------

    if not EVALUATION_FILE.exists():
        raise FileNotFoundError(
            f"Evaluation dataset not found: {EVALUATION_FILE}"
        )

    if not MODEL_FILE.exists():
        raise FileNotFoundError(
            f"Trained model not found: {MODEL_FILE}"
        )

    # -------------------------------------
    # LOAD DATA AND MODEL
    # -------------------------------------

    print("Loading evaluation dataset...")

    data = pd.read_csv(EVALUATION_FILE)

    print("Evaluation dataset loaded.")
    print("Dataset shape:", data.shape)

    print("\nLoading trained Isolation Forest model...")

    model = joblib.load(MODEL_FILE)

    print("Model loaded successfully.")

    # -------------------------------------
    # PREPARE FEATURES
    # -------------------------------------

    X_test = data[ML_FEATURES].copy()

    if X_test.isnull().values.any():
        raise ValueError("Evaluation data contains missing values.")

    if not X_test.map(
        lambda value: pd.notna(value) and abs(value) != float("inf")
    ).all().all():
        raise ValueError("Evaluation data contains infinite or invalid values.")

    # -------------------------------------
    # PREPARE ACTUAL LABELS
    # -------------------------------------

    actual_labels = (
        data["Label"].str.strip() != "BENIGN"
    ).astype(int)

    # -------------------------------------
    # MODEL PREDICTIONS
    # -------------------------------------

    print("\nRunning model predictions...")

    predictions = model.predict(X_test)

    # Convert Isolation Forest output:
    # +1 -> 0 (Normal)
    # -1 -> 1 (Anomaly)

    predicted_labels = (predictions == -1).astype(int)

    # Lower decision_function score means
    # the observation is more anomalous.
    anomaly_scores = -model.decision_function(X_test)

    # -------------------------------------
    # CALCULATE METRICS
    # -------------------------------------

    accuracy = accuracy_score(
        actual_labels, predicted_labels
    )

    precision = precision_score(
        actual_labels, predicted_labels, zero_division=0
    )

    recall = recall_score(
        actual_labels, predicted_labels, zero_division=0
    )

    f1 = f1_score(
        actual_labels, predicted_labels, zero_division=0
    )

    matrix = confusion_matrix(
        actual_labels,
        predicted_labels,
        labels=[0, 1]
    )

    tn, fp, fn, tp = matrix.ravel()

    false_positive_rate = (
        fp / (fp + tn)
        if (fp + tn) > 0 else 0
    )

    # Ranking metrics use anomaly scores rather
    # than the model's binary predictions.
    roc_auc = None
    average_precision = None

    if len(set(actual_labels)) == 2:
        roc_auc = roc_auc_score(
            actual_labels, anomaly_scores
        )

        average_precision = average_precision_score(
            actual_labels, anomaly_scores
        )

    # -------------------------------------
    # DISPLAY RESULTS
    # -------------------------------------

    print("\n========== EHA-IDS MODEL EVALUATION ==========")

    print("Total evaluation samples:", len(X_test))

    print("\nConfusion Matrix:")
    print("                 Predicted")
    print("                 Benign   Attack")
    print(f"Actual Benign    {tn:6d}   {fp:6d}")
    print(f"Actual Attack    {fn:6d}   {tp:6d}")

    print("\nEvaluation Metrics:")
    print(f"Accuracy:              {accuracy:.4f}")
    print(f"Precision:             {precision:.4f}")
    print(f"Recall:                {recall:.4f}")
    print(f"F1-score:              {f1:.4f}")
    print(f"False Positive Rate:   {false_positive_rate:.4f}")

    if roc_auc is not None:
        print(f"ROC-AUC:               {roc_auc:.4f}")
        print(f"Average Precision:     {average_precision:.4f}")

    print("\nClassification Report:")
    print(
        classification_report(
            actual_labels,
            predicted_labels,
            labels=[0, 1],
            target_names=["Benign", "Attack"],
            zero_division=0
        )
    )

    print("===============================================")


if __name__ == "__main__":
    evaluate_model()

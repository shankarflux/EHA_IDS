
import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.ensemble import IsolationForest
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score,
    average_precision_score
)


# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[3]

TRAIN_PATH = ROOT / "datasets/processed/benign_train.csv"
EVAL_PATH = ROOT / "datasets/processed/evaluation.csv"
REDUCED_PATH = ROOT / "backend/models/isolation_forest_reduced.pkl"

TARGET_FPR = 0.05

PARAMS = {
    "n_estimators": 200,
    "max_samples": "auto",
    "contamination": "auto",
    "random_state": 42,
    "n_jobs": -1
}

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


# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

print("Loading datasets...")

train_df = pd.read_csv(TRAIN_PATH)
eval_df = pd.read_csv(EVAL_PATH)

artifact = joblib.load(REDUCED_PATH)
reduced_features = artifact["features"]

configs = {
    "Baseline (10)": BASELINE_FEATURES,
    "Reduced (8)": reduced_features,
    "Reduced (7)": [
        f for f in reduced_features
        if f != "bytes_toserver"
    ]
}

y_eval = (eval_df["Label"] != "BENIGN").astype(int)

# Use exactly the same split for all models.
train_idx, calibration_idx = train_test_split(
    np.arange(len(train_df)),
    test_size=0.20,
    random_state=42
)

print("Training records:", len(train_idx))
print("Calibration records:", len(calibration_idx))
print("Evaluation records:", len(eval_df))


# --------------------------------------------------
# 3. EVALUATION FUNCTION
# --------------------------------------------------

def evaluate(scores, threshold, y_true):

    predictions = (scores > threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1]
    ).ravel()

    return {
        "precision": precision_score(
            y_true, predictions, zero_division=0
        ),
        "recall": recall_score(
            y_true, predictions, zero_division=0
        ),
        "f1": f1_score(
            y_true, predictions, zero_division=0
        ),
        "accuracy": accuracy_score(y_true, predictions),
        "fpr": fp / (fp + tn),
        "roc_auc": roc_auc_score(y_true, scores),
        "average_precision": average_precision_score(
            y_true, scores
        ),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn
    }


# --------------------------------------------------
# 4. TRAIN AND CALIBRATE EACH MODEL
# --------------------------------------------------

results = []

for model_name, features in configs.items():

    print("\n" + "=" * 55)
    print("MODEL:", model_name)
    print("Features:", len(features))
    print("=" * 55)

    X_train = train_df.iloc[train_idx][features].astype(float)
    X_cal = train_df.iloc[calibration_idx][features].astype(float)
    X_eval = eval_df[features].astype(float)

    for name, data in [
        ("Training", X_train),
        ("Calibration", X_cal),
        ("Evaluation", X_eval)
    ]:
        if not np.isfinite(data.to_numpy()).all():
            raise ValueError(f"{name} data contains invalid values")

    model = IsolationForest(**PARAMS)

    print("Training model...")
    model.fit(X_train)

    # Calibrate using benign data only.
    calibration_scores = -model.decision_function(X_cal)

    sorted_scores = np.sort(calibration_scores)

    allowed_fp = int(TARGET_FPR * len(sorted_scores))

    threshold = sorted_scores[
        len(sorted_scores) - allowed_fp - 1
    ]

    calibration_fpr = np.mean(
        calibration_scores > threshold
    )

    # Evaluate on the evaluation dataset.
    evaluation_scores = -model.decision_function(X_eval)

    result = evaluate(
        evaluation_scores,
        threshold,
        y_eval
    )

    result["model"] = model_name
    result["threshold"] = threshold
    result["calibration_fpr"] = calibration_fpr

    results.append(result)

    print("Threshold:", round(threshold, 6))
    print("Calibration FPR:", round(calibration_fpr, 4))
    print("Evaluation precision:", round(result["precision"], 4))
    print("Evaluation recall:", round(result["recall"], 4))
    print("Evaluation F1:", round(result["f1"], 4))
    print("Evaluation FPR:", round(result["fpr"], 4))
    print("ROC-AUC:", round(result["roc_auc"], 4))


# --------------------------------------------------
# 5. FINAL COMPARISON
# --------------------------------------------------

result_df = pd.DataFrame(results)

columns = [
    "model",
    "threshold",
    "calibration_fpr",
    "precision",
    "recall",
    "f1",
    "fpr",
    "roc_auc",
    "average_precision"
]

print("\n========== CONTROLLED COMPARISON ==========")
print(result_df[columns].to_string(
    index=False,
    float_format=lambda x: f"{x:.4f}"
))


# --------------------------------------------------
# 6. SAVE RESULTS
# --------------------------------------------------

output_path = ROOT / "datasets/processed/controlled_comparison.csv"

result_df.to_csv(output_path, index=False)

print("\nResults saved:", output_path)

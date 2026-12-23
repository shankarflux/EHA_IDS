
import joblib
import pandas as pd
import numpy as np

from pathlib import Path

from sklearn.ensemble import IsolationForest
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
# 1. PATH CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[3]

TRAIN_PATH = PROJECT_ROOT / "datasets/processed/benign_train.csv"
EVAL_PATH = PROJECT_ROOT / "datasets/processed/evaluation.csv"

REDUCED_MODEL_PATH = (
    PROJECT_ROOT / "backend/models/isolation_forest_reduced.pkl"
)


# --------------------------------------------------
# 2. MODEL CONFIGURATION
# --------------------------------------------------

MODEL_PARAMS = {
    "n_estimators": 200,
    "max_samples": "auto",
    "contamination": "auto",
    "random_state": 42,
    "n_jobs": -1
}


# --------------------------------------------------
# 3. LOAD DATA
# --------------------------------------------------

print("Loading training dataset...")

train_df = pd.read_csv(TRAIN_PATH)

print("Training records:", len(train_df))

print("\nLoading evaluation dataset...")

eval_df = pd.read_csv(EVAL_PATH)

print("Evaluation records:", len(eval_df))


# --------------------------------------------------
# 4. LOAD REDUCED MODEL FEATURE LIST
# --------------------------------------------------

artifact = joblib.load(REDUCED_MODEL_PATH)

FEATURES = artifact["features"]

print("\nOriginal feature count:", len(FEATURES))


# --------------------------------------------------
# 5. PREPARE DATA
# --------------------------------------------------

X_train = train_df[FEATURES].astype(float)
X_eval = eval_df[FEATURES].astype(float)

y_true = (eval_df["Label"] != "BENIGN").astype(int)

if not np.isfinite(X_train.to_numpy()).all():
    raise ValueError("Training data contains invalid values.")

if not np.isfinite(X_eval.to_numpy()).all():
    raise ValueError("Evaluation data contains invalid values.")


# --------------------------------------------------
# 6. EVALUATION FUNCTION
# --------------------------------------------------

def evaluate_model(model, X, y):

    predictions = model.predict(X)

    # Isolation Forest:
    # -1 = anomaly
    #  1 = normal

    y_pred = (predictions == -1).astype(int)

    # Higher score means more anomalous
    scores = -model.decision_function(X)

    tn, fp, fn, tp = confusion_matrix(
        y,
        y_pred,
        labels=[0, 1]
    ).ravel()

    return {
        "accuracy": accuracy_score(y, y_pred),
        "precision": precision_score(
            y, y_pred, zero_division=0
        ),
        "recall": recall_score(
            y, y_pred, zero_division=0
        ),
        "f1": f1_score(
            y, y_pred, zero_division=0
        ),
        "fpr": fp / (fp + tn) if (fp + tn) else 0,
        "roc_auc": roc_auc_score(y, scores),
        "average_precision": average_precision_score(y, scores),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn
    }


# --------------------------------------------------
# 7. TRAIN AND EVALUATE FULL MODEL
# --------------------------------------------------

print("\n========================================")
print("EXPERIMENT 0: FULL REDUCED MODEL")
print("========================================")

full_model = IsolationForest(**MODEL_PARAMS)

full_model.fit(X_train)

full_result = evaluate_model(
    full_model,
    X_eval,
    y_true
)

print("Features used:", len(FEATURES))
print("F1-score:", round(full_result["f1"], 4))
print("Recall:", round(full_result["recall"], 4))
print("Precision:", round(full_result["precision"], 4))


# --------------------------------------------------
# 8. REMOVE ONE FEATURE AT A TIME
# --------------------------------------------------

results = []

for removed_feature in FEATURES:

    print("\n========================================")
    print("REMOVING:", removed_feature)
    print("========================================")

    remaining_features = [
        feature for feature in FEATURES
        if feature != removed_feature
    ]

    X_train_reduced = train_df[remaining_features].astype(float)
    X_eval_reduced = eval_df[remaining_features].astype(float)

    print("Remaining features:", len(remaining_features))
    print("Training Isolation Forest...")

    model = IsolationForest(**MODEL_PARAMS)

    model.fit(X_train_reduced)

    result = evaluate_model(
        model,
        X_eval_reduced,
        y_true
    )

    result["removed_feature"] = removed_feature

    results.append(result)

    print("Precision:", round(result["precision"], 4))
    print("Recall:", round(result["recall"], 4))
    print("F1-score:", round(result["f1"], 4))
    print("FPR:", round(result["fpr"], 4))
    print("ROC-AUC:", round(result["roc_auc"], 4))


# --------------------------------------------------
# 9. DISPLAY COMPARISON
# --------------------------------------------------

print("\n\n========== FEATURE ABLATION RESULTS ==========")

print(
    f"{'Removed Feature':<25}"
    f"{'Precision':>12}"
    f"{'Recall':>10}"
    f"{'F1':>10}"
    f"{'FPR':>10}"
    f"{'ROC-AUC':>12}"
)

print("-" * 79)

print(
    f"{'NONE (FULL MODEL)':<25}"
    f"{full_result['precision']:>12.4f}"
    f"{full_result['recall']:>10.4f}"
    f"{full_result['f1']:>10.4f}"
    f"{full_result['fpr']:>10.4f}"
    f"{full_result['roc_auc']:>12.4f}"
)

for result in results:

    print(
        f"{result['removed_feature']:<25}"
        f"{result['precision']:>12.4f}"
        f"{result['recall']:>10.4f}"
        f"{result['f1']:>10.4f}"
        f"{result['fpr']:>10.4f}"
        f"{result['roc_auc']:>12.4f}"
    )

print("=" * 79)


# --------------------------------------------------
# 10. SAVE RESULTS
# --------------------------------------------------

results_df = pd.DataFrame(results)

output_path = (
    PROJECT_ROOT /
    "datasets/processed/feature_ablation_results.csv"
)

results_df.to_csv(output_path, index=False)

print("\nResults saved to:", output_path)

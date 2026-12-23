
import joblib
import pandas as pd

from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]

DATASET = ROOT / "datasets/processed/evaluation.csv"

MODEL_FILE = ROOT / "backend/models/isolation_forest.pkl"


FEATURES = [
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


def analyze_scores():

    print("Loading evaluation dataset...")

    data = pd.read_csv(DATASET)

    print("Loading trained model...")

    model = joblib.load(MODEL_FILE)

    X = data[FEATURES]

    # Higher scores indicate more anomalous traffic.
    data["anomaly_score"] = (
        -model.decision_function(X)
    )

    data["predicted_anomaly"] = (
        model.predict(X) == -1
    )

    print("\n========== ANOMALY SCORE ANALYSIS ==========")

    print("\nCurrent decision threshold:")
    print(round(-model.offset_, 6))

    print("\nScore statistics by category:")

    for label, group in data.groupby("Label"):

        print(f"\nCategory: {label}")

        print("Total records:", len(group))

        print(
            group["anomaly_score"].describe(
                percentiles=[0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99]
            ).round(5)
        )

        print(
            "Detected:",
            int(group["predicted_anomaly"].sum())
        )

    print("\n============================================")


if __name__ == "__main__":
    analyze_scores()

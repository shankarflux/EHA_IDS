
import pandas as pd
import numpy as np

from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]

TRAIN_FILE = ROOT / "datasets/processed/benign_train.csv"
EVAL_FILE = ROOT / "datasets/processed/evaluation.csv"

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


def analyze_correlation(name, data):

    print(f"\n========== {name} ==========")
    print("Records:", len(data))

    correlation = data[ML_FEATURES].corr()

    pairs = []

    for i in range(len(ML_FEATURES)):
        for j in range(i + 1, len(ML_FEATURES)):

            first = ML_FEATURES[i]
            second = ML_FEATURES[j]

            value = correlation.loc[first, second]

            pairs.append({
                "Feature 1": first,
                "Feature 2": second,
                "Correlation": value
            })

    pairs.sort(
        key=lambda item: abs(item["Correlation"]),
        reverse=True
    )

    print(
        f"\n{'Feature 1':<25}"
        f"{'Feature 2':<25}"
        f"{'Correlation':>12}"
    )

    for item in pairs:
        if abs(item["Correlation"]) >= 0.90:

            print(
                f"{item['Feature 1']:<25}"
                f"{item['Feature 2']:<25}"
                f"{item['Correlation']:>12.4f}"
            )

    print("\nStrong correlation pairs:", sum(
        abs(item["Correlation"]) >= 0.90
        for item in pairs
    ))


def main():

    print("Loading datasets...")

    train = pd.read_csv(TRAIN_FILE)
    evaluation = pd.read_csv(EVAL_FILE)

    analyze_correlation(
        "BENIGN TRAINING DATA",
        train
    )

    analyze_correlation(
        "BENIGN EVALUATION DATA",
        evaluation[
            evaluation["Label"].str.strip() == "BENIGN"
        ]
    )

    analyze_correlation(
        "FTP-PATATOR",
        evaluation[
            evaluation["Label"].str.strip() == "FTP-Patator"
        ]
    )

    analyze_correlation(
        "SSH-PATATOR",
        evaluation[
            evaluation["Label"].str.strip() == "SSH-Patator"
        ]
    )

    print("\n========== ANALYSIS COMPLETED ==========")


if __name__ == "__main__":
    main()

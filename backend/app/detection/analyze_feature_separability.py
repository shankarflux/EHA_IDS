
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[3]

DATASET_FILE = ROOT / "datasets/processed/evaluation.csv"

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


def analyze_feature_separability(data):

    print("\n========== FEATURE SEPARABILITY ==========")

    results = []

    for attack in ["FTP-Patator", "SSH-Patator"]:

        print(f"\nAttack category: {attack}")

        actual = (
            data["Label"].str.strip() == attack
        ).astype(int)

        for feature in ML_FEATURES:

            values = data[feature]

            if values.nunique() < 2:
                continue

            auc = roc_auc_score(actual, values)

            # AUC close to either 0 or 1 indicates
            # stronger individual feature separation.
            separability = max(auc, 1 - auc)

            results.append({
                "Attack": attack,
                "Feature": feature,
                "AUC": auc,
                "Separability": separability
            })

        attack_results = [
            item for item in results
            if item["Attack"] == attack
        ]

        attack_results.sort(
            key=lambda item: item["Separability"],
            reverse=True
        )

        print(
            f"{'Feature':<27}"
            f"{'AUC':>12}"
            f"{'Separability':>16}"
        )

        for item in attack_results:
            print(
                f"{item['Feature']:<27}"
                f"{item['AUC']:>12.4f}"
                f"{item['Separability']:>16.4f}"
            )


def analyze_feature_correlations(data):

    print("\n========== FEATURE CORRELATION ==========")

    correlation = data[ML_FEATURES].corr()

    found = False

    for i in range(len(ML_FEATURES)):

        for j in range(i + 1, len(ML_FEATURES)):

            first = ML_FEATURES[i]
            second = ML_FEATURES[j]

            value = correlation.loc[first, second]

            if abs(value) >= 0.95:

                found = True

                print(
                    f"{first} <-> {second}: {value:.4f}"
                )

    if not found:
        print("No feature pairs with correlation >= 0.95")

    print("\nCorrelation analysis completed.")


def analyze_feature_distributions(data):

    print("\n========== FEATURE DISTRIBUTIONS ==========")

    for attack in ["BENIGN", "FTP-Patator", "SSH-Patator"]:

        group = data[
            data["Label"].str.strip() == attack
        ]

        print(f"\nCategory: {attack}")

        for feature in ML_FEATURES:

            values = group[feature]

            print(
                f"{feature:<25}"
                f"Median: {values.median():>14.4f} "
                f"Q25: {values.quantile(0.25):>14.4f} "
                f"Q75: {values.quantile(0.75):>14.4f}"
            )


def main():

    print("Loading evaluation dataset...")

    data = pd.read_csv(DATASET_FILE)

    print("Dataset shape:", data.shape)

    if not np.isfinite(
        data[ML_FEATURES].to_numpy()
    ).all():
        raise ValueError("Invalid feature values found.")

    analyze_feature_separability(data)

    analyze_feature_correlations(data)

    analyze_feature_distributions(data)

    print("\n========== ANALYSIS COMPLETED ==========")


if __name__ == "__main__":
    main()

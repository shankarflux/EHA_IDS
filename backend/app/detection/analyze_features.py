
import pandas as pd

from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]

DATASET = (
    ROOT / "datasets/processed/evaluation.csv"
)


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


def analyze_features():

    data = pd.read_csv(DATASET)

    categories = [
        "BENIGN",
        "FTP-Patator",
        "SSH-Patator"
    ]

    print("\n========== FEATURE DISTRIBUTION ANALYSIS ==========")

    for feature in FEATURES:

        print(f"\nFeature: {feature}")

        summary = data.groupby("Label")[feature].agg(
            ["median", "mean", "std"]
        )

        print(summary.round(3))

        print("\n90th Percentile:")

        percentile = data.groupby("Label")[feature].quantile(0.90)

        print(percentile.round(3))

    print("\n====================================================")


if __name__ == "__main__":
    analyze_features()

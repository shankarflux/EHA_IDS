
import numpy as np
import pandas as pd
from pathlib import Path


# Project directories
PROJECT_ROOT = Path(__file__).resolve().parents[3]

INPUT_FILE = (
    PROJECT_ROOT
    / "datasets/raw/CIC-IDS2017/Tuesday.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "datasets/processed"

TRAIN_FILE = OUTPUT_DIR / "benign_train.csv"
EVALUATION_FILE = OUTPUT_DIR / "evaluation.csv"


# CIC-IDS2017 columns required for our pipeline
REQUIRED_COLUMNS = [
    "Destination Port",
    "Flow Duration",
    "Total Fwd Packets",
    "Total Backward Packets",
    "Total Length of Fwd Packets",
    "Total Length of Bwd Packets",
    "Label"
]


# Features compatible with our live feature extractor
FEATURE_COLUMNS = [
    "duration",
    "packets_toserver",
    "packets_toclient",
    "bytes_toserver",
    "bytes_toclient",
    "total_packets",
    "total_bytes",
    "average_packet_size",
    "packets_per_second",
    "bytes_per_second",
    "destination_port"
]


def preprocess_chunk(chunk):
    """Convert CIC-IDS2017 records into EHA-IDS features."""

    chunk.columns = chunk.columns.str.strip()

    # Convert numeric columns safely.
    numeric_columns = REQUIRED_COLUMNS[:-1]

    for column in numeric_columns:
        chunk[column] = pd.to_numeric(
            chunk[column],
            errors="coerce"
        )

    # Remove rows containing missing numeric values.
    chunk = chunk.dropna(subset=numeric_columns)

    # Validate non-negative counters and valid ports.
    valid = (
        (chunk["Flow Duration"] >= 0)
        & (chunk["Total Fwd Packets"] >= 0)
        & (chunk["Total Backward Packets"] >= 0)
        & (chunk["Total Length of Fwd Packets"] >= 0)
        & (chunk["Total Length of Bwd Packets"] >= 0)
        & (chunk["Destination Port"].between(0, 65535))
    )

    chunk = chunk.loc[valid].copy()

    # Convert microseconds into seconds.
    chunk["duration"] = (
        chunk["Flow Duration"] / 1_000_000
    )

    # Map packet and byte counters.
    chunk["packets_toserver"] = chunk["Total Fwd Packets"]
    chunk["packets_toclient"] = chunk["Total Backward Packets"]

    chunk["bytes_toserver"] = (
        chunk["Total Length of Fwd Packets"]
    )

    chunk["bytes_toclient"] = (
        chunk["Total Length of Bwd Packets"]
    )

    # Derive combined features.
    chunk["total_packets"] = (
        chunk["packets_toserver"]
        + chunk["packets_toclient"]
    )

    chunk["total_bytes"] = (
        chunk["bytes_toserver"]
        + chunk["bytes_toclient"]
    )

    chunk["average_packet_size"] = np.where(
        chunk["total_packets"] > 0,
        chunk["total_bytes"] / chunk["total_packets"],
        0
    )

    chunk["packets_per_second"] = np.where(
        chunk["duration"] > 0,
        chunk["total_packets"] / chunk["duration"],
        0
    )

    chunk["bytes_per_second"] = np.where(
        chunk["duration"] > 0,
        chunk["total_bytes"] / chunk["duration"],
        0
    )

    chunk["destination_port"] = (
        chunk["Destination Port"].astype(int)
    )

    chunk["Label"] = chunk["Label"].astype(str).str.strip()

    # Keep only the features needed by EHA-IDS.
    return chunk[FEATURE_COLUMNS + ["Label"]].copy()


def prepare_dataset():

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Dataset not found: {INPUT_FILE}"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Start with fresh output files.
    TRAIN_FILE.unlink(missing_ok=True)
    EVALUATION_FILE.unlink(missing_ok=True)

    rng = np.random.default_rng(42)

    total_processed = 0
    total_training = 0
    total_evaluation = 0
    total_skipped = 0

    print("Starting CIC-IDS2017 preprocessing...")

    for chunk in pd.read_csv(
        INPUT_FILE,
        chunksize=50000,
        skipinitialspace=True,
        usecols=lambda col: col.strip() in set(REQUIRED_COLUMNS)
    ):

        original_count = len(chunk)

        processed = preprocess_chunk(chunk)

        total_skipped += original_count - len(processed)

        # Only benign traffic is used for training.
        benign = processed[
            processed["Label"] == "BENIGN"
        ].copy()

        attacks = processed[
            processed["Label"] != "BENIGN"
        ].copy()

        # Split benign traffic into 80% training and 20% evaluation.
        training_mask = rng.random(len(benign)) < 0.8

        training = benign.loc[training_mask, FEATURE_COLUMNS]

        benign_evaluation = benign.loc[
            ~training_mask
        ]

        # Attack records are reserved for evaluation.
        evaluation = pd.concat(
            [benign_evaluation, attacks],
            ignore_index=True
        )

        if not training.empty:
            training.to_csv(
                TRAIN_FILE,
                mode="a",
                header=not TRAIN_FILE.exists(),
                index=False
            )

        if not evaluation.empty:
            evaluation.to_csv(
                EVALUATION_FILE,
                mode="a",
                header=not EVALUATION_FILE.exists(),
                index=False
            )

        total_processed += len(processed)
        total_training += len(training)
        total_evaluation += len(evaluation)

        print(
            f"Processed {total_processed} records..."
        )

    print("\n========== PREPROCESSING SUMMARY ==========")
    print("Valid records:", total_processed)
    print("Skipped records:", total_skipped)
    print("Benign training records:", total_training)
    print("Evaluation records:", total_evaluation)
    print("Training file:", TRAIN_FILE)
    print("Evaluation file:", EVALUATION_FILE)
    print("===========================================")


if __name__ == "__main__":
    prepare_dataset()

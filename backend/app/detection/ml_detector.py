
import joblib
import numpy as np
import pandas as pd

from pathlib import Path


class MLDetector:

    def __init__(self, model_path=None):

        if model_path is None:
            model_path = (
                Path(__file__).resolve().parents[2]
                / "models"
                / "isolation_forest_final.pkl"
            )

        self.model_path = Path(model_path)

        if not self.model_path.exists():
            raise FileNotFoundError(
                f"ML model not found: {self.model_path}"
            )

        artifact = joblib.load(self.model_path)

        required_keys = [
            "model",
            "features",
            "threshold"
        ]

        for key in required_keys:
            if key not in artifact:
                raise ValueError(
                    f"Invalid model artifact: missing {key}"
                )

        self.model = artifact["model"]
        self.features = artifact["features"]
        self.threshold = float(artifact["threshold"])

        if not self.features:
            raise ValueError("Model feature list is empty.")

        if not np.isfinite(self.threshold):
            raise ValueError("Invalid anomaly threshold.")

        print("ML Detector loaded successfully.")
        print("Features:", len(self.features))
        print("Threshold:", round(self.threshold, 6))

    def detect(self, flow_features):

        if not isinstance(flow_features, dict):
            raise TypeError(
                "Flow features must be provided as a dictionary."
            )

        # Verify all model features are available.
        missing_features = [
            feature
            for feature in self.features
            if feature not in flow_features
        ]

        if missing_features:
            raise ValueError(
                f"Missing ML features: {missing_features}"
            )

        values = []

        for feature in self.features:

            value = flow_features[feature]

            if isinstance(value, (bool, np.bool_)):
                raise ValueError(
                    f"Invalid boolean value for {feature}"
                )

            try:
                value = float(value)
            except (TypeError, ValueError):
                raise ValueError(
                    f"Invalid numeric value for {feature}"
                )

            if not np.isfinite(value):
                raise ValueError(
                    f"Non-finite value for {feature}"
                )

            values.append(value)

        # Create one-row input in the exact training feature order.
        X = pd.DataFrame(
            [values],
            columns=self.features
        )

        # Higher score means more anomalous.
        anomaly_score = float(
            -self.model.decision_function(X)[0]
        )

        is_anomaly = anomaly_score > self.threshold

        return {
            "detector": "IsolationForest",
            "is_anomaly": bool(is_anomaly),
            "classification": (
                "anomaly" if is_anomaly else "normal"
            ),
            "anomaly_score": anomaly_score,
            "threshold": self.threshold
        }

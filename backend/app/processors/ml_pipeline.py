from app.processors.flow_processor import process_flow_event
from app.processors.feature_extractor import extract_features
from app.detection.ml_detector import MLDetector


class MLFlowPipeline:
    """
    Connects Suricata flow events to the trained ML detector.
    """

    def __init__(self, detector=None):
        # Load the trained model only once when the pipeline starts.
        self.detector = detector if detector is not None else MLDetector()

    def process_event(self, event):
        """
        Process one Suricata event through the ML pipeline.

        Returns None for events that are not flow events.
        """

        # Step 1: Convert the Suricata event into a flow record.
        flow = process_flow_event(event)

        if flow is None:
            return None

        # Step 2: Validate the flow and extract ML features.
        features = extract_features(flow)

        # Step 3: Run anomaly detection.
        detection = self.detector.detect(features)

        # Step 4: Return the complete result.
        return {
            "timestamp": flow["timestamp"],
            "src_ip": flow["src_ip"],
            "src_port": flow["src_port"],
            "dest_ip": flow["dest_ip"],
            "dest_port": flow["dest_port"],
            "protocol": flow["protocol"],
            "flow": flow,
            "features": features,
            "detection": detection
        }
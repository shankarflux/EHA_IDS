
from app.detection.threat_classifier import ThreatClassifier


class HybridDetectionEngine:
    """
    Combines Suricata signature alerts and ML anomaly results.
    Adds attack classification and evidence-based explanations.
    Does not automatically block traffic.
    """

    def __init__(self, threat_classifier=None):
        self.threat_classifier = (
            threat_classifier
            if threat_classifier is not None
            else ThreatClassifier()
        )

    def analyze(self, suricata_event=None, ml_result=None):

        # 1. Validate input types.
        if suricata_event is not None and not isinstance(suricata_event, dict):
            raise ValueError("Suricata event must be a dictionary.")

        if ml_result is not None and not isinstance(ml_result, dict):
            raise ValueError("ML result must be a dictionary.")

        # 2. Extract Suricata signature evidence.
        signature_detected = False
        signature_details = None

        if suricata_event is not None:
            if suricata_event.get("event_type") == "alert":
                alert = suricata_event.get("alert")

                if isinstance(alert, dict):
                    signature_detected = True

                    signature_details = {
                        "signature": alert.get("signature"),
                        "signature_id": alert.get("signature_id"),
                        "severity": alert.get("severity"),
                        "category": alert.get("category")
                    }

        # 3. Extract ML anomaly evidence.
        ml_anomaly_detected = False
        ml_details = None

        if ml_result is not None:
            if "is_anomaly" not in ml_result:
                raise ValueError("ML result is missing is_anomaly.")

            if not isinstance(ml_result["is_anomaly"], bool):
                raise ValueError("is_anomaly must be a boolean.")

            ml_anomaly_detected = ml_result["is_anomaly"]

            ml_details = {
                "detector": ml_result.get("detector"),
                "classification": ml_result.get("classification"),
                "anomaly_score": ml_result.get("anomaly_score"),
                "threshold": ml_result.get("threshold")
            }

        # 4. Combine detection signals.
        if signature_detected and ml_anomaly_detected:
            status = "both_signals_detected"
            message = "Suricata signature alert and ML anomaly detected."

        elif signature_detected:
            status = "signature_only"
            message = "Suricata signature alert detected."

        elif ml_anomaly_detected:
            status = "ml_anomaly_only"
            message = "ML detected unusual network behaviour."

        else:
            status = "no_detection"
            message = "No detection signal was reported."

        # 5. Classify the threat using available evidence.
        threat_intelligence = self.threat_classifier.classify(
            suricata=signature_details,
            ml=ml_result
        )

        # 6. Return the expanded hybrid result.
        return {
            "engine": "EHA-IDS Hybrid Detection Engine",

            "status": status,

            "signature_detected": signature_detected,
            "ml_anomaly_detected": ml_anomaly_detected,

            "message": message,

            "suricata": signature_details,
            "ml": ml_details,

            "attack_type": threat_intelligence["attack_type"],
            "classification_source": threat_intelligence[
                "classification_source"
            ],
            "severity_level": threat_intelligence["severity_level"],
            "explanation": threat_intelligence["explanation"]
        }

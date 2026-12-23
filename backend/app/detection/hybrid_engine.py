
class HybridDetectionEngine:
    """
    Combines Suricata signature alerts and ML anomaly results.
    Does not automatically block traffic or confirm an attack.
    """

    def analyze(self, suricata_event=None, ml_result=None):

        # 1. Validate input types.
        if suricata_event is not None and not isinstance(suricata_event, dict):
            raise ValueError("Suricata event must be a dictionary.")

        if ml_result is not None and not isinstance(ml_result, dict):
            raise ValueError("ML result must be a dictionary.")

        # 2. Identify a valid Suricata alert.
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

        # 3. Identify an ML anomaly.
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

        # 4. Combine both detection signals.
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

        # 5. Return a unified security result.
        return {
            "engine": "EHA-IDS Hybrid Detection Engine",
            "status": status,
            "signature_detected": signature_detected,
            "ml_anomaly_detected": ml_anomaly_detected,
            "message": message,
            "suricata": signature_details,
            "ml": ml_details
        }

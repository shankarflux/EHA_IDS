
from app.detection.hybrid_engine import HybridDetectionEngine


engine = HybridDetectionEngine()

# Sample Suricata alert.
suricata_alert = {
    "event_type": "alert",
    "src_ip": "192.168.1.10",
    "dest_ip": "192.168.1.20",
    "proto": "TCP",
    "alert": {
        "signature": "EHA-IDS Test Signature Detected",
        "signature_id": 1000001,
        "severity": 2,
        "category": "Test"
    }
}

# Sample ML anomaly result.
ml_anomaly = {
    "detector": "IsolationForest",
    "is_anomaly": True,
    "classification": "anomaly",
    "anomaly_score": 0.12,
    "threshold": 0.064017
}


print("\n========== TEST 1: BOTH SIGNALS ==========")

result = engine.analyze(
    suricata_event=suricata_alert,
    ml_result=ml_anomaly
)

print(result)


print("\n========== TEST 2: SIGNATURE ONLY ==========")

result = engine.analyze(
    suricata_event=suricata_alert,
    ml_result={
        "is_anomaly": False,
        "classification": "normal"
    }
)

print(result)


print("\n========== TEST 3: ML ANOMALY ONLY ==========")

result = engine.analyze(
    ml_result=ml_anomaly
)

print(result)


print("\n========== TEST 4: NO DETECTION ==========")

result = engine.analyze(
    ml_result={
        "is_anomaly": False,
        "classification": "normal"
    }
)

print(result)


from app.detection.threat_classifier import ThreatClassifier


def test_port_scan_classification():
    classifier = ThreatClassifier()

    result = classifier.classify(
        suricata={
            "signature": "ET SCAN Potential Port Scan",
            "category": "Attempted Information Leak",
            "severity": 2
        }
    )

    assert result["attack_type"] == "Port Scanning"
    assert result["classification_source"] == "suricata_signature"
    assert result["severity_level"] == "High"


def test_ml_anomaly_remains_unclassified():
    classifier = ThreatClassifier()

    result = classifier.classify(
        ml={"is_anomaly": True}
    )

    assert result["attack_type"] == "Unclassified Anomaly"
    assert result["classification_source"] == "ml_anomaly"


def test_unknown_signature():
    classifier = ThreatClassifier()

    result = classifier.classify(
        suricata={
            "signature": "Unknown Test Rule",
            "category": "Unknown",
            "severity": 3
        }
    )

    assert result["attack_type"] == "Other Signature-Based Threat"
    assert result["severity_level"] == "Medium"


def test_no_detection():
    classifier = ThreatClassifier()

    result = classifier.classify()

    assert result["attack_type"] == "Unknown"
    assert result["severity_level"] == "Unknown"


def test_invalid_suricata_input():
    classifier = ThreatClassifier()

    try:
        classifier.classify(suricata="invalid")
        assert False
    except ValueError:
        pass

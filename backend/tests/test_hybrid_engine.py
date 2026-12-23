
import pytest

from app.detection.hybrid_engine import HybridDetectionEngine


@pytest.fixture
def engine():
    return HybridDetectionEngine()


@pytest.fixture
def suricata_alert():
    return {
        "event_type": "alert",
        "alert": {
            "signature": "Test Signature",
            "signature_id": 1000001,
            "severity": 2,
            "category": "Test"
        }
    }


@pytest.fixture
def ml_anomaly():
    return {
        "detector": "IsolationForest",
        "is_anomaly": True,
        "classification": "anomaly",
        "anomaly_score": 0.12,
        "threshold": 0.064017
    }


def test_both_signals_detected(engine, suricata_alert, ml_anomaly):
    result = engine.analyze(suricata_alert, ml_anomaly)

    assert result["status"] == "both_signals_detected"
    assert result["signature_detected"] is True
    assert result["ml_anomaly_detected"] is True


def test_signature_only(engine, suricata_alert):
    ml_result = {"is_anomaly": False}

    result = engine.analyze(suricata_alert, ml_result)

    assert result["status"] == "signature_only"
    assert result["signature_detected"] is True
    assert result["ml_anomaly_detected"] is False


def test_ml_anomaly_only(engine, ml_anomaly):
    result = engine.analyze(ml_result=ml_anomaly)

    assert result["status"] == "ml_anomaly_only"
    assert result["signature_detected"] is False
    assert result["ml_anomaly_detected"] is True


def test_no_detection(engine):
    result = engine.analyze(
        ml_result={"is_anomaly": False}
    )

    assert result["status"] == "no_detection"


def test_invalid_suricata_input(engine):
    with pytest.raises(ValueError):
        engine.analyze(suricata_event="invalid")


def test_invalid_ml_input(engine):
    with pytest.raises(ValueError):
        engine.analyze(ml_result="invalid")


def test_missing_ml_anomaly_flag(engine):
    with pytest.raises(ValueError):
        engine.analyze(ml_result={"classification": "normal"})


def test_invalid_ml_anomaly_flag(engine):
    with pytest.raises(ValueError):
        engine.analyze(ml_result={"is_anomaly": "yes"})

def test_hybrid_engine_classifies_port_scan(engine):
    alert = {
        "event_type": "alert",
        "alert": {
            "signature": "ET SCAN Potential Port Scan",
            "signature_id": 1000002,
            "severity": 2,
            "category": "Attempted Information Leak"
        }
    }

    result = engine.analyze(suricata_event=alert)

    assert result["attack_type"] == "Port Scanning"
    assert result["classification_source"] == "suricata_signature"
    assert result["severity_level"] == "High"
    assert result["explanation"]


def test_hybrid_engine_classifies_ml_anomaly(engine, ml_anomaly):
    result = engine.analyze(ml_result=ml_anomaly)

    assert result["attack_type"] == "Unclassified Anomaly"
    assert result["classification_source"] == "ml_anomaly"
    assert result["severity_level"] == "Unknown"
    assert result["explanation"]


def test_hybrid_engine_preserves_combined_status(
    engine,
    suricata_alert,
    ml_anomaly
):
    result = engine.analyze(suricata_alert, ml_anomaly)

    assert result["status"] == "both_signals_detected"
    assert result["signature_detected"] is True
    assert result["ml_anomaly_detected"] is True
    assert "attack_type" in result

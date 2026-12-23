
from app.processors.correlation_engine import FlowCorrelationEngine


def make_alert(flow_id):
    return {
        "event_type": "alert",
        "flow_id": flow_id,
        "alert": {
            "signature": "Test Signature",
            "signature_id": 1000001,
            "severity": 3,
            "category": "Test"
        }
    }


def make_flow(flow_id):
    return {
        "event_type": "flow",
        "flow_id": flow_id
    }


def make_flow_result():
    return {
        "event_type": "flow",
        "detection": {
            "detector": "IsolationForest",
            "is_anomaly": False,
            "classification": "normal",
            "anomaly_score": -0.15,
            "threshold": 0.064
        }
    }


def test_alert_then_flow():
    engine = FlowCorrelationEngine()

    alert = make_alert(101)
    flow = make_flow(101)

    assert engine.process(alert, {
        "event_type": "alert"
    }) is None

    result = engine.process(flow, make_flow_result())

    assert result is not None
    assert result["flow_id"] == 101
    assert result["hybrid_result"]["status"] == "signature_only"


def test_flow_then_alert():
    engine = FlowCorrelationEngine()

    flow = make_flow(102)
    alert = make_alert(102)

    assert engine.process(flow, make_flow_result()) is None

    result = engine.process(alert, {
        "event_type": "alert"
    })

    assert result is not None
    assert result["flow_id"] == 102
    assert result["hybrid_result"]["status"] == "signature_only"


def test_duplicate_completed_flow_is_ignored():
    engine = FlowCorrelationEngine()

    alert = make_alert(103)
    flow = make_flow(103)

    engine.process(alert, {"event_type": "alert"})
    result = engine.process(flow, make_flow_result())

    assert result is not None

    duplicate = engine.process(flow, make_flow_result())

    assert duplicate is None


def test_missing_flow_id_is_ignored():
    engine = FlowCorrelationEngine()

    alert = {
        "event_type": "alert",
        "alert": {"signature": "Test"}
    }

    result = engine.process(
        alert,
        {"event_type": "alert"}
    )

    assert result is None
    assert len(engine.pending) == 0


def test_different_flow_ids_are_not_correlated():
    engine = FlowCorrelationEngine()

    alert = make_alert(104)
    flow = make_flow(105)

    assert engine.process(
        alert,
        {"event_type": "alert"}
    ) is None

    assert engine.process(
        flow,
        make_flow_result()
    ) is None

    assert len(engine.pending) == 2

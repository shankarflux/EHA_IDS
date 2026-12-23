import pytest

from app.processors.event_router import EventRouter


class FakeMLPipeline:

    def process_event(self, event):
        if event.get("event_type") != "flow":
            return None

        return {
            "event_type": "flow",
            "detection": {
                "detector": "IsolationForest",
                "is_anomaly": True,
                "classification": "anomaly",
                "anomaly_score": 0.12,
                "threshold": 0.064017
            }
        }


@pytest.fixture
def router():
    return EventRouter(ml_pipeline=FakeMLPipeline())


def test_alert_event_routing(router):
    event = {
        "event_type": "alert",
        "alert": {
            "signature": "Test Signature",
            "signature_id": 1000001,
            "severity": 2,
            "category": "Test"
        }
    }

    result = router.process_event(event)

    assert result["event_type"] == "alert"
    assert result["hybrid_result"]["status"] == "signature_only"


def test_flow_event_routing(router):
    event = {
        "event_type": "flow",
        "flow_id": 12345
    }

    result = router.process_event(event)

    assert result["event_type"] == "flow"
    assert result["hybrid_result"]["status"] == "ml_anomaly_only"


def test_unsupported_event_is_ignored(router):
    event = {
        "event_type": "dns"
    }

    result = router.process_event(event)

    assert result is None


def test_invalid_event_is_rejected(router):
    with pytest.raises(ValueError):
        router.process_event("invalid")

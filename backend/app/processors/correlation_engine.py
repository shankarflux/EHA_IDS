
from collections import OrderedDict

from app.detection.hybrid_engine import HybridDetectionEngine


class FlowCorrelationEngine:
    """
    Correlates Suricata alert events and ML flow results
    using their shared flow_id.
    """

    def __init__(self, hybrid_engine=None, max_entries=10000):
        self.hybrid_engine = (
            hybrid_engine
            if hybrid_engine is not None
            else HybridDetectionEngine()
        )

        self.pending = OrderedDict()
        self.emitted = set()
        self.max_entries = max_entries

    def process(self, event, routed_result):

        if not isinstance(event, dict):
            raise ValueError("EVE event must be a dictionary.")

        if not isinstance(routed_result, dict):
            raise ValueError("Routed result must be a dictionary.")

        flow_id = event.get("flow_id")
        event_type = event.get("event_type")

        if flow_id is None:
            return None

        if event_type not in ("alert", "flow"):
            return None

        if routed_result.get("event_type") != event_type:
            raise ValueError("Event type does not match routed result.")

        if flow_id in self.emitted:
            return None

        if flow_id not in self.pending:
            self.pending[flow_id] = {}

        entry = self.pending[flow_id]

        if event_type == "alert":
            entry["alert"] = event

        elif event_type == "flow":
            detection = routed_result.get("detection")

            if not isinstance(detection, dict):
                raise ValueError("Flow result is missing ML detection.")

            entry["ml_result"] = detection
            entry["flow_event"] = event
            entry["flow_result"] = routed_result

        while len(self.pending) > self.max_entries:
            self.pending.popitem(last=False)

        if "alert" not in entry or "ml_result" not in entry:
            return None

        hybrid_result = self.hybrid_engine.analyze(
            suricata_event=entry["alert"],
            ml_result=entry["ml_result"]
        )

        correlated_result = {
            "flow_id": flow_id,
            "event_type": "correlated",
            "hybrid_result": hybrid_result,
            "alert_event": entry["alert"],
            "flow_event": entry["flow_event"],
            "flow_result": entry["flow_result"]
        }

        self.emitted.add(flow_id)
        del self.pending[flow_id]

        return correlated_result

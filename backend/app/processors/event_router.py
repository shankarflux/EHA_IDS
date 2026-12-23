
from app.processors.ml_pipeline import MLFlowPipeline
from app.detection.hybrid_engine import HybridDetectionEngine


class EventRouter:
    """
    Routes Suricata EVE events to the appropriate detection component.
    """

    def __init__(self, ml_pipeline=None, hybrid_engine=None):
        self.ml_pipeline = (
            ml_pipeline if ml_pipeline is not None else MLFlowPipeline()
        )

        self.hybrid_engine = (
            hybrid_engine
            if hybrid_engine is not None
            else HybridDetectionEngine()
        )

    def process_event(self, event):
        """
        Route one Suricata EVE event.

        Alert events go to signature detection.
        Flow events go to the ML pipeline.
        Unsupported events are ignored.
        """

        if not isinstance(event, dict):
            raise ValueError("EVE event must be a dictionary.")

        event_type = event.get("event_type")

        # Path 1: Suricata signature alert
        if event_type == "alert":
            hybrid_result = self.hybrid_engine.analyze(
                suricata_event=event
            )

            return {
                "event_type": "alert",
                "hybrid_result": hybrid_result
            }

        # Path 2: Network flow for ML detection
        if event_type == "flow":
            ml_result = self.ml_pipeline.process_event(event)

            if ml_result is None:
                return None

            hybrid_result = self.hybrid_engine.analyze(
                ml_result=ml_result["detection"]
            )

            ml_result["event_type"] = "flow"
            ml_result["hybrid_result"] = hybrid_result

            return ml_result

        # Ignore other EVE event types for now.
        return None

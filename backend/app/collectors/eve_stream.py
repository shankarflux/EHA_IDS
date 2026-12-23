
import json
import time
from pathlib import Path

from sqlalchemy.exc import SQLAlchemyError

from app.processors.event_router import EventRouter
from app.processors.correlation_engine import FlowCorrelationEngine

from app.storage.database import SessionLocal
from app.storage.models import Detection


PROJECT_ROOT = Path(__file__).resolve().parents[3]
EVE_FILE = PROJECT_ROOT / "sensor" / "eve.json"


def save_correlated_detection(correlated):
    """
    Save a completed hybrid detection to SQLite.
    """

    hybrid = correlated["hybrid_result"]
    flow = correlated["flow_result"]
    alert = correlated["alert_event"]
    ml = hybrid.get("ml") or {}
    suricata = hybrid.get("suricata") or {}

    detection = Detection(
        flow_id=str(correlated["flow_id"]),

        source_ip=flow.get("src_ip"),
        source_port=flow.get("src_port"),

        destination_ip=flow.get("dest_ip"),
        destination_port=flow.get("dest_port"),

        protocol=flow.get("protocol"),

        signature_detected=hybrid["signature_detected"],
        ml_anomaly_detected=hybrid["ml_anomaly_detected"],

        combined_status=hybrid["status"],

        severity=suricata.get("severity"),
        message=hybrid["message"],
        anomaly_score=ml.get("anomaly_score"),

        # Threat classification details
        attack_type=hybrid.get("attack_type"),
        classification_source=hybrid.get("classification_source"),
        severity_level=hybrid.get("severity_level"),
        explanation=hybrid.get("explanation")
    )

    db = SessionLocal()

    try:
        db.add(detection)
        db.commit()
        db.refresh(detection)

        print("\n========== DATABASE SAVE SUCCESS ==========")
        print("Detection ID:", detection.id)
        print("Flow ID:", detection.flow_id)
        print("Combined Status:", detection.combined_status)
        print("============================================")

    except SQLAlchemyError:
        db.rollback()
        raise

    finally:
        db.close()


def process_event(event, router, correlation_engine):
    result = router.process_event(event)

    if result is None:
        return

    event_type = result["event_type"]

    if event_type == "alert":
        hybrid = result["hybrid_result"]
        alert = hybrid["suricata"]

        print("\n========== EHA-IDS SIGNATURE DETECTION ==========")
        print("Timestamp:", event.get("timestamp"))
        print("Detection:", alert["signature"])
        print("Signature ID:", alert["signature_id"])
        print("Source:", event.get("src_ip"), event.get("src_port"))
        print("Destination:", event.get("dest_ip"), event.get("dest_port"))
        print("Severity:", alert["severity"])
        print("Hybrid Status:", hybrid["status"])
        print("=================================================")

    elif event_type == "flow":
        detection = result["detection"]
        hybrid = result["hybrid_result"]

        print("\n========== EHA-IDS ML FLOW ANALYSIS ==========")
        print("Timestamp:", result.get("timestamp"))
        print("Source:", result.get("src_ip"), result.get("src_port"))
        print("Destination:", result.get("dest_ip"), result.get("dest_port"))
        print("Protocol:", result.get("protocol"))
        print("Classification:", detection["classification"])
        print("Anomaly Score:", detection["anomaly_score"])
        print("Threshold:", detection["threshold"])
        print("Hybrid Status:", hybrid["status"])
        print("===============================================")

    correlated = correlation_engine.process(event, result)

    if correlated is not None:
        hybrid = correlated["hybrid_result"]

        print("\n========== EHA-IDS CORRELATED DETECTION ==========")
        print("Flow ID:", correlated["flow_id"])
        print("Signature Detected:", hybrid["signature_detected"])
        print("ML Anomaly Detected:", hybrid["ml_anomaly_detected"])
        print("Combined Status:", hybrid["status"])
        print("Message:", hybrid["message"])
        print("==================================================")

        try:
            save_correlated_detection(correlated)

        except SQLAlchemyError as error:
            print("Database save failed:", error)


def follow_eve_file(file_path):
    print("EHA-IDS Real-Time Collector Started")
    print("Monitoring:", file_path)

    router = EventRouter()
    correlation_engine = FlowCorrelationEngine()

    with file_path.open("r") as eve_file:
        eve_file.seek(0, 2)

        while True:
            line = eve_file.readline()

            if not line:
                time.sleep(0.5)
                continue

            try:
                event = json.loads(line)
                process_event(event, router, correlation_engine)

            except json.JSONDecodeError:
                print("Warning: Invalid or incomplete JSON event")

            except (ValueError, KeyError) as error:
                print("Warning: Invalid EVE event:", error)


if __name__ == "__main__":
    if not EVE_FILE.exists():
        print("EVE JSON file not found:", EVE_FILE)

    else:
        try:
            follow_eve_file(EVE_FILE)

        except KeyboardInterrupt:
            print("\nEHA-IDS collector stopped.")

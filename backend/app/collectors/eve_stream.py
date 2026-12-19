
import json
import time
from pathlib import Path


EVE_FILE = Path("sensor/eve.json")


def process_event(event):
    """Process a newly received Suricata event."""

    if event.get("event_type") != "alert":
        return

    alert = event.get("alert", {})

    print("\n========== REAL-TIME EHA-IDS ALERT ==========")
    print("Timestamp:", event.get("timestamp"))
    print("Detection:", alert.get("signature"))
    print("Signature ID:", alert.get("signature_id"))
    print("Protocol:", event.get("proto"))
    print("Source:", event.get("src_ip"), event.get("src_port"))
    print("Destination:", event.get("dest_ip"), event.get("dest_port"))
    print("Severity:", alert.get("severity"))
    print("=============================================")


def follow_eve_file(file_path):
    """Continuously read new lines from the EVE JSON file."""

    print("EHA-IDS Real-Time Collector Started")
    print("Monitoring:", file_path)

    with file_path.open("r") as eve_file:

        # Start at the end so only new events are processed.
        eve_file.seek(0, 2)

        while True:
            line = eve_file.readline()

            if not line:
                time.sleep(0.5)
                continue

            try:
                event = json.loads(line)
                process_event(event)

            except json.JSONDecodeError:
                print("Warning: Invalid or incomplete JSON event")


if __name__ == "__main__":

    if not EVE_FILE.exists():
        print("EVE JSON file not found:", EVE_FILE)
    else:
        try:
            follow_eve_file(EVE_FILE)
        except KeyboardInterrupt:
            print("\nEHA-IDS collector stopped.")

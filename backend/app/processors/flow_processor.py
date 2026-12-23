
import json
import math
from datetime import datetime
from pathlib import Path


def calculate_duration(start, end, age=None):
    """Calculate flow duration in seconds."""

    if start and end:
        try:
            start_time = datetime.fromisoformat(start)
            end_time = datetime.fromisoformat(end)

            duration = (end_time - start_time).total_seconds()

            if math.isfinite(duration) and duration >= 0:
                return duration

        except (ValueError, TypeError):
            pass

    # Use age only when it is a valid non-negative number.
    if (
        isinstance(age, (int, float))
        and not isinstance(age, bool)
        and math.isfinite(age)
        and age >= 0
    ):
        return float(age)

    return None


def process_flow_event(event):
    """Convert one Suricata flow event into a structured record."""

    if not isinstance(event, dict):
        return None

    if event.get("event_type") != "flow":
        return None

    flow = event.get("flow")

    if not isinstance(flow, dict):
        return None

    tcp = event.get("tcp", {})

    if not isinstance(tcp, dict):
        tcp = {}

    duration = calculate_duration(
        flow.get("start"),
        flow.get("end"),
        flow.get("age")
    )

    return {
        "timestamp": event.get("timestamp"),

        "src_ip": event.get("src_ip"),
        "src_port": event.get("src_port"),

        "dest_ip": event.get("dest_ip"),
        "dest_port": event.get("dest_port"),

        "protocol": event.get("proto"),

        "duration": duration,

        "packets_toserver": flow.get("pkts_toserver"),
        "packets_toclient": flow.get("pkts_toclient"),

        "bytes_toserver": flow.get("bytes_toserver"),
        "bytes_toclient": flow.get("bytes_toclient"),

        "state": flow.get("state"),
        "reason": flow.get("reason"),
        "alerted": flow.get("alerted"),

        "tcp_flags": tcp.get("tcp_flags")
    }


def read_flow_events(file_path):
    """Read flow events and skip repeated event records."""

    processed_flows = []
    seen_events = set()

    with open(file_path, "r", encoding="utf-8") as file:

        for line_number, line in enumerate(file, start=1):

            try:
                event = json.loads(line)

            except json.JSONDecodeError:
                print(f"Invalid JSON at line {line_number}")
                continue

            flow_record = process_flow_event(event)

            if flow_record is None:
                continue

            flow_id = event.get("flow_id")
            timestamp = event.get("timestamp")
            event_type = event.get("event_type")

            # Deduplicate only when both identity fields are available.
            if flow_id is not None and timestamp is not None:

                event_identity = (
                    flow_id,
                    event_type,
                    timestamp
                )

                if event_identity in seen_events:
                    print(
                        f"Duplicate flow event skipped "
                        f"at line {line_number}"
                    )
                    continue

                seen_events.add(event_identity)

            processed_flows.append(flow_record)

    return processed_flows

if __name__ == "__main__":

    # Locate the project root independently of the terminal's directory.
    project_root = Path(__file__).resolve().parents[3]
    eve_file = project_root / "sensor" / "eve.json"

    if not eve_file.exists():
        print("EVE JSON file not found:", eve_file)

    else:
        flows = read_flow_events(eve_file)

        print("\n========== EHA-IDS FLOW PROCESSOR ==========")
        print("Total unique flow events:", len(flows))

        for index, flow in enumerate(flows, start=1):

            print(f"\nFlow {index}")

            for key, value in flow.items():
                print(f"{key}: {value}")

        print("\n============================================")
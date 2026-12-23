
import math


def validate_non_negative_number(value, field_name, integer=False):
    """Validate numerical flow data."""

    if isinstance(value, bool):
        raise ValueError(f"{field_name} cannot be a boolean")

    if integer:
        if not isinstance(value, int):
            raise ValueError(f"{field_name} must be an integer")
    else:
        if not isinstance(value, (int, float)):
            raise ValueError(f"{field_name} must be numeric")

    if not math.isfinite(value):
        raise ValueError(f"{field_name} must be finite")

    if value < 0:
        raise ValueError(f"{field_name} cannot be negative")

    return value


def extract_features(flow):
    """
    Validate a processed network flow and extract
    numerical features for machine learning.
    """

    if not isinstance(flow, dict):
        raise ValueError("Flow must be a dictionary")

    # Required fields: missing values must not silently become zero.
    required_fields = [
        "duration",
        "packets_toserver",
        "packets_toclient",
        "bytes_toserver",
        "bytes_toclient"
    ]

    for field in required_fields:
        if field not in flow or flow[field] is None:
            raise ValueError(f"Missing required field: {field}")

    duration = validate_non_negative_number(
        flow["duration"], "duration"
    )

    packets_toserver = validate_non_negative_number(
        flow["packets_toserver"], "packets_toserver", integer=True
    )

    packets_toclient = validate_non_negative_number(
        flow["packets_toclient"], "packets_toclient", integer=True
    )

    bytes_toserver = validate_non_negative_number(
        flow["bytes_toserver"], "bytes_toserver", integer=True
    )

    bytes_toclient = validate_non_negative_number(
        flow["bytes_toclient"], "bytes_toclient", integer=True
    )

    # Destination port is optional for some protocols.
    destination_port = flow.get("dest_port")

    if destination_port is not None:
        if (
            isinstance(destination_port, bool)
            or not isinstance(destination_port, int)
            or not 0 <= destination_port <= 65535
        ):
            raise ValueError("Invalid destination port")

    # Calculate total traffic.
    total_packets = packets_toserver + packets_toclient
    total_bytes = bytes_toserver + bytes_toclient

    # Calculate average packet size.
    average_packet_size = (
        total_bytes / total_packets
        if total_packets > 0 else 0
    )

    # Calculate traffic rates.
    packets_per_second = (
        total_packets / duration
        if duration > 0 else 0
    )

    bytes_per_second = (
        total_bytes / duration
        if duration > 0 else 0
    )

    return {
        "duration": duration,
        "packets_toserver": packets_toserver,
        "packets_toclient": packets_toclient,
        "bytes_toserver": bytes_toserver,
        "bytes_toclient": bytes_toclient,
        "total_packets": total_packets,
        "total_bytes": total_bytes,
        "average_packet_size": average_packet_size,
        "packets_per_second": packets_per_second,
        "bytes_per_second": bytes_per_second,
        "destination_port": destination_port
    }

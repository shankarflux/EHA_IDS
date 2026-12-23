
def extract_features(flow):
    """
    Convert a processed network flow into
    numerical features for machine learning.
    """

    duration = flow.get("duration") or 0

    packets_toserver = flow.get("packets_toserver") or 0
    packets_toclient = flow.get("packets_toclient") or 0

    bytes_toserver = flow.get("bytes_toserver") or 0
    bytes_toclient = flow.get("bytes_toclient") or 0

    # Calculate total traffic
    total_packets = packets_toserver + packets_toclient
    total_bytes = bytes_toserver + bytes_toclient

    # Calculate average packet size
    average_packet_size = (
        total_bytes / total_packets
        if total_packets > 0 else 0
    )

    # Calculate traffic rates
    packets_per_second = (
        total_packets / duration
        if duration > 0 else 0
    )

    bytes_per_second = (
        total_bytes / duration
        if duration > 0 else 0
    )

    # Prepare numerical feature dictionary
    features = {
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

        "destination_port": flow.get("dest_port") or 0
    }

    return features


if __name__ == "__main__":

    # Sample processed flow for testing
    sample_flow = {
        "duration": 0.010003,
        "packets_toserver": 5,
        "packets_toclient": 3,
        "bytes_toserver": 349,
        "bytes_toclient": 206,
        "dest_port": 9999
    }

    result = extract_features(sample_flow)

    print("\n========== EHA-IDS FEATURE EXTRACTOR ==========")

    for feature, value in result.items():
        print(f"{feature}: {value}")

    print("\n===============================================")

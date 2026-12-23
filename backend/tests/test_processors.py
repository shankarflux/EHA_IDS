import pytest

from app.processors.flow_processor import (
    calculate_duration,
    process_flow_event
)

from app.processors.feature_extractor import extract_features


# Test 1: Calculate flow duration
def test_calculate_duration():

    duration = calculate_duration(
        "2026-12-19T17:18:33.206783+0000",
        "2026-12-19T17:18:33.216786+0000"
    )

    assert duration == pytest.approx(0.010003)


# Test 2: Invalid timestamps should use age
def test_duration_fallback():

    duration = calculate_duration(
        "invalid",
        "invalid",
        age=5
    )

    assert duration == 5.0


# Test 3: Ignore non-flow events
def test_ignore_non_flow_event():

    event = {
        "event_type": "alert"
    }

    result = process_flow_event(event)

    assert result is None


# Test 4: Process a valid flow
def test_process_flow_event():

    event = {
        "event_type": "flow",
        "src_ip": "127.0.0.1",
        "src_port": 5000,
        "dest_ip": "127.0.0.1",
        "dest_port": 9999,
        "proto": "TCP",
        "flow": {
            "start": "2026-12-19T17:18:33.206783+0000",
            "end": "2026-12-19T17:18:33.216786+0000",
            "pkts_toserver": 5,
            "pkts_toclient": 3,
            "bytes_toserver": 349,
            "bytes_toclient": 206
        }
    }

    result = process_flow_event(event)

    assert result["src_ip"] == "127.0.0.1"
    assert result["dest_port"] == 9999
    assert result["duration"] == pytest.approx(0.010003)


# Test 5: Extract numerical features
def test_feature_extraction():

    flow = {
        "duration": 0.010003,
        "packets_toserver": 5,
        "packets_toclient": 3,
        "bytes_toserver": 349,
        "bytes_toclient": 206,
        "dest_port": 9999
    }

    features = extract_features(flow)

    assert features["total_packets"] == 8
    assert features["total_bytes"] == 555
    assert features["average_packet_size"] == 69.375
    assert features["destination_port"] == 9999


# Test 6: Avoid division by zero
def test_zero_duration():

    flow = {
        "duration": 0,
        "packets_toserver": 5,
        "packets_toclient": 3,
        "bytes_toserver": 349,
        "bytes_toclient": 206,
        "dest_port": 9999
    }

    features = extract_features(flow)

    assert features["packets_per_second"] == 0
    assert features["bytes_per_second"] == 0


# Test 7: Reject missing packet counters
def test_missing_counter():

    flow = {
        "duration": 5,
        "packets_toserver": None,
        "packets_toclient": 3,
        "bytes_toserver": 100,
        "bytes_toclient": 200
    }

    with pytest.raises(ValueError):
        extract_features(flow)


# Test 8: Reject negative packet counts
def test_negative_counter():

    flow = {
        "duration": 5,
        "packets_toserver": -2,
        "packets_toclient": 3,
        "bytes_toserver": 100,
        "bytes_toclient": 200
    }

    with pytest.raises(ValueError):
        extract_features(flow)


# Test 9: Reject invalid destination port
def test_invalid_destination_port():

    flow = {
        "duration": 5,
        "packets_toserver": 5,
        "packets_toclient": 3,
        "bytes_toserver": 100,
        "bytes_toclient": 200,
        "dest_port": 70000
    }

    with pytest.raises(ValueError):
        extract_features(flow)


# Test 10: Reject flow with missing duration
def test_missing_duration():

    flow = {
        "packets_toserver": 5,
        "packets_toclient": 3,
        "bytes_toserver": 100,
        "bytes_toclient": 200
    }

    with pytest.raises(ValueError):
        extract_features(flow)
# Test 11: Skip duplicate flow events
def test_duplicate_flow_events(tmp_path):

    import json
    from app.processors.flow_processor import read_flow_events

    event = {
        "event_type": "flow",
        "flow_id": 12345,
        "timestamp": "2026-12-19T17:18:33.206783+0000",
        "src_ip": "127.0.0.1",
        "src_port": 5000,
        "dest_ip": "127.0.0.1",
        "dest_port": 9999,
        "proto": "TCP",
        "flow": {
            "start": "2026-12-19T17:18:33.206783+0000",
            "end": "2026-12-19T17:18:33.216786+0000",
            "pkts_toserver": 5,
            "pkts_toclient": 3,
            "bytes_toserver": 349,
            "bytes_toclient": 206
        }
    }

    file_path = tmp_path / "test_eve.json"

    with file_path.open("w") as file:
        file.write(json.dumps(event) + "\n")
        file.write(json.dumps(event) + "\n")

    flows = read_flow_events(file_path)

    assert len(flows) == 1


# Test 12: Keep separate events with different timestamps
def test_different_flow_timestamps(tmp_path):

    import json
    from app.processors.flow_processor import read_flow_events

    event1 = {
        "event_type": "flow",
        "flow_id": 12345,
        "timestamp": "2026-12-19T17:18:33.206783+0000",
        "flow": {}
    }

    event2 = {
        "event_type": "flow",
        "flow_id": 12345,
        "timestamp": "2026-12-19T17:19:33.206783+0000",
        "flow": {}
    }

    file_path = tmp_path / "test_eve.json"

    with file_path.open("w") as file:
        file.write(json.dumps(event1) + "\n")
        file.write(json.dumps(event2) + "\n")

    flows = read_flow_events(file_path)

    assert len(flows) == 2
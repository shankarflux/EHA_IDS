
from app.detection.ml_detector import MLDetector


detector = MLDetector()

sample_flow = {
    "duration": 0.010003,
    "packets_toserver": 5,
    "packets_toclient": 3,
    "bytes_toserver": 349,
    "bytes_toclient": 206,
    "total_packets": 8,
    "total_bytes": 555,
    "average_packet_size": 69.375,
    "packets_per_second": 799.7600719784065,
    "bytes_per_second": 55483.35499350195,
    "destination_port": 9999
}

result = detector.detect(sample_flow)

print("\n========== ML DETECTION RESULT ==========")

for key, value in result.items():
    print(f"{key}: {value}")

from pathlib import Path

from app.processors.flow_processor import read_flow_events
from app.processors.feature_extractor import extract_features


def main():

    # Location of Suricata EVE JSON
    eve_file = Path("../sensor/eve.json")

    if not eve_file.exists():
        print("EVE JSON file not found!")
        return

    # Step 1: Process raw flow events
    flows = read_flow_events(eve_file)

    print("\n========== EHA-IDS FEATURE PIPELINE ==========")

    print("Total flows received:", len(flows))

    # Step 2: Extract ML features from each flow
    for index, flow in enumerate(flows, start=1):

        features = extract_features(flow)

        print(f"\nFlow {index} - Extracted Features")

        for feature, value in features.items():
            print(f"{feature}: {value}")

    print("\n========== PIPELINE COMPLETED ==========")


if __name__ == "__main__":
    main()

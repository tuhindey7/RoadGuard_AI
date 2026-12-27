"""Run the application's photo pipeline on the bundled example."""

import argparse

import cv2

from src.models import MODELS
from src.photo import read_photo
from src.pipeline import SAMPLE, RoadGuard


def check_sample(version=None):
    engine = RoadGuard(version=version)
    frame, _ = read_photo(SAMPLE.read_bytes())
    result = engine.analyze(frame, photo=True, zoom=engine.model.photo_zoom)
    if not result.road or not result.potholes:
        raise RuntimeError("Expected at least one pothole candidate on the sample road.")
    if any(p.lane is not None or p.meters is not None for p in result.potholes):
        raise RuntimeError("The unmarked sample cannot establish lane or distance.")
    if not cv2.imwrite("roadguard-sample.jpg", result.image):
        raise OSError("Could not write roadguard-sample.jpg")
    print(f"{engine.model.path.name} found {len(result.potholes)} pothole candidates.")
    print("Saved roadguard-sample.jpg")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", choices=MODELS, help="Override the active RoadGuard version")
    check_sample(parser.parse_args().version)

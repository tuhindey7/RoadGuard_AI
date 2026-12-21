"""Smoke-test the same photo path used by the public app."""

import cv2

from src.pipeline import SAMPLE, RoadGuard

if __name__ == "__main__":
    result = RoadGuard().analyze(cv2.imread(str(SAMPLE)), zoom=True)
    assert result.road and result.potholes
    assert all(p.lane is None for p in result.potholes)
    assert cv2.imwrite("roadguard-sample.jpg", result.image)
    print(f"Found {len(result.potholes)} pothole candidates. Saved roadguard-sample.jpg")

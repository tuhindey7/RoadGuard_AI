"""Exercise postprocessing with known outputs and smoke-test both shipped graphs."""

import json
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from src.detector import CLASS_NAMES, RoadHazardDetector
from src.roi_severity import LaneROISeverityEngine


@pytest.fixture
def detector():
    # Inject raw [batch, 4 + classes, candidates] output before any filtering.
    det = RoadHazardDetector.__new__(RoadHazardDetector)
    det.names = CLASS_NAMES
    det.imgsz = 640
    det.input_name = "images"
    det.session = Mock()
    output = np.zeros((1, 7, 10), dtype=np.float32)
    output[0, :4, :3] = np.array([[320, 320, 100, 80]] * 3).T
    output[0, 4, 0] = 0.25
    output[0, 5, 1:3] = [0.8, 0.7]
    det.session.run.return_value = [output]
    return det


def test_partial_override_and_class_aware_nms(detector):
    frame = np.zeros((360, 640, 3), np.uint8)
    results = detector.predict(frame, conf=0.25, class_thresholds={1: 0.6})
    assert [d["class_id"] for d in results] == [1, 0]
    assert results[0]["bbox"] == (270, 140, 370, 220)
    assert detector.predict(frame, classes=[2]) == []
    assert detector.predict(frame, conf=0.9) == []


def test_zoom_maps_crops_back_to_frame(detector):
    frame = np.zeros((640, 640, 3), np.uint8)
    results = detector.predict(frame, classes=[1], horizon_zoom=True)
    assert detector.session.run.call_count == 3
    assert sorted(d["bbox"] for d in results) == [
        (162, 328, 222, 376), (270, 280, 370, 360), (418, 328, 478, 376)
    ]


@pytest.mark.parametrize("bbox,expected", [
    ((0, 600, 40, 750), "IGNORED"),
    ((490, 500, 510, 540), "LOW"),  # bottom center on the upper ROI edge
    ((450, 650, 550, 800), "MEDIUM"),
    ((300, 700, 700, 950), "HIGH"),
])
def test_lane_and_risk(bbox, expected):
    det = dict(class_id=1, class_name="Pothole", confidence=0.9, bbox=bbox)
    engine = LaneROISeverityEngine()
    (result,), _ = engine.assess_detections([det], 1000, 1000)
    assert result.severity == expected
    assert 0 <= result.risk_score <= 1
    if expected == "IGNORED":
        assert result.risk_score == 0
        (unfiltered,), _ = engine.assess_detections([det], 1000, 1000, use_roi=False)
        assert unfiltered.in_lane


@pytest.mark.parametrize("name,size", [("best", 640), ("best_v2", 768)])
def test_onnx_sample(name, size):
    detector = RoadHazardDetector(f"models/{name}.onnx", prefer_gpu=False)
    assert detector.imgsz == size
    frame = cv2.imread("assets/test_images/dangerous-potholes-in-the-asphalt-rural-road-road-damage.webp")
    assert frame is not None
    boxes = detector.predict(frame, class_thresholds={0: 0.30, 1: 0.20, 2: 0.45}, horizon_zoom=True)
    print(f"sample-{name}=" + json.dumps(boxes))
    assert any(d["class_name"] == "Pothole" for d in boxes)
    h, w = frame.shape[:2]
    for d in boxes:
        x1, y1, x2, y2 = d["bbox"]
        assert 0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h
        assert 0.20 <= d["confidence"] <= 1


@pytest.mark.parametrize("boxes,level", [([], "NONE"), ([(490, 500, 510, 540)], "LOW")])
def test_overlay_does_not_claim_lane_is_clear(boxes, level):
    from src.video_processor import draw_hud

    detections = [dict(class_id=1, class_name="Pothole", confidence=0.8, bbox=b)
                  for b in boxes]
    hazards, polygon = LaneROISeverityEngine().assess_detections(detections, 1000, 1000)
    frame = np.zeros((1000, 1000, 3), np.uint8)
    rendered, status = draw_hud(frame, hazards, polygon, 0, "CPU")
    assert status == level
    assert rendered.any() and not frame.any()

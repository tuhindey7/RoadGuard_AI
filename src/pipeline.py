"""The same decisions and annotations for photos, recorded clips and live frames."""

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .annotations import annotate
from .detector import RoadHazardDetector
from .road_scene import RoadSceneModel
from .roi_severity import Calibration, lane_for, marked_rows, size_for, square_box

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = next((ROOT / "assets" / "test_images").glob("*.webp"))


@dataclass(frozen=True)
class Pothole:
    box: tuple[int, int, int, int]
    severity: str
    lane: str | None = None
    meters: int | None = None

    @property
    def label(self):
        return self.severity + (f" | {self.lane}" if self.lane else "")

    def public(self):
        return {k: v for k, v in asdict(self).items() if v is not None}


@dataclass
class Analysis:
    road: bool
    potholes: list[Pothole]
    image: np.ndarray


def nested(a, b):
    """Suppress almost-contained duplicates from overlapping zoom crops."""
    x1, y1, x2, y2 = a
    u1, v1, u2, v2 = b
    overlap = max(0, min(x2, u2) - max(x1, u1)) * max(0, min(y2, v2) - max(y1, v1))
    return overlap > 0.84 * min((x2 - x1) * (y2 - y1), (u2 - u1) * (v2 - v1))


class RoadGuard:
    def __init__(self, prefer_gpu=True):
        self.scene = RoadSceneModel(prefer_gpu)
        self.detector = RoadHazardDetector(ROOT / "models" / "best_v2.onnx", prefer_gpu=prefer_gpu)

    def analyze(self, frame, calibration: Calibration | None = None, *, zoom=False, render=True):
        if frame is None or frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
            raise ValueError("Expected a decoded BGR image.")
        h, w = frame.shape[:2]
        scene = self.scene.inspect(frame)
        if scene is None:
            return Analysis(False, [], frame)
        detections = self.detector.predict(frame, conf=0.20, classes=[1], horizon_zoom=zoom)
        holes, seen = [], []
        for det in detections:
            box = det["bbox"]
            if (
                det["class_id"] != 1
                or not scene.on_road(box)
                or any(nested(box, other) for other in seen)
            ):
                continue
            seen.append(box)
            if not holes:
                rows = marked_rows(frame, scene.markings)
            meters = calibration.distance(box[3] - 1, w, h) if calibration else None
            holes.append(
                Pothole(square_box(box, w, h), size_for(box, w, h), lane_for(box, rows), meters)
            )
        return Analysis(True, holes, annotate(frame, holes) if render and holes else frame)

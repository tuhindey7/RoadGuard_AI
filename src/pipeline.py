"""The same decisions and annotations for photos, recorded clips and live frames."""

from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

from .detector import RoadHazardDetector
from .road_scene import RoadSceneModel
from .roi_severity import Calibration, lane_for, marked_rows, size_for, square_box

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = next((ROOT / "assets" / "test_images").glob("*.webp"))
COLORS = {"minor": (199, 231, 62), "moderate": (30, 194, 255), "hazardous": (87, 81, 255)}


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


def annotate(frame, holes):
    output = frame.copy()
    w = frame.shape[1]
    weight = max(1, round(w / 620))
    font = cv2.FONT_HERSHEY_SIMPLEX
    taken = []
    for hole in holes:
        x1, y1, x2, y2 = hole.box
        cv2.rectangle(output, (x1, y1), (x2, y2), COLORS[hole.severity], weight, cv2.LINE_AA)
    for hole in sorted(holes, key=lambda o: o.box[1]):
        x1, y1, x2, _ = hole.box
        text = hole.label
        scale = max(0.34, min(w / 1550, 1.2))
        tw = cv2.getTextSize(text, font, scale, weight)[0][0]
        scale *= min(1, (w - 5) / max(1, tw))
        (tw, th), baseline = cv2.getTextSize(text, font, scale, weight)
        base_x = (x1 + x2 - tw) // 2
        base_y = max(th + 2, y1 - baseline - 2)
        choices = []
        for rise in range(5):
            y = base_y - rise * (th + baseline + 3)
            if y < th + 1:
                continue
            for shift in (0, -tw // 3, tw // 3):
                x = max(2, min(w - tw - 2, base_x + shift))
                rect = (x - 2, y - th - 2, x + tw + 2, y + baseline + 1)
                overlap = sum(
                    max(0, min(rect[2], r) - max(rect[0], l))
                    * max(0, min(rect[3], b) - max(rect[1], t))
                    for l, t, r, b in taken
                )
                choices.append((overlap, rise, abs(shift), x, y, rect))
        _, _, _, x, y, rect = min(choices)
        taken.append(rect)
        cv2.putText(output, text, (x, y), font, scale, (14, 18, 22), weight + 2, cv2.LINE_AA)
        cv2.putText(output, text, (x, y), font, scale, COLORS[hole.severity], weight, cv2.LINE_AA)
    return output


class RoadGuard:
    def __init__(self, prefer_gpu=True):
        self.scene = RoadSceneModel(prefer_gpu)
        self.detector = RoadHazardDetector(ROOT / "models" / "best_v2.onnx", prefer_gpu=prefer_gpu)

    def analyze(self, frame, calibration: Calibration | None = None, *, zoom=False):
        if frame is None or frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
            raise ValueError("Expected a decoded BGR image.")
        h, w = frame.shape[:2]
        scene = self.scene.inspect(frame)
        if scene is None:
            return Analysis(False, [], frame)
        detections = self.detector.predict(frame, conf=0.20, classes=[1], horizon_zoom=zoom)
        holes, seen = [], []
        rows = marked_rows(frame, scene.markings) if detections else {}
        for det in detections:
            box = det["bbox"]
            if (
                det["class_id"] != 1
                or not scene.on_road(box)
                or any(nested(box, other) for other in seen)
            ):
                continue
            seen.append(box)
            meters = calibration.distance(box[3] - 1, w, h) if calibration else None
            holes.append(
                Pothole(square_box(box, w, h), size_for(box, w, h), lane_for(box, rows), meters)
            )
        return Analysis(True, holes, annotate(frame, holes))

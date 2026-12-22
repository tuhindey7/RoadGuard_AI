"""The same decisions and annotations for photos, recorded clips and live frames."""

from dataclasses import asdict, dataclass
from functools import cached_property

import numpy as np

from .annotations import annotate
from .detector import RoadHazardDetector
from .models import ROOT, selected_model
from .pavement import MIN_CLOSEUP_SCORE, CloseUp, PavementCheck
from .road_scene import RoadSceneModel
from .roi_severity import Calibration, lane_for, marked_rows, size_for, square_box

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


def road_potholes(scene, detections):
    """Keep scored rectangles for evaluation before making square display markers."""
    if scene is None:
        return []
    if isinstance(scene, CloseUp):
        # Bound the number of context crops for a cluttered photo.
        detections = [d for d in detections[:24] if d["confidence"] >= MIN_CLOSEUP_SCORE]
    kept = []
    for det in detections:
        box = det["bbox"]
        if (
            det["class_id"] == 1
            and not any(nested(box, other["bbox"]) for other in kept)
            and scene.on_road(box)
        ):
            kept.append(det)
    return kept


class RoadGuard:
    def __init__(self, prefer_gpu=True, *, version=None):
        self.model = selected_model(version)
        self.scene = RoadSceneModel(prefer_gpu)
        self.detector = RoadHazardDetector(self.model.path, prefer_gpu=prefer_gpu)

    @cached_property
    def pavement(self):
        # Video and dashcam never need this extra classifier.
        return PavementCheck(self.model.pavement) if self.model.pavement else None

    def analyze(
        self, frame, calibration: Calibration | None = None, *, zoom=False, render=True, photo=False
    ):
        if frame is None or frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
            raise ValueError("Expected a decoded BGR image.")
        h, w = frame.shape[:2]
        scene = self.scene.inspect(frame)
        if photo and self.pavement is not None:
            scene = self.pavement.inspect(frame, scene)
        if scene is None:
            return Analysis(False, [], frame)
        confidence = self.model.photo_confidence if photo else self.model.confidence
        detections = self.detector.predict(frame, conf=confidence, classes=[1], horizon_zoom=zoom)
        accepted = road_potholes(scene, detections)
        if isinstance(scene, CloseUp) and not accepted:
            return Analysis(False, [], frame)
        holes = []
        for det in accepted:
            box = det["bbox"]
            if isinstance(scene, CloseUp):
                holes.append(Pothole(square_box(box, w, h), size_for(box, w, h)))
                continue
            if not holes:
                rows = marked_rows(frame, scene.markings)
            meters = calibration.distance(box[3] - 1, w, h) if calibration else None
            holes.append(
                Pothole(square_box(box, w, h), size_for(box, w, h), lane_for(box, rows), meters)
            )
        return Analysis(True, holes, annotate(frame, holes) if render and holes else frame)

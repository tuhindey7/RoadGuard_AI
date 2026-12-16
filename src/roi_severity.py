import cv2
import numpy as np
from dataclasses import dataclass
from typing import Tuple, List


@dataclass
class HazardAssessment:
    class_id: int
    class_name: str
    confidence: float
    bbox: Tuple[int, int, int, int]  # (x1, y1, x2, y2)
    in_lane: bool
    severity: str                    # "HIGH", "MEDIUM", "LOW", or "IGNORED"
    risk_score: float                # 0.0 to 1.0


class LaneROISeverityEngine:
    """
    Filters road hazards using a trapezoidal driving-lane Region of Interest (ROI)
    and scores severity based on bumper proximity, hazard area, and class weight.
    """

    CLASS_WEIGHTS = {
        "Pothole": 1.0,
        "Speed-breaker": 0.85,
        "Unpaved Road": 0.65,
    }

    def __init__(
        self,
        top_width_ratio: float = 0.28,
        bottom_width_ratio: float = 0.86,
        horizon_ratio: float = 0.54,
        bottom_margin_ratio: float = 0.98,
    ):
        self.top_width_ratio = top_width_ratio
        self.bottom_width_ratio = bottom_width_ratio
        self.horizon_ratio = horizon_ratio
        self.bottom_margin_ratio = bottom_margin_ratio

    def get_roi_polygon(self, frame_w: int, frame_h: int) -> np.ndarray:
        cx = frame_w / 2.0
        top_y = int(frame_h * self.horizon_ratio)
        bot_y = int(frame_h * self.bottom_margin_ratio)

        top_half = (frame_w * self.top_width_ratio) / 2.0
        bot_half = (frame_w * self.bottom_width_ratio) / 2.0

        return np.array(
            [
                [int(cx - top_half), top_y],
                [int(cx + top_half), top_y],
                [int(cx + bot_half), bot_y],
                [int(cx - bot_half), bot_y],
            ],
            dtype=np.int32,
        )

    def assess_detections(
        self,
        detections: List[dict],
        frame_w: int,
        frame_h: int,
        use_roi: bool = True,
    ) -> Tuple[List[HazardAssessment], np.ndarray]:
        roi_poly = self.get_roi_polygon(frame_w, frame_h)
        frame_area = float(frame_w * frame_h)
        assessments: List[HazardAssessment] = []

        for det in detections:
            x1, y1, x2, y2 = det["bbox"]
            # Bottom-center point = where the hazard physically contacts the road
            contact_pt = (float((x1 + x2) / 2.0), float(y2))

            in_lane = True
            if use_roi:
                in_lane = cv2.pointPolygonTest(roi_poly, contact_pt, False) >= 0

            if not in_lane:
                assessments.append(
                    HazardAssessment(
                        class_id=det["class_id"],
                        class_name=det["class_name"],
                        confidence=det["confidence"],
                        bbox=det["bbox"],
                        in_lane=False,
                        severity="IGNORED",
                        risk_score=0.0,
                    )
                )
                continue

            # 1. Proximity to car bumper (0 at horizon -> 1 at bottom of frame)
            horizon_y = frame_h * self.horizon_ratio
            proximity = np.clip((y2 - horizon_y) / max(1.0, (frame_h - horizon_y)), 0.0, 1.0)

            # 2. Apparent hazard size (normalized against 6% of frame area)
            box_area = max(0, x2 - x1) * max(0, y2 - y1)
            area_score = np.clip((box_area / frame_area) / 0.06, 0.0, 1.0)

            # 3. Weighted severity score
            c_weight = self.CLASS_WEIGHTS.get(det["class_name"], 0.8)
            risk_score = float(np.clip((0.60 * proximity + 0.40 * area_score) * c_weight, 0.0, 1.0))

            if risk_score >= 0.62:
                severity = "HIGH"
            elif risk_score >= 0.34:
                severity = "MEDIUM"
            else:
                severity = "LOW"

            assessments.append(
                HazardAssessment(
                    class_id=det["class_id"],
                    class_name=det["class_name"],
                    confidence=det["confidence"],
                    bbox=det["bbox"],
                    in_lane=True,
                    severity=severity,
                    risk_score=round(risk_score, 3),
                )
            )

        return assessments, roi_poly

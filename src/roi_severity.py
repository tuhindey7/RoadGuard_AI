"""Pothole size, optional lane evidence and calibrated road-plane distance."""

from dataclasses import dataclass
from math import isfinite

import cv2
import numpy as np

LEVELS = ("minor", "moderate", "hazardous")


@dataclass(frozen=True)
class Calibration:
    """Two measured camera-to-ground references on the same flat road."""

    width: int
    height: int
    near_y: int
    near_m: float
    far_y: int
    far_m: float

    def __post_init__(self):
        values = (self.width, self.height, self.near_y, self.near_m, self.far_y, self.far_m)
        if (
            not all(type(v) in (int, float) and isfinite(v) for v in values)
            or not all(type(v) is int for v in (self.width, self.height, self.near_y, self.far_y))
            or min(self.width, self.height) < 32
            or not 0 < self.far_y < self.near_y < self.height
            or self.near_y - self.far_y < 0.08 * self.height
            or not 2 <= self.near_m < self.far_m <= 60
        ):
            raise ValueError(
                "Use two measured distances from 2 to 60 m. The nearer point "
                "must be at least 8% of the image height below the farther point."
            )

    def distance(self, y, width, height):
        if (width, height) != (self.width, self.height) or not self.far_y <= y <= self.near_y:
            return None
        # For a fixed, level-roll pinhole camera the inverse ground depth is
        # affine in the image row. Only interpolate between measured distances.
        fraction = (y - self.far_y) / (self.near_y - self.far_y)
        return round(1 / (fraction / self.near_m + (1 - fraction) / self.far_m))


def paint_mask(frame, markings):
    """Require both lane-model evidence and visible white or yellow paint."""
    w = markings.shape[1]
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    white = cv2.inRange(hsv, (0, 0, 146), (179, 81, 255))
    yellow = cv2.inRange(hsv, (12, 65, 121), (40, 255, 255))
    painted = markings & ((white | yellow) != 0)
    if not painted.any():
        return painted
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(9, int(w * 0.055)) | 1, 1))
    contrast = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)
    return painted & (contrast > 22)


def marked_rows(frame, markings):
    """Per-row lane limits. No extrapolation between dashes or across frames."""
    h, w = markings.shape
    if not markings.any():
        return {}
    paint = paint_mask(frame, markings).astype("uint8")
    count, labels, stats, _ = cv2.connectedComponentsWithStats(paint)
    left, right = {}, {}
    for k in range(1, count):
        x, y, bw, bh, area = stats[k]
        if bh < max(6, 0.024 * h) or area < bh * 1.2 or y + bh < 0.4 * h:
            continue
        ys, xs = np.where(labels[y : y + bh, x : x + bw] == k)
        # Reject horizontal edges and wide patches. Valid paint is a slim,
        # locally consistent stripe with a plausible perspective direction.
        slope, intercept = np.polyfit(ys, xs, 1)
        if abs(slope) > 3.5 or np.std(xs - (slope * ys + intercept)) > 0.018 * w:
            continue
        # np.where gives sorted x values within each row. Compute the median
        # directly from the two middle indexes instead of rescanning all pixels.
        lengths = np.bincount(ys, minlength=bh)
        starts = lengths.cumsum() - lengths
        rows = np.flatnonzero((lengths >= 1) & (lengths <= max(5, 0.05 * w)))
        lo = starts[rows] + (lengths[rows] - 1) // 2
        hi = starts[rows] + lengths[rows] // 2
        for row, center in zip(rows, (xs[lo] + xs[hi]) // 2):
            pos = x + int(center)
            if 0.02 * w < pos < 0.49 * w and slope <= 0.15:
                left[y + row] = max(left.get(y + row, 0), pos)
            elif 0.51 * w < pos < 0.98 * w and slope >= -0.15:
                right[y + row] = min(right.get(y + row, w), pos)
    pairs = {
        y: (l, right[y])
        for y, l in left.items()
        if y in right and 0.12 * w <= right[y] - l <= 0.94 * w
    }
    # Suppress isolated coincidences. Never fill an empty row with a neighbor.
    return {y: pair for y, pair in pairs.items() if y - 1 in pairs and y + 1 in pairs}


def lane_for(box, rows):
    x1, y1, x2, y2 = box
    limits = rows.get((y1 + y2) // 2)
    if limits is None:
        return None
    l, r = limits
    if x1 < l < x2 or x1 < r < x2:
        return None  # Ambiguous, straddling paint.
    return "inside lane" if l <= (x1 + x2) / 2 <= r else "outside lane"


def size_for(box, width, height):
    x1, y1, x2, y2 = box
    share = (x2 - x1) * (y2 - y1) / (width * height)
    return "hazardous" if share >= 0.009 else "moderate" if share >= 0.002 else "minor"


def square_box(box, width, height):
    x1, y1, x2, y2 = box
    side = min(max(x2 - x1, y2 - y1), width - 1, height - 1)
    left = max(0, min((x1 + x2 - side) // 2, width - 1 - side))
    top = max(0, min((y1 + y2 - side) // 2, height - 1 - side))
    return left, top, left + side, top + side

"""Photo-only evidence for close-ups that have no visible road layout."""

from pathlib import Path
from threading import Lock

import cv2
import numpy as np

from .runtime import create_session

MIN_CLOSEUP_SCORE = 0.35


def photo_tensor(frame):
    rgb = cv2.cvtColor(
        cv2.resize(frame, (224, 224), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB
    )
    return np.ascontiguousarray(rgb.transpose(2, 0, 1), dtype=np.float32)


class PavementCheck:
    def __init__(self, path: Path, prefer_gpu=False):
        self.session = create_session(str(path), prefer_gpu)
        meta = self.session.get_modelmeta().custom_metadata_map
        self.threshold = float(meta["roadguard.threshold"])
        if meta.get("roadguard.task") != "photo_surface" or not np.isfinite(self.threshold):
            raise ValueError("Invalid RoadGuard pavement model.")
        self.lock = Lock()

    def score(self, frame):
        data = photo_tensor(frame)[None]
        with self.lock:
            result = self.session.run(None, {"images": data})
        return float(result[0][0, 0])

    def inspect(self, frame, scene=None):
        """Confirm a segmented road or demand stronger evidence for a close-up."""
        h, w = frame.shape[:2]
        if min(w, h) < 64 or max(w, h) > 5 * min(w, h):
            return None
        if cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).std() < 5:
            return None
        logit = self.score(frame)
        if scene is not None:
            return scene if logit >= 0.0 else None
        return CloseUp(frame, self) if logit >= self.threshold else None


class CloseUp:
    """Pavement appearance alone provides no lane or distance evidence."""

    def __init__(self, frame, check):
        self.frame = frame
        self.check = check

    def on_road(self, box):
        # Check the surrounding pavement as well as the entire photograph.
        x1, y1, x2, y2 = box
        pad = max(48, (x2 - x1) // 2, (y2 - y1) // 2)
        crop = self.frame[max(0, y1 - pad) : y2 + pad, max(0, x1 - pad) : x2 + pad]
        return bool(crop.size and self.check.score(crop) >= self.check.threshold)

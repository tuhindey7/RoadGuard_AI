"""Infer drivable surface and visible markings independently of pothole predictions."""

import os
import shutil
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock
from urllib.request import urlopen

import cv2
import numpy as np
import onnxruntime as ort

from .runtime import create_session

SOURCE = (
    "https://raw.githubusercontent.com/hustvl/YOLOP/"
    "8d8f68df318c71f01d6f813c024df646c7d1978f/weights/yolop-320-320.onnx"
)
DIGEST = "86d6e8b6dfdef195c061e9bcad82d9487bb5ee1ac4a1cf9a3dc4736657a07369"
NO_ROAD = "This is not a picture or video of a road."
SIZE = 320
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def model_path():
    """Download once, verify before loading and never expose a partial model."""
    override = os.environ.get("ROADGUARD_SCENE_MODEL")
    path = (
        Path(override).expanduser() if override else Path.home() / ".cache/roadguard/yolop-320.onnx"
    )
    if path.is_file() and sha256(path.read_bytes()).hexdigest() == DIGEST:
        return path
    if override:
        raise ValueError("ROADGUARD_SCENE_MODEL is missing or failed verification.")
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as out:
        temp = Path(out.name)
    try:
        with urlopen(SOURCE, timeout=35) as response, temp.open("wb") as out:
            shutil.copyfileobj(response, out)
        if sha256(temp.read_bytes()).hexdigest() != DIGEST:
            raise ValueError("Road model download failed verification.")
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)
    return path


@dataclass(frozen=True)
class Scene:
    surface: np.ndarray
    markings: np.ndarray

    def on_road(self, box):
        x1, y1, x2, y2 = box
        support = self.surface[y1:y2, x1:x2]
        return bool(support.size and support.mean() >= 0.35)


def road_surface(prob, margin):
    """Require a coherent, strongly supported patch in the lower field of view."""
    h, w = prob.shape
    n, labels, stats, _ = cv2.connectedComponentsWithStats((margin > 0.12).astype("uint8"))
    usable = np.zeros(n, bool)
    found = False
    for i in range(1, n):
        x, y, width, height, count = stats[i]
        if count < 0.008 * w * h or y + height < h * 0.45:
            continue
        usable[i] = True
        if (
            count >= 0.045 * w * h
            and width >= 0.23 * w
            and height >= 0.12 * h
            and y + height >= 0.58 * h
            and x < 0.8 * w
            and x + width > 0.2 * w
            and np.count_nonzero((labels == i) & (prob > 0.80)) >= 0.025 * w * h
        ):
            found = True
    if not found:
        return None
    # Fill small holes where damaged pavement itself interrupts the segmentation.
    radius = max(1, int(min(w, h) * 0.035))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
    mask = cv2.morphologyEx(usable[labels].astype("uint8"), cv2.MORPH_CLOSE, kernel)
    return cv2.dilate(mask, kernel)


class RoadSceneModel:
    def __init__(self, prefer_gpu=True):
        self.session = create_session(str(model_path()), prefer_gpu)
        self.lock = Lock()
        # YOLOP also contains a separate object detector. Only run the graph
        # paths needed for the driving surface and lane masks.
        self.run_options = ort.RunOptions()
        self.run_options.only_execute_path_to_fetches = True

    def inspect(self, frame):
        height, width = frame.shape[:2]
        if min(height, width) < 32 or max(height, width) > 5 * min(height, width):
            return None
        ratio = SIZE / max(height, width)
        w, h = round(width * ratio), round(height * ratio)
        x, y = (SIZE - w) // 2, (SIZE - h) // 2
        canvas = np.full((SIZE, SIZE, 3), 114, np.uint8)
        view = canvas[y : y + h, x : x + w]
        view[:] = cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)
        if cv2.cvtColor(view, cv2.COLOR_BGR2GRAY).std() < 5:
            return None
        rgb = canvas[:, :, ::-1].astype(np.float32) / 255
        data = np.ascontiguousarray(((rgb - MEAN) / STD).transpose(2, 0, 1)[None])
        with self.lock:
            drive, lane = self.session.run(
                ["drive_area_seg", "lane_line_seg"], {"images": data}, self.run_options
            )
        bg, fg = drive[0, :, y : y + h, x : x + w]
        surface = road_surface(fg, fg - bg)
        if surface is None:
            return None
        lane_bg, lane_fg = lane[0, :, y : y + h, x : x + w]
        markings = (lane_fg - lane_bg > 0.10).astype("uint8")

        def restore(mask):
            return cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST).astype(bool)

        return Scene(restore(surface), restore(markings))


if __name__ == "__main__":
    print("Verified road model:", model_path())

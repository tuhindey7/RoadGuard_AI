"""Measure steady-state latency on a fixed frame, excluding file and UI I/O."""

import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from src.detector import RoadHazardDetector
from src.roi_severity import LaneROISeverityEngine
from src.video_processor import draw_hud


def measure(operation, warmup, runs):
    for _ in range(warmup):
        operation()
    samples = []
    for _ in range(runs):
        start = time.perf_counter_ns()
        operation()
        samples.append((time.perf_counter_ns() - start) / 1e6)
    mean = float(np.mean(samples))
    return {
        "mean_ms": round(mean, 3),
        "p50_ms": round(float(np.median(samples)), 3),
        "p95_ms": round(float(np.percentile(samples, 95)), 3),
        "fps": round(1000 / mean, 2),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("models/best_v2.onnx"))
    parser.add_argument("--image", type=Path, help="Use a real frame at native resolution")
    parser.add_argument("--cpu", action="store_true", help="Disable GPU providers")
    parser.add_argument("--zoom", action="store_true", help="Include two overlapping crops")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--runs", type=int, default=50)
    args = parser.parse_args()
    if args.runs < 1 or args.warmup < 0:
        parser.error("runs must be positive and warmup must be nonnegative")
    if args.image:
        frame = cv2.imread(str(args.image))
        if frame is None:
            parser.error(f"Cannot decode {args.image}")
    else:
        frame = np.random.default_rng(42).integers(0, 256, (720, 1280, 3), dtype=np.uint8)
    h, w = frame.shape[:2]
    if args.zoom and min(w, h) < 240:
        parser.error("Zoom requires at least 240 pixels on each side")
    detector = RoadHazardDetector(str(args.model), prefer_gpu=not args.cpu)
    roi = LaneROISeverityEngine()
    thresholds = {0: 0.30, 1: 0.20, 2: 0.45}

    def predict():
        return detector.predict(frame, class_thresholds=thresholds, horizon_zoom=args.zoom)

    prediction = measure(predict, args.warmup, args.runs)

    def pipeline():
        hazards, polygon = roi.assess_detections(predict(), w, h)
        draw_hud(frame, hazards, polygon, prediction["fps"], detector.backend)

    report = {
        "model": args.model.name,
        "model_sha256": hashlib.sha256(args.model.read_bytes()).hexdigest(),
        "provider": detector.provider,
        "platform": platform.platform(),
        "python": platform.python_version(),
        "onnxruntime": ort.__version__,
        "opencv": cv2.__version__,
        "numpy": np.__version__,
        "frame": args.image.name if args.image else "synthetic-seed-42",
        "frame_sha256": hashlib.sha256(frame.tobytes()).hexdigest(),
        "width": w, "height": h, "zoom": args.zoom,
        "thresholds": thresholds, "runs": args.runs, "warmup": args.warmup,
        "predict": prediction,
        "predict_roi_hud": measure(pipeline, args.warmup, args.runs),
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

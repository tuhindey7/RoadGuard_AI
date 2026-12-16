import argparse
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np

from src.detector import RoadHazardDetector
from src.roi_severity import LaneROISeverityEngine, HazardAssessment


SEVERITY_COLORS = {
    "HIGH": (40, 40, 255),      # Red (BGR)
    "MEDIUM": (0, 165, 255),    # Orange
    "LOW": (0, 220, 220),       # Yellow
    "IGNORED": (150, 150, 150), # Muted Gray (outside driving lane)
}


def draw_hud(
    frame: np.ndarray,
    assessments: List[HazardAssessment],
    roi_poly: np.ndarray,
    fps: float,
    backend: str,
    show_roi: bool = True,
    show_ignored: bool = True,
) -> Tuple[np.ndarray, str]:
    """Draws trapezoidal Lane ROI, severity-coded boxes, and ADAS driver alert HUD."""
    annotated = frame.copy()
    h, w = annotated.shape[:2]

    in_lane = [a for a in assessments if a.in_lane]
    high_hazards = [a for a in in_lane if a.severity == "HIGH"]
    med_hazards = [a for a in in_lane if a.severity == "MEDIUM"]

    if high_hazards:
        top = max(high_hazards, key=lambda x: x.risk_score)
        alert_level = "HIGH"
        alert_text = f"HIGH  /  {top.class_name.upper()}"
        roi_color = (40, 40, 255)
    elif med_hazards:
        top = max(med_hazards, key=lambda x: x.risk_score)
        alert_level = "MEDIUM"
        alert_text = f"MEDIUM  /  {top.class_name.upper()}"
        roi_color = (0, 165, 255)
    else:
        alert_level = "LOW" if in_lane else "NONE"
        alert_text = "LOW SEVERITY" if in_lane else "NO IN-LANE DETECTIONS"
        roi_color = (60, 210, 100)

    # 1. Semi-transparent Lane ROI trapezoid
    if show_roi:
        overlay = annotated.copy()
        cv2.fillPoly(overlay, [roi_poly], roi_color)
        cv2.addWeighted(overlay, 0.14, annotated, 0.86, 0, annotated)
        cv2.polylines(annotated, [roi_poly], isClosed=True, color=roi_color, thickness=2)

    # Draw boxes first. Keep crowded labels from hiding higher-priority ones.
    for a in assessments:
        if a.in_lane or show_ignored:
            x1, y1, x2, y2 = a.bbox
            cv2.rectangle(annotated, (x1, y1), (x2, y2),
                          SEVERITY_COLORS[a.severity], 2 if a.in_lane else 1)

    font = cv2.FONT_HERSHEY_SIMPLEX
    ink = (35, 26, 17)
    banner_h = 50
    occupied = []
    for a in sorted(in_lane, key=lambda item: item.risk_score, reverse=True):
        x1, y1, x2, y2 = a.bbox
        tag = f"{a.class_name} {a.confidence:.0%}"
        width = cv2.getTextSize(tag, font, 0.46, 1)[0][0] + 14
        left = max(0, min(w - width, (x1 + x2 - width) // 2))
        right = left + width
        for top in (y1 - 23, y2 + 2):
            bottom = top + 21
            if top <= banner_h or bottom >= h or right > w:
                continue
            if any(left < r and right > l and top < b and bottom > t
                   for l, t, r, b in occupied):
                continue
            occupied.append((left, top, right, bottom))
            cv2.rectangle(annotated, (left, top), (right, bottom), ink, -1)
            cv2.rectangle(annotated, (left, top), (left + 3, bottom),
                          SEVERITY_COLORS[a.severity], -1)
            cv2.putText(annotated, tag, (left + 8, top + 15), font, 0.46,
                        (255, 255, 255), 1, cv2.LINE_AA)
            break

    # Separate status from telemetry on narrow frames.
    cv2.rectangle(annotated, (0, 0), (w, banner_h), ink, -1)
    cv2.rectangle(annotated, (0, 0), (5, banner_h), roi_color, -1)
    speed = f"  |  {fps:.1f} FPS" if fps > 0 else ""
    stats = f"{backend}{speed}  |  In lane: {len(in_lane)}"
    for label, baseline, scale, weight in [(alert_text, 21, 0.56, 2), (stats, 41, 0.43, 1)]:
        width = cv2.getTextSize(label, font, scale, weight)[0][0]
        scale *= min(1.0, max(1, w - 28) / width)
        cv2.putText(annotated, label, (14, baseline), font, scale,
                    (250, 245, 240), weight, cv2.LINE_AA)

    return annotated, alert_level


def process_image(
    input_path: str,
    output_path: str,
    model_path: str = "models/best.onnx",
    conf: float = 0.30,
    use_roi: bool = True,
) -> Dict:
    detector = RoadHazardDetector(model_path)
    roi_engine = LaneROISeverityEngine()

    frame = cv2.imread(input_path)
    if frame is None:
        raise RuntimeError(f"Could not read image: {input_path}")

    h, w = frame.shape[:2]
    t0 = time.perf_counter()
    raw_dets = detector.predict(frame, conf=conf)
    assessments, roi_poly = roi_engine.assess_detections(raw_dets, w, h, use_roi=use_roi)
    fps = 1.0 / max(1e-6, time.perf_counter() - t0)

    annotated, alert_level = draw_hud(frame, assessments, roi_poly, fps, detector.backend, show_roi=use_roi)
    cv2.imwrite(output_path, annotated)
    return {
        "alert_level": alert_level,
        "total_detections": len(assessments),
        "in_lane": sum(1 for a in assessments if a.in_lane),
        "output_path": output_path,
    }


def process_video(
    input_path: str,
    output_path: str,
    model_path: str = "models/best.onnx",
    conf: float = 0.30,
    use_roi: bool = True,
    classes: Optional[List[int]] = None,
    display: bool = False,
) -> Dict:
    detector = RoadHazardDetector(model_path)
    roi_engine = LaneROISeverityEngine()

    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {input_path}")

    fps_in = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    writer = cv2.VideoWriter(
        output_path,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps_in,
        (width, height),
    )

    frame_logs = []
    frame_idx = 0
    t_start = time.perf_counter()

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            t0 = time.perf_counter()
            raw_dets = detector.predict(frame, conf=conf, classes=classes)
            assessments, roi_poly = roi_engine.assess_detections(raw_dets, width, height, use_roi=use_roi)
            curr_fps = 1.0 / max(1e-6, time.perf_counter() - t0)

            annotated, alert_level = draw_hud(
                frame, assessments, roi_poly, curr_fps, detector.backend, show_roi=use_roi
            )
            writer.write(annotated)

            in_lane = [a for a in assessments if a.in_lane]
            frame_logs.append(
                {
                    "frame": frame_idx,
                    "time_sec": round(frame_idx / fps_in, 2),
                    "potholes": sum(1 for a in in_lane if a.class_name == "Pothole"),
                    "speed_breakers": sum(1 for a in in_lane if a.class_name == "Speed-breaker"),
                    "unpaved": sum(1 for a in in_lane if a.class_name == "Unpaved Road"),
                    "ignored_out_of_lane": sum(1 for a in assessments if not a.in_lane),
                    "alert_level": alert_level,
                    "fps": round(curr_fps, 1),
                }
            )

            if display:
                cv2.imshow("RoadGuard AI - Press Q to Quit", annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            frame_idx += 1
    finally:
        cap.release()
        writer.release()
        if display:
            cv2.destroyAllWindows()

    total_time = time.perf_counter() - t_start
    return {
        "frames_processed": frame_idx,
        "avg_fps": round(frame_idx / max(1e-6, total_time), 2),
        "output_path": output_path,
        "logs": frame_logs,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="RoadGuard AI Dashcam Processor")
    parser.add_argument("--source", required=True, help="Path to input video (.mp4) or image (.jpg/.png)")
    parser.add_argument("--output", default="assets/output_demo.mp4", help="Output file path")
    parser.add_argument("--model", default="models/best.onnx", help="Path to ONNX weights")
    parser.add_argument("--conf", type=float, default=0.30, help="Confidence threshold")
    parser.add_argument("--no-roi", action="store_true", help="Disable Lane ROI filtering")
    parser.add_argument("--show", action="store_true", help="Show live preview window (video only)")
    args = parser.parse_args()

    ext = Path(args.source).suffix.lower()
    if ext in {".jpg", ".jpeg", ".png", ".bmp"}:
        out = args.output if args.output != "assets/output_demo.mp4" else "assets/output_demo.jpg"
        res = process_image(args.source, out, args.model, args.conf, use_roi=not args.no_roi)
        print("Image processed:", res)
    else:
        res = process_video(args.source, args.output, args.model, args.conf, use_roi=not args.no_roi, display=args.show)
        print(f"Done! {res['frames_processed']} frames @ {res['avg_fps']} avg FPS -> {res['output_path']}")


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
        alert_text = f"DANGER: {top.class_name.upper()} AHEAD - SLOW DOWN"
        roi_color = (40, 40, 255)
        banner_bg = (30, 30, 185)
    elif med_hazards:
        top = max(med_hazards, key=lambda x: x.risk_score)
        alert_level = "MEDIUM"
        alert_text = f"CAUTION: {top.class_name.upper()} IN LANE"
        roi_color = (0, 165, 255)
        banner_bg = (20, 110, 200)
    else:
        alert_level = "CLEAR"
        alert_text = "ROADGUARD AI | LANE CLEAR"
        roi_color = (60, 210, 100)
        banner_bg = (24, 30, 38)

    # 1. Semi-transparent Lane ROI trapezoid
    if show_roi:
        overlay = annotated.copy()
        cv2.fillPoly(overlay, [roi_poly], roi_color)
        cv2.addWeighted(overlay, 0.14, annotated, 0.86, 0, annotated)
        cv2.polylines(annotated, [roi_poly], isClosed=True, color=roi_color, thickness=2)

    # 2. Hazard bounding boxes & severity labels
    for a in assessments:
        if not a.in_lane and not show_ignored:
            continue

        x1, y1, x2, y2 = a.bbox
        color = SEVERITY_COLORS[a.severity]
        thickness = 3 if a.severity == "HIGH" else (2 if a.in_lane else 1)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, thickness)

        tag = (
            f"{a.class_name} {a.confidence:.0%} [{a.severity}]"
            if a.in_lane
            else f"{a.class_name} (Out of Lane)"
        )
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 2)
        ty1 = max(th + 8, y1)
        cv2.rectangle(annotated, (x1, ty1 - th - 8), (x1 + tw + 8, ty1), color, -1)
        txt_color = (255, 255, 255) if a.severity != "LOW" else (20, 20, 20)
        cv2.putText(
            annotated, tag, (x1 + 4, ty1 - 5),
            cv2.FONT_HERSHEY_SIMPLEX, 0.52, txt_color, 2, cv2.LINE_AA
        )

    # 3. Top ADAS HUD Banner
    banner_h = 46
    hud_overlay = annotated.copy()
    cv2.rectangle(hud_overlay, (0, 0), (w, banner_h), banner_bg, -1)
    cv2.addWeighted(hud_overlay, 0.82, annotated, 0.18, 0, annotated)

    cv2.putText(
        annotated, alert_text, (16, 30),
        cv2.FONT_HERSHEY_SIMPLEX, 0.68, (255, 255, 255), 2, cv2.LINE_AA
    )

    stats = f"{backend} | {fps:.1f} FPS | In-Lane: {len(in_lane)}"
    (sw, _), _ = cv2.getTextSize(stats, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 2)
    cv2.putText(
        annotated, stats, (w - sw - 16, 30),
        cv2.FONT_HERSHEY_SIMPLEX, 0.52, (230, 230, 230), 2, cv2.LINE_AA
    )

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

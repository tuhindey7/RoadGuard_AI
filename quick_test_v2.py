import inspect
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from src.detector import RoadHazardDetector
from src.roi_severity import LaneROISeverityEngine
from src.video_processor import draw_hud


def load_detector(model_path: str) -> RoadHazardDetector:
    sess = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
    in_shape = sess.get_inputs()[0].shape
    imgsz = int(in_shape[2]) if isinstance(in_shape[2], int) else 640
    init_params = inspect.signature(RoadHazardDetector.__init__).parameters
    return RoadHazardDetector(model_path, imgsz=imgsz) if "imgsz" in init_params else RoadHazardDetector(model_path)


def run_predict(det: RoadHazardDetector, frame: np.ndarray, use_sahi: bool = True):
    params = inspect.signature(det.predict).parameters
    kwargs = {"conf": 0.25, "iou": 0.45}
    for k in ("class_thresholds", "class_conf", "per_class_conf"):
        if k in params:
            kwargs[k] = {0: 0.30, 1: 0.20, 2: 0.45}
            break
    for k in ("horizon_zoom", "use_sahi", "sahi", "use_horizon_zoom"):
        if k in params:
            kwargs[k] = use_sahi
            break
    return det.predict(frame, **kwargs)


def make_side_by_side(img_left: np.ndarray, img_right: np.ndarray, lbl_l: str, lbl_r: str) -> np.ndarray:
    h = max(img_left.shape[0], img_right.shape[0])
    pad_top = 36

    def add_header(img, text, color):
        canvas = np.full((h + pad_top, img.shape[1], 3), (20, 24, 30), dtype=np.uint8)
        canvas[pad_top : pad_top + img.shape[0], :] = img
        cv2.putText(canvas, text, (14, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.70, color, 2, cv2.LINE_AA)
        return canvas

    divider = np.full((h + pad_top, 6, 3), (70, 70, 70), dtype=np.uint8)
    return np.hstack([add_header(img_left, lbl_l, (180, 180, 255)), divider, add_header(img_right, lbl_r, (120, 255, 160))])


def main():
    assets_dir = Path("assets")
    test_dir = assets_dir / "test_images"
    v1 = load_detector("models/best.onnx")
    v2 = load_detector("models/best_v2.onnx")
    roi_engine = LaneROISeverityEngine()

    # 1. Quick 720p CPU speed comparison (single-pass vs SAHI)
    print("=== 1. PREDICTION SPEED (720p, 10 standard / 5 tiled runs) ===")
    dummy = np.random.randint(0, 255, (720, 1280, 3), dtype=np.uint8)
    for tag, det in [("v1 (YOLO11n 640px)", v1), ("v2 (YOLO11s 768px)", v2)]:
        run_predict(det, dummy, use_sahi=False)  # warmup
        t0 = time.perf_counter()
        for _ in range(10):
            run_predict(det, dummy, use_sahi=False)
        ms_std = ((time.perf_counter() - t0) / 10) * 1000
        t1 = time.perf_counter()
        for _ in range(5):
            run_predict(det, dummy, use_sahi=True)
        ms_sahi = ((time.perf_counter() - t1) / 5) * 1000
        print(f"  {tag:20s} | {det.provider} | Standard: {ms_std:6.1f} ms ({1000/ms_std:4.1f} FPS) | +SAHI: {ms_sahi:6.1f} ms ({1000/ms_sahi:4.1f} FPS)")

    # 2. Image comparison
    exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
    test_images = sorted(p for p in test_dir.glob("*") if p.suffix.lower() in exts)
    if not test_images:
        print("\nNo images in assets\\test_images\\. Copy 1-2 Indian pothole photos there and re-run!")
        return

    print(f"\n=== 2. SIDE-BY-SIDE DETECTION TEST ({len(test_images)} images) ===")
    best_demo_img, best_demo_score, best_demo_name = None, (-1, -1.0), ""

    for img_path in test_images:
        frame = cv2.imread(str(img_path))
        if frame is None:
            continue
        h, w = frame.shape[:2]
        print(f"\nImage: {img_path.name} ({w}x{h})")

        results_hud = {}
        for tag, det in [("v1", v1), ("v2", v2)]:
            t0 = time.perf_counter()
            dets = run_predict(det, frame, use_sahi=True)
            ms = (time.perf_counter() - t0) * 1000.0
            fps = 1000.0 / max(1e-3, ms)

            assessments, poly = roi_engine.assess_detections(dets, w, h, use_roi=True)
            hud_label = f"{det.backend} + SAHI"
            annotated, alert = draw_hud(frame, assessments, poly, fps, hud_label, show_roi=True, show_ignored=True)
            results_hud[tag] = annotated

            potholes = [d for d in dets if d["class_name"] == "Pothole"]
            in_lane = [a for a in assessments if a.in_lane]
            peak = max((d["confidence"] for d in potholes), default=0.0)
            print(f"  [{tag}] Total: {len(dets):2d} | Potholes: {len(potholes):2d} (peak {peak:5.1%}) | In-Lane: {len(in_lane):2d} | Alert: {alert:6s} | {ms:6.1f} ms")
            for d in dets[:6]:
                print(f"       -> {d['class_name']:13s} conf={d['confidence']:.1%} bbox={d['bbox']}")

            if tag == "v2" and (len(potholes), peak) > best_demo_score:
                best_demo_score = (len(potholes), peak)
                best_demo_img = annotated
                best_demo_name = img_path.name

        comp_path = assets_dir / f"compare_{img_path.stem[:28]}.jpg"
        cv2.imwrite(str(comp_path), make_side_by_side(results_hud["v1"], results_hud["v2"], "MODEL v1 (YOLO11n 640px)", "MODEL v2 (YOLO11s 768px)"))
        print(f"  Saved collage -> {comp_path}")

    if best_demo_img is not None:
        cv2.imwrite(str(assets_dir / "demo_hud.jpg"), best_demo_img)
        print(f"\nSaved best v2 HUD ({best_demo_name}) -> assets\\demo_hud.jpg")


if __name__ == "__main__":
    main()


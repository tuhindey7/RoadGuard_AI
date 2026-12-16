import sys
import cv2
import numpy as np
from src.detector import RoadHazardDetector, CLASS_NAMES


def inspect_image(img_path: str, model_path: str = "models/best.onnx"):
    det = RoadHazardDetector(model_path)

    # 1. Verify ONNX input/output contract
    in_meta = det.session.get_inputs()[0]
    out_meta = det.session.get_outputs()[0]
    print("=== 1. ONNX MODEL CONTRACT ===")
    print(f"Input:  {in_meta.name} | shape={in_meta.shape} | type={in_meta.type}")
    print(f"Output: {out_meta.name} | shape={out_meta.shape} | type={out_meta.type}")

    # 2. Verify image decoding
    frame = cv2.imread(img_path)
    if frame is None:
        raise FileNotFoundError(f"OpenCV could not read image: {img_path}")
    h, w = frame.shape[:2]
    print(f"\n=== 2. IMAGE CHECK ===")
    print(f"Loaded: {img_path} | Size: {w}x{h}")

    # 3. Inspect raw ONNX output (pre-threshold, pre-NMS)
    padded, r, dw, dh = det._letterbox(frame)
    rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
    blob_rgb = np.expand_dims(np.transpose(rgb, (2, 0, 1)).astype(np.float32) / 255.0, 0)
    blob_bgr = np.expand_dims(np.transpose(padded, (2, 0, 1)).astype(np.float32) / 255.0, 0)

    raw_rgb = np.squeeze(det.session.run(None, {det.input_name: blob_rgb})[0], axis=0)
    raw_bgr = np.squeeze(det.session.run(None, {det.input_name: blob_bgr})[0], axis=0)
    if raw_rgb.shape[0] < raw_rgb.shape[1]:
        raw_rgb = raw_rgb.T
        raw_bgr = raw_bgr.T

    boxes = raw_rgb[:, :4]
    scores = raw_rgb[:, 4:]
    scores_bgr = raw_bgr[:, 4:]

    print("\n=== 3. RAW TENSOR SANITY CHECKS ===")
    print(f"Box xywh range:   min={boxes.min():.2f}, max={boxes.max():.2f}  (Expected: ~0 to 640)")
    print(f"Class score range: min={scores.min():.4f}, max={scores.max():.4f}  (Expected: 0.0 to 1.0)")

    print("\n=== 4. PEAK RAW CONFIDENCE PER CLASS (BEFORE NMS) ===")
    for cid, name in CLASS_NAMES.items():
        top_rgb = float(scores[:, cid].max())
        top_bgr = float(scores_bgr[:, cid].max())
        above_10 = int((scores[:, cid] >= 0.10).sum())
        print(f"  [{cid}] {name:14s} | Peak RGB: {top_rgb:.4f} | Peak BGR: {top_bgr:.4f} | Anchors >= 0.10: {above_10}")

    # 5. Top-5 raw anchor candidates mapped back to original frame
    best_cids = np.argmax(scores, axis=1)
    best_confs = scores[np.arange(len(scores)), best_cids]
    top_idx = np.argsort(best_confs)[::-1][:5]

    print("\n=== 5. TOP-5 RAW CANDIDATES (UNPADDED TO ORIGINAL IMAGE) ===")
    for rank, i in enumerate(top_idx, 1):
        cx, cy, bw, bh = boxes[i]
        x1 = int(np.clip((cx - bw / 2.0 - dw) / r, 0, w))
        y1 = int(np.clip((cy - bh / 2.0 - dh) / r, 0, h))
        x2 = int(np.clip((cx + bw / 2.0 - dw) / r, 0, w))
        y2 = int(np.clip((cy + bh / 2.0 - dh) / r, 0, h))
        cname = CLASS_NAMES[int(best_cids[i])]
        print(f"  #{rank}: {cname:14s} conf={best_confs[i]:.4f} | bbox=({x1}, {y1}, {x2}, {y2})")

    # 6. End-to-end src/detector.py predict() check at very low threshold
    final_dets = det.predict(frame, conf=0.05, iou=0.45)
    print(f"\n=== 6. END-TO-END detector.predict(conf=0.05) ===")
    print(f"Detections surviving NMS: {len(final_dets)}")
    for d in final_dets[:5]:
        print(f"  {d['class_name']:14s} conf={d['confidence']:.4f} | bbox={d['bbox']}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print('Usage: python debug_detector.py "path\\to\\road_image.webp"')
        sys.exit(1)
    inspect_image(sys.argv[1])

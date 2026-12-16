import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.detector import CLASS_NAMES, RoadHazardDetector
from src.roi_severity import LaneROISeverityEngine
from src.video_processor import draw_hud

st.set_page_config(page_title="RoadGuard AI — Indian Road Hazard ADAS", page_icon="🛣️", layout="wide")


def discover_models() -> Dict[str, str]:
    files = sorted(Path("models").glob("*.onnx"), key=lambda p: (0 if "v2" in p.name.lower() else 1, p.name))
    return {
        (f"Model v2 — YOLO11s 768px ({p.name})" if "v2" in p.name.lower() else f"Model v1 — YOLO11n 640px ({p.name})"): str(p)
        for p in files
    }


@st.cache_resource(show_spinner="Loading ONNX model...")
def load_detector(model_path: str, prefer_gpu: bool = True) -> RoadHazardDetector:
    return RoadHazardDetector(model_path=model_path, prefer_gpu=prefer_gpu)


def find_sample_images() -> List[Path]:
    exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
    out: List[Path] = []
    for folder in (Path("assets/test_images"), Path("assets")):
        if folder.exists():
            out.extend(p for p in sorted(folder.glob("*")) if p.suffix.lower() in exts and not p.name.startswith(("compare_", "demo_hud", "output_")))
    return out


def render_image_mode(detector, roi_engine, conf, iou, selected_ids, class_thresholds, use_sahi, use_roi, show_ignored):
    samples = find_sample_images()
    c_up, c_btn = st.columns([3, 1])
    with c_up:
        uploaded = st.file_uploader("Upload an Indian road image (.jpg, .jpeg, .png, .webp)", type=["jpg", "jpeg", "png", "webp", "jfif", "bmp"])
    with c_btn:
        if samples:
            st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
            if st.button("🛣️ Try Sample Road Photo", use_container_width=True):
                st.session_state["use_sample_img"] = True
            if uploaded is not None:
                st.session_state["use_sample_img"] = False

    frame, img_name = None, "sample.jpg"
    if uploaded is not None:
        frame = cv2.imdecode(np.frombuffer(uploaded.read(), dtype=np.uint8), cv2.IMREAD_COLOR)
        img_name = uploaded.name
    elif samples and st.session_state.get("use_sample_img", False):
        frame = cv2.imread(str(samples[0]))
        img_name = samples[0].name
    else:
        st.info("Upload an Indian road photo above or click **Try Sample Road Photo** to test live ADAS detection.")
        return

    if frame is None:
        st.error("Could not decode the selected image.")
        return

    h, w = frame.shape[:2]
    t0 = time.perf_counter()
    raw_dets = detector.predict(frame, conf=conf, iou=iou, classes=selected_ids, class_thresholds=class_thresholds, horizon_zoom=use_sahi)
    assessments, roi_poly = roi_engine.assess_detections(raw_dets, w, h, use_roi=use_roi)
    ms = (time.perf_counter() - t0) * 1000.0
    fps = 1000.0 / max(1e-3, ms)
    hud_backend = f"{detector.backend} + SAHI" if use_sahi else detector.backend
    annotated, alert = draw_hud(frame, assessments, roi_poly, fps, hud_backend, show_roi=use_roi, show_ignored=show_ignored)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("In-Lane Hazards", sum(1 for a in assessments if a.in_lane))
    c2.metric("Out-of-Lane Ignored", sum(1 for a in assessments if not a.in_lane))
    c3.metric("Driver Alert Status", alert)
    c4.metric("Detection + scoring", f"{fps:.1f} FPS", f"{ms:.1f} ms")

    st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), use_container_width=True)
    ok, enc = cv2.imencode(".jpg", annotated)
    if ok:
        st.download_button("⬇️ Download Annotated Image (.jpg)", enc.tobytes(), f"roadguard_{Path(img_name).stem}.jpg", "image/jpeg")

    if assessments:
        st.subheader("Detection Log")
        st.dataframe(pd.DataFrame([{"Hazard": a.class_name, "Confidence": f"{a.confidence:.1%}", "In Lane": "Yes" if a.in_lane else "No", "Severity": a.severity, "Risk": a.risk_score, "BBox": str(a.bbox)} for a in assessments]), use_container_width=True, hide_index=True)


def render_video_mode(detector, roi_engine, conf, iou, selected_ids, class_thresholds, use_sahi, use_roi, show_ignored, frame_skip):
    uploaded = st.file_uploader("Upload an Indian dashcam video (.mp4, .avi, .mov)", type=["mp4", "avi", "mov"])
    if uploaded is None:
        st.info("Upload a dashcam clip to stream live ADAS detection and export telemetry.")
        return
    if not st.button("▶️ Start Dashcam Scan", type="primary"):
        return

    with tempfile.TemporaryDirectory(prefix="roadguard-") as folder:
        source = Path(folder) / ("input" + Path(uploaded.name).suffix)
        source.write_bytes(uploaded.getbuffer())
        in_path = str(source)
        out_path = str(Path(folder) / "annotated.mp4")
        cap = cv2.VideoCapture(in_path)
        fps_in = cap.get(cv2.CAP_PROP_FPS) or 30.0
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
        writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps_in / max(1, frame_skip), (w, h))
        slot, prog, logs, idx = st.empty(), st.progress(0.0), [], 0

        elapsed = 0.0
        try:
            if not cap.isOpened() or not writer.isOpened():
                st.error("Could not open the input video or output codec. Try a different MP4 file.")
                return
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if idx % frame_skip == 0:
                    t0 = time.perf_counter()
                    dets = detector.predict(frame, conf=conf, iou=iou, classes=selected_ids, class_thresholds=class_thresholds, horizon_zoom=use_sahi)
                    assessments, poly = roi_engine.assess_detections(dets, w, h, use_roi=use_roi)
                    duration = max(1e-6, time.perf_counter() - t0)
                    elapsed += duration
                    cfps = 1.0 / duration
                    hud_backend = f"{detector.backend} + SAHI" if use_sahi else detector.backend
                    ann, alert = draw_hud(frame, assessments, poly, cfps, hud_backend, show_roi=use_roi, show_ignored=show_ignored)
                    writer.write(ann)
                    slot.image(cv2.cvtColor(ann, cv2.COLOR_BGR2RGB), use_container_width=True)
                    in_l = [a for a in assessments if a.in_lane]
                    logs.append({"frame": idx, "time_sec": round(idx / fps_in, 2), "Pothole": sum(a.class_name == "Pothole" for a in in_l), "Speed-breaker": sum(a.class_name == "Speed-breaker" for a in in_l), "Unpaved Road": sum(a.class_name == "Unpaved Road" for a in in_l), "Ignored": sum(not a.in_lane for a in assessments), "alert": alert, "fps": round(cfps, 1)})
                idx += 1
                prog.progress(min(1.0, idx / total))
        finally:
            cap.release()
            writer.release()

        if logs:
            df = pd.DataFrame(logs)
            st.success(f"Processed {len(logs)} frames ({len(logs) / elapsed:.1f} FPS for detection and scoring).")
            st.plotly_chart(px.area(df, x="time_sec", y=["Pothole", "Speed-breaker", "Unpaved Road"], title="In-Lane Hazards Over Time"), use_container_width=True)
            d1, d2 = st.columns(2)
            with open(out_path, "rb") as f:
                d1.download_button("⬇️ Download Annotated Video (.mp4)", f.read(), "roadguard_demo.mp4", "video/mp4")
            d2.download_button("⬇️ Download Telemetry (.csv)", df.to_csv(index=False), "roadguard_telemetry.csv", "text/csv")
        else:
            st.warning("No frames could be decoded.")


def render_webcam_mode(detector, roi_engine, conf, iou, selected_ids, class_thresholds, use_sahi, use_roi, show_ignored):
    run_cam = st.toggle("Enable Live Webcam Feed (Local Only)", value=False)
    slot = st.empty()
    if not run_cam:
        return
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        st.error("Could not access webcam (camera index 0).")
        return
    try:
        while run_cam:
            ok, frame = cap.read()
            if not ok:
                break
            h, w = frame.shape[:2]
            t0 = time.perf_counter()
            dets = detector.predict(frame, conf=conf, iou=iou, classes=selected_ids, class_thresholds=class_thresholds, horizon_zoom=use_sahi)
            assessments, poly = roi_engine.assess_detections(dets, w, h, use_roi=use_roi)
            ann, _ = draw_hud(frame, assessments, poly, 1.0 / max(1e-6, time.perf_counter() - t0), detector.backend, show_roi=use_roi, show_ignored=show_ignored)
            slot.image(cv2.cvtColor(ann, cv2.COLOR_BGR2RGB), use_container_width=True)
    finally:
        cap.release()


def render_metrics_tab(active_backend: str):
    st.subheader("Model evaluation")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("v2 Merged Test mAP@50", "83.1%", "401 imgs / 725 potholes")
    m2.metric("v2 pothole recall", "56.1%", "78.1% precision", delta_color="off")
    m3.metric("v2 GTX 1650 Speed (720p)", "29.5 FPS", "6.4× vs CPU (4.6 FPS)")
    m4.metric("Active Backend", active_backend.split(" ")[0], active_backend)

    st.markdown("### 1. One road scene, two models")
    collages = sorted(Path("assets").glob("compare_*.jpg"))
    for cp in collages:
        st.image(str(cp), caption="Left: v1. Right: v2. Only in-lane predictions are shown. The scene has no reference count for measuring recall.", use_container_width=True)

    st.markdown("### 2. Reported test results and 720p prediction throughput")
    st.caption("Each model used a different test set. FPS measures prediction on a fixed frame, excluding dashboard rendering. Tiled mode adds two crops.")
    comp_df = pd.DataFrame([
        {"Model": "v1 (YOLO11n 640px)", "Dataset": "1 dataset (4,462 imgs)", "Size": "10.2 MB", "Unseen Test mAP@50": "86.7% (Indian-only)", "CPU (single / tiled)": "17.5 / 6.3 FPS", "GTX 1650 (single / tiled)": "30.4 / 15.6 FPS"},
        {"Model": "v2 (YOLO11s 768px)", "Dataset": "3 merged (7,969 imgs)", "Size": "36.2 MB", "Unseen Test mAP@50": "83.1% Merged | 80.8% Indian", "CPU (single / tiled)": "4.6 / 1.6 FPS", "GTX 1650 (single / tiled)": "29.5 / 10.1 FPS"},
    ])
    st.dataframe(comp_df, use_container_width=True, hide_index=True)

    st.markdown("### 3. Per-Class Unseen Test Set Breakdown")
    t1, t2 = st.columns(2)
    v2_df = pd.DataFrame([
        {"Class": "Speed-breaker", "Instances": 70, "P (%)": 88.8, "R (%)": 90.8, "mAP@50": 93.4, "mAP@50-95": 53.3},
        {"Class": "Pothole", "Instances": 725, "P (%)": 78.1, "R (%)": 56.1, "mAP@50": 69.1, "mAP@50-95": 40.6},
        {"Class": "Unpaved Road", "Instances": 86, "P (%)": 86.4, "R (%)": 75.6, "mAP@50": 86.9, "mAP@50-95": 58.3},
        {"Class": "All Classes", "Instances": 881, "P (%)": 84.4, "R (%)": 74.2, "mAP@50": 83.1, "mAP@50-95": 50.7},
    ])
    v1_df = pd.DataFrame([
        {"Class": "Speed-breaker", "Instances": 74, "P (%)": 92.8, "R (%)": 95.9, "mAP@50": 97.8, "mAP@50-95": 57.6},
        {"Class": "Pothole", "Instances": 125, "P (%)": 86.3, "R (%)": 60.7, "mAP@50": 71.7, "mAP@50-95": 39.4},
        {"Class": "Unpaved Road", "Instances": 97, "P (%)": 90.7, "R (%)": 80.5, "mAP@50": 90.6, "mAP@50-95": 60.4},
        {"Class": "All Classes", "Instances": 296, "P (%)": 89.95, "R (%)": 79.04, "mAP@50": 86.71, "mAP@50-95": 52.47},
    ])
    with t1:
        st.markdown("**Model v2 — Unseen Merged Test (401 imgs, 3 Domains)**")
        st.dataframe(v2_df, use_container_width=True, hide_index=True)
    with t2:
        st.markdown("**Model v1 — Unseen Indian-Only Test (224 imgs, 1 Domain)**")
        st.dataframe(v1_df, use_container_width=True, hide_index=True)

    st.markdown("#### Where does v2 miss hazards?")
    st.write("Potholes account for 725 of 881 annotations, yet have the lowest recall. "
             "The overall mAP gives each class equal weight.")
    fig = go.Figure()
    for label, column in [("Precision", "P (%)"), ("Recall", "R (%)")]:
        values = v2_df[column].iloc[:3]
        fig.add_bar(name=label, x=v2_df["Class"].iloc[:3], y=values,
                    text=values, texttemplate="%{text:.1f}%", textposition="auto")
    fig.update_layout(barmode="group", title="v2 on the merged test set",
                      yaxis_title="Score (%)", yaxis_range=[0, 100], height=380)
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("### 4. Training & Validation Curves")
    choice = st.radio("Curve Set", ["Model v2 (YOLO11s 768px)", "Model v1 (YOLO11n 640px)"], horizontal=True)
    mdir = Path("metrics/v2") if "v2" in choice else Path("metrics")
    specs = [("results.png", "Training Curves"), ("confusion_matrix_normalized.png", "Normalized Confusion Matrix"), ("BoxPR_curve.png", "Precision-Recall Curve"), ("BoxF1_curve.png", "F1-Confidence Curve")]
    avail = [(mdir / fn, lbl) for fn, lbl in specs if (mdir / fn).exists()]
    if avail:
        cols = st.columns(2)
        for i, (p, lbl) in enumerate(avail):
            with cols[i % 2]:
                st.image(str(p), caption=lbl, use_container_width=True)
    else:
        st.info(f"No curve PNGs found in `{mdir}` yet.")


def render_architecture_tab():
    st.subheader("End-to-End ADAS Computer Vision Architecture")
    st.markdown("""
    1. **Multi-Domain Data Pipeline (v2):** Merged **Indian Roads**, **Wet/Dry Potholes**, and **RDD2022 India D40** (**7,969 images**, **13,983 pothole boxes** — 6.6× more pothole data) with reported `80/15/5` splits.
    2. **PyTorch-Free ONNX Engine (`src/detector.py`):** Runs `10.2 MB` (v1) and `36.2 MB` (v2) ONNX graphs with automatic **CUDA / DirectML (GTX 1650) → CPU** hardware routing, auto resolution detection (`640/768px`), and class-aware NMS.
    3. **Horizon-Zoom Tiling (Mini-SAHI):** Scans two overlapping mid-road horizon crops alongside the full frame to detect distant small potholes.
    4. **Ground-Contact Lane ROI & Severity (`src/roi_severity.py`):** Tests each hazard's road-contact point `(cx, y2)` inside a tunable trapezoidal driving corridor and scores risk from bumper proximity (`60%`), apparent area (`40%`), and class weights.
    """)


def main():
    st.title("RoadGuard AI · Indian road hazard detection")
    st.caption("Explore potholes, speed-breakers and unpaved roads. Research demo only. Do not use for driving decisions.")

    models = discover_models()
    if not models:
        st.error("No `.onnx` weights found in `models/`.")
        return

    with st.sidebar:
        st.header("⚙️ ADAS Controls")
        sel_label = st.selectbox("Active Model", list(models.keys()), index=0)
        prefer_gpu = st.toggle("Hardware Acceleration (GPU if available)", value=True)
        detector = load_detector(models[sel_label], prefer_gpu=prefer_gpu)
        st.caption(f"⚡ Active Backend: **{detector.backend}**")

        mode = st.radio("Input Mode", ["Image Analysis", "Dashcam Video", "Live Webcam"])
        use_sahi = st.toggle("Horizon zoom (two extra crops)", value=(mode == "Image Analysis"))
        overrides = st.toggle("Use per-class thresholds", value=True)
        conf = st.slider("Global confidence", 0.10, 0.80, 0.25, 0.05, disabled=overrides)
        iou = st.slider("NMS IoU", 0.20, 0.80, 0.45, 0.05)

        class_thresholds = None
        if overrides:
            p_conf = st.slider("Pothole", 0.10, 0.80, 0.20, 0.05)
            s_conf = st.slider("Speed-breaker", 0.10, 0.80, 0.30, 0.05)
            u_conf = st.slider("Unpaved Road", 0.10, 0.80, 0.45, 0.05)
            class_thresholds = {0: s_conf, 1: p_conf, 2: u_conf}

        sel_names = st.multiselect("Active Hazard Classes", list(CLASS_NAMES.values()), default=list(CLASS_NAMES.values()))
        name_to_id = {v: k for k, v in CLASS_NAMES.items()}
        selected_ids = [name_to_id[n] for n in sel_names]

        with st.expander("Lane ROI Geometry"):
            use_roi = st.toggle("Enable Driving-Lane ROI", value=True)
            show_ignored = st.toggle("Show Out-of-Lane (Gray)", value=False)
            top_w = st.slider("Horizon Width", 0.10, 0.60, 0.28, 0.02)
            bot_w = st.slider("Bumper Width", 0.40, 1.00, 0.86, 0.02)
            horizon = st.slider("Horizon Height", 0.30, 0.75, 0.54, 0.02)

        frame_skip = st.slider("Process Every Nth Frame", 1, 5, 2) if mode == "Dashcam Video" else 2

    roi_engine = LaneROISeverityEngine(top_width_ratio=top_w, bottom_width_ratio=bot_w, horizon_ratio=horizon)
    tab_live, tab_metrics, tab_arch = st.tabs(["🚘 Live ADAS Inspector", "📊 Model Evaluation & Benchmarks", "🏗️ System Architecture"])

    with tab_live:
        if mode == "Image Analysis":
            render_image_mode(detector, roi_engine, conf, iou, selected_ids, class_thresholds, use_sahi, use_roi, show_ignored)
        elif mode == "Dashcam Video":
            render_video_mode(detector, roi_engine, conf, iou, selected_ids, class_thresholds, use_sahi, use_roi, show_ignored, frame_skip)
        else:
            render_webcam_mode(detector, roi_engine, conf, iou, selected_ids, class_thresholds, use_sahi, use_roi, show_ignored)
    with tab_metrics:
        render_metrics_tab(detector.backend)
    with tab_arch:
        render_architecture_tab()


if __name__ == "__main__":
    main()


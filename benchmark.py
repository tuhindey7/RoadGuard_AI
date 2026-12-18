import time
import numpy as np
from src.detector import RoadHazardDetector
from src.roi_severity import LaneROISeverityEngine
from src.video_processor import draw_hud


def run_benchmark(runs: int = 50):
    detector = RoadHazardDetector("models/best.onnx")
    roi_engine = LaneROISeverityEngine()
    dummy_frame = np.random.randint(0, 255, (720, 1280, 3), dtype=np.uint8)

    # Warmup
    for _ in range(5):
        detector.predict(dummy_frame)

    # 1. Pure ONNX inference speed
    t0 = time.perf_counter()
    for _ in range(runs):
        detector.predict(dummy_frame)
    inf_elapsed = time.perf_counter() - t0
    inf_ms = (inf_elapsed / runs) * 1000
    inf_fps = runs / inf_elapsed

    # 2. Full ADAS pipeline speed (ONNX + Lane ROI + Severity + HUD Rendering)
    t1 = time.perf_counter()
    for _ in range(runs):
        dets = detector.predict(dummy_frame)
        assessments, poly = roi_engine.assess_detections(dets, 1280, 720)
        draw_hud(dummy_frame, assessments, poly, inf_fps, detector.backend)
    full_elapsed = time.perf_counter() - t1
    full_ms = (full_elapsed / runs) * 1000
    full_fps = runs / full_elapsed

    print("=== RoadGuard AI CPU Benchmark (720p Dashcam Frame) ===")
    print(f"Pure ONNX Inference:  {inf_ms:6.2f} ms/frame | {inf_fps:5.1f} FPS")
    print(f"Full ADAS Pipeline:   {full_ms:6.2f} ms/frame | {full_fps:5.1f} FPS")


if __name__ == "__main__":
    # The existing Community Cloud deployment launches this file.
    # Only run timing loops when invoked as a command-line script.
    import sys

    in_streamlit = False
    if "streamlit" in sys.modules:
        from streamlit.runtime.scriptrunner import get_script_run_ctx
        in_streamlit = get_script_run_ctx(suppress_warning=True) is not None

    if in_streamlit:
        from pathlib import Path
        from runpy import run_path

        run_path(str(Path(__file__).with_name("app.py")), run_name="__main__")
    else:
        run_benchmark()

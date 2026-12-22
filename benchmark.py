"""Time the deployed pipeline on the bundled road photo when run from the terminal."""


def run_benchmark(runs: int = 10):
    import time

    import cv2

    from src.pipeline import SAMPLE, RoadGuard

    engine = RoadGuard()
    frame = cv2.imread(str(SAMPLE))
    if not engine.analyze(frame).road:
        raise RuntimeError("The sample did not pass the road check.")
    start = time.perf_counter()
    for _ in range(runs):
        engine.analyze(frame)
    elapsed = time.perf_counter() - start
    print(
        engine.model.path.name,
        engine.detector.backend,
        f"road check + detection + drawing, {frame.shape[1]}x{frame.shape[0]}",
    )
    print(f"{1000 * elapsed / runs:.1f} ms per frame, {runs / elapsed:.2f} FPS")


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

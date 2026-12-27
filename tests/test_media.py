import csv
import subprocess
from io import StringIO
from pathlib import Path
from types import SimpleNamespace

import cv2
import imageio_ffmpeg
import numpy as np
import pytest

from src.models import selected_model
from src.pipeline import SAMPLE, Analysis, Pothole, RoadGuard
from src.video_processor import NotRoad, process_video


def make_clip(path, values):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 5, (320, 180))
    assert writer.isOpened()
    for value in values:
        writer.write(np.full((180, 320, 3), value, np.uint8))
    writer.release()
    return path


def analyze(frame, calibration):
    # Fixture isolates decoder, per-frame gating and audio export from ONNX.
    road = frame.mean() > 20
    holes = [Pothole((110, 80, 150, 120), "moderate", meters=15)] if frame.mean() > 100 else []
    return Analysis(road, holes, frame)


@pytest.mark.parametrize("values", [[0, 0, 0], [125, 125, 0, 125], [125, 125, 0]])
def test_reject_whole_video_if_any_frame_not_road(tmp_path, values):
    with pytest.raises(NotRoad, match="not a picture or video of a road"):
        process_video(make_clip(tmp_path / "mix.avi", values), SimpleNamespace(analyze=analyze))


@pytest.mark.parametrize("value,voice,spoken", [(125, True, 1), (125, False, 0), (50, True, 0)])
def test_h264_output_and_audio(tmp_path, value, voice, spoken):
    result = process_video(
        make_clip(tmp_path / "clip.avi", [value] * 3), SimpleNamespace(analyze=analyze), voice=voice
    )
    assert result.frames == 3 and result.warnings == spoken
    assert result.with_potholes == (3 if value == 125 else 0)
    assert "confidence" not in result.log and "%" not in result.log
    out = tmp_path / "out.mp4"
    out.write_bytes(result.video)
    probe = subprocess.run(
        [imageio_ffmpeg.get_ffmpeg_exe(), "-i", str(out), "-f", "null", "-"],
        check=True,
        capture_output=True,
        text=True,
    ).stderr
    assert "Video: h264" in probe
    assert ("Audio: aac" in probe) == bool(spoken)


def test_refuse_fake_video(tmp_path):
    fake = tmp_path / "bad.mp4"
    fake.write_text("#EXTM3U")
    with pytest.raises(ValueError, match="readable"):
        process_video(fake, None)


def test_real_detector_on_repeated_sample_frames(tmp_path):
    # A stationary fixture checks the actual ONNX-to-warning path, not accuracy on a drive.
    source = tmp_path / "sample.avi"
    sample = cv2.imread(str(SAMPLE))
    h, w = sample.shape[:2]
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"MJPG"), 5, (w, h))
    assert writer.isOpened()
    for _ in range(3):
        writer.write(sample)
    writer.release()
    engine = RoadGuard(prefer_gpu=False)
    result = process_video(source, engine, voice=True)
    assert result.frames == result.with_potholes == 3
    assert result.warnings == 1
    assert "pavement" not in vars(engine)  # The photo classifier stays unloaded.
    rows = list(csv.DictReader(StringIO(result.log)))
    assert {row["frame"] for row in rows} == {"0", "1", "2"}
    assert all(not row["lane"] and not row["estimated_m"] for row in rows)
    assert all(int(r["right"]) - int(r["left"]) == int(r["bottom"]) - int(r["top"]) for r in rows)


def test_deployed_entrypoint():
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(
        str(Path(__file__).parents[1] / "benchmark.py"), default_timeout=90
    ).run()
    assert not app.exception and not app.error
    assert app.button[0].label == "Try Sample Road Photo"
    assert app.toggle[0].value is selected_model().photo_zoom
    app.button[0].click().run()
    assert not app.exception and not app.error
    assert any("Photo analysis" in h.value for h in app.subheader)
    assert app.session_state["report_model"] == selected_model().label
    assert app.session_state["report"]["holes"]
    report = app.session_state["report"]
    # The demo has no annotated count or guaranteed severity mix. The viewer
    # should expose exactly the levels the selected model predicted.
    counts = {
        level: sum(h.severity == level.lower() for h in report["holes"])
        for level in ("Hazardous", "Moderate", "Minor")
    }
    views = report["viewer"]["views"]
    assert list(views) == ["All", *(k for k, n in counts.items() if n), "Original"]
    assert len(views["All"]["marks"]) == sum(counts.values()) == len(report["holes"])
    assert not views["Original"]["marks"]
    for level, count in counts.items():
        if count:
            assert len(views[level]["marks"]) == count
    assert len(app.segmented_control) == 1  # Severity filters never trigger a Python rerun.
    assert "Calibrate" not in str(app.segmented_control[0].options)
    assert "Snapshot" not in str(app.segmented_control[0].options)
    assert "Distance is off" not in str(app.caption)
    assert "show_level" not in app.session_state
    app.button(key="again").click().run()
    assert "report" not in app.session_state and not app.exception
    assert "report_model" not in app.session_state


def test_open_photo_survives_viewer_upgrade():
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(Path(__file__).parents[1] / "benchmark.py"), default_timeout=60)
    hole = Pothole((60, 120, 85, 145), "minor")
    app.session_state["report"] = {
        "source": SAMPLE.read_bytes(),
        "holes": [hole],
        "sample": True,
        "mismatch": False,
    }
    app.run()
    assert not app.exception and not app.error
    report = app.session_state["report"]
    assert report["holes"] == [hole] and "source" not in report
    assert list(report["viewer"]["views"]) == ["All", "Minor", "Original"]
    app.button(key="again").click().run()
    assert "report" not in app.session_state

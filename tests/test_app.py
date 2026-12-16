"""Check the Streamlit sample flow with the default model."""

from streamlit.testing.v1 import AppTest


def test_sample_and_threshold_controls():
    app = AppTest.from_file("../app.py", default_timeout=60).run()
    assert not app.exception
    assert app.slider[0].disabled
    app.button[0].click().run()
    assert not app.exception
    assert any(metric.label == "Detection + scoring" for metric in app.metric)
    override = next(t for t in app.toggle if t.label == "Use per-class thresholds")
    override.set_value(False).run()
    assert not app.exception
    assert not app.slider[0].disabled


def test_video_export_and_cleanup(tmp_path, monkeypatch):
    from unittest.mock import Mock
    import cv2
    import numpy as np
    import app

    source = tmp_path / "sample.mp4"
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"mp4v"), 25, (640, 360))
    assert writer.isOpened()
    for _ in range(3):
        writer.write(np.zeros((360, 640, 3), np.uint8))
    writer.release()
    ui = Mock()
    ui.file_uploader.return_value = Mock(getbuffer=source.read_bytes)
    ui.file_uploader.return_value.name = source.name
    video, csv = Mock(), Mock()
    ui.columns.return_value = [video, csv]
    monkeypatch.setattr(app, "st", ui)
    monkeypatch.setattr(app.tempfile, "tempdir", str(tmp_path))
    detector = Mock(backend="test")
    detector.predict.return_value = []
    app.render_video_mode(detector, app.LaneROISeverityEngine(), 0.25, 0.45,
                          [1], None, False, True, True, 2)
    assert detector.predict.call_count == 2
    assert len(video.download_button.call_args.args[1]) > 0
    assert len(csv.download_button.call_args.args[1].splitlines()) == 3
    assert not list(tmp_path.glob("roadguard-*"))

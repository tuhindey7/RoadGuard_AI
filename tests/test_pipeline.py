"""Fast decision tests, plus real CPU inference on the bundled road photo."""

import math
import time
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from dashcam import Dashboard
from src.alerts import RATE, Alerts, announcement, clip, priority, voice_pcm, wav_bytes
from src.annotations import PALETTE, overlap, positions
from src.models import selected_model
from src.pipeline import SAMPLE, Analysis, Pothole, RoadGuard, annotate
from src.road_scene import Scene, model_path
from src.roi_severity import Calibration, lane_for, marked_rows, size_for, square_box


@pytest.mark.parametrize(
    "box,expected",
    [((0, 0, 17, 18), "minor"), ((12, 34, 62, 74), "moderate"), ((140, 300, 320, 350), "hazardous")],
)
def test_size_from_detection_not_square(box, expected):
    assert size_for(box, 1000, 1000) == expected


@pytest.mark.parametrize(
    "box", [(0, 0, 80, 10), (570, 300, 640, 360), (1, 150, 610, 180), (0, 180, 9, 350)]
)
def test_square_inside_view(box):
    x, y, r, b = square_box(box, 640, 360)
    assert 0 <= x < r < 640 and 0 <= y < b < 360 and r - x == b - y


def test_pair_must_be_painted_at_the_pothole():
    f = np.full((360, 640, 3), 65, np.uint8)
    model = np.ones((360, 640), bool)
    assert not marked_rows(f, model)
    cv2.line(f, (215, 160), (125, 359), (0, 230, 250), 6)
    assert not marked_rows(f, model)
    cv2.line(f, (425, 160), (515, 359), (253, 253, 253), 6)
    f[225:260, 320:] = 65
    assert not marked_rows(f, ~model)
    rows = marked_rows(f, model)
    assert lane_for((300, 200, 325, 210), rows) == "inside lane"
    assert lane_for((570, 275, 590, 295), rows) == "outside lane"
    assert lane_for((300, 235, 320, 250), rows) is None
    assert lane_for((400, 195, 485, 215), rows) is None
    assert lane_for((300, 10, 320, 40), rows) is None


def test_calibration_interpolates_only_in_measured_interval():
    c = Calibration(1280, 720, 630, 5, 390, 20)
    assert [c.distance(y, 1280, 720) for y in (631, 630, 510, 390, 389)] == [None, 5, 8, 20, None]
    assert c.distance(510, 1280, 800) is None
    for near_y, near_m in [(380, 5), (392, 5), (730, 5), (630, math.nan), (630, 24)]:
        with pytest.raises(ValueError):
            Calibration(1280, 720, near_y, near_m, 390, 20)


def test_filtered_before_display_and_distance_uses_original_edge():
    engine = RoadGuard.__new__(RoadGuard)
    engine.model = selected_model()
    frame = np.zeros((360, 640, 3), np.uint8)
    surface = np.zeros((360, 640), bool)
    surface[180:] = True
    engine.scene = SimpleNamespace(inspect=lambda _: Scene(surface, np.zeros_like(surface)))

    def predict(_, **kwargs):
        assert kwargs["classes"] == [1]
        return [
            {"class_id": code, "bbox": box}
            for code, box in [
                (0, (10, 230, 60, 250)),
                (1, (30, 20, 50, 50)),
                (2, (200, 230, 235, 260)),
                (1, (250, 240, 350, 261)),
                (1, (252, 240, 345, 260)),
            ]
        ]

    engine.detector = SimpleNamespace(predict=predict)
    result = engine.analyze(frame, Calibration(640, 360, 320, 5, 200, 20))
    assert len(result.potholes) == 1
    hole = result.potholes[0]
    assert hole.meters == 8 and hole.lane is None and hole.label == "hazardous"
    assert set(hole.public()) == {"box", "severity", "meters"}
    engine.scene = SimpleNamespace(inspect=lambda _: None)
    engine.detector = None
    assert not engine.analyze(frame).road


def test_square_and_label_only():
    frame = np.full((360, 640, 3), 110, np.uint8)
    hole = Pothole((200, 200, 260, 260), "moderate", "inside lane", 14)
    painted = annotate(frame, [hole])
    assert (frame == 110).all()
    assert (painted[205:255, 205:255] == 110).all()
    _, (x, y), glyphs = next(positions([hole], 640, 360))
    assert y + glyphs.height <= 200 and len(np.unique(np.asarray(glyphs)[:, :, 3])) > 2
    expected = bytes.fromhex(PALETTE["moderate"][1:])
    assert bytes(painted[200, 220, ::-1]) == expected
    assert bytes(painted[230, 260, ::-1]) == expected
    diff = np.any(frame != painted, axis=2)
    assert diff[y : y + glyphs.height, x : x + glyphs.width].any()
    diff[y : y + glyphs.height, x : x + glyphs.width] = False
    diff[199:262, 199:262] = False
    assert not diff.any()


def test_clustered_labels_and_edge_clamping():
    holes = [Pothole((i, 200, i + 21, 221), "minor") for i in (0, 260, 282, 304, 618)]
    rects = []
    for _, (x, y), layer in positions(holes, 640, 360):
        assert x >= 0 and y >= 0 and x + layer.width <= 640 and y + layer.height < 200
        rect = (x, y, x + layer.width, y + layer.height)
        assert not any(overlap(rect, other) for other in rects)
        rects.append(rect)
    assert len(rects) == len(holes)


def test_photo_scale_preserves_geometry_and_keeps_all_labels():
    frame = np.zeros((360, 640, 3), np.uint8)
    hole = Pothole((80, 180, 130, 230), "hazardous")
    enlarged = annotate(frame, [hole], scale=3)
    assert enlarged.shape == (1080, 1920, 3)
    assert tuple(enlarged[180 * 3, 100 * 3]) == (95, 81, 255)
    assert hole.box == (80, 180, 130, 230)
    assert np.array_equal(annotate(frame, []), frame)


def test_voice_order_and_pace():
    warning = Pothole((0, 0, 30, 30), "hazardous", meters=50)
    assert announcement(warning) == "Potholes ahead. 50 meters. Hazardous."
    pcm = voice_pcm(warning)
    assert 2.9 < len(pcm) / (2 * RATE) < 3.45
    assert 0 < pcm.index(clip("intro")) < pcm.index(clip(50)) < pcm.index(clip("hazardous"))
    for level in PALETTE:
        plain = Pothole(warning.box, level)
        pcm = voice_pcm(plain)
        assert 1.6 < len(pcm) / (2 * RATE) < 2.25
        assert pcm.index(clip("intro")) < pcm.index(clip(level))
        assert "meters" not in announcement(plain)


def test_alert_confirmation_cooldown_priority_and_audio():
    small = Pothole((50, 50, 90, 90), "minor")
    large = Pothole((50, 50, 100, 100), "hazardous", meters=12)
    other = Pothole((250, 250, 300, 300), "hazardous", "outside lane")
    assert max([small, other], key=priority) == small
    alerts = Alerts()
    assert alerts.update([other], 0) is None
    assert alerts.update([small], 0.1) is None
    assert alerts.update([small], 0.2) == small
    assert alerts.update([small], 1.4) is None
    finish = 0.2 + len(voice_pcm(small)) / (2 * RATE)
    # A longer spoken line must finish before escalation. The 200 ms tail
    # prevents two warnings from running together.
    assert alerts.update([large], finish - 0.05) is None
    assert alerts.update([large], finish + 0.21) == large
    assert alerts.update([large], finish + 0.50) is None
    assert alerts.update([], 8) is None and alerts.update([large], 9) is None
    assert "meters" not in announcement(small)
    assert announcement(large) == "Potholes ahead. 12 meters. Hazardous."
    assert wav_bytes(voice_pcm(large)).startswith(b"RIFF")
    for m in range(2, 61):
        assert len(voice_pcm(Pothole(small.box, "moderate", meters=m))) > 30000


def test_disconnect_and_late_frames_cannot_leave_warnings():
    import json

    view = Dashboard()
    result = Analysis(True, [Pothole((10, 20, 40, 50), "minor")], np.zeros((200, 300, 3), np.uint8))

    def status():
        return json.loads(view.read("/status.json")[1])

    view.publish(result, time.monotonic())
    view.publish(result, time.monotonic())
    alert = status()["warning"]
    assert view.read(alert["audio"])[1].startswith(b"RIFF")
    assert view.read("/frame.jpg")[0] == "image/jpeg"
    view.reset("disconnected")
    assert not status()["potholes"] and view.read(alert["audio"]) is None
    view.publish(result, time.monotonic() - 9)
    assert status()["state"] == "delayed" and not view.read("/frame.jpg")
    view.publish(Analysis(False, [], result.image), time.monotonic())
    assert status()["state"] == "no_road" and "warning" not in status()


def test_corrupt_scene_model_fails_closed(tmp_path, monkeypatch):
    path = tmp_path / "bad.onnx"
    path.write_bytes(b"bad data")
    monkeypatch.setenv("ROADGUARD_SCENE_MODEL", str(path))
    with pytest.raises(ValueError, match="verification"):
        model_path()


@pytest.fixture(scope="module")
def engine():
    return RoadGuard(prefer_gpu=False)


def test_real_models_unmarked_road(engine):
    result = engine.analyze(cv2.imread(str(SAMPLE)), zoom=True)
    assert result.road and result.potholes
    assert all(p.lane is None and p.meters is None and "%" not in p.label for p in result.potholes)
    assert all(p.box[2] - p.box[0] == p.box[3] - p.box[1] for p in result.potholes)


def test_blank_and_noise_are_rejected(engine):
    assert not engine.analyze(np.full((360, 640, 3), 120, np.uint8)).road
    assert not engine.analyze(np.random.default_rng(31).integers(0, 256, (360, 640, 3), np.uint8)).road

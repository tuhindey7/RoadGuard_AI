"""The extra check is a conservative photo-only path, independent of zoom."""

from types import SimpleNamespace

import numpy as np
import pytest

from src.models import MODELS, selected_model
from src.pavement import PavementCheck, photo_tensor
from src.pipeline import RoadGuard
from src.roi_severity import Calibration
from training.backgrounds import records


def test_model_override(monkeypatch):
    monkeypatch.delenv("ROADGUARD_MODEL", raising=False)
    assert selected_model() == MODELS["v3"]
    assert selected_model().path.name == "best_v3.onnx"
    assert selected_model().photo_zoom is False
    monkeypatch.setenv("ROADGUARD_MODEL", "v2")
    assert selected_model() == MODELS["v2"]
    assert selected_model().photo_zoom is True
    assert selected_model("v3") == MODELS["v3"]
    monkeypatch.setenv("ROADGUARD_MODEL", "missing")
    with pytest.raises(ValueError, match="ROADGUARD_MODEL"):
        selected_model()


def test_pavement_preprocess_and_empty_image():
    solid = np.full((180, 240, 3), (9, 128, 192), np.uint8)
    data = photo_tensor(solid)
    assert data.shape == (3, 224, 224) and data.dtype == np.float32
    assert data[:, 0, 0].tolist() == [192, 128, 9]
    # No model should be invoked for a constant image or a tiny thumbnail.
    check = PavementCheck.__new__(PavementCheck)
    assert check.inspect(solid) is None
    assert check.inspect(solid[:32]) is None


def test_fallback_requires_photo_and_local_evidence():
    frame = np.random.default_rng(1).integers(0, 255, (480, 640, 3), np.uint8)
    engine = RoadGuard.__new__(RoadGuard)
    engine.model = MODELS["v3"]
    engine.scene = SimpleNamespace(inspect=lambda _: None)
    gate = PavementCheck.__new__(PavementCheck)
    gate.threshold = 3.0
    calls = []

    def score(image):
        calls.append(image.shape)
        return 4.0 if image.shape == frame.shape else 0.0

    gate.score = score
    engine.pavement = gate
    engine.detector = None
    assert not engine.analyze(frame, zoom=True).road
    assert not calls
    candidate = {"class_id": 1, "bbox": (190, 220, 305, 300), "confidence": 0.9}
    engine.detector = SimpleNamespace(predict=lambda *a, **kw: [candidate])
    assert not engine.analyze(frame, photo=True).road
    assert len(calls) == 2 and calls[0] != calls[1]
    gate.score = lambda _: 4.0
    target = engine.analyze(frame, Calibration(640, 480, 420, 8, 240, 16), photo=True)
    assert target.road and len(target.potholes) == 1
    assert target.potholes[0].lane is None and target.potholes[0].meters is None
    candidate.update(confidence=0.1)
    assert not engine.analyze(frame, photo=True).road
    engine.detector = SimpleNamespace(predict=lambda *a, **kw: [])
    assert not engine.analyze(frame, photo=True).road


def test_proxy_negatives_filter_road_categories_and_license():
    data = {
        "categories": [{"id": 1, "name": "cat"}, {"id": 2, "name": "road"}],
        "annotations": [
            {"image_id": 1, "segments_info": [{"category_id": 1}]},
            {"image_id": 2, "segments_info": [{"category_id": 2}]},
            {"image_id": 3, "segments_info": [{"category_id": 1}]},
        ],
        "images": [{"id": k, "file_name": str(k), "license": 4 if k < 3 else 1} for k in [1, 2, 3]],
    }
    assert [r["id"] for _, r in records(data)] == [1]


def test_layout_evidence_requires_compatible_photo_score():
    frame = np.random.default_rng(3).integers(0, 256, (180, 320, 3), np.uint8)
    scene = object()
    gate = PavementCheck.__new__(PavementCheck)
    gate.threshold = 3.0
    gate.score = lambda _: -4.0
    assert gate.inspect(frame, scene) is None
    gate.score = lambda _: 1.0
    assert gate.inspect(frame, scene) is scene
    assert gate.inspect(frame) is None


def test_real_photo_classifier_on_sample_and_noise():
    import cv2

    from src.pipeline import SAMPLE

    gate = PavementCheck(MODELS["v3"].pavement)
    sample = cv2.imread(str(SAMPLE))
    assert gate.score(sample) >= 0
    assert gate.inspect(np.random.default_rng(7).integers(0, 256, (360, 640, 3), np.uint8)) is None

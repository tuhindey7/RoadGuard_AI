"""Adapter contracts for the original and single-class ONNX detectors."""

from types import SimpleNamespace

import numpy as np
import pytest

from src import detector
from src.detector import CLASS_NAMES, RoadHazardDetector, detection_layout


@pytest.mark.parametrize(
    "labels,shape,end_to_end",
    [
        ({0: "person"}, [1, 5, 8400], False),
        ({0: "pothole"}, [1, 7, 8400], False),
        (CLASS_NAMES, [1, 5, 8400], False),
        ({0: "pothole"}, [1, 300, 6], False),
        ({0: "pothole"}, [1, 5, 8400], True),
    ],
)
def test_reject_incompatible_model(labels, shape, end_to_end):
    with pytest.raises(ValueError, match="Incompatible"):
        detection_layout(
            {"names": str(labels), "task": "detect", "end2end": str(end_to_end)}, shape
        )


@pytest.mark.parametrize("layout", ["legacy", "dense", "one_to_one"])
def test_label_mapping_and_letterbox(monkeypatch, tmp_path, layout):
    # 320 x 160, upscaled by 2, with a 160px top border.
    boxes = [[200, 360, 80, 40], [204, 360, 80, 40], [400, 325, 64, 32]]
    labels = CLASS_NAMES if layout == "legacy" else {0: "pothole"}
    e2e = layout == "one_to_one"
    if e2e:
        result = np.array(
            [
                [
                    [160, 340, 240, 380, 0.8, 0],
                    [164, 340, 244, 380, 0.7, 0],
                    [368, 309, 432, 341, 0.1, 0],
                    [210, 236, 245, 264, 0.9, 1],  # unexpected class
                ]
            ],
            np.float32,
        )
    else:
        scores = [[0.8], [0.7], [0.1]]
        if layout == "legacy":
            scores = [[0, 0.8, 0], [0, 0.7, 0], [0.8, 0.1, 0]]
        result = np.array([b + s for b, s in zip(boxes, scores)], np.float32).T[None]
    meta = {"names": str(labels), "task": "detect", "end2end": str(e2e)}
    session = SimpleNamespace(
        get_modelmeta=lambda: SimpleNamespace(custom_metadata_map=meta),
        get_outputs=lambda: [SimpleNamespace(shape=result.shape)],
        get_providers=lambda: ["CPUExecutionProvider"],
        get_inputs=lambda: [SimpleNamespace(shape=(1, 3, 640, 640), name="images")],
        run=lambda *_: [result.copy()],
    )
    monkeypatch.setattr(detector, "create_session", lambda *_: session)
    path = tmp_path / "test.onnx"
    path.touch()
    model = RoadHazardDetector(path)
    frame = np.zeros((160, 320, 3), np.uint8)
    detections = model.predict(frame, conf=0.2, classes=[1])
    assert len(detections) == 1
    assert detections[0]["class_id"] == 1
    assert detections[0]["class_name"] == "Pothole"
    assert detections[0]["bbox"] == (80, 90, 120, 110)
    assert not model.predict(frame, classes=[1], class_thresholds={1: 0.9})
    assert bool(model.predict(frame, classes=[0])) == (layout == "legacy")

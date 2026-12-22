"""Export a trusted training checkpoint and compare ONNX with PyTorch on the demo image."""

import argparse
import hashlib
import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

os.environ.setdefault("YOLO_OFFLINE", "true")
os.environ.setdefault("YOLO_AUTOINSTALL", "false")

import cv2
import numpy as np
import onnx
import torch
from ultralytics import YOLO

from src.detector import RoadHazardDetector
from src.pipeline import SAMPLE


def verify_output(network, path, one_to_one):
    detector = RoadHazardDetector(path, prefer_gpu=False)
    if detector.layout != ("xyxy" if one_to_one else "xywh"):
        raise ValueError("Wrong detection head in export")
    network = network.cpu().float().eval()
    network.end2end = one_to_one
    network.fuse(verbose=False)
    head = network.model[-1]
    head.export = True
    head.format = "onnx"
    if one_to_one:
        head.max_det = detector.session.get_outputs()[0].shape[1]
    padded, *_ = detector._letterbox(cv2.imread(str(SAMPLE)))
    x = np.ascontiguousarray(padded[:, :, ::-1].transpose(2, 0, 1)[None], np.float32) / 255
    with torch.inference_mode():
        expected = network(torch.from_numpy(x)).numpy()
    actual = detector.session.run(None, {detector.input_name: x})[0]
    if not np.isfinite(actual).all() or expected.shape != actual.shape:
        raise ValueError("Invalid ONNX output")
    if one_to_one:
        # TopK order is unspecified for ties. Compare all scores and match
        # confident coordinates within the same small score tolerance.
        np.testing.assert_allclose(actual[..., 4], expected[..., 4], atol=1e-4)
        for x1, y1, x2, y2, prob, label in expected[0]:
            if prob < 0.01:
                continue
            candidates = actual[
                0, (np.abs(actual[0, :, 4] - prob) < 1e-4) & (actual[0, :, 5] == label)
            ]
            if not np.any(np.max(np.abs(candidates[:, :4] - [x1, y1, x2, y2]), axis=1) < 0.05):
                raise ValueError("PyTorch and ONNX boxes differ")
    else:
        np.testing.assert_allclose(actual[:, :4], expected[:, :4], atol=0.05)
        np.testing.assert_allclose(actual[:, 4:], expected[:, 4:], atol=1e-4)
    print("Verified PyTorch and ONNX output", actual.shape)


def export(weights, output, size, one_to_one):
    if output.exists():
        raise FileExistsError(f"Choose a new path for {output}")
    if size < 32 or size % 32:
        raise ValueError("Use a positive multiple of 32 for --size")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        local = Path(temp) / "roadguard.pt"
        shutil.copyfile(weights, local)
        model = YOLO(local)
        if model.names != {0: "pothole"}:
            raise ValueError(f"Expected a single pothole class, got {model.names}")
        # In this pinned Ultralytics release, None selects the dense head
        # and explicit False selects YOLO26's one-to-one TopK predictions.
        path = Path(
            model.export(
                format="onnx",
                imgsz=size,
                batch=1,
                device="cpu",
                opset=17,
                dynamic=False,
                simplify=False,
                nms=False if one_to_one else None,
            )
        )
        graph = onnx.load(path)
        for prop in graph.metadata_props:
            if prop.key == "description":
                prop.value = "RoadGuard AI v3, YOLO26n, pothole detection"
        onnx.checker.check_model(graph)
        onnx.save(graph, path)
        verify_output(model.model, path, one_to_one)
        path.replace(output)
        print(output, hashlib.sha256(output.read_bytes()).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--size", type=int, default=672)
    parser.add_argument("--one-to-one", action="store_true")
    args = parser.parse_args()
    export(args.weights, args.output, args.size, args.one_to_one)


if __name__ == "__main__":
    main()

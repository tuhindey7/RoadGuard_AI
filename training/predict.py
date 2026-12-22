"""Cache scored rectangles from the deployed ONNX code for held-out evaluation."""

import argparse
import csv
import hashlib
import io
import json
from collections import defaultdict
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import cv2
import numpy as np

from src.detector import RoadHazardDetector
from src.pavement import MIN_CLOSEUP_SCORE, CloseUp, PavementCheck
from src.pipeline import road_potholes
from src.road_scene import DIGEST, RoadSceneModel

from .sources import WEATHER, ZAMBIA, verify

MIN_SCORE = 0.005


def internal_frames(root, split):
    dataset = root / "dataset"
    rows = (dataset / "manifest.jsonl").read_text(encoding="utf-8").splitlines()
    for line in rows:
        row = json.loads(line)
        if row["split"] != split:
            continue
        key = row["stem"]
        data = (dataset / "images" / split / f"{key}.jpg").read_bytes()
        if hashlib.sha256(data).hexdigest() != row["sha256"]:
            raise ValueError(f"Image changed: {key}")
        frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        h, w = frame.shape[:2]
        labels = (dataset / "labels" / split / f"{key}.txt").read_text().splitlines()
        boxes = []
        for label in labels:
            cls, x, y, bw, bh = map(float, label.split())
            if cls != 0:
                raise ValueError(f"Expected a single class in {key}")
            boxes.append([(x - bw / 2) * w, (y - bh / 2) * h, (x + bw / 2) * w, (y + bh / 2) * h])
        if len(boxes) != row["boxes"]:
            raise ValueError(f"Label count changed: {key}")
        yield frame, {"key": key, "source": row["source"], "gt": boxes, "ignore": []}


def zambia_frames(root):
    path = root / "data/zambia.zip"
    verify(path, ZAMBIA.digest)
    with ZipFile(path) as z:
        members = {
            PurePosixPath(n).name: n
            for n in z.namelist()
            if "/test/images/" in n and n.endswith(".jpg")
        }
        coco = json.loads(z.read("db-datalab26-zambia_dashcam_potholes-test_annotations_coco.json"))
        gt, ignore = defaultdict(list), defaultdict(list)
        for a in coco["annotations"]:
            x, y, w, h = a["bbox"]
            target = ignore if a["iscrowd"] else gt
            target[a["image_id"]].append([x, y, x + w, y + h])
        for info in coco["images"]:
            data = z.read(members[info["file_name"]])
            frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            if frame.shape[:2] != (info["height"], info["width"]):
                raise ValueError(f"Shape mismatch: {info['file_name']}")
            yield (
                frame,
                {
                    "key": info["frame_id"],
                    "source": info["road_class"],
                    "light": info["light"],
                    "gt": gt[info["id"]],
                    "ignore": ignore[info["id"]],
                },
            )


def weather_boxes(instances, width, height):
    # The source stores masks at 1920x1080 for 1280x720 images. Preserve
    # one-pixel targets by scaling the box edges instead of resizing masks.
    sy, sx = height / instances.shape[0], width / instances.shape[1]
    y, x = np.where((instances >= 6000) & (instances < 7000))
    ids = instances[y, x]
    for obj in np.unique(ids):
        xx, yy = x[ids == obj], y[ids == obj]
        yield [
            float(xx.min() * sx),
            float(yy.min() * sy),
            float((int(xx.max()) + 1) * sx),
            float((int(yy.max()) + 1) * sy),
        ]


def weather_frames(root):
    path = root / "data/weather-eval.zip"
    verify(path, WEATHER.digest)
    with ZipFile(path) as z:
        records = io.StringIO(z.read("final_dataset/metadata.csv").decode("utf-8-sig"))
        for info in csv.DictReader(records):
            key = PurePosixPath(info["filename"]).stem
            raw = z.read(f"final_dataset/images/{key}.jpg")
            frame = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
            mask = z.read(f"final_dataset/instances/{key}.png")
            instances = cv2.imdecode(np.frombuffer(mask, np.uint8), cv2.IMREAD_UNCHANGED)
            if instances.dtype != np.uint16 or instances.ndim != 2:
                raise ValueError(f"Unexpected instance format for {key}")
            h, w = frame.shape[:2]
            condition = {"dry": "dry", "half": "mixed", "wet": "wet"}[info["condition"]]
            yield (
                frame,
                {
                    "key": key,
                    "source": condition,
                    "gt": list(weather_boxes(instances, w, h)),
                    "ignore": [],
                },
            )


def predict(root, model, split, zoom, output, pavement=None):
    detector = RoadHazardDetector(model, prefer_gpu=False)
    road = RoadSceneModel(prefer_gpu=False)
    photo_check = PavementCheck(pavement) if pavement else None
    external = {"zambia": (zambia_frames, ZAMBIA), "weather": (weather_frames, WEATHER)}
    metadata = {
        "model_sha256": hashlib.sha256(model.read_bytes()).hexdigest(),
        "layout": detector.layout,
        "size": detector.imgsz,
        "scene_sha256": DIGEST,
        "split": split,
        "zoom": zoom,
        "min_score": MIN_SCORE,
    }
    if pavement:
        metadata.update(
            pavement_sha256=hashlib.sha256(pavement.read_bytes()).hexdigest(),
            min_closeup_score=MIN_CLOSEUP_SCORE,
        )
    if split in external:
        loader, source = external[split]
        frames = loader(root)
        metadata["dataset"] = source.digest
    else:
        frames = internal_frames(root, split)
        manifest = root / "dataset/manifest.jsonl"
        metadata["dataset"] = hashlib.sha256(manifest.read_bytes()).hexdigest()
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_suffix(".partial")
    with tmp.open("w", encoding="utf-8") as out:
        print(json.dumps(metadata), file=out)
        count = 0
        for count, (frame, row) in enumerate(frames, start=1):
            scene = road.inspect(frame)
            if photo_check is not None:
                scene = photo_check.inspect(frame, scene)
            detections = detector.predict(frame, conf=MIN_SCORE, classes=[1], horizon_zoom=zoom)
            accepted = {id(d) for d in road_potholes(scene, detections)}
            preds = [[d["confidence"], *d["bbox"], id(d) in accepted] for d in detections]
            h, w = frame.shape[:2]
            row.update(
                width=w,
                height=h,
                road=scene is not None,
                closeup=isinstance(scene, CloseUp),
                predictions=preds,
            )
            print(json.dumps(row, allow_nan=False), file=out)
            if count % 50 == 0:
                print(count, "frames", flush=True)
        if not count:
            raise ValueError("Empty split")
    tmp.replace(output)
    print(f"Saved {count} frames to {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=("val", "test", "zambia", "weather"), default="val")
    parser.add_argument("--zoom", action="store_true", help="Use RoadGuard's two extra photo crops")
    parser.add_argument("--pavement", type=Path, help="Enable the photo-only pavement check")
    args = parser.parse_args()
    predict(args.root, args.model, args.split, args.zoom, args.output, args.pavement)


if __name__ == "__main__":
    main()

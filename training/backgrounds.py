"""COCO images without annotated road context, used only for the photo classifier."""

import json
import zlib
from hashlib import sha256
from zipfile import ZipFile

import cv2
import numpy as np

from .sources import COCO_SHA, PANOPTIC_SHA, verify

EXCLUDE = {
    "road",
    "pavement-merged",
    "gravel",
    "railroad",
    "car",
    "bus",
    "motorcycle",
    "truck",
    "traffic light",
    "stop sign",
    "parking meter",
    "fire hydrant",
}


def records(data):
    # COCO annotation licenses 4 and 5 are CC BY and CC BY-SA respectively.
    excluded = {c["id"] for c in data["categories"] if c["name"] in EXCLUDE}
    allowed = {
        a["image_id"]
        for a in data["annotations"]
        if not any(s["category_id"] in excluded for s in a["segments_info"])
    }
    images = [im for im in data["images"] if im["license"] in {4, 5} and im["id"] in allowed]
    images.sort(key=lambda im: sha256(im["file_name"].encode()).digest())
    for i, image in enumerate(images):
        split = ("test", "val", "train", "train", "train")[i % 5]
        yield split, image


def backgrounds(root, subsets):
    index = root / "data/panoptic_val2017.deflate"
    archive = root / "data/val2017.zip"
    verify(index, PANOPTIC_SHA)
    verify(archive, COCO_SHA)
    data = json.loads(zlib.decompress(index.read_bytes(), -15))
    with ZipFile(archive) as z:
        for split, info in records(data):
            if split not in subsets:
                continue
            buf = z.read("val2017/" + info["file_name"])
            image = cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_COLOR)
            yield split, info, image


def main():
    import argparse
    from pathlib import Path

    from src.models import MODELS
    from src.pipeline import RoadGuard

    parser = argparse.ArgumentParser(description="Check non-road photo rejection with the full app")
    parser.add_argument("root", type=Path)
    parser.add_argument("--version", choices=MODELS, required=True)
    parser.add_argument("--split", choices=("val", "test"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    engine = RoadGuard(version=args.version, prefer_gpu=False)
    count = accepted = with_boxes = boxes = 0
    for _, _, frame in backgrounds(args.root, {args.split}):
        result = engine.analyze(frame, photo=True, zoom=engine.model.photo_zoom, render=False)
        count += 1
        accepted += int(result.road)
        with_boxes += int(bool(result.potholes))
        boxes += len(result.potholes)
    report = {
        "version": args.version,
        "dataset": COCO_SHA,
        "split": args.split,
        "images": count,
        "accepted_as_road": accepted,
        "images_with_detections": with_boxes,
        "detections": boxes,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(report)


if __name__ == "__main__":
    main()

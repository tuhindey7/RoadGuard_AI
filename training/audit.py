"""Check that neither training stage overlaps an evaluation split."""

import argparse
import json
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np

from .prepare import hashes
from .sources import WEATHER, ZAMBIA, verify


def fingerprint(data):
    gray = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise ValueError("Unreadable image during overlap check")
    return tuple(hashes(gray))


def check_labels(data, expected):
    lines = data.splitlines()
    if len(lines) != expected:
        raise ValueError("Label count differs from manifest")
    for line in lines:
        label, x, y, w, h = map(float, line.split())
        # The conversion rounds centers and extents to nine decimal places.
        if label != 0 or not (
            w > 0
            and h > 0
            and -1e-8 <= x - w / 2 <= x + w / 2 <= 1 + 1e-8
            and -1e-8 <= y - h / 2 <= y + h / 2 <= 1 + 1e-8
        ):
            raise ValueError("Invalid single-class YOLO annotation")


def compare(train, examples):
    if not examples:
        raise ValueError("Missing evaluation images")
    distances = [
        min(int(np.bitwise_count(train ^ np.uint64(h)).min()) for h in pair) for pair in examples
    ]
    return {
        "views": len(examples),
        "min_hamming": min(distances),
        "near_train": sum(d <= 4 for d in distances),
    }


def audit(root):
    seen = {}
    labels = {}
    label_digests = {}
    groups = defaultdict(set)
    views = defaultdict(list)
    sources = Counter()
    for folder in [root / "dataset", root / "refined"]:
        digests = defaultdict(sha256)
        manifest = folder / "manifest.jsonl"
        verify(manifest, json.loads((folder / "summary.json").read_text())["manifest_sha256"])
        for line in manifest.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            split, stem = row["split"], row["stem"]
            groups[row["source"], row["group"]].add(split)
            data = (folder / "images" / split / (stem + ".jpg")).read_bytes()
            key = sha256(data).hexdigest()
            if key != row["sha256"] or seen.get(key, split) != split:
                raise ValueError(f"Image changed or appeared in another split: {stem}")
            annotations = (folder / "labels" / split / (stem + ".txt")).read_bytes()
            check_labels(annotations, row["boxes"])
            label_hash = sha256(annotations).digest()
            if labels.setdefault(key, label_hash) != label_hash:
                raise ValueError(f"Annotations changed between stages: {stem}")
            digests[split].update(bytes.fromhex(key) + label_hash)
            if key in seen:
                continue
            seen[key] = split
            sources[row["source"]] += 1
            views[split].append(fingerprint(data))
        label_digests[folder.name] = {k: v.hexdigest() for k, v in digests.items()}
    for split in ("val", "test"):
        if label_digests["dataset"][split] != label_digests["refined"][split]:
            raise ValueError(f"Different {split} data across stages")
    train = np.array(views["train"], np.uint64).ravel()
    result = {
        "distinct_images": dict(Counter(seen.values())),
        "image_label_sha256": label_digests,
        "groups_in_different_splits": sum(len(v) > 1 for v in groups.values()),
        "images_by_source": dict(sources),
        "val": compare(train, views["val"]),
        "test": compare(train, views["test"]),
    }
    for name, source, folder in [
        ("zambia", ZAMBIA, "/test/images/"),
        ("weather-eval", WEATHER, "final_dataset/images/"),
    ]:
        path = root / "data" / f"{name}.zip"
        verify(path, source.digest)
        examples = []
        matches = 0
        with ZipFile(path) as archive:
            for f in archive.namelist():
                if folder in f and f.endswith(".jpg"):
                    data = archive.read(f)
                    matches += int(sha256(data).hexdigest() in seen)
                    examples.append(fingerprint(data))
        result[name] = {"matches": matches, **compare(train, examples)}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    report = audit(args.root)
    print(json.dumps(report, indent=2))
    if report["groups_in_different_splits"] or any(
        report[k]["near_train"] or report[k].get("matches")
        for k in ["val", "test", "zambia", "weather-eval"]
    ):
        raise SystemExit("Potential overlap detected")

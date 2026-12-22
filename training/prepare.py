"""Convert verified archives to single-class YOLO. Never load caches or run archive code."""

import argparse
import json
import math
from collections import Counter, defaultdict
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path, PurePosixPath
from statistics import median
from xml.etree import ElementTree
from zipfile import ZipFile

import cv2
import numpy as np

from .sources import MADRAS, RDD, SOURCES, verify

SPLITS = ("test", "val", "train")  # Holdouts take priority during duplicate removal.


def clipped_box(x1, y1, x2, y2):
    """Return normalized center XYWH after clipping to the source image."""
    if not all(math.isfinite(v) for v in (x1, y1, x2, y2)):
        raise ValueError("Non-finite label")
    left, top, right, bottom = max(0, x1), max(0, y1), min(1, x2), min(1, y2)
    if right <= left or bottom <= top:
        raise ValueError("Empty or reversed box")
    return (left + right) / 2, (top + bottom) / 2, right - left, bottom - top


def voc_boxes(data):
    root = ElementTree.fromstring(data)
    width, height = (int(root.findtext(f"size/{k}")) for k in ("width", "height"))
    for obj in root.findall("object"):
        if obj.findtext("name") == "D40":
            yield clipped_box(
                *(
                    float(obj.findtext(f"bndbox/{key}")) / scale
                    for key, scale in (
                        ("xmin", width),
                        ("ymin", height),
                        ("xmax", width),
                        ("ymax", height),
                    )
                )
            )


def yolo_boxes(source, data):
    for line in data.decode("utf-8-sig").splitlines():
        if not line.strip():
            continue
        label, *values = line.split()
        if source == "indian-pothole":
            if label in {"0", "1"}:
                continue  # Two types of cracks in the Madras archive.
            if label != "2":
                raise ValueError(f"Unexpected {source} class {label}")
            label = "0"
        if source == "road-damage" and label in ("1", "2"):
            continue  # Annotated cracks and manholes are background for this task.
        if label != "0":
            raise ValueError(f"Unexpected {source} class {label}")
        coords = list(map(float, values))
        if not all(math.isfinite(v) for v in coords):
            raise ValueError("Non-finite label")
        if source in ("mwpd", "road-damage") and len(coords) == 4:
            x, y, w, h = coords
            yield clipped_box(x - w / 2, y - h / 2, x + w / 2, y + h / 2)
        elif (source in ("dashcam", "indian-pothole") and len(coords) == 8) or (
            source == "seg" and len(coords) >= 6 and len(coords) % 2 == 0
        ):
            xs, ys = coords[::2], coords[1::2]
            yield clipped_box(min(xs), min(ys), max(xs), max(ys))
        else:
            raise ValueError(f"Unexpected {source} annotation format")


def annotations(archive, source, name):
    if source == "rddindia":
        label = name.replace("/images/", "/annotations/xmls/")[:-4] + ".xml"
        boxes = list(voc_boxes(archive.read(label)))
        if not boxes:
            raise ValueError("Missing D40 in positive-only subset")
    else:
        folder = "/labels-YOLO/" if source == "road-damage" else "/labels/"
        label = name.replace("/images/", folder)[:-4] + ".txt"
        boxes = list(yolo_boxes(source, archive.read(label)))
    return list(dict.fromkeys(boxes))


def group_key(name):
    return PurePosixPath(name).stem.split(".rf.")[0]


def split_for(source, key, folders):
    """One decision per original, never one random draw per augmented variant."""
    if source == "rddindia":
        block = int(key.removeprefix("India_")) // 500
        return "val" if block in (3, 11) else "test" if block in (6, 17) else "train"
    if source == "road-damage":
        if key.startswith("vlcsnap-2025-02-26"):
            return "val"
        if key.startswith("vlcsnap_2025-03-16"):
            return "test"
        return "train"
    if source == "dashcam":
        # Keep all frames of these recordings away from the optimizer.
        if key.startswith(("Dangerously-Dodging-", "Tony-s-DashCam-")) or "_20211012_" in key:
            return "val"
        if key.startswith(("British-Road-", "Yi-Smart-")) or "_20211008_" in key:
            return "test"
        return "train"
    if "train" in folders:
        return "train"
    if source == "seg":
        return "val" if int(key.split("-")[1]) % 2 else "test"
    if key.startswith(("IMG_", "Vid_")) or "_mp4-" in key:
        return None  # Keep MWPD video sequences in train only.
    return "test" if "test" in folders else "val"


def candidates(source, archive, counts):
    groups = defaultdict(list)
    for name in sorted(archive.namelist()):
        if "/images/" in name and name.endswith(".jpg"):
            groups[group_key(name)].append(name)
    for key, names in groups.items():
        folders = {PurePosixPath(n).parts[-3] for n in names}
        split = split_for(source, key, folders)
        for name in names:
            original_split = PurePosixPath(name).parts[-3]
            if source not in ("rddindia", "road-damage"):
                # Published training variants can include flips, rescaling and noise.
                # Only evaluate on the unaugmented validation / test folders.
                allowed = {"train": {"train"}, "val": {"valid"}, "test": {"test", "valid"}}
                if not split or original_split not in allowed[split]:
                    counts["unused_source_split"] += 1
                    continue
            boxes = annotations(archive, source, name)
            # Some pre-augmented images are upside down. Retain views with
            # lower-half targets and use explicitly annotated Italian negatives.
            if (
                source == "dashcam"
                and split == "train"
                and (not boxes or median(b[1] for b in boxes) < 0.5)
            ):
                counts["dashcam_training_view_filter"] += 1
                continue
            yield split, key, name, boxes


def extra_training(source, archive):
    """Add small targets and annotated hard negatives without changing holdouts."""
    if source == "indian-pothole":
        for name in sorted(archive.namelist()):
            # Exclude the img-* family also found in MWPD. Focus on wider views.
            if name.startswith("train/images/pa") and name.endswith(".jpg"):
                boxes = annotations(archive, source, name)
                if all(w * h <= 0.08 for _, _, w, h in boxes):
                    yield "train", group_key(name), name, boxes
        return
    negatives = []
    for label in sorted(archive.namelist()):
        if "/train/annotations/xmls/" not in label or not label.endswith(".xml"):
            continue
        key = PurePosixPath(label).stem
        if source == "official-India" and split_for("rddindia", key, set()) != "train":
            continue
        data = archive.read(label)
        classes = {node.text for node in ElementTree.fromstring(data).findall("object/name")}
        name = label.replace("/annotations/xmls/", "/images/")[:-4] + ".jpg"
        if "D40" in classes:
            if source == "official-Japan":  # Indian positives already come from the D40 subset.
                yield "train", key, name, list(dict.fromkeys(voc_boxes(data)))
        elif classes & {"D00", "D10", "D20", "D50"}:
            negatives.append((key, name))
    limit = 500 if source == "official-India" else 250
    negatives.sort(key=lambda item: sha256(item[0].encode()).digest())
    for key, name in negatives[:limit]:
        yield "train", key, name, []


def hashes(image):
    """64-bit perceptual hashes, including a possible horizontal flip."""
    small = cv2.resize(image, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    for x in (small, cv2.flip(small, 1)):
        coeffs = cv2.dct(x)[:8, :8]
        yield int.from_bytes(np.packbits(coeffs > np.median(coeffs)).tobytes(), "big")


class UniqueViews:
    """Compare 5 disjoint bit slices to find all pairs within 4 bits."""

    def __init__(self):
        self.buckets = defaultdict(list)

    def accept(self, views):
        keys = [(i, (v >> (13 * i)) & 8191, v) for v in views for i in range(5)]
        for i, chunk, v in keys:
            if any((v ^ other).bit_count() <= 4 for other in self.buckets[i, chunk]):
                return False
        for i, chunk, v in keys:
            self.buckets[i, chunk].append(v)
        return True


def build(raw: Path, out: Path, refine_from: Path | None = None):
    import yaml

    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Choose an empty output directory, found {out}")
    for split in SPLITS:
        for folder in ("images", "labels"):
            (out / folder / split).mkdir(parents=True, exist_ok=True)
    stats = {split: defaultdict(Counter) for split in SPLITS}
    skip = Counter()
    candidates_by_split = defaultdict(list)
    kept = Counter()
    unique = UniqueViews()
    with ExitStack() as stack:
        archives = {}
        digests = {k: v.digest for k, v in SOURCES.items()}
        if refine_from:
            digests.update({k: v[2] for k, v in RDD.items()})
            digests["indian-pothole"] = MADRAS.digest
        for source, digest in digests.items():
            path = raw / f"{source}.zip"
            verify(path, digest)
            archive = archives[source] = stack.enter_context(ZipFile(path))
            records = (
                candidates(source, archive, skip)
                if source in SOURCES
                else extra_training(source, archive)
            )
            for split, key, name, boxes in records:
                candidates_by_split[split].append((source, key, name, boxes))
        manifest = stack.enter_context(
            (out / "manifest.jsonl").open("w", encoding="utf-8", newline="\n")
        )
        for split in SPLITS:
            for source, key, name, boxes in candidates_by_split[split]:
                limit = 2 if split == "train" and source in {"dashcam", "mwpd"} else 1
                if refine_from and source == "mwpd":
                    limit = 1
                if kept[source, key] >= limit:
                    skip["variant_cap"] += 1
                    continue
                data = archives[source].read(name)
                image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
                if image is None:
                    raise ValueError(f"Unreadable image {name}")
                if not unique.accept(tuple(hashes(image))):
                    skip["near_duplicate"] += 1
                    continue
                kept[source, key] += 1
                stem = f"{source}_{sha256(name.encode()).hexdigest()[:16]}"
                dest = out / "images" / split / f"{stem}.jpg"
                # Share verified JPEGs between stages on the same filesystem.
                if refine_from:
                    previous = refine_from / "images" / split / dest.name
                    if previous.is_file() and previous.read_bytes() == data:
                        try:
                            dest.hardlink_to(previous)
                        except OSError:
                            pass
                if not dest.exists():
                    dest.write_bytes(data)
                labels = "".join("0 " + " ".join(f"{v:.9f}" for v in b) + "\n" for b in boxes)
                (out / "labels" / split / f"{stem}.txt").write_text(labels, newline="\n")
                row = {
                    "stem": stem,
                    "split": split,
                    "source": source,
                    "group": key,
                    "member": name,
                    "boxes": len(boxes),
                    "sha256": sha256(data).hexdigest(),
                }
                manifest.write(json.dumps(row, sort_keys=True) + "\n")
                stats[split][source].update(images=1, boxes=len(boxes), negatives=int(not boxes))
            print(split, dict(stats[split]), flush=True)
    if refine_from:

        def holdouts(folder):
            rows = (folder / "manifest.jsonl").read_text(encoding="utf-8").splitlines()
            return [row for row in rows if json.loads(row)["split"] != "train"]

        if holdouts(out) != holdouts(refine_from):
            raise ValueError("Refinement changed the validation or test set")
    config = {
        "path": out.resolve().as_posix(),
        **{s: f"images/{s}" for s in SPLITS},
        "names": {0: "pothole"},
    }
    (out / "data.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    report = {
        "splits": stats,
        "skipped": skip,
        "manifest_sha256": sha256((out / "manifest.jsonl").read_bytes()).hexdigest(),
    }
    (out / "summary.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--refine-from", type=Path, help="Base dataset with the original holdouts")
    args = parser.parse_args()
    build(args.raw, args.out, args.refine_from)


if __name__ == "__main__":
    main()

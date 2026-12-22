"""Colab T4 entry point for the verified RoadGuard v3 refinement kit."""

import json
import os
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from zipfile import ZipFile

from .gtx1650 import PARENT_SHA, PROJECT, SIZE, check_split, command, training_args
from .sources import MADRAS, RDD, RDD_URL, SOURCES, fetch, verify

INDEX_SHA = "bf02800cf5e238983d4821dbc4c4faca2a4d6202d9b92bcc1352a8d4886ba49b"


def download(raw, name):
    path = raw / (name + ".zip")
    if name in RDD:
        offset, size, digest = RDD[name]
        fetch(path, RDD_URL, digest, region=(offset, size))
    else:
        item = MADRAS if name == "indian-pothole" else SOURCES[name]
        try:
            fetch(path, item.url, item.digest)
        except (OSError, ValueError):
            # Both official endpoints must provide the exact same archive.
            fetch(
                path, item.url.replace("api.kaggle.com/v1/", "www.kaggle.com/api/v1/"), item.digest
            )
    return path


def prepare(root, index):
    """Restore the exact split without repeating the original cross-dataset selection."""
    import yaml

    verify(index, INDEX_SHA)
    folder = root / "refined"
    groups = defaultdict(list)
    manifest = []
    for line in index.read_text(encoding="utf8").splitlines():
        record, label = json.loads(line)
        row = json.loads(record)
        groups[row["source"]].append((row, label))
        manifest.append(record)
    for split in ("train", "val", "test"):
        for kind in ("images", "labels"):
            (folder / kind / split).mkdir(exist_ok=True, parents=True)

    def restore(name):
        missing = []
        for row, label in groups[name]:
            key, split = row["stem"], row["split"]
            target = folder / "images" / split / (key + ".jpg")
            if not target.is_file() or sha256(target.read_bytes()).hexdigest() != row["sha256"]:
                missing.append((row, target))
            (folder / "labels" / split / (key + ".txt")).write_text(label, newline="\n")
        if missing:
            print("Fetching", name, flush=True)
            with ZipFile(download(root / "data", name)) as archive:
                for row, target in missing:
                    data = archive.read(row["member"])
                    if sha256(data).hexdigest() != row["sha256"]:
                        raise ValueError(f"Image mismatch in {name}")
                    target.write_bytes(data)
        print("Ready", name, len(groups[name]), flush=True)

    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(restore, groups))
    (folder / "manifest.jsonl").write_text("\n".join(manifest) + "\n", encoding="utf8")
    check_split(folder)
    config = {
        "path": str(folder.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {0: "pothole"},
    }
    (folder / "data.yaml").write_text(yaml.safe_dump(config))
    print(
        "Verified 7,038 training and 513 validation images. 396 test images held out.", flush=True
    )


def main():
    import torch
    import torchvision

    if not torch.cuda.is_available() or "T4" not in torch.cuda.get_device_name(0).split():
        raise RuntimeError("Select a T4 GPU in Runtime > Change runtime type and run again.")
    print("Using", torch.cuda.get_device_name(0), flush=True)
    torchvision.ops.nms(torch.zeros((1, 4), device="cuda"), torch.ones(1, device="cuda"), 0.5)
    os.environ.update(YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false", WANDB_MODE="disabled")
    root = PROJECT / "work"
    root.mkdir(exist_ok=True)
    parent = PROJECT / "v3-base.pt"
    verify(parent, PARENT_SHA)
    run, args = training_args(root, parent, 0, 16, prefix="t4")
    if args:
        prepare(root, PROJECT / "index.jsonl")
        print("Fine-tuning v3 for three epochs on the T4.", flush=True)
        command("training.train", *args, "--workers", 2)
    best, model = run / "weights/best.pt", run / "best_v3.onnx"
    result = PROJECT / "RoadGuard-v3-result.zip"

    def save(files):
        tmp = result.with_suffix(".partial")
        with ZipFile(tmp, "w") as z:
            for file in files:
                z.write(file, file.name)
        tmp.replace(result)

    # Save a usable checkpoint even if export dependencies fail.
    outputs = [best, run / "results.csv"]
    save(outputs)
    if not model.exists():
        command("training.export", best, model, "--size", SIZE)
    save([*outputs, model])
    print("Finished. Download", result, flush=True)


if __name__ == "__main__":
    main()

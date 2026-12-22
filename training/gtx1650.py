"""Run RoadGuard's second training stage on a local NVIDIA GTX 1650."""

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_STORED, ZipFile

from .sources import MADRAS, RDD, RDD_URL, SOURCES, fetch, verify

PROJECT = Path(__file__).resolve().parents[1]
EPOCHS = 3
SIZE = 640
# Epoch 27 EMA, optimizer stripped. The Windows training kit includes this file.
PARENT_SHA = "4198ebede6a6690f6df14279a19c5c7e345d7608923baf53e8c42f362828a996"


def device():
    import torch
    import torchvision

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Check the NVIDIA driver and CUDA PyTorch install.")
    names = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    for i, name in enumerate(names):
        if "GTX 1650" in name.upper():
            target = f"cuda:{i}"
            # Fail before downloading training data if the driver or CUDA wheels are incompatible.
            boxes = torch.tensor([[0.0, 0.0, 8.0, 8.0]], device=target)
            torchvision.ops.nms(boxes, torch.ones(1, device=target), 0.5)
            torch.cuda.synchronize(i)
            free, total = torch.cuda.mem_get_info(i)
            print(
                f"CUDA {torch.version.cuda} on {name}, {free / 2**30:.1f} of {total / 2**30:.1f} GiB free"
            )
            return i, 4 if free >= 2.5 * 2**30 else 2
    raise RuntimeError(f"No GTX 1650 found. Detected NVIDIA devices: {names}")


def check_split(folder):
    summary = json.loads((PROJECT / "metrics/v3/refined-data.json").read_text())
    verify(folder / "manifest.jsonl", summary["manifest_sha256"])
    expected = json.loads((PROJECT / "metrics/v3/split-audit.json").read_text())
    digests = {k: hashlib.sha256() for k in ("train", "val", "test")}
    for line in (folder / "manifest.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        key, split = row["stem"], row["split"]
        image = folder / "images" / split / (key + ".jpg")
        label = folder / "labels" / split / (key + ".txt")
        verify(image, row["sha256"])
        digests[split].update(
            bytes.fromhex(row["sha256"]) + hashlib.sha256(label.read_bytes()).digest()
        )
    if {k: v.hexdigest() for k, v in digests.items()} != expected["image_label_sha256"]["refined"]:
        raise ValueError("An image or label differs from the verified training split.")


def prepare(root):
    import yaml

    from .prepare import build

    folder = root / "refined"
    if not folder.exists():
        raw = root / "data"
        for key, source in {**SOURCES, "indian-pothole": MADRAS}.items():
            print("Preparing", key, flush=True)
            fetch(raw / f"{key}.zip", source.url, source.digest)
        for key, (start, length, digest) in RDD.items():
            print("Preparing", key, flush=True)
            fetch(raw / f"{key}.zip", RDD_URL, digest, region=(start, length))
        with TemporaryDirectory(dir=root) as tmp:
            base = Path(tmp) / "base"
            out = Path(tmp) / "refined"
            build(raw, base)
            build(raw, out, refine_from=base)
            check_split(out)
            out.replace(folder)
    else:
        check_split(folder)
    # The prepared dataset may be moved between computers.
    config = folder / "data.yaml"
    data = yaml.safe_load(config.read_text(encoding="utf-8"))
    data["path"] = folder.resolve().as_posix()
    config.write_text(yaml.safe_dump(data), encoding="utf-8")
    print("Verified 7,038 training images and 513 validation images.", flush=True)


def command(module, *args):
    subprocess.run([sys.executable, "-u", "-m", module, *map(str, args)], check=True, cwd=PROJECT)


def training_args(root, parent, gpu, batch, prefix="gtx1650"):
    runs = root / "runs"
    name = f"{prefix}-b{batch}"
    # Keep failed starts intact, for example if Windows ran out of GPU memory.
    suffix = 0
    while (runs / name).exists() and not (runs / name / "weights/last.pt").is_file():
        suffix += 1
        name = f"{prefix}-b{batch}-{suffix}"
    run = runs / name
    last = run / "weights/last.pt"
    args = [root, "--stage", "refine", "--device", gpu]
    if last.exists():
        with (run / "results.csv").open(newline="") as stream:
            epochs = [int(row["epoch"]) for row in csv.DictReader(stream)]
        if epochs and epochs[-1] >= EPOCHS:
            return run, []
        return run, [*args, "--resume", last]
    return run, [
        *args,
        "--name",
        name,
        "--weights",
        parent,
        "--batch",
        batch,
        "--freeze",
        11,
        "--size",
        SIZE,
        "--epochs",
        EPOCHS,
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=PROJECT / "gpu-work")
    parser.add_argument("--weights", type=Path, default=PROJECT / "v3-base.pt")
    parser.add_argument("--batch", type=int, choices=(1, 2, 4))
    parser.add_argument(
        "--check", action="store_true", help="Only verify CUDA and the starter model"
    )
    args = parser.parse_args()
    os.environ.update(YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false")
    gpu, preferred = device()
    parent = args.weights.resolve()
    verify(parent, PARENT_SHA)
    if args.check:
        return
    root = args.root.resolve()
    root.mkdir(exist_ok=True, parents=True)
    selected = root / "batch.txt"
    batch = args.batch or (int(selected.read_text()) if selected.exists() else preferred)
    if batch not in (1, 2, 4):
        parser.error("Invalid batch.txt, supply --batch 1, 2 or 4")
    selected.write_text(str(batch))
    run, arguments = training_args(root, parent, gpu, batch)
    if arguments:
        prepare(root)
        print("Training RoadGuard v3 on the GTX 1650.", flush=True)
        command("training.train", *arguments)
    best = run / "weights/best.pt"
    dest = run / "best_v3.onnx"
    if not dest.exists():
        command("training.export", best, dest, "--size", SIZE)
    result = root / "RoadGuard-v3-GPU-result.zip"
    partial = result.with_suffix(".partial")
    with ZipFile(partial, "w", compression=ZIP_STORED) as archive:
        for file in (best, dest, run / "results.csv"):
            archive.write(file, file.name)
    partial.replace(result)
    print("Training and export finished. Result file:", result, flush=True)


if __name__ == "__main__":
    main()

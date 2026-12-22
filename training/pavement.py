"""Train a linear pavement classifier on a frozen MobileNetV3 Large image encoder."""

import argparse
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import onnx
import torch
from torch import nn
from torchvision.models import mobilenet_v3_large

from src.pavement import PavementCheck, photo_tensor
from src.pipeline import SAMPLE

from .backgrounds import backgrounds
from .sources import MOBILE_SHA, verify


class Encoder(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.features = model.features
        self.pool = model.avgpool
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, image):
        x = (image / 255.0 - self.mean) / self.std
        x = self.pool(self.features(x)).flatten(1)
        return nn.functional.normalize(x, dim=1)


def examples(root):
    dataset = root / "dataset"
    # Limit repeated settings from the same country and include close-up roads.
    caps = {"rddindia": 400, "road-damage": 400, "mwpd": 700, "seg": 240, "dashcam": 160}
    used = Counter()
    groups = set()
    for line in (dataset / "manifest.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        split, name = row["split"], row["source"]
        if split == "test":
            continue
        if split == "train":
            key = name, row["group"]
            if key in groups or used[name] >= caps[name]:
                continue
            groups.add(key)
            used[name] += 1
        frame = cv2.imread(str(dataset / "images" / split / (row["stem"] + ".jpg")))
        yield split, row["stem"], 1, frame
    for split, info, frame in backgrounds(root, {"train", "val"}):
        key = "coco_" + str(info["id"])
        yield split, key, 0, frame
        # Include close-ups as well as ordinary photos. Both stay in one split.
        h, w = frame.shape[:2]
        yield split, key + "_crop", 0, frame[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4]


@torch.no_grad()
def features(encoder, root):
    info, images, chunks = [], [], []
    for split, name, label, frame in examples(root):
        info.append((split, name, label))
        images.append(photo_tensor(frame))
        if len(images) == 16:
            chunks.append(encoder(torch.from_numpy(np.stack(images))))
            images.clear()
        if len(info) % 500 == 0:
            print("Encoded", len(info), "views", flush=True)
    if images:
        chunks.append(encoder(torch.from_numpy(np.stack(images))))
    return info, torch.cat(chunks)


def train_head(x, target):
    head = nn.Linear(x.shape[1], 1)
    weights = torch.where(target == 1, 0.5 / target.mean(), 0.5 / (1.0 - target.mean()))
    optimizer = torch.optim.LBFGS(head.parameters(), max_iter=120, line_search_fn="strong_wolfe")

    def loss():
        optimizer.zero_grad()
        bce = nn.functional.binary_cross_entropy_with_logits(
            head(x).flatten(), target, weight=weights
        )
        objective = bce + 1e-5 * head.weight.square().sum()
        objective.backward()
        return objective

    optimizer.step(loss)
    return head.eval()


def train(root, output):
    if output.exists():
        raise FileExistsError(f"Choose a new path for {output}")
    torch.manual_seed(2026)
    cv2.setNumThreads(1)
    path = root / "weights/mobilenet_v3_large-5c1a4163.pth"
    verify(path, MOBILE_SHA)
    model = mobilenet_v3_large(weights=None)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    encoder = Encoder(model).eval().requires_grad_(False).to(memory_format=torch.channels_last)
    info, x = features(encoder, root)
    is_train = torch.tensor([s == "train" for s, _, _ in info])
    y = torch.tensor([float(label) for _, _, label in info])
    head = train_head(x[is_train], y[is_train])
    with torch.no_grad():
        scores = head(x).flatten()
    negative = scores[~is_train & (y == 0)]
    positive = scores[~is_train & (y == 1)]
    # Require strong evidence and reject every proxy negative on validation.
    threshold = max(3.0, float(negative.max()) + 0.1)
    summary = {
        "train_road_views": int(y[is_train].sum()),
        "train_background_views": int((1 - y[is_train]).sum()),
        "val_road_views": len(positive),
        "val_background_views": len(negative),
        "val_road_passed": int((positive >= threshold).sum()),
        "val_background_passed": int((negative >= threshold).sum()),
        "threshold": threshold,
    }
    print(summary)
    output.parent.mkdir(parents=True, exist_ok=True)
    classifier = nn.Sequential(encoder, head).eval()
    image = cv2.imread(str(SAMPLE))
    example = torch.from_numpy(photo_tensor(image)[None])
    with TemporaryDirectory(dir=output.parent) as temp:
        dest = Path(temp) / "pavement.onnx"
        torch.onnx.export(
            classifier,
            example,
            str(dest),
            dynamo=False,
            opset_version=17,
            input_names=["images"],
            output_names=["logit"],
        )
        graph = onnx.load(dest)
        onnx.helper.set_model_props(
            graph,
            {
                "roadguard.task": "photo_surface",
                "roadguard.threshold": str(threshold),
                "description": "RoadGuard MobileNetV3 Large pavement check for photos",
            },
        )
        onnx.checker.check_model(graph)
        onnx.save(graph, dest)
        check = PavementCheck(dest)
        np.testing.assert_allclose(check.score(image), classifier(example).item(), atol=1e-4)
        dest.replace(output)
    summary["sha256"] = sha256(output.read_bytes()).hexdigest()
    output.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n")
    validation = {
        name: float(score) for (split, name, _), score in zip(info, scores) if split == "val"
    }
    output.with_suffix(".val.json").write_text(json.dumps(validation, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    train(args.root, args.output)


if __name__ == "__main__":
    main()

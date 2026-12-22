"""Train an offline YOLO26 pothole detector and optionally fine-tune at higher resolution."""

import argparse
import os
import random
from pathlib import Path

os.environ.setdefault("YOLO_OFFLINE", "true")
os.environ.setdefault("YOLO_AUTOINSTALL", "false")

import cv2
import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionTrainer

from .sources import BASE_SHA, verify


class CameraEffects:
    """Occasional capture artifacts, applied before formatting training images only."""

    def __call__(self, labels):
        img = labels["img"]
        p = random.random()
        if p < 0.08:
            # Short, directional motion blur.
            size = random.choice((3, 5))
            kernel = np.zeros((size, size), dtype=np.float32)
            kernel[size // 2] = 1 / size
            if random.random() < 0.4:
                kernel = kernel.T
            labels["img"] = cv2.filter2D(img, -1, kernel)
        elif p < 0.16:
            # Simulate lower-quality dashcam video compression.
            param = [cv2.IMWRITE_JPEG_QUALITY, random.randint(40, 78)]
            ok, buf = cv2.imencode(".jpg", img, param)
            if ok:
                labels["img"] = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        elif p < 0.26:
            # A soft strip of shadow across the road. Geometry is unchanged.
            h, w = img.shape[:2]
            start = random.randint(0, h)
            end = random.randint(0, h)
            thickness = random.randint(h // 10, h // 3)
            gain = np.ones((h, w), dtype=np.float32)
            cv2.line(gain, (0, start), (w, end), random.uniform(0.50, 0.82), thickness)
            gain = cv2.GaussianBlur(gain, (15, 15), 4)
            labels["img"] = (img * gain[:, :, None]).astype(np.uint8)
        return labels


class RoadTrainer(DetectionTrainer):
    def build_dataset(self, img_path, mode="train", batch=None):
        dataset = super().build_dataset(img_path, mode, batch)
        if mode == "train" and self.start_epoch < self.epochs - self.args.close_mosaic:
            # Ultralytics rebuilds the transforms when it closes mosaic. This
            # also removes CameraEffects for the last, cleaner epochs.
            dataset.transforms.insert(-1, CameraEffects())
        return dataset

    def set_model_attributes(self):
        super().set_model_attributes()
        if self.device.type == "cpu":
            self.model.to(memory_format=torch.channels_last)

    def preprocess_batch(self, batch):
        batch = super().preprocess_batch(batch)
        if self.device.type == "cpu":
            batch["img"] = batch["img"].contiguous(memory_format=torch.channels_last)
        return batch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "root", type=Path, help="Directory with dataset/data.yaml and weights/yolo26n.pt"
    )
    parser.add_argument("--stage", choices=["base", "refine"], default="base")
    parser.add_argument("--name", help="New run name, defaults to stage")
    parser.add_argument("--weights", type=Path, help="Local trusted parent checkpoint for refine")
    parser.add_argument("--resume", type=Path, help="Local trusted last.pt from an interrupted run")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--stop-after", type=int, help="Stop early with the original LR schedule")
    parser.add_argument("--freeze", type=int, default=0, help="Freeze the first N model layers")
    parser.add_argument("--size", type=int)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--workers", type=int, default=0, help="Data loader workers per GPU")
    args = parser.parse_args()
    root = args.root.resolve()
    name = args.name or args.stage
    base = args.stage == "base"
    data = root / ("dataset" if base else "refined") / "data.yaml"
    if args.resume:
        if args.stop_after or args.freeze:
            parser.error("Resume uses the saved training configuration")
        YOLO(args.resume.resolve()).train(
            trainer=RoadTrainer, resume=True, data=str(data), device=args.device
        )
        return
    if (root / "runs" / name).exists():
        parser.error("Use a fresh --name or --resume the run")
    if base:
        if args.weights:
            parser.error("--weights requires --stage refine")
        weights = root / "weights/yolo26n.pt"
        verify(weights, BASE_SHA)
    else:
        weights = args.weights or root / "runs/base/weights/best.pt"
    if not weights.is_file() or not data.is_file():
        parser.error(f"Missing {weights} or {data}")
    epochs = args.epochs or (36 if base else 10)
    if args.stop_after is not None and not 1 <= args.stop_after <= epochs:
        parser.error("--stop-after must fall within the planned schedule")
    if not 0 <= args.freeze <= 23:
        parser.error("--freeze must leave the YOLO26n detection head trainable")
    model = YOLO(weights.resolve())
    if args.stop_after is not None:

        def finish_epoch(trainer):
            if trainer.epoch + 1 >= args.stop_after:
                trainer.stop = True

        model.add_callback("on_fit_epoch_end", finish_epoch)
    model.train(
        trainer=RoadTrainer,
        data=str(data),
        project=str(root / "runs"),
        name=name,
        device=args.device,
        freeze=args.freeze,
        workers=args.workers,
        cache=False,
        amp=False,
        seed=2026,
        deterministic=True,
        plots=False,
        verbose=False,
        epochs=epochs,
        patience=10 if base else 6,
        batch=args.batch,
        imgsz=args.size or (512 if base else 672),
        optimizer="AdamW",
        lr0=0.0012 if base else 0.00025,
        lrf=0.05,
        nbs=32,
        momentum=0.9,
        weight_decay=0.0005,
        cos_lr=True,
        warmup_epochs=2 if base else 0.5,
        warmup_bias_lr=0.005 if base else 0.0005,
        hsv_h=0.012,
        hsv_s=0.42,
        hsv_v=0.38 if base else 0.25,
        degrees=4.0 if base else 2.0,
        translate=0.08,
        scale=0.35 if base else 0.2,
        fliplr=0.5,
        flipud=0,
        mosaic=0.4 if base else 0.1,
        close_mosaic=min(5 if base else 3, epochs // 2),
        mixup=0,
    )


if __name__ == "__main__":
    main()

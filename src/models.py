"""Release settings shared by file review, the local bridge and evaluation."""

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Model:
    version: str
    architecture: str
    confidence: float
    photo_confidence: float
    pavement: Path | None = None

    @property
    def path(self):
        return ROOT / "models" / f"best_{self.version}.onnx"

    @property
    def label(self):
        return f"RoadGuard {self.version} · {self.architecture}"


MODELS = {
    model.version: model
    for model in (
        Model("v2", "YOLO11s", 0.20, 0.20),
        Model("v3", "YOLO26n", 0.15, 0.26, ROOT / "models/pavement.onnx"),
    )
}


def selected_model(version=None):
    key = version if version is not None else os.environ.get("ROADGUARD_MODEL", "v3")
    if key not in MODELS:
        raise ValueError("ROADGUARD_MODEL must be v2 or v3.")
    return MODELS[key]

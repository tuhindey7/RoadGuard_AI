"""Catch mismatched binaries or operating points before publishing a model change."""

import json
from hashlib import sha256

import pytest

from src.models import MODELS, ROOT
from src.pavement import MIN_CLOSEUP_SCORE
from src.road_scene import DIGEST


@pytest.mark.parametrize("case", ["test", "photo", "zoom"])
def test_release_uses_evaluated_weights_and_thresholds(case):
    directory = ROOT / "metrics/v3"
    report = json.loads((directory / f"comparison-{case}.json").read_text(encoding="utf-8"))
    data = json.loads((directory / "base-data.json").read_text(encoding="utf-8"))
    photo = case in ("photo", "zoom")
    for version, model in MODELS.items():
        meta = report[version]["metadata"]
        scores = report[version]["pipeline"]["all"]
        zoom = photo and (model.photo_zoom or case == "zoom")
        assert meta["split"] == "test" and meta["zoom"] is zoom
        assert meta["dataset"] == data["manifest_sha256"]
        assert meta["model_sha256"] == sha256(model.path.read_bytes()).hexdigest()
        assert meta["scene_sha256"] == DIGEST
        assert scores["threshold"] == model.threshold(photo=photo, zoom=zoom)
        if photo and model.pavement:
            assert meta["pavement_sha256"] == sha256(model.pavement.read_bytes()).hexdigest()
            assert meta["min_closeup_score"] == MIN_CLOSEUP_SCORE
        else:
            assert "pavement_sha256" not in meta

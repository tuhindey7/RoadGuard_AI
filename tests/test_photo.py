"""Filter data for interactive review, including uploaded photos with EXIF rotation."""

import base64
from io import BytesIO

import numpy as np
import pytest
from PIL import Image

from src.photo import photo_data, read_photo
from src.pipeline import SAMPLE, Pothole


def test_each_filter_reuses_the_same_source_and_correct_boxes():
    raw = SAMPLE.read_bytes()
    frame, mime = read_photo(raw)
    height, width = frame.shape[:2]
    holes = [
        Pothole((80, 205, 120, 245), "moderate", "inside lane"),
        Pothole((220, 180, 240, 200), "minor"),
        Pothole((400, 185, 420, 205), "minor"),
    ]
    data = photo_data(raw, mime, width, height, holes)
    assert data["source"].startswith("data:image/webp;base64,")
    assert base64.b64decode(data["source"].split(",")[1]) == raw
    assert set(data["views"]) == {"All", "Moderate", "Minor", "Original"}
    assert len(data["sprites"]) == 2
    for view, item in data["views"].items():
        expected = [p for p in holes if view == "All" or p.severity == view.lower()]
        assert len(item["marks"]) == len(expected)
        assert sorted(m["box"] for m in item["marks"]) == sorted(
            tuple(v * data["scale"] for v in p.box) for p in expected
        )
        for mark in item["marks"]:
            assert mark["sprite"] in data["sprites"]
    assert "inside lane" in data["views"]["Moderate"]["marks"][0]["sprite"]
    assert list(photo_data(raw, mime, width, height, [])["views"]) == ["Original"]


def test_upload_corruption_animation_and_size_limit():
    for buf in (b"", b"<svg></svg>", bytes(20_000_001)):
        with pytest.raises(ValueError):
            read_photo(buf)
    buf = BytesIO()
    image = Image.new("RGB", (64, 96))
    image.save(
        buf, format="PNG", save_all=True, append_images=[Image.new("RGB", image.size, "white")]
    )
    with pytest.raises(ValueError, match="still"):
        read_photo(buf.getvalue())


def test_rotation_before_inference():
    output = BytesIO()
    image = Image.new("RGB", (100, 50), (12, 23, 134))
    exif = Image.Exif()
    exif[274] = 6
    image.save(output, "JPEG", exif=exif)
    frame, mime = read_photo(output.getvalue())
    assert mime == "image/jpeg" and frame.shape == (100, 50, 3)
    assert np.allclose(frame[0, 0], (134, 23, 12), atol=3)

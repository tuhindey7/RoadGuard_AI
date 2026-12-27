"""Filter data for interactive review, including uploaded photos with EXIF rotation."""

import base64
from io import BytesIO

import numpy as np
import pytest
from PIL import Image

from src.photo import marked_png, photo_data, read_photo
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


def test_full_png_uses_the_existing_report_without_mutating_the_view():
    raw = SAMPLE.read_bytes()
    frame, mime = read_photo(raw)
    height, width = frame.shape[:2]
    holes = [Pothole((100, 200, 150, 250), "moderate")]
    viewer = photo_data(raw, mime, width, height, holes)
    png = marked_png(viewer, holes)
    scale = viewer["scale"]
    with Image.open(BytesIO(png)) as image:
        assert image.format == "PNG"
        assert image.size == (width * scale, height * scale)
        assert image.getpixel((100 * scale, 225 * scale)) == (255, 188, 49)
    assert not viewer["views"]["Original"]["marks"]
    assert marked_png(viewer, holes, "Moderate") == png
    original = marked_png(viewer, holes, "Original")
    assert np.array_equal(read_photo(original)[0], frame)
    with pytest.raises(ValueError, match="Unknown photo view"):
        marked_png(viewer, holes, "Minor")


def test_all_severity_filters_have_their_own_marker():
    raw = SAMPLE.read_bytes()
    frame, mime = read_photo(raw)
    height, width = frame.shape[:2]
    holes = [
        Pothole((30, 260, 130, 360), "hazardous"),
        Pothole((250, 210, 290, 250), "moderate"),
        Pothole((350, 170, 365, 185), "minor"),
    ]
    data = photo_data(raw, mime, width, height, holes)
    views = data["views"]
    assert list(views) == ["All", "Hazardous", "Moderate", "Minor", "Original"]
    for hole in holes:
        marker, = views[hole.severity.capitalize()]["marks"]
        assert marker["box"] == tuple(coord * data["scale"] for coord in hole.box)
        selected = marked_png(data, holes, hole.severity.capitalize())
        assert selected == marked_png(data, [hole], "All")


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

"""Prepare one source image and compact drawing instructions for offline filtering."""

from base64 import b64decode, b64encode
from dataclasses import replace
from io import BytesIO

import cv2
import numpy as np
from PIL import Image, ImageOps

from .annotations import INK, PALETTE, annotate, positions, stroke


def marked_png(viewer, holes, view="All"):
    """Render one view using the report's saved detections and original coordinates."""
    if view not in viewer["views"]:
        raise ValueError("Unknown photo view.")
    if view != "All":
        holes = [hole for hole in holes if hole.severity == view.lower()]
    raw = b64decode(viewer["source"].split(",", 1)[1], validate=True)
    frame, _ = read_photo(raw)
    rendered = annotate(frame, holes, scale=viewer["scale"], photo=True)
    ok, encoded = cv2.imencode(".png", rendered, [cv2.IMWRITE_PNG_COMPRESSION, 2])
    if not ok:
        raise ValueError("Could not export this photo.")
    return encoded.tobytes()


def read_photo(raw):
    """Check dimensions before allocating decoded pixels. Match browser EXIF orientation."""
    if len(raw) > 20_000_000:
        raise ValueError("Please choose a photo under 20 MB.")
    try:
        with Image.open(BytesIO(raw), formats=("JPEG", "PNG", "WEBP")) as image:
            if image.width * image.height > 16_000_000:
                raise ValueError("Please reduce the photo to 16 megapixels or less.")
            if getattr(image, "is_animated", False):
                raise ValueError("Use a still photo, or upload a recording under Video.")
            mime = Image.MIME[image.format]
            ImageOps.exif_transpose(image, in_place=True)
            frame = cv2.cvtColor(np.asarray(image.convert("RGB")), cv2.COLOR_RGB2BGR)
    except (OSError, Image.DecompressionBombError, SyntaxError) as exc:
        raise ValueError("Cannot read this image. Try a JPEG, PNG or WebP photo.") from exc
    return frame, mime


def photo_data(raw, mime, width, height, holes):
    """Share crisp label sprites across views. No cropped or annotated photos to download on click."""
    if mime not in ("image/jpeg", "image/png", "image/webp"):
        raise ValueError("Unsupported photo format.")
    scale = 3 if max(width, height) < 720 else 2 if max(width, height) < 1200 else 1
    w, h = width * scale, height * scale
    scaled = [replace(p, box=tuple(int(v) * scale for v in p.box)) for p in holes]
    groups = {"All": scaled} if holes else {}
    for level in PALETTE:
        subset = [p for p in scaled if p.severity == level]
        if subset:
            groups[level.capitalize()] = subset
    groups["Original"] = []

    sprites, views = {}, {}
    for name, group in groups.items():
        large = len(group) <= 4
        line, edge = stroke(w, h, large)
        marks = []
        for hole, origin, glyph in positions(group, w, h, enlarge=large):
            key = f"{hole.label}:{glyph.width}x{glyph.height}"
            if key not in sprites:
                buf = BytesIO()
                glyph.save(buf, "PNG")
                sprites[key] = "data:image/png;base64," + b64encode(buf.getvalue()).decode()
            marks.append(
                {
                    "box": hole.box,
                    "color": PALETTE[hole.severity],
                    "xy": origin,
                    "sprite": key,
                }
            )
        views[name] = {"marks": marks, "line": line, "edge": edge}
    return {
        "source": f"data:{mime};base64," + b64encode(raw).decode(),
        "width": width,
        "height": height,
        "scale": scale,
        "ink": f"rgb{INK}",
        "sprites": sprites,
        "views": views,
    }

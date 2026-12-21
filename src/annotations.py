"""Shared square and label rendering for stills, downloaded clips and the live bridge."""

from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT = Path(__file__).resolve().parents[1] / "assets/fonts/Inter_700Bold.ttf"
# RGB. Use a dark keyline so strokes are visible over both wet asphalt and bright paint.
PALETTE = {"hazardous": "#FF515F", "moderate": "#FFBC31", "minor": "#30ECD2"}
INK = (8, 16, 28)


@lru_cache(maxsize=128)
def lettering(label, color, size):
    """Render glyphs at double size, cache their alpha mask, keep the road visible."""
    font = ImageFont.truetype(str(FONT), size * 2)
    stroke = max(2, round(0.23 * size))
    x, y, r, b = font.getbbox(label, stroke_width=stroke)
    layer = Image.new("RGBA", (r - x + 2, b - y + 2))
    ImageDraw.Draw(layer).text(
        (1 - x, 1 - y), label, fill=color, font=font, stroke_width=stroke, stroke_fill=(*INK, 250)
    )
    return layer.resize(
        (max(1, layer.width // 2), max(1, layer.height // 2)), Image.Resampling.LANCZOS
    )


def overlap(a, b):
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))


def positions(holes, width, height, *, enlarge=False):
    """Prefer the closest free row above the square, even in a cluster."""
    placed = []
    base = max(10, round(min(width, height * 1.7) / (35 if enlarge else 55)))
    pad = max(1, round(base * 0.17))
    for hole in sorted(holes, key=lambda item: item.box[1]):
        left, top, right, _ = hole.box
        label = hole.severity.capitalize()
        if hole.lane:
            label += " · " + hole.lane.capitalize()
        glyphs = lettering(label, PALETTE[hole.severity], base)
        if glyphs.width > width - 2:
            glyphs = lettering(
                label, PALETTE[hole.severity], max(2, int(base * (width - 4) / glyphs.width))
            )
        tw, th = glyphs.size
        x0 = (left + right - tw) // 2
        y0 = max(0, top - th - pad)
        best = None
        for step in range(9):
            y = y0 - (step // 3) * (th + pad)
            if y < 0:
                break
            shift = (0, -1, 1)[step % 3] * max(1, (tw + right - left) // 3)
            x = max(0, min(width - tw, x0 + shift))
            rect = (x, y, x + tw, y + th)
            collision = sum(overlap(rect, other) for other in placed)
            cost = (collision, (y0 - y) ** 2 + (x0 - x) ** 2)
            if best is None or cost < best[0]:
                best = (cost, rect)
            if cost == (0, 0):
                break
        x, y, r, b = best[1]
        placed.append((x - pad, y - pad, r + pad, b + pad))
        yield hole, (x, y), glyphs


def stroke(width, height, enlarge):
    line = max(1, round(min(width, height * 1.7) / (245 if enlarge else 330)))
    return line, max(1, round(line * 0.4))


def annotate(frame, holes, *, scale=1, photo=False):
    """BGR in and out. A higher display scale never changes detection geometry."""
    if not holes:
        return frame.copy()
    if scale > 1:
        frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        holes = [replace(p, box=tuple(v * scale for v in p.box)) for p in holes]
    image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    width, height = image.size
    draw = ImageDraw.Draw(image)
    enlarge = photo and len(holes) <= 4
    line, edge = stroke(width, height, enlarge)
    for hole in holes:
        x, y, r, b = hole.box
        thickness = min(line, max(1, (r - x) // 6))
        draw.rectangle(
            (x - edge, y - edge, r + edge, b + edge), outline=INK, width=thickness + edge * 2
        )
        draw.rectangle(hole.box, outline=PALETTE[hole.severity], width=thickness)
    for _, origin, glyphs in positions(holes, width, height, enlarge=enlarge):
        image.paste(glyphs, origin, glyphs)
    return cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)

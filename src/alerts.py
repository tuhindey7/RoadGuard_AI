"""Short local voice clips, with temporal confirmation for moving cameras."""

import wave
from functools import lru_cache
from io import BytesIO

import numpy as np

from .pipeline import ROOT
from .roi_severity import LEVELS

RATE = 16000


def priority(hole):
    return (
        hole.lane != "outside lane",
        LEVELS.index(hole.severity),
        -(hole.meters or 100),
        hole.box[3],
    )


def announcement(hole):
    distance = f" {hole.meters} meters." if hole.meters is not None else ""
    return f"Potholes ahead.{distance} {hole.severity.capitalize()}."


@lru_cache(maxsize=64)
def clip(word):
    with np.load(ROOT / "assets" / "voice.npz", allow_pickle=False) as clips:
        return clips[str(word)].astype("<i2").tobytes()


def voice_pcm(hole):
    # Pauses separate the range from the level. The same waveform is used by
    # the browser, video export and local bridge, even without internet.
    parts = [clip("intro")]
    if hole.meters is not None:
        parts.append(clip(hole.meters))
    parts.append(clip(hole.severity))
    pause = bytes(2 * round(RATE * 0.105))
    return bytes(2 * round(RATE * 0.05)) + pause.join(parts) + bytes(2 * round(RATE * 0.07))


def wav_bytes(pcm):
    buf = BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setparams((1, 2, RATE, 0, "NONE", ""))
        wav.writeframes(pcm)
    return buf.getvalue()


def matches(a, b):
    x, y, r, t = a.box
    u, v, s, q = b.box
    reach = max(r - x, s - u)
    return abs((x + r) - (u + s)) <= 1.4 * reach and abs((y + t) - (v + q)) <= 1.8 * reach


class Alerts:
    def __init__(self):
        self.previous = []
        self.last_seen = self.last_spoken = float("-inf")
        self.last_level = -1
        self.occupied_until = float("-inf")

    def update(self, holes, now):
        """Return one current warning. No queue of old positions."""
        stable = [
            hole
            for hole in holes
            if now - self.last_seen < 1.6 and any(matches(hole, prev) for prev in self.previous)
        ]
        self.previous, self.last_seen = list(holes), now
        if not stable or now < self.occupied_until:
            return None
        chosen = max(stable, key=priority)
        level = LEVELS.index(chosen.severity)
        if now - self.last_spoken < 7 and level <= self.last_level:
            return None
        self.last_spoken, self.last_level = now, level
        self.occupied_until = now + len(voice_pcm(chosen)) / (RATE * 2) + 0.2
        return chosen

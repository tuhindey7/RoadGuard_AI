"""Optional, offline maintenance step. See docs/voice.md for the pinned Mithi model.

Run with the model folder on PYTHONPATH. Only the finished vocabulary is shipped.
"""

import argparse
import subprocess
from pathlib import Path

import numpy as np

RATE = 16000
DEST = Path(__file__).resolve().parents[1] / "assets" / "voice.npz"


def render(folder):
    import torch
    from num2words import num2words
    from run import Mithi

    torch.set_num_threads(2)
    voice = Mithi(device="cpu")
    # Leading context preserves the initial 'p' after a natural pause. The lead-in
    # is cut at the silent gap in the pinned recording before any alert is played.
    phrases = {
        "intro": "Attention, potholes ahead.",
        "minor": "Minor.",
        "moderate": "Moderate.",
        "hazardous": "Hazardous.",
    }
    for meters in range(2, 61):
        phrases[str(meters)] = num2words(meters).replace("-", " ").capitalize() + " meters."
    for name, phrase in phrases.items():
        audio = voice.synthesize(phrase, lang="en", voice="charvi", seed=0)
        voice.save(audio, str(folder / f"{name}.wav"))


def prepare(folder, name):
    # Slow speech without changing pitch. Let the opening phrase breathe.
    speed = 0.71 if name == "intro" else 0.78
    filters = "atrim=start=0.88,asetpts=PTS-STARTPTS," if name == "intro" else ""
    pcm = subprocess.check_output(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(folder / f"{name}.wav"),
            "-af",
            filters + f"atempo={speed}",
            "-ar",
            str(RATE),
            "-ac",
            "1",
            "-f",
            "f32le",
            "pipe:1",
        ]
    )
    x = np.frombuffer(pcm, dtype="<f4")
    voiced = np.flatnonzero(np.abs(x) > 0.003)
    if not voiced.size:
        raise ValueError(f"Empty recording for {name}")
    start, end = voiced[0], voiced[-1]
    x = x[max(0, start - 960) : end + 1200]
    # Level the phrases without hard clipping or stretching the silence.
    gain = min(0.90 / np.abs(x).max(), 0.106 / np.sqrt(np.mean(x * x)))
    return np.rint(x * gain * 32767).astype("<i2")


def build(folder):
    keys = ["intro", "minor", "moderate", "hazardous", *map(str, range(2, 61))]
    np.savez_compressed(DEST, **{key: prepare(folder, key) for key in keys})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Working directory for the source WAV recordings")
    parser.add_argument("--pack-only", action="store_true", help="Reuse existing WAV recordings")
    args = parser.parse_args()
    args.folder.mkdir(parents=True, exist_ok=True)
    if not args.pack_only:
        render(args.folder)
    build(args.folder)

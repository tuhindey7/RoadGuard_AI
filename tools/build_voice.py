"""Optional maintenance script. Requires FFmpeg built with libflite and CMU SLT."""

import subprocess
from pathlib import Path

import numpy as np


def speech(text):
    raw = subprocess.check_output(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"flite=text='{text}':voice=slt",
            "-ar",
            "16000",
            "-ac",
            "1",
            "-f",
            "s16le",
            "pipe:1",
        ]
    )
    audio = np.frombuffer(raw, dtype="<i2")
    voiced = np.flatnonzero(np.abs(audio.astype(np.int32)) > 120)
    return audio[max(0, voiced[0] - 600) : voiced[-1] + 1800]


if __name__ == "__main__":
    clips = {word: speech(f"Potholes ahead. {word}.") for word in ("minor", "moderate", "hazardous")}
    for meters in range(2, 61):
        clips[str(meters)] = speech(f"About {meters} meters.")
    np.savez_compressed(Path(__file__).resolve().parents[1] / "assets" / "voice.npz", **clips)

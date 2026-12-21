"""Verify every decoded frame, then export H.264 and synchronized offline speech."""

import csv
import math
import subprocess
from dataclasses import dataclass
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import imageio_ffmpeg

from .alerts import RATE, Alerts, voice_pcm, wav_bytes
from .road_scene import NO_ROAD


class NotRoad(ValueError):
    pass


@dataclass
class VideoResult:
    video: bytes
    log: str
    frames: int
    with_potholes: int
    warnings: int


def log_header():
    out = StringIO()
    writer = csv.writer(out)
    writer.writerow(
        ["frame", "seconds", "severity", "lane", "estimated_m", "left", "top", "right", "bottom"]
    )
    return out, writer


def log_frame(writer, index, seconds, holes):
    for hole in holes:
        writer.writerow(
            [index, round(seconds, 3), hole.severity, hole.lane, hole.meters, *hole.box]
        )


def valid_container(path):
    # Only ordinary video containers. Never feed a playlist or a user URL to the decoder.
    with open(path, "rb") as fp:
        header = fp.read(16)
    return (
        header[4:8] in (b"ftyp", b"moov", b"mdat", b"wide")
        or (header[:4] == b"RIFF" and header[8:12] == b"AVI ")
        or header.startswith(b"\x1a\x45\xdf\xa3")
    )


def process_video(path, engine, calibration=None, *, voice=True, progress=None, max_frames=None):
    if not valid_container(path):
        raise ValueError("Please use a readable MP4, MOV, AVI, MKV or WebM video.")
    capture = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
    try:
        if not capture.isOpened():
            raise ValueError("Cannot open this video. Please re-export it as MP4.")
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or not 0.5 <= fps <= 240:
            raise ValueError("The video has an invalid frame rate.")
        total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if max_frames and total > max_frames:
            raise ValueError(f"Use a shorter clip (up to {max_frames} frames) or run locally.")
        with TemporaryDirectory() as temp:
            return _encode(
                Path(temp), capture, fps, total, engine, calibration, voice, progress, max_frames
            )
    finally:
        capture.release()


def _encode(folder, capture, fps, total, engine, calibration, voice, progress, max_frames):
    silent = folder / "silent.mp4"
    alerts = Alerts()
    output, writer = log_header()
    track = bytearray()
    index = positive = warnings = 0
    encoder = None
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if max_frames and index >= max_frames:
                raise ValueError(f"Use a shorter clip (up to {max_frames} frames) or run locally.")
            h, w = frame.shape[:2]
            if index == 0:
                shape = frame.shape
                if max_frames and w * h > 1920 * 1080:
                    raise ValueError("For the web demo, export the clip at 1080p or smaller.")
            elif frame.shape != shape:
                raise ValueError("Video dimensions changed during playback.")
            result = engine.analyze(frame, calibration)
            if not result.road:
                raise NotRoad(NO_ROAD)
            if encoder is None:
                encoder = subprocess.Popen(
                    [
                        ffmpeg,
                        "-loglevel",
                        "error",
                        "-f",
                        "rawvideo",
                        "-pix_fmt",
                        "bgr24",
                        "-s",
                        f"{w}x{h}",
                        "-r",
                        str(fps),
                        "-i",
                        "pipe:0",
                        "-an",
                        "-vf",
                        "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                        "-c:v",
                        "libx264",
                        "-threads",
                        "2",
                        "-preset",
                        "veryfast",
                        "-crf",
                        "19",
                        "-pix_fmt",
                        "yuv420p",
                        "-movflags",
                        "+faststart",
                        str(silent),
                    ],
                    stdin=subprocess.PIPE,
                )
            encoder.stdin.write(
                memoryview(result.image)
                if result.image.flags.c_contiguous
                else result.image.tobytes()
            )
            seconds = index / fps
            log_frame(writer, index, seconds, result.potholes)
            positive += bool(result.potholes)
            warning = alerts.update(result.potholes, seconds) if voice else None
            if warning:
                start = round(seconds * RATE) * 2
                track.extend(bytes(max(0, start - len(track))))
                track.extend(voice_pcm(warning))
                warnings += 1
            index += 1
            if progress:
                progress(index, total)
        if not index or (total > 0 and index < total - 1):
            raise ValueError("The video is empty or stopped decoding before the end.")
        # Freeze only the final frame if a spoken warning would otherwise be cut off.
        for _ in range(max(0, math.ceil(len(track) * fps / (2 * RATE)) - index)):
            encoder.stdin.write(
                memoryview(result.image)
                if result.image.flags.c_contiguous
                else result.image.tobytes()
            )
        encoder.stdin.close()
        if encoder.wait(timeout=60):
            raise RuntimeError("H.264 encoding failed.")
    finally:
        if encoder and encoder.poll() is None:
            encoder.kill()
            encoder.wait()
            encoder.stdin.close()
    video = silent
    if track:
        speech = folder / "warnings.wav"
        speech.write_bytes(wav_bytes(track))
        video = folder / "roadguard.mp4"
        subprocess.run(
            [
                ffmpeg,
                "-loglevel",
                "error",
                "-i",
                str(silent),
                "-i",
                str(speech),
                "-map",
                "0:v",
                "-map",
                "1:a",
                "-c:v",
                "copy",
                "-c:a",
                "aac",
                "-movflags",
                "+faststart",
                str(video),
            ],
            check=True,
            timeout=120,
        )
    return VideoResult(video.read_bytes(), output.getvalue(), index, positive, warnings)

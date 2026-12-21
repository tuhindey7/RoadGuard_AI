"""Local-only USB/RTSP/HTTP camera bridge and JSON API for a companion display."""

import argparse
import json
import os
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Condition, Event, Lock, Thread
from urllib.parse import urlsplit

# Keep the capture backend from logging RTSP URLs with embedded credentials.
os.environ.setdefault("OPENCV_FFMPEG_LOGLEVEL", "-8")
os.environ.setdefault("OPENCV_LOG_LEVEL", "SILENT")
import cv2

from src.alerts import Alerts, announcement, priority, voice_pcm, wav_bytes
from src.pipeline import ROOT, Pothole, RoadGuard
from src.roi_severity import Calibration

MAX_AGE = 1.6
DISPLAY = (ROOT / "src" / "display.html").read_bytes()


class Dashboard:
    def __init__(self, calibration=None):
        self.lock = Lock()
        self.calibration = calibration
        self.seq = self.event = 0
        self.reset("connecting")

    def reset(self, state):
        with self.lock:
            self.seq += 1
            self.state = state
            self.frame = self.sent = self.message = self.audio = None
            self.holes = []
            self.calibrated = False
            self.alerts = Alerts()
            self.stamp = time.monotonic()

    def publish(self, result, stamp):
        now = time.monotonic()
        if now - stamp > MAX_AGE:
            self.reset("delayed")
            return
        if not result.road:
            self.reset("no_road")
            return
        h, w = result.image.shape[:2]
        image = result.image
        if w > 1280:
            image = cv2.resize(image, (1280, round(h * 1280 / w)), interpolation=cv2.INTER_AREA)
        ok, jpg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if not ok:
            self.reset("unavailable")
            return
        with self.lock:
            self.seq += 1
            self.state = "active"
            self.frame = jpg.tobytes()
            self.dimensions = [w, h]
            self.calibrated = bool(
                self.calibration and (self.calibration.width, self.calibration.height) == (w, h)
            )
            self.stamp = stamp
            self.holes = sorted(result.potholes, key=priority, reverse=True)
            warning = self.alerts.update(self.holes, now)
            if warning:
                self.event += 1
                self.sent = now
                self.audio = wav_bytes(voice_pcm(warning))
                self.message = announcement(warning)
            elif not self.holes:
                self.sent = None

    def read(self, route):
        with self.lock:
            now = time.monotonic()
            state = self.state
            if state == "active" and now - self.stamp > MAX_AGE:
                state = "delayed"
            current = state == "active"
            warning = current and self.sent is not None and now - self.sent < 1.2
            if route == "/status.json":
                data = {
                    "state": state,
                    "frame_id": self.seq,
                    "calibrated": self.calibrated,
                    "potholes": [p.public() for p in self.holes] if current else [],
                }
                if current:
                    data["frame_size"] = self.dimensions
                    data["age_ms"] = int((now - self.stamp) * 1000)
                if warning:
                    data["warning"] = {
                        "id": self.event,
                        "text": self.message,
                        "audio": f"/warning/{self.event}.wav",
                    }
                return "application/json", json.dumps(data).encode()
            if route == "/frame.jpg" and current:
                return "image/jpeg", self.frame
            if warning and route == f"/warning/{self.event}.wav":
                return "audio/wav", self.audio
        return None


def server_for(dashboard, port):
    sample = wav_bytes(voice_pcm(Pothole((0, 0, 0, 0), "moderate")))
    static = {"/": ("text/html; charset=utf-8", DISPLAY), "/test.wav": ("audio/wav", sample)}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            host = self.headers.get("Host", "").split(":")[0].lower()
            if host not in ("127.0.0.1", "localhost"):
                self.send_error(403)
                return
            route = urlsplit(self.path).path
            answer = static.get(route) or dashboard.read(route)
            if answer is None:
                self.send_error(404)
                return
            mime, body = answer
            self.send_response(200)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def log_message(self, *args):
            pass

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def open_camera(source):
    if type(source) is int:
        cap = cv2.VideoCapture(source)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap
    return cv2.VideoCapture(
        source,
        cv2.CAP_FFMPEG,
        [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 5000, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 2500],
    )


def live(source, engine, dashboard, stop):
    """Keep one pending capture. A slow model cannot build a FIFO of old frames."""
    ready = Condition()
    pending = None
    generation = 0

    def capture():
        nonlocal pending, generation
        while not stop.is_set():
            cap = None
            try:
                cap = open_camera(source)
                while cap.isOpened() and not stop.is_set():
                    ok, frame = cap.read()
                    if not ok:
                        break
                    with ready:
                        pending = (frame, time.monotonic(), generation)
                        ready.notify()
            except cv2.error:
                pass
            finally:
                if cap is not None:
                    cap.release()
                with ready:
                    generation += 1
                    pending = None
                    dashboard.reset("disconnected")
            stop.wait(2)

    def pending_frame():
        return pending is not None

    reader = Thread(target=capture, daemon=True)
    reader.start()
    try:
        while not stop.is_set():
            with ready:
                if not ready.wait_for(pending_frame, timeout=0.5):
                    continue
                frame, stamp, session = pending
                pending = None
            result = engine.analyze(frame, dashboard.calibration)
            with ready:
                if session == generation:
                    dashboard.publish(result, stamp)
    finally:
        stop.set()
        reader.join(timeout=3)


def replay(path, engine, dashboard, stop):
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError("Cannot open the local recording.")
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        while not stop.is_set():
            ok, frame = cap.read()
            if not ok:
                break
            start = time.monotonic()
            result = engine.analyze(frame, dashboard.calibration)
            # Replay shows every frame, slowing playback to match inference.
            dashboard.publish(result, time.monotonic())
            stop.wait(max(0, 1 / fps - (time.monotonic() - start)))
    finally:
        cap.release()
    stop.wait(1.25)
    dashboard.reset("ended")
    stop.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--camera", type=int, help="USB camera number (default 0)")
    source.add_argument(
        "--stream", action="store_true", help="Read ROADGUARD_STREAM from the environment"
    )
    source.add_argument("--replay", type=Path, help="Local video for a parked test")
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--open", action="store_true", help="Open the display in the default browser")
    args = parser.parse_args()
    camera = args.camera or 0
    if args.stream:
        camera = os.environ.get("ROADGUARD_STREAM", "")
        if (
            urlsplit(camera).scheme not in ("rtsp", "rtsps", "http", "https")
            or not urlsplit(camera).hostname
        ):
            parser.error("Set ROADGUARD_STREAM to a compatible RTSP or HTTP(S) video feed.")
    if args.replay and not args.replay.is_file():
        parser.error("Choose an existing recording.")
    calibration = None
    if args.calibration:
        try:
            calibration = Calibration(**json.loads(args.calibration.read_text("utf-8")))
        except (OSError, ValueError, TypeError) as exc:
            parser.error(f"Invalid calibration file. {exc}")
    engine = RoadGuard()
    dashboard = Dashboard(calibration)
    stop = Event()
    with server_for(dashboard, args.port) as server:
        Thread(target=server.serve_forever, daemon=True).start()
        url = f"http://127.0.0.1:{server.server_port}/"
        print(
            f"RoadGuard preview   {url}   ·   {engine.detector.backend}   ·   Ctrl+C to stop",
            flush=True,
        )
        if args.open:
            webbrowser.open(url)
        try:
            if args.replay:
                replay(args.replay, engine, dashboard, stop)
            else:
                live(camera, engine, dashboard, stop)
        except KeyboardInterrupt:
            pass
        finally:
            stop.set()
            server.shutdown()


if __name__ == "__main__":
    main()

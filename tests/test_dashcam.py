"""Local camera transport checks without requiring a USB device in CI."""

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from types import SimpleNamespace
from urllib.error import HTTPError
from urllib.request import urlopen

import cv2
import numpy as np
import pytest

import dashcam
from src.pipeline import SAMPLE, Analysis, Pothole


def test_network_camera_reads_multipart_jpeg():
    image = cv2.imread(str(SAMPLE))
    jpeg = cv2.imencode(".jpg", image)[1].tobytes()

    class Camera(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.end_headers()
            header = f"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: {len(jpeg)}\r\n\r\n"
            try:
                for _ in range(5):
                    self.wfile.write(header.encode() + jpeg + b"\r\n")
            except (ConnectionResetError, BrokenPipeError):
                pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Camera) as server:
        Thread(target=server.serve_forever, daemon=True).start()
        try:
            cap = dashcam.open_camera(f"http://127.0.0.1:{server.server_port}/video.mjpg")
            try:
                for _ in range(2):
                    ok, frame = cap.read()
                    assert ok and frame.shape == image.shape
            finally:
                cap.release()
        finally:
            server.shutdown()


def test_display_event_audio_and_disconnect(monkeypatch):
    now = 100.0
    monkeypatch.setattr(dashcam, "time", SimpleNamespace(monotonic=lambda: now))
    dashboard = dashcam.Dashboard()
    result = Analysis(True, [Pothole((12, 50, 48, 86), "minor")], np.zeros((100, 100, 3), np.uint8))
    with dashcam.server_for(dashboard, 0) as server:
        Thread(target=server.serve_forever, daemon=True).start()

        def get(path):
            with urlopen(f"http://127.0.0.1:{server.server_port}" + path, timeout=5) as response:
                return response.read()

        try:
            assert b"Side panel only" in get("/")
            assert b"Show camera" in get("/?panel=1")
            assert get("/test.wav").startswith(b"RIFF")
            dashboard.publish(result, now)
            assert "warning" not in json.loads(get("/status.json"))
            now += 0.3
            dashboard.publish(result, now)
            data = json.loads(get("/status.json"))
            assert data["source"] == "camera" and data["state"] == "active"
            assert data["warning"]["text"] == "Potholes ahead. Minor."
            assert get(data["warning"]["audio"]).startswith(b"RIFF")
            assert get("/frame.jpg?frame=1").startswith(b"\xff\xd8")
            now += 2
            assert json.loads(get("/status.json"))["state"] == "delayed"
            dashboard.reset("disconnected")
            assert json.loads(get("/status.json"))["potholes"] == []
            for path in ["/frame.jpg", data["warning"]["audio"]]:
                with pytest.raises(HTTPError) as exc:
                    get(path)
                assert exc.value.code == 404
        finally:
            server.shutdown()


def test_demo_is_not_live_and_uses_no_usb_device():
    dashboard = dashcam.Dashboard(source="demo")

    def sample(frame):
        return Analysis(True, [Pothole((20, 25, 55, 60), "moderate")], frame)

    dashcam.demo(
        SimpleNamespace(analyze=sample), dashboard, SimpleNamespace(wait=lambda *args: False)
    )
    status = json.loads(dashboard.read("/status.json")[1])
    assert status["source"] == "demo"
    assert status["warning"]["text"] == "Potholes ahead. Moderate."

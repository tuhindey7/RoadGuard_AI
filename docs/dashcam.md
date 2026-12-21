# RoadGuard AI on a second display

[Project overview](../README.md) · [Local bridge](../dashcam.py) · [Browser display](../src/display.html)

**Use recorded footage or a parked test setup.** This is an experimental camera viewer. It can miss potholes, report false ones and show delayed information. Keep it separate from steering, braking and other vehicle controls.

![Replay on the local camera display with a compact warning panel and voice controls](dashcam-preview.png)

## 1. Start on Windows

1. Install Python 3.12. Download and extract the project ZIP, or clone the repository.
2. Open **Start-RoadGuard.bat** inside the project. The first run creates a project environment, installs dependencies and verifies the road model. Internet access is needed for setup.
3. Choose **1** for photo and video review or camera calibration. Try **2** or **3** for a USB camera. Choose **4** for a configured network camera.
4. Use **Test sound** while parked. **Enable voice** plays a test and allows future warnings. Use **Mute voice** to stop audio. Press Ctrl+C in the terminal to stop the program.

For other operating systems, or to start from a terminal, follow [Run locally](../README.md#run-locally) first. Then run one of these commands from the project folder.

```bash
python dashcam.py --camera 0 --open
python dashcam.py --camera 1 --open
python dashcam.py --replay "recording.mp4" --open
```

**A USB storage device only provides files.** For live USB, the dashcam must appear as a video camera to the operating system. If it only saves recordings, try replay mode. Replay processes frames sequentially and can run slower than the original video.

## 2. Use a network feed

Use a feed you control. Confirm that the camera supplies a direct RTSP or HTTP(S) video stream supported by your OpenCV/FFmpeg build. A vendor's web page or proprietary mobile app may require its own SDK. Set the URL in the same terminal session, replacing the example address. Keep credentials out of source code, screenshots and the hosted demo.

Windows PowerShell

```powershell
$env:ROADGUARD_STREAM = "rtsp://camera.local/live"
python dashcam.py --stream --open
```

macOS or Linux

```bash
export ROADGUARD_STREAM="http://camera.local/video.mjpg"
python dashcam.py --stream --open
```

The bridge keeps one pending frame. It clears its display if processing takes more than 1.6 seconds after capture, and retries disconnected cameras. The time it takes for a camera to deliver a frame is unknown. On-device buffering can cause additional delay. When using the live bridge, a missing road suppresses alerts until a road is recognized again.

## 3. Connect the display

| Display | How to use it |
| --- | --- |
| Second monitor or supported HDMI input | Extend or mirror the host computer's display and move the browser window onto it. |
| Narrow side display | Open **Side panel only** or visit [the panel](http://127.0.0.1:8765/?panel=1) on the same host. Enable voice on that panel. |
| Custom dashboard application | Consume the local JSON, JPEG and WAV endpoints below from a compatible host. |
| Factory head unit, CarPlay or Android Auto | This project supplies no native vehicle app. Support depends on the manufacturer and approved display interfaces. |

The bridge binds to **127.0.0.1**. The address always refers to the host running RoadGuard. A separate phone or head unit cannot open it directly over Wi-Fi. Use a supported display connection. Audio plays through the browser's selected output device. Please enable sound on only one display.

## 4. Enable approximate metres

1. Park on level ground in a closed test area. Fix the forward-facing camera with no sideways tilt. Turn off changing zoom, cropping or stabilization that shifts the image.
2. Measure two distances along the ground straight ahead from the point below the camera. Use two markers at measured distances between 2 and 60 m. Capture a frame showing both markers and the road.
3. Open **Calibrate** in the local review app and upload that frame. Move the two coloured guides to the bottom of the markers. Enter your actual measurements. The markers must be separated by at least 8% of the picture height.
4. Save **camera.json** next to **dashcam.py**. Select **Check a third measured marker**, position the violet guide on a third marker between the other two and compare the estimate with your measurement. If it disagrees, leave distance off and repeat setup. Repeat after changing cameras, mounts, field of view or resolution.
5. Start the bridge with calibration. The same file can be selected in the review app.

```bash
python dashcam.py --camera 0 --calibration camera.json --open
```

The bridge interpolates inverse distance between the two reference rows. It uses the bottom of the original detection, before the square is drawn. The number estimates forward ground distance from the camera. It is rounded to metres and describes the captured frame. It does not account for subsequent vehicle movement. Slopes, bends, bumps, lens distortion and inaccurate boxes affect it. Values outside the measured range or from a different frame resolution are withheld.

A voice example is **“Potholes ahead. 12 meters. Hazardous.”** Without a usable measurement the distance is omitted. Open **Dashcam** in the review app for a [50 m voice preview](voice.md). Size labels describe apparent image area. A distant large pothole can look small. No depth measurement is performed.

## 5. Build a compatible local client

All requests are read-only. The bridge stores a current frame and one short warning in memory. No recording is written by the live bridge.

| Request | Response |
| --- | --- |
| `GET /status.json` | State, frame ID, calibration status, current potholes and optional warning. Poll several times per second. |
| `GET /frame.jpg` | Latest annotated JPEG. Returns 404 if unavailable or stale. |
| `GET /warning/{id}.wav` | Current warning audio. Use the URL in the event and play each ID once. Expires after 1.2 seconds. |
| `GET /test.wav` | Fixed test audio for the parked sound check. |

Example response with an unmarked road and calibrated camera

```json
{
  "state": "active",
  "frame_id": 382,
  "calibrated": true,
  "frame_size": [1280, 720],
  "age_ms": 102,
  "potholes": [{"box": [490, 440, 606, 556], "severity": "hazardous", "meters": 12}],
  "warning": {"id": 7, "text": "Potholes ahead. 12 meters. Hazardous.", "audio": "/warning/7.wav"}
}
```

The square coordinates are left, top, right and bottom in source pixels. Scale them if your display resizes the frame. Optional fields are omitted without evidence. Only use results in the `active` state. Clear the panel and cancel old speech on disconnects or stale responses. An empty list means no pothole was detected. It cannot establish road safety.

For an embedded Python client, reuse the engine in your process.

```python
import cv2
from src.pipeline import RoadGuard

engine = RoadGuard()
frame = cv2.imread("road.jpg")
result = engine.analyze(frame)
if result.road:
    print([hole.public() for hole in result.potholes])
    cv2.imwrite("annotated.jpg", result.image)
```

## Troubleshooting

- **No road detected** — Show more of the road. Close-ups, glare, darkness and unusual viewpoints can fail the scene check. A mixed video is rejected if any decoded frame fails.
- **No lane text** — Both boundaries need local visible paint. Dashes, poor contrast, a single visible side or a pothole touching the boundary can suppress it.
- **No voice** — Enable voice after choosing the display mode. Check the audio output and test sound. A moving-camera warning needs two matching detections and has a cooldown.
- **No metres** — Verify the calibration resolution and reference range. Camera files cannot tell if a mount has moved.
- **Feed delayed** — Try a lower camera resolution, a lower-latency stream or GPU acceleration. Run `python benchmark.py` on the target computer. In a simulated feed on a test CPU, frame age sometimes exceeded one second. Test on recordings if the computer cannot keep up.
- **Model download unavailable** — On a connected machine run `python -m src.road_scene`. Copy the verified model at the printed path and set `ROADGUARD_SCENE_MODEL` to its location on the offline machine. Setup still needs Python packages and the repository model.

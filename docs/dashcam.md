# RoadGuard AI on a second display

[Project overview](../README.md) · [Local bridge](../dashcam.py) · [Browser display](../src/display.html)

**Use recorded footage or a parked test setup.** This is an experimental camera viewer. It can miss potholes, report false ones and show delayed information. Keep it separate from steering, braking and other vehicle controls.

![Replay on the local camera display with a compact warning panel and voice controls](dashcam-preview.png)

## 1. Try it without a camera

All processing runs on a computer. The hosted website shows the instructions and a preview. It cannot reach a camera connected to your car.

### Windows

1. Install **Python 3.12** with the Python launcher if you don’t have it yet. [Download the RoadGuard ZIP](https://github.com/tuhindey7/RoadGuard_AI/archive/refs/heads/main.zip).
2. Right-click the ZIP, select **Extract All**, then open the folder that contains **Start-RoadGuard.bat**.
3. Double-click **Start-RoadGuard.bat**. Keep the terminal open. The first run needs internet to install the software and verify the road model.
4. Press **5**. A browser should open with **Demo · Sample photo** above a road with coloured squares. If it does not open, copy the address printed in the terminal into the browser on that computer.
5. Click **Test sound**. You should hear “Potholes ahead. Moderate.” Try **Side panel only** and **Show camera**. This confirms the sample, display and audio path. It does not test your camera.
6. Press **Ctrl+C** in the terminal. Confirm **Y** if Windows asks whether to stop the batch job. Reopen the launcher and choose your input below.

### macOS and Linux

Install Python 3.12 and extract the same ZIP. Open a terminal inside the folder containing `dashcam.py`. Run each line in order.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python dashcam.py --demo --open
```

After checking the screen and sound, press **Ctrl+C**. Use a command below in the same terminal. If you open a new terminal, go back to the project folder and activate the environment again.

## 2. Choose your input

| What does the camera provide? | Windows menu | Terminal with the environment active |
| --- | --- | --- |
| USB webcam or PC camera mode | **2** for camera 0, **3** for camera 1 | `python dashcam.py --camera 0 --open` |
| Direct RTSP or HTTP(S) video feed | **4** | `python dashcam.py --stream --open` |
| A saved video on an SD card or USB drive | **6** | `python dashcam.py --replay "recording.mp4" --open` |

**USB camera.** Use a data cable and switch the camera to webcam or PC camera mode. Check that your computer’s Camera app shows the image, then close that app so RoadGuard can use the camera. If option 2 shows your laptop camera, stop it and try option 3. If the device only appears as a drive, use the recording option.

**Wi-Fi camera.** Join the camera’s network. Find the direct video address in the manual or camera settings. Choose 4 and paste that address into the local terminal. It stays hidden as you type. A vendor’s app or login page alone is insufficient. For automated local launches, the bridge also accepts the `ROADGUARD_STREAM` environment variable. Keep the address and credentials out of the hosted demo, code and screenshots.

**Saved recording.** Copy a road video to your computer. Choose 6, drag the file into the terminal or paste the full path, then press Enter. Look for **Recorded video**. Replay can slow down to show every frame.

**Confirm a live connection.** The screen should show **Camera connected**. If you see **Road not visible**, the camera is sending frames. Point it at a clearly visible road while parked. The software hides results until it recognizes a road. Use **Enable voice** to allow future alerts. This plays one test sound. Use **Mute voice** to stop it.

The live bridge keeps only the newest waiting frame, retries a lost connection and hides stale data after 1.6 seconds. A camera’s own buffer can add delay before RoadGuard receives a frame. The display explicitly distinguishes live input, recordings and the sample photo.

## 3. Connect the display

| Display | How to use it |
| --- | --- |
| Second monitor or supported HDMI input | Extend or mirror the host computer's display and move the browser window onto it. |
| Narrow side display | Open **Side panel only** or visit [the panel](http://127.0.0.1:8765/?panel=1) on the same host. Enable voice on that panel. |
| Custom dashboard application | Consume the local JSON, JPEG and WAV endpoints below from a compatible host. |
| Factory head unit, CarPlay or Android Auto | This project supplies no native vehicle app. Support depends on the manufacturer and approved display interfaces. |

The bridge binds to **127.0.0.1**. The address always refers to the host running RoadGuard. A separate phone or head unit cannot open it directly over Wi-Fi. Use a supported display connection. Audio plays through the browser's selected output device. Please enable sound on only one display.

## 4. What the voice says

The standard alert is **“Potholes ahead. Hazardous.”** The 50 m clip under **Dashcam** is an example of the voice. The public app and Windows launcher omit distance. A small-looking pothole can be far away, and its apparent size cannot establish depth.

For existing installations only, the local command still accepts `--calibration camera.json` with a previously measured file for the same fixed camera, mount, zoom and resolution. Distance is an estimate between the original measured rows. An incompatible resolution or a detection outside those rows suppresses it. Leave the file out if the setup has changed.

## 5. Build a compatible local client

All requests are read-only. The bridge stores a current frame and one short warning in memory. No recording is written by the live bridge.

| Request | Response |
| --- | --- |
| `GET /status.json` | Source (camera, replay or demo), state, frame ID, measured setup status, current potholes and optional warning. Poll several times per second. |
| `GET /frame.jpg` | Latest annotated JPEG. Returns 404 if unavailable or stale. |
| `GET /warning/{id}.wav` | Current warning audio. Use the URL in the event and play each ID once. Expires after 1.2 seconds. |
| `GET /test.wav` | Fixed test audio for the parked sound check. |

Example response with an unmarked road

```json
{
  "source": "camera",
  "state": "active",
  "frame_id": 382,
  "calibrated": false,
  "frame_size": [1280, 720],
  "age_ms": 102,
  "potholes": [{"box": [490, 440, 606, 556], "severity": "hazardous"}],
  "warning": {"id": 7, "text": "Potholes ahead. Hazardous.", "audio": "/warning/7.wav"}
}
```

The square coordinates are left, top, right and bottom in source pixels. Scale them if your display resizes the frame. Optional fields are omitted without evidence. For a live display, require both `source == "camera"` and `state == "active"`. Clear the panel and cancel old speech on disconnects or stale responses. An empty list means no pothole was detected. It cannot establish road safety.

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
- **Camera disconnected** — Check camera permissions, close other camera apps, and try the other camera number. For Wi-Fi, check the direct feed in a local video player.
- **Display port busy** — Stop the old process or add `--port 8766` to the command. Use the new address printed in the terminal.
- **Feed delayed** — Try a lower camera resolution, a lower-latency stream or GPU acceleration. Run `python benchmark.py` on the target computer. In a simulated feed on a test CPU, frame age sometimes exceeded one second. Test on recordings if the computer cannot keep up.
- **Model download unavailable** — On a connected machine run `python -m src.road_scene`. Copy the verified model at the printed path and set `ROADGUARD_SCENE_MODEL` to its location on the offline machine. Setup still needs Python packages and the repository model.

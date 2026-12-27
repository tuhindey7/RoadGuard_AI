# RoadGuard AI · Real-Time Pothole Detection & ADAS Warning System

[**Try the web demo**](https://roadguard-adas.streamlit.app/) · [Download ZIP](https://github.com/tuhindey7/RoadGuard_AI/archive/refs/heads/main.zip)

RoadGuard AI is an end-to-end computer vision and Advanced Driver Assistance System (ADAS) prototype that verifies road context, detects potholes on visible road surfaces, grades apparent hazard severity, and delivers offline spoken warnings across **photos, recorded video, USB webcams, and RTSP/HTTP network dashcams**.

![RoadGuard AI live display showing colour-coded pothole detections and telemetry side panel](docs/dashcam-preview.png)

## Key Capabilities

| Capability | Technical Summary |
| --- | --- |
| **Unified Multi-Source Pipeline** | Single Python/ONNX Runtime engine (`src/pipeline.py`) powering photo review, H.264 video export, USB webcams, and Wi-Fi/RTSP dashcams. |
| **Road-Scene Verification** | Uses **YOLOP** drivable-area segmentation (`src/road_scene.py`) to confirm road context and suppress off-road false positives, paired with a **MobileNetV3 Large** pavement classifier (`src/pavement.py`) for close-up photos. |
| **YOLO26s Pothole Detector** | Single-class **YOLO26s** (`640 x 640`, `36.3 MB` ONNX) trained on a deduplicated **7,038-image** multi-source dataset spanning Indian, European, Japanese, and multi-weather roads. |
| **Severity & Lane Localization** | Grades apparent hazard size (**minor**, **moderate**, **hazardous**) and checks contrasting white/yellow painted lane boundaries (**inside lane** / **outside lane**) without extrapolating across gaps. |
| **Offline Voice Alerts** | Pre-rendered 16 kHz PCM voice cues (`assets/voice.npz`) with two-frame confirmation, severity priority escalation, and cooldown gating—zero cloud TTS latency. |
| **Interactive Review & Export** | Client-side severity filtering (`All`, `Hazardous`, `Moderate`, `Minor`, `Original`), view-specific PNG downloads, H.264 MP4 export with synchronized speech, and structured CSV detection logs. |

> **Research Prototype Notice:** RoadGuard AI is an academic/research ADAS prototype intended for recorded footage and parked evaluation. Apparent bounding-box area does not measure physical pothole depth, and the software does not control a vehicle.

## System Architecture

```text
Input (Photo / Video / USB Webcam / RTSP Dashcam)
   |
   +--> 1. Road Scene Gate (src/road_scene.py)
   |       YOLOP 320x320 ONNX -> drivable surface mask + lane line segmentation
   |       (Photo mode fallback: MobileNetV3 pavement classifier in src/pavement.py)
   |
   +--> 2. Pothole Detection (src/detector.py)
   |       YOLO26s 640x640 ONNX Runtime (CPU / DirectML / CUDA) + NMS + optional zoom crops
   |
   +--> 3. Spatial & Lane Filtering (src/pipeline.py, src/roi_severity.py)
   |       Road-surface overlap gate (>=15%), nested-box suppression, HSV/top-hat lane paint check,
   |       apparent-area severity grading (<0.002 minor, <0.009 moderate, >=0.009 hazardous)
   |
   +--> 4. Rendering, Alerts & Export (src/annotations.py, src/alerts.py, src/video_processor.py)
           High-contrast square HUD overlays, two-frame confirmed offline WAV alerts, MP4 + CSV export
```

## Quick Start

### Windows One-Click Launcher
1. Install **Python 3.12**, [download the repository ZIP](https://github.com/tuhindey7/RoadGuard_AI/archive/refs/heads/main.zip), and extract it.
2. Double-click `Start-RoadGuard.bat` (or `Start-RoadGuard-v3.bat`) and select **5** to run the offline sample road and voice test.

### Manual Setup (Windows, macOS, Linux)
```bash
git clone https://github.com/tuhindey7/RoadGuard_AI
cd RoadGuard_AI
python -m venv .venv
```
Activate the virtual environment (`.\.venv\Scripts\Activate.ps1` on Windows PowerShell, or `source .venv/bin/activate` on macOS/Linux):
```bash
python -m pip install -r requirements.txt
python -m src.road_scene
python -m streamlit run app.py
```
For live camera input, run `python dashcam.py --demo --open` or `python dashcam.py --camera 0 --open`. For optional Windows GPU acceleration, replace `onnxruntime` with `onnxruntime-directml`. To switch between model versions, set `ROADGUARD_MODEL=v2` (YOLO11s) or `ROADGUARD_MODEL=v3` (default YOLO26s).

## Model Evolution

| Release | Backbone | Input Size | ONNX Size | Training Data | Notes |
| --- | --- | ---: | ---: | --- | --- |
| **v3 (Current)** | **YOLO26s** | 640 x 640 | 36.3 MB | **7,038 views** (7 sources + 1,658 hard negatives) | Active default; relaxed road-overlap (`0.15`) & close-up (`0.20`) gates. |
| v3 (Initial Base) | YOLO26n | 672 x 672 | 9.8 MB | 4,707 views (5 sources) | Earlier nano checkpoint (50.5% photo F1 / 39.9% single-frame F1 on 396 held-out images). |
| v2 | YOLO11s | 768 x 768 | 36.2 MB | Multi-class road hazards | Legacy fallback (`ROADGUARD_MODEL=v2`); 34.5% photo F1 / 35.3% single-frame F1 on the same holdout. |

Detailed evaluation methodology, split audits, and per-source metrics are documented in [metrics/v3/README.md](metrics/v3/README.md) and [training/README.md](training/README.md).

## Verification & Testing

Every push runs automated CPU inference, pipeline geometry, media validation, alert cooldown, and model checksum tests via GitHub Actions:

```bash
python -m pip install pytest
python -m pytest -q
python debug_detector.py
python benchmark.py
```

## Repository Structure

```text
RoadGuard_AI/
├── app.py                  # Streamlit web application (Photo, Video, Dashcam setup)
├── dashcam.py              # Local HTTP/MJPEG/WAV bridge for USB & RTSP dashcams
├── benchmark.py            # End-to-end latency benchmark & Streamlit Cloud entrypoint
├── debug_detector.py       # Model contract & sample prediction inspector
├── models/
│   ├── best_v3.onnx        # Active YOLO26s pothole detector (640x640)
│   ├── best_v2.onnx        # Legacy YOLO11s detector (768x768)
│   └── pavement.onnx       # MobileNetV3 Large photo surface verifier
├── src/                    # Core inference, road segmentation, lane/severity & UI modules
├── training/               # Verified multi-source dataset downloader, split builder & trainers
├── tests/                  # Automated pytest suite (CI)
├── docs/                   # Dashcam guide, voice alert notes & licenses
└── metrics/                # Evaluation reports, PR/F1 curves & split audits
```

## Credits & Licenses

- **Detector & Datasets:** Ultralytics YOLO26 and public pothole datasets (RDD2022 India & Japan, Italian Road Damage, MWPD, Dashcam, Segmentation, IIT Madras)—see [training/README.md](training/README.md#sources-and-terms) for full attributions and licenses.
- **Road Segmentation:** YOLOP 320 x 320 ONNX model by the Hust Visual Learning Team ([MIT License](docs/YOLOP-LICENSE.txt)).
- **Voice & Typography:** Offline voice cues via Charvi / Oomni Mithi v1 Edge ([docs/voice.md](docs/voice.md)); UI labels rendered with [Inter Bold](assets/fonts/OFL.txt).

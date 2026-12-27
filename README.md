# RoadGuard AI · Pothole detection for road footage

[**Try the web demo**](https://roadguard-adas.streamlit.app/) · [Dashcam setup](docs/dashcam.md) · [Run locally](#run-locally) · [Model results](#model-results) · [Training data and code](training/README.md)

RoadGuard AI checks that a camera can see a road, finds potholes on the visible road surface and shows **one square per detected pothole**. The same Python pipeline handles photos, video, a USB webcam or a compatible network dashcam.

**Version 3** uses a YOLO26n detector trained specifically for potholes. A second model checks pavement in photos, including close-ups where the road layout is hard to see. The default scan uses the full photo. Turn on **Check two zoomed views** to try additional crops. The footer identifies the model used for each scan.

**Try it in one click.** Open the demo and select **Try Sample Road Photo**. Choose **Hazardous** to isolate the largest candidates or **Original** to compare the unmarked photo. Switching views works in the browser without sending the photo again. **Save this view** exports the selection. **Download full photo** and **Download all detections** include all candidates in a PNG or CSV. Open **Dashcam** to play a 50 m example. The road in the sample has no clear lane boundaries, so the labels show size alone.

![RoadGuard AI local display showing a recorded road, colour-coded squares and a side panel](docs/dashcam-preview.png)

*Local dashboard in sample mode. The live pipeline uses one detector pass, while photo review can check two extra crops. Counts are predictions. The photo has no verified pothole count.*

## What the software does

| Input or condition | Result |
| --- | --- |
| Road photo with no detections | Accepts the road and reports no potholes detected. |
| Missing road evidence | Shows “This is not a picture or video of a road.” Uploaded video is checked frame by frame. |
| Small, medium or large apparent area | Shows **minor**, **moderate** or **hazardous** above the square. No confidence percentages appear in results. |
| Two clear lane markings beside the pothole | Adds **inside lane** or **outside lane**. Gaps, one-sided markings and ambiguous boundaries suppress the lane label. |
| Repeated detection in video | Plays a local warning such as “Potholes ahead. Moderate.” Only an existing measured setup on the local bridge can add a distance. |
| Compatible camera and display | The local bridge provides a camera view, a compact side panel and JSON, JPEG and WAV endpoints. |

**Research prototype.** The camera and model can miss hazards or raise false alarms. Apparent size varies with distance. The software cannot determine a pothole’s depth, a safe route or whether a driver has time to react. Use recordings or a parked test setup. This project does not control a vehicle.

## Run locally

On Windows with Python 3.12, [download the ZIP](https://github.com/tuhindey7/RoadGuard_AI/archive/refs/heads/main.zip), choose **Extract All** and double-click **Start-RoadGuard.bat**. Choose **5** to test the display and sound without a camera. The [dashcam guide](docs/dashcam.md) explains USB, Wi-Fi, recordings and second screens.

For a manual setup, clone the repository and create an environment.

```bash
git clone https://github.com/tuhindey7/RoadGuard_AI.git
cd RoadGuard_AI
python -m venv .venv
```

Activate it with `.\.venv\Scripts\Activate.ps1` on Windows PowerShell or `source .venv/bin/activate` on macOS and Linux.

```bash
python -m pip install -r requirements.txt
python -m src.road_scene
python -m streamlit run app.py
```

The first run downloads the pinned 31.8 MB road model and verifies its SHA-256 checksum. The pothole detectors, photo classifier and offline voice clips are included. For live input, run the bridge on the computer attached to the camera.

```bash
python dashcam.py --demo --open
# Stop the sample with Ctrl+C before starting a camera.
python dashcam.py --camera 0 --open
```

Both launchers use v3 by default. To run v2, set `$env:ROADGUARD_MODEL="v2"` in PowerShell or `export ROADGUARD_MODEL=v2` in a POSIX shell before starting the app or the bridge. Restart the process after a change. Remove the override or set it to `v3` to switch back. The [v3 launcher](Start-RoadGuard-v3.bat) always selects v3.

On Windows, GPU acceleration is optional. Use a compatible DirectML runtime in place of the CPU package in your virtual environment.

```powershell
python -m pip uninstall -y onnxruntime
python -m pip install onnxruntime-directml
python benchmark.py
```

## How it works

1. **Verify the road.** [YOLOP](src/road_scene.py) predicts drivable area and markings. Video and dashcam require a connected road region in the lower view. Photos also pass through a [MobileNetV3 pavement check](src/pavement.py). When YOLOP cannot see the layout, the photo path requires strong pavement evidence in the full image and around a confident detection. These close-ups get no lane or distance labels.
2. **Detect potholes.** The [YOLO26n detector](src/detector.py) runs through ONNX Runtime. Its single class maps to the existing pothole ID 1. Photos can include two extra crops. Overlapping detections are suppressed and [filtered for road support](src/pipeline.py).
3. **Read local lane paint.** [Lane analysis](src/roi_severity.py) checks visible, contrasting white or yellow paint in the segmentation. Both sides must be present at the pothole’s centre row. It never projects a lane across a gap.
4. **Estimate apparent size.** The original detection area divided by frame area sets apparent size. Below 0.002 is minor, 0.002 to below 0.009 is moderate, and 0.009 or above is hazardous. These are display heuristics. Photo and video review report severity without a distance.
5. **Speak and export.** [Alerts](src/alerts.py) need a matching detection in successive frames, prioritize likely relevant hazards and limit repeated speech. [Video export](src/video_processor.py) produces H.264 MP4 and CSV. Speech replaces the source audio. The last frame can be held briefly to finish a warning. The hosted app accepts up to 900 frames at 1080p. Local replay is available for longer recordings.

## Verification

```bash
python -m pip install pytest
python -m pytest -q
python quick_test.py
python benchmark.py
```

The tests cover real CPU inference on the bundled road sample, local photo filters, rotated uploads, lane gaps, invalid media, mixed video, existing distance bounds, duplicate warnings, audio data, square geometry, a simulated network camera, stale displays and the Streamlit entry point. The hosted deployment starts [benchmark.py](benchmark.py), which forwards to [app.py](app.py) under Streamlit. From the terminal, the benchmark times the current road check, detection and drawing together.

## Model results

The [v3 detector](models/best_v3.onnx) uses the best checkpoint from 28 epochs on 4,707 training views from five sources. The 672 × 672 export is 9.8 MB, down from 38.0 MB for v2. Photo review also uses an 11.9 MB [pavement classifier](models/pavement.onnx). Video and dashcam skip that classifier.

On the same 396 held-out images with 712 labelled potholes, the default photo scan found **96 more potholes with 95 fewer false detections** than v2. Video uses stricter road checks. On those same images it found 38 more potholes and made 29 more false detections. Each match requires at least 50% intersection over union.

| Mode | Model | Precision | Recall | F1 | Matches | False detections | Misses |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Photo | v2 | 42.5% | 29.1% | 34.5% | 207 | 280 | 505 |
| Photo | v3 | 62.1% | 42.6% | 50.5% | 303 | 185 | 409 |
| Single frame | v2 | 52.3% | 26.7% | 35.3% | 190 | 173 | 522 |
| Single frame | v3 | 53.0% | 32.0% | 39.9% | 228 | 202 | 484 |

These figures measure the complete detection pipeline before square drawing and voice alerts. A missed pothole can still be dangerous. The test does not establish real-world driving safety.

[Read the evaluation and limitations](metrics/v3/README.md) · [Reproduce the training and evaluation](training/README.md)

### Historical v1 and v2 results

YOLO11s was fine-tuned on **7,969 images** combining Indian Roads, Wet/Dry Potholes and RDD2022 India D40, with 13,983 pothole annotations. The historical training results below cover all three underlying classes. The app displays only potholes. These results predate the road filter, lane checks and speech pipeline.

| Model | Input | ONNX size | Dataset | Test images | mAP@50 |
| --- | --- | ---: | --- | ---: | ---: |
| v1 · YOLO11n | 640 × 640 | 10.2 MB | Indian Roads | 224 | 86.7% |
| v2 · YOLO11s | 768 × 768 | 36.2 MB | Three sources | 401 | 83.1% |

The test sets differ, so the scores cannot establish which model performs better on the same roads. The project also reports 80.8% mAP@50 for v2 on Indian-only data.

### v2 performance by class

| Class | Instances | Precision | Recall | AP@50 | AP@50–95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Speed-breaker | 70 | 88.8% | 90.8% | 93.4% | 53.3% |
| Unpaved road | 86 | 86.4% | 75.6% | 86.9% | 58.3% |
| Pothole | 725 | 78.1% | 56.1% | 69.1% | 40.6% |
| **All classes** | **881** | **84.4%** | **74.2%** | **83.1%** | **50.7%** |

Potholes account for 725 of 881 annotations. The historical v2 detector found 56.1% of them at the reported operating point.

[Training curves](metrics/v2/results.png) · [Precision–recall curve](metrics/v2/BoxPR_curve.png) · [Confusion matrix](metrics/v2/confusion_matrix_normalized.png)

## Inference speed

These historical detector-only timings use a fixed synthetic 720p frame. They exclude road segmentation, decoding, speech and dashboard rendering. The public demo uses CPU inference and its response time varies.

| Model | CPU, single pass | CPU, zoom | GTX 1650, single pass | GTX 1650, zoom |
| --- | ---: | ---: | ---: | ---: |
| v1 | 17.5 FPS | 6.3 FPS | 30.4 FPS | 15.6 FPS |
| v2 | 4.6 FPS | 1.6 FPS | 29.5 FPS | 10.1 FPS |

## Sources and acknowledgements

- [Training sources, model credits and license information](training/README.md#sources-and-terms) cover YOLO26, the pavement classifier and the evaluation datasets.
- The [YOLOP 320 × 320 ONNX model](https://github.com/hustvl/YOLOP/blob/8d8f68df318c71f01d6f813c024df646c7d1978f/weights/yolop-320-320.onnx) is provided by the Hust Visual Learning Team under the [MIT license](docs/YOLOP-LICENSE.txt).
- The [offline voice alerts](docs/voice.md) use Charvi from Oomni Mithi v1 Edge. A short pause separates location and severity. Camera data stays out of the speech generator.
- [Inter Bold](assets/fonts/OFL.txt) provides the local display font and the high-contrast [image labels](src/annotations.py). For small photos the app renders annotations at higher resolution. CSV coordinates always refer to the original image.

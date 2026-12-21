# RoadGuard AI · Pothole detection for road footage

[**Try the web demo**](https://roadguard-adas.streamlit.app/) · [Dashcam setup](docs/dashcam.md) · [Run locally](#run-locally) · [Model results](#model-results)

RoadGuard AI checks that a camera can see a road, finds potholes on the visible road surface and shows **one square per detected pothole**. The same Python pipeline handles photos, video, a USB webcam or a compatible network dashcam.

**Try it in one click.** Open the demo and select **Try Sample Road Photo**. Choose **Hazardous** to isolate the largest candidates or **Original** to compare the unmarked photo. Switching views works in the browser without sending the photo again. Download the selected view or the full CSV. Open **Dashcam** to play a 50 m example. The road in the sample has no clear lane boundaries, so the labels show size alone.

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

The first run downloads the pinned 31.8 MB road model and verifies its SHA-256 checksum. The pothole model and offline voice clips are included. For live input, run the bridge on the computer attached to the camera.

```bash
python dashcam.py --demo --open
# Stop the sample with Ctrl+C before starting a camera.
python dashcam.py --camera 0 --open
```

On Windows, GPU acceleration is optional. Use a compatible DirectML runtime in place of the CPU package in your virtual environment.

```powershell
python -m pip uninstall -y onnxruntime
python -m pip install onnxruntime-directml
python benchmark.py
```

## How it works

1. **Verify the road.** [YOLOP](src/road_scene.py) predicts drivable area and markings independently of the pothole model. A connected road region must have strong support in the lower view. The system rejects uncertain scenes, including some legitimate close-ups. Live alerts pause if the road disappears.
2. **Detect potholes.** The [YOLO11s detector](src/detector.py) runs through ONNX Runtime. Only class 1 is used. Photos can include two extra crops. Overlapping detections are suppressed and [filtered for road support](src/pipeline.py).
3. **Read local lane paint.** [Lane analysis](src/roi_severity.py) checks visible, contrasting white or yellow paint in the segmentation. Both sides must be present at the pothole’s centre row. It never projects a lane across a gap.
4. **Estimate apparent size.** The original detection area divided by frame area sets apparent size. Below 0.002 is minor, 0.002 to below 0.009 is moderate, and 0.009 or above is hazardous. These are display heuristics. Photo and video review report severity without a distance.
5. **Speak and export.** [Alerts](src/alerts.py) need a matching detection in successive frames, prioritize likely relevant hazards and limit repeated speech. [Video export](src/video_processor.py) produces H.264 MP4 and CSV. Speech replaces the source audio. The last frame can be held briefly to finish a warning. The hosted app accepts up to 900 frames at 1080p. Local replay is available for longer recordings.

## Verification

```bash
python -m pip install pytest
python -m pytest -q
python quick_test_v2.py
python benchmark.py
```

The tests cover real CPU inference on the bundled road sample, local photo filters, rotated uploads, lane gaps, invalid media, mixed video, existing distance bounds, duplicate warnings, audio data, square geometry, a simulated network camera, stale displays and the Streamlit entry point. The hosted deployment starts [benchmark.py](benchmark.py), which forwards to [app.py](app.py) under Streamlit. From the terminal, the benchmark times the current road check, detection and drawing together.

## Model results

I fine-tuned YOLO11s on **7,969 images** combining Indian Roads, Wet/Dry Potholes and RDD2022 India D40, with 13,983 pothole annotations. The historical training results below cover all three underlying classes. The app displays only potholes. These results predate the road filter, lane checks and speech pipeline.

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

**Pothole recall is the main limitation.** Potholes account for 725 of 881 annotations, yet the model detects only 56.1% at the reported operating point. A useful next test would measure recall separately for small and large potholes on wet and dry roads.

[Training curves](metrics/v2/results.png) · [Precision–recall curve](metrics/v2/BoxPR_curve.png) · [Confusion matrix](metrics/v2/confusion_matrix_normalized.png)

## Inference speed

These historical detector-only timings use a fixed synthetic 720p frame. They exclude road segmentation, decoding, speech and dashboard rendering. The public demo uses CPU inference and its response time varies.

| Model | CPU, single pass | CPU, zoom | GTX 1650, single pass | GTX 1650, zoom |
| --- | ---: | ---: | ---: | ---: |
| v1 | 17.5 FPS | 6.3 FPS | 30.4 FPS | 15.6 FPS |
| v2 | 4.6 FPS | 1.6 FPS | 29.5 FPS | 10.1 FPS |

## Sources and acknowledgements

- The [YOLOP 320 × 320 ONNX model](https://github.com/hustvl/YOLOP/blob/8d8f68df318c71f01d6f813c024df646c7d1978f/weights/yolop-320-320.onnx) is provided by the Hust Visual Learning Team under the [MIT license](docs/YOLOP-LICENSE.txt).
- The [offline voice alerts](docs/voice.md) use Charvi from Oomni Mithi v1 Edge. A short pause separates location and severity. Camera data stays out of the speech generator.
- [Inter Bold](assets/fonts/OFL.txt) provides the local display font and the high-contrast [image labels](src/annotations.py). For small photos the app renders annotations at higher resolution. CSV coordinates always refer to the original image.

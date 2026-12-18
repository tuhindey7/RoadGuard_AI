# RoadGuard AI · Road hazard detection for Indian roads

[**Try the live demo**](https://roadguard-adas.streamlit.app/) · [Model results](#model-results) · [Inference speed](#inference-speed) · [Run locally](#run-locally)

RoadGuard AI detects potholes, speed-breakers and unpaved roads in dashcam footage. It highlights hazards inside a configurable driving corridor and exports annotated video and frame-by-frame detections for review.

I fine-tuned YOLO11s on a combined dataset of **7,969 images**, exported the model to ONNX and built a Streamlit app that runs on cloud CPUs and local GPUs.

| Model v2 result | How it was measured |
| --- | --- |
| **83.1% mAP@50** | Three hazard classes across 401 held-out images |
| **29.5 FPS** | Single-pass prediction on a 720p frame using a laptop GTX 1650 with DirectML |
| **6.4× speedup** | Prediction time fell from 218.1 ms on CPU to 33.9 ms on the same laptop’s GPU |

**Try it in one click.** Open the demo and select **Try Sample Road Photo**. Toggle **Horizon-Zoom** to see how two extra crops affect small-object detection and processing time.

![Same road scene with one in-lane box from YOLO11n on the left and six from YOLO11s on the right](docs/roadguard-comparison.jpg)

*On this sample, v1 predicted 1 pothole and v2 predicted 20. The comparison shows only predictions inside the corridor, 1 and 6 respectively. The scene has no ground-truth count, so these numbers illustrate model behavior rather than accuracy.*

## Engineering decisions

- **Broader training data.** The first model missed clusters of potholes on wet roads. For v2, I combined Indian Roads, Wet/Dry Potholes and RDD2022 India D40, bringing the corpus to 13,983 pothole annotations.
- **Small-object detection.** The [detector](src/detector.py) can scan two overlapping crops alongside the full frame. It maps the boxes back to the original image and removes duplicates within each class. Zoom defaults to on for photos and off for video to preserve throughput.
- **Lane filtering.** The [scoring module](src/roi_severity.py) checks whether the bottom center of each box falls inside a trapezoid. It scores in-lane detections using image position, apparent area and hazard class.
- **Deployment.** The [Streamlit dashboard](app.py) uses OpenCV and ONNX Runtime for inference without a PyTorch runtime dependency. Users can download annotated images, MP4 video and CSV logs.

## Model results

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

These are reported local prediction rates on a fixed synthetic 720p frame. They exclude video decoding and dashboard rendering. The public demo uses CPU inference and its response time varies.

| Model | CPU, single pass | CPU, zoom | GTX 1650, single pass | GTX 1650, zoom |
| --- | ---: | ---: | ---: | ---: |
| v1 | 17.5 FPS | 6.3 FPS | 30.4 FPS | 15.6 FPS |
| v2 | 4.6 FPS | 1.6 FPS | 29.5 FPS | 10.1 FPS |

## Run locally

Both [ONNX models](models/) and the [sample photo](assets/test_images/) are included.

```bash
git clone https://github.com/tuhindey7/RoadGuard_AI.git
cd RoadGuard_AI
python -m venv .venv
```

Activate the environment with `.\.venv\Scripts\Activate.ps1` in Windows PowerShell or `source .venv/bin/activate` on macOS and Linux.

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

For optional Windows GPU acceleration, replace the CPU runtime inside the virtual environment.

```powershell
python -m pip uninstall -y onnxruntime
python -m pip install onnxruntime-directml
python -m streamlit run app.py
```

Check **Active Backend** in the sidebar to confirm which runtime is in use.

> **Research prototype.** The corridor assumes a forward-facing camera and a roughly straight road. Severity scores do not measure pothole depth or stopping distance. Do not use the demo for driving decisions.

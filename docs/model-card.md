# RoadGuard AI model card

[Project](../README.md) · [Training curves](../metrics/v2/results.png) · [Precision–recall curve](../metrics/v2/BoxPR_curve.png) · [Normalized confusion matrix](../metrics/v2/confusion_matrix_normalized.png)

## Intended use

Explore road-surface detections in photos and recorded footage. The model predicts three visual classes. The lane overlay assumes a forward-facing camera and a roughly straight road. Curves, slopes, camera movement and unusual mounting angles can shift the projected corridor away from the actual lane.

A missed detection can leave the display empty. The system cannot establish that a road is safe, measure pothole depth or estimate braking distance. Severity is a display heuristic. It has no calibration against collision outcomes.

## Data and evaluation

| Export | Input | Reported corpus | Reported test split | mAP@50 | mAP@50–95 |
| --- | --- | --- | --- | ---: | ---: |
| [v1 · YOLO11n](../models/best.onnx) | 640 × 640 | Indian Roads, 4,462 images | 224 images, 296 instances | 86.7% | 52.5% |
| [v2 · YOLO11s](../models/best_v2.onnx) | 768 × 768 | Indian Roads, Wet/Dry Potholes and RDD2022 India D40, 7,969 images | 401 images, 881 instances | 83.1% | 50.7% |

The v2 corpus contains 13,983 reported pothole annotations. The test sets differ, so the two headline scores cannot isolate the effect of changing architecture, resolution or training data. A controlled comparison needs the same held-out scenes, label policy and evaluation settings for both models.

### v2 results by class

| Class | Instances | Precision | Recall | AP@50 | AP@50–95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Speed-breaker | 70 | 88.8% | 90.8% | 93.4% | 53.3% |
| Pothole | 725 | 78.1% | 56.1% | 69.1% | 40.6% |
| Unpaved road | 86 | 86.4% | 75.6% | 86.9% | 58.3% |
| **Macro average** | **881 total** | **84.4%** | **74.2%** | **83.1%** | **50.7%** |

Potholes account for 82.3% of annotations. Each class contributes equally to mean AP, so the headline score can obscure the lower pothole recall. The next useful evaluation would stratify pothole recall by box size and wet versus dry conditions, then measure false positives per frame with zoom on and off.

These figures come from the original project evaluation. The repository includes exported weights and training plots. Recomputing AP requires the original images, labels, exact split manifests and evaluation configuration, which are absent here. The sample tests check inference behavior only. The reported precision and recall may differ at the dashboard’s operating thresholds.

## Inference settings

- Class IDs and default app confidence thresholds are 0 for speed-breakers (0.30), 1 for potholes (0.20) and 2 for unpaved roads (0.45). Disable per-class thresholds to apply one global cutoff.
- Zoom runs the full frame and two crops spanning 25–85% of frame height and 0–60% or 40–100% of width. Class-wise suppression uses an IoU threshold of 0.45.
- The lane filter uses the bottom center of each box. The score combines 60% normalized vertical proximity and 40% normalized box area, scaled by class weight. Medium starts at 0.34 and high at 0.62. Video telemetry uses LOW for lower-scoring in-lane detections and NONE when none qualify.

## Latency protocol

Historical prediction measurements used a fixed synthetic 1280 × 720 frame. The original comparison timed 10 single-pass and 5 tiled iterations. CPU model and driver versions were not recorded.

| Model | CPU single | CPU tiled | GTX 1650 DirectML single | GTX 1650 DirectML tiled |
| --- | ---: | ---: | ---: | ---: |
| v1 | 57.1 ms | 159.8 ms | 32.9 ms | 64.0 ms |
| v2 | 218.1 ms | 619.2 ms | 33.9 ms | 98.8 ms |

The reported **6.4×** speedup compares v2 single-pass CPU and DirectML prediction latency (218.1 / 33.9). Network, video decoding and Streamlit rendering add overhead.

Run these commands from the project root to collect fresh measurements.

```bash
python benchmark.py --model models/best.onnx --cpu --runs 100 > v1-cpu.json
python benchmark.py --cpu --runs 100 > v2-cpu.json
python benchmark.py --runs 100 > v2-auto.json
python benchmark.py --zoom --runs 100 > v2-zoom.json
```

Check the actual provider in each report. Automatic selection can fall back to CPU. Use the same machine, power settings, frame and run count for comparisons. Add `--image assets/test_images/dangerous-potholes-in-the-asphalt-rural-road-road-damage.webp` for a real 612 × 408 frame.

Each timing series discards five warmup calls by default. The **predict** series includes preprocessing, graph execution and postprocessing. **predict_roi_hud** repeats prediction and adds lane scoring and rendering. Both exclude model loading, disk I/O and the web UI. FPS is 1,000 divided by mean milliseconds per frame.

# RoadGuard AI

[![Inference tests](https://github.com/tuhindey7/RoadGuard_AI/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/tuhindey7/RoadGuard_AI/actions/workflows/tests.yml)

**[Try the Streamlit demo](https://roadguard-adas.streamlit.app/) · [Model card](docs/model-card.md) · [Benchmark code](benchmark.py) · [Tests](tests/)**

RoadGuard AI detects potholes, speed-breakers and unpaved roads in dashcam footage. It combines a fine-tuned YOLO11 detector with a configurable lane region to highlight hazards in the vehicle’s projected path. The app exports annotated video and frame-level CSV data.

| v2 detection quality | v2 prediction speed | Main limitation |
| --- | --- | --- |
| **83.1% mAP@50** on 401 test images | **29.5 FPS** on a GTX 1650 with DirectML, single pass | **56.1% pothole recall** on the merged test set |

These are reported results from separate evaluation and timing runs. The [model card](docs/model-card.md) explains the test split, hardware and measurement limits.

![RoadGuard v2 showing in-lane pothole predictions on a sample road](assets/demo_hud.jpg)

*Select **Try Sample Road Photo** in the demo. Toggle **Horizon zoom** to see how extra crops affect the predictions. This research prototype is unsuitable for driving decisions.*

## Why a second model?

The first model missed many visible potholes in crowded road scenes. For v2, I expanded the dataset from 4,462 to 7,969 images across three sources, switched from YOLO11n at 640 px to YOLO11s at 768 px and added optional overlapping crops for small objects.

![v1 and v2 predictions on the same road, with identical threshold settings](assets/compare_dangerous-potholes-in-the-as.jpg)

On this image, v1 produced **1 pothole prediction** and v2 produced **20**, including **6 inside the lane region**. The preview shows only in-lane boxes. The image has no reference count. More predictions can include false positives, and the experiment changed several variables at once.

The cost of extra crops is measurable. On the GTX 1650, v2 dropped from **29.5 to 10.1 FPS** with zoom enabled. The dashboard defaults to zoom for still images and a single pass for video.

## How it works

1. [Detection](src/detector.py) letterboxes each frame, runs ONNX Runtime and maps boxes back to the source resolution. Zoom adds two overlapping crops. Per-class non-maximum suppression merges duplicate predictions.
2. [Lane filtering and severity](src/roi_severity.py) tests each box’s bottom center against a trapezoid. A heuristic combines image position, apparent size and class weight.
3. [Rendering](src/video_processor.py) prioritizes high-scoring labels. The [Streamlit app](app.py) supports photos, dashcam clips and a local webcam.

## Run locally

Python 3.12 is tested on Linux. Both ONNX models and a sample image ship with the repository.

```bash
git clone https://github.com/tuhindey7/RoadGuard_AI.git
cd RoadGuard_AI
python -m venv .venv
```

Activate the environment with `.venv\Scripts\Activate.ps1` in Windows PowerShell or `source .venv/bin/activate` on Linux and macOS.

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The default installation uses CPU inference. For optional Windows acceleration, replace the runtime inside the virtual environment with `python -m pip uninstall -y onnxruntime` followed by `python -m pip install onnxruntime-directml`. Check the active provider in the sidebar.

## Verify the pipeline

```bash
python -m pip install pytest
python -m pytest -q
python benchmark.py --cpu --runs 50
python benchmark.py --cpu --zoom --runs 50
```

GitHub Actions checks both model exports against the sample photo, threshold overrides, tiled coordinates, lane scoring, the dashboard and video exports. The benchmark prints JSON with the model hash, runtime provider, mean, median and p95 latency. [See how to compare runs](docs/model-card.md#latency-protocol).

Built by [Tuhin Dey](https://github.com/tuhindey7) with Python, YOLO11, ONNX Runtime, OpenCV, Streamlit and Plotly.

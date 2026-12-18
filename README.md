# 🛣️ RoadGuard AI — Real-Time Indian Road Hazard Detection & ADAS

**[Try the live RoadGuard AI demo](https://roadguard-adas.streamlit.app/)** · Select **Try Sample Road Photo** to run detection without uploading a file.

An end-to-end computer vision driver-assistance system built for Indian road and monsoon driving conditions. **RoadGuard AI** detects **Potholes**, **Unmarked Speed-breakers**, and **Unpaved Roads**, filters out off-lane hazards with a **Ground-Contact Trapezoidal Lane ROI**, scores severity (`LOW / MEDIUM / HIGH`), and renders a real-time ADAS HUD via **ONNX Runtime** (PyTorch-free, with automatic **CUDA / DirectML GTX 1650** acceleration locally and **CPU** fallback on cloud).



![RoadGuard AI HUD Demo](assets/demo_hud.jpg)

---

## 🔍 Iteration: Closing the Monsoon Domain Gap (Model v1 → Model v2)

While **Model v1** (`YOLO11n 640px`, single dataset) reached `86.7%` mAP@50 on dry single-dataset validation, real-world testing exposed severe blind spots on multi-pothole and wet roads. **Model v2** merged **3 datasets (7,969 images, 13,983 pothole boxes — 6.6× more pothole data)** across Indian Roads, Wet/Dry Potholes, and RDD2022 India, scaled to **YOLO11s @ 768×768**, and added **Horizon-Zoom Tiling (Mini-SAHI)** + **per-class thresholds**.

![Model v1 vs Model v2 Comparison](assets/compare_dangerous-potholes-in-the-as.jpg)

---

## 📊 Verified Benchmarks (Accuracy & Hardware Latency)

### Model v1 vs. Model v2 Summary (720p Dashcam Frame)

| Metric | Model v1 (Edge Baseline) | Model v2 (Multi-Domain Production) |
| :--- | :---: | :---: |
| **Architecture & Resolution** | YOLO11n (2.6M) @ `640×640` | **YOLO11s (9.4M) @ `768×768`** |
| **Training Data** | Indian Roads (4,462 imgs) | **3 Merged Datasets (7,969 imgs)** |
| **ONNX Size** | 10.2 MB | 36.2 MB |
| **Unseen Test mAP@50** | 86.7% *(Indian-only, 224 imgs)* | **83.1% Merged** *(401 imgs)* / 80.8% Indian |
| **Stress Test (Potholes Caught)** | 1 *(35.4% peak conf)* | **20 *(78.8% peak conf, 6 in-lane)*** |
| **Laptop CPU (Std / +SAHI)** | **17.5 FPS** / 6.3 FPS | 4.6 FPS / 1.6 FPS |
| **GTX 1650 DirectML (Std / +SAHI)** | **30.4 FPS** / 15.6 FPS | **29.5 FPS** / **10.1 FPS** *(6.4× speedup)* |

### Model v2 — Unseen Merged Test Set (401 Images, 881 Instances)

| Class | Test Instances | Precision | Recall | mAP@50 | mAP@50-95 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Speed-breaker** | 70 | 88.8% | 90.8% | **93.4%** | 53.3% |
| **Unpaved Road** | 86 | 86.4% | 75.6% | **86.9%** | 58.3% |
| **Pothole** | 725 | 78.1% | 56.1% | **69.1%** | 40.6% |
| **Overall (All 3)** | **881** | **84.4%** | **74.2%** | **83.1%** | **50.7%** |

---

## 🚀 Run Locally

```bash
git clone https://github.com/tuhindey7/RoadGuard_AI.git
cd roadguard-ai
python -m venv .venv
# Windows: .\.venv\Scripts\Activate.ps1 | Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
# Optional - Windows GPU acceleration (DirectML / GTX 1650):
# pip uninstall -y onnxruntime && pip install onnxruntime-directml
streamlit run app.py
```



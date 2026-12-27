# Reproduce RoadGuard v3

The detector learns one class, pothole. The ONNX adapter maps this class to RoadGuard's existing pothole ID 1. YOLOP still provides road and lane evidence. The training environment is separate from the Streamlit and dashcam dependencies. To evaluate the [bundled release](../metrics/v3/README.md) without retraining, prepare the data and follow [Compare the bundled models](#compare-the-bundled-models).

## Environment

Use Python 3.12. These commands use a Linux CPU, an activated virtual environment and a separate data folder. For CUDA, install the matching PyTorch wheels and add `--device 0` to the training commands. Hardware and library differences can change results even with the same seed.

```bash
python -m venv .venv-train
source .venv-train/bin/activate
python -m pip install torch==2.12.1 torchvision==0.27.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r training/requirements.txt
python -m src.road_scene
export RG="$PWD/../rg-lab"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
python -m training.sources "$RG" --external --refine --photo
python -m training.prepare --raw "$RG/data" --out "$RG/dataset"
python -m training.prepare --raw "$RG/data" --out "$RG/refined" --refine-from "$RG/dataset"
python -m training.audit "$RG"
```

The downloader verifies SHA-256 before using each file. See [sources.py](sources.py) for archive versions, checksums and the pinned COCO checkpoint. The external test sets are optional for training and required by the full [split audit](../metrics/v3/split-audit.json). Preparation expects a new or empty output directory and writes only generated image and label paths. It never loads caches, code or model objects from data archives.

## Data and splits

| Source | Train views | Validation | Internal test | Label handling |
| --- | ---: | ---: | ---: | --- |
| RDD2022 India D40 | 1,191 | 155 | 157 | Keep D40 from Pascal VOC XML |
| Italian road damage | 1,499 | 213 | 129 | Keep class 0. Cracks and manholes provide background examples |
| Dashcam | 402 | 20 | 33 | Enclose each oriented quadrilateral |
| Multi-weather potholes | 1,375 | 98 | 46 | Clip class 0 rectangles to the image |
| Pothole segmentation | 240 | 27 | 31 | Enclose each instance polygon |
| **Total images** | **4,707** | **513** | **396** | |
| Pothole boxes | 8,097 | 769 | 712 | |
| Images without pothole labels | 885 | 146 | 95 | |

The base training views represent 4,013 source and filename groups. Some archives contain pre-augmented views. The preparation code limits training to two per original stem for MWPD and Dashcam, one elsewhere. It only uses published validation or test views for those archives' holdouts. Dashcam training files include inverted views. A median target center in the lower half serves as a conservative view filter, which can discard real high-in-frame potholes.

[Preparation](prepare.py) holds out Italian capture dates, named dashcam recordings and blocks of Indian image numbers. It keeps filename variants together within a source and skips close visual matches across all five sources using a 64-bit perceptual hash, horizontal reflection and Hamming distance at most four. It retains test views first, then validation, then train. Filename and perceptual checks reduce leakage. They cannot prove that adjacent frames, cropped views or locations are independent. RDD numbering gives no guarantee of route separation. The previous detector used some RDD2022 India data and its original split lists are unavailable.

`dataset/manifest.jsonl` records source member, group, split, box count and image digest. The [base summary](../metrics/v3/base-data.json) and [refinement summary](../metrics/v3/refined-data.json) give counts, exclusions and expected manifest digests.

### Higher-resolution training set

The second stage uses **7,038 views with 11,557 boxes**, including 1,658 images without pothole labels. It preserves every validation and internal test entry. Across stages there are 7,735 byte-distinct training images in 7,019 source and filename groups. The following changes put more emphasis on smaller defects and confusing surfaces.

- Keep at most one training view per MWPD stem. This leaves 700 MWPD views.
- Use the official RDD2022 India and Japan archives. The complete India D40 list and all 1,530 positive annotations match the base data. Add 495 Indian negatives and 1,616 Japanese views, including 249 negatives. Negatives require a labeled crack or manhole and no D40. The code skips unannotated images and the reserved Indian blocks.
- Add 895 views from the Madras archive. Its class **2** means pothole. Use only the `pa*` family from the training split, with each target at most 8% of the view. The other family has filenames in common with MWPD.

The official RDD2022 file stores the country archives as separate ZIP members. The downloader uses HTTP byte ranges and checks each member's SHA-256. It skips the rest of the 13 GB release.

## Training

```bash
python -m training.train "$RG" --epochs 36 --stop-after 28
python -m training.pavement "$RG" "$RG/pavement.onnx"
```

The base run starts from the verified YOLO26n COCO weights. [The trainer](train.py) uses AdamW, a cosine learning rate schedule, seed 2026, batches of eight and gradient accumulation. Validation selects the best checkpoint. Augmentation includes scale, translation, slight rotation, horizontal flips, brightness and color changes, mosaic, soft shadows, JPEG compression and motion blur. The last refinement epoch disables mosaic and simulated capture artifacts. The standard validation and test images get no random transformations.

The base run completed 28 epochs at 512 pixels on a 36-epoch schedule. The checksum-verified best checkpoint came from epoch 27. The `--stop-after` argument reproduces the cutoff without compressing the cosine schedule. The bundled ONNX export comes from that checkpoint.

### Optional higher-resolution candidate

```bash
python -m training.train "$RG" --stage refine --size 640 --epochs 3 --freeze 11
```

The second stage starts from `runs/base/weights/best.pt`. It freezes YOLO26n layers 0 through 10 and trains the multi-scale feature fusion and detection layers at 640 pixels on the expanded set. [The Colab script](colab.py) is the T4 notebook's entry point. It uses the bundled base weights and dataset index in the notebook kit. A result ZIP can contain only a PyTorch checkpoint and training log if ONNX export failed. Check for `best_v3.onnx` and compare it on validation before changing the release.

To resume an interrupted base run, use `python -m training.train "$RG" --resume "$RG/runs/base/weights/last.pt"`. For refinement, add `--stage refine` and use `runs/refine/weights/last.pt`. Resume uses the full saved schedule. Finished checkpoints have their optimizer state removed. Only open trusted PyTorch checkpoints. Use a fresh `--name` for an independent experiment.

### Windows 11 and GTX 1650

The separate **RoadGuard-Windows11-GTX1650.zip** includes the exact epoch 27 weights and a Windows launcher. Extract it and open `Train-RoadGuard-GTX1650.bat`. It uses a dedicated Python 3.12 environment with PyTorch 2.12.1 and TorchVision 0.27.1 from the official CUDA 12.6 wheel index. Keep the laptop plugged in and awake. Allow about 15 GB free for packages, downloads and working files.

[The launcher code](gtx1650.py) requires a working CUDA device and tests a GPU operation before fetching training inputs. It verifies the model, all source files and the prepared image and label pairs. The default batch is 4 or 2 according to available GPU memory. The effective target batch remains 32 through gradient accumulation. Changing the batch size or hardware can affect the resulting weights.

The kit runs the second stage from the same base checkpoint as the cloud run. It writes `gpu-work/RoadGuard-v3-GPU-result.zip` containing `best.pt`, a verified 640-pixel ONNX export and `results.csv`. The output remains local. Compare that candidate on validation before changing deployment settings.

### Photo-only pavement evidence

YOLOP expects a visible road layout and often rejects close-ups. The [photo classifier](pavement.py) fits a class-balanced linear head on a frozen MobileNetV3 Large encoder with 1,900 training road views and 1,098 background views. Its input is the whole photo resized to 224 × 224. Normalization is included in the exported graph.

[Background selection](backgrounds.py) uses 917 COCO 2017 images with CC BY or CC BY-SA metadata and no annotated road, pavement, gravel, railroad, motor vehicle or listed roadside fixture. These are proxy negatives. Sorting by a filename hash assigns 549 images to training, 184 to validation and 184 to the final check. Training and validation include a center crop of each image. Each crop stays with its parent. The final check uses only full photos.

When YOLOP finds a road, a negative classifier logit rejects a contradictory photo. When YOLOP fails, the full photo and a crop around each candidate must each exceed the calibrated surface threshold. A close-up also requires a detector score of at least 0.35 and a qualifying box. Only the 24 highest-scoring candidates are considered on this path. Close-ups give no lane or distance evidence. Video and dashcam inputs never call this classifier.

## Export and evaluation

```bash
python -m training.export "$RG/runs/base/weights/best.pt" "$RG/candidate.onnx" --size 672
python -m training.predict "$RG" --model "$RG/candidate.onnx" --split val --output "$RG/val.jsonl"
python -m training.score "$RG/val.jsonl" --out "$RG/val.json"
python -m training.predict "$RG" --model models/best_v2.onnx --split val --output "$RG/v2.jsonl"
python -m training.score "$RG/v2.jsonl" --threshold 0.20 --out "$RG/v2.json"
python -m training.predict "$RG" --model "$RG/candidate.onnx" --split val --output "$RG/photo.jsonl" --pavement "$RG/pavement.onnx"
python -m training.score "$RG/photo.jsonl" --out "$RG/photo.json"
python -m training.predict "$RG" --model "$RG/candidate.onnx" --split val --output "$RG/zoom.jsonl" --zoom --pavement "$RG/pavement.onnx"
python -m training.score "$RG/zoom.jsonl" --out "$RG/zoom.json"
```

Export verifies the graph and compares PyTorch with ONNX Runtime on the bundled road photo. The default export uses dense boxes. `--one-to-one` exports the alternate YOLO26 head. Validation uses the app's actual preprocessing, class filter and NMS. `--zoom` adds both photo crops. The single-pass setting represents video and dashcam detection. Each cache contains detector rectangles and the road filter's decisions, before square display markers are drawn.

**Choose settings on validation only.** Without `--threshold`, scoring sweeps 0.05 to 0.90 in 0.01 steps and maximizes pipeline F1 at IoU 0.50. The tie-breaks favor precision, then the higher threshold. To score an unused split, pass `--split test`, `--split zambia` or `--split weather` to prediction, give each run a new output file and specify the frozen `--threshold` to scoring. Use the same settings for the chosen pipeline on all test sets.

[Scoring](score.py) matches each prediction in descending score order to at most one unmatched label. It counts duplicates as false positives. Each annotated pothole in a rejected frame counts as a miss for the pipeline. AP uses 101 recall points and all post-NMS predictions at score 0.005 or higher. AP50–95 averages the ten IoU cutoffs from 0.50 to 0.95. It is a single-class evaluation with no COCO area or per-image count limits. Size bins use the ground-truth rectangle's fraction of the frame, with boundaries at 0.002 and 0.009.

- **Zambia** covers 1,124 frames, 201 objects and 72 ignore regions. An unmatched prediction with at least half its area inside one ignore region is excluded. Images come from the test set only.
- **Weather** covers 335 frames with 199 pothole instances. The class 6 instance IDs are converted from 1920×1080 masks to rectangles in the 1280×720 images. Several masks are only a few pixels tall. The mixed subset is named `half` in the source.
- **Backgrounds** are checked with both bundled pipelines. Run `python -m training.backgrounds "$RG" --version v3 --split test --out "$RG/v3-backgrounds.json"` and repeat with `v2` and a different output file. This measures acceptance of unrelated photos separately from false pothole detections on genuine roads.

### Compare the bundled models

After downloading the data and preparing the splits, run the following commands from the project root. This comparison uses the bundled ONNX files and the [application settings](../src/models.py). It does not require training a model.

```bash
python -m training.compare "$RG"
python -m training.backgrounds "$RG" --version v2 --split test --out "$RG/reports/v2-backgrounds.json"
python -m training.backgrounds "$RG" --version v3 --split test --out "$RG/reports/v3-backgrounds.json"
```

Use `--case photo` to compare the original v2 default (two extra crops) with the v3 default (full photo). Use `--case zoom` to enable the two extra crops in both versions. The `test`, `zambia` and `weather` cases evaluate the video pipeline one frame at a time. The [comparison script](compare.py) checks that each pair uses the same frames, annotations and ignore regions. It reports the number of labels matched by both pipelines, by either one alone and by neither. A frame may contain multiple labels.

Each run writes prediction files to `$RG/predictions` and JSON reports to `$RG/reports`. To reuse completed predictions from the **same code revision and data**, pass `--reuse`. The script checks model hashes and split sizes. Regenerate caches if you change decoding, filtering or annotations.

## Sources and terms

Source licenses below are as listed by their publishers. The script converts annotations locally. Public training images and test frames are not bundled with the app.

- Arya, Maeda et al., [RDD2022](https://doi.org/10.6084/m9.figshare.21431547), via [Vidish Bijalwan's India D40 subset](https://www.kaggle.com/datasets/vidishbijalwan/rdd2022-india-pothole-d40), CC BY-SA 4.0.
- Lorenzo Arcioni, [Road Damage Dataset](https://doi.org/10.5281/zenodo.17834373), [Kaggle version 4](https://www.kaggle.com/datasets/lorenzoarcioni/road-damage-dataset-potholes-cracks-and-manholes), MIT.
- Mukul Dixit, [Pothole Detection Dashcam Dataset](https://www.kaggle.com/datasets/mukul2427/pothole-detection-dashcam-dataset), MIT.
- Jocelyn Dumlao, [Multi-Weather Pothole Detection](https://www.kaggle.com/datasets/jocelyndumlao/multi-weather-pothole-detection-mwpd), CC0.
- Farzad Nekouei, [Pothole Image Segmentation Dataset](https://www.kaggle.com/datasets/farzadnekouei/pothole-image-segmentation-dataset), Apache 2.0 on Kaggle. The [embedded Roboflow source](https://universe.roboflow.com/farzad/pothole_segmentation_yolov8/dataset/1) specifies CC BY 4.0.
- [Pothole detection v2, IIT Madras workspace](https://universe.roboflow.com/indian-institute-of-technology-madras-xamot/pothole-detection-huf2x), via [Kaggle](https://www.kaggle.com/datasets/haseebarani/indian-road-pothole-v2-yolov8). The included `README.dataset.txt` marks the dataset as public domain.
- [COCO 2017 panoptic annotations and photos](https://cocodataset.org/#download). See [COCO terms](https://cocodataset.org/#termsofuse) and the source image metadata for individual licenses and Flickr links.
- [TorchVision MobileNetV3 Large ImageNet-1K V2](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.mobilenet_v3_large.html) supplies the frozen features for the photo model.
- Lighton Phiri, Peter Daka, Lloyd Hangoma, Harris Shikapande and David Tembo, DataLab Research Group, University of Zambia, [Zambian Dashcam Pothole Evaluation Set](https://www.kaggle.com/datasets/lightonphiri/zambian-dashcam-pothole-evaluation-set), CC BY 4.0.
- Laura Pareja Prieto, [Weather Adverse Road Defect Semantic Segmentation](https://www.kaggle.com/datasets/lauraparejaprieto/weather-adverse-road-defect-semantic-segmentation), Apache 2.0.
- [Ultralytics YOLO26](https://huggingface.co/Ultralytics/YOLO26) framework and weights use [AGPL-3.0 or Ultralytics' commercial terms](https://www.ultralytics.com/license). Review applicable terms before distribution or a hosted release.

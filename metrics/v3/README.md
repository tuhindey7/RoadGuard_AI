# RoadGuard v3 evaluation

**Use this model to review recordings or run parked experiments.** It misses potholes and produces false detections. The tests below do not establish safe driving performance or measure the depth of a pothole.

The default detector is a single-class YOLO26n model. The [base run](base-results.csv) completed 28 epochs on 4,707 training views at 512 pixels. Epoch 27 gave the best checkpoint. [The ONNX export](../../models/best_v3.onnx) uses a 672-pixel input and a dense prediction head. The app maps the model's class 0 to RoadGuard's pothole ID 1. The separate 640-pixel refinement on 7,038 views is an additional candidate. Its weights are not included in these results.

## Test results on the same images

The internal test has 396 images with 712 annotated potholes. This includes 95 images with no pothole labels. Both versions use the same files and ground truth. A correct detection requires at least 50% intersection over union with an unmatched label. Duplicates count as false detections. Every label on a rejected frame counts as a miss. These measurements use the detected rectangles before the app draws squares or decides whether to play an alert.

| Mode | Version | Precision | Recall | F1 | Matches | False detections | Misses |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Single frame](comparison-test.json) | v2 | 52.3% | 26.7% | 35.3% | 190 | 173 | 522 |
| Single frame | v3 | 53.0% | 32.0% | 39.9% | 228 | 202 | 484 |

**Video and dashcam.** Both pipelines require YOLOP road evidence. They rejected 87 frames, including some close-up photos. Both versions found 164 of the same potholes. Only v3 found another 64, only v2 found 26 and both missed 458. On the 95 negative images, v3 produced detections in eight images and v2 in five. Repeated frames are required for voice alerts, so frame detections do not translate directly into spoken warnings.

Across the 56 smallest, 281 medium and 375 largest labels, v3 matched 18, 100 and 110 respectively, compared with 13, 81 and 96 for v2. The groups refer to box area relative to the image. A larger box does not establish physical severity.

**Detector in isolation.** Pothole AP50 on those same images rose from 43.4% to 52.6% before road filtering. The road check reduced AP50 to 21.1% and 26.3% respectively. Different training splits and classes prevent a direct comparison with the historical multi-class numbers on the project homepage.

## Selection on validation

The validation split has 513 images with 769 labels. The single-frame threshold was selected by F1 on this split. The v2 reference uses the previously deployed threshold of 0.20. Its validation-tuned row is included for context. No test images went into threshold selection.

| Version | Threshold | Precision | Recall | F1 | Matches | False detections | Misses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [v2 reference](v2-val.json) | 0.20 | 38.6% | 22.0% | 28.0% | 169 | 269 | 600 |
| [v2 tuned](v2-val-tuned.json) | 0.15 | 35.6% | 24.6% | 29.1% | 189 | 342 | 580 |
| [v3 dense](base27-672-val.json) | 0.15 | 45.3% | 27.3% | 34.1% | 210 | 254 | 559 |
| [v3 one-to-one](base27-672-oo-val.json) | 0.13 | 44.0% | 25.7% | 32.5% | 198 | 252 | 571 |
| [v3 photo with zoom](base27-photo-val.json) | 0.26 | 42.9% | 35.9% | 39.1% | 276 | 368 | 493 |

The single-frame road model rejected 114 validation images containing 256 labels. For photos, a [MobileNetV3 classifier](pavement.json) checks the surface. Close-ups need strong evidence in both the whole photo and the region surrounding each detection. A close-up requires a detector score of at least 0.35 and gets no lane or distance estimate. Neither video nor dashcam uses the photo exception.

## Reproduction and limitations

The [training guide](../../training/README.md) covers sources, data splits, augmentations and commands to reproduce both pipelines. The [split audit](split-audit.json) found no cross-split filename groups or near-duplicate training matches under the documented check. Different shots of the same location may still overlap. The original v2 split lists are unavailable and v2 used some RDD2022 India data.

The [release settings](../../src/models.py) control the model and the operating points. Use `python quick_test.py` to check the bundled example. Set `ROADGUARD_MODEL=v2` and restart the app or the local bridge to switch back. The JSON reports include model checksums and results by data source and apparent size.

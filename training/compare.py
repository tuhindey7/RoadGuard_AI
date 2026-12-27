"""Compare released models on identical frames using the operating points in the app."""

import argparse
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path

from src.models import MODELS
from src.pavement import MIN_CLOSEUP_SCORE
from src.road_scene import DIGEST

from .predict import MIN_SCORE, predict
from .score import match, read_cache, report_for

# Each case is a split and an app mode. Video is scored per frame, before
# temporal alerting. Photo uses each version's defaults. Zoom forces the two crops.
CASES = {
    "test": ("test", False),
    "photo": ("test", True),
    "zoom": ("test", True),
    "zambia": ("zambia", False),
    "weather": ("weather", False),
}
COUNTS = {"test": 396, "zambia": 1124, "weather": 335}


def paired(left, right, thresholds):
    """Count the same annotations found or missed by either pipeline."""
    counts = Counter(both=0, v2_only=0, v3_only=0, neither=0)
    keys = ("key", "source", "width", "height", "gt", "ignore")
    for a, b in zip(left, right, strict=True):
        if any(a[key] != b[key] for key in keys):
            raise ValueError("Evaluation frames or annotations differ")
        hits = [
            {i for s, i in match(row) if i is not None and s >= threshold}
            for row, threshold in zip((a, b), thresholds, strict=True)
        ]
        counts["both"] += len(hits[0] & hits[1])
        counts["v2_only"] += len(hits[0] - hits[1])
        counts["v3_only"] += len(hits[1] - hits[0])
        counts["neither"] += len(a["gt"]) - len(hits[0] | hits[1])
    return dict(counts)


def comparison(root, case, *, reuse=False):
    split, photo = CASES[case]
    report, samples, thresholds = {}, [], []
    for version in ("v2", "v3"):
        config = MODELS[version]
        pavement = config.pavement if photo else None
        zoom = photo and (config.photo_zoom or case == "zoom")
        threshold = config.threshold(photo=photo, zoom=zoom)
        mode = ("photo" if zoom else "photo-standard") if photo else case
        cache = root / "predictions" / f"{version}-{mode}.jsonl"
        if not (reuse and cache.exists()):
            predict(root, config.path, split, zoom, cache, pavement)
        meta, rows = read_cache(cache)
        expected = {
            "split": split,
            "zoom": zoom,
            "model_sha256": sha256(config.path.read_bytes()).hexdigest(),
            "scene_sha256": DIGEST,
            "min_score": MIN_SCORE,
            "pavement_sha256": sha256(pavement.read_bytes()).hexdigest() if pavement else None,
            "min_closeup_score": MIN_CLOSEUP_SCORE if pavement else None,
        }
        if any(meta.get(k) != v for k, v in expected.items()) or len(rows) != COUNTS[split]:
            raise ValueError(f"Stale or incomplete cache {cache}. Rerun without --reuse.")
        if samples and report["v2"]["metadata"]["dataset"] != meta["dataset"]:
            raise ValueError("Dataset digests differ")
        report[version] = report_for(meta, rows, threshold)
        samples.append(rows)
        thresholds.append(threshold)
    report["matched_annotations"] = paired(*samples, thresholds)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--case", choices=CASES, action="append", help="Repeat or omit for all")
    parser.add_argument("--reuse", action="store_true", help="Reuse caches from this code revision")
    parser.add_argument("--out", type=Path, help="Output folder, default ROOT/reports")
    args = parser.parse_args()
    folder = args.out or args.root / "reports"
    folder.mkdir(parents=True, exist_ok=True)
    for case in args.case or CASES:
        report = comparison(args.root, case, reuse=args.reuse)
        path = folder / f"comparison-{case}.json"
        path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print(path)
        for version in ("v2", "v3"):
            x = report[version]["pipeline"]["all"]
            print(
                f"{version} P {x['precision']:.3f} R {x['recall']:.3f} F1 {x['f1']:.3f} "
                f"TP {x['tp']} FP {x['fp']} FN {x['fn']}"
            )
        print(report["matched_annotations"])


if __name__ == "__main__":
    main()

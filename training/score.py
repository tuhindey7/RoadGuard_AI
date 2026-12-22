"""Score cached detections with confidence-ordered one-to-one matching."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from src.roi_severity import LEVELS, size_for


def overlap(a, b, *, crowd=False):
    """IoU for objects. For ignore regions, use the covered fraction of the prediction."""
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    intersection = w * h
    area = (a[2] - a[0]) * (a[3] - a[1])
    if not crowd:
        area += (b[2] - b[0]) * (b[3] - b[1]) - intersection
    return intersection / area if area > 0 else 0.0


def match(row, iou=0.5, pipeline=True):
    """Yield (score, matched GT index or None). A duplicate costs a false positive."""
    available = set(range(len(row["gt"])))
    for pred in sorted(row["predictions"], key=lambda p: -p[0]):
        if pipeline and not pred[-1]:
            continue
        box = pred[1:5]
        value, idx = max(((overlap(box, row["gt"][i]), i) for i in available), default=(0.0, None))
        if value >= iou:
            available.remove(idx)
            yield pred[0], idx
        elif not any(overlap(box, ignore, crowd=True) >= 0.5 for ignore in row["ignore"]):
            yield pred[0], None


def average_precision(events, count):
    """101-point interpolated AP at a single IoU, using all scores in the cache."""
    if not events or not count:
        return 0.0
    tp = np.cumsum([float(i is not None) for _, i in sorted(events, key=lambda e: -e[0])])
    precision = tp / np.arange(1, len(events) + 1)
    envelope = np.maximum.accumulate(precision[::-1])[::-1]
    positions = np.searchsorted(tp / count, np.arange(101) / 100)
    return float(np.append(envelope, 0)[positions].mean())


def measures(tp, fp, count):
    return {
        "tp": tp,
        "fp": fp,
        "fn": count - tp,
        "precision": tp / max(tp + fp, 1),
        "recall": tp / max(count, 1),
        "f1": 2 * tp / max(count + tp + fp, 1),
    }


def tune(rows):
    """Choose a threshold on validation F1 after road filtering. Prefer precision for ties."""
    count = sum(len(row["gt"]) for row in rows)
    events = [ev for row in rows for ev in match(row)]
    sweep = []
    for k in range(5, 91):
        threshold = k / 100
        active = [i for score, i in events if score >= threshold]
        tp = sum(i is not None for i in active)
        sweep.append(dict(threshold=threshold, **measures(tp, len(active) - tp, count)))
    return max(sweep, key=lambda e: (e["f1"], e["precision"], e["threshold"])), sweep


def score(rows, threshold, pipeline=True):
    n = len(rows)
    count = sum(len(row["gt"]) for row in rows)
    events = []
    sizes, detected = Counter(), Counter()
    tp = fp = negative_alerts = rejected_frames = rejected_objects = 0
    for row in rows:
        labels = [size_for(b, row["width"], row["height"]) for b in row["gt"]]
        sizes.update(labels)
        had_fp = False
        for prob, i in match(row, pipeline=pipeline):
            events.append((prob, i))
            if prob < threshold:
                continue
            if i is None:
                fp += 1
                had_fp = True
            else:
                tp += 1
                detected[labels[i]] += 1
        if had_fp and not row["gt"]:
            negative_alerts += 1
        if not row["road"] or (
            row.get("closeup") and not any(p[0] >= threshold and p[-1] for p in row["predictions"])
        ):
            rejected_frames += 1
            rejected_objects += len(row["gt"])
    ap = [average_precision(events, count)]
    for i in range(55, 96, 5):
        events = [ev for row in rows for ev in match(row, i / 100, pipeline)]
        ap.append(average_precision(events, count))
    return dict(
        frames=n,
        objects=count,
        **measures(tp, fp, count),
        threshold=threshold,
        ap50=ap[0],
        ap50_95=sum(ap) / len(ap),
        fp_per_frame=fp / n,
        negative_frames=sum(not r["gt"] for r in rows),
        negative_frames_with_fp=negative_alerts,
        road_rejections=rejected_frames,
        objects_in_rejected_frames=rejected_objects,
        by_size={
            k: {
                "objects": sizes[k],
                "tp": detected[k],
                "recall": detected[k] / sizes[k] if sizes[k] else None,
            }
            for k in LEVELS
        },
    )


def read_cache(cache):
    with cache.open(encoding="utf-8") as stream:
        meta = json.loads(next(stream))
        rows = [json.loads(line) for line in stream]
    if not rows or len({r["key"] for r in rows}) != len(rows):
        raise ValueError("Need unique, non-empty predictions")
    return meta, rows


def evaluate(cache, threshold=None):
    meta, rows = read_cache(cache)
    return report_for(meta, rows, threshold)


def report_for(meta, rows, threshold):
    report = {"metadata": meta}
    if threshold is None:
        if meta["split"] != "val":
            raise ValueError("Only validation can select a threshold")
        best, report["sweep"] = tune(rows)
        threshold = best["threshold"]
    if not meta["min_score"] <= threshold <= 1:
        raise ValueError("Threshold outside cached range")
    for mode in ("pipeline", "detector"):
        pipeline = mode == "pipeline"
        report[mode] = {"all": score(rows, threshold, pipeline)}
        for source in sorted({r["source"] for r in rows}):
            subset = [r for r in rows if r["source"] == source]
            report[mode][source] = score(subset, threshold, pipeline)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--threshold", type=float, help="Omit to select on validation")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = evaluate(args.cache, args.threshold)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    for mode in ("pipeline", "detector"):
        print(mode, "threshold", report[mode]["all"]["threshold"])
        for key, scores in report[mode].items():
            print(
                f"{key:14} P {scores['precision']:.3f} R {scores['recall']:.3f} F1 {scores['f1']:.3f} "
                f"AP50 {scores['ap50']:.3f} TP {scores['tp']} FP {scores['fp']} FN {scores['fn']}"
            )


if __name__ == "__main__":
    main()

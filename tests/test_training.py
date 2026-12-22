"""Test data handling and evaluation without needing training weights or torch."""

import json

import numpy as np
import pytest

from training.audit import check_labels
from training.compare import paired
from training.predict import weather_boxes
from training.prepare import (
    UniqueViews,
    clipped_box,
    group_key,
    hashes,
    split_for,
    voc_boxes,
    yolo_boxes,
)
from training.score import average_precision, evaluate, match, score, tune
from training.sources import verify


def test_conversions_and_negatives():
    xml = b"""<annotation><size><width>200</width><height>100</height></size>
        <object><name>D20</name></object>
        <object><name>D40</name><bndbox><xmin>20</xmin><xmax>140</xmax>
        <ymin>60</ymin><ymax>100</ymax></bndbox></object></annotation>"""
    expected = pytest.approx((0.4, 0.8, 0.6, 0.4))
    assert next(voc_boxes(xml)) == expected
    assert list(yolo_boxes("road-damage", b"1 .5 .6 .2 .5\n2 .6 .4 .1 .2")) == []
    assert next(yolo_boxes("road-damage", b"0 .4 .8 .6 .4")) == expected
    assert next(yolo_boxes("dashcam", b"0 .1 .6 .7 .8 .6 1 .2 .9")) == expected
    assert next(yolo_boxes("seg", b"0 .1 .6 .7 .9 .6 1")) == expected
    assert clipped_box(-0.2, 0.4, 1.1, 0.8) == pytest.approx((0.5, 0.6, 1.0, 0.4))


@pytest.mark.parametrize("label", [b"1 0 0 0 0", b"0 0 0 1", b"0 nan .5 .2 .2", b"0 1 1 0 0"])
def test_bad_labels_are_not_silent_negatives(label):
    with pytest.raises(ValueError):
        list(yolo_boxes("mwpd", label))


def test_hold_out_sequences_and_group_variants():
    assert group_key("valid/images/photo.rf.abcdef.jpg") == group_key(
        "train/images/photo.rf.12.jpg"
    )
    assert split_for("mwpd", "photo", {"train", "valid"}) == "train"
    assert split_for("mwpd", "Vid_Pr_night_002", {"valid"}) is None
    for frame in ("001", "073"):
        assert split_for("dashcam", f"British-Road-{frame}", {"train"}) == "test"
        assert split_for("road-damage", f"vlcsnap-2025-02-26-{frame}", set()) == "val"
    assert split_for("rddindia", "India_001524", set()) == "val"
    assert split_for("rddindia", "India_003217", set()) == "test"


def test_duplicate_detection_including_mirrors_and_four_bit_difference():
    image = np.random.default_rng(12).integers(0, 256, (96, 96), dtype=np.uint8)
    unique = UniqueViews()
    assert unique.accept(tuple(hashes(image)))
    assert not unique.accept(tuple(hashes(image[:, ::-1])))
    unique = UniqueViews()
    assert unique.accept((0,))
    assert not unique.accept((1 + 2**13 + 2**29 + 2**63,))
    assert unique.accept((31,))


def test_bad_hash_rejected(tmp_path):
    path = tmp_path / "archive"
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA-256"):
        verify(path, "0" * 64)


def test_audit_normalized_labels_and_legitimate_negatives():
    check_labels(b"", 0)
    check_labels(b"0 .5 .5 1 1\n", 1)
    for value in (b"", b"1 .5 .5 1 1", b"0 nan .5 .5 .5", b"0 .1 .8 1 1", b"0 .5 .5 0 1"):
        with pytest.raises(ValueError):
            check_labels(value, 1)


def example():
    return {
        "key": "example",
        "width": 1000,
        "height": 1000,
        "source": "sample",
        "road": True,
        "gt": [[10, 10, 30, 30], [50, 50, 150, 150]],
        "ignore": [[300, 300, 500, 500]],
        "predictions": [
            [0.4, 10, 10, 30, 30, True],  # duplicate
            [0.8, 10, 10, 30, 30, True],
            [0.9, 320, 320, 350, 351, True],  # within ignore region
            [0.6, 50, 50, 150, 150, False],  # filtered by road support
        ],
    }


def test_matching_ignores_crowd_and_counts_duplicates():
    row = example()
    assert list(match(row)) == [(0.8, 0), (0.4, None)]
    assert list(match(row, pipeline=False)) == [(0.8, 0), (0.6, 1), (0.4, None)]
    empty = dict(row, gt=[], road=False, ignore=[], predictions=[[0.8, 10, 10, 30, 30, False]])
    a = score([row, empty], 0.2)
    assert (a["tp"], a["fp"], a["fn"], a["road_rejections"]) == (1, 1, 1, 1)
    assert a["by_size"]["minor"]["recall"] == 1
    assert a["by_size"]["hazardous"]["recall"] == 0
    assert a["by_size"]["moderate"]["recall"] is None
    b = score([row, empty], 0.5, pipeline=False)
    assert (b["tp"], b["fp"], b["negative_frames_with_fp"]) == (2, 1, 1)
    assert average_precision([(0.1, 0), (0.3, None)], 1) == pytest.approx(0.5)
    assert average_precision([], 0) == 0


def test_threshold_tuning_requires_validation(tmp_path):
    row = example()
    best, _ = tune([row])
    assert best["threshold"] == 0.8
    path = tmp_path / "data.jsonl"
    for split in ("test", "zambia", "weather"):
        meta = {"split": split, "min_score": 0.005}
        path.write_text(json.dumps(meta) + "\n" + json.dumps(row) + "\n")
        with pytest.raises(ValueError, match="validation"):
            evaluate(path)
        assert evaluate(path, 0.6)["pipeline"]["all"]["tp"] == 1


def test_paired_counts_use_the_same_label_and_deployed_thresholds():
    left = example()
    right = dict(left, predictions=[[0.51, 50, 50, 150, 150, True]])
    assert paired([left], [right], [0.2, 0.5]) == {
        "both": 0,
        "v2_only": 1,
        "v3_only": 1,
        "neither": 0,
    }
    assert paired([left], [right], [0.2, 0.6])["neither"] == 1
    assert paired([left], [left], [0.2, 0.8])["both"] == 1
    with pytest.raises(ValueError, match="annotations differ"):
        paired([left], [dict(right, gt=right["gt"][::-1])], [0.2, 0.5])
    with pytest.raises(ValueError):
        paired([left], [], [0.2, 0.5])


def test_weather_instance_ids_and_mask_scale():
    instances = np.zeros((12, 18), np.uint16)
    instances[0, 0] = 7001  # manhole
    instances[6:9, 3:12] = 6002
    instances[11, 17] = 6005
    boxes = list(weather_boxes(instances, 12, 8))
    assert len(boxes) == 2
    assert boxes[0] == pytest.approx([2, 4, 8, 6])
    assert boxes[1] == pytest.approx([17 * 2 / 3, 11 * 2 / 3, 12, 8])


def test_madras_pothole_is_class_two():
    labels = b"0 .2 .2 .4 .2 .4 .4 .2 .4\n1 .2 .2 .4 .2 .4 .4 .2 .4\n2 .2 .2 .5 .2 .5 .7 .2 .7"
    boxes = list(yolo_boxes("indian-pothole", labels))
    assert len(boxes) == 1
    assert boxes[0] == pytest.approx((0.35, 0.45, 0.3, 0.5))


def test_refinement_uses_only_training_blocks_and_annotated_negatives():
    import io
    from zipfile import ZipFile

    from training.prepare import extra_training

    with ZipFile(io.BytesIO(), "w") as z:
        for index, category in [
            (1, "D00"),
            (2, "D40"),
            (4, "D44"),
            (1600, "D00"),
            (3300, "D00"),
        ]:
            z.writestr(
                f"India/train/annotations/xmls/India_{index:06}.xml",
                f"<annotation><object><name>{category}</name></object></annotation>",
            )
        assert list(extra_training("official-India", z)) == [
            ("train", "India_000001", "India/train/images/India_000001.jpg", [])
        ]

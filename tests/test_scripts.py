import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from coco_to_yolo import coco_box_to_yolo, convert, split_in_blocks  # noqa: E402
from common import iou, load_rules  # noqa: E402
from validate_annotations import check_annotations  # noqa: E402

CATEGORIES = [
    {"id": 1, "name": "player"},
    {"id": 2, "name": "goalkeeper"},
    {"id": 3, "name": "referee"},
    {"id": 4, "name": "ball"},
]


def make_coco(tmp_path, annotations, n_images=2):
    images = [{"id": i + 1, "file_name": f"frame_{i:03d}.jpg", "width": 200, "height": 100}
              for i in range(n_images)]
    for img in images:
        cv2.imwrite(str(tmp_path / img["file_name"]), np.zeros((100, 200, 3), np.uint8))
    for i, ann in enumerate(annotations, start=1):
        ann.setdefault("id", i)
    path = tmp_path / "coco.json"
    path.write_text(json.dumps({"images": images, "categories": CATEGORIES, "annotations": annotations}))
    return path


def messages(issues):
    return " | ".join(m for _, _, m in issues)


def test_iou():
    assert iou([0, 0, 10, 10], [0, 0, 10, 10]) == pytest.approx(1.0)
    assert iou([0, 0, 10, 10], [20, 20, 5, 5]) == 0.0
    assert iou([0, 0, 10, 10], [5, 0, 10, 10]) == pytest.approx(50 / 150)


def test_clean_data_has_no_errors(tmp_path):
    coco = make_coco(tmp_path, [
        {"image_id": 1, "category_id": 1, "bbox": [10, 10, 20, 40]},
        {"image_id": 1, "category_id": 4, "bbox": [100, 50, 5, 5]},
        {"image_id": 2, "category_id": 1, "bbox": [30, 10, 20, 40]},
    ])
    summary, issues = check_annotations(coco, load_rules())
    assert summary["errors"] == 0 and summary["warnings"] == 0
    assert summary["class_counts"] == {"player": 2, "ball": 1}


def test_finds_common_mistakes(tmp_path):
    coco = make_coco(tmp_path, [
        {"image_id": 1, "category_id": 4, "bbox": [10, 10, 5, 5]},
        {"image_id": 1, "category_id": 4, "bbox": [60, 10, 5, 5]},       # second ball
        {"image_id": 1, "category_id": 1, "bbox": [190, 10, 30, 40]},    # outside image
        {"image_id": 1, "category_id": 1, "bbox": [50, 50, 20, 40]},
        {"image_id": 1, "category_id": 1, "bbox": [50, 50, 20, 39]},     # duplicate
        {"image_id": 1, "category_id": 3, "bbox": [5, 5, 2, 2]},         # tiny
    ], n_images=2)                                                       # frame 2 has no labels
    summary, issues = check_annotations(coco, load_rules())
    text = messages(issues)
    assert "at most 1 are possible" in text
    assert "outside the image" in text
    assert "Duplicate player" in text
    assert "possible mis-click" in text
    assert "No labels" in text
    assert summary["errors"] == 3


def test_unknown_label_is_flagged(tmp_path):
    coco = make_coco(tmp_path, [{"image_id": 1, "category_id": 1, "bbox": [10, 10, 20, 40]}], n_images=1)
    data = json.loads(coco.read_text())
    data["categories"].append({"id": 9, "name": "coach"})
    coco.write_text(json.dumps(data))
    _, issues = check_annotations(coco, load_rules())
    assert "'coach' is not in the agreed class list" in messages(issues)


def test_coco_box_to_yolo():
    assert coco_box_to_yolo([50, 25, 100, 50], 200, 100) == pytest.approx([0.5, 0.5, 0.5, 0.5])
    # a box hanging off the right edge is clipped
    xc, yc, w, h = coco_box_to_yolo([150, 0, 100, 100], 200, 100)
    assert w == pytest.approx(0.25) and xc + w / 2 == pytest.approx(1.0)


def test_split_keeps_neighbouring_frames_together():
    names = [f"f_{i:03d}.jpg" for i in range(100)]
    train, val = split_in_blocks(names, val_ratio=0.2, block_size=10)
    assert len(val) == 20 and len(train) == 80
    assert not set(train) & set(val)
    assert val[:10] == names[40:50]   # a whole block of consecutive frames


def test_convert_writes_yolo_dataset(tmp_path):
    coco = make_coco(tmp_path, [
        {"image_id": 1, "category_id": 1, "bbox": [50, 25, 100, 50]},
        {"image_id": 2, "category_id": 4, "bbox": [10, 10, 4, 4]},
    ])
    out = tmp_path / "yolo"
    counts = convert(coco, tmp_path, out, val_ratio=0.5, block_size=1)
    assert counts["train"] == 1 and counts["val"] == 1 and counts["boxes"] == 2
    label = (out / "labels" / "train" / "frame_000.txt").read_text().split()
    assert label == ["0", "0.500000", "0.500000", "0.500000", "0.500000"]
    assert "3: ball" in (out / "data.yaml").read_text()


# --- auto-labelling helpers -------------------------------------------------

from apply_overrides import matches  # noqa: E402
from auto_label import feet_on_pitch, nms  # noqa: E402


def test_nms_merges_copies_but_keeps_overlapping_players():
    dets = np.array([
        [100, 100, 140, 200, 0.9, 0],    # player A (full-frame pass)
        [101, 102, 139, 198, 0.8, 0],    # same player A from a tile -> merged
        [130, 100, 175, 200, 0.85, 0],   # player B, partly overlapping A -> kept
    ], dtype=float)
    kept = nms(dets)
    assert len(kept) == 2


def test_feet_on_pitch():
    mask = np.zeros((100, 200), bool)
    mask[50:, :] = True                                   # pitch is the bottom half
    assert feet_on_pitch([10, 20, 30, 70], mask)          # feet at y=70, on the pitch
    assert not feet_on_pitch([10, 5, 30, 30], mask)       # feet at y=30, in the stands
    assert not feet_on_pitch([10, 92, 20, 100], mask)     # tiny figure cut off at the bottom edge


def test_kit_colour_rule():
    yellow_rule = {"class": "referee", "hue": [20, 34], "min_sat": 70, "min_val": 110}
    assert matches((28, 150, 200), yellow_rule)
    assert not matches((100, 150, 200), yellow_rule)      # blue shirt
    assert not matches((28, 30, 200), yellow_rule)        # too grey
    pink_rule = {"class": "goalkeeper", "hue": [160, 179]}
    assert matches((170, 100, 100), pink_rule)

"""Relabel 'player' boxes as goalkeeper or referee using kit-colour rules.

The detector only knows "person", so after auto_label.py every person is a
'player'. In most matches the goalkeepers and the referee wear a colour no
outfield player wears, so a simple rule per clip fixes most of them:

    config/class_overrides.json
    {
      "clip3_midfield": [
        {"class": "goalkeeper", "hue": [28, 45], "min_sat": 90, "min_val": 90}
      ]
    }

The rule is checked against the median colour of the shirt area (the middle
of the top half of the box). Hue is OpenCV's 0-179 scale (0 red, 15 orange,
30 yellow, 60 green, 100 blue). Frames are matched by file-name prefix.

Example:
    python scripts/apply_overrides.py --coco data/prelabels/instances_default.json \
        --images data/frames --rules config/class_overrides.json --out data/labels/instances_default.json
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from common import load_json


def shirt_colour(image, bbox):
    """Median HSV of the shirt area of a person box."""
    x, y, w, h = bbox
    x1, x2 = int(x + 0.15 * w), int(x + 0.85 * w)
    y1, y2 = int(y + 0.2 * h), int(y + 0.42 * h)
    patch = image[max(0, y1):max(y1 + 1, y2), max(0, x1):max(x1 + 1, x2)]
    if patch.size == 0:
        return None
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV).reshape(-1, 3)
    # the box also contains background (wall, grass); kits are the most colourful pixels, so keep those
    colourful = hsv[hsv[:, 1] >= np.percentile(hsv[:, 1], 60)]
    return np.median(colourful, axis=0)


def matches(colour, rule):
    h, s, v = colour
    lo, hi = rule["hue"]
    hue_ok = lo <= h <= hi if lo <= hi else (h >= lo or h <= hi)   # allow wrap-around for reds
    return hue_ok and s >= rule.get("min_sat", 0) and v >= rule.get("min_val", 0) and v <= rule.get("max_val", 255)


def apply_rules(coco, images_dir, rules):
    name_to_id = {c["name"]: c["id"] for c in coco["categories"]}
    player_id = name_to_id["player"]
    images = {img["id"]: img for img in coco["images"]}
    cache, changes = {}, Counter()

    for ann in coco["annotations"]:
        if ann["category_id"] != player_id:
            continue
        file_name = images[ann["image_id"]]["file_name"]
        clip_rules = next((r for prefix, r in rules.items() if file_name.startswith(prefix)), None)
        if not clip_rules:
            continue
        x, _, w, _ = ann["bbox"]
        if x <= 2 or x + w >= images[ann["image_id"]]["width"] - 2:
            continue        # cut off by the side of the frame: the shirt may not be visible, leave as player
        if file_name not in cache:
            cache = {file_name: cv2.imread(str(Path(images_dir) / file_name))}
        colour = shirt_colour(cache[file_name], ann["bbox"])
        if colour is None:
            continue
        for rule in clip_rules:
            if matches(colour, rule):
                ann["category_id"] = name_to_id[rule["class"]]
                changes[rule["class"]] += 1
                break
    return changes


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--coco", required=True, help="Pre-labels from auto_label.py")
    parser.add_argument("--images", default="data/frames")
    parser.add_argument("--rules", default="config/class_overrides.json")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    coco = load_json(args.coco)
    rules = {k: v for k, v in load_json(args.rules).items() if not k.startswith("_")}
    changes = apply_rules(coco, args.images, rules)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(coco, f)
    print("Relabelled:", dict(changes) or "nothing", "->", args.out)


if __name__ == "__main__":
    main()

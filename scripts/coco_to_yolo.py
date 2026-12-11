"""Convert a CVAT COCO export into a YOLO dataset with a train/val split.

Why the split is done in blocks: frames next to each other in a video look
almost the same. If you split frames randomly, near-copies end up in both
train and val, and the val score looks better than the model really is.
So consecutive frames are grouped into blocks and whole blocks go to val.

Output layout (what Ultralytics YOLO expects):
    yolo_dataset/
        data.yaml
        images/train, images/val
        labels/train, labels/val   (one .txt per image: class x_center y_center w h, all 0-1)

Example:
    python scripts/coco_to_yolo.py --coco data/export/annotations/instances_default.json \
        --images data/frames --out data/yolo_dataset
"""

import argparse
import shutil
from pathlib import Path

from common import load_coco, load_rules


def coco_box_to_yolo(bbox, img_w, img_h):
    """[x, y, w, h] in pixels -> [x_center, y_center, w, h] as fractions of the image size."""
    x, y, w, h = bbox
    # clip to the image so slightly-outside boxes don't produce values above 1
    x1, y1 = max(0.0, x), max(0.0, y)
    x2, y2 = min(float(img_w), x + w), min(float(img_h), y + h)
    w, h = x2 - x1, y2 - y1
    return [(x1 + w / 2) / img_w, (y1 + h / 2) / img_h, w / img_w, h / img_h]


def split_in_blocks(file_names, val_ratio=0.2, block_size=10):
    """Sort frames, cut them into blocks of consecutive frames, send every k-th block to val."""
    ordered = sorted(file_names)
    every = max(2, round(1 / val_ratio)) if val_ratio > 0 else 0
    if every:
        # small datasets: shrink the blocks so there are enough of them to split fairly
        block_size = min(block_size, max(1, len(ordered) // (every * 2)))
    blocks = [ordered[i:i + block_size] for i in range(0, len(ordered), block_size)]

    train, val = [], []
    for i, block in enumerate(blocks):
        if every and i % every == every - 1:
            val.extend(block)
        else:
            train.extend(block)
    if not val and len(blocks) > 1:          # very small datasets: still keep one val block
        val = blocks[-1]
        train = [f for f in ordered if f not in set(val)]
    return train, val


def convert(coco_path, images_dir, out_dir, val_ratio=0.2, block_size=10):
    rules = load_rules()
    class_names = rules["classes"]
    class_index = {name: i for i, name in enumerate(class_names)}

    _, images, categories, anns_by_image = load_coco(coco_path)
    images_dir, out_dir = Path(images_dir), Path(out_dir)

    by_name = {img["file_name"]: img for img in images.values()}
    train, val = split_in_blocks(list(by_name), val_ratio, block_size)

    counts = {"train": 0, "val": 0, "boxes": 0, "missing_images": 0, "skipped_labels": 0}
    for split, names in (("train", train), ("val", val)):
        (out_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

        for file_name in names:
            img = by_name[file_name]
            src = images_dir / file_name
            if not src.exists():
                src = images_dir / Path(file_name).name
            if not src.exists():
                counts["missing_images"] += 1
                continue

            dst_name = Path(file_name).name
            shutil.copy2(src, out_dir / "images" / split / dst_name)

            lines = []
            for ann in anns_by_image.get(img["id"], []):
                name = categories.get(ann["category_id"])
                if name not in class_index or ann["bbox"][2] <= 0 or ann["bbox"][3] <= 0:
                    counts["skipped_labels"] += 1
                    continue
                xc, yc, w, h = coco_box_to_yolo(ann["bbox"], img["width"], img["height"])
                lines.append(f"{class_index[name]} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}")
                counts["boxes"] += 1

            label_file = out_dir / "labels" / split / (Path(dst_name).stem + ".txt")
            label_file.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
            counts[split] += 1

    yaml_lines = [f"path: {out_dir.resolve().as_posix()}", "train: images/train", "val: images/val", "names:"]
    yaml_lines += [f"  {i}: {name}" for i, name in enumerate(class_names)]
    (out_dir / "data.yaml").write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")

    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--coco", required=True, help="COCO json exported from CVAT")
    parser.add_argument("--images", required=True, help="Folder with the frames you uploaded to CVAT")
    parser.add_argument("--out", default="data/yolo_dataset", help="Output folder")
    parser.add_argument("--val-ratio", type=float, default=0.2, help="Share of frames for validation")
    parser.add_argument("--block-size", type=int, default=10, help="Consecutive frames kept together in a split")
    args = parser.parse_args()

    counts = convert(args.coco, args.images, args.out, args.val_ratio, args.block_size)
    print(f"train: {counts['train']} images | val: {counts['val']} images | {counts['boxes']} boxes")
    if counts["missing_images"]:
        print(f"WARNING: {counts['missing_images']} images listed in the export were not found in {args.images}")
    if counts["skipped_labels"]:
        print(f"Skipped {counts['skipped_labels']} labels (unknown class or zero size) - run validate_annotations.py")
    print(f"Dataset written to {args.out} (see data.yaml)")


if __name__ == "__main__":
    main()

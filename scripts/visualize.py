"""Draw your CVAT labels on the frames so you can review them by eye.

Saves one image per frame (with boxes drawn) and a contact sheet - a grid of
small previews - that is handy for the README or for a quick final check.

Example:
    python scripts/visualize.py --coco data/export/annotations/instances_default.json \
        --images data/frames --out reports/preview --limit 12
"""

import argparse
import math
from pathlib import Path

import cv2
import numpy as np

from common import load_coco

# BGR colours that match config/labels.json
COLOURS = {
    "player": (255, 126, 61),
    "goalkeeper": (32, 176, 255),
    "referee": (40, 40, 40),
    "ball": (59, 59, 255),
}


def draw_boxes(image, anns, categories):
    for ann in anns:
        name = categories.get(ann["category_id"], "?")
        x, y, w, h = [int(round(v)) for v in ann["bbox"]]
        colour = COLOURS.get(name, (0, 255, 0))
        cv2.rectangle(image, (x, y), (x + w, y + h), colour, 2)
        (tw, th), _ = cv2.getTextSize(name, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        top = max(0, y - th - 6)
        cv2.rectangle(image, (x, top), (x + tw + 6, top + th + 6), colour, -1)
        cv2.putText(image, name, (x + 3, top + th + 2), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (255, 255, 255), 1, cv2.LINE_AA)
    return image


def contact_sheet(images, columns=4, tile_width=400, gap=8):
    tiles = []
    for img in images:
        h = int(img.shape[0] * tile_width / img.shape[1])
        tiles.append(cv2.resize(img, (tile_width, h), interpolation=cv2.INTER_AREA))
    tile_h = max(t.shape[0] for t in tiles)
    columns = min(columns, len(tiles))
    rows = math.ceil(len(tiles) / columns)
    sheet = np.full((rows * (tile_h + gap) + gap, columns * (tile_width + gap) + gap, 3), 255, dtype=np.uint8)
    for i, tile in enumerate(tiles):
        r, c = divmod(i, columns)
        y, x = gap + r * (tile_h + gap), gap + c * (tile_width + gap)
        sheet[y:y + tile.shape[0], x:x + tile_width] = tile
    return sheet


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--coco", required=True, help="COCO json exported from CVAT")
    parser.add_argument("--images", required=True, help="Folder with the frames")
    parser.add_argument("--out", default="reports/preview", help="Output folder")
    parser.add_argument("--limit", type=int, default=12, help="How many frames to draw")
    args = parser.parse_args()

    _, images, categories, anns_by_image = load_coco(args.coco)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    drawn = []
    for img in sorted(images.values(), key=lambda i: i["file_name"])[:args.limit]:
        path = Path(args.images) / img["file_name"]
        if not path.exists():
            path = Path(args.images) / Path(img["file_name"]).name
        frame = cv2.imread(str(path))
        if frame is None:
            print(f"Could not read {path}, skipping")
            continue
        frame = draw_boxes(frame, anns_by_image.get(img["id"], []), categories)
        cv2.imwrite(str(out / Path(img["file_name"]).name), frame)
        drawn.append(frame)

    if drawn:
        cv2.imwrite(str(out / "contact_sheet.jpg"), contact_sheet(drawn), [cv2.IMWRITE_JPEG_QUALITY, 90])
        print(f"Drew {len(drawn)} frames -> {out} (see contact_sheet.jpg)")


if __name__ == "__main__":
    main()

"""Pre-label frames with a pretrained detector and save them as a COCO file.

The output can be imported into CVAT as annotations, so the labeller starts
from model boxes and only corrects them instead of drawing every box by hand.

How it works:
  1. YOLOX-s (pretrained on COCO, run with onnxruntime) finds 'person' and
     'sports ball' in each frame. Each frame is also cut into 2x2 tiles and run
     again, because far-away players are too small for one 640 px pass.
  2. People are kept only if their feet are on the pitch. The pitch colour is
     estimated from the bottom of each frame, so this works for grass and dirt.
     This removes fans in the stands.
  3. Every kept person becomes 'player' and at most one ball is kept per frame.
     Goalkeepers and referees can't be told apart by the model, so they are
     fixed afterwards with config/class_overrides.json (see apply_overrides.py).

Example:
    python scripts/auto_label.py --images data/frames --model models/yolox_s.onnx \
        --out data/prelabels/instances_default.json
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

COCO_PERSON, COCO_BALL = 0, 32
INPUT_SIZE = 640


class YoloxDetector:
    def __init__(self, model_path):
        import onnxruntime as ort
        self.session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.grids, self.strides = self._make_grids()

    @staticmethod
    def _make_grids():
        grids, strides = [], []
        for stride in (8, 16, 32):
            size = INPUT_SIZE // stride
            xs, ys = np.meshgrid(np.arange(size), np.arange(size))
            grids.append(np.stack((xs, ys), 2).reshape(-1, 2))
            strides.append(np.full((size * size, 1), stride))
        return np.concatenate(grids).astype(np.float32), np.concatenate(strides).astype(np.float32)

    def detect(self, image, min_score=0.1):
        """Returns an array of [x1, y1, x2, y2, score, coco_class] in image pixels."""
        h, w = image.shape[:2]
        scale = min(INPUT_SIZE / h, INPUT_SIZE / w)
        resized = cv2.resize(image, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_LINEAR)
        padded = np.full((INPUT_SIZE, INPUT_SIZE, 3), 114, dtype=np.uint8)
        padded[:resized.shape[0], :resized.shape[1]] = resized
        blob = padded.transpose(2, 0, 1)[None].astype(np.float32)

        out = self.session.run(None, {self.input_name: blob})[0][0]
        xy = (out[:, :2] + self.grids) * self.strides
        wh = np.exp(out[:, 2:4]) * self.strides
        scores = out[:, 4:5] * out[:, 5:]

        rows = []
        for coco_class in (COCO_PERSON, COCO_BALL):
            s = scores[:, coco_class]
            keep = s >= min_score
            if not keep.any():
                continue
            boxes = np.concatenate([xy[keep] - wh[keep] / 2, xy[keep] + wh[keep] / 2], 1) / scale
            rows.append(np.concatenate([boxes, s[keep, None], np.full((keep.sum(), 1), coco_class)], 1))
        return np.concatenate(rows) if rows else np.zeros((0, 6))


def detect_with_tiles(detector, image, min_score=0.1):
    """Run on the whole frame and on 2x2 overlapping tiles, then merge."""
    h, w = image.shape[:2]
    found = [detector.detect(image, min_score)]
    tile_w, tile_h = int(w * 0.6), int(h * 0.6)
    for ox in (0, w - tile_w):
        for oy in (0, h - tile_h):
            dets = detector.detect(image[oy:oy + tile_h, ox:ox + tile_w], min_score)
            if len(dets):
                # drop boxes cut by an inner tile edge - the other tile or the full pass has them whole
                inner = np.zeros(len(dets), bool)
                if ox == 0:
                    inner |= dets[:, 2] > tile_w - 3
                else:
                    inner |= dets[:, 0] < 3
                if oy == 0:
                    inner |= dets[:, 3] > tile_h - 3
                else:
                    inner |= dets[:, 1] < 3
                dets = dets[~inner]
                dets[:, [0, 2]] += ox
                dets[:, [1, 3]] += oy
                found.append(dets)
    return np.concatenate(found)


def nms(dets, iou_threshold=0.6):
    if not len(dets):
        return dets
    x1, y1, x2, y2, s = dets[:, 0], dets[:, 1], dets[:, 2], dets[:, 3], dets[:, 4]
    areas = (x2 - x1) * (y2 - y1)
    order = s.argsort()[::-1]
    keep = []
    while order.size:
        i = order[0]
        keep.append(i)
        xx1, yy1 = np.maximum(x1[i], x1[order[1:]]), np.maximum(y1[i], y1[order[1:]])
        xx2, yy2 = np.minimum(x2[i], x2[order[1:]]), np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
        overlap = inter / (areas[i] + areas[order[1:]] - inter)
        # a box almost entirely inside another is the same person seen by the full frame and a tile
        contained = inter / np.minimum(areas[i], areas[order[1:]])
        overlap = np.where(contained > 0.85, 1.0, overlap)
        order = order[1:][overlap < iou_threshold]
    return dets[keep]


def pitch_colour(lab):
    """Most common colour in the lower 40% of the frame.

    A histogram peak is used rather than a median, because the crowd can fill
    the bottom of the frame in some shots - the pitch is still the single most
    common colour, while a crowd is a noisy mix.
    """
    h = lab.shape[0]
    ab = lab[int(h * 0.6):, :, 1:].reshape(-1, 2)
    bright = lab[int(h * 0.6):, :, 0].reshape(-1) > 50                 # ignore dark pixels (night crowd)
    ab = ab[bright] if bright.sum() > 1000 else ab
    hist, a_edges, b_edges = np.histogram2d(ab[:, 0], ab[:, 1], bins=32, range=[[0, 256], [0, 256]])
    a_bin, b_bin = np.unravel_index(hist.argmax(), hist.shape)
    return np.array([(a_edges[a_bin] + a_edges[a_bin + 1]) / 2, (b_edges[b_bin] + b_edges[b_bin + 1]) / 2])


def pitch_mask(image):
    """Pixels whose colour is close to the pitch colour."""
    lab = cv2.cvtColor(cv2.GaussianBlur(image, (7, 7), 0), cv2.COLOR_BGR2LAB).astype(np.int16)
    dist = np.abs(lab[:, :, 1:] - pitch_colour(lab)).sum(2)           # compare colour, not brightness
    mask = (dist < 18).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if count <= 1:
        return mask > 0
    biggest = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])           # the pitch is the largest region
    region = labels == biggest
    # fill holes left by players and lines
    region = cv2.morphologyEx(region.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((41, 41), np.uint8)) > 0
    return region


def feet_on_pitch(box, mask):
    h, w = mask.shape
    x1, y1, x2, y2 = box[:4]
    bh = y2 - y1
    if y2 >= h - 3 and bh < 0.15 * h:
        return False    # a small figure cut off at the bottom edge is someone on the touchline, not a player
    if y2 >= h - 3:
        # feet cut off by the bottom of the frame: check the ground beside the legs instead
        bw = x2 - x1
        ys = np.clip(np.array([y1 + f * bh for f in (0.7, 0.8, 0.9)]).astype(int), 0, h - 1)
        xs = np.clip(np.array([x1 - 0.3 * bw, x1 - 0.1 * bw, x2 + 0.1 * bw, x2 + 0.3 * bw]).astype(int), 0, w - 1)
        return mask[np.ix_(ys, xs)].mean() >= 0.6
    ys = np.clip(np.array([y2 - 0.05 * bh, y2 + 0.03 * bh, y2 + 0.08 * bh]).astype(int), 0, h - 1)
    xs = np.clip(np.array([x1 + (x2 - x1) * f for f in (0.25, 0.5, 0.75)]).astype(int), 0, w - 1)
    return mask[np.ix_(ys, xs)].mean() >= 0.5


def label_frame(detector, image, person_score=0.35, ball_score=0.2):
    h, w = image.shape[:2]
    dets = nms(detect_with_tiles(detector, image))
    mask = pitch_mask(image)
    people, balls = [], []
    for d in dets:
        x1, y1, x2, y2, score, cls = d
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
        bw, bh = x2 - x1, y2 - y1
        if bw < 3 or bh < 3:
            continue
        if cls == COCO_PERSON and score >= person_score and bh >= 10 and feet_on_pitch(d, mask):
            people.append(([x1, y1, bw, bh], float(score)))
        elif cls == COCO_BALL and score >= ball_score and max(bw, bh) <= 60:
            balls.append(([x1, y1, bw, bh], float(score)))
    balls = sorted(balls, key=lambda b: -b[1])[:1]
    return people, balls


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--images", default="data/frames")
    parser.add_argument("--model", default="models/yolox_s.onnx")
    parser.add_argument("--out", default="data/prelabels/instances_default.json")
    parser.add_argument("--person-score", type=float, default=0.35)
    parser.add_argument("--ball-score", type=float, default=0.2)
    args = parser.parse_args()

    detector = YoloxDetector(args.model)
    files = sorted(p for p in Path(args.images).iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    categories = [{"id": 1, "name": "player", "supercategory": ""},
                  {"id": 2, "name": "goalkeeper", "supercategory": ""},
                  {"id": 3, "name": "referee", "supercategory": ""},
                  {"id": 4, "name": "ball", "supercategory": ""}]
    images, annotations = [], []

    for image_id, path in enumerate(files, start=1):
        image = cv2.imread(str(path))
        h, w = image.shape[:2]
        images.append({"id": image_id, "file_name": path.name, "width": w, "height": h})
        people, balls = label_frame(detector, image, args.person_score, args.ball_score)
        for category_id, items in ((1, people), (4, balls)):
            for bbox, score in items:
                annotations.append({
                    "id": len(annotations) + 1, "image_id": image_id, "category_id": category_id,
                    "bbox": [round(v, 2) for v in bbox], "area": round(bbox[2] * bbox[3], 2),
                    "iscrowd": 0, "segmentation": [], "attributes": {"occluded": False},
                    "score": round(score, 3),
                })
        print(f"[{image_id}/{len(files)}] {path.name}: {len(people)} people, {len(balls)} ball")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"info": {"description": "Model pre-labels (YOLOX-s)"}, "licenses": [],
                   "images": images, "categories": categories, "annotations": annotations}, f)
    print(f"Wrote {len(annotations)} boxes for {len(images)} frames to {args.out}")


if __name__ == "__main__":
    main()

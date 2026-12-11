# Football Broadcast Annotation – Model-Assisted Labelling for CVAT

A small computer vision dataset of football match frames, labelled for **player, goalkeeper, referee and ball**. The project covers the full path from raw video to a training-ready dataset, with quality checks along the way:

```
match videos ─► extract_frames.py ─► auto_label.py ─► apply_overrides.py ─► validate_annotations.py
                                     (YOLOX-s       (kit-colour rules:          │   (fix, re-run)
                                      pre-labels)    referee / goalkeeper)      ▼
                                                                         visualize.py (spot-check)
                                                                                │
                                         CVAT  ◄─── COCO 1.0 import ◄───────────┤
                                     (review & correct)                         ▼
                                                                         coco_to_yolo.py ─► train_yolo.py
```

Labels are produced by a pretrained detector plus simple rules, then checked automatically and spot-checked by eye. They are exported in **COCO 1.0** format so they can be imported into **CVAT** for human review and correction. This "pre-label, then correct" workflow is how labelling teams usually speed up annotation.

![Labelled frames](reports/preview/contact_sheet.jpg)

## Results

| | |
|---|---|
| Source footage | 4 free Pexels clips, ~104 s total (floodlit stadium, two league matches, an amateur dirt pitch) |
| Frames | 209 (1280×720) |
| Boxes | **1,512** – player 1,344 · referee 80 · goalkeeper 40 · ball 48 |
| Quality check, first run | 6 frames with no labels found → traced to two bugs in the pitch filter, fixed |
| Quality check, final | **0 errors, 0 warnings** |
| Manual spot-check (12 random frames, 81 boxes) | 4 issues → **~95% of boxes correct** (1 missed player in a tight overlap, 1 oversized box, 2 referees labelled as player) |
| Train / val split | 169 / 40 frames, split in blocks of consecutive frames |
| YOLOv8n trained on it (40 epochs, 640 px, CPU) | **mAP50 0.645** overall – player 0.92 · goalkeeper 0.96 · referee 0.66 · ball 0.04 (see *Training results*) |

Only 48 of 209 frames have a ball label – see *Known gaps*.

### What the checks caught (and how it was fixed)

| Problem found | How it was found | Fix |
|---|---|---|
| Stadium frames with the crowd at the bottom got **no labels** | Validator: "frame with no labels" | Pitch colour now taken from a colour histogram, not a median (a crowd is a noisy mix, the pitch is one colour) |
| Close-up players cut off at the bottom of the frame were dropped | Validator: "frame with no labels" | Players whose feet are out of frame are checked by the ground beside their legs instead |
| That fix let **crowd members** at the bottom edge through | Visual spot-check | Small figures cut off at the bottom edge are rejected |
| Two overlapping players **merged into one box** | Visual spot-check | Duplicate-removal only merges boxes that are almost fully inside each other |
| A player cut off at the side was labelled **goalkeeper** (shirt sample hit the grass) | Visual spot-check | Boxes touching the side of the frame are not relabelled |
| Some referees were missed (sample hit the wall behind them) | Visual spot-check | Shirt colour now taken from the most colourful pixels in the shirt area |

### Known gaps

- **Ball:** the detector finds the ball in only ~23% of frames. It is small, often blurred and partly hidden by feet. This is the main thing to fix by hand in CVAT, and the main reason a model trained on this data will detect the ball poorly.
- **Far-away players** in the stadium clip are sometimes missed (they are ~10 px tall).
- **Referee/goalkeeper** classes come from kit-colour rules. They don't work when the official overlaps a player in another bright colour, or is cut off at the side of the frame. Clip 1 (too far away) and clip 4 (amateur, no kits) have no rules, so every person there is `player`.

## Project structure

```
config/labels.json               labels to paste into CVAT (Raw label editor)
config/rules.json                class list and limits used by the quality checks
config/class_overrides.json      kit-colour rules per clip (referee / goalkeeper)
ANNOTATION_GUIDELINES.md         the labelling rules (used when reviewing in CVAT)
scripts/extract_frames.py        video -> frames, skipping near-duplicates
scripts/auto_label.py            pretrained YOLOX-s -> pre-labels (COCO), crowd filtered out
scripts/apply_overrides.py       player -> referee / goalkeeper by shirt colour
scripts/validate_annotations.py  quality checks -> report + class chart
scripts/visualize.py             draws labels on frames + contact sheet
scripts/coco_to_yolo.py          COCO -> YOLO dataset with a block-based train/val split
scripts/train_yolo.py            optional: train YOLOv8n on the dataset
data/labels/instances_default.json   the final labels (COCO 1.0)
reports/                         quality reports, class charts, preview images
tests/                           pytest tests (10)
```

Frames and videos are not in the repo (see *Reproduce it*).

## How the auto-labeller works

1. **Detection:** YOLOX-s, pretrained on COCO and run with onnxruntime, finds `person` and `sports ball`. Each frame is also cut into four overlapping tiles and run again, because far-away players are too small for a single 640 px pass. Duplicate boxes from the tiles are then merged.
2. **Crowd filter:** a person is kept only if their feet are on the pitch. The pitch colour is estimated per frame from a colour histogram of the lower part of the image, so it works on both grass and dirt.
3. **Ball:** at most one ball per frame (the highest-scoring one).
4. **Officials:** every kept person starts as `player`. `apply_overrides.py` then relabels them by the colour of the shirt area, using one rule per clip, e.g. *clip 3: lime shirt → goalkeeper, light-blue shirt → referee*.

## Reproduce it

```bash
pip install -r requirements.txt
python -m pytest                      # 10 passed

# 1. model (35 MB)
curl -L -o models/yolox_s.onnx https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_s.onnx

# 2. footage: download the 4 clips listed in data/SOURCES.md into data/raw/ (1280x720 versions)

# 3. frames
python scripts/extract_frames.py --video data/raw/clip1_stadium.mp4  --out data/frames --every 30
python scripts/extract_frames.py --video data/raw/clip2_attack.mp4   --out data/frames --every 30
python scripts/extract_frames.py --video data/raw/clip3_midfield.mp4 --out data/frames --every 30
python scripts/extract_frames.py --video data/raw/clip4_pitch.mp4    --out data/frames --every 15

# 4. labels
python scripts/auto_label.py      --images data/frames --out data/prelabels/instances_default.json
python scripts/apply_overrides.py --coco data/prelabels/instances_default.json --out data/labels/instances_default.json

# 5. checks
python scripts/validate_annotations.py --coco data/labels/instances_default.json
python scripts/visualize.py --coco data/labels/instances_default.json --images data/frames

# 6. YOLO dataset (+ optional training)
python scripts/coco_to_yolo.py --coco data/labels/instances_default.json --images data/frames --out data/yolo_dataset
pip install ultralytics && python scripts/train_yolo.py --data data/yolo_dataset/data.yaml --epochs 40
```

## Reviewing the labels in CVAT

1. Create a free account at **app.cvat.ai**.
2. **Projects → + → Create a new project** (`football-broadcast`). Under labels, open the **Raw** tab, paste `config/labels.json`, then **Done → Submit & Open**.
3. **Create a task** in the project and upload all frames from `data/frames` (or `frames.zip`).
4. On the task, **Actions → Upload annotations**, choose **COCO 1.0**, and select `cvat_import/football_labels_coco.zip`. The model labels appear on every frame.
5. Open the job and correct the labels using `ANNOTATION_GUIDELINES.md`. Mainly add missing balls, fix referees and goalkeepers, and add far-away players. `N` draws a box and `F` / `D` go to the next / previous frame.
6. **Actions → Export task dataset → COCO 1.0**, then re-run `validate_annotations.py` on the export to check your corrections.

## Training results

A YOLOv8n model (pretrained on COCO, 3.1M parameters) was fine-tuned on the dataset for 40 epochs at 640 px on a 2-core CPU, which took about 50 minutes.

| Class | Val boxes | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|---|
| player | 277 | 0.92 | 0.82 | 0.92 | 0.66 |
| goalkeeper | 10 | 0.77 | 1.00 | 0.96 | 0.86 |
| referee | 20 | 0.85 | 0.60 | 0.66 | 0.58 |
| ball | 9 | 1.00 | 0.00 | 0.04 | 0.01 |
| **all** | 316 | 0.89 | 0.60 | **0.645** | 0.53 |

Curves, the confusion matrix and example predictions are in `reports/training/`.

**How to read these numbers:**
- The validation labels come from the same auto-labelling pipeline, so the score measures how well the trained model reproduces those labels. It is not accuracy against human-checked ground truth. Correcting the labels in CVAT and retraining would give a truer score.
- Validation has 40 frames from clips 2–4 (none from the far-away stadium clip), so the scores are rough. Goalkeeper's 0.96 rests on only 10 boxes.
- The **ball fails (0.04)** because only 48 frames have a ball label. This confirms the main gap in the data: more ball labels matter most.
- Some **referees are predicted as players**, mirroring the referees the kit-colour rules missed in the training labels. The model learns its labels' mistakes too.

**Why the train/val split is done in blocks:** neighbouring video frames look almost the same. With a random split, near-copies land in both train and val, and the validation score looks better than the model really is. So consecutive frames are kept together and whole blocks go to validation.

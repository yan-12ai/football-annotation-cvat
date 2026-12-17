<div align="center">

# ⚽ Football Broadcast Annotation

**A labelled dataset of football match frames (players, goalkeepers, referees and the ball), made with model-assisted labelling and reviewed in CVAT.**

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?style=flat-square&logo=opencv&logoColor=white)
![ONNX Runtime](https://img.shields.io/badge/ONNX_Runtime-005CED?style=flat-square&logo=onnx&logoColor=white)
![YOLOv8](https://img.shields.io/badge/YOLOv8-111F68?style=flat-square)
![CVAT](https://img.shields.io/badge/CVAT-COCO_1.0-0a7cff?style=flat-square)
![pytest](https://img.shields.io/badge/pytest-0A9EDC?style=flat-square&logo=pytest&logoColor=white)

<img src="reports/preview/contact_sheet.jpg" alt="Grid of labelled football frames" width="850">

</div>

I wanted to understand how annotation teams actually build datasets, so I took four free football clips and turned them into a training-ready dataset. Instead of drawing every box by hand, a pretrained detector makes the first labels, a few rules fix the classes, scripts check the result, and then everything goes into CVAT to be corrected by a person. That "pre-label, then correct" approach is how most labelling teams save time.

At the end I trained a small YOLOv8 model on the data to see how good the labels really were.

## The pipeline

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

## What I ended up with

| | |
|---|---|
| Footage | 4 free Pexels clips, about 104 s in total (a floodlit stadium, two league matches and an amateur dirt pitch) |
| Frames | 209 (1280×720) |
| Boxes | **1,512**: 1,344 players, 80 referees, 40 goalkeepers, 48 balls |
| Automatic checks, first run | 6 frames came out with no labels at all, which led me to two bugs in the pitch filter |
| Automatic checks, final run | **0 errors, 0 warnings** |
| My spot-check (12 random frames, 81 boxes) | 4 mistakes, so **about 95% of boxes were right** (1 missed player in a crowd of players, 1 box too big, 2 referees labelled as players) |
| Train / val split | 169 / 40 frames, split in blocks of frames that are next to each other |
| YOLOv8n trained on it | **mAP50 0.645** overall (player 0.92, goalkeeper 0.96, referee 0.66, ball 0.04) |

Only 48 of the 209 frames have a ball label. More on that below.

### Bugs the checks found

This was the most useful part of the project for me. Each problem was caught either by the validator or by me looking at the frames:

| What went wrong | How I noticed | What I changed |
|---|---|---|
| Stadium frames with the crowd at the bottom got **no labels** | Validator: "frame with no labels" | The pitch colour now comes from a colour histogram instead of a median. A crowd is a noisy mix of colours, the pitch is one colour |
| Close-up players cut off at the bottom of the frame were dropped | Validator: "frame with no labels" | If a player's feet are out of frame, I check the ground beside their legs instead |
| That fix let **people in the crowd** through at the bottom edge | Looking at the frames | Small figures cut off at the bottom edge are now rejected |
| Two overlapping players were **merged into one box** | Looking at the frames | Duplicate removal only merges boxes when one is almost completely inside the other |
| A player cut off at the side became a **goalkeeper**, because the shirt sample hit the grass | Looking at the frames | Boxes touching the side of the frame are never relabelled |
| Some referees were missed because the sample hit the wall behind them | Looking at the frames | The shirt colour now comes from the most colourful pixels in the shirt area |

### What still isn't great

- **The ball.** The detector only finds it in about 23% of frames. It's small, often blurry and hidden by feet. This is the main thing to fix by hand in CVAT, and it's why the trained model is bad at finding the ball.
- **Far-away players** in the stadium clip are sometimes missed. They're only about 10 px tall.
- **Referee and goalkeeper** labels come from kit-colour rules, so they break when an official overlaps a player in another bright colour, or is cut off at the edge. Clip 1 is too far away and clip 4 is an amateur game with no kits, so everyone in those is labelled `player`.

## How the auto-labelling works

1. **Detection.** YOLOX-s (pretrained on COCO, run with onnxruntime) looks for `person` and `sports ball`. Far-away players are too small for one 640 px pass, so each frame is also cut into four overlapping tiles and run again. Duplicate boxes from the tiles are merged afterwards.
2. **Crowd filter.** A person is only kept if their feet are on the pitch. The pitch colour is worked out per frame from the lower part of the image, so it works on both grass and dirt.
3. **Ball.** At most one ball per frame, the one with the highest score.
4. **Officials.** Everyone starts as `player`. Then `apply_overrides.py` relabels people by shirt colour, with one rule per clip, for example *clip 3: lime shirt → goalkeeper, light-blue shirt → referee*.

## Project structure

```
config/labels.json               labels to paste into CVAT (Raw label editor)
config/rules.json                class list and limits for the checks
config/class_overrides.json      kit-colour rules per clip (referee / goalkeeper)
ANNOTATION_GUIDELINES.md         my labelling rules, used when reviewing in CVAT
scripts/extract_frames.py        video -> frames, skipping near-duplicates
scripts/auto_label.py            YOLOX-s -> pre-labels (COCO), crowd filtered out
scripts/apply_overrides.py       player -> referee / goalkeeper by shirt colour
scripts/validate_annotations.py  quality checks -> report + class chart
scripts/visualize.py             draws the labels on frames + contact sheet
scripts/coco_to_yolo.py          COCO -> YOLO dataset with a block-based train/val split
scripts/train_yolo.py            optional: train YOLOv8n on the dataset
data/labels/instances_default.json   the final labels (COCO 1.0)
reports/                         quality reports, charts, preview images
tests/                           pytest tests (10)
```

The frames and videos aren't in the repo because of their size. The steps below download and recreate them.

## Running it yourself

```bash
pip install -r requirements.txt
python -m pytest                      # 10 passed

# 1. the detector (35 MB)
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

1. Make a free account at **app.cvat.ai**.
2. Go to **Projects → + → Create a new project** (I called mine `football-broadcast`). Under labels, open the **Raw** tab, paste in `config/labels.json`, then **Done → Submit & Open**.
3. **Create a task** in the project and upload all the frames from `data/frames` (or `frames.zip`).
4. On the task, pick **Actions → Upload annotations**, choose **COCO 1.0** and select `cvat_import/football_labels_coco.zip`. The model's labels show up on every frame.
5. Open the job and fix the labels using `ANNOTATION_GUIDELINES.md`. Mostly that means adding missing balls, fixing referees and goalkeepers, and adding far-away players. `N` draws a box, `F` and `D` go to the next and previous frame.
6. **Actions → Export task dataset → COCO 1.0**, then run `validate_annotations.py` on the export to check your fixes.

## Training results

I fine-tuned YOLOv8n (pretrained on COCO, 3.1M parameters) on the dataset for 40 epochs at 640 px. On my 2-core CPU it took about 50 minutes.

| Class | Val boxes | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|---|
| player | 277 | 0.92 | 0.82 | 0.92 | 0.66 |
| goalkeeper | 10 | 0.77 | 1.00 | 0.96 | 0.86 |
| referee | 20 | 0.85 | 0.60 | 0.66 | 0.58 |
| ball | 9 | 1.00 | 0.00 | 0.04 | 0.01 |
| **all** | 316 | 0.89 | 0.60 | **0.645** | 0.53 |

The curves, confusion matrix and some example predictions are in `reports/training/`.

A few things to keep in mind when reading these numbers:

- The validation labels come from the same auto-labelling pipeline, so this measures how well the model copies those labels, not how accurate it is against human-checked labels. Fixing the labels in CVAT and retraining would give a more honest score.
- Validation is only 40 frames from clips 2 to 4 (none from the far-away stadium clip), so the scores are rough. The goalkeeper's 0.96 is based on just 10 boxes.
- The **ball score (0.04)** is bad because only 48 frames have a ball label. More ball labels would help more than anything else.
- Some **referees get predicted as players**, which matches the referees the colour rules missed in the training data. The model learns the mistakes in its labels too.

**Why I split train and val in blocks:** frames next to each other in a video look almost identical. With a random split, near-copies end up in both sets and the validation score looks better than it should. So I keep neighbouring frames together and send whole blocks to validation.

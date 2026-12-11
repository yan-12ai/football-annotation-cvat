# Football Broadcast Annotation with CVAT

A small computer vision dataset of football broadcast frames, labelled by hand in **CVAT** for player, goalkeeper, referee and ball detection. It also includes Python tools to prepare the frames, check the labels for mistakes, and convert them into a format a YOLO model can train on.

The project covers the full path from raw video to training-ready data:

```
match video ──► extract_frames.py ──► CVAT (labelling) ──► COCO export
                                                              │
                          validate_annotations.py ◄───────────┤  (fix errors in CVAT, export again)
                          visualize.py            ◄───────────┤
                          coco_to_yolo.py         ◄───────────┘
                                │
                                ▼
                         train_yolo.py (optional)
```

## Results

> Fill this in once you finish labelling.

| | |
|---|---|
| Source footage | _e.g. 3 clips, ~4 min total_ |
| Frames labelled | _…_ |
| Boxes drawn | _…_ (player _…_, goalkeeper _…_, referee _…_, ball _…_) |
| Time spent labelling | _…_ hours |
| Issues found by the first quality check | _…_ errors, _…_ warnings |
| Issues after fixing | 0 errors |
| YOLO mAP50 (optional) | _…_ overall, ball _…_ |

![Labelled frames](reports/preview/contact_sheet.jpg)

## Project structure

```
config/labels.json             labels to paste into CVAT (Raw label editor)
config/rules.json              class list and rules used by the quality checks
ANNOTATION_GUIDELINES.md       how every frame is labelled
scripts/extract_frames.py      video -> frames, skipping near-duplicates
scripts/validate_annotations.py  quality checks on the CVAT export -> report + chart
scripts/visualize.py           draws the labels on frames + a contact sheet
scripts/coco_to_yolo.py        CVAT COCO export -> YOLO dataset with a train/val split
scripts/train_yolo.py          optional: train a small YOLOv8 model
tests/                         pytest tests for the checks and the converter
data/                          your videos, frames and exports (not uploaded to GitHub)
```

## Setup

```bash
pip install -r requirements.txt
python -m pytest            # should print 7 passed
```

## Step 1 – Get some footage

You need 2–5 minutes of football video that you are allowed to use. Some options:

- Free stock football clips (e.g. from Pexels, whose licence allows free use)
- Match clips from a public Kaggle dataset (check the dataset's licence)
- A local or college match you record yourself on your phone

Wide "broadcast-style" shots of the pitch work best. Put the videos in `data/raw/`.

## Step 2 – Extract frames

```bash
python scripts/extract_frames.py --video data/raw/match1.mp4 --out data/frames --every 15 --width 1280
```

This keeps one frame in every 15 (about 2 per second at 30 fps) and skips frames that are almost identical to the previous one. **Aim for 100–150 frames in total.** Delete any frames that are only graphics, logos or crowd.

## Step 3 – Label in CVAT

1. Create a free account at **app.cvat.ai**.
2. **Projects → + → Create a new project.** Name it `football-broadcast`.
3. In the labels section, open the **Raw** tab, paste the contents of `config/labels.json`, click **Done**, then **Submit & Open**.
4. In the project, **create a new task**. Name it after the clip (e.g. `match1`) and upload the frames from `data/frames`. Submit.
5. Open the task's **job** and start labelling with the **rectangle** tool, following `ANNOTATION_GUIDELINES.md`.
   - `N` starts drawing a new box, and `F` / `D` move to the next / previous frame.
   - Choose the label before drawing, or change it afterwards in the objects sidebar.
   - Save often (`Ctrl+S`).
6. When finished, set the job state to **completed**.

## Step 4 – Export

In the task, choose **Actions → Export task dataset**, pick the **COCO 1.0** format and start the export. Download the zip when it's ready and unzip it into `data/export/`. The labels are in `data/export/annotations/instances_default.json`.

## Step 5 – Check the labels

```bash
python scripts/validate_annotations.py --coco data/export/annotations/instances_default.json
```

This writes `reports/quality_report.md` and `reports/class_counts.png`. It checks for:

| Check | Why it matters |
|---|---|
| Box has zero size or goes outside the image | Breaks training or gives wrong coordinates |
| Box smaller than the minimum size | Usually a mis-click |
| Two near-identical boxes of the same class | Duplicate label; the model learns to predict two objects |
| More balls / goalkeepers / referees than possible | Usually a wrong class chosen |
| Label not in the agreed class list | Typo or a stray label |
| Frame with no labels | A frame that may have been skipped by mistake |

**Write down how many errors and warnings the first run finds**, then fix them in CVAT, export again and rerun until there are 0 errors. Record both numbers in the Results table.

Then look at the labels by eye:

```bash
python scripts/visualize.py --coco data/export/annotations/instances_default.json --images data/frames
```

## Step 6 – Convert to YOLO format

```bash
python scripts/coco_to_yolo.py --coco data/export/annotations/instances_default.json --images data/frames --out data/yolo_dataset
```

**Why the train/val split is done in blocks:** neighbouring video frames look almost the same. With a random split, near-copies land in both train and val, and the validation score looks better than the model really is. So consecutive frames are kept together and whole blocks go to validation.

## Step 7 (optional) – Train a small detector

```bash
pip install ultralytics
python scripts/train_yolo.py --data data/yolo_dataset/data.yaml --epochs 30
```

This trains the smallest YOLOv8 model on CPU (a GPU is faster if you have one) and prints the score for each class. With this little data, expect players to be detected well and the ball poorly, because it is tiny and often blurred. That gap shows why careful ball labelling and more data matter.

## What I learned

> Fill this in with your own notes – for example, which cases were hardest to label consistently, what the quality check caught, and how long a frame took on average.

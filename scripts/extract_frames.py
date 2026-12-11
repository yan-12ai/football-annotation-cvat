"""Extract frames from a match video for annotation in CVAT.

Takes one frame every N frames and skips frames that look almost the same
as the last saved one (e.g. a paused replay or a static wide shot), so you
don't waste time labelling duplicates.

Example:
    python scripts/extract_frames.py --video data/raw/match.mp4 --out data/frames --every 15
"""

import argparse
from pathlib import Path

import cv2
import numpy as np


def frame_difference(frame_a, frame_b, pixel_threshold=20):
    """Percentage of pixels that clearly changed between two frames (on small grey copies).

    Counting changed pixels works better than an average difference here: in a
    wide shot only small players move, so the average stays tiny even when the
    frame is genuinely new.
    """
    small_a = cv2.cvtColor(cv2.resize(frame_a, (320, 180)), cv2.COLOR_BGR2GRAY)
    small_b = cv2.cvtColor(cv2.resize(frame_b, (320, 180)), cv2.COLOR_BGR2GRAY)
    changed = cv2.absdiff(small_a, small_b) > pixel_threshold
    return float(np.mean(changed) * 100)


def extract_frames(video_path, out_dir, every=15, min_diff=0.5, max_frames=None, width=None):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise SystemExit(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"Video: {video_path} | {total} frames at {fps:.1f} fps")

    stem = Path(video_path).stem
    last_saved = None
    saved = skipped = index = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        if index % every == 0:
            if width and frame.shape[1] != width:
                height = int(frame.shape[0] * width / frame.shape[1])
                frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)

            if last_saved is not None and frame_difference(frame, last_saved) < min_diff:
                skipped += 1
            else:
                name = out_dir / f"{stem}_{index:06d}.jpg"
                cv2.imwrite(str(name), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
                last_saved = frame
                saved += 1
                if max_frames and saved >= max_frames:
                    break
        index += 1

    cap.release()
    print(f"Saved {saved} frames to {out_dir} (skipped {skipped} near-duplicates)")
    return saved, skipped


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--video", required=True, help="Path to the input video")
    parser.add_argument("--out", default="data/frames", help="Folder to save frames in")
    parser.add_argument("--every", type=int, default=15, help="Keep one frame every N frames")
    parser.add_argument("--min-diff", type=float, default=0.5,
                        help="Skip a frame if less than this %% of pixels changed since the last saved one")
    parser.add_argument("--max-frames", type=int, default=None, help="Stop after saving this many frames")
    parser.add_argument("--width", type=int, default=None, help="Resize frames to this width (keeps aspect ratio)")
    args = parser.parse_args()

    extract_frames(args.video, args.out, args.every, args.min_diff, args.max_frames, args.width)


if __name__ == "__main__":
    main()

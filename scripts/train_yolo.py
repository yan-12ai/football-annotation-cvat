"""Optional: train a small YOLO detector on your labelled frames.

This is a stretch step to show how annotated data feeds a model. With only
100-200 labelled frames, expect players to be detected well and the ball
poorly (it is tiny and blurry) - that gap is worth talking about in an interview.

Needs:  pip install ultralytics
Example:
    python scripts/train_yolo.py --data data/yolo_dataset/data.yaml --epochs 30
"""

import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="data/yolo_dataset/data.yaml", help="data.yaml from coco_to_yolo.py")
    parser.add_argument("--model", default="yolov8n.pt", help="Starting weights (n = smallest, fine on a laptop)")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--imgsz", type=int, default=640, help="960 helps small objects like the ball, but is ~2x slower")
    parser.add_argument("--device", default="cpu", help="'cpu', or '0' for an NVIDIA GPU")
    args = parser.parse_args()

    try:
        from ultralytics import YOLO
    except ImportError:
        raise SystemExit("Ultralytics is not installed. Run: pip install ultralytics")

    model = YOLO(args.model)
    model.train(data=args.data, epochs=args.epochs, imgsz=args.imgsz, device=args.device,
                project=str(Path("runs").resolve()), name="football", exist_ok=True)
    metrics = model.val()

    print("\nPer-class mAP50:")
    for position, class_id in enumerate(metrics.box.ap_class_index):
        print(f"  {model.names[int(class_id)]:<11} {metrics.box.ap50[position]:.3f}")
    print(f"Overall mAP50: {metrics.box.map50:.3f} | mAP50-95: {metrics.box.map:.3f}")


if __name__ == "__main__":
    main()

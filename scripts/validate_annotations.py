"""Quality checks for a CVAT export in COCO 1.0 format.

Finds the mistakes that usually creep into hand-labelled data:
  - boxes with zero size, or that go outside the image
  - boxes too small to be real (likely a mis-click)
  - two near-identical boxes of the same class on the same object (duplicates)
  - more objects of a class than is possible (e.g. two balls in one frame)
  - labels that are not in the agreed class list
  - frames with no labels at all (might have been skipped by mistake)

Writes a Markdown report and a class-count chart.

Example:
    python scripts/validate_annotations.py --coco data/export/annotations/instances_default.json
"""

import argparse
from collections import Counter
from pathlib import Path

from common import iou, load_coco, load_rules


def check_annotations(coco_path, rules):
    _, images, categories, anns_by_image = load_coco(coco_path)
    issues = []          # list of (severity, image file, message)
    class_counts = Counter()
    box_count = 0

    allowed = set(rules["classes"])
    min_size = rules.get("min_box_size_px", {})
    max_per_frame = rules.get("max_per_frame", {})
    dup_threshold = rules.get("duplicate_iou_threshold", 0.9)

    for cat_name in categories.values():
        if cat_name not in allowed:
            issues.append(("ERROR", "-", f"Label '{cat_name}' is not in the agreed class list"))

    for image_id, image in images.items():
        file_name = image["file_name"]
        img_w, img_h = image["width"], image["height"]
        anns = anns_by_image.get(image_id, [])

        if not anns:
            issues.append(("WARN", file_name, "No labels in this frame - check it was not skipped"))
            continue

        per_class = Counter()
        for ann in anns:
            name = categories.get(ann["category_id"], f"unknown_id_{ann['category_id']}")
            x, y, w, h = ann["bbox"]
            box_count += 1
            class_counts[name] += 1
            per_class[name] += 1

            if w <= 0 or h <= 0:
                issues.append(("ERROR", file_name, f"{name} box has zero size (id {ann['id']})"))
                continue
            if x < -1 or y < -1 or x + w > img_w + 1 or y + h > img_h + 1:
                issues.append(("ERROR", file_name, f"{name} box goes outside the image (id {ann['id']})"))
            limit = min_size.get(name, 0)
            if w < limit or h < limit:
                issues.append(("WARN", file_name,
                               f"{name} box is only {w:.0f}x{h:.0f}px - possible mis-click (id {ann['id']})"))

        for name, count in per_class.items():
            if name in max_per_frame and count > max_per_frame[name]:
                issues.append(("ERROR", file_name,
                               f"{count} '{name}' boxes, but at most {max_per_frame[name]} are possible"))

        for i in range(len(anns)):
            for j in range(i + 1, len(anns)):
                a, b = anns[i], anns[j]
                if a["category_id"] == b["category_id"] and iou(a["bbox"], b["bbox"]) >= dup_threshold:
                    name = categories.get(a["category_id"], "?")
                    issues.append(("ERROR", file_name,
                                   f"Duplicate {name} boxes (ids {a['id']} and {b['id']})"))

    summary = {
        "frames": len(images),
        "labelled_frames": sum(1 for anns in anns_by_image.values() if anns),
        "boxes": box_count,
        "class_counts": dict(class_counts),
        "errors": sum(1 for s, _, _ in issues if s == "ERROR"),
        "warnings": sum(1 for s, _, _ in issues if s == "WARN"),
    }
    return summary, issues


def write_report(summary, issues, out_path):
    lines = [
        "# Annotation quality report",
        "",
        f"- Frames: **{summary['frames']}** ({summary['labelled_frames']} with labels)",
        f"- Boxes: **{summary['boxes']}**",
        f"- Errors: **{summary['errors']}** | Warnings: **{summary['warnings']}**",
        "",
        "## Boxes per class",
        "",
        "| Class | Boxes |",
        "|---|---|",
    ]
    for name, count in sorted(summary["class_counts"].items(), key=lambda kv: -kv[1]):
        lines.append(f"| {name} | {count} |")

    lines += ["", "## Issues", ""]
    if not issues:
        lines.append("No issues found.")
    else:
        lines += ["| Severity | Frame | Problem |", "|---|---|---|"]
        for severity, frame, message in sorted(issues, key=lambda i: (i[0] != "ERROR", i[1])):
            lines.append(f"| {severity} | {frame} | {message} |")

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def save_class_chart(class_counts, out_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = sorted(class_counts, key=lambda n: -class_counts[n])
    values = [class_counts[n] for n in names]

    fig, ax = plt.subplots(figsize=(6, 3.2))
    ax.barh(names[::-1], values[::-1], color="#3d7eff")
    for i, v in enumerate(values[::-1]):
        ax.text(v, i, f" {v}", va="center", fontsize=9)
    ax.set_xlabel("Boxes")
    ax.set_title("Boxes per class")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--coco", required=True, help="COCO json exported from CVAT")
    parser.add_argument("--report", default="reports/quality_report.md", help="Where to write the report")
    parser.add_argument("--chart", default="reports/class_counts.png", help="Where to save the class chart")
    args = parser.parse_args()

    summary, issues = check_annotations(args.coco, load_rules())
    write_report(summary, issues, args.report)
    if summary["class_counts"]:
        save_class_chart(summary["class_counts"], args.chart)

    print(f"{summary['frames']} frames, {summary['boxes']} boxes")
    print(f"{summary['errors']} errors, {summary['warnings']} warnings -> {args.report}")
    raise SystemExit(1 if summary["errors"] else 0)


if __name__ == "__main__":
    main()

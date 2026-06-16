"""
Select balanced pseudo labels from proposal-guided candidates.

This script does three important things:
1) score thresholding by class;
2) class-wise NMS per image;
3) global per-class caps to prevent pseudo-label imbalance.

It writes YOLO-format pseudo labels and a pseudo_report.csv.
"""
import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

import torch

sys.path.append(str(Path(__file__).resolve().parent))
from common_pg import load_names, parse_float_list, parse_int_list, classwise_nms, xyxy_to_yolo


def read_candidates(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append(r)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out-label-dir", required=True)
    ap.add_argument("--thresholds", default="0.08,0.08,0.04,0.25,0.10,0.08,0.06,0.06,0.10,0.04")
    ap.add_argument("--max-counts", default="40000,35000,18000,90000,18000,18000,16000,15000,8000,25000")
    ap.add_argument("--nms-iou", type=float, default=0.60)
    ap.add_argument("--max-per-image", type=int, default=300)
    ap.add_argument("--min-wh", type=float, default=2.0)
    ap.add_argument("--keep-empty", action="store_true", help="write empty labels for images without selected boxes")
    args = ap.parse_args()

    names = load_names(args.data)
    nc = len(names)
    thresholds = parse_float_list(args.thresholds, nc)
    max_counts = parse_int_list(args.max_counts, nc)
    rows = read_candidates(args.candidates)
    out_dir = Path(args.out_label_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Filter and group per image
    by_img = defaultdict(list)
    for r in rows:
        c = int(r["cls"]); score = float(r["score"])
        if c < 0 or c >= nc:
            continue
        if score < thresholds[c]:
            continue
        x1, y1, x2, y2 = map(float, [r["x1"], r["y1"], r["x2"], r["y2"]])
        if x2 - x1 < args.min_wh or y2 - y1 < args.min_wh:
            continue
        by_img[r["stem"]].append(r)

    # NMS per image, then collect globally
    selected_after_nms = []
    for stem, items in by_img.items():
        boxes = torch.tensor([[float(i["x1"]), float(i["y1"]), float(i["x2"]), float(i["y2"])] for i in items]).float()
        scores = torch.tensor([float(i["score"]) for i in items]).float()
        cls = torch.tensor([int(i["cls"]) for i in items]).long()
        keep = classwise_nms(boxes, scores, cls, args.nms_iou)
        if args.max_per_image > 0:
            keep = keep[:args.max_per_image]
        for k in keep.tolist():
            selected_after_nms.append(items[k])

    # Global class-wise cap: keep top scores for each class
    by_cls = defaultdict(list)
    for r in selected_after_nms:
        by_cls[int(r["cls"])].append(r)
    final_rows = []
    for c in range(nc):
        items = sorted(by_cls[c], key=lambda r: float(r["score"]), reverse=True)
        if max_counts[c] > 0:
            items = items[:max_counts[c]]
        final_rows.extend(items)

    # Write labels per image
    labels_by_stem = defaultdict(list)
    for r in final_rows:
        w, h = int(float(r["width"])), int(float(r["height"]))
        box = [float(r["x1"]), float(r["y1"]), float(r["x2"]), float(r["y2"])]
        xc, yc, bw, bh = xyxy_to_yolo(box, w, h)
        if bw <= 0 or bh <= 0:
            continue
        labels_by_stem[r["stem"]].append((int(r["cls"]), xc, yc, bw, bh, float(r["score"])))

    # Clear old label files to avoid stale pseudo labels
    for p in out_dir.glob("*.txt"):
        p.unlink()
    for stem, labs in labels_by_stem.items():
        labs = sorted(labs, key=lambda x: x[-1], reverse=True)
        with open(out_dir / f"{stem}.txt", "w", encoding="utf-8") as f:
            for c, xc, yc, bw, bh, _score in labs:
                f.write(f"{c} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}\n")

    counts = [0] * nc
    score_sum = [0.0] * nc
    for r in final_rows:
        c = int(r["cls"]); counts[c] += 1; score_sum[c] += float(r["score"])

    report = out_dir.parent / "pseudo_report_proposal_guided.csv"
    with open(report, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["class_id", "class_name", "count", "threshold", "max_count", "mean_score"])
        for c, name in enumerate(names):
            mean_score = score_sum[c] / counts[c] if counts[c] else 0.0
            writer.writerow([c, name, counts[c], thresholds[c], max_counts[c], f"{mean_score:.6f}"])
    print("Final pseudo-label counts:")
    for c, name in enumerate(names):
        print(f"  {c:2d} {name:16s}: {counts[c]}")
    print(f"Wrote YOLO labels to: {out_dir}")
    print(f"Report: {report}")


if __name__ == "__main__":
    main()

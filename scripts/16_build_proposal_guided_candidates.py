"""
Build proposal-guided pseudo-label candidates.

Core idea:
- proposal teacher boxes are used for localization;
- DAPA teacher detections provide open-vocabulary semantic guidance;
- if no DAPA match is found, proposal fallback can be used with a lower weight.

The output is a CSV candidate pool. Use 17_select_balanced_pseudo_labels.py
to apply global class balancing and write YOLO label files.
"""
import argparse
import csv
import sys
from pathlib import Path

import cv2
import torch

sys.path.append(str(Path(__file__).resolve().parent))
from common_pg import (
    load_names, resolve_data_path, list_images_from_source, read_raw_pred,
    box_iou_xyxy, parse_float_list
)


def combine_score(prop_conf, sem_conf, iou, mode="geom", prop_w=0.5, iou_w=0.25):
    prop_conf = float(prop_conf); sem_conf = float(sem_conf); iou = float(iou)
    if mode == "proposal":
        base = prop_conf
    elif mode == "semantic":
        base = sem_conf
    elif mode == "weighted":
        base = (prop_conf ** prop_w) * (sem_conf ** (1.0 - prop_w))
    else:  # geom
        base = (prop_conf * sem_conf) ** 0.5
    if iou > 0:
        base *= (1.0 - iou_w) + iou_w * iou
    return float(base)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", default="train")
    ap.add_argument("--proposal-raw", required=True, help="raw dir from closed-set/proposal teacher")
    ap.add_argument("--dapa-raw", required=True, help="raw dir from DAPA semantic teacher")
    ap.add_argument("--out-csv", required=True)
    ap.add_argument("--proposal-conf-min", type=float, default=0.02)
    ap.add_argument("--dapa-conf-min", type=float, default=0.001)
    ap.add_argument("--match-iou", type=float, default=0.25)
    ap.add_argument("--score-mode", default="geom", choices=["geom", "weighted", "proposal", "semantic"])
    ap.add_argument("--prop-w", type=float, default=0.55)
    ap.add_argument("--iou-w", type=float, default=0.25)
    ap.add_argument("--fallback-proposal", action="store_true", help="Use proposal class if no DAPA match")
    ap.add_argument("--fallback-weight", type=float, default=0.55)
    ap.add_argument("--pair-repair", action="store_true", help="Repair pedestrian/people confusion using proposal class")
    ap.add_argument("--repair-prop-conf", type=float, default=0.10)
    ap.add_argument("--class-bias", default="", help="optional per-class score multiplier, 10 values")
    args = ap.parse_args()

    names = load_names(args.data)
    nc = len(names)
    class_bias = parse_float_list(args.class_bias, nc, default=1.0)
    images = list_images_from_source(resolve_data_path(args.data, args.split))
    proposal_raw = Path(args.proposal_raw)
    dapa_raw = Path(args.dapa_raw)
    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    fields = [
        "image", "stem", "width", "height", "cls", "score",
        "x1", "y1", "x2", "y2", "prop_cls", "prop_conf",
        "dapa_cls", "dapa_conf", "match_iou", "source"
    ]
    total = 0
    source_counts = {"matched": 0, "fallback": 0}

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for idx, img in enumerate(images, 1):
            im = cv2.imread(str(img))
            if im is None:
                continue
            h, w = im.shape[:2]
            p_boxes, p_scores, p_cls = read_raw_pred(proposal_raw / f"{img.stem}.txt")
            d_boxes, d_scores, d_cls = read_raw_pred(dapa_raw / f"{img.stem}.txt")
            if p_boxes.numel() == 0:
                continue
            prop_keep = p_scores >= args.proposal_conf_min
            p_boxes, p_scores, p_cls = p_boxes[prop_keep], p_scores[prop_keep], p_cls[prop_keep]
            if d_boxes.numel() > 0:
                d_keep = d_scores >= args.dapa_conf_min
                d_boxes, d_scores, d_cls = d_boxes[d_keep], d_scores[d_keep], d_cls[d_keep]
            ious = box_iou_xyxy(p_boxes, d_boxes) if d_boxes.numel() else torch.zeros((p_boxes.shape[0], 0))

            for i in range(p_boxes.shape[0]):
                prop_c = int(p_cls[i])
                prop_s = float(p_scores[i])
                if prop_c < 0 or prop_c >= nc:
                    continue
                best_j = -1
                best_val = -1.0
                best_iou = 0.0
                if ious.shape[1] > 0:
                    js = torch.where(ious[i] >= args.match_iou)[0]
                    for j in js.tolist():
                        # semantic match score favors high DAPA conf and higher IoU
                        val = float(d_scores[j]) * (0.5 + 0.5 * float(ious[i, j]))
                        if val > best_val:
                            best_val = val; best_j = int(j); best_iou = float(ious[i, j])
                if best_j >= 0:
                    sem_c = int(d_cls[best_j])
                    sem_s = float(d_scores[best_j])
                    final_c = sem_c
                    source = "matched"
                elif args.fallback_proposal:
                    sem_c = -1
                    sem_s = prop_s * args.fallback_weight
                    final_c = prop_c
                    best_iou = 0.0
                    source = "fallback"
                else:
                    continue

                # Pedestrian/people repair. If proposal teacher is confident about either 0/1,
                # keep proposal class for this confusing pair instead of DAPA class.
                if args.pair_repair and prop_c in (0, 1) and final_c in (0, 1) and prop_s >= args.repair_prop_conf:
                    final_c = prop_c

                if final_c < 0 or final_c >= nc:
                    continue
                score = combine_score(prop_s, sem_s, best_iou, mode=args.score_mode, prop_w=args.prop_w, iou_w=args.iou_w)
                score *= float(class_bias[final_c])
                x1, y1, x2, y2 = [float(x) for x in p_boxes[i].tolist()]
                if x2 - x1 <= 1 or y2 - y1 <= 1:
                    continue
                writer.writerow({
                    "image": str(img).replace("\\", "/"), "stem": img.stem,
                    "width": w, "height": h, "cls": final_c, "score": f"{score:.8f}",
                    "x1": f"{x1:.3f}", "y1": f"{y1:.3f}", "x2": f"{x2:.3f}", "y2": f"{y2:.3f}",
                    "prop_cls": prop_c, "prop_conf": f"{prop_s:.8f}",
                    "dapa_cls": sem_c, "dapa_conf": f"{sem_s:.8f}", "match_iou": f"{best_iou:.6f}",
                    "source": source,
                })
                total += 1; source_counts[source] += 1
            if idx % 200 == 0:
                print(f"[{idx}/{len(images)}] candidates so far: {total}")
    print(f"Done. Candidates: {total}")
    print(f"Source counts: {source_counts}")
    print(f"Saved to: {out_csv}")


if __name__ == "__main__":
    main()

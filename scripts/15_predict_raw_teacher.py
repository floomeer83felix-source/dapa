"""
Generate raw predictions for proposal-guided DAPA-ST.

Output per image under --out-dir/raw:
    cls conf x1 y1 x2 y2

Use this for:
1) DAPA semantic teacher with --model-type yoloe and --prompt dapa_prompt.pt
2) closed-set YOLO/YOLOE proposal teacher without prompt
"""
import argparse
import sys
from pathlib import Path
import torch

sys.path.append(str(Path(__file__).resolve().parent))
from common_pg import load_names, resolve_data_path, list_images_from_source, load_prompt, set_yoloe_classes, write_raw_pred


def load_model(args, names):
    if args.model_type.lower() == "yoloe":
        from ultralytics import YOLOE
        model = YOLOE(args.weights)
        if args.prompt:
            pe = load_prompt(args.prompt)
            set_yoloe_classes(model, names, pe)
            print(f"Loaded YOLOE prompt: {args.prompt}")
    else:
        from ultralytics import YOLO
        model = YOLO(args.weights)
    return model


def run_predict(model, image_path, imgsz, args):
    results = model.predict(
        source=str(image_path), imgsz=imgsz, conf=args.conf, iou=args.iou,
        max_det=args.max_det, device=args.device, verbose=False, save=False
    )
    if not results:
        return torch.empty((0, 4)), torch.empty((0,)), torch.empty((0,), dtype=torch.long)
    r = results[0]
    if r.boxes is None or len(r.boxes) == 0:
        return torch.empty((0, 4)), torch.empty((0,)), torch.empty((0,), dtype=torch.long)
    return (
        r.boxes.xyxy.detach().cpu().float(),
        r.boxes.conf.detach().cpu().float(),
        r.boxes.cls.detach().cpu().long(),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--model-type", default="yoloe", choices=["yoloe", "yolo"])
    ap.add_argument("--prompt", default="", help="DAPA prompt .pt for YOLOE semantic teacher")
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", default="train")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--imgsz", default="960", help="single or comma separated, e.g. 960,1280")
    ap.add_argument("--conf", type=float, default=0.001)
    ap.add_argument("--iou", type=float, default=0.70)
    ap.add_argument("--max-det", type=int, default=1000)
    ap.add_argument("--device", default="0")
    args = ap.parse_args()

    names = load_names(args.data)
    images = list_images_from_source(resolve_data_path(args.data, args.split))
    out_raw = Path(args.out_dir) / "raw"
    out_raw.mkdir(parents=True, exist_ok=True)
    imgsz_list = [int(x) for x in args.imgsz.split(",") if x.strip()]

    model = load_model(args, names)
    for i, img in enumerate(images, 1):
        all_boxes, all_conf, all_cls = [], [], []
        for sz in imgsz_list:
            b, s, c = run_predict(model, img, sz, args)
            if b.numel():
                all_boxes.append(b); all_conf.append(s); all_cls.append(c)
        if all_boxes:
            boxes = torch.cat(all_boxes, 0)
            conf = torch.cat(all_conf, 0)
            cls = torch.cat(all_cls, 0)
        else:
            boxes = torch.empty((0, 4)); conf = torch.empty((0,)); cls = torch.empty((0,), dtype=torch.long)
        write_raw_pred(out_raw / f"{img.stem}.txt", boxes, conf, cls)
        if i % 200 == 0:
            print(f"[{i}/{len(images)}] {img.name}: {len(conf)} predictions")
    print(f"Done. Raw predictions saved to: {out_raw}")


if __name__ == "__main__":
    main()

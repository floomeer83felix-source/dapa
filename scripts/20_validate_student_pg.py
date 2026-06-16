"""Validate proposal-guided DAPA-ST student."""
import argparse
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent))
from common_pg import load_names, load_prompt, set_yoloe_classes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--model-type", default="yoloe", choices=["yoloe", "yolo"])
    ap.add_argument("--prompt", default="")
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--device", default="0")
    ap.add_argument("--project", default="runs/detect/dapa_st_pg_val")
    ap.add_argument("--name", default="student_val")
    args = ap.parse_args()

    if args.model_type == "yoloe":
        from ultralytics import YOLOE
        model = YOLOE(args.weights)
        if args.prompt:
            names = load_names(args.data)
            pe = load_prompt(args.prompt)
            set_yoloe_classes(model, names, pe)
            print("Loaded prompt:", args.prompt)
    else:
        from ultralytics import YOLO
        model = YOLO(args.weights)

    metrics = model.val(
        data=args.data, imgsz=args.imgsz, batch=args.batch, device=args.device,
        project=args.project, name=args.name, split="val", verbose=True, plots=False,
    )
    try:
        print(f"mAP50: {metrics.box.map50}")
        print(f"mAP50-95: {metrics.box.map}")
        print(f"P: {metrics.box.mp}")
        print(f"R: {metrics.box.mr}")
    except Exception:
        print(metrics)


if __name__ == "__main__":
    main()

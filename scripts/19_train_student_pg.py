"""Train YOLOE/YOLO student on proposal-guided DAPA-ST pseudo labels."""
import argparse
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent))
from common_pg import load_names, load_prompt, set_yoloe_classes

DAPA_PROMPT_PATH = ""


def build_dapa_pe_trainer():
    from ultralytics.models.yolo.yoloe import YOLOEPETrainer

    class DAPAPETrainer(YOLOEPETrainer):
        def get_model(self, cfg=None, weights=None, verbose: bool = True):
            model = super().get_model(cfg=cfg, weights=weights, verbose=verbose)
            if DAPA_PROMPT_PATH:
                raw_names = self.data["names"]
                names = list(raw_names.values()) if isinstance(raw_names, dict) else list(raw_names)
                pe = load_prompt(DAPA_PROMPT_PATH)
                model.set_classes(names, pe)
                model.model[-1].fuse(model.pe)
                print("Fused DAPA prompt in trainer:", DAPA_PROMPT_PATH)
            return model

    return DAPAPETrainer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--cfg", default="yoloe-26n.yaml", help="YOLOE detect cfg used when loading YOLOE weights")
    ap.add_argument("--data", required=True)
    ap.add_argument("--model-type", default="yoloe", choices=["yoloe", "yolo"])
    ap.add_argument("--prompt", default="", help="DAPA prompt used to initialize YOLOE classes")
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--device", default="0")
    ap.add_argument("--lr0", type=float, default=1e-4)
    ap.add_argument("--lrf", type=float, default=0.01)
    ap.add_argument("--optimizer", default="AdamW")
    ap.add_argument("--freeze", default="")
    ap.add_argument("--project", default="runs/detect/dapa_st_pg")
    ap.add_argument("--name", default="proposal_guided_e50")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--patience", type=int, default=30)
    ap.add_argument("--cos-lr", action="store_true")
    ap.add_argument("--close-mosaic", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    if args.model_type == "yoloe":
        from ultralytics import YOLOE
        global DAPA_PROMPT_PATH
        DAPA_PROMPT_PATH = args.prompt
        DAPAPETrainer = build_dapa_pe_trainer()
        model = YOLOE(args.cfg)
        model.load(args.weights)
        if args.prompt:
            names = load_names(args.data)
            pe = load_prompt(args.prompt)
            set_yoloe_classes(model, names, pe)
            print("Initialized YOLOE classes from prompt:", args.prompt)
    else:
        from ultralytics import YOLO
        model = YOLO(args.weights)

    kwargs = dict(
        data=args.data, imgsz=args.imgsz, epochs=args.epochs, batch=args.batch,
        device=args.device, lr0=args.lr0, lrf=args.lrf, optimizer=args.optimizer,
        project=args.project, name=args.name, workers=args.workers,
        patience=args.patience, close_mosaic=args.close_mosaic, seed=args.seed,
        verbose=True,
    )
    if args.cos_lr:
        kwargs["cos_lr"] = True
    if args.model_type == "yoloe":
        kwargs["pretrained"] = args.weights
        kwargs["trainer"] = DAPAPETrainer
    if args.freeze:
        try:
            kwargs["freeze"] = int(args.freeze)
        except ValueError:
            kwargs["freeze"] = args.freeze
    model.train(**kwargs)


if __name__ == "__main__":
    main()

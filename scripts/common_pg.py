import os
import csv
import shutil
from pathlib import Path
from typing import List, Tuple, Optional, Dict, Iterable

import torch
import yaml

VISDRONE_NAMES = [
    "pedestrian", "people", "bicycle", "car", "van",
    "truck", "tricycle", "awning-tricycle", "bus", "motor"
]

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def load_yaml(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_names(data_yaml: str) -> List[str]:
    data = load_yaml(data_yaml)
    names = data.get("names", VISDRONE_NAMES)
    if isinstance(names, dict):
        keys = sorted(names.keys(), key=lambda x: int(x) if str(x).isdigit() else x)
        names = [names[k] for k in keys]
    return [str(n).split("/", 1)[0] for n in names]


def resolve_one_path(base: Path, value: str) -> Path:
    p = Path(value)
    if not p.is_absolute():
        p = base / p
    return p


def resolve_data_path(data_yaml: str, split: str = "train"):
    data = load_yaml(data_yaml)
    base = Path(data_yaml).parent
    if data.get("path"):
        base = Path(data["path"])
        if not base.is_absolute():
            base = Path(data_yaml).parent / base
    value = data.get(split)
    if value is None:
        raise KeyError(f"'{split}' not found in {data_yaml}")
    if isinstance(value, (list, tuple)):
        return [resolve_one_path(base, x) for x in value]
    return resolve_one_path(base, value)


def list_images_from_source(source) -> List[Path]:
    if isinstance(source, list):
        out = []
        for x in source:
            out.extend(list_images_from_source(x))
        return sorted(set(out))
    source = Path(source)
    if source.is_file() and source.suffix.lower() == ".txt":
        imgs = []
        with open(source, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    imgs.append(Path(line))
        return imgs
    if source.is_dir():
        return sorted([p for p in source.rglob("*") if p.suffix.lower() in IMG_EXTS])
    raise FileNotFoundError(f"Cannot list images from {source}")


def safe_copy_or_link(src: Path, dst: Path, mode: str = "copy"):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    if mode == "symlink":
        try:
            os.symlink(str(src), str(dst))
            return
        except Exception:
            pass
    shutil.copy2(src, dst)


def read_raw_pred(path: Path) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # raw line: cls conf x1 y1 x2 y2
    rows = []
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split()
                if len(parts) < 6:
                    continue
                rows.append([float(x) for x in parts[:6]])
    if not rows:
        return torch.empty((0, 4)), torch.empty((0,)), torch.empty((0,), dtype=torch.long)
    t = torch.tensor(rows).float()
    cls = t[:, 0].long()
    conf = t[:, 1].float()
    boxes = t[:, 2:6].float()
    return boxes, conf, cls


def write_raw_pred(path: Path, boxes: torch.Tensor, conf: torch.Tensor, cls: torch.Tensor):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for b, s, c in zip(boxes.cpu(), conf.cpu(), cls.cpu()):
            x1, y1, x2, y2 = b.tolist()
            f.write(f"{int(c)} {float(s):.6f} {x1:.3f} {y1:.3f} {x2:.3f} {y2:.3f}\n")


def box_iou_xyxy(box1: torch.Tensor, box2: torch.Tensor) -> torch.Tensor:
    if box1.numel() == 0 or box2.numel() == 0:
        return torch.zeros((box1.shape[0], box2.shape[0]), device=box1.device)
    lt = torch.max(box1[:, None, :2], box2[:, :2])
    rb = torch.min(box1[:, None, 2:], box2[:, 2:])
    wh = (rb - lt).clamp(min=0)
    inter = wh[..., 0] * wh[..., 1]
    area1 = ((box1[:, 2] - box1[:, 0]).clamp(min=0) * (box1[:, 3] - box1[:, 1]).clamp(min=0))[:, None]
    area2 = ((box2[:, 2] - box2[:, 0]).clamp(min=0) * (box2[:, 3] - box2[:, 1]).clamp(min=0))
    return inter / (area1 + area2 - inter + 1e-7)


def nms_xyxy(boxes: torch.Tensor, scores: torch.Tensor, iou_thr: float) -> torch.Tensor:
    if boxes.numel() == 0:
        return torch.empty((0,), dtype=torch.long, device=boxes.device)
    order = scores.argsort(descending=True)
    keep = []
    while order.numel() > 0:
        i = order[0]
        keep.append(i)
        if order.numel() == 1:
            break
        ious = box_iou_xyxy(boxes[i].view(1, 4), boxes[order[1:]]).view(-1)
        order = order[1:][ious <= iou_thr]
    return torch.stack(keep) if keep else torch.empty((0,), dtype=torch.long, device=boxes.device)


def classwise_nms(boxes: torch.Tensor, scores: torch.Tensor, cls: torch.Tensor, iou_thr: float) -> torch.Tensor:
    keep_all = []
    for c in cls.unique().tolist():
        idx = torch.where(cls == c)[0]
        keep = nms_xyxy(boxes[idx], scores[idx], iou_thr)
        if keep.numel():
            keep_all.append(idx[keep])
    if not keep_all:
        return torch.empty((0,), dtype=torch.long, device=boxes.device)
    keep_all = torch.cat(keep_all)
    return keep_all[scores[keep_all].argsort(descending=True)]


def parse_float_list(s: str, n: int, default: Optional[float] = None) -> List[float]:
    if s is None or str(s).strip() == "":
        if default is None:
            raise ValueError("empty list and no default")
        return [default] * n
    vals = [float(x) for x in str(s).split(",") if str(x).strip()]
    if len(vals) == 1:
        vals = vals * n
    if len(vals) != n:
        raise ValueError(f"Expected 1 or {n} values, got {len(vals)}: {s}")
    return vals


def parse_int_list(s: str, n: int, default: Optional[int] = None) -> List[int]:
    if s is None or str(s).strip() == "":
        if default is None:
            raise ValueError("empty list and no default")
        return [default] * n
    vals = [int(float(x)) for x in str(s).split(",") if str(x).strip()]
    if len(vals) == 1:
        vals = vals * n
    if len(vals) != n:
        raise ValueError(f"Expected 1 or {n} values, got {len(vals)}: {s}")
    return vals


def xyxy_to_yolo(box, width: int, height: int):
    x1, y1, x2, y2 = [float(x) for x in box]
    x1 = max(0.0, min(float(width - 1), x1))
    y1 = max(0.0, min(float(height - 1), y1))
    x2 = max(0.0, min(float(width - 1), x2))
    y2 = max(0.0, min(float(height - 1), y2))
    bw = max(0.0, x2 - x1)
    bh = max(0.0, y2 - y1)
    xc = x1 + bw / 2.0
    yc = y1 + bh / 2.0
    return xc / width, yc / height, bw / width, bh / height


def load_prompt(prompt_path: str) -> torch.Tensor:
    pack = torch.load(prompt_path, map_location="cpu")
    pe = pack.get("prompt", pack.get("prompt_pe", pack.get("pe", None)))
    if pe is None:
        raise KeyError(f"{prompt_path} must contain 'prompt', 'prompt_pe' or 'pe'")
    return pe.float()


def set_yoloe_classes(yolo, names: List[str], pe: torch.Tensor):
    if pe.dim() == 2:
        pe = pe.unsqueeze(0)
    if hasattr(yolo.model, "set_classes"):
        yolo.model.set_classes(names, pe.float())
    elif hasattr(yolo, "set_classes"):
        yolo.set_classes(names, pe.float())
    else:
        raise AttributeError("Cannot find set_classes() on YOLOE wrapper or model.")

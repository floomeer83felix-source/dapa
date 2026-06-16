"""Create YOLO-style pseudo dataset from proposal-guided labels."""
import argparse
import sys
from pathlib import Path
import yaml

sys.path.append(str(Path(__file__).resolve().parent))
from common_pg import load_yaml, load_names, resolve_data_path, list_images_from_source, safe_copy_or_link


def resolve_val_path(data_yaml):
    data = load_yaml(data_yaml)
    base = Path(data_yaml).parent
    if data.get("path"):
        base = Path(data["path"])
        if not base.is_absolute():
            base = Path(data_yaml).parent / base
    val = data.get("val")
    if isinstance(val, list):
        val = val[0]
    p = Path(val)
    if not p.is_absolute():
        p = base / p
    return str(p).replace("\\", "/")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--pseudo-label-dir", required=True)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--image-mode", default="copy", choices=["copy", "symlink"])
    ap.add_argument("--skip-empty", action="store_true")
    ap.add_argument("--name", default="VisDrone_DAPA_ST_proposal_guided")
    args = ap.parse_args()

    names = load_names(args.data)
    train_images = list_images_from_source(resolve_data_path(args.data, "train"))
    pseudo_dir = Path(args.pseudo_label_dir)
    out_root = Path(args.out_root)
    img_out = out_root / "images" / "train"
    lab_out = out_root / "labels" / "train"
    img_out.mkdir(parents=True, exist_ok=True)
    lab_out.mkdir(parents=True, exist_ok=True)

    kept = skipped = 0
    for img in train_images:
        pseudo = pseudo_dir / f"{img.stem}.txt"
        has_pseudo = pseudo.exists() and pseudo.stat().st_size > 0
        if args.skip_empty and not has_pseudo:
            skipped += 1
            continue
        safe_copy_or_link(img, img_out / img.name, mode=args.image_mode)
        dst_label = lab_out / f"{img.stem}.txt"
        if has_pseudo:
            dst_label.write_text(pseudo.read_text(encoding="utf-8"), encoding="utf-8")
        else:
            dst_label.write_text("", encoding="utf-8")
        kept += 1

    yaml_path = out_root / "VisDrone_DAPA_ST_proposal_guided.yaml"
    out_yaml = {
        "path": str(out_root).replace("\\", "/"),
        "train": "images/train",
        "val": resolve_val_path(args.data),
        "names": {i: n for i, n in enumerate(names)},
    }
    with open(yaml_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(out_yaml, f, allow_unicode=True, sort_keys=False)
    print(f"Kept images: {kept}, skipped: {skipped}")
    print(f"Pseudo dataset YAML: {yaml_path}")


if __name__ == "__main__":
    main()

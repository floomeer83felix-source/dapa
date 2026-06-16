# DAPA-ST YOLOE Final Experiment

This repository contains the minimal code and assets for the best-performing
proposal-guided DAPA-ST YOLOE experiment on VisDrone.

## Best Result

| Method | mAP50 | mAP50-95 |
|---|---:|---:|
| DAPA-ST hybrid e50 | 0.16741 | 0.10099 |
| DAPA-ST hybrid e100 from e50 best | **0.17640** | **0.10640** |

The final checkpoint is included:

```text
weights/dapa_st_hybrid_e100_best.pt
```

The DAPA prompt used for validation/inference is also included:

```text
prompts/dapa_prompt_calib1000_vpe32.pt
```

## Included Files

```text
scripts/
  common_pg.py
  15_predict_raw_teacher.py
  16_build_proposal_guided_candidates.py
  17_select_balanced_pseudo_labels.py
  18_make_pseudo_dataset_pg.py
  19_train_student_pg.py
  20_validate_student_pg.py

configs/
  visdrone_yolo.yaml

weights/
  dapa_st_hybrid_e100_best.pt

prompts/
  dapa_prompt_calib1000_vpe32.pt

results/
  comparison.csv
  per_class_ap_hybrid_e100_from_e50best.csv
  pseudo_label_distribution_hybrid.csv
```

Large datasets, raw prediction folders, pseudo-label folders, training runs, and
base pretrained weights are intentionally not included.

## Environment

Use the same YOLOE/Ultralytics environment as the experiment workspace.

Known working setup:

```text
Python 3.9
PyTorch 2.5.1
CUDA GPU
Ultralytics YOLOE codebase compatible with YOLOE-26n
```

The base YOLOE pretrained weight is expected at:

```text
E:/yolo/yolo26-e/yoloe-26n-seg.pt
```

You may edit paths in the commands below for your machine.

## Final Validation Command

```bat
set PYTHONPATH=E:/yolo/yolo26-e

python scripts/20_validate_student_pg.py ^
  --weights weights/dapa_st_hybrid_e100_best.pt ^
  --model-type yoloe ^
  --prompt prompts/dapa_prompt_calib1000_vpe32.pt ^
  --data configs/visdrone_yolo.yaml ^
  --imgsz 960 ^
  --batch 8 ^
  --device 0 ^
  --project runs/detect/final_val ^
  --name dapa_st_hybrid_e100_best_val
```

## Reproducing the Final Pipeline

The final result uses:

- DAPA semantic teacher predictions from YOLOE-26n + DAPA prompt
- closed-set proposal teacher predictions
- proposal-guided candidate construction
- hybrid pseudo-label selection
- e50 student training
- continued training from the e50 best checkpoint

Hybrid selection parameters:

```text
thresholds = 0.05,0.12,0.06,0.30,0.10,0.08,0.085,0.11,0.12,0.06
max-counts = 30000,35000,10000,90000,18000,18000,10000,8000,8000,15000
nms-iou = 0.60
max-per-image = 300
min-wh = 2
```

See `scripts/` for the exact pipeline implementation.

## Notes

This repository is intentionally minimal. It is meant to archive the final
experiment code and final checkpoint without uploading unrelated ablations,
datasets, caches, visualization outputs, or local training logs.

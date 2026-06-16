@echo off
setlocal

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

endlocal

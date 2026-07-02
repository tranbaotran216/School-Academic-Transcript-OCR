#!/usr/bin/env bash

"D:/conda_envs/vietocr_gpu/python.exe" \
D:/projects/cs338/seminar/code/finetune_vietocr_hocba_aug_metrics.py \
  --dataset-root D:/projects/cs338/datasets/hocba_word \
  --vietocr-root D:/projects/cs338/vietnamese-ocr/vietocr \
  --work-dir D:/projects/cs338/seminar/vietocr_hocba_runs/aug_full \
  --iters 50000 \
  --batch-size 32 \
  --augment \
  --rotate-degrees 3.0 \
  --augment-contrast \
  --augment-table-lines \
  --augment-brightness \
  --augment-noise \
  --augment-jpeg \
  --augment-blur \
  --augment-elastic \
  --augment-slant
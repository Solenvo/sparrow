#!/usr/bin/env bash
# Reproduces `sparrow-scratch.pt` (32.73% 1-pass / 34.34% 4-view Mask AP, 38.32% Box AP, 0 teachers).
set -euo pipefail

COCO_YAML="${1:-data/coco-full/dataset.yaml}"
OUT_ROOT="${2:-runs/reproduce_sparrow_scratch}"
STAGE1="${OUT_ROOT}/stage_clean160"
STAGE2="${OUT_ROOT}/stage_clean172_settle"
mkdir -p "${STAGE1}" "${STAGE2}"

# Phase 1: 160-Epoch Pure From-Scratch Training (seed=20261116, batch=128)
python3 -u reproduce/train_coco_full.py \
  --resume-stage --arch-preset small \
  --weights "" \
  --data "${COCO_YAML}" \
  --output "${STAGE1}" \
  --epochs 160 \
  --size 640 \
  --batch 128 \
  --val-batch 128 \
  --lr 0.0016 \
  --lr-floor 0.015 \
  --warmup-epochs 3.0 \
  --workers "${SPARROW_WORKERS:-16}" \
  --seed 20261116 \
  --compile \
  --val-every 2 \
  --scorer v4 \
  --val-amp \
  --mosaic 0.90 \
  --mosaic-scale 0.60 \
  --mosaic-center zoom \
  --scale-jitter 0.50 \
  --copy-paste 0.30 \
  --prog-aug-start 125 \
  --close-aug 6 \
  --close-aug-jitter 0.08 \
  --close-aug-color 0.25 \
  --slow-ema-decay 0.99960 \
  --save-val-snapshots \
  --vernier-align 48 \
  --vernier-passes 2 \
  --box-proto-coef 64 \
  --proto-p5 \
  --gs-bleed \
  --dual-silu-coef \
  --detach-aux-proto \
  --const-proto \
  --v2-clean-cal \
  --clean-proto-cal \
  --pointrend-points 256 \
  --pointrend-weight 0.20 \
  --vector-polygons \
  --edge-loss-weight 1.5 \
  --mask-roi-pad 0.075 \
  --crowd-ignore \
  --center-ortho \
  --compact-semantic \
  --coord-lr-scale 2.0 \
  --logdet-ortho 0.015 \
  --solver-mid-weight 0.15 \
  --mask-loss-weight 2.0 \
  --triton-proto-sample

# Phase 2: 12-Epoch Full-Frame Clean Settlement (M=0.00, lr: 9.5e-5 -> 1.0e-5)
python3 -u reproduce/train_coco_full.py \
  --resume-stage --arch-preset small \
  --weights "${STAGE1}/best.pt" \
  --data "${COCO_YAML}" \
  --output "${STAGE2}" \
  --epochs 12 \
  --size 640 \
  --batch 128 \
  --val-batch 128 \
  --lr 0.000095 \
  --lr-floor 0.105 \
  --warmup-epochs 0.5 \
  --workers "${SPARROW_WORKERS:-16}" \
  --seed 20261117 \
  --compile \
  --val-every 1 \
  --scorer v4 \
  --val-amp \
  --mosaic 0.0 \
  --copy-paste 0.0 \
  --scale-jitter 0.08 \
  --save-val-snapshots \
  --vernier-align 48 \
  --vernier-passes 2 \
  --box-proto-coef 64 \
  --proto-p5 \
  --gs-bleed \
  --dual-silu-coef \
  --detach-aux-proto \
  --const-proto \
  --v2-clean-cal \
  --clean-proto-cal \
  --pointrend-points 256 \
  --pointrend-weight 0.20 \
  --vector-polygons \
  --edge-loss-weight 1.5 \
  --mask-roi-pad 0.075 \
  --crowd-ignore \
  --center-ortho \
  --compact-semantic \
  --logdet-ortho 0.015 \
  --solver-mid-weight 0.15 \
  --mask-loss-weight 2.0 \
  --triton-proto-sample

# Phase 3: Evaluate plain + tail-SWA candidates (`swa_last_2_ema`) with official pycocotools Scorer-v4
python3 -u reproduce/select_swa_coco.py \
  --stage-dir "${STAGE2}" \
  --extra-candidate stage1_best "${STAGE1}/best.pt" \
  --val2017-yaml "${COCO_YAML}" \
  --scorer v4 \
  --expected-deployed-params 2789372 \
  --output "${OUT_ROOT}/sparrow_scratch_champion.pt"

echo "Completed pure-scratch reproduction -> ${OUT_ROOT}/sparrow_scratch_champion.pt"

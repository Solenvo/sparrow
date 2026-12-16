#!/usr/bin/env bash
# Reproduces the 2-stage distilled Sparrow S2 recipe (140-epoch birth KD + 20-epoch Flip-TTA KD settlement + val selection).
# Historical shipped `weights/sparrow.pt` used the Cycle-5 16.39M Apache-2.0 Sparrow-Large teacher published as:
#   weights/sparrow-l1-historical.pt (preset key: `sparrow-l1-historical`, also archived at
#   `runs/sparrow-next-cycle5-family-apache/official_sparrow_large_apache_champion.pt`,
#   SHA-256: d258d35b177f94191460052c50243fc5be6b528f0943bebb3fff2bc94629ea8f)
# Pass sparrow-l or a local checkpoint as argument 2 to experiment with another teacher.
set -euo pipefail

COCO_YAML="${1:-data/coco-full/dataset.yaml}"
TEACHER_PT="${2:-sparrow-l1-historical}"
OUT_ROOT="${3:-runs/reproduce_sparrow_distilled}"
STAGE1="${OUT_ROOT}/stage1_s2_birth_kd128"
STAGE2="${OUT_ROOT}/stage2_s2_fliptta_settle12"
mkdir -p "${STAGE1}" "${STAGE2}"

# Pin the architecture and loader settings recorded in both S2 run manifests.
COMMON_FLAGS=(
  --arch-preset s2
  --resume-stage
  --vernier-align 48
  --box-proto-coef 64
  --proto-p5
  --gs-bleed
  --dual-silu-coef
  --detach-aux-proto
  --const-proto
  --workers "${SPARROW_WORKERS:-16}"
  --threads 16
)

# Stage 1: 140-epoch homologous knowledge distillation on COCO train2017 (118,287 images)
python3 -u reproduce/train_coco_full.py \
  "${COMMON_FLAGS[@]}" \
  --data "${COCO_YAML}" \
  --output "${STAGE1}" \
  --epochs 140 \
  --size 640 \
  --batch 64 \
  --val-batch 128 \
  --lr 0.0016729 \
  --lr-floor 0.03 \
  --warmup-epochs 3.0 \
  --amp-dtype fp16 \
  --seed 20261118 \
  --compile \
  --compile-teachers \
  --triton-proto-sample \
  --quadrature-sampling \
  --val-every 3 \
  --scorer v4 \
  --val-amp \
  --eval-slow-every-val \
  --homologous-teacher "${TEACHER_PT}" \
  --homologous-distill-weight 0.60 \
  --kd-v2 \
  --fast-teacher-anchors \
  --mosaic 0.90 \
  --mosaic-scale 0.65 \
  --mosaic-center zoom \
  --scale-jitter 0.50 \
  --copy-paste 0.25 \
  --prog-aug-start 90 \
  --close-aug 8 \
  --close-aug-jitter 0.10 \
  --close-aug-color 0.25 \
  --close-aug-kd-scale 0.50 \
  --slow-ema-decay 0.99988 \
  --save-val-snapshots \
  --pointrend-points 256 \
  --pointrend-weight 0.20 \
  --vector-polygons \
  --v2-clean-cal \
  --clean-proto-cal \
  --edge-loss-weight 1.5 \
  --mask-roi-pad 0.075 \
  --crowd-ignore \
  --center-ortho \
  --compact-semantic \
  --proto-lr-scale 1.35 \
  --coord-lr-scale 2.0 \
  --criterion-lr-scale 4.0 \
  --adapter-warmup-steps 1000 \
  --logdet-ortho 0.015 \
  --row-ortho-weight 0.0015 \
  --solver-mid-weight 0.15 \
  --mask-loss-weight 2.5 \
  --rep-extra-branches \
  --proto-boundary-aux \
  --oracle-coef-weight 0.22 \
  --denoise-funnel-weight 0.18 \
  --proto-boundary-weight 0.18

# Stage 2: 20-epoch low-mosaic + clean full-frame Flip-TTA homologous KD settlement
python3 -u reproduce/train_coco_full.py \
  "${COMMON_FLAGS[@]}" \
  --data "${COCO_YAML}" \
  --output "${STAGE2}" \
  --weights "${STAGE1}/best.pt" \
  --init-slow-ema "${STAGE1}/best.pt" \
  --init-criterion "${STAGE1}/last_state.pt" \
  --epochs 20 \
  --size 640 \
  --batch 64 \
  --val-batch 128 \
  --lr 0.00011 \
  --lr-floor 0.08 \
  --warmup-epochs 0.0 \
  --amp-dtype fp16 \
  --seed 20261119 \
  --compile \
  --compile-teachers \
  --triton-proto-sample \
  --quadrature-sampling \
  --val-every 1 \
  --scorer v4 \
  --val-amp \
  --eval-slow-every-val \
  --homologous-teacher "${TEACHER_PT}" \
  --homologous-teacher-tta \
  --homologous-distill-weight 0.42 \
  --kd-v2 \
  --fast-teacher-anchors \
  --mosaic 0.15 \
  --mosaic-scale 0.20 \
  --mosaic-center zoom \
  --scale-jitter 0.12 \
  --copy-paste 0.0 \
  --prog-aug-start 3 \
  --close-aug 14 \
  --close-aug-jitter 0.07 \
  --close-aug-color 0.20 \
  --close-aug-kd-scale 0.50 \
  --ema-start-updates 30000 \
  --slow-ema-decay 0.9999 \
  --save-val-snapshots \
  --pointrend-points 256 \
  --pointrend-weight 0.20 \
  --vector-polygons \
  --v2-clean-cal \
  --clean-proto-cal \
  --edge-loss-weight 1.5 \
  --mask-roi-pad 0.075 \
  --crowd-ignore \
  --center-ortho \
  --compact-semantic \
  --proto-lr-scale 1.0 \
  --coord-lr-scale 1.2 \
  --criterion-lr-scale 1.0 \
  --logdet-ortho 0.015 \
  --row-ortho-weight 0.001 \
  --solver-mid-weight 0.15 \
  --mask-loss-weight 2.6 \
  --rep-extra-branches \
  --proto-boundary-aux \
  --oracle-coef-weight 0.16 \
  --denoise-funnel-weight 0.12 \
  --proto-boundary-weight 0.15

# Stage 3: Evaluate EMA / Slow-EMA / tail-SWA candidates with official pycocotools Scorer-v4
python3 -u reproduce/select_swa_coco.py \
  --stage-dir "${STAGE2}" \
  --extra-candidate s1_best "${STAGE1}/best.pt" \
  --extra-candidate s1_final "${STAGE1}/final.pt" \
  --val2017-yaml "${COCO_YAML}" \
  --candidate-plan runs/sparrow-next-s2-max-ceiling-apache/official_sparrow_s2_apache_champion.selection.json \
  --scorer v4 \
  --expected-deployed-params 2717004 \
  --output "${OUT_ROOT}/sparrow_distilled_champion.pt"

echo "Completed 2-stage distilled flagship reproduction -> ${OUT_ROOT}/sparrow_distilled_champion.pt"

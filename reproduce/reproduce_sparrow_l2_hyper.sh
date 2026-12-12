#!/usr/bin/env bash
# End-to-End 100% Apache-2.0 Hyper-Training Script for `Sparrow-L2` (13.67M deployed params, Silicon-Turbo v6.5 native).
# Automatically resumes from `last_state.pt` if interrupted at any stage.
set -euo pipefail

COCO_YAML="${1:-data/coco-full/dataset.yaml}"
OUT_ROOT="${2:-runs/sparrow-l2-hyper-apache}"
WORKERS="${SPARROW_WORKERS:-16}"

STAGE1="${OUT_ROOT}/stage1_l2_fixres512_b96"
STAGE2="${OUT_ROOT}/stage2_l2_horizon640_b64"
STAGE3="${OUT_ROOT}/stage3_l2_fliptta_settle12"
mkdir -p "${STAGE1}" "${STAGE2}" "${STAGE3}"

COMMON_FLAGS=(
  --arch-preset l2
  --sign-split-dcls
  --amp-dtype fp16
  --workers "${WORKERS}"
  --compile
  --triton-proto-sample
  --quadrature-sampling
  --scorer v4
  --val-amp
  --vernier-align 64
  --vernier-passes 2
  --box-proto-coef 64
  --proto-p5
  --gs-bleed
  --dual-silu-coef
  --detach-aux-proto
  --const-proto
  --rep-extra-branches
  --proto-boundary-aux
  --v2-clean-cal
  --clean-proto-cal
  --pointrend-points 256
  --pointrend-weight 0.20
  --vector-polygons
  --edge-loss-weight 1.5
  --mask-roi-pad 0.075
  --crowd-ignore
  --center-ortho
  --compact-semantic
  --logdet-ortho 0.015
  --oracle-coef-weight 0.25
  --solver-mid-weight 0.15
  --denoise-funnel-weight 0.20
  --proto-boundary-weight 0.25
  --row-ortho-weight 0.001
  --row-ortho-every 8
  --denoise-every 2
  --ema-every 2
  --skip-per-epoch-val2017
  --async-checkpoint
)

# ==============================================================================
# Stage 1: Epochs 1..76 at 512x512 (Batch=96, 1.25x Scale-Matched FixRes Mosaic)
#   - Isotropic Orthogonal Genesis wakes 100% of C3(160)/C4(320)/C5(384) modes
#   - 1.25x scale_bias keeps physical object pixels identical to 640x640 at 0.64x FLOPs
# ==============================================================================
if [[ ! -f "${STAGE1}/final.pt" ]]; then
  S1_RESUME=()
  if [[ -f "${STAGE1}/last_state.pt" ]]; then
    S1_RESUME=(--resume "${STAGE1}/last_state.pt")
  fi
  python3 -u reproduce/train_coco_full.py \
    "${COMMON_FLAGS[@]}" \
    "${S1_RESUME[@]}" \
    --isotropic-ortho-init \
    --data "${COCO_YAML}" \
    --output "${STAGE1}" \
    --epochs 76 \
    --size 512 \
    --scale-bias 1.25 \
    --batch 96 \
    --val-batch 128 \
    --lr 0.0018 \
    --lr-floor 0.25 \
    --warmup-epochs 3.0 \
    --coord-lr-scale 2.0 \
    --seed 20261122 \
    --val-every 10 \
    --close-aug 0 \
    --mosaic 0.90 \
    --mosaic-scale 0.55 \
    --mosaic-center zoom \
    --scale-jitter 0.50 \
    --copy-paste 0.30 \
    --slow-ema-decay 0.9996
fi

# ==============================================================================
# Stage 2: Epochs 77..128 (52 ep) at Full 640x640 (Batch=64, Mosaic Ramp 0.85 -> 0.25 + 4-ep Clean Tail)
#   - Full 640x640 spatial horizon lock-in + decayed aux_scale (0.50) + clean BN tail
# ==============================================================================
if [[ ! -f "${STAGE2}/final.pt" ]]; then
  S2_RESUME=()
  if [[ -f "${STAGE2}/last_state.pt" ]]; then
    S2_RESUME=(--resume "${STAGE2}/last_state.pt")
  fi
  python3 -u reproduce/train_coco_full.py \
    "${COMMON_FLAGS[@]}" \
    "${S2_RESUME[@]}" \
    --weights "${STAGE1}/best.pt" \
    --init-slow-ema "${STAGE1}/best.pt" \
    --ema-start-updates 25000 \
    --data "${COCO_YAML}" \
    --output "${STAGE2}" \
    --epochs 52 \
    --size 640 \
    --scale-bias 1.0 \
    --batch 64 \
    --val-batch 128 \
    --lr 0.00055 \
    --lr-floor 0.12 \
    --warmup-epochs 1.0 \
    --coord-lr-scale 1.5 \
    --aux-scale 0.50 \
    --seed 20261123 \
    --val-every 4 \
    --prog-aug-start 18 \
    --close-aug 4 \
    --close-aug-jitter 0.10 \
    --close-aug-color 0.30 \
    --mosaic 0.85 \
    --mosaic-scale 0.55 \
    --mosaic-center zoom \
    --scale-jitter 0.45 \
    --copy-paste 0.25 \
    --slow-ema-decay 0.9997 \
    --save-val-snapshots
fi

# ==============================================================================
# Stage 3: Epochs 129..140 (12 ep) 100% Pure Teacher-Free Full-Frame Clean Settle
#   - M=0.00 full-frame letterbox + low aux_scale (0.20) so E2E `one` head owns towers
# ==============================================================================
if [[ ! -f "${STAGE3}/final.pt" ]]; then
  S3_RESUME=()
  if [[ -f "${STAGE3}/last_state.pt" ]]; then
    S3_RESUME=(--resume "${STAGE3}/last_state.pt")
  fi
  python3 -u reproduce/train_coco_full.py \
    "${COMMON_FLAGS[@]}" \
    "${S3_RESUME[@]}" \
    --weights "${STAGE2}/best.pt" \
    --init-slow-ema "${STAGE2}/best.pt" \
    --ema-start-updates 40000 \
    --data "${COCO_YAML}" \
    --output "${STAGE3}" \
    --epochs 12 \
    --size 640 \
    --scale-bias 1.0 \
    --batch 64 \
    --val-batch 128 \
    --lr 0.000095 \
    --lr-floor 0.10 \
    --warmup-epochs 0.5 \
    --aux-scale 0.20 \
    --mask-loss-weight 2.5 \
    --seed 20261124 \
    --val-every 1 \
    --mosaic 0.0 \
    --copy-paste 0.0 \
    --scale-jitter 0.08 \
    --close-aug 12 \
    --close-aug-jitter 0.08 \
    --close-aug-color 0.25 \
    --slow-ema-decay 0.9998 \
    --save-val-snapshots
fi

# ==============================================================================
# Stage 4: Canonical Scaffold Folding + Multi-Snapshot SWA Selection
# ==============================================================================
python3 -u reproduce/select_swa_coco.py \
  --stage-dir "${STAGE3}" \
  --extra-candidate stage2_best "${STAGE2}/best.pt" \
  --val2017-yaml "${COCO_YAML}" \
  --expected-deployed-params 13674092 \
  --output "${OUT_ROOT}/official_sparrow_l2_apache_champion.pt"

echo "Sparrow-L2 Hyper-Training complete -> ${OUT_ROOT}/official_sparrow_l2_apache_champion.pt"

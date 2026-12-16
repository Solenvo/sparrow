"""Full 118,287-image COCO training runner for Sparrow-Next (optimized for 96GB RTX PRO 6000 Blackwell)."""

import argparse
import hashlib
import json
import math
import os
import random
import signal
import sys
import threading
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import ConcatDataset, DataLoader

from sparrow.data import CocoDataset, collate, collate_fast, gpu_prepare_batch, load_data_config
from sparrow.coco_eval import NEXT_SCORER, SCORERS, evaluate
from sparrow.hub import _safe_load_checkpoint
from sparrow.next_model import (
    NextConfig,
    SparrowNext,
    expand_small_to_large_orthogonal,
    init_sparrow_isotropic_ortho_,
    is_graft_only,
    load_next,
    make_sparrow_l2_config,
    make_sparrow_large_config,
    make_sparrow_s2_config,
    save_next,
)
from sparrow.next_training import (
    FirstPartySparrowTeacher,
    NextCriterion,
    ScheduleAwareEMA,
    apply_teacher_matched_birth_scales_,
)
from sparrow.progress import ProgressWriter
from sparrow.utils import environment, seed_everything, write_json


def build_optimizer(
    model: nn.Module,
    criterion: nn.Module,
    lr: float = 1e-3,
    weight_decay: float = 0.01,
    grafted: set | None = None,
    graft_lr_scale: float = 1.0,
    prev_grafted: set | None = None,
    prev_graft_lr_scale: float = 1.5,
    proto_lr_scale: float = 1.0,
    coord_lr_scale: float = 1.0,
    criterion_lr_scale: float = 1.0,
):
    grafted = grafted or set()
    prev_grafted = prev_grafted or set()
    buckets = {}
    name_buckets = {}
    all_params = []
    for prefix, module in [("model", model), ("criterion", criterion)]:
        for name, param in module.named_parameters():
            if not param.requires_grad:
                continue
            all_params.append(param)
            if (
                param.ndim <= 1
                or "scale" in name
                or "bias" in name
                or "norm" in name
                or "coord_gain" in name
                or "coord_proj" in name
            ):
                wd_kind = 2
            elif param.ndim == 4 and param.shape[1] == 1 and max(param.shape[2], param.shape[3]) > 1:
                wd_kind = 1
            else:
                wd_kind = 0
            if prefix == "criterion" and criterion_lr_scale != 1.0:
                graft_flag = 5
            elif prefix == "model" and name in grafted and graft_lr_scale != 1.0:
                graft_flag = 1
            elif prefix == "model" and name in prev_grafted and prev_graft_lr_scale != 1.0:
                graft_flag = 2
            elif prefix == "model" and ("coord_proj" in name or "coord_gain" in name) and coord_lr_scale != 1.0:
                graft_flag = 4
            elif prefix == "model" and name.startswith("proto_gen.") and proto_lr_scale != 1.0:
                graft_flag = 3
            else:
                graft_flag = 0
            key = (graft_flag, wd_kind)
            buckets.setdefault(key, []).append(param)
            name_buckets.setdefault(key, []).append(f"{prefix}.{name}")
    wd_values = {0: weight_decay, 1: weight_decay * 0.1, 2: 0.0}
    scale_values = {
        0: 1.0,
        1: graft_lr_scale,
        2: prev_graft_lr_scale,
        3: proto_lr_scale,
        4: coord_lr_scale,
        5: criterion_lr_scale,
    }
    param_groups = []
    ordered_names = []
    for graft_flag in (0, 1, 2, 3, 4, 5):
        for wd_kind in (0, 1, 2):
            key = (graft_flag, wd_kind)
            params = buckets.get(key)
            if not params:
                continue
            param_groups.append(
                {
                    "params": params,
                    "weight_decay": wd_values[wd_kind],
                    "lr_scale": scale_values[graft_flag],
                    "is_graft": graft_flag == 1,
                    "is_prev_graft": graft_flag == 2,
                }
            )
            ordered_names.extend(name_buckets[key])
    use_fused = bool(all_params) and all(p.is_cuda for p in all_params)
    opt = torch.optim.AdamW(
        param_groups,
        lr=lr,
        betas=(0.9, 0.999),
        fused=use_fused,
    )
    opt._ordered_param_names = ordered_names
    return opt


def _worker_init_single_thread(_wid: int) -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    torch.set_num_threads(1)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--data", default="/dev/shm/coco-full/dataset.yaml")
    parser.add_argument("--output", required=True)
    parser.add_argument("--weights", default="", help="Optional initial Sparrow-Next checkpoint (e.g. pilot-8k best.pt)")
    resume = parser.add_mutually_exclusive_group()
    resume.add_argument("--resume", default="", help="Optional full state checkpoint (last_state.pt) to resume")
    resume.add_argument("--resume-stage", action="store_true",
                        help="Continue a matching recipe stage in --output or skip it if already complete")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--size", type=int, default=640)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--val-batch", type=int, default=128)
    parser.add_argument("--mask-resolution", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.0015)
    parser.add_argument("--teacher", default="", help="Deprecated external teacher flag (leave empty; use --homologous-teacher)")
    parser.add_argument("--distill-weight", type=float, default=0.0)
    parser.add_argument("--teacher-chunk", type=int, default=64)
    parser.add_argument("--yolo-teacher", default="", help="Deprecated external dense teacher flag (leave empty)")
    parser.add_argument("--yolo-distill-weight", type=float, default=0.0)
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--threads", type=int, default=12)
    parser.add_argument("--seed", type=int, default=20261003)
    parser.add_argument("--val-every", type=int, default=1)
    parser.add_argument("--eval-init", action="store_true", help="Evaluate initial weights on full 5,000 val2017 before Epoch 1")
    parser.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True,
                        help="Compile student forward pass with torch.compile (default: True)")
    parser.add_argument("--compile-teachers", action=argparse.BooleanOptionalAction, default=True,
                        help="Use torch.compile on frozen teacher forward passes (default: True)")
    parser.add_argument("--val-backend", default="auto", choices=("auto", "faster", "pycocotools"),
                        help="COCO evaluation backend during validation (auto uses faster-coco-eval C++ backend when available)")
    parser.add_argument("--val-amp", action=argparse.BooleanOptionalAction, default=True,
                        help="Run validation forward pass in fp16/bf16 AMP with fp16 grid buffers (default: True)")
    parser.add_argument("--log-interval", type=int, default=25,
                        help="Step interval for GPU-to-CPU scalar sync and progress telemetry updates")
    parser.add_argument("--steps", type=int, default=0)
    # Scoring protocol for every validation of this run (recorded as scorer_version in each history row).
    parser.add_argument("--scorer", default=NEXT_SCORER, choices=sorted(SCORERS))
    # Augmentation. The defaults reproduce the original recipe exactly.
    parser.add_argument("--mosaic", type=float, default=0.25, help="Probability of a four-image mosaic")
    parser.add_argument("--mosaic-scale", type=float, default=0.0,
                        help="0: fixed half-size tiles. s>0: random centre and one random scale U(1-s, 1+s) per mosaic")
    parser.add_argument("--mosaic-center", default="fixed", choices=("fixed", "zoom"),
                        help="Random-scale mosaic only. fixed: tiles meet in the middle half of the canvas (previous "
                             "behaviour). zoom: the range grows with the scale, as in the reference recipe, so that "
                             "enlarged objects are also seen whole")
    parser.add_argument("--scale-jitter", type=float, default=0.25, help="Scale range U(1-j, 1+j) for single images")
    parser.add_argument("--copy-paste", type=float, default=0.0, help="Per-instance probability of a mirrored copy")
    parser.add_argument("--close-aug", type=int, default=5, help="Final epochs without mosaic, jitter and copy-paste")
    parser.add_argument("--prog-aug-start", type=int, default=0,
                        help="Epoch at which mosaic, scale_jitter and copy_paste start linearly ramping down toward close-aug (0 = flat)")
    parser.add_argument("--eval-slow-every-val", action="store_true",
                        help="Evaluate Slow-EMA on every validation epoch instead of only every 20 epochs")
    parser.add_argument("--multi-scale", type=int, nargs=2, default=None, metavar=("LOW", "HIGH"),
                        help="Resize each training batch to a random multiple of 32 in [LOW, HIGH]")
    # Architecture options; zero-initialised additions graft onto existing weights without changing them.
    parser.add_argument("--box-align", type=int, default=0, help="Channels of the box-aligned second look (0 = off)")
    parser.add_argument("--box-align-hidden", type=int, default=48)
    parser.add_argument("--box-scale-max", type=float, nargs=3, default=None, metavar=("P3", "P4", "P5"),
                        help="Upper bounds for the learned distance scale per level")
    parser.add_argument("--vernier-align", type=int, default=0,
                        help="Hidden dim of 2-pass stride-4 prototype + mask-logit Vernier Edge FDR caliper (0 = off)")
    parser.add_argument("--vernier-passes", type=int, default=2)
    parser.add_argument("--box-proto-coef", type=int, default=0,
                        help="Hidden dim of level-shared 2-pass 7x7 box+margin prototype coef solver (0 = off)")
    parser.add_argument("--proto-p5", action="store_true",
                        help="Graft zero-init P5 global context + learnable coord_gain into mask prototypes")
    parser.add_argument("--post-geom-coef", action="store_true",
                        help="Adjust mask coefficients with refined box geometry delta and un-detach coef_hid")
    parser.add_argument("--gs-bleed", action="store_true",
                        help="Homogeneity-(-1) Gram-Schmidt null-space exterior bleed step in BoxProtoSolver")
    parser.add_argument("--dual-silu-coef", action="store_true",
                        help="Exact +/- SiLU polarization decomposition on head coef_bn")
    parser.add_argument("--detach-aux-proto", action="store_true",
                        help="Detach shared prototypes in discarded solver-less aux_head during training")
    parser.add_argument("--v2-clean-cal", action="store_true",
                        help="In-box asymmetric interval maskness calibration + convex s^4 cluster-voted box/mask loss")
    parser.add_argument("--proto-lr-scale", type=float, default=1.0,
                        help="Learning-rate multiplier for proto_gen (also sets 0 weight decay on coord_proj)")
    parser.add_argument("--aux-scale", type=float, default=1.0,
                        help="Multiplier on auxiliary head loss weight")
    parser.add_argument("--slow-ema-decay", type=float, default=0.0,
                        help="Optional parallel long-horizon Slow-EMA decay (e.g. 0.99990; 0 = off)")
    parser.add_argument("--init-slow-ema", default="",
                        help="Optional SWA/EMA checkpoint path to warm-initialize Slow-EMA on rollover")
    parser.add_argument("--init-criterion", default="",
                        help="Optional last_state.pt path to warm-initialize criterion KD projection adapters")
    parser.add_argument("--save-val-snapshots", action="store_true",
                        help="Save validation EMA checkpoints in output/snapshots/ema_ep{E}.pt for multi-epoch SWA")
    parser.add_argument("--graft-lr-scale", type=float, default=5.0,
                        help="Learning-rate multiplier for newly grafted zero-init tensors")
    parser.add_argument("--graft-decay-steps", type=int, default=7500,
                        help="Steps over which graft-lr-scale cosine-settles to min(graft-lr-scale, 1.5)")
    # Teacher-free Package A loss, supervision & data pipeline options.
    parser.add_argument("--edge-loss-weight", type=float, default=0.0,
                        help="Weight of scale-balanced pixel Huber edge loss (e.g. 1.5)")
    parser.add_argument("--mask-roi-pad", type=float, default=0.0,
                        help="Fractional exterior context padding per side on GT mask training ROIs (e.g. 0.075)")
    parser.add_argument("--crowd-ignore", action="store_true",
                        help="Ignore background VFL penalty for same-class detections inside COCO iscrowd=1 boxes")
    parser.add_argument("--center-ortho", action="store_true",
                        help="Mean-center prototype channels with tighter 0.25 floor in orthogonality regularizer")
    parser.add_argument("--compact-semantic", action="store_true",
                        help="Pre-pool 80x80 fp16 semantic targets in workers instead of shipping 160x160 fp32 masks")
    parser.add_argument("--ema-start-updates", type=int, default=2000,
                        help="EMA update counter when starting from --weights. The averaging decay is "
                             "0.99964 * (1 - exp(-updates / 2000)): 2000 gives 0.63, i.e. the starting weights are "
                             "forgotten within a few batches (right for a fresh schedule from pilot weights). "
                             "Use 20000 or more for a warm restart from converged EMA weights.")
    parser.add_argument("--extra-train", nargs=2, default=None, metavar=("IMAGES", "ANNOTATIONS"),
                        help="Additional training images with COCO annotations, e.g. self-teacher pseudo-labels")
    # Cycle 4 Part A: Teacher-Free Apache-2.0 Ceiling Levers (all opt-in; defaults reproduce Cycle 3 bit-for-bit).
    parser.add_argument("--const-proto", action="store_true",
                        help="Zero-init orthogonal rotation of last prototype channel into pure constant mode (folds at deploy)")
    parser.add_argument("--pointrend-points", type=int, default=0,
                        help="Exact 1px native boundary + uniform ROI point samples per GT instance (e.g. 256; 0 = off)")
    parser.add_argument("--pointrend-weight", type=float, default=0.20,
                        help="Loss weight on Nyquist-gated 1px native PointRend boundary supervision when --pointrend-points > 0")
    parser.add_argument("--vector-polygons", action="store_true",
                        help="Rasterize COCO float polygons directly in canvas space after zoom/mosaic (eliminates NEAREST zoom staircase)")
    parser.add_argument("--clean-proto-cal", action="store_true",
                        help="Detach shared prototypes in per-anchor maskness calibration + exterior bleed focal penalty")
    parser.add_argument("--coord-lr-scale", type=float, default=1.0,
                        help="Learning-rate multiplier for proto_gen.coord_proj (e.g. 3.0 to wake spatial polynomial basis)")
    parser.add_argument("--logdet-ortho", type=float, default=0.0,
                        help="Weight of scale-invariant trace-normalized log-det prototype rank regularizer (e.g. 0.015)")
    parser.add_argument("--solver-mid-weight", type=float, default=0.0,
                        help="Convex intermediate mask loss weight on BoxProtoSolver Pass 1 output (e.g. 0.15)")
    parser.add_argument("--self-teacher", default="",
                        help="Optional first-party Apache-2.0 Sparrow-Next EMA checkpoint for Born-Again Self-KD")
    parser.add_argument("--self-teacher-tta", action="store_true",
                        help="Enable exact zero-cross-term horizontal-flip TTA on --self-teacher")
    parser.add_argument("--self-teacher-ms", action="store_true",
                        help="Enable 4-view 640+768 multi-scale + flip TTA on --self-teacher (+1.72% teacher AP)")
    parser.add_argument("--self-distill-weight", type=float, default=0.0,
                        help="Distillation loss weight for --self-teacher (0 = off)")
    parser.add_argument("--close-aug-jitter", type=float, default=0.0,
                        help="Gentle random scale + sub-grid translation jitter during close-aug (e.g. 0.15)")
    parser.add_argument("--close-aug-color", type=float, default=1.0,
                        help="Photometric distortion scale during close-aug (1.0 = full, 0.25 = gentle natural RGB)")
    parser.add_argument("--mask-loss-weight", type=float, default=2.0,
                        help="Primary head mask loss weight in NextCriterion (default 2.0; e.g. 3.0 for readout polish)")
    parser.add_argument("--cooldown-start-step", type=int, default=0,
                        help="Optional step index from which terminal cosine LR cooldown overrides global schedule")
    parser.add_argument("--cooldown-start-lr", type=float, default=0.0,
                        help="Starting base LR at --cooldown-start-step when > 0")
    parser.add_argument("--cooldown-end-lr", type=float, default=8e-6,
                        help="Terminal floor LR at total_steps when --cooldown-start-lr > 0")
    parser.add_argument("--lr-floor", type=float, default=0.05,
                        help="Cosine schedule terminal LR multiplier (default 0.05; e.g. 0.015 for long scratch runs)")
    parser.add_argument("--warmup-epochs", type=float, default=0.0,
                        help="Explicit linear warmup epochs for from-scratch runs (0.0 = auto: max(1 ep, 2000 steps))")
    # Variant B: 100% Apache-2.0 Foundation Teacher Distillation (all opt-in; defaults off).
    parser.add_argument("--apache-feature-teacher", default="",
                        help="Optional Apache-2.0 HF spatial feature teacher (e.g. facebook/dinov2-with-registers-small)")
    parser.add_argument("--apache-dfine-teacher", default="",
                        help="Optional Apache-2.0 HF D-FINE teacher (e.g. ustc-community/dfine-xlarge-coco)")
    parser.add_argument("--apache-mask-teacher", default="",
                        help="Optional first-party Sparrow-Next checkpoint paired with --apache-dfine-teacher for Flip-TTA ROI mask KD")
    parser.add_argument("--apache-mask-teacher-ms", action="store_true",
                        help="Enable 4-view 640+768xFlip multi-scale TTA on --apache-mask-teacher")
    parser.add_argument("--apache-distill-weight", type=float, default=0.0,
                        help="Distillation loss weight for --apache-dfine-teacher (0 = off)")
    parser.add_argument("--criterion-lr-scale", type=float, default=1.0,
                        help="LR multiplier for freshly initialized criterion distillation adapters (e.g. 5.0)")
    parser.add_argument("--adapter-warmup-steps", type=int, default=0,
                        help="Linearly ramp student gradient from fresh feature-KD adapters over N steps while training adapters at full gradient")
    parser.add_argument("--kd-subspace-frac", type=float, default=1.0,
                        help="Fraction of student channels projected to wider external feature teachers (e.g. 0.67 reserves 1/3 uncrowded mask/Vernier nullspace)")
    parser.add_argument("--kd-c5-weight", type=float, default=1.0,
                        help="Relative feature-KD weight on stride-32 C5 vs stride-16 C4 (0.0 keeps C5 2D-RoPE/proto_p5 unperturbed by local ViT patch tokens)")
    parser.add_argument("--close-aug-kd-scale", type=float, default=1.0,
                        help="Distillation weight multiplier during clean close-aug epochs (e.g. 0.20 lets head settle cleanly on full-frame letterbox)")
    # Cycle 5 & Hyper-Trainer: 100% Apache-2.0 Family (Sparrow-L2 + Zero-Waste Hyper-Training).
    parser.add_argument("--arch-preset", choices=("small", "s2", "large", "l2"), default="small",
                        help="Architecture variant: 'small' (2.79M), 's2' (2.72M), 'large' (legacy 16.39M), or 'l2' (13.67M Silicon-Turbo)")
    parser.add_argument("--isotropic-ortho-init", action="store_true",
                        help="Initialize dense 1x1 projections & MLPs with unit-condition orthogonal matrices (zero lazy lock-in)")
    parser.add_argument("--sign-split-dcls", action="store_true",
                        help="Decouple d_cls<0 background suppression from foreground-gated d_cls>0 amplification")
    parser.add_argument("--scale-bias", type=float, default=1.0,
                        help="Object pixel-scale multiplier during augmenting epochs (e.g. 1.25 preserves 640px object sizes at 512px)")
    parser.add_argument("--row-ortho-every", type=int, default=8,
                        help="Step cadence for unbiased amortized zero-alloc row-cosine decorrelation (default 8 -> 8x faster)")
    parser.add_argument("--denoise-every", type=int, default=1,
                        help="Step cadence for unbiased stochastic DenoiseFunnel supervision (e.g. 2 -> 2x faster)")
    parser.add_argument("--ema-every", type=int, default=1,
                        help="Step cadence for exact d^k multi-tensor EMA updates (e.g. 2 -> 2x fewer EMA launches)")
    parser.add_argument("--skip-per-epoch-val2017", action="store_true",
                        help="Skip intermediate per-epoch 5,000-image val2017 double-evals (runs on final epoch only)")
    parser.add_argument("--async-checkpoint", action="store_true",
                        help="Snapshot last_state.pt to CPU RAM and serialize to disk asynchronously on a background thread")
    parser.add_argument("--kd-v2", action="store_true",
                        help="Enable 4th-order repaired 5-plane KD (T=2.5 relational KL, ROI Gram proto, unclamped 3px edge, small-obj box/P3 boost)")
    parser.add_argument("--fast-teacher-anchors", action="store_true",
                        help="Deploy FirstPartySparrowTeacher with lossless (192,160,128) Vernier/Solver pruning (~35% faster teacher)")
    parser.add_argument("--row-ortho-weight", type=float, default=0.0,
                        help="Scale-free off-diagonal row-cosine decorrelation weight on head & proto_gen filters (0 norm lock)")
    parser.add_argument("--morph-from-small", default="",
                        help="Optional Sparrow-Next-S checkpoint to warm-morph into Sparrow-Next-L via orthogonal expansion")
    parser.add_argument("--homologous-teacher", default="",
                        help="Optional first-party Sparrow-Next-L checkpoint for cross-width 5-plane homologous KD into S")
    parser.add_argument("--homologous-teacher-tta", action="store_true",
                        help="Enable exact zero-cross-term horizontal-flip TTA on --homologous-teacher")
    parser.add_argument("--homologous-teacher-ms", action="store_true",
                        help="Enable 4-view 640+768xFlip TTA on --homologous-teacher")
    parser.add_argument("--homologous-distill-weight", type=float, default=0.0,
                        help="Distillation loss weight for --homologous-teacher (0 = off)")
    # Cycle 5: 4 Vetted Zero-Inference-Cost Training Scaffolds (fold/drop cleanly at deploy()).
    parser.add_argument("--rep-extra-branches", action="store_true",
                        help="Enable zero-gated 1xK, Kx1, and 3x3 dil=2 RepDWConv branches (folded in float64 at deploy)")
    parser.add_argument("--proto-boundary-aux", action="store_true",
                        help="Enable training-only 1x1 linear [fg_union, silhouette_edge] prototype probe (dropped at deploy)")
    parser.add_argument("--oracle-coef-weight", type=float, default=0.0,
                        help="Closed-form Ridge Oracle c* prototype span + P-metric cosine vector supervision weight")
    parser.add_argument("--denoise-funnel-weight", type=float, default=0.0,
                        help="Perturbed-box denoising funnel supervision weight for VernierBoxAlign + BoxProtoSolver")
    parser.add_argument("--proto-boundary-weight", type=float, default=0.0,
                        help="Linear [fg_union, silhouette_edge] prototype probe loss weight")
    parser.add_argument("--amp-dtype", choices=("bf16", "fp16"), default="bf16",
                        help="Mixed-precision autocast dtype for student forward/backward (bf16 default; fp16 uses GradScaler)")
    parser.add_argument("--triton-proto-sample", action="store_true",
                        help="Use warp-coalesced NHWC Triton bilinear border sampler for VernierAlign and BoxProtoSolver")
    parser.add_argument("--quadrature-sampling", action="store_true",
                        help="Use randomized systematic contour stratification + R2 plastic lattice + balanced Mosaic permutations")
    parser.add_argument("--allow-unsafe-pickle", action="store_true",
                        help="Opt into unrestricted pickle loading (`weights_only=False`) for trusted legacy checkpoints only")
    parser.add_argument("--teacher-fp32-geometry", action="store_true",
                        help="Return float32 decoded boxes, logits, coefficients, and DFL views from FirstPartySparrowTeacher")
    parser.add_argument("--teacher-autocast-dtype", choices=("bf16", "fp16"), default="bf16",
                        help="Autocast precision inside FirstPartySparrowTeacher trunk/head (bf16 default; fp16 for 10-bit mantissa)")
    parser.add_argument("--scale-aligned-dfl-kd", action="store_true",
                        help="Project per-view teacher DFL distributions at T=1.0 onto student box_scale grid before tempering to T=1.5")
    parser.add_argument("--init-box-scale-from-teacher", action="store_true",
                        help="Adopt interior teacher box scales on main head at fresh birth while tilting DFL bias to preserve all 8,400 initial boxes")
    parser.add_argument("--kd-v2-start-epoch", type=int, default=0,
                        help="Epoch index at which NextCriterion switches from kd_v1 to kd_v2 (e.g. 53; 0 uses --kd-v2 directly)")
    parser.add_argument("--stop-after-epoch", type=int, default=0,
                        help="Cleanly exit after completing this epoch while preserving the full --epochs cosine LR schedule (0 = run all epochs)")
    parser.add_argument("--no-early-every-val", action="store_true",
                        help="Use --val-every cadence during epochs 1..10 instead of validating every early epoch")
    return parser


def _resume_stage(args: argparse.Namespace) -> bool:
    """Return True for a completed stage, otherwise set the checkpoint to continue."""
    output = Path(args.output)
    state = output / "last_state.pt"
    final = output / "final.pt"
    if not (state.exists() or final.exists()):
        return False

    # A changed teacher or schedule must never silently reuse a different run.
    saved = json.loads((output / "run.json").read_text(encoding="utf-8"))["args"]
    runtime = {"resume", "resume_stage", "workers", "threads", "log_interval", "stop_after_epoch"}
    changed = sorted(k for k in saved.keys() - runtime if saved[k] != vars(args).get(k))
    if changed:
        raise ValueError(f"{output}: changed {', '.join(changed)}. Choose a new output directory.")
    if final.is_file():
        return True
    args.resume = str(state)
    return False


def main():
    parser = build_parser()
    args = parser.parse_args()
    if args.multi_scale and (args.multi_scale[0] % 32 or args.multi_scale[1] % 32 or args.multi_scale[0] > args.multi_scale[1]):
        parser.error("--multi-scale needs two multiples of 32 with LOW <= HIGH")
    if args.resume and not Path(args.resume).is_file():
        parser.error(f"Cannot resume from missing checkpoint: {args.resume}")
    if args.resume_stage and _resume_stage(args):
        print(f"Skipping completed stage {args.output}", flush=True)
        return
    if not args.resume:
        for path in (args.init_criterion, args.init_slow_ema):
            if path and not Path(path).is_file():
                parser.error(f"Missing initialization checkpoint: {path}")
    if not torch.cuda.is_available():
        parser.error("The full COCO recipes require CUDA. For CPU fine-tuning, use 'sparrow train'.")

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    progress = ProgressWriter(output, interval=2.0)

    stopping = False

    def stop(signum, frame):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)

    _async_save_thread: threading.Thread | None = None

    def _wait_async_save() -> None:
        nonlocal _async_save_thread
        if _async_save_thread is not None:
            _async_save_thread.join()
            _async_save_thread = None

    try:
        torch.set_num_threads(args.threads)
        seed_everything(args.seed)
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

        config = load_data_config(args.data)
        train = CocoDataset(
            **config["train"], size=args.size, augment=True, mosaic=args.mosaic,
            seed=args.seed, with_masks=True, mask_sampling="area",
            mask_roi_resolution=args.mask_resolution, scale_jitter=args.scale_jitter,
            mosaic_scale=args.mosaic_scale, copy_paste=args.copy_paste, mosaic_center=args.mosaic_center,
            mask_roi_pad=args.mask_roi_pad, crowd_ignore=args.crowd_ignore,
            compact_semantic=args.compact_semantic and not bool(args.teacher),
            pointrend_points=args.pointrend_points, vector_polygons=args.vector_polygons,
            gpu_photo=True, uint8_area_masks=True, quadrature_sampling=args.quadrature_sampling,
            scale_bias=args.scale_bias,
        )
        val = CocoDataset(**config["val"], size=args.size)
        ids = {"train": [item["id"] for item in train.images], "validation": [item["id"] for item in val.images]}
        if set(ids["train"]) & set(ids["validation"]) or train.names != val.names:
            raise ValueError("Invalid train/validation split")
        train_sets = [train]
        if args.extra_train:
            extra = CocoDataset(
                args.extra_train[0], args.extra_train[1], size=args.size, augment=True, mosaic=args.mosaic,
                seed=args.seed + 1, with_masks=True, mask_sampling="area",
                mask_roi_resolution=args.mask_resolution, scale_jitter=args.scale_jitter,
                mosaic_scale=args.mosaic_scale, copy_paste=args.copy_paste, mosaic_center=args.mosaic_center,
                mask_roi_pad=args.mask_roi_pad, crowd_ignore=args.crowd_ignore,
                compact_semantic=args.compact_semantic and not bool(args.teacher),
                pointrend_points=args.pointrend_points, vector_polygons=args.vector_polygons,
                gpu_photo=True, uint8_area_masks=True, quadrature_sampling=args.quadrature_sampling,
                scale_bias=args.scale_bias,
            )
            val_files = {item["file_name"] for item in val.images}
            if extra.names != val.names or val_files & {item["file_name"] for item in extra.images}:
                raise ValueError("Extra training data must use the same categories and no validation images")
            train_sets.append(extra)
            print(f"Extra training data: {len(extra)} images from {args.extra_train[0]}", flush=True)
        train_data = ConcatDataset(train_sets) if len(train_sets) > 1 else train
        import gc
        gc.collect()
        gc.freeze()

        _mp_ctx = None
        generator = torch.Generator().manual_seed(args.seed)
        loader = DataLoader(
            train_data, batch_size=args.batch, shuffle=True, generator=generator,
            num_workers=args.workers, pin_memory=True, persistent_workers=args.workers > 0,
            prefetch_factor=3 if args.workers > 0 else None, collate_fn=collate_fast,
            multiprocessing_context=_mp_ctx,
            worker_init_fn=_worker_init_single_thread if args.workers > 0 else None,
        )
        val_loader = DataLoader(
            val, batch_size=args.val_batch, num_workers=min(8, args.workers), pin_memory=True,
            persistent_workers=args.workers > 0,
            collate_fn=collate, generator=torch.Generator().manual_seed(args.seed + 1),
            multiprocessing_context=_mp_ctx,
            worker_init_fn=_worker_init_single_thread if args.workers > 0 else None,
        )

        device = torch.device("cuda")
        vram_gib = torch.cuda.get_device_properties(device).total_memory / (1024 ** 3)
        high_vram = vram_gib >= 60.0

        if args.arch_preset == "l2":
            if args.size >= 640 and args.oracle_coef_weight == 0.0:
                args.oracle_coef_weight = 0.25
            next_cfg = make_sparrow_l2_config(
                num_classes=len(val.names),
                box_scale_max=tuple(args.box_scale_max) if args.box_scale_max else None,
                vernier_passes=args.vernier_passes,
                proto_p5=args.proto_p5 or True,
                post_geom_coef=args.post_geom_coef,
                sign_split_dcls=True,
                gs_bleed=args.gs_bleed or True,
                dual_silu_coef=args.dual_silu_coef or True,
                detach_aux_proto=args.detach_aux_proto or True,
                const_proto=args.const_proto or True,
                rep_extra_branches=args.rep_extra_branches or True,
                proto_boundary_aux=args.proto_boundary_aux or True,
            )
            if args.vernier_align > 0:
                next_cfg.vernier_align = args.vernier_align
            if args.box_proto_coef > 0:
                next_cfg.box_proto_coef = args.box_proto_coef
        elif args.arch_preset == "large":
            next_cfg = make_sparrow_large_config(
                num_classes=len(val.names),
                box_scale_max=tuple(args.box_scale_max) if args.box_scale_max else (4.0, 4.0, 4.0),
                vernier_passes=args.vernier_passes,
                proto_p5=args.proto_p5 or True,
                post_geom_coef=args.post_geom_coef or True,
                gs_bleed=args.gs_bleed or True,
                dual_silu_coef=args.dual_silu_coef or True,
                detach_aux_proto=args.detach_aux_proto or True,
                const_proto=args.const_proto or True,
            )
            if args.vernier_align > 0:
                next_cfg.vernier_align = args.vernier_align
            if args.box_proto_coef > 0:
                next_cfg.box_proto_coef = args.box_proto_coef
        elif args.arch_preset == "s2":
            next_cfg = make_sparrow_s2_config(
                num_classes=len(val.names),
                box_scale_max=tuple(args.box_scale_max) if args.box_scale_max else None,
                vernier_passes=args.vernier_passes,
                proto_p5=args.proto_p5 or True,
                post_geom_coef=args.post_geom_coef,
                gs_bleed=args.gs_bleed or True,
                dual_silu_coef=args.dual_silu_coef or True,
                detach_aux_proto=args.detach_aux_proto or True,
                const_proto=args.const_proto or True,
                rep_extra_branches=args.rep_extra_branches,
                proto_boundary_aux=args.proto_boundary_aux,
            )
            if args.vernier_align > 0:
                next_cfg.vernier_align = args.vernier_align
            if args.box_proto_coef > 0:
                next_cfg.box_proto_coef = args.box_proto_coef
        else:
            next_cfg = NextConfig(
                num_classes=len(val.names), box_align=args.box_align, box_align_hidden=args.box_align_hidden,
                box_scale_max=tuple(args.box_scale_max) if args.box_scale_max else None,
                vernier_align=args.vernier_align, vernier_passes=args.vernier_passes,
                box_proto_coef=args.box_proto_coef,
                proto_p5=args.proto_p5, post_geom_coef=args.post_geom_coef,
                gs_bleed=args.gs_bleed, dual_silu_coef=args.dual_silu_coef,
                detach_aux_proto=args.detach_aux_proto, const_proto=args.const_proto,
                rep_extra_branches=args.rep_extra_branches,
                proto_boundary_aux=args.proto_boundary_aux,
            )
        if args.sign_split_dcls:
            next_cfg.sign_split_dcls = True
        model = SparrowNext(next_cfg)
        if args.triton_proto_sample:
            model.set_triton_proto_sample(True)
        if hasattr(model.head, "enable_denoise_funnel"):
            model.head.enable_denoise_funnel = bool(args.denoise_funnel_weight > 0.0)
        if not args.weights and not args.morph_from_small and not args.resume:
            if args.isotropic_ortho_init:
                ortho_stats = init_sparrow_isotropic_ortho_(model)
                print(f"Applied Isotropic Orthogonal Genesis: {ortho_stats}", flush=True)
            else:
                # Wake warm-graft zero-init layers cleanly on Step 1 when training from random init
                if getattr(model.proto_gen, "p5_ctx", None) is not None:
                    nn.init.normal_(model.proto_gen.p5_ctx[-1].weight, mean=0.0, std=0.02)
                for br in (model.head, model.aux_head):
                    if br is not None and getattr(br, "coef_neg_out", None) is not None:
                        for cno in br.coef_neg_out:
                            nn.init.normal_(cno.weight, mean=0.0, std=0.02)
        grafted_names = set()
        morph_stats = None
        allow_unsafe = bool(args.allow_unsafe_pickle)
        birth_scale_stats = None
        if (
            not args.weights
            and not args.morph_from_small
            and not args.resume
            and args.init_box_scale_from_teacher
            and args.homologous_teacher
        ):
            t_payload = _safe_load_checkpoint(
                Path(args.homologous_teacher), map_location="cpu", allow_unsafe_pickle=allow_unsafe
            )
            t_sd = t_payload.get("model", t_payload.get("ema", t_payload.get("state_dict", t_payload)))
            birth_scale_stats = apply_teacher_matched_birth_scales_(
                model, t_sd["head.box_scale"], interior_eps=1e-3
            )
            del t_payload, t_sd
            print(f"Applied teacher-matched birth box scales (0.00px box drift): {birth_scale_stats}", flush=True)
        if args.morph_from_small and not args.resume:
            raw_sm = _safe_load_checkpoint(Path(args.morph_from_small), map_location="cpu", allow_unsafe_pickle=allow_unsafe)
            if isinstance(raw_sm, dict) and raw_sm.get("format") == "sparrow-next-v1":
                sm_model, _ = load_next(args.morph_from_small, device="cpu", allow_unsafe_pickle=allow_unsafe)
            else:
                sm_cfg_d = raw_sm.get("config", {})
                sm_model = SparrowNext(NextConfig(**sm_cfg_d) if sm_cfg_d else NextConfig(num_classes=len(val.names)))
                sm_sd = raw_sm.get("ema", raw_sm.get("model", raw_sm.get("state_dict", raw_sm)))
                sm_model.load_state_dict(sm_sd, strict=False)
            morph_stats = expand_small_to_large_orthogonal(sm_model, model)
            del sm_model, raw_sm
            print(f"Morphed Sparrow-Next-S -> Sparrow-Next-L from {args.morph_from_small}: {morph_stats}", flush=True)
        elif args.weights and not args.resume:
            w_path = Path(args.weights)
            b_v17 = w_path.parent / "best_val2017.pt"
            v17_jsonl = w_path.parent / "val2017_per_epoch.jsonl"
            if w_path.name == "best.pt" and v17_jsonl.exists():
                try:
                    exp_ep = 0
                    prev_run_json = w_path.parent / "run.json"
                    if prev_run_json.exists():
                        exp_ep = int((json.loads(prev_run_json.read_text()).get("args") or {}).get("epochs", 0))
                    if exp_ep > 0 and (w_path.parent / "final.pt").exists():
                        t_wait0 = time.perf_counter()
                        while (time.perf_counter() - t_wait0) < 780.0:
                            seen_eps = {
                                int(json.loads(ln).get("epoch", -1))
                                for ln in v17_jsonl.read_text().splitlines()
                                if ln.strip()
                            }
                            if any(e >= exp_ep for e in seen_eps):
                                break
                            print(
                                f"Waiting for previous stage val2017_per_epoch.jsonl to finish epoch {exp_ep}...",
                                flush=True,
                            )
                            time.sleep(6.0)
                    best_distill_ep, best_distill_ap = -1, -1.0
                    for ln in v17_jsonl.read_text().splitlines():
                        if not ln.strip():
                            continue
                        rec = json.loads(ln)
                        ep_r = int(rec.get("epoch", 0))
                        ap_r = float(rec.get("val2017_mask_AP") or 0.0)
                        if ep_r >= 2 and ap_r > best_distill_ap:
                            best_distill_ap = ap_r
                            best_distill_ep = ep_r
                    chosen_seed: Path | None = None
                    if best_distill_ep > 0:
                        if exp_ep > 0 and best_distill_ep == exp_ep and (w_path.parent / "final.pt").exists():
                            chosen_seed = w_path.parent / "final.pt"
                        elif (w_path.parent / "snapshots" / f"ema_ep{best_distill_ep}.pt").exists():
                            chosen_seed = w_path.parent / "snapshots" / f"ema_ep{best_distill_ep}.pt"
                    if chosen_seed is not None and chosen_seed.resolve() != w_path.resolve():
                        print(
                            f"Selecting best distilled Fast-EMA seed {chosen_seed} "
                            f"(ep={best_distill_ep}, val2017_mask_AP={best_distill_ap:.6f}) over {w_path}",
                            flush=True,
                        )
                        if args.init_slow_ema == args.weights:
                            args.init_slow_ema = str(chosen_seed)
                        args.weights = str(chosen_seed)
                        w_path = chosen_seed
                except Exception as exc_vj:
                    print(f"[warn] val2017_per_epoch seed check skipped: {exc_vj}", flush=True)
            if w_path.name == "best.pt" and b_v17.exists():
                try:
                    c_b = _safe_load_checkpoint(w_path, map_location="cpu", allow_unsafe_pickle=allow_unsafe)
                    c_v = _safe_load_checkpoint(b_v17, map_location="cpu", allow_unsafe_pickle=allow_unsafe)
                    ap_b = float((c_b.get("metadata", {}).get("validation") or {}).get("val2017_mask_AP", 0.0))
                    ap_v = float((c_v.get("metadata", {}).get("validation") or {}).get("val2017_mask_AP", 0.0))
                    if ap_v > ap_b:
                        print(f"Upgrading seed weights {w_path} ({ap_b:.6f}) -> {b_v17} ({ap_v:.6f}) on val2017", flush=True)
                        if args.init_slow_ema == args.weights:
                            args.init_slow_ema = str(b_v17)
                        args.weights = str(b_v17)
                    del c_b, c_v
                except Exception as exc_v17:
                    print(f"[warn] best_val2017 check skipped: {exc_v17}", flush=True)
            ckpt = _safe_load_checkpoint(Path(args.weights), map_location="cpu", allow_unsafe_pickle=allow_unsafe)
            state_dict = ckpt.get("model", ckpt.get("ema", ckpt.get("state_dict", ckpt)))
            missing, unexpected = model.load_state_dict(state_dict, strict=False)
            if not is_graft_only(missing, unexpected):
                raise ValueError(f"Initial weights mismatch: missing={missing}, unexpected={unexpected}")
            grafted_names = set(missing)
            print(f"Loaded initial weights from {args.weights}"
                  + (f" ({len(missing)} zero-initialised tensors grafted)" if missing else ""), flush=True)

        use_fp16 = args.amp_dtype == "fp16"
        amp_dtype = torch.float16 if use_fp16 else torch.bfloat16
        scaler = torch.amp.GradScaler("cuda", init_scale=8192.0, enabled=use_fp16)

        deployed = model.deploy()
        model.to(device=device, memory_format=torch.channels_last)
        ms_sizes = (
            tuple(range(args.multi_scale[0], args.multi_scale[1] + 1, 32))
            if args.multi_scale
            else (args.size,)
        )
        if args.size not in ms_sizes:
            ms_sizes = (*ms_sizes, args.size)
        model.warm_caches(device, sizes=ms_sizes, dtypes=(amp_dtype, torch.float32))
        if (args.compile or args.compile_teachers) and not args.multi_scale:
            torch._dynamo.config.cache_size_limit = max(64, int(torch._dynamo.config.cache_size_limit))
        if args.compile and not args.multi_scale:
            model.compile_fast(dynamic=False)
        forward_model = model

        use_yolo_kd = bool(args.yolo_teacher and args.yolo_distill_weight > 0)
        use_self_kd = bool(args.self_teacher and args.self_distill_weight > 0)
        use_apache_kd = bool(args.apache_dfine_teacher and args.apache_distill_weight > 0)
        use_homologous_kd = bool(args.homologous_teacher and args.homologous_distill_weight > 0)
        if use_yolo_kd or use_apache_kd or (args.teacher and args.distill_weight > 0) or (args.apache_feature_teacher and args.distill_weight > 0):
            raise ValueError(
                "External teachers are removed in the Apache-2.0 release; pass --homologous-teacher (Sparrow-L) or --self-teacher."
            )
        if sum((use_self_kd, use_homologous_kd)) > 1:
            raise ValueError("Specify at most one of --self-teacher or --homologous-teacher")

        eff_teacher_chunk = max(args.batch, args.teacher_chunk) if high_vram else args.teacher_chunk
        feature_teacher_channels = 192
        teacher_proto_dim = 0
        teacher = None

        if use_homologous_kd:
            yolo_teacher = FirstPartySparrowTeacher(
                args.homologous_teacher,
                chunk=eff_teacher_chunk,
                flip_tta=args.homologous_teacher_tta,
                multi_scale_tta=args.homologous_teacher_ms,
                need_feats=True,
                need_boxes_logits=True,
                fast_prune_anchors=args.fast_teacher_anchors,
                fp32_geometry=args.teacher_fp32_geometry,
                autocast_dtype=args.teacher_autocast_dtype,
                emit_dfl_views=args.scale_aligned_dfl_kd,
            ).to(device)
            yolo_channels = yolo_teacher.neck_channels
            teacher_proto_dim = yolo_teacher.mask_dim
            dense_kd_weight = args.homologous_distill_weight
        elif use_self_kd:
            yolo_teacher = FirstPartySparrowTeacher(
                args.self_teacher,
                chunk=eff_teacher_chunk,
                flip_tta=args.self_teacher_tta,
                multi_scale_tta=args.self_teacher_ms,
                need_feats=False,
            ).to(device)
            # Do not attach a random 1x1 neck adapter back to single-view self-teacher features
            yolo_channels = None
            dense_kd_weight = args.self_distill_weight
        else:
            yolo_teacher = None
            yolo_channels = None
            dense_kd_weight = 0.0

        if args.compile_teachers and not args.multi_scale:
            dyn_t = False
            if teacher is not None:
                if hasattr(teacher, "compile_fast"):
                    teacher.compile_fast(dynamic=dyn_t)
                else:
                    teacher.backbone = torch.compile(teacher.backbone, dynamic=dyn_t)
            if yolo_teacher is not None:
                if hasattr(yolo_teacher, "compile_fast"):
                    yolo_teacher.compile_fast(dynamic=dyn_t)
                elif hasattr(yolo_teacher, "_forward_chunk"):
                    yolo_teacher._forward_chunk = torch.compile(yolo_teacher._forward_chunk, dynamic=dyn_t)

        criterion = NextCriterion(
            model.config,
            resolution=args.mask_resolution,
            chunk=2560 if high_vram else 256,
            distill_ecdet=bool((args.teacher or args.apache_feature_teacher) and args.distill_weight > 0),
            yolo_teacher_channels=yolo_channels,
            use_checkpoint=not high_vram,
            edge_loss_weight=args.edge_loss_weight,
            mask_roi_pad=args.mask_roi_pad,
            center_ortho=args.center_ortho,
            v2_clean_cal=args.v2_clean_cal,
            clean_proto_cal=args.clean_proto_cal,
            pointrend_weight=args.pointrend_weight if args.pointrend_points > 0 else 0.0,
            self_kd=use_self_kd,
            logdet_ortho=args.logdet_ortho,
            solver_mid_weight=args.solver_mid_weight,
            mask_loss_weight=args.mask_loss_weight,
            feature_teacher_channels=feature_teacher_channels,
            apache_kd=use_apache_kd,
            homologous_kd=use_homologous_kd,
            teacher_proto_dim=teacher_proto_dim,
            adapter_warmup_steps=args.adapter_warmup_steps,
            subspace_frac=args.kd_subspace_frac,
            kd_c5_weight=args.kd_c5_weight,
            oracle_coef_weight=args.oracle_coef_weight,
            denoise_funnel_weight=args.denoise_funnel_weight,
            proto_boundary_weight=args.proto_boundary_weight,
            kd_v2=bool(args.kd_v2 or (args.kd_v2_start_epoch == 1)),
            row_ortho_weight=args.row_ortho_weight,
            scale_aligned_dfl_kd=args.scale_aligned_dfl_kd,
            force_proto_projection=bool(args.kd_v2_start_epoch > 1),
        ).to(device=device, memory_format=torch.channels_last)
        criterion.compile_kernels = bool(args.compile)
        if args.init_criterion and not args.resume and Path(args.init_criterion).exists():
            c_ckpt = _safe_load_checkpoint(Path(args.init_criterion), map_location=device, allow_unsafe_pickle=allow_unsafe)
            c_sd = c_ckpt.get("criterion", c_ckpt.get("training_state", {}).get("criterion", c_ckpt))
            criterion.load_state_dict(c_sd, strict=False)
            print(f"Initialized criterion KD adapters from {args.init_criterion}", flush=True)

        ema = ScheduleAwareEMA(model, steps_per_epoch=len(loader), fresh_names=grafted_names)
        if (args.weights or args.morph_from_small) and not args.resume:
            # Start EMA warm when initialized from pretrained pilot / morphed weights
            ema.updates = args.ema_start_updates

        start_epoch = 1
        step = 0
        best_ap = -1.0
        latest_mask_ap = None
        latest_box_ap = None
        prev_grafted_names = set()
        fresh_resume_graft = False
        use_fast_fresh = False

        r_ckpt = None
        if args.resume and Path(args.resume).exists():
            r_ckpt = _safe_load_checkpoint(Path(args.resume), map_location=device, allow_unsafe_pickle=allow_unsafe)
            missing, unexpected = model.load_state_dict(r_ckpt["model"], strict=False)
            if not is_graft_only(missing, unexpected):
                raise ValueError(f"Resume model state mismatch: missing={missing}, unexpected={unexpected}")
            fresh_resume_graft = bool(missing)
            use_fast_fresh = fresh_resume_graft and args.graft_lr_scale > 1.0
            grafted_names = set(missing)
            ema.fresh_names = set(missing) if use_fast_fresh else set()
            ema.fresh_updates = r_ckpt.get("ema_fresh_updates", 0) if not use_fast_fresh else 0
            ema._cached_src_id = None
            ema.model.load_state_dict(r_ckpt["ema"], strict=False)
            ema.updates = r_ckpt.get("ema_updates", 2000)
            criterion.load_state_dict(r_ckpt["criterion"], strict=False)

            saved_groups = r_ckpt.get("optimizer", {}).get("param_groups", [])
            saved_pnames = r_ckpt.get("optimizer_param_names")
            old_gstart = r_ckpt.get("graft_start_step", 0)
            settled_old_graft = fresh_resume_graft or (
                args.graft_decay_steps > 0 and (r_ckpt.get("step", 0) - old_gstart) >= args.graft_decay_steps
                and args.proto_lr_scale != 1.0
            )
            if saved_pnames is not None and saved_groups:
                off = 0
                for sg in saved_groups:
                    cnt = len(sg.get("params", ()))
                    is_g = bool(sg.get("is_graft"))
                    is_pg = bool(sg.get("is_prev_graft"))
                    if is_g or is_pg:
                        for pn in saved_pnames[off : off + cnt]:
                            if pn.startswith("model."):
                                mname = pn.removeprefix("model.")
                                if mname in grafted_names:
                                    continue
                                if is_pg or settled_old_graft:
                                    prev_grafted_names.add(mname)
                                else:
                                    grafted_names.add(mname)
                    off += cnt

        slow_ema = None
        if args.slow_ema_decay > 0.0:
            slow_ema = ScheduleAwareEMA(
                model,
                steps_per_epoch=len(loader),
                decay_override=args.slow_ema_decay,
                fresh_names=ema.fresh_names,
            )
            if r_ckpt is not None and "slow_ema" in r_ckpt:
                slow_ema.model.load_state_dict(r_ckpt["slow_ema"], strict=False)
                slow_ema.updates = r_ckpt.get("slow_ema_updates", 50000)
                slow_ema.fresh_updates = r_ckpt.get("slow_ema_fresh_updates", 0) if not use_fast_fresh else 0
            elif args.init_slow_ema and Path(args.init_slow_ema).exists():
                init_sd = _safe_load_checkpoint(Path(args.init_slow_ema), map_location=device, allow_unsafe_pickle=allow_unsafe)
                src_init = init_sd.get("ema", init_sd.get("model", init_sd))
                slow_ema.model.load_state_dict(src_init, strict=False)
                slow_ema.updates = 50000
                print(f"Initialized Slow-EMA (decay={args.slow_ema_decay}) from {args.init_slow_ema}", flush=True)
            else:
                slow_ema.model.load_state_dict(ema.model.state_dict(), strict=True)
                slow_ema.updates = max(ema.updates, 20000)

        optimizer = build_optimizer(
            model,
            criterion,
            lr=args.lr,
            weight_decay=0.01,
            grafted=grafted_names,
            graft_lr_scale=args.graft_lr_scale,
            prev_grafted=prev_grafted_names,
            prev_graft_lr_scale=min(args.graft_lr_scale, 1.5),
            proto_lr_scale=args.proto_lr_scale,
            coord_lr_scale=args.coord_lr_scale,
            criterion_lr_scale=args.criterion_lr_scale,
        )
        trainable_parameters = [p for p in list(model.parameters()) + list(criterion.parameters()) if p.requires_grad]

        graft_start_step = 0
        if r_ckpt is not None:
            saved_groups = r_ckpt["optimizer"].get("param_groups", [])
            saved_param_names = r_ckpt.get("optimizer_param_names")
            same_layout = (
                (not fresh_resume_graft)
                and len(saved_groups) == len(optimizer.param_groups)
                and all(len(sg["params"]) == len(cg["params"]) for sg, cg in zip(saved_groups, optimizer.param_groups))
                and (saved_param_names is None or saved_param_names == optimizer._ordered_param_names)
            )
            if same_layout:
                optimizer.load_state_dict(r_ckpt["optimizer"])
            else:
                opt_state = r_ckpt["optimizer"]["state"]
                restored = 0
                if saved_param_names is not None:
                    param_by_key = {
                        f"{prefix}.{name}": param
                        for prefix, module in [("model", model), ("criterion", criterion)]
                        for name, param in module.named_parameters()
                        if param.requires_grad
                    }
                    old_pairs = [(idx, param_by_key[key]) for idx, key in enumerate(saved_param_names) if key in param_by_key]
                    expected_existing = len(old_pairs)
                else:
                    old_decay, old_dw, old_no = [], [], []
                    for prefix, module in [("model", model), ("criterion", criterion)]:
                        for name, param in module.named_parameters():
                            if not param.requires_grad:
                                continue
                            if prefix == "model" and name in grafted_names:
                                continue
                            if param.ndim <= 1 or "scale" in name or "bias" in name or "norm" in name or "coord_gain" in name:
                                old_no.append(param)
                            elif param.ndim == 4 and param.shape[1] == 1 and max(param.shape[2], param.shape[3]) > 1:
                                old_dw.append(param)
                            else:
                                old_decay.append(param)
                    old_params = old_decay + old_dw + old_no
                    old_pairs = list(enumerate(old_params))
                    expected_existing = len(old_params)
                for idx, param in old_pairs:
                    if idx in opt_state:
                        st = opt_state[idx]
                        if "exp_avg" in st and tuple(st["exp_avg"].shape) != tuple(param.shape):
                            raise ValueError(
                                f"Optimizer state shape mismatch at idx {idx}: {tuple(st['exp_avg'].shape)} != {tuple(param.shape)}"
                            )
                        optimizer.state[param] = {
                            k: (
                                v.to(device=param.device, dtype=param.dtype)
                                if isinstance(v, torch.Tensor) and k in ("exp_avg", "exp_avg_sq")
                                else (v.to(device=param.device) if isinstance(v, torch.Tensor) else v)
                            )
                            for k, v in st.items()
                        }
                        restored += 1
                print(
                    f"Grafted {len(grafted_names)} zero-init params; restored AdamW state for {restored}/{expected_existing} existing params",
                    flush=True,
                )
            for p_opt, st_opt in list(optimizer.state.items()):
                if "exp_avg_sq" in st_opt and float(st_opt["exp_avg_sq"].detach().abs().max().item()) == 0.0:
                    optimizer.state.pop(p_opt, None)
                    continue
                if "step" in st_opt:
                    st_opt["step"] = torch.as_tensor(st_opt["step"], device=p_opt.device, dtype=torch.float32)
            start_epoch = r_ckpt["epoch"] + 1
            step = r_ckpt["step"]
            graft_start_step = step if fresh_resume_graft else r_ckpt.get("graft_start_step", 0)
            best_ap = r_ckpt.get("best_ap", -1.0)
            latest_mask_ap = r_ckpt.get("latest_mask_ap", None)
            latest_box_ap = r_ckpt.get("latest_box_ap", None)
            if use_fp16 and "scaler" in r_ckpt:
                scaler.load_state_dict(r_ckpt["scaler"])
            if "rng_state" in r_ckpt and isinstance(r_ckpt["rng_state"], dict):
                rng_s = r_ckpt["rng_state"]
                if "torch_cpu" in rng_s:
                    torch.set_rng_state(rng_s["torch_cpu"].to(device="cpu", dtype=torch.uint8))
                if "torch_cuda" in rng_s and torch.cuda.is_available():
                    cuda_states = [s.to(device="cpu", dtype=torch.uint8) for s in rng_s["torch_cuda"]]
                    if len(cuda_states) == torch.cuda.device_count():
                        torch.cuda.set_rng_state_all(cuda_states)
                if "python_random" in rng_s:
                    p_ver, p_state_list, p_gauss = rng_s["python_random"]
                    random.setstate((int(p_ver), tuple(int(x) for x in p_state_list), p_gauss))
                if "numpy_random" in rng_s:
                    np_alg, np_keys_t, np_pos, np_hg, np_cg = rng_s["numpy_random"]
                    np.random.set_state(
                        (
                            str(np_alg),
                            np_keys_t.to(device="cpu", dtype=torch.int64).numpy().astype(np.uint32),
                            int(np_pos),
                            int(np_hg),
                            float(np_cg),
                        )
                    )
                if "loader_generator" in rng_s:
                    generator.set_state(rng_s["loader_generator"].to(device="cpu", dtype=torch.uint8))
            del r_ckpt
            print(f"Resumed from {args.resume} at epoch {start_epoch}, step {step}, best_ap={best_ap:.4f}", flush=True)

        metadata = {
            "kind": "sparrow-next",
            "variant": f"sparrow-next-{args.arch_preset}",
            "architecture": "Sparrow-Next (2D-RoPE Rep-Hybrid + Stride-4 BiFPN + Scale-Decoupled Coord-Mask Head)",
            "training_parameters": sum(p.numel() for p in model.parameters()),
            "deployed_parameters": sum(p.numel() for p in deployed.parameters()),
            "size": args.size,
            "class_names": val.names,
            "category_ids": val.category_ids,
            "train_images": len(train_data),
            "validation_images": len(val),
            "seed": args.seed,
            "weights": args.weights,
            "morph_from_small": args.morph_from_small or None,
            "morph_stats": morph_stats,
            "birth_scale_init": birth_scale_stats,
            "teacher": teacher.provenance if teacher is not None else None,
            "distill_teacher": yolo_teacher.provenance if yolo_teacher is not None else None,
        }
        del deployed

        write_json(
            {
                "args": vars(args),
                "metadata": metadata,
                "data_signature": {"train": train.fingerprint, "val": val.fingerprint},
                "environment": environment(device),
            },
            output / "run.json",
        )

        total_steps = args.epochs * len(loader)
        progress.update(
            force=True, phase="preparing", epoch=start_epoch - 1, completed_epochs=start_epoch - 1,
            epochs=args.epochs, step=step, batch_size=args.batch, size=args.size,
            train_images=len(train_data), val_images=len(val), batches_per_epoch=len(loader),
            total_steps=total_steps, training_parameters=metadata["training_parameters"],
            deployed_parameters=metadata["deployed_parameters"],
            best_ap=best_ap if best_ap > 0 else None,
            latest_mask_ap=latest_mask_ap, latest_box_ap=latest_box_ap,
            gpu_name=torch.cuda.get_device_name(device), vram_total_mib=round(vram_gib * 1024, 1)
        )

        def _cpu_snapshot_tree(obj):
            if isinstance(obj, torch.Tensor):
                return obj.detach().to(device="cpu", copy=True)
            if isinstance(obj, dict):
                return {k: _cpu_snapshot_tree(v) for k, v in obj.items()}
            if isinstance(obj, list):
                return [_cpu_snapshot_tree(v) for v in obj]
            if isinstance(obj, tuple):
                return tuple(_cpu_snapshot_tree(v) for v in obj)
            return obj

        # Pre-collect 4D weight tensors for zero-alloc amortized row_ortho regularizer (0 named_parameters() walks/step!)
        row_ortho_params: list[torch.Tensor] = []
        if args.row_ortho_weight > 0.0:
            ro_mods = (model.proto_gen, model.head) + (
                (model.semantic_head,) if model.semantic_head is not None else ()
            )
            for ro_mod in ro_mods:
                for ro_n, ro_p in ro_mod.named_parameters():
                    if ro_p.requires_grad and ro_p.ndim == 4 and ro_p.shape[0] >= 16 and ro_p.shape[1] >= 16:
                        if "scale" in ro_n or "weight_1xk" in ro_n or "weight_kx1" in ro_n or "weight_dil" in ro_n:
                            continue
                        row_ortho_params.append(ro_p)

        def save(name, epoch, validation=None, complete=False, model_override=None):
            meta = {**metadata, "epoch": epoch, "validation": validation or {}, "epoch_complete": complete}
            selected = model_override if model_override is not None else (ema.model if name in ("best", "final") else model)
            save_next(output / f"{name}.pt", selected, meta)

        def save_full_state(epoch, force_sync: bool = False):
            nonlocal _async_save_thread
            _wait_async_save()
            tmp = output / "last_state.pt.tmp"
            dest = output / "last_state.pt"
            p_ver, p_tuple, p_gauss = random.getstate()
            np_alg, np_keys, np_pos, np_hg, np_cg = np.random.get_state()
            rng_payload = {
                "torch_cpu": torch.get_rng_state().cpu(),
                "torch_cuda": [s.cpu() for s in torch.cuda.get_rng_state_all()] if torch.cuda.is_available() else [],
                "python_random": (int(p_ver), [int(x) for x in p_tuple], None if p_gauss is None else float(p_gauss)),
                "numpy_random": (
                    str(np_alg),
                    torch.from_numpy(np_keys.astype(np.int64)).cpu(),
                    int(np_pos),
                    int(np_hg),
                    float(np_cg),
                ),
                "loader_generator": generator.get_state().cpu(),
            }
            state_payload = {
                "model": model.state_dict(),
                "ema": ema.model.state_dict(),
                "ema_updates": ema.updates,
                "ema_fresh_updates": ema.fresh_updates,
                "criterion": criterion.state_dict(),
                "optimizer": optimizer.state_dict(),
                "optimizer_param_names": getattr(optimizer, "_ordered_param_names", None),
                "graft_start_step": graft_start_step,
                "epoch": epoch,
                "step": step,
                "best_ap": best_ap,
                "latest_mask_ap": latest_mask_ap,
                "latest_box_ap": latest_box_ap,
                "rng_state": rng_payload,
            }
            if slow_ema is not None:
                state_payload["slow_ema"] = slow_ema.model.state_dict()
                state_payload["slow_ema_updates"] = slow_ema.updates
                state_payload["slow_ema_fresh_updates"] = slow_ema.fresh_updates
            if use_fp16:
                state_payload["scaler"] = scaler.state_dict()
            if args.async_checkpoint and not force_sync and epoch < args.epochs:
                cpu_payload = _cpu_snapshot_tree(state_payload)

                def _writer():
                    torch.save(cpu_payload, tmp)
                    tmp.replace(dest)

                _async_save_thread = threading.Thread(target=_writer, daemon=False)
                _async_save_thread.start()
            else:
                torch.save(state_payload, tmp)
                tmp.replace(dest)

        if args.eval_init and start_epoch == 1 and not (output / "metrics-0.json").exists():
            progress.update(force=True, phase="validating_init", epoch=0, validation_processed=0, validation_total=len(val))
            v_start = time.perf_counter()
            init_metrics = evaluate(
                ema.model.deploy(fp16_grid=args.val_amp), val_loader, device, amp=args.val_amp,
                mask_decoder="gpu", scorer=args.scorer, coco_backend=args.val_backend,
                progress_callback=lambda done, total, phase: progress.update(
                    force=True, validation_processed=done, validation_total=total, validation_phase=phase
                ),
            )
            best_ap = init_metrics["mask_AP"]
            latest_mask_ap = init_metrics["mask_AP"]
            latest_box_ap = init_metrics["AP"]
            init_row = {
                "epoch": 0, "step": 0, "images_seen": 0, "seconds": 0.0,
                "validation_seconds": time.perf_counter() - v_start, **init_metrics
            }
            write_json(init_row, output / "metrics-0.json")
            with (output / "history.jsonl").open("a") as stream:
                stream.write(json.dumps(init_row, allow_nan=False) + "\n")
            print(json.dumps(init_row), flush=True)
            progress.update(
                force=True, best_ap=best_ap, latest_mask_ap=latest_mask_ap,
                latest_box_ap=latest_box_ap, validation_epoch=0
            )

        for epoch in range(start_epoch, args.epochs + 1):
            cur_kd_v2 = bool(args.kd_v2 or (args.kd_v2_start_epoch > 0 and epoch >= args.kd_v2_start_epoch))
            criterion.kd_v2 = cur_kd_v2
            generator.manual_seed(args.seed + epoch)
            train.epoch = epoch
            aug_end = args.epochs - args.close_aug
            augmenting = epoch <= aug_end
            if augmenting and args.prog_aug_start > 0 and epoch >= args.prog_aug_start:
                t_aug = min(1.0, (epoch - args.prog_aug_start) / max(1, aug_end - args.prog_aug_start))
                cur_mosaic = args.mosaic * (1.0 - t_aug) + min(args.mosaic, 0.25) * t_aug
                cur_mscale = args.mosaic_scale * (1.0 - t_aug) + min(args.mosaic_scale, 0.25) * t_aug
                cur_jitter = args.scale_jitter * (1.0 - t_aug) + min(args.scale_jitter, 0.25) * t_aug
                cur_cp = args.copy_paste * (1.0 - t_aug) + min(args.copy_paste, 0.05) * t_aug
                cur_color = 1.0
            else:
                cur_mosaic = args.mosaic if augmenting else 0.0
                cur_mscale = args.mosaic_scale if augmenting else 0.0
                cur_jitter = args.scale_jitter if augmenting else float(args.close_aug_jitter)
                cur_cp = args.copy_paste if augmenting else 0.0
                cur_color = 1.0 if augmenting else float(args.close_aug_color)
            cur_sbias = float(args.scale_bias) if augmenting else 1.0
            for dataset in train_sets:
                dataset.epoch = epoch
                dataset.mosaic = cur_mosaic
                dataset.mosaic_scale = cur_mscale
                dataset.scale_jitter = cur_jitter
                dataset.copy_paste = cur_cp
                dataset.color_scale = cur_color
                dataset.scale_bias = cur_sbias
            started, seen = time.perf_counter(), 0
            sums_gpu, sums_cpu = {}, {}
            log_interval = max(1, int(args.log_interval))
            n_batches = len(loader)
            ro_every = max(1, int(args.row_ortho_every))
            dn_every = max(1, int(args.denoise_every))
            ema_every = max(1, int(args.ema_every))
            ema_pending = 0
            order_hash = hashlib.sha256()
            model.train()
            progress.update(force=True, phase="training", epoch=epoch, batch=0)

            for batch, (images, targets) in enumerate(loader, 1):
                if stopping or (output / "STOP").exists():
                    if ema_pending > 0:
                        ema.update(model, steps=ema_pending)
                        if slow_ema is not None:
                            slow_ema.update(model, steps=ema_pending)
                        ema_pending = 0
                    save("interrupted", epoch)
                    if not (output / "last_state.pt").exists():
                        save_full_state(epoch - 1, force_sync=True)
                    _wait_async_save()
                    progress.update(force=True, phase="stopped", step=step)
                    # A recipe must not proceed to the next stage on a partial run.
                    raise SystemExit(130)
                order_hash.update(np.asarray([t["image_id"] for t in targets], dtype=np.int64).tobytes())

                side = None
                if args.multi_scale and augmenting:
                    # One size per step, reproducible from (seed, step); boxes scale with the image, the
                    # box-relative mask targets need no change.
                    choices = range(args.multi_scale[0], args.multi_scale[1] + 1, 32)
                    side = choices[(args.seed * 7919 + step * 104729) % len(choices)]
                images, targets = gpu_prepare_batch(images, targets, device, side=side, compile_photo=args.compile)

                # Warmup for 1000 steps on warm weights, or 3 epochs / >=2000 steps from scratch (equilibrates AdamW beta2=0.999)
                if args.weights or args.morph_from_small:
                    warmup_steps = min(1000, max(1, total_steps // 5))
                elif args.warmup_epochs > 0.0:
                    warmup_steps = max(1, int(round(args.warmup_epochs * n_batches)))
                else:
                    warmup_steps = max(2000, n_batches)
                warmup = min(1.0, (step + 1) / max(1, warmup_steps))
                progress_frac = step / max(1, total_steps)
                flr = min(1.0, max(0.0, float(args.lr_floor)))
                if args.cooldown_start_lr > 0.0 and step >= args.cooldown_start_step:
                    cd_frac = min(1.0, max(0.0, (step - args.cooldown_start_step) / max(1, total_steps - args.cooldown_start_step)))
                    lr = args.cooldown_end_lr + (args.cooldown_start_lr - args.cooldown_end_lr) * 0.5 * (1.0 + math.cos(math.pi * cd_frac))
                else:
                    lr = args.lr * warmup * (flr + (1.0 - flr) * (1.0 + math.cos(math.pi * progress_frac)) / 2.0)
                for group in optimizer.param_groups:
                    scale = group.get("lr_scale", 1.0)
                    if group.get("is_graft", False) and args.graft_decay_steps > 0 and scale > 1.5:
                        g_prog = min(1.0, max(0.0, (step - graft_start_step) / float(args.graft_decay_steps)))
                        floor_scale = min(scale, 1.5)
                        scale = floor_scale + (scale - floor_scale) * 0.5 * (1.0 + math.cos(math.pi * g_prog))
                    group["lr"] = lr * scale

                distill_decay = 0.25 + 0.75 * (1.0 + math.cos(math.pi * progress_frac)) / 2.0
                if not augmenting and args.close_aug_kd_scale != 1.0:
                    distill_decay = distill_decay * float(args.close_aug_kd_scale)
                has_any_kd = (
                    (bool(args.teacher) and args.distill_weight > 0)
                    or use_yolo_kd
                    or use_homologous_kd
                    or use_apache_kd
                    or use_self_kd
                )
                if cur_kd_v2 and use_homologous_kd:
                    if args.weights or args.morph_from_small:
                        aux_base = 0.12 - 0.04 * progress_frac
                    elif progress_frac <= 0.44:
                        aux_base = 0.35 - 0.15 * progress_frac
                    else:
                        aux_base = 0.284 - 0.184 * (progress_frac - 0.44) / 0.56
                else:
                    aux_base = (0.35 - 0.25 * progress_frac) if has_any_kd else (0.35 - 0.15 * progress_frac)
                aux_weight = aux_base * args.aux_scale
                eff_distill_w = args.distill_weight * warmup * distill_decay
                eff_yolo_w = dense_kd_weight * warmup * distill_decay

                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    # Run frozen @torch.no_grad() teachers BEFORE student forward so transient teacher
                    # activations never stack atop student autograd activations in VRAM.
                    teacher_features = teacher(images) if (teacher is not None and eff_distill_w > 0.0) else None
                    yolo_out = yolo_teacher(images) if (yolo_teacher is not None and eff_yolo_w > 0.0) else None
                with torch.autocast("cuda", dtype=amp_dtype):
                    predictions = forward_model(images)

                base_dn_scale = 0.5 if not augmenting else 1.0
                if dn_every > 1:
                    eff_dn_scale = (base_dn_scale * float(dn_every)) if ((step % dn_every) == 0) else 0.0
                else:
                    eff_dn_scale = base_dn_scale

                with torch.autocast("cuda", enabled=False):
                    loss, terms = criterion(
                        predictions,
                        targets,
                        teacher_features=teacher_features,
                        distill_weight=eff_distill_w,
                        yolo_teacher_out=yolo_out,
                        yolo_distill_weight=eff_yolo_w,
                        box_scale=model.head.box_scale,
                        aux_weight=aux_weight,
                        denoise_scale=eff_dn_scale,
                        sync_terms=False,
                    )

                if row_ortho_params and ((step % ro_every) == 0):
                    ro_terms = []
                    for ro_p in row_ortho_params:
                        n_r = ro_p.shape[0]
                        w_mat = ro_p.float().reshape(n_r, -1)
                        w_unit = F.normalize(w_mat, dim=1, eps=1e-6)
                        gram_w = w_unit @ w_unit.T
                        diag_g = gram_w.diagonal()
                        frob_off = gram_w.square().sum() - diag_g.square().sum() + (diag_g - 1.0).square().sum()
                        ro_terms.append(frob_off * (1.0 / float(n_r * n_r)))
                    ro_loss = torch.stack(ro_terms).mean()
                    loss = loss + (float(args.row_ortho_weight) * float(ro_every)) * ro_loss
                    terms["row_ortho"] = ro_loss.detach()

                ema_pending += 1
                do_ema_now = (ema_pending >= ema_every) or (batch == n_batches) or bool(args.steps and (step + 1) >= args.steps)
                if use_fp16:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    norm = torch.nn.utils.clip_grad_norm_(trainable_parameters, 10.0, foreach=True)
                    scaler.step(optimizer)
                    scaler.update()
                    norm = torch.nan_to_num(norm, nan=0.0, posinf=0.0, neginf=0.0)
                    if do_ema_now:
                        ema.update(model, steps=ema_pending)
                        if slow_ema is not None:
                            slow_ema.update(model, steps=ema_pending)
                        ema_pending = 0
                else:
                    step_loss_ok = bool(torch.isfinite(loss))
                    if step_loss_ok:
                        loss.backward()
                        norm = torch.nn.utils.clip_grad_norm_(trainable_parameters, 10.0, foreach=True)
                    else:
                        norm = loss.detach().new_zeros(())
                    if step_loss_ok and bool(torch.isfinite(norm)):
                        optimizer.step()
                        if do_ema_now:
                            ema.update(model, steps=ema_pending)
                            if slow_ema is not None:
                                slow_ema.update(model, steps=ema_pending)
                            ema_pending = 0
                    else:
                        optimizer.zero_grad(set_to_none=True)
                        ema_pending = max(0, ema_pending - 1)
                        if do_ema_now and ema_pending > 0:
                            ema.update(model, steps=ema_pending)
                            if slow_ema is not None:
                                slow_ema.update(model, steps=ema_pending)
                            ema_pending = 0
                        norm = torch.nan_to_num(norm, nan=0.0, posinf=0.0, neginf=0.0)
                        loss = torch.nan_to_num(loss.detach(), nan=0.0, posinf=0.0, neginf=0.0)
                        terms = {
                            k: (torch.nan_to_num(v.detach(), nan=0.0, posinf=0.0, neginf=0.0) if isinstance(v, torch.Tensor) else (v if math.isfinite(float(v)) else 0.0))
                            for k, v in terms.items()
                        }

                bsz = len(images)
                seen += bsz
                step += 1
                for key, value in terms.items():
                    if isinstance(value, torch.Tensor):
                        v_acc = value.detach().to(dtype=torch.float64) * bsz
                        sums_gpu[key] = sums_gpu[key] + v_acc if key in sums_gpu else v_acc
                    else:
                        sums_gpu[key] = sums_gpu.get(key, 0.0) + float(value) * bsz

                hit_step_limit = bool(args.steps and step >= args.steps)
                should_sync = (batch == 1) or (batch % log_interval == 0) or (batch == n_batches) or hit_step_limit
                if should_sync:
                    t_keys = [k for k, v in sums_gpu.items() if isinstance(v, torch.Tensor)]
                    pack_sync = torch.stack(
                        [loss.detach().to(dtype=torch.float64), norm.detach().to(dtype=torch.float64)]
                        + [sums_gpu[k] for k in t_keys]
                    ).cpu().tolist()
                    loss_val, norm_val = float(pack_sync[0]), float(pack_sync[1])
                    sums_cpu = {
                        k: float(v) for k, v in sums_gpu.items() if not isinstance(v, torch.Tensor)
                    }
                    for k, t_val in zip(t_keys, pack_sync[2:]):
                        sums_cpu[k] = float(t_val)
                    if not math.isfinite(loss_val) or not math.isfinite(sums_cpu.get("loss", loss_val)):
                        raise FloatingPointError(f"Non-finite training loss at step {step}: {sums_cpu}")
                    if not math.isfinite(norm_val):
                        raise FloatingPointError(f"Non-finite gradient norm at step {step}: {norm_val}")
                    progress.update(
                        phase="training", epoch=epoch, batch=batch, batches_per_epoch=n_batches,
                        step=step, total_steps=total_steps, lr=lr,
                        loss=sums_cpu["loss"] / seen,
                        cls_loss=sums_cpu.get("classification", 0.0) / seen,
                        box_loss=sums_cpu.get("regression", 0.0) / seen,
                        mask_loss=sums_cpu.get("mask", 0.0) / seen,
                        positive_quality=sums_cpu.get("positive_quality", 0.0) / seen,
                        yolo_kd_loss=sums_cpu.get(
                            "homologous_distillation",
                            sums_cpu.get("apache_distillation", sums_cpu.get("self_distillation", sums_cpu.get("yolo_distillation", 0.0))),
                        ) / seen,
                        ecdet_kd_loss=sums_cpu.get("feature_distillation", 0.0) / seen,
                        gradient_norm=norm_val,
                        images_per_second=seen / (time.perf_counter() - started),
                        peak_gpu_memory_mib=torch.cuda.max_memory_allocated() / 2 ** 20,
                        best_ap=best_ap if best_ap > 0 else None,
                        latest_mask_ap=latest_mask_ap,
                        latest_box_ap=latest_box_ap,
                    )
                if hit_step_limit:
                    save("debug", epoch)
                    progress.update(force=True, phase="step_limit", step=step)
                    print(json.dumps({"step": step, "terms": {k: v / seen for k, v in sums_cpu.items()}}), flush=True)
                    return

            train_seconds = time.perf_counter() - started
            row = {
                "epoch": epoch,
                "step": step,
                "images_seen": seen,
                "image_order_sha256": order_hash.hexdigest(),
                "seconds": train_seconds,
                "lr": lr,
                "mosaic": round(cur_mosaic, 4),
                **{k: v / seen for k, v in sums_cpu.items()},
            }
            hit_stop_epoch = bool(args.stop_after_epoch > 0 and epoch >= args.stop_after_epoch)
            if args.no_early_every_val:
                early_val = epoch == 1
            else:
                early_val = (epoch == 1) if (args.weights or args.morph_from_small) else (epoch <= 10)
            if early_val or not augmenting or epoch % args.val_every == 0 or epoch == args.epochs or hit_stop_epoch:
                progress.update(
                    force=True, phase="validating", epoch=epoch, validation_processed=0, validation_total=len(val_loader.dataset)
                )
                validation_start = time.perf_counter()
                metrics = evaluate(
                    ema.model.deploy(fp16_grid=args.val_amp), val_loader, device, amp=args.val_amp,
                    mask_decoder="gpu", scorer=args.scorer, coco_backend=args.val_backend,
                    progress_callback=lambda done, total, phase: progress.update(
                        force=True, validation_processed=done, validation_total=total, validation_phase=phase
                    ),
                )
                row.update(metrics, validation_seconds=time.perf_counter() - validation_start)
                latest_mask_ap = metrics["mask_AP"]
                latest_box_ap = metrics["AP"]
                if metrics["mask_AP"] > best_ap:
                    best_ap = metrics["mask_AP"]
                    save("best", epoch, metrics, complete=True)
                if args.save_val_snapshots and (
                    args.eval_slow_every_val or not augmenting or epoch >= args.epochs - args.close_aug - 20
                ):
                    snap_dir = output / "snapshots"
                    snap_dir.mkdir(parents=True, exist_ok=True)
                    cfg_dict = asdict(model.config)
                    torch.save({"epoch": epoch, "config": cfg_dict, "ema": ema.model.state_dict()}, snap_dir / f"ema_ep{epoch}.pt")
                    if slow_ema is not None:
                        torch.save(
                            {"epoch": epoch, "config": cfg_dict, "ema": slow_ema.model.state_dict()},
                            snap_dir / f"slow_ema_ep{epoch}.pt",
                        )
                if slow_ema is not None and (
                    args.eval_slow_every_val or (not augmenting) or epoch % 20 == 0 or epoch == args.epochs
                ):
                    s_start = time.perf_counter()
                    slow_metrics = evaluate(
                        slow_ema.model.deploy(fp16_grid=args.val_amp), val_loader, device, amp=args.val_amp,
                        mask_decoder="gpu", scorer=args.scorer, coco_backend=args.val_backend,
                    )
                    row["slow_AP"] = slow_metrics["AP"]
                    row["slow_AP50"] = slow_metrics["AP50"]
                    row["slow_AP75"] = slow_metrics["AP75"]
                    row["slow_mask_AP"] = slow_metrics["mask_AP"]
                    row["slow_mask_AP50"] = slow_metrics["mask_AP50"]
                    row["slow_mask_AP75"] = slow_metrics["mask_AP75"]
                    row["slow_mask_AP_small"] = slow_metrics["mask_AP_small"]
                    row["slow_mask_AP_medium"] = slow_metrics["mask_AP_medium"]
                    row["slow_mask_AP_large"] = slow_metrics["mask_AP_large"]
                    row["slow_validation_seconds"] = time.perf_counter() - s_start
                    if slow_metrics["mask_AP"] > best_ap:
                        best_ap = slow_metrics["mask_AP"]
                        save("best", epoch, slow_metrics, complete=True, model_override=slow_ema.model)
                        save("best_slow_ema", epoch, slow_metrics, complete=True, model_override=slow_ema.model)
                progress.update(
                    latest_mask_ap=latest_mask_ap, latest_box_ap=latest_box_ap,
                    best_ap=best_ap, validation_epoch=epoch
                )
            save("last", epoch, row, complete=True)
            save_full_state(epoch, force_sync=hit_stop_epoch)
            if epoch == args.epochs:
                save("final", epoch, row, complete=True)
            v17_yaml = Path(args.data).parent / "dataset.yaml"
            run_v17_check = (
                (not args.steps)
                and v17_yaml.exists()
                and v17_yaml.resolve() != Path(args.data).resolve()
                and (not args.skip_per_epoch_val2017 or epoch == args.epochs)
            )
            if run_v17_check:
                try:
                    if "_v17_loader_cache" not in locals():
                        v17_cfg = load_data_config(str(v17_yaml))
                        _v17_ds_cache = CocoDataset(
                            str(v17_cfg["val"]["images"]), str(v17_cfg["val"]["annotations"]), size=args.size
                        )
                        _v17_loader_cache = DataLoader(
                            _v17_ds_cache,
                            batch_size=args.val_batch,
                            num_workers=min(4, max(0, args.workers)),
                            pin_memory=True,
                            persistent_workers=args.workers > 0,
                            collate_fn=collate,
                        )
                        _best_v17_seen = 0.0
                    t_v17 = time.perf_counter()
                    v17_final = evaluate(
                        ema.model.deploy(fp16_grid=args.val_amp),
                        _v17_loader_cache,
                        device,
                        amp=args.val_amp,
                        mask_decoder="gpu",
                        scorer=args.scorer,
                        coco_backend=args.val_backend,
                    )
                    row["val2017_mask_AP"] = v17_final["mask_AP"]
                    row["val2017_AP"] = v17_final["AP"]
                    row["val2017_mask_AP_small"] = v17_final.get("mask_AP_small", 0.0)
                    row["val2017_mask_AP_medium"] = v17_final.get("mask_AP_medium", 0.0)
                    row["val2017_mask_AP_large"] = v17_final.get("mask_AP_large", 0.0)
                    cur_v17_best_ap = v17_final["mask_AP"]
                    cur_v17_best_m = ema.model
                    if slow_ema is not None and (epoch == 1 or epoch == args.epochs):
                        v17_s = evaluate(
                            slow_ema.model.deploy(fp16_grid=args.val_amp),
                            _v17_loader_cache,
                            device,
                            amp=args.val_amp,
                            mask_decoder="gpu",
                            scorer=args.scorer,
                            coco_backend=args.val_backend,
                        )
                        row["val2017_slow_mask_AP"] = v17_s["mask_AP"]
                        row["val2017_slow_AP"] = v17_s["AP"]
                        if v17_s["mask_AP"] > cur_v17_best_ap:
                            cur_v17_best_ap = v17_s["mask_AP"]
                            cur_v17_best_m = slow_ema.model
                    if cur_v17_best_ap > _best_v17_seen:
                        _best_v17_seen = cur_v17_best_ap
                        save(
                            "best_val2017",
                            epoch,
                            {**row, "val2017_mask_AP": cur_v17_best_ap, "mask_AP": cur_v17_best_ap},
                            complete=True,
                            model_override=cur_v17_best_m,
                        )
                    if epoch == args.epochs:
                        best_v17_ap = cur_v17_best_ap
                        best_v17_model = cur_v17_best_m
                        best_v17_tag = "final_ema_or_slow"
                        if (output / "best.pt").exists():
                            m_b17, _ = load_next(str(output / "best.pt"), device="cpu")
                            v17_b = evaluate(
                                m_b17.deploy(fp16_grid=args.val_amp).to(device),
                                _v17_loader_cache,
                                device,
                                amp=args.val_amp,
                                mask_decoder="gpu",
                                scorer=args.scorer,
                                coco_backend=args.val_backend,
                            )
                            row["val2017_best_ckpt_mask_AP"] = v17_b["mask_AP"]
                            if v17_b["mask_AP"] >= best_v17_ap:
                                best_v17_ap = v17_b["mask_AP"]
                                best_v17_model = None
                                best_v17_tag = "best_unseen2k"
                            del m_b17
                        if (output / "best_val2017.pt").exists() and _best_v17_seen > best_v17_ap:
                            m_bv, _ = load_next(str(output / "best_val2017.pt"), device="cpu")
                            best_v17_ap = _best_v17_seen
                            best_v17_model = m_bv
                            best_v17_tag = "best_val2017"
                        row["val2017_stage_winner"] = best_v17_tag
                        if best_v17_model is not None:
                            save(
                                "best",
                                epoch,
                                {**row, "val2017_mask_AP": best_v17_ap, "mask_AP": best_v17_ap},
                                complete=True,
                                model_override=best_v17_model,
                            )
                    row["val2017_stage_check_seconds"] = round(time.perf_counter() - t_v17, 2)
                    v17_rec = {
                        "epoch": epoch,
                        "val2017_mask_AP": row["val2017_mask_AP"],
                        "val2017_AP": row["val2017_AP"],
                        "val2017_slow_mask_AP": row.get("val2017_slow_mask_AP"),
                        "mask_AP_small": row["val2017_mask_AP_small"],
                        "mask_AP_medium": row["val2017_mask_AP_medium"],
                        "mask_AP_large": row["val2017_mask_AP_large"],
                        "seconds": row["val2017_stage_check_seconds"],
                    }
                    with (output / "val2017_per_epoch.jsonl").open("a") as v17_stream:
                        v17_stream.write(json.dumps(v17_rec) + "\n")
                    print(
                        f"[val2017 ep={epoch}/{args.epochs}] mask_AP={row['val2017_mask_AP']:.6f} "
                        f"box_AP={row['val2017_AP']:.6f} ({row['val2017_stage_check_seconds']}s)",
                        flush=True,
                    )
                except Exception as v17_exc:
                    print(f"[warn] val2017 check skipped at ep {epoch}: {v17_exc}", flush=True)
            write_json(row, output / f"metrics-{epoch}.json")
            with (output / "history.jsonl").open("a") as stream:
                stream.write(json.dumps(row, allow_nan=False) + "\n")
            print(json.dumps(row), flush=True)
            progress.update(
                force=True, completed_epochs=epoch, latest_epoch=row, best_ap=best_ap,
                latest_mask_ap=latest_mask_ap, latest_box_ap=latest_box_ap,
                epoch_seconds=train_seconds, images_per_second=seen / train_seconds
            )
            if hit_stop_epoch:
                _wait_async_save()
                progress.update(force=True, phase="completed", stop_after_epoch=epoch, finished_at=datetime.now(timezone.utc).isoformat())
                print(f"Reached --stop-after-epoch={args.stop_after_epoch} cleanly at epoch {epoch} (step {step}).", flush=True)
                return
        _wait_async_save()
        progress.update(force=True, phase="completed", finished_at=datetime.now(timezone.utc).isoformat())
    except Exception as error:
        _wait_async_save()
        progress.update(force=True, phase="failed", error=repr(error))
        raise


if __name__ == "__main__":
    main()

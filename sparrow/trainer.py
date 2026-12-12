"""Unified, Task-Aware Training Engine for Sparrow (`task='detect'` & `task='segment'`).

Highlights:
  - Out-of-the-box support for NVIDIA CUDA (FP16/BF16 AMP), AMD ROCm, Apple Silicon MPS, and CPU.
  - Automatic white-box recipe selection:
      * `task='detect'`: Sharp TAL-BCE (`w_bg=1.0`, zero FP under-suppression), active 2-pass
        `DenoiseFunnel`, `post_geom_coef=True`, `1x5`/`5x1` strip RepDW scaffolds (0 inference cost),
        aspect-safe Mosaic clipping, and optional GT-Superior `Sparrow-L` Knowledge Distillation.
      * `task='segment'`: Boundary-aware ROI mask + prototype + Vernier + Solver `NextCriterion`.
  - Clean resize-proof `AdaptiveProgressBar` + `TrainingTable` + atomic `progress.json` & `results.csv`.
  - Graceful Ctrl+C interrupt handling (`interrupted.pt`), exact `resume=True`, and automatic export
    of both training (`best.pt`, `last.pt`) and fused deployment (`deployed.pt`) checkpoints.
"""

from __future__ import annotations

import copy
import csv
import math
import os
from pathlib import Path
import time
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .backends import AdaptiveInferenceEngine
from .data import collate, collate_fast, gpu_prepare_batch
from .datasets import SafeCocoDataset, resolve_dataset
from .evaluator import evaluate_split
from .hub import _safe_load_checkpoint, load_sparrow_model
from .local_assignment import PackedTargets, pack_targets
from .next_model import NextConfig, SparrowNext
from .next_training import NextCriterion, _get_assign_op, _get_branch_glue_ops, aligned_ciou
from .progress import ProgressWriter
from .ui import AdaptiveProgressBar, TrainingTable
from .utils import EMA, atomic_save, capture_rng, is_rocm_available, resolve_device, restore_rng, seed_everything, write_json


def _worker_init_1t(_wid: int) -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    try:
        torch.set_num_threads(1)
    except Exception:
        pass


@torch.no_grad()
def assign_tal_sharp_gk(prediction: dict, target: PackedTargets, topk: int = 10):
    """Exact Sharp Task-Aligned Assigner capping secondary anchor quality by raw IoU."""
    boxes, labels, batch = target.boxes, target.labels, target.batch
    device = prediction["boxes"].device
    g_cnt = len(boxes)
    count = prediction["boxes"].shape[1]
    b_sz = len(target.counts)
    score_fn = _get_assign_op(False)
    metric, overlap, inside = score_fn(
        boxes, labels, batch, prediction["boxes"], prediction["logits"], prediction["points"], prediction["strides"]
    )
    k_sel = min(topk, count)
    selected = metric.topk(k_sel, dim=1).indices
    eligible = inside.gather(1, selected)
    quality = overlap.gather(1, selected).masked_fill(~eligible, -1.0)
    cells = batch[:, None] * count + selected

    best = torch.full((b_sz * count,), -1.0, device=device, dtype=torch.float32)
    best.scatter_reduce_(0, cells.reshape(-1), quality.reshape(-1), reduce="amax", include_self=True)
    gt = torch.arange(g_cnt, device=device, dtype=torch.long)[:, None].expand_as(selected)
    owner = torch.full((b_sz * count,), g_cnt, device=device, dtype=torch.long)
    proposed = torch.where(eligible & (quality == best[cells]), gt, g_cnt)
    owner.scatter_reduce_(0, cells.reshape(-1), proposed.reshape(-1), reduce="amin", include_self=True)

    win_gk = eligible & (owner[cells] == gt)
    ib_gk = batch[:, None].expand_as(selected)
    pred_boxes_gk = prediction["boxes"][ib_gk, selected].float()
    _, raw_iou_gk = aligned_ciou(
        boxes.float()[:, None, :].expand_as(pred_boxes_gk).reshape(-1, 4),
        pred_boxes_gk.reshape(-1, 4),
    )
    raw_iou_gk = raw_iou_gk.view(g_cnt, k_sel).clamp(min=0.0, max=1.0)
    ov_gk = overlap.gather(1, selected).clamp(min=0.0, max=1.0)
    chosen_iou_gk = torch.where(win_gk, torch.maximum(raw_iou_gk, ov_gk), 0.0)
    best_iou_g = chosen_iou_gk.amax(dim=1, keepdim=True)

    chosen_metric_gk = metric.gather(1, selected)
    peak_g = chosen_metric_gk.masked_fill(~win_gk, -float("inf")).amax(dim=1, keepdim=True)
    has_win_g = win_gk.any(dim=1, keepdim=True)
    safe_m = torch.where(win_gk, chosen_metric_gk, 0.0)
    safe_peak = torch.where(has_win_g, peak_g, 0.0)

    win_f = win_gk.float()
    align_ratio_gk = (safe_m - safe_peak).clamp(min=-12.0, max=0.0).exp()
    eff_iou_gk = torch.minimum(best_iou_g, chosen_iou_gk * 1.15)
    cls_quality_gk = (align_ratio_gk * eff_iou_gk).clamp(min=0.0, max=1.0) * win_f
    mask_weight_gk = ((0.25 + 0.75 * align_ratio_gk) * best_iou_g.clamp(min=0.2)) * win_f
    return ib_gk, selected, win_gk, cls_quality_gk, mask_weight_gk


class DetectionTALCriterion(NextCriterion):
    """Sharp TAL-BCE (`w_bg=1.0`) + 2-Pass Vernier `DenoiseFunnel` + Optional GT-Superior Teacher KD."""

    def __init__(self, config: NextConfig, teacher_neck_channels: int | None = None, cls_gain: float = 0.75):
        super().__init__(
            config=config,
            resolution=32,
            use_checkpoint=False,
            edge_loss_weight=0.25,
            center_ortho=False,
            v2_vote_loss=True,
            mask_loss_weight=0.0,
            denoise_funnel_weight=0.25,
        )
        self.cls_gain = float(cls_gain)
        self.compile_kernels = False
        if teacher_neck_channels is not None:
            self.kd_neck_projs = nn.ModuleList(
                [nn.Conv2d(config.neck, int(teacher_neck_channels), 1, bias=False) for _ in range(3)]
            )
            for pr in self.kd_neck_projs:
                nn.init.orthogonal_(pr.weight.data.view(int(teacher_neck_channels), config.neck))
        else:
            self.kd_neck_projs = None

    def _branch_loss(
        self,
        prediction: dict,
        prototypes: torch.Tensor,
        packed: PackedTargets,
        topk: int,
        teacher_boxes: torch.Tensor | None = None,
    ):
        logits = prediction["logits"].float()
        g_cnt = len(packed.boxes)
        zero = (
            prediction["boxes"][:1, :1].float().sum() * 0.0
            + prototypes[:1, :1, :1, :1].float().sum() * 0.0
            + prediction["coefficients"][:1, :1].float().sum() * 0.0
            + prediction["dfl"][:1, :1].float().sum() * 0.0
        )
        if g_cnt == 0:
            cls_bg = F.binary_cross_entropy_with_logits(logits, torch.zeros_like(logits), reduction="sum") / float(
                max(1, logits.shape[0])
            )
            return cls_bg, zero, {"empty": True, "zero": zero}

        ib_gk, sel_gk, win_gk, cls_q_gk, mask_w_gk = assign_tal_sharp_gk(prediction, packed, topk=topk)
        k_sel = sel_gk.shape[1]
        reg_core_fn, vernier_core_fn, vote_core_fn = _get_branch_glue_ops(False)

        boxes_gt_f = packed.boxes.float()
        pred_boxes_gk = prediction["boxes"][ib_gk, sel_gk].float()
        anchor_pts_gk = prediction["points"][sel_gk]
        anchor_strides_gk = prediction["strides"][sel_gk]
        b_scale_det = prediction["box_scale"].detach()
        dfl_pred_gk = prediction["dfl"][ib_gk, sel_gk].float().view(g_cnt, k_sel, 4, self.config.reg_max)

        reg_base, reg_w_gk, scale_ref, mw_gk, _, normalizer, _, _, win_f = reg_core_fn(
            boxes_gt_f,
            pred_boxes_gk,
            dfl_pred_gk,
            anchor_pts_gk,
            anchor_strides_gk,
            b_scale_det,
            cls_q_gk,
            mask_w_gk,
            win_gk,
            self.edge_loss_weight,
            self.config.reg_max,
        )
        regression = reg_base + zero

        vernier_mid_gk = None
        vernier_valid_gk = None
        if "vernier_slot" in prediction and prediction["vernier_dfl"].shape[1] > 0:
            v_slot = prediction["vernier_slot"][ib_gk, sel_gk].long()
            sl_safe = v_slot.clamp(min=0)
            v_dfl = prediction["vernier_dfl"][ib_gk, sl_safe].float()
            v_ref = prediction["vernier_ref"][ib_gk, sl_safe].float()
            v_stp = prediction["vernier_step"][ib_gk, sl_safe].float()
            mid_b = prediction["vernier_mid_boxes"][ib_gk, sl_safe].float() if "vernier_mid_boxes" in prediction else None
            vernier_mid_gk = mid_b
            v_add, vernier_valid_gk = vernier_core_fn(
                boxes_gt_f,
                v_slot,
                reg_w_gk,
                v_dfl,
                v_ref,
                v_stp,
                mid_b,
                scale_ref,
                normalizer,
                self.edge_loss_weight,
                int(v_dfl.shape[-1]),
            )
            regression = regression + v_add

        coef_gk = prediction["coefficients"][ib_gk, sel_gk].float() * win_f.unsqueeze(-1)
        if topk == 10:
            pos_logits_gk = logits[ib_gk, sel_gk, packed.labels[:, None]].detach()
            regression, _, _, _ = vote_core_fn(
                pos_logits_gk,
                win_gk,
                pred_boxes_gk,
                boxes_gt_f,
                coef_gk,
                reg_w_gk.detach(),
                mw_gk.detach(),
                normalizer,
                regression,
                False,
                True,
            )

        if topk == 10 and teacher_boxes is not None and bool(win_gk.any()):
            t_boxes_gk = teacher_boxes[ib_gk, sel_gk].detach().float()
            gt_exp = boxes_gt_f[:, None, :].expand_as(pred_boxes_gk)
            _, iou_t = aligned_ciou(gt_exp[win_gk], t_boxes_gk[win_gk])
            _, iou_s = aligned_ciou(gt_exp[win_gk], pred_boxes_gk[win_gk].detach())
            sup_mask = iou_t > (iou_s + 0.02)
            if bool(sup_mask.any()):
                ciou_st, _ = aligned_ciou(pred_boxes_gk[win_gk][sup_mask], t_boxes_gk[win_gk][sup_mask])
                w_sup = (iou_t[sup_mask] - iou_s[sup_mask]).detach()
                regression = regression + 0.40 * ((1.0 - ciou_st) * w_sup).sum() / w_sup.sum().clamp(min=1.0)

        count, n_cls = logits.shape[1], logits.shape[2]
        pos_flat_idx = (ib_gk * count + sel_gk) * n_cls + packed.labels[:, None]
        target_scores = torch.zeros_like(logits)
        if bool(win_gk.any()):
            target_scores.view(-1).index_put_((pos_flat_idx[win_gk],), cls_q_gk[win_gk])
        cls_loss = F.binary_cross_entropy_with_logits(logits, target_scores, reduction="sum") / normalizer

        return cls_loss, regression, {
            "empty": False,
            "zero": zero,
            "ib_gk": ib_gk,
            "sel_gk": sel_gk,
            "win_gk": win_gk,
            "win_f": win_f,
            "cls_q_gk": cls_q_gk,
            "normalizer": normalizer,
            "pred_boxes_gk": pred_boxes_gk,
            "anchor_strides_gk": anchor_strides_gk,
            "vernier_mid_gk": vernier_mid_gk,
            "vernier_valid_gk": vernier_valid_gk,
        }

    def forward(
        self,
        output: dict,
        targets: list,
        *,
        step_idx: int = 1,
        aux_weight: float = 0.25,
        denoise_scale: float = 1.0,
        teacher_out: dict | None = None,
    ):
        device = output["one"]["boxes"].device
        pre_packed = targets[0].get("_packed_batch") if targets else None
        if pre_packed is not None:
            packed = PackedTargets(
                boxes=pre_packed["boxes"].to(device=device, dtype=torch.float32, non_blocking=True),
                labels=pre_packed["labels"].to(device=device, non_blocking=True),
                batch=pre_packed["batch"].to(device=device, non_blocking=True),
                counts=pre_packed["counts"],
                scores=None,
            )
        else:
            packed = pack_targets(targets, device)

        prototypes = output["prototypes"]
        t_boxes = teacher_out["boxes"] if teacher_out is not None else None
        cls_1, reg_1, b1 = self._branch_loss(output["one"], prototypes, packed, topk=10, teacher_boxes=t_boxes)
        total = self.cls_gain * cls_1 + reg_1

        if "many" in output and aux_weight > 0.0:
            cls_2, reg_2, _ = self._branch_loss(output["many"], prototypes.detach(), packed, topk=13, teacher_boxes=None)
            total = total + aux_weight * (self.cls_gain * cls_2 + reg_2)

        s_feats = output.get("neck_features")
        if self.kd_neck_projs is not None and teacher_out is not None and s_feats is not None and "feats" in teacher_out:
            feat_l = []
            for pr, sf, tf in zip(self.kd_neck_projs, s_feats, teacher_out["feats"]):
                pf_n = F.normalize(pr(sf.float()), dim=1, eps=1e-6)
                tf_n = F.normalize(tf.detach().float(), dim=1, eps=1e-6)
                feat_l.append((1.0 - (pf_n * tf_n).sum(dim=1)).mean())
            total = total + 0.25 * (sum(feat_l) / 3.0)

        denoise_fn = output["one"].pop("_denoise_fn", None) if isinstance(output.get("one"), dict) else None
        if "many" in output and isinstance(output["many"], dict):
            output["many"].pop("_denoise_fn", None)

        if (
            self.denoise_funnel_weight > 0.0
            and denoise_scale > 0.0
            and (step_idx % 2 == 0)
            and denoise_fn is not None
            and len(packed.boxes) > 0
            and not b1.get("empty", False)
        ):
            syn_gate = torch.ones((len(packed.boxes), 1), device=device, dtype=torch.float32)
            dn_loss = self._compute_denoise_funnel_loss(denoise_fn, packed, b1, syn_gate, None, None, None, None)
            total = total + (2.0 * self.denoise_funnel_weight * float(denoise_scale)) * dn_loss

        return total, {
            "loss": float(total.detach().item()),
            "classification": float((self.cls_gain * cls_1).detach().item()),
            "regression": float(reg_1.detach().item()),
        }


def build_optimizer_param_groups(model: nn.Module, extra_modules: list[nn.Module], lr: float, weight_decay: float):
    decay, no_decay = [], []
    seen: set[int] = set()
    for mod in [model, *extra_modules]:
        for name, p in mod.named_parameters():
            if not p.requires_grad or id(p) in seen:
                continue
            seen.add(id(p))
            if p.ndim <= 1 or name.endswith(".bias") or "norm" in name.lower() or "bn" in name.lower() or "scale" in name.lower():
                no_decay.append(p)
            else:
                decay.append(p)
    return [
        {"params": decay, "lr": lr, "weight_decay": weight_decay},
        {"params": no_decay, "lr": lr, "weight_decay": 0.0},
    ]


def filter_min_boxes_packed_(targets: list[dict], min_px: float = 2.0) -> None:
    pre = targets[0].get("_packed_batch") if targets else None
    if pre is not None and len(pre["boxes"]) > 0:
        bx = pre["boxes"]
        keep = ((bx[:, 2] - bx[:, 0]) >= min_px) & ((bx[:, 3] - bx[:, 1]) >= min_px)
        if not bool(keep.all()):
            pre["boxes"] = bx[keep]
            pre["labels"] = pre["labels"][keep.to(pre["labels"].device)]
            pre["batch"] = pre["batch"][keep.to(pre["batch"].device)]
            b_sz = len(pre["counts"])
            bc = torch.bincount(pre["batch"].cpu(), minlength=b_sz)
            pre["counts"] = bc.tolist()


def run_training(
    *,
    model_or_path: str | Path = "sparrow",
    data: str | Path,
    task: str = "auto",
    output_dir: str | Path = "runs/train/exp",
    epochs: int = 30,
    imgsz: int = 640,
    batch: int = 16,
    accumulate: int = 1,
    lr: float | None = None,
    weight_decay: float = 0.02,
    warmup_epochs: float = 2.0,
    close_mosaic: int | None = None,
    mosaic: float = 0.85,
    multiscale: bool = False,
    pretrained: bool = True,
    teacher: str | Path | None = None,
    device: str | torch.device = "auto",
    workers: int | None = None,
    val_every: int = 2,
    seed: int = 42,
    amp: bool = True,
    compile_model: bool = False,
    cache: str | bool = "auto",
    resume: str | Path | bool = False,
    limit_train: int | None = None,
    limit_val: int | None = None,
    quiet: bool = False,
) -> dict[str, Any]:
    """Execute end-to-end training & validation for `Sparrow` on any supported dataset."""
    seed_everything(seed)
    dev = resolve_device(device)
    if dev.type == "cuda":
        try:
            torch.set_float32_matmul_precision("high")
            if not multiscale:
                torch.backends.cudnn.benchmark = True
        except Exception:
            pass
    out_dir = Path(output_dir).expanduser().resolve()
    weights_dir = out_dir / "weights"
    weights_dir.mkdir(parents=True, exist_ok=True)

    ds = resolve_dataset(data)
    if "train" not in ds.splits:
        raise ValueError(
            f"Dataset '{ds.name}' has no 'train' split (found: {list(ds.splits.keys())}). "
            "Run `sparrow data split source=<path>` first!"
        )
    has_val = "val" in ds.splits
    eff_task = ("segment" if ds.has_masks else "detect") if task.strip().lower() == "auto" else task.strip().lower()
    is_detect = eff_task in ("detect", "detection", "bbox", "box")

    if resume:
        res_path = Path(resume) if isinstance(resume, (str, Path)) else (weights_dir / "last_state.pt")
        if not res_path.is_file():
            raise FileNotFoundError(f"Resume state file not found: {res_path}")
        model, meta = load_sparrow_model(
            res_path,
            num_classes=len(ds.class_names),
            class_names=ds.class_names,
            task="detect" if is_detect else "segment",
            pretrained=True,
            device=dev,
            quiet=quiet,
        )
    else:
        model, meta = load_sparrow_model(
            model_or_path,
            num_classes=len(ds.class_names),
            class_names=ds.class_names,
            task="detect" if is_detect else "segment",
            pretrained=pretrained,
            device=dev,
            quiet=quiet,
        )

    assert isinstance(model, SparrowNext)
    if is_detect:
        model.head.enable_denoise_funnel = True

    # Optional Teacher setup for GT-Superior Knowledge Distillation
    teacher_model: SparrowNext | None = None
    teacher_neck_ch: int | None = None
    if teacher is not None:
        tm, _ = load_sparrow_model(teacher, pretrained=True, device=dev, quiet=quiet)
        if isinstance(tm, SparrowNext):
            tm.eval().requires_grad_(False)
            teacher_model = tm
            teacher_neck_ch = int(tm.config.neck)

    # Smart default LR scaling with effective batch & scratch vs fine-tuning
    eff_batch = max(1, int(batch) * int(accumulate))
    if lr is None:
        base_lr = 8e-4 if meta["transferred_tensors"] > 0 else 2.0e-3
        lr = base_lr * min(2.0, max(0.25, eff_batch / 32.0))

    if close_mosaic is None:
        close_mosaic = min(8, max(2, int(round(epochs * 0.22)))) if epochs >= 6 else 0

    if workers is None:
        workers = 0 if os.name == "nt" else min(8, max(2, (os.cpu_count() or 4) // 2))

    train_spec = ds.splits["train"]
    init_mosaic = mosaic if epochs > close_mosaic else 0.0
    if is_detect:
        train_data = SafeCocoDataset(
            images=train_spec.images_dir,
            annotations=train_spec.annotations_json,
            size=imgsz,
            augment=True,
            mosaic=init_mosaic,
            scale_jitter=0.40 if init_mosaic > 0.0 else 0.15,
            mosaic_scale=0.50 if init_mosaic > 0.0 else 0.0,
            mosaic_center="zoom",
            with_masks=False,
            gpu_photo=(dev.type == "cuda"),
            limit=limit_train,
            seed=seed,
            cache=cache,
        )
    else:
        train_data = SafeCocoDataset(
            images=train_spec.images_dir,
            annotations=train_spec.annotations_json,
            size=imgsz,
            augment=True,
            mosaic=init_mosaic,
            scale_jitter=0.40 if init_mosaic > 0.0 else 0.15,
            mosaic_scale=0.50 if init_mosaic > 0.0 else 0.0,
            mosaic_center="zoom",
            copy_paste=0.20 if init_mosaic > 0.0 else 0.0,
            with_masks=True,
            mask_roi_resolution=64,
            mask_roi_pad=0.075,
            pointrend_points=256,
            vector_polygons=True,
            compact_semantic=True,
            gpu_photo=(dev.type == "cuda"),
            limit=limit_train,
            seed=seed,
            cache=cache,
        )

    gen = torch.Generator()
    gen.manual_seed(seed)
    use_fast_collate = dev.type == "cuda"
    loader = DataLoader(
        train_data,
        batch_size=batch,
        shuffle=True,
        num_workers=workers,
        pin_memory=(dev.type == "cuda"),
        persistent_workers=(workers > 0),
        worker_init_fn=_worker_init_1t if workers > 0 else None,
        collate_fn=collate_fast if use_fast_collate else collate,
        generator=gen,
        drop_last=(len(train_data) > batch * 2),
    )

    extra_mods: list[nn.Module] = []
    if is_detect:
        criterion: nn.Module = DetectionTALCriterion(model.config, teacher_neck_channels=teacher_neck_ch).to(dev)
        if getattr(criterion, "kd_neck_projs", None) is not None:
            extra_mods.append(criterion.kd_neck_projs)
    else:
        criterion = NextCriterion(
            model.config,
            resolution=64,
            use_checkpoint=False,
            edge_loss_weight=1.5,
            mask_roi_pad=0.075,
            center_ortho=True,
            v2_clean_cal=True,
            clean_proto_cal=True,
            pointrend_weight=0.20,
            logdet_ortho=0.015,
            solver_mid_weight=0.15,
            mask_loss_weight=2.0,
        ).to(dev)
        criterion.compile_kernels = bool(compile_model)
        criterion.compile_branch_glue = bool(compile_model)

    optimizer = torch.optim.AdamW(
        build_optimizer_param_groups(model, extra_mods, lr=lr, weight_decay=weight_decay),
        lr=lr,
        betas=(0.9, 0.999),
        fused=(dev.type == "cuda" and not is_rocm_available()),
    )
    est_total_steps = max(1, epochs * len(loader))
    ema_tau = min(2000.0, max(40.0, float(est_total_steps) * 0.15))
    ema_decay = 0.9998 if len(loader) >= 500 else (0.9985 if len(loader) >= 100 else 0.994)
    ema = EMA(model, decay=ema_decay, tau=ema_tau)

    use_amp = bool(amp and dev.type == "cuda")
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    if compile_model and dev.type == "cuda" and not is_rocm_available() and hasattr(model, "compile_fast"):
        try:
            model.compile_fast(dynamic=multiscale)
        except Exception:
            pass

    start_epoch = 1
    best_fitness = -1.0
    best_metrics: dict[str, Any] = {}
    history: list[dict[str, Any]] = []

    if resume:
        res_path = Path(resume) if isinstance(resume, (str, Path)) else (weights_dir / "last_state.pt")
        st_ck = _safe_load_checkpoint(res_path)
        if "optimizer" in st_ck:
            optimizer.load_state_dict(st_ck["optimizer"])
        if "ema" in st_ck:
            ema.model.load_state_dict(st_ck["ema"], strict=False)
            ema.updates = int(st_ck.get("ema_updates", 0))
        if "rng" in st_ck:
            restore_rng(st_ck["rng"], gen)
        start_epoch = int(st_ck.get("epoch", 0)) + 1
        best_fitness = float(st_ck.get("best_fitness", -1.0))
        history = list(st_ck.get("history", []))

    n_params_m = sum(p.numel() for p in model.parameters()) / 1e6
    dev_label = torch.cuda.get_device_name(dev) if dev.type == "cuda" else str(dev).upper()
    table = TrainingTable(quiet=quiet)
    dot = "•" if table.unicode else "|"
    table.print_banner(
        f"Sparrow Training {dot} task={eff_task} {dot} model={meta['preset']} ({n_params_m:.2f}M train params) {dot} device={dev_label}",
        f"Dataset: {ds.name} (train={len(train_data)} imgs"
        + (f", val={ds.splits['val'].num_images} imgs" if has_val else "")
        + f", {len(ds.class_names)} classes) {dot} Output: {out_dir}",
    )

    prog_writer = ProgressWriter(out_dir)
    csv_path = out_dir / "results.csv"
    total_steps = max(1, epochs * len(loader))
    warmup_steps = int(round(warmup_epochs * len(loader)))
    ms_choices = [576, 608, 640, 672, 704, 768] if imgsz == 640 else [imgsz - 64, imgsz, imgsz + 64]

    def _save_bundle(tag_path: Path, ep: int, is_full_state: bool = False) -> None:
        payload: dict[str, Any] = {
            "format": "sparrow-next-v1",
            "epoch": ep,
            "task": "detect" if is_detect else "segment",
            "config": model.config_dict(),
            "model": model.state_dict(),
            "ema": ema.model.state_dict(),
            "class_names": ds.class_names,
            "category_ids": ds.category_ids,
            "best_fitness": best_fitness,
        }
        if is_full_state:
            payload["optimizer"] = optimizer.state_dict()
            payload["ema_updates"] = ema.updates
            payload["rng"] = capture_rng(gen)
            payload["history"] = history
        atomic_save(payload, tag_path)

    global_step = (start_epoch - 1) * len(loader)
    try:
        for epoch in range(start_epoch, epochs + 1):
            t_ep = time.perf_counter()
            model.train()

            # Close Mosaic cleanly in the final settlement epochs
            in_settle = close_mosaic > 0 and epoch > (epochs - close_mosaic)
            cur_mosaic = 0.0 if in_settle else mosaic
            train_data._shared_state[0] = float(epoch)
            train_data._shared_state[1] = float(cur_mosaic)
            if in_settle:
                train_data._shared_state[2] = 0.12  # gentler scale jitter during settle
                train_data._shared_state[3] = 0.0   # disable mosaic zoom
                train_data._shared_state[4] = 0.0   # disable copy-paste
                train_data._shared_state[5] = 0.30  # gentler photometric shift

            pbar = AdaptiveProgressBar(len(loader), prefix=f"Ep {epoch:2d}/{epochs}", quiet=quiet)
            sum_loss, sum_cls, sum_box, n_batches = 0.0, 0.0, 0.0, 0
            optimizer.zero_grad(set_to_none=True)

            for b_idx, (images, targets) in enumerate(loader, start=1):
                global_step += 1
                # Warmup + cosine LR schedule
                if global_step <= warmup_steps and warmup_steps > 0:
                    cur_lr = lr * (global_step / float(warmup_steps))
                else:
                    prog = (global_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
                    cur_lr = lr * (0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))
                for pg in optimizer.param_groups:
                    pg["lr"] = cur_lr

                side = imgsz
                if multiscale and is_detect and not in_settle and (b_idx % 8 == 0):
                    side = ms_choices[(epoch * 13 + b_idx) % len(ms_choices)]

                if dev.type == "cuda" and use_fast_collate:
                    imgs_dev, targets = gpu_prepare_batch(images, targets, dev, side=side)
                    if is_detect:
                        filter_min_boxes_packed_(targets, min_px=2.0)
                else:
                    imgs_dev = images.to(device=dev, dtype=torch.float32)
                    if side != imgs_dev.shape[-1]:
                        factor = float(side) / float(imgs_dev.shape[-1])
                        imgs_dev = F.interpolate(imgs_dev, size=(side, side), mode="bilinear", align_corners=False)
                        for t in targets:
                            if "boxes" in t:
                                t["boxes"] = t["boxes"] * factor
                            t["input_size"] = side

                teacher_out = None
                if teacher_model is not None and is_detect:
                    with torch.no_grad():
                        if use_amp:
                            with torch.autocast("cuda", dtype=amp_dtype):
                                t_raw = teacher_model(imgs_dev)
                        else:
                            t_raw = teacher_model(imgs_dev)
                        teacher_out = {
                            "boxes": t_raw["one"]["boxes"].detach(),
                            "feats": [f.detach() for f in t_raw.get("neck_features", ())],
                        }

                if use_amp:
                    with torch.autocast("cuda", dtype=amp_dtype):
                        out = model(imgs_dev)
                else:
                    out = model(imgs_dev)
                if is_detect:
                    loss, terms = criterion(out, targets, step_idx=global_step, teacher_out=teacher_out)
                else:
                    loss, terms = criterion(out, targets)

                scaled_loss = loss / float(accumulate)
                if scaler.is_enabled():
                    scaler.scale(scaled_loss).backward()
                else:
                    scaled_loss.backward()

                if (b_idx % accumulate == 0) or (b_idx == len(loader)):
                    if scaler.is_enabled():
                        scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(),
                        max_norm=10.0,
                        foreach=(dev.type == "cuda"),
                    )
                    if scaler.is_enabled():
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    ema.update(model)

                l_v = float(terms.get("loss", loss.detach().item()))
                c_v = float(terms.get("classification", 0.0))
                r_v = float(terms.get("regression", 0.0))
                sum_loss += l_v
                sum_cls += c_v
                sum_box += r_v
                n_batches += 1

                pbar_kv: dict[str, str | float] = {
                    "loss": sum_loss / n_batches,
                    "cls": sum_cls / n_batches,
                    "box": sum_box / n_batches,
                }
                if dev.type == "cuda":
                    vram_g = torch.cuda.max_memory_allocated(dev) / (1024 ** 3)
                    pbar_kv["VRAM"] = f"{vram_g:.1f}G"
                pbar.update(b_idx, pbar_kv)
                prog_writer.update(
                    epoch=epoch,
                    total_epochs=epochs,
                    batch=b_idx,
                    total_batches=len(loader),
                    loss=round(sum_loss / n_batches, 4),
                    lr=cur_lr,
                )

            pbar.close()
            ep_sec = time.perf_counter() - t_ep
            avg_loss = sum_loss / max(1, n_batches)
            avg_cls = sum_cls / max(1, n_batches)
            avg_box = sum_box / max(1, n_batches)

            val_m50, val_m95, val_f1 = None, None, None
            mask_note = ""
            is_best = False
            run_val_now = has_val and ((epoch % max(1, val_every) == 0) or (epoch == epochs) or in_settle)
            if run_val_now:
                val_eng = AdaptiveInferenceEngine(ema.model, device=dev, fp16=(dev.type == "cuda"), default_size=imgsz)
                val_res = evaluate_split(
                    val_eng,
                    data,
                    split="val",
                    imgsz=imgsz,
                    mode="standard",
                    protocol="auto",
                    task="detect" if is_detect else "segment",
                    limit=limit_val,
                    quiet=True,
                )
                val_m50 = float(val_res["mAP50"])
                val_m95 = float(val_res["mAP50_95"])
                val_f1 = float(val_res["F1_50"])
                box_fit = 0.25 * val_m50 + 0.75 * val_m95
                if not is_detect and "mask_mAP50_95" in val_res:
                    m_s50 = float(val_res["mask_mAP50"])
                    m_s95 = float(val_res["mask_mAP50_95"])
                    fitness = 0.5 * box_fit + 0.5 * (0.25 * m_s50 + 0.75 * m_s95)
                    mask_note = f"maskAP={m_s95:.1f}%"
                else:
                    fitness = box_fit
                if fitness >= best_fitness:
                    best_fitness = fitness
                    best_metrics = val_res
                    is_best = True
                    _save_bundle(weights_dir / "best.pt", epoch, is_full_state=False)

            note_parts = [p for p in (mask_note, "clean-settle" if in_settle and not is_best else "") if p]
            note = " ".join(note_parts)
            table.print_epoch(
                epoch, epochs, ep_sec, cur_lr, avg_loss, avg_cls, avg_box,
                map50=val_m50, map50_95=val_m95, f1_50=val_f1, is_best=is_best, note=note,
            )

            row_rec = {
                "epoch": epoch,
                "time_s": round(ep_sec, 2),
                "lr": round(cur_lr, 7),
                "loss": round(avg_loss, 4),
                "cls_loss": round(avg_cls, 4),
                "box_loss": round(avg_box, 4),
                "val_mAP50": val_m50,
                "val_mAP50_95": val_m95,
                "val_F1_50": val_f1,
            }
            history.append(row_rec)
            _save_bundle(weights_dir / "last.pt", epoch, is_full_state=False)
            _save_bundle(weights_dir / "last_state.pt", epoch, is_full_state=True)

            write_hdr = not csv_path.exists()
            with csv_path.open("a", newline="", encoding="utf-8") as cf:
                writer = csv.DictWriter(cf, fieldnames=list(row_rec.keys()))
                if write_hdr:
                    writer.writeheader()
                writer.writerow(row_rec)

            prog_writer.update(force=True, epoch=epoch, status="running", last_metrics=row_rec)

    except KeyboardInterrupt:
        _save_bundle(weights_dir / "interrupted.pt", max(start_epoch, len(history)), is_full_state=True)
        if not quiet:
            print(f"\nTraining interrupted cleanly. Saved resumable state -> {weights_dir / 'interrupted.pt'}")
        raise

    # Export fused zero-overhead `deployed.pt` from best EMA checkpoint
    best_pt = weights_dir / "best.pt"
    src_for_deploy = ema.model
    if best_pt.is_file():
        best_ck = _safe_load_checkpoint(best_pt)
        src_for_deploy = copy.deepcopy(ema.model).cpu()
        src_for_deploy.load_state_dict(best_ck["ema"], strict=False)

    dep_clean = copy.deepcopy(src_for_deploy).cpu().float().eval()
    if hasattr(dep_clean, "canonicalize_scaffolds"):
        dep_clean.canonicalize_scaffolds()
    deployed = dep_clean.deploy(default_size=imgsz).eval()
    atomic_save(
        {
            "format": "sparrow-deployed-v1",
            "task": "detect" if is_detect else "segment",
            "config": dep_clean.config_dict(),
            "state_dict": deployed.state_dict(),
            "deployed_params": sum(p.numel() for p in deployed.parameters()),
            "class_names": ds.class_names,
            "category_ids": ds.category_ids,
        },
        weights_dir / "deployed.pt",
    )

    summary = {
        "output_dir": str(out_dir),
        "best_pt": str(weights_dir / ("best.pt" if best_pt.is_file() else "last.pt")),
        "last_pt": str(weights_dir / "last.pt"),
        "deployed_pt": str(weights_dir / "deployed.pt"),
        "epochs_completed": len(history),
        "best_metrics": best_metrics,
        "history": history,
    }
    write_json(summary, out_dir / "summary.json")
    prog_writer.update(force=True, status="completed", best_metrics=best_metrics)
    return summary

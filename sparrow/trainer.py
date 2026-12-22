"""Unified, Task-Aware Training Engine for Sparrow (`task='detect'` & `task='segment'`).

Highlights:
  - Out-of-the-box support for NVIDIA CUDA (FP16/BF16 AMP), AMD ROCm, Apple Silicon MPS, and CPU.
  - Automatic white-box recipe selection:
      * `task='detect'`: Sharp TAL-BCE (`w_bg=1.0`, zero FP under-suppression), active 2-pass
        `DenoiseFunnel`, `post_geom_coef=True`, `1x5`/`5x1` strip RepDW scaffolds (0 inference cost),
        aspect-safe Mosaic clipping, and optional GT-Superior `Sparrow-L` Knowledge Distillation.
      * `task='segment'`: Boundary-aware ROI mask + prototype + Vernier + Solver `NextCriterion`.
  - Clean resize-proof `AdaptiveProgressBar` + `TrainingTable` + atomic `progress.json` & `results.csv`.
  - Resumable epoch checkpoints on Ctrl+C and automatic export
    of both training (`best.pt`, `last.pt`) and fused deployment (`deployed.pt`) checkpoints.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import copy
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import time
from typing import Any, Callable
import warnings

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, RandomSampler

from . import __version__
from .backends import AdaptiveInferenceEngine, align_imgsz
from .data import collate, collate_fast, gpu_prepare_batch
from .datasets import SafeCocoDataset, resolve_dataset
from .evaluator import evaluate_split
from .hub import _safe_load_checkpoint, load_sparrow_model
from .local_assignment import PackedTargets, pack_targets
from .next_model import NextConfig, SparrowNext
from .next_training import NextCriterion, _aligned_iou_terms, _get_assign_op, _get_branch_glue_ops, aligned_ciou
from .progress import ProgressWriter
from .training_report import write_training_report
from .ui import AdaptiveProgressBar, TrainingTable
from .utils import (
    EMA, _atomic_replace, atomic_save, capture_rng, is_rocm_available,
    resolve_device, restore_rng, seed_everything, write_json,
)


def _training_batches(loader: DataLoader, device: torch.device):
    """Overlap one CPU batch with CUDA when DataLoader has no prefetch workers."""
    if device.type != "cuda" or loader.num_workers or len(loader) < 2:
        yield from loader
        return
    # A single producer advances the same sampler in order. Augmentation
    # randomness is local to each sample and the epoch ends before reshuffling.
    batches = iter(loader)
    # Pinned allocations should use the same GPU as the caller, including
    # when the caller trains on a non-default device.
    setup = torch.cuda.set_device if getattr(loader, "pin_memory", False) else None
    gpu_index = device.index
    if setup is not None and gpu_index is None:
        gpu_index = torch.cuda.current_device()
    with ThreadPoolExecutor(
        max_workers=1, thread_name_prefix="sparrow-loader", initializer=setup, initargs=(gpu_index,)
    ) as pool:
        # Exhaust the iterator even after a full final batch. RandomSampler
        # can advance its generator one last time before StopIteration.
        end = object()
        pending = pool.submit(next, batches, end)
        while (batch := pending.result()) is not end:
            pending = pool.submit(next, batches, end)
            yield batch


def _copy_checkpoint(source: Path, dest: Path) -> None:
    """Publish an independent copy without serializing the same tensors twice."""
    tmp = dest.with_suffix(dest.suffix + f".{os.getpid()}.tmp")
    try:
        shutil.copyfile(source, tmp)
        _atomic_replace(tmp, dest)
    finally:
        tmp.unlink(missing_ok=True)


def _checked_loss(value: float, epoch: int, batch: int) -> float:
    if not math.isfinite(value):
        raise FloatingPointError(
            f"Non-finite training loss at epoch {epoch}, batch {batch}. Check the data and learning rate."
        )
    return value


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
    raw_iou_gk = _aligned_iou_terms(
        boxes.float()[:, None, :].expand_as(pred_boxes_gk).reshape(-1, 4),
        pred_boxes_gk.reshape(-1, 4),
    )[0]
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


def _detection_targets(logits, pos_flat_idx, win_gk, cls_q_gk):
    # Each anchor has at most one owner. Zero-valued losing matches cannot
    # overwrite it, even for overlapping objects of the same class. Fixed-size
    # indices avoid CUDA synchronizations for any() and nonzero().
    scores = torch.zeros_like(logits)
    scores.view(-1).scatter_reduce_(
        0, pos_flat_idx.reshape(-1), cls_q_gk.masked_fill(~win_gk, 0).reshape(-1), reduce="amax"
    )
    return scores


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

        if topk == 10:
            coef_gk = prediction["coefficients"][ib_gk, sel_gk].float() * win_f.unsqueeze(-1)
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
            iou_t = _aligned_iou_terms(gt_exp[win_gk], t_boxes_gk[win_gk])[0]
            iou_s = _aligned_iou_terms(gt_exp[win_gk], pred_boxes_gk[win_gk].detach())[0]
            sup_mask = iou_t > (iou_s + 0.02)
            if bool(sup_mask.any()):
                ciou_st, _ = aligned_ciou(pred_boxes_gk[win_gk][sup_mask], t_boxes_gk[win_gk][sup_mask])
                w_sup = (iou_t[sup_mask] - iou_s[sup_mask]).detach()
                regression = regression + 0.40 * ((1.0 - ciou_st) * w_sup).sum() / w_sup.sum().clamp(min=1.0)

        count, n_cls = logits.shape[1], logits.shape[2]
        pos_flat_idx = (ib_gk * count + sel_gk) * n_cls + packed.labels[:, None]
        target_scores = _detection_targets(logits, pos_flat_idx, win_gk, cls_q_gk)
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
        sync_terms: bool = True,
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

        terms = {
            "loss": total.detach(),
            "classification": (self.cls_gain * cls_1).detach(),
            "regression": reg_1.detach(),
        }
        if sync_terms:
            return total, dict(zip(terms, torch.stack(list(terms.values())).cpu().tolist()))
        return total, terms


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


def _digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _run_location(output_dir: str | Path, resume: str | Path | bool) -> tuple[Path, Path | None]:
    """Keep new runs separate and resolve a full checkpoint before changing any files."""
    root = Path(output_dir).expanduser().resolve()
    if resume:
        if isinstance(resume, (str, Path)):
            state = Path(resume).expanduser().resolve()
            if state.parent.name == "weights" and Path(output_dir) == Path("runs/train/exp"):
                root = state.parent.parent
        else:
            state = root / "weights" / "last_state.pt"
        if not state.is_file():
            raise FileNotFoundError(f"Resume state file not found: {state}")
        return root, state
    out = root
    index = 1
    while any((out / item).exists() for item in ("weights", "run.json", "progress.json", "summary.json", "results.csv", "results.html", "dataset.html")):
        index += 1
        out = root.with_name(f"{root.name}{index}")
    return out, None


def _write_history(path: Path, history: list[dict[str, Any]]) -> None:
    # A resumed run can start from an older state or a CSV with the v1.0 columns.
    # Use the checkpoint's history as the source of truth.
    if not history:
        return
    temp = path.with_suffix(".csv.tmp")
    with temp.open("w", newline="", encoding="utf-8") as cf:
        writer = csv.DictWriter(cf, fieldnames=list(dict.fromkeys(k for row in history for k in row)))
        writer.writeheader()
        writer.writerows(history)
    temp.replace(path)


def _legacy_best_metrics(run: Path, history: list[dict[str, Any]], epoch: int) -> dict[str, Any]:
    """V1.0 stored the best mask metrics only in the completed run summary."""
    row = next((r for r in history if r["epoch"] == epoch), {})
    scores = {k[4:]: row[k] for k in ("val_mAP50", "val_mAP50_95", "val_F1_50") if row.get(k) is not None}
    try:
        summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return scores
    if not scores or not isinstance(summary, dict) or summary.get("history") != history:
        return scores
    best = summary.get("best_metrics")
    if not isinstance(best, dict) or any(best.get(k) != v for k, v in scores.items()):
        return scores
    for key in ("mask_mAP50", "mask_mAP50_95", "protocol"):
        if key in best:
            row["val_" + key] = best[key]
    return best


def run_training(
    *,
    model_or_path: str | Path = "sparrow",
    data: str | Path,
    task: str = "auto",
    output_dir: str | Path = "runs/train/exp",
    epochs: int | None = None,
    imgsz: int | None = None,
    batch: int | None = None,
    accumulate: int | None = None,
    lr: float | None = None,
    weight_decay: float = 0.02,
    warmup_epochs: float | None = None,
    close_mosaic: int | None = None,
    mosaic: float | None = None,
    multiscale: bool | None = None,
    pretrained: bool = True,
    teacher: str | Path | None = None,
    device: str | torch.device = "auto",
    workers: int | None = None,
    val_every: int | None = None,
    seed: int | None = None,
    amp: bool | None = None,
    compile_model: bool = False,
    cache: str | bool = "auto",
    resume: str | Path | bool = False,
    audit: str = "quick",
    previews: int = 6,
    limit_train: int | None = None,
    limit_val: int | None = None,
    quiet: bool = False,
    on_event: Callable[[dict], None] | None = None,
    dry_run: bool = False,
    _on_validation: Callable | None = None,
    _min_train_views: int = 0,
) -> dict[str, Any]:
    """Execute end-to-end training & validation for `Sparrow` on any supported dataset."""
    if audit not in ("quick", "deep", "off"):
        raise ValueError("audit must be 'quick', 'deep' or 'off'.")
    if type(previews) is not int or previews < 0:
        raise ValueError("previews must be a nonnegative integer.")
    out_dir, res_path = _run_location(output_dir, resume)
    weights_dir = out_dir / "weights"
    st_ck = _safe_load_checkpoint(res_path) if res_path else {}
    if res_path and not {"model", "optimizer", "ema", "epoch", "config"} <= st_ck.keys():
        raise ValueError("Resume requires weights/last_state.pt or interrupted.pt. Use best.pt to start a new fine-tune.")
    saved = st_ck.get("train_args", {})
    if res_path and not saved:
        warnings.warn("This older checkpoint lacks training settings. Supply the original training arguments when resuming.", stacklevel=2)
    amp = amp if amp is not None else saved.get("amp", True)
    epochs = epochs if epochs is not None else saved.get("epochs", 30)
    imgsz = imgsz if imgsz is not None else saved.get("imgsz", 640)
    batch = batch if batch is not None else saved.get("batch", 16)
    accumulate = accumulate if accumulate is not None else saved.get("accumulate", 1)
    warmup_epochs = warmup_epochs if warmup_epochs is not None else saved.get("warmup_epochs", 2.0)
    close_mosaic = close_mosaic if close_mosaic is not None else saved.get("close_mosaic")
    mosaic = mosaic if mosaic is not None else saved.get("mosaic", 0.85)
    multiscale = multiscale if multiscale is not None else saved.get("multiscale", False)
    val_every = val_every if val_every is not None else saved.get("val_every", 2)
    seed = seed if seed is not None else saved.get("seed", 42)
    limit_train = limit_train if limit_train is not None else saved.get("limit_train")
    limit_val = limit_val if limit_val is not None else saved.get("limit_val")
    lr = lr if lr is not None else saved.get("lr")
    if min(epochs, batch, imgsz, accumulate, val_every) < 1:
        raise ValueError("epochs, batch, imgsz, accumulate and val_every must all be positive.")
    if workers is not None and workers < 0:
        raise ValueError("workers must be non-negative.")
    if any(v is not None and v < 1 for v in (limit_train, limit_val)):
        raise ValueError("limit_train and limit_val must be positive when supplied.")
    if not 0 <= mosaic <= 1 or warmup_epochs < 0 or (close_mosaic is not None and close_mosaic < 0):
        raise ValueError("mosaic must be between 0 and 1 and warmup_epochs and close_mosaic must be non-negative.")
    if lr is not None and (lr <= 0 or not math.isfinite(lr)):
        raise ValueError("lr must be finite and positive.")
    if res_path and epochs <= int(st_ck["epoch"]):
        raise ValueError(f"Checkpoint has completed {st_ck['epoch']} epochs. Set epochs to a larger total to continue.")
    imgsz = int(align_imgsz(imgsz))
    if not dry_run:
        seed_everything(seed)
    dev = resolve_device(device)
    # Respect the caller's precision and cuDNN settings. Exhaustive algorithm
    # searches can dominate short runs and eat the first batch's memory budget.
    ds = resolve_dataset(data, _splits=("train", "val"))
    if "train" not in ds.splits:
        raise ValueError(
            f"Dataset '{ds.name}' has no 'train' split (found: {list(ds.splits.keys())}). "
            "Run `sparrow data split source=<path>` first!"
        )
    has_val = "val" in ds.splits
    val_images = min(limit_val or ds.splits["val"].num_images, ds.splits["val"].num_images) if has_val else 0
    train_spec = ds.splits["train"]
    eff_task = task.strip().lower()
    if eff_task == "auto":
        eff_task = st_ck.get("task") or ("segment" if train_spec.has_masks else "detect")
    if eff_task in ("detection", "bbox", "box"):
        eff_task = "detect"
    if eff_task not in ("detect", "segment"):
        raise ValueError("task must be auto, detect or segment.")
    is_detect = eff_task == "detect"
    if not train_spec.num_images or not ds.class_names:
        raise ValueError("The training split must contain images and at least one class.")
    if not is_detect and not train_spec.has_masks:
        raise ValueError("Segmentation needs masks in the training split. For box labels use task='detect'.")
    if not is_detect and (teacher is not None or multiscale):
        warnings.warn("teacher and multiscale only apply to detection training. Continuing without them.", stacklevel=2)
        teacher, multiscale = None, False

    if res_path:
        if st_ck.get("task") != eff_task or st_ck.get("class_names") != ds.class_names or st_ck.get("category_ids") != ds.category_ids:
            raise ValueError("Resume requires the original training task, class names and category IDs.")
        if saved and saved.get("teacher") != (str(teacher) if teacher else None):
            raise ValueError("Pass the same teacher used for the original training run.")
    if dry_run:
        from ._audit import inspect_dataset

        plan = dict(event="plan", device=str(dev), task=eff_task, imgsz=imgsz, batch=batch,
                    accumulate=accumulate, start_epoch=int(st_ck.get("epoch", 0)) + 1,
                    epochs=epochs, output_dir=str(out_dir), classes=ds.class_names,
                    train_images=min(train_spec.num_images, limit_train or train_spec.num_images),
                    val_images=val_images)
        if audit != "off":
            review = inspect_dataset(ds, imgsz, audit == "deep", None, 0)
            plan.update(issues=review["issues"], recommendations=review["recommendations"],
                        splits=review["splits"])
        if on_event:
            on_event(plan)
        return plan
    if res_path:
        # Inference prefers EMA. The optimizer moments belong to the live weights.
        model = SparrowNext(NextConfig(**st_ck["config"]))
        model.load_state_dict(st_ck["model"], strict=True)
        model.to(dev)
        meta = {"preset": st_ck.get("preset", res_path.stem), "transferred_tensors": len(st_ck["model"])}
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

    if not isinstance(model, SparrowNext):
        raise ValueError("A deployed checkpoint cannot be fine-tuned. Load best.pt, last.pt or a preset.")
    if is_detect:
        model.head.enable_denoise_funnel = True

    # Optional Teacher setup for GT-Superior Knowledge Distillation
    teacher_model: SparrowNext | None = None
    teacher_neck_ch: int | None = None
    if teacher is not None:
        tm, _ = load_sparrow_model(teacher, pretrained=True, device=dev, quiet=quiet)
        if not isinstance(tm, SparrowNext):
            raise ValueError("The teacher must be an unfused training checkpoint or a preset.")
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
            cache_decoded=workers == 0,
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
            cache_decoded=workers == 0,
        )

    gen = torch.Generator()
    gen.manual_seed(seed)
    use_fast_collate = dev.type == "cuda"
    loader = DataLoader(
        train_data,
        batch_size=batch,
        sampler=RandomSampler(train_data, generator=gen, num_samples=max(len(train_data), _min_train_views)),
        num_workers=workers,
        pin_memory=(dev.type == "cuda"),
        persistent_workers=(workers > 0),
        worker_init_fn=_worker_init_1t if workers > 0 else None,
        collate_fn=collate_fast if use_fast_collate else collate,
        # Persistent workers only consume a base seed on their first epoch.
        # Keep worker creation independent of the saved shuffle sequence.
        generator=torch.Generator().manual_seed(seed) if workers else gen,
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

    best_epoch = None
    best_pt = weights_dir / "best.pt"
    state_path = weights_dir / "last_state.pt"
    if res_path:
        optimizer.load_state_dict(st_ck["optimizer"])
        for group in optimizer.param_groups:
            group["fused"] = optimizer.defaults["fused"]
        ema.model.load_state_dict(st_ck["ema"])
        ema.updates = int(st_ck.get("ema_updates", 0))
        if "criterion" in st_ck:
            criterion.load_state_dict(st_ck["criterion"])
        if scaler.is_enabled() and st_ck.get("scaler"):
            scaler.load_state_dict(st_ck["scaler"])
        if "rng" in st_ck:
            restore_rng(st_ck["rng"], gen)
        start_epoch = int(st_ck.get("epoch", 0)) + 1
        best_fitness = float(st_ck.get("best_fitness", -1.0))
        history = list(st_ck.get("history", []))
        best_epoch = st_ck.get("best_epoch")
        best_metrics = st_ck.get("best_metrics", {})
        if res_path.parent != weights_dir and (state_path.exists() or best_pt.exists()):
            raise ValueError("Resume into the original run or an empty output directory.")
        if best_fitness >= 0:
            previous_best = res_path.with_name("best.pt")
            if previous_best.is_file():
                prior = _safe_load_checkpoint(previous_best)
                if (prior.get("best_fitness") != best_fitness or
                        (best_epoch is not None and prior.get("epoch") != best_epoch) or
                        any(prior.get(k) != st_ck.get(k) for k in ("task", "class_names", "category_ids"))):
                    raise ValueError("best.pt does not match the resume state. Use the original weights folder.")
                best_epoch = prior.get("epoch")
                if best_epoch and not best_metrics:
                    best_metrics = _legacy_best_metrics(res_path.parent.parent, history, best_epoch)
                if previous_best != best_pt:
                    atomic_save(prior, best_pt)
                del prior
            else:
                warnings.warn("Previous best.pt is missing. Starting checkpoint selection again.", stacklevel=2)
                best_fitness, best_epoch, best_metrics = -1.0, None, {}
    # Keep a portable record of the *resolved* inputs, including changes made
    # on resume. Fingerprinting image contents belongs to the opt-in deep audit.
    inputs = {
        key: dict(images=spec.num_images, annotations=spec.num_instances,
                  annotations_sha256=_digest(spec.annotations_json))
        for key, spec in ds.splits.items() if key in ("train", "val")
    }
    previous = st_ck.get("run_history", [])
    if previous and previous[-1]["splits"] != inputs:
        warnings.warn("Annotation files or split membership changed since the saved epoch. "
                      "Earlier validation scores may no longer be comparable. Check run.json.", stacklevel=2)
    del st_ck
    weights_dir.mkdir(parents=True, exist_ok=True)

    n_params_m = sum(p.numel() for p in model.parameters()) / 1e6
    dev_label = torch.cuda.get_device_name(dev) if dev.type == "cuda" else str(dev).upper()
    table = TrainingTable(quiet=quiet, segment=not is_detect)
    dot = "•" if table.unicode else "|"
    table.print_banner(
        f"{meta['preset']} {dot} {eff_task} {dot} {n_params_m:.2f}M train params {dot} {dev_label}",
        f"{ds.name} {dot} {len(train_data)} train"
        + (f" / {val_images} val" if has_val else "")
        + f" {dot} {len(ds.class_names)} {'class' if len(ds.class_names) == 1 else 'classes'} {dot} {imgsz}px {dot} batch {batch}"
        + (f" {dot} resuming at epoch {start_epoch}" if res_path else ""),
    )

    dataset_report = None
    findings = {}
    if audit != "off":
        from ._audit import inspect_dataset, startup_lines

        try:
            review = inspect_dataset(ds, imgsz, audit == "deep", out_dir / "dataset.html",
                                     previews, training=train_data, limit_val=limit_val)
            dataset_report = review["report"]
            findings = review["issues"]
            if not quiet:
                for line in startup_lines(review):
                    table.stream.write(line + "\n")
                table.stream.flush()
        except (OSError, ValueError, KeyError, TypeError) as exc:
            warnings.warn(f"Dataset review unavailable ({exc}). Continuing training.", stacklevel=2)

    prog_writer = ProgressWriter(out_dir)
    csv_path = out_dir / "results.csv"
    report_path = out_dir / "results.html"
    train_args = dict(epochs=epochs, imgsz=imgsz, batch=batch, accumulate=accumulate, lr=lr, amp=amp,
                      warmup_epochs=warmup_epochs, close_mosaic=close_mosaic, mosaic=mosaic,
                      multiscale=multiscale, val_every=val_every, seed=seed, limit_train=limit_train,
                      limit_val=limit_val, teacher=str(teacher) if teacher else None)
    source = res_path or Path(meta["source"])
    settings = dict(train_args, teacher=Path(str(teacher)).name if teacher else None,
                    weight_decay=optimizer.param_groups[0]["weight_decay"], workers=workers, cache=cache,
                    compile_model=compile_model, task=eff_task)
    entry = dict(first_epoch=start_epoch, settings=settings, splits=inputs,
                 preset=meta["preset"], source=source.name,
                 source_sha256=_digest(source) if source.is_file() else None,
                 sparrow=__version__, torch=str(torch.__version__), device=str(dev), hardware=dev_label,
                 precision=str(amp_dtype) if use_amp else "torch.float32")
    run_history = [*previous, entry]
    manifest_path = out_dir / "run.json"
    write_json(dict(classes=ds.class_names, category_ids=ds.category_ids, runs=run_history), manifest_path)
    total_steps = max(1, epochs * len(loader))
    warmup_steps = int(round(warmup_epochs * len(loader)))
    ms_choices = [576, 608, 640, 672, 704, 768] if imgsz == 640 else [max(64, imgsz - 64), imgsz, imgsz + 64]

    def _report(status: str) -> None:
        try:
            write_training_report(report_path, history, status=status, dataset=ds.name, model=meta["preset"],
                                  task=eff_task, epochs=epochs, best_epoch=best_epoch, imgsz=imgsz, batch=batch,
                                  dataset_review=bool(dataset_report), manifest=True)
        except OSError as exc:
            warnings.warn(f"Could not update {report_path}: {exc}", stacklevel=2)

    def _save_bundle(tag_path: Path, ep: int, is_full_state: bool = False) -> None:
        payload: dict[str, Any] = {
            "format": "sparrow-next-v1",
            "preset": meta["preset"],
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
            payload["run_history"] = run_history
            payload["optimizer"] = optimizer.state_dict()
            payload["criterion"] = criterion.state_dict()
            payload["scaler"] = scaler.state_dict()
            payload["train_args"] = train_args
            payload["best_epoch"] = best_epoch
            payload["best_metrics"] = best_metrics
            payload["ema_updates"] = ema.updates
            payload["rng"] = capture_rng(gen)
            payload["history"] = history
        atomic_save(payload, tag_path)

    # Even an interruption in the first batch has a clean epoch boundary.
    if res_path != state_path:
        _save_bundle(state_path, start_epoch - 1, is_full_state=True)
    prog_writer.update(force=True, status="running", epoch=start_epoch - 1, total_epochs=epochs,
                       completed_epochs=start_epoch - 1, resume_state=str(state_path))
    _report("running")
    if not quiet and report_path.is_file():
        print(f"Live report  {report_path}", flush=True)
    global_step = (start_epoch - 1) * len(loader)
    if dev.type == "cuda":
        metric_keys = ("loss", "classification", "regression")
        if not is_detect:
            metric_keys += ("mask",)
        metric_cpu = torch.empty(len(metric_keys), dtype=torch.float32, pin_memory=True)
        metric_ready = torch.cuda.Event()
    def validate(round_number):
        # The local lesson shows the same runtime predictions it scores, including
        # an initial check before the first update. Regular training keeps its scorer.
        options = {}
        if _on_validation is not None:
            options = dict(scorer="runtime", conf=0.05, iou=0.5, max_det=60,
                           _on_boxes=lambda *args: _on_validation(round_number, *args))
        engine = AdaptiveInferenceEngine(ema.model, device=dev, fp16=dev.type == "cuda", default_size=imgsz)
        return evaluate_split(
            engine, ds, split="val", imgsz=imgsz, mode="standard",
            protocol="yolo" if _on_validation is not None else "auto",
            task="detect" if is_detect else "segment", model_class_names=ds.class_names,
            model_category_ids=ds.category_ids, limit=limit_val, quiet=True, **options,
        )

    pbar = None
    try:
        if on_event:
            on_event(dict(event="start", epochs=epochs, start_epoch=start_epoch, task=eff_task,
                          imgsz=imgsz, batch=batch, device=str(dev), train_images=len(train_data),
                          val_images=val_images, output_dir=str(out_dir), dataset_report=dataset_report,
                          issues=findings if dataset_report else None))
        if _on_validation is not None and has_val:
            validate(start_epoch - 1)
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
            if pbar.is_tty:
                pbar.update(0, force=True)
            prog_writer.update(force=True, epoch=epoch, batch=0, total_batches=len(loader), status="running")
            sum_loss, sum_cls, sum_box, sum_mask, n_batches = 0.0, 0.0, 0.0, 0.0, 0
            optimizer.zero_grad(set_to_none=True)

            for b_idx, (images, targets) in enumerate(_training_batches(loader, dev), start=1):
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
                    imgs_dev, targets = gpu_prepare_batch(images, targets, dev, side=side, compile_photo=compile_model)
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
                    loss, terms = criterion(
                        out, targets, step_idx=global_step, teacher_out=teacher_out, sync_terms=dev.type != "cuda"
                    )
                else:
                    loss, terms = criterion(out, targets, sync_terms=dev.type != "cuda")

                if dev.type == "cuda":
                    # Queue one small transfer and let the CPU enqueue backward
                    # while the GPU finishes forward. Wait only for this copy.
                    metric_cpu.copy_(torch.stack([terms[k] for k in metric_keys]), non_blocking=True)
                    metric_ready.record(torch.cuda.current_stream(dev))
                else:
                    l_v = _checked_loss(float(terms["loss"]), epoch, b_idx)

                group_start = ((b_idx - 1) // accumulate) * accumulate
                scaled_loss = loss / float(min(accumulate, len(loader) - group_start))
                if scaler.is_enabled():
                    scaler.scale(scaled_loss).backward()
                else:
                    scaled_loss.backward()

                if dev.type == "cuda":
                    metric_ready.synchronize()
                    terms = dict(zip(metric_keys, metric_cpu.tolist()))
                    l_v = _checked_loss(terms["loss"], epoch, b_idx)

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

                c_v = float(terms.get("classification", 0.0))
                r_v = float(terms.get("regression", 0.0))
                sum_loss += l_v
                sum_cls += c_v
                sum_box += r_v
                sum_mask += float(terms.get("mask", 0.0))
                n_batches += 1

                pbar_kv: dict[str, str | float] = {
                    "loss": sum_loss / n_batches,
                    "cls": sum_cls / n_batches,
                    "box": sum_box / n_batches,
                }
                if not is_detect:
                    pbar_kv["mask"] = sum_mask / n_batches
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
            pbar = None
            avg_loss = sum_loss / max(1, n_batches)
            avg_cls = sum_cls / max(1, n_batches)
            avg_box = sum_box / max(1, n_batches)

            val_m50, val_m95, val_f1 = None, None, None
            m_s50, m_s95 = None, None
            val_protocol = None
            is_best = False
            run_val_now = has_val and ((epoch % max(1, val_every) == 0) or (epoch == epochs) or in_settle)
            if run_val_now:
                prog_writer.update(force=True, status="validating")
                table.start_validation(epoch, epochs)
                val_res = validate(epoch)
                val_protocol = val_res["protocol"]
                val_m50 = float(val_res["mAP50"])
                val_m95 = float(val_res["mAP50_95"])
                val_f1 = float(val_res["F1_50"])
                box_fit = 0.25 * val_m50 + 0.75 * val_m95
                if not is_detect and "mask_mAP50_95" in val_res:
                    m_s50 = float(val_res["mask_mAP50"])
                    m_s95 = float(val_res["mask_mAP50_95"])
                    fitness = 0.5 * box_fit + 0.5 * (0.25 * m_s50 + 0.75 * m_s95)
                else:
                    fitness = box_fit
                if fitness >= best_fitness:
                    best_fitness = fitness
                    best_metrics = val_res
                    best_epoch = epoch
                    is_best = True
                    _save_bundle(best_pt, epoch)

            ep_sec = time.perf_counter() - t_ep
            avg_mask = None if is_detect else sum_mask / max(1, n_batches)
            table.print_epoch(
                epoch, epochs, ep_sec, cur_lr, avg_loss, avg_cls, avg_box,
                map50=val_m50, map50_95=val_m95, f1_50=val_f1, is_best=is_best,
                mask_loss=avg_mask, mask_ap=m_s95,
            )

            row_rec = {
                "epoch": epoch,
                "time_s": round(ep_sec, 2),
                "lr": round(cur_lr, 7),
                "loss": round(avg_loss, 4),
                "cls_loss": round(avg_cls, 4),
                "box_loss": round(avg_box, 4),
                "mask_loss": round(avg_mask, 4) if avg_mask is not None else None,
                "val_mAP50": val_m50,
                "val_mAP50_95": val_m95,
                "val_F1_50": val_f1,
                "val_mask_mAP50": m_s50,
                "val_mask_mAP50_95": m_s95,
                "val_protocol": val_protocol,
            }
            history.append(row_rec)
            if is_best:
                _copy_checkpoint(best_pt, weights_dir / "last.pt")
            else:
                _save_bundle(weights_dir / "last.pt", epoch)
            _save_bundle(state_path, epoch, is_full_state=True)
            _write_history(csv_path, history)
            prog_writer.update(force=True, epoch=epoch, completed_epochs=epoch, status="running",
                               best_epoch=best_epoch, last_metrics=row_rec)
            if epoch < epochs:
                _report("running")
            if on_event:
                on_event(dict(event="epoch", **row_rec, best_epoch=best_epoch))

    except KeyboardInterrupt:
        if pbar:
            pbar.close()
        # A partial epoch can contain in-flight gradients and an advanced RNG.
        # Copy the last committed boundary and repeat only the unfinished epoch.
        _copy_checkpoint(state_path, weights_dir / "interrupted.pt")
        prog_writer.update(force=True, status="interrupted")
        _report("interrupted")
        if not quiet:
            print(f"\nTraining interrupted. Resume from {state_path}")
        raise
    except Exception as exc:
        if pbar:
            pbar.close()
        prog_writer.update(force=True, status="failed", error=type(exc).__name__)
        _report("failed")
        raise

    # Export fused zero-overhead `deployed.pt` from best EMA checkpoint
    dep_clean = copy.deepcopy(ema.model).cpu()
    if best_epoch is not None and best_epoch != epochs and best_pt.is_file():
        dep_clean.load_state_dict(_safe_load_checkpoint(best_pt)["ema"], strict=False)
    dep_clean = dep_clean.float().eval()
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
        "best_pt": str(best_pt if best_epoch is not None else weights_dir / "last.pt"),
        "best_epoch": best_epoch,
        "last_state_pt": str(state_path),
        "report": str(report_path),
        "dataset_report": dataset_report,
        "manifest": str(manifest_path),
        "task": eff_task,
        "last_pt": str(weights_dir / "last.pt"),
        "deployed_pt": str(weights_dir / "deployed.pt"),
        "epochs_completed": len(history),
        "best_metrics": best_metrics,
        "history": history,
    }
    write_json(summary, out_dir / "summary.json")
    _report("completed")
    prog_writer.update(force=True, status="completed", best_metrics=best_metrics)
    table.finish(len(history), best_epoch, report_path)
    if on_event:
        on_event(dict(event="complete", epochs_completed=len(history), best_epoch=best_epoch,
                      best_pt=summary["best_pt"], last_state_pt=summary["last_state_pt"],
                      manifest=summary["manifest"], report=summary["report"]))
    return summary

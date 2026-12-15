"""3rd-Order Task-Aligned Supervision, Varifocal/CIoU/DFL Losses, Boundary-Aware Mask Loss, and Co-Distillation."""

import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .distill import SpatialFeatureLoss, fused_spatial_affinity_loss, fused_unit_cosine_loss
from .local_assignment import pack_targets
from .local_masks import expand_roi_boxes, sample_instance_rois, sample_rois


def _aligned_iou_terms(boxes1: torch.Tensor, boxes2: torch.Tensor, eps: float = 1e-7):
    """Compute just the overlap and side lengths needed before CIoU penalties."""
    x1 = torch.maximum(boxes1[:, 0], boxes2[:, 0])
    y1 = torch.maximum(boxes1[:, 1], boxes2[:, 1])
    x2 = torch.minimum(boxes1[:, 2], boxes2[:, 2])
    y2 = torch.minimum(boxes1[:, 3], boxes2[:, 3])
    inter = (x2 - x1).clamp(min=0) * (y2 - y1).clamp(min=0)

    w1 = (boxes1[:, 2] - boxes1[:, 0]).clamp(min=eps)
    h1 = (boxes1[:, 3] - boxes1[:, 1]).clamp(min=eps)
    w2 = (boxes2[:, 2] - boxes2[:, 0]).clamp(min=eps)
    h2 = (boxes2[:, 3] - boxes2[:, 1]).clamp(min=eps)
    union = w1 * h1 + w2 * h2 - inter + eps
    return inter / union, w1, h1, w2, h2


def aligned_ciou(boxes1: torch.Tensor, boxes2: torch.Tensor, eps: float = 1e-7):
    """Elementwise Complete IoU (CIoU) and standard IoU for aligned [N, 4] xyxy boxes."""
    iou, w1, h1, w2, h2 = _aligned_iou_terms(boxes1, boxes2, eps)
    cx1 = 0.5 * (boxes1[:, 0] + boxes1[:, 2])
    cy1 = 0.5 * (boxes1[:, 1] + boxes1[:, 3])
    cx2 = 0.5 * (boxes2[:, 0] + boxes2[:, 2])
    cy2 = 0.5 * (boxes2[:, 1] + boxes2[:, 3])
    rho2 = (cx1 - cx2).square() + (cy1 - cy2).square()

    ex1 = torch.minimum(boxes1[:, 0], boxes2[:, 0])
    ey1 = torch.minimum(boxes1[:, 1], boxes2[:, 1])
    ex2 = torch.maximum(boxes1[:, 2], boxes2[:, 2])
    ey2 = torch.maximum(boxes1[:, 3], boxes2[:, 3])
    c2 = (ex2 - ex1).square() + (ey2 - ey1).square() + eps

    v = (4.0 / (math.pi ** 2)) * (torch.atan(w2 / h2) - torch.atan(w1 / h1)).square()
    with torch.no_grad():
        alpha = v / (1.0 - iou + v + eps)
    ciou = iou - (rho2 / c2) - alpha * v
    return ciou, iou


def pairwise_ciou(gt_boxes: torch.Tensor, pred_boxes: torch.Tensor, eps: float = 1e-7):
    """Pairwise CIoU and IoU between [G, 4] GT boxes and [G, A, 4] candidate boxes."""
    b1 = gt_boxes[:, None, :]  # [G, 1, 4]
    b2 = pred_boxes  # [G, A, 4]
    lo = torch.maximum(b1[..., :2], b2[..., :2])
    hi = torch.minimum(b1[..., 2:], b2[..., 2:])
    inter = (hi - lo).clamp(min=0).prod(-1)

    w1 = (b1[..., 2] - b1[..., 0]).clamp(min=eps)
    h1 = (b1[..., 3] - b1[..., 1]).clamp(min=eps)
    w2 = (b2[..., 2] - b2[..., 0]).clamp(min=eps)
    h2 = (b2[..., 3] - b2[..., 1]).clamp(min=eps)
    union = w1 * h1 + w2 * h2 - inter + eps
    iou = inter / union

    c1 = 0.5 * (b1[..., :2] + b1[..., 2:])
    c2 = 0.5 * (b2[..., :2] + b2[..., 2:])
    rho2 = (c1 - c2).square().sum(-1)

    elo = torch.minimum(b1[..., :2], b2[..., :2])
    ehi = torch.maximum(b1[..., 2:], b2[..., 2:])
    diag2 = (ehi - elo).square().sum(-1) + eps

    v = (4.0 / (math.pi ** 2)) * (torch.atan(w2 / h2) - torch.atan(w1 / h1)).square()
    alpha = v / (1.0 - iou + v + eps)
    ciou = (iou - rho2 / diag2 - alpha * v).clamp(min=0.0)
    return ciou, iou


def _assign_score_matrix(
    boxes: torch.Tensor,
    labels: torch.Tensor,
    batch: torch.Tensor,
    pred_boxes: torch.Tensor,
    pred_logits: torch.Tensor,
    points: torch.Tensor,
    strides: torch.Tensor,
):
    count = pred_boxes.shape[1]
    boxes_f = boxes.float()
    candidates = pred_boxes.float()[batch]
    cls = pred_logits.float()[batch[:, None], torch.arange(count, device=boxes.device)[None], labels[:, None]]
    ciou, iou = pairwise_ciou(boxes_f, candidates)
    overlap = 0.5 * iou + 0.5 * ciou

    center = 0.5 * (boxes_f[:, :2] + boxes_f[:, 2:])
    half = 0.5 * (boxes_f[:, 2:] - boxes_f[:, :2])
    box_scale_px = (4.0 * half[:, 0].clamp(min=0.5) * half[:, 1].clamp(min=0.5)).sqrt()
    small_w = (0.30 * (1.0 - box_scale_px / 32.0).clamp(min=0.0, max=1.0))[:, None]
    cand_center = 0.5 * (candidates[..., :2] + candidates[..., 2:])
    cand_wh = (candidates[..., 2:] - candidates[..., :2]).clamp(min=1e-4)
    gt_wh = (2.0 * half)[:, None, :]
    w2_sq = (cand_center - center[:, None, :]).square().sum(-1) + 0.25 * (cand_wh - gt_wh).square().sum(-1)
    nwd = (-w2_sq.clamp(min=1e-6).sqrt() / 16.0).exp()
    overlap = torch.where(small_w > 0.0, (1.0 - small_w) * overlap + small_w * nwd, overlap)

    inside = (
        (points[None] - center[:, None]).abs()
        <= torch.maximum(half[:, None], 0.85 * strides[None])
    ).all(-1)

    metric = torch.where(
        inside,
        0.5 * F.logsigmoid(cls) + 6.0 * overlap.clamp(min=1e-9).log(),
        torch.full_like(overlap, -float("inf")),
    )
    return metric, overlap, inside


@torch.no_grad()
def assign_next(
    prediction: dict,
    target,
    topk: int = 10,
    topk2: int | None = None,
    align_temp: float = 1.5,
    return_gk: bool = False,
    use_compiled: bool = False,
):
    """CIoU-aware Task-Aligned Assigner with non-collapsing soft target normalization."""
    boxes, labels, batch = target.boxes, target.labels, target.batch
    device = prediction["boxes"].device
    if not len(boxes):
        empty = torch.empty(0, device=device, dtype=torch.long)
        empty_f = torch.empty(0, device=device, dtype=torch.float32)
        if return_gk:
            empty_gk = torch.empty((0, 0), device=device, dtype=torch.long)
            empty_b = torch.empty((0, 0), device=device, dtype=torch.bool)
            return empty, empty, empty, empty_f, empty_f, (empty_gk, empty_b, empty_gk)
        return empty, empty, empty, empty_f, empty_f
    count = prediction["boxes"].shape[1]
    score_fn = _get_assign_op(use_compiled and device.type == "cuda")
    metric, overlap, inside = score_fn(
        boxes, labels, batch, prediction["boxes"], prediction["logits"], prediction["points"], prediction["strides"]
    )

    k_sel = min(topk, count)
    selected = metric.topk(k_sel, dim=1).indices
    eligible = inside.gather(1, selected)
    quality = overlap.gather(1, selected).masked_fill(~eligible, -1.0)
    cells = batch[:, None] * count + selected

    best = torch.full((len(target.counts) * count,), -1.0, device=device)
    best.scatter_reduce_(0, cells.flatten(), quality.flatten(), reduce="amax", include_self=True)
    gt = torch.arange(len(boxes), device=device)[:, None].expand_as(selected)
    owner = torch.full_like(best, len(boxes), dtype=torch.long)
    proposed = torch.where(eligible & (quality == best[cells]), gt, len(boxes))
    owner.scatter_reduce_(0, cells.flatten(), proposed.flatten(), reduce="amin", include_self=True)

    win_gk = eligible & (owner[cells] == gt)
    if topk2 is not None and topk2 < k_sel:
        m_gk = metric.gather(1, selected).masked_fill(~win_gk, -float("inf"))
        top2_idx = m_gk.topk(topk2, dim=1).indices
        keep_gk = torch.zeros_like(win_gk)
        keep_gk.scatter_(1, top2_idx, True)
        win_gk = win_gk & keep_gk
        owner = torch.full_like(owner, len(boxes))
        owner[cells[win_gk]] = gt[win_gk]

    flat = torch.where(owner != len(boxes))[0]
    if not len(flat):
        empty = torch.empty(0, device=device, dtype=torch.long)
        empty_f = torch.empty(0, device=device, dtype=torch.float32)
        if return_gk:
            empty_gk = torch.empty((0, 0), device=device, dtype=torch.long)
            empty_b = torch.empty((0, 0), device=device, dtype=torch.bool)
            return empty, empty, empty, empty_f, empty_f, (empty_gk, empty_b, empty_gk)
        return empty, empty, empty, empty_f, empty_f

    matched, loc = owner[flat], flat.remainder(count)
    ib = flat.div(count, rounding_mode="floor")

    chosen_metric = metric[matched, loc]
    chosen_raw_iou = _aligned_iou_terms(boxes[matched].float(), prediction["boxes"][ib, loc].float())[0]
    chosen_iou = torch.maximum(chosen_raw_iou, overlap[matched, loc].clamp(min=0.0, max=1.0))

    peak = torch.full((len(boxes),), -float("inf"), device=device)
    peak.scatter_reduce_(0, matched, chosen_metric, reduce="amax", include_self=True)
    best_iou = torch.zeros(len(boxes), device=device)
    best_iou.scatter_reduce_(0, matched, chosen_iou, reduce="amax", include_self=True)

    align_ratio = ((chosen_metric - peak[matched]) / align_temp).clamp(min=-10.0, max=0.0).exp()
    cls_quality = (align_ratio * best_iou[matched]).clamp(min=0.05, max=1.0)
    mask_weight = (0.25 + 0.75 * align_ratio) * best_iou[matched].clamp(min=0.2)
    if return_gk:
        pos_rank = torch.full_like(owner, -1, dtype=torch.long)
        pos_rank[flat] = torch.arange(len(flat), device=device, dtype=torch.long)
        flat_idx_gk = pos_rank[cells]
        return ib, loc, matched, cls_quality, mask_weight, (selected, win_gk, flat_idx_gk)
    return ib, loc, matched, cls_quality, mask_weight


@torch.no_grad()
def _assign_next_gk(
    prediction: dict,
    target,
    topk: int = 10,
    topk2: int | None = None,
    align_temp: float = 1.5,
    use_compiled: bool = False,
):
    """Zero-sync [G, K] bijection of assign_next: identical math, 0 cudaStreamSynchronize, 0 scatter_reduce on [G]."""
    boxes, labels, batch = target.boxes, target.labels, target.batch
    device = prediction["boxes"].device
    g_cnt = len(boxes)
    count = prediction["boxes"].shape[1]
    b_sz = len(target.counts)
    score_fn = _get_assign_op(use_compiled and device.type == "cuda")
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
    if topk2 is not None and topk2 < k_sel:
        m_gk = metric.gather(1, selected).masked_fill(~win_gk, -float("inf"))
        top2_idx = m_gk.topk(topk2, dim=1).indices
        keep_gk = torch.zeros_like(win_gk)
        keep_gk.scatter_(1, top2_idx, True)
        win_gk = win_gk & keep_gk
        owner.fill_(g_cnt)
        owner.scatter_reduce_(
            0, cells.reshape(-1), torch.where(win_gk, gt, g_cnt).reshape(-1), reduce="amin", include_self=True
        )

    ib_gk = batch[:, None].expand_as(selected)
    pred_boxes_gk = prediction["boxes"][ib_gk, selected].float()
    boxes_f = boxes.float()
    raw_iou_gk = _aligned_iou_terms(
        boxes_f[:, None, :].expand_as(pred_boxes_gk).reshape(-1, 4),
        pred_boxes_gk.reshape(-1, 4),
    )[0]
    raw_iou_gk = raw_iou_gk.view(g_cnt, k_sel)
    ov_gk = overlap.gather(1, selected).clamp(min=0.0, max=1.0)
    chosen_iou_gk = torch.where(win_gk, torch.maximum(raw_iou_gk, ov_gk), 0.0)
    best_iou_g = chosen_iou_gk.amax(dim=1, keepdim=True)

    chosen_metric_gk = metric.gather(1, selected)
    m_win = chosen_metric_gk.masked_fill(~win_gk, -float("inf"))
    peak_g = m_win.amax(dim=1, keepdim=True)
    has_win_g = win_gk.any(dim=1, keepdim=True)
    safe_m = torch.where(win_gk, chosen_metric_gk, 0.0)
    safe_peak = torch.where(has_win_g, peak_g, 0.0)

    win_f = win_gk.float()
    align_ratio_gk = ((safe_m - safe_peak) / align_temp).clamp(min=-10.0, max=0.0).exp()
    cls_quality_gk = (align_ratio_gk * best_iou_g).clamp(min=0.05, max=1.0) * win_f
    mask_weight_gk = ((0.25 + 0.75 * align_ratio_gk) * best_iou_g.clamp(min=0.2)) * win_f
    return ib_gk, selected, win_gk, cls_quality_gk, mask_weight_gk, owner


@torch.no_grad()
def _balanced_weights_gk(quality_gk: torch.Tensor, strength: float) -> torch.Tensor:
    """Zero-atomic [G, K] bijection of balanced_mask_weights."""
    if strength == 0.0 or quality_gk.numel() == 0:
        return quality_gk
    q = quality_gk.detach()
    mass = q.sum(dim=1, keepdim=True)
    q_sum = mass.sum()
    mean = q_sum / (mass > 0.0).sum().clamp(min=1)
    tiny = torch.finfo(q.dtype).tiny
    correction = (mean / mass.clamp(min=tiny)).clamp(0.5, 2.0)
    weights = q * (1.0 + strength * (correction - 1.0))
    return torch.where(q_sum > 0.0, weights * (q_sum / weights.sum().clamp(min=tiny)), q)


def dfl_loss(pred_dfl: torch.Tensor, target_dist: torch.Tensor, reg_max: int) -> torch.Tensor:
    """Distribution Focal Loss over [..., 4, reg_max] logits and [..., 4] continuous stride targets."""
    hi = reg_max - 1.0 - 1e-4
    target = torch.nan_to_num(target_dist, nan=0.0, posinf=hi, neginf=0.0).clamp(min=0.0, max=hi)
    tl = target.long()
    wl = (tl + 1).float() - target
    z_l = pred_dfl.gather(-1, tl.unsqueeze(-1)).squeeze(-1)
    z_r = pred_dfl.gather(-1, (tl + 1).unsqueeze(-1)).squeeze(-1)
    return (torch.logsumexp(pred_dfl, dim=-1) - wl * z_l - (1.0 - wl) * z_r).mean(dim=-1)


class _SplitRoiGradBmm(torch.autograd.Function):
    """Single batched GEMM [G, K, C] @ [G, C, P] returning (z_main, z_cal) where z_cal detaches rois."""

    @staticmethod
    def forward(ctx, coeff: torch.Tensor, rois_flat: torch.Tensor):
        ctx.save_for_backward(coeff, rois_flat)
        z = torch.bmm(coeff, rois_flat)
        return z, z.view_as(z)

    @staticmethod
    def backward(ctx, grad_main: torch.Tensor, grad_cal: torch.Tensor):
        coeff, rois_flat = ctx.saved_tensors
        grad_coeff = None
        grad_rois = None
        if ctx.needs_input_grad[0]:
            g_tot = grad_main if grad_cal is None else (grad_main + grad_cal)
            grad_coeff = torch.bmm(g_tot, rois_flat.transpose(1, 2))
        if ctx.needs_input_grad[1]:
            grad_rois = torch.bmm(coeff.transpose(1, 2), grad_main)
        return grad_coeff, grad_rois


class _SelectiveRoiGradBmm(torch.autograd.Function):
    """Single-sweep multi-branch batched GEMM over rois_flat [G, C, P] for live + rois-detached branches."""

    @staticmethod
    def forward(ctx, coeff_live: torch.Tensor, coeff_det: torch.Tensor | None, rois_flat: torch.Tensor, k1_cal: int):
        ctx.set_materialize_grads(False)
        has_det = coeff_det is not None and coeff_det.shape[1] > 0
        coeff_all = torch.cat((coeff_live, coeff_det), dim=1) if has_det else coeff_live
        z_all = torch.bmm(coeff_all, rois_flat)
        k_live = coeff_live.shape[1]
        z_live = z_all[:, :k_live]
        z_det = z_all[:, k_live:] if has_det else rois_flat.new_empty((rois_flat.shape[0], 0, rois_flat.shape[2]))
        z_cal1 = z_all[:, :k1_cal].view(rois_flat.shape[0], k1_cal, rois_flat.shape[2])
        ctx.save_for_backward(
            coeff_live,
            coeff_det if has_det else rois_flat.new_empty(0),
            rois_flat,
        )
        ctx.meta = (has_det, k_live, int(k1_cal))
        return z_live, z_det, z_cal1

    @staticmethod
    def backward(ctx, grad_live: torch.Tensor | None, grad_det: torch.Tensor | None, grad_cal1: torch.Tensor | None):
        if grad_live is None and grad_det is None and grad_cal1 is None:
            return None, None, None, None
        coeff_live, coeff_det_saved, rois_flat = ctx.saved_tensors
        rois_flat = rois_flat.float()
        coeff_live = coeff_live.float()
        if grad_live is not None:
            grad_live = grad_live.float()
        if grad_det is not None:
            grad_det = grad_det.float()
        if grad_cal1 is not None:
            grad_cal1 = grad_cal1.float()
        has_det, k_live, k1_cal = ctx.meta
        grad_coeff_live = None
        grad_coeff_det = None
        grad_rois = None

        active_c_live = ctx.needs_input_grad[0] and (grad_live is not None or (grad_cal1 is not None and k1_cal > 0))
        active_c_det = has_det and ctx.needs_input_grad[1] and grad_det is not None
        if active_c_live:
            if grad_live is None:
                g_live_tot = grad_cal1 if k1_cal == k_live else F.pad(grad_cal1, (0, 0, 0, k_live - k1_cal))
            elif grad_cal1 is not None and k1_cal > 0:
                g_live_tot = (
                    (grad_live + grad_cal1)
                    if k1_cal == k_live
                    else torch.cat((grad_live[:, :k1_cal] + grad_cal1, grad_live[:, k1_cal:]), dim=1)
                )
            else:
                g_live_tot = grad_live
            if active_c_det:
                gc_all = torch.bmm(torch.cat((g_live_tot, grad_det), dim=1), rois_flat.transpose(1, 2))
                grad_coeff_live = gc_all[:, :k_live]
                grad_coeff_det = gc_all[:, k_live:]
            else:
                grad_coeff_live = torch.bmm(g_live_tot, rois_flat.transpose(1, 2))
        elif active_c_det:
            grad_coeff_det = torch.bmm(grad_det, rois_flat.transpose(1, 2))

        if ctx.needs_input_grad[2] and grad_live is not None:
            grad_rois = torch.bmm(coeff_live.transpose(1, 2), grad_live)

        return grad_coeff_live, grad_coeff_det if has_det else None, grad_rois, None


class _FastPointBorderSample(torch.autograd.Function):
    """Exact zero-padding bilinear gather [G, C, P] matching F.grid_sample(border, align_corners=False)."""

    @staticmethod
    def forward(ctx, features_f32: torch.Tensor, batch_idx: torch.Tensor, coords_norm: torch.Tensor):
        b_sz, c_dim, h, w = features_f32.shape
        g_cnt, p_cnt, _ = coords_norm.shape
        feat_nhwc = features_f32.permute(0, 2, 3, 1).contiguous().view(-1, c_dim)

        ix = torch.nan_to_num(((coords_norm[..., 0] + 1.0) * float(w) - 1.0) * 0.5, nan=0.0, posinf=float(w - 1), neginf=0.0).clamp(0.0, float(w - 1))
        iy = torch.nan_to_num(((coords_norm[..., 1] + 1.0) * float(h) - 1.0) * 0.5, nan=0.0, posinf=float(h - 1), neginf=0.0).clamp(0.0, float(h - 1))
        ix0 = ix.floor()
        iy0 = iy.floor()
        wx1 = ix - ix0
        wy1 = iy - iy0
        wx0 = 1.0 - wx1
        wy0 = 1.0 - wy1

        w00 = (wx0 * wy0).reshape(-1, 1)
        w01 = (wx1 * wy0).reshape(-1, 1)
        w10 = (wx0 * wy1).reshape(-1, 1)
        w11 = (wx1 * wy1).reshape(-1, 1)

        x0_l = ix0.long().clamp(0, w - 1)
        y0_l = iy0.long().clamp(0, h - 1)
        x1_l = (x0_l + 1).clamp(max=w - 1)
        y1_l = (y0_l + 1).clamp(max=h - 1)
        base = batch_idx[:, None] * (h * w)
        idx00 = (base + y0_l * w + x0_l).reshape(-1)
        idx01 = (base + y0_l * w + x1_l).reshape(-1)
        idx10 = (base + y1_l * w + x0_l).reshape(-1)
        idx11 = (base + y1_l * w + x1_l).reshape(-1)

        ctx.save_for_backward(idx00, idx01, idx10, idx11, w00, w01, w10, w11)
        ctx.meta = (b_sz, c_dim, h, w)

        out_gp_c = (
            w00 * feat_nhwc.index_select(0, idx00)
            + w01 * feat_nhwc.index_select(0, idx01)
            + w10 * feat_nhwc.index_select(0, idx10)
            + w11 * feat_nhwc.index_select(0, idx11)
        )
        return out_gp_c.view(g_cnt, p_cnt, c_dim).transpose(1, 2).contiguous()

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        idx00, idx01, idx10, idx11, w00, w01, w10, w11 = ctx.saved_tensors
        b_sz, c_dim, h, w = ctx.meta
        grad_feat = None
        if ctx.needs_input_grad[0]:
            g_gp_c = grad_out.float().transpose(1, 2).contiguous().view(-1, c_dim)
            grad_nhwc = torch.zeros((b_sz * h * w, c_dim), device=grad_out.device, dtype=torch.float32)
            grad_nhwc.index_add_(0, idx00, g_gp_c * w00)
            grad_nhwc.index_add_(0, idx01, g_gp_c * w01)
            grad_nhwc.index_add_(0, idx10, g_gp_c * w10)
            grad_nhwc.index_add_(0, idx11, g_gp_c * w11)
            grad_feat = grad_nhwc.view(b_sz, h, w, c_dim).permute(0, 3, 1, 2)
        return grad_feat, None, None


def _mask_logits_loss_tail(
    z_main: torch.Tensor,
    z_cal: torch.Tensor,
    truth_g: torch.Tensor,
    bw_g: torch.Tensor,
    mw_gk: torch.Tensor,
    mask_norm: torch.Tensor,
    mask_iou_tgt_gk: torch.Tensor | None = None,
    interval_cal: bool = False,
    in_box_gk: torch.Tensor | None = None,
    clean_proto_cal: bool = False,
) -> torch.Tensor:
    m_prob = z_main.sigmoid()
    t_flat = truth_g.flatten(1)[:, None, :]
    w_flat = bw_g.flatten(1)[:, None, :]
    bce = (F.binary_cross_entropy_with_logits(z_main, t_flat.expand_as(z_main), reduction="none") * w_flat).mean(-1)
    t_sum = t_flat.sum(-1)
    dice = 1.0 - (2.0 * (m_prob * t_flat).sum(-1) + 1.0) / (m_prob.sum(-1) + t_sum + 1.0)
    per_inst = bce + 0.75 * dice
    if mask_iou_tgt_gk is not None:
        fg_det = (z_main.detach() > 0.0).float()
        if in_box_gk is not None:
            fg_det = fg_det * in_box_gk
        fg_cnt = fg_det.sum(-1)
        cal_prob = z_cal.sigmoid() if clean_proto_cal else m_prob
        pred_maskness = (cal_prob * fg_det).sum(-1) / fg_cnt.clamp(min=1.0)
        valid_fg = (fg_cnt >= 4.0).float()
        if interval_cal:
            ub = torch.where(mask_iou_tgt_gk >= 0.72, torch.ones_like(mask_iou_tgt_gk), 0.50 + 0.50 * mask_iou_tgt_gk)
            lb = 0.48 + 0.46 * mask_iou_tgt_gk
            excess = (pred_maskness - ub).clamp(min=0.0) + (lb - pred_maskness).clamp(min=0.0)
            cal_loss = F.smooth_l1_loss(excess, torch.zeros_like(excess), beta=0.04, reduction="none") * valid_fg
            per_inst = per_inst + 0.20 * cal_loss
        else:
            tgt_maskness = 0.50 + 0.46 * mask_iou_tgt_gk
            cal_loss = F.smooth_l1_loss(pred_maskness, tgt_maskness, beta=0.05, reduction="none") * valid_fg
            per_inst = per_inst + 0.25 * cal_loss
    return (per_inst * mw_gk).sum() / mask_norm


def _mask_grouped_chunk_loss(
    coeff_gk: torch.Tensor,
    rois_g: torch.Tensor,
    truth_g: torch.Tensor,
    bw_g: torch.Tensor,
    mw_gk: torch.Tensor,
    mask_norm: torch.Tensor,
    mask_iou_tgt_gk: torch.Tensor | None = None,
    interval_cal: bool = False,
    in_box_gk: torch.Tensor | None = None,
    clean_proto_cal: bool = False,
    use_compiled_tail: bool = False,
) -> torch.Tensor:
    rois_f = rois_g.float().flatten(2)
    if clean_proto_cal and mask_iou_tgt_gk is not None:
        z_main, z_cal = _SplitRoiGradBmm.apply(coeff_gk.float(), rois_f)
    else:
        z_main = torch.bmm(coeff_gk.float(), rois_f)
        z_cal = z_main
    tail_fn = _get_mask_tail_op(use_compiled_tail and z_main.is_cuda)
    return tail_fn(
        z_main, z_cal, truth_g, bw_g, mw_gk, mask_norm, mask_iou_tgt_gk, interval_cal, in_box_gk, clean_proto_cal
    )


def _pointrend_grouped_chunk_loss(
    coeff_gk: torch.Tensor,
    pts_g: torch.Tensor,
    pr_truth_g: torch.Tensor,
    pr_gate_g: torch.Tensor,
    mw_gk: torch.Tensor,
    mask_norm: torch.Tensor,
) -> torch.Tensor:
    logits_p = torch.bmm(coeff_gk.float(), pts_g.float())
    tgt_g = pr_truth_g.float()[:, None, :].expand_as(logits_p)
    bce_p = F.binary_cross_entropy_with_logits(logits_p, tgt_g, reduction="none").mean(dim=2)
    return (bce_p * pr_gate_g.float()[:, None] * mw_gk).sum() / mask_norm


def _kd_mask_grouped_chunk_loss(
    s_coef_gk: torch.Tensor,
    s_rois_g: torch.Tensor,
    t_coef_gk: torch.Tensor,
    t_rois_g: torch.Tensor,
    truth_g: torch.Tensor,
    win_gk: torch.Tensor,
    total_count: int,
) -> torch.Tensor:
    s_rois_f = s_rois_g.float().flatten(2)
    s_logits = torch.bmm(s_coef_gk.float(), s_rois_f)
    t_flat = truth_g.flatten(1)[:, None, :]
    t_sum = t_flat.sum(-1)
    with torch.no_grad():
        t_rois_f = t_rois_g.float().flatten(2)
        t_mask_prob = torch.bmm(t_coef_gk.float(), t_rois_f).sigmoid()
        t_fg = (t_mask_prob > 0.5).float()
        t_inter = (t_fg * t_flat).sum(-1)
        t_union = t_fg.sum(-1) + t_sum - t_inter
        t_miou = (t_inter / t_union.clamp(min=1e-6)).clamp(0.0, 1.0)

        s_prob_det = s_logits.detach().sigmoid()
        s_fg = (s_prob_det > 0.5).float()
        s_inter = (s_fg * t_flat).sum(-1)
        s_union = s_fg.sum(-1) + t_sum - s_inter
        s_miou = (s_inter / s_union.clamp(min=1e-6)).clamp(0.0, 1.0)

        surpass_gate = ((t_miou - s_miou + 0.03) / 0.06).clamp(min=0.0, max=1.0)
        kd_w = (((t_miou - 0.45) / 0.55).clamp(min=0.0, max=1.0) * surpass_gate * win_gk.float()).unsqueeze(-1)

        t_target = torch.where(
            t_flat >= 0.75,
            torch.maximum(t_mask_prob, s_prob_det.clamp(max=0.95)),
            torch.where(t_flat <= 0.25, torch.minimum(t_mask_prob, s_prob_det.clamp(min=0.05)), t_mask_prob),
        )
    return (F.binary_cross_entropy_with_logits(s_logits, t_target, reduction="none") * kd_w).sum() / (
        total_count * s_rois_f.shape[-1]
    )


def _vfl_bce_core_sum(logits: torch.Tensor, wanted: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        prob = logits.detach().sigmoid()
        neg_lin = 0.35 * (prob - 0.03).clamp(min=0.0)
        pos_w = 1.0 + 0.5 * (wanted - prob).clamp(min=0.0)
        vfl_weight = torch.where(wanted > 0.0, pos_w, 0.75 * prob.square() + neg_lin)
    return F.binary_cross_entropy_with_logits(logits, wanted, weight=vfl_weight, reduction="sum")


def _vfl_bg_sum_core(logits: torch.Tensor) -> torch.Tensor:
    z = logits.float()
    p = z.sigmoid()
    w_bg = 0.75 * p.square() + 0.35 * (p - 0.03).clamp(min=0.0)
    bce0 = z.clamp(min=0.0) + (-z.abs()).exp().log1p()
    return (w_bg * bce0).sum()


def _vfl_bg_grad_core(logits: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    z = logits.float()
    p = z.sigmoid()
    w_bg = 0.75 * p.square() + 0.35 * (p - 0.03).clamp(min=0.0)
    return (scale * w_bg * p).to(dtype=logits.dtype)


class _FastVarifocalLoss(torch.autograd.Function):
    """Exact sparse-decomposed BF16->FP32 Varifocal + crowd-ignore loss (7x less HBM traffic, 0 syncs, 0 ULP diff)."""

    @staticmethod
    def forward(
        ctx,
        logits: torch.Tensor,
        pos_flat_idx: torch.Tensor | None,
        win_gk: torch.Tensor | None,
        cls_target_gk: torch.Tensor | None,
        normalizer: torch.Tensor,
        ig_flat: torch.Tensor | None,
        is_bg_ig: torch.Tensor | None,
        use_compiled: bool,
    ):
        logits_c = logits if logits.is_contiguous() else logits.contiguous()
        bg_sum_fn, _ = _get_fast_vfl_ops(use_compiled and logits_c.is_cuda)
        with torch.no_grad():
            vfl_sum = bg_sum_fn(logits_c)
            flat_logits = logits_c.view(-1)
            has_pos = pos_flat_idx is not None and win_gk is not None and cls_target_gk is not None and win_gk.numel() > 0
            if has_pos:
                z_gk = flat_logits[pos_flat_idx].float()
                p_gk = z_gk.sigmoid()
                q_gk = cls_target_gk.float()
                w_bg_gk = 0.75 * p_gk.square() + 0.35 * (p_gk - 0.03).clamp(min=0.0)
                l_bg_gk = w_bg_gk * (z_gk.clamp(min=0.0) + (-z_gk.abs()).exp().log1p())
                w_pos_gk = 1.0 + 0.5 * (q_gk - p_gk).clamp(min=0.0)
                l_pos_gk = w_pos_gk * F.binary_cross_entropy_with_logits(z_gk, q_gk, reduction="none")
                vfl_sum = vfl_sum + torch.where(win_gk, l_pos_gk - l_bg_gk, 0.0).sum()
                raw_pos_grad = w_pos_gk * (p_gk - q_gk)
            else:
                raw_pos_grad = logits_c.new_empty(0, dtype=torch.float32)

            has_ig = ig_flat is not None and is_bg_ig is not None and ig_flat.numel() > 0
            if has_ig:
                z_ig = flat_logits[ig_flat].float()
                p_ig = z_ig.sigmoid()
                w_bg_ig = 0.75 * p_ig.square() + 0.35 * (p_ig - 0.03).clamp(min=0.0)
                l_bg_ig = w_bg_ig * (z_ig.clamp(min=0.0) + (-z_ig.abs()).exp().log1p())
                vfl_sum = vfl_sum - (l_bg_ig * is_bg_ig.float()).sum()

            norm_f = normalizer.float()
            out = vfl_sum / norm_f

        empty_i = logits_c.new_empty(0, dtype=torch.long)
        empty_b = logits_c.new_empty(0, dtype=torch.bool)
        ctx.save_for_backward(
            logits_c,
            pos_flat_idx if has_pos else empty_i,
            win_gk if has_pos else empty_b,
            raw_pos_grad,
            norm_f,
            ig_flat if has_ig else empty_i,
            is_bg_ig if has_ig else empty_b,
        )
        ctx.meta = (has_pos, has_ig, bool(use_compiled and logits_c.is_cuda))
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        if not ctx.needs_input_grad[0]:
            return None, None, None, None, None, None, None, None
        logits_c, pos_flat_idx, win_gk, raw_pos_grad, norm_f, ig_flat, is_bg_ig = ctx.saved_tensors
        has_pos, has_ig, use_comp = ctx.meta
        _, bg_grad_fn = _get_fast_vfl_ops(use_comp)
        scale = grad_out.float() / norm_f
        grad_logits = bg_grad_fn(logits_c, scale)
        grad_flat = grad_logits.view(-1)
        if has_pos:
            pos_grad_gk = (scale * raw_pos_grad).to(dtype=grad_flat.dtype)
            has_z0 = win_gk & (pos_flat_idx == 0)
            true_g0 = torch.where(
                has_z0.any(),
                (pos_grad_gk.float() * has_z0.float()).sum().to(dtype=grad_flat.dtype),
                grad_flat[0],
            )
            grad_flat.scatter_(0, torch.where(win_gk, pos_flat_idx, 0).reshape(-1), pos_grad_gk.reshape(-1))
            grad_flat[0:1] = true_g0
        if has_ig:
            cur_ig = grad_flat[ig_flat]
            grad_flat[ig_flat] = torch.where(is_bg_ig, torch.zeros_like(cur_ig), cur_ig)
        return grad_logits, None, None, None, None, None, None, None


def _semantic_focal_bce_core(semantic: torch.Tensor, truth: torch.Tensor) -> torch.Tensor:
    sem_f = semantic.float()
    with torch.no_grad():
        s_prob = sem_f.detach().sigmoid()
        s_weight = torch.where(truth > 0.0, 0.75 * (1.0 - s_prob).square(), 0.25 * s_prob.square())
    return F.binary_cross_entropy_with_logits(sem_f, truth, weight=s_weight, reduction="sum") / truth.sum().clamp(
        min=1.0
    )


def _compute_box_bounds_u(rb_sub: torch.Tensor, pb_sub: torch.Tensor):
    gt_w = (rb_sub[..., 2:3] - rb_sub[..., 0:1]).clamp(min=1e-4)
    gt_h = (rb_sub[..., 3:4] - rb_sub[..., 1:2]).clamp(min=1e-4)
    ux0 = (pb_sub[..., 0:1] - rb_sub[..., 0:1]) / gt_w
    ux1 = (pb_sub[..., 2:3] - rb_sub[..., 0:1]) / gt_w
    uy0 = (pb_sub[..., 1:2] - rb_sub[..., 1:2]) / gt_h
    uy1 = (pb_sub[..., 3:4] - rb_sub[..., 1:2]) / gt_h
    return ux0, ux1, uy0, uy1


def _mask_iou_from_logits(
    z_det: torch.Tensor,
    truth_sub: torch.Tensor,
    grid_u: torch.Tensor,
    ux0: torch.Tensor,
    ux1: torch.Tensor,
    uy0: torch.Tensor,
    uy1: torch.Tensor,
) -> torch.Tensor:
    r = grid_u.shape[0]
    in_x = (grid_u[None, None, :] >= ux0) & (grid_u[None, None, :] <= ux1)
    in_y = (grid_u[None, None, :] >= uy0) & (grid_u[None, None, :] <= uy1)
    in_box = (in_y[:, :, :, None] & in_x[:, :, None, :]).reshape(z_det.shape[0], z_det.shape[1], r * r)
    m_fg = ((z_det > 0.0) & in_box).float()
    t_flat_d = truth_sub.flatten(1)[:, None, :]
    inter = (m_fg * t_flat_d).sum(-1)
    union = m_fg.sum(-1) + t_flat_d.sum(-1) - inter
    return (inter / union.clamp(min=1e-6)).clamp(0.0, 1.0)


def _mask_logits_loss_tail_bounds(
    z_main: torch.Tensor,
    z_cal: torch.Tensor,
    truth_g: torch.Tensor,
    bw_g: torch.Tensor,
    mw_gk: torch.Tensor,
    mask_norm: torch.Tensor,
    mask_iou_tgt_gk: torch.Tensor | None = None,
    interval_cal: bool = False,
    grid_u: torch.Tensor | None = None,
    ux0: torch.Tensor | None = None,
    ux1: torch.Tensor | None = None,
    uy0: torch.Tensor | None = None,
    uy1: torch.Tensor | None = None,
    clean_proto_cal: bool = False,
) -> torch.Tensor:
    m_prob = z_main.sigmoid()
    t_flat = truth_g.flatten(1)[:, None, :]
    w_flat = bw_g.flatten(1)[:, None, :]
    bce = (F.binary_cross_entropy_with_logits(z_main, t_flat.expand_as(z_main), reduction="none") * w_flat).mean(-1)
    t_sum = t_flat.sum(-1)
    dice = 1.0 - (2.0 * (m_prob * t_flat).sum(-1) + 1.0) / (m_prob.sum(-1) + t_sum + 1.0)
    per_inst = bce + 0.75 * dice
    if mask_iou_tgt_gk is not None:
        fg_bool = z_main.detach() > 0.0
        if grid_u is not None and ux0 is not None and ux1 is not None and uy0 is not None and uy1 is not None:
            r = grid_u.shape[0]
            in_x = (grid_u[None, None, :] >= ux0) & (grid_u[None, None, :] <= ux1)
            in_y = (grid_u[None, None, :] >= uy0) & (grid_u[None, None, :] <= uy1)
            fg_bool = fg_bool & (in_y[:, :, :, None] & in_x[:, :, None, :]).reshape(
                z_main.shape[0], z_main.shape[1], r * r
            )
        fg_det = fg_bool.float()
        fg_cnt = fg_det.sum(-1)
        cal_prob = z_cal.sigmoid() if clean_proto_cal else m_prob
        pred_maskness = (cal_prob * fg_det).sum(-1) / fg_cnt.clamp(min=1.0)
        valid_fg = (fg_cnt >= 4.0).float()
        if interval_cal:
            ub = torch.where(mask_iou_tgt_gk >= 0.72, torch.ones_like(mask_iou_tgt_gk), 0.50 + 0.50 * mask_iou_tgt_gk)
            lb = 0.48 + 0.46 * mask_iou_tgt_gk
            excess = (pred_maskness - ub).clamp(min=0.0) + (lb - pred_maskness).clamp(min=0.0)
            cal_loss = F.smooth_l1_loss(excess, torch.zeros_like(excess), beta=0.04, reduction="none") * valid_fg
            per_inst = per_inst + 0.20 * cal_loss
        else:
            tgt_maskness = 0.50 + 0.46 * mask_iou_tgt_gk
            cal_loss = F.smooth_l1_loss(pred_maskness, tgt_maskness, beta=0.05, reduction="none") * valid_fg
            per_inst = per_inst + 0.25 * cal_loss
    return (per_inst * mw_gk).sum() / mask_norm


def _pointrend_logits_tail(
    logits_p: torch.Tensor,
    pr_truth_g: torch.Tensor,
    pr_gate_g: torch.Tensor,
    mw_gk: torch.Tensor,
    mask_norm: torch.Tensor,
) -> torch.Tensor:
    tgt_g = pr_truth_g.float()[:, None, :].expand_as(logits_p)
    bce_p = F.binary_cross_entropy_with_logits(logits_p, tgt_g, reduction="none").mean(dim=2)
    return (bce_p * pr_gate_g.float()[:, None] * mw_gk).sum() / mask_norm


def _kd_mask_logits_tail(
    s_logits: torch.Tensor,
    t_logits: torch.Tensor,
    truth_g: torch.Tensor,
    win_gk: torch.Tensor,
    denom: torch.Tensor,
    bw_g: torch.Tensor | None = None,
    kd_v2: bool = False,
    gt_area_g: torch.Tensor | None = None,
) -> torch.Tensor:
    t_flat = truth_g.flatten(1)[:, None, :]
    t_sum = t_flat.sum(-1)
    with torch.no_grad():
        t_mask_prob = t_logits.sigmoid()
        t_fg = (t_mask_prob > 0.5).float()
        t_inter = (t_fg * t_flat).sum(-1)
        t_union = t_fg.sum(-1) + t_sum - t_inter
        t_miou = (t_inter / t_union.clamp(min=1e-6)).clamp(0.0, 1.0)

        s_prob_det = s_logits.detach().sigmoid()
        s_fg = (s_prob_det > 0.5).float()
        s_inter = (s_fg * t_flat).sum(-1)
        s_union = s_fg.sum(-1) + t_sum - s_inter
        s_miou = (s_inter / s_union.clamp(min=1e-6)).clamp(0.0, 1.0)

        if kd_v2:
            surpass_gate = ((t_miou - s_miou + 0.025) / 0.05).clamp(min=0.0, max=1.0)
            if gt_area_g is not None:
                is_sm = (gt_area_g < 1024.0).view(-1, 1)
                miou_min = torch.where(is_sm, 0.20, 0.30)
                miou_span = torch.where(is_sm, 0.48, 0.60)
                sm_boost = torch.where(is_sm, 1.60, 1.00)
                kd_inst_w = ((t_miou - miou_min) / miou_span).clamp(min=0.0, max=1.0) * surpass_gate * sm_boost * win_gk.float()
            else:
                kd_inst_w = ((t_miou - 0.30) / 0.60).clamp(min=0.0, max=1.0) * surpass_gate * win_gk.float()
        else:
            surpass_gate = ((t_miou - s_miou + 0.03) / 0.06).clamp(min=0.0, max=1.0)
            kd_inst_w = ((t_miou - 0.45) / 0.55).clamp(min=0.0, max=1.0) * surpass_gate * win_gk.float()

        if bw_g is not None:
            bw_flat = bw_g.flatten(1)
            bw_norm = bw_flat / bw_flat.mean(dim=-1, keepdim=True).clamp(min=1e-6)
            kd_pix_w = kd_inst_w.unsqueeze(-1) * bw_norm[:, None, :]
        else:
            bw_flat = None
            kd_pix_w = kd_inst_w.unsqueeze(-1)

        if kd_v2 and bw_flat is not None:
            # Unclamp 3px boundary band so teacher actively erases student concave bleed & sharpens contours!
            is_edge = (bw_flat[:, None, :] > 1.05) & (t_miou.unsqueeze(-1) > s_miou.unsqueeze(-1) + 0.005)
            core_target = torch.where(
                t_flat >= 0.75,
                torch.maximum(t_mask_prob, s_prob_det.clamp(max=0.95)),
                torch.where(t_flat <= 0.25, torch.minimum(t_mask_prob, s_prob_det.clamp(min=0.05)), t_mask_prob),
            )
            t_target = torch.where(is_edge, t_mask_prob, core_target)
        else:
            t_target = torch.where(
                t_flat >= 0.75,
                torch.maximum(t_mask_prob, s_prob_det.clamp(max=0.95)),
                torch.where(t_flat <= 0.25, torch.minimum(t_mask_prob, s_prob_det.clamp(min=0.05)), t_mask_prob),
            )
    bce_kd = (F.binary_cross_entropy_with_logits(s_logits, t_target, reduction="none") * kd_pix_w).sum() / denom
    s_prob = s_logits.sigmoid()
    soft_dice = 1.0 - (2.0 * (s_prob * t_target).sum(-1) + 1.0) / (s_prob.sum(-1) + t_target.sum(-1) + 1.0)
    inst_den = (denom / float(max(1, s_logits.shape[-1]))).clamp(min=1.0)
    dice_kd = (soft_dice * kd_inst_w).sum() / inst_den
    return bce_kd + (0.45 if kd_v2 else 0.30) * dice_kd


def _center_proto_flat(ortho_src: torch.Tensor, center: bool) -> torch.Tensor:
    p_flat = ortho_src.float().flatten(2)
    if center:
        p_flat = p_flat - p_flat.mean(dim=2, keepdim=True)
    return p_flat


def _dense_kl_cls_core(
    s_logits: torch.Tensor,
    t_logits: torch.Tensor,
    wanted_1: torch.Tensor,
    st_iou: torch.Tensor,
    self_kd: bool,
    kd_v2: bool = False,
) -> torch.Tensor:
    sl_s = s_logits.float()
    with torch.no_grad():
        tp_raw = t_logits.float().sigmoid()
        if kd_v2:
            # Preserve teacher's superior anchor-quality ranking on positives instead of overwriting with wanted_1!
            tp_pos = torch.where(tp_raw > wanted_1, 0.45 * wanted_1 + 0.55 * tp_raw, wanted_1)
            tp = torch.where(wanted_1 > 0.0, tp_pos, tp_raw * (0.72 + 0.28 * st_iou))
        elif self_kd:
            tp = torch.where(wanted_1 > 0.0, wanted_1, tp_raw * (0.75 + 0.25 * st_iou))
        else:
            tp = torch.where(wanted_1 > 0.0, torch.maximum(tp_raw, wanted_1), tp_raw * (0.40 + 0.60 * st_iou))
        sp = sl_s.detach().sigmoid()
        diff2 = (tp - sp).square()
        ent_t = -(tp * tp.clamp(min=1e-7).log() + (1.0 - tp) * (1.0 - tp).clamp(min=1e-7).log())
        kl_den = diff2.sum().clamp(min=1.0)
        ent_sum = (ent_t * diff2).sum()
    bce_kd = F.binary_cross_entropy_with_logits(sl_s, tp, weight=diff2, reduction="sum")
    return (bce_kd - ent_sum) / kl_den


_COMPILED_CRITERION_OPS: dict = {}


def _get_criterion_ops(use_compiled: bool):
    if not use_compiled:
        return _vfl_bce_core_sum, _semantic_focal_bce_core, _dense_kl_cls_core
    if "vfl" not in _COMPILED_CRITERION_OPS:
        torch._dynamo.config.cache_size_limit = max(64, int(torch._dynamo.config.cache_size_limit))
        _COMPILED_CRITERION_OPS["vfl"] = torch.compile(_vfl_bce_core_sum)
        _COMPILED_CRITERION_OPS["sem"] = torch.compile(_semantic_focal_bce_core)
        _COMPILED_CRITERION_OPS["kl"] = torch.compile(_dense_kl_cls_core)
    return _COMPILED_CRITERION_OPS["vfl"], _COMPILED_CRITERION_OPS["sem"], _COMPILED_CRITERION_OPS["kl"]


def _get_fast_vfl_ops(use_compiled: bool):
    if not use_compiled:
        return _vfl_bg_sum_core, _vfl_bg_grad_core
    if "vfl_bg_sum" not in _COMPILED_CRITERION_OPS:
        torch._dynamo.config.cache_size_limit = max(64, int(torch._dynamo.config.cache_size_limit))
        _COMPILED_CRITERION_OPS["vfl_bg_sum"] = torch.compile(_vfl_bg_sum_core, dynamic=True)
        _COMPILED_CRITERION_OPS["vfl_bg_grad"] = torch.compile(_vfl_bg_grad_core, dynamic=True)
    return _COMPILED_CRITERION_OPS["vfl_bg_sum"], _COMPILED_CRITERION_OPS["vfl_bg_grad"]


def _get_fast_mask_ops(use_compiled: bool):
    if not use_compiled:
        return (
            _mask_iou_from_logits,
            _mask_logits_loss_tail_bounds,
            _pointrend_logits_tail,
            _kd_mask_logits_tail,
            _center_proto_flat,
        )
    if "mask_iou_fast" not in _COMPILED_CRITERION_OPS:
        torch._dynamo.config.cache_size_limit = max(64, int(torch._dynamo.config.cache_size_limit))
        _COMPILED_CRITERION_OPS["mask_iou_fast"] = torch.compile(_mask_iou_from_logits, dynamic=True)
        _COMPILED_CRITERION_OPS["mask_tail_bounds"] = torch.compile(_mask_logits_loss_tail_bounds, dynamic=True)
        _COMPILED_CRITERION_OPS["pr_tail"] = torch.compile(_pointrend_logits_tail, dynamic=True)
        _COMPILED_CRITERION_OPS["kd_mask_tail"] = torch.compile(_kd_mask_logits_tail, dynamic=True)
        _COMPILED_CRITERION_OPS["center_proto"] = torch.compile(_center_proto_flat, dynamic=True)
    return (
        _COMPILED_CRITERION_OPS["mask_iou_fast"],
        _COMPILED_CRITERION_OPS["mask_tail_bounds"],
        _COMPILED_CRITERION_OPS["pr_tail"],
        _COMPILED_CRITERION_OPS["kd_mask_tail"],
        _COMPILED_CRITERION_OPS["center_proto"],
    )


def _aligned_ciou_nd(boxes1: torch.Tensor, boxes2: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """N-D elementwise CIoU over [..., 4] xyxy boxes without flatten/view reshapes."""
    x1 = torch.maximum(boxes1[..., 0], boxes2[..., 0])
    y1 = torch.maximum(boxes1[..., 1], boxes2[..., 1])
    x2 = torch.minimum(boxes1[..., 2], boxes2[..., 2])
    y2 = torch.minimum(boxes1[..., 3], boxes2[..., 3])
    inter = (x2 - x1).clamp(min=0.0) * (y2 - y1).clamp(min=0.0)

    w1 = (boxes1[..., 2] - boxes1[..., 0]).clamp(min=eps)
    h1 = (boxes1[..., 3] - boxes1[..., 1]).clamp(min=eps)
    w2 = (boxes2[..., 2] - boxes2[..., 0]).clamp(min=eps)
    h2 = (boxes2[..., 3] - boxes2[..., 1]).clamp(min=eps)
    union = w1 * h1 + w2 * h2 - inter + eps
    iou = inter / union

    cx1 = 0.5 * (boxes1[..., 0] + boxes1[..., 2])
    cy1 = 0.5 * (boxes1[..., 1] + boxes1[..., 3])
    cx2 = 0.5 * (boxes2[..., 0] + boxes2[..., 2])
    cy2 = 0.5 * (boxes2[..., 1] + boxes2[..., 3])
    rho2 = (cx1 - cx2).square() + (cy1 - cy2).square()

    ex1 = torch.minimum(boxes1[..., 0], boxes2[..., 0])
    ey1 = torch.minimum(boxes1[..., 1], boxes2[..., 1])
    ex2 = torch.maximum(boxes1[..., 2], boxes2[..., 2])
    ey2 = torch.maximum(boxes1[..., 3], boxes2[..., 3])
    c2 = (ex2 - ex1).square() + (ey2 - ey1).square() + eps

    v = (4.0 / (math.pi ** 2)) * (torch.atan(w2 / h2) - torch.atan(w1 / h1)).square()
    with torch.no_grad():
        alpha = v / (1.0 - iou + v + eps)
    return iou - (rho2 / c2) - alpha * v


def _branch_reg_core_gk(
    boxes_gt_f: torch.Tensor,
    pred_boxes_gk: torch.Tensor,
    dfl_pred_gk: torch.Tensor,
    anchor_pts_gk: torch.Tensor,
    anchor_strides_gk: torch.Tensor,
    b_scale_det: torch.Tensor,
    cls_q_gk: torch.Tensor,
    mask_w_gk: torch.Tensor,
    win_gk: torch.Tensor,
    edge_loss_weight: float,
    reg_max: int,
):
    win_f = win_gk.float()
    pos_cnt = win_f.sum()
    q_sum = cls_q_gk.sum()
    normalizer = q_sum.clamp(min=1.0)
    pq_mean = q_sum / pos_cnt.clamp(min=1.0)

    truth_boxes_gk = boxes_gt_f[:, None, :].expand_as(pred_boxes_gk)
    ciou_gk = _aligned_ciou_nd(pred_boxes_gk, truth_boxes_gk)

    bs_clamped = b_scale_det[:, 0].clamp(min=0.2, max=4.0)
    s0 = bs_clamped[0:1, None, :]
    s1 = bs_clamped[1:2, None, :]
    s2 = bs_clamped[2:3, None, :]
    scale_mult_gk = torch.where(
        anchor_strides_gk == 8.0, s0, torch.where(anchor_strides_gk == 16.0, s1, s2)
    )
    eff_stride_gk = anchor_strides_gk * scale_mult_gk

    tgt_ltrb_gk = (
        torch.cat((anchor_pts_gk - truth_boxes_gk[..., :2], truth_boxes_gk[..., 2:] - anchor_pts_gk), dim=-1)
        / eff_stride_gk
    )
    loss_dfl_gk = dfl_loss(dfl_pred_gk, tgt_ltrb_gk, reg_max)
    loss_l1_gk = F.smooth_l1_loss(
        pred_boxes_gk / anchor_strides_gk, truth_boxes_gk / anchor_strides_gk, reduction="none"
    ).mean(-1)

    if edge_loss_weight > 0.0:
        gt_wh = (boxes_gt_f[:, 2:] - boxes_gt_f[:, :2]).clamp(min=4.0)
        box_diag = (gt_wh[:, 0] * gt_wh[:, 1]).sqrt()
        scale_ref = ((box_diag.clamp(min=16.0) / 32.0).pow(0.35) * 8.0)[:, None, None]
        loss_edge_gk = F.smooth_l1_loss(
            pred_boxes_gk / scale_ref,
            truth_boxes_gk / scale_ref,
            beta=0.25,
            reduction="none",
        ).mean(-1)
        size_boost = (box_diag.clamp(min=16.0) / 64.0).pow(0.25).clamp(0.85, 1.45)[:, None]
        reg_w_gk = _balanced_weights_gk(cls_q_gk, 0.35) * size_boost
        per_anchor = 4.5 * (1.0 - ciou_gk) + 0.5 * loss_dfl_gk + 0.25 * loss_l1_gk + edge_loss_weight * loss_edge_gk
    else:
        scale_ref = None
        reg_w_gk = _balanced_weights_gk(cls_q_gk, 0.35)
        per_anchor = 4.5 * (1.0 - ciou_gk) + 0.5 * loss_dfl_gk + 0.25 * loss_l1_gk

    regression = (per_anchor * reg_w_gk).sum() / normalizer
    mw_gk = _balanced_weights_gk(mask_w_gk, 0.5)
    mask_norm = mw_gk.sum().clamp(min=1.0)
    return regression, reg_w_gk, scale_ref, mw_gk, mask_norm, normalizer, pq_mean, pos_cnt, win_f


def _vernier_reg_core_gk(
    boxes_gt_f: torch.Tensor,
    v_slot: torch.Tensor,
    reg_w_gk: torch.Tensor,
    v_dfl: torch.Tensor,
    v_ref: torch.Tensor,
    v_stp: torch.Tensor,
    mid_b: torch.Tensor | None,
    scale_ref: torch.Tensor | None,
    normalizer: torch.Tensor,
    edge_loss_weight: float,
    v_bins: int,
):
    vernier_valid_gk = (v_slot >= 0).float()
    rw_v = reg_w_gk * vernier_valid_gk
    tb_exp = boxes_gt_f[:, None, None, :].expand_as(v_ref)
    nu_star = torch.cat((v_ref[..., :2] - tb_exp[..., :2], tb_exp[..., 2:] - v_ref[..., 2:]), dim=-1) / v_stp
    tgt_p = (nu_star + 2.0) * ((v_bins - 1.0) / 4.0)
    loss_vdfl = dfl_loss(v_dfl, tgt_p, v_bins).mean(dim=2)
    v_add = (0.5 * loss_vdfl * rw_v).sum() / normalizer
    if mid_b is not None:
        truth_boxes_gk = boxes_gt_f[:, None, :].expand_as(mid_b)
        mid_ciou = _aligned_ciou_nd(mid_b, truth_boxes_gk)
        mid_term = 1.0 - mid_ciou
        if scale_ref is not None:
            mid_edge = F.smooth_l1_loss(
                mid_b / scale_ref, truth_boxes_gk / scale_ref, beta=0.25, reduction="none"
            ).mean(-1)
            mid_term = mid_term + 0.25 * edge_loss_weight * mid_edge
        v_add = v_add + (0.35 * mid_term * rw_v).sum() / normalizer
    return v_add, vernier_valid_gk


def _vote_reg_core_gk(
    pos_logits_gk: torch.Tensor,
    win_gk: torch.Tensor,
    pred_boxes_gk: torch.Tensor,
    boxes_gt_f: torch.Tensor,
    coef_gk: torch.Tensor,
    reg_w_gk_det: torch.Tensor,
    mw_gk_det: torch.Tensor,
    normalizer: torch.Tensor,
    regression: torch.Tensor,
    v2_clean_cal: bool,
    v2_vote_loss: bool,
):
    with torch.no_grad():
        pos_scores_gk = pos_logits_gk.sigmoid()
        raw_vw_gk = torch.where(win_gk, pos_scores_gk.pow(4.0) + 1e-6, 0.0)
        vw_sum_g = raw_vw_gk.sum(dim=1, keepdim=True)
        vw_gk = raw_vw_gk / vw_sum_g.clamp(min=1e-6)
        hm_f_g = (vw_sum_g > 0.0).float()
    if v2_clean_cal:
        gt_rw = (reg_w_gk_det * vw_gk).sum(dim=1)
        voted_boxes = (pred_boxes_gk * vw_gk.unsqueeze(-1)).sum(dim=1)
        v_ciou = _aligned_ciou_nd(voted_boxes, boxes_gt_f)
        v_reg = (4.5 * (1.0 - v_ciou) * gt_rw).sum() / normalizer
        regression = 0.88 * regression + 0.12 * v_reg
        v_weights = (mw_gk_det * vw_gk).sum(dim=1, keepdim=True)
        v_norm = v_weights.sum().clamp(min=1.0)
    elif v2_vote_loss:
        voted_boxes = (pred_boxes_gk * vw_gk.unsqueeze(-1)).sum(dim=1)
        v_ciou = _aligned_ciou_nd(voted_boxes, boxes_gt_f)
        v_norm = hm_f_g.sum().clamp(min=1.0)
        regression = regression + 0.50 * ((1.0 - v_ciou) * hm_f_g.squeeze(1)).sum() / v_norm
        v_weights = hm_f_g
    else:
        v_weights = hm_f_g
        v_norm = hm_f_g.sum().clamp(min=1.0)
    voted_coefs = (coef_gk * vw_gk.unsqueeze(-1)).sum(dim=1, keepdim=True)
    return regression, voted_coefs, v_weights, v_norm


def _get_branch_glue_ops(use_compiled: bool):
    if not use_compiled:
        return _branch_reg_core_gk, _vernier_reg_core_gk, _vote_reg_core_gk
    if "branch_reg_gk" not in _COMPILED_CRITERION_OPS:
        torch._dynamo.config.cache_size_limit = max(64, int(torch._dynamo.config.cache_size_limit))
        _COMPILED_CRITERION_OPS["branch_reg_gk"] = torch.compile(_branch_reg_core_gk, dynamic=True)
        _COMPILED_CRITERION_OPS["vernier_reg_gk"] = torch.compile(_vernier_reg_core_gk, dynamic=True)
        _COMPILED_CRITERION_OPS["vote_reg_gk"] = torch.compile(_vote_reg_core_gk, dynamic=True)
    return (
        _COMPILED_CRITERION_OPS["branch_reg_gk"],
        _COMPILED_CRITERION_OPS["vernier_reg_gk"],
        _COMPILED_CRITERION_OPS["vote_reg_gk"],
    )


def _get_assign_op(use_compiled: bool):
    if not use_compiled:
        return _assign_score_matrix
    if "assign" not in _COMPILED_CRITERION_OPS:
        torch._dynamo.config.cache_size_limit = max(64, int(torch._dynamo.config.cache_size_limit))
        _COMPILED_CRITERION_OPS["assign"] = torch.compile(_assign_score_matrix, dynamic=True)
    return _COMPILED_CRITERION_OPS["assign"]


def _get_mask_tail_op(use_compiled: bool):
    if not use_compiled:
        return _mask_logits_loss_tail
    if "mask_tail" not in _COMPILED_CRITERION_OPS:
        torch._dynamo.config.cache_size_limit = max(64, int(torch._dynamo.config.cache_size_limit))
        _COMPILED_CRITERION_OPS["mask_tail"] = torch.compile(_mask_logits_loss_tail, dynamic=True)
    return _COMPILED_CRITERION_OPS["mask_tail"]


def _mask_chunk_loss(
    coeff: torch.Tensor,
    all_gt_rois: torch.Tensor,
    matched_idx: torch.Tensor,
    truth: torch.Tensor,
    b_weight: torch.Tensor,
    mask_w: torch.Tensor,
    mask_norm: torch.Tensor,
    mask_iou_tgt: torch.Tensor | None = None,
    interval_cal: bool = False,
    in_box_mask: torch.Tensor | None = None,
    clean_proto_cal: bool = False,
) -> torch.Tensor:
    rois = all_gt_rois[matched_idx]
    mask_logits = torch.einsum("nc,nchw->nhw", coeff.float(), rois.float())
    m_prob = mask_logits.sigmoid()
    bce = (F.binary_cross_entropy_with_logits(mask_logits, truth, reduction="none") * b_weight).mean((1, 2))
    dice = 1.0 - (2.0 * (m_prob * truth).sum((1, 2)) + 1.0) / (m_prob.sum((1, 2)) + truth.sum((1, 2)) + 1.0)
    per_inst = bce + 0.75 * dice
    if mask_iou_tgt is not None:
        fg_det = (mask_logits.detach() > 0.0).float()
        if in_box_mask is not None:
            fg_det = fg_det * in_box_mask
        fg_cnt = fg_det.sum((1, 2))
        cal_prob = (
            torch.einsum("nc,nchw->nhw", coeff.float(), rois.detach().float()).sigmoid()
            if clean_proto_cal
            else m_prob
        )
        pred_maskness = (cal_prob * fg_det).sum((1, 2)) / fg_cnt.clamp(min=1.0)
        valid_fg = (fg_cnt >= 4.0).float()
        if interval_cal:
            ub = torch.where(mask_iou_tgt >= 0.72, torch.ones_like(mask_iou_tgt), 0.50 + 0.50 * mask_iou_tgt)
            lb = 0.48 + 0.46 * mask_iou_tgt
            excess = (pred_maskness - ub).clamp(min=0.0) + (lb - pred_maskness).clamp(min=0.0)
            cal_loss = F.smooth_l1_loss(excess, torch.zeros_like(excess), beta=0.04, reduction="none") * valid_fg
            per_inst = per_inst + 0.20 * cal_loss
        else:
            tgt_maskness = 0.50 + 0.46 * mask_iou_tgt
            cal_loss = F.smooth_l1_loss(pred_maskness, tgt_maskness, beta=0.05, reduction="none") * valid_fg
            per_inst = per_inst + 0.25 * cal_loss
    return (per_inst * mask_w).sum() / mask_norm


def _pointrend_chunk_loss(
    coeff: torch.Tensor,
    all_gt_pts: torch.Tensor,
    matched_idx: torch.Tensor,
    pr_truth: torch.Tensor,
    pr_gate: torch.Tensor,
    mask_w: torch.Tensor,
    mask_norm: torch.Tensor,
) -> torch.Tensor:
    gate = pr_gate[matched_idx]
    pts_p = all_gt_pts[matched_idx].float()
    tgt_p = pr_truth[matched_idx].float()
    logits_p = torch.einsum("nc,ncp->np", coeff.float(), pts_p)
    bce_p = F.binary_cross_entropy_with_logits(logits_p, tgt_p, reduction="none").mean(dim=1)
    return (bce_p * gate * mask_w).sum() / mask_norm


def _kd_mask_chunk_loss(
    s_coef: torch.Tensor,
    all_gt_rois: torch.Tensor,
    t_coef: torch.Tensor,
    t_gt_rois: torch.Tensor,
    matched_idx: torch.Tensor,
    truth: torch.Tensor,
    total_count: int,
) -> torch.Tensor:
    s_rois = all_gt_rois[matched_idx].float()
    s_mask_logits = torch.einsum("nc,nchw->nhw", s_coef.float(), s_rois)
    with torch.no_grad():
        t_rois = t_gt_rois[matched_idx].float()
        t_mask_prob = torch.einsum("nc,nchw->nhw", t_coef.float(), t_rois).sigmoid()
        t_fg = (t_mask_prob > 0.5).float()
        t_inter = (t_fg * truth).sum((1, 2))
        t_union = t_fg.sum((1, 2)) + truth.sum((1, 2)) - t_inter
        t_miou = (t_inter / t_union.clamp(min=1e-6)).clamp(0.0, 1.0)

        s_prob_det = s_mask_logits.detach().sigmoid()
        s_fg = (s_prob_det > 0.5).float()
        s_inter = (s_fg * truth).sum((1, 2))
        s_union = s_fg.sum((1, 2)) + truth.sum((1, 2)) - s_inter
        s_miou = (s_inter / s_union.clamp(min=1e-6)).clamp(0.0, 1.0)

        # Oracle surpass gate: step out of the way once student mask mIoU surpasses frozen teacher
        surpass_gate = ((t_miou - s_miou + 0.03) / 0.06).clamp(min=0.0, max=1.0)
        kd_w = (((t_miou - 0.45) / 0.55).clamp(min=0.0, max=1.0) * surpass_gate)[:, None, None]

        # Truth-consistency gate: refine soft boundaries without damping confident GT interior/exterior
        t_target = torch.where(
            truth >= 0.75,
            torch.maximum(t_mask_prob, s_prob_det.clamp(max=0.95)),
            torch.where(truth <= 0.25, torch.minimum(t_mask_prob, s_prob_det.clamp(min=0.05)), t_mask_prob),
        )
    return (F.binary_cross_entropy_with_logits(s_mask_logits, t_target, reduction="none") * kd_w).sum() / (
        total_count * s_rois.shape[-2] * s_rois.shape[-1]
    )


def project_dfl_bins(
    probabilities: torch.Tensor,
    source_scale: torch.Tensor,
    student_scale: torch.Tensor,
) -> torch.Tensor:
    """Project [N, 4, K] decode-temperature DFL probabilities from source_scale onto student_scale."""
    bins = torch.arange(probabilities.shape[-1], dtype=torch.float32, device=probabilities.device)
    hi_b = float(len(bins) - 1)
    position = bins * (source_scale.float() / student_scale.float().clamp(min=0.2)).unsqueeze(-1)
    position = torch.nan_to_num(position, nan=0.0, posinf=hi_b, neginf=0.0).clamp(0.0, hi_b).expand_as(probabilities)
    left = position.floor().long().clamp(0, len(bins) - 1)
    right = (left + 1).clamp_max(len(bins) - 1)
    fraction = position - left.float()
    result = torch.zeros_like(probabilities, dtype=torch.float32)
    result.scatter_add_(-1, left, probabilities.float() * (1.0 - fraction))
    result.scatter_add_(-1, right, probabilities.float() * fraction)
    return result


@torch.no_grad()
def project_decoded_then_temper(
    view_logits: list[torch.Tensor] | tuple[torch.Tensor, ...],
    view_scales: list[torch.Tensor] | tuple[torch.Tensor, ...],
    view_weights: list[torch.Tensor] | tuple[torch.Tensor, ...],
    student_scale: torch.Tensor,
    temperature: float = 1.5,
) -> torch.Tensor:
    """Project each view at decode temperature 1.0 onto student_scale, mix with geometry weights, then temper to 1/T."""
    mixed = torch.zeros_like(view_logits[0], dtype=torch.float32)
    s_sc = student_scale.float().clamp(min=0.2)
    for logits, scale, weight in zip(view_logits, view_scales, view_weights):
        decoded = F.softmax(logits.float(), dim=-1)
        mixed.add_(weight.float() * project_dfl_bins(decoded, scale.float(), s_sc))
    softened = mixed.clamp_min(0.0).pow(1.0 / float(temperature))
    return softened / softened.sum(dim=-1, keepdim=True).clamp_min(1e-12)


@torch.no_grad()
def matched_birth_bias(
    source_bias: torch.Tensor,
    source_scale: torch.Tensor,
    student_scale: torch.Tensor,
) -> torch.Tensor:
    """Finite birth logits preserving the source's physical mean on an interior student grid."""
    bias = source_bias.double()
    bins = torch.arange(bias.shape[-1], dtype=bias.dtype, device=bias.device)
    desired = (bias.softmax(-1) * bins).sum(-1) * source_scale.double() / student_scale.double()
    if not bool(((desired > 0) & (desired < len(bins) - 1)).all()):
        raise ValueError("The desired birth mean must be inside the representable grid.")

    def mean_at(tilt: torch.Tensor) -> torch.Tensor:
        return ((bias + tilt.unsqueeze(-1) * bins).softmax(-1) * bins).sum(-1)

    low, high = -torch.ones_like(desired), torch.ones_like(desired)
    while bool((mean_at(low) > desired).any()):
        low = low * 2.0
    while bool((mean_at(high) < desired).any()):
        high = high * 2.0
    for _ in range(60):
        mid = (low + high) * 0.5
        below = mean_at(mid) < desired
        low, high = torch.where(below, mid, low), torch.where(below, high, mid)
    return (bias + ((low + high) * 0.5).unsqueeze(-1) * bins).to(source_bias.dtype)


@torch.no_grad()
def apply_teacher_matched_birth_scales_(
    student_model: nn.Module,
    teacher_raw_box_scale: torch.Tensor,
    interior_eps: float = 1e-3,
) -> dict[str, list[list[float]] | float]:
    """Adopt interior teacher box scales on main head while preserving all 8,400 initial detector boxes."""
    head = student_model.head
    bias = torch.stack([p.bias.detach().reshape(4, head.reg_max) for p in head.box_dfl])
    initial = head.box_scale.detach().view(3, 4).clone()
    upper = initial.new_tensor(head.scale_max)[:, None] - float(interior_eps)
    lower = 0.2 + float(interior_eps)
    matched = torch.minimum(
        teacher_raw_box_scale.detach().to(dtype=initial.dtype, device=initial.device).view(3, 4).clamp_min(lower),
        upper,
    )
    tilted = matched_birth_bias(bias, initial, matched)
    head.box_scale.data.copy_(matched.view_as(head.box_scale))
    for layer, value in zip(head.box_dfl, tilted):
        layer.bias.data.copy_(value.flatten())
    bins = torch.arange(head.reg_max, dtype=torch.float32, device=initial.device)
    prior_mean = (bias.float().softmax(-1) * bins).sum(-1) * initial.float()
    tilt_mean = (tilted.float().softmax(-1) * bins).sum(-1) * matched.float()
    strides = initial.new_tensor([8.0, 16.0, 32.0])[:, None]
    max_side_err_px = float(((prior_mean - tilt_mean) * strides).abs().max().item())
    return {
        "matched_effective_scale": matched.detach().cpu().tolist(),
        "max_initial_side_mean_error_px": max_side_err_px,
        "min_birth_bin_probability": float(tilted.float().softmax(-1).min().item()),
    }


class FirstPartySparrowTeacher(nn.Module):
    """100% first-party Apache-2.0 Sparrow-Next EMA teacher with exact zero-cross-term flip + multi-scale TTA."""

    def __init__(
        self,
        checkpoint: str,
        chunk: int = 64,
        flip_tta: bool = True,
        multi_scale_tta: bool = False,
        need_feats: bool = True,
        need_boxes_logits: bool = True,
        fast_prune_anchors: bool = False,
        fp32_geometry: bool = False,
        autocast_dtype: str = "bf16",
        emit_dfl_views: bool = False,
    ):
        super().__init__()
        import copy
        from .next_model import load_next

        self.chunk = chunk
        self.flip_tta = bool(flip_tta)
        self.multi_scale_tta = bool(multi_scale_tta)
        self.need_feats = bool(need_feats)
        self.need_boxes_logits = bool(need_boxes_logits)
        self.fp32_geometry = bool(fp32_geometry)
        self.autocast_dtype = str(autocast_dtype).lower()
        self.emit_dfl_views = bool(emit_dfl_views)
        raw_model, _ = load_next(checkpoint, device="cpu")
        raw_bs = raw_model.head.box_scale.detach().float().view(3, 4).clone()
        bs_max = torch.tensor(raw_model.head.scale_max, dtype=torch.float32)[:, None]
        eff_bs = torch.minimum(raw_bs.clamp(min=0.2), bs_max)
        self.register_buffer("raw_box_scale", raw_bs, persistent=False)
        self.register_buffer("effective_box_scale", eff_bs, persistent=False)
        sem_head = (
            copy.deepcopy(raw_model.semantic_head).eval()
            if getattr(raw_model, "semantic_head", None) is not None
            else None
        )
        if sem_head is not None:
            sem_head.to(memory_format=torch.channels_last)
            for p in sem_head.parameters():
                p.requires_grad_(False)
        # Use L's full native (512, 512, 400) Vernier/BoxProtoSolver anchor budget so crowded Mosaic batches suffer 0.0% degradation
        prune_cfg = None
        model = raw_model.deploy(
            vernier_anchors=prune_cfg,
            solver_anchors=prune_cfg,
            fp16_grid=True,
        )
        model.to(memory_format=torch.channels_last)
        for p in model.parameters():
            p.requires_grad_(False)
        self.model = model
        self.semantic_head = sem_head
        self.neck_channels = (model.config.neck, model.config.neck, model.config.neck)
        self.mask_dim = int(model.config.mask_dim)
        self.provenance = {
            "name": (
                f"First-Party Sparrow-Next Self-Teacher ({Path(checkpoint).name}, "
                f"flip_tta={self.flip_tta}, multi_scale_tta={self.multi_scale_tta})"
            ),
            "checkpoint": str(checkpoint),
            "parameters": sum(p.numel() for p in self.model.parameters()),
            "license": "Apache-2.0",
            "deployed": False,
        }

    def train(self, mode: bool = True):
        return super().train(False)

    def compile_fast(self, dynamic: bool = False):
        self.model.compile_fast(dynamic=dynamic or self.multi_scale_tta)
        return self

    def _run_single(self, images: torch.Tensor):
        from .next_model import NextHeadBranch, _FAST_COMPILED

        inv_std = getattr(self.model, "_deploy_inv_std", None)
        if inv_std is not None:
            normed = torch.addcmul(
                self.model._deploy_neg_mean_std.to(dtype=images.dtype),
                images,
                inv_std.to(dtype=images.dtype),
            )
        else:
            normed = (images - self.model.mean.to(images.dtype)) / self.model.std.to(images.dtype)
        trunk_fns = _FAST_COMPILED.get(self.model)
        if trunk_fns is not None:
            bb_fn, fus_fn, pg_fn = trunk_fns
            act_dt = torch.get_autocast_dtype(normed.device.type) if torch.is_autocast_enabled() else normed.dtype
            ropes, coords = self.model._prefetch_spatial_caches(
                int(normed.shape[-2]), int(normed.shape[-1]), normed.device, act_dt
            )
            maps = bb_fn(normed, ropes) if ropes is not None else bb_fn(normed)
            feats = fus_fn(maps)
            proto = pg_fn(maps[0], feats, coords) if coords is not None else pg_fn(maps[0], feats)
        else:
            maps = self.model.backbone(normed)
            feats = self.model.fusion(maps)
            proto = self.model.proto_gen(maps[0], feats)
        head_fn = None if isinstance(self.model.head, NextHeadBranch) else _FAST_COMPILED.get(self.model.head)
        one, _ = head_fn(feats, proto) if head_fn is not None else self.model.head(feats, proto)
        return feats, one["logits"], one["boxes"], one["coefficients"], proto, one.get("dfl")

    def _align_view(self, images: torch.Tensor, scale_sz: int, flip: bool):
        base_h, base_w = images.shape[-2], images.shape[-1]
        inp = images
        if scale_sz != base_w or scale_sz != base_h:
            inp = F.interpolate(inp, size=(scale_sz, scale_sz), mode="bilinear", align_corners=False)
        if flip:
            inp = inp.flip(-1)
        feats, lf, bf, cf, pf, df = self._run_single(inp)
        n_cls = lf.shape[-1]
        m_dim = cf.shape[-1]
        l_out, b_out, c_out = [], [], []
        off = 0
        rx = float(base_w) / float(scale_sz)
        ry = float(base_h) / float(scale_sz)
        for s in (8, 16, 32):
            hs, ws = scale_sz // s, scale_sz // s
            h0, w0 = base_h // s, base_w // s
            n_s = hs * ws
            sl = slice(off, off + n_s)
            l_map = lf[:, sl].float().reshape(-1, hs, ws, n_cls)
            b_map = bf[:, sl].float().reshape(-1, hs, ws, 4)
            if scale_sz != base_w or scale_sz != base_h:
                b_map = b_map * b_map.new_tensor((rx, ry, rx, ry))
            c_map = cf[:, sl].float().reshape(-1, hs, ws, m_dim)
            if flip:
                l_map = l_map.flip(2)
                b_map = b_map.flip(2)
                x1 = float(base_w) - b_map[..., 2]
                x2 = float(base_w) - b_map[..., 0]
                b_map = torch.stack((x1, b_map[..., 1], x2, b_map[..., 3]), dim=-1)
                c_map = c_map.flip(2)
            p_map = l_map.sigmoid()
            if hs != h0 or ws != w0:
                p_map = F.interpolate(
                    p_map.permute(0, 3, 1, 2), size=(h0, w0), mode="bilinear", align_corners=False
                ).permute(0, 2, 3, 1)
                b_map = F.interpolate(
                    b_map.permute(0, 3, 1, 2), size=(h0, w0), mode="bilinear", align_corners=False
                ).permute(0, 2, 3, 1)
                c_map = F.interpolate(
                    c_map.permute(0, 3, 1, 2), size=(h0, w0), mode="bilinear", align_corners=False
                ).permute(0, 2, 3, 1)
            l_out.append(p_map.reshape(-1, h0 * w0, n_cls))
            b_out.append(b_map.reshape(-1, h0 * w0, 4))
            c_out.append(c_map.reshape(-1, h0 * w0, m_dim))
            off += n_s
        p_proto = pf.float()
        if flip:
            p_proto = p_proto.flip(-1)
        p_h0, p_w0 = base_h // 4, base_w // 4
        if p_proto.shape[-2] != p_h0 or p_proto.shape[-1] != p_w0:
            p_proto = F.interpolate(p_proto, size=(p_h0, p_w0), mode="bilinear", align_corners=False)
        f_aligned = None
        if not flip and self.need_feats:
            f_aligned = [
                f.float()
                if (f.shape[-2] == base_h // s and f.shape[-1] == base_w // s)
                else F.interpolate(f.float(), size=(base_h // s, base_w // s), mode="bilinear", align_corners=False)
                for f, s in zip(feats, (8, 16, 32))
            ]
        d_aligned = df if (not flip and scale_sz == base_w and scale_sz == base_h) else None
        sem_p = None
        if self.semantic_head is not None:
            sem_p = self.semantic_head(feats[0]).float().sigmoid()
            if flip:
                sem_p = sem_p.flip(-1)
            sh0, sw0 = base_h // 8, base_w // 8
            if sem_p.shape[-2] != sh0 or sem_p.shape[-1] != sw0:
                sem_p = F.interpolate(sem_p, size=(sh0, sw0), mode="bilinear", align_corners=False)
        return (
            f_aligned,
            torch.cat(l_out, dim=1),
            torch.cat(b_out, dim=1),
            torch.cat(c_out, dim=1),
            p_proto,
            d_aligned,
            sem_p,
        )

    def _forward_chunk(self, images: torch.Tensor):
        amp_dt = torch.float16 if self.autocast_dtype == "fp16" else torch.bfloat16
        out_dt = amp_dt if images.device.type == "cuda" else torch.float32
        geom_dt = torch.float32 if (self.fp32_geometry or images.device.type != "cuda") else out_dt
        if self.multi_scale_tta:
            base_sz = images.shape[-1]
            ms_sz = max(32, int(round(base_sz * 1.2 / 32.0)) * 32)
            views = (
                [(base_sz, False, 0.30), (base_sz, True, 0.30), (ms_sz, False, 0.20), (ms_sz, True, 0.20)]
                if self.flip_tta
                else [(base_sz, False, 0.60), (ms_sz, False, 0.40)]
            )
            prob_acc = 0.0
            box_num = 0.0
            box_den = 0.0
            feat_acc = None
            feat_w_sum = 0.0
            sem_acc = None
            dfl_base = None
            coefs_cat, protos_cat = [], []
            for sz, fl, wt in views:
                f_v, pr_v, bx_v, cf_v, pt_v, df_v, sem_v = self._align_view(images, sz, fl)
                if df_v is not None and dfl_base is None:
                    dfl_base = df_v.to(dtype=geom_dt)
                prob_acc = prob_acc + wt * pr_v
                conf_w = wt * (pr_v.amax(dim=-1, keepdim=True) + 1e-4)
                box_num = box_num + conf_w * bx_v
                box_den = box_den + conf_w
                coefs_cat.append(wt * cf_v)
                protos_cat.append(pt_v.to(dtype=out_dt))
                if sem_v is not None:
                    sem_acc = (wt * sem_v) if sem_acc is None else (sem_acc + wt * sem_v)
                if f_v is not None and self.need_feats:
                    feat_acc = [wt * x for x in f_v] if feat_acc is None else [a + wt * x for a, x in zip(feat_acc, f_v)]
                    feat_w_sum += wt
            feats_ens = [x.div(max(1e-6, feat_w_sum)).to(dtype=out_dt) for x in feat_acc] if feat_acc is not None else None
            logits_ens = torch.logit(prob_acc.clamp(1e-6, 1.0 - 1e-6))
            boxes_ens = box_num / box_den
            coef_ens = torch.cat(coefs_cat, dim=-1)
            proto_ens = torch.cat(protos_cat, dim=1)
            sem_ens = torch.logit(sem_acc.clamp(1e-6, 1.0 - 1e-6)).to(dtype=out_dt) if sem_acc is not None else None
            dfl_views = [(dfl_base, None)] if (self.emit_dfl_views and dfl_base is not None) else None
            return (
                feats_ens,
                logits_ens.to(dtype=geom_dt),
                boxes_ens.to(dtype=geom_dt),
                coef_ens.to(dtype=geom_dt),
                proto_ens,
                dfl_base,
                sem_ens,
                dfl_views,
            )
        if not self.flip_tta:
            feats, l0, b0, c0, p0, d0 = self._run_single(images)
            sem0 = self.semantic_head(feats[0]).to(dtype=out_dt) if self.semantic_head is not None else None
            d0_out = d0.to(dtype=geom_dt) if (self.need_boxes_logits and d0 is not None) else None
            dfl_views = [(d0_out, None)] if (self.emit_dfl_views and d0_out is not None) else None
            return (
                [f.to(dtype=out_dt) for f in feats] if self.need_feats else None,
                l0.to(dtype=geom_dt) if self.need_boxes_logits else None,
                b0.to(dtype=geom_dt) if self.need_boxes_logits else None,
                c0.to(dtype=geom_dt),
                p0.to(dtype=out_dt),
                d0_out,
                sem0,
                dfl_views,
            )
        b_sz = images.shape[0]
        both = torch.cat((images, images.flip(-1)), dim=0)
        if both.is_cuda:
            both = both.contiguous(memory_format=torch.channels_last)
        feats_all, l_all, b_all, c_all, p_all, d_all = self._run_single(both)
        c0, cf = c_all[:b_sz], c_all[b_sz:]
        p0, pf = p_all[:b_sz], p_all[b_sz:]
        d0_raw = d_all[:b_sz] if (self.need_boxes_logits and d_all is not None) else None
        df_raw = d_all[b_sz:] if (self.need_boxes_logits and d_all is not None) else None
        feats = [f[:b_sz].to(dtype=out_dt) for f in feats_all] if self.need_feats else None
        sem_ens = None
        if self.semantic_head is not None:
            sem_all = self.semantic_head(feats_all[0])
            sp0 = sem_all[:b_sz].float().sigmoid()
            spf = sem_all[b_sz:].float().sigmoid().flip(-1)
            sem_ens = torch.logit((0.5 * (sp0 + spf)).clamp(1e-6, 1.0 - 1e-6)).to(dtype=out_dt)

        img_h, img_w = images.shape[-2], images.shape[-1]
        m_dim = cf.shape[-1]
        c_u = []
        off = 0
        if not self.need_boxes_logits:
            for s in (8, 16, 32):
                hl, wl = img_h // s, img_w // s
                n_l = hl * wl
                sl = slice(off, off + n_l)
                c_u.append(cf[:, sl].reshape(-1, hl, wl, m_dim).flip(2).reshape(-1, n_l, m_dim))
                off += n_l
            cf_u = torch.cat(c_u, dim=1)
            pf_u = pf.flip(-1)
            coef_ens = torch.cat((0.5 * c0.float(), 0.5 * cf_u.float()), dim=-1)
            proto_ens = torch.cat((p0.to(dtype=out_dt), pf_u.to(dtype=out_dt)), dim=1)
            return feats, None, None, coef_ens.to(dtype=geom_dt), proto_ens, None, sem_ens, None

        l0, lf = l_all[:b_sz], l_all[b_sz:]
        b0, bf = b_all[:b_sz], b_all[b_sz:]
        n_cls = lf.shape[-1]
        l_u, b_u, d_u = [], [], []
        for s in (8, 16, 32):
            hl, wl = img_h // s, img_w // s
            n_l = hl * wl
            sl = slice(off, off + n_l)
            l_u.append(lf[:, sl].reshape(-1, hl, wl, n_cls).flip(2).reshape(-1, n_l, n_cls))
            bp = bf[:, sl].reshape(-1, hl, wl, 4).flip(2).reshape(-1, n_l, 4)
            x1_u = float(img_w) - bp[..., 2]
            x2_u = float(img_w) - bp[..., 0]
            b_u.append(torch.stack((x1_u, bp[..., 1], x2_u, bp[..., 3]), dim=-1))
            c_u.append(cf[:, sl].reshape(-1, hl, wl, m_dim).flip(2).reshape(-1, n_l, m_dim))
            if df_raw is not None:
                reg_m = df_raw.shape[-1] // 4
                dp = df_raw[:, sl].reshape(-1, hl, wl, 4, reg_m).flip(2)[..., [2, 1, 0, 3], :].reshape(-1, n_l, 4 * reg_m)
                d_u.append(dp)
            off += n_l
        lf_u = torch.cat(l_u, dim=1)
        bf_u = torch.cat(b_u, dim=1)
        cf_u = torch.cat(c_u, dim=1)
        pf_u = pf.flip(-1)

        prob0 = l0.float().sigmoid()
        prob1 = lf_u.float().sigmoid()
        prob_ens = (0.5 * (prob0 + prob1)).clamp(1e-6, 1.0 - 1e-6)
        logits_ens = torch.logit(prob_ens)

        w0 = prob0.amax(dim=-1, keepdim=True) + 1e-4
        w1 = prob1.amax(dim=-1, keepdim=True) + 1e-4
        w_den = (w0 + w1).clamp_min(1e-12)
        boxes_ens = (w0 * b0.float() + w1 * bf_u.float()) / w_den

        dfl_views = None
        if d0_raw is not None and d_u:
            reg_m = d0_raw.shape[-1] // 4
            df_u = torch.cat(d_u, dim=1)
            if self.emit_dfl_views:
                w0_n = (w0 / w_den).to(dtype=geom_dt)
                w1_n = (1.0 - (w0 / w_den)).to(dtype=geom_dt)
                dfl_views = [
                    (d0_raw.to(dtype=geom_dt), w0_n),
                    (df_u.to(dtype=geom_dt), w1_n),
                ]
                d_ens = None
            else:
                p_d0 = F.softmax(d0_raw.float().reshape(b_sz, -1, 4, reg_m) / 1.5, dim=-1)
                p_df = F.softmax(df_u.float().reshape(b_sz, -1, 4, reg_m) / 1.5, dim=-1)
                d_ens = (1.5 * (0.5 * (p_d0 + p_df)).clamp(min=1e-7).log()).reshape(b_sz, -1, 4 * reg_m).to(dtype=geom_dt)
        else:
            d_ens = d0_raw.to(dtype=geom_dt) if d0_raw is not None else None

        # Exact block-diagonal logit average 0.5*(c0^T P0 + cf_u^T Pf_u) with zero cross-terms
        coef_ens = torch.cat((0.5 * c0.float(), 0.5 * cf_u.float()), dim=-1)
        proto_ens = torch.cat((p0.to(dtype=out_dt), pf_u.to(dtype=out_dt)), dim=1)
        return (
            feats,
            logits_ens.to(dtype=geom_dt),
            boxes_ens.to(dtype=geom_dt),
            coef_ens.to(dtype=geom_dt),
            proto_ens,
            d_ens,
            sem_ens,
            dfl_views,
        )

    @torch.no_grad()
    def forward(self, images: torch.Tensor):
        feats_list = [[], [], []] if self.need_feats else None
        logits_list = [] if self.need_boxes_logits else None
        boxes_list = [] if self.need_boxes_logits else None
        dfl_list = [] if self.need_boxes_logits else None
        dfl_views_acc: list[tuple[list[torch.Tensor], list[torch.Tensor | None]]] | None = None
        sem_list = [] if self.semantic_head is not None else None
        coef_list, proto_list = [], []
        use_amp = images.device.type == "cuda"
        amp_dt = torch.float16 if self.autocast_dtype == "fp16" else torch.bfloat16
        with torch.autocast(images.device.type, dtype=amp_dt, enabled=use_amp):
            for sub in images.split(self.chunk):
                f, l, b, c, p, d, sem, dv = self._forward_chunk(sub)
                if feats_list is not None and f is not None:
                    for idx in range(3):
                        feats_list[idx].append(f[idx])
                if logits_list is not None and l is not None:
                    logits_list.append(l)
                if boxes_list is not None and b is not None:
                    boxes_list.append(b)
                if dfl_list is not None and d is not None:
                    dfl_list.append(d)
                if dv is not None:
                    if dfl_views_acc is None:
                        dfl_views_acc = [([], []) for _ in range(len(dv))]
                    for v_idx, (dv_t, wv_t) in enumerate(dv):
                        dfl_views_acc[v_idx][0].append(dv_t)
                        dfl_views_acc[v_idx][1].append(wv_t)
                if sem_list is not None and sem is not None:
                    sem_list.append(sem)
                coef_list.append(c)
                proto_list.append(p)
        protos_out = proto_list[0] if len(proto_list) == 1 else torch.cat(proto_list, dim=0)
        n_proto_blocks = max(1, int(protos_out.shape[1]) // max(1, self.mask_dim))
        res = {
            "coefficients": coef_list[0] if len(coef_list) == 1 else torch.cat(coef_list, dim=0),
            "prototypes": protos_out,
            "proto_block_dims": tuple([self.mask_dim] * n_proto_blocks),
        }
        if logits_list is not None and logits_list:
            res["logits"] = logits_list[0] if len(logits_list) == 1 else torch.cat(logits_list, dim=0)
        if boxes_list is not None and boxes_list:
            res["boxes"] = boxes_list[0] if len(boxes_list) == 1 else torch.cat(boxes_list, dim=0)
        if dfl_list is not None and dfl_list:
            res["dfl"] = dfl_list[0] if len(dfl_list) == 1 else torch.cat(dfl_list, dim=0)
        if dfl_views_acc is not None:
            sc_native = self.effective_box_scale
            sc_flip = sc_native[:, [2, 1, 0, 3]]
            view_scales = (sc_native, sc_flip) if len(dfl_views_acc) == 2 else (sc_native,) * len(dfl_views_acc)
            packed_views = []
            for (d_chunks, w_chunks), sc_v in zip(dfl_views_acc, view_scales):
                d_cat = d_chunks[0] if len(d_chunks) == 1 else torch.cat(d_chunks, dim=0)
                if w_chunks[0] is None:
                    w_cat = None
                else:
                    w_cat = w_chunks[0] if len(w_chunks) == 1 else torch.cat(w_chunks, dim=0)
                packed_views.append((d_cat, sc_v, w_cat))
            res["dfl_views"] = packed_views
        if sem_list is not None and sem_list:
            res["semantic"] = sem_list[0] if len(sem_list) == 1 else torch.cat(sem_list, dim=0)
        if feats_list is not None:
            res["feats"] = [fl[0] if len(fl) == 1 else torch.cat(fl, dim=0) for fl in feats_list]
        return res


class NextCriterion(nn.Module):
    """Complete 3rd-Order Criterion for SparrowNext."""

    def __init__(
        self,
        config,
        resolution: int = 64,
        chunk: int = 256,
        distill_ecdet: bool = False,
        yolo_teacher_channels: tuple | None = None,
        use_checkpoint: bool = True,
        edge_loss_weight: float = 0.0,
        mask_roi_pad: float = 0.0,
        center_ortho: bool = False,
        spectral_ortho: bool = False,
        v2_vote_loss: bool = False,
        v2_mask_vote_only: bool = False,
        v2_clean_cal: bool = False,
        clean_proto_cal: bool = False,
        pointrend_weight: float = 0.0,
        self_kd: bool = False,
        logdet_ortho: float = 0.0,
        solver_mid_weight: float = 0.0,
        mask_loss_weight: float = 2.0,
        feature_teacher_channels: int = 192,
        apache_kd: bool = False,
        homologous_kd: bool = False,
        teacher_proto_dim: int = 0,
        adapter_warmup_steps: int = 0,
        subspace_frac: float = 1.0,
        kd_c5_weight: float = 1.0,
        oracle_coef_weight: float = 0.0,
        denoise_funnel_weight: float = 0.0,
        proto_boundary_weight: float = 0.0,
        kd_v2: bool = False,
        row_ortho_weight: float = 0.0,
        scale_aligned_dfl_kd: bool = False,
        force_proto_projection: bool = False,
    ):
        super().__init__()
        self.config = config
        self.resolution = resolution
        self.chunk = chunk
        self.use_checkpoint = use_checkpoint
        self.edge_loss_weight = float(edge_loss_weight)
        self.mask_roi_pad = float(mask_roi_pad)
        self.center_ortho = bool(center_ortho)
        self.spectral_ortho = bool(spectral_ortho)
        self.v2_vote_loss = bool(v2_vote_loss)
        self.v2_mask_vote_only = bool(v2_mask_vote_only)
        self.v2_clean_cal = bool(v2_clean_cal)
        self.clean_proto_cal = bool(clean_proto_cal)
        self.pointrend_weight = float(pointrend_weight)
        self.self_kd = bool(self_kd)
        self.apache_kd = bool(apache_kd)
        self.homologous_kd = bool(homologous_kd)
        self.teacher_proto_dim = int(max(0, teacher_proto_dim))
        self.adapter_warmup_steps = int(max(0, adapter_warmup_steps))
        self.subspace_frac = float(subspace_frac)
        self.kd_c5_weight = float(kd_c5_weight)
        self.oracle_coef_weight = float(oracle_coef_weight)
        self.denoise_funnel_weight = float(denoise_funnel_weight)
        self.proto_boundary_weight = float(proto_boundary_weight)
        self.kd_v2 = bool(kd_v2)
        self.row_ortho_weight = float(row_ortho_weight)
        self.scale_aligned_dfl_kd = bool(scale_aligned_dfl_kd)
        self.force_proto_projection = bool(force_proto_projection)
        self.register_buffer("_adapter_steps", torch.zeros((), dtype=torch.long), persistent=True)
        self._adapter_steps_cpu = 0
        self.compile_kernels = True
        self.compile_branch_glue = True
        self.logdet_ortho = float(logdet_ortho)
        self.solver_mid_weight = float(solver_mid_weight)
        self.mask_loss_weight = float(mask_loss_weight)
        self.feature_loss = (
            SpatialFeatureLoss(
                config.channels[2:],
                teacher_channels=int(feature_teacher_channels),
                subspace_frac=self.subspace_frac,
                stage_weights=(1.0, self.kd_c5_weight),
                affinity_weight=0.50 if self.apache_kd else 0.0,
            )
            if distill_ecdet
            else None
        )
        if yolo_teacher_channels is not None:
            neck_projs = []
            for tc in yolo_teacher_channels:
                if (self.apache_kd or self.homologous_kd) and 0.0 < self.subspace_frac < 1.0 and tc > config.neck:
                    in_c = min(config.neck, max(16, int(round(config.neck * self.subspace_frac / 8.0)) * 8))
                else:
                    in_c = config.neck
                proj = nn.Conv2d(in_c, tc, 1, bias=False)
                if self.homologous_kd:
                    nn.init.orthogonal_(proj.weight.data.view(tc, in_c))
                neck_projs.append(proj)
            self.neck_projections = nn.ModuleList(neck_projs)
        else:
            self.neck_projections = None
        if self.self_kd and self.neck_projections is not None:
            for proj in self.neck_projections:
                if proj.in_channels == proj.out_channels:
                    nn.init.eye_(proj.weight.data.view(proj.out_channels, proj.in_channels))
        if self.homologous_kd and self.teacher_proto_dim > 0 and (not self.kd_v2 or self.force_proto_projection):
            self.proto_projection = nn.Conv2d(config.mask_dim, self.teacher_proto_dim, 1, bias=False)
            nn.init.orthogonal_(self.proto_projection.weight.data.view(self.teacher_proto_dim, config.mask_dim))
        else:
            self.proto_projection = None

    def _load_from_state_dict(
        self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
    ):
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )
        self._adapter_steps_cpu = int(self._adapter_steps.item())

    @staticmethod
    def _precompute_crowd_dedup(crowd_info: tuple, points: torch.Tensor, n_c: int):
        c_boxes, c_labels, c_batch = crowd_info
        if not len(c_boxes):
            return None
        with torch.no_grad():
            in_crowd = (
                (points[None, :, 0] >= c_boxes[:, 0:1])
                & (points[None, :, 0] <= c_boxes[:, 2:3])
                & (points[None, :, 1] >= c_boxes[:, 1:2])
                & (points[None, :, 1] <= c_boxes[:, 3:4])
            )
            ci, li = in_crowd.nonzero(as_tuple=True)
            if not len(ci):
                empty_l = torch.empty(0, device=points.device, dtype=torch.long)
                return (empty_l, empty_l, empty_l)
            bi = c_batch[ci]
            cl = c_labels[ci]
            n_a = points.shape[0]
            flat_ig = torch.unique((bi * n_a + li) * n_c + cl)
            bi_u = flat_ig.div(n_a * n_c, rounding_mode="floor")
            rem_u = flat_ig.remainder(n_a * n_c)
            li_u = rem_u.div(n_c, rounding_mode="floor")
            cl_u = rem_u.remainder(n_c)
            return (bi_u, li_u, cl_u)

    def _prep_branch_gk(
        self,
        prediction: dict,
        prototypes: torch.Tensor,
        box_scale: torch.Tensor,
        packed,
        topk: int = 10,
        topk2: int | None = None,
    ) -> dict:
        device = prediction["boxes"].device
        g_cnt = len(packed.boxes)
        zero = (
            prediction["boxes"][:1, :1].float().sum() * 0.0
            + prototypes[:1, :1, :1, :1].float().sum() * 0.0
            + prediction["coefficients"][:1, :1].float().sum() * 0.0
            + prediction["dfl"][:1, :1].float().sum() * 0.0
        )
        if g_cnt == 0:
            one_norm = torch.ones((), device=device, dtype=torch.float32)
            return {
                "empty": True,
                "normalizer": one_norm,
                "regression": zero,
                "pq": zero,
                "zero": zero,
            }

        ib_gk, sel_gk, win_gk, cls_q_gk, mask_w_gk, owner = _assign_next_gk(
            prediction, packed, topk=topk, topk2=topk2, use_compiled=self.compile_kernels
        )
        k_sel = sel_gk.shape[1]
        use_glue = (
            self.compile_kernels
            and bool(getattr(self, "compile_branch_glue", True))
            and device.type == "cuda"
        )
        reg_core_fn, vernier_core_fn, vote_core_fn = _get_branch_glue_ops(use_glue)

        boxes_gt_f = packed.boxes.float()
        pred_boxes_gk = prediction["boxes"][ib_gk, sel_gk].float()
        anchor_pts_gk = prediction["points"][sel_gk]
        anchor_strides_gk = prediction["strides"][sel_gk]
        b_scale_det = prediction.get("box_scale", box_scale).detach()
        dfl_pred_gk = prediction["dfl"][ib_gk, sel_gk].float().view(g_cnt, k_sel, 4, self.config.reg_max)

        (
            reg_base,
            reg_w_gk,
            scale_ref,
            mw_gk,
            mask_norm,
            normalizer,
            pq_mean,
            pos_cnt,
            win_f,
        ) = reg_core_fn(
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
            v_bins = int(v_dfl.shape[-1])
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
                v_bins,
            )
            regression = regression + v_add

        coef_gk = prediction["coefficients"][ib_gk, sel_gk].float() * win_f.unsqueeze(-1)
        coef_mid_gk = (
            prediction["coefficients_mid"][ib_gk, sel_gk].float() * win_f.unsqueeze(-1)
            if (self.solver_mid_weight > 0.0 and "coefficients_mid" in prediction and topk == 10)
            else None
        )

        has_vote = (self.v2_vote_loss or self.v2_mask_vote_only or self.v2_clean_cal) and topk == 10
        voted_coefs, v_weights, v_norm = None, None, None
        if has_vote:
            pos_logits_gk = prediction["logits"][ib_gk, sel_gk, packed.labels[:, None]].detach().float()
            regression, voted_coefs, v_weights, v_norm = vote_core_fn(
                pos_logits_gk,
                win_gk,
                pred_boxes_gk,
                boxes_gt_f,
                coef_gk,
                reg_w_gk.detach(),
                mw_gk.detach(),
                normalizer,
                regression,
                self.v2_clean_cal,
                self.v2_vote_loss,
            )

        count = prediction["boxes"].shape[1]
        n_cls = prediction["logits"].shape[2]
        pos_flat_idx = (ib_gk * count + sel_gk) * n_cls + packed.labels[:, None]

        return {
            "empty": False,
            "ib_gk": ib_gk,
            "sel_gk": sel_gk,
            "win_gk": win_gk,
            "win_f": win_f,
            "pos_cnt": pos_cnt,
            "cls_q_gk": cls_q_gk,
            "mw_gk": mw_gk,
            "mask_norm": mask_norm,
            "normalizer": normalizer,
            "pq": pq_mean,
            "regression": regression,
            "pred_boxes_gk": pred_boxes_gk,
            "anchor_strides_gk": anchor_strides_gk,
            "vernier_mid_gk": vernier_mid_gk,
            "vernier_valid_gk": vernier_valid_gk,
            "coef_gk": coef_gk,
            "coef_mid_gk": coef_mid_gk,
            "voted_coefs": voted_coefs,
            "v_weights": v_weights,
            "v_norm": v_norm,
            "owner": owner,
            "pos_flat_idx": pos_flat_idx,
            "zero": zero,
        }

    @staticmethod
    def _prep_crowd_ig_pack(
        crowd_dedup: tuple | None,
        owner: torch.Tensor | None,
        labels: torch.Tensor,
        count: int,
        n_cls: int,
    ):
        if crowd_dedup is None or len(crowd_dedup[0]) == 0:
            return None, None
        bi_u, li_u, cl_u = crowd_dedup
        ig_flat = (bi_u * count + li_u) * n_cls + cl_u
        g_cnt = len(labels)
        if owner is None or g_cnt == 0:
            is_bg = torch.ones_like(ig_flat, dtype=torch.bool)
        else:
            ow = owner[bi_u * count + li_u]
            is_pos = (ow < g_cnt) & (labels[ow.clamp(max=g_cnt - 1)] == cl_u)
            is_bg = ~is_pos
        return ig_flat, is_bg

    def _compute_oracle_coef_loss(
        self,
        all_gt_rois: torch.Tensor,
        truth_rois: torch.Tensor,
        boundary_weights: torch.Tensor,
        b1: dict,
        mask_iou_gk1: torch.Tensor,
        syn_gate: torch.Tensor,
        mask_tail_fn,
    ) -> torch.Tensor:
        """Closed-form Ridge Oracle c* scaffold: Span loss on live prototypes + P-metric cosine vector supervision."""
        device = all_gt_rois.device
        with torch.autocast(device_type=device.type, enabled=False):
            g_cnt, c_dim, h_r, w_r = all_gt_rois.shape
            n_pix = h_r * w_r
            o_chunk = 256
            with torch.no_grad():
                pen_vec = torch.ones(c_dim, device=device, dtype=torch.float32)
                if getattr(self.config, "const_proto", False):
                    pen_vec[-1] = 0.1
                pen_diag = torch.diag(pen_vec)[None]
                eye_c = torch.eye(c_dim, device=device, dtype=torch.float32)[None]

                c_star_list = []
                sigma_list = []
                oiou_list = []
                for gs in range(0, g_cnt, o_chunk):
                    sl = slice(gs, gs + o_chunk)
                    p_det = all_gt_rois[sl].detach().float().flatten(2)
                    w_raw = boundary_weights[sl].float().flatten(1)
                    w_norm = w_raw / w_raw.mean(dim=-1, keepdim=True).clamp(min=1e-6)
                    pw = p_det * (w_norm / float(n_pix)).unsqueeze(1)
                    sig_sub = torch.bmm(pw, p_det.transpose(1, 2))
                    sig_sub = 0.5 * (sig_sub + sig_sub.transpose(1, 2))
                    t_flat = truth_rois[sl].float().flatten(1)
                    z_star = torch.logit(t_flat.mul(0.96).add(0.02))
                    rhs = torch.bmm(pw, z_star.unsqueeze(-1))

                    tr_mean = sig_sub.diagonal(dim1=-2, dim2=-1).mean(dim=-1, keepdim=True).unsqueeze(-1).clamp(min=1e-4)
                    a_mat = sig_sub + (0.04 * tr_mean) * pen_diag
                    chol, info = torch.linalg.cholesky_ex(a_mat, check_errors=False)
                    if bool((info != 0).any()):
                        a_fb = sig_sub + (0.25 * tr_mean).clamp(min=1e-3) * eye_c
                        chol_fb, _ = torch.linalg.cholesky_ex(a_fb, check_errors=False)
                        chol = torch.where((info != 0)[:, None, None], chol_fb, chol)
                    cs_sub = torch.cholesky_solve(rhs, chol).squeeze(-1)

                    z_star_det = torch.bmm(cs_sub.unsqueeze(1), p_det).squeeze(1)
                    o_fg = (z_star_det > 0.0).float()
                    t_bin = (t_flat >= 0.5).float()
                    inter = (o_fg * t_bin).sum(dim=-1, keepdim=True)
                    union = o_fg.sum(dim=-1, keepdim=True) + t_bin.sum(dim=-1, keepdim=True) - inter
                    oiou_sub = (inter / union.clamp(min=1e-6)).clamp(0.0, 1.0)

                    c_star_list.append(cs_sub)
                    sigma_list.append(sig_sub)
                    oiou_list.append(oiou_sub)

                c_star = c_star_list[0] if len(c_star_list) == 1 else torch.cat(c_star_list, dim=0)
                sigma_p = sigma_list[0] if len(sigma_list) == 1 else torch.cat(sigma_list, dim=0)
                oracle_iou = oiou_list[0] if len(oiou_list) == 1 else torch.cat(oiou_list, dim=0)
                has_match = (b1["win_f"].sum(dim=1, keepdim=True) > 0.0).float()
                span_w = has_match * syn_gate * (oracle_iou > 0.35).float()
                span_norm = span_w.sum().clamp(min=1.0)

            span_loss = b1["zero"]
            for gs in range(0, g_cnt, o_chunk):
                sl = slice(gs, gs + o_chunk)
                z_span_sub = torch.bmm(c_star[sl].unsqueeze(1), all_gt_rois[sl].float().flatten(2))
                span_loss = span_loss + mask_tail_fn(
                    z_span_sub, z_span_sub, truth_rois[sl], boundary_weights[sl], span_w[sl], span_norm
                )

            c_pred = b1["coef_gk"].float()
            sc_star = torch.bmm(c_star.unsqueeze(1), sigma_p)
            n_st = (c_star.unsqueeze(1) * sc_star).sum(dim=-1).clamp(min=1e-6).sqrt()

            def _p_cos_dir(c_in: torch.Tensor) -> torch.Tensor:
                sc_in = torch.bmm(c_in, sigma_p)
                num_in = (c_in * sc_star).sum(dim=-1)
                n_in = (c_in * sc_in).sum(dim=-1).clamp(min=1e-6).sqrt()
                return 1.0 - (num_in / (n_in * n_st)).clamp(-1.0, 1.0)

            with torch.no_grad():
                oiou_min = 0.28
                dir_gate = (
                    ((oracle_iou - mask_iou_gk1 - 0.01) / 0.08).clamp(0.0, 1.0)
                    * (oracle_iou > oiou_min).float()
                    * syn_gate
                    * b1["win_f"]
                )
            dir_loss = (_p_cos_dir(c_pred) * dir_gate * b1["mw_gk"]).sum() / b1["mask_norm"]
            if b1.get("coef_mid_gk") is not None and self.solver_mid_weight > 0.0:
                dir_mid = (_p_cos_dir(b1["coef_mid_gk"].float()) * dir_gate * b1["mw_gk"]).sum() / b1["mask_norm"]
                dir_loss = (1.0 - self.solver_mid_weight) * dir_loss + self.solver_mid_weight * dir_mid
            if (
                b1.get("voted_coefs") is not None
                and b1.get("v_weights") is not None
                and b1.get("v_norm") is not None
            ):
                with torch.no_grad():
                    v_gate = dir_gate.amax(dim=1, keepdim=True)
                dir_vote = (
                    _p_cos_dir(b1["voted_coefs"].float()) * v_gate * b1["v_weights"].float()
                ).sum() / b1["v_norm"].clamp(min=1.0)
                dir_loss = 0.82 * dir_loss + 0.18 * dir_vote
            return 0.55 * span_loss + 1.25 * dir_loss

    def _compute_denoise_funnel_loss(
        self,
        denoise_fn,
        packed,
        b1: dict,
        syn_gate: torch.Tensor,
        all_gt_rois: torch.Tensor | None,
        truth_rois: torch.Tensor | None,
        boundary_weights: torch.Tensor | None,
        mask_tail_fn,
    ) -> torch.Tensor:
        """Perturbed-Box Denoising Funnel supervision through shared VernierBoxAlign & BoxProtoSolver weights."""
        with torch.no_grad():
            win_any = (b1["win_f"].amax(dim=1) > 0.0).float()
            best_k = b1["win_f"].argmax(dim=1)
            matched_anc = b1["sel_gk"].gather(1, best_k.unsqueeze(1)).squeeze(1)
            syn_vec = syn_gate.squeeze(-1) * win_any
        if not bool((syn_vec > 0.0).any()):
            return b1["zero"]

        dn_out = denoise_fn(packed.boxes, packed.batch, matched_anc, syn_vec)
        v_loss_tot = b1["zero"]
        v_packs = dn_out.get("vernier", ())
        if v_packs:
            for vp in v_packs:
                w_v = vp["weight"].float() * vp["valid"].float()
                v_norm = w_v.sum().clamp(min=1.0)
                vdfl = vp["vdfl"].float()
                v_ref = vp["ref"].float()
                v_stp = vp["step"].float()
                gt_b = vp["gt_box"].float()
                b_sz, k_vl, n_p, _, v_bins = vdfl.shape
                tb_exp = gt_b.unsqueeze(2).expand_as(v_ref)
                nu_star = torch.cat((v_ref[..., :2] - tb_exp[..., :2], tb_exp[..., 2:] - v_ref[..., 2:]), dim=-1) / v_stp
                tgt_p = (nu_star + 2.0) * ((v_bins - 1.0) / 4.0)
                l_vdfl = (
                    dfl_loss(vdfl.reshape(-1, 4, v_bins), tgt_p.reshape(-1, 4), v_bins)
                    .view(b_sz, k_vl, n_p)
                    .mean(dim=2)
                )
                f_ciou, _ = aligned_ciou(vp["final_box"].float().reshape(-1, 4), gt_b.reshape(-1, 4))
                l_v = 2.0 * (1.0 - f_ciou.view(b_sz, k_vl)) + 0.5 * l_vdfl
                if vp["mid_box"] is not None:
                    m_ciou, _ = aligned_ciou(vp["mid_box"].float().reshape(-1, 4), gt_b.reshape(-1, 4))
                    l_v = l_v + 0.35 * (1.0 - m_ciou.view(b_sz, k_vl))
                v_loss_tot = v_loss_tot + (l_v * w_v).sum() / v_norm
            v_loss_tot = v_loss_tot / float(len(v_packs))

        s_loss = b1["zero"]
        if "solver" in dn_out and all_gt_rois is not None and truth_rois is not None and boundary_weights is not None:
            sp = dn_out["solver"]
            sel_flat = sp["valid"].reshape(-1)
            if bool(sel_flat.any()):
                g_idx = sp["gt_idx"].reshape(-1)[sel_flat]
                w_act = sp["weight"].reshape(-1)[sel_flat].float().unsqueeze(1)
                w_norm = w_act.sum().clamp(min=1.0)
                c_dim = sp["coef"].shape[-1]
                c_act = sp["coef"].reshape(-1, c_dim)[sel_flat].float().unsqueeze(1)
                rois_act = all_gt_rois[g_idx].detach().float().flatten(2)
                t_act = truth_rois[g_idx]
                bw_act = boundary_weights[g_idx]
                z_act = torch.bmm(c_act, rois_act)
                s_loss = mask_tail_fn(z_act, z_act, t_act, bw_act, w_act, w_norm)
                if sp["mid_coef"] is not None and self.solver_mid_weight > 0.0:
                    cm_act = sp["mid_coef"].reshape(-1, c_dim)[sel_flat].float().unsqueeze(1)
                    zm_act = torch.bmm(cm_act, rois_act)
                    sm_loss = mask_tail_fn(zm_act, zm_act, t_act, bw_act, w_act, w_norm)
                    s_loss = (1.0 - self.solver_mid_weight) * s_loss + self.solver_mid_weight * sm_loss
        return 0.50 * v_loss_tot + 0.50 * s_loss

    def _compute_proto_boundary_loss(
        self,
        pb_map: torch.Tensor,
        pb_wb: tuple[torch.Tensor, torch.Tensor],
        packed,
        roi_boxes: torch.Tensor | None,
        all_gt_rois: torch.Tensor | None,
        truth_rois: torch.Tensor | None,
        boundary: torch.Tensor | None,
        crowd_boxes_pack: tuple[torch.Tensor, torch.Tensor] | None,
        input_size: int,
        syn_gate: torch.Tensor | None,
        prototypes: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Pure-linear 1x1 [fg_union, silhouette_edge] prototype probe with sibling/crowd-overlap-safe ROI supervision."""
        device = pb_map.device
        bsz, _, ph, pw = pb_map.shape
        scale_x = float(pw) / float(input_size)
        scale_y = float(ph) / float(input_size)

        with torch.no_grad():
            any_box = torch.zeros((bsz, ph, pw), device=device, dtype=torch.float32)
            gx = torch.arange(pw, device=device, dtype=torch.float32) + 0.5
            gy = torch.arange(ph, device=device, dtype=torch.float32) + 0.5
            box_sets = []
            if roi_boxes is not None and len(roi_boxes) > 0:
                box_sets.append((roi_boxes.float(), packed.batch))
            if crowd_boxes_pack is not None and len(crowd_boxes_pack[0]) > 0:
                box_sets.append(crowd_boxes_pack)
            for bx_all, bi_all in box_sets:
                for st in range(0, len(bx_all), 256):
                    bx = bx_all[st : st + 256]
                    bi = bi_all[st : st + 256]
                    in_x = (gx[None, :] >= (bx[:, 0:1] * scale_x - 1.0)) & (gx[None, :] <= (bx[:, 2:3] * scale_x + 1.0))
                    in_y = (gy[None, :] >= (bx[:, 1:2] * scale_y - 1.0)) & (gy[None, :] <= (bx[:, 3:4] * scale_y + 1.0))
                    rect = (in_y[:, :, None] & in_x[:, None, :]).float()
                    any_box.scatter_reduce_(0, bi[:, None, None].expand_as(rect), rect, reduce="amax", include_self=True)
            bg_mask = (any_box < 0.5).float().unsqueeze(1)

        pb_f = pb_map.float()
        with torch.no_grad():
            p_bg = pb_f.detach().sigmoid()
            w_bg_f = 0.25 * p_bg.square() * bg_mask
        bg_loss = F.binary_cross_entropy_with_logits(
            pb_f, torch.zeros_like(pb_f), weight=w_bg_f, reduction="sum"
        ) / (2.0 * bg_mask.sum().clamp(min=1.0))

        if all_gt_rois is None or truth_rois is None or boundary is None or roi_boxes is None or len(roi_boxes) == 0:
            return bg_loss

        g_cnt, _, r_h, r_w = all_gt_rois.shape
        w_pb, b_pb = pb_wb
        if prototypes is not None:
            # Region sampling is linear in the features, so sampling the probe's own 2-channel map equals applying
            # its 1x1 weights to the sampled prototype regions, without a full-width gradient for every region.
            # The map is recomputed in float32 here so the result keeps the precision of the previous route.
            pb_map32 = F.conv2d(prototypes.float(), w_pb.float()[:, :, None, None], b_pb.float())
            roi_pb = sample_instance_rois(pb_map32, packed.batch, roi_boxes, input_size, r_h)
        else:
            roi_pb = F.conv2d(
                all_gt_rois,
                w_pb.to(dtype=all_gt_rois.dtype)[:, :, None, None],
                b_pb.to(dtype=all_gt_rois.dtype),
            ).float()

        with torch.no_grad():
            sib_mask = torch.zeros((g_cnt, r_h, r_w), device=device, dtype=torch.float32)
            u_x = (torch.arange(r_w, device=device, dtype=torch.float32) + 0.5) / float(r_w)
            u_y = (torch.arange(r_h, device=device, dtype=torch.float32) + 0.5) / float(r_h)
            same_img = packed.batch[:, None] == packed.batch[None, :]
            same_img.fill_diagonal_(False)
            i_g, j_g = same_img.nonzero(as_tuple=True)
            if i_g.numel() > 0:
                rb_i = roi_boxes[i_g].float()
                pb_j = packed.boxes[j_g].float()
                rw = (rb_i[:, 2] - rb_i[:, 0]).clamp(min=1e-4)
                rh = (rb_i[:, 3] - rb_i[:, 1]).clamp(min=1e-4)
                sx0 = (pb_j[:, 0] - rb_i[:, 0]) / rw - 0.02
                sx1 = (pb_j[:, 2] - rb_i[:, 0]) / rw + 0.02
                sy0 = (pb_j[:, 1] - rb_i[:, 1]) / rh - 0.02
                sy1 = (pb_j[:, 3] - rb_i[:, 1]) / rh + 0.02
                hit = (sx1 > 0.0) & (sx0 < 1.0) & (sy1 > 0.0) & (sy0 < 1.0)
                if bool(hit.any()):
                    ih = i_g[hit]
                    for st in range(0, int(ih.numel()), 512):
                        sl = slice(st, st + 512)
                        ox = (u_x[None, :] >= sx0[hit][sl, None]) & (u_x[None, :] <= sx1[hit][sl, None])
                        oy = (u_y[None, :] >= sy0[hit][sl, None]) & (u_y[None, :] <= sy1[hit][sl, None])
                        s_rect = (oy[:, :, None] & ox[:, None, :]).float()
                        sib_mask.scatter_reduce_(
                            0, ih[sl][:, None, None].expand_as(s_rect), s_rect, reduce="amax", include_self=True
                        )
            if crowd_boxes_pack is not None and len(crowd_boxes_pack[0]) > 0:
                cb_all, cbi_all = crowd_boxes_pack
                c_same = packed.batch[:, None] == cbi_all[None, :]
                ci_g, cj_g = c_same.nonzero(as_tuple=True)
                if ci_g.numel() > 0:
                    rb_i = roi_boxes[ci_g].float()
                    cb_j = cb_all[cj_g].float()
                    rw = (rb_i[:, 2] - rb_i[:, 0]).clamp(min=1e-4)
                    rh = (rb_i[:, 3] - rb_i[:, 1]).clamp(min=1e-4)
                    sx0 = (cb_j[:, 0] - rb_i[:, 0]) / rw - 0.02
                    sx1 = (cb_j[:, 2] - rb_i[:, 0]) / rw + 0.02
                    sy0 = (cb_j[:, 1] - rb_i[:, 1]) / rh - 0.02
                    sy1 = (cb_j[:, 3] - rb_i[:, 1]) / rh + 0.02
                    hit = (sx1 > 0.0) & (sx0 < 1.0) & (sy1 > 0.0) & (sy0 < 1.0)
                    if bool(hit.any()):
                        ih = ci_g[hit]
                        for st in range(0, int(ih.numel()), 512):
                            sl = slice(st, st + 512)
                            ox = (u_x[None, :] >= sx0[hit][sl, None]) & (u_x[None, :] <= sx1[hit][sl, None])
                            oy = (u_y[None, :] >= sy0[hit][sl, None]) & (u_y[None, :] <= sy1[hit][sl, None])
                            s_rect = (oy[:, :, None] & ox[:, None, :]).float()
                            sib_mask.scatter_reduce_(
                                0, ih[sl][:, None, None].expand_as(s_rect), s_rect, reduce="amax", include_self=True
                            )

            inst_w = syn_gate[:, :, None] if syn_gate is not None else torch.ones((g_cnt, 1, 1), device=device)
            tgt_fg = truth_rois.float().clamp(0.0, 1.0)
            tgt_ed = boundary.float().clamp(0.0, 1.0)
            neg_ok = 1.0 - sib_mask
            w_fg = torch.where(tgt_fg >= 0.5, torch.ones_like(tgt_fg), neg_ok) * inst_w
            w_ed = torch.where(tgt_ed >= 0.20, torch.full_like(tgt_ed, 4.0), neg_ok) * inst_w

        z_fg = roi_pb[:, 0]
        z_ed = roi_pb[:, 1]
        bce_fg = (F.binary_cross_entropy_with_logits(z_fg, tgt_fg, reduction="none") * w_fg).sum() / w_fg.sum().clamp(
            min=1.0
        )
        bce_ed = (F.binary_cross_entropy_with_logits(z_ed, tgt_ed, reduction="none") * w_ed).sum() / w_ed.sum().clamp(
            min=1.0
        )
        p_fg = z_fg.sigmoid()
        p_ed = z_ed.sigmoid()
        val_fg = (w_fg > 0.0).float()
        val_ed = (w_ed > 0.0).float()
        dice_fg = 1.0 - (2.0 * (p_fg * tgt_fg * val_fg).sum((1, 2)) + 1.0) / (
            (p_fg * val_fg).sum((1, 2)) + (tgt_fg * val_fg).sum((1, 2)) + 1.0
        )
        dice_ed = 1.0 - (2.0 * (p_ed * tgt_ed * val_ed).sum((1, 2)) + 1.0) / (
            (p_ed * val_ed).sum((1, 2)) + (tgt_ed * val_ed).sum((1, 2)) + 1.0
        )
        iw_1d = inst_w.reshape(-1)
        iw_sum = iw_1d.sum().clamp(min=1.0)
        roi_loss = (
            0.5 * (bce_fg + 0.5 * (dice_fg * iw_1d).sum() / iw_sum)
            + 0.5 * (bce_ed + 0.5 * (dice_ed * iw_1d).sum() / iw_sum)
        )
        return 0.30 * bg_loss + 0.70 * roi_loss

    def forward(
        self,
        output: dict,
        targets: list,
        teacher_features: torch.Tensor | None = None,
        distill_weight: float = 0.0,
        yolo_teacher_out: dict | None = None,
        yolo_distill_weight: float = 0.0,
        box_scale: torch.Tensor | None = None,
        aux_weight: float = 0.25,
        denoise_scale: float = 1.0,
        *,
        sync_terms: bool = True,
    ):
        device = output["one"]["boxes"].device
        pre_packed = targets[0].get("_packed_batch") if targets else None
        if pre_packed is not None:
            from .local_assignment import PackedTargets

            packed = PackedTargets(
                boxes=pre_packed["boxes"].to(device=device, dtype=torch.float32, non_blocking=True),
                labels=pre_packed["labels"].to(device=device, non_blocking=True),
                batch=pre_packed["batch"].to(device=device, non_blocking=True),
                counts=pre_packed["counts"],
                scores=(
                    pre_packed["inst_scores"].to(device=device, dtype=torch.float32, non_blocking=True)
                    if "inst_scores" in pre_packed
                    else None
                ),
            )
        else:
            packed = pack_targets(targets, device)
        g_cnt = len(packed.boxes)
        has_input_rois = (pre_packed is not None and "input_mask_rois" in pre_packed) or all(
            "input_mask_rois" in t for t in targets
        )
        has_sem_masks = (pre_packed is not None and "semantic_masks" in pre_packed) or all(
            "semantic_masks" in t for t in targets
        )
        need_coarse_masks = (
            (not has_input_rois)
            or ("semantic" in output and not has_sem_masks)
            or (teacher_features is not None and distill_weight > 0 and not has_sem_masks)
        )
        if need_coarse_masks:
            if pre_packed is not None and "masks" in pre_packed:
                m_src = pre_packed["masks"]
                if len(m_src):
                    masks = m_src.to(device=device, non_blocking=True).float()
                    m_scale = pre_packed.get("mask_scale", 1.0)
                    if m_scale != 1.0:
                        masks.mul_(m_scale)
                else:
                    masks = torch.empty((0, 160, 160), device=device)
            else:
                non_empty_cpu = [t["masks"] for t in targets if len(t["masks"])]
                if non_empty_cpu:
                    masks = torch.cat(non_empty_cpu, dim=0).to(device=device, non_blocking=True).float()
                    m_scale = float(targets[0].get("_area_mask_scale", 1.0))
                    if m_scale != 1.0:
                        masks.mul_(m_scale)
                else:
                    masks = torch.empty((0, 160, 160), device=device)
        else:
            masks = None

        n_anc_1 = output["one"]["points"].shape[0]
        n_cls_1 = output["one"]["logits"].shape[2]
        crowd_dedup = None
        crowd_dedup_ready = False
        if pre_packed is not None and "crowd_dedup" in pre_packed:
            cd_pack = pre_packed["crowd_dedup"]
            if cd_pack is None:
                crowd_dedup = None
                crowd_dedup_ready = True
            elif cd_pack[3] == n_anc_1:
                bi_c, li_c, cl_c, _ = cd_pack
                if len(bi_c) > 0:
                    crowd_dedup = (
                        bi_c.to(device=device, non_blocking=True),
                        li_c.to(device=device, non_blocking=True),
                        cl_c.to(device=device, non_blocking=True),
                    )
                else:
                    empty_l = torch.empty(0, device=device, dtype=torch.long)
                    crowd_dedup = (empty_l, empty_l, empty_l)
                crowd_dedup_ready = True

        crowd_info = None
        if not crowd_dedup_ready:
            if pre_packed is not None and "crowd_boxes" in pre_packed:
                if len(pre_packed["crowd_boxes"]):
                    crowd_info = (
                        pre_packed["crowd_boxes"].to(device=device, dtype=torch.float32, non_blocking=True),
                        pre_packed["crowd_labels"].to(device=device, dtype=torch.long, non_blocking=True),
                        pre_packed["crowd_batch"].to(device=device, dtype=torch.long, non_blocking=True),
                    )
            elif all("crowd_boxes" in t for t in targets):
                c_counts = [len(t["crowd_boxes"]) for t in targets]
                if sum(c_counts) > 0:
                    c_boxes = torch.cat([t["crowd_boxes"] for t in targets if len(t["crowd_boxes"])], dim=0).to(
                        device=device, dtype=torch.float32, non_blocking=True
                    )
                    c_labels = torch.cat([t["crowd_labels"] for t in targets if len(t["crowd_labels"])], dim=0).to(
                        device=device, dtype=torch.long, non_blocking=True
                    )
                    c_batch = torch.tensor(
                        [i for i, cnt in enumerate(c_counts) for _ in range(cnt)], dtype=torch.long, device=device
                    )
                    crowd_info = (c_boxes, c_labels, c_batch)
            if crowd_info is not None:
                crowd_dedup = self._precompute_crowd_dedup(crowd_info, output["one"]["points"], n_cls_1)

        input_size = targets[0]["input_size"]
        prototypes = output["prototypes"]

        truth_rois, boundary, boundary_weights, all_gt_rois, roi_boxes = None, None, None, None, None
        all_gt_pts, pr_xy, pr_truth, pr_gate = None, None, None, None
        has_pr_pts = self.pointrend_weight > 0.0 and (
            (pre_packed is not None and "pointrend_points" in pre_packed)
            or all("pointrend_points" in t for t in targets)
        )
        if g_cnt > 0:
            roi_pad = next(
                (float(t["mask_roi_pad"]) for t in targets if "mask_roi_pad" in t),
                float(self.mask_roi_pad if not has_input_rois else 0.0),
            )
            roi_boxes = expand_roi_boxes(packed.boxes, roi_pad, input_size)
            with torch.no_grad():
                if has_input_rois:
                    if pre_packed is not None and "input_mask_rois" in pre_packed:
                        truth_rois = pre_packed["input_mask_rois"].to(
                            device=device, dtype=torch.float32, non_blocking=True
                        ).clamp_(0.0, 1.0)
                    else:
                        non_empty_rois = [t["input_mask_rois"] for t in targets if len(t["input_mask_rois"])]
                        truth_rois = (
                            torch.cat(non_empty_rois, dim=0)
                            .to(device=device, dtype=torch.float32, non_blocking=True)
                            .clamp_(0.0, 1.0)
                        )
                else:
                    truth_rois = sample_rois(masks[:, None], roi_boxes, input_size, self.resolution)[:, 0].clamp(0.0, 1.0)
                dilated = F.max_pool2d(truth_rois[:, None], 3, 1, 1)[:, 0]
                eroded = -F.max_pool2d(-truth_rois[:, None], 3, 1, 1)[:, 0]
                boundary = (dilated - eroded).clamp(0.0, 1.0)
                boundary_weights = 1.0 + 1.50 * boundary
                if has_pr_pts:
                    if pre_packed is not None and "pointrend_points" in pre_packed:
                        pr_cat = pre_packed["pointrend_points"].to(
                            device=device, dtype=torch.float32, non_blocking=True
                        )
                    else:
                        pr_cat = torch.cat(
                            [t["pointrend_points"] for t in targets if len(t["pointrend_points"])], dim=0
                        ).to(device=device, dtype=torch.float32, non_blocking=True)
                    pr_xy = pr_cat[:, :, :2]
                    pr_truth = pr_cat[:, :, 2].clamp(0.0, 1.0)
                    roi_max_side = torch.maximum(roi_boxes[:, 2] - roi_boxes[:, 0], roi_boxes[:, 3] - roi_boxes[:, 1]).float()
                    proto_nyquist = (float(input_size) / max(1.0, float(prototypes.shape[-1]))) * float(self.resolution)
                    pr_gate = ((roi_max_side / proto_nyquist) - 0.75).clamp(min=0.0, max=1.0)

            all_gt_rois = sample_instance_rois(prototypes, packed.batch, roi_boxes, input_size, self.resolution)
            if has_pr_pts:
                all_gt_pts = _FastPointBorderSample.apply(prototypes.float(), packed.batch, pr_xy)

        if box_scale is None:
            box_scale = torch.ones((3, 1, 4), device=device)

        has_yolo_kd = yolo_teacher_out is not None and yolo_distill_weight > 0
        is_apache_dfine = bool(has_yolo_kd and yolo_teacher_out.get("kind") == "apache_dfine")
        has_many = "many" in output and aux_weight > 0
        det_aux = bool(getattr(self.config, "detach_aux_proto", False))
        use_comp = self.compile_kernels and device.type == "cuda"
        mask_iou_fn, mask_tail_fn, pr_tail_fn, kd_mask_tail_fn, center_proto_fn = _get_fast_mask_ops(use_comp)

        b1 = self._prep_branch_gk(output["one"], prototypes, box_scale, packed, topk=10, topk2=None)
        b2 = (
            self._prep_branch_gk(
                output["many"],
                prototypes.detach() if det_aux else prototypes,
                box_scale,
                packed,
                topk=14,
                topk2=None,
            )
            if has_many
            else None
        )

        reg_1 = b1["regression"]
        pq_1 = b1["pq"]
        mask_1 = b1["zero"]
        mask_2 = b2["zero"] if b2 is not None else b1["zero"]
        kd_mask = b1["zero"]

        has_kd_mask = (
            has_yolo_kd
            and "coefficients" in yolo_teacher_out
            and "prototypes" in yolo_teacher_out
            and g_cnt > 0
            and all_gt_rois is not None
        )
        t_gt_rois = None
        t_gt_pts = None
        if has_kd_mask:
            kd_boxes = roi_boxes if roi_boxes is not None else packed.boxes
            with torch.no_grad():
                t_proto_f = yolo_teacher_out["prototypes"].float()
                t_gt_rois = sample_instance_rois(
                    t_proto_f, packed.batch, kd_boxes, input_size, self.resolution
                ).to(dtype=torch.bfloat16)
                if self.kd_v2 and has_pr_pts and pr_xy is not None:
                    t_gt_pts = _FastPointBorderSample.apply(t_proto_f, packed.batch, pr_xy).to(dtype=torch.bfloat16)

        cls_target_gk1 = b1.get("cls_q_gk")
        cls_target_gk2 = b2.get("cls_q_gk") if b2 is not None else None

        mask_iou_gk1 = None
        syn_w = None
        if g_cnt > 0 and all_gt_rois is not None:
            k1 = b1["sel_gk"].shape[1]
            has_vote = b1["voted_coefs"] is not None
            has_mid = b1["coef_mid_gk"] is not None
            use_cal_1 = self.v2_vote_loss or self.v2_mask_vote_only or self.v2_clean_cal
            has_pr_branch = (
                all_gt_pts is not None and pr_truth is not None and pr_gate is not None and self.pointrend_weight > 0.0
            )
            need_cal1_view = (use_cal_1 and self.clean_proto_cal) or (
                has_kd_mask and (self.self_kd or self.homologous_kd or is_apache_dfine)
            )
            k1_cal = k1 if need_cal1_view else 0

            with torch.no_grad():
                bx_all_f = packed.boxes.float()
                gt_area_all = (bx_all_f[:, 2] - bx_all_f[:, 0]).clamp(min=1.0) * (
                    bx_all_f[:, 3] - bx_all_f[:, 1]
                ).clamp(min=1.0)

            grid_u = (torch.arange(self.resolution, device=device, dtype=torch.float32) + 0.5) / self.resolution
            g_chunk = max(32, min(1024, self.chunk // 2)) if not self.use_checkpoint else max(32, min(128, self.chunk // 10))
            mid_mloss = b1["zero"]
            v_mloss = b1["zero"]
            m_iou_chunks = []
            kd_denom = b1["pos_cnt"].clamp(min=1.0) * float(self.resolution * self.resolution)

            for gs in range(0, g_cnt, g_chunk):
                g_sl = slice(gs, gs + g_chunk)
                t_c_gk = None
                t_logits_sub = None
                live_parts = [b1["coef_gk"][g_sl]]
                sl_vote = None
                if has_vote:
                    sl_vote = slice(live_parts[0].shape[1], live_parts[0].shape[1] + 1)
                    live_parts.append(b1["voted_coefs"][g_sl])
                sl_many_live = None
                if b2 is not None and not det_aux:
                    cur_l = sum(x.shape[1] for x in live_parts)
                    k2 = b2["coef_gk"].shape[1]
                    sl_many_live = slice(cur_l, cur_l + k2)
                    live_parts.append(b2["coef_gk"][g_sl])
                coeff_live_sub = live_parts[0] if len(live_parts) == 1 else torch.cat(live_parts, dim=1)

                det_parts = []
                sl_mid = None
                if has_mid:
                    sl_mid = slice(0, k1)
                    det_parts.append(b1["coef_mid_gk"][g_sl])
                sl_many_det = None
                if b2 is not None and det_aux:
                    cur_d = sum(x.shape[1] for x in det_parts)
                    k2 = b2["coef_gk"].shape[1]
                    sl_many_det = slice(cur_d, cur_d + k2)
                    det_parts.append(b2["coef_gk"][g_sl])
                coeff_det_sub = (
                    (det_parts[0] if len(det_parts) == 1 else torch.cat(det_parts, dim=1)) if det_parts else None
                )

                rois_sub_f = all_gt_rois[g_sl].float().flatten(2)
                truth_sub = truth_rois[g_sl]
                bw_sub = boundary_weights[g_sl]
                z_live, z_det, z_cal1 = _SelectiveRoiGradBmm.apply(coeff_live_sub, coeff_det_sub, rois_sub_f, k1_cal)
                z_1 = z_live[:, :k1]
                z_cal_use = z_cal1 if (use_cal_1 and self.clean_proto_cal) else z_1

                with torch.no_grad():
                    rb_sub = (roi_boxes[g_sl] if roi_boxes is not None else packed.boxes[g_sl].float())[:, None, :]
                    pb_sub = b1["pred_boxes_gk"][g_sl].detach()
                    ux0, ux1, uy0, uy1 = _compute_box_bounds_u(rb_sub, pb_sub)
                    m_iou_sub = mask_iou_fn(z_1.detach(), truth_sub, grid_u, ux0, ux1, uy0, uy1) * b1["win_f"][g_sl]
                    m_iou_chunks.append(m_iou_sub)

                cal_tgt = m_iou_sub if use_cal_1 else None
                use_bounds = cal_tgt is not None and self.v2_clean_cal
                mask_1 = mask_1 + mask_tail_fn(
                    z_1,
                    z_cal_use,
                    truth_sub,
                    bw_sub,
                    b1["mw_gk"][g_sl],
                    b1["mask_norm"],
                    cal_tgt,
                    self.v2_clean_cal,
                    grid_u if use_bounds else None,
                    ux0 if use_bounds else None,
                    ux1 if use_bounds else None,
                    uy0 if use_bounds else None,
                    uy1 if use_bounds else None,
                    self.clean_proto_cal,
                )

                if has_kd_mask:
                    t_c_gk = yolo_teacher_out["coefficients"][b1["ib_gk"][g_sl], b1["sel_gk"][g_sl]].detach().float() * (
                        b1["win_f"][g_sl].unsqueeze(-1)
                    )
                    with torch.no_grad():
                        t_logits_sub = torch.bmm(t_c_gk, t_gt_rois[g_sl].float().flatten(2))
                    if self.kd_v2:
                        s_kd_z = 0.75 * z_1 + 0.25 * z_cal1
                    else:
                        s_kd_z = (
                            (0.35 * z_1 + 0.65 * z_cal1)
                            if (self.self_kd or self.homologous_kd or is_apache_dfine)
                            else z_1
                        )
                    kd_mask = kd_mask + kd_mask_tail_fn(
                        s_kd_z,
                        t_logits_sub,
                        truth_sub,
                        b1["win_gk"][g_sl],
                        kd_denom,
                        bw_sub,
                        self.kd_v2,
                        gt_area_all[g_sl] if self.kd_v2 else None,
                    )

                if sl_mid is not None:
                    z_mid = z_det[:, sl_mid]
                    mid_mloss = mid_mloss + mask_tail_fn(
                        z_mid, z_mid, truth_sub, bw_sub, b1["mw_gk"][g_sl], b1["mask_norm"]
                    )
                if sl_vote is not None:
                    z_vote = z_live[:, sl_vote]
                    v_mloss = v_mloss + mask_tail_fn(
                        z_vote, z_vote, truth_sub, bw_sub, b1["v_weights"][g_sl], b1["v_norm"]
                    )
                if b2 is not None:
                    z_2 = z_det[:, sl_many_det] if det_aux else z_live[:, sl_many_live]
                    mask_2 = mask_2 + mask_tail_fn(
                        z_2, z_2, truth_sub, bw_sub, b2["mw_gk"][g_sl], b2["mask_norm"]
                    )

                if has_pr_branch:
                    pts_sub_f = all_gt_pts[g_sl].float()
                    prt_sub = pr_truth[g_sl]
                    prg_sub = pr_gate[g_sl]
                    k_pr_cal = k1_cal if (has_kd_mask and self.kd_v2 and t_gt_pts is not None) else 0
                    zp_live, zp_det, zp_cal1 = _SelectiveRoiGradBmm.apply(coeff_live_sub, coeff_det_sub, pts_sub_f, k_pr_cal)
                    mask_1 = mask_1 + self.pointrend_weight * pr_tail_fn(
                        zp_live[:, :k1], prt_sub, prg_sub, b1["mw_gk"][g_sl], b1["mask_norm"]
                    )
                    if k_pr_cal > 0 and t_c_gk is not None and t_logits_sub is not None:
                        with torch.no_grad():
                            tp_prob = torch.bmm(t_c_gk, t_gt_pts[g_sl].float()).sigmoid()
                            t_fg_r = (t_logits_sub.sigmoid() > 0.5).float()
                            tf_r = truth_sub.flatten(1)[:, None, :]
                            ts_r = tf_r.sum(-1)
                            ti_r = (t_fg_r * tf_r).sum(-1)
                            t_miou_r = (ti_r / (t_fg_r.sum(-1) + ts_r - ti_r).clamp(min=1e-6)).clamp(0.0, 1.0)
                            is_sm_r = (gt_area_all[g_sl] < 1024.0).view(-1, 1)
                            pr_surp = ((t_miou_r - m_iou_sub + 0.025) / 0.05).clamp(0.0, 1.0)
                            pr_tgate = (
                                (t_miou_r - torch.where(is_sm_r, 0.20, 0.30)) / torch.where(is_sm_r, 0.48, 0.60)
                            ).clamp(0.0, 1.0)
                            pr_kd_w = (
                                pr_tgate
                                * pr_surp
                                * torch.where(is_sm_r, 1.60, 1.00)
                                * prg_sub.float()[:, None]
                                * b1["win_f"][g_sl]
                            )
                        s_zp_kd = 0.75 * zp_live[:, :k1] + 0.25 * zp_cal1
                        pr_bce_kd = F.binary_cross_entropy_with_logits(s_zp_kd, tp_prob, reduction="none").mean(dim=2)
                        kd_mask = kd_mask + 0.35 * (pr_bce_kd * pr_kd_w).sum() / b1["pos_cnt"].clamp(min=1.0)
                    if sl_mid is not None:
                        mid_mloss = mid_mloss + self.pointrend_weight * pr_tail_fn(
                            zp_det[:, sl_mid], prt_sub, prg_sub, b1["mw_gk"][g_sl], b1["mask_norm"]
                        )
                    if sl_vote is not None:
                        v_mloss = v_mloss + self.pointrend_weight * pr_tail_fn(
                            zp_live[:, sl_vote], prt_sub, prg_sub, b1["v_weights"][g_sl], b1["v_norm"]
                        )
                    if b2 is not None:
                        zp_2 = zp_det[:, sl_many_det] if det_aux else zp_live[:, sl_many_live]
                        mask_2 = mask_2 + self.pointrend_weight * pr_tail_fn(
                            zp_2, prt_sub, prg_sub, b2["mw_gk"][g_sl], b2["mask_norm"]
                        )

            if has_mid:
                mask_1 = (1.0 - self.solver_mid_weight) * mask_1 + self.solver_mid_weight * mid_mloss
            if has_vote:
                if self.v2_clean_cal:
                    mask_1 = 0.82 * mask_1 + 0.18 * v_mloss
                else:
                    mask_1 = mask_1 + 0.30 * v_mloss

            mask_iou_gk1 = m_iou_chunks[0] if len(m_iou_chunks) == 1 else torch.cat(m_iou_chunks, dim=0)
            with torch.no_grad():
                boxes_f = packed.boxes.float()
                gt_area = (
                    (boxes_f[:, 2] - boxes_f[:, 0]).clamp(min=1.0) * (boxes_f[:, 3] - boxes_f[:, 1]).clamp(min=1.0)
                )[:, None]
                small_rel = (1.0 - (gt_area / 1024.0)).clamp(min=0.0, max=1.0)
                q1_gk = b1["cls_q_gk"]
                eff_mask_iou = torch.maximum(mask_iou_gk1, q1_gk * (0.85 + 0.15 * small_rel))
                raw_mq = 0.65 + 0.35 * torch.where(small_rel > 0.0, 0.5 * mask_iou_gk1 + 0.5 * eff_mask_iou, mask_iou_gk1)
                q1_sum = q1_gk.sum()
                mq_norm = torch.where(
                    q1_sum > 0.0,
                    (q1_sum / (q1_gk * raw_mq).sum().clamp(min=1e-6)).clamp(0.85, 1.25),
                    torch.ones_like(q1_sum),
                )
                cls_target_gk1 = (q1_gk * raw_mq * mq_norm).clamp(min=0.05, max=1.0) * b1["win_f"]

        if g_cnt > 0 and packed.scores is not None:
            with torch.no_grad():
                inst_s = packed.scores[:, None]
                syn_w = torch.where(
                    inst_s < 0.999,
                    (0.55 + 0.45 * (inst_s - 0.60) / 0.35).clamp(0.55, 0.95),
                    torch.ones_like(inst_s),
                )
                if cls_target_gk1 is not None:
                    cls_target_gk1 = cls_target_gk1 * syn_w
                if cls_target_gk2 is not None:
                    cls_target_gk2 = cls_target_gk2 * syn_w

        ig_flat_1, is_bg_1 = self._prep_crowd_ig_pack(
            crowd_dedup, b1.get("owner"), packed.labels, n_anc_1, n_cls_1
        )
        cls_1 = _FastVarifocalLoss.apply(
            output["one"]["logits"],
            b1.get("pos_flat_idx"),
            b1.get("win_gk"),
            cls_target_gk1,
            b1["normalizer"],
            ig_flat_1,
            is_bg_1,
            self.compile_kernels,
        )

        ortho_src = output.get("visual_protos_ac")
        if ortho_src is None:
            ortho_src = prototypes[:, :-1] if getattr(self.config, "const_proto", False) else prototypes
        p_flat_raw = center_proto_fn(ortho_src, bool(self.center_ortho or self.spectral_ortho))
        gram_raw = torch.bmm(p_flat_raw, p_flat_raw.transpose(1, 2))
        c_dim = gram_raw.shape[1]
        inv_p_norm = gram_raw.diagonal(dim1=-2, dim2=-1).clamp(min=1e-12).sqrt().reciprocal()
        gram = (gram_raw * inv_p_norm[:, :, None] * inv_p_norm[:, None, :]).abs()
        off_diag = gram - torch.eye(c_dim, device=device, dtype=gram.dtype)[None]
        ortho_floor = 0.05 if self.spectral_ortho else (0.25 if self.center_ortho else 0.50)
        ortho_loss = (off_diag - ortho_floor).clamp(min=0.0).square().sum() / max(1, gram.shape[0] * c_dim * (c_dim - 1))
        ortho_gain = 0.15 if self.spectral_ortho else 0.05
        if self.kd_v2 and self.homologous_kd and has_yolo_kd:
            cls_gain = 1.5 - 0.5 * min(1.0, max(0.0, float(yolo_distill_weight) / 0.45))
        else:
            cls_gain = 1.0 if (has_yolo_kd and not (self.self_kd or self.apache_kd or self.homologous_kd)) else 1.5
        total = cls_gain * cls_1 + reg_1 + self.mask_loss_weight * mask_1 + ortho_gain * ortho_loss
        logdet_loss = None
        if self.logdet_ortho > 0.0 and c_dim > 1:
            # Scale-invariant, non-negative trace-normalized log-det regularizer (>= 0, 0 iff eigenvalues equal).
            with torch.autocast(device_type=device.type, enabled=False):
                hw_cnt = max(1, p_flat_raw.shape[2])
                cov = gram_raw.float() / float(hw_cnt)
                mean_var = cov.diagonal(dim1=-2, dim2=-1).mean(dim=-1, keepdim=True).unsqueeze(-1).clamp(min=1e-6)
                corr_cov = cov / mean_var
                eps_ld = 0.05
                eye_d = torch.eye(c_dim, device=device, dtype=torch.float32)[None]
                reg_mat = (1.0 - eps_ld) * corr_cov + eps_ld * eye_d
                chol, _ = torch.linalg.cholesky_ex(reg_mat, check_errors=False)
                logdet_loss = -2.0 * chol.diagonal(dim1=-2, dim2=-1).log().mean()
            total = total + self.logdet_ortho * logdet_loss

        aux_loss = total * 0.0
        if b2 is not None:
            ig_flat_2, is_bg_2 = self._prep_crowd_ig_pack(
                crowd_dedup, b2.get("owner"), packed.labels, n_anc_1, n_cls_1
            )
            cls_2 = _FastVarifocalLoss.apply(
                output["many"]["logits"],
                b2.get("pos_flat_idx"),
                b2.get("win_gk"),
                cls_target_gk2,
                b2["normalizer"],
                ig_flat_2,
                is_bg_2,
                self.compile_kernels,
            )
            aux_loss = aux_weight * (cls_gain * cls_2 + b2["regression"] + 2.0 * mask_2)
            total = total + aux_loss

        fg_80 = None
        need_fg_80 = (
            (teacher_features is not None and distill_weight > 0 and masks is None)
            or is_apache_dfine
            or self.homologous_kd
        )
        semantic_loss = total * 0.0
        kd_sem = total * 0.0
        if "semantic" in output:
            sem_raw = output["semantic"]
            truth = torch.zeros(sem_raw.shape, device=device, dtype=torch.float32)
            if g_cnt > 0:
                if has_sem_masks:
                    if pre_packed is not None and "semantic_masks" in pre_packed:
                        resized = pre_packed["semantic_masks"].to(
                            device=device, dtype=torch.float32, non_blocking=True
                        )
                        sem_scale = pre_packed.get("sem_scale", 1.0)
                        if sem_scale != 1.0:
                            resized.mul_(sem_scale)
                    else:
                        resized = torch.cat(
                            [t["semantic_masks"] for t in targets if len(t["semantic_masks"])], dim=0
                        ).to(device=device, dtype=torch.float32, non_blocking=True)
                        sem_scale = next(
                            (float(t["_sem_mask_scale"]) for t in targets if "_sem_mask_scale" in t), 1.0
                        )
                        if sem_scale != 1.0:
                            resized.mul_(sem_scale)
                    if resized.shape[-2:] != sem_raw.shape[-2:]:
                        resized = F.interpolate(resized[:, None], size=sem_raw.shape[-2:], mode="area")[:, 0]
                else:
                    resized = F.interpolate(masks[:, None], size=sem_raw.shape[-2:], mode="area")[:, 0]
                index = (packed.batch * sem_raw.shape[1] + packed.labels)[:, None, None].expand_as(resized)
                truth.flatten(0, 1).scatter_reduce_(0, index, resized, reduce="amax", include_self=True)
            if need_fg_80:
                fg_80 = truth.amax(dim=1, keepdim=True)
            _, sem_fn, _ = _get_criterion_ops(use_comp)
            semantic_loss = sem_fn(sem_raw, truth)
            if (
                has_yolo_kd
                and self.kd_v2
                and self.homologous_kd
                and "semantic" in yolo_teacher_out
                and yolo_teacher_out["semantic"].shape == sem_raw.shape
            ):
                sem_s32 = sem_raw.float()
                with torch.no_grad():
                    tp_sem_raw = yolo_teacher_out["semantic"].detach().float().sigmoid()
                    tp_sem = torch.where(
                        truth > 0.0,
                        torch.where(tp_sem_raw > truth, 0.50 * truth + 0.50 * tp_sem_raw, truth),
                        tp_sem_raw,
                    )
                    sp_sem = sem_s32.detach().sigmoid()
                    d2_sem = (tp_sem - sp_sem).square()
                    ent_sem = -(
                        tp_sem * tp_sem.clamp(min=1e-7).log()
                        + (1.0 - tp_sem) * (1.0 - tp_sem).clamp(min=1e-7).log()
                    )
                    sem_den = d2_sem.sum().clamp(min=1.0)
                    ent_sem_sum = (ent_sem * d2_sem).sum()
                bce_sem_kd = F.binary_cross_entropy_with_logits(sem_s32, tp_sem, weight=d2_sem, reduction="sum")
                kd_sem = ((bce_sem_kd - ent_sem_sum) / sem_den).clamp(min=0.0)
            del truth
            total = total + 0.25 * semantic_loss

        denoise_fn = output["one"].pop("_denoise_fn", None) if isinstance(output.get("one"), dict) else None
        syn_gate = (
            syn_w.square()
            if syn_w is not None
            else (torch.ones((g_cnt, 1), device=device, dtype=torch.float32) if g_cnt > 0 else None)
        )

        oracle_loss = None
        if (
            self.oracle_coef_weight > 0.0
            and g_cnt > 0
            and all_gt_rois is not None
            and mask_iou_gk1 is not None
            and syn_gate is not None
        ):
            eff_oracle_w = self.oracle_coef_weight * (1.0 if self.kd_v2 else (0.55 if has_yolo_kd else 1.0))
            oracle_loss = self._compute_oracle_coef_loss(
                all_gt_rois, truth_rois, boundary_weights, b1, mask_iou_gk1, syn_gate, mask_tail_fn
            )
            total = total + eff_oracle_w * oracle_loss

        denoise_loss = None
        if self.denoise_funnel_weight > 0.0 and denoise_scale > 0.0 and denoise_fn is not None and g_cnt > 0 and syn_gate is not None:
            denoise_loss = self._compute_denoise_funnel_loss(
                denoise_fn, packed, b1, syn_gate, all_gt_rois, truth_rois, boundary_weights, mask_tail_fn
            )
            total = total + (self.denoise_funnel_weight * float(denoise_scale)) * denoise_loss

        proto_boundary_loss = None
        if self.proto_boundary_weight > 0.0 and "proto_boundary_map" in output and "proto_boundary_wb" in output:
            cb_pack = None
            if crowd_info is not None:
                cb_pack = (crowd_info[0], crowd_info[2])
            elif pre_packed is not None and "crowd_boxes" in pre_packed and len(pre_packed["crowd_boxes"]) > 0:
                cb_pack = (
                    pre_packed["crowd_boxes"].to(device=device, dtype=torch.float32, non_blocking=True),
                    pre_packed["crowd_batch"].to(device=device, dtype=torch.long, non_blocking=True),
                )
            proto_boundary_loss = self._compute_proto_boundary_loss(
                output["proto_boundary_map"],
                output["proto_boundary_wb"],
                packed,
                roi_boxes,
                all_gt_rois,
                truth_rois,
                boundary,
                cb_pack,
                input_size,
                syn_gate,
                prototypes=prototypes,
            )
            total = total + self.proto_boundary_weight * proto_boundary_loss

        terms = {
            "loss": total,
            "classification": cls_1,
            "regression": reg_1,
            "mask": mask_1,
            "semantic": semantic_loss,
            "auxiliary": aux_loss,
            "positive_quality": pq_1,
        }
        if logdet_loss is not None:
            terms["logdet_ortho"] = logdet_loss
        if oracle_loss is not None:
            terms["oracle_coef"] = oracle_loss
        if denoise_loss is not None:
            terms["denoise_funnel"] = denoise_loss
        if proto_boundary_loss is not None:
            terms["proto_boundary"] = proto_boundary_loss

        adapter_grad_scale = 1.0
        has_adapter_kd = (
            (teacher_features is not None and distill_weight > 0)
            or (has_yolo_kd and self.neck_projections is not None and "neck_features" in output)
            or (has_yolo_kd and self.proto_projection is not None and "prototypes" in output)
        )
        if has_adapter_kd and self.training:
            self._adapter_steps.add_(1)
            self._adapter_steps_cpu += 1
            if self.adapter_warmup_steps > 0:
                adapter_grad_scale = min(1.0, float(self._adapter_steps_cpu) / float(self.adapter_warmup_steps))

        if teacher_features is not None and distill_weight > 0:
            if self.feature_loss is None:
                raise ValueError("Feature distillation enabled without feature_loss")
            from types import SimpleNamespace

            f_loss = self.feature_loss(
                output["distill_features"],
                teacher_features,
                targets,
                prepared=SimpleNamespace(masks=masks, packed=packed, foreground=fg_80),
                student_grad_scale=adapter_grad_scale,
            )
            total = total + distill_weight * f_loss
            terms["feature_distillation"] = f_loss
            terms["distill_weight"] = distill_weight
            terms["loss"] = total

        if has_yolo_kd:
            s_logits = output["one"]["logits"]

            if is_apache_dfine:
                # Zero-sync [G, K] T=2.0 relational dark knowledge + Oracle-Gated sub-pixel Box/Vernier KD:
                kl_cls = total * 0.0
                kd_box = total * 0.0
                if g_cnt > 0:
                    ib_f = b1["ib_gk"].reshape(-1)
                    il_f = b1["sel_gk"].reshape(-1)
                    win_f_bool = b1["win_gk"].reshape(-1)
                    with torch.no_grad():
                        q_logits_all = yolo_teacher_out["query_logits"].detach().float()
                        q_prob = q_logits_all.sigmoid()
                        q_boxes_pos = yolo_teacher_out["query_boxes"][ib_f].detach().float()
                        q_max_p_pos = q_prob.amax(dim=-1)[ib_f]
                        s_boxes_pos = b1["pred_boxes_gk"].detach().reshape(-1, 4)
                        gt_boxes_pos = packed.boxes.float()[:, None, :].expand_as(b1["pred_boxes_gk"]).reshape(-1, 4)
                        pts_pos = output["one"]["points"][il_f]
                        strides_pos = output["one"]["strides"][il_f]

                        lo = torch.maximum(s_boxes_pos[:, None, :2], q_boxes_pos[:, :, :2])
                        hi = torch.minimum(s_boxes_pos[:, None, 2:], q_boxes_pos[:, :, 2:])
                        inter = (hi - lo).clamp(min=0.0).prod(-1)
                        area_s = (s_boxes_pos[:, 2] - s_boxes_pos[:, 0]).clamp(min=1e-5) * (
                            s_boxes_pos[:, 3] - s_boxes_pos[:, 1]
                        ).clamp(min=1e-5)
                        area_q = (q_boxes_pos[:, :, 2] - q_boxes_pos[:, :, 0]).clamp(min=1e-5) * (
                            q_boxes_pos[:, :, 3] - q_boxes_pos[:, :, 1]
                        ).clamp(min=1e-5)
                        iou_pk = inter / (area_s[:, None] + area_q - inter + 1e-6)

                        lo_g = torch.maximum(gt_boxes_pos[:, None, :2], q_boxes_pos[:, :, :2])
                        hi_g = torch.minimum(gt_boxes_pos[:, None, 2:], q_boxes_pos[:, :, 2:])
                        inter_g = (hi_g - lo_g).clamp(min=0.0).prod(-1)
                        area_g = (gt_boxes_pos[:, 2] - gt_boxes_pos[:, 0]).clamp(min=1e-5) * (
                            gt_boxes_pos[:, 3] - gt_boxes_pos[:, 1]
                        ).clamp(min=1e-5)
                        iou_gk_q = inter_g / (area_g[:, None] + area_q - inter_g + 1e-6)

                        q_c = 0.5 * (q_boxes_pos[:, :, :2] + q_boxes_pos[:, :, 2:])
                        q_h = 0.5 * (q_boxes_pos[:, :, 2:] - q_boxes_pos[:, :, :2])
                        in_q = (
                            (pts_pos[:, None, :] - q_c).abs() <= torch.maximum(q_h, 0.85 * strides_pos[:, None, :])
                        ).all(-1)

                        eff_ov_pk = torch.maximum(iou_pk, iou_gk_q)
                        match_sc = torch.where(
                            in_q, eff_ov_pk * q_max_p_pos.clamp(min=1e-4).pow(0.25), torch.zeros_like(eff_ov_pk)
                        )
                        bk_pos = match_sc.argmax(dim=1)
                        st_ov_pos = eff_ov_pk.gather(1, bk_pos.unsqueeze(-1)).squeeze(-1).clamp(0.0, 1.0)
                        iou_t_gt = iou_gk_q.gather(1, bk_pos.unsqueeze(-1)).squeeze(-1).clamp(0.0, 1.0)
                        has_q_pos = (match_sc.amax(dim=1) > 0.0) & (st_ov_pos >= 0.30)

                        tp_pos = q_prob[ib_f, bk_pos]
                        q_logits_pos = q_logits_all[ib_f, bk_pos]
                        t_boxes_pos = q_boxes_pos.gather(1, bk_pos[:, None, None].expand(-1, 1, 4)).squeeze(1)
                        gt_cls = packed.labels[:, None].expand_as(b1["sel_gk"]).reshape(-1)
                        gt_q = cls_target_gk1.reshape(-1, 1)
                        t_gt_p = tp_pos.gather(1, gt_cls.unsqueeze(1)).squeeze(1)
                        valid_pos = win_f_bool & has_q_pos & (t_gt_p >= 0.45) & (gt_q.squeeze(1) > 0.0)
                        vp_f = valid_pos.float().unsqueeze(1)
                        c_idx = torch.arange(s_logits.shape[-1], device=device).unsqueeze(0)
                        non_gt = (c_idx != gt_cls.unsqueeze(1)).float() * vp_f
                        tp_t2 = (q_logits_pos * 0.5).sigmoid()
                        gt_q_t2 = (torch.logit(gt_q.clamp(0.05, 0.995)) * 0.5).sigmoid()
                        tp_rel = torch.minimum(tp_t2, 0.45 * gt_q_t2)

                        _, iou_s_gt = aligned_ciou(s_boxes_pos, gt_boxes_pos)
                        oracle_box_ok = (
                            win_f_bool
                            & has_q_pos
                            & (t_gt_p >= 0.50)
                            & (iou_t_gt >= 0.72)
                            & (iou_t_gt >= iou_s_gt - 0.01)
                        )
                        surpass_b = ((iou_t_gt - iou_s_gt + 0.02) / 0.06).clamp(0.25, 1.0)
                        w_box_pos = torch.where(oracle_box_ok, t_gt_p * surpass_b, torch.zeros_like(t_gt_p))

                    sl_pos_t = s_logits[ib_f, il_f].float() * 0.5
                    with torch.no_grad():
                        sp_pos_t = sl_pos_t.detach().sigmoid()
                        diff2 = (tp_rel - sp_pos_t).square() * non_gt
                        ent_t = -(
                            tp_rel * tp_rel.clamp(min=1e-7).log()
                            + (1.0 - tp_rel) * (1.0 - tp_rel).clamp(min=1e-7).log()
                        )
                        valid_cnt = vp_f.sum()
                        kl_den = diff2.sum().clamp(min=0.25).maximum(0.15 * valid_cnt)
                    bce_kd = F.binary_cross_entropy_with_logits(sl_pos_t, tp_rel, weight=diff2, reduction="sum")
                    kl_cls = torch.where(
                        valid_cnt > 0.0,
                        2.0 * (bce_kd - (ent_t * diff2).sum()).clamp(min=0.0) / kl_den,
                        total * 0.0,
                    )

                    s_live_pos = b1["pred_boxes_gk"].reshape(-1, 4)
                    ciou_st, _ = aligned_ciou(s_live_pos, t_boxes_pos)
                    str_pos = b1["anchor_strides_gk"].reshape(-1, 1).clamp(min=4.0)
                    l1_st = F.smooth_l1_loss(
                        s_live_pos / str_pos, t_boxes_pos / str_pos, beta=0.20, reduction="none"
                    ).mean(-1)
                    box_term = 1.5 * (1.0 - ciou_st) + 0.25 * l1_st
                    if b1.get("vernier_mid_gk") is not None:
                        v_mid_pos = b1["vernier_mid_gk"].reshape(-1, 4)
                        v_val_pos = b1["vernier_valid_gk"].reshape(-1)
                        ciou_vt, _ = aligned_ciou(v_mid_pos, t_boxes_pos)
                        box_term = box_term + 0.30 * (1.0 - ciou_vt) * v_val_pos
                    w_b_sum = w_box_pos.sum()
                    kd_box = torch.where(
                        w_b_sum > 0.0,
                        (box_term * w_box_pos).sum() / w_b_sum.clamp(min=1.0),
                        total * 0.0,
                    )
            else:
                t_logits = yolo_teacher_out["logits"].detach()
                wanted_1 = torch.zeros(s_logits.shape, device=device, dtype=torch.float32)
                if g_cnt > 0:
                    w1_flat = wanted_1.view(-1)
                    pf1 = b1["pos_flat_idx"]
                    wg1 = b1["win_gk"]
                    has_z0_w = wg1 & (pf1 == 0)
                    true_w0 = torch.where(has_z0_w.any(), (cls_target_gk1 * has_z0_w.float()).sum(), w1_flat[0])
                    w1_flat.scatter_(0, torch.where(wg1, pf1, 0).reshape(-1), cls_target_gk1.reshape(-1))
                    w1_flat[0:1] = true_w0

                with torch.no_grad():
                    _, st_iou = aligned_ciou(
                        output["one"]["boxes"].detach().float().reshape(-1, 4),
                        yolo_teacher_out["boxes"].detach().float().reshape(-1, 4),
                    )
                    st_iou = st_iou.reshape(s_logits.shape[0], s_logits.shape[1], 1).clamp(0.0, 1.0)

                _, _, kl_fn = _get_criterion_ops(use_comp)
                kl_cls = kl_fn(s_logits, t_logits, wanted_1, st_iou, self.self_kd or self.homologous_kd, self.kd_v2)
                if self.kd_v2 and g_cnt > 0 and cls_target_gk1 is not None:
                    # Shift-free T=2.0 Bernoulli relational KL strictly on the 79 non-GT classes (0% dead-BG softmax shift!)
                    win_pos = b1["win_gk"].reshape(-1)
                    s_pos_l = s_logits[b1["ib_gk"], b1["sel_gk"]].float().reshape(-1, s_logits.shape[-1])
                    t_pos_l = t_logits[b1["ib_gk"], b1["sel_gk"]].detach().float().reshape(-1, t_logits.shape[-1])
                    with torch.no_grad():
                        gt_cls_pos = packed.labels[:, None].expand_as(b1["sel_gk"]).reshape(-1)
                        gt_q_pos = cls_target_gk1.reshape(-1, 1)
                        vp_rel = win_pos.float().unsqueeze(1)
                        c_idx_r = torch.arange(s_logits.shape[-1], device=device).unsqueeze(0)
                        non_gt_r = (c_idx_r != gt_cls_pos.unsqueeze(1)).float() * vp_rel
                        tp_t2 = (t_pos_l * 0.5).sigmoid()
                        gt_q_t2 = (torch.logit(gt_q_pos.clamp(0.05, 0.995)) * 0.5).sigmoid()
                        tp_rel = torch.minimum(tp_t2, 0.55 * gt_q_t2)
                        sp_pos_t = (s_pos_l.detach() * 0.5).sigmoid()
                        diff2_r = (tp_rel - sp_pos_t).square() * non_gt_r
                        ent_r = -(
                            tp_rel * tp_rel.clamp(min=1e-7).log()
                            + (1.0 - tp_rel) * (1.0 - tp_rel).clamp(min=1e-7).log()
                        )
                        valid_r_cnt = vp_rel.sum()
                        kl_r_den = torch.maximum(diff2_r.sum().clamp(min=0.25), 0.15 * valid_r_cnt)
                    bce_rel = F.binary_cross_entropy_with_logits(s_pos_l * 0.5, tp_rel, weight=diff2_r, reduction="sum")
                    rel_kl = torch.where(
                        valid_r_cnt > 0.0,
                        2.0 * (bce_rel - (ent_r * diff2_r).sum()).clamp(min=0.0) / kl_r_den,
                        total * 0.0,
                    )
                    kl_cls = kl_cls + 0.65 * rel_kl

                kd_box = total * 0.0
                if self.self_kd or self.homologous_kd:
                    kd_box_pos = total * 0.0
                    if g_cnt > 0:
                        with torch.no_grad():
                            t_boxes_pos = yolo_teacher_out["boxes"][b1["ib_gk"], b1["sel_gk"]].detach().float().reshape(-1, 4)
                            t_gt_p = (
                                t_logits[b1["ib_gk"], b1["sel_gk"], packed.labels[:, None]]
                                .float()
                                .sigmoid()
                                .reshape(-1)
                            )
                            s_boxes_det = b1["pred_boxes_gk"].detach().reshape(-1, 4)
                            gt_boxes_pos = packed.boxes.float()[:, None, :].expand_as(b1["pred_boxes_gk"]).reshape(-1, 4)
                            _, iou_t_gt = aligned_ciou(t_boxes_pos, gt_boxes_pos)
                            _, iou_s_gt = aligned_ciou(s_boxes_det, gt_boxes_pos)
                            if self.kd_v2:
                                gt_a_pos = (
                                    (gt_boxes_pos[:, 2] - gt_boxes_pos[:, 0]).clamp(min=1.0)
                                    * (gt_boxes_pos[:, 3] - gt_boxes_pos[:, 1]).clamp(min=1.0)
                                )
                                is_sm = gt_a_pos < 1024.0
                                iou_min = torch.where(is_sm, 0.38, 0.60)
                                p_min = torch.where(is_sm, 0.16, 0.32)
                                oracle_box_ok = (
                                    b1["win_gk"].reshape(-1)
                                    & (t_gt_p >= p_min)
                                    & (iou_t_gt >= iou_min)
                                    & (iou_t_gt > iou_s_gt + 0.005)
                                )
                                surpass_b = ((iou_t_gt - iou_s_gt + 0.025) / 0.06).clamp(0.30, 1.0)
                                sm_boost = torch.where(is_sm, 1.60, 1.00)
                                w_box_pos = torch.where(
                                    oracle_box_ok, t_gt_p.clamp(min=0.35) * surpass_b * sm_boost, torch.zeros_like(t_gt_p)
                                )
                            else:
                                oracle_box_ok = (
                                    b1["win_gk"].reshape(-1)
                                    & (t_gt_p >= 0.40)
                                    & (iou_t_gt >= 0.72)
                                    & (iou_t_gt >= iou_s_gt - 0.01)
                                )
                                surpass_b = ((iou_t_gt - iou_s_gt + 0.02) / 0.06).clamp(0.25, 1.0)
                                w_box_pos = torch.where(oracle_box_ok, t_gt_p * surpass_b, torch.zeros_like(t_gt_p))
                        s_live_pos = b1["pred_boxes_gk"].reshape(-1, 4)
                        ciou_st, _ = aligned_ciou(s_live_pos, t_boxes_pos)
                        str_pos = b1["anchor_strides_gk"].reshape(-1, 1).clamp(min=4.0)
                        l1_st = F.smooth_l1_loss(
                            s_live_pos / str_pos, t_boxes_pos / str_pos, beta=0.20, reduction="none"
                        ).mean(-1)
                        box_term = 1.5 * (1.0 - ciou_st) + 0.25 * l1_st
                        if b1.get("vernier_mid_gk") is not None:
                            v_mid_pos = b1["vernier_mid_gk"].reshape(-1, 4)
                            v_val_pos = b1["vernier_valid_gk"].reshape(-1)
                            ciou_vt, _ = aligned_ciou(v_mid_pos, t_boxes_pos)
                            box_term = box_term + 0.30 * (1.0 - ciou_vt) * v_val_pos
                        if self.homologous_kd and (
                            (self.scale_aligned_dfl_kd and "dfl_views" in yolo_teacher_out)
                            or ("dfl" in yolo_teacher_out)
                        ):
                            s_dfl_pos = output["one"]["dfl"][b1["ib_gk"], b1["sel_gk"]].float().reshape(-1, 4, self.config.reg_max)
                            temp_dfl = 1.5
                            if self.scale_aligned_dfl_kd and "dfl_views" in yolo_teacher_out:
                                with torch.no_grad():
                                    lvl_pos = (str_pos.squeeze(-1).round().long() >> 4).clamp(0, 2)
                                    s_max_t = s_dfl_pos.new_tensor(self.config.box_scale_max or (4.0, 4.0, 4.0))[:, None]
                                    if box_scale is not None:
                                        s_eff_lvls = torch.minimum(box_scale.detach().float().view(3, 4).clamp(min=0.2), s_max_t)
                                    else:
                                        s_eff_lvls = torch.ones((3, 4), device=device, dtype=torch.float32)
                                    s_sc_pos = s_eff_lvls[lvl_pos]
                                    v_logits, v_scales, v_weights = [], [], []
                                    bins_f = torch.arange(self.config.reg_max, device=device, dtype=torch.float32)
                                    exp_phys_px = torch.zeros_like(s_sc_pos)
                                    clip_loss_px = torch.zeros_like(s_sc_pos)
                                    n_views = len(yolo_teacher_out["dfl_views"])
                                    for d_v, t_sc_lvls, w_v in yolo_teacher_out["dfl_views"]:
                                        dv_pos = d_v[b1["ib_gk"], b1["sel_gk"]].detach().float().reshape(-1, 4, self.config.reg_max)
                                        tsc_pos = t_sc_lvls.detach().to(device=device, dtype=torch.float32).view(3, 4)[lvl_pos]
                                        if w_v is None:
                                            wv_pos = torch.full(
                                                (dv_pos.shape[0], 1, 1), 1.0 / float(n_views), device=device, dtype=torch.float32
                                            )
                                        else:
                                            wv_pos = w_v[b1["ib_gk"], b1["sel_gk"]].detach().float().reshape(-1, 1, 1)
                                        v_logits.append(dv_pos)
                                        v_scales.append(tsc_pos)
                                        v_weights.append(wv_pos)
                                        p_dec = F.softmax(dv_pos, dim=-1)
                                        wv_2d = wv_pos.squeeze(-1)
                                        exp_phys_px = exp_phys_px + wv_2d * (p_dec * bins_f).sum(dim=-1) * tsc_pos * str_pos
                                        over_bins = (
                                            bins_f[None, None, :] * tsc_pos.unsqueeze(-1)
                                            - float(self.config.reg_max - 1) * s_sc_pos.unsqueeze(-1)
                                        ).clamp_min(0.0)
                                        clip_loss_px = clip_loss_px + wv_2d * (p_dec * over_bins).sum(dim=-1) * str_pos
                                    q_dfl = project_decoded_then_temper(
                                        v_logits, v_scales, v_weights, s_sc_pos, temperature=temp_dfl
                                    )
                                    acc_mask = (w_box_pos > 0.0).float()
                                    acc_cnt = acc_mask.sum().clamp(min=1.0)
                                    terms["dfl_expected_px"] = (exp_phys_px.mean(dim=-1) * acc_mask).sum() / acc_cnt
                                    terms["dfl_clip_px"] = (clip_loss_px.mean(dim=-1) * acc_mask).sum() / acc_cnt
                                    terms["dfl_accepted_rows"] = acc_mask.sum()
                                kl_dfl = (
                                    F.kl_div(
                                        F.log_softmax(s_dfl_pos / temp_dfl, dim=-1),
                                        q_dfl,
                                        reduction="none",
                                    )
                                    .sum(dim=-1)
                                    .mean(dim=-1)
                                    * (temp_dfl * temp_dfl)
                                )
                            else:
                                t_dfl_pos = yolo_teacher_out["dfl"][b1["ib_gk"], b1["sel_gk"]].detach().float().reshape(-1, 4, self.config.reg_max)
                                kl_dfl = (
                                    F.kl_div(
                                        F.log_softmax(s_dfl_pos / temp_dfl, dim=-1),
                                        F.softmax(t_dfl_pos / temp_dfl, dim=-1),
                                        reduction="none",
                                    )
                                    .sum(dim=-1)
                                    .mean(dim=-1)
                                    * (temp_dfl * temp_dfl)
                                )
                            box_term = box_term + 0.25 * kl_dfl
                        w_b_sum = w_box_pos.sum()
                        kd_box_pos = torch.where(
                            w_b_sum > 0.0,
                            (box_term * w_box_pos).sum() / w_b_sum.clamp(min=1.0),
                            total * 0.0,
                        )
                    if self.homologous_kd:
                        # Unified unlabeled-object box transfer alongside positive sub-pixel/DFL transfer
                        with torch.no_grad():
                            t_max_prob = t_logits.float().amax(dim=-1).sigmoid()
                            gt_pos_mask = wanted_1.amax(dim=-1) > 0.0
                            fg_unl = ((t_max_prob > 0.22) & (~gt_pos_mask)).float()
                            w_unl = t_max_prob * fg_unl
                        ciou_unl, _ = aligned_ciou(
                            output["one"]["boxes"].float().reshape(-1, 4),
                            yolo_teacher_out["boxes"].detach().float().reshape(-1, 4),
                        )
                        w_unl_sum = w_unl.sum()
                        kd_box_unl = torch.where(
                            w_unl_sum > 0.0,
                            ((1.0 - ciou_unl.view_as(w_unl)) * w_unl).sum() / w_unl_sum.clamp(min=1.0),
                            total * 0.0,
                        )
                        kd_box = kd_box_pos + 0.50 * kd_box_unl
                    else:
                        kd_box = kd_box_pos
                else:
                    with torch.no_grad():
                        t_max_prob = t_logits.float().amax(dim=-1).sigmoid()
                        gt_pos_mask = wanted_1.amax(dim=-1) > 0.0
                        fg_f = ((t_max_prob > 0.20) & (~gt_pos_mask)).float()
                        w_b = t_max_prob * fg_f
                    ciou_kd, _ = aligned_ciou(
                        output["one"]["boxes"].float().reshape(-1, 4),
                        yolo_teacher_out["boxes"].detach().float().reshape(-1, 4),
                    )
                    w_sum = w_b.sum()
                    kd_box = torch.where(
                        w_sum > 0.0,
                        ((1.0 - ciou_kd.view_as(w_b)) * w_b).sum() / w_sum.clamp(min=1.0),
                        total * 0.0,
                    )
                del wanted_1

            kd_neck = total * 0.0
            if self.neck_projections is not None and "neck_features" in output and yolo_teacher_out.get("feats") is not None:
                # fused_spatial_affinity_loss & fused_unit_cosine_loss imported at module top

                foveal_80 = None
                if self.kd_v2 and g_cnt > 0 and fg_80 is not None:
                    with torch.no_grad():
                        h80, w80 = fg_80.shape[-2], fg_80.shape[-1]
                        foveal_80 = torch.zeros((fg_80.shape[0], h80, w80), device=device, dtype=torch.float32)
                        scale_y = float(h80) / float(max(1, input_size))
                        scale_x = float(w80) / float(max(1, input_size))
                        bx_f = packed.boxes.float()
                        areas = ((bx_f[:, 2] - bx_f[:, 0]).clamp(min=2.0) * (bx_f[:, 3] - bx_f[:, 1]).clamp(min=2.0))
                        boosts = 4.2 * (1024.0 / areas.clamp(min=64.0)).sqrt().clamp(0.55, 3.20)
                        x0s = (bx_f[:, 0] * scale_x).floor().long().clamp(0, w80 - 1)
                        y0s = (bx_f[:, 1] * scale_y).floor().long().clamp(0, h80 - 1)
                        x1s = (bx_f[:, 2] * scale_x).ceil().long().clamp(1, w80)
                        y1s = (bx_f[:, 3] * scale_y).ceil().long().clamp(1, h80)
                        # Vectorized grid mask stamp across all GT boxes in batch (zero Python per-GT loop!)
                        gy = torch.arange(h80, device=device)[None, :, None]
                        gx = torch.arange(w80, device=device)[None, None, :]
                        in_b = (gy >= y0s[:, None, None]) & (gy < y1s[:, None, None]) & (gx >= x0s[:, None, None]) & (gx < x1s[:, None, None])
                        stamped = in_b.float() * boosts[:, None, None]
                        foveal_80.scatter_reduce_(
                            0,
                            packed.batch[:, None, None].expand(-1, h80, w80),
                            stamped,
                            reduce="amax",
                            include_self=True,
                        )

                use_bf16_proj = device.type == "cuda"
                neck_losses = []
                for lvl_i, (proj, s_f, t_f) in enumerate(zip(self.neck_projections, output["neck_features"], yolo_teacher_out["feats"])):
                    s_raw_sub = s_f[:, : proj.in_channels]
                    s_in = (
                        s_raw_sub.detach() + adapter_grad_scale * (s_raw_sub - s_raw_sub.detach())
                        if adapter_grad_scale < 1.0
                        else s_raw_sub
                    )
                    if use_bf16_proj:
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            p_f = proj(s_in)
                    else:
                        p_f = proj(s_in.float())
                    w_fg = None
                    if self.kd_v2 and foveal_80 is not None:
                        if lvl_i == 0 and foveal_80.shape[-2:] == s_f.shape[-2:]:
                            w_fg = 1.0 + foveal_80
                        elif lvl_i == 1:
                            w_fg = 1.0 + 0.75 * F.max_pool2d(foveal_80.unsqueeze(1), 2, stride=2).squeeze(1)
                        elif fg_80 is not None:
                            w_fg = 1.0 + 2.5 * F.interpolate(fg_80, size=s_f.shape[-2:], mode="area")[:, 0]
                    elif (is_apache_dfine or self.homologous_kd) and fg_80 is not None:
                        w_fg = 1.0 + 3.0 * (
                            fg_80[:, 0]
                            if fg_80.shape[-2:] == s_f.shape[-2:]
                            else F.interpolate(fg_80, size=s_f.shape[-2:], mode="area")[:, 0]
                        )
                    t_det_f = t_f.detach()
                    cos_nl = fused_unit_cosine_loss(p_f, t_det_f, w_fg, use_compiled=self.compile_kernels)
                    if is_apache_dfine or self.homologous_kd:
                        aff_nl = fused_spatial_affinity_loss(s_raw_sub, t_det_f, w_fg, use_compiled=self.compile_kernels)
                        neck_losses.append(0.65 * cos_nl + 0.35 * aff_nl)
                    else:
                        neck_losses.append(cos_nl)
                kd_neck = torch.stack(neck_losses).mean()

            kd_proto = total * 0.0
            if self.homologous_kd and self.kd_v2 and g_cnt > 0 and all_gt_rois is not None and t_gt_rois is not None:
                # Dimension-free 16x16 AC-centered intra-ROI pairwise Cosine Gram affinity (0 DC bias / 0 rank conflict!)
                m_lim = min(g_cnt, 192)
                s_src_r = all_gt_rois[:m_lim, :-1] if getattr(self.config, "const_proto", False) else all_gt_rois[:m_lim]
                s_r16 = F.avg_pool2d(s_src_r.float(), 4, stride=4).flatten(2)
                s_r16 = s_r16 - s_r16.mean(dim=2, keepdim=True)
                with torch.no_grad():
                    t_raw_r = t_gt_rois[:m_lim].float()
                    td = self.teacher_proto_dim
                    strip_last = bool(getattr(self.config, "const_proto", False))
                    b_dims = yolo_teacher_out.get("proto_block_dims")
                    if b_dims and sum(int(d) for d in b_dims) == int(t_raw_r.shape[1]):
                        gram_acc = None
                        for blk in t_raw_r.split([int(d) for d in b_dims], dim=1):
                            b_src = blk[:, :-1] if (strip_last and blk.shape[1] > 1) else blk
                            b_16 = F.avg_pool2d(b_src, 4, stride=4).flatten(2)
                            b_16 = b_16 - b_16.mean(dim=2, keepdim=True)
                            g_blk = torch.bmm(b_16.transpose(1, 2), b_16)
                            gram_acc = g_blk if gram_acc is None else (gram_acc + g_blk)
                        g_norm = gram_acc.diagonal(dim1=-2, dim2=-1).clamp_min(0.0).sqrt().clamp_min(1e-6)
                        gram_t = gram_acc / (g_norm[:, :, None] * g_norm[:, None, :])
                    else:
                        if strip_last and td > 1:
                            if t_raw_r.shape[1] == td:
                                t_raw_r = t_raw_r[:, :-1]
                            elif t_raw_r.shape[1] == 2 * td:
                                t_raw_r = torch.cat((t_raw_r[:, : td - 1], t_raw_r[:, td : 2 * td - 1]), dim=1)
                        t_r16 = F.avg_pool2d(t_raw_r, 4, stride=4).flatten(2)
                        t_r16 = t_r16 - t_r16.mean(dim=2, keepdim=True)
                        t_r16_n = F.normalize(t_r16, dim=1, eps=1e-6)
                        gram_t = torch.bmm(t_r16_n.transpose(1, 2), t_r16_n)
                s_r16_n = F.normalize(s_r16, dim=1, eps=1e-6)
                gram_s = torch.bmm(s_r16_n.transpose(1, 2), s_r16_n)
                kd_proto = F.smooth_l1_loss(gram_s, gram_t, beta=0.08) * 3.0
            elif self.homologous_kd and self.proto_projection is not None and "prototypes" in yolo_teacher_out:
                # fused_unit_cosine_loss imported at module top

                s_p_raw = output["prototypes"]
                s_p_in = (
                    s_p_raw.detach() + adapter_grad_scale * (s_p_raw - s_p_raw.detach())
                    if adapter_grad_scale < 1.0
                    else s_p_raw
                )
                if device.type == "cuda":
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        p_proto = self.proto_projection(s_p_in)
                else:
                    p_proto = self.proto_projection(s_p_in.float())
                t_proto = yolo_teacher_out["prototypes"][:, : self.teacher_proto_dim].detach()
                cos_pr = fused_unit_cosine_loss(p_proto, t_proto, None, use_compiled=self.compile_kernels)
                dx_s = p_proto[:, :, :, 1:] - p_proto[:, :, :, :-1]
                dx_t = t_proto[:, :, :, 1:] - t_proto[:, :, :, :-1]
                dy_s = p_proto[:, :, 1:, :] - p_proto[:, :, :-1, :]
                dy_t = t_proto[:, :, 1:, :] - t_proto[:, :, :-1, :]
                grad_pr = 0.5 * (
                    fused_unit_cosine_loss(dx_s, dx_t, None, use_compiled=False)
                    + fused_unit_cosine_loss(dy_s, dy_t, None, use_compiled=False)
                )
                kd_proto = 0.65 * cos_pr + 0.35 * grad_pr

            if is_apache_dfine:
                kd_total = 0.5 * kl_cls + 1.25 * kd_box + 1.0 * kd_mask + 1.0 * kd_neck
            elif self.homologous_kd and self.kd_v2:
                kd_total = 1.45 * kl_cls + 1.25 * kd_box + 2.05 * kd_mask + 0.75 * kd_neck + 0.80 * kd_proto + 0.35 * kd_sem
            elif self.homologous_kd:
                kd_total = 1.5 * kl_cls + 1.25 * kd_box + 1.25 * kd_mask + 0.75 * kd_neck + 0.75 * kd_proto
            elif self.self_kd:
                kd_total = 1.5 * kl_cls + 1.0 * kd_box + 1.0 * kd_mask
            else:
                kd_total = 2.0 * kl_cls + 2.0 * kd_box + 1.0 * kd_mask + 0.5 * kd_neck
            total = total + yolo_distill_weight * kd_total
            kd_key = (
                "apache_distillation"
                if is_apache_dfine
                else ("homologous_distillation" if self.homologous_kd else ("self_distillation" if self.self_kd else "yolo_distillation"))
            )
            terms[kd_key] = kd_total
            terms["kd_box"] = kd_box
            terms["kd_mask"] = kd_mask
            terms["kd_cls"] = kl_cls
            terms["kd_neck"] = kd_neck
            if self.homologous_kd:
                terms["kd_proto"] = kd_proto
                if self.kd_v2:
                    terms["kd_sem"] = kd_sem
            terms["loss"] = total

        if not sync_terms:
            return total, {
                k: (v.detach().float() if isinstance(v, torch.Tensor) else float(v)) for k, v in terms.items()
            }

        t_keys = [k for k, v in terms.items() if isinstance(v, torch.Tensor)]
        scalar_out = {k: float(v) for k, v in terms.items() if not isinstance(v, torch.Tensor)}
        if t_keys:
            vals = torch.stack([terms[k].detach().float() for k in t_keys]).cpu().tolist()
            for k, val in zip(t_keys, vals):
                scalar_out[k] = float(val)
        return total, scalar_out


class ScheduleAwareEMA:
    """EMA with schedule-calibrated warmup tau, per-lineage fresh-graft warmup, and multi-tensor fused updates."""

    def __init__(
        self,
        model: nn.Module,
        steps_per_epoch: int = 128,
        decay_override: float | None = None,
        fresh_names: set | None = None,
        fresh_tau: float | None = None,
    ):
        import copy

        self.model = copy.deepcopy(model).eval().requires_grad_(False)
        self.updates = 0
        self.fresh_updates = 0
        self.tau = min(2000.0, max(64.0, 2.0 * steps_per_epoch))
        self.fresh_tau = float(fresh_tau) if fresh_tau is not None else min(800.0, max(64.0, 0.5 * steps_per_epoch))
        default_decay = min(0.9998, max(0.994, 1.0 - 1.0 / max(160.0, 1.5 * steps_per_epoch)))
        self.decay = float(decay_override) if decay_override is not None else default_decay
        self.fresh_names = set(fresh_names or ())
        self._cached_src_id = None
        self._float_groups = []
        self._fresh_float_groups = []
        self._nonfloat_groups = []

    def _build_cache(self, model: nn.Module):
        ema_params = dict(self.model.named_parameters())
        ema_bufs = dict(self.model.named_buffers())
        src_params = dict(model.named_parameters())
        src_bufs = dict(model.named_buffers())
        by_dtype = {}
        fresh_by_dtype = {}
        nonfloat_by_dtype = {}
        for name, dst in (*ema_params.items(), *ema_bufs.items()):
            src = src_params[name] if name in src_params else src_bufs[name]
            key = (dst.device, dst.dtype)
            if not dst.is_floating_point():
                nonfloat_by_dtype.setdefault(key, ([], []))[0].append(dst)
                nonfloat_by_dtype[key][1].append(src.detach())
            elif name in self.fresh_names:
                fresh_by_dtype.setdefault(key, ([], []))[0].append(dst)
                fresh_by_dtype[key][1].append(src.detach())
            else:
                by_dtype.setdefault(key, ([], []))[0].append(dst)
                by_dtype[key][1].append(src.detach())
        self._float_groups = list(by_dtype.values())
        self._fresh_float_groups = list(fresh_by_dtype.values())
        self._nonfloat_groups = list(nonfloat_by_dtype.values())
        self._cached_src_id = id(model)

    @torch.no_grad()
    def update(self, model: nn.Module, steps: int = 1):
        k = int(max(1, steps))
        self.updates += k
        self.fresh_updates += k
        d_single = self.decay * (1.0 - math.exp(-self.updates / self.tau))
        d = d_single ** k if k > 1 else d_single
        if self._cached_src_id != id(model):
            self._build_cache(model)
        w = 1.0 - d
        for dst_list, src_list in self._float_groups:
            torch._foreach_lerp_(dst_list, src_list, w)
        if self._fresh_float_groups:
            d_f_single = self.decay * (1.0 - math.exp(-self.fresh_updates / self.fresh_tau))
            d_fresh = d_f_single ** k if k > 1 else d_f_single
            w_fresh = 1.0 - d_fresh
            for dst_list, src_list in self._fresh_float_groups:
                torch._foreach_lerp_(dst_list, src_list, w_fresh)
        for dst_list, src_list in self._nonfloat_groups:
            torch._foreach_copy_(dst_list, src_list)


def build_next_optimizer(model: nn.Module, criterion: nn.Module, lr: float = 1e-3, weight_decay: float = 0.01):
    decay, dw_decay, no_decay = [], [], []
    all_params = []
    for _, module in [("model", model), ("criterion", criterion)]:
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
            ):
                no_decay.append(param)
            elif param.ndim == 4 and param.shape[1] == 1 and max(param.shape[2], param.shape[3]) > 1:
                dw_decay.append(param)
            else:
                decay.append(param)
    use_fused = bool(all_params) and all(p.is_cuda for p in all_params)
    return torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": weight_decay},
            {"params": dw_decay, "weight_decay": weight_decay * 0.1},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=lr,
        betas=(0.9, 0.999),
        fused=use_fused,
    )


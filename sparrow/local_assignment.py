"""Batch the independent student's matching without per-image device barriers.

Matching costs and collision rules are the same as ``loss.assign``. Packing
ground truths allows one CPU transfer for all Hungarian problems in a batch.
The dense auxiliary branch resolves collisions entirely on the device.
"""

from dataclasses import dataclass

import numpy as np
import torch
from torch.nn import functional as F

from .geometry import aligned_giou, box_area

try:
    from scipy.optimize import linear_sum_assignment as _scipy_lsa
except ImportError:
    _scipy_lsa = None


def _hungarian_lsa(cost_matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact O(R^2 * C) vectorized NumPy Hungarian solver when SciPy is unavailable."""
    c = np.asarray(cost_matrix, dtype=np.float64)
    if c.ndim != 2:
        raise ValueError(f"Expected 2D cost matrix, got shape {c.shape}")
    n_rows, n_cols = c.shape
    if n_rows == 0 or n_cols == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    transposed = False
    if n_rows > n_cols:
        c = c.T.copy()
        n_rows, n_cols = c.shape
        transposed = True

    u = np.zeros(n_rows + 1, dtype=np.float64)
    v = np.zeros(n_cols + 1, dtype=np.float64)
    p = np.zeros(n_cols + 1, dtype=np.int64)
    way = np.zeros(n_cols + 1, dtype=np.int64)

    for i in range(1, n_rows + 1):
        p[0] = i
        j0 = 0
        minv = np.full(n_cols + 1, np.inf, dtype=np.float64)
        used = np.zeros(n_cols + 1, dtype=bool)
        while True:
            used[j0] = True
            i0 = int(p[j0])
            cur = c[i0 - 1] - u[i0] - v[1:]
            free = ~used[1:]
            better = free & (cur < minv[1:])
            minv[1:][better] = cur[better]
            way[1:][better] = j0
            free_idx = np.nonzero(free)[0] + 1
            j1 = int(free_idx[int(np.argmin(minv[free_idx]))])
            delta = float(minv[j1])
            used_idx = np.nonzero(used)[0]
            u[p[used_idx]] += delta
            v[used_idx] -= delta
            minv[free_idx] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while j0 != 0:
            j1 = int(way[j0])
            p[j0] = p[j1]
            j0 = j1

    col_for_row = np.empty(n_rows, dtype=np.int64)
    for j in range(1, n_cols + 1):
        if p[j] > 0:
            col_for_row[p[j] - 1] = j - 1
    rows = np.arange(n_rows, dtype=np.int64)
    if transposed:
        order = np.argsort(col_for_row)
        return col_for_row[order], rows[order]
    return rows, col_for_row


def linear_sum_assignment(cost_matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if _scipy_lsa is not None:
        return _scipy_lsa(cost_matrix)
    return _hungarian_lsa(cost_matrix)


@dataclass
class PackedTargets:
    boxes: torch.Tensor
    labels: torch.Tensor
    batch: torch.Tensor
    counts: tuple
    scores: torch.Tensor | None = None


def pack_targets(targets, device):
    counts = tuple(len(target["boxes"]) for target in targets)
    boxes = torch.cat([target["boxes"] for target in targets]).to(device, non_blocking=True).float()
    labels = torch.cat([target["labels"] for target in targets]).to(device, non_blocking=True)
    batch = torch.tensor([i for i, count in enumerate(counts) for _ in range(count)],
                         dtype=torch.long, device=device)
    scores = None
    if any("inst_scores" in target for target in targets):
        score_parts = []
        for target in targets:
            n_t = len(target["boxes"])
            if n_t == 0:
                continue
            if "inst_scores" in target:
                score_parts.append(target["inst_scores"].float())
            else:
                score_parts.append(torch.ones((n_t,), dtype=torch.float32))
        scores = (
            torch.cat(score_parts, dim=0).to(device, non_blocking=True)
            if score_parts
            else torch.empty((0,), dtype=torch.float32, device=device)
        )
    return PackedTargets(boxes, labels, batch, counts, scores=scores)


@torch.no_grad()
def assign_batch(prediction, target, mode="one", topk=8):
    """Return image index, prediction index, and packed ground-truth index."""
    if mode not in ("one", "many"):
        raise ValueError(f"Unknown assignment mode: {mode}")
    boxes, labels, batch = target.boxes, target.labels, target.batch
    if not len(boxes):
        empty = torch.empty(0, device=boxes.device, dtype=torch.long)
        return empty, empty, empty
    count = prediction["boxes"].shape[1]
    candidates = prediction["boxes"].float()[batch]
    probability = prediction["logits"].float()[batch[:, None],
                                              torch.arange(count, device=boxes.device)[None],
                                              labels[:, None]].sigmoid().clamp(1e-6, 1 - 1e-6)
    low = torch.maximum(boxes[:, None, :2], candidates[..., :2])
    high = torch.minimum(boxes[:, None, 2:], candidates[..., 2:])
    intersection = (high - low).clamp(min=0).prod(-1)
    iou = intersection / (box_area(boxes)[:, None] + box_area(candidates) - intersection).clamp(min=1e-7)
    del low, high, intersection
    centers = (boxes[:, :2] + boxes[:, 2:]) / 2
    half = (boxes[:, 2:] - boxes[:, :2]) / 2
    strides = prediction["strides"].float()[None]
    delta = (prediction["points"].float()[None] - centers[:, None]).abs()
    inside = (delta <= torch.maximum(half[:, None], strides * .75)).all(-1)
    distance = (delta / strides).square().sum(-1)
    del delta
    if mode == "one":
        classification = (-.25 * (1 - probability).square() * probability.log()
                          + .75 * probability.square() * (1 - probability).log())
        scale = (boxes[:, 2:] - boxes[:, :2]).clamp(min=16).repeat(1, 2)
        l1 = ((boxes[:, None] - candidates).abs() / scale[:, None]).mean(-1)
        costs = classification + 3 * (1 - iou) + l1 + (~inside).float() * 5 + distance * .01
        # A single synchronization replaces one per image. SciPy receives the
        # exact same per-image cost matrices and deterministic tie order.
        costs = costs.cpu().numpy()
        image_ids, locations, ground_truth = [], [], []
        offset = 0
        for image, size in enumerate(target.counts):
            if size:
                gt, loc = linear_sum_assignment(costs[offset:offset + size])
                image_ids.append(np.full(len(loc), image, dtype=np.int64))
                locations.append(loc)
                ground_truth.append(gt + offset)
            offset += size
        packed = np.stack([np.concatenate(values) for values in (image_ids, locations, ground_truth)])
        result = torch.as_tensor(packed, device=boxes.device)
        return tuple(result.unbind())

    metric = (probability.sqrt() * iou.clamp(min=1e-4).pow(4)).masked_fill(~inside, -1)
    selected = metric.topk(min(topk, count), dim=1).indices
    quality = (iou - 1e-4 * distance).gather(1, selected)
    eligible = inside.gather(1, selected)
    quality = quality.masked_fill(~eligible, -float("inf"))
    cells = batch[:, None] * count + selected
    flat_cells, flat_quality = cells.flatten(), quality.flatten()
    best = torch.full((len(target.counts) * count,), -float("inf"), device=boxes.device)
    best.scatter_reduce_(0, flat_cells, flat_quality, reduce="amax", include_self=True)
    gt = torch.arange(len(boxes), device=boxes.device)[:, None].expand_as(selected)
    winners = eligible & (quality == best[cells])
    # torch.max in the original matcher selects the first GT on exact ties.
    proposed = torch.where(winners, gt, len(boxes)).flatten()
    owner = torch.full_like(best, len(boxes), dtype=torch.long)
    owner.scatter_reduce_(0, flat_cells, proposed, reduce="amin", include_self=True)
    cells = torch.where(owner != len(boxes))[0]
    return cells.div(count, rounding_mode="floor"), cells.remainder(count), owner[cells]


def dense_detection_loss(prediction, target):
    """Vectorized equivalent of DetectionLoss.branch(..., mode='many')."""
    logits, boxes = prediction["logits"].float(), prediction["boxes"].float()
    image, location, matched = assign_batch(prediction, target, "many")
    scores = torch.zeros_like(logits)
    positive = torch.zeros_like(logits, dtype=torch.bool)
    giou_loss, l1_loss = boxes.sum() * 0, boxes.sum() * 0
    normalizer = max(len(location), 1)
    if len(location):
        chosen, wanted = boxes[image, location], target.boxes[matched]
        giou, iou = aligned_giou(chosen, wanted)
        scores[image, location, target.labels[matched]] = iou.detach().clamp(min=.1)
        positive[image, location, target.labels[matched]] = True
        giou_loss = (1 - giou).sum()
        scale = (wanted[:, 2:] - wanted[:, :2]).clamp(min=8).repeat(1, 2)
        l1_loss = F.smooth_l1_loss(chosen / scale, wanted / scale, reduction="sum")
    weights = torch.where(positive, 1., .75 * logits.sigmoid().detach().square())
    classification = (F.binary_cross_entropy_with_logits(logits, scores, reduction="none") * weights).sum()
    return (classification + 5 * giou_loss + l1_loss) / normalizer

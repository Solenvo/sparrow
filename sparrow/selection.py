"""Small, NumPy-only duplicate suppression for optional dense student heads."""

import numpy as np


def nms_indices(detections, iou_threshold=.6, max_detections=100):
    """Indices in descending score order; suppression is class-aware."""
    if not 0 < iou_threshold < 1 or max_detections < 1:
        raise ValueError("Expected IoU threshold in (0,1) and a positive detection limit")
    detections = np.asarray(detections)
    if detections.ndim != 2 or detections.shape[1] != 6:
        raise ValueError("Expected [N,6] boxes, scores, and class IDs")
    boxes = detections[:, :4]
    area = np.maximum(boxes[:, 2:] - boxes[:, :2], 0).prod(1)
    order = np.argsort(-detections[:, 4], kind="stable")
    selected = []
    while len(order) and len(selected) < max_detections:
        first, tail = order[0], order[1:]
        selected.append(first)
        intersection = np.maximum(np.minimum(boxes[first, 2:], boxes[tail, 2:]) -
                                  np.maximum(boxes[first, :2], boxes[tail, :2]), 0).prod(1)
        overlap = intersection / np.maximum(area[first] + area[tail] - intersection, 1e-9)
        different_class = detections[tail, 5] != detections[first, 5]
        order = tail[different_class | (overlap <= iou_threshold)]
    return np.asarray(selected, dtype=np.int64)


def _check_vote(vote_iou, vote_power):
    if vote_iou is not None and not 0 < vote_iou <= 1:
        raise ValueError("vote_iou must be None or in (0, 1]")
    if vote_power < 0:
        raise ValueError("vote_power must be non-negative")


def nms_vote(detections, coefficients=None, iou_threshold=.6, max_detections=100, vote_iou=.65, vote_power=4.,
             *, coef_vote_iou=None, coef_vote_power=None, vote_iou_power=0., cluster_prior_alpha=0.,
             return_scores=False):
    """Class-aware NMS, then score-weighted voting inside each kept detection's cluster.

    A dense head predicts every object several times. NMS keeps one prediction per
    cluster; voting replaces its box (and mask coefficients, when given) by the
    average over all same-class candidates whose IoU with the kept box is at least
    `vote_iou`, the kept box included, weighted by score ** vote_power. Scores and
    classes remain those of the kept detection unless `cluster_prior_alpha > 0`.

    Returns (indices, boxes, coefficients), or (indices, boxes, coefficients, scores)
    when `return_scores=True`. `indices` equals nms_indices(...); `vote_iou=None`
    returns the kept boxes and coefficients unchanged.
    """
    _check_vote(vote_iou, vote_power)
    c_iou = vote_iou if coef_vote_iou is None else coef_vote_iou
    c_pow = vote_power if coef_vote_power is None else coef_vote_power
    _check_vote(c_iou, c_pow)
    detections = np.asarray(detections)
    keep = nms_indices(detections, iou_threshold, max_detections)
    boxes = detections[keep, :4].astype(np.float32, copy=True)
    kept_scores = detections[keep, 4].astype(np.float32, copy=True)
    kept_coefficients = None
    if coefficients is not None:
        coefficients = np.asarray(coefficients, dtype=np.float32)
        if len(coefficients) != len(detections):
            raise ValueError("Expected one coefficient vector per detection")
        kept_coefficients = coefficients[keep].copy()
    if (vote_iou is None and c_iou is None) or not len(keep):
        return (keep, boxes, kept_coefficients, kept_scores) if return_scores else (keep, boxes, kept_coefficients)
    pool = detections[:, :4].astype(np.float64)
    area = np.maximum(pool[:, 2:] - pool[:, :2], 0).prod(1)
    kept = pool[keep]
    intersection = np.maximum(np.minimum(kept[:, None, 2:], pool[None, :, 2:]) -
                              np.maximum(kept[:, None, :2], pool[None, :, :2]), 0).prod(2)
    overlap = intersection / np.maximum(area[keep, None] + area[None] - intersection, 1e-9)
    same_class = detections[keep, 5][:, None] == detections[None, :, 5]
    scores_f64 = detections[None, :, 4].astype(np.float64)
    if vote_iou is not None:
        base_weight = ((overlap >= vote_iou) & same_class) * (scores_f64 ** vote_power)
        if cluster_prior_alpha > 0.0:
            w_max = np.maximum(base_weight.max(1), 1e-12)
            n_eff = base_weight.sum(1) / w_max
            kept_scores = np.minimum(
                kept_scores * (1.0 + cluster_prior_alpha * np.clip((n_eff - 1.0) / 4.0, 0.0, 1.0)),
                0.999,
            ).astype(np.float32)
        weight = base_weight * (np.maximum(overlap, 1e-6) ** vote_iou_power) if vote_iou_power > 0.0 else base_weight
        total = weight.sum(1, keepdims=True)
        voted = total[:, 0] > 0
        boxes[voted] = ((weight @ pool)[voted] / total[voted]).astype(np.float32)
    if kept_coefficients is not None and c_iou is not None:
        if c_iou == vote_iou and c_pow == vote_power and vote_iou_power == 0.0:
            c_weight, c_total, c_voted = weight, total, voted
        else:
            c_weight = ((overlap >= c_iou) & same_class) * (scores_f64 ** c_pow)
            c_total = c_weight.sum(1, keepdims=True)
            c_voted = c_total[:, 0] > 0
        kept_coefficients[c_voted] = ((c_weight @ coefficients.astype(np.float64))[c_voted] / c_total[c_voted]).astype(np.float32)
    return (keep, boxes, kept_coefficients, kept_scores) if return_scores else (keep, boxes, kept_coefficients)


def nms_vote_torch(boxes, scores, classes, coefficients=None, iou_threshold=.6, max_detections=100,
                   vote_iou=.65, vote_power=4., *, coef_vote_iou=None, coef_vote_power=None,
                   vote_iou_power=0., cluster_prior_alpha=0., return_scores=False):
    """Torch counterpart of nms_vote for [N,4] boxes, [N] scores and [N] class IDs on any device."""
    import torch
    from torchvision.ops import batched_nms, box_iou

    _check_vote(vote_iou, vote_power)
    c_iou = vote_iou if coef_vote_iou is None else coef_vote_iou
    c_pow = vote_power if coef_vote_power is None else coef_vote_power
    _check_vote(c_iou, c_pow)
    if not 0 < iou_threshold < 1 or max_detections < 1:
        raise ValueError("Expected IoU threshold in (0,1) and a positive detection limit")
    boxes, scores = boxes.float(), scores.float()
    keep = batched_nms(boxes, scores, classes, iou_threshold)[:max_detections]
    kept_boxes = boxes[keep].clone()
    kept_scores = scores[keep].clone()
    kept_coefficients = None if coefficients is None else coefficients[keep].float().clone()
    if (vote_iou is None and c_iou is None) or not len(keep):
        return (keep, kept_boxes, kept_coefficients, kept_scores) if return_scores else (keep, kept_boxes, kept_coefficients)
    iou_mat = box_iou(kept_boxes, boxes)
    same_cls = classes[keep][:, None] == classes[None, :]
    # Metal has no float64 tensors. Float32 still represents 0.001 ** 6.
    vote_dtype = torch.float32 if scores.device.type == "mps" else torch.float64
    vote_scores = scores.to(vote_dtype)
    if vote_iou is not None:
        base_weight = ((iou_mat >= vote_iou) & same_cls).to(vote_dtype) * vote_scores.pow(vote_power)[None, :]
        if cluster_prior_alpha > 0.0:
            w_max = base_weight.amax(dim=1, keepdim=True).clamp(min=1e-12)
            n_eff = (base_weight.sum(1, keepdim=True) / w_max).squeeze(1).float()
            kept_scores = (kept_scores * (1.0 + cluster_prior_alpha * ((n_eff - 1.0).clamp(0.0, 4.0) / 4.0))).clamp(max=0.999)
        weight = (
            base_weight * iou_mat.to(vote_dtype).clamp(min=1e-6).pow(vote_iou_power)
            if vote_iou_power > 0.0
            else base_weight
        )
        total = weight.sum(1, keepdim=True)
        voted = total > 0
        kept_boxes = torch.where(voted, ((weight @ boxes.to(vote_dtype)) / total.clamp(min=1e-30)).float(), kept_boxes)
    if kept_coefficients is not None and c_iou is not None:
        if c_iou == vote_iou and c_pow == vote_power and vote_iou_power == 0.0:
            c_weight, c_total, c_voted = weight, total, voted
        else:
            c_weight = ((iou_mat >= c_iou) & same_cls).to(vote_dtype) * vote_scores.pow(c_pow)[None, :]
            c_total = c_weight.sum(1, keepdim=True)
            c_voted = c_total > 0
        kept_coefficients = torch.where(
            c_voted, ((c_weight @ coefficients.to(vote_dtype)) / c_total.clamp(min=1e-30)).float(), kept_coefficients
        )
    return (keep, kept_boxes, kept_coefficients, kept_scores) if return_scores else (keep, kept_boxes, kept_coefficients)


def proto_silhouette_iou_torch(coefficients, prototypes, boxes, input_size: int | tuple[int, int] = 640):
    """Zero-sync [K, K] pairwise foreground Mask IoU in pooled prototype space."""
    import torch
    from torch.nn import functional as F

    k = len(coefficients)
    if k <= 1:
        return torch.eye(k, device=prototypes.device, dtype=torch.float32)
    in_h, in_w = (input_size, input_size) if np.isscalar(input_size) else input_size
    p_src = F.avg_pool2d(prototypes.float().unsqueeze(0), 2, 2)[0] if min(prototypes.shape[-2:]) >= 80 else prototypes.float()
    h, w = p_src.shape[-2:]
    logits = (coefficients.float() @ p_src.flatten(1)).reshape(k, h, w)
    xs = (torch.arange(w, device=prototypes.device, dtype=torch.float32) + 0.5) * (float(in_w) / w)
    ys = (torch.arange(h, device=prototypes.device, dtype=torch.float32) + 0.5) * (float(in_h) / h)
    inside = (
        (xs[None, None, :] >= boxes[:, 0, None, None])
        & (xs[None, None, :] < boxes[:, 2, None, None])
        & (ys[None, :, None] >= boxes[:, 1, None, None])
        & (ys[None, :, None] < boxes[:, 3, None, None])
    )
    m = ((logits > 0.0) & inside).flatten(1).float()
    inter = m @ m.t()
    areas = m.sum(dim=1)
    union = (areas[:, None] + areas[None, :] - inter).clamp(min=1e-6)
    return inter / union


def silhouette_scores(boxes, scores, classes, coefficients, prototypes, input_hw, alpha, threshold):
    """Reduce competing class scores only when both the box and silhouette agree."""
    from torchvision.ops import box_iou

    overlaps = proto_silhouette_iou_torch(coefficients, prototypes, boxes, input_hw)
    if alpha > 0.0:
        rivals = (
            (classes[:, None] != classes[None, :])
            & (scores[None, :] > scores[:, None])
            & (box_iou(boxes, boxes) >= threshold)
            & (overlaps >= threshold)
        )
        strongest = (scores[None, :] * rivals.float()).amax(dim=1)
        scores = scores * (1.0 - alpha * strongest).clamp(min=0.05)
    return scores, overlaps


def greedy_mask_nms_np(scores: np.ndarray, classes: np.ndarray, miou: np.ndarray, iou_threshold: float, max_detections: int = 100) -> np.ndarray:
    """Host-side NumPy greedy class-aware Mask-IoU NMS (~3 us for K<=120, zero GPU syncs)."""
    order = np.argsort(-scores, kind="stable")
    k = len(order)
    suppressed = np.zeros(k, dtype=bool)
    keep = []
    for pos in range(k):
        if suppressed[pos]:
            continue
        i = int(order[pos])
        keep.append(i)
        if len(keep) >= max_detections:
            break
        if pos + 1 < k:
            rem = order[pos + 1 :]
            suppressed[pos + 1 :] |= (classes[rem] == classes[i]) & (miou[i, rem] > iou_threshold)
    return np.asarray(keep, dtype=np.int64)


# Frozen class-agnostic 11-feature post-NMS box-quality logistic calibrator
# fitted strictly on 640 COCO train2017 images (60,732 proposals, L2=0.001, 0 val2017 images).
_COCO80_BOX_RANKER_MEAN = np.array(
    [
        -1.7922488925644477,
        -2.5778083183296214,
        7.720271398229739,
        0.607558490001243,
        0.22118487782388196,
        0.2987624310516006,
        0.09784489072074896,
        0.8395738655074755,
        0.8962238730031689,
        -0.2989189107011225,
        0.6187291921376615,
    ],
    dtype=np.float64,
)
_COCO80_BOX_RANKER_SD = np.array(
    [
        1.203555539073221,
        1.0369067808536634,
        5.365313369668774,
        0.49815193405908975,
        0.4704223981675159,
        0.2647228861849209,
        0.14058602131698164,
        0.3670008036286843,
        0.08563776628500167,
        0.21295192151723688,
        0.1794346171817694,
    ],
    dtype=np.float64,
)
_COCO80_BOX_RANKER_INTERCEPT = -4.6537763645912165
_COCO80_BOX_RANKER_WEIGHTS = np.array(
    [
        2.109551025938694,
        -0.04224953528599901,
        -0.2047412001389475,
        0.05514502559423614,
        -0.0767264675770328,
        -0.15957536927664084,
        -0.00013546099048679754,
        0.07854504357394981,
        -0.022843871227910924,
        -0.042729352132835935,
        -0.1254257259977087,
    ],
    dtype=np.float64,
)
_COCO80_BOX_RANKER_MIX = 0.5


def _pair_iou_f64(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float64)
    left = np.maximum(a[:, None, :2], b[None, :, :2])
    right = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.maximum(0.0, right - left).prod(axis=2)
    aa = np.maximum(0.0, a[:, 2:] - a[:, :2]).prod(axis=1)
    ab = np.maximum(0.0, b[:, 2:] - b[:, :2]).prod(axis=1)
    return inter / np.maximum(aa[:, None] + ab[None, :] - inter, 1.0e-12)


def roi_masks_tight_bboxes_and_areas(roi_masks) -> tuple[np.ndarray, np.ndarray]:
    """Extract tight `[M, 4]` `[x1, y1, x2, y2]` and `[M]` foreground pixel counts from `RoiMask`s (bit-exact to `pycocotools.mask.toBbox`/`area`)."""
    n_m = len(roi_masks) if roi_masks is not None else 0
    bboxes = np.zeros((n_m, 4), dtype=np.float64)
    areas = np.zeros((n_m,), dtype=np.float64)
    if n_m == 0:
        return bboxes, areas
    for idx, rm in enumerate(roi_masks):
        fg = np.asarray(rm.mask)
        if fg.size == 0:
            continue
        cnt = int(np.count_nonzero(fg))
        if cnt <= 0:
            continue
        ys = np.flatnonzero(fg.any(axis=1))
        xs = np.flatnonzero(fg.any(axis=0))
        rx = int(rm.x)
        ry = int(rm.y)
        bboxes[idx, 0] = float(rx + int(xs[0]))
        bboxes[idx, 1] = float(ry + int(ys[0]))
        bboxes[idx, 2] = float(rx + int(xs[-1]) + 1)
        bboxes[idx, 3] = float(ry + int(ys[-1]) + 1)
        areas[idx] = float(cnt)
    return bboxes, areas


def dense_masks_tight_bboxes_and_areas(
    dense_masks: np.ndarray,
    clip_boxes_xyxy: np.ndarray | None = None,
    margin: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract tight `[M, 4]` `[x1, y1, x2, y2]` and `[M]` foreground pixel counts from `[M, H, W]` masks."""
    n_m = int(dense_masks.shape[0]) if dense_masks is not None and dense_masks.ndim == 3 else 0
    bboxes = np.zeros((n_m, 4), dtype=np.float64)
    areas = np.zeros((n_m,), dtype=np.float64)
    if n_m == 0:
        return bboxes, areas
    h_img, w_img = int(dense_masks.shape[1]), int(dense_masks.shape[2])
    for idx in range(n_m):
        if clip_boxes_xyxy is not None and idx < len(clip_boxes_xyxy):
            bx1, by1, bx2, by2 = clip_boxes_xyxy[idx]
            ix1 = max(0, int(np.floor(float(bx1))) - int(margin))
            iy1 = max(0, int(np.floor(float(by1))) - int(margin))
            ix2 = min(w_img, int(np.ceil(float(bx2))) + int(margin))
            iy2 = min(h_img, int(np.ceil(float(by2))) + int(margin))
            if ix2 <= ix1 or iy2 <= iy1:
                continue
            sub = dense_masks[idx, iy1:iy2, ix1:ix2]
        else:
            ix1, iy1 = 0, 0
            sub = dense_masks[idx]
        cnt = int(np.count_nonzero(sub))
        if cnt <= 0:
            continue
        ys = np.flatnonzero(sub.any(axis=1))
        xs = np.flatnonzero(sub.any(axis=0))
        bboxes[idx, 0] = float(ix1 + int(xs[0]))
        bboxes[idx, 1] = float(iy1 + int(ys[0]))
        bboxes[idx, 2] = float(ix1 + int(xs[-1]) + 1)
        bboxes[idx, 3] = float(iy1 + int(ys[-1]) + 1)
        areas[idx] = float(cnt)
    return bboxes, areas


def calibrate_coco80_box_scores_numpy(
    boxes_xyxy: np.ndarray,
    box_scores: np.ndarray,
    box_classes: np.ndarray,
    mask_bboxes_xyxy: np.ndarray | None,
    mask_areas: np.ndarray | None,
    mask_scores: np.ndarray | None,
    mask_classes: np.ndarray | None,
    orig_wh: tuple[int, int],
    *,
    return_f64: bool = False,
) -> np.ndarray:
    """Apply the `train2017`-fitted 11-feature post-NMS box-quality logistic calibrator (~30 us, 0 coord/mask change)."""
    b = np.asarray(boxes_xyxy, dtype=np.float64).reshape(-1, 4)
    n_b = len(b)
    if n_b == 0:
        return np.zeros((0,), dtype=np.float64 if return_f64 else np.float32)
    conf = np.asarray(box_scores, dtype=np.float64).reshape(-1)
    classes = np.asarray(box_classes).reshape(-1)
    width = max(1.0, float(orig_wh[0]))
    height = max(1.0, float(orig_wh[1]))

    wh = np.maximum(b[:, 2:] - b[:, :2], 1.0e-2)
    a = np.clip(np.log(np.sqrt(wh[:, 0] * wh[:, 1]) / max(width, height)), -8.0, 0.0)
    aspect = np.clip(np.abs(np.log(wh[:, 0] / wh[:, 1])), 0.0, 5.0)
    border = (
        (b[:, :2] < 1.0).sum(axis=1)
        + (b[:, 2:] > np.array([[width - 1.0, height - 1.0]], dtype=np.float64)).sum(axis=1)
    ).astype(np.float64)

    iou = _pair_iou_f64(b, b)
    np.fill_diagonal(iou, 0.0)
    same = classes[:, None] == classes[None, :]
    higher = conf[:, None] < conf[None, :]
    duplicates = np.where(same & higher, iou, 0.0).max(axis=1)
    competitors = np.where(~same, (iou ** 2) * conf[None, :], 0.0).max(axis=1)

    matched = np.zeros(n_b, dtype=bool)
    quality = np.full(n_b, 0.75, dtype=np.float64)
    log_ratio = np.zeros(n_b, dtype=np.float64)
    fill = np.full(n_b, 0.5, dtype=np.float64)

    if (
        mask_bboxes_xyxy is not None
        and mask_areas is not None
        and mask_scores is not None
        and mask_classes is not None
        and len(mask_bboxes_xyxy) > 0
    ):
        m = np.asarray(mask_bboxes_xyxy, dtype=np.float64).reshape(-1, 4)
        m_areas = np.asarray(mask_areas, dtype=np.float64).reshape(-1)
        m_sc = np.asarray(mask_scores, dtype=np.float64).reshape(-1)
        m_cls = np.asarray(mask_classes).reshape(-1)
        overlap = np.where(classes[:, None] == m_cls[None, :], _pair_iou_f64(b, m), 0.0)
        j = overlap.argmax(axis=1)
        ar_b = np.arange(n_b)
        vals = overlap[ar_b, j]
        matched = (overlap.argmax(axis=0)[j] == ar_b) & (vals >= 0.7)
        if np.any(matched):
            jm = j[matched]
            quality[matched] = vals[matched]
            log_ratio[matched] = np.log(np.clip(m_sc[jm] / np.maximum(conf[matched], 1.0e-6), 0.02, 1.5))
            mask_wh = np.maximum(m[:, 2:] - m[:, :2], 1.0)
            fill[matched] = np.clip(m_areas[jm] / (mask_wh[:, 0] * mask_wh[:, 1])[jm], 0.0, 1.0)

    p_clip = np.clip(conf, 1.0e-5, 1.0 - 1.0e-5)
    z_orig = np.log(p_clip / (1.0 - p_clip))
    x = np.column_stack(
        (z_orig, a, a * a, aspect, border, duplicates, competitors, matched.astype(np.float64), quality, log_ratio, fill)
    )
    z_fit = _COCO80_BOX_RANKER_INTERCEPT + ((x - _COCO80_BOX_RANKER_MEAN) / _COCO80_BOX_RANKER_SD) @ _COCO80_BOX_RANKER_WEIGHTS
    z_mix = np.clip((1.0 - _COCO80_BOX_RANKER_MIX) * z_orig + _COCO80_BOX_RANKER_MIX * z_fit, -40.0, 40.0)
    cal = 1.0 / (1.0 + np.exp(-z_mix))
    return cal if return_f64 else cal.astype(np.float32)

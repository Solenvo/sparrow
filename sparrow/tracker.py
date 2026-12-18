"""Zero-Dependency Vectorized ByteTrack + Kalman Multi-Object Tracker for Sparrow (Apache-2.0)."""

from __future__ import annotations

import collections
from dataclasses import dataclass, field
from typing import Any

import numpy as np

try:
    from scipy.optimize import linear_sum_assignment as _scipy_lsa  # type: ignore
except ImportError:
    _scipy_lsa = None


def _xyxy_to_cxcywh(b: np.ndarray) -> np.ndarray:
    w = np.maximum(1.0, b[..., 2] - b[..., 0])
    h = np.maximum(1.0, b[..., 3] - b[..., 1])
    cx = b[..., 0] + 0.5 * w
    cy = b[..., 1] + 0.5 * h
    return np.stack((cx, cy, w, h), axis=-1).astype(np.float32)


def _cxcywh_to_xyxy(c: np.ndarray) -> np.ndarray:
    hw = 0.5 * np.maximum(1.0, c[..., 2])
    hh = 0.5 * np.maximum(1.0, c[..., 3])
    return np.stack((c[..., 0] - hw, c[..., 1] - hh, c[..., 0] + hw, c[..., 1] + hh), axis=-1).astype(np.float32)


def _same_entity_group(ci: int, cj: int, vehicles: tuple[int, ...]) -> bool:
    return ci == cj or (ci in vehicles and cj in vehicles)


def _pairwise_assoc_score(
    boxes_a: np.ndarray,
    cls_a: np.ndarray,
    boxes_b: np.ndarray,
    cls_b: np.ndarray,
    vehicles: tuple[int, ...],
) -> np.ndarray:
    """Compute class-gated association similarity combining IoU with scale-consistent center proximity."""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)
    ix1 = np.maximum(boxes_a[:, None, 0], boxes_b[None, :, 0])
    iy1 = np.maximum(boxes_a[:, None, 1], boxes_b[None, :, 1])
    ix2 = np.minimum(boxes_a[:, None, 2], boxes_b[None, :, 2])
    iy2 = np.minimum(boxes_a[:, None, 3], boxes_b[None, :, 3])
    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
    wa = np.maximum(1.0, boxes_a[:, 2] - boxes_a[:, 0])
    ha = np.maximum(1.0, boxes_a[:, 3] - boxes_a[:, 1])
    wb = np.maximum(1.0, boxes_b[:, 2] - boxes_b[:, 0])
    hb = np.maximum(1.0, boxes_b[:, 3] - boxes_b[:, 1])
    iou = inter / np.maximum(1e-6, (wa * ha)[:, None] + (wb * hb)[None, :] - inter)
    same_cls = cls_a[:, None] == cls_b[None, :]

    cxa = boxes_a[:, 0] + 0.5 * wa
    cya = boxes_a[:, 1] + 0.5 * ha
    cxb = boxes_b[:, 0] + 0.5 * wb
    cyb = boxes_b[:, 1] + 0.5 * hb
    dist = np.hypot(cxa[:, None] - cxb[None, :], cya[:, None] - cyb[None, :])
    ref_sz = np.maximum(8.0, 0.5 * (np.maximum(wa[:, None], wb[None, :]) + np.maximum(ha[:, None], hb[None, :])))
    w_sim = np.minimum(wa[:, None], wb[None, :]) / np.maximum(1.0, np.maximum(wa[:, None], wb[None, :]))
    h_sim = np.minimum(ha[:, None], hb[None, :]) / np.maximum(1.0, np.maximum(ha[:, None], hb[None, :]))
    # Border-entering/exiting objects preserve width even when visible height clips at the frame edge
    scale_sim = np.maximum(0.88 * w_sim, np.sqrt(w_sim * h_sim))
    prox = np.exp(-1.65 * dist / ref_sz) * scale_sim
    # Crown-aligned partial occlusion similarity (e.g. lower body hidden behind a foreground walker)
    area_a = (wa * ha)[:, None]
    area_b = (wb * hb)[None, :]
    io_min = inter / np.maximum(1.0, np.minimum(area_a, area_b))
    crown_dx = np.abs(cxa[:, None] - cxb[None, :]) / np.maximum(8.0, np.maximum(wa[:, None], wb[None, :]))
    crown_dy = np.abs(boxes_a[:, None, 1] - boxes_b[None, :, 1]) / np.maximum(8.0, np.maximum(ha[:, None], hb[None, :]))
    occ_sim = np.where(
        (io_min >= 0.62) & (w_sim >= 0.60) & (crown_dx <= 0.30) & (crown_dy <= 0.22),
        0.74 * io_min * w_sim,
        0.0,
    )
    hybrid = np.maximum(np.where(prox >= 0.48, np.maximum(iou, 0.72 * prox), iou), occ_sim)
    out = np.where(same_cls, hybrid, 0.0)
    if len(vehicles) > 1:
        both = np.isin(cls_a, vehicles)[:, None] & np.isin(cls_b, vehicles)[None, :]
        out = np.where(~same_cls & both & (iou >= 0.65), 0.88 * iou, out)
    return out.astype(np.float32)


def _bipartite_match(
    sim_mat: np.ndarray,
    sim_threshold: float,
) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    n_a, n_b = sim_mat.shape
    if n_a == 0 or n_b == 0:
        return [], list(range(n_a)), list(range(n_b))

    matched: list[tuple[int, int]] = []
    used_a: set[int] = set()
    used_b: set[int] = set()

    if _scipy_lsa is not None:
        rows, cols = _scipy_lsa(-sim_mat)
        for r, c in zip(rows.tolist(), cols.tolist()):
            if float(sim_mat[r, c]) >= sim_threshold:
                matched.append((r, c))
                used_a.add(r)
                used_b.add(c)
    else:
        flat_idx = np.argsort(-sim_mat, axis=None)
        for idx in flat_idx.tolist():
            r, c = divmod(int(idx), n_b)
            if float(sim_mat[r, c]) < sim_threshold:
                break
            if r not in used_a and c not in used_b:
                matched.append((r, c))
                used_a.add(r)
                used_b.add(c)

    unmatched_a = [i for i in range(n_a) if i not in used_a]
    unmatched_b = [j for j in range(n_b) if j not in used_b]
    return matched, unmatched_a, unmatched_b


def _suppress_nested_subboxes(
    boxes_arr: np.ndarray,
    scores_arr: np.ndarray,
    cls_arr: np.ndarray,
    masks: Any,
    *,
    high_thresh: float,
    vehicles: tuple[int, ...],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, Any]:
    """Suppress parasitic sub-part boxes and near-coextensive duplicate boxes while preserving close overlapping walkers."""
    n = len(boxes_arr)
    if n <= 1:
        return boxes_arr, scores_arr, cls_arr, masks

    ws = np.maximum(1.0, boxes_arr[:, 2] - boxes_arr[:, 0])
    hs = np.maximum(1.0, boxes_arr[:, 3] - boxes_arr[:, 1])
    areas = ws * hs
    keep = np.ones(n, dtype=bool)
    scores_out = scores_arr.copy()

    # Prefer the enclosing box, then the more confident label for equal-area duplicates.
    order = np.lexsort((-scores_arr, -areas))
    for pos_i in range(n):
        i = int(order[pos_i])
        if not keep[i]:
            continue
        xi1, yi1, xi2, yi2 = [float(v) for v in boxes_arr[i]]
        wi = float(ws[i])
        hi = float(hs[i])
        ai = float(areas[i])
        si = float(scores_out[i])
        ci = int(cls_arr[i])
        cxi = 0.5 * (xi1 + xi2)

        for pos_j in range(pos_i + 1, n):
            j = int(order[pos_j])
            if not keep[j] or not _same_entity_group(ci, int(cls_arr[j]), vehicles):
                continue
            aj = float(areas[j])
            sj = float(scores_out[j])
            if si < min(high_thresh * 0.85, 0.70 * sj):
                continue
            xj1, yj1, xj2, yj2 = [float(v) for v in boxes_arr[j]]
            iw = max(0.0, min(xi2, xj2) - max(xi1, xj1))
            ih = max(0.0, min(yi2, yj2) - max(yi1, yj1))
            io_min = (iw * ih) / max(1e-6, aj)
            nested_subpart = (
                ai >= 1.18 * aj
                and io_min >= 0.82
                and yj1 >= yi1 - 0.08 * hi
                and yj2 <= yi2 + 0.08 * hi
            )
            cxj = 0.5 * (xj1 + xj2)
            coextensive_dup = (
                io_min >= 0.80
                and abs(yj1 - yi1) <= 0.12 * hi
                and abs(yj2 - yi2) <= 0.14 * hi
                and abs(cxj - cxi) <= 0.30 * wi
            )
            if not (nested_subpart or coextensive_dup):
                continue
            keep[j] = False
            if sj > scores_out[i]:
                scores_out[i] = sj

    if bool(np.all(keep)):
        return boxes_arr, scores_out, cls_arr, masks
    keep_idx = np.nonzero(keep)[0]
    if masks is None:
        m_out = None
    elif isinstance(masks, list):
        m_out = [masks[int(k)] for k in keep_idx.tolist()]
    else:
        m_out = masks[keep_idx]
    return boxes_arr[keep_idx], scores_out[keep_idx], cls_arr[keep_idx], m_out


def _overlaps_active_tracks(box: np.ndarray, cls_id: int, tracks: list["_Track"], vehicles: tuple[int, ...]) -> bool:
    """Return True if `box` is a duplicate or enclosed sub-part of an already active same-group track."""
    if not tracks:
        return False
    xj1, yj1, xj2, yj2 = [float(v) for v in box]
    wj = max(1.0, xj2 - xj1)
    hj = max(1.0, yj2 - yj1)
    aj = wj * hj
    cxj = 0.5 * (xj1 + xj2)
    for trk in tracks:
        if not _same_entity_group(trk.cls_id, cls_id, vehicles):
            continue
        for ref_box in (trk.last_xyxy, trk.pred_xyxy):
            xi1, yi1, xi2, yi2 = [float(v) for v in ref_box]
            wi = max(1.0, xi2 - xi1)
            hi = max(1.0, yi2 - yi1)
            ai = wi * hi
            iw = max(0.0, min(xi2, xj2) - max(xi1, xj1))
            ih = max(0.0, min(yi2, yj2) - max(yi1, yj1))
            inter = iw * ih
            if inter <= 0.0:
                continue
            iou = inter / max(1e-6, ai + aj - inter)
            if iou >= 0.42:
                return True
            if ai >= 1.15 * aj and (inter / aj) >= 0.78 and yj1 >= yi1 - 0.09 * hi and yj2 <= yi2 + 0.09 * hi:
                return True
            cxi = 0.5 * (xi1 + xi2)
            io_min = inter / min(ai, aj)
            if (
                io_min >= 0.75
                and abs(yj1 - yi1) <= 0.16 * max(hi, hj)
                and abs(cxj - cxi) <= 0.36 * max(wi, wj)
            ):
                return True
    return False


def _is_local_scale_anomaly(box: np.ndarray, cls_id: int, confirmed_tracks: list["_Track"]) -> bool:
    """Reject tiny foreground fixture false positives (e.g. 20px lamp ornaments) in the same depth band as 4.5x+ larger confirmed actors."""
    if not confirmed_tracks:
        return False
    x1, y1, x2, y2 = [float(v) for v in box]
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    cand_dim = max(bw, bh)
    if cand_dim >= 36.0:
        return False
    cx_c = 0.5 * (x1 + x2)
    cy_c = 0.5 * (y1 + y2)
    for trk in confirmed_tracks:
        if trk.cls_id != cls_id or not trk.is_activated or (trk.hits < 3 and trk.score < 0.58):
            continue
        tx1, ty1, tx2, ty2 = [float(v) for v in trk.last_xyxy]
        tw = max(1.0, tx2 - tx1)
        th = max(1.0, ty2 - ty1)
        trk_dim = max(tw, th)
        if trk_dim < 4.5 * cand_dim:
            continue
        cx_t = 0.5 * (tx1 + tx2)
        if abs(cx_c - cx_t) <= 1.8 * trk_dim and (ty1 - 0.15 * th) <= cy_c <= (ty2 + 0.25 * th):
            return True
    return False


def _is_border_sliver(box: np.ndarray, orig_shape: tuple[int, int] | None) -> bool:
    """Return True if `box` is a thin border-clipped sliver that has not meaningfully entered the frame interior."""
    if orig_shape is None:
        return False
    oh, ow = float(orig_shape[0]), float(orig_shape[1])
    if min(oh, ow) < 160.0:
        return False
    x1, y1, x2, y2 = [float(v) for v in box]
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    if y1 < 6.0 or y2 > oh - 6.0:
        if bh < max(24.0, 0.033 * oh) or (bw < max(20.0, 0.016 * ow) and bh < max(38.0, 0.052 * oh)):
            return True
    if x1 < 6.0 or x2 > ow - 6.0:
        if bw < max(19.0, 0.015 * ow) or (bh < max(24.0, 0.033 * oh) and bw < max(36.0, 0.028 * ow)):
            return True
    return False


def _is_exiting_border(trk: "_Track", orig_shape: tuple[int, int] | None) -> bool:
    """Return True only when an occluded track is touching a frame edge AND its velocity is carrying it outward."""
    if orig_shape is None:
        return False
    oh, ow = float(orig_shape[0]), float(orig_shape[1])
    if min(oh, ow) < 160.0:
        return False
    x1, y1, x2, y2 = [float(v) for v in trk.last_xyxy]
    vx, vy = float(trk.state[4]), float(trk.state[5])
    if x1 < 8.0 and vx < -0.25:
        return True
    if x2 > ow - 8.0 and vx > 0.25:
        return True
    if y1 < 8.0 and vy < -0.25:
        return True
    if y2 > oh - 8.0 and vy > 0.25:
        return True
    return False


@dataclass(eq=False)
class _Track:
    state: np.ndarray  # [cx, cy, w, h, vx, vy, vw, vh]
    cls_id: int
    score: float
    track_id: int = 0
    is_activated: bool = False
    hits: int = 1
    age: int = 1
    time_since_update: int = 0
    last_xyxy: np.ndarray = field(default_factory=lambda: np.zeros(4, dtype=np.float32))
    prev_meas_c: np.ndarray | None = None
    last_mask: Any = None
    crown_geom: np.ndarray | None = None  # [smooth_cx, smooth_y1, smooth_w, smooth_h] for zero-flicker label anchor
    history: collections.deque[tuple[float, float]] = field(default_factory=lambda: collections.deque(maxlen=48))

    def record_anchor(self) -> None:
        x1, y1, x2, y2 = [float(v) for v in self.last_xyxy]
        bw = max(1.0, x2 - x1)
        bh = max(1.0, y2 - y1)
        cx = 0.5 * (x1 + x2)
        raw_x = cx
        raw_y = y2 - 0.10 * bh
        if self.history:
            px, py = self.history[-1]
            raw_x = 0.72 * px + 0.28 * raw_x
            raw_y = 0.72 * py + 0.28 * raw_y
        self.history.append((raw_x, raw_y))

        if self.crown_geom is None:
            self.crown_geom = np.array([cx, y1, bw, bh], dtype=np.float32)
        else:
            # Calm low-pass filter on crown anchor so arm/leg swings & border crops never jerk the text pill
            self.crown_geom[0] = 0.78 * self.crown_geom[0] + 0.22 * cx
            self.crown_geom[1] = 0.84 * self.crown_geom[1] + 0.16 * y1
            self.crown_geom[2] = 0.90 * self.crown_geom[2] + 0.10 * bw
            self.crown_geom[3] = 0.90 * self.crown_geom[3] + 0.10 * bh

    def predict(self) -> None:
        self.age += 1
        self.time_since_update += 1
        if self.time_since_update <= 1:
            damping = 1.0
        elif self.time_since_update <= 4:
            damping = 0.82
        else:
            damping = 0.55
        self.state[4:6] *= damping
        self.state[6:8] *= 0.25
        self.state[:4] = self.state[:4] + self.state[4:8]
        self.state[2] = max(2.0, float(self.state[2]))
        self.state[3] = max(2.0, float(self.state[3]))

    @property
    def pred_xyxy(self) -> np.ndarray:
        return _cxcywh_to_xyxy(self.state[:4])

    def update(self, meas_xyxy: np.ndarray, meas_score: float, smooth_alpha: float, *, is_low_stage: bool = False) -> None:
        meas_c = _xyxy_to_cxcywh(meas_xyxy)
        pred_c = self.state[:4]
        dt = float(max(1, self.time_since_update))
        disp = float(np.hypot(meas_c[0] - pred_c[0], meas_c[1] - pred_c[1]))
        box_sz = max(8.0, 0.5 * float(meas_c[2] + meas_c[3]))

        # Responsive center tracking paired with calm width/height filtering to eliminate stride/caliper bounce
        base_pos = min(float(smooth_alpha), 0.62)
        alpha_pos = float(np.clip(base_pos + max(0.0, (disp / box_sz) - 0.08) * 1.8, base_pos, 0.96))
        rel_wh = max(
            abs(float(meas_c[2] - pred_c[2])) / max(8.0, float(pred_c[2])),
            abs(float(meas_c[3] - pred_c[3])) / max(8.0, float(pred_c[3])),
        )
        base_wh = min(float(smooth_alpha), 0.34)
        alpha_wh = float(np.clip(base_wh + max(0.0, rel_wh - 0.12) * 1.6, base_wh, 0.85))
        if is_low_stage:
            alpha_pos *= 0.72
            alpha_wh *= 0.50

        new_c = np.empty(4, dtype=np.float32)
        new_c[:2] = alpha_pos * meas_c[:2] + (1.0 - alpha_pos) * pred_c[:2]
        new_c[2:4] = alpha_wh * meas_c[2:4] + (1.0 - alpha_wh) * pred_c[2:4]

        ref_prev = self.prev_meas_c if self.prev_meas_c is not None else (self.state[:4] - self.state[4:8])
        raw_v = (meas_c - ref_prev) / dt
        v_xy = np.clip(raw_v[:2], -0.45 * box_sz, 0.45 * box_sz)
        v_wh = np.clip(raw_v[2:4], -0.14 * box_sz, 0.14 * box_sz)
        self.state[4:6] = 0.42 * v_xy + 0.58 * self.state[4:6]
        self.state[6:8] = 0.18 * v_wh + 0.32 * self.state[6:8]
        self.state[:4] = new_c
        self.prev_meas_c = meas_c.copy()
        self.last_xyxy = _cxcywh_to_xyxy(new_c)
        self.score = max(float(meas_score), 0.85 * self.score) if is_low_stage else float(meas_score)
        self.hits += 1
        self.time_since_update = 0
        self.record_anchor()


def _coast_mask(last: Any, dx: int, dy: int, masks: Any, orig_shape: tuple[int, int] | None) -> Any:
    """Translate the last observation, clipping it to the current frame."""
    from .cpu_masks import RoiMask

    dense = isinstance(masks, np.ndarray)
    if isinstance(last, np.ndarray):
        last = RoiMask(0, 0, last, last.shape[::-1])
    shape = masks.shape[1:] if dense else orig_shape
    size = shape[::-1] if shape is not None else getattr(last, "original_size", (0, 0))
    width, height = size
    if last is None:
        roi = RoiMask(0, 0, np.zeros((0, 0), bool), size)
    else:
        x, y = last.x + dx, last.y + dy
        crop = last.mask[max(0, -y):max(0, height - y), max(0, -x):max(0, width - x)]
        roi = RoiMask(max(0, x), max(0, y), crop, size)
    return roi.to_full() if dense else roi


class SparrowTracker:
    """Track detections across frames. The standalone default groups COCO cars, buses and trucks.

    Pass vehicle_classes=() for strict class matching or supply the corresponding
    IDs for your labels. Sparrow.track resolves these IDs from the checkpoint.
    """

    def __init__(
        self,
        *,
        high_thresh: float = 0.25,
        low_thresh: float | None = None,
        birth_thresh: float | None = None,
        iou_thresh: float = 0.30,
        track_buffer: int = 30,
        smooth_alpha: float = 0.70,
        min_hits: int = 3,
        coast_frames: int = 0,
        vehicle_classes: tuple[int, ...] = (2, 5, 7),
    ) -> None:
        self.vehicle_classes = tuple(vehicle_classes)
        self.high_thresh = float(high_thresh)
        self.low_thresh = float(low_thresh) if low_thresh is not None else max(0.10, self.high_thresh * 0.38)
        if birth_thresh is not None:
            self.birth_thresh = float(birth_thresh)
        else:
            self.birth_thresh = min(0.90, self.high_thresh + 0.082) if self.high_thresh < 0.80 else self.high_thresh
        self.iou_thresh = float(iou_thresh)
        self.track_buffer = max(1, int(track_buffer))
        self.smooth_alpha = float(smooth_alpha)
        self.min_hits = max(1, int(min_hits))
        self.coast_frames = max(0, int(coast_frames))
        self._tracks: list[_Track] = []
        self._next_id = 1
        self._frame_count = 0
        self.label_positions: dict[int, list[float]] = {}

    def reset(self) -> None:
        """Clear all active and buffered tracks and reset monotonic track IDs."""
        self._tracks.clear()
        self.label_positions.clear()
        self._next_id = 1
        self._frame_count = 0

    def _alloc_id(self) -> int:
        tid = self._next_id
        self._next_id += 1
        return tid

    def update(
        self,
        boxes_xyxy: np.ndarray,
        scores: np.ndarray,
        cls: np.ndarray,
        masks: Any = None,
        orig_shape: tuple[int, int] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Any]:
        """Associate current frame detections with tracks and return `(xyxy, conf, cls, track_id, masks)`."""
        self._frame_count += 1
        for trk in self._tracks:
            trk.predict()
            if trk.time_since_update > self.coast_frames:
                trk.last_mask = None

        boxes_arr = np.asarray(boxes_xyxy, dtype=np.float32).reshape(-1, 4)
        scores_arr = np.asarray(scores, dtype=np.float32).reshape(-1)
        cls_arr = np.asarray(cls, dtype=np.int64).reshape(-1)
        vehicles = self.vehicle_classes

        if len(boxes_arr) > 1:
            boxes_arr, scores_arr, cls_arr, masks = _suppress_nested_subboxes(
                boxes_arr, scores_arr, cls_arr, masks, high_thresh=self.high_thresh, vehicles=vehicles
            )

        # Empty frames also need the normal missed-track, coasting and expiry logic.
        high_mask = scores_arr >= self.high_thresh
        low_mask = (scores_arr >= self.low_thresh) & (~high_mask)
        high_idx = np.nonzero(high_mask)[0]
        low_idx = np.nonzero(low_mask)[0]

        pool_tracks = [t for t in self._tracks if t.is_activated]
        unconfirmed_tracks = [t for t in self._tracks if not t.is_activated]

        # Stage 1: match active & recently occluded tracks against high-confidence detections (IoU + proximity)
        trk_boxes = np.asarray([t.pred_xyxy for t in pool_tracks], dtype=np.float32).reshape(-1, 4)
        trk_cls = np.asarray([t.cls_id for t in pool_tracks], dtype=np.int64)
        sim_1 = _pairwise_assoc_score(trk_boxes, trk_cls, boxes_arr[high_idx], cls_arr[high_idx], vehicles)
        m1, unm_trk1, unm_det_hi = _bipartite_match(sim_1, self.iou_thresh)

        det_to_track: dict[int, _Track] = {}
        for ti, di_rel in m1:
            di = int(high_idx[di_rel])
            trk = pool_tracks[ti]
            trk.update(boxes_arr[di], float(scores_arr[di]), self.smooth_alpha)
            det_to_track[di] = trk

        # Stage 2: anti-flicker association across occlusion window against low-confidence detections
        max_lo_age = max(8, min(28, self.track_buffer))
        recent_unm_trks = [pool_tracks[ti] for ti in unm_trk1 if pool_tracks[ti].time_since_update <= max_lo_age]
        stale_unm_trks = [pool_tracks[ti] for ti in unm_trk1 if pool_tracks[ti].time_since_update > max_lo_age]

        r_pred = np.asarray([t.pred_xyxy for t in recent_unm_trks], dtype=np.float32).reshape(-1, 4)
        r_last = np.asarray([t.last_xyxy for t in recent_unm_trks], dtype=np.float32).reshape(-1, 4)
        r_cls = np.asarray([t.cls_id for t in recent_unm_trks], dtype=np.int64)
        sim_2 = np.maximum(
            _pairwise_assoc_score(r_pred, r_cls, boxes_arr[low_idx], cls_arr[low_idx], vehicles),
            _pairwise_assoc_score(r_last, r_cls, boxes_arr[low_idx], cls_arr[low_idx], vehicles),
        )
        m2, unm_trk2_rel, _ = _bipartite_match(sim_2, max(0.24, self.iou_thresh))

        for ti_rel, di_rel in m2:
            di = int(low_idx[di_rel])
            trk = recent_unm_trks[ti_rel]
            trk.update(boxes_arr[di], float(scores_arr[di]), self.smooth_alpha, is_low_stage=True)
            det_to_track[di] = trk

        # Stage 2.5: re-attach any remaining lost confirmed tracks to unmatched high-conf detections nearby
        still_lost = [
            t for t in (stale_unm_trks + [recent_unm_trks[i] for i in unm_trk2_rel])
            if not (_is_exiting_border(t, orig_shape) and t.time_since_update > 8)
        ]
        rem_hi_idx = np.asarray([int(high_idx[d]) for d in unm_det_hi], dtype=np.int64)
        if still_lost and len(rem_hi_idx) > 0:
            sl_boxes = np.asarray([t.last_xyxy for t in still_lost], dtype=np.float32).reshape(-1, 4)
            sl_cls = np.asarray([t.cls_id for t in still_lost], dtype=np.int64)
            sim_reid = _pairwise_assoc_score(sl_boxes, sl_cls, boxes_arr[rem_hi_idx], cls_arr[rem_hi_idx], vehicles)
            m_reid, unm_sl_rel, unm_hi_after_reid = _bipartite_match(sim_reid, 0.36)
            for ti_sl, di_rel in m_reid:
                di = int(rem_hi_idx[di_rel])
                trk = still_lost[ti_sl]
                trk.update(boxes_arr[di], float(scores_arr[di]), self.smooth_alpha)
                det_to_track[di] = trk
            still_lost = [still_lost[i] for i in unm_sl_rel]
            rem_hi_idx = np.asarray([int(rem_hi_idx[d]) for d in unm_hi_after_reid], dtype=np.int64)

        # Stage 3: advance unconfirmed probation tracks; only allocate public ID once hits >= min_hits
        unc_boxes = np.asarray([t.pred_xyxy for t in unconfirmed_tracks], dtype=np.float32).reshape(-1, 4)
        unc_cls = np.asarray([t.cls_id for t in unconfirmed_tracks], dtype=np.int64)
        sim_3 = _pairwise_assoc_score(unc_boxes, unc_cls, boxes_arr[rem_hi_idx], cls_arr[rem_hi_idx], vehicles)
        m3, unm_unc_rel, unm_det3 = _bipartite_match(sim_3, 0.38)

        activated_tracks: list[_Track] = [t for t in pool_tracks if t.time_since_update == 0]
        for t in det_to_track.values():
            if t not in activated_tracks:
                activated_tracks.append(t)
        guard_tracks = activated_tracks + [t for t in still_lost if t.time_since_update <= 2]

        next_unconfirmed: list[_Track] = []
        for ti, di_rel in m3:
            di = int(rem_hi_idx[di_rel])
            cand_box = boxes_arr[di]
            cand_cls = int(cls_arr[di])
            if _overlaps_active_tracks(cand_box, cand_cls, guard_tracks, vehicles):
                continue
            if _is_local_scale_anomaly(cand_box, cand_cls, activated_tracks):
                continue
            trk = unconfirmed_tracks[ti]
            trk.update(cand_box, float(scores_arr[di]), self.smooth_alpha)
            if trk.hits >= self.min_hits and not _is_border_sliver(cand_box, orig_shape):
                trk.is_activated = True
                if trk.track_id <= 0:
                    trk.track_id = self._alloc_id()
                det_to_track[di] = trk
                activated_tracks.append(trk)
                guard_tracks.append(trk)
            else:
                next_unconfirmed.append(trk)

        # Keep 1-frame missed unconfirmed probation tracks alive briefly so border entrants confirm smoothly
        for ui in unm_unc_rel:
            if unconfirmed_tracks[ui].time_since_update <= 1:
                next_unconfirmed.append(unconfirmed_tracks[ui])

        # Spawn new candidate tracks from remaining unmatched high-confidence detections (largest actors first)
        spawn_candidates = sorted(
            (int(rem_hi_idx[d_rel]) for d_rel in unm_det3),
            key=lambda idx: (
                -float(max(1.0, boxes_arr[idx, 2] - boxes_arr[idx, 0]) * max(1.0, boxes_arr[idx, 3] - boxes_arr[idx, 1])),
                -float(scores_arr[idx]),
            ),
        )
        for di in spawn_candidates:
            sc_i = float(scores_arr[di])
            if sc_i < self.birth_thresh:
                continue
            cand_box = boxes_arr[di]
            cand_cls = int(cls_arr[di])
            if _overlaps_active_tracks(cand_box, cand_cls, guard_tracks, vehicles):
                continue
            if _is_local_scale_anomaly(cand_box, cand_cls, activated_tracks):
                continue
            c4 = _xyxy_to_cxcywh(cand_box)
            st = np.zeros(8, dtype=np.float32)
            st[:4] = c4
            is_sliver = _is_border_sliver(cand_box, orig_shape)
            activate_now = ((self._frame_count == 1) and not is_sliver) or ((self.min_hits <= 1) and not is_sliver)
            trk = _Track(
                state=st,
                cls_id=cand_cls,
                score=sc_i,
                track_id=self._alloc_id() if activate_now else 0,
                is_activated=activate_now,
                hits=1,
                age=1,
                time_since_update=0,
                last_xyxy=cand_box.copy(),
                prev_meas_c=c4.copy(),
            )
            trk.record_anchor()
            if activate_now:
                det_to_track[di] = trk
                activated_tracks.append(trk)
                guard_tracks.append(trk)
            else:
                next_unconfirmed.append(trk)

        # Post-association young-duplicate convergence retirement (preserves opposing-velocity walker crossovers)
        if len(det_to_track) > 1:
            matched_items = list(det_to_track.items())
            retired_trks: set[_Track] = set()
            young_limit = max(8, self.min_hits + 4)
            for idx_a in range(len(matched_items)):
                di_a, ta = matched_items[idx_a]
                if ta in retired_trks:
                    continue
                xa1, ya1, xa2, ya2 = [float(v) for v in ta.last_xyxy]
                wa, ha = max(1.0, xa2 - xa1), max(1.0, ya2 - ya1)
                aa = wa * ha
                for idx_b in range(idx_a + 1, len(matched_items)):
                    di_b, tb = matched_items[idx_b]
                    if tb in retired_trks or not _same_entity_group(ta.cls_id, tb.cls_id, vehicles):
                        continue
                    if min(ta.hits, tb.hits) > young_limit:
                        continue
                    if float(ta.state[4] * tb.state[4] + ta.state[5] * tb.state[5]) < -2.0:
                        continue
                    xb1, yb1, xb2, yb2 = [float(v) for v in tb.last_xyxy]
                    wb, hb = max(1.0, xb2 - xb1), max(1.0, yb2 - yb1)
                    ab = wb * hb
                    iw = max(0.0, min(xa2, xb2) - max(xa1, xb1))
                    ih = max(0.0, min(ya2, yb2) - max(ya1, yb1))
                    inter = iw * ih
                    if inter <= 0.0:
                        continue
                    iou = inter / max(1e-6, aa + ab - inter)
                    io_min = inter / min(aa, ab)
                    if iou >= 0.56 or (io_min >= 0.80 and abs(ya1 - yb1) <= 0.13 * max(ha, hb)):
                        if (ta.hits, -ta.track_id) >= (tb.hits, -tb.track_id):
                            retired_trks.add(tb)
                            det_to_track.pop(di_b, None)
                        else:
                            retired_trks.add(ta)
                            det_to_track.pop(di_a, None)
                            break
            if retired_trks:
                activated_tracks = [t for t in activated_tracks if t not in retired_trks]

        buffered_lost = [
            t for t in still_lost
            if t.time_since_update <= (8 if _is_exiting_border(t, orig_shape) else self.track_buffer)
        ]
        self._tracks = activated_tracks + buffered_lost + next_unconfirmed

        # Prune expired label_positions to bound state cleanly
        alive_ids = {t.track_id for t in self._tracks if t.track_id > 0}
        for stale_id in [k for k in self.label_positions if k not in alive_ids]:
            self.label_positions.pop(stale_id, None)

        coasted_tracks: list[_Track] = []
        min_coast_hits = max(6, self.min_hits + 2)
        if self.coast_frames > 0 and buffered_lost:
            for trk in buffered_lost:
                if trk.hits >= min_coast_hits and 1 <= trk.time_since_update <= self.coast_frames:
                    px1, py1, px2, py2 = [float(v) for v in trk.last_xyxy]
                    if orig_shape is not None:
                        oh_f, ow_f = float(orig_shape[0]), float(orig_shape[1])
                        if px1 < 18.0 or py1 < 18.0 or px2 > ow_f - 18.0 or py2 > oh_f - 18.0:
                            continue
                    if _overlaps_active_tracks(trk.last_xyxy, trk.cls_id, activated_tracks, vehicles):
                        continue
                    coasted_tracks.append(trk)

        if not det_to_track and not coasted_tracks:
            empty_m = [] if isinstance(masks, list) else (np.zeros((0, *masks.shape[1:]), dtype=bool) if masks is not None else None)
            return (
                np.zeros((0, 4), dtype=np.float32),
                np.zeros((0,), dtype=np.float32),
                np.zeros((0,), dtype=np.int64),
                np.zeros((0,), dtype=np.int64),
                empty_m,
            )

        det_indices = sorted(det_to_track.keys(), key=lambda idx: (-float(scores_arr[idx]), idx))
        if self.coast_frames:
            for di in det_indices:
                det_to_track[di].last_mask = masks[di] if masks is not None else None

        out_boxes_list = [det_to_track[di].last_xyxy for di in det_indices]
        out_scores_list = [det_to_track[di].score for di in det_indices]
        out_cls_list = [det_to_track[di].cls_id for di in det_indices]
        out_ids_list = [det_to_track[di].track_id for di in det_indices]
        coasted_masks: list[Any] = []

        for trk in coasted_tracks:
            # Glide smoothly along damped Kalman prediction during brief occlusion without snapping
            pred_w = min(0.75, 0.28 * float(trk.time_since_update))
            disp_box = (pred_w * trk.pred_xyxy + (1.0 - pred_w) * trk.last_xyxy).astype(np.float32)
            dx_m = int(round(0.5 * (disp_box[0] + disp_box[2]) - 0.5 * (trk.last_xyxy[0] + trk.last_xyxy[2])))
            dy_m = int(round(0.5 * (disp_box[1] + disp_box[3]) - 0.5 * (trk.last_xyxy[1] + trk.last_xyxy[3])))
            out_boxes_list.append(disp_box)
            out_scores_list.append(max(0.20, float(trk.score * 0.94)))
            out_cls_list.append(trk.cls_id)
            out_ids_list.append(trk.track_id)
            if masks is not None:
                coasted_masks.append(_coast_mask(trk.last_mask, dx_m, dy_m, masks, orig_shape))

        out_boxes = np.asarray(out_boxes_list, dtype=np.float32).reshape(-1, 4)
        if orig_shape is not None and len(out_boxes) > 0:
            oh, ow = float(orig_shape[0]), float(orig_shape[1])
            out_boxes[:, 0::2] = np.clip(out_boxes[:, 0::2], 0.0, ow)
            out_boxes[:, 1::2] = np.clip(out_boxes[:, 1::2], 0.0, oh)
        out_scores = np.asarray(out_scores_list, dtype=np.float32)
        out_cls = np.asarray(out_cls_list, dtype=np.int64)
        out_ids = np.asarray(out_ids_list, dtype=np.int64)

        out_masks: Any = None
        if masks is not None:
            if isinstance(masks, list):
                out_masks = [masks[di] for di in det_indices] + coasted_masks
            elif isinstance(masks, np.ndarray):
                base_m = masks[det_indices]
                out_masks = np.concatenate([base_m, np.asarray(coasted_masks, dtype=bool)], axis=0) if coasted_masks else base_m
        return out_boxes, out_scores, out_cls, out_ids, out_masks

    def get_trails(self, active_ids: np.ndarray | list[int] | None = None) -> dict[int, np.ndarray]:
        """Return `{track_id: float32[L, 2]}` trajectory histories for active tracks with `L >= 2`."""
        wanted: set[int] | None = None
        if active_ids is not None:
            wanted = {int(x) for x in np.asarray(active_ids).reshape(-1).tolist()}
        trails: dict[int, np.ndarray] = {}
        for trk in self._tracks:
            if not trk.is_activated or trk.track_id <= 0 or len(trk.history) < 2:
                continue
            if wanted is not None and trk.track_id not in wanted:
                continue
            trails[int(trk.track_id)] = np.asarray(trk.history, dtype=np.float32)
        return trails

    def get_label_context(
        self, active_ids: np.ndarray | list[int] | None = None
    ) -> tuple[dict[int, np.ndarray], dict[int, list[float]]]:
        """Return `(crown_geom_by_id, stateful_label_positions_dict)` for zero-flicker pill gliding."""
        wanted: set[int] | None = None
        if active_ids is not None:
            wanted = {int(x) for x in np.asarray(active_ids).reshape(-1).tolist()}
        crowns: dict[int, np.ndarray] = {}
        for trk in self._tracks:
            if not trk.is_activated or trk.track_id <= 0 or trk.crown_geom is None:
                continue
            if wanted is not None and trk.track_id not in wanted:
                continue
            crowns[int(trk.track_id)] = trk.crown_geom.copy()
        return crowns, self.label_positions

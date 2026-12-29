"""Multi-Standard Evaluator (`coco`, `yolo`, `f1`, `all`) & Advanced Multi-View Inference (`standard`, `foveated`, `multiscale`)."""

from __future__ import annotations

import collections
import io
import json
from contextlib import redirect_stdout
from pathlib import Path
import time
from typing import Any, Callable

import numpy as np
from PIL import Image
import torch
import torchvision

from .backends import AdaptiveInferenceEngine, decode_raw_output
from .cpu_masks import RoiMask
from .data import image_tensor, letterbox, orient_image, restore_boxes
from .datasets import ResolvedDataset, SplitSpec, resolve_dataset
from .masks import fast_roi_masks
from .sparse_rle import encode_crops, encode_rowmajor_masks_sparse
from .ui import AdaptiveProgressBar, Style, clamp_to_width, supports_ansi, supports_unicode


def view_consensus_wbf(
    boxes_list: list[np.ndarray],
    scores_list: list[np.ndarray],
    labels_list: list[np.ndarray],
    num_views: int,
    *,
    iou_thr: float = 0.52,
    gamma_max: float = 0.05,
    max_det: int = 300,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """View-Consensus Weighted Box Fusion: `s_cons = s_max^gamma * (sum_v s_v / M)^(1 - gamma)`."""
    valid = [(b, s, lb) for b, s, lb in zip(boxes_list, scores_list, labels_list) if len(b) > 0]
    if not valid:
        return (
            np.zeros((0, 4), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            np.zeros((0,), dtype=np.int64),
        )

    all_b = np.concatenate([x[0] for x in valid], axis=0).astype(np.float32)
    all_s = np.concatenate([x[1] for x in valid], axis=0).astype(np.float32)
    all_l = np.concatenate([x[2] for x in valid], axis=0).astype(np.int64)

    out_b: list[np.ndarray] = []
    out_s: list[float] = []
    out_l: list[int] = []
    m_views = float(max(1, num_views))

    for cid in np.unique(all_l):
        cm = all_l == cid
        cb = all_b[cm]
        cs = all_s[cm]
        order = np.argsort(-cs)
        cb, cs = cb[order], cs[order]

        clusters_b: list[list[np.ndarray]] = []
        clusters_s: list[list[float]] = []
        reps: list[np.ndarray] = []

        for bi, si in zip(cb, cs):
            if not reps:
                clusters_b.append([bi])
                clusters_s.append([float(si)])
                reps.append(bi.copy())
                continue
            rep_arr = np.asarray(reps, dtype=np.float32)
            ix1 = np.maximum(rep_arr[:, 0], bi[0])
            iy1 = np.maximum(rep_arr[:, 1], bi[1])
            ix2 = np.minimum(rep_arr[:, 2], bi[2])
            iy2 = np.minimum(rep_arr[:, 3], bi[3])
            inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
            area_r = np.maximum(0.0, rep_arr[:, 2] - rep_arr[:, 0]) * np.maximum(0.0, rep_arr[:, 3] - rep_arr[:, 1])
            area_b = max(0.0, float(bi[2] - bi[0])) * max(0.0, float(bi[3] - bi[1]))
            ious = inter / np.maximum(area_r + area_b - inter, 1e-6)
            best_j = int(np.argmax(ious))
            if ious[best_j] >= iou_thr:
                clusters_b[best_j].append(bi)
                clusters_s[best_j].append(float(si))
                w_arr = np.asarray(clusters_s[best_j], dtype=np.float32)
                b_arr = np.asarray(clusters_b[best_j], dtype=np.float32)
                reps[best_j] = (b_arr * w_arr[:, None]).sum(axis=0) / max(float(w_arr.sum()), 1e-6)
            else:
                clusters_b.append([bi])
                clusters_s.append([float(si)])
                reps.append(bi.copy())

        for rep_box, sc_list in zip(reps, clusters_s):
            s_max = max(sc_list)
            s_mean_views = min(1.0, sum(sc_list) / m_views)
            s_cons = (s_max ** gamma_max) * (s_mean_views ** (1.0 - gamma_max))
            out_b.append(rep_box)
            out_s.append(float(s_cons))
            out_l.append(int(cid))

    if not out_s:
        return (
            np.zeros((0, 4), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            np.zeros((0,), dtype=np.int64),
        )
    order = np.argsort(-np.asarray(out_s, dtype=np.float32))[:max_det]
    return (
        np.asarray(out_b, dtype=np.float32)[order],
        np.asarray(out_s, dtype=np.float32)[order],
        np.asarray(out_l, dtype=np.int64)[order],
    )


def _to_roi_masks(
    masks_any: Any,
    boxes_xyxy: np.ndarray,
    orig_wh: tuple[int, int],
    *,
    dx: int = 0,
    dy: int = 0,
    hflip_width: int | None = None,
) -> list[RoiMask]:
    """Normalize `list[RoiMask]` or dense `[N, H, W]` masks into clipped, optionally shifted/flipped `RoiMask`s."""
    orig_w, orig_h = int(orig_wh[0]), int(orig_wh[1])
    n = len(boxes_xyxy)
    if n == 0:
        return []
    empty = lambda: RoiMask(0, 0, np.zeros((0, 0), dtype=bool), (orig_w, orig_h))
    if masks_any is None:
        return [empty() for _ in range(n)]

    raw_rois: list[RoiMask] = []
    if isinstance(masks_any, list):
        for i in range(n):
            if i >= len(masks_any) or masks_any[i] is None:
                raw_rois.append(empty())
                continue
            m = masks_any[i]
            sub = np.asarray(m.mask, dtype=bool)
            mh, mw = int(sub.shape[0]), int(sub.shape[1])
            rx, ry = int(m.x), int(m.y)
            if hflip_width is not None and mw > 0:
                rx = int(hflip_width) - (rx + mw)
                sub = np.ascontiguousarray(sub[:, ::-1])
            raw_rois.append(RoiMask(rx + int(dx), ry + int(dy), sub, (orig_w, orig_h)))
    else:
        arr = np.asarray(masks_any, dtype=bool)
        if arr.ndim != 3:
            return [empty() for _ in range(n)]
        _, th, tw = arr.shape
        for i in range(n):
            if i >= len(arr):
                raw_rois.append(empty())
                continue
            bx1, by1, bx2, by2 = boxes_xyxy[i]
            ix0 = max(0, min(tw, int(np.floor(bx1))))
            iy0 = max(0, min(th, int(np.floor(by1))))
            ix1 = max(ix0, min(tw, int(np.ceil(bx2))))
            iy1 = max(iy0, min(th, int(np.ceil(by2))))
            sub = arr[i, iy0:iy1, ix0:ix1]
            rx, ry = ix0, iy0
            if hflip_width is not None and sub.shape[1] > 0:
                rx = int(hflip_width) - (rx + int(sub.shape[1]))
                sub = np.ascontiguousarray(sub[:, ::-1])
            raw_rois.append(RoiMask(rx + int(dx), ry + int(dy), sub, (orig_w, orig_h)))

    clipped: list[RoiMask] = []
    for m in raw_rois:
        mh, mw = int(m.mask.shape[0]), int(m.mask.shape[1])
        if mh <= 0 or mw <= 0:
            clipped.append(empty())
            continue
        cx0 = max(0, int(m.x))
        cy0 = max(0, int(m.y))
        cx1 = min(orig_w, int(m.x) + mw)
        cy1 = min(orig_h, int(m.y) + mh)
        if cx1 <= cx0 or cy1 <= cy0:
            clipped.append(empty())
        elif cx0 == int(m.x) and cy0 == int(m.y) and cx1 == int(m.x) + mw and cy1 == int(m.y) + mh:
            clipped.append(m if m.original_size == (orig_w, orig_h) else RoiMask(cx0, cy0, m.mask, (orig_w, orig_h)))
        else:
            clipped.append(
                RoiMask(cx0, cy0, m.mask[cy0 - int(m.y) : cy1 - int(m.y), cx0 - int(m.x) : cx1 - int(m.x)], (orig_w, orig_h))
            )
    return clipped


def _match_masks_to_boxes(
    out_boxes: np.ndarray,
    out_labels: np.ndarray,
    ref_boxes: np.ndarray,
    ref_scores: np.ndarray,
    ref_labels: np.ndarray,
    ref_rois: list[RoiMask],
    orig_wh: tuple[int, int],
) -> list[RoiMask]:
    """Attach the highest-consensus reference `RoiMask` (clipped to the fused WBF box) to each surviving box."""
    orig_w, orig_h = int(orig_wh[0]), int(orig_wh[1])
    empty = lambda: RoiMask(0, 0, np.zeros((0, 0), dtype=bool), (orig_w, orig_h))
    if len(out_boxes) == 0:
        return []
    if len(ref_boxes) == 0 or not ref_rois:
        return [empty() for _ in range(len(out_boxes))]
    ious = _box_iou_matrix_np(out_boxes, ref_boxes)
    matched: list[RoiMask] = []
    for i in range(len(out_boxes)):
        same_cls = ref_labels == out_labels[i]
        cand = np.where(same_cls & (ious[i] >= 0.35))[0]
        if len(cand) == 0:
            matched.append(empty())
            continue
        # Rank candidates by IoU * sqrt(score) so crisp high-confidence / high-overlap view wins
        rank = ious[i, cand] * np.sqrt(np.maximum(ref_scores[cand], 1e-4))
        best_j = int(cand[int(np.argmax(rank))])
        m = ref_rois[best_j]
        mh, mw = int(m.mask.shape[0]), int(m.mask.shape[1])
        if mh <= 0 or mw <= 0:
            matched.append(empty())
            continue
        bx0 = max(0, int(np.floor(out_boxes[i, 0])))
        by0 = max(0, int(np.floor(out_boxes[i, 1])))
        bx1 = min(orig_w, int(np.ceil(out_boxes[i, 2])))
        by1 = min(orig_h, int(np.ceil(out_boxes[i, 3])))
        cx0 = max(bx0, int(m.x))
        cy0 = max(by0, int(m.y))
        cx1 = min(bx1, int(m.x) + mw)
        cy1 = min(by1, int(m.y) + mh)
        if cx1 <= cx0 or cy1 <= cy0:
            matched.append(empty())
        else:
            sub = m.mask[cy0 - int(m.y) : cy1 - int(m.y), cx0 - int(m.x) : cx1 - int(m.x)]
            matched.append(RoiMask(cx0, cy0, sub, (orig_w, orig_h)))
    return matched


@torch.inference_mode()
def infer_pil_advanced(
    engine: AdaptiveInferenceEngine,
    pil_img: Image.Image,
    *,
    imgsz: int | tuple[int, int] = 640,
    conf: float = 0.25,
    iou: float = 0.50,
    max_det: int = 100,
    mode: str = "standard",
    want_masks: bool = True,
    sil_alpha: float = 0.0,
    return_mask_scores: bool = False,
    compact_masks: bool = False,
    slice_size: int | tuple[int, int] = 640,
    overlap: float = 0.20,
) -> Any:
    """Run `standard`, `foveated`, `sliced` (`SAHI`-style NxM grid), or `multiscale` (HFlip + WBF) inference."""
    static_hw = getattr(engine, "_static_hw", None)
    if static_hw is not None:
        imgsz = (int(static_hw[0]), int(static_hw[1]))
    rgb = pil_img if pil_img.mode == "RGB" else pil_img.convert("RGB")
    orig_w, orig_h = rgb.size
    mode_key = mode.strip().lower()

    if mode_key in ("standard", "single", "fast"):
        prepared = None
        if getattr(engine, "_cuda_resize", False):
            try:
                from ._cuda_image import prepare_rgb

                prepared = prepare_rgb(rgb, imgsz, engine.device)
            except Exception:
                # An optional kernel can be unavailable even on a Triton-capable installation.
                engine._cuda_resize = False
        if prepared is None:
            canvas, tfm = letterbox(rgb, imgsz)
            x_1chw = image_tensor(canvas)[None]
        else:
            x_1chw, tfm = prepared
        return engine.infer_single_letterboxed(
            x_1chw, tuple(float(v) for v in tfm), (orig_w, orig_h),
            conf=conf, iou=iou, max_det=max_det, want_masks=want_masks,
            sil_alpha=sil_alpha, return_mask_scores=return_mask_scores,
            **({"compact_masks": True} if compact_masks and isinstance(engine, AdaptiveInferenceEngine) else {}),
        )

    if mode_key in ("foveated", "panoramic"):
        # Fast 1-view on standard frames; 3 horizon tiles on wide panoramas, or 2x2 full-frame tiles on tall/square high-res
        canvas, tfm = letterbox(rgb, imgsz)
        x_g = image_tensor(canvas)[None]
        b_g, s_g, l_g, m_g = engine.infer_single_letterboxed(
            x_g, tuple(float(v) for v in tfm), (orig_w, orig_h),
            conf=conf, iou=iou, max_det=max_det, want_masks=want_masks, sil_alpha=sil_alpha,
        )
        is_wide_pano = orig_w >= 1600 and (orig_w / max(1.0, float(orig_h))) >= 1.5 and orig_h < 1400
        is_high_res_2d = max(orig_w, orig_h) >= 1600 and not is_wide_pano
        if not (is_wide_pano or is_high_res_2d):
            return (b_g, s_g, l_g, m_g, s_g) if return_mask_scores else (b_g, s_g, l_g, m_g)

        tile_coords: list[tuple[int, int, int, int]] = []
        if is_wide_pano:
            y0 = int(round(0.44 * orig_h))
            tile_w = int(round(0.42 * orig_w))
            for x0 in (0, (orig_w - tile_w) // 2, max(0, orig_w - tile_w)):
                tile_coords.append((x0, y0, min(orig_w, x0 + tile_w), orig_h))
        else:
            tile_w = min(orig_w, max(640, int(round(0.58 * orig_w))))
            tile_h = min(orig_h, max(640, int(round(0.58 * orig_h))))
            xs = sorted({0, max(0, orig_w - tile_w)})
            ys = sorted({0, max(0, orig_h - tile_h)})
            for y0 in ys:
                for x0 in xs:
                    tile_coords.append((x0, y0, min(orig_w, x0 + tile_w), min(orig_h, y0 + tile_h)))

        all_b = [b_g] if len(b_g) else []
        all_s = [s_g] if len(b_g) else []
        all_l = [l_g] if len(b_g) else []
        all_m: list[RoiMask] = _to_roi_masks(m_g, b_g, (orig_w, orig_h)) if (want_masks and len(b_g)) else []
        for x0, y0, x1, y1 in tile_coords:
            tw_i, th_i = x1 - x0, y1 - y0
            if tw_i < 32 or th_i < 32:
                continue
            crop = rgb.crop((x0, y0, x1, y1))
            tc, t_tfm = letterbox(crop, imgsz)
            tb, ts, tl, tm = engine.infer_single_letterboxed(
                image_tensor(tc)[None], tuple(float(v) for v in t_tfm), (tw_i, th_i),
                conf=conf, iou=iou, max_det=max_det, want_masks=want_masks, sil_alpha=sil_alpha,
            )
            if len(tb):
                tb_local = tb.copy()
                tb[:, [0, 2]] += float(x0)
                tb[:, [1, 3]] += float(y0)
                all_b.append(tb)
                all_s.append(ts * 0.88)
                all_l.append(tl)
                if want_masks:
                    all_m.extend(_to_roi_masks(tm, tb_local, (orig_w, orig_h), dx=x0, dy=y0))

        if not all_b:
            empty_m: Any = [] if want_masks else None
            return (b_g, s_g, l_g, empty_m, s_g) if return_mask_scores else (b_g, s_g, l_g, empty_m)
        mb = torch.from_numpy(np.concatenate(all_b, axis=0))
        ms = torch.from_numpy(np.concatenate(all_s, axis=0))
        ml = torch.from_numpy(np.concatenate(all_l, axis=0))
        keep = torchvision.ops.batched_nms(mb, ms, ml, float(iou))[:max_det]
        out_b = mb[keep].numpy()
        out_s = ms[keep].numpy()
        out_l = ml[keep].numpy()
        out_m: Any = [all_m[int(i)] for i in keep.tolist()] if want_masks else None
        return (out_b, out_s, out_l, out_m, out_s) if return_mask_scores else (out_b, out_s, out_l, out_m)

    if mode_key in ("multiscale", "tta", "wbf", "hyper"):
        if getattr(engine, "is_exported_runtime", False):
            # Exported static-resolution artifact (.onnx / OpenVINO / TensorRT): run exact 2-view HFlip WBF
            sz = imgsz
            pre_conf = max(0.001, conf * 0.5)
            canvas, tfm = letterbox(rgb, sz)
            x_orig = image_tensor(canvas)[None]
            tfm_t = tuple(float(v) for v in tfm)
            b0, s0, l0, m0 = engine.infer_single_letterboxed(
                x_orig, tfm_t, (orig_w, orig_h), conf=pre_conf, iou=iou, max_det=max_det, want_masks=want_masks
            )
            b1, s1, l1, m1 = engine.infer_single_letterboxed(
                x_orig.flip(-1), tfm_t, (orig_w, orig_h), conf=pre_conf, iou=iou, max_det=max_det, want_masks=want_masks
            )
            b1_unflipped = b1.copy()
            if len(b1_unflipped):
                ox1 = b1_unflipped[:, 0].copy()
                b1_unflipped[:, 0] = float(orig_w) - b1_unflipped[:, 2]
                b1_unflipped[:, 2] = float(orig_w) - ox1
            fb, fs, fl = view_consensus_wbf(
                [b0, b1_unflipped], [s0, s1], [l0, l1], num_views=2, iou_thr=0.52, max_det=max_det
            )
            keep_c = fs >= conf
            fb, fs, fl = fb[keep_c], fs[keep_c], fl[keep_c]
            fm: Any = None
            if want_masks:
                rois_0 = _to_roi_masks(m0, b0, (orig_w, orig_h)) if len(b0) else []
                rois_1 = _to_roi_masks(m1, b1, (orig_w, orig_h), hflip_width=orig_w) if len(b1) else []
                ref_b = np.concatenate([x for x in (b0, b1_unflipped) if len(x)], axis=0) if (len(b0) or len(b1_unflipped)) else np.zeros((0, 4), np.float32)
                ref_s = np.concatenate([x for x in (s0, s1) if len(x)], axis=0) if (len(s0) or len(s1)) else np.zeros((0,), np.float32)
                ref_l = np.concatenate([x for x in (l0, l1) if len(x)], axis=0) if (len(l0) or len(l1)) else np.zeros((0,), np.int64)
                fm = _match_masks_to_boxes(fb, fl, ref_b, ref_s, ref_l, rois_0 + rois_1, (orig_w, orig_h))
            if return_mask_scores:
                return fb, fs, fl, fm, fs
            return fb, fs, fl, fm

        # Resolution-adaptive multi-scale + exact canvas-space HFlip + View-Consensus WBF (gamma=0.05)
        max_dim = max(orig_w, orig_h)
        if max_dim <= 550:
            scales = [640, 768]
        elif max_dim <= 680:
            scales = [640, 768, 832]
        else:
            scales = [640, 768, 832, 928]

        boxes_views: list[np.ndarray] = []
        scores_views: list[np.ndarray] = []
        labels_views: list[np.ndarray] = []
        ref_b_all: list[np.ndarray] = []
        ref_s_all: list[np.ndarray] = []
        ref_l_all: list[np.ndarray] = []
        ref_m_all: list[RoiMask] = []
        total_views = 0
        pre_conf = max(0.001, conf * 0.5)

        for sz in scales:
            canvas, tfm = letterbox(rgb, sz)
            tfm_t = tuple(float(v) for v in tfm)
            x_orig = image_tensor(canvas)[None]
            x_pair = torch.cat([x_orig, x_orig.flip(-1)], dim=0)
            raw = engine.forward_tensor(x_pair, allow_graph=(sz == 640))
            decs = decode_raw_output(raw, conf_thres=pre_conf, iou_thres=iou, max_det=max_det, sil_alpha=sil_alpha)
            protos_pair = raw.get("prototypes") if isinstance(raw, dict) else None
            # View 0: original
            b0, s0, l0, c0 = decs[0]
            if len(b0):
                nb0 = restore_boxes(b0.detach().cpu(), tfm, (orig_w, orig_h)).numpy()
                ns0 = s0.detach().cpu().numpy()
                nl0 = l0.detach().cpu().numpy()
                boxes_views.append(nb0)
                scores_views.append(ns0)
                labels_views.append(nl0)
                if want_masks and c0 is not None and protos_pair is not None:
                    rois0 = fast_roi_masks(c0, protos_pair[0], b0, tfm_t, (orig_w, orig_h), (sz, sz), threshold=0.47)
                    ref_b_all.append(nb0)
                    ref_s_all.append(ns0)
                    ref_l_all.append(nl0)
                    ref_m_all.extend(_to_roi_masks(rois0, nb0, (orig_w, orig_h)))
            # View 1: exact canvas-space horizontal unflip BEFORE restore_boxes (0.000px odd-padding error!)
            b1, s1, l1, c1 = decs[1]
            if len(b1):
                b1_c = b1.detach().cpu().clone()
                old_x1 = b1_c[:, 0].clone()
                b1_c[:, 0] = float(sz) - b1_c[:, 2]
                b1_c[:, 2] = float(sz) - old_x1
                nb1 = restore_boxes(b1_c, tfm, (orig_w, orig_h)).numpy()
                ns1 = s1.detach().cpu().numpy()
                nl1 = l1.detach().cpu().numpy()
                boxes_views.append(nb1)
                scores_views.append(ns1)
                labels_views.append(nl1)
                if want_masks and c1 is not None and protos_pair is not None and sz == scales[0]:
                    rois1 = fast_roi_masks(c1, protos_pair[1], b1, tfm_t, (orig_w, orig_h), (sz, sz), threshold=0.47)
                    nb1_f = restore_boxes(b1.detach().cpu(), tfm, (orig_w, orig_h)).numpy()
                    ref_b_all.append(nb1)
                    ref_s_all.append(ns1)
                    ref_l_all.append(nl1)
                    ref_m_all.extend(_to_roi_masks(rois1, nb1_f, (orig_w, orig_h), hflip_width=orig_w))
            total_views += 2

        # Add Pan4@832 x HFlip on wide panoramic frames
        if orig_w >= 1600 and (orig_w / max(1.0, float(orig_h))) >= 1.5:
            y0 = int(round(0.42 * orig_h))
            tw = int(round(0.36 * orig_w))
            step_x = max(1, (orig_w - tw) // 3)
            xs = [0, step_x, 2 * step_x, max(0, orig_w - tw)]
            tile_b, tile_s, tile_l = [], [], []
            for x0 in xs:
                x1 = min(orig_w, x0 + tw)
                tw_i, th_i = x1 - x0, orig_h - y0
                crop = rgb.crop((x0, y0, x1, orig_h))
                tc, t_tfm = letterbox(crop, 832)
                t_tfm_t = tuple(float(v) for v in t_tfm)
                tx = image_tensor(tc)[None]
                t_raw = engine.forward_tensor(torch.cat([tx, tx.flip(-1)], dim=0), allow_graph=False)
                t_decs = decode_raw_output(t_raw, conf_thres=pre_conf, iou_thres=iou, max_det=max_det, sil_alpha=sil_alpha)
                t_protos = t_raw.get("prototypes") if isinstance(t_raw, dict) else None
                for flip_i, (tb, ts, tl, tc_coef) in enumerate(t_decs):
                    if not len(tb):
                        continue
                    tbc = tb.detach().cpu().clone()
                    if flip_i == 1:
                        ox1 = tbc[:, 0].clone()
                        tbc[:, 0] = 832.0 - tbc[:, 2]
                        tbc[:, 2] = 832.0 - ox1
                    ntb_local = restore_boxes(tbc, t_tfm, (tw_i, th_i)).numpy()
                    ntb = ntb_local.copy()
                    ntb[:, [0, 2]] += float(x0)
                    ntb[:, [1, 3]] += float(y0)
                    nts = ts.detach().cpu().numpy() * 0.84
                    ntl = tl.detach().cpu().numpy()
                    tile_b.append(ntb)
                    tile_s.append(nts)
                    tile_l.append(ntl)
                    if want_masks and flip_i == 0 and tc_coef is not None and t_protos is not None:
                        t_rois = fast_roi_masks(tc_coef, t_protos[0], tb, t_tfm_t, (tw_i, th_i), (832, 832), threshold=0.47)
                        ref_b_all.append(ntb)
                        ref_s_all.append(nts)
                        ref_l_all.append(ntl)
                        ref_m_all.extend(_to_roi_masks(t_rois, ntb_local, (orig_w, orig_h), dx=x0, dy=y0))
            if tile_b:
                boxes_views.append(np.concatenate(tile_b, axis=0))
                scores_views.append(np.concatenate(tile_s, axis=0))
                labels_views.append(np.concatenate(tile_l, axis=0))
            total_views += 2

        wb, ws, wl = view_consensus_wbf(
            boxes_views, scores_views, labels_views, total_views,
            iou_thr=0.52, gamma_max=0.05, max_det=max_det,
        )
        keep = ws >= conf
        wb_k, ws_k, wl_k = wb[keep], ws[keep], wl[keep]
        wm_k: Any = None
        if want_masks:
            if ref_b_all and len(wb_k) > 0:
                wm_k = _match_masks_to_boxes(
                    wb_k,
                    wl_k,
                    np.concatenate(ref_b_all, axis=0),
                    np.concatenate(ref_s_all, axis=0),
                    np.concatenate(ref_l_all, axis=0),
                    ref_m_all,
                    (orig_w, orig_h),
                )
            else:
                wm_k = []
        return (wb_k, ws_k, wl_k, wm_k, ws_k) if return_mask_scores else (wb_k, ws_k, wl_k, wm_k)

    if mode_key in ("sliced", "sahi", "tiled"):
        # Arbitrary NxM SAHI-style overlapping grid + global overview pass + IoU & IoS>=0.75 border merge
        if isinstance(slice_size, (tuple, list)):
            sh, sw = max(64, int(slice_size[0])), max(64, int(slice_size[1]))
        else:
            sw = sh = max(64, int(slice_size))
        ov = float(np.clip(overlap, 0.05, 0.65))
        step_x = max(32, int(round(sw * (1.0 - ov))))
        step_y = max(32, int(round(sh * (1.0 - ov))))

        canvas_g, tfm_g = letterbox(rgb, imgsz)
        b_g, s_g, l_g, m_g = engine.infer_single_letterboxed(
            image_tensor(canvas_g)[None],
            tuple(float(v) for v in tfm_g),
            (orig_w, orig_h),
            conf=conf,
            iou=iou,
            max_det=max_det,
            want_masks=want_masks,
            sil_alpha=sil_alpha,
        )
        if orig_w <= sw and orig_h <= sh:
            return (b_g, s_g, l_g, m_g, s_g) if return_mask_scores else (b_g, s_g, l_g, m_g)

        xs: list[int] = []
        cur_x = 0
        while cur_x < orig_w:
            x0 = max(0, min(cur_x, orig_w - sw))
            if not xs or x0 != xs[-1]:
                xs.append(x0)
            if x0 + sw >= orig_w:
                break
            cur_x += step_x

        ys: list[int] = []
        cur_y = 0
        while cur_y < orig_h:
            y0 = max(0, min(cur_y, orig_h - sh))
            if not ys or y0 != ys[-1]:
                ys.append(y0)
            if y0 + sh >= orig_h:
                break
            cur_y += step_y

        all_b = [b_g] if len(b_g) else []
        all_s = [s_g] if len(b_g) else []
        all_l = [l_g] if len(b_g) else []
        all_m: list[RoiMask] = _to_roi_masks(m_g, b_g, (orig_w, orig_h)) if (want_masks and len(b_g)) else []

        for y0 in ys:
            y1 = min(orig_h, y0 + sh)
            for x0 in xs:
                x1 = min(orig_w, x0 + sw)
                tw_i, th_i = x1 - x0, y1 - y0
                if tw_i < 32 or th_i < 32:
                    continue
                crop = rgb.crop((x0, y0, x1, y1))
                tc, t_tfm = letterbox(crop, imgsz)
                tb, ts, tl, tm = engine.infer_single_letterboxed(
                    image_tensor(tc)[None],
                    tuple(float(v) for v in t_tfm),
                    (tw_i, th_i),
                    conf=conf,
                    iou=iou,
                    max_det=max_det,
                    want_masks=want_masks,
                    sil_alpha=sil_alpha,
                )
                if len(tb):
                    tb_local = tb.copy()
                    tb[:, [0, 2]] += float(x0)
                    tb[:, [1, 3]] += float(y0)
                    all_b.append(tb)
                    all_s.append(ts * 0.94)
                    all_l.append(tl)
                    if want_masks:
                        all_m.extend(_to_roi_masks(tm, tb_local, (orig_w, orig_h), dx=x0, dy=y0))

        if not all_b:
            empty_m_s: Any = [] if want_masks else None
            return (b_g, s_g, l_g, empty_m_s, s_g) if return_mask_scores else (b_g, s_g, l_g, empty_m_s)

        mb = torch.from_numpy(np.concatenate(all_b, axis=0))
        ms = torch.from_numpy(np.concatenate(all_s, axis=0))
        ml = torch.from_numpy(np.concatenate(all_l, axis=0))
        nms_keep = torchvision.ops.batched_nms(mb, ms, ml, float(iou)).numpy()

        # Secondary SAHI IoS (Intersection-over-Smaller-Area >= 0.75) pass to drop truncated tile-seam fragments
        kb = mb[nms_keep].numpy()
        ks = ms[nms_keep].numpy()
        kl = ml[nms_keep].numpy()
        areas = np.maximum(0.0, kb[:, 2] - kb[:, 0]) * np.maximum(0.0, kb[:, 3] - kb[:, 1])
        sup = np.zeros((len(kb),), dtype=bool)
        final_rel: list[int] = []
        for i in range(len(kb)):
            if sup[i]:
                continue
            final_rel.append(i)
            if len(final_rel) >= max_det:
                break
            rem = np.arange(i + 1, len(kb))
            same = (~sup[rem]) & (kl[rem] == kl[i])
            if np.any(same):
                ri = rem[same]
                ix1 = np.maximum(kb[i, 0], kb[ri, 0])
                iy1 = np.maximum(kb[i, 1], kb[ri, 1])
                ix2 = np.minimum(kb[i, 2], kb[ri, 2])
                iy2 = np.minimum(kb[i, 3], kb[ri, 3])
                inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
                ios = inter / np.maximum(1e-6, np.minimum(areas[i], areas[ri]))
                sup[ri[ios >= 0.75]] = True

        sel = np.asarray(final_rel, dtype=np.int64)
        out_b_s = kb[sel]
        out_s_s = ks[sel]
        out_l_s = kl[sel]
        out_m_s: Any = [all_m[int(nms_keep[k])] for k in sel.tolist()] if want_masks else None
        return (out_b_s, out_s_s, out_l_s, out_m_s, out_s_s) if return_mask_scores else (out_b_s, out_s_s, out_l_s, out_m_s)

    raise ValueError(f"Unknown inference mode '{mode}'. Choose from: 'standard', 'foveated', 'sliced', 'multiscale'.")


def _box_iou_matrix_np(a: np.ndarray, b: np.ndarray, *, crowd: bool = False) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
    area_a = np.maximum(0.0, a[:, 2] - a[:, 0]) * np.maximum(0.0, a[:, 3] - a[:, 1])
    if crowd:
        return inter / np.maximum(area_a[:, None], 1e-7)
    area_b = np.maximum(0.0, b[:, 2] - b[:, 0]) * np.maximum(0.0, b[:, 3] - b[:, 1])
    return inter / np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-7)


def _choose_confidence(scores: np.ndarray, hits: np.ndarray, gt: int, target: float,
                       floor: float = 0.0) -> dict[str, Any] | None:
    """Maximize recall at the requested precision on descending, matched box scores."""
    if not gt or not scores.size:
        return None
    # A threshold includes every equal score. Never split a tie to reach the target.
    ends = np.flatnonzero(np.r_[scores[:-1] != scores[1:], True])
    tp = np.cumsum(hits)[ends]
    valid = np.flatnonzero(tp / (ends + 1) >= target)
    if not valid.size:
        return None
    # For equal recall, prefer the threshold with fewer false positives.
    k = valid[tp[valid].argmax()]
    found, kept = int(tp[k]), int(ends[k]) + 1
    # A cutoff exactly on the weakest match is fragile after FP32 export.
    # Allow up to 0.01 percentage points of score drift, staying strictly
    # above the next score even after a cast back to the model's precision.
    last = float(scores[kept - 1])
    below = max(floor, float(scores[kept])) if kept < len(scores) else floor
    cutoff = max(last - 1e-4, (last + below) / 2)
    if float(scores.dtype.type(cutoff)) <= below or cutoff > last:
        cutoff = last
    cutoff = max(floor, cutoff)
    return {
        "conf": cutoff, "precision": found / kept, "recall": found / gt,
        "tp": found, "fp": kept - found, "fn": gt - found,
    }


def _compute_yolo_and_f1_metrics(
    preds_by_img: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]],
    gts_by_img: dict[int, tuple[np.ndarray, np.ndarray]],
    num_classes: int,
    class_names: list[str],
    target_precision: float | None = None,
    crowds: dict[int, list[tuple[int, list[float]]]] | None = None,
    matches: dict[int, np.ndarray] | None = None,
    score_floor: float = 0.0,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any] | None]:
    """Compute Ultralytics-style continuous-envelope PR AP (`yolo` protocol) and CRDDC `F1@0.5` sweep."""
    iou_thrs = np.linspace(0.50, 0.95, 10, dtype=np.float64)
    tp_list: list[np.ndarray] = []
    conf_list: list[np.ndarray] = []
    pcls_list: list[np.ndarray] = []
    tcls_list: list[np.ndarray] = []
    eligible: list[np.ndarray] = []

    for img_id, (gt_b, gt_c) in gts_by_img.items():
        if len(gt_c):
            tcls_list.append(gt_c)
        pr_b, pr_s, pr_c = preds_by_img.get(
            img_id,
            (np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.float32), np.zeros((0,), dtype=np.int64)),
        )
        if len(pr_b) == 0:
            continue
        order = np.argsort(-pr_s)
        pr_b, pr_s, pr_c = pr_b[order], pr_s[order], pr_c[order]
        correct = np.zeros((len(pr_b), len(iou_thrs)), dtype=bool)
        if matches is not None:
            # Original detection order. A nonnegative index points to the matched
            # ground truth, -1 is an extra prediction, -2 is ignored in a crowd.
            matches[img_id] = np.full(len(pr_b), -1, dtype=np.int32)
        if len(gt_b) > 0:
            ious = _box_iou_matrix_np(pr_b, gt_b)
            for j, thr in enumerate(iou_thrs):
                matched_gt: set[int] = set()
                for pi in range(len(pr_b)):
                    same_c = np.where((gt_c == pr_c[pi]) & (ious[pi] >= thr))[0]
                    best_g, best_iou = -1, thr
                    for gi in same_c:
                        if int(gi) not in matched_gt and ious[pi, gi] >= best_iou:
                            best_g = int(gi)
                            best_iou = float(ious[pi, gi])
                    if best_g >= 0:
                        matched_gt.add(best_g)
                        correct[pi, j] = True
                        if matches is not None and j == 0:
                            matches[img_id][order[pi]] = best_g
        if target_precision is not None or matches is not None:
            # Crowd boxes can contain many valid, unlabeled individuals. Ignore
            # unmatched detections covered by a same-class crowd at IoA >= .50.
            include = np.ones(len(pr_b), dtype=bool)
            for label, box in (crowds or {}).get(img_id, []):
                overlap = _box_iou_matrix_np(pr_b, np.asarray([box]), crowd=True)[:, 0]
                include &= correct[:, 0] | (pr_c != label) | (overlap < 0.50)
            if matches is not None:
                matches[img_id][order[~include]] = -2
            if target_precision is not None:
                eligible.append(include)
        tp_list.append(correct)
        conf_list.append(pr_s)
        pcls_list.append(pr_c)

    total_gt_per_cls = np.zeros((num_classes,), dtype=np.int64)
    if tcls_list:
        all_tcls = np.concatenate(tcls_list)
        for c in range(num_classes):
            total_gt_per_cls[c] = int((all_tcls == c).sum())

    confidence = None
    if target_precision is not None:
        confidence = {"target_precision": target_precision, "overall": None, "per_class": dict.fromkeys(class_names)}
    if not tp_list or total_gt_per_cls.sum() == 0:
        zero_yolo = {"Precision": 0.0, "Recall": 0.0, "mAP50": 0.0, "mAP50_95": 0.0, "per_class": {}}
        zero_f1 = {"F1_50": 0.0, "Precision": 0.0, "Recall": 0.0, "best_conf": 0.25, "per_class": {}}
        return zero_yolo, zero_f1, confidence

    tp_all = np.concatenate(tp_list, axis=0)
    conf_all = np.concatenate(conf_list, axis=0)
    pcls_all = np.concatenate(pcls_list, axis=0)
    global_ord = np.argsort(-conf_all)
    tp_all, conf_all, pcls_all = tp_all[global_ord], conf_all[global_ord], pcls_all[global_ord]
    if target_precision is not None:
        use = np.concatenate(eligible)[global_ord]
        confidence["overall"] = _choose_confidence(
            conf_all[use], tp_all[use, 0], int(total_gt_per_cls.sum()), target_precision, score_floor
        )

    # 1. Ultralytics-style continuous-envelope PR curve integration
    ap_matrix = np.zeros((num_classes, len(iou_thrs)), dtype=np.float64)
    valid_cls_mask = total_gt_per_cls > 0
    px = np.linspace(0.0, 1.0, 1000)
    p_curves = []
    r_curves = []
    f1_curves = []

    for c in range(num_classes):
        n_gt = int(total_gt_per_cls[c])
        if n_gt == 0:
            continue
        cm = pcls_all == c
        if target_precision is not None:
            selected = cm & use
            confidence["per_class"][class_names[c]] = _choose_confidence(
                conf_all[selected], tp_all[selected, 0], n_gt, target_precision, score_floor
            )
        if not cm.any():
            p_curves.append(np.zeros_like(px))
            r_curves.append(np.zeros_like(px))
            f1_curves.append(np.zeros_like(px))
            continue
        tpc = tp_all[cm].astype(np.float64).cumsum(axis=0)
        fpc = (1.0 - tp_all[cm].astype(np.float64)).cumsum(axis=0)
        rec = tpc / n_gt
        prec = tpc / np.maximum(tpc + fpc, 1e-9)
        c_scores = conf_all[cm]

        # Interpolate P(conf), R(conf) @ IoU=0.50 on px confidence grid
        r_interp = np.interp(-px, -c_scores, rec[:, 0], left=0.0)
        p_interp = np.interp(-px, -c_scores, prec[:, 0], left=1.0)
        f1_interp = 2.0 * p_interp * r_interp / np.maximum(p_interp + r_interp, 1e-9)
        p_curves.append(p_interp)
        r_curves.append(r_interp)
        f1_curves.append(f1_interp)

        for j in range(len(iou_thrs)):
            mrec = np.concatenate(([0.0], rec[:, j], [1.0]))
            mpre = np.flip(np.maximum.accumulate(np.flip(np.concatenate(([1.0], prec[:, j], [0.0])))))
            x_grid = np.linspace(0.0, 1.0, 101)
            trap_fn = getattr(np, "trapezoid", None) or getattr(np, "trapz")
            ap_matrix[c, j] = float(trap_fn(np.interp(x_grid, mrec, mpre), x_grid))

    mean_f1_curve = np.mean(f1_curves, axis=0) if f1_curves else np.zeros_like(px)
    best_idx = int(np.argmax(mean_f1_curve))
    mean_p = float(np.mean([pc[best_idx] for pc in p_curves])) * 100.0 if p_curves else 0.0
    mean_r = float(np.mean([rc[best_idx] for rc in r_curves])) * 100.0 if r_curves else 0.0
    yolo_per_cls = {
        class_names[c]: {
            "AP50": round(float(ap_matrix[c, 0]) * 100.0, 2),
            "AP50_95": round(float(ap_matrix[c].mean()) * 100.0, 2),
        }
        for c in range(num_classes)
        if valid_cls_mask[c]
    }
    yolo_metrics = {
        "Precision": round(mean_p, 2),
        "Recall": round(mean_r, 2),
        "mAP50": round(float(ap_matrix[valid_cls_mask, 0].mean()) * 100.0, 2),
        "mAP50_95": round(float(ap_matrix[valid_cls_mask].mean()) * 100.0, 2),
        "per_class": yolo_per_cls,
    }

    # 2. Micro/Macro F1@0.5 threshold sweep (CRDDC standard)
    best_f1 = -1.0
    best_thr = 0.25
    best_pr_pair = (0.0, 0.0)
    best_cls_f1: dict[str, float] = {}
    for thr in np.linspace(0.10, 0.65, 23):
        km = conf_all >= thr
        tp50 = tp_all[km, 0]
        pc = pcls_all[km]
        cls_f1s = []
        tot_tp, tot_fp, tot_gt = 0, 0, int(total_gt_per_cls.sum())
        cur_per_cls: dict[str, float] = {}
        for c in range(num_classes):
            ngt = int(total_gt_per_cls[c])
            if ngt == 0:
                continue
            cm = pc == c
            t_c = int(tp50[cm].sum())
            f_c = int(cm.sum()) - t_c
            tot_tp += t_c
            tot_fp += f_c
            p_c = t_c / max(1, t_c + f_c)
            r_c = t_c / max(1, ngt)
            f1_c = (2.0 * p_c * r_c / max(1e-9, p_c + r_c)) * 100.0
            cls_f1s.append(f1_c)
            cur_per_cls[class_names[c]] = round(f1_c, 2)
        p_all = (tot_tp / max(1, tot_tp + tot_fp)) * 100.0 if (tot_tp + tot_fp) > 0 else 0.0
        r_all = (tot_tp / max(1, tot_gt)) * 100.0
        micro_f1 = 2.0 * p_all * r_all / max(1e-9, p_all + r_all)
        score_f1 = micro_f1
        if score_f1 > best_f1:
            best_f1 = score_f1
            best_thr = float(round(thr, 3))
            best_pr_pair = (round(p_all, 2), round(r_all, 2))
            best_cls_f1 = cur_per_cls

    f1_metrics = {
        "F1_50": round(best_f1, 2),
        "macro_F1_50": round(float(np.mean(list(best_cls_f1.values()))) if best_cls_f1 else 0.0, 2),
        "Precision": best_pr_pair[0],
        "Recall": best_pr_pair[1],
        "best_conf": best_thr,
        "per_class": best_cls_f1,
    }
    return yolo_metrics, f1_metrics, confidence


def _compute_official_coco_metrics(
    ann_json: Path,
    coco_box_preds: list[dict[str, Any]],
    coco_seg_preds: list[dict[str, Any]],
    category_ids: list[int],
    class_names: list[str],
    eval_segm: bool,
    *,
    eval_img_ids: list[int] | None = None,
    max_det: int = 100,
    strict: bool = False,
) -> dict[str, Any] | None:
    try:
        from pycocotools.coco import COCO
        from pycocotools.cocoeval import COCOeval
    except ImportError as exc:
        if strict:
            raise ImportError(
                "Official COCO evaluation (protocol='coco') requires 'pycocotools'. "
                "Install with `pip install sparrow-vision[coco]` or pass `protocol='yolo'` / `protocol='auto'`."
            ) from exc
        return None

    buf = io.StringIO()
    with redirect_stdout(buf):
        coco_gt = COCO(str(ann_json))
        coco_gt.dataset.setdefault("info", {})
        coco_gt.dataset.setdefault("licenses", [])
        target_img_ids = sorted(int(i) for i in eval_img_ids) if eval_img_ids is not None else sorted(coco_gt.getImgIds())

        def _run_eval(preds: list[dict[str, Any]], iou_type: str) -> dict[str, Any]:
            if not preds or not target_img_ids:
                return {"mAP50_95": 0.0, "mAP50": 0.0, "mAP75": 0.0, "AP_small": 0.0, "AP_medium": 0.0, "AP_large": 0.0, "per_class": {}}
            coco_dt = coco_gt.loadRes(preds)
            ev = COCOeval(coco_gt, coco_dt, iou_type)
            ev.params.imgIds = target_img_ids
            md = max(1, int(max_det))
            ev.params.maxDets = sorted({1, 10, 100, md})
            ev.evaluate()
            ev.accumulate()
            m_idx = ev.params.maxDets.index(md)
            prec = ev.eval["precision"]  # [T=10, R=101, K, A=4, M]

            def _mean_prec(slc: np.ndarray) -> float:
                valid = slc[slc > -1]
                return round(float(valid.mean()) * 100.0, 2) if valid.size else 0.0

            per_cls: dict[str, dict[str, float]] = {}
            cat_order = ev.params.catIds
            id_to_name = {cid: nm for cid, nm in zip(category_ids, class_names)}
            for k_idx, cid in enumerate(cat_order):
                per_cls[id_to_name.get(int(cid), str(cid))] = {
                    "AP50": _mean_prec(prec[0, :, k_idx, 0, m_idx]),
                    "AP50_95": _mean_prec(prec[:, :, k_idx, 0, m_idx]),
                }
            return {
                "mAP50_95": _mean_prec(prec[:, :, :, 0, m_idx]),
                "mAP50": _mean_prec(prec[0, :, :, 0, m_idx]),
                "mAP75": _mean_prec(prec[5, :, :, 0, m_idx]),
                "AP_small": _mean_prec(prec[:, :, :, 1, m_idx]),
                "AP_medium": _mean_prec(prec[:, :, :, 2, m_idx]),
                "AP_large": _mean_prec(prec[:, :, :, 3, m_idx]),
                "per_class": per_cls,
            }

        out = {"bbox": _run_eval(coco_box_preds, "bbox")}
        if eval_segm:
            out["segm"] = _run_eval(coco_seg_preds, "segm")
    return out


@torch.inference_mode()
def _evaluate_reference_scorer_loop(
    engine: AdaptiveInferenceEngine,
    images: list[dict[str, Any]],
    images_dir: Path,
    *,
    imgsz: int | tuple[int, int],
    conf: float,
    iou: float | None,
    max_det: int,
    scorer: str,
    want_masks: bool,
    pred_idx_to_ds_idx: dict[int, int] | None,
    idx_to_cid: dict[int, int],
    ds_name: str,
    split: str,
    quiet: bool,
) -> tuple[dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]], list[dict[str, Any]], list[dict[str, Any]], str]:
    """Run exact `coco_eval.py` (`Scorer-v1..v4`) post-processing for reproducible public `.val()`."""
    from .coco_eval import InferenceModel, scorer_settings
    from .masks import direct_original_masks, original_masks
    from .selection import (
        calibrate_coco80_box_scores_numpy,
        dense_masks_tight_bboxes_and_areas,
        greedy_mask_nms_np,
        nms_indices,
        nms_vote_torch,
        silhouette_scores,
    )

    ref_model, ref_dev, ref_amp = engine.get_reference_eval_model()
    settings = scorer_settings(scorer)
    model_nms = float(getattr(getattr(ref_model, "config", None), "nms_iou", 0.0) or 0.0)
    nms_iou = model_nms if iou is None else float(iou)
    eff_max_det = max(1, int(max_det))
    candidate_count = max(int(settings["pre_nms_topk"]), eff_max_det) if nms_iou > 0.0 else eff_max_det

    vote_iou = settings["vote_iou"] if nms_iou > 0.0 else None
    vote_power = float(settings["vote_power"])
    vote_iou_power = float(settings.get("vote_iou_power", 0.0))
    cluster_prior_alpha = float(settings.get("cluster_prior_alpha", 0.0)) if nms_iou > 0.0 else 0.0
    coef_vote_iou = settings.get("coef_vote_iou", vote_iou) if nms_iou > 0.0 else None
    coef_vote_power = float(settings.get("coef_vote_power", vote_power))
    direct_logit_thresh = settings.get("direct_logit_thresh", None)
    jaccard_fn_beta = float(settings.get("jaccard_fn_beta", 0.0))
    maskness_power = float(settings.get("maskness_power", 1.0))
    silhouette_bayes_alpha = float(settings.get("silhouette_bayes_alpha", 0.0)) if nms_iou > 0.0 else 0.0
    silhouette_bayes_iou = float(settings.get("silhouette_bayes_iou", 0.85))
    jaccard_mask_nms = settings.get("jaccard_mask_nms", None) if nms_iou > 0.0 else None
    pre_mask_nms_extra = int(settings.get("pre_mask_nms_extra", 20))

    has_model_masks = bool(getattr(getattr(ref_model, "config", None), "mask_dim", 0))
    linear_masks = getattr(getattr(ref_model, "config", None), "mask_type", "linear") != "conditional"
    do_segm = bool(want_masks and has_model_masks and linear_masks)
    mask_rescore = bool(settings["mask_rescore"]) and do_segm
    use_direct_logit = (direct_logit_thresh is not None) and do_segm
    use_sil = (silhouette_bayes_alpha > 0.0 or jaccard_mask_nms is not None) and has_model_masks and linear_masks
    use_box_ranker = (
        bool(settings.get("box_quality_ranker", False))
        and do_segm
        and (int(getattr(getattr(ref_model, "config", None), "num_classes", 0)) == 80)
    )
    nms_cap = (eff_max_det + pre_mask_nms_extra) if (jaccard_mask_nms is not None and do_segm) else eff_max_det
    rle_margin = 1 if use_direct_logit else 4
    min_score = max(0.0, float(conf))

    detector = InferenceModel(ref_model, candidate_count)
    tier_label = f"pytorch-{scorer} ({ref_dev.type}{', fp16' if ref_amp else ''})"
    eval_bs = 16 if ref_dev.type == "cuda" else 4

    preds_by_img: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    coco_box_preds: list[dict[str, Any]] = []
    coco_seg_preds: list[dict[str, Any]] = []

    pbar = AdaptiveProgressBar(len(images), prefix=f"Evaluating {ds_name}:{split} ({scorer})", quiet=quiet)
    done_i = 0

    for start_i in range(0, len(images), eval_bs):
        chunk = images[start_i : start_i + eval_bs]
        tensors_b: list[torch.Tensor] = []
        metas_b: list[tuple[int, np.ndarray, tuple[int, int]]] = []
        for im in chunk:
            iid = int(im["id"])
            with Image.open(images_dir / im["file_name"]) as pil_im:
                rgb = orient_image(pil_im, im).convert("RGB")
                orig_wh = rgb.size
                canvas, tfm = letterbox(rgb, imgsz)
                tensors_b.append(image_tensor(canvas))
                metas_b.append((iid, tfm, orig_wh))

        batch_x = torch.stack(tensors_b, dim=0).to(ref_dev, non_blocking=(ref_dev.type == "cuda"))
        in_hw = (int(batch_x.shape[-2]), int(batch_x.shape[-1]))
        with torch.autocast(device_type=ref_dev.type, dtype=torch.float16, enabled=ref_amp):
            raw_out = detector(batch_x)

        if isinstance(raw_out, tuple):
            pred_b = raw_out[0].float()
            coef_b = raw_out[1].float()
            proto_b = raw_out[2].float()
        else:
            pred_b = raw_out.float()
            coef_b = None
            proto_b = None

        for bi, (iid, tfm, orig_wh) in enumerate(metas_b):
            p_row = pred_b[bi]
            b_nat_all = restore_boxes(p_row[:, :4], tfm, orig_wh)
            keep_idx = torch.where(
                (p_row[:, 4] >= min_score) & (b_nat_all[:, 2] > b_nat_all[:, 0]) & (b_nat_all[:, 3] > b_nat_all[:, 1])
            )[0]

            if keep_idx.numel() == 0:
                preds_by_img[iid] = (
                    np.zeros((0, 4), dtype=np.float32),
                    np.zeros((0,), dtype=np.float32),
                    np.zeros((0,), dtype=np.int64),
                )
                done_i += 1
                pbar.update(done_i, {"engine": f"pytorch-{scorer}"})
                continue

            pool_rows = p_row[keep_idx]
            pool_coef = coef_b[bi, keep_idx] if coef_b is not None else None
            if nms_iou > 0.0:
                if vote_iou is None and coef_vote_iou is None:
                    kept_local = torch.from_numpy(nms_indices(pool_rows.detach().cpu().numpy(), nms_iou, nms_cap)).to(pool_rows.device)
                    cur_boxes = pool_rows[kept_local, :4]
                    cur_scores = pool_rows[kept_local, 4]
                    cur_cls = pool_rows[kept_local, 5]
                    sel_coef = pool_coef[kept_local] if pool_coef is not None else None
                elif cluster_prior_alpha > 0.0:
                    chosen, cur_boxes, sel_coef, cur_scores = nms_vote_torch(
                        pool_rows[:, :4], pool_rows[:, 4], pool_rows[:, 5], pool_coef,
                        nms_iou, nms_cap, vote_iou, vote_power,
                        coef_vote_iou=coef_vote_iou, coef_vote_power=coef_vote_power,
                        vote_iou_power=vote_iou_power, cluster_prior_alpha=cluster_prior_alpha,
                        return_scores=True,
                    )
                    cur_cls = pool_rows[chosen, 5]
                else:
                    chosen, cur_boxes, sel_coef = nms_vote_torch(
                        pool_rows[:, :4], pool_rows[:, 4], pool_rows[:, 5], pool_coef,
                        nms_iou, nms_cap, vote_iou, vote_power,
                        coef_vote_iou=coef_vote_iou, coef_vote_power=coef_vote_power,
                        vote_iou_power=vote_iou_power,
                    )
                    cur_scores = pool_rows[chosen, 4]
                    cur_cls = pool_rows[chosen, 5]
            else:
                cur_boxes = pool_rows[:eff_max_det, :4]
                cur_scores = pool_rows[:eff_max_det, 4]
                cur_cls = pool_rows[:eff_max_det, 5]
                sel_coef = pool_coef[:eff_max_det] if pool_coef is not None else None

            miou80: torch.Tensor | None = None
            if use_sil and sel_coef is not None and proto_b is not None and cur_boxes.shape[0] > 1:
                cur_scores, miou80 = silhouette_scores(
                    cur_boxes, cur_scores, cur_cls, sel_coef, proto_b[bi], in_hw,
                    silhouette_bayes_alpha, silhouette_bayes_iou,
                )

            cur_nat = restore_boxes(cur_boxes, tfm, orig_wh)
            box_scores_t = cur_scores
            box_cls_t = cur_cls
            box_nat_t = cur_nat
            if box_scores_t.shape[0] > eff_max_det:
                ord_b = torch.argsort(box_scores_t, descending=True)[:eff_max_det]
                box_scores_t = box_scores_t[ord_b]
                box_cls_t = box_cls_t[ord_b]
                box_nat_t = box_nat_t[ord_b]

            valid_b = (box_scores_t >= min_score) & (box_nat_t[:, 2] > box_nat_t[:, 0]) & (box_nat_t[:, 3] > box_nat_t[:, 1])
            b_nat_np = box_nat_t[valid_b].detach().cpu().numpy().astype(np.float32)
            b_sc_np = box_scores_t[valid_b].detach().cpu().numpy().astype(np.float32)
            b_lb_np = box_cls_t[valid_b].to(torch.int64).detach().cpu().numpy()

            if pred_idx_to_ds_idx is not None and len(b_lb_np) > 0:
                keep_b = [i for i, lb in enumerate(b_lb_np.tolist()) if int(lb) in pred_idx_to_ds_idx]
                b_nat_np = b_nat_np[keep_b]
                b_sc_np = b_sc_np[keep_b]
                b_lb_np = np.asarray([pred_idx_to_ds_idx[int(b_lb_np[i])] for i in keep_b], dtype=np.int64)

            ranker_m_xyxy: np.ndarray | None = None
            ranker_m_areas: np.ndarray | None = None
            ranker_m_scores: np.ndarray | None = None
            ranker_m_labels: np.ndarray | None = None

            if do_segm and sel_coef is not None and proto_b is not None and cur_boxes.shape[0] > 0:
                sz_arg: int | tuple[int, int] = in_hw[0] if in_hw[0] == in_hw[1] else in_hw
                if use_direct_logit:
                    dec_out = direct_original_masks(
                        sel_coef,
                        proto_b[bi],
                        cur_boxes,
                        tfm,
                        orig_wh,
                        sz_arg,
                        threshold=float(direct_logit_thresh),
                        return_maskness=mask_rescore,
                        jaccard_fn_beta=jaccard_fn_beta,
                        maskness_power=maskness_power,
                    )
                else:
                    dec_out = original_masks(
                        sel_coef,
                        proto_b[bi],
                        cur_boxes,
                        tfm,
                        orig_wh,
                        sz_arg,
                        return_maskness=mask_rescore,
                    )
                if mask_rescore:
                    dec_masks_t, q_t = dec_out
                    q_t = q_t.float()
                else:
                    dec_masks_t, q_t = dec_out, None

                segm_scores_t = cur_scores
                segm_cls_t = cur_cls
                segm_nat_t = cur_nat
                if jaccard_mask_nms is not None and miou80 is not None and segm_scores_t.shape[0] > 1:
                    rank_np = ((segm_scores_t * q_t) if q_t is not None else segm_scores_t).detach().cpu().numpy()
                    keep_m_np = greedy_mask_nms_np(
                        rank_np,
                        segm_cls_t.detach().cpu().numpy(),
                        miou80.detach().cpu().numpy(),
                        float(jaccard_mask_nms),
                        eff_max_det,
                    )
                    keep_m_dev = torch.from_numpy(keep_m_np).to(dec_masks_t.device)
                    dec_masks_t = dec_masks_t[keep_m_dev]
                    segm_scores_t = segm_scores_t[keep_m_dev]
                    segm_cls_t = segm_cls_t[keep_m_dev]
                    segm_nat_t = segm_nat_t[keep_m_dev]
                    if q_t is not None:
                        q_t = q_t[keep_m_dev]
                elif segm_scores_t.shape[0] > eff_max_det:
                    rank_t = (segm_scores_t * q_t) if q_t is not None else segm_scores_t
                    ord_m = torch.argsort(rank_t, descending=True)[:eff_max_det]
                    dec_masks_t = dec_masks_t[ord_m]
                    segm_scores_t = segm_scores_t[ord_m]
                    segm_cls_t = segm_cls_t[ord_m]
                    segm_nat_t = segm_nat_t[ord_m]
                    if q_t is not None:
                        q_t = q_t[ord_m]

                valid_m = (segm_scores_t >= min_score) & (segm_nat_t[:, 2] > segm_nat_t[:, 0]) & (segm_nat_t[:, 3] > segm_nat_t[:, 1])
                n_valid = int(valid_m.sum().item())
                if n_valid:
                    # Most batches retain every prediction. Avoid gathering a
                    # full stack of original-resolution masks just to copy it.
                    rows = slice(None) if n_valid == len(valid_m) else torch.where(valid_m)[0]
                    dec_cpu_u8 = dec_masks_t[rows].detach().cpu().to(torch.uint8).numpy()
                    s_nat_np = segm_nat_t[rows].detach().cpu().numpy().astype(np.float32)
                    s_lb_np = segm_cls_t[rows].to(torch.int64).detach().cpu().numpy()
                    if q_t is not None:
                        s_msc_np = (segm_scores_t[rows].double() * q_t[rows].double()).detach().cpu().numpy()
                    else:
                        s_msc_np = segm_scores_t[rows].double().detach().cpu().numpy()

                    if pred_idx_to_ds_idx is not None and len(s_lb_np) > 0:
                        keep_sm = [i for i, lb in enumerate(s_lb_np.tolist()) if int(lb) in pred_idx_to_ds_idx]
                        if len(keep_sm) != n_valid:
                            dec_cpu_u8 = dec_cpu_u8[keep_sm]
                            s_nat_np = s_nat_np[keep_sm]
                            s_msc_np = s_msc_np[keep_sm]
                        s_lb_np = np.asarray([pred_idx_to_ds_idx[int(s_lb_np[i])] for i in keep_sm], dtype=np.int64)

                    if len(s_lb_np) > 0:
                        if use_box_ranker and len(b_sc_np) > 0:
                            ranker_m_xyxy, ranker_m_areas = dense_masks_tight_bboxes_and_areas(
                                dec_cpu_u8, clip_boxes_xyxy=s_nat_np, margin=rle_margin
                            )
                            ranker_m_scores = s_msc_np
                            ranker_m_labels = s_lb_np
                        rles_m = encode_rowmajor_masks_sparse(dec_cpu_u8, s_nat_np, margin=rle_margin)
                        for rle_item, msc_v, lb_v in zip(rles_m, s_msc_np.tolist(), s_lb_np.tolist()):
                            ds_cid = idx_to_cid.get(int(lb_v), int(lb_v))
                            coco_seg_preds.append(
                                {
                                    "image_id": iid,
                                    "category_id": ds_cid,
                                    "segmentation": rle_item,
                                    "score": float(msc_v),
                                }
                            )

            if use_box_ranker and len(b_sc_np) > 0:
                b_sc_cal = calibrate_coco80_box_scores_numpy(
                    b_nat_np,
                    b_sc_np,
                    b_lb_np,
                    ranker_m_xyxy,
                    ranker_m_areas,
                    ranker_m_scores,
                    ranker_m_labels,
                    (int(orig_wh[0]), int(orig_wh[1])),
                    return_f64=True,
                )
                b_sc_np = b_sc_cal.astype(np.float32)
                b_sc_list = b_sc_cal.tolist()
            else:
                b_sc_list = b_sc_np.tolist()

            preds_by_img[iid] = (b_nat_np, b_sc_np, b_lb_np)
            for c_xyxy, sc_v, lb_v in zip(b_nat_np.tolist(), b_sc_list, b_lb_np.tolist()):
                ds_cid = idx_to_cid.get(int(lb_v), int(lb_v))
                coco_box_preds.append(
                    {
                        "image_id": iid,
                        "category_id": ds_cid,
                        "bbox": [c_xyxy[0], c_xyxy[1], c_xyxy[2] - c_xyxy[0], c_xyxy[3] - c_xyxy[1]],
                        "score": float(sc_v),
                    }
                )

            done_i += 1
            pbar.update(done_i, {"engine": f"pytorch-{scorer}"})

    pbar.close()
    return preds_by_img, coco_box_preds, coco_seg_preds, tier_label


_CLASS_SYNONYMS: dict[str, str] = {
    "aeroplane": "airplane",
    "motorbike": "motorcycle",
    "sofa": "couch",
    "tvmonitor": "tv",
    "pottedplant": "potted plant",
    "diningtable": "dining table",
}


def _norm_class_name(name: str) -> str:
    s = " ".join(str(name).strip().lower().replace("_", " ").replace("-", " ").split())
    return _CLASS_SYNONYMS.get(s, s)


def _is_generic_class_names(names: list[str] | None) -> bool:
    if not names:
        return True
    for raw in names:
        s = str(raw).strip().lower()
        if not (s.isdigit() or s.startswith(("class_", "class ", "cls_"))):
            return False
    return True


def _build_pred_to_dataset_class_map(
    model_class_names: list[str] | None,
    model_category_ids: list[int] | None,
    ds_class_names: list[str],
    ds_category_ids: list[int],
) -> dict[int, int] | None:
    """Align model prediction class indices to dataset class indices by semantic name first, then category ID."""
    if not _is_generic_class_names(model_class_names) and not _is_generic_class_names(ds_class_names):
        assert model_class_names is not None
        m_norms = [_norm_class_name(nm) for nm in model_class_names]
        d_norms = [_norm_class_name(nm) for nm in ds_class_names]
        if m_norms == d_norms:
            return None
        d_lookup = {nm: ds_i for ds_i, nm in enumerate(d_norms)}
        return {m_i: d_lookup[nm] for m_i, nm in enumerate(m_norms) if nm in d_lookup}

    if model_category_ids and ds_category_ids:
        m_cids = [int(c) for c in model_category_ids]
        d_cids = [int(c) for c in ds_category_ids]
        if m_cids == d_cids:
            return None
        # Keep 1:1 positional alignment only when a default 0..N-1 scratch model (`class_0..`)
        # is evaluated on a standard 1..N COCO dataset with named classes (or vice versa).
        n_m = len(m_cids)
        if len(d_cids) == n_m:
            m_is_zero_seq = m_cids == list(range(n_m)) and (
                model_class_names is None
                or all(str(x).strip().lower().startswith(("class_", "class ", "cls_")) for x in model_class_names)
            )
            d_is_one_seq = d_cids == list(range(1, n_m + 1)) and not _is_generic_class_names(ds_class_names)
            if m_is_zero_seq and d_is_one_seq:
                return None
        mc_map = {cid: i for i, cid in enumerate(m_cids)}
        return {mc_map[cid]: ds_i for ds_i, cid in enumerate(d_cids) if cid in mc_map}
    return None


def evaluate_split(
    engine: AdaptiveInferenceEngine,
    data: str | Path | ResolvedDataset,
    *,
    split: str = "val",
    imgsz: int = 640,
    conf: float = 0.001,
    iou: float | None = None,
    max_det: int = 100,
    mode: str = "standard",
    protocol: str = "all",
    scorer: str = "v5",
    task: str = "auto",
    model_category_ids: list[int] | None = None,
    model_class_names: list[str] | None = None,
    target_precision: float | None = None,
    review: str | Path | None = None,
    review_conf: float | None = None,
    previews: int = 12,
    errors: str | Path | None = None,
    limit: int | None = None,
    quiet: bool = False,
    _on_boxes: Callable | None = None,
) -> dict[str, Any]:
    """Evaluate a `Sparrow` engine on `val` or `test` under `coco`, `yolo`, `f1`, `auto`, or `all` standards."""
    proto_key = protocol.strip().lower()
    reviewing = review is not None or errors is not None or review_conf is not None
    if reviewing:
        if split == "test" and target_precision is not None:
            raise ValueError("Choose target_precision on val. Supply the resulting review_conf on test.")
        if review is not None and Path(review).suffix.lower() != ".html":
            raise ValueError("Choose an .html file for review.")
        if errors is not None and Path(errors).suffix.lower() != ".jsonl":
            raise ValueError("Choose a .jsonl file for errors.")
        if type(previews) is not int or previews < 0:
            raise ValueError("previews must be a nonnegative integer.")
        if not 0 <= conf <= 1 or (review_conf is not None and not conf <= review_conf <= 1):
            raise ValueError("Use 0 <= conf <= review_conf <= 1. Lower conf to retain more predictions.")
    if target_precision is not None and not 0 < target_precision <= 1:
        raise ValueError("target_precision must be greater than 0 and at most 1 (e.g. 0.90).")
    if proto_key not in ("all", "coco", "yolo", "f1", "auto"):
        raise ValueError(f"Unsupported evaluation protocol '{protocol}'. Expected one of: 'all', 'coco', 'yolo', 'f1', 'auto'.")
    if proto_key == "coco":
        try:
            import pycocotools.cocoeval  # noqa: F401
        except ImportError as exc:
            raise ImportError(
                "Official COCO evaluation (protocol='coco') requires 'pycocotools'. "
                "Install with `pip install sparrow-vision[coco]` or pass `protocol='yolo'` / `protocol='auto'`."
            ) from exc

    ds = data if isinstance(data, ResolvedDataset) else resolve_dataset(data, _splits=(split,))
    if split not in ds.splits:
        raise ValueError(f"Split '{split}' not found in dataset '{ds.name}'. Check the split name and paths.")
    spec: SplitSpec = ds.splits[split]
    raw_coco = json.loads(spec.annotations_json.read_text(encoding="utf-8"))
    images = raw_coco.get("images", [])
    if limit is not None:
        if int(limit) <= 0:
            raise ValueError(f"limit must be a positive integer when specified, got {limit!r}")
        images = images[: int(limit)]
    eval_img_ids = [int(im["id"]) for im in images]
    if reviewing and len(set(eval_img_ids)) != len(images):
        raise ValueError("Each image needs a unique ID for prediction review.")

    eff_task = (
        ("segment" if spec.has_masks else "detect")
        if task.strip().lower() == "auto"
        else task.strip().lower()
    )
    want_masks = eff_task in ("segment", "segmentation") and spec.has_masks

    cat_ids = ds.category_ids
    cid_to_idx = {int(cid): i for i, cid in enumerate(cat_ids)}
    idx_to_cid = {i: int(cid) for i, cid in enumerate(cat_ids)}

    pred_idx_to_ds_idx = _build_pred_to_dataset_class_map(
        model_class_names, model_category_ids, ds.class_names, cat_ids
    )

    gts_by_img: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    crowds: dict[int, list[tuple[int, list[float]]]] = collections.defaultdict(list)
    anns_grouped: dict[int, list[dict[str, Any]]] = collections.defaultdict(list)
    for a in raw_coco.get("annotations", []):
        if int(a.get("iscrowd", 0)) == 0:
            anns_grouped[int(a["image_id"])].append(a)
        elif (target_precision is not None or reviewing) and int(a["category_id"]) in cid_to_idx:
            x, y, w, h = a["bbox"]
            crowds[int(a["image_id"])].append((cid_to_idx[int(a["category_id"])], [x, y, x + w, y + h]))
    for im in images:
        iid = int(im["id"])
        gb, gc = [], []
        for a in anns_grouped[iid]:
            cid = int(a["category_id"])
            if cid not in cid_to_idx:
                continue
            bx, by, bw, bh = [float(v) for v in a["bbox"]]
            gb.append([bx, by, bx + bw, by + bh])
            gc.append(cid_to_idx[cid])
        gts_by_img[iid] = (
            np.asarray(gb, dtype=np.float32).reshape(-1, 4) if gb else np.zeros((0, 4), dtype=np.float32),
            np.asarray(gc, dtype=np.int64) if gc else np.zeros((0,), dtype=np.int64),
        )

    scorer_key = scorer.strip().lower()
    req_backend = str(getattr(engine, "requested_backend", "auto")).strip().lower()
    use_ref_scorer = (
        mode.strip().lower() in ("standard", "single")
        and scorer_key in ("v1", "v2", "v3", "v4", "v5")
        and not bool(getattr(engine, "is_exported_runtime", False))
        and hasattr(engine, "get_reference_eval_model")
        and req_backend in ("auto", "pytorch", "eager", "cpu-pytorch", "v4", "v5", "reference")
    )

    t0 = time.perf_counter()
    if use_ref_scorer:
        preds_by_img, coco_box_preds, coco_seg_preds, eval_backend_label = _evaluate_reference_scorer_loop(
            engine,
            images,
            spec.images_dir,
            imgsz=imgsz,
            conf=conf,
            iou=iou,
            max_det=max_det,
            scorer=scorer_key,
            want_masks=want_masks,
            pred_idx_to_ds_idx=pred_idx_to_ds_idx,
            idx_to_cid=idx_to_cid,
            ds_name=ds.name,
            split=split,
            quiet=quiet,
        )
        eff_scorer_name = scorer_key
    else:
        preds_by_img = {}
        coco_box_preds = []
        coco_seg_preds = []
        eff_iou = float(getattr(engine, "default_val_iou", 0.65)) if iou is None else float(iou)
        pbar = AdaptiveProgressBar(len(images), prefix=f"Evaluating {ds.name}:{split} ({mode})", quiet=quiet)

        for step_i, im in enumerate(images, start=1):
            iid = int(im["id"])
            img_path = spec.images_dir / im["file_name"]
            with Image.open(img_path) as pil_im:
                inf_out = infer_pil_advanced(
                    engine,
                    orient_image(pil_im, im),
                    imgsz=imgsz,
                    conf=conf,
                    iou=eff_iou,
                    max_det=max_det,
                    mode=mode,
                    want_masks=want_masks,
                    return_mask_scores=want_masks,
                    compact_masks=True,
                )
                seg_boxes_np = None
                seg_labels_np = None
                if len(inf_out) == 6:
                    boxes_np, scores_np, labels_np, masks_any, mask_scores_np, (seg_boxes_np, seg_labels_np) = inf_out
                elif len(inf_out) == 5:
                    boxes_np, scores_np, labels_np, masks_any, mask_scores_np = inf_out
                else:
                    boxes_np, scores_np, labels_np, masks_any = inf_out
                    mask_scores_np = scores_np

            if pred_idx_to_ds_idx is not None:
                if len(labels_np) > 0:
                    keep_m = [i for i, lb in enumerate(labels_np.tolist()) if int(lb) in pred_idx_to_ds_idx]
                    boxes_np = boxes_np[keep_m]
                    scores_np = scores_np[keep_m]
                    labels_np = np.asarray([pred_idx_to_ds_idx[int(labels_np[i])] for i in keep_m], dtype=np.int64)
                    if seg_boxes_np is None:
                        mask_scores_np = mask_scores_np[keep_m]
                        if isinstance(masks_any, np.ndarray):
                            masks_any = masks_any[keep_m]
                        elif isinstance(masks_any, list):
                            masks_any = [masks_any[i] for i in keep_m]
                if seg_boxes_np is not None and seg_labels_np is not None and len(seg_labels_np) > 0:
                    keep_sm = [i for i, lb in enumerate(seg_labels_np.tolist()) if int(lb) in pred_idx_to_ds_idx]
                    seg_boxes_np = seg_boxes_np[keep_sm]
                    mask_scores_np = mask_scores_np[keep_sm]
                    seg_labels_np = np.asarray([pred_idx_to_ds_idx[int(seg_labels_np[i])] for i in keep_sm], dtype=np.int64)
                    if isinstance(masks_any, np.ndarray):
                        masks_any = masks_any[keep_sm]
                    elif isinstance(masks_any, list):
                        masks_any = [masks_any[i] for i in keep_sm]

            preds_by_img[iid] = (boxes_np, scores_np, labels_np)

            eff_seg_boxes = seg_boxes_np if seg_boxes_np is not None else boxes_np
            eff_seg_labels = seg_labels_np if seg_labels_np is not None else labels_np
            rles = None
            if want_masks and masks_any is not None and len(eff_seg_boxes) > 0:
                if isinstance(masks_any, list):
                    from .results import Masks

                    masks = Masks(masks_any, (int(im["height"]), int(im["width"])))
                    rles = encode_crops(masks._crop_views(), masks.orig_shape, eff_seg_boxes)
                else:
                    rles = encode_rowmajor_masks_sparse(np.asarray(masks_any), eff_seg_boxes)

            for k in range(len(boxes_np)):
                x1, y1, x2, y2 = [float(v) for v in boxes_np[k]]
                sc = float(scores_np[k])
                ds_cid = idx_to_cid.get(int(labels_np[k]), int(labels_np[k]))
                coco_box_preds.append(
                    {
                        "image_id": iid,
                        "category_id": ds_cid,
                        "bbox": [x1, y1, max(0.0, x2 - x1), max(0.0, y2 - y1)],
                        "score": sc,
                    }
                )
            if rles is not None:
                for k in range(min(len(rles), len(eff_seg_labels))):
                    msc = float(mask_scores_np[k]) if k < len(mask_scores_np) else float(scores_np[k])
                    ds_scid = idx_to_cid.get(int(eff_seg_labels[k]), int(eff_seg_labels[k]))
                    coco_seg_preds.append(
                        {
                            "image_id": iid,
                            "category_id": ds_scid,
                            "segmentation": rles[k],
                            "score": msc,
                        }
                    )
            pbar.update(step_i, {"engine": engine.active_tier.split()[0]})

        pbar.close()
        eval_backend_label = engine.active_tier
        eff_scorer_name = "runtime"

    elapsed = max(1e-6, time.perf_counter() - t0)
    ms_per_img = (elapsed * 1000.0) / max(1, len(images))

    matches = {} if reviewing or _on_boxes is not None else None
    yolo_m, f1_m, confidence = _compute_yolo_and_f1_metrics(
        preds_by_img, gts_by_img, len(ds.class_names), ds.class_names, target_precision, crowds, matches,
        score_floor=conf,
    )
    coco_m = None
    if proto_key in ("coco", "all", "auto"):
        coco_m = _compute_official_coco_metrics(
            spec.annotations_json,
            coco_box_preds,
            coco_seg_preds,
            cat_ids,
            ds.class_names,
            want_masks,
            eval_img_ids=eval_img_ids,
            max_det=max_det,
            strict=(proto_key == "coco"),
        )

    if proto_key == "coco":
        eff_protocol = "coco"
    elif proto_key == "auto":
        eff_protocol = "coco" if coco_m is not None else "yolo"
    elif proto_key == "all":
        eff_protocol = "all" if coco_m is not None else "yolo+f1"
    else:
        eff_protocol = proto_key

    primary_box = coco_m["bbox"] if (coco_m is not None and proto_key in ("coco", "all", "auto")) else yolo_m
    result: dict[str, Any] = {
        "dataset": ds.name,
        "split": split,
        "images": len(images),
        "mode": mode,
        "protocol": eff_protocol,
        "scorer": eff_scorer_name,
        "backend": eval_backend_label,
        "ms_per_image": round(ms_per_img, 2),
        "fps": round(1000.0 / ms_per_img, 1),
        "mAP50": primary_box["mAP50"],
        "mAP50_95": primary_box["mAP50_95"],
        "F1_50": f1_m["F1_50"],
        "coco": coco_m,
        "yolo_style": yolo_m,
        "f1_crddc": f1_m,
    }
    if confidence is not None:
        result["confidence"] = confidence
    if coco_m and "segm" in coco_m:
        result["mask_mAP50"] = coco_m["segm"]["mAP50"]
        result["mask_mAP50_95"] = coco_m["segm"]["mAP50_95"]

    if _on_boxes is not None:
        _on_boxes(images, preds_by_img, matches)
    if reviewing:
        from ._review import review_predictions

        review_predictions(
            result, images, spec.images_dir, ds.class_names, gts_by_img, preds_by_img, matches,
            floor=conf, cutoff=review_conf, size=imgsz, max_det=max_det, limit=limit,
            nms_iou=iou if use_ref_scorer else eff_iou,
            path=review, previews=previews, errors=errors,
            annotations=anns_grouped if want_masks else None, masks=coco_seg_preds, crowds=crowds,
        )

    if not quiet:
        print_eval_summary(result)
    return result


def print_eval_summary(res: dict[str, Any]) -> None:
    st = Style(supports_ansi())
    uni = supports_unicode()
    dot = "•" if uni else "-"
    sep = "│" if uni else "|"
    rule = ("─" if uni else "-") * 78
    print(st.dim(rule))
    if "operating_point" in res:
        point = res["operating_point"]
        print(f"Boxes at {point['conf']:.4g} confidence and 0.50 IoU {dot} "
              f"{point['tp']} matched, {point['fn']} missed, {point['fp']} extra")
        for key in ("review", "errors"):
            if key in res:
                print(f"{key.title()} {dot} {res[key]}")
    print(
        st.bold(
            f"Validation Summary {dot} {res['dataset']}:{res['split']} ({res['images']} imgs, mode={res['mode']}) "
            f"{dot} {res['ms_per_image']:.2f} ms/img ({res['fps']:.1f} FPS) [{res['backend']}]"
        )
    )
    print(st.dim(rule))
    if res.get("coco") and "bbox" in res["coco"]:
        cb = res["coco"]["bbox"]
        b50 = st.green(f"{cb['mAP50']:.2f}%")
        b95 = st.cyan(f"{cb['mAP50_95']:.2f}%")
        print(f"  COCO Box (101-pt native) : mAP50 = {b50}  {sep}  mAP50-95 = {b95}  {sep}  mAP75 = {cb['mAP75']:.2f}%")
        if "segm" in res["coco"]:
            cs = res["coco"]["segm"]
            s50 = st.green(f"{cs['mAP50']:.2f}%")
            s95 = st.cyan(f"{cs['mAP50_95']:.2f}%")
            print(f"  COCO Mask (101-pt native): mAP50 = {s50}  {sep}  mAP50-95 = {s95}  {sep}  mAP75 = {cs['mAP75']:.2f}%")
    yl = res["yolo_style"]
    f1 = res["f1_crddc"]
    print(
        f"  YOLO-Style Envelope PR   : mAP50 = {yl['mAP50']:.2f}%  {sep}  mAP50-95 = {yl['mAP50_95']:.2f}%  {sep}  "
        f"P = {yl['Precision']:.2f}%  R = {yl['Recall']:.2f}%"
    )
    print(
        f"  Optimal F1@0.5 (CRDDC)   : F1@50 = {f1['F1_50']:.2f}%  {sep}  P = {f1['Precision']:.2f}%  "
        f"R = {f1['Recall']:.2f}%  (conf={f1['best_conf']:.2f})"
    )

    if "confidence" in res:
        point = res["confidence"]["overall"]
        target = res["confidence"]["target_precision"]
        if point is None:
            print(f"  No box threshold reached {target:.1%} precision at IoU 0.50 on this split.")
        else:
            cutoff = point["conf"]
            if float(np.float32(cutoff)) == cutoff:
                cutoff = str(np.float32(cutoff))  # Keep the last included score when copied into the CLI.
            print(
                f"  Box IoU 0.50  conf={cutoff}  {sep}  precision {point['precision']:.2%}  "
                f"recall {point['recall']:.2%}  {sep}  {point['tp']} matches, {point['fp']} false positives, "
                f"{point['fn']} missed"
            )
    per_cls = (res.get("coco") or {}).get("bbox", {}).get("per_class") or yl.get("per_class") or {}
    if per_cls and len(per_cls) <= 20:
        print(st.dim(rule))
        print(st.bold(f"  {'Class':<26} {'AP50':>9} {'AP50-95':>11} {'F1@50':>9}"))
        f1_cls = f1.get("per_class", {})
        for cname, vals in per_cls.items():
            f1_v = f1_cls.get(cname)
            f1_s = f"{f1_v:8.2f}%" if f1_v is not None else "        -"
            print(clamp_to_width(f"  {cname:<26} {vals['AP50']:8.2f}% {vals['AP50_95']:10.2f}% {f1_s}", 78))
    print(st.dim(rule))


def score_coco_predictions(
    gt_json_or_yaml: str | Path,
    preds_json: str | Path,
    *,
    split: str = "test",
    pred_yaml: str | Path | None = None,
    yolo_json: bool = False,
    category_indexing: str = "auto",
    class_map: dict[int, int | str] | list[int] | tuple[int, ...] | None = None,
    max_det: int = 100,
    quiet: bool = False,
) -> dict[str, Any]:
    """Score external COCO/Ultralytics `predictions.json` against original COCO ground-truth annotations.

    Supports explicit producer `class_map` or `category_indexing` (`'auto'`, `'1-based'`, `'0-based'`, `'coco91'`, `'gt'`)
    and raises `ValueError` when COCO-80 category numbering is ambiguous rather than silently mis-scoring.
    """
    import yaml

    gt_p = Path(gt_json_or_yaml).expanduser().resolve()
    if not gt_p.is_file():
        raise FileNotFoundError(f"Ground-truth JSON or dataset YAML not found: {gt_json_or_yaml}")

    auto_pred_yaml: Path | None = Path(pred_yaml).expanduser().resolve() if pred_yaml is not None else None
    if gt_p.suffix.lower() in (".yaml", ".yml"):
        ds = resolve_dataset(gt_p)
        if split not in ds.splits:
            raise ValueError(f"Split '{split}' not found in '{gt_p}'. Available splits: {list(ds.splits.keys())}")
        ann_path = ds.splits[split].annotations_json
        if auto_pred_yaml is None and (gt_p.parent / "dataset_yolo.yaml").is_file():
            auto_pred_yaml = (gt_p.parent / "dataset_yolo.yaml").resolve()
    else:
        ann_path = gt_p
        if auto_pred_yaml is None and (ann_path.parent.parent / "dataset_yolo.yaml").is_file():
            auto_pred_yaml = (ann_path.parent.parent / "dataset_yolo.yaml").resolve()

    preds_p = Path(preds_json).expanduser().resolve()
    if not preds_p.is_file():
        raise FileNotFoundError(f"Predictions JSON not found: {preds_json}")

    gt_raw = json.loads(ann_path.read_text(encoding="utf-8"))
    raw_preds = json.loads(preds_p.read_text(encoding="utf-8"))
    if isinstance(raw_preds, dict) and "annotations" in raw_preds:
        raw_preds = raw_preds["annotations"]
    if not isinstance(raw_preds, list):
        raise ValueError(f"Expected a JSON list of COCO prediction records in '{preds_p}'.")

    images = gt_raw.get("images", [])
    cats = gt_raw.get("categories", [])
    gt_cids = [int(c["id"]) for c in cats]
    gt_names = [str(c.get("name", c["id"])) for c in cats]
    valid_img_ids = {int(im["id"]) for im in images}

    from .hub import COCO80_CATEGORY_IDS, COCO80_NAMES

    by_exact_file: dict[str, int] = {}
    by_flat_stem: dict[str, int] = {}
    basename_counts: collections.Counter[str] = collections.Counter()
    base_counts: collections.Counter[str] = collections.Counter()
    int_counts: collections.Counter[int] = collections.Counter()
    for im in images:
        iid_im = int(im["id"])
        fn = Path(str(im["file_name"])).as_posix()
        by_exact_file[fn] = iid_im
        by_exact_file[fn.replace("/", "__")] = iid_im
        basename_counts[Path(fn).name] += 1
        flat_s = Path(fn).with_suffix("").as_posix()
        by_flat_stem[flat_s] = iid_im
        by_flat_stem[flat_s.replace("/", "__")] = iid_im
        bs = Path(fn).stem
        base_counts[bs] += 1
        if bs.isdigit():
            int_counts[int(bs)] += 1

    by_basename = {
        Path(str(im["file_name"])).name: int(im["id"])
        for im in images
        if basename_counts[Path(str(im["file_name"])).name] == 1
    }
    by_base_stem = {
        Path(str(im["file_name"])).stem: int(im["id"])
        for im in images
        if base_counts[Path(str(im["file_name"])).stem] == 1
    }
    by_int_stem = {
        int(Path(str(im["file_name"])).stem): int(im["id"])
        for im in images
        if Path(str(im["file_name"])).stem.isdigit() and int_counts[int(Path(str(im["file_name"])).stem)] == 1
    }

    pred_int_ids = [r["image_id"] for r in raw_preds if isinstance(r.get("image_id"), int)]
    prefer_int_stem = bool(
        yolo_json
        or (
            pred_int_ids
            and (set(pred_int_ids) - valid_img_ids)
            and set(pred_int_ids).issubset(set(by_int_stem.keys()))
        )
    )

    def _resolve_rec_img_id(rec: dict[str, Any]) -> int:
        raw_fn = rec.get("file_name")
        if isinstance(raw_fn, str) and raw_fn.strip():
            fn_norm = Path(raw_fn.strip()).as_posix()
            if fn_norm in by_exact_file:
                return by_exact_file[fn_norm]
            bname = Path(fn_norm).name
            if basename_counts[bname] > 1:
                raise ValueError(f"Ambiguous prediction file_name {raw_fn!r} matches multiple images in '{ann_path.name}'.")
            if bname in by_basename:
                return by_basename[bname]
            stem_rel = Path(fn_norm).with_suffix("").as_posix()
            if stem_rel in by_flat_stem:
                return by_flat_stem[stem_rel]
            bstem = Path(fn_norm).stem
            if bstem in by_base_stem:
                return by_base_stem[bstem]

        raw_id = rec.get("image_id")
        if isinstance(raw_id, str):
            s = raw_id.strip()
            if s in by_flat_stem:
                return by_flat_stem[s]
            if s in by_base_stem:
                return by_base_stem[s]
            s_no_ext = Path(s).stem
            if s_no_ext in by_flat_stem:
                return by_flat_stem[s_no_ext]
            if s_no_ext in by_base_stem:
                return by_base_stem[s_no_ext]
            if s.isdigit():
                iv = int(s)
                if prefer_int_stem and iv in by_int_stem:
                    return by_int_stem[iv]
                if iv in valid_img_ids:
                    return iv
                if iv in by_int_stem:
                    return by_int_stem[iv]
        elif isinstance(raw_id, int):
            if prefer_int_stem:
                if int_counts[raw_id] > 1:
                    raise ValueError(
                        f"Ambiguous numeric image_id {raw_id!r} matches multiple image stems in '{ann_path.name}'."
                    )
                if raw_id in by_int_stem:
                    return by_int_stem[raw_id]
            if raw_id in valid_img_ids:
                return raw_id
            if raw_id in by_int_stem:
                return by_int_stem[raw_id]
        raise ValueError(
            f"Prediction image_id {raw_id!r} (file_name={raw_fn!r}) could not be matched to any image in '{ann_path.name}'."
        )

    pred_names_map: dict[int, str] | None = None
    if auto_pred_yaml is not None and auto_pred_yaml.is_file():
        y_cfg = yaml.safe_load(auto_pred_yaml.read_text(encoding="utf-8")) or {}
        raw_nm = y_cfg.get("names")
        if isinstance(raw_nm, list):
            pred_names_map = {i: str(v) for i, v in enumerate(raw_nm)}
        elif isinstance(raw_nm, dict):
            pred_names_map = {int(k): str(v) for k, v in raw_nm.items()}

    gt_cid_to_name = {cid: nm for cid, nm in zip(gt_cids, gt_names)}
    gt_norm_to_cid = {_norm_class_name(nm): cid for cid, nm in zip(gt_cids, gt_names)}
    raw_pred_cids = {int(r["category_id"]) for r in raw_preds if "category_id" in r}
    coco91_to_idx = {cid: i for i, cid in enumerate(COCO80_CATEGORY_IDS)}
    coco91_gaps = {12, 26, 29, 30, 45, 66, 68, 69, 71}
    is_coco80_gt = len(gt_cids) == 80 and set(gt_cids) == set(COCO80_CATEGORY_IDS)
    is_coco80_yaml = bool(
        pred_names_map is not None
        and len(pred_names_map) == 80
        and [_norm_class_name(pred_names_map.get(i, "")) for i in range(80)]
        == [_norm_class_name(nm) for nm in COCO80_NAMES]
    )
    is_coco80_space = bool(is_coco80_yaml or (pred_names_map is None and is_coco80_gt))
    n_cls_space = len(pred_names_map) if pred_names_map is not None else len(gt_cids)

    idx_mode_raw = category_indexing.strip().lower().replace("_", "-")
    mode_aliases = {
        "auto": "auto",
        "1-based": "1-based",
        "one-based": "1-based",
        "1": "1-based",
        "contiguous-1": "1-based",
        "ultralytics-custom": "1-based",
        "0-based": "0-based",
        "zero-based": "0-based",
        "0": "0-based",
        "coco91": "coco91",
        "coco-91": "coco91",
        "coco80": "coco91",
        "coco": "coco91",
        "gt": "gt",
        "native": "gt",
        "direct": "gt",
    }
    if idx_mode_raw not in mode_aliases:
        raise ValueError(
            f"Unsupported category_indexing {category_indexing!r}. "
            "Choose from: 'auto', '1-based', '0-based', 'coco91', 'gt'."
        )
    req_mode = mode_aliases[idx_mode_raw]

    explicit_cid_map: dict[int, int] | None = None
    if class_map is not None:
        explicit_cid_map = {}
        if isinstance(class_map, dict):
            for k_raw, v_raw in class_map.items():
                pk = int(k_raw)
                if isinstance(v_raw, int) or (isinstance(v_raw, str) and v_raw.strip().lstrip("-").isdigit() and int(v_raw) in gt_cids):
                    gv = int(v_raw)
                    if gv not in gt_cid_to_name:
                        raise ValueError(f"class_map target category_id {gv} does not exist in '{ann_path.name}'.")
                    explicit_cid_map[pk] = gv
                else:
                    nm_v = _norm_class_name(str(v_raw))
                    if nm_v not in gt_norm_to_cid:
                        raise ValueError(f"class_map target class {v_raw!r} does not exist in '{ann_path.name}'.")
                    explicit_cid_map[pk] = gt_norm_to_cid[nm_v]
        elif isinstance(class_map, (list, tuple)):
            for cls_i, em_cid in enumerate(class_map):
                if pred_names_map is not None:
                    if cls_i not in pred_names_map:
                        continue
                    gv_opt = gt_norm_to_cid.get(_norm_class_name(pred_names_map[cls_i]))
                    if gv_opt is not None:
                        explicit_cid_map[int(em_cid)] = gv_opt
                elif 0 <= cls_i < len(gt_cids):
                    explicit_cid_map[int(em_cid)] = gt_cids[cls_i]
        else:
            raise TypeError("class_map must be a dict (pred_id -> gt_id/name) or sequence (cls_idx -> pred_id).")
        eff_mode = "class_map"
    elif req_mode != "auto":
        eff_mode = req_mode
    elif yolo_json:
        if not raw_pred_cids:
            eff_mode = "1-based"
        elif 0 in raw_pred_cids:
            if any(v < 0 or v >= n_cls_space for v in raw_pred_cids):
                raise ValueError(
                    f"Out-of-range 0-based category_ids in '--yolo-json' predictions (expected 0..{n_cls_space - 1}). "
                    "Pass an explicit class_map or category_indexing."
                )
            eff_mode = "0-based"
        elif not is_coco80_space:
            eff_mode = "1-based"
        else:
            has_gaps = bool(raw_pred_cids & coco91_gaps)
            has_above_80 = any(v > 80 for v in raw_pred_cids)
            if has_gaps and has_above_80:
                raise ValueError(
                    "Conflicting COCO-80 category_ids in predictions: observed both 1-based gap IDs "
                    "(12,26,29,30,45,66,68,69,71) and COCO-91 IDs > 80. Pass an explicit class_map."
                )
            if has_gaps and all(1 <= v <= 80 for v in raw_pred_cids):
                eff_mode = "1-based"
            elif has_above_80 and raw_pred_cids.issubset(set(COCO80_CATEGORY_IDS)):
                eff_mode = "coco91"
            elif all(1 <= v <= 11 for v in raw_pred_cids):
                eff_mode = "1-based"
            else:
                raise ValueError(
                    "Ambiguous COCO-80 category_id convention in '--yolo-json' predictions: observed IDs in 12..80 "
                    "without COCO-91 IDs (>80) or contiguous 1-based gap IDs (12,26,29,30,45,66,68,69,71). "
                    "Pass category_indexing='1-based' (or '--category-indexing 1-based'), "
                    "category_indexing='coco91', category_indexing='0-based', or an explicit class_map."
                )
    else:
        if not raw_pred_cids:
            eff_mode = "gt"
        elif (0 in raw_pred_cids) and (0 not in gt_cids) and max(raw_pred_cids) < len(gt_cids):
            eff_mode = "0-based"
        elif raw_pred_cids.issubset(set(gt_cids)):
            eff_mode = "gt"
        else:
            missing_sample = sorted(raw_pred_cids - set(gt_cids))[:10]
            raise ValueError(
                f"Prediction category_ids {missing_sample} do not exist in '{ann_path.name}'; "
                "pass yolo_json=True / --category-indexing ('1-based', '0-based', 'coco91', 'gt') or an explicit class_map."
            )

    def _map_cls_idx(cls_idx: int | None) -> int | None:
        if cls_idx is None:
            return None
        if pred_names_map is not None:
            if cls_idx not in pred_names_map:
                return None
            return gt_norm_to_cid.get(_norm_class_name(pred_names_map[cls_idx]))
        if is_coco80_space or (eff_mode == "coco91" and len(gt_cids) == 80):
            if 0 <= cls_idx < len(COCO80_NAMES):
                return gt_norm_to_cid.get(_norm_class_name(COCO80_NAMES[cls_idx]))
        if 0 <= cls_idx < len(gt_cids):
            return gt_cids[cls_idx]
        return None

    def _resolve_cat_id(raw_cid: Any) -> int | None:
        c = int(raw_cid)
        if explicit_cid_map is not None:
            return explicit_cid_map.get(c)
        if eff_mode == "gt":
            return c if c in gt_cid_to_name else None
        if eff_mode == "0-based":
            return _map_cls_idx(c if c >= 0 else None)
        if eff_mode == "1-based":
            return _map_cls_idx(c - 1 if c >= 1 else None)
        if eff_mode == "coco91":
            idx_c91 = coco91_to_idx.get(c)
            if idx_c91 is None:
                return None
            if pred_names_map is not None:
                return _map_cls_idx(idx_c91)
            return gt_norm_to_cid.get(_norm_class_name(COCO80_NAMES[idx_c91]))
        return None

    img_wh_by_id = {int(im["id"]): (int(im["width"]), int(im["height"])) for im in images}
    box_preds: list[dict[str, Any]] = []
    seg_preds: list[dict[str, Any]] = []
    unmapped_records = 0
    unmapped_cids: set[int] = set()
    for rec in raw_preds:
        iid = _resolve_rec_img_id(rec)
        cid = _resolve_cat_id(rec["category_id"])
        if cid is None:
            unmapped_records += 1
            unmapped_cids.add(int(rec["category_id"]))
            continue
        sc = float(rec.get("score", 0.0))
        if "bbox" in rec and rec["bbox"] is not None:
            box_preds.append(
                {
                    "image_id": iid,
                    "category_id": cid,
                    "bbox": [float(v) for v in rec["bbox"]],
                    "score": sc,
                }
            )
        if "segmentation" in rec and rec["segmentation"] is not None:
            seg_val = rec["segmentation"]
            if isinstance(seg_val, list):
                from pycocotools import mask as _mask_utils

                iw_s, ih_s = img_wh_by_id[iid]
                rle_m = _mask_utils.merge(_mask_utils.frPyObjects(seg_val, ih_s, iw_s))
                if isinstance(rle_m.get("counts"), bytes):
                    rle_m = {"size": rle_m["size"], "counts": rle_m["counts"].decode("ascii")}
                seg_val = rle_m
            seg_preds.append(
                {
                    "image_id": iid,
                    "category_id": cid,
                    "segmentation": seg_val,
                    "score": sc,
                }
            )

    has_gt_masks = any(bool(a.get("segmentation")) for a in gt_raw.get("annotations", [])[:200])
    has_pred_masks = bool(seg_preds) or any(r.get("segmentation") is not None for r in raw_preds)
    eval_segm = bool(has_gt_masks and has_pred_masks)
    coco_m = _compute_official_coco_metrics(
        ann_path,
        box_preds,
        seg_preds,
        gt_cids,
        gt_names,
        eval_segm,
        eval_img_ids=sorted(valid_img_ids),
        max_det=max_det,
        strict=True,
    )
    assert coco_m is not None
    out: dict[str, Any] = {
        "annotations": str(ann_path),
        "predictions": str(preds_p),
        "category_indexing": eff_mode,
        "images": len(valid_img_ids),
        "input_records": len(raw_preds),
        "records_scored": max(len(box_preds), len(seg_preds)),
        "unmapped_records": unmapped_records,
        "unmapped_category_ids": sorted(unmapped_cids),
        "max_det": int(max_det),
        "mAP50": coco_m["bbox"]["mAP50"],
        "mAP50_95": coco_m["bbox"]["mAP50_95"],
        "coco": coco_m,
    }
    if "segm" in coco_m:
        out["mask_mAP50"] = coco_m["segm"]["mAP50"]
        out["mask_mAP50_95"] = coco_m["segm"]["mAP50_95"]
    if not quiet:
        msg = f"COCO Eval ({len(valid_img_ids)} imgs): Box AP50-95={out['mAP50_95']:.2f}% (AP50={out['mAP50']:.2f}%)"
        if "mask_mAP50_95" in out:
            msg += f" | Mask AP50-95={out['mask_mAP50_95']:.2f}% (AP50={out['mask_mAP50']:.2f}%)"
        if unmapped_records > 0:
            msg += f" [WARN: {unmapped_records} unmapped records for category_ids={sorted(unmapped_cids)}]"
        print(msg)
    return out

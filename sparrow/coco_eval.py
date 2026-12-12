"""Official COCO metrics on the selected split, with original image coordinates."""

import contextlib
import io
import json
from pathlib import Path

import numpy as np
import torch
try:
    from pycocotools import mask as mask_utils
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
except ImportError:
    mask_utils = COCO = COCOeval = None

from .data import restore_boxes
from .masks import direct_original_masks, original_masks

class InferenceModel(torch.nn.Module):
    """Score-selected candidates: [batch, K, (x1, y1, x2, y2, score, class)]."""

    def __init__(self, model: torch.nn.Module, max_detections: int = 300):
        super().__init__()
        self.model = model.eval()
        self.max_detections = max_detections

    def forward(self, images: torch.Tensor):
        output = self.model(images)
        result = output["one"]
        logits = result["logits"]
        nms_iou = float(getattr(getattr(self.model, "config", None), "nms_iou", 0.0) or 0.0)
        k_cls = min(2, logits.shape[-1]) if nms_iou > 0.0 else 1
        if k_cls == 1:
            flat_logits, flat_labels = logits.max(dim=-1)
            sel_logits, indices = flat_logits.topk(min(self.max_detections, flat_logits.shape[1]), dim=1)
            labels = flat_labels.gather(1, indices)
        else:
            top_logits, top_labels = logits.topk(k_cls, dim=-1)
            flat_logits = top_logits.flatten(1)
            flat_labels = top_labels.flatten(1)
            sel_logits, flat_indices = flat_logits.topk(min(self.max_detections, flat_logits.shape[1]), dim=1)
            indices = flat_indices.div(k_cls, rounding_mode="floor")
            labels = flat_labels.gather(1, flat_indices)
        scores = sel_logits.sigmoid()
        boxes = result["boxes"].gather(1, indices[..., None].expand(-1, -1, 4))
        labels = labels.to(boxes.dtype)
        detections = torch.cat((boxes, scores[..., None], labels[..., None]), dim=-1)
        if "prototypes" in output:
            coefficients = result["coefficients"].gather(
                1, indices[..., None].expand(-1, -1, self.model.config.mask_dim)
            )
            return detections, coefficients, output["prototypes"]
        return detections

from .sparse_rle import encode_rowmajor_masks_sparse

import queue as _queue

_GLOBAL_PINNED_SLOTS: _queue.SimpleQueue = _queue.SimpleQueue()


# Named, frozen post-processing protocols. A protocol never changes once results
# have been recorded with it; add a new entry instead. Every metrics dict carries
# `scorer_version` so numbers from different protocols cannot be confused.
#   v1: 300 candidates before NMS, keep the top-scored box of each cluster.
#   v2: 1,000 candidates, score-weighted voting of boxes and mask coefficients
#       inside each NMS cluster, mask score multiplied by the mask's own quality.
#   v3: 1,000 candidates, s^4 box cluster voting (0.65) + tight coordinate-locked
#       s^6 mask-coefficient voting (0.75), single-pass inverse-letterbox prototype
#       decoding (tau=0.47), same-silhouette cross-class Bayesian calibration, and
#       Jaccard-safe same-class Mask-IoU duplicate suppression (0.82).
#   v4: v3 + IoU^4-locked box cluster voting, cluster-agreement Bayesian prior
#       (alpha=0.03), and expected-Jaccard (beta=0.50, gamma=1.15) maskness calibration.
#   v5: v4 + class-agnostic 11-feature post-NMS box-quality logistic calibrator
#       fitted strictly on 640 COCO train2017 images (0 val2017 images; 0 coord/mask change).
SCORERS = {
    "v1": {"version": 1, "pre_nms_topk": 300, "vote_iou": None, "vote_power": 4.0, "mask_rescore": False},
    "v2": {"version": 2, "pre_nms_topk": 1000, "vote_iou": 0.65, "vote_power": 4.0, "mask_rescore": True},
    "v3": {
        "version": 3,
        "pre_nms_topk": 1000,
        "vote_iou": 0.65,
        "vote_power": 4.0,
        "coef_vote_iou": 0.75,
        "coef_vote_power": 6.0,
        "mask_rescore": True,
        "direct_logit_thresh": 0.47,
        "silhouette_bayes_alpha": 0.40,
        "silhouette_bayes_iou": 0.85,
        "jaccard_mask_nms": 0.82,
    },
    "v4": {
        "version": 4,
        "pre_nms_topk": 1000,
        "vote_iou": 0.65,
        "vote_power": 4.0,
        "vote_iou_power": 4.0,
        "cluster_prior_alpha": 0.03,
        "coef_vote_iou": 0.75,
        "coef_vote_power": 6.0,
        "mask_rescore": True,
        "direct_logit_thresh": 0.47,
        "jaccard_fn_beta": 0.50,
        "maskness_power": 1.15,
        "silhouette_bayes_alpha": 0.40,
        "silhouette_bayes_iou": 0.85,
        "jaccard_mask_nms": 0.82,
        "pre_mask_nms_extra": 25,
    },
}
SCORERS["v5"] = {**SCORERS["v4"], "version": 5, "box_quality_ranker": True}
NEXT_SCORER = "v2"  # the scorer of record for Sparrow-Next from Cycle 2 on


def scorer_settings(scorer):
    """Resolve a protocol name (or a dict of the same keys, reported as version 0)."""
    if isinstance(scorer, dict):
        allowed = set(SCORERS["v1"]) | set(SCORERS["v3"]) | set(SCORERS["v4"]) | set(SCORERS["v5"])
        unknown = set(scorer) - allowed
        if unknown:
            raise ValueError(f"Unknown scorer settings: {sorted(unknown)}")
        return {**SCORERS["v1"], "version": 0, **scorer}
    if scorer not in SCORERS:
        raise ValueError(f"scorer must be one of {sorted(SCORERS)} or a settings dict")
    return dict(SCORERS[scorer])


@torch.inference_mode()
def evaluate(model, loader, device, amp=False, output=None, max_detections=100, mask_decoder="torch",
             progress_callback=None, *, pre_nms_topk=None, scorer="v1", mask_crop_pad: float = 0.0,
             coco_backend: str = "pycocotools"):
    if mask_decoder not in ("torch", "roi", "gpu"):
        raise ValueError("mask_decoder must be torch, roi, or gpu")
    if coco_backend not in ("pycocotools", "faster", "auto"):
        raise ValueError("coco_backend must be pycocotools, faster, or auto")
    if mask_crop_pad < 0.0:
        raise ValueError("mask_crop_pad must be >= 0.0")
    settings = scorer_settings(scorer)
    nms_iou = getattr(model.config, "nms_iou", 0.)
    if type(max_detections) is not int or max_detections < 1:
        raise ValueError("max_detections must be a positive integer")
    if pre_nms_topk is not None:
        if not nms_iou:
            raise ValueError("pre_nms_topk applies only to dense heads with NMS")
        if type(pre_nms_topk) is not int or pre_nms_topk < max_detections:
            raise ValueError("pre_nms_topk must be an integer >= max_detections")
    candidate_count = (
        (max(settings["pre_nms_topk"], max_detections) if pre_nms_topk is None else pre_nms_topk)
        if nms_iou else max_detections
    )
    # Voting needs the redundant predictions of a dense head; one-to-one heads have none.
    vote_iou = settings["vote_iou"] if nms_iou else None
    vote_power = settings["vote_power"]
    vote_iou_power = float(settings.get("vote_iou_power", 0.0))
    cluster_prior_alpha = float(settings.get("cluster_prior_alpha", 0.0)) if nms_iou else 0.0
    coef_vote_iou = settings.get("coef_vote_iou", vote_iou) if nms_iou else None
    coef_vote_power = settings.get("coef_vote_power", vote_power)
    direct_logit_thresh = settings.get("direct_logit_thresh", None)
    jaccard_fn_beta = float(settings.get("jaccard_fn_beta", 0.0))
    maskness_power = float(settings.get("maskness_power", 1.0))
    silhouette_bayes_alpha = float(settings.get("silhouette_bayes_alpha", 0.0)) if nms_iou else 0.0
    silhouette_bayes_iou = float(settings.get("silhouette_bayes_iou", 0.85))
    jaccard_mask_nms = settings.get("jaccard_mask_nms", None) if nms_iou else None
    pre_mask_nms_extra = int(settings.get("pre_mask_nms_extra", 20))
    was_training = model.training
    model.eval()
    detector = InferenceModel(model, candidate_count)
    rows = []
    mask_rows = []
    segmentation = bool(model.config.mask_dim)
    linear_masks = getattr(model.config, "mask_type", "linear") != "conditional"
    use_gpu_masks = segmentation and (mask_decoder == "gpu") and (device.type == "cuda") and linear_masks
    mask_rescore = bool(settings["mask_rescore"]) and segmentation
    if mask_rescore and (mask_decoder == "roi" or not linear_masks):
        raise ValueError("Mask rescoring needs mask_decoder 'gpu' or 'torch' and linear masks; use scorer='v1' otherwise")
    use_direct_logit = (direct_logit_thresh is not None) and segmentation and linear_masks and (mask_decoder != "roi")
    use_v3_sil = (silhouette_bayes_alpha > 0.0 or jaccard_mask_nms is not None) and segmentation and linear_masks and (mask_decoder != "roi")
    use_box_ranker = (
        bool(settings.get("box_quality_ranker", False))
        and segmentation
        and (int(getattr(model.config, "num_classes", 0)) == 80)
    )
    nms_cap = (max_detections + pre_mask_nms_extra) if (jaccard_mask_nms is not None and segmentation and linear_masks and mask_decoder != "roi") else max_detections
    processed = 0
    import os
    from concurrent.futures import ThreadPoolExecutor

    num_rle_workers = min(32, max(8, os.cpu_count() or 16))

    def _encode_fortran_batch(arr_f):
        if arr_f.shape[2] == 0:
            return []
        rles = mask_utils.encode(arr_f)
        if isinstance(rles, dict):
            rles = [rles]
        for rle in rles:
            rle["counts"] = rle["counts"].decode("ascii")
        return rles

    rle_box_margin = 1 if use_direct_logit else 4

    def _encode_pinned_slot(slot, dst_nhw, ev, rle_boxes_np):
        try:
            ev.synchronize()
            arr_nhw = dst_nhw.numpy()
            if arr_nhw.shape[0] == 0:
                return []
            return encode_rowmajor_masks_sparse(arr_nhw, rle_boxes_np, margin=rle_box_margin)
        finally:
            if _GLOBAL_PINNED_SLOTS.qsize() < 24:
                _GLOBAL_PINNED_SLOTS.put(slot)

    def _stage_gpu_masks(dec_bool: torch.Tensor):
        if len(dec_bool) == 0:
            return None
        dec_nhw = dec_bool.view(torch.uint8)
        if not dec_nhw.is_contiguous():
            dec_nhw = dec_nhw.contiguous()
        numel = dec_nhw.numel()
        try:
            slot = _GLOBAL_PINNED_SLOTS.get_nowait()
        except _queue.Empty:
            slot = [None]
        buf = slot[0]
        if buf is None or buf.numel() < numel:
            buf = torch.empty(max(numel, 112 * 640 * 480), dtype=torch.uint8, pin_memory=True)
            slot[0] = buf
        dst = buf[:numel].view(dec_nhw.shape)
        dst.copy_(dec_nhw, non_blocking=True)
        ev = torch.cuda.Event()
        ev.record()
        return (slot, dst, ev)

    def _submit_staged_masks(rle_pool_ref, staged, rle_boxes_cpu: torch.Tensor):
        if staged is None:
            return None
        slot, dst, ev = staged
        return rle_pool_ref.submit(_encode_pinned_slot, slot, dst, ev, rle_boxes_cpu.numpy())

    gpu_fast_vote = use_gpu_masks and bool(nms_iou) and (vote_iou is not None or coef_vote_iou is not None)

    try:
        with ThreadPoolExecutor(max_workers=num_rle_workers) as rle_pool:
            for images, targets in loader:
                images = images.to(device, non_blocking=True)
                with torch.autocast(
                    device_type=device.type, dtype=torch.float16, enabled=amp and device.type == "cuda"
                ):
                    result = detector(images)
                if segmentation:
                    if use_gpu_masks:
                        pred_gpu_all = result[0].float()
                        coefficients_gpu = result[1].float()
                        prototypes_gpu = result[2].float()
                        predictions = None if gpu_fast_vote else pred_gpu_all.cpu()
                    else:
                        predictions = result[0].float().cpu()
                        coefficients = result[1].float().cpu()
                        prototypes = result[2].float().cpu()
                else:
                    predictions = result.float().cpu()

                batch_items = []
                rle_futures = []
                if gpu_fast_vote:
                    from torchvision.ops import box_iou
                    from .selection import greedy_mask_nms_np, nms_vote_torch, proto_silhouette_iou_torch

                    for chunk_start in range(0, len(targets), 16):
                        chunk_targets = targets[chunk_start : chunk_start + 16]
                        raw_chunk = []
                        mnms_flat_gpu = []
                        mnms_meta = []

                        for rel_idx, target in enumerate(chunk_targets):
                            batch_index = chunk_start + rel_idx
                            p_all = pred_gpu_all[batch_index]
                            b_nat_all = restore_boxes(p_all[:, :4], target["transform"], target["original_size"])
                            keep_gpu = torch.where(
                                (p_all[:, 4] >= 0.001) & (b_nat_all[:, 2] > b_nat_all[:, 0]) & (b_nat_all[:, 3] > b_nat_all[:, 1])
                            )[0]
                            n_cand = keep_gpu.shape[0]
                            if n_cand == 0:
                                empty6 = p_all[:0]
                                empty4 = b_nat_all[:0]
                                raw_chunk.append((batch_index, empty6, empty4, empty6, empty4, empty4, target, None, None, False))
                                continue

                            pool_rows = p_all[keep_gpu]
                            pool_coef = coefficients_gpu[batch_index, keep_gpu]
                            if cluster_prior_alpha > 0.0:
                                chosen, voted_boxes, voted_coef, voted_scores = nms_vote_torch(
                                    pool_rows[:, :4], pool_rows[:, 4], pool_rows[:, 5], pool_coef,
                                    nms_iou, nms_cap, vote_iou, vote_power,
                                    coef_vote_iou=coef_vote_iou, coef_vote_power=coef_vote_power,
                                    vote_iou_power=vote_iou_power, cluster_prior_alpha=cluster_prior_alpha,
                                    return_scores=True,
                                )
                                cur_scores = voted_scores
                            else:
                                chosen, voted_boxes, voted_coef = nms_vote_torch(
                                    pool_rows[:, :4], pool_rows[:, 4], pool_rows[:, 5], pool_coef,
                                    nms_iou, nms_cap, vote_iou, vote_power,
                                    coef_vote_iou=coef_vote_iou, coef_vote_power=coef_vote_power,
                                    vote_iou_power=vote_iou_power,
                                )
                                cur_scores = pool_rows[chosen, 4]
                            cur_cls = pool_rows[chosen, 5]
                            cur_boxes = voted_boxes
                            sel_coef = voted_coef
                            cur_nat = restore_boxes(cur_boxes, target["transform"], target["original_size"])

                            miou80 = None
                            if use_v3_sil and cur_boxes.shape[0] > 1:
                                miou80 = proto_silhouette_iou_torch(sel_coef, prototypes_gpu[batch_index], cur_boxes, images.shape[-1])
                                if silhouette_bayes_alpha > 0.0:
                                    kiou = box_iou(cur_boxes, cur_boxes)
                                    same_sil = (
                                        (cur_cls[:, None] != cur_cls[None, :])
                                        & (cur_scores[None, :] > cur_scores[:, None])
                                        & (kiou >= silhouette_bayes_iou)
                                        & (miou80 >= silhouette_bayes_iou)
                                    )
                                    dom_p = (cur_scores[None, :] * same_sil.float()).amax(dim=1)
                                    cur_scores = cur_scores * (1.0 - silhouette_bayes_alpha * dom_p).clamp(min=0.05)

                            cur_pred = torch.cat([cur_boxes, cur_scores.unsqueeze(1), cur_cls.unsqueeze(1)], dim=1)
                            box_pred_g, box_nat_g = cur_pred, cur_nat
                            if box_pred_g.shape[0] > max_detections:
                                ord_b = torch.argsort(box_pred_g[:, 4], descending=True)[:max_detections]
                                box_pred_g, box_nat_g = box_pred_g[ord_b], box_nat_g[ord_b]

                            segm_pred_g, segm_nat_g = cur_pred, cur_nat
                            crop_boxes = cur_boxes
                            if mask_crop_pad > 0.0:
                                from .local_masks import expand_roi_boxes

                                crop_boxes = expand_roi_boxes(crop_boxes, mask_crop_pad, images.shape[-1])

                            if use_direct_logit:
                                dec_out = direct_original_masks(
                                    sel_coef,
                                    prototypes_gpu[batch_index],
                                    crop_boxes,
                                    target["transform"],
                                    target["original_size"],
                                    images.shape[-1],
                                    threshold=float(direct_logit_thresh),
                                    return_maskness=mask_rescore,
                                    jaccard_fn_beta=jaccard_fn_beta,
                                    maskness_power=maskness_power,
                                )
                            else:
                                dec_out = original_masks(
                                    sel_coef,
                                    prototypes_gpu[batch_index],
                                    crop_boxes,
                                    target["transform"],
                                    target["original_size"],
                                    images.shape[-1],
                                    return_maskness=mask_rescore,
                                )
                            if mask_rescore:
                                dec_all, q_gpu = dec_out
                                q_gpu = q_gpu.float()
                            else:
                                dec_all, q_gpu = dec_out, None

                            need_mnms = False
                            if jaccard_mask_nms is not None and miou80 is not None and segm_pred_g.shape[0] > 1:
                                rank_g = (segm_pred_g[:, 4] * q_gpu) if q_gpu is not None else segm_pred_g[:, 4]
                                m_cnt = int(segm_pred_g.shape[0])
                                mnms_flat_gpu.append(torch.cat((rank_g, segm_pred_g[:, 5], miou80.reshape(-1)), dim=0))
                                mnms_meta.append((len(raw_chunk), m_cnt))
                                need_mnms = True
                            elif segm_pred_g.shape[0] > max_detections:
                                rank_g = (segm_pred_g[:, 4] * q_gpu) if q_gpu is not None else segm_pred_g[:, 4]
                                ord_m = torch.argsort(rank_g, descending=True)[:max_detections]
                                dec_all = dec_all[ord_m]
                                segm_pred_g, segm_nat_g = segm_pred_g[ord_m], segm_nat_g[ord_m]
                                crop_boxes = crop_boxes[ord_m]
                                if q_gpu is not None:
                                    q_gpu = q_gpu[ord_m]

                            raw_chunk.append(
                                (batch_index, box_pred_g, box_nat_g, segm_pred_g, segm_nat_g, crop_boxes, target, q_gpu, dec_all, need_mnms)
                            )

                        keep_by_slot: dict[int, torch.Tensor] = {}
                        if mnms_flat_gpu:
                            mnms_cpu = torch.cat(mnms_flat_gpu, dim=0).cpu().numpy()
                            keep_np_list = []
                            keep_lens = []
                            m_off = 0
                            for _, m_cnt in mnms_meta:
                                span = m_cnt * (2 + m_cnt)
                                vec = mnms_cpu[m_off : m_off + span]
                                m_off += span
                                keep_m = greedy_mask_nms_np(
                                    vec[:m_cnt],
                                    vec[m_cnt : 2 * m_cnt],
                                    vec[2 * m_cnt :].reshape(m_cnt, m_cnt),
                                    float(jaccard_mask_nms),
                                    max_detections,
                                )
                                keep_np_list.append(keep_m)
                                keep_lens.append(len(keep_m))
                            all_keep_g = torch.from_numpy(np.concatenate(keep_np_list)).to(device, non_blocking=True)
                            k_off = 0
                            for (slot_i, _), k_len in zip(mnms_meta, keep_lens):
                                keep_by_slot[slot_i] = all_keep_g[k_off : k_off + k_len]
                                k_off += k_len

                        gpu_deferred = []
                        staged_rles = []
                        for slot_i, (batch_index, box_pred_g, box_nat_g, segm_pred_g, segm_nat_g, crop_boxes, target, q_gpu, dec_all, need_mnms) in enumerate(raw_chunk):
                            if dec_all is None:
                                staged_rles.append(None)
                                gpu_deferred.append((batch_index, box_pred_g, box_nat_g, segm_pred_g, segm_nat_g, crop_boxes, target, None))
                                continue
                            if need_mnms:
                                keep_m_g = keep_by_slot[slot_i]
                                dec_all = dec_all[keep_m_g]
                                segm_pred_g, segm_nat_g = segm_pred_g[keep_m_g], segm_nat_g[keep_m_g]
                                crop_boxes = crop_boxes[keep_m_g]
                                if q_gpu is not None:
                                    q_gpu = q_gpu[keep_m_g]
                            rle_nat_g = (
                                restore_boxes(crop_boxes, target["transform"], target["original_size"])
                                if mask_crop_pad > 0.0
                                else segm_nat_g
                            )
                            staged_rles.append(_stage_gpu_masks(dec_all))
                            gpu_deferred.append((batch_index, box_pred_g, box_nat_g, segm_pred_g, segm_nat_g, rle_nat_g, target, q_gpu))

                        b_counts = [x[1].shape[0] for x in gpu_deferred]
                        s_counts = [x[3].shape[0] for x in gpu_deferred]
                        tot_b = sum(b_counts)
                        tot_s = sum(s_counts)
                        if tot_b > 0:
                            b_cat = torch.cat([torch.cat([x[1], x[2]], dim=1) for x in gpu_deferred if x[1].shape[0] > 0], dim=0).cpu()
                        else:
                            b_cat = torch.empty((0, 10))
                        if tot_s > 0:
                            s_parts = []
                            for x in gpu_deferred:
                                if x[3].shape[0] > 0:
                                    q_col = x[7].unsqueeze(1) if x[7] is not None else torch.ones((x[3].shape[0], 1), device=device)
                                    s_parts.append(torch.cat([x[3], x[4], q_col, x[5]], dim=1))
                            s_cat = torch.cat(s_parts, dim=0).cpu()
                        else:
                            s_cat = torch.empty((0, 15))

                        b_off = 0
                        s_off = 0
                        for idx_def, ((batch_index, _, _, _, _, _, target, q_gpu), nb, ns) in enumerate(zip(gpu_deferred, b_counts, s_counts)):
                            bp_cpu = b_cat[b_off : b_off + nb, :6]
                            bn_cpu = b_cat[b_off : b_off + nb, 6:10]
                            b_off += nb
                            sp_cpu = s_cat[s_off : s_off + ns, :6]
                            sn_cpu = s_cat[s_off : s_off + ns, 6:10]
                            m_cpu = s_cat[s_off : s_off + ns, 10] if q_gpu is not None else None
                            rn_cpu = s_cat[s_off : s_off + ns, 11:15]
                            s_off += ns
                            rle_futures.append(_submit_staged_masks(rle_pool, staged_rles[idx_def], rn_cpu))
                            batch_items.append((batch_index, bp_cpu, bn_cpu, sp_cpu, sn_cpu, target, None, m_cpu))
                else:
                    for batch_index, (prediction, target) in enumerate(zip(predictions, targets)):
                        boxes = restore_boxes(prediction[:, :4], target["transform"], target["original_size"])
                        keep = torch.where((prediction[:, 4] >= 0.001) & (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1]))[0]
                        voted_boxes = voted_coefficients = voted_scores = None
                        if nms_iou:
                            from .selection import nms_indices, nms_vote_torch

                            if vote_iou is None and coef_vote_iou is None:
                                keep = keep[nms_indices(prediction[keep].numpy(), nms_iou, nms_cap)]
                            elif len(keep):
                                # Vote on the model's device, in letterboxed input coordinates.
                                pool = keep.to(result[0].device) if segmentation else keep.to(result.device)
                                pool_rows = (result[0] if segmentation else result)[batch_index, pool].float()
                                pool_coefficients = result[1][batch_index, pool].float() if segmentation else None
                                if cluster_prior_alpha > 0.0:
                                    chosen, voted_boxes, voted_coefficients, voted_scores = nms_vote_torch(
                                        pool_rows[:, :4], pool_rows[:, 4], pool_rows[:, 5], pool_coefficients,
                                        nms_iou, nms_cap, vote_iou, vote_power,
                                        coef_vote_iou=coef_vote_iou, coef_vote_power=coef_vote_power,
                                        vote_iou_power=vote_iou_power, cluster_prior_alpha=cluster_prior_alpha,
                                        return_scores=True,
                                    )
                                else:
                                    chosen, voted_boxes, voted_coefficients = nms_vote_torch(
                                        pool_rows[:, :4], pool_rows[:, 4], pool_rows[:, 5], pool_coefficients,
                                        nms_iou, nms_cap, vote_iou, vote_power,
                                        coef_vote_iou=coef_vote_iou, coef_vote_power=coef_vote_power,
                                        vote_iou_power=vote_iou_power,
                                    )
                                keep = keep[chosen.cpu()]
                        prediction, boxes = prediction[keep], boxes[keep]
                        if voted_boxes is not None:
                            prediction = prediction.clone()
                            prediction[:, :4] = voted_boxes.cpu()
                            if voted_scores is not None:
                                prediction[:, 4] = voted_scores.cpu()
                            boxes = restore_boxes(prediction[:, :4], target["transform"], target["original_size"])

                        miou80_np = None
                        if use_v3_sil and len(keep) > 1:
                            from torchvision.ops import box_iou
                            from .selection import proto_silhouette_iou_torch

                            if use_gpu_masks:
                                keep_dev = keep.to(device)
                                s_coef_d = coefficients_gpu[batch_index, keep_dev] if voted_coefficients is None else voted_coefficients
                                s_box_d = result[0][batch_index, keep_dev, :4].float() if voted_boxes is None else voted_boxes
                                s_sc_d = result[0][batch_index, keep_dev, 4].float() if voted_scores is None else voted_scores
                                s_cl_d = result[0][batch_index, keep_dev, 5].float()
                                proto_d = prototypes_gpu[batch_index]
                            else:
                                s_coef_d = coefficients[batch_index, keep] if voted_coefficients is None else voted_coefficients.cpu()
                                s_box_d = prediction[:, :4]
                                s_sc_d = prediction[:, 4]
                                s_cl_d = prediction[:, 5]
                                proto_d = prototypes[batch_index]
                            miou80 = proto_silhouette_iou_torch(s_coef_d, proto_d, s_box_d, images.shape[-1])
                            if silhouette_bayes_alpha > 0.0:
                                kiou = box_iou(s_box_d, s_box_d)
                                same_sil = (
                                    (s_cl_d[:, None] != s_cl_d[None, :])
                                    & (s_sc_d[None, :] > s_sc_d[:, None])
                                    & (kiou >= silhouette_bayes_iou)
                                    & (miou80 >= silhouette_bayes_iou)
                                )
                                dom_p = (s_sc_d[None, :] * same_sil.float()).amax(dim=1)
                                damped = s_sc_d * (1.0 - silhouette_bayes_alpha * dom_p).clamp(min=0.05)
                                prediction = prediction.clone()
                                prediction[:, 4] = damped.cpu()
                            if jaccard_mask_nms is not None:
                                miou80_np = miou80.cpu().numpy()

                        box_prediction, box_nat = prediction, boxes
                        if len(box_prediction) > max_detections:
                            ord_b = torch.argsort(box_prediction[:, 4], descending=True)[:max_detections]
                            box_prediction, box_nat = box_prediction[ord_b], box_nat[ord_b]

                        segm_prediction, segm_boxes = prediction, boxes
                        maskness = None
                        if segmentation and use_gpu_masks:
                            if len(keep) > 0:
                                keep_gpu = keep.to(device)
                                sel_coef = coefficients_gpu[batch_index, keep_gpu] if voted_coefficients is None else voted_coefficients
                                sel_boxes = result[0][batch_index, keep_gpu, :4].float() if voted_boxes is None else voted_boxes
                                if mask_crop_pad > 0.0:
                                    from .local_masks import expand_roi_boxes

                                    sel_boxes = expand_roi_boxes(sel_boxes, mask_crop_pad, images.shape[-1])
                                if use_direct_logit:
                                    dec_all = direct_original_masks(
                                        sel_coef,
                                        prototypes_gpu[batch_index],
                                        sel_boxes,
                                        target["transform"],
                                        target["original_size"],
                                        images.shape[-1],
                                        threshold=float(direct_logit_thresh),
                                        return_maskness=mask_rescore,
                                        jaccard_fn_beta=jaccard_fn_beta,
                                        maskness_power=maskness_power,
                                    )
                                    if mask_rescore:
                                        dec_all, q_all = dec_all
                                        maskness = q_all.float().cpu()
                                else:
                                    dec_all = original_masks(
                                        sel_coef,
                                        prototypes_gpu[batch_index],
                                        sel_boxes,
                                        target["transform"],
                                        target["original_size"],
                                        images.shape[-1],
                                        return_maskness=mask_rescore,
                                    )
                                    if mask_rescore:
                                        dec_all, q_all = dec_all
                                        maskness = q_all.float().cpu()
                                if miou80_np is not None and len(segm_prediction) > 1:
                                    from .selection import greedy_mask_nms_np

                                    rank_sc = (segm_prediction[:, 4] * maskness).numpy() if maskness is not None else segm_prediction[:, 4].numpy()
                                    keep_m = greedy_mask_nms_np(rank_sc, segm_prediction[:, 5].numpy(), miou80_np, float(jaccard_mask_nms), max_detections)
                                    keep_m_t = torch.from_numpy(keep_m)
                                    keep_m_dev = keep_m_t.to(device)
                                    dec_all = dec_all[keep_m_dev]
                                    sel_boxes = sel_boxes[keep_m_dev]
                                    segm_prediction, segm_boxes = segm_prediction[keep_m_t], segm_boxes[keep_m_t]
                                    if maskness is not None:
                                        maskness = maskness[keep_m_t]
                                elif len(segm_prediction) > max_detections:
                                    rank_t = (segm_prediction[:, 4] * maskness) if maskness is not None else segm_prediction[:, 4]
                                    ord_m = torch.argsort(rank_t, descending=True)[:max_detections]
                                    ord_m_dev = ord_m.to(device)
                                    dec_all = dec_all[ord_m_dev]
                                    sel_boxes = sel_boxes[ord_m_dev]
                                    segm_prediction, segm_boxes = segm_prediction[ord_m], segm_boxes[ord_m]
                                    if maskness is not None:
                                        maskness = maskness[ord_m]
                                rle_nat_cpu = (
                                    restore_boxes(sel_boxes.cpu(), target["transform"], target["original_size"])
                                    if mask_crop_pad > 0.0
                                    else segm_boxes
                                )
                                rle_futures.append(_submit_staged_masks(rle_pool, _stage_gpu_masks(dec_all), rle_nat_cpu))
                            else:
                                rle_futures.append(None)
                            batch_items.append((batch_index, box_prediction, box_nat, segm_prediction, segm_boxes, target, None, maskness))
                        else:
                            masks = None
                            if segmentation:
                                selected_coefficients = (
                                    coefficients[batch_index, keep] if voted_coefficients is None else voted_coefficients.cpu()
                                )
                                crop_all_cpu = segm_prediction[:, :4]
                            if mask_crop_pad > 0.0:
                                from .local_masks import expand_roi_boxes

                                crop_all_cpu = expand_roi_boxes(crop_all_cpu, mask_crop_pad, images.shape[-1])
                            if use_direct_logit:
                                decoded_all = direct_original_masks(
                                    selected_coefficients,
                                    prototypes[batch_index],
                                    crop_all_cpu,
                                    target["transform"],
                                    target["original_size"],
                                    images.shape[-1],
                                    threshold=float(direct_logit_thresh),
                                    return_maskness=mask_rescore,
                                    jaccard_fn_beta=jaccard_fn_beta,
                                    maskness_power=maskness_power,
                                )
                                if mask_rescore:
                                    decoded_all, q_cpu = decoded_all
                                    maskness = q_cpu.float()
                                if miou80_np is not None and len(segm_prediction) > 1:
                                    from .selection import greedy_mask_nms_np

                                    rank_sc = (segm_prediction[:, 4] * maskness).numpy() if maskness is not None else segm_prediction[:, 4].numpy()
                                    keep_m = greedy_mask_nms_np(rank_sc, segm_prediction[:, 5].numpy(), miou80_np, float(jaccard_mask_nms), max_detections)
                                    keep_m_t = torch.from_numpy(keep_m)
                                    decoded_all = decoded_all[keep_m_t]
                                    crop_all_cpu = crop_all_cpu[keep_m_t]
                                    segm_prediction, segm_boxes = segm_prediction[keep_m_t], segm_boxes[keep_m_t]
                                    if maskness is not None:
                                        maskness = maskness[keep_m_t]
                                rle_nat_cpu = (
                                    restore_boxes(crop_all_cpu, target["transform"], target["original_size"])
                                    if mask_crop_pad > 0.0
                                    else segm_boxes
                                )
                                masks = encode_rowmajor_masks_sparse(
                                    decoded_all.numpy(), rle_nat_cpu.numpy(), margin=rle_box_margin
                                )
                            else:
                                masks = []
                                quality = []
                                for offset in range(0, len(segm_prediction), 16):
                                    crop_boxes_cpu = crop_all_cpu[offset : offset + 16]
                                    arguments = (
                                        selected_coefficients[offset : offset + 16],
                                        prototypes[batch_index],
                                        crop_boxes_cpu,
                                        target["transform"],
                                        target["original_size"],
                                        images.shape[-1],
                                    )
                                    if getattr(model.config, "mask_type", "linear") == "conditional":
                                        from .local_masks import decode_local_masks

                                        decoded = [roi.to_full() for roi in decode_local_masks(
                                            *(x.numpy() for x in arguments[:3]), *arguments[3:],
                                            hidden=model.config.mask_hidden)]
                                    elif mask_decoder == "roi":
                                        from .cpu_masks import decode_roi_masks

                                        decoded = [
                                            roi.to_full()
                                            for roi in decode_roi_masks(
                                                *(x.numpy() for x in arguments[:3]), *arguments[3:]
                                            )
                                        ]
                                    elif mask_rescore:
                                        decoded, chunk_quality = original_masks(*arguments, return_maskness=True)
                                        decoded = decoded.numpy()
                                        quality.append(chunk_quality.float())
                                    else:
                                        decoded = original_masks(*arguments).numpy()
                                    for mask in decoded:
                                        rle = mask_utils.encode(np.asfortranarray(mask.astype(np.uint8)))
                                        rle["counts"] = rle["counts"].decode("ascii")
                                        masks.append(rle)
                                if mask_rescore and quality:
                                    maskness = torch.cat(quality)
                                if miou80_np is not None and len(segm_prediction) > 1:
                                    from .selection import greedy_mask_nms_np

                                    rank_sc = (segm_prediction[:, 4] * maskness).numpy() if maskness is not None else segm_prediction[:, 4].numpy()
                                    keep_m = greedy_mask_nms_np(rank_sc, segm_prediction[:, 5].numpy(), miou80_np, float(jaccard_mask_nms), max_detections)
                                    keep_m_t = torch.from_numpy(keep_m)
                                    masks = [masks[int(k_i)] for k_i in keep_m]
                                    segm_prediction, segm_boxes = segm_prediction[keep_m_t], segm_boxes[keep_m_t]
                                    if maskness is not None:
                                        maskness = maskness[keep_m_t]
                        batch_items.append((batch_index, box_prediction, box_nat, segm_prediction, segm_boxes, target, masks, maskness))

                cat_ids = loader.dataset.category_ids
                for idx_item, (batch_index, box_pred, box_nat, segm_pred, segm_nat, target, masks, maskness) in enumerate(batch_items):
                    if segmentation and use_gpu_masks:
                        fut = rle_futures[idx_item]
                        masks = fut.result() if fut is not None else []
                    img_id = int(target["image_id"])
                    emitted_rles = None
                    emitted_m_scores = None
                    emitted_m_labels = None
                    if segmentation and len(segm_pred):
                        valid_m = (
                            (segm_pred[:, 4] >= 0.001)
                            & (segm_nat[:, 2] > segm_nat[:, 0])
                            & (segm_nat[:, 3] > segm_nat[:, 1])
                        )
                        if valid_m.any():
                            m_idx = torch.where(valid_m)[0].tolist()
                            m_scores_t = (
                                segm_pred[valid_m, 4].double() * maskness[valid_m].double()
                                if maskness is not None
                                else segm_pred[valid_m, 4].double()
                            )
                            m_scores = m_scores_t.tolist()
                            m_labels = segm_pred[valid_m, 5].to(torch.int64).tolist()
                            emitted_rles = [masks[i_m] for i_m in m_idx]
                            emitted_m_scores = m_scores
                            emitted_m_labels = m_labels
                            mask_rows.extend(
                                {
                                    "image_id": img_id,
                                    "category_id": cat_ids[lbl],
                                    "segmentation": rle_item,
                                    "score": sc,
                                }
                                for rle_item, sc, lbl in zip(emitted_rles, m_scores, m_labels)
                            )
                    if len(box_pred):
                        valid_b = (
                            (box_pred[:, 4] >= 0.001)
                            & (box_nat[:, 2] > box_nat[:, 0])
                            & (box_nat[:, 3] > box_nat[:, 1])
                        )
                        if valid_b.any():
                            b_nat_v = box_nat[valid_b]
                            b_coords = b_nat_v.tolist()
                            b_labels_t = box_pred[valid_b, 5].to(torch.int64)
                            b_labels = b_labels_t.tolist()
                            if use_box_ranker:
                                from .selection import calibrate_coco80_box_scores_numpy

                                if emitted_rles:
                                    rles_bytes = [
                                        {
                                            "size": r["segmentation"]["size"] if "segmentation" in r else r["size"],
                                            "counts": (
                                                r["counts"].encode("ascii")
                                                if isinstance(r["counts"], str)
                                                else r["counts"]
                                            ),
                                        }
                                        for r in emitted_rles
                                    ]
                                    m_xywh = np.asarray(mask_utils.toBbox(rles_bytes), dtype=np.float64).reshape(-1, 4)
                                    m_xyxy = m_xywh.copy()
                                    m_xyxy[:, 2:] += m_xyxy[:, :2]
                                    m_areas = np.asarray(mask_utils.area(rles_bytes), dtype=np.float64).reshape(-1)
                                    m_sc_arr = np.asarray(emitted_m_scores, dtype=np.float64)
                                    m_lb_arr = np.asarray(emitted_m_labels, dtype=np.int64)
                                else:
                                    m_xyxy = m_areas = m_sc_arr = m_lb_arr = None
                                orig_sz = target["original_size"]
                                b_scores = calibrate_coco80_box_scores_numpy(
                                    b_nat_v.numpy(),
                                    box_pred[valid_b, 4].numpy(),
                                    b_labels_t.numpy(),
                                    m_xyxy,
                                    m_areas,
                                    m_sc_arr,
                                    m_lb_arr,
                                    (int(orig_sz[0]), int(orig_sz[1])),
                                    return_f64=True,
                                ).tolist()
                            else:
                                b_scores = box_pred[valid_b, 4].tolist()
                            rows.extend(
                                {
                                    "image_id": img_id,
                                    "category_id": cat_ids[lbl],
                                    "bbox": [c[0], c[1], c[2] - c[0], c[3] - c[1]],
                                    "score": sc,
                                }
                                for c, sc, lbl in zip(b_coords, b_scores, b_labels)
                            )
                processed += len(images)
                if progress_callback:
                    progress_callback(processed, len(loader.dataset), "predicting")
        if output:
            output = Path(output)
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(json.dumps(rows))
            if segmentation:
                output.with_name(output.stem + "_masks.json").write_text(json.dumps(mask_rows))
        metrics = {}
        if progress_callback:
            progress_callback(processed, len(loader.dataset), "scoring")
        use_faster = False
        if coco_backend in ("faster", "auto"):
            try:
                from faster_coco_eval import COCO as FasterCOCO, COCOeval_faster

                use_faster = True
            except ImportError:
                if coco_backend == "faster":
                    raise
        names = (
            "AP",
            "AP50",
            "AP75",
            "AP_small",
            "AP_medium",
            "AP_large",
            "AR1",
            "AR10",
            "AR100",
            "AR_small",
            "AR_medium",
            "AR_large",
        )
        with contextlib.redirect_stdout(io.StringIO()):
            if use_faster:
                truth = getattr(loader.dataset, "_faster_coco_truth", None)
                if truth is None:
                    truth = FasterCOCO(str(loader.dataset.annotation_file))
                    loader.dataset._faster_coco_truth = truth
                eval_cls = COCOeval_faster
                coco_cls = FasterCOCO
            else:
                truth = getattr(loader.dataset, "_coco_truth", None)
                if truth is None:
                    truth = COCO(str(loader.dataset.annotation_file))
                    loader.dataset._coco_truth = truth
                truth.dataset.setdefault("info", {})
                truth.dataset.setdefault("licenses", [])
                eval_cls = COCOeval
                coco_cls = COCO
            tasks = [("bbox", rows, "")]
            if segmentation:
                tasks.append(("segm", mask_rows, "mask_"))
            img_ids = [image["id"] for image in loader.dataset.images]

            def _eval_single_task(task_spec):
                task, records, prefix = task_spec
                if records:
                    detections = truth.loadRes(records)
                else:
                    detections = coco_cls()
                    detections.dataset = {
                        "images": truth.dataset["images"],
                        "categories": truth.dataset["categories"],
                        "annotations": [],
                    }
                    detections.createIndex()
                evaluator = eval_cls(truth, detections, task)
                evaluator.params.imgIds = img_ids
                evaluator.evaluate()
                evaluator.accumulate()
                evaluator.summarize()
                return {prefix + name: float(value) for name, value in zip(names, evaluator.stats)}

            if len(tasks) > 1 and use_faster:
                with ThreadPoolExecutor(max_workers=len(tasks)) as eval_pool:
                    for part in eval_pool.map(_eval_single_task, tasks):
                        metrics.update(part)
            else:
                for task_spec in tasks:
                    metrics.update(_eval_single_task(task_spec))
        metrics.update(
            images=len(loader.dataset),
            detections=len(rows),
            scorer_version=0 if mask_crop_pad > 0.0 else settings["version"],
        )
        if mask_crop_pad > 0.0:
            metrics["mask_crop_pad"] = float(mask_crop_pad)
        return metrics
    finally:
        model.train(was_training)

"""Tiered Hardware Acceleration Waterfall, Postprocessing & System Doctor for Sparrow.

Guarantees:
  - Always activates the fastest verified backend available on the current hardware & OS.
  - Falls back cleanly and automatically across every tier without breaking user code:
      NVIDIA Ampere/Ada/Hopper/Blackwell (Linux/WSL + nvcc + triton) -> `cuda-turbo` (Silicon-Turbo v6.5)
      NVIDIA / AMD ROCm static shape                                 -> `cuda-graph` / `rocm-graph`
      NVIDIA / AMD ROCm dynamic / multi-scale                        -> `cuda-eager` / `rocm-eager`
      Apple Silicon (M1/M2/M3/M4 Metal)                              -> `mps-fast`
      x86_64 CPU (AVX2 + F16C + g++/clang++, 80-cls 640px)           -> `cpu-avx2`
      ONNX Runtime (CPU / CoreML / DirectML / CUDA EP)               -> `onnxruntime`
      Universal PyTorch CPU (Windows / macOS / Linux / ARM64)        -> `cpu-pytorch`
"""

from __future__ import annotations

from collections import OrderedDict
import copy
import os
import shutil
import threading
from typing import Any
import warnings

import numpy as np
import torch
from torch import nn
import torchvision

from .data import restore_boxes
from .masks import direct_original_masks, fast_roi_masks, original_masks
from .next_fast_infer import HAS_TRITON, CUDAGraphRunner, upgrade_deployed_next
from .utils import detect_cpu_isa, environment, is_rocm_available, physical_cpu_count, resolve_device

# Native candidates compete again after refinement and NMS. Keep the same
# budget as validation even when the caller requests a short final list.
_CPU_REFINE_MODES = 256
_CPU_PRE_CANDIDATES = 1024

_EXPLICIT_ORT_BACKENDS = frozenset(
    {
        "onnx",
        "onnxruntime",
        "openvino",
        "onnx-openvino",
        "dml",
        "directml",
        "onnx-dml",
        "coreml",
        "onnx-coreml",
        "qnn",
        "qualcomm",
        "onnx-qnn",
        "onnx-cuda",
        "onnx-trt",
    }
)


def _format_cpu_native_tier(isa: dict[str, bool], *, dyn_int8: bool = False) -> str:
    if dyn_int8:
        if isa.get("arm64_dotprod"):
            return "cpu-int8 (C++17 Dynamic-INT8+SDOT SpinPool)"
        if isa.get("arm64"):
            return "cpu-int8 (C++17 Dynamic-INT8+NEON SpinPool)"
        if isa.get("avx512_vnni"):
            return "cpu-int8 (C++17 AVX-512-VNNI Dynamic-INT8 SpinPool)"
        if isa.get("avx512bw"):
            return "cpu-int8 (C++17 AVX-512-BW Dynamic-INT8 SpinPool)"
        if isa.get("avx_vnni"):
            return "cpu-int8 (C++17 AVX-VNNI Dynamic-INT8 SpinPool)"
        return "cpu-int8 (C++17 AVX2 Dynamic-INT8 SpinPool)"
    if isa.get("arm64"):
        return "cpu-neon (C++17 FP32+NEON SpinPool)"
    if isa.get("avx512f"):
        return "cpu-avx2 (C++17 AVX-512+FMA SpinPool)"
    return "cpu-avx2 (C++17 FP32+AVX2 SpinPool)"


def align_imgsz(imgsz: int | tuple[int, int] | list[int], stride: int = 32) -> int | tuple[int, int]:
    """Round input size (int or `(H, W)` tuple) up to the nearest valid BiFPN stride multiple (min 64px)."""
    s = max(1, int(stride))
    if isinstance(imgsz, (tuple, list)):
        if len(imgsz) != 2:
            raise ValueError(f"Expected 2 elements (H, W) for imgsz, got {imgsz!r}")
        return (int(align_imgsz(int(imgsz[0]), s)), int(align_imgsz(int(imgsz[1]), s)))
    val = int(imgsz)
    if val <= 64:
        return 64
    return ((val + s - 1) // s) * s


def decode_raw_output(
    out: dict[str, Any],
    *,
    conf_thres: float = 0.25,
    iou_thres: float = 0.50,
    max_det: int = 100,
    sil_alpha: float = 0.0,
) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]]:
    """Decode raw `{'one': {'boxes', 'logits', 'coefficients'}, 'prototypes'}` batch into per-image tuples.

    Returns list of `(boxes_xyxy [K, 4], scores [K], labels [K], mask_coefs_or_none [K, M])` in letterbox coordinates.
    """
    if "detections" in out:
        # E2E Turbo path: detections [B, M, 6] = (x1, y1, x2, y2, score, cls)
        dets = out["detections"]
        b_sz = int(dets.shape[0])
        results = []
        for b in range(b_sz):
            d = dets[b]
            keep = d[:, 4] >= conf_thres
            d = d[keep][:max_det]
            results.append((d[:, :4].float(), d[:, 4].float(), d[:, 5].long(), None))
        return results

    one = out["one"] if isinstance(out, dict) and "one" in out else out
    boxes_b: torch.Tensor = one["boxes"]        # [B, A, 4]
    logits_b: torch.Tensor = one["logits"]      # [B, A, C]
    coefs_b: torch.Tensor | None = one.get("coefficients")

    b_sz, _, num_classes = logits_b.shape
    batch_results: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]] = []

    for b in range(b_sz):
        logits = logits_b[b].float()
        boxes = boxes_b[b].float()
        coefs = coefs_b[b].float() if coefs_b is not None else None

        scores_all = torch.sigmoid(logits)
        if sil_alpha > 0.0 and num_classes > 1:
            sil_prob = 1.0 - torch.prod(1.0 - scores_all, dim=-1, keepdim=True)
            scores_all = (scores_all ** (1.0 - sil_alpha)) * (sil_prob ** sil_alpha)

        # Multi-label candidate expansion for high-recall evaluation when conf_thres <= 0.01, else top-1 fast path
        if conf_thres <= 0.01 and num_classes > 1:
            anch_idx, cls_idx = torch.nonzero(scores_all >= conf_thres, as_tuple=True)
            c_scores = scores_all[anch_idx, cls_idx]
            if c_scores.numel() > 2000:
                topk_v, topk_i = c_scores.topk(2000)
                anch_idx, cls_idx, c_scores = anch_idx[topk_i], cls_idx[topk_i], topk_v
            c_boxes = boxes[anch_idx]
            c_coefs = coefs[anch_idx] if coefs is not None else None
        else:
            max_s, best_c = scores_all.max(dim=-1)
            anch_idx = torch.nonzero(max_s >= min(conf_thres, 0.05), as_tuple=False).squeeze(-1)
            c_scores = max_s[anch_idx]
            cls_idx = best_c[anch_idx]
            if c_scores.numel() > 1500:
                topk_v, topk_i = c_scores.topk(1500)
                anch_idx, cls_idx, c_scores = anch_idx[topk_i], cls_idx[topk_i], topk_v
            c_boxes = boxes[anch_idx]
            c_coefs = coefs[anch_idx] if coefs is not None else None

        keep = torchvision.ops.batched_nms(c_boxes, c_scores, cls_idx, float(iou_thres))
        if conf_thres > 0.01:
            keep = keep[c_scores[keep] >= conf_thres]
        keep = keep[:max_det]
        k_boxes = c_boxes[keep]
        k_scores = c_scores[keep]
        k_cls = cls_idx[keep]
        k_coefs = c_coefs[keep] if c_coefs is not None else None

        # A vote at confidence 0.001 can weigh as little as 1e-18.
        if len(keep) > 0 and len(c_boxes) > 1:
            same_c = k_cls[:, None] == cls_idx[None, :]
            ix1 = torch.maximum(k_boxes[:, None, 0], c_boxes[None, :, 0])
            iy1 = torch.maximum(k_boxes[:, None, 1], c_boxes[None, :, 1])
            ix2 = torch.minimum(k_boxes[:, None, 2], c_boxes[None, :, 2])
            iy2 = torch.minimum(k_boxes[:, None, 3], c_boxes[None, :, 3])
            inter = (ix2 - ix1).clamp(min=0.0) * (iy2 - iy1).clamp(min=0.0)
            area_k = ((k_boxes[:, 2] - k_boxes[:, 0]).clamp(min=0.0) * (k_boxes[:, 3] - k_boxes[:, 1]).clamp(min=0.0))[:, None]
            area_c = ((c_boxes[:, 2] - c_boxes[:, 0]).clamp(min=0.0) * (c_boxes[:, 3] - c_boxes[:, 1]).clamp(min=0.0))[None, :]
            ious = inter / (area_k + area_c - inter).clamp(min=1e-6)
            bw = torch.where(same_c & (ious >= 0.65), (c_scores[None, :] ** 4) * (ious ** 4), 0.0)
            bw_sum = bw.sum(dim=1, keepdim=True)
            k_boxes = torch.where(bw_sum > 0.0, (bw @ c_boxes) / bw_sum.clamp(min=1e-30), k_boxes)
            if k_coefs is not None and c_coefs is not None:
                cw = torch.where(same_c & (ious >= 0.75), c_scores[None, :] ** 6, 0.0)
                cw_sum = cw.sum(dim=1, keepdim=True)
                k_coefs = torch.where(cw_sum > 0.0, (cw @ c_coefs) / cw_sum.clamp(min=1e-30), k_coefs)

        batch_results.append((k_boxes, k_scores, k_cls, k_coefs))
    return batch_results


def _high_recall_masks(
    raw, transforms, sizes, input_hw, conf, iou, max_det, return_mask_scores=False, *,
    calibrate_boxes=False, compact_masks=False,
):
    """Rank the same compact instances for low-threshold prediction and validation.

    Unlike the reference evaluator, the prediction API needs each mask to stay
    aligned with its own box, class and score after duplicate suppression.
    """
    from .coco_eval import InferenceModel, scorer_settings
    from .results import Masks
    from .selection import (
        calibrate_coco80_box_scores_numpy,
        greedy_mask_nms_np,
        nms_vote_torch,
        roi_masks_tight_bboxes_and_areas,
        silhouette_scores,
    )

    settings = scorer_settings("v4")
    budget = max(settings["pre_nms_topk"], max_det)
    rows, coefficients, prototypes = InferenceModel.select(raw, budget, iou)
    results = []
    for i, (transform, size) in enumerate(zip(transforms, sizes)):
        pool = rows[i].float()
        clipped = restore_boxes(pool[:, :4], transform, size)
        valid = (pool[:, 4] >= conf) & (clipped[:, 2] > clipped[:, 0]) & (clipped[:, 3] > clipped[:, 1])
        indices = torch.where(valid)[0]
        if not len(indices):
            empty = np.empty(0, np.float32)
            result = (np.empty((0, 4), np.float32), empty, np.empty(0, np.int64))
            results.append((*result, np.empty((0, size[1], size[0]), bool), empty) if return_mask_scores else (*result, []))
            continue
        pool = pool[indices]
        kept, boxes, coefs, scores = nms_vote_torch(
            pool[:, :4], pool[:, 4], pool[:, 5], coefficients[i, indices],
            iou, max_det + settings["pre_mask_nms_extra"],
            settings["vote_iou"], settings["vote_power"],
            vote_iou_power=settings["vote_iou_power"], cluster_prior_alpha=settings["cluster_prior_alpha"],
            coef_vote_iou=settings["coef_vote_iou"], coef_vote_power=settings["coef_vote_power"], return_scores=True,
        )
        classes = pool[kept, 5].long()
        scores, overlap = silhouette_scores(
            boxes, scores, classes, coefs, prototypes[i], input_hw,
            settings["silhouette_bayes_alpha"], settings["silhouette_bayes_iou"],
        )
        native = restore_boxes(boxes, transform, size).cpu().numpy()
        crops, stats = fast_roi_masks(
            coefs, prototypes[i], boxes, transform, size, input_hw,
            threshold=settings["direct_logit_thresh"], native_boxes=native, return_stats=True,
        )
        inside, total, area = stats.unbind(1)
        denom = area + settings["jaccard_fn_beta"] * (total - inside).clamp(min=0.0)
        quality = (inside / denom.clamp(min=1.0)).pow(settings["maskness_power"])
        mask_scores = (scores * quality).cpu().numpy()
        labels = classes.cpu().numpy()
        scores_np = scores.cpu().numpy()
        # A weak or duplicate silhouette should not displace a good detection.
        # Keep a single set of rows and suppress only the duplicate mask scores.
        keep = np.argsort(-scores_np, kind="stable")[:max_det]
        if calibrate_boxes:
            xyxy, areas = roi_masks_tight_bboxes_and_areas([crops[j] for j in keep])
            scores_np[keep] = calibrate_coco80_box_scores_numpy(
                native[keep], scores_np[keep], labels[keep], xyxy, areas, mask_scores[keep], labels[keep], size
            )
        keep = keep[scores_np[keep] >= conf]
        keep = keep[np.argsort(-scores_np[keep], kind="stable")]
        unique = greedy_mask_nms_np(
            mask_scores[keep], labels[keep], overlap.cpu().numpy()[np.ix_(keep, keep)],
            settings["jaccard_mask_nms"], max_det,
        )
        duplicate = np.ones(len(keep), dtype=bool)
        duplicate[unique] = False
        mask_scores[keep[duplicate]] = 0.0
        result = (native[keep], scores_np[keep], labels[keep])
        crops = [crops[j] for j in keep]
        if return_mask_scores:
            masks = crops if compact_masks else Masks(crops, (size[1], size[0])).data
            results.append((*result, masks, mask_scores[keep]))
        else:
            for crop, score in zip(crops, mask_scores[keep]):
                crop.score = float(score)
            results.append((*result, crops))
    return results


def _use_high_recall_masks(raw, conf, iou, want_masks, sil_alpha):
    return (
        want_masks and conf <= 0.01 and 0 < iou < 1 and sil_alpha == 0.0
        and "one" in raw and raw["one"].get("coefficients") is not None and raw.get("prototypes") is not None
    )


class AdaptiveInferenceEngine:
    """Self-verifying hardware waterfall wrapper for deployed `Sparrow` models."""

    def __init__(
        self,
        source_model: nn.Module,
        *,
        device: str | torch.device = "auto",
        backend: str = "auto",
        fp16: bool = True,
        default_size: int = 640,
    ):
        self.device = resolve_device(device)
        self.requested_backend = backend.strip().lower()
        self.fp16 = bool(fp16 and self.device.type in ("cuda", "mps"))
        self.default_size = int(default_size)
        self._calibrate_boxes = False

        # 1. Produce clean algebraically folded Deployed model on CPU first (100% MPS/ROCm/CUDA safe)
        if not hasattr(source_model, "_deploy_inv_std"):
            m_cpu = copy.deepcopy(source_model).to(device="cpu", dtype=torch.float32).eval()
            if hasattr(m_cpu, "canonicalize_scaffolds"):
                m_cpu.canonicalize_scaffolds()
            self.raw_deployed_cpu = m_cpu.deploy(default_size=self.default_size).eval()
        else:
            self.raw_deployed_cpu = copy.deepcopy(source_model).to(device="cpu", dtype=torch.float32).eval()

        # 2. Build FastDeployed PyTorch/Triton model on target device (sm_80+ for Triton GEMMs; pure cuDNN/CUDAGraph on Turing sm_75)
        cc_maj = (
            torch.cuda.get_device_capability(self.device)[0]
            if (self.device.type == "cuda" and not is_rocm_available())
            else 0
        )
        self._cuda_cc_maj = cc_maj
        self._cuda_resize = HAS_TRITON and cc_maj >= 8 and self.requested_backend in (
            "auto", "cuda-triton-graph", "cuda-turbo", "turbo"
        )
        use_triton_fast = (
            self.device.type != "cuda"
            or (HAS_TRITON and cc_maj >= 8 and self.requested_backend not in ("cuda-graph", "pytorch", "eager"))
        )
        self.fallback_reason: str | None = None
        if use_triton_fast:
            try:
                fast_mod = upgrade_deployed_next(copy.deepcopy(self.raw_deployed_cpu), fuse_dense_head=True)
            except Exception as exc:
                self._record_fallback("Optimized graph", exc)
                fast_mod = copy.deepcopy(self.raw_deployed_cpu)
        else:
            fast_mod = copy.deepcopy(self.raw_deployed_cpu)
        if self.device.type == "cuda":
            fast_mod = fast_mod.to(self.device)
            if self.fp16:
                fast_mod = fast_mod.to(dtype=torch.float16, memory_format=torch.channels_last)
        elif self.device.type == "mps":
            fast_mod = fast_mod.to(self.device)
            if self.fp16:
                try:
                    test_m = copy.deepcopy(fast_mod).half()
                    with torch.inference_mode():
                        _ = test_m(torch.zeros((1, 3, 128, 128), device=self.device, dtype=torch.float16))
                    fast_mod = test_m
                except Exception as exc:
                    self._record_fallback("MPS FP16", exc)
                    self.fp16 = False
        self.fast_model = fast_mod.eval()

        # Bounded LRU caches keyed by `(batch_size, h, w)` or `(h, w)` so dynamic `rect=True` shapes never leak RAM
        self.max_shape_cache: int = 8
        self._engine_lock = threading.RLock()
        self._turbo_runners: OrderedDict[tuple[int, int], Any] = OrderedDict()
        self._graph_runners: OrderedDict[tuple[int, int, int], CUDAGraphRunner] = OrderedDict()
        self._ort_engines: OrderedDict[tuple[int, int, bool], Any] = OrderedDict()
        self._cpu_float_engines: OrderedDict[tuple[int, int], Any] = OrderedDict()
        self._cpu_dyn_int8_engines: OrderedDict[tuple[int, int], Any] = OrderedDict()
        self._ref_eval_model: nn.Module | None = None
        self._cpu_float_failed = False
        self._cpu_dyn_int8_failed = False
        self._ort_failed = False
        self._turbo_failed = False
        self._graph_failed = False
        cfg_obj = getattr(self.raw_deployed_cpu, "config", None)
        self.num_classes: int = int(getattr(cfg_obj, "num_classes", 0)) if cfg_obj is not None else 0
        self.default_val_iou: float = (
            0.65
            if self.requested_backend in _EXPLICIT_ORT_BACKENDS
            else float(getattr(cfg_obj, "nms_iou", 0.60) or 0.60)
        )
        self.active_tier = self._probe_initial_tier()

    def _record_fallback(self, tier: str, reason: Exception | str) -> None:
        """Report unavailable acceleration without logging on every frame."""
        detail = str(reason).splitlines()[0][:240] if str(reason) else type(reason).__name__
        message = f"{tier} unavailable ({detail})"
        if self.fallback_reason is None:
            self.fallback_reason = message
        if self.requested_backend != "auto":
            warnings.warn(f"{message}. Trying the next backend.", RuntimeWarning, stacklevel=3)

    def _cache_get(self, cache: OrderedDict, key: Any) -> Any | None:
        if key in cache:
            cache.move_to_end(key)
            return cache[key]
        return None

    def _cache_put(self, cache: OrderedDict, key: Any, val: Any) -> Any:
        cache[key] = val
        cache.move_to_end(key)
        cap = max(1, int(self.max_shape_cache))
        while len(cache) > cap:
            cache.popitem(last=False)
        return val

    def _is_turbo_eligible(self, b: int, sz: int) -> bool:
        if self._turbo_failed or self.device.type != "cuda" or is_rocm_available():
            return False
        if self.requested_backend not in ("auto", "turbo", "cuda-turbo"):
            return False
        if not self.fp16 or sz != 640 or b not in (1, 2, 4, 8, 16, 32):
            return False
        cfg = getattr(self.raw_deployed_cpu, "config", None)
        if cfg is None:
            return False
        has_post_geom = getattr(self.raw_deployed_cpu.head, "post_coef_geom", None) is not None
        has_solver = getattr(self.raw_deployed_cpu.head, "proto_solver", None) is not None
        if int(getattr(cfg, "mask_dim", 32)) != 32 or (has_post_geom and has_solver):
            return False
        if (
            int(getattr(cfg, "vernier_align", 0)) > 64
            or int(getattr(cfg, "box_proto_coef", 0)) > 64
            or int(getattr(cfg, "vernier_edge_dim", 24)) > 24
            or int(getattr(cfg, "vernier_proto_dim", 8)) > 8
            or int(getattr(cfg, "vernier_geo_dim", 12)) > 12
            or int(getattr(cfg, "proto_depth", 2)) > 3
        ):
            return False
        return True

    def _get_turbo_runner(self, b: int, sz: int) -> Any | None:
        key = (b, sz)
        cached = self._cache_get(self._turbo_runners, key)
        if cached is not None:
            self.active_tier = "cuda-turbo (Silicon-Turbo v6.5 CUDAGraph)"
            return cached
        if not self._is_turbo_eligible(b, sz):
            return None
        try:
            from .cuda_turbo_v6 import TurboGraphRunner, TurboSparrowModel, load_cuda_turbo_v6

            dev_idx = self.device.index if self.device.index is not None else 0
            if load_cuda_turbo_v6(dev_idx) is None:
                self._turbo_failed = True
                self._record_fallback("CUDA Turbo", "native CUDA extension could not be loaded")
                return None
            t_mod = TurboSparrowModel(copy.deepcopy(self.fast_model), img_size=sz)
            runner = TurboGraphRunner(t_mod, batch_size=b, decode_e2e_masks=False)
            self._cache_put(self._turbo_runners, key, runner)
            self.active_tier = "cuda-turbo (Silicon-Turbo v6.5 CUDAGraph)"
            return runner
        except Exception as exc:
            self._turbo_error = repr(exc)
            self._turbo_failed = True
            self._record_fallback("CUDA Turbo", exc)
            return None

    def _get_graph_runner(self, b: int, shape: int | tuple[int, int]) -> CUDAGraphRunner | None:
        if self._graph_failed or self.device.type != "cuda":
            return None
        if self.requested_backend in ("pytorch", "eager", "cpu-pytorch"):
            return None
        h, w = (int(shape), int(shape)) if isinstance(shape, int) else (int(shape[0]), int(shape[1]))
        if b not in (1, 2, 4, 8, 16, 32) or h % 32 != 0 or w % 32 != 0:
            return None
        key = (b, h, w)
        tag = (
            "rocm-graph"
            if is_rocm_available()
            else ("cuda-triton-graph" if (HAS_TRITON and getattr(self, "_cuda_cc_maj", 0) >= 8) else "cuda-graph")
        )
        cached = self._cache_get(self._graph_runners, key)
        if cached is not None:
            self.active_tier = tag
            return cached
        try:
            runner = CUDAGraphRunner(
                self.fast_model,
                batch_size=b,
                img_size=(h, w),
                fp16=self.fp16,
                channels_last=self.fp16,
                native_fp16=self.fp16,
                pin_l2=not is_rocm_available(),
            )
            self._cache_put(self._graph_runners, key, runner)
            self.active_tier = tag
            return runner
        except Exception as exc:
            self._graph_failed = True
            self._record_fallback(tag, exc)
            return None

    @staticmethod
    def _is_cpu_native_arch_supported(cfg: Any, head: Any) -> bool:
        if cfg is None or int(cfg.num_classes) < 1 or int(cfg.mask_dim) != 32:
            return False
        st_ch = int(getattr(cfg, "stem_channels", 24))
        if not (8 <= st_ch <= 64 and (st_ch % 8 == 0)):
            return False
        if any(int(c) < 16 or (int(c) % 16 != 0) for c in cfg.channels):
            return False
        if int(cfg.neck) < 32 or (int(cfg.neck) % 16 != 0):
            return False
        if int(cfg.proto_hidden) < 16 or (int(cfg.proto_hidden) % 16 != 0):
            return False
        adim = int(cfg.attention_dim)
        aheads = int(cfg.attention_heads)
        if adim < 32 or aheads < 1 or (adim % 32 != 0) or (adim // aheads != 32):
            return False
        if not (8 <= int(cfg.head_dim) <= 256 and 8 <= int(cfg.coef_hidden) <= 256 and (int(cfg.coef_hidden) % 8 == 0)):
            return False
        if (
            int(getattr(cfg, "vernier_proto_dim", 8)) != 8
            or int(getattr(cfg, "vernier_geo_dim", 12)) != 12
            or int(getattr(cfg, "vernier_edge_dim", 24)) != 24
            or int(getattr(cfg, "vernier_align", 48)) > 256
            or int(getattr(cfg, "box_proto_coef", 64)) > 256
        ):
            return False
        has_post_geom = getattr(head, "post_coef_geom", None) is not None
        has_solver = getattr(head, "proto_solver", None) is not None
        return not (has_post_geom and has_solver)

    def _get_cpu_float_engine(self, in_hw: tuple[int, int] = (640, 640)) -> Any | None:
        h, w = int(in_hw[0]), int(in_hw[1])
        use_dyn_i8 = self.requested_backend in ("cpu-int8", "int8")
        if self.device.type != "cpu":
            return None
        if use_dyn_i8 and self._cpu_dyn_int8_failed:
            return None
        if (not use_dyn_i8) and self._cpu_float_failed:
            return None
        if self.requested_backend not in ("auto", "cpu-avx2", "cpu-neon", "cpu-int8", "int8", "cpu-fast"):
            return None
        if not (64 <= h <= 2048 and 64 <= w <= 2048 and (h % 32 == 0) and (w % 32 == 0)):
            return None
        cfg = getattr(self.raw_deployed_cpu, "config", None)
        if not self._is_cpu_native_arch_supported(cfg, self.raw_deployed_cpu.head):
            return None
        key = (h, w)
        cache = self._cpu_dyn_int8_engines if use_dyn_i8 else self._cpu_float_engines
        cached = self._cache_get(cache, key)
        if cached is not None:
            self.active_tier = self._native_cpu_tier
            return cached
        try:
            from .cpu_int8_engine import SparrowCpuDynamicInt8Engine, SparrowCpuFloatEngine

            n_th = physical_cpu_count(16)
            first_compile = len(cache) == 0
            eng_cls = SparrowCpuDynamicInt8Engine if use_dyn_i8 else SparrowCpuFloatEngine
            eng = eng_cls(self.raw_deployed_cpu, n_threads=n_th, in_hw=key)
            if first_compile:
                _ = eng.infer_u8_canvas(np.zeros((h, w, 3), dtype=np.uint8), confidence=0.5, decode_masks=False)
            self._native_cpu_tier = _format_cpu_native_tier(detect_cpu_isa(), dyn_int8=use_dyn_i8)
            self._cache_put(cache, key, eng)
            self.active_tier = self._native_cpu_tier
            return eng
        except Exception as exc:
            if use_dyn_i8:
                self._cpu_dyn_int8_failed = True
            else:
                self._cpu_float_failed = True
            self._record_fallback("Native CPU", exc)
            return None

    def get_reference_eval_model(self) -> tuple[nn.Module, torch.device, bool]:
        """Return `(deployed_model, device, use_amp)` for exact `Scorer-v4` reference validation."""
        with self._engine_lock:
            if self.device.type == "cpu":
                return self.raw_deployed_cpu, self.device, False
            if self._ref_eval_model is None:
                self._ref_eval_model = copy.deepcopy(self.raw_deployed_cpu).to(device=self.device, dtype=torch.float32).eval()
            return self._ref_eval_model, self.device, bool(self.fp16 and self.device.type == "cuda")

    def _get_ort_engine(self, sz: int | tuple[int, int] = 640, *, high_recall: bool = False) -> Any | None:
        if self._ort_failed:
            return None
        explicit_ort = self.requested_backend in _EXPLICIT_ORT_BACKENDS
        if not explicit_ort and not (self.device.type == "cpu" and self.requested_backend == "auto"):
            return None
        in_h, in_w = (int(sz), int(sz)) if isinstance(sz, int) else (int(sz[0]), int(sz[1]))
        key = (in_h, in_w, bool(high_recall))
        cached = self._cache_get(self._ort_engines, key)
        if cached is not None:
            self.active_tier = cached.active_tier
            return cached
        try:
            import inspect
            import io
            from .onnx_hyper_export import SparrowHyperOnnxModel
            from .onnx_runtime import OnnxInferenceBackend

            ort_max_det = 640 if high_recall else 100
            wrapper = SparrowHyperOnnxModel(self.raw_deployed_cpu, size=(in_h, in_w), max_detections=ort_max_det).eval()
            buf = io.BytesIO()
            dummy = torch.zeros((1, 3, in_h, in_w), dtype=torch.float32)
            onnx_kw: dict[str, Any] = {
                "opset_version": 17,
                "input_names": ["images"],
                "output_names": ["detections", "coefficients", "prototypes"],
                "do_constant_folding": True,
            }
            if "dynamo" in inspect.signature(torch.onnx.export).parameters:
                onnx_kw["dynamo"] = False
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=torch.jit.TracerWarning)
                torch.onnx.export(wrapper, dummy, buf, **onnx_kw)
            ort_eng = OnnxInferenceBackend(
                buf.getvalue(),
                device_type=self.device.type,
                device_id=self.device.index,
                backend=self.requested_backend,
                imgsz=(in_h, in_w),
                num_classes=self.num_classes,
            )
            self._cache_put(self._ort_engines, key, ort_eng)
            self.active_tier = ort_eng.active_tier
            if ort_eng.fallback_reason:
                self.fallback_reason = ort_eng.fallback_reason
            return ort_eng
        except Exception as exc:
            self._ort_failed = True
            self._record_fallback("ONNX Runtime", exc)
            return None

    def _probe_initial_tier(self) -> str:
        if self.requested_backend in _EXPLICIT_ORT_BACKENDS:
            return f"onnxruntime ({self.requested_backend})"
        if self.device.type == "cuda":
            if is_rocm_available():
                return "rocm-graph" if self.requested_backend == "auto" else f"rocm-{self.requested_backend}"
            cc_maj = torch.cuda.get_device_capability(self.device)[0]
            if self._is_turbo_eligible(1, self.default_size):
                from .cuda_hyper_tail import _find_nvcc

                if HAS_TRITON and _find_nvcc() is not None and os.name != "nt" and cc_maj >= 8:
                    return "cuda-turbo (Silicon-Turbo v6.5)"
            return "cuda-triton-graph" if (HAS_TRITON and cc_maj >= 8) else "cuda-graph"
        if self.device.type == "mps":
            return "mps-fast (Apple Metal)"
        from .cpu_int8_engine import find_native_cxx

        isa = detect_cpu_isa()
        cxx = find_native_cxx()
        cfg = getattr(self.raw_deployed_cpu, "config", None)
        is_native_cpu_shape = self._is_cpu_native_arch_supported(cfg, self.raw_deployed_cpu.head)
        if cxx and is_native_cpu_shape and self.requested_backend in ("auto", "cpu-avx2", "cpu-neon", "cpu-int8", "int8", "cpu-fast"):
            if isa.get("arm64") or isa.get("avx512f") or isa.get("avx2"):
                return _format_cpu_native_tier(isa, dyn_int8=self.requested_backend in ("cpu-int8", "int8"))
        try:
            import onnx  # noqa: F401
            import onnxruntime as ort

            avail = ort.get_available_providers()
            if "OpenVINOExecutionProvider" in avail:
                ep = "OpenVINOExecutionProvider"
            elif "QNNExecutionProvider" in avail:
                ep = "QNNExecutionProvider"
            else:
                ep = "CPUExecutionProvider"
            return f"onnxruntime ({ep})"
        except Exception:
            return "cpu-pytorch"

    @torch.inference_mode()
    def forward_tensor(self, x: torch.Tensor, *, allow_graph: bool = True, _clone_static: bool = True) -> dict[str, Any]:
        """Execute forward pass on `[B, 3, H, W]` RGB `[0, 1]` tensor using the highest compatible tier."""
        with self._engine_lock:
            b, _, h, w = x.shape
            if self.requested_backend in _EXPLICIT_ORT_BACKENDS and (h % 32 == 0) and (w % 32 == 0):
                ort_eng = self._get_ort_engine((h, w))
                if ort_eng is not None:
                    dets_np, _, protos_np = ort_eng.run_numpy(x.detach().cpu().numpy())
                    return {
                        "detections": torch.from_numpy(dets_np),
                        "prototypes": torch.from_numpy(protos_np) if protos_np is not None else None,
                    }
            if self.device.type == "cuda":
                if allow_graph and (h % 32 == 0) and (w % 32 == 0):
                    if h == w:
                        turbo = self._get_turbo_runner(b, h)
                        if turbo is not None:
                            out = turbo(x)
                            if _clone_static and isinstance(out, dict):
                                return {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in out.items()}
                            return out
                    gr = self._get_graph_runner(b, (h, w))
                    if gr is not None:
                        out = gr(x)
                        if _clone_static and isinstance(out, dict):
                            return {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in out.items()}
                        return out
                dtype = torch.float16 if self.fp16 else torch.float32
                if x.device != self.device or x.dtype != dtype:
                    x_dev = x.to(device=self.device, dtype=dtype, non_blocking=x.is_cuda or x.is_pinned())
                else:
                    x_dev = x
                if self.fp16 and not x_dev.is_contiguous(memory_format=torch.channels_last):
                    x_dev = x_dev.contiguous(memory_format=torch.channels_last)
                self.active_tier = "rocm-eager" if is_rocm_available() else "cuda-eager"
                if self.fp16:
                    with torch.autocast("cuda", dtype=torch.float16):
                        return self.fast_model(x_dev)
                return self.fast_model(x_dev)

            if self.device.type == "mps":
                dtype = torch.float16 if self.fp16 else torch.float32
                x_dev = x if (x.device == self.device and x.dtype == dtype) else x.to(device=self.device, dtype=dtype)
                self.active_tier = "mps-fast (Apple Metal)"
                return self.fast_model(x_dev)

            if allow_graph and b == 1 and 64 <= h <= 2048 and 64 <= w <= 2048 and (h % 32 == 0) and (w % 32 == 0):
                cpu_eng = self._get_cpu_float_engine((h, w))
                if cpu_eng is not None:
                    dets_np, _ = cpu_eng(
                        x, confidence=0.001, max_modes=_CPU_REFINE_MODES,
                        pre_cand_cap=_CPU_PRE_CANDIDATES, decode_masks=False,
                    )
                    pad_d = np.zeros((1, max(1, len(dets_np)), 6), dtype=np.float32)
                    if len(dets_np) > 0:
                        pad_d[0] = dets_np
                    protos_t: torch.Tensor | None = None
                    try:
                        protos_chw = np.ascontiguousarray(cpu_eng.debug_get_protos_nhwc().transpose(2, 0, 1)[None])
                        protos_t = torch.from_numpy(protos_chw)
                    except Exception:
                        protos_t = None
                    return {"detections": torch.from_numpy(pad_d), "prototypes": protos_t}
            if allow_graph and (h % 32 == 0) and (w % 32 == 0):
                ort_eng = self._get_ort_engine((h, w), high_recall=True)
                if ort_eng is not None:
                    dets_np, _, protos_np = ort_eng.run_numpy(x.detach().cpu().numpy())
                    return {
                        "detections": torch.from_numpy(dets_np),
                        "prototypes": torch.from_numpy(protos_np) if protos_np is not None else None,
                    }

            x_cpu = x if (x.device.type == "cpu" and x.dtype == torch.float32) else x.to(device="cpu", dtype=torch.float32)
            self.active_tier = "cpu-pytorch"
            return self.fast_model(x_cpu)

    def can_infer_cpu_u8(self, in_hw: tuple[int, int]) -> bool:
        """Return True if the bare-metal C++ uint8-canvas CPU path is active for `in_hw`."""
        with self._engine_lock:
            return self._get_cpu_float_engine(in_hw) is not None

    @torch.inference_mode()
    def infer_single_u8_canvas(
        self,
        canvas_hwc_u8: np.ndarray,
        transform: tuple[float, float, float, float],
        orig_wh: tuple[int, int],
        *,
        is_bgr: bool = True,
        conf: float = 0.25,
        iou: float = 0.50,
        max_det: int = 100,
        want_masks: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[Any] | None]:
        """Run native C++ inference directly on a letterboxed HWC uint8 canvas."""
        with self._engine_lock:
            in_h, in_w = int(canvas_hwc_u8.shape[0]), int(canvas_hwc_u8.shape[1])
            cpu_eng = self._get_cpu_float_engine((in_h, in_w))
            if cpu_eng is None:
                raise RuntimeError(f"Native CPU uint8 path unavailable for shape {(in_h, in_w)}.")
            dets_np, roi_masks = cpu_eng.infer_u8_canvas(
                canvas_hwc_u8,
                is_bgr=is_bgr,
                confidence=conf,
                iou=iou,
                max_modes=_CPU_REFINE_MODES,
                pre_cand_cap=_CPU_PRE_CANDIDATES,
                decode_masks=want_masks,
                transform=transform,
                original_size=orig_wh,
            )
            if len(dets_np) == 0:
                return (
                    np.zeros((0, 4), dtype=np.float32),
                    np.zeros((0,), dtype=np.float32),
                    np.zeros((0,), dtype=np.int64),
                    [] if want_masks else None,
                )
            if len(dets_np) > max_det:
                dets_np = dets_np[:max_det]
                if want_masks:
                    roi_masks = roi_masks[:max_det]
            nat_boxes = restore_boxes(
                torch.from_numpy(dets_np[:, :4].copy()),
                transform,
                orig_wh,
            ).numpy().astype(np.float32)
            return (
                nat_boxes,
                dets_np[:, 4].astype(np.float32),
                dets_np[:, 5].astype(np.int64),
                roi_masks if want_masks else None,
            )

    @torch.inference_mode()
    def infer_single_letterboxed(
        self,
        x_1chw: torch.Tensor | np.ndarray,
        transform: tuple[float, float, float, float],
        orig_wh: tuple[int, int],
        *,
        conf: float = 0.25,
        iou: float = 0.50,
        max_det: int = 100,
        want_masks: bool = True,
        sil_alpha: float = 0.0,
        return_mask_scores: bool = False,
        compact_masks: bool = False,
    ) -> Any:
        """Fast path for single-image inference returning `(xyxy_nat, scores, cls, masks_or_none[, mask_scores])`."""
        with self._engine_lock:
            in_h, in_w = int(x_1chw.shape[-2]), int(x_1chw.shape[-1])
            # Try bare-metal C++17 AVX2/NEON SpinPool on CPU across any stride-32 shape
            if (
                self.device.type == "cpu"
                and 64 <= in_h <= 2048
                and 64 <= in_w <= 2048
                and (in_h % 32 == 0)
                and (in_w % 32 == 0)
                and sil_alpha == 0.0
            ):
                cpu_eng = self._get_cpu_float_engine((in_h, in_w))
                if cpu_eng is not None:
                    if return_mask_scores:
                        from .onnx_runtime import nms_and_decode_onnx_numpy

                        hyps_np = cpu_eng.infer_refined_hypotheses(
                            x_1chw,
                            confidence=min(0.05, float(conf)),
                            iou=iou,
                            max_modes=_CPU_REFINE_MODES,
                            pre_cand_cap=_CPU_PRE_CANDIDATES,
                        )
                        if len(hyps_np) == 0:
                            eb = np.zeros((0, 4), dtype=np.float32)
                            es = np.zeros((0,), dtype=np.float32)
                            el = np.zeros((0,), dtype=np.int64)
                            em_r: Any = [] if want_masks else None
                            if want_masks:
                                return eb, es, el, em_r, es, (eb, el)
                            return eb, es, el, em_r, es
                        protos_1chw = (
                            np.ascontiguousarray(cpu_eng.debug_get_protos_nhwc().transpose(2, 0, 1)[None])
                            if want_masks
                            else None
                        )
                        return nms_and_decode_onnx_numpy(
                            hyps_np[None, :, :6],
                            hyps_np[None, :, 6:] if want_masks else None,
                            protos_1chw,
                            transform,
                            orig_wh,
                            imgsz=(in_h, in_w),
                            conf_thres=conf,
                            iou_thres=iou,
                            max_det=max_det,
                            want_masks=want_masks,
                            return_mask_scores=True,
                            pre_mask_nms_extra=25,
                            jaccard_mask_nms=0.82,
                            return_separate_segm=bool(want_masks),
                            calibrate_box_scores=bool(self.num_classes == 80 and want_masks),
                        )
                    dets_np, roi_masks = cpu_eng(
                        x_1chw,
                        confidence=conf,
                        iou=iou,
                        max_modes=_CPU_REFINE_MODES,
                        pre_cand_cap=_CPU_PRE_CANDIDATES,
                        decode_masks=want_masks,
                        transform=transform,
                        original_size=orig_wh,
                    )
                    if len(dets_np) == 0:
                        eb = np.zeros((0, 4), dtype=np.float32)
                        es = np.zeros((0,), dtype=np.float32)
                        el = np.zeros((0,), dtype=np.int64)
                        em: Any = [] if want_masks else None
                        return (eb, es, el, em, es) if return_mask_scores else (eb, es, el, em)
                    if len(dets_np) > max_det:
                        dets_np = dets_np[:max_det]
                        if want_masks:
                            roi_masks = roi_masks[:max_det]
                    nat_boxes = restore_boxes(
                        torch.from_numpy(dets_np[:, :4].copy()),
                        transform,
                        orig_wh,
                    ).numpy().astype(np.float32)
                    scores_np = dets_np[:, 4].astype(np.float32)
                    labels_np = dets_np[:, 5].astype(np.int64)
                    masks_ret = roi_masks if want_masks else None
                    if return_mask_scores:
                        return nat_boxes, scores_np, labels_np, masks_ret, scores_np
                    return nat_boxes, scores_np, labels_np, masks_ret

            # Next: ONNX Runtime tier (explicit ORT/OpenVINO/CoreML/DML/QNN, or automatic CPU fallback when cpu-avx2 is ineligible)
            if sil_alpha == 0.0 and in_h == in_w and (
                self.device.type == "cpu" or self.requested_backend in _EXPLICIT_ORT_BACKENDS
            ):
                ort_eng = self._get_ort_engine(in_h, high_recall=(conf < 0.05 or max_det > 100))
                if ort_eng is not None:
                    return ort_eng.infer_single_letterboxed(
                        x_1chw,
                        transform,
                        orig_wh,
                        conf=conf,
                        iou=iou,
                        max_det=max_det,
                        want_masks=want_masks,
                        return_mask_scores=return_mask_scores,
                    )

            x_t = torch.from_numpy(x_1chw) if isinstance(x_1chw, np.ndarray) else x_1chw
            raw = self.forward_tensor(x_t, allow_graph=True, _clone_static=False)
            if _use_high_recall_masks(raw, conf, iou, want_masks, sil_alpha):
                return _high_recall_masks(
                    raw, [transform], [orig_wh], (in_h, in_w), conf, iou, max_det, return_mask_scores,
                    calibrate_boxes=self._calibrate_boxes, compact_masks=compact_masks,
                )[0]
            decoded = decode_raw_output(raw, conf_thres=conf, iou_thres=iou, max_det=max_det, sil_alpha=sil_alpha)[0]
            boxes_lb, scores_t, labels_t, coefs_t = decoded

            if len(boxes_lb) == 0:
                eb = np.zeros((0, 4), dtype=np.float32)
                es = np.zeros((0,), dtype=np.float32)
                el = np.zeros((0,), dtype=np.int64)
                em: Any = ([] if not return_mask_scores else np.zeros((0, orig_wh[1], orig_wh[0]), dtype=bool)) if want_masks else None
                return (eb, es, el, em, es) if return_mask_scores else (eb, es, el, em)

            masks_out: Any = None
            nat_boxes = restore_boxes(boxes_lb.detach().cpu(), transform, orig_wh).numpy()
            box_scores_np = scores_t.detach().cpu().numpy()
            mask_scores_np = box_scores_np
            if want_masks and coefs_t is not None and "prototypes" in raw and raw["prototypes"] is not None:
                protos = raw["prototypes"][0]
                if return_mask_scores:
                    try:
                        masks_t, maskness_t = direct_original_masks(
                            coefs_t,
                            protos,
                            boxes_lb,
                            transform,
                            orig_wh,
                            (in_h, in_w),
                            return_maskness=True,
                            jaccard_fn_beta=0.50,
                            maskness_power=1.15,
                        )
                        mask_scores_np = (scores_t * maskness_t).detach().cpu().numpy().astype(np.float32)
                    except Exception:
                        masks_t = original_masks(coefs_t, protos, boxes_lb, transform, orig_wh, (in_h, in_w))
                    masks_out = masks_t.detach().cpu().numpy().astype(bool)
                else:
                    masks_out = fast_roi_masks(
                        coefs_t,
                        protos,
                        boxes_lb,
                        transform,
                        orig_wh,
                        (in_h, in_w),
                        threshold=0.47,
                        native_boxes=nat_boxes,
                    )

            labels_np = labels_t.detach().cpu().numpy().astype(np.int64)
            if return_mask_scores:
                return nat_boxes, box_scores_np, labels_np, masks_out, mask_scores_np
            return nat_boxes, box_scores_np, labels_np, masks_out

    @torch.inference_mode()
    def infer_batch_letterboxed(
        self,
        x_bchw: torch.Tensor | np.ndarray,
        transforms: list[tuple[float, float, float, float]],
        orig_whs: list[tuple[int, int]],
        *,
        conf: float = 0.25,
        iou: float = 0.50,
        max_det: int = 100,
        want_masks: bool = True,
        sil_alpha: float = 0.0,
    ) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, Any]]:
        """Batched inference returning per-frame `(xyxy_nat, scores, cls, masks_roi_or_none)`."""
        with self._engine_lock:
            b = len(orig_whs)
            if b == 1:
                single = x_bchw[0:1] if isinstance(x_bchw, np.ndarray) else x_bchw[0:1]
                return [
                    self.infer_single_letterboxed(
                        single,
                        transforms[0],
                        orig_whs[0],
                        conf=conf,
                        iou=iou,
                        max_det=max_det,
                        want_masks=want_masks,
                        sil_alpha=sil_alpha,
                    )
                ]

            in_h, in_w = int(x_bchw.shape[-2]), int(x_bchw.shape[-1])
            x_t = torch.from_numpy(x_bchw) if isinstance(x_bchw, np.ndarray) else x_bchw
            if self.device.type == "cuda" and b not in (1, 2, 4, 8, 16, 32) and b < 32:
                b_pad = 1 << (b - 1).bit_length()
                pad_t = torch.zeros((b_pad - b, int(x_t.shape[1]), in_h, in_w), device=x_t.device, dtype=x_t.dtype)
                if x_t.is_contiguous(memory_format=torch.channels_last):
                    pad_t = pad_t.contiguous(memory_format=torch.channels_last)
                x_t = torch.cat((x_t, pad_t), dim=0)
            raw = self.forward_tensor(x_t, allow_graph=True, _clone_static=False)
            if _use_high_recall_masks(raw, conf, iou, want_masks, sil_alpha):
                return _high_recall_masks(
                    raw, transforms, orig_whs, (in_h, in_w), conf, iou, max_det, calibrate_boxes=self._calibrate_boxes
                )
            decs = decode_raw_output(raw, conf_thres=conf, iou_thres=iou, max_det=max_det, sil_alpha=sil_alpha)[:b]
            protos_b = raw.get("prototypes") if isinstance(raw, dict) else None

            results: list[tuple[np.ndarray, np.ndarray, np.ndarray, Any]] = []
            for idx, (boxes_lb, scores_t, labels_t, coefs_t) in enumerate(decs):
                orig_wh = orig_whs[idx]
                tfm = transforms[idx]
                if len(boxes_lb) == 0:
                    results.append(
                        (
                            np.zeros((0, 4), dtype=np.float32),
                            np.zeros((0,), dtype=np.float32),
                            np.zeros((0,), dtype=np.int64),
                            [] if want_masks else None,
                        )
                    )
                    continue
                masks_out: Any = None
                nat_boxes = restore_boxes(boxes_lb.detach().cpu(), tfm, orig_wh).numpy()
                if want_masks and coefs_t is not None and protos_b is not None:
                    masks_out = fast_roi_masks(
                        coefs_t,
                        protos_b[idx],
                        boxes_lb,
                        tfm,
                        orig_wh,
                        (in_h, in_w),
                        threshold=0.47,
                        native_boxes=nat_boxes,
                    )
                results.append(
                    (
                        nat_boxes,
                        scores_t.detach().cpu().numpy().astype(np.float32),
                        labels_t.detach().cpu().numpy().astype(np.int64),
                        masks_out,
                    )
                )
            return results


def doctor_report(device: str = "auto") -> dict[str, Any]:
    """Comprehensive cross-platform hardware & dependency health check."""
    from importlib.metadata import PackageNotFoundError, version

    from . import __version__
    from .cuda_hyper_tail import _find_nvcc

    env = environment(device)
    env["sparrow"] = __version__
    try:
        env["distribution_version"] = version("sparrow-vision")
    except PackageNotFoundError:
        env["distribution_version"] = None

    optional_pkgs: dict[str, str | None] = {}
    for pkg in ("triton", "pycocotools", "onnx", "onnxruntime", "onnxslim", "openvino", "tensorrt", "supervision"):
        try:
            mod = __import__(pkg)
            optional_pkgs[pkg] = getattr(mod, "__version__", "installed")
        except Exception:
            optional_pkgs[pkg] = None

    from .cpu_int8_engine import find_native_cxx

    nvcc_path = _find_nvcc()
    cxx_info = find_native_cxx()
    cxx_path = cxx_info[1] if cxx_info is not None else (shutil.which("g++") or shutil.which("clang++") or shutil.which("cl"))
    gxx_like = cxx_path

    dev_type = resolve_device(device).type
    if dev_type == "cuda":
        if is_rocm_available():
            rec_tier = "rocm-graph (FP16 HIPGraph)"
        elif nvcc_path and optional_pkgs["triton"] and os.name != "nt" and (env.get("capability", [0])[0] >= 8):
            rec_tier = "cuda-turbo (Silicon-Turbo v6.5 CUDAGraph + L2 Pinning)"
        elif optional_pkgs["triton"] and (env.get("capability", [0])[0] >= 8):
            rec_tier = "cuda-triton-graph (Triton Fused + CUDAGraph)"
        else:
            rec_tier = "cuda-graph (FP16 CUDAGraph -- zero external compiler required)"
    elif dev_type == "mps":
        rec_tier = "mps-fast (Apple Silicon Metal)"
    else:
        isa = detect_cpu_isa()
        if isa.get("arm64") and gxx_like:
            rec_tier = "cpu-neon (C++17 FP32+NEON SpinPool, all class counts & tasks)"
        elif isa.get("avx512f") and gxx_like:
            rec_tier = "cpu-avx2 (C++17 AVX-512+FMA SpinPool, all class counts & tasks)"
        elif isa.get("avx2") and gxx_like:
            rec_tier = "cpu-avx2 (C++17 FP32+AVX2 SpinPool, all class counts & tasks)"
        elif optional_pkgs["onnxruntime"]:
            try:
                import onnxruntime as ort

                avail = ort.get_available_providers()
                if "OpenVINOExecutionProvider" in avail:
                    rec_tier = "onnxruntime (OpenVINO EP)"
                elif "QNNExecutionProvider" in avail:
                    rec_tier = "onnxruntime (Qualcomm QNN Hexagon NPU)"
                else:
                    rec_tier = "onnxruntime (Multi-threaded MLAS AVX2/NEON)"
            except Exception:
                rec_tier = "onnxruntime (Multi-threaded MLAS AVX2/NEON / OpenVINO)"
        else:
            rec_tier = "cpu-pytorch (Universal PyTorch CPU)"

    return {
        "environment": env,
        "compilers": {"nvcc": nvcc_path, "cxx": cxx_path},
        "optional_packages": optional_pkgs,
        "recommended_backend": rec_tier,
    }

"""ONNX Runtime Execution Backend, Graph Optimizer, Quantizer & Metadata Loader for Sparrow.

Provides:
  - Embedded `.onnx` metadata (`class_names`, `category_ids`, `task`, `imgsz`, `nms_iou`) so exported
    `.onnx` files are 100% self-describing (`Sparrow("model.onnx")` works with zero sidecar YAML).
  - Optional `onnxslim` simplification and INT8 quantization (`Conv` + `MatMul` quantized while keeping
    `GridSample`, `TopK`, and `LayerNormalization` numerically exact in FP32).
  - Cross-platform `OnnxInferenceBackend` automatically selecting TensorRT, CUDA, CoreML, DirectML,
    OpenVINO, or multi-threaded MLAS AVX2/NEON CPU execution providers.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import platform
import shutil
from typing import Any
import warnings

import numpy as np
from PIL import Image

from .cpu_masks import RoiMask


def _physical_cpu_count(max_threads: int = 16) -> int:
    """Return physical CPU core count without importing PyTorch (Linux sysfs, macOS sysctl, ARM64-aware)."""
    env_t = os.environ.get("SPARROW_CPU_THREADS", "").strip()
    if env_t.isdigit() and int(env_t) > 0:
        return min(int(max_threads), int(env_t))
    n_phys: int | None = None
    try:
        sys_cpus = Path("/sys/devices/system/cpu")
        if sys_cpus.is_dir():
            groups: set[str] = set()
            for sib in sys_cpus.glob("cpu[0-9]*/topology/thread_siblings_list"):
                try:
                    val = sib.read_text(encoding="utf-8").strip()
                    if val:
                        groups.add(val)
                except OSError:
                    continue
            if groups:
                n_phys = len(groups)
    except Exception:
        pass
    if n_phys is None and os.name == "posix" and platform.system() == "Darwin":
        try:
            import subprocess

            out = subprocess.check_output(["sysctl", "-n", "hw.physicalcpu"], text=True, timeout=1.0).strip()
            if out.isdigit() and int(out) > 0:
                n_phys = int(out)
        except Exception:
            pass
    if n_phys is None:
        logical = os.cpu_count() or 4
        mach = platform.machine().lower()
        if "arm" in mach or "aarch64" in mach:
            n_phys = logical
        else:
            n_phys = max(1, logical // 2)
    return min(int(max_threads), max(1, int(n_phys)))


def _resolve_qnn_provider(ort: Any) -> Any:
    """Return configured QNNExecutionProvider entry with `QnnHtp.dll` backend path on Windows when available."""
    if os.name == "nt":
        cands = [shutil.which("QnnHtp.dll")]
        if getattr(ort, "__file__", None):
            cands.append(str(Path(ort.__file__).resolve().parent / "capi" / "QnnHtp.dll"))
        for c in cands:
            if c and Path(c).is_file():
                return ("QNNExecutionProvider", {"backend_path": str(c)})
    return "QNNExecutionProvider"


def select_ort_providers(
    device_type: str = "cpu", requested_backend: str = "auto", *, device_id: int | None = None
) -> list[Any]:
    """Return ordered ONNX Runtime execution providers matching the target device."""
    import onnxruntime as ort

    avail = set(ort.get_available_providers())
    req = requested_backend.strip().lower()
    providers: list[Any] = []
    # GPU 0 is ORT's default. An explicit zero can trigger a spurious plugin
    # warning with the built-in CUDA provider in ONNX Runtime 1.31.
    device_options = {"device_id": device_id} if device_type == "cuda" and device_id not in (0, None) else {}

    if req in ("trt", "tensorrt", "onnx-trt") and "TensorrtExecutionProvider" in avail:
        providers.append(("TensorrtExecutionProvider", {"trt_fp16_enable": True, **device_options}))
    if device_type == "cuda" or req in ("cuda", "trt", "tensorrt", "onnx-cuda", "onnx-trt"):
        for name in ("CUDAExecutionProvider", "ROCMExecutionProvider"):
            if name in avail:
                providers.append((name, device_options.copy()) if device_options else name)
    elif device_type == "mps" or req in ("mps", "coreml", "onnx-coreml"):
        if "CoreMLExecutionProvider" in avail:
            providers.append("CoreMLExecutionProvider")

    if req in ("qnn", "qualcomm", "onnx-qnn") and "QNNExecutionProvider" in avail:
        providers.append(_resolve_qnn_provider(ort))
    elif (
        device_type == "cpu"
        and req == "auto"
        and "QNNExecutionProvider" in avail
        and platform.machine().lower() in ("arm64", "aarch64", "arm64ec")
    ):
        providers.append(_resolve_qnn_provider(ort))

    if "DmlExecutionProvider" in avail and req in ("dml", "directml", "onnx-dml"):
        providers.append("DmlExecutionProvider")
    if req in ("openvino", "onnx-openvino") and "OpenVINOExecutionProvider" in avail:
        providers.append("OpenVINOExecutionProvider")
    elif device_type == "cpu" and req == "auto" and "OpenVINOExecutionProvider" in avail:
        providers.append("OpenVINOExecutionProvider")

    providers.append("CPUExecutionProvider")
    return providers


def embed_onnx_metadata(onnx_path: Path, metadata: dict[str, Any]) -> None:
    """Attach Sparrow model metadata (`class_names`, `task`, `imgsz`, etc.) directly inside `.onnx`."""
    try:
        import onnx

        model_proto = onnx.load(str(onnx_path))
        existing = {p.key: i for i, p in enumerate(model_proto.metadata_props)}
        for k, v in metadata.items():
            val_str = json.dumps(v) if isinstance(v, (list, dict)) else str(v)
            if k in existing:
                model_proto.metadata_props[existing[k]].value = val_str
            else:
                entry = model_proto.metadata_props.add()
                entry.key = str(k)
                entry.value = val_str
        onnx.save(model_proto, str(onnx_path))
    except Exception:
        pass


def _parse_imgsz_hw(size: int | tuple[int, int] | list[int]) -> tuple[int, int]:
    """Normalize square int or rectangular `(H, W)` / `[H, W]` into `(dst_h, dst_w)`."""
    if isinstance(size, (tuple, list)):
        if len(size) != 2:
            raise ValueError(f"Expected 2 elements (H, W) for imgsz, got {size!r}")
        return max(1, int(size[0])), max(1, int(size[1]))
    s = max(1, int(size))
    return s, s


def read_onnx_metadata(onnx_path: Path) -> dict[str, Any]:
    """Inspect a file with a minimal CPU session when no inference session exists."""
    try:
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.log_severity_level = 3
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        so.intra_op_num_threads = 1
        sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])
        return _session_metadata(sess)
    except Exception:
        return {}


def _session_metadata(sess: Any) -> dict[str, Any]:
    """Read names, dimensions and decoder settings from the session used for inference."""
    out: dict[str, Any] = {}
    try:
        in_shape = sess.get_inputs()[0].shape
        if len(in_shape) == 4 and isinstance(in_shape[2], int):
            h_in = int(in_shape[2])
            w_in = int(in_shape[3]) if isinstance(in_shape[3], int) else h_in
            out["imgsz"] = [h_in, w_in] if h_in != w_in else h_in
        for k, v in (sess.get_modelmeta().custom_metadata_map or {}).items():
            if k in ("class_names", "category_ids"):
                try:
                    out[k] = json.loads(v)
                except Exception:
                    out[k] = v
            elif k in ("imgsz",):
                try:
                    parsed = json.loads(v)
                    if isinstance(parsed, list) and len(parsed) == 2:
                        out[k] = [int(parsed[0]), int(parsed[1])]
                    else:
                        out[k] = int(parsed)
                except Exception:
                    out[k] = v
            elif k in ("num_classes", "max_det"):
                try:
                    out[k] = int(v)
                except Exception:
                    out[k] = v
            elif k in ("nms_iou", "predict_conf", "predict_iou", "mask_threshold"):
                try:
                    out[k] = float(v)
                except Exception:
                    out[k] = v
            else:
                out[k] = v
    except Exception:
        pass
    return out


def optimize_and_quantize_onnx(
    onnx_path: Path,
    *,
    simplify: bool = True,
    int8: bool = False,
    calib_images: list[Path] | None = None,
    imgsz: int | tuple[int, int] = 640,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Optionally run `onnxslim` simplification and/or INT8 quantization on an exported `.onnx` graph."""
    if simplify:
        orig_bytes = onnx_path.read_bytes()
        try:
            import onnx
            import onnxslim  # type: ignore

            slimmed = onnxslim.slim(str(onnx_path))
            onnx.save(slimmed, str(onnx_path))
            try:
                import onnxruntime as ort

                so = ort.SessionOptions()
                so.log_severity_level = 4
                sess_chk = ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])
                dh, dw = _parse_imgsz_hw(imgsz)
                in_info = sess_chk.get_inputs()[0]
                in_sh = in_info.shape
                ch_h = int(in_sh[2]) if (len(in_sh) == 4 and isinstance(in_sh[2], int) and in_sh[2] > 0) else dh
                ch_w = int(in_sh[3]) if (len(in_sh) == 4 and isinstance(in_sh[3], int) and in_sh[3] > 0) else dw
                _ = sess_chk.run(None, {in_info.name: np.zeros((1, 3, ch_h, ch_w), dtype=np.float32)})
            except ImportError:
                onnx.checker.check_model(slimmed)
        except Exception:
            onnx_path.write_bytes(orig_bytes)
            try:
                import onnx
                from onnx import shape_inference

                inferred = shape_inference.infer_shapes(onnx.load(str(onnx_path)))
                onnx.save(inferred, str(onnx_path))
            except Exception:
                onnx_path.write_bytes(orig_bytes)

    final_path = onnx_path
    if int8:
        from onnxruntime.quantization import QuantFormat, QuantType, quantize_static
        from onnxruntime.quantization.calibrate import CalibrationDataReader

        q_path = onnx_path.with_name(f"{onnx_path.stem}_int8.onnx") if not onnx_path.stem.endswith("_int8") else onnx_path
        tmp_src = onnx_path.with_suffix(".pre_int8.tmp.onnx")
        shutil.copy2(onnx_path, tmp_src)
        if q_path == onnx_path:
            onnx_path.unlink(missing_ok=True)

        pre_path = onnx_path.with_suffix(".preproc_int8.tmp.onnx")
        try:
            try:
                from onnxruntime.quantization.shape_inference import quant_pre_process

                quant_pre_process(str(tmp_src), str(pre_path), skip_symbolic_shape=True)
                q_input = pre_path if pre_path.is_file() else tmp_src
            except Exception:
                q_input = tmp_src

            class _CalibReader(CalibrationDataReader):
                def __init__(self, paths: list[Path] | None, sz: int | tuple[int, int]):
                    self._paths = list(paths[:128]) if paths else []
                    self._hw = _parse_imgsz_hw(sz)
                    self._idx = 0
                    self._rng = np.random.default_rng(2026)

                def get_next(self) -> dict[str, np.ndarray] | None:
                    while self._idx < len(self._paths):
                        p = self._paths[self._idx]
                        self._idx += 1
                        try:
                            with Image.open(p) as im:
                                arr, _, _ = letterbox_numpy(im, self._hw)
                            return {"images": arr}
                        except Exception:
                            continue
                    if not self._paths and self._idx < 8:
                        self._idx += 1
                        syn = self._rng.uniform(0.08, 0.92, size=(1, 3, self._hw[0], self._hw[1])).astype(np.float32)
                        return {"images": syn}
                    return None

            import onnx

            mp = onnx.load(str(q_input))
            init_dims = {t.name: tuple(t.dims) for t in mp.graph.initializer}
            conv_nodes: list[str] = []
            for node in mp.graph.node:
                if node.op_type != "Conv" or not node.name or len(node.input) < 2:
                    continue
                if not node.name.startswith(("/backbone/", "/fusion/")):
                    continue
                dims = init_dims.get(node.input[1])
                if dims is None or len(dims) != 4:
                    continue
                grp = 1
                for attr in node.attribute:
                    if attr.name == "group":
                        grp = int(attr.i)
                n_w = int(dims[0] * dims[1] * dims[2] * dims[3])
                if grp == 1 and n_w >= 4096:
                    conv_nodes.append(node.name)

            quantize_static(
                model_input=str(q_input),
                model_output=str(q_path),
                calibration_data_reader=_CalibReader(calib_images, imgsz),
                quant_format=QuantFormat.QDQ,
                nodes_to_quantize=conv_nodes if conv_nodes else None,
                op_types_to_quantize=["Conv"],
                per_channel=True,
                reduce_range=True,
                weight_type=QuantType.QInt8,
                activation_type=QuantType.QUInt8,
            )
            final_path = q_path
        finally:
            tmp_src.unlink(missing_ok=True)
            pre_path.unlink(missing_ok=True)

    if metadata:
        embed_onnx_metadata(final_path, metadata)
    return final_path


def letterbox_numpy(
    img: Image.Image,
    size: int | tuple[int, int] = 640,
    pad_val: int = 114,
) -> tuple[np.ndarray, tuple[float, float, float, float], tuple[int, int]]:
    """Pure PIL + NumPy letterbox returning `(x_1chw_f32 [1,3,H,W], (sx, sy, left, top), (orig_w, orig_h))`."""
    dst_h, dst_w = _parse_imgsz_hw(size)
    im = img.convert("RGB")
    orig_w, orig_h = im.size
    r = min(float(dst_w) / max(1.0, float(orig_w)), float(dst_h) / max(1.0, float(orig_h)))
    nw = max(1, int(round(orig_w * r)))
    nh = max(1, int(round(orig_h * r)))
    left = (dst_w - nw) // 2
    top = (dst_h - nh) // 2
    if (nw, nh) != (orig_w, orig_h):
        im_r = im.resize((nw, nh), Image.Resampling.BILINEAR)
    else:
        im_r = im
    canvas = np.full((dst_h, dst_w, 3), pad_val, dtype=np.uint8)
    canvas[top : top + nh, left : left + nw] = np.asarray(im_r, dtype=np.uint8)
    x = np.ascontiguousarray(canvas.transpose(2, 0, 1)[None], dtype=np.float32) * (1.0 / 255.0)
    sx = float(nw) / max(1.0, float(orig_w))
    sy = float(nh) / max(1.0, float(orig_h))
    return x, (sx, sy, float(left), float(top)), (orig_w, orig_h)


def _roi_mask_iou(a: RoiMask, area_a: int, b: RoiMask, area_b: int) -> float:
    if area_a <= 0 or area_b <= 0:
        return 0.0
    ha, wa = a.mask.shape
    hb, wb = b.mask.shape
    ox1 = max(a.x, b.x)
    oy1 = max(a.y, b.y)
    ox2 = min(a.x + wa, b.x + wb)
    oy2 = min(a.y + ha, b.y + hb)
    if ox2 <= ox1 or oy2 <= oy1:
        return 0.0
    sub_a = a.mask[oy1 - a.y : oy2 - a.y, ox1 - a.x : ox2 - a.x]
    sub_b = b.mask[oy1 - b.y : oy2 - b.y, ox1 - b.x : ox2 - b.x]
    inter = int(np.count_nonzero(sub_a & sub_b))
    if inter <= 0:
        return 0.0
    return float(inter) / float(max(1, area_a + area_b - inter))


def nms_and_decode_onnx_numpy(
    detections: np.ndarray,
    coefficients: np.ndarray | None,
    prototypes: np.ndarray | None,
    transform: tuple[float, float, float, float],
    orig_wh: tuple[int, int],
    *,
    imgsz: int | tuple[int, int] = 640,
    conf_thres: float = 0.25,
    iou_thres: float = 0.50,
    max_det: int = 100,
    want_masks: bool = True,
    return_mask_scores: bool = False,
    pre_mask_nms_extra: int = 0,
    jaccard_mask_nms: float = 0.0,
    return_separate_segm: bool = False,
    calibrate_box_scores: bool = False,
) -> Any:
    """Pure NumPy Scorer-v4/v5 NMS + cluster box/coef voting + compact ROI mask decoding."""
    dets = detections[0]  # [M, 6] = (x1, y1, x2, y2, score, cls)
    coefs = coefficients[0] if coefficients is not None else None  # [M, 32]
    protos = prototypes[0] if prototypes is not None else None    # [32, Ph, Pw]

    sx, sy, left, top = transform
    orig_w, orig_h = orig_wh
    # A box wholly inside letterbox padding must not consume a detection slot.
    cand_mask = (dets[:, 4] >= min(conf_thres, 0.05)) & np.isfinite(dets).all(axis=1)
    cand_mask &= np.maximum(dets[:, 0], left) < np.minimum(dets[:, 2], left + round(sx * orig_w))
    cand_mask &= np.maximum(dets[:, 1], top) < np.minimum(dets[:, 3], top + round(sy * orig_h))
    if not np.any(cand_mask & (dets[:, 4] >= conf_thres)):
        eb = np.zeros((0, 4), dtype=np.float32)
        es = np.zeros((0,), dtype=np.float32)
        el = np.zeros((0,), dtype=np.int64)
        em: list[RoiMask] | None = [] if want_masks else None
        if return_separate_segm and want_masks:
            return eb, es, el, em, es, (eb, el)
        return (eb, es, el, em, es) if return_mask_scores else (eb, es, el, em)

    c_dets = dets[cand_mask]
    c_boxes = c_dets[:, :4].astype(np.float32)
    c_scores = c_dets[:, 4].astype(np.float32)
    c_cls = np.rint(c_dets[:, 5]).astype(np.int64)
    c_coefs = coefs[cand_mask].astype(np.float32) if coefs is not None else None

    order = np.argsort(-c_scores, kind="stable")
    if conf_thres > 0.01 and len(order) > 1:
        # The export packs up to two labels per anchor with identical raw
        # coordinates. Match PyTorch's best-label prediction before voting.
        # Keep both candidates for low-threshold multi-label evaluation.
        _, first = np.unique(c_boxes[order], axis=0, return_index=True)
        order = order[np.sort(first)]
    c_boxes = c_boxes[order]
    c_scores = c_scores[order]
    c_cls = c_cls[order]
    if c_coefs is not None:
        c_coefs = c_coefs[order]

    extra_k = max(0, int(pre_mask_nms_extra)) if (want_masks and return_separate_segm) else 0
    nms_cap = max_det + extra_k

    # Per-class greedy NMS
    areas = np.maximum(0.0, c_boxes[:, 2] - c_boxes[:, 0]) * np.maximum(0.0, c_boxes[:, 3] - c_boxes[:, 1])
    suppressed = np.zeros(len(c_boxes), dtype=bool)
    keep_idx: list[int] = []
    n_cand = len(c_boxes)
    for i in range(n_cand):
        if suppressed[i]:
            continue
        if c_scores[i] >= conf_thres:
            keep_idx.append(i)
            if len(keep_idx) >= nms_cap:
                break
        if i + 1 < n_cand:
            rel_same = (~suppressed[i + 1 :]) & (c_cls[i + 1 :] == c_cls[i])
            if np.any(rel_same):
                r_idx = np.flatnonzero(rel_same) + (i + 1)
                xx1 = np.maximum(c_boxes[i, 0], c_boxes[r_idx, 0])
                yy1 = np.maximum(c_boxes[i, 1], c_boxes[r_idx, 1])
                xx2 = np.minimum(c_boxes[i, 2], c_boxes[r_idx, 2])
                yy2 = np.minimum(c_boxes[i, 3], c_boxes[r_idx, 3])
                inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
                iou = inter / np.maximum(1e-6, areas[i] + areas[r_idx] - inter)
                suppressed[r_idx[iou > iou_thres]] = True

    if not keep_idx:
        eb = np.zeros((0, 4), dtype=np.float32)
        es = np.zeros((0,), dtype=np.float32)
        el = np.zeros((0,), dtype=np.int64)
        em = [] if want_masks else None
        if return_separate_segm and want_masks:
            return eb, es, el, em, es, (eb, el)
        return (eb, es, el, em, es) if return_mask_scores else (eb, es, el, em)

    keep = np.asarray(keep_idx, dtype=np.int64)

    def _vote_and_unletterbox(keep_sub: np.ndarray):
        kb = c_boxes[keep_sub].copy()
        ks = c_scores[keep_sub].copy()
        kl = c_cls[keep_sub].copy()
        kc = c_coefs[keep_sub].copy() if c_coefs is not None else None
        if len(c_boxes) > 1 and len(keep_sub) > 0:
            same_c = kl[:, None] == c_cls[None, :]
            ix1 = np.maximum(kb[:, None, 0], c_boxes[None, :, 0])
            iy1 = np.maximum(kb[:, None, 1], c_boxes[None, :, 1])
            ix2 = np.minimum(kb[:, None, 2], c_boxes[None, :, 2])
            iy2 = np.minimum(kb[:, None, 3], c_boxes[None, :, 3])
            inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
            ious = inter / np.maximum(1e-6, areas[keep_sub][:, None] + areas[None, :] - inter)
            rel_scores = c_scores[None, :] / np.maximum(1e-12, ks[:, None])
            bw = np.where(same_c & (ious >= 0.65), (rel_scores ** 4) * (ious ** 4), 0.0)
            bw_sum = bw.sum(axis=1, keepdims=True)
            kb = np.where(bw_sum > 0.0, (bw @ c_boxes) / np.maximum(1e-9, bw_sum), kb).astype(np.float32)
            if kc is not None and c_coefs is not None:
                cw = np.where(same_c & (ious >= 0.75), rel_scores ** 6, 0.0)
                cw_sum = cw.sum(axis=1, keepdims=True)
                kc = np.where(cw_sum > 0.0, (cw @ c_coefs) / np.maximum(1e-9, cw_sum), kc).astype(np.float32)
        nb = np.empty_like(kb)
        nb[:, 0] = np.clip((kb[:, 0] - left) / max(1e-6, sx), 0.0, float(orig_w))
        nb[:, 1] = np.clip((kb[:, 1] - top) / max(1e-6, sy), 0.0, float(orig_h))
        nb[:, 2] = np.clip((kb[:, 2] - left) / max(1e-6, sx), 0.0, float(orig_w))
        nb[:, 3] = np.clip((kb[:, 3] - top) / max(1e-6, sy), 0.0, float(orig_h))
        return kb, ks, kl, kc, nb

    if len(keep) > int(max_det):
        md = int(max_det)
        kb0, ks0, kl0, kc0, nb0 = _vote_and_unletterbox(np.ascontiguousarray(keep[:md]))
        kb1, ks1, kl1, kc1, nb1 = _vote_and_unletterbox(np.ascontiguousarray(keep[md:]))
        k_boxes = np.vstack((kb0, kb1))
        k_scores = np.concatenate((ks0, ks1))
        k_cls = np.concatenate((kl0, kl1))
        k_coefs = np.vstack((kc0, kc1)) if (kc0 is not None and kc1 is not None) else None
        nat_boxes = np.vstack((nb0, nb1))
    else:
        k_boxes, k_scores, k_cls, k_coefs, nat_boxes = _vote_and_unletterbox(keep)

    masks_out: list[RoiMask] | None = None
    mask_scores = k_scores.copy()
    need_m_scores = bool(return_mask_scores or return_separate_segm)
    if want_masks and k_coefs is not None and protos is not None:
        _, ph, pw = protos.shape
        in_h, in_w = (int(imgsz), int(imgsz)) if isinstance(imgsz, int) else (int(imgsz[0]), int(imgsz[1]))
        p_scale_x = float(pw) / float(in_w)
        p_scale_y = float(ph) / float(in_h)
        masks_out = []
        protos_hwc = protos.transpose(1, 2, 0)  # [Ph, Pw, 32]
        try:
            import cv2  # type: ignore
        except ImportError:
            cv2 = None  # type: ignore
        logit_thr = math.log(0.47 / 0.53)

        for i in range(len(nat_boxes)):
            nx1, ny1, nx2, ny2 = nat_boxes[i]
            ix1 = max(0, min(orig_w, int(math.ceil(float(nx1) - 0.5))))
            iy1 = max(0, min(orig_h, int(math.ceil(float(ny1) - 0.5))))
            ix2 = max(0, min(orig_w, int(math.ceil(float(nx2) - 0.5))))
            iy2 = max(0, min(orig_h, int(math.ceil(float(ny2) - 0.5))))
            rw, rh = ix2 - ix1, iy2 - iy1
            if rw <= 0 or rh <= 0:
                masks_out.append(RoiMask(0, 0, np.zeros((0, 0), dtype=bool), (orig_w, orig_h)))
                if need_m_scores:
                    mask_scores[i] = 0.0
                continue
            px1 = max(0, int(np.floor(k_boxes[i, 0] * p_scale_x)) - 1)
            py1 = max(0, int(np.floor(k_boxes[i, 1] * p_scale_y)) - 1)
            px2 = min(pw, int(np.ceil(k_boxes[i, 2] * p_scale_x)) + 1)
            py2 = min(ph, int(np.ceil(k_boxes[i, 3] * p_scale_y)) + 1)
            if px2 <= px1 or py2 <= py1:
                masks_out.append(RoiMask(0, 0, np.zeros((0, 0), dtype=bool), (orig_w, orig_h)))
                if need_m_scores:
                    mask_scores[i] = 0.0
                continue
            sub_logits = np.ascontiguousarray(protos_hwc[py1:py2, px1:px2] @ k_coefs[i], dtype=np.float32)
            if cv2 is not None:
                m_inv = np.array(
                    [
                        [sx * p_scale_x, 0.0, ((ix1 + 0.5) * sx + left) * p_scale_x - px1 - 0.5],
                        [0.0, sy * p_scale_y, ((iy1 + 0.5) * sy + top) * p_scale_y - py1 - 0.5],
                    ],
                    dtype=np.float32,
                )
                warped = cv2.warpAffine(
                    sub_logits,
                    m_inv,
                    (rw, rh),
                    flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REPLICATE,
                )
            else:
                u0 = (ix1 * sx + left) * p_scale_x - px1
                v0 = (iy1 * sy + top) * p_scale_y - py1
                u1 = (ix2 * sx + left) * p_scale_x - px1
                v1 = (iy2 * sy + top) * p_scale_y - py1
                warped = Image.fromarray(sub_logits).transform(
                    (rw, rh),
                    Image.Transform.EXTENT,
                    (u0, v0, u1, v1),
                    resample=Image.Resampling.BILINEAR,
                )
                warped = np.asarray(warped)
            fg_mask = warped > logit_thr
            masks_out.append(RoiMask(ix1, iy1, fg_mask, (orig_w, orig_h)))
            if need_m_scores:
                if np.any(fg_mask):
                    w_prob = 1.0 / (1.0 + np.exp(-np.clip(warped, -30.0, 30.0)))
                    fg_f = fg_mask.astype(np.float32)
                    inter_m = float((w_prob * fg_f).sum())
                    denom_m = float((fg_f + 0.50 * w_prob * (1.0 - fg_f)).sum())
                    q_m = max(0.0, min(1.0, inter_m / max(1e-6, denom_m))) ** 1.15
                    mask_scores[i] = float(k_scores[i]) * q_m
                else:
                    mask_scores[i] = 0.0

    if return_separate_segm and want_masks:
        n_box = min(int(max_det), len(nat_boxes))
        b_boxes = nat_boxes[:n_box]
        b_scores = k_scores[:n_box]
        b_cls = k_cls[:n_box]
        if masks_out is None:
            return b_boxes, b_scores, b_cls, None, b_scores, (b_boxes, b_cls)
        m_order = np.argsort(-mask_scores, kind="stable")
        m_areas = [int(np.count_nonzero(m.mask)) for m in masks_out]
        m_suppressed = np.zeros(len(masks_out), dtype=bool)
        seg_keep: list[int] = []
        j_thr = float(jaccard_mask_nms)
        for idx_pos in range(len(m_order)):
            mi = int(m_order[idx_pos])
            if m_suppressed[mi] or mask_scores[mi] <= 0.0 or m_areas[mi] <= 0:
                continue
            seg_keep.append(mi)
            if len(seg_keep) >= int(max_det):
                break
            if j_thr > 0.0 and idx_pos + 1 < len(m_order):
                for nxt_pos in range(idx_pos + 1, len(m_order)):
                    mj = int(m_order[nxt_pos])
                    if m_suppressed[mj] or k_cls[mj] != k_cls[mi] or m_areas[mj] <= 0:
                        continue
                    if _roi_mask_iou(masks_out[mi], m_areas[mi], masks_out[mj], m_areas[mj]) > j_thr:
                        m_suppressed[mj] = True
        if seg_keep:
            sk = np.asarray(seg_keep, dtype=np.int64)
            s_boxes = nat_boxes[sk]
            s_cls = k_cls[sk]
            s_scores = mask_scores[sk]
            s_masks = [masks_out[int(i)] for i in seg_keep]
        else:
            s_boxes = np.zeros((0, 4), dtype=np.float32)
            s_cls = np.zeros((0,), dtype=np.int64)
            s_scores = np.zeros((0,), dtype=np.float32)
            s_masks = []
        if calibrate_box_scores and len(b_scores) > 0 and protos is not None and protos.shape[0] <= 32:
            from .selection import calibrate_coco80_box_scores_numpy, roi_masks_tight_bboxes_and_areas

            m_xyxy, m_areas_f64 = roi_masks_tight_bboxes_and_areas(s_masks)
            b_scores = calibrate_coco80_box_scores_numpy(
                b_boxes, b_scores, b_cls, m_xyxy, m_areas_f64, s_scores, s_cls, orig_wh
            )
        return b_boxes, b_scores, b_cls, s_masks, s_scores, (s_boxes, s_cls)

    if return_mask_scores:
        if calibrate_box_scores and want_masks and masks_out is not None and len(k_scores) > 0 and protos is not None and protos.shape[0] <= 32:
            from .selection import calibrate_coco80_box_scores_numpy, roi_masks_tight_bboxes_and_areas

            m_xyxy, m_areas_f64 = roi_masks_tight_bboxes_and_areas(masks_out)
            k_scores = calibrate_coco80_box_scores_numpy(
                nat_boxes, k_scores, k_cls, m_xyxy, m_areas_f64, mask_scores, k_cls, orig_wh
            )
        return nat_boxes, k_scores, k_cls, masks_out, mask_scores
    return nat_boxes, k_scores, k_cls, masks_out


def _pack_npu_raw_outputs(
    boxes_bnc: np.ndarray,
    scores_bnc: np.ndarray,
    coefs_bnc: np.ndarray | None = None,
    max_det: int = 300,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Convert `SparrowNpuOnnxModel` `[B, N_anch, 4]` + `[B, N_anch, C]` outputs into `[B, K, 6]` detections."""
    bsz, n_anch, _ = boxes_bnc.shape
    k_sel = min(max(1, int(max_det)), n_anch)
    dets_out = np.zeros((bsz, k_sel, 6), dtype=np.float32)
    coefs_out = np.zeros((bsz, k_sel, coefs_bnc.shape[-1]), dtype=np.float32) if coefs_bnc is not None else None
    for b in range(bsz):
        sb = scores_bnc[b]
        cls_ids = np.argmax(sb, axis=-1)
        max_sc = sb[np.arange(n_anch), cls_ids]
        top_idx = np.argsort(-max_sc, kind="stable")[:k_sel]
        dets_out[b, :, :4] = boxes_bnc[b, top_idx]
        dets_out[b, :, 4] = max_sc[top_idx]
        dets_out[b, :, 5] = cls_ids[top_idx].astype(np.float32)
        if coefs_out is not None and coefs_bnc is not None:
            coefs_out[b] = coefs_bnc[b, top_idx]
    return dets_out, coefs_out


class OnnxInferenceBackend:
    """Drop-in ONNX Runtime engine compatible with `AdaptiveInferenceEngine` and `Sparrow("model.onnx")`."""

    is_exported_runtime = True

    def __init__(
        self,
        model_bytes_or_path: bytes | str | Path,
        *,
        device_type: str = "cpu",
        device_id: int | None = None,
        backend: str = "auto",
        imgsz: int | tuple[int, int] | None = None,
        n_threads: int | None = None,
        num_classes: int | None = None,
    ):
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        so.log_severity_level = 3
        if device_type == "cpu":
            nth = n_threads or _physical_cpu_count(16)
            so.intra_op_num_threads = nth
            so.inter_op_num_threads = 1

        providers = select_ort_providers(device_type=device_type, requested_backend=backend, device_id=device_id)
        self.fallback_reason: str | None = None
        src = model_bytes_or_path if isinstance(model_bytes_or_path, bytes) else str(model_bytes_or_path)
        try:
            self.session = ort.InferenceSession(src, sess_options=so, providers=providers)
        except Exception as exc:
            if providers != ["CPUExecutionProvider"]:
                self.session = ort.InferenceSession(src, sess_options=so, providers=["CPUExecutionProvider"])
                detail = str(exc).splitlines()[0][:240] if str(exc) else type(exc).__name__
                self.fallback_reason = f"Accelerator initialization failed ({detail})"
            else:
                raise
        self.metadata = _session_metadata(self.session)
        in_meta = self.session.get_inputs()[0]
        self.input_name = in_meta.name
        self._static_batch = in_meta.shape[0] if (len(in_meta.shape) >= 1 and isinstance(in_meta.shape[0], int)) else None
        if len(in_meta.shape) == 4 and isinstance(in_meta.shape[2], int) and in_meta.shape[2] > 0:
            h_st = int(in_meta.shape[2])
            w_st = int(in_meta.shape[3]) if isinstance(in_meta.shape[3], int) and in_meta.shape[3] > 0 else h_st
            self._static_hw: tuple[int, int] | None = (h_st, w_st)
            self.default_size = int(max(h_st, w_st))
        else:
            self._static_hw = None
            self.default_size = int(max(_parse_imgsz_hw(imgsz or self.metadata.get("imgsz") or 640)))
        self.output_names = [o.name for o in self.session.get_outputs()]
        active_ep = self.session.get_providers()[0] if self.session.get_providers() else "CPUExecutionProvider"
        self.active_tier = f"onnxruntime ({active_ep})"
        requested = providers[0][0] if isinstance(providers[0], tuple) else providers[0]
        preference = backend.strip().lower()
        if preference in ("trt", "tensorrt", "onnx-trt"):
            requested = "TensorrtExecutionProvider"
        wants_accelerator = device_type in ("cuda", "mps") or preference in (
            "cuda", "onnx-cuda", "mps", "coreml", "onnx-coreml", "qnn", "qualcomm",
            "onnx-qnn", "dml", "directml", "onnx-dml", "openvino", "onnx-openvino",
        )
        if self.fallback_reason is None and requested != active_ep:
            self.fallback_reason = f"ONNX Runtime could not activate {requested}"
        elif self.fallback_reason is None and active_ep == "CPUExecutionProvider" and wants_accelerator:
            target = device_type if preference in ("auto", "onnx", "onnxruntime") else preference
            self.fallback_reason = f"No ONNX Runtime accelerator is available for {target}"
        if self.fallback_reason:
            warnings.warn(f"{self.fallback_reason}. Using {active_ep}.", RuntimeWarning, stacklevel=2)
        custom_meta = self.metadata
        try:
            self.default_val_iou: float = float(custom_meta["nms_iou"]) if "nms_iou" in custom_meta else 0.65
        except Exception:
            self.default_val_iou = 0.65
        self.pre_mask_nms_extra: int = 25
        self.jaccard_mask_nms: float = 0.82
        self.separate_segm_list: bool = True
        try:
            meta_nc = int(custom_meta["num_classes"]) if "num_classes" in custom_meta else 0
        except Exception:
            meta_nc = 0
        self.num_classes = int(num_classes or len(custom_meta.get("class_names") or []) or meta_nc or 80)
        self.export_variant: str = str(custom_meta.get("export_variant", ""))
        self.calibrate_box_scores: bool = bool(self.num_classes == 80 and self.export_variant != "tta-2view-flip")

    def run_numpy(self, x_bchw: np.ndarray) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
        arr = np.ascontiguousarray(x_bchw, dtype=np.float32)
        if self._static_batch == 1 and arr.shape[0] > 1:
            outs_per_b = [self.session.run(self.output_names, {self.input_name: arr[i : i + 1]}) for i in range(arr.shape[0])]
            outs = [np.concatenate([o[k] for o in outs_per_b], axis=0) for k in range(len(outs_per_b[0]))]
        else:
            outs = self.session.run(self.output_names, {self.input_name: arr})

        # Auto-detect pure-Conv NPU/WebGPU graph outputs: `(boxes[B,N,4], scores[B,N,C][, coefs[B,N,32], protos])`
        if len(outs) >= 2 and outs[0].ndim == 3 and outs[0].shape[-1] == 4 and outs[1].ndim == 3:
            coefs_raw = outs[2] if len(outs) > 2 else None
            protos_raw = outs[3] if len(outs) > 3 else None
            dets_p, coefs_p = _pack_npu_raw_outputs(outs[0], outs[1], coefs_raw, max_det=300)
            return dets_p, coefs_p, protos_raw

        dets = outs[0]
        coefs = outs[1] if len(outs) > 1 else None
        protos = outs[2] if len(outs) > 2 else None
        return dets, coefs, protos

    def forward_tensor(self, x: Any, allow_graph: bool = True) -> Any:
        if hasattr(x, "detach"):
            arr = x.detach().cpu().numpy()
        else:
            arr = x
        return self.run_numpy(arr)

    @property
    def supports_image_batch(self) -> bool:
        return self._static_batch is None

    def infer_batch_letterboxed(
        self, x_bchw, transforms, orig_whs, *, conf=0.25, iou=0.50, max_det=100, want_masks=True,
    ):
        """Run one dynamic-batch session, then decode each photo in its own coordinate system."""
        outputs = self.forward_tensor(x_bchw)
        img_sz = (int(x_bchw.shape[-2]), int(x_bchw.shape[-1]))
        if len(outputs[0]) != len(orig_whs):
            raise ValueError("ONNX output batch size does not match the number of input photos.")
        return [
            self._decode(
                tuple(a[i:i + 1] if a is not None else None for a in outputs),
                tfm, wh, img_sz, conf, iou, max_det, want_masks, False,
            )
            for i, (tfm, wh) in enumerate(zip(transforms, orig_whs, strict=True))
        ]

    def infer_single_letterboxed(
        self,
        x_1chw: Any,
        transform: tuple[float, float, float, float],
        orig_wh: tuple[int, int],
        *,
        conf: float = 0.25,
        iou: float = 0.50,
        max_det: int = 100,
        want_masks: bool = True,
        sil_alpha: float = 0.0,
        return_mask_scores: bool = False,
    ) -> Any:
        if not hasattr(x_1chw, "shape"):
            x_1chw = np.asarray(x_1chw, dtype=np.float32)
        img_sz = (int(x_1chw.shape[-2]), int(x_1chw.shape[-1]))
        return self._decode(
            self.forward_tensor(x_1chw), transform, orig_wh, img_sz, conf, iou, max_det, want_masks, return_mask_scores
        )

    def _decode(self, outputs, transform, orig_wh, img_sz, conf, iou, max_det, want_masks, return_mask_scores):
        dets, coefs, protos = outputs
        return nms_and_decode_onnx_numpy(
            dets,
            coefs,
            protos,
            transform,
            orig_wh,
            imgsz=img_sz,
            conf_thres=conf,
            iou_thres=iou,
            max_det=max_det,
            want_masks=want_masks,
            return_mask_scores=return_mask_scores,
            pre_mask_nms_extra=self.pre_mask_nms_extra,
            jaccard_mask_nms=self.jaccard_mask_nms,
            return_separate_segm=bool(self.separate_segm_list and return_mask_scores and want_masks),
            calibrate_box_scores=bool(self.calibrate_box_scores and return_mask_scores and want_masks),
        )


def read_sidecar_metadata(artifact_path: Path) -> dict[str, Any]:
    """Read `sparrow_metadata.json` sidecar stored next to OpenVINO `.xml` or TensorRT `.engine` exports."""
    candidates = [
        artifact_path / "sparrow_metadata.json" if artifact_path.is_dir() else artifact_path.with_suffix(".metadata.json"),
        artifact_path.parent / "sparrow_metadata.json",
    ]
    for c in candidates:
        if c.is_file():
            try:
                return json.loads(c.read_text(encoding="utf-8"))
            except Exception:
                pass
    return {}


class OpenVinoInferenceBackend:
    """Native Intel OpenVINO Runtime engine (`Sparrow('sparrow_openvino_model')` or `.xml`)."""

    is_exported_runtime = True

    def __init__(
        self,
        xml_or_dir: str | Path,
        *,
        imgsz: int | tuple[int, int] = 640,
        ov_device: str = "CPU",
        n_threads: int | None = None,
        num_classes: int | None = None,
    ):
        import openvino as ov  # type: ignore

        p = Path(xml_or_dir)
        if p.is_dir():
            xmls = sorted(p.glob("*.xml"))
            if not xmls:
                raise FileNotFoundError(f"No OpenVINO `.xml` model found inside directory: {p}")
            xml_path = xmls[0]
        else:
            xml_path = p

        core = ov.Core()
        ov_model = core.read_model(str(xml_path))
        in_shape = ov_model.inputs[0].get_partial_shape()
        if len(in_shape) == 4 and in_shape[2].is_static:
            h_st = int(in_shape[2].get_length())
            w_st = int(in_shape[3].get_length()) if in_shape[3].is_static else h_st
            self._static_hw: tuple[int, int] | None = (h_st, w_st)
            self.default_size = int(max(h_st, w_st))
        else:
            self._static_hw = None
            self.default_size = int(max(_parse_imgsz_hw(imgsz)))
        self._static_batch = int(in_shape[0].get_length()) if (len(in_shape) >= 1 and in_shape[0].is_static) else None
        env_t = os.environ.get("SPARROW_CPU_THREADS", "").strip()
        eff_thr = n_threads or (int(env_t) if env_t.isdigit() and int(env_t) > 0 else None)
        if ov_device.upper().startswith("CPU"):
            ov_cfg: dict[str, Any] = {"PERFORMANCE_HINT": "LATENCY"}
            if eff_thr is not None:
                ov_cfg["INFERENCE_NUM_THREADS"] = int(eff_thr)
            try:
                self.compiled = core.compile_model(ov_model, ov_device, ov_cfg)
            except Exception:
                self.compiled = core.compile_model(ov_model, ov_device)
        else:
            self.compiled = core.compile_model(ov_model, ov_device)
        self.infer_req = self.compiled.create_infer_request()
        self.num_outputs = len(self.compiled.outputs)
        self.active_tier = f"openvino ({ov_device})"
        ov_meta = read_sidecar_metadata(p)
        try:
            self.default_val_iou: float = float(ov_meta["nms_iou"]) if "nms_iou" in ov_meta else 0.65
        except Exception:
            self.default_val_iou = 0.65
        self.pre_mask_nms_extra: int = 25
        self.jaccard_mask_nms: float = 0.82
        self.separate_segm_list: bool = True
        try:
            ov_nc = int(ov_meta["num_classes"]) if "num_classes" in ov_meta else 0
        except Exception:
            ov_nc = 0
        self.num_classes: int = int(num_classes) if num_classes is not None else ov_nc
        self.export_variant: str = str(ov_meta.get("export_variant", ""))
        self.calibrate_box_scores: bool = bool(self.num_classes == 80 and self.export_variant != "tta-2view-flip")

    def run_numpy(self, x_bchw: np.ndarray) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
        arr = np.ascontiguousarray(x_bchw, dtype=np.float32)
        if self._static_batch == 1 and arr.shape[0] > 1:
            outs_b = []
            for i in range(arr.shape[0]):
                res = self.infer_req.infer([arr[i : i + 1]])
                outs_b.append([np.array(res[self.compiled.outputs[j]], copy=True) for j in range(self.num_outputs)])
            dets = np.concatenate([o[0] for o in outs_b], axis=0)
            coefs = np.concatenate([o[1] for o in outs_b], axis=0) if self.num_outputs > 1 else None
            protos = np.concatenate([o[2] for o in outs_b], axis=0) if self.num_outputs > 2 else None
            return dets, coefs, protos
        res = self.infer_req.infer([arr])
        dets = np.array(res[self.compiled.outputs[0]], copy=True)
        coefs = np.array(res[self.compiled.outputs[1]], copy=True) if self.num_outputs > 1 else None
        protos = np.array(res[self.compiled.outputs[2]], copy=True) if self.num_outputs > 2 else None
        return dets, coefs, protos

    def forward_tensor(self, x: Any, allow_graph: bool = True) -> Any:
        arr = x.detach().cpu().numpy().astype(np.float32) if hasattr(x, "detach") else np.asarray(x, dtype=np.float32)
        return self.run_numpy(arr)

    def infer_single_letterboxed(
        self,
        x_1chw: Any,
        transform: tuple[float, float, float, float],
        orig_wh: tuple[int, int],
        *,
        conf: float = 0.25,
        iou: float = 0.50,
        max_det: int = 100,
        want_masks: bool = True,
        sil_alpha: float = 0.0,
        return_mask_scores: bool = False,
    ) -> Any:
        arr = x_1chw.detach().cpu().numpy().astype(np.float32) if hasattr(x_1chw, "detach") else np.asarray(x_1chw, dtype=np.float32)
        dets, coefs, protos = self.run_numpy(arr)
        return nms_and_decode_onnx_numpy(
            dets, coefs, protos, transform, orig_wh,
            imgsz=(int(arr.shape[-2]), int(arr.shape[-1])), conf_thres=conf, iou_thres=iou, max_det=max_det,
            want_masks=want_masks, return_mask_scores=return_mask_scores,
            pre_mask_nms_extra=self.pre_mask_nms_extra,
            jaccard_mask_nms=self.jaccard_mask_nms,
            return_separate_segm=bool(self.separate_segm_list and return_mask_scores and want_masks),
            calibrate_box_scores=bool(self.calibrate_box_scores and return_mask_scores and want_masks),
        )


class TensorRtEngineBackend:
    """Zero-PyCUDA TensorRT 8.6+/10.x Engine Runner using PyTorch CUDA streams (`Sparrow('sparrow.engine')`)."""

    is_exported_runtime = True

    def __init__(
        self,
        engine_path: str | Path,
        *,
        device: Any = "cuda:0",
        imgsz: int | tuple[int, int] = 640,
        num_classes: int | None = None,
    ):
        import tensorrt as trt  # type: ignore
        import torch

        self.torch = torch
        self.device = torch.device(device if str(device).startswith("cuda") else "cuda:0")
        logger = trt.Logger(trt.Logger.WARNING)
        runtime = trt.Runtime(logger)
        self.trt_engine = runtime.deserialize_cuda_engine(Path(engine_path).read_bytes())
        if self.trt_engine is None:
            raise RuntimeError(f"Failed to deserialize TensorRT engine: {engine_path}")
        self.context = self.trt_engine.create_execution_context()

        dtype_map = {
            trt.float32: torch.float32,
            trt.float16: torch.float16,
            trt.int32: torch.int32,
            trt.int8: torch.int8,
            trt.bool: torch.bool,
        }
        if hasattr(trt, "int64"):
            dtype_map[trt.int64] = torch.int64

        self.input_name = ""
        self.input_dtype = torch.float32
        self._static_hw: tuple[int, int] | None = None
        def_hw = _parse_imgsz_hw(imgsz)
        self.output_specs: list[tuple[str, Any]] = []
        for i in range(self.trt_engine.num_io_tensors):
            name = self.trt_engine.get_tensor_name(i)
            mode = self.trt_engine.get_tensor_mode(name)
            tdtype = dtype_map.get(self.trt_engine.get_tensor_dtype(name), torch.float32)
            if mode == trt.TensorIOMode.INPUT:
                self.input_name = name
                self.input_dtype = tdtype
                shp = tuple(self.trt_engine.get_tensor_shape(name))
                if len(shp) == 4 and shp[2] > 0:
                    h_st = int(shp[2])
                    w_st = int(shp[3]) if shp[3] > 0 else h_st
                    self._static_hw = (h_st, w_st)
                    def_hw = (h_st, w_st)
            else:
                self.output_specs.append((name, tdtype))

        self.active_tier = "tensorrt-engine"
        self.default_size = int(max(def_hw))
        self._cached_buffers: dict[tuple[int, ...], tuple[Any, list[Any]]] = {}
        trt_meta = read_sidecar_metadata(Path(engine_path))
        try:
            self.default_val_iou: float = float(trt_meta["nms_iou"]) if "nms_iou" in trt_meta else 0.65
        except Exception:
            self.default_val_iou = 0.65
        self.pre_mask_nms_extra: int = 25
        self.jaccard_mask_nms: float = 0.82
        self.separate_segm_list: bool = True
        try:
            trt_nc = int(trt_meta["num_classes"]) if "num_classes" in trt_meta else 0
        except Exception:
            trt_nc = 0
        self.num_classes: int = int(num_classes) if num_classes is not None else trt_nc
        self.export_variant: str = str(trt_meta.get("export_variant", ""))
        self.calibrate_box_scores: bool = bool(self.num_classes == 80 and self.export_variant != "tta-2view-flip")

    def _run_cuda_tensor(self, x: Any) -> list[Any]:
        torch = self.torch
        if not isinstance(x, torch.Tensor):
            x = torch.from_numpy(np.asarray(x, dtype=np.float32))
        in_shape = tuple(int(d) for d in x.shape)
        cached = self._cached_buffers.get(in_shape)
        if cached is None:
            self.context.set_input_shape(self.input_name, in_shape)
            with torch.inference_mode(False):
                in_buf = torch.empty(in_shape, dtype=self.input_dtype, device=self.device)
                out_bufs = []
                for oname, odtype in self.output_specs:
                    oshape = tuple(int(d) for d in self.context.get_tensor_shape(oname))
                    out_bufs.append(torch.empty(oshape, dtype=odtype, device=self.device))
            self._cached_buffers[in_shape] = (in_buf, out_bufs)
        else:
            in_buf, out_bufs = cached
            self.context.set_input_shape(self.input_name, in_shape)

        with torch.no_grad():
            in_buf.copy_(x.to(device=self.device, dtype=self.input_dtype, non_blocking=True))
        self.context.set_tensor_address(self.input_name, int(in_buf.data_ptr()))
        for (oname, _), obuf in zip(self.output_specs, out_bufs):
            self.context.set_tensor_address(oname, int(obuf.data_ptr()))
        stream_ptr = torch.cuda.current_stream(self.device).cuda_stream
        ok = self.context.execute_async_v3(stream_ptr)
        if not ok:
            raise RuntimeError("TensorRT execute_async_v3 returned False.")
        return out_bufs

    def forward_tensor(self, x: Any, allow_graph: bool = True) -> Any:
        torch = self.torch
        if not isinstance(x, torch.Tensor):
            x = torch.from_numpy(np.asarray(x, dtype=np.float32))
        in_shape = tuple(int(d) for d in self.trt_engine.get_tensor_shape(self.input_name))
        if len(in_shape) >= 1 and in_shape[0] == 1 and x.shape[0] > 1:
            outs = [self._run_cuda_tensor(x[i : i + 1]) for i in range(x.shape[0])]
            return tuple(torch.cat([o[j] for o in outs], dim=0) for j in range(len(self.output_specs)))
        return tuple(self._run_cuda_tensor(x))

    def infer_single_letterboxed(
        self,
        x_1chw: Any,
        transform: tuple[float, float, float, float],
        orig_wh: tuple[int, int],
        *,
        conf: float = 0.25,
        iou: float = 0.50,
        max_det: int = 100,
        want_masks: bool = True,
        sil_alpha: float = 0.0,
        return_mask_scores: bool = False,
    ) -> Any:
        out_bufs = self._run_cuda_tensor(x_1chw)
        dets = out_bufs[0].float().cpu().numpy()
        coefs = out_bufs[1].float().cpu().numpy() if len(out_bufs) > 1 else None
        protos = out_bufs[2].float().cpu().numpy() if len(out_bufs) > 2 else None
        img_sz = (int(x_1chw.shape[-2]), int(x_1chw.shape[-1]))
        return nms_and_decode_onnx_numpy(
            dets, coefs, protos, transform, orig_wh,
            imgsz=img_sz, conf_thres=conf, iou_thres=iou, max_det=max_det,
            want_masks=want_masks, return_mask_scores=return_mask_scores,
            pre_mask_nms_extra=self.pre_mask_nms_extra,
            jaccard_mask_nms=self.jaccard_mask_nms,
            return_separate_segm=bool(self.separate_segm_list and return_mask_scores and want_masks),
            calibrate_box_scores=bool(self.calibrate_box_scores and return_mask_scores and want_masks),
        )

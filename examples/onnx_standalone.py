#!/usr/bin/env python3
"""Zero-PyTorch Standalone ONNX Runtime Inference for Sparrow (`numpy` + `Pillow` + `onnxruntime` ONLY).

Drop this single file into any lightweight production container, edge box, or microservice where
installing PyTorch is unwanted. Supports FP32, FP16 (`half=True`), and INT8 (`int8=True`) `.onnx` exports
for both `detect` and `segment` (with native-resolution ROI instance masks and self-describing class names).

Usage:
    pip install onnxruntime numpy pillow
    python onnx_standalone.py --model sparrow.onnx --source street.jpg --output pred.jpg
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import time
import warnings
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps
import onnxruntime as ort


def _physical_threads(max_threads: int = 16) -> int:
    env_t = os.environ.get("SPARROW_CPU_THREADS", "").strip()
    if env_t.isdigit() and int(env_t) > 0:
        return min(max_threads, int(env_t))
    try:
        sys_cpus = Path("/sys/devices/system/cpu")
        if sys_cpus.is_dir():
            groups = {
                s.read_text(encoding="utf-8").strip()
                for s in sys_cpus.glob("cpu[0-9]*/topology/thread_siblings_list")
            } - {""}
            if groups:
                return min(max_threads, len(groups))
    except Exception:
        pass
    logical = os.cpu_count() or 4
    mach = platform.machine().lower()
    n_phys = logical if ("arm" in mach or "aarch64" in mach) else max(1, logical // 2)
    return min(max_threads, max(1, n_phys))

PALETTE = (
    (16, 185, 129), (56, 189, 248), (245, 158, 11), (244, 63, 94), (168, 85, 247),
    (34, 197, 94), (251, 113, 133), (59, 130, 246), (234, 179, 8), (20, 184, 166),
)


class StandaloneSparrowOnnx:
    """Self-contained zero-PyTorch Sparrow ONNX runner."""

    def __init__(
        self,
        onnx_path: str | Path,
        *,
        device: str = "auto",
        providers: list[str] | None = None,
        threads: int | None = None,
    ):
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        so.log_severity_level = 3
        so.intra_op_num_threads = threads or _physical_threads(16)
        avail = set(ort.get_available_providers())
        dev_low = device.strip().lower()
        self._auto_path = Path(onnx_path).resolve() if dev_low == "auto" and providers is None else None
        self._options = so
        if providers is None:
            if dev_low == "cpu":
                providers = [p for p in ("OpenVINOExecutionProvider", "CPUExecutionProvider") if p in avail] or [
                    "CPUExecutionProvider"
                ]
            else:
                providers = [
                    p
                    for p in (
                        "CUDAExecutionProvider",
                        "ROCMExecutionProvider",
                        "OpenVINOExecutionProvider",
                        "CoreMLExecutionProvider",
                        "CPUExecutionProvider",
                    )
                    if p in avail
                ] or ["CPUExecutionProvider"]
                # The GPU wheel advertises TensorRT even when its SDK is absent.
                if dev_low in ("trt", "tensorrt") and "TensorrtExecutionProvider" in avail:
                    providers.insert(0, "TensorrtExecutionProvider")
        if "CUDAExecutionProvider" in providers and hasattr(ort, "preload_dlls"):
            ort.preload_dlls()
        self.session = ort.InferenceSession(str(onnx_path), sess_options=so, providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        in_shape = self.session.get_inputs()[0].shape
        self.in_h = int(in_shape[2]) if len(in_shape) == 4 and isinstance(in_shape[2], int) else 640
        self.in_w = int(in_shape[3]) if len(in_shape) == 4 and isinstance(in_shape[3], int) else self.in_h
        self.imgsz = max(self.in_h, self.in_w)

        meta = self.session.get_modelmeta().custom_metadata_map or {}
        names_raw = meta.get("class_names")
        self.class_names: list[str] = json.loads(names_raw) if names_raw else [f"class_{i}" for i in range(80)]
        self.names: dict[int, str] = {i: nm for i, nm in enumerate(self.class_names)}
        self.task = meta.get("task", "segment")
        self.max_det = int(meta.get("max_det", 100))
        default = 0.38 if len(self.class_names) == 80 else 0.25
        self.predict_conf = float(meta.get("predict_conf", default))
        if not 0 <= self.predict_conf <= 1:
            self.predict_conf = default

    def __call__(
        self,
        image: str | Path | Image.Image,
        conf: float | None = None,
        iou: float = 0.50,
        masks: bool = True,
        max_det: int = 100,
    ) -> dict:
        conf = self.predict_conf if conf is None else float(conf)
        cap = max(1, int(max_det))
        if isinstance(image, Image.Image):
            raw_im = image
        else:
            with Image.open(image) as opened:
                raw_im = opened.copy()
        try:
            raw_im = ImageOps.exif_transpose(raw_im)
        except Exception:
            pass
        im = raw_im.convert("RGB")
        orig_w, orig_h = im.size
        in_h, in_w = self.in_h, self.in_w
        r = min(in_w / max(1.0, orig_w), in_h / max(1.0, orig_h))
        nw, nh = max(1, round(orig_w * r)), max(1, round(orig_h * r))
        left, top = (in_w - nw) // 2, (in_h - nh) // 2
        canvas = np.full((in_h, in_w, 3), 114, dtype=np.uint8)
        resized = im if (nw, nh) == (orig_w, orig_h) else im.resize((nw, nh), Image.Resampling.BILINEAR)
        canvas[top : top + nh, left : left + nw] = np.asarray(resized, dtype=np.uint8)
        x = np.ascontiguousarray(canvas.transpose(2, 0, 1)[None], dtype=np.float32) * (1.0 / 255.0)

        t0 = time.perf_counter()
        try:
            outs = self.session.run(None, {self.input_name: x})
        except Exception as exc:
            # Some CUDA builds discover a missing cuDNN only at the first convolution.
            if self._auto_path is None or self.session.get_providers()[0] == "CPUExecutionProvider":
                raise
            cpu = ort.InferenceSession(str(self._auto_path), sess_options=self._options, providers=["CPUExecutionProvider"])
            outs = cpu.run(None, {self.input_name: x})
            warnings.warn(f"Accelerator inference failed ({exc}). Using CPU for this session.", RuntimeWarning, stacklevel=2)
            self.session = cpu
        infer_ms = (time.perf_counter() - t0) * 1000.0

        if len(outs) >= 2 and outs[0].ndim == 3 and outs[0].shape[-1] == 4 and outs[1].ndim == 3:
            # Pure-Conv NPU/WebGPU ONNX graph (`boxes [1, N, 4]`, `scores [1, N, C]`)
            b_raw, s_raw = outs[0][0], outs[1][0]
            cls_ids = np.argmax(s_raw, axis=-1)
            max_sc = s_raw[np.arange(len(s_raw)), cls_ids]
            k_top = min(max(300, cap), len(max_sc))
            top_i = np.argsort(-max_sc, kind="stable")[:k_top]
            dets = np.column_stack((b_raw[top_i], max_sc[top_i], cls_ids[top_i].astype(np.float32)))
            coefs = outs[2][0][top_i] if len(outs) > 2 else None
            protos = outs[3][0] if len(outs) > 3 else None
        else:
            dets = outs[0][0]
            coefs = outs[1][0] if len(outs) > 1 else None
            protos = outs[2][0] if len(outs) > 2 else None

        provider = self.session.get_providers()[0] if self.session.get_providers() else "CPUExecutionProvider"
        # A box wholly inside letterbox padding must not consume a detection slot.
        keep_c = (dets[:, 4] >= min(conf, 0.05)) & np.isfinite(dets).all(axis=1)
        keep_c &= np.maximum(dets[:, 0], left) < np.minimum(dets[:, 2], left + nw)
        keep_c &= np.maximum(dets[:, 1], top) < np.minimum(dets[:, 3], top + nh)
        if not np.any(keep_c & (dets[:, 4] >= conf)):
            return {
                "boxes": np.zeros((0, 4), np.float32),
                "scores": np.zeros((0,), np.float32),
                "classes": np.zeros((0,), np.int64),
                "masks": None,
                "orig_shape": (orig_h, orig_w),
                "provider": provider,
                "latency_ms": round(infer_ms, 2),
                "infer_ms": round(infer_ms, 2),
                "image": im,
            }

        cb, cs, cc = dets[keep_c, :4], dets[keep_c, 4], np.rint(dets[keep_c, 5]).astype(np.int64)
        ck = coefs[keep_c] if coefs is not None else None
        order = np.argsort(-cs, kind="stable")
        if conf > 0.01 and len(order) > 1:
            # Match the SDK's best-label choice for the same raw coordinates.
            _, first = np.unique(cb[order], axis=0, return_index=True)
            order = order[np.sort(first)]
        cb, cs, cc = cb[order], cs[order], cc[order]
        if ck is not None:
            ck = ck[order]

        areas = np.maximum(0.0, cb[:, 2] - cb[:, 0]) * np.maximum(0.0, cb[:, 3] - cb[:, 1])
        sup = np.zeros(len(cb), dtype=bool)
        keep: list[int] = []
        n_cb = len(cb)
        for i in range(n_cb):
            if sup[i]:
                continue
            if cs[i] >= conf:
                keep.append(i)
                if len(keep) >= cap:
                    break
            if i + 1 < n_cb:
                rel_same = (~sup[i + 1 :]) & (cc[i + 1 :] == cc[i])
                if np.any(rel_same):
                    ri = np.flatnonzero(rel_same) + (i + 1)
                    inter = np.maximum(0.0, np.minimum(cb[i, 2], cb[ri, 2]) - np.maximum(cb[i, 0], cb[ri, 0])) * np.maximum(
                        0.0, np.minimum(cb[i, 3], cb[ri, 3]) - np.maximum(cb[i, 1], cb[ri, 1])
                    )
                    sup[ri[inter / np.maximum(1e-6, areas[i] + areas[ri] - inter) > iou]] = True

        idx = np.asarray(keep, dtype=np.int64)
        kb, ks, kc = cb[idx].copy(), cs[idx].copy(), cc[idx].copy()
        kk = ck[idx].copy() if ck is not None else None
        if len(cb) > 1:
            same_c = kc[:, None] == cc[None, :]
            ix1 = np.maximum(kb[:, None, 0], cb[None, :, 0])
            iy1 = np.maximum(kb[:, None, 1], cb[None, :, 1])
            ix2 = np.minimum(kb[:, None, 2], cb[None, :, 2])
            iy2 = np.minimum(kb[:, None, 3], cb[None, :, 3])
            inter_v = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
            ious_v = inter_v / np.maximum(1e-6, areas[idx][:, None] + areas[None, :] - inter_v)
            rel_cs = cs[None, :] / np.maximum(1e-12, ks[:, None])
            bw = np.where(same_c & (ious_v >= 0.65), (rel_cs ** 4) * (ious_v ** 4), 0.0)
            bw_sum = bw.sum(axis=1, keepdims=True)
            kb = np.where(bw_sum > 0.0, (bw @ cb) / np.maximum(1e-9, bw_sum), kb).astype(np.float32)
            if kk is not None and ck is not None:
                cw = np.where(same_c & (ious_v >= 0.75), rel_cs ** 6, 0.0)
                cw_sum = cw.sum(axis=1, keepdims=True)
                kk = np.where(cw_sum > 0.0, (cw @ ck) / np.maximum(1e-9, cw_sum), kk).astype(np.float32)
        sx, sy = nw / max(1.0, orig_w), nh / max(1.0, orig_h)
        nat = np.stack([
            np.clip((kb[:, 0] - left) / sx, 0, orig_w),
            np.clip((kb[:, 1] - top) / sy, 0, orig_h),
            np.clip((kb[:, 2] - left) / sx, 0, orig_w),
            np.clip((kb[:, 3] - top) / sy, 0, orig_h),
        ], axis=-1).astype(np.float32)

        mask_arr = None
        if masks and self.task == "segment" and kk is not None and protos is not None:
            _, ph, pw = protos.shape
            psx, psy = pw / self.in_w, ph / self.in_h
            mask_arr = np.zeros((len(nat), orig_h, orig_w), dtype=bool)
            phwc = protos.transpose(1, 2, 0)
            for i in range(len(nat)):
                ix1, iy1, ix2, iy2 = [int(np.ceil(float(v) - 0.5)) for v in nat[i]]
                px1, py1, px2, py2 = max(0, int(kb[i, 0] * psx) - 1), max(0, int(kb[i, 1] * psy) - 1), min(pw, int(np.ceil(kb[i, 2] * psx)) + 1), min(ph, int(np.ceil(kb[i, 3] * psy)) + 1)
                if ix2 > ix1 and iy2 > iy1 and px2 > px1 and py2 > py1:
                    logits = phwc[py1:py2, px1:px2] @ kk[i]
                    warped = Image.fromarray(logits.astype(np.float32)).transform(
                        (ix2 - ix1, iy2 - iy1), Image.Transform.EXTENT,
                        ((ix1 * sx + left) * psx - px1, (iy1 * sy + top) * psy - py1, (ix2 * sx + left) * psx - px1, (iy2 * sy + top) * psy - py1),
                        resample=Image.Resampling.BILINEAR,
                    )
                    mask_arr[i, iy1:iy2, ix1:ix2] = np.asarray(warped) > np.log(0.47 / 0.53)

        return {
            "boxes": nat,
            "scores": ks,
            "classes": kc,
            "masks": mask_arr,
            "orig_shape": (orig_h, orig_w),
            "provider": provider,
            "latency_ms": round(infer_ms, 2),
            "infer_ms": round(infer_ms, 2),
            "image": im,
        }

    def render(self, image: Image.Image | None, out: dict) -> Image.Image:
        im = (image if image is not None else out["image"]).convert("RGB").copy()
        if out["masks"] is not None and len(out["masks"]) > 0:
            arr = np.asarray(im, dtype=np.float32).copy()
            for i, m in enumerate(out["masks"]):
                col_f = np.array(PALETTE[int(out["classes"][i]) % len(PALETTE)], np.float32)
                arr[m] = 0.60 * arr[m] + 0.40 * col_f
            im = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
        draw = ImageDraw.Draw(im)
        for box, sc, cid in zip(out["boxes"], out["scores"], out["classes"]):
            col = PALETTE[int(cid) % len(PALETTE)]
            draw.rectangle(tuple(box.tolist()), outline=col, width=2)
            name = self.names.get(int(cid), f"class_{int(cid)}")
            draw.text((box[0] + 3, max(0, box[1] - 14)), f"{name} {sc:.2f}", fill=col)
        return im


def main() -> None:
    ap = argparse.ArgumentParser(description="Zero-PyTorch Sparrow ONNX Standalone Runner")
    ap.add_argument("--model", required=True, help="Path to exported .onnx file")
    ap.add_argument("--source", required=True, help="Input image file")
    ap.add_argument("--device", default="auto", help="Execution device: auto, cpu or tensorrt")
    ap.add_argument("--conf", type=float, help="Use the graph default unless specified")
    ap.add_argument("--iou", type=float, default=0.50)
    ap.add_argument("--max-det", type=int, default=100)
    ap.add_argument("--output", default="onnx_prediction.jpg")
    args = ap.parse_args()

    runner = StandaloneSparrowOnnx(args.model, device=args.device)
    conf = runner.predict_conf if args.conf is None else args.conf
    print(f"{runner.in_w}x{runner.in_h} · confidence {conf:g} · NMS IoU {args.iou:g}")
    out = runner(args.source, conf=args.conf, iou=args.iou, max_det=args.max_det)
    im = runner.render(out["image"], out)
    im.save(args.output)
    print(f"Saved {len(out['boxes'])} detections ({out['infer_ms']} ms via {out['provider']}) -> {args.output}")


if __name__ == "__main__":
    main()

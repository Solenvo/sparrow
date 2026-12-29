"""High-Level Python SDK for Sparrow (`from sparrow import Sparrow`)."""

from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor
import glob
import io
import json
from pathlib import Path
import tempfile
import threading
import time
import urllib.request
from urllib.parse import urlsplit
from typing import Any, Iterator
import warnings

import numpy as np
from PIL import Image
import torch

from ._video_urls import youtube_video_id
from .backends import AdaptiveInferenceEngine, align_imgsz, doctor_report
from .data import letterbox, orient_image
from .datasets import IMAGE_EXTS, audit_dataset, resolve_dataset, split_dataset
from .evaluator import evaluate_split, infer_pil_advanced
from .hub import (
    COCO80_CATEGORY_IDS,
    COCO80_NAMES,
    MODEL_REGISTRY,
    download_hub_checkpoint,
    load_sparrow_model,
    pretrained_filenames,
    validate_checkpoint_filename,
)
from .onnx_hyper_export import SparrowFlipOnnxModel, SparrowHyperOnnxModel, SparrowNpuOnnxModel, _select_dense_class
from .onnx_runtime import (
    OnnxInferenceBackend,
    OpenVinoInferenceBackend,
    TensorRtEngineBackend,
    optimize_and_quantize_onnx,
    read_sidecar_metadata,
)
from .results import (
    Boxes, Masks, PredictionResult, _bgr_image, candidate_limit, filter_raw_detections, prediction_filename,
)
from .tracker import SparrowTracker
from .trainer import run_training
from .ui import AdaptiveProgressBar
from .utils import atomic_save, resolve_device, write_json
from .video import (
    FastFramePreprocessor,
    compute_letterbox_shape,
    is_live_stream_source,
    is_video_or_stream_source,
    iter_hyper_video,
    resolve_rect_flag,
)
from .workflows import autolabel_folder


def _exif_rgb(im: Image.Image) -> Image.Image:
    """Apply smartphone EXIF orientation transpose if present before converting to RGB."""
    oriented = orient_image(im)
    # exif_transpose already owns a copy, including for an upright RGB photo.
    if oriented.mode == "RGB" and oriented is not im:
        return oriented
    return oriented.convert("RGB")


def _save_image_outputs(
    result: PredictionResult, path: Path, save: bool, save_json: bool, save_crop: bool, *,
    save_cutout: bool = False, json_masks: bool = False,
) -> None:
    if save:
        if result.path and "://" not in result.path and path.is_file() and path.samefile(result.path):
            raise ValueError(f"Output would overwrite the source image {path}. Choose a different output path.")
        result.save(path)
    if save_json:
        write_json(result.to_dict(include_masks=json_masks), path.with_suffix(".json"))
    if save_crop and len(result):
        result.save_crops(path.parent / "crops", file_stem=path.stem)
    if save_cutout and len(result):
        result.save_crops(path.parent / "cutouts", file_stem=path.stem, mask_cutout=True)


def _calibration_images(data: str | Path) -> list[Path]:
    """Honor split manifests even when train, validation and test share an image directory."""
    src = Path(data).expanduser()
    if src.is_dir():
        src = next((src / f for f in ("dataset.yaml", "data.yaml", "dataset.yml", "data.yml") if (src / f).is_file()), src)
    if src.is_dir():
        paths = sorted(f for f in src.rglob("*") if f.is_file() and f.suffix.lower() in IMAGE_EXTS)
    else:
        dataset = resolve_dataset(data if not src.is_file() else src, _splits=("train", "val"))
        split = dataset.splits.get("train") or dataset.splits.get("val")
        if split is None:
            raise ValueError("INT8 calibration requires a training or validation split.")
        images = json.loads(split.annotations_json.read_text(encoding="utf-8"))["images"]
        paths = [split.images_dir / row["file_name"] for row in images]
    paths = [p for p in paths if p.is_file()]
    if not paths:
        raise ValueError(f"No images found for INT8 calibration in {src}.")
    return paths[:128]


def _image_array_u8(arr: np.ndarray) -> np.ndarray:
    """Normalize grayscale, RGB/BGR and four-channel arrays before either input path."""
    if arr.ndim not in (2, 3) or arr.size == 0 or (arr.ndim == 3 and arr.shape[2] not in (1, 3, 4)):
        raise ValueError(f"Expected a non-empty HW, HWC1, HWC3 or HWC4 image, got {arr.shape}")
    if arr.dtype != np.uint8:
        scale = 255.0 if float(arr.max()) <= 1.05 else 1.0
        arr = np.clip(arr * scale, 0, 255).astype(np.uint8)
    if arr.ndim == 2:
        arr = arr[:, :, None]
    if arr.shape[2] == 1:
        return np.repeat(arr, 3, axis=2)
    if arr.shape[2] == 4:
        return np.ascontiguousarray(arr[:, :, :3])
    return arr


def _source_items(source: Any) -> Iterator[tuple[Any, str | None]]:
    """Plan paths before any writes. Keep pixels encoded until the owning batch needs them."""
    if isinstance(source, (list, tuple)):
        for item in source:
            yield from _source_items(item)
    elif isinstance(source, torch.Tensor) and source.ndim == 4:
        for i in range(len(source)):
            yield source[i], None
    elif isinstance(source, (Image.Image, np.ndarray, torch.Tensor)):
        yield source, None
    elif isinstance(source, (str, Path)):
        s = str(source)
        if s.startswith(("http://", "https://")):
            address = urlsplit(s)
            display = address._replace(netloc=address.netloc.rsplit("@", 1)[-1], query="", fragment="")
            yield s, display.geturl()
            return
        path = Path(s).expanduser()
        if path.is_file():
            absolute = path.resolve()
            yield absolute, str(absolute)
            return
        if path.is_dir():
            paths = path.rglob("*")
        else:
            paths = (Path(m) for m in glob.iglob(str(path), recursive=True))
        files = sorted(f for f in paths if f.suffix.lower() in IMAGE_EXTS and f.is_file())
        if not files and not path.is_dir():
            raise FileNotFoundError(f"Input source not found: {source}")
        for f in files:
            absolute = f.resolve()
            yield absolute, str(absolute)
    else:
        raise TypeError(f"Unsupported input source type: {type(source)}")


def _open_image(source: Any, bgr: bool) -> Image.Image:
    if isinstance(source, Path):
        with Image.open(source) as image:
            return _exif_rgb(image)
    if isinstance(source, str):
        req = urllib.request.Request(source, headers={"User-Agent": "sparrow-vision/1.0"})
        with urllib.request.urlopen(req, timeout=20) as response:
            raw = response.read()
        with Image.open(io.BytesIO(raw)) as image:
            return _exif_rgb(image)
    if isinstance(source, Image.Image):
        return _exif_rgb(source)
    if isinstance(source, torch.Tensor):
        t = source.detach().cpu()
        if t.ndim not in (2, 3):
            raise ValueError(f"Expected an HW, CHW or BCHW image tensor, got {tuple(t.shape)}")
        if t.ndim == 3 and t.shape[0] in (1, 3, 4):
            t = t.permute(1, 2, 0)
        source = (t.float() if t.dtype == torch.bfloat16 else t).numpy()
    arr = _image_array_u8(source)
    return _bgr_image(arr) if bgr else Image.fromarray(arr)


def _image_predictions(
    items, eng, batch, bgr, *, imgsz, mode, conf, iou, max_det, want_masks, slice_size, overlap,
):
    """Keep the original single-photo math unless a runtime supports a dynamic photo batch."""
    if not items:
        return
    standard = mode.strip().lower() in ("standard", "single", "fast")
    width = min(len(items), max(1, int(batch)), 32)
    group_size = width if standard and getattr(eng, "supports_image_batch", False) else 1
    options = dict(conf=conf, iou=iou, max_det=max_det, want_masks=want_masks)
    # Never send mutable PIL handles, CUDA inputs or URL clients across threads.
    # Limit the queue even when the caller asks for a very large batch.
    pool = None
    pending = deque()
    if width > 1 and all(isinstance(item[0], Path) for item in items):
        pool = ThreadPoolExecutor(max_workers=min(width, 4), thread_name_prefix="SparrowImage")
    try:
        if pool:
            ahead = min(width, 4)
            pending.extend(pool.submit(_open_image, f, bgr) for f, _ in items[:ahead])
        for start in range(0, len(items), group_size):
            group = items[start:start + group_size]
            photos = []
            for i, (src, _) in enumerate(group, start):
                if pool:
                    photos.append(pending.popleft().result())
                    if i + ahead < len(items):
                        pending.append(pool.submit(_open_image, items[i + ahead][0], bgr))
                else:
                    photos.append(_open_image(src, bgr))
            # Keep prediction timings comparable with earlier releases, which
            # loaded the file and applied EXIF orientation before starting the timer.
            t0 = time.perf_counter()
            if len(group) == 1:
                prediction = infer_pil_advanced(
                    eng, photos[0], imgsz=imgsz, mode=mode, slice_size=slice_size, overlap=overlap, **options,
                )
                yield photos[0], group[0][1], prediction, time.perf_counter() - t0, 1
                continue
            canvases, transforms = zip(*(letterbox(photo, imgsz) for photo in photos))
            x = torch.from_numpy(np.stack([np.asarray(c) for c in canvases])).permute(0, 3, 1, 2).float().div_(255)
            predictions = eng.infer_batch_letterboxed(x, transforms, [im.size for im in photos], **options)
            seconds = (time.perf_counter() - t0) / len(group)
            del canvases, x
            for photo, (_, path), pred in zip(photos, group, predictions, strict=True):
                yield photo, path, pred, seconds, len(group)
            del predictions
    finally:
        if pool is not None:
            pool.shutdown(wait=True, cancel_futures=True)


class Sparrow:
    """Unified interface for Sparrow detection, instance segmentation, training, validation, and export.

    Examples:
        >>> from sparrow import Sparrow
        >>> model = Sparrow()                              # Flagship Sparrow (2.72M, COCO-80)
        >>> results = model("image.jpg", save=True)        # Run inference on file, dir, PIL, numpy, or URL
        >>> model.train(data="dataset.yaml", epochs=30)    # Fine-tune on any COCO, YOLO, or VOC dataset
        >>> metrics = model.val(data="dataset.yaml")       # Evaluate under COCO, YOLO, and F1@0.5 standards
        >>> model.export(format="onnx")                    # Export Zero-ScatterND Opset-17 ONNX
    """

    def __init__(
        self,
        model: str | Path = "sparrow",
        *,
        task: str | None = None,
        device: str | torch.device = "auto",
        backend: str = "auto",
        pretrained: bool = True,
        num_classes: int | None = None,
        class_names: list[str] | None = None,
        fp16: bool = True,
        quiet: bool = False,
        verify_hash: bool = True,
        allow_unsafe_pickle: bool = False,
    ):
        self.model_spec = str(model)
        self._requested_task = task
        self.device = resolve_device(device)
        self.backend_pref = backend
        self.fp16 = bool(fp16)
        self.quiet = bool(quiet)
        self._engine: Any = None
        self._tracker: SparrowTracker | None = None
        self._tracker_classes: set[int] | None = None
        self._fast_preproc: FastFramePreprocessor | None = None
        self._predict_lock = threading.RLock()

        p_cand = Path(model).expanduser()
        suffix = p_cand.suffix.lower()
        is_ov_dir = p_cand.is_dir() and any(p_cand.glob("*.xml"))
        if p_cand.is_dir() and not is_ov_dir:
            for hf_name in (*pretrained_filenames(p_cand.name), "best.pt"):
                cand_f = p_cand / hf_name
                if cand_f.is_file():
                    model = cand_f
                    p_cand = cand_f
                    suffix = p_cand.suffix.lower()
                    break
        if (p_cand.is_file() and suffix in (".onnx", ".xml", ".engine", ".plan")) or is_ov_dir:
            self.model = None
            if suffix == ".onnx" and not is_ov_dir:
                self._engine = OnnxInferenceBackend(
                    p_cand,
                    device_type=self.device.type,
                    device_id=self.device.index,
                    backend=self.backend_pref,
                    num_classes=len(class_names) if class_names else num_classes,
                )
                ext_meta = self._engine.metadata
            else:
                ext_meta = read_sidecar_metadata(p_cand)
            nc = int(num_classes or ext_meta.get("num_classes") or (len(class_names) if class_names else len(ext_meta.get("class_names") or COCO80_NAMES)))
            c_names = list(class_names or ext_meta.get("class_names") or (COCO80_NAMES if nc == 80 else [f"class_{i}" for i in range(nc)]))
            cat_ids = list(ext_meta.get("category_ids") or (COCO80_CATEGORY_IDS if nc == 80 and c_names == COCO80_NAMES else list(range(nc))))
            eff_task = str(task or ext_meta.get("task") or "segment")
            raw_sz = ext_meta.get("imgsz") or 640
            def_sz: int | tuple[int, int] = (
                (int(raw_sz[0]), int(raw_sz[1]))
                if isinstance(raw_sz, (list, tuple)) and len(raw_sz) == 2
                else int(raw_sz)
            )
            self.metadata = {
                "source": str(p_cand.resolve()),
                "preset": str(ext_meta.get("preset") or p_cand.stem),
                "status": "exported",
                "export_variant": ext_meta.get("export_variant"),
                "predict_conf": ext_meta.get("predict_conf"),
                "task": eff_task,
                "num_classes": len(c_names),
                "class_names": c_names,
                "category_ids": cat_ids,
                "imgsz": list(def_sz) if isinstance(def_sz, tuple) else def_sz,
                "is_deployed": True,
            }
            self.names: dict[int, str] = {i: nm for i, nm in enumerate(c_names)}
            self.category_ids: list[int] = cat_ids
            self.task: str = eff_task
            if suffix == ".xml" or is_ov_dir:
                ov_dev = "GPU" if self.device.type == "cuda" and self.backend_pref.lower() == "gpu" else "CPU"
                self._engine = OpenVinoInferenceBackend(
                    p_cand,
                    imgsz=def_sz,
                    ov_device=ov_dev,
                    num_classes=len(c_names),
                )
            elif suffix in (".engine", ".plan"):
                self._engine = TensorRtEngineBackend(
                    p_cand,
                    device=self.device,
                    imgsz=def_sz,
                    num_classes=len(c_names),
                )
            return

        self.model, self.metadata = load_sparrow_model(
            model,
            num_classes=num_classes,
            class_names=class_names,
            task=task,
            pretrained=pretrained,
            device=self.device,
            quiet=quiet,
            verify_hash=verify_hash,
            allow_unsafe_pickle=allow_unsafe_pickle,
        )
        self.names = {i: nm for i, nm in enumerate(self.metadata["class_names"])}
        self.category_ids = list(self.metadata["category_ids"])
        self.task = str(self.metadata["task"])

    @property
    def engine(self) -> Any:
        if self._engine is None:
            self._engine = AdaptiveInferenceEngine(
                self.model,
                device=self.device,
                backend=self.backend_pref,
                fp16=self.fp16,
            )
            self._engine._calibrate_boxes = list(self.names.values()) == COCO80_NAMES
        return self._engine

    def to(self, device: str | torch.device) -> "Sparrow":
        target = resolve_device(device)
        with self._predict_lock:
            if self.model is not None:
                self.model = self.model.to(target)
                self._engine = None
            elif isinstance(self._engine, OnnxInferenceBackend) and target != self.device:
                # Provider selection is fixed at session creation. Commit the
                # new session and device together only if initialization succeeds.
                self._engine = OnnxInferenceBackend(
                    self.metadata["source"],
                    device_type=target.type,
                    device_id=target.index,
                    backend="cpu" if target.type == "cpu" else self.backend_pref,
                    imgsz=self.metadata["imgsz"],
                    num_classes=len(self.names),
                )
            self.device = target
            self._fast_preproc = None
        return self

    def reset_tracker(self) -> None:
        """Clear persistent ByteTrack state across streams."""
        if self._tracker is not None:
            self._tracker.reset()
        self._tracker = None

    def _default_conf(self) -> float:
        """Return calibrated default `conf` (`0.38` for pretrained COCO-80 presets, `0.25` for custom/scratch-init)."""
        threshold = self.metadata.get("predict_conf")
        if isinstance(threshold, (float, int)) and 0 <= threshold <= 1:
            return float(threshold)
        if self.metadata.get("source") == "scratch-init":
            return 0.25
        preset_low = str(self.metadata.get("preset", "")).strip().lower()
        if len(self.names) == 80 and (
            preset_low in ("sparrow", "sparrow-s2", "s2", "sparrow-l", "sparrow-l2", "l2", "sparrow-scratch")
            or list(self.names.values()) == COCO80_NAMES
        ):
            return 0.38
        return 0.25

    def __call__(self, source: Any, **kwargs) -> list[PredictionResult] | Iterator[PredictionResult]:
        return self.predict(source, **kwargs)

    @staticmethod
    def _iter_sources(source: Any, *, bgr: bool = False) -> list[tuple[Image.Image, str | None]]:
        return [(_open_image(item, bgr), path) for item, path in _source_items(source)]

    def _resolve_tracker(
        self,
        *,
        track: bool,
        persist: bool,
        conf: float,
        tracker_buffer: int,
        allowed_classes: set[int] | None = None,
    ) -> SparrowTracker | None:
        if not track:
            return None
        if (
            persist
            and self._tracker is not None
            and self._tracker_classes == allowed_classes
            and abs(self._tracker.high_thresh - float(conf)) < 1e-6
            and self._tracker.track_buffer == max(1, int(tracker_buffer))
        ):
            return self._tracker
        vehicles = tuple(i for i, name in self.names.items() if str(name).strip().casefold() in {"car", "bus", "truck"})
        trk = SparrowTracker(
            high_thresh=float(conf), track_buffer=tracker_buffer, min_hits=4, coast_frames=6,
            vehicle_classes=vehicles,
        )
        self._tracker = trk
        self._tracker_classes = allowed_classes
        return trk

    def _resolve_allowed_classes(self, classes: Any) -> set[int] | None:
        if classes is None:
            return None
        raw_items = [classes] if isinstance(classes, (int, str)) else list(classes)
        inv = {nm.lower(): cid for cid, nm in self.names.items()}
        allowed: set[int] = set()
        for item in raw_items:
            if isinstance(item, (int, np.integer)):
                cid = int(item)
                if cid < 0 or cid >= len(self.names):
                    raise ValueError(f"Class index {cid} out of range [0, {len(self.names) - 1}]")
                allowed.add(cid)
            else:
                s = str(item).strip()
                low = s.lower()
                if low in inv:
                    allowed.add(inv[low])
                elif s.isdigit() and int(s) in self.names:
                    allowed.add(int(s))
                else:
                    raise ValueError(
                        f"Unknown class {item!r}. Available classes: {list(self.names.values())[:20]}"
                    )
        return allowed

    def predict(
        self,
        source: Any,
        *,
        conf: float | None = None,
        iou: float = 0.50,
        imgsz: int | tuple[int, int] = 640,
        max_det: int = 100,
        classes: Any = None,
        agnostic_nms: bool = False,
        mode: str = "standard",
        slice_size: int | tuple[int, int] = 640,
        overlap: float = 0.20,
        masks: bool | None = None,
        save: bool = False,
        save_dir: str | Path = "runs/predict",
        save_json: bool = False,
        save_crop: bool = False,
        save_cutout: bool = False,
        json_masks: bool = False,
        stream: bool = False,
        vid_stride: int = 1,
        max_frames: int | None = None,
        batch: int = 1,
        rect: bool | str = "auto",
        track: bool = False,
        persist: bool = False,
        tracker_buffer: int = 30,
        drop_stale: bool | None = None,
        bgr: bool = False,
        color_format: str | None = None,
        quiet: bool | None = None,
    ) -> list[PredictionResult] | Iterator[PredictionResult]:
        """Predict images, folders, globs, URLs, videos, PIL, NumPy (BGR optional) or Torch tensors.

        Use `stream=True` to consume one result at a time. For local photos,
        `batch>1` overlaps file reads with inference. A dynamic ONNX export can
        also process up to 32 photos per call in standard mode.
        Set `save_cutout=True` for transparent PNGs,
        or `save_json=True, json_masks=True` for lossless COCO mask records.
        """
        q = self.quiet if quiet is None else bool(quiet)
        eff_conf = self._default_conf() if conf is None else float(conf)
        allowed_cls = self._resolve_allowed_classes(classes)
        if color_format is not None:
            cf = color_format.strip().lower()
            if cf not in ("bgr", "rgb"):
                raise ValueError(f"color_format must be 'bgr' or 'rgb', got {color_format!r}")
            use_bgr = cf == "bgr"
        else:
            use_bgr = bool(bgr)

        eng = self.engine
        static_hw = getattr(eng, "_static_hw", None)
        eff_imgsz: int | tuple[int, int] = (
            (int(static_hw[0]), int(static_hw[1])) if static_hw is not None else align_imgsz(imgsz)
        )
        want_masks = (self.task == "segment") if masks is None else bool(masks)
        if (save_cutout or json_masks) and (not want_masks or self.task != "segment"):
            raise ValueError("Cutouts and JSON masks require a segmentation model with masks enabled.")
        if json_masks and not save_json:
            raise ValueError("Set save_json=True to save JSON masks, or use result.to_dict(include_masks=True).")
        tracker_obj = self._resolve_tracker(
            track=track, persist=persist, conf=eff_conf, tracker_buffer=tracker_buffer, allowed_classes=allowed_cls
        )

        if is_video_or_stream_source(source):
            if not stream:
                if max_frames is None and (is_live_stream_source(source) or youtube_video_id(source) is not None):
                    raise ValueError(
                        "For live streams and YouTube links, pass `stream=True` to process frames as they arrive "
                        "or set `max_frames=...` to return a bounded list."
                    )
                if max_frames is None and not q and isinstance(source, (str, Path)):
                    try:
                        import cv2  # type: ignore

                        vp = Path(str(source)).expanduser()
                        if vp.is_file():
                            cap_chk = cv2.VideoCapture(str(vp))
                            n_tot = int(cap_chk.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
                            cap_chk.release()
                            est_f = n_tot // max(1, int(vid_stride))
                            if est_f > 300:
                                warnings.warn(
                                    f"Materializing ~{est_f} video frames in RAM with `stream=False`; "
                                    "pass `stream=True` for constant-memory O(1) streaming.",
                                    ResourceWarning,
                                    stacklevel=2,
                                )
                    except Exception:
                        pass

            v_gen = iter_hyper_video(
                self,
                source,
                conf=eff_conf,
                iou=iou,
                imgsz=eff_imgsz,
                max_det=max_det,
                mode=mode,
                want_masks=want_masks,
                save=save,
                save_path_or_dir=save_dir,
                stride=vid_stride,
                max_frames=max_frames,
                batch=batch,
                rect=rect,
                drop_stale=drop_stale,
                tracker=tracker_obj,
                allowed_classes=allowed_cls,
                agnostic_nms=bool(agnostic_nms),
                save_crop=bool(save_crop),
                save_json=bool(save_json),
                save_cutout=bool(save_cutout),
                json_masks=bool(json_masks),
                slice_size=slice_size,
                overlap=overlap,
                quiet=q,
            )
            return v_gen if stream else list(v_gen)

        mode_key = mode.strip().lower()
        infer_conf = tracker_obj.low_thresh if tracker_obj is not None else eff_conf
        decode_limit = candidate_limit(max_det, allowed_cls, agnostic_nms)

        # Zero-PIL fast path for single NumPy image / video-frame arrays
        if isinstance(source, np.ndarray) and source.ndim in (2, 3) and mode_key in ("standard", "single", "fast"):
            t0 = time.perf_counter()
            arr_u8 = _image_array_u8(source)
            oh, ow = int(arr_u8.shape[0]), int(arr_u8.shape[1])

            with self._predict_lock:
                prep_dev = getattr(eng, "device", None) or torch.device("cpu")
                if self._fast_preproc is None or self._fast_preproc.device != prep_dev:
                    self._fast_preproc = FastFramePreprocessor(prep_dev, fp16=getattr(eng, "fp16", False))
                is_cpu_eng = getattr(eng, "device", None) is not None and eng.device.type == "cpu"
                use_rect = resolve_rect_flag(eng, eff_imgsz, rect if (rect != "auto" or is_cpu_eng) else False)
                dh, dw, sx, sy, left, top, nw, nh = compute_letterbox_shape(oh, ow, eff_imgsz, use_rect)
                cached = getattr(self, "_single_canvas_u8", None)
                if cached is None or cached.shape != (dh, dw, 3):
                    cached = self._fast_preproc.make_canvas(dh, dw)
                    self._single_canvas_u8 = cached
                self._fast_preproc.letterbox_into(arr_u8, cached, oh, ow, dh, dw, left, top, nw, nh, convert_to_rgb=False)
                if hasattr(eng, "can_infer_cpu_u8") and eng.can_infer_cpu_u8((dh, dw)):
                    boxes_np, scores_np, labels_np, masks_any = eng.infer_single_u8_canvas(
                        cached,
                        (sx, sy, float(left), float(top)),
                        (ow, oh),
                        is_bgr=use_bgr,
                        conf=infer_conf,
                        iou=iou,
                        max_det=decode_limit,
                        want_masks=want_masks,
                    )
                else:
                    x_t = self._fast_preproc.canvases_to_tensor([cached], input_is_bgr=use_bgr)
                    boxes_np, scores_np, labels_np, masks_any = eng.infer_single_letterboxed(
                        x_t,
                        (sx, sy, float(left), float(top)),
                        (ow, oh),
                        conf=infer_conf,
                        iou=iou,
                        max_det=decode_limit,
                        want_masks=want_masks,
                    )
                boxes_np, scores_np, labels_np, masks_any = filter_raw_detections(
                    boxes_np,
                    scores_np,
                    labels_np,
                    masks_any,
                    allowed_classes=allowed_cls,
                    agnostic_nms=bool(agnostic_nms),
                    max_det=max_det,
                    iou=iou,
                )
                track_ids = None
                trails_map = None
                lbl_ctx = None
                if tracker_obj is not None:
                    boxes_np, scores_np, labels_np, track_ids, masks_any = tracker_obj.update(
                        boxes_np, scores_np, labels_np, masks_any, orig_shape=(oh, ow)
                    )
                    trails_map = tracker_obj.get_trails(track_ids)
                    lbl_ctx = tracker_obj.get_label_context(track_ids)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            if use_bgr and arr_u8.ndim == 3:
                orig_bgr_val = arr_u8 if arr_u8.flags["C_CONTIGUOUS"] else np.ascontiguousarray(arr_u8)
                orig_img_val = None
            else:
                orig_bgr_val = None
                orig_img_val = Image.fromarray(arr_u8)
            res = PredictionResult(
                boxes=Boxes(boxes_np, scores_np, labels_np, (oh, ow), id=track_ids),
                masks=Masks(masks_any, (oh, ow)) if (want_masks and masks_any is not None) else None,
                names=self.names,
                orig_shape=(oh, ow),
                path=None,
                orig_img=orig_img_val,
                speed={"total_ms": round(dt_ms, 2), "backend": eng.active_tier, "mode": mode},
                orig_bgr=orig_bgr_val,
                trails=trails_map,
                label_context=lbl_ctx,
            )
            if save or save_crop or save_json or save_cutout:
                _save_image_outputs(
                    res, Path(save_dir) / "pred_0001.jpg", save, save_json, save_crop,
                    save_cutout=save_cutout, json_masks=json_masks,
                )
            return iter([res]) if stream else [res]

        items = list(_source_items(source))

        def _gen() -> Iterator[PredictionResult]:
            show_bar = len(items) > 1 and not q
            pbar = AdaptiveProgressBar(len(items), prefix="Predicting", quiet=not show_bar)
            out_dir = Path(save_dir)
            used_stems: set[str] = set()
            if save:
                # The batch may contain multiple sources with the same basename.
                # Check all of them before writing the first annotated image.
                out_root = out_dir.resolve()
                if any(src and "://" not in src and Path(src).parent == out_root for _, src in items):
                    raise ValueError("Output would overwrite a source image. Choose a different output directory.")
                out_dir.mkdir(parents=True, exist_ok=True)

            predictions = _image_predictions(
                items, eng, batch, use_bgr, imgsz=eff_imgsz, mode=mode, conf=infer_conf, iou=iou,
                max_det=decode_limit, want_masks=want_masks, slice_size=slice_size, overlap=overlap,
            )
            try:
                for idx, (pil_im, src_path, raw, seconds, batch_size) in enumerate(predictions, start=1):
                    t0 = time.perf_counter()
                    orig_w, orig_h = pil_im.size
                    boxes_np, scores_np, labels_np, masks_any = raw
                    boxes_np, scores_np, labels_np, masks_any = filter_raw_detections(
                        boxes_np,
                        scores_np,
                        labels_np,
                        masks_any,
                        allowed_classes=allowed_cls,
                        agnostic_nms=bool(agnostic_nms),
                        max_det=max_det,
                        iou=iou,
                    )
                    track_ids = None
                    trails_map = None
                    lbl_ctx = None
                    if tracker_obj is not None:
                        with self._predict_lock:
                            boxes_np, scores_np, labels_np, track_ids, masks_any = tracker_obj.update(
                                boxes_np, scores_np, labels_np, masks_any, orig_shape=(orig_h, orig_w)
                            )
                            trails_map = tracker_obj.get_trails(track_ids)
                            lbl_ctx = tracker_obj.get_label_context(track_ids)
                    dt_ms = (seconds + (time.perf_counter() - t0)) * 1000.0
                    speed = {"total_ms": round(dt_ms, 2), "backend": eng.active_tier, "mode": mode}
                    if batch_size > 1:
                        speed["batch"] = batch_size
                    res = PredictionResult(
                        boxes=Boxes(boxes_np, scores_np, labels_np, (orig_h, orig_w), id=track_ids),
                        masks=Masks(masks_any, (orig_h, orig_w)) if (want_masks and masks_any is not None) else None,
                        names=self.names,
                        orig_shape=(orig_h, orig_w),
                        path=src_path,
                        orig_img=pil_im,
                        speed=speed,
                        trails=trails_map,
                        label_context=lbl_ctx,
                    )
                    if save or save_crop or save_json or save_cutout:
                        name = prediction_filename(src_path, idx, used_stems)
                        _save_image_outputs(
                            res, out_dir / name, save, save_json, save_crop,
                            save_cutout=save_cutout, json_masks=json_masks,
                        )
                    if show_bar:
                        pbar.update(idx, {"dets": len(res), "ms": round(dt_ms, 1)})
                    yield res
            finally:
                predictions.close()
                if show_bar:
                    pbar.close()

        return _gen() if stream else list(_gen())

    def track(
        self,
        source: Any,
        *,
        persist: bool = False,
        tracker_buffer: int = 30,
        **kwargs,
    ) -> list[PredictionResult] | Iterator[PredictionResult]:
        """Run ByteTrack multi-object tracking across video streams, webcams, or sequential frames."""
        return self.predict(
            source,
            track=True,
            persist=persist,
            tracker_buffer=tracker_buffer,
            **kwargs,
        )

    def autolabel(
        self,
        source: str | Path,
        output_dir: str | Path = "runs/autolabel",
        *,
        conf: float = 0.35,
        iou: float = 0.50,
        imgsz: int = 640,
        mode: str = "standard",
        masks: bool | None = None,
        classes: list[str] | None = None,
        format: str = "yolo",
        ratios: tuple[float, float, float] = (80.0, 10.0, 10.0),
        seed: int = 2026,
        quiet: bool | None = None,
    ) -> dict[str, Any]:
        """Auto-label a folder of raw images into a stratified YOLO or COCO dataset ready for `model.train()`."""
        q = self.quiet if quiet is None else bool(quiet)
        return autolabel_folder(
            self,
            source=source,
            output_dir=output_dir,
            conf=conf,
            iou=iou,
            imgsz=imgsz,
            mode=mode,
            masks=masks,
            classes=classes,
            format=format,
            ratios=ratios,
            seed=seed,
            quiet=q,
        )

    def train(
        self,
        *,
        data: str | Path,
        task: str | None = None,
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
        teacher: str | Path | None = None,
        output_dir: str | Path = "runs/train/exp",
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
        quiet: bool | None = None,
    ) -> dict[str, Any]:
        """Train and reload the best checkpoint. Fresh runs default to 30 epochs at 640, batch 16.

        Resume from the last completed epoch with `resume=True` and the same output
        directory, or pass a path to last_state.pt. Epochs sets the total target.
        The local dataset review embeds up to six labeled examples. Use previews=0
        for counts only, audit="deep" to compare train and val images, or audit="off" to skip it.
        """
        q = self.quiet if quiet is None else bool(quiet)
        if self.metadata.get("is_deployed") and not resume:
            raise ValueError("Fine-tuning needs the original checkpoint. Load best.pt, last.pt or a preset.")
        src = self.metadata.get("source", self.model_spec)
        use_pretrained = src != "scratch-init"
        model_arg = src if Path(str(src)).is_file() else self.model_spec
        eff_task = task or self._requested_task or "auto"
        summary = run_training(
            model_or_path=model_arg,
            data=data,
            task=eff_task,
            output_dir=output_dir,
            epochs=epochs,
            imgsz=imgsz,
            batch=batch,
            accumulate=accumulate,
            lr=lr,
            weight_decay=weight_decay,
            warmup_epochs=warmup_epochs,
            close_mosaic=close_mosaic,
            mosaic=mosaic,
            multiscale=multiscale,
            pretrained=use_pretrained,
            teacher=teacher,
            device=self.device,
            workers=workers,
            val_every=val_every,
            seed=seed,
            amp=amp,
            compile_model=compile_model,
            cache=cache,
            resume=resume,
            audit=audit,
            previews=previews,
            limit_train=limit_train,
            limit_val=limit_val,
            quiet=q,
        )
        best_pt = summary.get("best_pt")
        if best_pt and Path(best_pt).is_file():
            self.model, self.metadata = load_sparrow_model(best_pt, device=self.device, quiet=True)
            self.names = {i: nm for i, nm in enumerate(self.metadata["class_names"])}
            self.category_ids = list(self.metadata["category_ids"])
            self.task = str(self.metadata["task"])
            self._engine = None
            self._tracker = None
        return summary

    def optimize(
        self,
        *,
        data: str | Path,
        sizes: tuple[int, ...] | str = (320, 416, 640),
        backends: tuple[str, ...] | str = ("auto", "onnx", "dense"),
        target_precision: float = 0.90,
        max_latency: float | None = None,
        min_mask_ap: float | None = None,
        runs: int = 30,
        warmup: int = 5,
        limit: int | None = None,
        output: str | Path = "runs/optimize",
        quiet: bool | None = None,
    ) -> dict[str, Any]:
        """Compare a saved checkpoint and exports on val, leaving the model unchanged.

        Maximize box recall at IoU 0.50 subject to precision, optional p95 latency
        (ms) and optional mask AP (0–100) constraints. For equal recall, prefer
        fewer false positives, then lower p95.
        Each runtime runs in its own Python process on this model's device.
        """
        from .optimization import optimize

        return optimize(self, data=data, sizes=sizes, backends=backends, target_precision=target_precision,
                        max_latency=max_latency, min_mask_ap=min_mask_ap, runs=runs, warmup=warmup,
                        limit=limit, output=output, quiet=self.quiet if quiet is None else quiet)

    def val(
        self,
        *,
        data: str | Path,
        split: str = "val",
        imgsz: int = 640,
        conf: float = 0.001,
        iou: float | None = None,
        max_det: int = 100,
        mode: str = "standard",
        protocol: str = "all",
        scorer: str = "v5",
        target_precision: float | None = None,
        review: str | Path | None = None,
        review_conf: float | None = None,
        previews: int = 12,
        errors: str | Path | None = None,
        limit: int | None = None,
        output: str | Path | None = None,
        quiet: bool | None = None,
    ) -> dict[str, Any]:
        """Evaluate a split using the requested scoring protocol.

        Set target_precision (e.g. 0.90) for overall and per-class box confidence
        thresholds at IoU 0.50. Unattainable targets return None.

        review writes an offline HTML report. Set previews=0 to omit photos.
        errors writes one JSONL record per image with missed or extra boxes.
        Either option or review_conf adds operating_point to the returned metrics.
        The review starts at review_conf, the overall precision target's cutoff
        if attained, or 0.25 (at least conf). AP still uses the full score range.
        """
        if output and any(p and Path(p).expanduser().resolve() == Path(output).expanduser().resolve()
                          for p in (review, errors)):
            raise ValueError("Choose different files for output, review and errors.")
        q = self.quiet if quiet is None else bool(quiet)
        res = evaluate_split(
            self.engine,
            data,
            split=split,
            imgsz=align_imgsz(imgsz),
            conf=conf,
            iou=iou,
            max_det=max_det,
            mode=mode,
            protocol=protocol,
            scorer=scorer,
            target_precision=target_precision,
            review=review,
            review_conf=review_conf,
            previews=previews,
            errors=errors,
            task=self.task,
            model_category_ids=self.category_ids,
            model_class_names=list(self.names.values()),
            limit=limit,
            quiet=q,
        )
        if output:
            write_json(res, Path(output))
        return res

    def export(
        self,
        *,
        format: str = "onnx",
        output: str | Path | None = None,
        imgsz: int | tuple[int, int] = 640,
        rect: bool = False,
        masks: bool | None = None,
        opset: int = 17,
        max_det: int = 640,
        conf: float | None = None,
        half: bool = False,
        int8: bool = False,
        simplify: bool = True,
        dynamic: bool = False,
        npu: bool = False,
        tta: bool = False,
        coreml_input: str = "tensor",
        coreml_class: str | None = None,
        onnx_class: str | None = None,
        vernier_per_level: int | tuple[int, int, int] | list[int] | None = None,
        solver_top_k: int | None = None,
        data: str | Path | None = None,
    ) -> Path:
        """Export a deployable model. For ONNX or web, conf sets the default
        prediction threshold in metadata. The graph retains its score range.
        """
        if self.model is None:
            raise ValueError("Cannot re-export an already-compiled runtime artifact; load a `.pt` model or preset first.")

        if isinstance(imgsz, (tuple, list)):
            aligned = align_imgsz(imgsz)
            assert isinstance(aligned, tuple)
            in_h, in_w = int(aligned[0]), int(aligned[1])
        else:
            in_w = int(align_imgsz(int(imgsz)))
            in_h = int(align_imgsz(max(64, round(in_w * 9.0 / 16.0)))) if rect else in_w
        inc_masks = (self.task == "segment") if masks is None else bool(masks)
        eff_task = "segment" if inc_masks else "detect"
        fmt = format.strip().lower()
        if conf is not None:
            if fmt not in ("web", "onnx", "onnx-npu", "onnx-tta", "npu"):
                raise ValueError("A custom default confidence requires an ONNX or web export.")
            if not 0 <= conf <= 1:
                raise ValueError("conf must be between 0 and 1.")
        if fmt == "web" and (half or int8 or dynamic or npu or tta):
            raise ValueError("Web export requires fixed-size FP32 inference. Disable half, int8, dynamic, npu and tta.")
        if fmt == "web" and inc_masks and self.task == "detect":
            raise ValueError("To export masks, load a segmentation checkpoint.")
        if fmt in ("coreml", "mlpackage"):
            if coreml_input not in ("tensor", "image"):
                raise ValueError("coreml_input must be 'tensor' or 'image'.")
            if dynamic:
                raise ValueError("Core ML uses a fixed input size and a batch of one.")
        elif coreml_input != "tensor" or coreml_class is not None:
            raise ValueError("coreml_input and coreml_class require format='coreml'.")
        if output is not None and Path(output).is_file():
            src = Path(str(self.metadata.get("source", "")))
            if src.is_file() and Path(output).samefile(src):
                raise ValueError("Export would overwrite the source checkpoint. Choose a different output path.")
        calib_imgs = None
        if int8:
            if fmt not in ("onnx", "onnx-tta", "onnx-npu", "npu", "openvino", "ov"):
                raise ValueError("INT8 export is supported for ONNX and OpenVINO. Use one of those formats or disable int8.")
            if data is not None:
                calib_imgs = _calibration_images(data)
            else:
                warnings.warn("INT8 export without data uses synthetic calibration. Pass representative images or a dataset YAML for deployment.", stacklevel=2)
        use_npu = bool(npu or fmt in ("onnx-npu", "npu"))
        use_tta = bool(tta or fmt == "onnx-tta")
        if use_npu and use_tta:
            raise ValueError("Cannot combine `npu=True` (`onnx-npu`) with `tta=True` 2-view flip export.")
        if onnx_class is not None and (fmt not in ("onnx", "onnx-npu", "npu") or not use_npu or inc_masks):
            raise ValueError("onnx_class requires a dense ONNX export (format='onnx-npu', masks=False).")
        if use_npu:
            warnings.warn(
                "The pure-convolution NPU graph skips box and score refinement. Validate confidence thresholds "
                "on your own validation split. For refined predictions use the default ONNX or Core ML graph.",
                stacklevel=2,
            )
        eff_max_det = (max(int(max_det), 1000) if int(max_det) == 640 else int(max_det)) if use_tta else int(max_det)
        base_stem = Path(self.metadata.get("preset", "sparrow")).stem
        export_meta: dict[str, Any] = {
            "preset": str(self.metadata.get("preset", base_stem)),
            "task": eff_task,
            "num_classes": len(self.names),
            "class_names": list(self.names.values()),
            "category_ids": self.category_ids,
            "imgsz": [in_h, in_w] if in_h != in_w else int(in_w),
            "max_det": eff_max_det,
            "nms_iou": 0.60 if use_tta else 0.65,
            "predict_conf": 0.25 if onnx_class is not None or coreml_class is not None else self._default_conf(),
            "predict_iou": 0.50,
            "mask_threshold": 0.47,
        }
        if conf is not None:
            export_meta["predict_conf"] = float(conf)
        if use_npu:
            export_meta["export_variant"] = "npu-pure-conv"
        elif use_tta:
            export_meta["export_variant"] = "tta-2view-flip"
        else:
            export_meta["export_variant"] = "peak3x3-asymmetric"

        def _export_onnx_file(dest_onnx: Path, *, use_fp16: bool, use_int8: bool, use_dyn: bool) -> Path:
            import inspect

            dest_onnx.parent.mkdir(parents=True, exist_ok=True)
            wrapper: torch.nn.Module
            if use_npu:
                wrapper = SparrowNpuOnnxModel(
                    self.engine.raw_deployed_cpu,
                    size=(in_h, in_w),
                    include_masks=inc_masks,
                ).eval()
                if onnx_class is not None:
                    wrapper.select_detection_outputs(_select_dense_class(export_meta, onnx_class))
                if use_fp16 and not use_int8:
                    wrapper.to_trt_fp16()
                out_names = ["boxes", "scores", "coefficients", "prototypes"] if inc_masks else ["boxes", "scores"]
            elif use_tta:
                wrapper = SparrowFlipOnnxModel(
                    self.engine.raw_deployed_cpu,
                    size=(in_h, in_w),
                    max_detections=eff_max_det,
                    include_masks=inc_masks,
                ).eval()
                if use_fp16 and not use_int8:
                    wrapper.to_trt_fp16()
                out_names = ["detections", "coefficients", "prototypes"] if inc_masks else ["detections"]
            else:
                wrapper = SparrowHyperOnnxModel(
                    self.engine.raw_deployed_cpu,
                    size=(in_h, in_w),
                    max_detections=eff_max_det,
                    vernier_per_level=vernier_per_level,
                    solver_top_k=solver_top_k,
                    include_masks=inc_masks,
                ).eval()
                if use_fp16 and not use_int8:
                    wrapper.to_trt_fp16()
                out_names = ["detections", "coefficients", "prototypes"] if inc_masks else ["detections"]
            dummy = torch.zeros((1, 3, in_h, in_w), dtype=torch.float32)
            onnx_kw: dict[str, Any] = {
                "opset_version": int(opset),
                "input_names": ["images"],
                "output_names": out_names,
                "do_constant_folding": True,
            }
            if use_dyn:
                onnx_kw["dynamic_axes"] = {k: {0: "batch"} for k in ["images", *out_names]}
            if "dynamo" in inspect.signature(torch.onnx.export).parameters:
                onnx_kw["dynamo"] = False
            # Only replace the requested destination once the complete graph
            # exists. Downstream converters must consume the quantized file.
            with tempfile.TemporaryDirectory(dir=dest_onnx.parent) as stage:
                raw = Path(stage) / "model.onnx"
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore", category=torch.jit.TracerWarning)
                    torch.onnx.export(wrapper, dummy, str(raw), **onnx_kw)
                final_onnx = optimize_and_quantize_onnx(
                    raw, simplify=simplify, int8=use_int8, calib_images=calib_imgs,
                    imgsz=(in_h, in_w), metadata=export_meta,
                )
                if fmt == "web":
                    import onnx

                    from ._web import prepare_web_model

                    graph = onnx.load(final_onnx)
                    fields = {p.key: p.value for p in graph.metadata_props}
                    if not {"class_names", "num_classes", "task", "imgsz"}.issubset(fields):
                        raise ValueError("Web export requires embedded Sparrow labels and image dimensions.")
                    prepare_web_model(graph)
                    onnx.save(graph, final_onnx)
                final_onnx.replace(dest_onnx)
            return dest_onnx.resolve()

        if fmt in ("onnx", "web", "onnx-tta", "onnx-npu", "npu"):
            variant_tag = "_npu" if use_npu else ("_tta" if use_tta else "")
            if fmt == "web":
                variant_tag = "_web"
            if onnx_class is not None:
                variant_tag += "_single"
            suffix_tag = "_int8" if int8 else ("_fp16" if half else "")
            out_p = Path(output) if output else Path(f"{base_stem}{variant_tag}{suffix_tag}.onnx")
            return _export_onnx_file(out_p, use_fp16=half, use_int8=int8, use_dyn=dynamic)

        if fmt in ("openvino", "ov"):
            try:
                import openvino as ov  # type: ignore
            except ImportError as exc:
                raise ImportError("OpenVINO export requires `openvino`. Install via: `pip install openvino`") from exc
            ov_dir = Path(output) if output else Path(f"{base_stem}_openvino_model")
            if ov_dir.suffix.lower() == ".xml":
                xml_out = ov_dir
                ov_dir = xml_out.parent
            else:
                xml_out = ov_dir / f"{base_stem}.xml"
            ov_dir.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=ov_dir) as stage:
                tmp_onnx = Path(stage) / "model.onnx"
                _export_onnx_file(tmp_onnx, use_fp16=False, use_int8=int8, use_dyn=dynamic)
                ov_model = ov.convert_model(str(tmp_onnx))
                ov.save_model(ov_model, str(xml_out), compress_to_fp16=bool(half))
                write_json(export_meta, ov_dir / "sparrow_metadata.json")
            return ov_dir.resolve()

        if fmt in ("tensorrt", "engine", "trt"):
            import shutil
            import subprocess

            out_p = Path(output) if output else Path(f"{base_stem}.engine")
            out_p.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=out_p.parent) as stage:
                tmp_onnx = Path(stage) / "model.onnx"
                tmp_engine = Path(stage) / "model.engine"
                try:
                    import tensorrt as trt  # type: ignore

                    has_legacy_fp16 = hasattr(trt.BuilderFlag, "FP16")
                    _export_onnx_file(
                        tmp_onnx,
                        use_fp16=bool(half and not has_legacy_fp16),
                        use_int8=False,
                        use_dyn=dynamic,
                    )
                    logger = trt.Logger(trt.Logger.WARNING)
                    builder = trt.Builder(logger)
                    net_flags = 0
                    if hasattr(trt.NetworkDefinitionCreationFlag, "EXPLICIT_BATCH"):
                        net_flags |= 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
                    if half and not has_legacy_fp16 and hasattr(trt.NetworkDefinitionCreationFlag, "STRONGLY_TYPED"):
                        net_flags |= 1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
                    network = builder.create_network(net_flags)
                    parser = trt.OnnxParser(network, logger)
                    if not parser.parse_from_file(str(tmp_onnx)):
                        errs = [str(parser.get_error(i)) for i in range(parser.num_errors)]
                        raise RuntimeError("TensorRT ONNX parse failed: " + "; ".join(errs))
                    config = builder.create_builder_config()
                    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2 << 30)
                    if half and has_legacy_fp16 and getattr(builder, "platform_has_fast_fp16", True):
                        config.set_flag(trt.BuilderFlag.FP16)
                    if dynamic:
                        profile = builder.create_optimization_profile()
                        in_name = network.get_input(0).name
                        profile.set_shape(in_name, (1, 3, in_h, in_w), (1, 3, in_h, in_w), (8, 3, in_h, in_w))
                        config.add_optimization_profile(profile)
                    serialized = builder.build_serialized_network(network, config)
                    if serialized is None:
                        raise RuntimeError("TensorRT build_serialized_network returned None.")
                    tmp_engine.write_bytes(bytes(serialized))
                except ImportError:
                    _export_onnx_file(tmp_onnx, use_fp16=False, use_int8=False, use_dyn=dynamic)
                    trtexec_bin = shutil.which("trtexec") or "/usr/src/tensorrt/bin/trtexec"
                    if not Path(trtexec_bin).exists() and shutil.which("trtexec") is None:
                        raise ImportError(
                            "TensorRT export requires `tensorrt` Python package or `trtexec` on PATH."
                        )
                    cmd = [str(trtexec_bin), f"--onnx={tmp_onnx}", f"--saveEngine={tmp_engine}"]
                    if half:
                        cmd.append("--fp16")
                    subprocess.run(cmd, check=True)
                tmp_engine.replace(out_p)
                write_json(export_meta, out_p.with_suffix(".metadata.json"))
            return out_p.resolve()

        if fmt in ("coreml", "mlpackage"):
            from .coreml import export_coreml

            return export_coreml(
                self.engine.raw_deployed_cpu,
                Path(output) if output else Path(f"{base_stem}.mlpackage"),
                size=(in_h, in_w), metadata=export_meta,
                image_input=coreml_input == "image", class_name=coreml_class,
                half=half, dense=use_npu, flip=use_tta,
                vernier_per_level=vernier_per_level, solver_top_k=solver_top_k,
            )

        if fmt in ("deployed", "pt", "deployed-pt"):
            out_p = Path(output) if output else Path(f"{base_stem}_deployed.pt")
            dep = self.engine.raw_deployed_cpu
            atomic_save(
                {
                    "format": "sparrow-deployed-v1",
                    "task": self.task,
                    "config": dep.config_dict() if hasattr(dep, "config_dict") else None,
                    "state_dict": dep.state_dict(),
                    "deployed_params": sum(p.numel() for p in dep.parameters()),
                    "class_names": list(self.names.values()),
                    "category_ids": self.category_ids,
                },
                out_p,
            )
            return out_p.resolve()

        if fmt in ("safetensors", "st"):
            from .utils import save_safetensors_file

            suffix_tag = "_fp16" if half else ""
            out_p = Path(output) if output else Path(f"{base_stem}{suffix_tag}.safetensors")
            dep = self.engine.raw_deployed_cpu
            sd = dep.state_dict()
            if half:
                sd = {k: (v.half() if v.is_floating_point() else v) for k, v in sd.items()}
            st_meta: dict[str, str] = {
                "format": "sparrow-deployed-safetensors-v1",
                "preset": str(self.metadata.get("preset", base_stem)),
                "task": self.task,
                "class_names": json.dumps(list(self.names.values())),
                "category_ids": json.dumps(self.category_ids),
            }
            if hasattr(dep, "config_dict"):
                st_meta["config"] = json.dumps(dep.config_dict())
            return save_safetensors_file(sd, out_p, metadata=st_meta).resolve()

        if fmt in ("torchscript", "ts"):
            out_p = Path(output) if output else Path(f"{base_stem}.torchscript.pt")
            out_p.parent.mkdir(parents=True, exist_ok=True)
            wrapper = (
                SparrowFlipOnnxModel(
                    self.engine.raw_deployed_cpu,
                    size=(in_h, in_w),
                    max_detections=eff_max_det,
                    include_masks=inc_masks,
                ).eval()
                if use_tta
                else SparrowHyperOnnxModel(
                    self.engine.raw_deployed_cpu,
                    size=(in_h, in_w),
                    max_detections=eff_max_det,
                    vernier_per_level=vernier_per_level,
                    solver_top_k=solver_top_k,
                    include_masks=inc_masks,
                ).eval()
            )
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=torch.jit.TracerWarning)
                traced = torch.jit.trace(wrapper, torch.zeros((1, 3, in_h, in_w), dtype=torch.float32))
            traced.save(str(out_p))
            return out_p.resolve()

        raise ValueError(
            f"Unsupported export format '{format}'. Choose from: 'onnx', 'openvino', 'tensorrt', 'coreml', 'safetensors', 'deployed', 'torchscript'."
        )

    @torch.inference_mode()
    def benchmark(
        self,
        *,
        imgsz: int | tuple[int, int] | None = None,
        batch: int = 1,
        warmup: int = 20,
        runs: int = 100,
    ) -> dict[str, Any]:
        """Time forward_tensor after warmup. Native CUDA/MPS inputs start on the device.

        The timer includes any static graph input copy. It excludes image preprocessing
        and any postprocessing performed later by predict().
        """
        if runs < 1 or warmup < 0 or batch < 1:
            raise ValueError("runs and batch must be positive and warmup must be nonnegative")
        eng = self.engine
        fixed = getattr(eng, "_static_hw", None)
        requested = imgsz if imgsz is not None else (fixed or 640)
        hw = (requested, requested) if isinstance(requested, int) else requested
        if min(hw) <= 0:
            raise ValueError("Both input dimensions must be positive")
        if fixed and tuple(hw) != tuple(fixed):
            raise ValueError(f"Fixed input is {fixed[1]}x{fixed[0]} (width x height). Omit imgsz to use it.")
        in_h, in_w = fixed or align_imgsz(tuple(hw))
        # Only the native engine reuses CUDA graph output buffers. Exported
        # runtimes do not accept its private cloning option.
        exported = bool(getattr(eng, "is_exported_runtime", False))
        forward_options = {} if exported else {"_clone_static": False}
        # ONNX Runtime and OpenVINO return synchronous NumPy outputs, even
        # when the requested device is CUDA. Their work may use another stream.
        use_cuda_events = self.device.type == "cuda" and not isinstance(eng, (OnnxInferenceBackend, OpenVinoInferenceBackend))
        if use_cuda_events and not exported:
            use_fp16 = bool(getattr(eng, "fp16", False))
            x = torch.rand((batch, 3, in_h, in_w), device=self.device, dtype=torch.float16 if use_fp16 else torch.float32)
            if use_fp16:
                x = x.contiguous(memory_format=torch.channels_last)
        elif not exported and self.device.type == "mps":
            use_fp16 = bool(getattr(eng, "fp16", False))
            x = torch.rand((batch, 3, in_h, in_w), device=self.device, dtype=torch.float16 if use_fp16 else torch.float32)
        else:
            x = torch.rand((batch, 3, in_h, in_w), dtype=torch.float32)
        for _ in range(warmup):
            _ = eng.forward_tensor(x, allow_graph=True, **forward_options)
        if use_cuda_events:
            torch.cuda.synchronize(self.device)

        times_ms: list[float] = []
        if use_cuda_events:
            s_ev = [torch.cuda.Event(enable_timing=True) for _ in range(runs)]
            e_ev = [torch.cuda.Event(enable_timing=True) for _ in range(runs)]
            for i in range(runs):
                s_ev[i].record()
                _ = eng.forward_tensor(x, allow_graph=True, **forward_options)
                e_ev[i].record()
            torch.cuda.synchronize(self.device)
            times_ms = [float(s_ev[i].elapsed_time(e_ev[i])) for i in range(runs)]
        else:
            for _ in range(runs):
                t0 = time.perf_counter()
                _ = eng.forward_tensor(x, allow_graph=True, **forward_options)
                if not exported and self.device.type == "mps" and hasattr(torch, "mps"):
                    torch.mps.synchronize()
                times_ms.append((time.perf_counter() - t0) * 1000.0)

        arr = np.asarray(times_ms, dtype=np.float64)
        mean_ms = float(arr.mean())
        p50_ms = float(np.percentile(arr, 50))
        if exported:
            harness_name = "exported-runtime"
        elif eng.active_tier in ("cpu-pytorch", "cuda-eager", "rocm-eager"):
            harness_name = "pytorch-eager"
        else:
            harness_name = "sparrow-hyper-engine"
        return {
            "model": self.metadata.get("preset", self.model_spec),
            "device": str(self.device),
            "backend": eng.active_tier,
            "harness": harness_name,
            "timed_operation": "forward_tensor",
            "input_device": str(x.device),
            "input_dtype": str(x.dtype).removeprefix("torch."),
            "input_layout": "channels_last" if x.is_contiguous(memory_format=torch.channels_last) else "contiguous",
            "harness_note": (
                f"Sparrow times forward_tensor on preallocated input on {x.device}. "
                "Any copy into the graph input buffer is included. Image preparation "
                "and subsequent predict() postprocessing are excluded."
            ),
            "batch": batch,
            "imgsz": in_h if in_h == in_w else (in_h, in_w),
            "input_hw": [in_h, in_w],
            "warmup": warmup,
            "runs": runs,
            "fallback_reason": getattr(eng, "fallback_reason", None),
            "p95_ms": round(float(np.percentile(arr, 95)), 3),
            "p10_ms": round(float(np.percentile(arr, 10)), 3),
            "p50_ms": round(p50_ms, 3),
            "mean_ms": round(mean_ms, 3),
            "p90_ms": round(float(np.percentile(arr, 90)), 3),
            "fps": round((1000.0 * batch) / max(1e-6, p50_ms), 1),
        }

    def info(self) -> dict[str, Any]:
        if self.model is not None and hasattr(self.engine, "raw_deployed_cpu"):
            dep = self.engine.raw_deployed_cpu
            train_p = sum(p.numel() for p in self.model.parameters())
            dep_p = sum(p.numel() for p in dep.parameters())
        else:
            train_p = 0
            dep_p = 0
        return {
            "model": self.metadata.get("preset", self.model_spec),
            "status": self.metadata.get("status", "stable"),
            "source": self.metadata.get("source"),
            "task": self.task,
            "num_classes": len(self.names),
            "train_parameters": int(train_p),
            "deployed_parameters": int(dep_p),
            "device": str(self.device),
            "active_backend": self.engine.active_tier,
            "fixed_input_hw": getattr(self.engine, "_static_hw", None),
            "predict_conf": self._default_conf(),
            "predict_iou": 0.50,
            "export_variant": self.metadata.get("export_variant"),
            "fallback_reason": getattr(self.engine, "fallback_reason", None),
            "available_presets": {
                k: {
                    "status": v.status,
                    "params_m": v.params_m,
                    "coco_mask_ap": v.coco_mask_ap,
                    "coco_box_ap": v.coco_box_ap,
                    "description": v.description,
                }
                for k, v in MODEL_REGISTRY.items()
            },
        }

    def save_pretrained(self, save_directory: str | Path, *, half: bool = False) -> Path:
        """Save model in Hugging Face Hub format (`model.safetensors` + `config.json`)."""
        out_dir = Path(save_directory).expanduser()
        out_dir.mkdir(parents=True, exist_ok=True)
        st_path = self.export(format="safetensors", output=out_dir / "model.safetensors", half=half)
        dep = self.engine.raw_deployed_cpu if self.model is not None else None
        hf_cfg = {
            "architectures": ["SparrowNext"],
            "model_type": "sparrow",
            "license": "Apache-2.0",
            "preset": str(self.metadata.get("preset", "sparrow")),
            "task": self.task,
            "num_classes": len(self.names),
            "id2label": {str(k): v for k, v in self.names.items()},
            "label2id": {v: k for k, v in self.names.items()},
            "category_ids": self.category_ids,
            "weights_file": st_path.name,
            "config": dep.config_dict() if (dep is not None and hasattr(dep, "config_dict")) else None,
        }
        write_json(hf_cfg, out_dir / "config.json")
        readme_p = out_dir / "README.md"
        if not readme_p.exists():
            pipe_tag = "image-segmentation" if self.task == "segment" else "object-detection"
            card = (
                "---\n"
                "license: apache-2.0\n"
                "library_name: sparrow-vision\n"
                f"pipeline_tag: {pipe_tag}\n"
                "tags:\n"
                "  - sparrow\n"
                "  - object-detection\n"
                "  - instance-segmentation\n"
                "---\n\n"
                f"# Sparrow Vision (`{hf_cfg['preset']}`)\n\n"
                "```python\n"
                "from sparrow import Sparrow\n\n"
                f'model = Sparrow.from_pretrained("{out_dir.name}")\n'
                'results = model("image.jpg")\n'
                "```\n"
            )
            readme_p.write_text(card, encoding="utf-8")
        return out_dir.resolve()

    @classmethod
    def from_pretrained(
        cls, pretrained_model_name_or_path: str | Path, *, filename: str | None = None, **kwargs: Any
    ) -> "Sparrow":
        """Load a preset, local checkpoint, saved directory, or Hugging Face Hub repository.

        Use `filename` to select a specific .pt or .safetensors file in a directory or repository.
        """
        p = Path(pretrained_model_name_or_path).expanduser()
        spec_s = str(pretrained_model_name_or_path).strip()
        if p.exists() or "/" not in spec_s or spec_s.lower() in MODEL_REGISTRY:
            if filename is not None:
                validate_checkpoint_filename(filename)
                if not p.is_dir():
                    raise ValueError("filename requires a local directory or a Hugging Face repository ID")
                p = p / filename
                if not p.is_file():
                    raise FileNotFoundError(p)
            return cls(p if p.exists() else spec_s, **kwargs)

        checkpoint = download_hub_checkpoint(spec_s, filename)
        return cls(checkpoint, **kwargs)

    @staticmethod
    def split_data(source: str | Path, output_dir: str | Path | None = None, **kwargs) -> Path:
        return split_dataset(source, output_dir=output_dir, **kwargs)

    @staticmethod
    def audit_data(data: str | Path, **kwargs) -> dict[str, Any]:
        return audit_dataset(data, **kwargs)

    @staticmethod
    def download_roboflow(
        spec: str,
        *,
        api_key: str | None = None,
        format: str = "yolov8",
        output_dir: str | Path | None = None,
    ) -> Path:
        """Download a Roboflow dataset (`'roboflow://ws/proj/1'` or Universe URL) and return its `data.yaml` path."""
        from .integrations import download_roboflow_dataset

        return download_roboflow_dataset(spec, api_key=api_key, format=format, output_dir=output_dir)

    @staticmethod
    def upload_roboflow(
        results: PredictionResult | list[PredictionResult],
        *,
        project: str,
        api_key: str | None = None,
        split: str = "train",
        tag: str = "sparrow-active-learning",
        min_conf: float = 0.0,
        max_conf: float = 1.0,
    ) -> dict[str, Any]:
        """Upload `PredictionResult`s + pre-annotations to a Roboflow project for active-learning review."""
        from .integrations import upload_to_roboflow

        return upload_to_roboflow(
            results,
            project_spec=project,
            api_key=api_key,
            split=split,
            tag=tag,
            min_conf=min_conf,
            max_conf=max_conf,
        )

    @staticmethod
    def doctor(device: str = "auto") -> dict[str, Any]:
        return doctor_report(device=device)

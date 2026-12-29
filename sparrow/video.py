"""HyperVideo Pipeline: SIMD Preprocessing, Pinned H2D Transfer, 3-Stage Async Streaming & Zero-Lag Live Capture."""

from __future__ import annotations

import concurrent.futures
from contextlib import ExitStack
import json
import math
import os
from pathlib import Path
import queue
import threading
import time
from typing import Any, Iterator
from urllib.parse import urlsplit

import numpy as np
from PIL import Image
import torch

from ._video_urls import open_https_capture, open_youtube, youtube_video_id
from .backends import _EXPLICIT_ORT_BACKENDS, align_imgsz
from .results import Boxes, Masks, PredictionResult, candidate_limit, filter_raw_detections
from .ui import AdaptiveProgressBar
from .utils import physical_cpu_count

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v", ".mpeg", ".mpg"}


def _capture_metadata(cap: Any, cv2: Any, is_live: bool) -> tuple[float, int]:
    """Some capture drivers return NaN or negative values for unknown properties."""
    def positive(prop: int, default: float) -> float:
        try:
            value = float(cap.get(prop))
        except (TypeError, ValueError, OverflowError, RuntimeError, cv2.error):
            return default
        return value if math.isfinite(value) and value > 0 else default

    fps = positive(cv2.CAP_PROP_FPS, 30.0)
    count = 0 if is_live else int(positive(cv2.CAP_PROP_FRAME_COUNT, 0.0))
    return fps, count


def is_video_or_stream_source(source: Any) -> bool:
    """Recognize files, video URLs, YouTube links, webcam indices and live streams."""
    if isinstance(source, int):
        return True
    if isinstance(source, (str, Path)):
        s = str(source).strip()
        if s.isdigit():
            return True
        if s.lower().startswith(("rtsp://", "rtmp://", "rtsps://")):
            return True
        if youtube_video_id(source) is not None:
            return True
        p_clean = s.split("?", 1)[0]
        if s.lower().startswith(("http://", "https://")):
            p_clean = p_clean.split("#", 1)[0]
        if Path(p_clean).suffix.lower() in VIDEO_EXTS:
            return True
    return False


def is_live_stream_source(source: Any) -> bool:
    """Return True for webcams and live network video streams where stale frames should be dropped."""
    if isinstance(source, int):
        return True
    if isinstance(source, (str, Path)):
        s = str(source).strip()
        if s.isdigit():
            return True
        if s.lower().startswith(("rtsp://", "rtmp://", "rtsps://")):
            return True
    return False


def compute_letterbox_shape(
    orig_h: int,
    orig_w: int,
    imgsz: int | tuple[int, int],
    rect: bool,
    stride: int = 32,
) -> tuple[int, int, float, float, int, int, int, int]:
    """Compute `(dst_h, dst_w, sx, sy, left, top, nw, nh)` aligned to network stride."""
    ow = max(1, int(orig_w))
    oh = max(1, int(orig_h))
    if isinstance(imgsz, (tuple, list)):
        dst_h = align_imgsz(int(imgsz[0]), stride)
        dst_w = align_imgsz(int(imgsz[1]), stride)
        r = min(float(dst_w) / float(ow), float(dst_h) / float(oh))
        nw = max(1, round(ow * r))
        nh = max(1, round(oh * r))
    else:
        aligned = align_imgsz(int(imgsz), stride)
        r = min(float(aligned) / float(ow), float(aligned) / float(oh))
        nw = max(1, round(ow * r))
        nh = max(1, round(oh * r))
        if rect:
            dst_h = max(stride, ((nh + stride - 1) // stride) * stride)
            dst_w = max(stride, ((nw + stride - 1) // stride) * stride)
        else:
            dst_h = aligned
            dst_w = aligned
    left = (dst_w - nw) // 2
    top = (dst_h - nh) // 2
    sx = float(nw) / float(ow)
    sy = float(nh) / float(oh)
    return dst_h, dst_w, sx, sy, left, top, nw, nh


def can_use_rect(engine: Any, imgsz: int | tuple[int, int]) -> bool:
    """Return True when the active inference tier benefits from stride-32 rectangular shapes."""
    if isinstance(imgsz, (tuple, list)):
        return False
    if getattr(engine, "is_exported_runtime", False):
        return False
    req = str(getattr(engine, "requested_backend", "auto")).strip().lower()
    if req in _EXPLICIT_ORT_BACKENDS or req in ("turbo", "cuda-turbo"):
        return False
    tier = str(getattr(engine, "active_tier", "")).lower()
    if "onnxruntime" in tier or "openvino" in tier or "tensorrt" in tier or "cuda-turbo" in tier:
        return False
    dev = getattr(engine, "device", None)
    if dev is not None and dev.type == "cpu" and hasattr(engine, "_get_cpu_float_engine"):
        try:
            # Square imgsz == 640 falls back to ORT only if native cpu-avx2/cpu-neon cannot build
            if engine._get_cpu_float_engine((640, 640)) is None:
                return False
        except Exception:
            return False
    return True


def resolve_rect_flag(engine: Any, imgsz: int | tuple[int, int], rect: bool | str) -> bool:
    if isinstance(imgsz, (tuple, list)) or getattr(engine, "_static_hw", None) is not None:
        return False
    if isinstance(rect, str):
        rk = rect.strip().lower()
        if rk == "auto":
            return can_use_rect(engine, imgsz)
        return rk in ("true", "1", "yes", "on")
    return bool(rect)


class FastFramePreprocessor:
    """SIMD uint8 letterboxer + pinned H2D GPU uploader / AVX2 NCHW CPU converter."""

    def __init__(self, device: torch.device, fp16: bool = True) -> None:
        self.device = device
        self.fp16 = bool(fp16 and device.type in ("cuda", "mps"))
        self._pinned_u8: torch.Tensor | None = None
        self._pinned_shape: tuple[int, int, int, int] = (0, 0, 0, 0)
        try:
            import cv2  # type: ignore

            self._cv2 = cv2
        except ImportError:
            self._cv2 = None

    def make_canvas(self, dst_h: int, dst_w: int) -> np.ndarray:
        return np.full((dst_h, dst_w, 3), 114, dtype=np.uint8)

    def letterbox_into(
        self,
        frame_u8: np.ndarray,
        canvas_u8: np.ndarray,
        orig_h: int,
        orig_w: int,
        dst_h: int,
        dst_w: int,
        left: int,
        top: int,
        nw: int,
        nh: int,
        *,
        convert_to_rgb: bool = False,
    ) -> None:
        """Resize `frame_u8` directly into `canvas_u8[top:top+nh, left:left+nw]`."""
        cv2 = self._cv2
        # Recycled canvases can contain a previous image with a different
        # aspect ratio. Restore just the padding, including odd trailing pixels.
        if nh < dst_h:
            canvas_u8[:top].fill(114)
            canvas_u8[top + nh:].fill(114)
        if nw < dst_w:
            canvas_u8[top:top + nh, :left].fill(114)
            canvas_u8[top:top + nh, left + nw:].fill(114)
        roi = canvas_u8[top : top + nh, left : left + nw]
        if cv2 is not None:
            src = frame_u8
            if src.ndim == 2:
                src = cv2.cvtColor(src, cv2.COLOR_GRAY2BGR if not convert_to_rgb else cv2.COLOR_GRAY2RGB)
            elif convert_to_rgb:
                # Shrink or resize before color swap when downscaling to save memory bandwidth
                if nw * nh < orig_w * orig_h:
                    cv2.resize(src, (nw, nh), dst=roi, interpolation=cv2.INTER_LINEAR)
                    cv2.cvtColor(roi, cv2.COLOR_BGR2RGB, dst=roi)
                    return
                src = cv2.cvtColor(src, cv2.COLOR_BGR2RGB)
            if (nw, nh) == (orig_w, orig_h):
                np.copyto(roi, src)
            else:
                cv2.resize(src, (nw, nh), dst=roi, interpolation=cv2.INTER_LINEAR)
            return

        # Pure-Pillow fallback
        arr = frame_u8
        if arr.ndim == 2:
            arr = np.repeat(arr[:, :, None], 3, axis=2)
        elif convert_to_rgb:
            arr = arr[:, :, ::-1]
        if (nw, nh) == (orig_w, orig_h):
            np.copyto(roi, arr)
        else:
            pil = Image.fromarray(arr).resize((nw, nh), Image.Resampling.BILINEAR)
            np.copyto(roi, np.asarray(pil, dtype=np.uint8))

    def canvases_to_tensor(self, canvases_u8: list[np.ndarray], *, input_is_bgr: bool) -> torch.Tensor:
        """Convert `[dst_h, dst_w, 3]` uint8 canvases to `[B, 3, H, W]` RGB `[0, 1]` on target device."""
        b = len(canvases_u8)
        dst_h, dst_w = int(canvases_u8[0].shape[0]), int(canvases_u8[0].shape[1])

        if self.device.type == "cuda":
            need_shape = (max(b, self._pinned_shape[0]), dst_h, dst_w, 3)
            if (
                self._pinned_u8 is None
                or self._pinned_shape[1:] != (dst_h, dst_w, 3)
                or self._pinned_shape[0] < b
            ):
                self._pinned_u8 = torch.empty(need_shape, dtype=torch.uint8, pin_memory=True)
                self._pinned_shape = need_shape
            host_view = self._pinned_u8[:b].numpy()
            for idx, c in enumerate(canvases_u8):
                np.copyto(host_view[idx], c)
            u8_gpu = self._pinned_u8[:b].to(device=self.device, non_blocking=True)
            if input_is_bgr:
                u8_gpu = u8_gpu.flip(-1)
            # Permuting contiguous [B, H, W, 3] -> [B, 3, H, W] yields native channels_last layout!
            nchw_u8 = u8_gpu.permute(0, 3, 1, 2)
            out_dtype = torch.float16 if self.fp16 else torch.float32
            return nchw_u8.to(dtype=out_dtype).mul_(1.0 / 255.0)

        # CPU / MPS path: fast AVX2 blobFromImage when OpenCV is installed
        cv2 = self._cv2
        if cv2 is not None:
            if b == 1:
                blob = cv2.dnn.blobFromImage(
                    canvases_u8[0],
                    scalefactor=1.0 / 255.0,
                    size=(dst_w, dst_h),
                    swapRB=bool(input_is_bgr),
                    crop=False,
                )
            else:
                blob = cv2.dnn.blobFromImages(
                    canvases_u8,
                    scalefactor=1.0 / 255.0,
                    size=(dst_w, dst_h),
                    swapRB=bool(input_is_bgr),
                    crop=False,
                )
            t = torch.from_numpy(blob)
            if self.device.type == "mps":
                return t.to(device=self.device, dtype=torch.float16 if self.fp16 else torch.float32)
            return t

        stacked = np.stack(canvases_u8, axis=0)
        if input_is_bgr:
            stacked = stacked[:, :, :, ::-1]
        t = torch.from_numpy(np.ascontiguousarray(stacked.transpose(0, 3, 1, 2))).float().div_(255.0)
        if self.device.type != "cpu":
            t = t.to(device=self.device, dtype=torch.float16 if self.fp16 else torch.float32)
        return t


class VideoWriterHandle:
    """Cross-platform `.mp4`/`.avi` writer with automatic codec fallback (`mp4v -> avc1 -> XVID -> imageio`)."""

    def __init__(self, out_path: Path, fps: float, width: int, height: int) -> None:
        self.out_path = out_path
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        self._cv2_writer = None
        self._iio_writer = None
        fps_safe = float(fps) if (fps and 0.5 < fps < 240.0) else 30.0
        size = (int(width), int(height))

        try:
            import cv2  # type: ignore

            codecs = ("XVID", "MJPG", "mp4v") if out_path.suffix.lower() == ".avi" else ("mp4v", "avc1", "XVID")
            for tag in codecs:
                fourcc = cv2.VideoWriter_fourcc(*tag)
                vw = cv2.VideoWriter(str(out_path), fourcc, fps_safe, size)
                if vw.isOpened():
                    self._cv2_writer = vw
                    break
                vw.release()
        except ImportError:
            pass

        if self._cv2_writer is None:
            try:
                import imageio  # type: ignore

                self._iio_writer = imageio.get_writer(str(out_path), fps=fps_safe)
            except Exception as exc:
                raise ImportError(
                    "Saving annotated video requires `opencv-python` (`pip install opencv-python-headless`) or `imageio[ffmpeg]`."
                ) from exc

    def write_bgr(self, img_bgr: np.ndarray) -> None:
        if self._cv2_writer is not None:
            self._cv2_writer.write(img_bgr)
        elif self._iio_writer is not None:
            self._iio_writer.append_data(img_bgr[:, :, ::-1])

    def write_pil(self, img: Image.Image) -> None:
        rgb = np.asarray(img.convert("RGB"), dtype=np.uint8)
        if self._cv2_writer is not None:
            self._cv2_writer.write(rgb[:, :, ::-1])
        elif self._iio_writer is not None:
            self._iio_writer.append_data(rgb)

    def close(self) -> None:
        if self._cv2_writer is not None:
            self._cv2_writer.release()
            self._cv2_writer = None
        if self._iio_writer is not None:
            self._iio_writer.close()
            self._iio_writer = None


class LatestFrameGrabber:
    """Latest-slot reader thread preventing webcam / RTSP buffer lag on constrained hosts."""

    def __init__(self, cap: Any, stop_event: threading.Event, stride: int = 1) -> None:
        self._cap = cap
        self._stop = stop_event
        self._stride = max(1, int(stride))
        self._cond = threading.Condition()
        self._latest: tuple[int, np.ndarray] | None = None
        self._seq = 0
        self._ended = False
        self._error: BaseException | None = None
        self._thread = threading.Thread(target=self._loop, name="SparrowLiveGrabber", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def _loop(self) -> None:
        raw_idx = 0
        try:
            while not self._stop.is_set():
                ok, frame_bgr = self._cap.read()
                if not ok or frame_bgr is None:
                    with self._cond:
                        self._ended = True
                        self._cond.notify_all()
                    break
                raw_idx += 1
                if (raw_idx - 1) % self._stride != 0:
                    continue
                with self._cond:
                    self._seq += 1
                    self._latest = (raw_idx, frame_bgr)
                    self._cond.notify_all()
        except BaseException as exc:
            with self._cond:
                self._error = exc
                self._ended = True
                self._cond.notify_all()

    def read_latest(self, last_seq: int) -> tuple[int, int, np.ndarray] | None:
        with self._cond:
            while not self._stop.is_set() and self._seq == last_seq and not self._ended:
                self._cond.wait(timeout=0.2)
            if self._error is not None:
                raise self._error
            if self._stop.is_set() or (self._seq == last_seq and self._ended) or self._latest is None:
                return None
            frame_idx, frame_bgr = self._latest
            seq = self._seq
        return seq, frame_idx, frame_bgr

    def stop(self) -> None:
        self._stop.set()
        with self._cond:
            self._cond.notify_all()
        if self._thread.is_alive():
            self._thread.join(timeout=1.5)


class _PrefetchReader:
    """Lossless background frame decoder + SIMD letterboxer pushing into a bounded ring queue."""

    def __init__(
        self,
        cap: Any,
        preproc: FastFramePreprocessor,
        *,
        imgsz: int | tuple[int, int],
        rect: bool,
        stride: int,
        max_frames: int | None,
        queue_cap: int,
        stop_event: threading.Event,
    ) -> None:
        self._cap = cap
        self._preproc = preproc
        self._imgsz: int | tuple[int, int] = (int(imgsz[0]), int(imgsz[1])) if isinstance(imgsz, (tuple, list)) else int(imgsz)
        self._rect = bool(rect)
        self._stride = max(1, int(stride))
        self._max_frames = max_frames
        self._stop = stop_event
        self._ready_q: queue.Queue[Any] = queue.Queue(maxsize=max(1, int(queue_cap)))
        self._free_q: queue.Queue[np.ndarray] = queue.Queue()
        self._pending_item: Any = None
        self._eof = False
        self._geom: tuple[int, int, int, int, float, float, int, int, int, int] | None = None
        self._error: BaseException | None = None
        self._thread = threading.Thread(target=self._loop, name="SparrowVideoPrefetch", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def _borrow_canvas(self, dst_h: int, dst_w: int) -> np.ndarray:
        try:
            buf = self._free_q.get_nowait()
            if buf.shape == (dst_h, dst_w, 3):
                return buf
        except queue.Empty:
            pass
        return self._preproc.make_canvas(dst_h, dst_w)

    def recycle(self, canvas: np.ndarray) -> None:
        try:
            self._free_q.put_nowait(canvas)
        except Exception:
            pass

    def _put_ready(self, item: Any) -> bool:
        while not self._stop.is_set():
            try:
                self._ready_q.put(item, timeout=0.05)
                return True
            except queue.Full:
                continue
        return False

    def _loop(self) -> None:
        raw_idx = 0
        yielded = 0
        try:
            while not self._stop.is_set():
                ok, frame_bgr = self._cap.read()
                if not ok or frame_bgr is None:
                    break
                raw_idx += 1
                if (raw_idx - 1) % self._stride != 0:
                    continue
                oh, ow = int(frame_bgr.shape[0]), int(frame_bgr.shape[1])
                if self._geom is None or self._geom[0] != oh or self._geom[1] != ow:
                    dh, dw, sx, sy, left, top, nw, nh = compute_letterbox_shape(oh, ow, self._imgsz, self._rect)
                    self._geom = (oh, ow, dh, dw, sx, sy, left, top, nw, nh)
                _, _, dh, dw, sx, sy, left, top, nw, nh = self._geom
                canvas = self._borrow_canvas(dh, dw)
                self._preproc.letterbox_into(
                    frame_bgr, canvas, oh, ow, dh, dw, left, top, nw, nh, convert_to_rgb=False
                )
                item = (raw_idx, frame_bgr, canvas, (sx, sy, float(left), float(top)), (ow, oh))
                if not self._put_ready(item):
                    break
                yielded += 1
                if self._max_frames is not None and yielded >= self._max_frames:
                    break
        except BaseException as exc:
            self._error = exc
        finally:
            # Always signal completion without blocking forever
            while True:
                try:
                    self._ready_q.put(None, timeout=0.05)
                    break
                except queue.Full:
                    if self._stop.is_set():
                        try:
                            self._ready_q.get_nowait()
                        except queue.Empty:
                            pass

    def get_batch(self, max_batch: int) -> list[tuple[int, np.ndarray, np.ndarray, tuple[float, float, float, float], tuple[int, int]]]:
        if self._pending_item is not None:
            first = self._pending_item
            self._pending_item = None
        elif self._eof:
            return []
        else:
            first = self._ready_q.get()
        if first is None:
            if self._error is not None:
                raise self._error
            return []
        batch = [first]
        base_shape = first[2].shape
        while len(batch) < max_batch:
            if self._stop.is_set():
                break
            try:
                nxt = self._ready_q.get(timeout=0.1)
            except queue.Empty:
                continue
            if nxt is None:
                self._pending_item = None
                try:
                    self._ready_q.put_nowait(None)
                except queue.Full:
                    self._eof = True
                break
            if nxt[2].shape != base_shape:
                self._pending_item = nxt
                break
            batch.append(nxt)
        return batch

    def stop(self) -> None:
        self._stop.set()
        self._eof = True
        self._pending_item = None
        while not self._ready_q.empty():
            try:
                self._ready_q.get_nowait()
            except queue.Empty:
                break
        if self._thread.is_alive():
            self._thread.join(timeout=1.5)


class _AsyncVideoWriter:
    """Background plot + encode thread overlapping video encoding with neural inference."""

    def __init__(
        self,
        out_path: Path,
        fps: float,
        width: int,
        height: int,
        stop_event: threading.Event,
        *,
        plot_workers: int = 1,
    ) -> None:
        self._handle = VideoWriterHandle(out_path, fps, width, height)
        self._stop = stop_event
        self._n_workers = max(1, int(plot_workers))
        self._pool = (
            concurrent.futures.ThreadPoolExecutor(max_workers=self._n_workers, thread_name_prefix="SparrowPlot")
            if self._n_workers > 1
            else None
        )
        self._q: queue.Queue[Any] = queue.Queue(maxsize=max(16, self._n_workers * 8))
        self._error: BaseException | None = None
        self._closed = False
        self._thread = threading.Thread(target=self._loop, name="SparrowVideoWriter", daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        try:
            while True:
                item = self._q.get()
                if item is None:
                    break
                bgr = item.result() if self._pool is not None else item.plot_bgr()
                self._handle.write_bgr(bgr)
        except BaseException as exc:
            self._error = exc
        finally:
            self._handle.close()

    def submit(self, res: PredictionResult) -> None:
        if self._error is not None:
            raise self._error
        queued_item: Any = self._pool.submit(res.plot_bgr) if self._pool is not None else res
        while not self._stop.is_set():
            try:
                self._q.put(queued_item, timeout=0.05)
                return
            except queue.Full:
                if self._error is not None:
                    raise self._error

    def finish(self, flush: bool = True) -> None:
        if self._closed:
            return
        self._closed = True
        if not flush:
            while not self._q.empty():
                try:
                    dropped = self._q.get_nowait()
                    if self._pool is not None and isinstance(dropped, concurrent.futures.Future):
                        dropped.cancel()
                except queue.Empty:
                    break
        while True:
            try:
                self._q.put(None, timeout=0.05)
                break
            except queue.Full:
                if not flush:
                    try:
                        dropped = self._q.get_nowait()
                        if self._pool is not None and isinstance(dropped, concurrent.futures.Future):
                            dropped.cancel()
                    except queue.Empty:
                        pass
                elif self._error is not None or not self._thread.is_alive():
                    break
        if self._thread.is_alive():
            self._thread.join(timeout=30.0)
        if self._pool is not None:
            self._pool.shutdown(wait=flush, cancel_futures=not flush)
        self._handle.close()
        if flush and self._error is not None:
            raise self._error


def _open_cv2_capture(cap_arg: int | str, is_live: bool) -> Any:
    import cv2  # type: ignore

    if isinstance(cap_arg, str) and cap_arg.lower().startswith("https://"):
        cap = open_https_capture(cv2, cap_arg)
    else:
        cap = cv2.VideoCapture(cap_arg)
    if not cap.isOpened() and os.name == "nt" and isinstance(cap_arg, int):
        cap.release()
        cap = cv2.VideoCapture(cap_arg, cv2.CAP_DSHOW)
    if cap.isOpened() and is_live:
        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass
    return cap


def iter_hyper_video(
    sparrow_obj: Any,
    source: Any,
    *,
    conf: float = 0.25,
    iou: float = 0.50,
    imgsz: int | tuple[int, int] = 640,
    max_det: int = 100,
    mode: str = "standard",
    want_masks: bool = True,
    save: bool = False,
    save_path_or_dir: str | Path = "runs/predict",
    stride: int = 1,
    max_frames: int | None = None,
    batch: int = 1,
    rect: bool | str = "auto",
    drop_stale: bool | None = None,
    tracker: Any = None,
    allowed_classes: set[int] | None = None,
    agnostic_nms: bool = False,
    save_crop: bool = False,
    save_json: bool = False,
    save_cutout: bool = False,
    json_masks: bool = False,
    slice_size: int | tuple[int, int] = 640,
    overlap: float = 0.20,
    quiet: bool = False,
) -> Iterator[PredictionResult]:
    """Stream video / webcam / RTSP predictions at maximum GPU & CPU throughput with O(1) RAM."""
    eng: Any = sparrow_obj.engine
    prep_dev = getattr(eng, "device", None) or torch.device("cpu")
    static_hw = getattr(eng, "_static_hw", None)
    if static_hw is not None:
        eff_imgsz: int | tuple[int, int] = (int(static_hw[0]), int(static_hw[1]))
    elif isinstance(imgsz, (tuple, list)):
        eff_imgsz = (align_imgsz(int(imgsz[0])), align_imgsz(int(imgsz[1])))
    else:
        eff_imgsz = align_imgsz(int(imgsz))
    mode_key = mode.strip().lower()
    is_live = is_live_stream_source(source)
    youtube_id = youtube_video_id(source)
    use_rect = False if static_hw is not None else (resolve_rect_flag(eng, eff_imgsz, rect) if mode_key in ("standard", "single", "fast") else False)
    eff_batch = max(1, int(batch)) if (mode_key in ("standard", "single", "fast") and prep_dev.type == "cuda" and not getattr(eng, "is_exported_runtime", False)) else 1
    cpu_tight = (
        prep_dev.type == "cpu"
        and not getattr(eng, "is_exported_runtime", False)
        and (os.cpu_count() or 4) < physical_cpu_count(16) + 2
    )
    infer_conf = tracker.low_thresh if tracker is not None else float(conf)
    decode_limit = candidate_limit(max_det, allowed_classes, agnostic_nms)

    if youtube_id is not None:
        # Keep the canonical link in results. Signed media URLs stay in the decoder.
        cap_arg: int | str = f"https://www.youtube.com/watch?v={youtube_id}"
        src_label = f"youtube_{youtube_id}"
    elif isinstance(source, int) or (isinstance(source, str) and source.strip().isdigit()):
        cap_arg = int(str(source).strip())
        src_label = f"webcam_{cap_arg}"
    elif isinstance(source, str) and "://" in source:
        cap_arg = source.strip().split("#", 1)[0]
        src_label = Path(urlsplit(cap_arg).path).stem or "stream"
    else:
        p_src = Path(str(source)).expanduser()
        cap_arg = str(p_src) if p_src.exists() else str(source)
        src_label = Path(str(source).split("?", 1)[0]).stem or "stream"

    display_source = str(cap_arg)
    if youtube_id is None and "://" in display_source:
        # A signed link may include temporary credentials in the query.
        address = urlsplit(display_source)
        display_source = address._replace(netloc=address.netloc.rsplit("@", 1)[-1], query="", fragment="").geturl()

    target = Path(save_path_or_dir)
    if target.suffix.lower() not in VIDEO_EXTS:
        target = target / f"{src_label}_pred.mp4"
    if save and isinstance(cap_arg, str) and "://" not in cap_arg and target.is_file() and target.samefile(cap_arg):
        raise ValueError(f"Output would overwrite the source video {target}. Choose a different output path.")
    if save or save_json or save_crop or save_cutout:
        target.parent.mkdir(parents=True, exist_ok=True)
    out_video_path = target if save else None
    json_stream = None

    def save_frame_data(result: PredictionResult) -> None:
        nonlocal json_stream
        if save_crop and len(result):
            result.save_crops(target.parent / "crops", file_stem=src_label)
        if save_cutout and len(result):
            result.save_crops(target.parent / "cutouts", file_stem=src_label, mask_cutout=True)
        if save_json:
            if json_stream is None:
                json_stream = target.with_suffix(".jsonl").open("w", encoding="utf-8", buffering=1)
            json_stream.write(json.dumps(result.to_dict(include_masks=json_masks)) + "\n")

    try:
        import cv2  # type: ignore

        use_cv2 = True
    except ImportError as exc:
        if youtube_id is not None:
            raise ImportError("YouTube links require OpenCV. Install with pip install opencv-python-headless.") from exc
        cv2 = None  # type: ignore
        use_cv2 = False

    step_stride = max(1, int(stride))

    if use_cv2:
        if youtube_id is not None:
            cap, is_live = open_youtube(youtube_id, cv2)
        else:
            cap = _open_cv2_capture(cap_arg, is_live=is_live)
            if not cap.isOpened():
                cap.release()
                raise FileNotFoundError(f"Could not open video/stream source: {display_source}")
        use_drop_stale = is_live if drop_stale is None else bool(drop_stale)
        fps, total_f = _capture_metadata(cap, cv2, is_live)
        if max_frames is not None and total_f > 0:
            total_f = min(total_f, max_frames * step_stride)
        show_bar = total_f > 0 and not quiet
        pbar = AdaptiveProgressBar(max(1, total_f // step_stride), prefix=f"Video {src_label}", quiet=not show_bar)

        preproc = FastFramePreprocessor(prep_dev, fp16=getattr(eng, "fp16", False))
        stop_event = threading.Event()
        grabber: LatestFrameGrabber | None = None
        prefetcher: _PrefetchReader | None = None
        async_writer: _AsyncVideoWriter | None = None
        completed_cleanly = False

        try:
            yielded = 0
            if use_drop_stale or cpu_tight or mode_key not in ("standard", "single", "fast"):
                # Live zero-lag stream (or multi-view high-res mode on video)
                if use_drop_stale:
                    grabber = LatestFrameGrabber(cap, stop_event, stride=step_stride)
                    grabber.start()
                last_seq = 0
                raw_idx = 0
                canvas_cache: np.ndarray | None = None
                geom_cache: tuple[int, int, int, int, float, float, int, int, int, int] | None = None
                from .evaluator import infer_pil_advanced

                while True:
                    if grabber is not None:
                        got = grabber.read_latest(last_seq)
                        if got is None:
                            break
                        last_seq, frame_idx, frame_bgr = got
                    else:
                        ok, frame_bgr = cap.read()
                        if not ok or frame_bgr is None:
                            break
                        raw_idx += 1
                        if (raw_idx - 1) % step_stride != 0:
                            continue
                        frame_idx = raw_idx

                    oh, ow = int(frame_bgr.shape[0]), int(frame_bgr.shape[1])
                    t0 = time.perf_counter()
                    if mode_key in ("standard", "single", "fast"):
                        if geom_cache is None or geom_cache[0] != oh or geom_cache[1] != ow:
                            dh, dw, sx, sy, left, top, nw, nh = compute_letterbox_shape(oh, ow, eff_imgsz, use_rect)
                            geom_cache = (oh, ow, dh, dw, sx, sy, left, top, nw, nh)
                            canvas_cache = preproc.make_canvas(dh, dw)
                        _, _, dh, dw, sx, sy, left, top, nw, nh = geom_cache
                        assert canvas_cache is not None
                        preproc.letterbox_into(frame_bgr, canvas_cache, oh, ow, dh, dw, left, top, nw, nh, convert_to_rgb=False)
                        if hasattr(eng, "can_infer_cpu_u8") and eng.can_infer_cpu_u8((dh, dw)):
                            boxes_np, scores_np, labels_np, masks_any = eng.infer_single_u8_canvas(
                                canvas_cache, (sx, sy, float(left), float(top)), (ow, oh),
                                is_bgr=True, conf=infer_conf, iou=iou, max_det=decode_limit, want_masks=want_masks,
                            )
                        else:
                            x_t = preproc.canvases_to_tensor([canvas_cache], input_is_bgr=True)
                            boxes_np, scores_np, labels_np, masks_any = eng.infer_single_letterboxed(
                                x_t, (sx, sy, float(left), float(top)), (ow, oh),
                                conf=infer_conf, iou=iou, max_det=decode_limit, want_masks=want_masks,
                            )
                    else:
                        pil_tmp = Image.fromarray(frame_bgr[:, :, ::-1])
                        boxes_np, scores_np, labels_np, masks_any = infer_pil_advanced(
                            eng,
                            pil_tmp,
                            imgsz=eff_imgsz,
                            conf=infer_conf,
                            iou=iou,
                            max_det=decode_limit,
                            mode=mode,
                            want_masks=want_masks,
                            slice_size=slice_size,
                            overlap=overlap,
                        )

                    boxes_np, scores_np, labels_np, masks_any = filter_raw_detections(
                        boxes_np,
                        scores_np,
                        labels_np,
                        masks_any,
                        allowed_classes=allowed_classes,
                        agnostic_nms=agnostic_nms,
                        max_det=max_det,
                        iou=iou,
                    )
                    track_ids = None
                    trails_map = None
                    lbl_ctx = None
                    if tracker is not None:
                        boxes_np, scores_np, labels_np, track_ids, masks_any = tracker.update(
                            boxes_np, scores_np, labels_np, masks_any, orig_shape=(oh, ow)
                        )
                        trails_map = tracker.get_trails(track_ids)
                        lbl_ctx = tracker.get_label_context(track_ids)

                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    res = PredictionResult(
                        boxes=Boxes(boxes_np, scores_np, labels_np, (oh, ow), id=track_ids),
                        masks=Masks(masks_any, (oh, ow)) if (want_masks and masks_any is not None) else None,
                        names=sparrow_obj.names,
                        orig_shape=(oh, ow),
                        path=f"{display_source}#frame={frame_idx}",
                        speed={"total_ms": round(dt_ms, 2), "backend": eng.active_tier, "mode": mode, "frame": frame_idx},
                        orig_bgr=frame_bgr,
                        trails=trails_map,
                        label_context=lbl_ctx,
                    )
                    save_frame_data(res)
                    if out_video_path is not None:
                        if async_writer is None:
                            async_writer = _AsyncVideoWriter(out_video_path, fps / step_stride, ow, oh, stop_event, plot_workers=min(4, max(2, (os.cpu_count() or 4) // 2)) if prep_dev.type != "cpu" else 1)
                        async_writer.submit(res)
                    yielded += 1
                    if show_bar:
                        pbar.update(yielded, {"dets": len(res), "ms": round(dt_ms, 1)})
                    yield res
                    if max_frames is not None and yielded >= max_frames:
                        break
            else:
                # Full-speed async producer-consumer video file pipeline
                q_cap = max(4, eff_batch * 2) if prep_dev.type == "cuda" else 2
                prefetcher = _PrefetchReader(
                    cap,
                    preproc,
                    imgsz=eff_imgsz,
                    rect=use_rect,
                    stride=step_stride,
                    max_frames=max_frames,
                    queue_cap=q_cap,
                    stop_event=stop_event,
                )
                prefetcher.start()

                while True:
                    batch_items = prefetcher.get_batch(eff_batch)
                    if not batch_items:
                        break
                    t0 = time.perf_counter()
                    canvases = [it[2] for it in batch_items]
                    tfms = [it[3] for it in batch_items]
                    whs = [it[4] for it in batch_items]
                    if (
                        len(canvases) == 1
                        and hasattr(eng, "can_infer_cpu_u8")
                        and eng.can_infer_cpu_u8((int(canvases[0].shape[0]), int(canvases[0].shape[1])))
                    ):
                        c0 = canvases[0]
                        preds = [
                            eng.infer_single_u8_canvas(
                                c0,
                                tfms[0],
                                whs[0],
                                is_bgr=True,
                                conf=infer_conf,
                                iou=iou,
                                max_det=decode_limit,
                                want_masks=want_masks,
                            )
                        ]
                        prefetcher.recycle(c0)
                    else:
                        x_b = preproc.canvases_to_tensor(canvases, input_is_bgr=True)
                        for c_buf in canvases:
                            prefetcher.recycle(c_buf)

                        if hasattr(eng, "infer_batch_letterboxed") and getattr(eng, "supports_image_batch", True):
                            preds = eng.infer_batch_letterboxed(
                                x_b, tfms, whs, conf=infer_conf, iou=iou, max_det=decode_limit, want_masks=want_masks
                            )
                        else:
                            preds = [
                                eng.infer_single_letterboxed(
                                    x_b[k : k + 1], tfms[k], whs[k], conf=infer_conf, iou=iou, max_det=decode_limit, want_masks=want_masks
                                )
                                for k in range(len(tfms))
                            ]
                    dt_per_f_ms = ((time.perf_counter() - t0) * 1000.0) / max(1, len(batch_items))

                    stop_now = False
                    for (frame_idx, frame_bgr, _, _, (ow, oh)), (boxes_np, scores_np, labels_np, masks_any) in zip(batch_items, preds):
                        boxes_np, scores_np, labels_np, masks_any = filter_raw_detections(
                            boxes_np,
                            scores_np,
                            labels_np,
                            masks_any,
                            allowed_classes=allowed_classes,
                            agnostic_nms=agnostic_nms,
                            max_det=max_det,
                            iou=iou,
                        )
                        track_ids = None
                        trails_map = None
                        lbl_ctx = None
                        if tracker is not None:
                            boxes_np, scores_np, labels_np, track_ids, masks_any = tracker.update(
                                boxes_np, scores_np, labels_np, masks_any, orig_shape=(oh, ow)
                            )
                            trails_map = tracker.get_trails(track_ids)
                            lbl_ctx = tracker.get_label_context(track_ids)
                        res = PredictionResult(
                            boxes=Boxes(boxes_np, scores_np, labels_np, (oh, ow), id=track_ids),
                            masks=Masks(masks_any, (oh, ow)) if (want_masks and masks_any is not None) else None,
                            names=sparrow_obj.names,
                            orig_shape=(oh, ow),
                            path=f"{display_source}#frame={frame_idx}",
                            speed={"total_ms": round(dt_per_f_ms, 2), "backend": eng.active_tier, "mode": mode, "frame": frame_idx},
                            orig_bgr=frame_bgr,
                            trails=trails_map,
                            label_context=lbl_ctx,
                        )
                        save_frame_data(res)
                        if out_video_path is not None:
                            if async_writer is None:
                                async_writer = _AsyncVideoWriter(out_video_path, fps / step_stride, ow, oh, stop_event, plot_workers=min(4, max(2, (os.cpu_count() or 4) // 2)) if prep_dev.type != "cpu" else 1)
                            async_writer.submit(res)
                        yielded += 1
                        if show_bar:
                            pbar.update(yielded, {"dets": len(res), "ms": round(dt_per_f_ms, 1)})
                        yield res
                        if max_frames is not None and yielded >= max_frames:
                            stop_now = True
                            break
                    if stop_now:
                        break
            completed_cleanly = True
        finally:
            stop_event.set()
            # Run every cleanup even if a writer reports an error while draining.
            with ExitStack() as cleanup:
                if show_bar:
                    cleanup.callback(pbar.close)
                cleanup.callback(cap.release)
                if async_writer is not None:
                    cleanup.callback(async_writer.finish, flush=completed_cleanly)
                if prefetcher is not None:
                    cleanup.callback(prefetcher.stop)
                if grabber is not None:
                    cleanup.callback(grabber.stop)
                if json_stream is not None:
                    cleanup.callback(json_stream.close)
        return

    # Pure imageio fallback when OpenCV is not installed
    try:
        import imageio  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "Video inference requires `opencv-python-headless` (`pip install opencv-python-headless`) or `imageio[ffmpeg]`."
        ) from exc

    from .evaluator import infer_pil_advanced

    reader = imageio.get_reader(str(cap_arg))
    meta = reader.get_meta_data() or {}
    fps = float(meta.get("fps") or 30.0)
    writer: VideoWriterHandle | None = None
    yielded = 0
    try:
        for frame_idx, frame_rgb in enumerate(reader, start=1):
            if (frame_idx - 1) % step_stride != 0:
                continue
            t0 = time.perf_counter()
            pil_im = Image.fromarray(np.asarray(frame_rgb, dtype=np.uint8)).convert("RGB")
            orig_w, orig_h = pil_im.size
            boxes_np, scores_np, labels_np, masks_any = infer_pil_advanced(
                eng,
                pil_im,
                imgsz=eff_imgsz,
                conf=infer_conf,
                iou=iou,
                max_det=decode_limit,
                mode=mode,
                want_masks=want_masks,
                slice_size=slice_size,
                overlap=overlap,
            )
            boxes_np, scores_np, labels_np, masks_any = filter_raw_detections(
                boxes_np,
                scores_np,
                labels_np,
                masks_any,
                allowed_classes=allowed_classes,
                agnostic_nms=agnostic_nms,
                max_det=max_det,
                iou=iou,
            )
            track_ids = None
            trails_map = None
            lbl_ctx = None
            if tracker is not None:
                boxes_np, scores_np, labels_np, track_ids, masks_any = tracker.update(
                    boxes_np, scores_np, labels_np, masks_any, orig_shape=(orig_h, orig_w)
                )
                trails_map = tracker.get_trails(track_ids)
                lbl_ctx = tracker.get_label_context(track_ids)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            res = PredictionResult(
                boxes=Boxes(boxes_np, scores_np, labels_np, (orig_h, orig_w), id=track_ids),
                masks=Masks(masks_any, (orig_h, orig_w)) if (want_masks and masks_any is not None) else None,
                names=sparrow_obj.names,
                orig_shape=(orig_h, orig_w),
                path=f"{display_source}#frame={frame_idx}",
                orig_img=pil_im,
                speed={"total_ms": round(dt_ms, 2), "backend": eng.active_tier, "mode": mode, "frame": frame_idx},
                trails=trails_map,
                label_context=lbl_ctx,
            )
            save_frame_data(res)
            if out_video_path is not None:
                if writer is None:
                    writer = VideoWriterHandle(out_video_path, fps / step_stride, orig_w, orig_h)
                writer.write_bgr(res.plot_bgr())
            yielded += 1
            yield res
            if max_frames is not None and yielded >= max_frames:
                break
    finally:
        if json_stream is not None:
            json_stream.close()
        reader.close()
        if writer is not None:
            writer.close()

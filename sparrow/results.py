"""Ergonomic prediction containers (`Results`, `Boxes`, `Masks`), crisp rendering & ecosystem interop."""

from __future__ import annotations

from functools import lru_cache
import json
import math
from pathlib import Path
from typing import Any, Iterator

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

from .cpu_masks import RoiMask
from .sparse_rle import encode_crops


def _bgr_image(bgr: np.ndarray) -> Image.Image:
    """Unpack the channel order in Pillow's decoder, without a strided RGB copy."""
    h, w = bgr.shape[:2]
    return Image.frombytes("RGB", (w, h), np.ascontiguousarray(bgr), "raw", "BGR")


def _bgr_canvas(image: Image.Image) -> np.ndarray:
    """Return a writable copy for drawing without modifying the source photo."""
    rgb = image if image.mode == "RGB" else image.convert("RGB")
    return np.frombuffer(rgb.tobytes("raw", "BGR"), dtype=np.uint8).reshape(rgb.height, rgb.width, 3).copy()


@lru_cache(maxsize=1)
def _try_cv2() -> Any:
    try:
        import cv2  # type: ignore

        return cv2
    except ImportError:
        return None


@lru_cache(maxsize=128)
def _get_blend_lut_bgr(b: int, g: int, r: int, fill_q: int) -> np.ndarray:
    """Precompute a 256-entry 3-channel uint8 LUT matching `((pix * keep_q + c * fill_q + 128) >> 8)`."""
    keep_q = 256 - fill_q
    x = np.arange(256, dtype=np.uint16)[:, None]
    c = np.array([b, g, r], dtype=np.uint16)[None, :]
    return (((x * keep_q + c * fill_q + 128) >> 8).astype(np.uint8))[None, :, :]

# Distinct, high-contrast colorblind-friendly palette (RGB)
PALETTE: tuple[tuple[int, int, int], ...] = (
    (16, 185, 129),   # Emerald
    (56, 189, 248),   # Sky
    (245, 158, 11),   # Amber
    (244, 63, 94),    # Rose
    (168, 85, 247),   # Purple
    (34, 197, 94),    # Green
    (251, 113, 133),  # Pink
    (59, 130, 246),   # Blue
    (234, 179, 8),    # Yellow
    (20, 184, 166),   # Teal
)


@lru_cache(maxsize=16)
def _get_label_font(size_px: int) -> Any:
    """Resolve a crisp TrueType sans-serif font across Linux, macOS, Windows, and Colab."""
    candidates = (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/Library/Fonts/Arial Bold.ttf",
        "C:/Windows/Fonts/segoeuib.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
    )
    for fp in candidates:
        if Path(fp).is_file():
            try:
                return ImageFont.truetype(fp, size=size_px)
            except Exception:
                continue
    try:
        return ImageFont.load_default(size=size_px)  # type: ignore[call-arg]
    except Exception:
        return ImageFont.load_default()


def _mask_boundary_ring(m_sub: np.ndarray, thick: bool = False) -> np.ndarray:
    """Compute a crisp 1-2px interior boundary ring on a boolean ROI mask without SciPy/OpenCV."""
    if m_sub.size == 0 or m_sub.shape[0] < 3 or m_sub.shape[1] < 3:
        return m_sub
    pad = np.pad(m_sub, 1, mode="constant", constant_values=False)
    eroded = (
        pad[:-2, :-2] & pad[:-2, 1:-1] & pad[:-2, 2:]
        & pad[1:-1, :-2] & m_sub & pad[1:-1, 2:]
        & pad[2:, :-2] & pad[2:, 1:-1] & pad[2:, 2:]
    )
    ring = m_sub & (~eroded)
    if thick and m_sub.shape[0] >= 5 and m_sub.shape[1] >= 5:
        p2 = np.pad(eroded, 1, mode="constant", constant_values=False)
        eroded2 = (
            p2[:-2, :-2] & p2[:-2, 1:-1] & p2[:-2, 2:]
            & p2[1:-1, :-2] & eroded & p2[1:-1, 2:]
            & p2[2:, :-2] & p2[2:, 1:-1] & p2[2:, 2:]
        )
        ring = m_sub & (~eroded2)
    return ring


def mask_crop_to_polygon(m_sub: np.ndarray, ox: int, oy: int, max_points: int = 64) -> list[float]:
    """Extract a clean polygon `[x1, y1, x2, y2, ...]` in native pixel coordinates from an ROI boolean mask."""
    if m_sub is None or m_sub.size == 0 or not np.any(m_sub):
        return []
    try:
        import cv2  # type: ignore

        u8 = (m_sub.astype(np.uint8)) * 255
        contours, _ = cv2.findContours(u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return []
        largest = max(contours, key=cv2.contourArea)
        if len(largest) < 3:
            return []
        peri = cv2.arcLength(largest, True)
        approx = cv2.approxPolyDP(largest, max(0.75, 0.004 * peri), True)
        pts = approx.reshape(-1, 2)
        if len(pts) > max_points:
            idx = np.linspace(0, len(pts) - 1, max_points, dtype=int)
            pts = pts[idx]
        if len(pts) < 3:
            pts = largest.reshape(-1, 2)
            if len(pts) > max_points:
                pts = pts[np.linspace(0, len(pts) - 1, max_points, dtype=int)]
        if len(pts) < 3:
            return []
        out: list[float] = []
        for px, py in pts:
            out.extend([float(px + ox), float(py + oy)])
        return out
    except ImportError:
        # Pure-NumPy radial boundary trace fallback when OpenCV is not installed
        ring = _mask_boundary_ring(m_sub, thick=False)
        ys, xs = np.nonzero(ring)
        if len(xs) < 3:
            ys, xs = np.nonzero(m_sub)
            if len(xs) < 3:
                return []
        cx, cy = float(xs.mean()), float(ys.mean())
        angles = np.arctan2(ys.astype(np.float64) - cy, xs.astype(np.float64) - cx)
        n_bins = min(max_points, max(12, len(xs) // 2))
        bins = np.linspace(-math.pi, math.pi, n_bins + 1)
        poly_pts: list[tuple[float, float]] = []
        dists = (xs - cx) ** 2 + (ys - cy) ** 2
        for b_i in range(n_bins):
            in_b = (angles >= bins[b_i]) & (angles < bins[b_i + 1])
            if np.any(in_b):
                sub_idx = np.nonzero(in_b)[0]
                far_k = sub_idx[int(np.argmax(dists[sub_idx]))]
                poly_pts.append((float(xs[far_k] + ox), float(ys[far_k] + oy)))
        if len(poly_pts) < 3:
            return []
        flat: list[float] = []
        for px, py in poly_pts:
            flat.extend([px, py])
        return flat


class Boxes:
    """Bounding box container in native image pixel coordinates."""

    def __init__(
        self,
        xyxy: np.ndarray | torch.Tensor,
        conf: np.ndarray | torch.Tensor,
        cls: np.ndarray | torch.Tensor,
        orig_shape: tuple[int, int],
        id: np.ndarray | torch.Tensor | None = None,
    ):
        b = xyxy.detach().cpu().numpy() if isinstance(xyxy, torch.Tensor) else np.asarray(xyxy)
        c = conf.detach().cpu().numpy() if isinstance(conf, torch.Tensor) else np.asarray(conf)
        k = cls.detach().cpu().numpy() if isinstance(cls, torch.Tensor) else np.asarray(cls)
        self.xyxy = b.reshape(-1, 4).astype(np.float32) if b.size else np.zeros((0, 4), dtype=np.float32)
        self.conf = c.reshape(-1).astype(np.float32) if c.size else np.zeros((0,), dtype=np.float32)
        self.cls = k.reshape(-1).astype(np.int64) if k.size else np.zeros((0,), dtype=np.int64)
        self.orig_shape = (int(orig_shape[0]), int(orig_shape[1]))  # (H, W)
        if id is None:
            self.id: np.ndarray | None = None
        else:
            tid = id.detach().cpu().numpy() if isinstance(id, torch.Tensor) else np.asarray(id)
            self.id = tid.reshape(-1).astype(np.int64) if tid.size else np.zeros((0,), dtype=np.int64)

    def __len__(self) -> int:
        return int(self.xyxy.shape[0])

    def __getitem__(self, idx: int | slice | list[int] | np.ndarray | torch.Tensor) -> "Boxes":
        if isinstance(idx, torch.Tensor):
            idx_np: Any = idx.detach().cpu().numpy()
        elif isinstance(idx, (int, np.integer)):
            n = len(self)
            idx = int(idx)
            i = idx + n if idx < 0 else idx
            if i < 0 or i >= n:
                raise IndexError(f"Boxes index {idx} out of range for length {n}")
            idx_np = [i]
        else:
            idx_np = idx
        sub_id = self.id[idx_np] if self.id is not None else None
        return Boxes(self.xyxy[idx_np], self.conf[idx_np], self.cls[idx_np], self.orig_shape, id=sub_id)

    @property
    def data(self) -> np.ndarray:
        """Return `[N, 6]` (`[x1, y1, x2, y2, conf, cls]`) or `[N, 7]` (`[x1, y1, x2, y2, id, conf, cls]`) float32 array."""
        n = len(self)
        if self.id is not None and len(self.id) == n:
            if n == 0:
                return np.zeros((0, 7), dtype=np.float32)
            return np.concatenate(
                (
                    self.xyxy,
                    self.id[:, None].astype(np.float32),
                    self.conf[:, None],
                    self.cls[:, None].astype(np.float32),
                ),
                axis=1,
            )
        if n == 0:
            return np.zeros((0, 6), dtype=np.float32)
        return np.concatenate((self.xyxy, self.conf[:, None], self.cls[:, None].astype(np.float32)), axis=1)

    @property
    def xywh(self) -> np.ndarray:
        if len(self) == 0:
            return np.zeros((0, 4), dtype=np.float32)
        w = self.xyxy[:, 2] - self.xyxy[:, 0]
        h = self.xyxy[:, 3] - self.xyxy[:, 1]
        cx = self.xyxy[:, 0] + 0.5 * w
        cy = self.xyxy[:, 1] + 0.5 * h
        return np.stack((cx, cy, w, h), axis=-1)

    @property
    def xyxyn(self) -> np.ndarray:
        if len(self) == 0:
            return np.zeros((0, 4), dtype=np.float32)
        h, w = max(1, self.orig_shape[0]), max(1, self.orig_shape[1])
        scale = np.array([w, h, w, h], dtype=np.float32)
        return self.xyxy / scale

    @property
    def xywhn(self) -> np.ndarray:
        if len(self) == 0:
            return np.zeros((0, 4), dtype=np.float32)
        h, w = max(1, self.orig_shape[0]), max(1, self.orig_shape[1])
        scale = np.array([w, h, w, h], dtype=np.float32)
        return self.xywh / scale


class Masks:
    """Instance mask container supporting both full `[N, H, W]` arrays and memory-frugal `RoiMask` slices."""

    def __init__(self, masks: np.ndarray | torch.Tensor | list[RoiMask], orig_shape: tuple[int, int]):
        self.orig_shape = (int(orig_shape[0]), int(orig_shape[1]))  # (H, W)
        self._roi_masks: list[RoiMask] | None = None
        self._dense: np.ndarray | None = None
        if isinstance(masks, list):
            self._roi_masks = masks
        elif isinstance(masks, torch.Tensor):
            arr = masks.detach().cpu().numpy().astype(bool)
            self._dense = arr if arr.ndim == 3 else np.zeros((0, *self.orig_shape), dtype=bool)
        else:
            arr = np.asarray(masks, dtype=bool)
            self._dense = arr if arr.ndim == 3 else np.zeros((0, *self.orig_shape), dtype=bool)

    def __len__(self) -> int:
        if self._roi_masks is not None:
            return len(self._roi_masks)
        return int(self._dense.shape[0]) if self._dense is not None else 0

    def __getitem__(self, idx: int | slice | list[int] | np.ndarray | torch.Tensor) -> "Masks":
        n = len(self)
        if isinstance(idx, torch.Tensor):
            idx_any: Any = idx.detach().cpu().numpy()
        elif isinstance(idx, (int, np.integer)):
            idx = int(idx)
            i = idx + n if idx < 0 else idx
            if i < 0 or i >= n:
                raise IndexError(f"Masks index {idx} out of range for length {n}")
            idx_any = [i]
        else:
            idx_any = idx
        if self._roi_masks is not None:
            indices = np.arange(n)[idx_any].reshape(-1).tolist()
            return Masks([self._roi_masks[int(k)] for k in indices], self.orig_shape)
        if isinstance(idx_any, np.ndarray) and idx_any.ndim == 0:
            idx_any = idx_any.reshape(1)
        return Masks(self.data[idx_any], self.orig_shape)

    @property
    def conf(self) -> np.ndarray | None:
        """Per-mask confidence when available. Duplicate masks have zero confidence."""
        if not self._roi_masks or self._roi_masks[0].score is None:
            return None
        return np.asarray([m.score for m in self._roi_masks], dtype=np.float32)

    def _crop(self, i: int) -> tuple[np.ndarray, int, int]:
        """Return the visible region of one mask. Internal callers treat it as read-only."""
        h, w = self.orig_shape
        if self._roi_masks is not None:
            rm = self._roi_masks[i]
            mask = getattr(rm, "mask", getattr(rm, "crop", None))
            if mask is not None and mask.size:
                x, y = int(rm.x), int(rm.y)
                x0, y0 = max(x, 0), max(y, 0)
                x1, y1 = min(w, x + mask.shape[1]), min(h, y + mask.shape[0])
                if x0 < x1 and y0 < y1:
                    return mask[y0 - y:y1 - y, x0 - x:x1 - x].astype(bool, copy=False), x0, y0
        else:
            # Find the extent without allocating two index arrays per foreground pixel.
            dense = self.data[i]
            ys = np.flatnonzero(dense.any(axis=1))
            if len(ys):
                y0, y1 = int(ys[0]), int(ys[-1]) + 1
                xs = np.flatnonzero(dense[y0:y1].any(axis=0))
                x0, x1 = int(xs[0]), int(xs[-1]) + 1
                return dense[y0:y1, x0:x1], x0, y0
        return np.empty((0, 0), dtype=bool), 0, 0

    def _crop_views(self) -> list[tuple[np.ndarray, int, int]]:
        """Internal read-only windows for rendering and serialization."""
        return [self._crop(i) for i in range(len(self))]

    def iter_crops(self) -> list[tuple[np.ndarray, int, int]]:
        """Return `(bool_crop, ox, oy)` per instance without expanding compact masks."""
        crops = self._crop_views()
        if self._roi_masks is not None:
            # Keep the original API's independent arrays for consumers that draw on crops.
            return [(crop.copy(), x, y) for crop, x, y in crops]
        return crops

    @property
    def area(self) -> np.ndarray:
        """Foreground pixel count per instance in original image coordinates."""
        if self._roi_masks is None:
            return np.fromiter((np.count_nonzero(mask) for mask in self.data), dtype=np.int64, count=len(self))
        return np.fromiter((np.count_nonzero(self._crop(i)[0]) for i in range(len(self))), dtype=np.int64)

    def to_rle(self) -> list[dict[str, Any]]:
        """Lossless, JSON-ready COCO masks in detection order, including holes and disjoint regions."""
        return encode_crops(self._crop_views(), self.orig_shape)

    @property
    def xy(self) -> list[np.ndarray]:
        """Polygon boundary coordinates `[K_i, 2]` in native pixel space for each instance."""
        out: list[np.ndarray] = []
        for crop, ox, oy in self.iter_crops():
            poly = mask_crop_to_polygon(crop, ox, oy)
            out.append(np.asarray(poly, dtype=np.float32).reshape(-1, 2) if poly else np.zeros((0, 2), dtype=np.float32))
        return out

    @property
    def xyn(self) -> list[np.ndarray]:
        """Normalized `[0, 1]` polygon boundary coordinates `[K_i, 2]` for each instance."""
        h, w = max(1.0, float(self.orig_shape[0])), max(1.0, float(self.orig_shape[1]))
        scale = np.array([w, h], dtype=np.float32)
        return [pts / scale if len(pts) else pts for pts in self.xy]

    @property
    def data(self) -> np.ndarray:
        """Materialize `[N, H, W]` boolean array in native image coordinates."""
        if self._dense is not None:
            return self._dense
        h, w = self.orig_shape
        n = len(self._roi_masks or [])
        out = np.zeros((n, h, w), dtype=bool)
        for i in range(n):
            mask, x, y = self._crop(i)
            rh, rw = mask.shape
            out[i, y:y + rh, x:x + rw] = mask
        self._dense = out
        return out


@lru_cache(maxsize=1024)
def _get_pill_sprite_bgr(
    txt: str,
    color_rgb: tuple[int, int, int],
    font_px: int,
    pad_x: int,
    pad_y: int,
    radius: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Render and cache a rounded TrueType label pill sprite as `(bgr_u8, mask_bool)`."""
    font = _get_label_font(font_px)
    probe = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    try:
        tb = probe.textbbox((0, 0), txt, font=font)
        tw, th = max(1, tb[2] - tb[0]), max(1, tb[3] - tb[1])
        toff_x, toff_y = tb[0], tb[1]
    except Exception:
        tw, th = max(1, len(txt) * 7), font_px
        toff_x, toff_y = 0, 0
    pill_w = max(2, tw + 2 * pad_x)
    pill_h = max(2, th + 2 * pad_y)
    im = Image.new("RGB", (pill_w, pill_h), color_rgb)
    lum = 0.299 * color_rgb[0] + 0.587 * color_rgb[1] + 0.114 * color_rgb[2]
    fg = (10, 15, 25) if lum > 148 else (250, 252, 255)
    ImageDraw.Draw(im).text((pad_x - toff_x, pad_y - toff_y), txt, fill=fg, font=font)

    mask_im = Image.new("L", (pill_w, pill_h), 0)
    mask_draw = ImageDraw.Draw(mask_im)
    try:
        mask_draw.rounded_rectangle((0, 0, pill_w - 1, pill_h - 1), radius=radius, fill=255)
    except Exception:
        mask_draw.rectangle((0, 0, pill_w - 1, pill_h - 1), fill=255)

    sprite_bgr = np.ascontiguousarray(np.asarray(im, dtype=np.uint8)[:, :, ::-1])
    sprite_mask = np.asarray(mask_im, dtype=np.uint8) > 127
    return sprite_bgr, sprite_mask


def _fiftyone_span(
    start: float, length: float, size: int, offset: int, occupied: np.ndarray
) -> tuple[float, float, int, int]:
    """Return a normalized interval and the pixel bounds FiftyOne will render."""
    end = start + length
    if occupied.size:
        start = min(start, (offset + int(occupied[0])) / size)
        end = max(end, (offset + int(occupied[-1]) + 1) / size)
    start = max(0.0, start)
    length = min(1.0, end) - start
    # FiftyOne truncates each endpoint. Keep a pixel boundary such as
    # (29 / 100) * 100 from rounding down to 28 at the far edge.
    if occupied.size and int((start + length) * size) <= offset + int(occupied[-1]):
        length = min(1.0 - start, length + math.ulp(1.0))
    return start, length, int(start * size), int((start + length) * size)


def _fiftyone_mask(
    crop: tuple[np.ndarray, int, int], box: list[float], w: int, h: int
) -> tuple[list[float], np.ndarray | None]:
    """Fit the visible foreground without expanding the box for empty ROI padding."""
    mask, ox, oy = crop
    mask = mask[max(0, -oy) : h - oy, max(0, -ox) : w - ox]
    ox, oy = max(0, ox), max(0, oy)
    xs = np.flatnonzero(mask.any(axis=0))
    ys = np.flatnonzero(mask.any(axis=1))
    x, width, left, right = _fiftyone_span(box[0], box[2], w, ox, xs)
    y, height, top, bottom = _fiftyone_span(box[1], box[3], h, oy, ys)
    if right <= left or bottom <= top:
        return box, None
    out = np.zeros((bottom - top, right - left), dtype=bool)
    if xs.size:
        x0, x1 = int(xs[0]), int(xs[-1]) + 1
        y0, y1 = int(ys[0]), int(ys[-1]) + 1
        dx, dy = ox - left, oy - top
        out[dy + y0 : dy + y1, dx + x0 : dx + x1] = mask[y0:y1, x0:x1]
    return [x, y, width, height], out


def prediction_filename(source: str | None, index: int, used_stems: set[str]) -> str:
    """Reserve a distinct basename for each image, its JSON and its crops in a batch."""
    path = Path(source) if source and "://" not in source else Path(f"pred_{index:04d}.jpg")
    stem = path.stem
    suffix = index
    while stem.casefold() in used_stems:
        stem = f"{path.stem}_{suffix:04d}"
        suffix += 1
    used_stems.add(stem.casefold())
    return stem + path.suffix


def candidate_limit(max_det: int, allowed_classes: set[int] | None, agnostic_nms: bool) -> int:
    """Keep the normal decoder budget until class filtering and cross-class NMS finish."""
    if max_det < 1:
        raise ValueError("max_det must be positive")
    return max(100, max_det) if allowed_classes is not None or agnostic_nms else max_det


def filter_raw_detections(
    boxes_np: np.ndarray,
    scores_np: np.ndarray,
    labels_np: np.ndarray,
    masks_any: Any,
    *,
    allowed_classes: set[int] | None = None,
    agnostic_nms: bool = False,
    max_det: int | None = None,
    iou: float = 0.50,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, Any]:
    """Filter raw detections by class whitelist and/or class-agnostic NMS prior to tracking/wrapping."""
    n = len(boxes_np)
    if n == 0 or (allowed_classes is None and not agnostic_nms and (max_det is None or n <= max_det)):
        return boxes_np, scores_np, labels_np, masks_any
    idx = np.arange(n, dtype=np.int64)
    if allowed_classes is not None:
        keep_c = np.isin(labels_np, np.fromiter(allowed_classes, dtype=np.int64))
        idx = idx[keep_c]
    if agnostic_nms and len(idx) > 1:
        import torchvision

        keep_t = torchvision.ops.nms(
            torch.from_numpy(np.ascontiguousarray(boxes_np[idx], dtype=np.float32)),
            torch.from_numpy(np.ascontiguousarray(scores_np[idx], dtype=np.float32)),
            float(iou),
        )
        idx = idx[keep_t.detach().cpu().numpy()]
    if max_det is not None:
        idx = idx[:max_det]
    if len(idx) == n:
        return boxes_np, scores_np, labels_np, masks_any
    b_out = boxes_np[idx]
    s_out = scores_np[idx]
    l_out = labels_np[idx]
    if masks_any is None:
        m_out = None
    elif isinstance(masks_any, list):
        m_out = [masks_any[int(k)] for k in idx.tolist()]
    else:
        m_out = masks_any[idx]
    return b_out, s_out, l_out, m_out


class PredictionResult:
    """Single-image inference output from `Sparrow.predict` / `model(...)`."""

    def __init__(
        self,
        boxes: Boxes,
        masks: Masks | None,
        names: dict[int, str],
        orig_shape: tuple[int, int],
        path: str | None = None,
        orig_img: Image.Image | None = None,
        speed: dict[str, Any] | None = None,
        orig_bgr: np.ndarray | None = None,
        trails: dict[int, np.ndarray] | None = None,
        label_context: tuple[dict[int, np.ndarray], dict[int, list[float]]] | None = None,
    ) -> None:
        self.boxes = boxes
        self.masks = masks
        self.names = names
        self.orig_shape = (int(orig_shape[0]), int(orig_shape[1]))  # (H, W)
        self.path = path
        self._orig_img = orig_img
        self._orig_bgr = orig_bgr
        self.speed = speed
        self.trails = trails
        self.label_context = label_context

    def __repr__(self) -> str:
        return f"PredictionResult(len={len(self)}, shape={self.orig_shape}, path={self.path!r})"

    @property
    def orig_img(self) -> Image.Image | None:
        if self._orig_img is None and self._orig_bgr is not None:
            self._orig_img = _bgr_image(self._orig_bgr)
        return self._orig_img

    @orig_img.setter
    def orig_img(self, value: Image.Image | None) -> None:
        self._orig_img = value

    def __len__(self) -> int:
        return len(self.boxes)

    def __getitem__(self, idx: int | slice | list[int] | np.ndarray | torch.Tensor) -> "PredictionResult":
        sub_boxes = self.boxes[idx]
        sub_masks = self.masks[idx] if (self.masks is not None and len(self.masks) == len(self.boxes)) else None
        sub_trails: dict[int, np.ndarray] | None = None
        if self.trails is not None and sub_boxes.id is not None:
            keep_ids = {int(tid) for tid in sub_boxes.id.tolist()}
            sub_trails = {tid: pts for tid, pts in self.trails.items() if tid in keep_ids}
        return PredictionResult(
            boxes=sub_boxes,
            masks=sub_masks,
            names=self.names,
            orig_shape=self.orig_shape,
            path=self.path,
            orig_img=self._orig_img,
            speed=self.speed,
            orig_bgr=self._orig_bgr,
            trails=sub_trails,
            label_context=self.label_context,
        )

    def __iter__(self):
        for i in range(len(self)):
            yield self[i]

    def summary(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        has_ids = self.boxes.id is not None and len(self.boxes.id) == len(self.boxes)
        for i in range(len(self.boxes)):
            cid = int(self.boxes.cls[i])
            x1, y1, x2, y2 = [round(float(v), 2) for v in self.boxes.xyxy[i]]
            item: dict[str, Any] = {
                "class": cid,
                "name": self.names.get(cid, f"class_{cid}"),
                "confidence": round(float(self.boxes.conf[i]), 4),
                "box": {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
            }
            if has_ids and self.boxes.id is not None:
                item["track_id"] = int(self.boxes.id[i])
            rows.append(item)
        return rows

    def to_dict(self, *, include_masks: bool = False) -> dict[str, Any]:
        """Optionally include a lossless COCO RLE segmentation on each detection."""
        detections = self.summary()
        if include_masks and self.masks is not None:
            for item, rle in zip(detections, self.masks.to_rle(), strict=True):
                item["segmentation"] = rle
        return {
            "path": self.path,
            "shape": {"height": self.orig_shape[0], "width": self.orig_shape[1]},
            "speed": self.speed or {},
            "detections": detections,
        }

    def to_json(self, indent: int | None = 2, *, include_masks: bool = False) -> str:
        return json.dumps(self.to_dict(include_masks=include_masks), indent=indent)

    def to_csv(self) -> str:
        """Serialize detections as a RFC-4180 CSV string (`class,name,confidence,x1,y1,x2,y2[,track_id]`)."""
        import csv
        import io

        buf = io.StringIO()
        has_ids = self.boxes.id is not None and len(self.boxes.id) == len(self.boxes)
        cols = ["class", "name", "confidence", "x1", "y1", "x2", "y2"] + (["track_id"] if has_ids else [])
        writer = csv.writer(buf, lineterminator="\n")
        writer.writerow(cols)
        for d in self.summary():
            row: list[Any] = [
                d["class"],
                d["name"],
                d["confidence"],
                d["box"]["x1"],
                d["box"]["y1"],
                d["box"]["x2"],
                d["box"]["y2"],
            ]
            if has_ids:
                row.append(d.get("track_id", -1))
            writer.writerow(row)
        return buf.getvalue()

    def to_df(self) -> Any:
        """Convert detections into a `pandas.DataFrame` (or `polars.DataFrame` if pandas is not installed)."""
        rows: list[dict[str, Any]] = []
        for d in self.summary():
            flat = {
                "class": d["class"],
                "name": d["name"],
                "confidence": d["confidence"],
                "x1": d["box"]["x1"],
                "y1": d["box"]["y1"],
                "x2": d["box"]["x2"],
                "y2": d["box"]["y2"],
            }
            if "track_id" in d:
                flat["track_id"] = d["track_id"]
            rows.append(flat)
        cols = ["class", "name", "confidence", "x1", "y1", "x2", "y2"] + (
            ["track_id"] if (self.boxes.id is not None) else []
        )
        try:
            import pandas as pd  # type: ignore

            return pd.DataFrame(rows, columns=cols)
        except ImportError:
            pass
        try:
            import polars as pl  # type: ignore

            return pl.DataFrame(rows) if rows else pl.DataFrame(schema={c: pl.Float64 for c in cols})
        except ImportError as exc:
            raise ImportError(
                "`to_df()` requires `pandas` or `polars`. Install via `pip install pandas` or use `res.summary()` / `res.to_csv()`."
            ) from exc

    def to_fiftyone(self) -> Any:
        """Convert predictions directly into a Voxel51 `fiftyone.Detections` label list (with tight ROI masks)."""
        try:
            import fiftyone.core.labels as fol  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "`to_fiftyone()` requires `fiftyone`. Install via: `pip install fiftyone`"
            ) from exc

        h, w = max(1, self.orig_shape[0]), max(1, self.orig_shape[1])
        n = len(self.boxes)
        if n == 0:
            return fol.Detections(detections=[])
        crops = self.masks.iter_crops() if (self.masks is not None and len(self.masks) == n) else None
        has_ids = self.boxes.id is not None and len(self.boxes.id) == n
        dets = []
        for i in range(n):
            cid = int(self.boxes.cls[i])
            x1, y1, x2, y2 = [float(v) for v in self.boxes.xyxy[i]]
            rel_box = [x1 / w, y1 / h, max(0.0, x2 - x1) / w, max(0.0, y2 - y1) / h]
            fo_mask = None
            if crops is not None:
                rel_box, fo_mask = _fiftyone_mask(crops[i], rel_box, w, h)
            kw: dict[str, Any] = {
                "label": self.names.get(cid, f"class_{cid}"),
                "bounding_box": rel_box,
                "confidence": float(self.boxes.conf[i]),
            }
            if fo_mask is not None:
                kw["mask"] = fo_mask
            if has_ids and self.boxes.id is not None:
                kw["index"] = int(self.boxes.id[i])
            dets.append(fol.Detection(**kw))
        return fol.Detections(detections=dets)

    def to_label_studio(
        self,
        *,
        from_name: str = "label",
        to_name: str = "image",
        model_version: str = "sparrow-1.0",
        use_polygons: bool = True,
    ) -> dict[str, Any]:
        """Export predictions as a ready-to-import Label Studio `predictions` dictionary (`%` coordinates)."""
        h, w = max(1, self.orig_shape[0]), max(1, self.orig_shape[1])
        n = len(self.boxes)
        polys = self.masks.xyn if (use_polygons and self.masks is not None and len(self.masks) == n) else None
        ls_results: list[dict[str, Any]] = []
        for i in range(n):
            cid = int(self.boxes.cls[i])
            cname = self.names.get(cid, f"class_{cid}")
            sc = float(self.boxes.conf[i])
            if polys is not None and len(polys[i]) >= 3:
                pts_pct = [[round(float(px) * 100.0, 3), round(float(py) * 100.0, 3)] for px, py in polys[i]]
                ls_results.append(
                    {
                        "id": f"sparrow_{i}",
                        "type": "polygonlabels",
                        "from_name": from_name,
                        "to_name": to_name,
                        "original_width": w,
                        "original_height": h,
                        "score": round(sc, 4),
                        "value": {"points": pts_pct, "polygonlabels": [cname]},
                    }
                )
            else:
                x1, y1, x2, y2 = [float(v) for v in self.boxes.xyxy[i]]
                ls_results.append(
                    {
                        "id": f"sparrow_{i}",
                        "type": "rectanglelabels",
                        "from_name": from_name,
                        "to_name": to_name,
                        "original_width": w,
                        "original_height": h,
                        "score": round(sc, 4),
                        "value": {
                            "x": round(x1 / w * 100.0, 3),
                            "y": round(y1 / h * 100.0, 3),
                            "width": round(max(0.0, x2 - x1) / w * 100.0, 3),
                            "height": round(max(0.0, y2 - y1) / h * 100.0, 3),
                            "rotation": 0,
                            "rectanglelabels": [cname],
                        },
                    }
                )
        mean_sc = float(self.boxes.conf.mean()) if n > 0 else 0.0
        return {"model_version": model_version, "score": round(mean_sc, 4), "result": ls_results}

    def to_cvat_xml(self, *, image_id: int = 0, image_name: str | None = None) -> str:
        """Export predictions as a CVAT for Images 1.1 `<image>` XML element (`<box>` + `<polygon>`)."""
        from xml.sax.saxutils import escape

        h, w = self.orig_shape
        nm = escape(image_name or (Path(self.path).name if self.path else f"image_{image_id:04d}.jpg"))
        n = len(self.boxes)
        polys = self.masks.xy if (self.masks is not None and len(self.masks) == n) else None
        lines = [f'<image id="{int(image_id)}" name="{nm}" width="{w}" height="{h}">']
        for i in range(n):
            cid = int(self.boxes.cls[i])
            cname = escape(self.names.get(cid, f"class_{cid}"))
            x1, y1, x2, y2 = [float(v) for v in self.boxes.xyxy[i]]
            lines.append(
                f'  <box label="{cname}" occluded="0" xtl="{x1:.2f}" ytl="{y1:.2f}" xbr="{x2:.2f}" ybr="{y2:.2f}" z_order="0"/>'
            )
            if polys is not None and len(polys[i]) >= 3:
                pts_str = ";".join(f"{float(px):.2f},{float(py):.2f}" for px, py in polys[i])
                lines.append(f'  <polygon label="{cname}" occluded="0" points="{pts_str}" z_order="0"/>')
        lines.append("</image>")
        return "\n".join(lines)

    def crops(
        self,
        *,
        pad: int | float = 0,
        mask_cutout: bool = False,
        save_dir: str | Path | None = None,
        file_stem: str | None = None,
    ) -> list[dict[str, Any]]:
        """Extract tight per-instance image crops (optionally RGBA mask-isolated cutouts for VLM/OCR/CLIP)."""
        items = []
        has_ids = self.boxes.id is not None and len(self.boxes.id) == len(self)
        for i, crop, box, cid, name, saved in self._crop_images(pad, mask_cutout, save_dir, file_stem):
            # The RGBA result preserves original RGB values under transparency.
            # Only the OpenCV representation uses a black background.
            if crop.mode == "RGBA":
                matte = Image.new("RGB", crop.size)
                matte.paste(crop, mask=crop.getchannel("A"))
                bgr = _bgr_canvas(matte)
            elif self._orig_bgr is not None:
                x0, y0, x1, y1 = box
                bgr = self._orig_bgr[y0:y1, x0:x1].copy()
            else:
                bgr = _bgr_canvas(crop)
            items.append({
                "image": crop,
                "bgr": bgr,
                "box": box,
                "class": cid,
                "name": name,
                "confidence": float(self.boxes.conf[i]),
                "track_id": int(self.boxes.id[i]) if has_ids else None,
                "saved_path": saved,
            })
        return items

    def save_crops(
        self,
        save_dir: str | Path,
        *,
        mask_cutout: bool = False,
        pad: int | float = 0,
        file_stem: str | None = None,
    ) -> list[Path]:
        """Return saved JPEG or cutout PNG paths in detection order.

        For cutouts, pixels outside the predicted mask are transparent black.
        Use `crops(mask_cutout=True)` to retain the original RGB under the alpha channel.
        """
        if mask_cutout and len(self) and (self.masks is None or len(self.masks) != len(self)):
            raise ValueError("Transparent cutouts require a segmentation mask for every detection.")
        crops = self._crop_images(pad, mask_cutout, save_dir, file_stem, clear_background=True)
        return [path for *_, path in crops if path is not None]

    def _crop_images(
        self, pad: int | float, mask_cutout: bool, save_dir: str | Path | None, file_stem: str | None,
        *, clear_background: bool = False,
    ) -> Iterator[tuple[int, Image.Image, list[int], int, str, Path | None]]:
        if self._orig_bgr is None and self._orig_img is None:
            raise ValueError("Cannot extract crops because `orig_img` / `orig_bgr` is not attached to this result.")
        h, w = self.orig_shape
        n = len(self.boxes)
        masks = self.masks if mask_cutout and self.masks is not None and len(self.masks) == n else None
        out_root = Path(save_dir) if save_dir is not None else None
        stem = Path(file_stem).name if file_stem else (
            Path(self.path).stem if self.path and "://" not in self.path else "frame"
        )
        frame = (self.speed or {}).get("frame")
        if frame is not None:
            stem = f"{stem}_frame_{int(frame):06d}"

        for i in range(n):
            x1, y1, x2, y2 = [float(v) for v in self.boxes.xyxy[i]]
            bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
            px = int(round(pad * bw)) if isinstance(pad, float) and 0.0 < pad < 1.0 else int(pad)
            py = int(round(pad * bh)) if isinstance(pad, float) and 0.0 < pad < 1.0 else int(pad)
            cx0 = max(0, min(w - 1, int(math.floor(x1)) - px))
            cy0 = max(0, min(h - 1, int(math.floor(y1)) - py))
            cx1 = max(cx0 + 1, min(w, int(math.ceil(x2)) + px))
            cy1 = max(cy0 + 1, min(h, int(math.ceil(y2)) + py))

            # Crop before converting channels, especially important for small objects on large photos.
            if self._orig_bgr is not None:
                pil_crop = _bgr_image(self._orig_bgr[cy0:cy1, cx0:cx1])
            else:
                pil_crop = self._orig_img.crop((cx0, cy0, cx1, cy1))
                if pil_crop.mode != "RGB":
                    pil_crop = pil_crop.convert("RGB")
                pil_crop.info.clear()
            cid = int(self.boxes.cls[i])
            cname = self.names.get(cid, f"class_{cid}")
            if masks is not None:
                m_sub, ox, oy = masks._crop(i)
                alpha = np.zeros((cy1 - cy0, cx1 - cx0), dtype=np.uint8)
                if m_sub.size > 0:
                    ix0 = max(cx0, int(ox))
                    iy0 = max(cy0, int(oy))
                    ix1 = min(cx1, int(ox) + m_sub.shape[1])
                    iy1 = min(cy1, int(oy) + m_sub.shape[0])
                    if ix1 > ix0 and iy1 > iy0:
                        m_win = m_sub[iy0 - int(oy) : iy1 - int(oy), ix0 - int(ox) : ix1 - int(ox)]
                        alpha[iy0 - cy0 : iy1 - cy0, ix0 - cx0 : ix1 - cx0] = m_win.astype(np.uint8) * 255
                opacity = Image.fromarray(alpha)
                if clear_background:
                    isolated = Image.new("RGBA", pil_crop.size)
                    isolated.paste(pil_crop, mask=opacity)
                    pil_crop = isolated
                else:
                    pil_crop.putalpha(opacity)

            saved_path: Path | None = None
            if out_root is not None:
                safe_cls = "".join(ch if (ch.isalnum() or ch in ("-", "_")) else "_" for ch in cname) or f"class_{cid}"
                cls_dir = out_root / safe_cls
                cls_dir.mkdir(parents=True, exist_ok=True)
                ext = ".png" if masks is not None else ".jpg"
                saved_path = cls_dir / f"{stem}_crop_{i + 1:04d}{ext}"
                pil_crop.save(saved_path)

            yield i, pil_crop, [cx0, cy0, cx1, cy1], cid, cname, saved_path

    def anonymize_bgr(
        self,
        *,
        classes: list[int | str] | set[int | str] | None = None,
        mode: str = "blur",
        strength: int = 31,
        use_masks: bool = True,
    ) -> np.ndarray:
        """Blur, pixelate, or blackout matched instances along exact mask silhouettes (or boxes) in BGR space."""
        h, w = self.orig_shape
        if self._orig_bgr is not None:
            canvas = self._orig_bgr.copy()
        elif self._orig_img is not None:
            canvas = _bgr_canvas(self._orig_img)
        else:
            return np.zeros((h, w, 3), dtype=np.uint8)

        n = len(self.boxes)
        if n == 0:
            return canvas

        allowed_cids: set[int] | None = None
        if classes is not None:
            allowed_cids = set()
            inv = {nm.lower(): cid for cid, nm in self.names.items()}
            for item in classes:
                if isinstance(item, int):
                    allowed_cids.add(int(item))
                else:
                    s = str(item).strip().lower()
                    if s in inv:
                        allowed_cids.add(inv[s])
                    elif s.isdigit():
                        allowed_cids.add(int(s))

        cv2 = _try_cv2()
        mode_low = mode.strip().lower()
        k_blur = max(5, int(strength) | 1)
        masks = self.masks if use_masks and self.masks is not None and len(self.masks) == n else None

        def _redact_patch(patch: np.ndarray) -> np.ndarray:
            ph, pw = patch.shape[:2]
            if ph <= 1 or pw <= 1:
                return patch
            if mode_low in ("solid", "black", "fill"):
                return np.full_like(patch, 24)
            if mode_low in ("pixelate", "mosaic"):
                block = max(4, k_blur // 3)
                sw, sh = max(1, pw // block), max(1, ph // block)
                if cv2 is not None:
                    small = cv2.resize(patch, (sw, sh), interpolation=cv2.INTER_LINEAR)
                    return cv2.resize(small, (pw, ph), interpolation=cv2.INTER_NEAREST)
                ys = np.clip((np.arange(ph) * sh // ph) * (ph // sh), 0, ph - 1)
                xs = np.clip((np.arange(pw) * sw // pw) * (pw // sw), 0, pw - 1)
                return patch[np.ix_(ys, xs)]
            if cv2 is not None:
                kx = min(k_blur, max(3, (pw // 2) * 2 + 1))
                ky = min(k_blur, max(3, (ph // 2) * 2 + 1))
                return cv2.GaussianBlur(patch, (kx, ky), 0)
            # Pure-NumPy downsample + bilinear upsample fallback when OpenCV is absent
            sw, sh = max(1, pw // max(2, k_blur // 4)), max(1, ph // max(2, k_blur // 4))
            pil_p = Image.fromarray(patch[:, :, ::-1]).resize((sw, sh), Image.Resampling.BILINEAR)
            return np.ascontiguousarray(np.asarray(pil_p.resize((pw, ph), Image.Resampling.BILINEAR))[:, :, ::-1])

        for i in range(n):
            cid = int(self.boxes.cls[i])
            if allowed_cids is not None and cid not in allowed_cids:
                continue
            if masks is not None:
                # Read only selected classes. Keep compositing in detection order
                # since overlapping objects can sample already-redacted pixels.
                mask, x, y = masks._crop(i)
                if mask.size:
                    sub = canvas[y:y + mask.shape[0], x:x + mask.shape[1]]
                    red = _redact_patch(sub)
                    if cv2 is not None:
                        cv2.copyTo(red, mask.view(np.uint8), sub)
                    else:
                        np.copyto(sub, red, where=mask[..., None])
                    continue
            rx1, ry1, rx2, ry2 = [float(v) for v in self.boxes.xyxy[i]]
            bx0 = max(0, min(w - 1, int(round(rx1))))
            by0 = max(0, min(h - 1, int(round(ry1))))
            bx1 = max(bx0 + 1, min(w, int(round(rx2))))
            by1 = max(by0 + 1, min(h, int(round(ry2))))
            if bx1 > bx0 and by1 > by0:
                canvas[by0:by1, bx0:bx1] = _redact_patch(canvas[by0:by1, bx0:bx1])
        return canvas

    def anonymize(
        self,
        *,
        classes: list[int | str] | set[int | str] | None = None,
        mode: str = "blur",
        strength: int = 31,
        use_masks: bool = True,
    ) -> Image.Image:
        """Return an RGB `PIL.Image` with matched instances blurred, pixelated, or blacked out."""
        bgr = self.anonymize_bgr(classes=classes, mode=mode, strength=strength, use_masks=use_masks)
        return _bgr_image(bgr)

    def to_supervision(self) -> Any:
        """Convert predictions directly into a Roboflow `supervision.Detections` object."""
        try:
            import supervision as sv  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "`to_supervision()` requires the `supervision` package. Install via: `pip install supervision`"
            ) from exc

        n = len(self.boxes)
        if n == 0:
            return sv.Detections.empty()
        class_names = np.array([self.names.get(int(c), f"class_{int(c)}") for c in self.boxes.cls], dtype=object)
        mask_arr = self.masks.data if (self.masks is not None and len(self.masks) == n) else None
        kw: dict[str, Any] = {
            "xyxy": self.boxes.xyxy.copy(),
            "mask": mask_arr,
            "confidence": self.boxes.conf.copy(),
            "class_id": self.boxes.cls.astype(int),
            "data": {"class_name": class_names},
        }
        if self.boxes.id is not None and len(self.boxes.id) == n:
            kw["tracker_id"] = self.boxes.id.astype(int)
        return sv.Detections(**kw)

    def to_yolo_lines(self, *, masks: bool = True) -> list[str]:
        """Format predictions as Ultralytics YOLO `.txt` normalized box or polygon lines."""
        lines: list[str] = []
        n = len(self.boxes)
        if n == 0:
            return lines
        use_poly = bool(masks and self.masks is not None and len(self.masks) == n)
        polys_norm = self.masks.xyn if use_poly and self.masks is not None else None
        xywhn = self.boxes.xywhn
        for i in range(n):
            cid = int(self.boxes.cls[i])
            if polys_norm is not None and len(polys_norm[i]) >= 3:
                coords = " ".join(f"{float(v):.6f}" for v in polys_norm[i].reshape(-1))
                lines.append(f"{cid} {coords}")
            else:
                cx, cy, bw, bh = [float(v) for v in xywhn[i]]
                lines.append(f"{cid} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
        return lines

    def to_coco_annotations(
        self,
        *,
        image_id: int = 1,
        start_ann_id: int = 1,
        category_ids: list[int] | None = None,
        mask_format: str = "polygon",
    ) -> list[dict[str, Any]]:
        """Export COCO annotations with polygon outlines or exact `mask_format="rle"` masks."""
        if mask_format not in ("polygon", "rle"):
            raise ValueError("mask_format must be 'polygon' or 'rle'")
        anns: list[dict[str, Any]] = []
        n = len(self.boxes)
        if n == 0:
            return anns
        masks = self.masks if self.masks is not None and len(self.masks) == n else None
        rles = masks.to_rle() if mask_format == "rle" and masks is not None else None
        for i in range(n):
            cls_idx = int(self.boxes.cls[i])
            cat_id = int(category_ids[cls_idx]) if (category_ids and cls_idx < len(category_ids)) else cls_idx
            x1, y1, x2, y2 = [float(v) for v in self.boxes.xyxy[i]]
            bw, bh = max(0.0, x2 - x1), max(0.0, y2 - y1)
            seg: list[list[float]] | dict = []
            area = bw * bh
            if masks is not None:
                crop_i, ox, oy = masks._crop(i)
                if rles is not None:
                    area = float(np.count_nonzero(crop_i))
                    seg = rles[i]
                elif crop_i.size > 0:
                    area = float(np.count_nonzero(crop_i))
                    poly = mask_crop_to_polygon(crop_i, ox, oy)
                    if len(poly) >= 6:
                        seg = [[round(v, 2) for v in poly]]
            anns.append(
                {
                    "id": start_ann_id + i,
                    "image_id": int(image_id),
                    "category_id": cat_id,
                    "bbox": [round(x1, 2), round(y1, 2), round(bw, 2), round(bh, 2)],
                    "area": round(area, 2),
                    "iscrowd": 0,
                    "score": round(float(self.boxes.conf[i]), 4),
                    "segmentation": seg,
                }
            )
        return anns

    def plot_bgr(
        self,
        *,
        conf: bool = True,
        labels: bool = True,
        boxes: bool = True,
        masks: bool = True,
        trails: bool = True,
        box_style: str = "standard",
        line_width: int | None = None,
        mask_alpha: float = 0.38,
    ) -> np.ndarray:
        """Render masks, contours, motion trails, boxes/calipers, and de-collided label pills in `uint8` BGR space."""
        h, w = self.orig_shape
        if self._orig_bgr is not None:
            canvas = self._orig_bgr.copy()
        elif self._orig_img is not None:
            canvas = _bgr_canvas(self._orig_img)
        else:
            canvas = np.full((h, w, 3), (38, 24, 18), dtype=np.uint8)

        min_dim = min(h, w)
        lw = line_width or max(2, int(round(min_dim / 300)))
        font_px = max(12, min(28, int(round(min_dim / 46))))
        thick_ring = min_dim >= 720
        cv2 = _try_cv2()
        track_ids = self.boxes.id if (self.boxes.id is not None and len(self.boxes.id) == len(self.boxes)) else None

        if masks and self.masks is not None and len(self.masks) > 0:
            fill_q = int(round(float(np.clip(mask_alpha, 0.05, 0.85)) * 256.0))
            keep_q = 256 - fill_q
            crops_list = self.masks._crop_views()
            line_type = cv2.LINE_AA if (cv2 is not None and len(crops_list) <= 64) else (cv2.LINE_8 if cv2 is not None else 0)
            max_rh = max((c[0].shape[0] for c in crops_list if c[0].size > 0), default=0)
            max_rw = max((c[0].shape[1] for c in crops_list if c[0].size > 0), default=0)
            blend_buf = np.empty((max_rh, max_rw, 3), dtype=np.uint8) if (cv2 is not None and max_rh > 0 and max_rw > 0) else None

            for i, (m_sub, ox, oy) in enumerate(crops_list):
                if m_sub.size == 0:
                    continue
                rh, rw = m_sub.shape
                if oy < 0 or ox < 0 or oy + rh > h or ox + rw > w:
                    rh = max(0, min(rh, h - max(0, oy)))
                    rw = max(0, min(rw, w - max(0, ox)))
                    if rh <= 0 or rw <= 0:
                        continue
                    m_sub = m_sub[:rh, :rw]
                    ox = max(0, ox)
                    oy = max(0, oy)
                cid = int(self.boxes.cls[i]) if i < len(self.boxes) else i
                col_key = int(track_ids[i]) if track_ids is not None else cid
                rgb = PALETTE[col_key % len(PALETTE)]
                sub = canvas[oy : oy + rh, ox : ox + rw]
                er = min(255, int(rgb[0] * 1.12 + 24))
                eg = min(255, int(rgb[1] * 1.12 + 24))
                eb = min(255, int(rgb[2] * 1.12 + 24))

                if cv2 is not None and blend_buf is not None:
                    m_u8 = m_sub.view(np.uint8) if m_sub.flags.c_contiguous else np.ascontiguousarray(m_sub, dtype=np.uint8)
                    if cv2.countNonZero(m_u8) == 0:
                        continue
                    blended = blend_buf[:rh, :rw]
                    cv2.LUT(sub, _get_blend_lut_bgr(int(rgb[2]), int(rgb[1]), int(rgb[0]), fill_q), dst=blended)
                    cv2.copyTo(blended, m_u8, sub)
                    if rh >= 3 and rw >= 3:
                        contours, _ = cv2.findContours(m_u8.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                        if contours:
                            cv2.drawContours(
                                canvas,
                                contours,
                                -1,
                                (eb, eg, er),
                                thickness=2 if thick_ring else 1,
                                lineType=line_type,
                                offset=(int(ox), int(oy)),
                            )
                else:
                    if not np.any(m_sub):
                        continue
                    bgr_u16 = np.array((rgb[2], rgb[1], rgb[0]), dtype=np.uint16)
                    pix = sub[m_sub].astype(np.uint16)
                    sub[m_sub] = ((pix * keep_q + bgr_u16 * fill_q + 128) >> 8).astype(np.uint8)
                    ring = _mask_boundary_ring(m_sub, thick=thick_ring)
                    if np.any(ring):
                        edge_u16 = np.array((eb, eg, er), dtype=np.uint16)
                        r_pix = sub[ring].astype(np.uint16)
                        sub[ring] = ((r_pix * 36 + edge_u16 * 220 + 128) >> 8).astype(np.uint8)

        # Render tapered, alpha-blended trajectory trails for tracked instances
        if trails and self.trails and cv2 is not None:
            trail_layer = canvas.copy()
            has_trail_segs = False
            for tid, pts in self.trails.items():
                if len(pts) < 2:
                    continue
                rgb_t = PALETTE[int(tid) % len(PALETTE)]
                bgr_t = (min(255, int(rgb_t[2] * 1.1 + 20)), min(255, int(rgb_t[1] * 1.1 + 20)), min(255, int(rgb_t[0] * 1.1 + 20)))
                n_pts = len(pts)
                for k in range(1, n_pts):
                    p0 = (int(round(float(pts[k - 1, 0]))), int(round(float(pts[k - 1, 1]))))
                    p1 = (int(round(float(pts[k, 0]))), int(round(float(pts[k, 1]))))
                    if p0 == p1:
                        continue
                    frac = k / float(max(1, n_pts - 1))
                    seg_th = max(1, int(round(1.0 + frac * (lw + 1.2))))
                    cv2.line(trail_layer, p0, p1, bgr_t, thickness=seg_th, lineType=cv2.LINE_AA)
                    has_trail_segs = True
            if has_trail_segs:
                cv2.addWeighted(trail_layer, 0.62, canvas, 0.38, 0.0, dst=canvas)

        pad_x = max(5, lw * 2)
        pad_y = max(3, lw)
        rad = max(3, lw + 2)
        b_style = box_style.strip().lower()
        draw_boxes = bool(boxes and b_style != "none")
        placed_pills: list[tuple[int, int, int, int]] = []

        # Sort indices by descending confidence so prominent objects claim clean label slots first
        order_idx = (
            np.argsort(-self.boxes.conf).tolist()
            if len(self.boxes) > 1
            else list(range(len(self.boxes)))
        )

        use_smooth_labels = bool(labels and track_ids is not None and self.label_context is not None)
        smooth_pills: list[list[Any]] = []

        for i in order_idx:
            rx1, ry1, rx2, ry2 = [float(v) for v in self.boxes.xyxy[i]]
            x1 = max(0, min(w - 1, int(round(rx1))))
            y1 = max(0, min(h - 1, int(round(ry1))))
            x2 = max(0, min(w - 1, int(round(rx2))))
            y2 = max(0, min(h - 1, int(round(ry2))))
            if x2 <= x1 or y2 <= y1:
                continue
            cid = int(self.boxes.cls[i])
            col_key = int(track_ids[i]) if track_ids is not None else cid
            rgb = PALETTE[col_key % len(PALETTE)]
            bgr = (int(rgb[2]), int(rgb[1]), int(rgb[0]))
            if draw_boxes:
                if b_style == "caliper" and cv2 is not None:
                    tick = max(6, min(22, int(round(0.18 * min(x2 - x1, y2 - y1)))))
                    c_lw = max(1, lw - 1) if masks else lw
                    for (cx, cy), (dx, dy) in (
                        ((x1, y1), (1, 1)),
                        ((x2, y1), (-1, 1)),
                        ((x1, y2), (1, -1)),
                        ((x2, y2), (-1, -1)),
                    ):
                        cv2.line(canvas, (cx, cy), (cx + dx * tick, cy), bgr, thickness=c_lw, lineType=cv2.LINE_AA)
                        cv2.line(canvas, (cx, cy), (cx, cy + dy * tick), bgr, thickness=c_lw, lineType=cv2.LINE_AA)
                elif cv2 is not None:
                    cv2.rectangle(canvas, (x1, y1), (x2, y2), bgr, thickness=lw, lineType=cv2.LINE_AA)
                else:
                    xb2, yb2 = min(w, x2 + 1), min(h, y2 + 1)
                    canvas[y1 : min(yb2, y1 + lw), x1:xb2] = bgr
                    canvas[max(y1, yb2 - lw) : yb2, x1:xb2] = bgr
                    canvas[y1:yb2, x1 : min(xb2, x1 + lw)] = bgr
                    canvas[y1:yb2, max(x1, xb2 - lw) : xb2] = bgr
            if labels:
                cname = self.names.get(cid, f"class_{cid}")
                txt = f"{cname} {self.boxes.conf[i]:.2f}" if conf else cname
                if track_ids is not None:
                    txt = f"#{int(track_ids[i])} {txt}"
                sprite_bgr, sprite_mask = _get_pill_sprite_bgr(txt, rgb, font_px, pad_x, pad_y, rad)
                ph, pw = sprite_mask.shape
                if pw > w - 4 or ph > h - 4:
                    continue

                if use_smooth_labels and track_ids is not None and self.label_context is not None:
                    tid = int(track_ids[i])
                    crowns, label_pos = self.label_context
                    if tid in crowns:
                        scx, sy1 = float(crowns[tid][0]), float(crowns[tid][1])
                    else:
                        scx, sy1 = 0.5 * (rx1 + rx2), ry1
                    tx = float(np.clip(scx - 0.5 * pw, 4.0, max(4.0, w - pw - 4.0)))
                    ty = float(np.clip(sy1 - ph - 3.0, 4.0, max(4.0, h - ph - 4.0)))
                    sort_y = float(label_pos[tid][1]) if tid in label_pos else ty
                    smooth_pills.append([sort_y, tid, tx, ty, pw, ph, sprite_bgr, sprite_mask])
                    continue

                candidates = [
                    (x1, y1 - ph - 2),
                    (x2 - pw, y1 - ph - 2),
                    (x1 + lw + 1, y1 + lw + 1),
                    (x1, y2 + 2),
                    (x2 + 3, y1),
                    (x1 - pw - 3, y1),
                    (x1, y1 + ph + 4),
                    (x1, y1 - 2 * ph - 4),
                ]
                chosen: tuple[int, int] | None = None
                for cand_x, cand_y in candidates:
                    lx = max(2, min(w - pw - 2, cand_x))
                    ty = max(2, min(h - ph - 2, cand_y))
                    rx_end, ry_end = lx + pw, ty + ph
                    overlaps = False
                    for ox0, oy0, ox1, oy1 in placed_pills:
                        if lx < ox1 + 3 and rx_end + 3 > ox0 and ty < oy1 + 3 and ry_end + 3 > oy0:
                            overlaps = True
                            break
                    if not overlaps:
                        chosen = (lx, ty)
                        break

                if chosen is None:
                    # Never overlap existing pills in dense crowds; only force-render large solitary foreground boxes
                    box_area = float((x2 - x1) * (y2 - y1))
                    if box_area < 0.06 * float(w * h) or y1 <= 4:
                        continue
                    chosen = (max(2, min(w - pw - 2, x1)), max(2, min(h - ph - 2, y1 + lw + 1)))

                lx0, ty0 = chosen
                cw = min(pw, w - lx0)
                ch = min(ph, h - ty0)
                if cw > 0 and ch > 0:
                    dst = canvas[ty0 : ty0 + ch, lx0 : lx0 + cw]
                    sm = sprite_mask[:ch, :cw]
                    dst[sm] = sprite_bgr[:ch, :cw][sm]
                    placed_pills.append((lx0, ty0, lx0 + cw, ty0 + ch))

        if smooth_pills and self.label_context is not None:
            _, label_pos = self.label_context
            # Deterministic hysteretic ordering prevents side-by-side walkers from ever swapping vertical pill order
            smooth_pills.sort(key=lambda it: (it[0], it[1]))
            n_sp = len(smooth_pills)
            for _ in range(5):
                for a in range(n_sp):
                    tx_a, ty_a, pw_a, ph_a = smooth_pills[a][2], smooth_pills[a][3], smooth_pills[a][4], smooth_pills[a][5]
                    for b in range(a + 1, n_sp):
                        tx_b, ty_b, pw_b, ph_b = smooth_pills[b][2], smooth_pills[b][3], smooth_pills[b][4], smooth_pills[b][5]
                        ov_x = min(tx_a + pw_a, tx_b + pw_b) - max(tx_a, tx_b) + 4.0
                        ov_y = min(ty_a + ph_a, ty_b + ph_b) - max(ty_a, ty_b) + 4.0
                        if ov_x <= 0.0 or ov_y <= 0.0:
                            continue
                        if (ty_a <= 6.0 or ty_b >= h - ph_b - 6.0) and ov_x < ov_y * 2.5:
                            sign_x = -1.0 if (tx_a + 0.5 * pw_a) <= (tx_b + 0.5 * pw_b) else 1.0
                            tx_a = float(np.clip(tx_a + sign_x * 0.5 * ov_x, 4.0, max(4.0, w - pw_a - 4.0)))
                            tx_b = float(np.clip(tx_b - sign_x * 0.5 * ov_x, 4.0, max(4.0, w - pw_b - 4.0)))
                        else:
                            ty_a = float(np.clip(ty_a - 0.45 * ov_y, 4.0, max(4.0, h - ph_a - 4.0)))
                            ty_b = float(np.clip(ty_b + 0.55 * ov_y, 4.0, max(4.0, h - ph_b - 4.0)))
                        smooth_pills[a][2], smooth_pills[a][3] = tx_a, ty_a
                        smooth_pills[b][2], smooth_pills[b][3] = tx_b, ty_b

            for _, tid, tx, ty, pw, ph, sprite_bgr, sprite_mask in smooth_pills:
                if tid in label_pos:
                    px, py = label_pos[tid]
                    nx = px + 0.20 * (tx - px)
                    ny = py + 0.20 * (ty - py)
                else:
                    nx, ny = tx, ty
                label_pos[tid] = [nx, ny]
                lx0 = max(1, min(w - pw - 1, int(round(nx))))
                ty0 = max(1, min(h - ph - 1, int(round(ny))))
                cw = min(pw, w - lx0)
                ch = min(ph, h - ty0)
                if cw > 0 and ch > 0:
                    dst = canvas[ty0 : ty0 + ch, lx0 : lx0 + cw]
                    sm = sprite_mask[:ch, :cw]
                    dst[sm] = sprite_bgr[:ch, :cw][sm]

        return canvas

    def plot(
        self,
        *,
        conf: bool = True,
        labels: bool = True,
        boxes: bool = True,
        masks: bool = True,
        trails: bool = True,
        box_style: str = "standard",
        line_width: int | None = None,
        mask_alpha: float = 0.38,
    ) -> Image.Image:
        """Render detections & crisp 2px-contoured masks onto an RGB Pillow image."""
        rendered_bgr = self.plot_bgr(
            conf=conf,
            labels=labels,
            boxes=boxes,
            masks=masks,
            trails=trails,
            box_style=box_style,
            line_width=line_width,
            mask_alpha=mask_alpha,
        )
        return _bgr_image(rendered_bgr)

    def show(self) -> None:
        """Display the rendered prediction image in the system viewer."""
        self.plot().show()

    def save(self, path: str | Path, *, save_json: bool = False) -> Path:
        out_p = Path(path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        rendered = self.plot()
        if out_p.suffix.lower() in (".jpg", ".jpeg"):
            rendered.save(out_p, quality=94, subsampling=0)
        else:
            rendered.save(out_p)
        if save_json:
            out_p.with_suffix(".json").write_text(self.to_json() + "\n", encoding="utf-8")
        return out_p

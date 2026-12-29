"""COCO loading, deterministic augmentation, and reversible letterboxing."""

import hashlib
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageEnhance, ImageOps
from torch.utils.data import Dataset


def exif_orientation(image: Image.Image) -> int:
    """Return the orientation tag without decoding the image pixels."""
    try:
        return int(image.getexif().get(274, 1))
    except (OSError, ValueError, TypeError, SyntaxError):
        return 1


def orient_image(image: Image.Image, record: dict | None = None) -> Image.Image:
    """Match the coordinate system of the annotations, or the displayed photo for prediction."""
    if record is not None and not record.get("sparrow_exif_transpose"):
        # Pixel annotations are assumed to describe stored pixels unless the
        # declared dimensions unambiguously describe a rotated photo.
        declared = (record.get("width"), record.get("height"))
        if declared == image.size or declared != image.size[::-1]:
            return image
        if exif_orientation(image) not in (5, 6, 7, 8):
            return image
    try:
        return ImageOps.exif_transpose(image)
    except (OSError, ValueError, TypeError, SyntaxError):
        return image


try:
    from pycocotools import mask as mask_utils
except ImportError:

    class _FallbackMaskUtils:
        """Pure-Pillow/NumPy fallback when `pycocotools` C-extension is not installed."""

        @staticmethod
        def frPyObjects(segm, h: int, w: int):
            if isinstance(segm, dict):
                return segm
            polys = segm if isinstance(segm, list) else [segm]
            masks = []
            for poly in polys:
                img = Image.new("L", (int(w), int(h)), 0)
                if len(poly) >= 6:
                    pts = [(float(poly[i]), float(poly[i + 1])) for i in range(0, len(poly) - 1, 2)]
                    ImageDraw.Draw(img).polygon(pts, outline=1, fill=1)
                masks.append(np.asarray(img, dtype=np.uint8))
            return {"_masks": masks, "size": [int(h), int(w)]}

        @staticmethod
        def merge(rle_obj):
            if isinstance(rle_obj, dict) and "_masks" in rle_obj:
                ms = rle_obj["_masks"]
                if not ms:
                    h, w = rle_obj["size"]
                    return {"_mask": np.zeros((h, w), dtype=np.uint8), "size": [h, w]}
                merged = np.bitwise_or.reduce(ms)
                return {"_mask": merged, "size": rle_obj["size"]}
            return rle_obj

        @staticmethod
        def decode(rle):
            if isinstance(rle, dict):
                if "_mask" in rle:
                    return rle["_mask"]
                if "_masks" in rle:
                    return _FallbackMaskUtils.merge(rle)["_mask"]
                if isinstance(rle.get("counts"), list):
                    h, w = int(rle["size"][0]), int(rle["size"][1])
                    flat = np.zeros(h * w, dtype=np.uint8)
                    pos, val = 0, 0
                    for run in rle["counts"]:
                        r = int(run)
                        if val == 1 and pos < flat.size:
                            flat[pos : min(flat.size, pos + r)] = 1
                        pos += r
                        val ^= 1
                    return flat.reshape((w, h)).T.copy()
            raise RuntimeError("Compressed RLE mask decoding requires `pip install pycocotools`.")

    mask_utils = _FallbackMaskUtils()  # type: ignore[assignment]


def letterbox_geometry(image_size, size):
    dst_h, dst_w = (int(size), int(size)) if isinstance(size, int) else (int(size[0]), int(size[1]))
    width, height = image_size
    ratio = min(dst_w / width, dst_h / height)
    new_w, new_h = max(1, round(width * ratio)), max(1, round(height * ratio))
    left, top = (dst_w - new_w) // 2, (dst_h - new_h) // 2
    # Separate ratios account for integer resize rounding on non-square images.
    transform = np.array([new_w / width, new_h / height, left, top], dtype=np.float32)
    return (dst_w, dst_h), (new_w, new_h), (left, top), transform


def letterbox(image, size):
    dest, resized, offset, transform = letterbox_geometry(image.size, size)
    canvas = Image.new("RGB", dest, (114, 114, 114))
    canvas.paste(image if image.size == resized else image.resize(resized, Image.Resampling.BILINEAR), offset)
    return canvas, transform


def transform_boxes(boxes, transform):
    boxes = boxes.copy().reshape(-1, 4)
    boxes *= transform[:2].tolist() * 2
    boxes += transform[2:].tolist() * 2
    return boxes


def restore_boxes(boxes, transform, original_size):
    result = boxes.clone()
    scale_x, scale_y, left, top = float(transform[0]), float(transform[1]), float(transform[2]), float(transform[3])
    width, height = float(original_size[0]), float(original_size[1])
    result[..., 0::2] = ((result[..., 0::2] - left) / scale_x).clamp(0.0, width)
    result[..., 1::2] = ((result[..., 1::2] - top) / scale_y).clamp(0.0, height)
    return result


def image_tensor(image):
    return torch.from_numpy(np.asarray(image, dtype=np.uint8).transpose(2, 0, 1).copy()).float().div_(255)


class _SparseCrop:
    """Tight canvas-space binary mask crop [cy0:cy1, cx0:cx1] avoiding full 640x640 zero-canvas allocations."""

    __slots__ = ("sub", "x0", "y0", "size")

    def __init__(self, sub: np.ndarray, x0: int, y0: int, size: int) -> None:
        self.sub = sub
        self.x0 = int(x0)
        self.y0 = int(y0)
        self.size = int(size)

    def flip_h(self) -> "_SparseCrop":
        cw = self.sub.shape[1]
        return _SparseCrop(self.sub[:, ::-1], self.size - (self.x0 + cw), self.y0, self.size)

    def to_dense(self) -> np.ndarray:
        out = np.zeros((self.size, self.size), dtype=np.uint8)
        ch, cw = self.sub.shape
        if ch > 0 and cw > 0:
            out[self.y0 : self.y0 + ch, self.x0 : self.x0 + cw] = self.sub
        return out


def _sample_sparse_crop_rois(crops: list[_SparseCrop], roi_boxes: torch.Tensor, size: int, resolution: int) -> torch.Tensor:
    """Exact rank-1 separable 1D bilinear ROI sampling matching sample_rois(..., align_corners=False, padding_mode='zeros')."""
    n_inst = len(roi_boxes)
    if n_inst == 0:
        return torch.empty((0, resolution, resolution), dtype=torch.float32)
    out = np.zeros((n_inst, resolution, resolution), dtype=np.float32)
    axis = (np.arange(resolution, dtype=np.float32) + 0.5) / float(resolution)
    boxes_np = roi_boxes.detach().cpu().numpy().astype(np.float32, copy=False)
    for i in range(n_inst):
        crop = crops[i]
        sub = crop.sub
        ch, cw = sub.shape
        if ch == 0 or cw == 0:
            continue
        bx0, by0, bx1, by1 = boxes_np[i, 0], boxes_np[i, 1], boxes_np[i, 2], boxes_np[i, 3]
        ux = (bx0 + axis * (bx1 - bx0)) - 0.5
        uy = (by0 + axis * (by1 - by0)) - 0.5

        ix0 = np.floor(ux).astype(np.int32)
        iy0 = np.floor(uy).astype(np.int32)
        wx1 = ux - ix0.astype(np.float32)
        wx0 = 1.0 - wx1
        wy1 = uy - iy0.astype(np.float32)
        wy0 = 1.0 - wy1

        ry_min = max(0, int(iy0.min()) - crop.y0)
        ry_max = min(ch, int(iy0.max()) + 2 - crop.y0)
        rx_min = max(0, int(ix0.min()) - crop.x0)
        rx_max = min(cw, int(ix0.max()) + 2 - crop.x0)
        if ry_max <= ry_min or rx_max <= rx_min:
            continue

        sub_win = sub[ry_min:ry_max, rx_min:rx_max]
        sh, sw = sub_win.shape
        ox = crop.x0 + rx_min
        oy = crop.y0 + ry_min

        lx0 = ix0 - ox
        lx1 = lx0 + 1
        vx0 = ((lx0 >= 0) & (lx0 < sw)).astype(np.float32)
        vx1 = ((lx1 >= 0) & (lx1 < sw)).astype(np.float32)
        cx0 = np.clip(lx0, 0, sw - 1)
        cx1 = np.clip(lx1, 0, sw - 1)
        horiz = sub_win[:, cx0].astype(np.float32) * (wx0 * vx0)[None, :] + sub_win[:, cx1].astype(np.float32) * (
            wx1 * vx1
        )[None, :]

        ly0 = iy0 - oy
        ly1 = ly0 + 1
        vy0 = ((ly0 >= 0) & (ly0 < sh)).astype(np.float32)
        vy1 = ((ly1 >= 0) & (ly1 < sh)).astype(np.float32)
        cy0 = np.clip(ly0, 0, sh - 1)
        cy1 = np.clip(ly1, 0, sh - 1)
        out[i] = horiz[cy0, :] * (wy0 * vy0)[:, None] + horiz[cy1, :] * (wy1 * vy1)[:, None]
    np.clip(out, 0.0, 1.0, out=out)
    return torch.from_numpy(out)


_R2_PHI1 = 0.7548776662466927
_R2_PHI2 = 0.5698402909980532


def _sample_r2_box_ints(np_rng: np.random.Generator, cw: int, ch: int, count: int) -> tuple[np.ndarray, np.ndarray]:
    """Cranley-Patterson randomly-shifted 2D Plastic-Constant (R2) lattice: exact uniform marginals, O((log N)^2/N) discrepancy."""
    if count <= 0:
        empty = np.empty(0, dtype=np.int64)
        return empty, empty
    sx, sy = np_rng.random(2)
    idx = np.arange(1, count + 1, dtype=np.float64)
    ux = np.mod(sx + idx * _R2_PHI1, 1.0)
    uy = np.mod(sy + idx * _R2_PHI2, 1.0)
    return np.floor(ux * float(cw)).astype(np.int64), np.floor(uy * float(ch)).astype(np.int64)


def _sample_pointrend_targets(
    native,
    roi_boxes: torch.Tensor,
    size: int,
    num_points: int,
    rng: random.Random,
    *,
    quadrature: bool = False,
) -> torch.Tensor:
    """Sample exact 1px boundary + uniform ROI points [N, P, 3] as (ux, uy, gt) in [-1, 1] align_corners=False coords."""
    n_inst = len(roi_boxes)
    if n_inst == 0:
        return torch.empty((0, num_points, 3), dtype=torch.float32)
    out = np.empty((n_inst, num_points, 3), dtype=np.float32)
    np_rng = np.random.default_rng(rng.getrandbits(32))
    scale = 2.0 / float(size)
    target_bnd = (3 * num_points) // 4
    boxes_np = roi_boxes.detach().cpu().numpy()
    is_sparse = isinstance(native, list)
    for i in range(n_inst):
        rx1, ry1, rx2, ry2 = float(boxes_np[i, 0]), float(boxes_np[i, 1]), float(boxes_np[i, 2]), float(boxes_np[i, 3])
        x0 = max(0, min(size - 1, int(math.floor(rx1))))
        y0 = max(0, min(size - 1, int(math.floor(ry1))))
        x1 = max(x0 + 1, min(size, int(math.ceil(rx2))))
        y1 = max(y0 + 1, min(size, int(math.ceil(ry2))))
        ch, cw = y1 - y0, x1 - x0

        px0, py0 = max(0, x0 - 1), max(0, y0 - 1)
        px1, py1 = min(size, x1 + 1), min(size, y1 + 1)
        pad_mask = np.zeros((ch + 2, cw + 2), dtype=bool)
        if is_sparse:
            crop = native[i]
            c_h, c_w = crop.sub.shape
            ix0 = max(px0, crop.x0)
            iy0 = max(py0, crop.y0)
            ix1 = min(px1, crop.x0 + c_w)
            iy1 = min(py1, crop.y0 + c_h)
            if ix1 > ix0 and iy1 > iy0:
                pad_mask[iy0 - (y0 - 1) : iy1 - (y0 - 1), ix0 - (x0 - 1) : ix1 - (x0 - 1)] = (
                    crop.sub[iy0 - crop.y0 : iy1 - crop.y0, ix0 - crop.x0 : ix1 - crop.x0] > 0
                )
        else:
            oy, ox = py0 - (y0 - 1), px0 - (x0 - 1)
            pad_mask[oy : oy + (py1 - py0), ox : ox + (px1 - px0)] = native[i, py0:py1, px0:px1] > 0
        sub = pad_mask[1:-1, 1:-1]
        all_fg = (
            pad_mask[:-2, :-2] & pad_mask[:-2, 1:-1] & pad_mask[:-2, 2:]
            & pad_mask[1:-1, :-2] & sub & pad_mask[1:-1, 2:]
            & pad_mask[2:, :-2] & pad_mask[2:, 1:-1] & pad_mask[2:, 2:]
        )
        any_fg = (
            pad_mask[:-2, :-2] | pad_mask[:-2, 1:-1] | pad_mask[:-2, 2:]
            | pad_mask[1:-1, :-2] | sub | pad_mask[1:-1, 2:]
            | pad_mask[2:, :-2] | pad_mask[2:, 1:-1] | pad_mask[2:, 2:]
        )
        by, bx = np.nonzero(any_fg ^ all_fg)
        n_b = len(bx)
        if n_b > 0:
            if n_b > target_bnd:
                if quadrature:
                    u0 = float(np_rng.random())
                    sel = np.floor((np.arange(target_bnd, dtype=np.float64) + u0) * (float(n_b) / float(target_bnd))).astype(
                        np.int64
                    )
                else:
                    sel = np_rng.choice(n_b, size=target_bnd, replace=False)
                bx_s, by_s = bx[sel], by[sel]
            else:
                bx_s, by_s = bx, by
            rem = num_points - len(bx_s)
            if quadrature:
                ux_i, uy_i = _sample_r2_box_ints(np_rng, cw, ch, rem)
            else:
                ux_i = np_rng.integers(0, cw, size=rem)
                uy_i = np_rng.integers(0, ch, size=rem)
            xs = np.concatenate((bx_s + x0, ux_i + x0))
            ys = np.concatenate((by_s + y0, uy_i + y0))
            gts = np.concatenate((sub[by_s, bx_s], sub[uy_i, ux_i])).astype(np.float32)
        else:
            if quadrature:
                ux_i, uy_i = _sample_r2_box_ints(np_rng, cw, ch, num_points)
            else:
                ux_i = np_rng.integers(0, cw, size=num_points)
                uy_i = np_rng.integers(0, ch, size=num_points)
            xs = ux_i + x0
            ys = uy_i + y0
            gts = sub[uy_i, ux_i].astype(np.float32)
        out[i, :, 0] = (xs.astype(np.float32) + 0.5) * scale - 1.0
        out[i, :, 1] = (ys.astype(np.float32) + 0.5) * scale - 1.0
        out[i, :, 2] = gts
    return torch.from_numpy(out)


class _PolyMask:
    """Raw COCO polygon rings clamped to source image bounds for direct canvas-space rasterization."""

    __slots__ = ("polys", "width", "height")

    def __init__(self, polys: list[np.ndarray], width: int, height: int) -> None:
        self.polys = polys
        self.width = float(width)
        self.height = float(height)


class _CompressedRLE:
    """Compact COCO RLE container decoded lazily inside transform_masks to avoid holding multi-GB dense bitmaps in RAM."""

    __slots__ = ("rle",)

    def __init__(self, rle: dict) -> None:
        self.rle = rle


def _rasterize_poly_crop(
    poly_mask: _PolyMask,
    sx: float,
    sy: float,
    dx: float,
    dy: float,
    win_w: int,
    win_h: int,
    sampling: str,
    return_native: bool,
    *,
    sparse_native: bool = False,
    canvas_ox: int = 0,
    canvas_oy: int = 0,
    canvas_size: int = 0,
    uint8_area: bool = False,
):
    """Rasterize transformed float polygons directly inside a [0, win_w) x [0, win_h) window (win_w, win_h % 4 == 0)."""
    q_h, q_w = win_h // 4, win_w // 4
    out_dtype = np.uint8 if (sampling != "area" or uint8_area) else np.float32
    q_arr = np.zeros((q_h, q_w), dtype=out_dtype)
    empty_crop = _SparseCrop(np.zeros((0, 0), dtype=np.uint8), canvas_ox, canvas_oy, canvas_size or win_w)
    n_arr = (empty_crop if sparse_native else np.zeros((win_h, win_w), dtype=np.uint8)) if return_native else None
    if not poly_mask.polys:
        return q_arr, n_arr

    pts = []
    xmin = float("inf")
    ymin = float("inf")
    xmax = float("-inf")
    ymax = float("-inf")
    sx_f, sy_f = float(sx), float(sy)
    for p in poly_mask.polys:
        pt = p.astype(np.float64, copy=True)
        pt[0::2] = pt[0::2] * sx_f + dx
        pt[1::2] = pt[1::2] * sy_f + dy
        x_lo, x_hi = float(pt[0::2].min()), float(pt[0::2].max())
        y_lo, y_hi = float(pt[1::2].min()), float(pt[1::2].max())
        if x_lo < xmin:
            xmin = x_lo
        if x_hi > xmax:
            xmax = x_hi
        if y_lo < ymin:
            ymin = y_lo
        if y_hi > ymax:
            ymax = y_hi
        pts.append(pt)

    if xmax <= 0.0 or ymax <= 0.0 or xmin >= float(win_w) or ymin >= float(win_h):
        return q_arr, n_arr

    cx0 = max(0, (int(math.floor(xmin)) // 4) * 4)
    cy0 = max(0, (int(math.floor(ymin)) // 4) * 4)
    cx1 = min(win_w, ((int(math.ceil(xmax)) + 3) // 4) * 4)
    cy1 = min(win_h, ((int(math.ceil(ymax)) + 3) // 4) * 4)
    if cx1 <= cx0 or cy1 <= cy0:
        return q_arr, n_arr

    shifted = []
    for pt in pts:
        if cx0 or cy0:
            pt = pt.copy()
            if cx0:
                pt[0::2] -= float(cx0)
            if cy0:
                pt[1::2] -= float(cy0)
        shifted.append(pt.tolist())

    rle = mask_utils.merge(mask_utils.frPyObjects(shifted, cy1 - cy0, cx1 - cx0))
    sub = mask_utils.decode(rle)
    if return_native:
        if sparse_native:
            n_arr = _SparseCrop(sub, canvas_ox + cx0, canvas_oy + cy0, canvas_size or win_w)
        else:
            n_arr[cy0:cy1, cx0:cx1] = sub
    if sampling == "area":
        if uint8_area:
            q_sub = sub.reshape((cy1 - cy0) // 4, 4, (cx1 - cx0) // 4, 4).sum((1, 3), dtype=np.uint8)
        else:
            q_sub = sub.reshape((cy1 - cy0) // 4, 4, (cx1 - cx0) // 4, 4).astype(np.float32).mean((1, 3))
    else:
        q_sub = sub[2::4, 2::4]
    q_arr[cy0 // 4 : cy1 // 4, cx0 // 4 : cx1 // 4] = q_sub
    return q_arr, n_arr


class CocoDataset(Dataset):
    def __init__(
        self,
        images,
        annotations,
        size=640,
        augment=False,
        mosaic=0.5,
        seed=42,
        limit=None,
        with_masks=False,
        mask_sampling="nearest",
        mask_roi_resolution=None,
        scale_jitter=0.0,
        mosaic_scale=0.0,
        copy_paste=0.0,
        mosaic_center="fixed",
        mask_roi_pad=0.0,
        crowd_ignore=False,
        compact_semantic=False,
        pointrend_points=0,
        vector_polygons=False,
        gpu_photo=False,
        uint8_area_masks=False,
        quadrature_sampling=False,
        scale_bias=1.0,
    ):
        if size < 64 or size % 32:
            raise ValueError("Image size must be >= 64 and divisible by 32")
        self.root, self.annotation_file = Path(images), Path(annotations)
        with self.annotation_file.open() as f:
            data = json.load(f)
        self.images = sorted(data["images"], key=lambda x: x["id"])
        if limit is not None:
            self.images = self.images[:limit]
        if not self.images:
            raise ValueError(f"No images found in {annotations}")
        self.categories = sorted(data["categories"], key=lambda x: x["id"])
        self.category_ids = [c["id"] for c in self.categories]
        self.names = [c["name"] for c in self.categories]
        self.to_label = {cat: index for index, cat in enumerate(self.category_ids)}
        self.annotations = {}
        self.crowd_annotations = {}
        self._has_teacher_scores = False
        for annotation in data["annotations"]:
            if annotation.get("iscrowd", 0) or annotation.get("ignore", 0):
                self.crowd_annotations.setdefault(annotation["image_id"], []).append(annotation)
                continue
            if "teacher_score" in annotation:
                self._has_teacher_scores = True
            self.annotations.setdefault(annotation["image_id"], []).append(annotation)
        self.size, self.augment, self.seed = size, augment, seed
        if not 0.0 <= mosaic_scale < 1.0 or not 0.0 <= copy_paste <= 1.0:
            raise ValueError("mosaic_scale must be in [0, 1) and copy_paste in [0, 1]")
        if not 0.0 <= mask_roi_pad <= 0.5:
            raise ValueError("mask_roi_pad must be in [0, 0.5]")
        if mosaic_center not in ("fixed", "zoom"):
            raise ValueError("mosaic_center must be 'fixed' or 'zoom'")
        self.mosaic_center = mosaic_center
        self.mask_roi_pad = float(mask_roi_pad)
        self.crowd_ignore = bool(crowd_ignore)
        self.compact_semantic = bool(compact_semantic)
        if float(scale_bias) <= 0.25 or float(scale_bias) > 2.5:
            raise ValueError("scale_bias must be in (0.25, 2.5]")
        # [epoch, mosaic, scale_jitter, mosaic_scale, copy_paste, color_scale, scale_bias]; shared so that
        # persistent workers see schedule changes made by the training process.
        self._shared_state = torch.tensor(
            [0.0, float(mosaic), float(scale_jitter), float(mosaic_scale), float(copy_paste), 1.0, float(scale_bias)],
            dtype=torch.float64,
        ).share_memory_()
        self.with_masks = with_masks
        if mask_sampling not in ("nearest", "area"):
            raise ValueError("mask_sampling must be nearest or area")
        self.mask_sampling = mask_sampling
        if mask_roi_resolution is not None and (
            not with_masks or type(mask_roi_resolution) is not int or not 16 <= mask_roi_resolution <= 128
        ):
            raise ValueError("Input-resolution mask targets require masks and a ROI resolution in [16, 128]")
        if type(pointrend_points) is not int or pointrend_points < 0 or (pointrend_points > 0 and not with_masks):
            raise ValueError("pointrend_points must be a non-negative int and requires with_masks=True when > 0")
        if vector_polygons and not with_masks:
            raise ValueError("vector_polygons requires with_masks=True")
        self.mask_roi_resolution = mask_roi_resolution
        self.pointrend_points = pointrend_points
        self.vector_polygons = bool(vector_polygons)
        self.gpu_photo = bool(gpu_photo)
        self.uint8_area_masks = bool(uint8_area_masks)
        self.quadrature_sampling = bool(quadrature_sampling)
        self._mosaic_perm_epoch: int | None = None
        self._mosaic_perms: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
        self.fingerprint = hashlib.sha256(self.annotation_file.read_bytes()).hexdigest()
        self._preindexed_poly = None
        self._preindexed_crowds = None
        self._preindexed_scores = None
        if self.vector_polygons and self.with_masks:
            self._build_preindex()

    def _build_preindex(self) -> None:
        inst_cache = [None] * len(self.images)
        crowd_cache = [None] * len(self.images) if self.crowd_ignore else None
        score_cache = [None] * len(self.images) if self._has_teacher_scores else None
        for idx, info in enumerate(self.images):
            w = info.get("width")
            h = info.get("height")
            if not w or not h:
                continue
            width, height = int(w), int(h)
            w_f, h_f = float(width), float(height)
            boxes, labels, masks = [], [], []
            scores = [] if score_cache is not None else None
            ok = True
            for annotation in self.annotations.get(info["id"], []):
                x, y, bw, bh = annotation["bbox"]
                x1, y1, x2, y2 = max(0.0, float(x)), max(0.0, float(y)), min(w_f, float(x + bw)), min(h_f, float(y + bh))
                if x2 > x1 and y2 > y1:
                    segmentation = annotation.get("segmentation")
                    if not segmentation:
                        ok = False
                        break
                    boxes.append([x1, y1, x2, y2])
                    labels.append(self.to_label[annotation["category_id"]])
                    if scores is not None:
                        scores.append(float(annotation.get("teacher_score", 1.0)))
                    if isinstance(segmentation, list):
                        polys = []
                        for p in segmentation:
                            if isinstance(p, list) and len(p) >= 6 and len(p) % 2 == 0:
                                arr = np.asarray(p, dtype=np.float32).copy()
                                arr[0::2] = np.clip(arr[0::2], 0.0, w_f)
                                arr[1::2] = np.clip(arr[1::2], 0.0, h_f)
                                polys.append(arr)
                        masks.append(_PolyMask(polys, width, height))
                    else:
                        if isinstance(segmentation.get("counts"), list):
                            rle = mask_utils.frPyObjects(segmentation, height, width)
                        else:
                            rle = segmentation
                        masks.append(_CompressedRLE(rle))
            if ok:
                inst_cache[idx] = (
                    width,
                    height,
                    np.asarray(boxes, dtype=np.float32).reshape(-1, 4),
                    np.asarray(labels, dtype=np.int64),
                    masks,
                )
                if score_cache is not None:
                    score_cache[idx] = (width, height, np.asarray(scores, dtype=np.float32))
            if crowd_cache is not None:
                c_boxes, c_labels = [], []
                for annotation in self.crowd_annotations.get(info["id"], []):
                    cat_id = annotation.get("category_id")
                    if cat_id not in self.to_label:
                        continue
                    x, y, bw, bh = annotation["bbox"]
                    x1, y1 = max(0.0, float(x)), max(0.0, float(y))
                    x2, y2 = min(w_f, float(x + bw)), min(h_f, float(y + bh))
                    if x2 > x1 and y2 > y1:
                        c_boxes.append([x1, y1, x2, y2])
                        c_labels.append(self.to_label[cat_id])
                crowd_cache[idx] = (
                    width,
                    height,
                    np.asarray(c_boxes, dtype=np.float32).reshape(-1, 4),
                    np.asarray(c_labels, dtype=np.int64),
                )
        self._preindexed_poly = inst_cache
        self._preindexed_crowds = crowd_cache
        self._preindexed_scores = score_cache

    @property
    def epoch(self) -> int:
        return int(self._shared_state[0].item())

    @epoch.setter
    def epoch(self, value: int) -> None:
        self._shared_state[0] = float(value)

    @property
    def mosaic(self) -> float:
        return float(self._shared_state[1].item())

    @mosaic.setter
    def mosaic(self, value: float) -> None:
        self._shared_state[1] = float(value)

    @property
    def scale_jitter(self) -> float:
        return float(self._shared_state[2].item())

    @scale_jitter.setter
    def scale_jitter(self, value: float) -> None:
        self._shared_state[2] = float(value)

    @property
    def mosaic_scale(self) -> float:
        """0 keeps the fixed 2x2 half-size tiles; s > 0 scales the four images by U(1-s, 1+s) around a random centre."""
        return float(self._shared_state[3].item())

    @mosaic_scale.setter
    def mosaic_scale(self, value: float) -> None:
        self._shared_state[3] = float(value)

    @property
    def copy_paste(self) -> float:
        """Probability, per instance, of pasting its mirrored copy into the same image (needs native masks)."""
        return float(self._shared_state[4].item())

    @copy_paste.setter
    def copy_paste(self, value: float) -> None:
        self._shared_state[4] = float(value)

    @property
    def color_scale(self) -> float:
        """Photometric enhancement amplitude scale (1.0 = full training range, 0.25 = gentle close-aug RGB)."""
        return float(self._shared_state[5].item())

    @color_scale.setter
    def color_scale(self, value: float) -> None:
        self._shared_state[5] = float(value)

    @property
    def scale_bias(self) -> float:
        """Multiplicative object-scale compensation (e.g. 640/512 = 1.25 preserves 640px object pixel sizes at 512px)."""
        return float(self._shared_state[6].item())

    @scale_bias.setter
    def scale_bias(self, value: float) -> None:
        self._shared_state[6] = float(value)

    def __len__(self):
        return len(self.images)

    def raw(self, index):
        info = self.images[index]
        with Image.open(self.root / info["file_name"]) as source:
            image = orient_image(source, info).convert("RGB")
        boxes, labels, masks = [], [], []
        width, height = image.size
        for annotation in self.annotations.get(info["id"], []):
            x, y, w, h = annotation["bbox"]
            x1, y1, x2, y2 = max(0, x), max(0, y), min(width, x + w), min(height, y + h)
            if x2 > x1 and y2 > y1:
                boxes.append([x1, y1, x2, y2])
                labels.append(self.to_label[annotation["category_id"]])
                if self.with_masks:
                    segmentation = annotation.get("segmentation")
                    if not segmentation:
                        raise ValueError(
                            f"Annotation {annotation.get('id')} has no mask. Use --task detect for box-only data."
                        )
                    if isinstance(segmentation, list):
                        rle = mask_utils.merge(mask_utils.frPyObjects(segmentation, height, width))
                    elif isinstance(segmentation.get("counts"), list):
                        rle = mask_utils.frPyObjects(segmentation, height, width)
                    else:
                        rle = segmentation
                    masks.append(mask_utils.decode(rle))
        return (
            image,
            np.asarray(boxes, dtype=np.float32).reshape(-1, 4),
            np.asarray(labels, dtype=np.int64),
            masks,
        )

    def _raw_for_transform(self, index):
        if not self.vector_polygons or not self.with_masks:
            return self.raw(index)
        info = self.images[index]
        with Image.open(self.root / info["file_name"]) as source:
            image = orient_image(source, info).convert("RGB")
        width, height = image.size
        if self._preindexed_poly is not None:
            cached = self._preindexed_poly[index]
            if cached is not None and cached[0] == width and cached[1] == height:
                return image, cached[2], cached[3], cached[4]
        boxes, labels, masks = [], [], []
        w_f, h_f = float(width), float(height)
        for annotation in self.annotations.get(info["id"], []):
            x, y, w, h = annotation["bbox"]
            x1, y1, x2, y2 = max(0, x), max(0, y), min(width, x + w), min(height, y + h)
            if x2 > x1 and y2 > y1:
                boxes.append([x1, y1, x2, y2])
                labels.append(self.to_label[annotation["category_id"]])
                segmentation = annotation.get("segmentation")
                if not segmentation:
                    raise ValueError(
                        f"Annotation {annotation.get('id')} has no mask. Use --task detect for box-only data."
                    )
                if isinstance(segmentation, list):
                    polys = []
                    for p in segmentation:
                        if isinstance(p, list) and len(p) >= 6 and len(p) % 2 == 0:
                            arr = np.asarray(p, dtype=np.float32).copy()
                            arr[0::2] = np.clip(arr[0::2], 0.0, w_f)
                            arr[1::2] = np.clip(arr[1::2], 0.0, h_f)
                            polys.append(arr)
                    masks.append(_PolyMask(polys, width, height))
                else:
                    if isinstance(segmentation.get("counts"), list):
                        rle = mask_utils.frPyObjects(segmentation, height, width)
                    else:
                        rle = segmentation
                    masks.append(mask_utils.decode(rle))
        return (
            image,
            np.asarray(boxes, dtype=np.float32).reshape(-1, 4),
            np.asarray(labels, dtype=np.int64),
            masks,
        )

    def _raw_for_transform_scored(self, index):
        image, boxes, labels, masks = self._raw_for_transform(index)
        if not self._has_teacher_scores:
            return image, boxes, labels, masks, None
        width, height = image.size
        if self._preindexed_scores is not None:
            sc_cached = self._preindexed_scores[index]
            if sc_cached is not None and sc_cached[0] == width and sc_cached[1] == height and len(sc_cached[2]) == len(boxes):
                return image, boxes, labels, masks, sc_cached[2]
        info = self.images[index]
        scores = []
        for annotation in self.annotations.get(info["id"], []):
            x, y, w, h = annotation["bbox"]
            x1, y1, x2, y2 = max(0, x), max(0, y), min(width, x + w), min(height, y + h)
            if x2 > x1 and y2 > y1:
                scores.append(float(annotation.get("teacher_score", 1.0)))
        return image, boxes, labels, masks, np.asarray(scores, dtype=np.float32)

    def _raw_crowds(self, index, width, height):
        if self._preindexed_crowds is not None:
            cached = self._preindexed_crowds[index]
            if cached is not None and cached[0] == width and cached[1] == height:
                return cached[2], cached[3]
        info = self.images[index]
        c_boxes, c_labels = [], []
        for annotation in self.crowd_annotations.get(info["id"], []):
            cat_id = annotation.get("category_id")
            if cat_id not in self.to_label:
                continue
            x, y, w, h = annotation["bbox"]
            x1, y1, x2, y2 = max(0.0, float(x)), max(0.0, float(y)), min(float(width), float(x + w)), min(float(height), float(y + h))
            if x2 > x1 and y2 > y1:
                c_boxes.append([x1, y1, x2, y2])
                c_labels.append(self.to_label[cat_id])
        return np.asarray(c_boxes, dtype=np.float32).reshape(-1, 4), np.asarray(c_labels, dtype=np.int64)

    def _clip_crowd(self, c_boxes, c_labels, tile_transform):
        if len(c_boxes) == 0:
            return c_boxes, c_labels
        cb = transform_boxes(c_boxes, tile_transform)
        cb[:, [0, 2]] = np.clip(cb[:, [0, 2]], 0.0, float(self.size))
        cb[:, [1, 3]] = np.clip(cb[:, [1, 3]], 0.0, float(self.size))
        keep = (cb[:, 2] - cb[:, 0] >= 2.0) & (cb[:, 3] - cb[:, 1] >= 2.0)
        return cb[keep], c_labels[keep]

    @staticmethod
    def transform_masks(
        masks,
        transform,
        size,
        sampling="nearest",
        *,
        return_native=False,
        tile_box=None,
        sparse_native=False,
        uint8_area=False,
    ):
        output, native = [], []
        sx, sy, left, top = transform
        out_dtype = np.uint8 if (sampling != "area" or uint8_area) else np.float32
        if tile_box is not None and (tile_box[2] % 4 == 0):
            ox, oy, half = tile_box
            q_size = half // 4
            qx, qy = ox // 4, oy // 4
            local_left, local_top = int(left) - ox, int(top) - oy
            for mask in masks:
                if isinstance(mask, _PolyMask):
                    q, tile_n = _rasterize_poly_crop(
                        mask,
                        sx,
                        sy,
                        float(local_left),
                        float(local_top),
                        half,
                        half,
                        sampling,
                        return_native,
                        sparse_native=sparse_native,
                        canvas_ox=ox,
                        canvas_oy=oy,
                        canvas_size=size,
                        uint8_area=uint8_area,
                    )
                    if return_native:
                        if sparse_native:
                            native.append(tile_n)
                        else:
                            full_n = np.zeros((size, size), dtype=np.uint8)
                            full_n[oy : oy + half, ox : ox + half] = tile_n
                            native.append(full_n)
                    full_q = np.zeros((size // 4, size // 4), dtype=out_dtype)
                    full_q[qy : qy + q_size, qx : qx + q_size] = q
                    output.append(full_q)
                    continue
                if isinstance(mask, _CompressedRLE):
                    mask = mask_utils.decode(mask.rle)
                h, w = mask.shape
                rw, rh = max(1, round(w * sx)), max(1, round(h * sy))
                resized = Image.fromarray(mask.astype(np.uint8)).resize((rw, rh), Image.Resampling.NEAREST)
                tile_canvas = Image.new("L", (half, half))
                tile_canvas.paste(resized, (local_left, local_top))
                tc_arr = np.asarray(tile_canvas, dtype=np.uint8)
                if return_native:
                    if sparse_native:
                        native.append(_SparseCrop(tc_arr, ox, oy, size))
                    else:
                        full_n = np.zeros((size, size), dtype=np.uint8)
                        full_n[oy : oy + half, ox : ox + half] = tc_arr
                        native.append(full_n)
                if sampling == "area":
                    if uint8_area:
                        q = tc_arr.reshape(q_size, 4, q_size, 4).sum((1, 3), dtype=np.uint8)
                    else:
                        q = np.array(tile_canvas.convert("F").resize((q_size, q_size), Image.Resampling.BOX))
                else:
                    q = np.array(tile_canvas.resize((q_size, q_size), Image.Resampling.NEAREST))
                full_q = np.zeros((size // 4, size // 4), dtype=out_dtype)
                full_q[qy : qy + q_size, qx : qx + q_size] = q
                output.append(full_q)
            coarse = np.stack(output) if output else np.zeros((0, size // 4, size // 4), dtype=out_dtype)
            if return_native:
                if sparse_native:
                    return coarse, native
                full = np.stack(native) if native else np.zeros((0, size, size), dtype=np.uint8)
                return coarse, full
            return coarse

        for mask in masks:
            if isinstance(mask, _PolyMask) and (size % 4 == 0):
                q, full_n = _rasterize_poly_crop(
                    mask,
                    sx,
                    sy,
                    float(int(left)),
                    float(int(top)),
                    size,
                    size,
                    sampling,
                    return_native,
                    sparse_native=sparse_native,
                    canvas_ox=0,
                    canvas_oy=0,
                    canvas_size=size,
                    uint8_area=uint8_area,
                )
                if return_native:
                    native.append(full_n)
                output.append(q)
                continue
            if isinstance(mask, _CompressedRLE):
                mask = mask_utils.decode(mask.rle)
            h, w = mask.shape
            rw, rh = max(1, round(w * sx)), max(1, round(h * sy))
            ix, iy = int(left), int(top)
            if sparse_native and (size % 4 == 0):
                q_arr = np.zeros((size // 4, size // 4), dtype=out_dtype)
                vx0, vy0 = max(0, ix), max(0, iy)
                vx1, vy1 = min(size, ix + rw), min(size, iy + rh)
                if vx1 > vx0 and vy1 > vy0:
                    resized = Image.fromarray(mask.astype(np.uint8)).resize((rw, rh), Image.Resampling.NEAREST)
                    res_crop = np.asarray(resized, dtype=np.uint8)[vy0 - iy : vy1 - iy, vx0 - ix : vx1 - ix]
                    cx0 = (vx0 // 4) * 4
                    cy0 = (vy0 // 4) * 4
                    cx1 = min(size, ((vx1 + 3) // 4) * 4)
                    cy1 = min(size, ((vy1 + 3) // 4) * 4)
                    sub = np.zeros((cy1 - cy0, cx1 - cx0), dtype=np.uint8)
                    sub[vy0 - cy0 : vy1 - cy0, vx0 - cx0 : vx1 - cx0] = res_crop
                    if return_native:
                        native.append(_SparseCrop(sub, cx0, cy0, size))
                    if sampling == "area":
                        if uint8_area:
                            q_sub = sub.reshape((cy1 - cy0) // 4, 4, (cx1 - cx0) // 4, 4).sum((1, 3), dtype=np.uint8)
                        else:
                            q_sub = sub.reshape((cy1 - cy0) // 4, 4, (cx1 - cx0) // 4, 4).astype(np.float32).mean((1, 3))
                    else:
                        q_sub = sub[2::4, 2::4]
                    q_arr[cy0 // 4 : cy1 // 4, cx0 // 4 : cx1 // 4] = q_sub
                elif return_native:
                    native.append(_SparseCrop(np.zeros((0, 0), dtype=np.uint8), 0, 0, size))
                output.append(q_arr)
                continue
            resized = Image.fromarray(mask.astype(np.uint8)).resize((rw, rh), Image.Resampling.NEAREST)
            canvas = Image.new("L", (size, size))
            canvas.paste(resized, (ix, iy))
            if return_native:
                native.append(np.array(canvas))
            if sampling == "area":
                if uint8_area:
                    q_arr = np.asarray(canvas, dtype=np.uint8).reshape(size // 4, 4, size // 4, 4).sum((1, 3), dtype=np.uint8)
                    output.append(q_arr)
                    continue
                # Float coverage keeps sub-grid foreground and avoids binary aliasing.
                downsampled = canvas.convert("F").resize((size // 4, size // 4), Image.Resampling.BOX)
            else:
                downsampled = canvas.resize((size // 4, size // 4), Image.Resampling.NEAREST)
            output.append(np.array(downsampled))
        coarse = np.stack(output) if output else np.zeros((0, size // 4, size // 4), dtype=out_dtype)
        if return_native:
            if sparse_native:
                return coarse, native
            full = np.stack(native) if native else np.zeros((0, size, size), dtype=np.uint8)
            return coarse, full
        return coarse

    def _clip_instances(self, boxes, labels, raw_masks, transform, detailed, scores=None):
        """Place one source image's instances on the canvas: clip boxes, tighten clipped ones to the visible mask."""
        size = self.size
        boxes = transform_boxes(boxes, transform)
        unclipped = boxes.copy()
        boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0.0, float(size))
        boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0.0, float(size))
        was_clipped = np.any(boxes != unclipped, axis=1)
        keep = (boxes[:, 2] - boxes[:, 0] >= 2.0) & (boxes[:, 3] - boxes[:, 1] >= 2.0)
        boxes, labels, was_clipped = boxes[keep], labels[keep], was_clipped[keep]
        if scores is not None:
            scores = scores[keep]
        masks = native = None
        if self.with_masks:
            masks = self.transform_masks(
                [m for m, k in zip(raw_masks, keep) if k],
                transform,
                size,
                self.mask_sampling,
                return_native=detailed,
                sparse_native=detailed,
                uint8_area=self.uint8_area_masks,
            )
            if detailed:
                masks, native = masks
            valid = np.ones(len(boxes), dtype=bool)
            for i in np.where(was_clipped)[0]:
                if detailed:
                    crop = native[i]
                    ys, xs = np.where(crop.sub > 0)
                    ox, oy = crop.x0, crop.y0
                    unit = 1.0
                else:
                    ys, xs = np.where(masks[i] > 0)
                    ox, oy = 0, 0
                    unit = 4.0
                if len(xs) < 4:
                    valid[i] = False
                    continue
                boxes[i, 0] = max(boxes[i, 0], float(xs.min() + ox) * unit)
                boxes[i, 1] = max(boxes[i, 1], float(ys.min() + oy) * unit)
                boxes[i, 2] = min(boxes[i, 2], float(xs.max() + 1 + ox) * unit)
                boxes[i, 3] = min(boxes[i, 3], float(ys.max() + 1 + oy) * unit)
                if (boxes[i, 2] - boxes[i, 0] < 2.0) or (boxes[i, 3] - boxes[i, 1] < 2.0):
                    valid[i] = False
            if not np.all(valid):
                boxes, labels, masks = boxes[valid], labels[valid], masks[valid]
                if scores is not None:
                    scores = scores[valid]
                if detailed:
                    native = [c for c, v in zip(native, valid) if v]
        if scores is not None:
            return boxes, labels, masks, native, scores
        return boxes, labels, masks, native

    def _mosaic_centre(self, rng, scale):
        """Where the four tiles of a random-scale mosaic meet, in canvas pixels.

        "fixed": anywhere in the middle half of the canvas, whatever the zoom. No visible tile region can then exceed
        three quarters of the canvas, so large objects are almost always cut.
        "zoom": the range grows with the zoom (centre offset = scale x U(-0.5, 0.5) x size, as in the Ultralytics
        mosaic followed by its scale transform). At high zoom the centre can leave the canvas and a single tile fills
        it, so enlarged objects are also seen whole. At the smallest zoom of a 0.5 range it equals "fixed".
        """
        size = self.size
        if self.mosaic_center == "zoom":
            spread = 0.5 * scale
            return (int((0.5 + rng.uniform(-spread, spread)) * size), int((0.5 + rng.uniform(-spread, spread)) * size))
        return int(rng.uniform(0.25, 0.75) * size), int(rng.uniform(0.25, 0.75) * size)

    def _get_mosaic_partners(self, index: int, rng: random.Random) -> list[int]:
        n = len(self)
        if not self.quadrature_sampling or n <= 4:
            return [rng.randrange(n) for _ in range(3)]
        ep = self.epoch
        if self._mosaic_perms is None or self._mosaic_perm_epoch != ep:
            perm_rng = np.random.default_rng(self.seed + ep * 1000003 + 7919)
            p1 = perm_rng.permutation(n).astype(np.int32)
            p2 = perm_rng.permutation(n).astype(np.int32)
            p3 = perm_rng.permutation(n).astype(np.int32)
            self._mosaic_perms = (p1, p2, p3)
            self._mosaic_perm_epoch = ep
        p1, p2, p3 = self._mosaic_perms
        a = int(p1[index])
        b = int(p2[index])
        c = int(p3[index])
        if a == index:
            a = int(p1[(index + 1) % n])
        if b == index or b == a:
            b = int(p2[(index + 2) % n])
        if c == index or c == a or c == b:
            c = int(p3[(index + 3) % n])
        return [a, b, c]

    def _random_mosaic(self, index, rng, detailed):
        """Four images around a random centre, all scaled by one random factor; objects cut by the canvas are re-boxed."""
        size = self.size
        raw_scale = rng.uniform(1.0 - self.mosaic_scale, 1.0 + self.mosaic_scale)
        scale = raw_scale * self.scale_bias
        xc, yc = self._mosaic_centre(rng, min(scale, 1.8))
        image = Image.new("RGB", (size, size), (114, 114, 114))
        parts = []
        crowd_parts = []
        original_size = transform = None
        for i, idx in enumerate([index] + self._get_mosaic_partners(index, rng)):
            tile, boxes, labels, raw_masks, tile_scores = self._raw_for_transform_scored(idx)
            w0, h0 = tile.size
            ratio = min(size / w0, size / h0) * scale
            new_w, new_h = max(1, round(w0 * ratio)), max(1, round(h0 * ratio))
            # Quadrants meet at (xc, yc) and never overlap: 0 top-left, 1 top-right, 2 bottom-left, 3 bottom-right.
            left = xc - new_w if i % 2 == 0 else xc
            top = yc - new_h if i < 2 else yc
            if left < size and top < size and left + new_w > 0 and top + new_h > 0:
                image.paste(tile.resize((new_w, new_h), Image.Resampling.BILINEAR), (left, top))
            tile_transform = np.array([new_w / w0, new_h / h0, left, top], dtype=np.float32)
            if i == 0:
                original_size, transform = tile.size, tile_transform
            parts.append(self._clip_instances(boxes, labels, raw_masks, tile_transform, detailed, scores=tile_scores))
            if self.crowd_ignore:
                crowd_parts.append(self._clip_crowd(*self._raw_crowds(idx, w0, h0), tile_transform))
        boxes = np.concatenate([p[0] for p in parts])
        labels = np.concatenate([p[1] for p in parts])
        masks = np.concatenate([p[2] for p in parts]) if self.with_masks else None
        native = [c for p in parts for c in p[3]] if detailed else None
        scores = np.concatenate([p[4] for p in parts]) if self._has_teacher_scores else None
        crowds = (
            (np.concatenate([c[0] for c in crowd_parts]), np.concatenate([c[1] for c in crowd_parts]))
            if self.crowd_ignore
            else None
        )
        return image, boxes, labels, masks, native, original_size, transform, crowds, scores

    def _coarse(self, native_mask):
        """Stride-4 mask from a native one, matching transform_masks for both sampling modes."""
        if self.mask_sampling == "area":
            h, w = native_mask.shape
            if self.uint8_area_masks:
                return native_mask.reshape(h // 4, 4, w // 4, 4).sum((1, 3), dtype=np.uint8)
            return native_mask.reshape(h // 4, 4, w // 4, 4).astype(np.float32).mean((1, 3))
        return native_mask[2::4, 2::4]

    def _coarse_sparse(self, crop: _SparseCrop) -> np.ndarray:
        """Stride-4 160x160 mask directly from a _SparseCrop without allocating a 640x640 dense canvas."""
        size = crop.size
        out_dtype = np.uint8 if (self.mask_sampling != "area" or self.uint8_area_masks) else np.float32
        q_arr = np.zeros((size // 4, size // 4), dtype=out_dtype)
        ch, cw = crop.sub.shape
        if ch == 0 or cw == 0:
            return q_arr
        cx0 = (crop.x0 // 4) * 4
        cy0 = (crop.y0 // 4) * 4
        cx1 = min(size, ((crop.x0 + cw + 3) // 4) * 4)
        cy1 = min(size, ((crop.y0 + ch + 3) // 4) * 4)
        if cx1 <= cx0 or cy1 <= cy0:
            return q_arr
        if cx0 == crop.x0 and cy0 == crop.y0 and (cx1 - cx0) == cw and (cy1 - cy0) == ch:
            aligned = crop.sub
        else:
            aligned = np.zeros((cy1 - cy0, cx1 - cx0), dtype=np.uint8)
            ix0, iy0 = max(cx0, crop.x0), max(cy0, crop.y0)
            ix1, iy1 = min(cx1, crop.x0 + cw), min(cy1, crop.y0 + ch)
            if ix1 > ix0 and iy1 > iy0:
                aligned[iy0 - cy0 : iy1 - cy0, ix0 - cx0 : ix1 - cx0] = crop.sub[
                    iy0 - crop.y0 : iy1 - crop.y0, ix0 - crop.x0 : ix1 - crop.x0
                ]
        if self.mask_sampling == "area":
            if self.uint8_area_masks:
                q_sub = aligned.reshape((cy1 - cy0) // 4, 4, (cx1 - cx0) // 4, 4).sum((1, 3), dtype=np.uint8)
            else:
                q_sub = aligned.reshape((cy1 - cy0) // 4, 4, (cx1 - cx0) // 4, 4).astype(np.float32).mean((1, 3))
        else:
            q_sub = aligned[2::4, 2::4]
        q_arr[cy0 // 4 : cy1 // 4, cx0 // 4 : cx1 // 4] = q_sub
        return q_arr

    def _copy_paste(self, image, boxes, labels, masks, native, rng, scores=None):
        """Paste mirrored copies of some instances into the same image (Ultralytics 'flip' mode).

        A copy is accepted only if it covers less than 30% of every other object's box. Objects
        it partly hides lose those pixels, and their boxes shrink to what remains visible.
        """
        count = len(boxes)
        picks = [i for i in range(count) if rng.random() < self.copy_paste]
        if not picks:
            return (image, boxes, labels, masks, native, scores) if scores is not None else (image, boxes, labels, masks, native)

        if isinstance(native, list):
            size = self.size
            orig_pixels = np.array(image)
            pixels = orig_pixels.copy()
            crops = [_SparseCrop(c.sub.copy(), c.x0, c.y0, c.size) for c in native]
            boxes = boxes.copy()
            new_crops: list[_SparseCrop] = []
            new_boxes, new_labels, new_scores = [], [], []
            touched = np.zeros(count, dtype=bool)
            for i in picks:
                src_c = crops[i]
                ch_i, cw_i = src_c.sub.shape
                if ch_i == 0 or cw_i == 0:
                    continue
                paste_sub = src_c.sub[:, ::-1] > 0
                py_rel, px_rel = np.where(paste_sub)
                if len(px_rel) < 16:
                    continue
                px0 = size - (src_c.x0 + cw_i)
                py0 = src_c.y0
                xs_min = int(px_rel.min()) + px0
                xs_max = int(px_rel.max()) + px0
                ys_min = int(py_rel.min()) + py0
                ys_max = int(py_rel.max()) + py0
                box = np.array([xs_min, ys_min, xs_max + 1, ys_max + 1], dtype=np.float32)
                if box[2] - box[0] < 2.0 or box[3] - box[1] < 2.0:
                    continue
                others = np.concatenate([boxes] + ([np.stack(new_boxes)] if new_boxes else []))
                iw = (np.minimum(box[2], others[:, 2]) - np.maximum(box[0], others[:, 0])).clip(min=0)
                ih = (np.minimum(box[3], others[:, 3]) - np.maximum(box[1], others[:, 1])).clip(min=0)
                area = ((others[:, 2] - others[:, 0]) * (others[:, 3] - others[:, 1])).clip(min=1e-6)
                if (iw * ih / area >= 0.3).any():
                    continue
                dst_win = pixels[py0 : py0 + ch_i, px0 : px0 + cw_i]
                mir_win = orig_pixels[py0 : py0 + ch_i, src_c.x0 : src_c.x0 + cw_i][:, ::-1]
                dst_win[paste_sub] = mir_win[paste_sub]
                for j, cj in enumerate(crops):
                    ch_j, cw_j = cj.sub.shape
                    if ch_j == 0 or cw_j == 0:
                        continue
                    ix0 = max(px0, cj.x0)
                    iy0 = max(py0, cj.y0)
                    ix1 = min(px0 + cw_i, cj.x0 + cw_j)
                    iy1 = min(py0 + ch_i, cj.y0 + ch_j)
                    if ix1 > ix0 and iy1 > iy0:
                        occ = paste_sub[iy0 - py0 : iy1 - py0, ix0 - px0 : ix1 - px0]
                        win_j = cj.sub[iy0 - cj.y0 : iy1 - cj.y0, ix0 - cj.x0 : ix1 - cj.x0]
                        if (win_j[occ] > 0).any():
                            touched[j] = True
                            win_j[occ] = 0
                for ec in new_crops:
                    ch_e, cw_e = ec.sub.shape
                    if ch_e == 0 or cw_e == 0:
                        continue
                    ix0 = max(px0, ec.x0)
                    iy0 = max(py0, ec.y0)
                    ix1 = min(px0 + cw_i, ec.x0 + cw_e)
                    iy1 = min(py0 + ch_i, ec.y0 + ch_e)
                    if ix1 > ix0 and iy1 > iy0:
                        occ = paste_sub[iy0 - py0 : iy1 - py0, ix0 - px0 : ix1 - px0]
                        ec.sub[iy0 - ec.y0 : iy1 - ec.y0, ix0 - ec.x0 : ix1 - ec.x0][occ] = 0
                new_crops.append(_SparseCrop(paste_sub.astype(np.uint8), px0, py0, size))
                new_boxes.append(box)
                new_labels.append(labels[i])
                if scores is not None:
                    new_scores.append(float(scores[i]))
            if not new_crops:
                return (image, boxes, labels, masks, native, scores) if scores is not None else (image, boxes, labels, masks, native)
            target_m_dtype = np.uint8 if (self.mask_sampling != "area" or self.uint8_area_masks) else np.float32
            masks = masks.astype(target_m_dtype, copy=True)
            valid = np.ones(count, dtype=bool)
            for j in np.where(touched)[0]:
                cj = crops[j]
                ys_r, xs_r = np.where(cj.sub > 0)
                if len(xs_r) < 4:
                    valid[j] = False
                    continue
                boxes[j] = [
                    max(boxes[j, 0], int(xs_r.min()) + cj.x0),
                    max(boxes[j, 1], int(ys_r.min()) + cj.y0),
                    min(boxes[j, 2], int(xs_r.max()) + 1 + cj.x0),
                    min(boxes[j, 3], int(ys_r.max()) + 1 + cj.y0),
                ]
                if boxes[j, 2] - boxes[j, 0] < 2.0 or boxes[j, 3] - boxes[j, 1] < 2.0:
                    valid[j] = False
                    continue
                masks[j] = self._coarse_sparse(cj)
            kept_crops, kept_boxes, kept_labels, kept_scores, kept_coarse = [], [], [], [], []
            for idx_cp, (ec, label) in enumerate(zip(new_crops, new_labels)):
                ys_r, xs_r = np.where(ec.sub > 0)
                if len(xs_r) < 16:
                    continue
                box = np.array(
                    [int(xs_r.min()) + ec.x0, int(ys_r.min()) + ec.y0, int(xs_r.max()) + 1 + ec.x0, int(ys_r.max()) + 1 + ec.y0],
                    dtype=np.float32,
                )
                if box[2] - box[0] < 2.0 or box[3] - box[1] < 2.0:
                    continue
                kept_crops.append(ec)
                kept_boxes.append(box)
                kept_labels.append(label)
                kept_coarse.append(self._coarse_sparse(ec))
                if scores is not None:
                    kept_scores.append(new_scores[idx_cp])
            valid_crops = [c for c, v in zip(crops, valid) if v]
            if not kept_crops:
                if scores is not None:
                    return Image.fromarray(pixels), boxes[valid], labels[valid], masks[valid], valid_crops, scores[valid]
                return Image.fromarray(pixels), boxes[valid], labels[valid], masks[valid], valid_crops
            out_boxes = np.concatenate([boxes[valid], np.stack(kept_boxes)]).astype(np.float32)
            out_labels = np.concatenate([labels[valid], np.asarray(kept_labels, dtype=labels.dtype)])
            out_masks = np.concatenate([masks[valid], np.stack(kept_coarse).astype(masks.dtype)])
            out_native = valid_crops + kept_crops
            if scores is not None:
                out_scores = np.concatenate([scores[valid], np.asarray(kept_scores, dtype=np.float32)])
                return Image.fromarray(pixels), out_boxes, out_labels, out_masks, out_native, out_scores
            return Image.fromarray(pixels), out_boxes, out_labels, out_masks, out_native

        native_arr = native.copy()
        pixels = np.array(image)
        mirrored = pixels[:, ::-1].copy()
        boxes = boxes.copy()
        new_native, new_boxes, new_labels, new_scores = [], [], [], []
        touched = np.zeros(count, dtype=bool)
        for i in picks:
            paste = native_arr[i][:, ::-1] > 0
            ys, xs = np.where(paste)
            if len(xs) < 16:
                continue
            box = np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], dtype=np.float32)
            if box[2] - box[0] < 2.0 or box[3] - box[1] < 2.0:
                continue
            others = np.concatenate([boxes] + ([np.stack(new_boxes)] if new_boxes else []))
            iw = (np.minimum(box[2], others[:, 2]) - np.maximum(box[0], others[:, 0])).clip(min=0)
            ih = (np.minimum(box[3], others[:, 3]) - np.maximum(box[1], others[:, 1])).clip(min=0)
            area = ((others[:, 2] - others[:, 0]) * (others[:, 3] - others[:, 1])).clip(min=1e-6)
            if (iw * ih / area >= 0.3).any():
                continue
            pixels[paste] = mirrored[paste]
            touched |= native_arr[:, ys, xs].any(axis=1)
            native_arr[:, ys, xs] = 0
            for earlier in new_native:
                earlier[ys, xs] = 0
            new_native.append(paste.astype(native_arr.dtype))
            new_boxes.append(box)
            new_labels.append(labels[i])
            if scores is not None:
                new_scores.append(float(scores[i]))
        if not new_native:
            return (image, boxes, labels, masks, native, scores) if scores is not None else (image, boxes, labels, masks, native)
        target_m_dtype = np.uint8 if (self.mask_sampling != "area" or self.uint8_area_masks) else np.float32
        masks = masks.astype(target_m_dtype, copy=True)
        valid = np.ones(count, dtype=bool)
        for j in np.where(touched)[0]:
            ys, xs = np.where(native_arr[j] > 0)
            if len(xs) < 4:
                valid[j] = False
                continue
            boxes[j] = [max(boxes[j, 0], xs.min()), max(boxes[j, 1], ys.min()),
                        min(boxes[j, 2], xs.max() + 1), min(boxes[j, 3], ys.max() + 1)]
            if boxes[j, 2] - boxes[j, 0] < 2.0 or boxes[j, 3] - boxes[j, 1] < 2.0:
                valid[j] = False
                continue
            masks[j] = self._coarse(native_arr[j])
        kept_native, kept_boxes, kept_labels, kept_scores = [], [], [], []
        for idx_cp, (mask, label) in enumerate(zip(new_native, new_labels)):  # a later copy may have hidden part of an earlier one
            ys, xs = np.where(mask > 0)
            if len(xs) < 16:
                continue
            box = np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], dtype=np.float32)
            if box[2] - box[0] < 2.0 or box[3] - box[1] < 2.0:
                continue
            kept_native.append(mask), kept_boxes.append(box), kept_labels.append(label)
            if scores is not None:
                kept_scores.append(new_scores[idx_cp])
        if not kept_native:
            if scores is not None:
                return Image.fromarray(pixels), boxes[valid], labels[valid], masks[valid], native_arr[valid], scores[valid]
            return Image.fromarray(pixels), boxes[valid], labels[valid], masks[valid], native_arr[valid]
        added = np.stack(kept_native)
        out_boxes = np.concatenate([boxes[valid], np.stack(kept_boxes)]).astype(np.float32)
        out_labels = np.concatenate([labels[valid], np.asarray(kept_labels, dtype=labels.dtype)])
        out_masks = np.concatenate([masks[valid], np.stack([self._coarse(m) for m in added]).astype(masks.dtype)])
        out_native = np.concatenate([native_arr[valid], added])
        if scores is not None:
            out_scores = np.concatenate([scores[valid], np.asarray(kept_scores, dtype=np.float32)])
            return Image.fromarray(pixels), out_boxes, out_labels, out_masks, out_native, out_scores
        return Image.fromarray(pixels), out_boxes, out_labels, out_masks, out_native

    def __getitem__(self, index):
        rng = random.Random(self.seed + self.epoch * 1000003 + index)
        detailed = self.mask_roi_resolution is not None or self.pointrend_points > 0
        native = None
        crowds = None
        scores = None
        use_mosaic = self.augment and rng.random() < self.mosaic
        if use_mosaic and self.mosaic_scale > 0.0:
            image, boxes, labels, masks, native, original_size, transform, crowds, scores = self._random_mosaic(
                index, rng, detailed
            )
        elif use_mosaic:
            image = Image.new("RGB", (self.size, self.size), (114, 114, 114))
            all_boxes, all_labels, all_masks, all_native = [], [], [], []
            all_scores = [] if self._has_teacher_scores else None
            crowd_parts = []
            half = self.size // 2
            original_size = None
            transform = None
            for i, idx in enumerate([index] + self._get_mosaic_partners(index, rng)):
                tile_raw, tile_boxes, tile_labels, tile_masks, tile_scores = self._raw_for_transform_scored(idx)
                if i == 0:
                    original_size = tile_raw.size
                    w0, h0 = original_size
                    r0 = min(self.size / w0, self.size / h0)
                    nw0, nh0 = max(1, round(w0 * r0)), max(1, round(h0 * r0))
                    l0, t0 = (self.size - nw0) // 2, (self.size - nh0) // 2
                    transform = np.array([nw0 / w0, nh0 / h0, l0, t0], dtype=np.float32)
                tile, tile_transform = letterbox(tile_raw, half)
                ox, oy = (i % 2) * half, (i // 2) * half
                image.paste(tile, (ox, oy))
                tile_transform[2:] += (ox, oy)
                all_boxes.append(transform_boxes(tile_boxes, tile_transform))
                all_labels.append(tile_labels)
                if all_scores is not None:
                    all_scores.append(tile_scores)
                if self.crowd_ignore:
                    crowd_parts.append(self._clip_crowd(*self._raw_crowds(idx, *tile_raw.size), tile_transform))
                if self.with_masks:
                    transformed = self.transform_masks(
                        tile_masks,
                        tile_transform,
                        self.size,
                        self.mask_sampling,
                        return_native=detailed,
                        tile_box=(ox, oy, half),
                        sparse_native=detailed,
                        uint8_area=self.uint8_area_masks,
                    )
                    if detailed:
                        coarse, full = transformed
                        all_masks.append(coarse)
                        all_native.extend(full)
                    else:
                        all_masks.append(transformed)
            boxes, labels = np.concatenate(all_boxes), np.concatenate(all_labels)
            if all_scores is not None:
                scores = np.concatenate(all_scores)
            masks = np.concatenate(all_masks) if self.with_masks else None
            if detailed:
                native = all_native
            if self.crowd_ignore:
                crowds = (np.concatenate([c[0] for c in crowd_parts]), np.concatenate([c[1] for c in crowd_parts]))
        else:
            original, boxes, labels, raw_masks, scores = self._raw_for_transform_scored(index)
            original_size = original.size
            if self.augment and self.scale_jitter > 0.0:
                w0, h0 = original_size
                ratio = (
                    min(self.size / w0, self.size / h0)
                    * self.scale_bias
                    * rng.uniform(1.0 - self.scale_jitter, 1.0 + self.scale_jitter)
                )
                new_w, new_h = max(1, round(w0 * ratio)), max(1, round(h0 * ratio))
                left = rng.randint(0, self.size - new_w) if new_w <= self.size else -rng.randint(0, new_w - self.size)
                top = rng.randint(0, self.size - new_h) if new_h <= self.size else -rng.randint(0, new_h - self.size)
                image = Image.new("RGB", (self.size, self.size), (114, 114, 114))
                image.paste(original.resize((new_w, new_h), Image.Resampling.BILINEAR), (left, top))
                transform = np.array([new_w / w0, new_h / h0, left, top], dtype=np.float32)
                boxes = transform_boxes(boxes, transform)
                unclipped = boxes.copy()
                boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0.0, float(self.size))
                boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0.0, float(self.size))
                was_clipped = np.any(boxes != unclipped, axis=1)
                keep = (boxes[:, 2] - boxes[:, 0] >= 2.0) & (boxes[:, 3] - boxes[:, 1] >= 2.0)
                boxes = boxes[keep]
                labels = labels[keep]
                if scores is not None:
                    scores = scores[keep]
                was_clipped = was_clipped[keep]
                if self.with_masks:
                    raw_masks = [m for m, k in zip(raw_masks, keep) if k]
            else:
                image, transform = letterbox(original, self.size)
                boxes = transform_boxes(boxes, transform)
                was_clipped = None
            if self.crowd_ignore:
                crowds = self._clip_crowd(*self._raw_crowds(index, *original_size), transform)
            masks = (
                self.transform_masks(
                    raw_masks,
                    transform,
                    self.size,
                    self.mask_sampling,
                    return_native=detailed,
                    sparse_native=detailed,
                    uint8_area=self.uint8_area_masks,
                )
                if self.with_masks
                else None
            )
            if detailed:
                masks, native = masks
            if was_clipped is not None and self.with_masks and len(boxes):
                valid = np.ones(len(boxes), dtype=bool)
                for idx in np.where(was_clipped)[0]:
                    if detailed:
                        crop = native[idx]
                        ys, xs = np.where(crop.sub > 0)
                        ox, oy = crop.x0, crop.y0
                        m_scale = 1.0
                    else:
                        ys, xs = np.where(masks[idx] > 0)
                        ox, oy = 0, 0
                        m_scale = 4.0
                    if len(xs) < 4:
                        valid[idx] = False
                    else:
                        boxes[idx, 0] = max(boxes[idx, 0], float(xs.min() + ox) * m_scale)
                        boxes[idx, 1] = max(boxes[idx, 1], float(ys.min() + oy) * m_scale)
                        boxes[idx, 2] = min(boxes[idx, 2], float(xs.max() + 1 + ox) * m_scale)
                        boxes[idx, 3] = min(boxes[idx, 3], float(ys.max() + 1 + oy) * m_scale)
                        if (boxes[idx, 2] - boxes[idx, 0] < 2.0) or (boxes[idx, 3] - boxes[idx, 1] < 2.0):
                            valid[idx] = False
                if not np.all(valid):
                    boxes = boxes[valid]
                    labels = labels[valid]
                    if scores is not None:
                        scores = scores[valid]
                    masks = masks[valid]
                    if detailed:
                        native = [c for c, v in zip(native, valid) if v]
        if self.augment and self.copy_paste > 0.0 and native is not None and len(boxes):
            if scores is not None:
                image, boxes, labels, masks, native, scores = self._copy_paste(
                    image, boxes, labels, masks, native, rng, scores=scores
                )
            else:
                image, boxes, labels, masks, native = self._copy_paste(image, boxes, labels, masks, native, rng)
        photo_params = None
        if self.augment:
            if rng.random() < 0.5:
                image = ImageOps.mirror(image)
                boxes[:, [0, 2]] = self.size - boxes[:, [2, 0]]
                if crowds is not None and len(crowds[0]):
                    c_b = crowds[0].copy()
                    c_b[:, [0, 2]] = self.size - c_b[:, [2, 0]]
                    crowds = (c_b, crowds[1])
                if masks is not None:
                    masks = masks[:, :, ::-1].copy()
                if native is not None:
                    if isinstance(native, list):
                        native = [c.flip_h() for c in native]
                    else:
                        native = native[:, :, ::-1].copy()
            cs = self.color_scale
            if cs > 0.0:
                c_fac = rng.uniform(1.0 - 0.40 * cs, 1.0 + 0.40 * cs)
                b_fac = rng.uniform(1.0 - 0.30 * cs, 1.0 + 0.30 * cs)
                ct_fac = rng.uniform(1.0 - 0.25 * cs, 1.0 + 0.25 * cs)
                if self.gpu_photo:
                    photo_params = (c_fac, b_fac, ct_fac)
                else:
                    image = ImageEnhance.Color(image).enhance(c_fac)
                    image = ImageEnhance.Brightness(image).enhance(b_fac)
                    image = ImageEnhance.Contrast(image).enhance(ct_fac)
        # Retain even sub-pixel targets; assignment explicitly handles them.
        target = {
            "boxes": torch.from_numpy(boxes.copy()),
            "labels": torch.from_numpy(labels.copy()),
            "image_id": self.images[index]["id"],
            "original_size": original_size,
            "transform": transform,
            "input_size": self.size,
        }
        if scores is not None:
            target["inst_scores"] = torch.from_numpy(scores.astype(np.float32, copy=True))
        if photo_params is not None:
            target["_photo_params"] = photo_params
        if crowds is not None:
            target["crowd_boxes"] = torch.from_numpy(crowds[0].copy())
            target["crowd_labels"] = torch.from_numpy(crowds[1].copy())
        if masks is not None:
            if self.compact_semantic and native is not None:
                if self.uint8_area_masks and self.mask_sampling == "area":
                    if len(masks):
                        n_m, mh, mw = masks.shape
                        sem_u8 = masks.reshape(n_m, mh // 2, 2, mw // 2, 2).sum((2, 4), dtype=np.uint8)
                        sem_m = torch.from_numpy(sem_u8)
                    else:
                        sem_m = torch.empty((0, self.size // 8, self.size // 8), dtype=torch.uint8)
                    target["_sem_mask_scale"] = 0.015625
                else:
                    m_t = torch.from_numpy(masks).float()
                    if len(m_t):
                        sem_m = torch.nn.functional.avg_pool2d(m_t[:, None], 2, 2)[:, 0].to(torch.float16)
                    else:
                        sem_m = torch.empty((0, self.size // 8, self.size // 8), dtype=torch.float16)
                target["semantic_masks"] = sem_m
            else:
                target["masks"] = torch.from_numpy(masks.copy())
                if self.uint8_area_masks and self.mask_sampling == "area":
                    target["_area_mask_scale"] = 0.0625
        if native is not None:
            # Sample after mosaic/flip, using the same boxes and pixel centers
            # as the ordinary mask loss. Only these small ROIs leave the worker;
            # full 640x640 masks never need to be transferred to the GPU.
            from .local_masks import expand_roi_boxes, sample_rois

            roi_boxes = expand_roi_boxes(target["boxes"], self.mask_roi_pad, self.size)
            if self.mask_roi_resolution is not None:
                if isinstance(native, list):
                    target["input_mask_rois"] = _sample_sparse_crop_rois(
                        native, roi_boxes, self.size, self.mask_roi_resolution
                    )
                else:
                    target["input_mask_rois"] = sample_rois(
                        torch.from_numpy(native)[:, None], roi_boxes, self.size,
                        self.mask_roi_resolution)[:, 0].clamp(0, 1)
                if self.mask_roi_pad > 0.0:
                    target["mask_roi_pad"] = self.mask_roi_pad
            if self.pointrend_points > 0:
                target["pointrend_points"] = _sample_pointrend_targets(
                    native, roi_boxes, self.size, self.pointrend_points, rng, quadrature=self.quadrature_sampling
                )
        if self.gpu_photo:
            return torch.from_numpy(np.array(image, dtype=np.uint8)), target
        return image_tensor(image), target


def collate(batch):
    images, targets = zip(*batch)
    return torch.stack(images), list(targets)


_CPU_ANCHOR_POINTS: dict[int, torch.Tensor] = {}


def _get_cpu_anchor_points(size: int) -> torch.Tensor:
    pts = _CPU_ANCHOR_POINTS.get(size)
    if pts is not None:
        return pts
    parts = []
    for s in (8, 16, 32):
        h = w = size // s
        y, x = torch.meshgrid(
            torch.arange(h, dtype=torch.float32),
            torch.arange(w, dtype=torch.float32),
            indexing="ij",
        )
        parts.append((torch.stack((x, y), dim=-1).reshape(-1, 2) + 0.5) * float(s))
    pts = torch.cat(parts, dim=0)
    if len(_CPU_ANCHOR_POINTS) < 32:
        _CPU_ANCHOR_POINTS[size] = pts
    return pts


def collate_fast(batch):
    """High-throughput training collator packing variable-length instance tensors inside workers before IPC."""
    images, raw_targets = zip(*batch)
    stacked_images = torch.stack(images)
    if not raw_targets:
        return stacked_images, []

    counts = [len(t["boxes"]) for t in raw_targets]
    total_gt = sum(counts)
    if total_gt:
        boxes = torch.cat([t["boxes"] for t in raw_targets if len(t["boxes"])], dim=0)
        labels = torch.cat([t["labels"] for t in raw_targets if len(t["labels"])], dim=0)
        batch_idx = torch.repeat_interleave(
            torch.arange(len(raw_targets), dtype=torch.long),
            torch.tensor(counts, dtype=torch.long),
        )
    else:
        boxes = torch.empty((0, 4), dtype=torch.float32)
        labels = torch.empty((0,), dtype=torch.long)
        batch_idx = torch.empty((0,), dtype=torch.long)

    packed = {
        "boxes": boxes,
        "labels": labels,
        "batch": batch_idx,
        "counts": counts,
    }
    if any("inst_scores" in t for t in raw_targets):
        if total_gt:
            sc_parts = []
            for t in raw_targets:
                n_t = len(t["boxes"])
                if n_t:
                    sc_parts.append(t["inst_scores"] if "inst_scores" in t else torch.ones((n_t,), dtype=torch.float32))
            packed["inst_scores"] = torch.cat(sc_parts, dim=0)
        else:
            packed["inst_scores"] = torch.empty((0,), dtype=torch.float32)

    t0 = raw_targets[0]
    if "input_mask_rois" in t0:
        res = t0["input_mask_rois"].shape[-1]
        packed["input_mask_rois"] = (
            torch.cat([t["input_mask_rois"] for t in raw_targets if len(t["input_mask_rois"])], dim=0)
            if total_gt
            else torch.empty((0, res, res), dtype=t0["input_mask_rois"].dtype)
        )
    if "semantic_masks" in t0:
        sh, sw = t0["semantic_masks"].shape[-2:]
        packed["semantic_masks"] = (
            torch.cat([t["semantic_masks"] for t in raw_targets if len(t["semantic_masks"])], dim=0)
            if total_gt
            else torch.empty((0, sh, sw), dtype=t0["semantic_masks"].dtype)
        )
        packed["sem_scale"] = float(t0.get("_sem_mask_scale", 1.0))
    elif "masks" in t0:
        mh, mw = t0["masks"].shape[-2:]
        packed["masks"] = (
            torch.cat([t["masks"] for t in raw_targets if len(t["masks"])], dim=0)
            if total_gt
            else torch.empty((0, mh, mw), dtype=t0["masks"].dtype)
        )
        packed["mask_scale"] = float(t0.get("_area_mask_scale", 1.0))

    if "pointrend_points" in t0:
        p_cnt = t0["pointrend_points"].shape[1]
        packed["pointrend_points"] = (
            torch.cat([t["pointrend_points"] for t in raw_targets if len(t["pointrend_points"])], dim=0)
            if total_gt
            else torch.empty((0, p_cnt, 3), dtype=torch.float32)
        )

    if "crowd_boxes" in t0:
        c_counts = [len(t["crowd_boxes"]) for t in raw_targets]
        if sum(c_counts) > 0:
            c_boxes = torch.cat([t["crowd_boxes"] for t in raw_targets if len(t["crowd_boxes"])], dim=0)
            c_labels = torch.cat([t["crowd_labels"] for t in raw_targets if len(t["crowd_labels"])], dim=0)
            c_batch = torch.repeat_interleave(
                torch.arange(len(raw_targets), dtype=torch.long),
                torch.tensor(c_counts, dtype=torch.long),
            )
            packed["crowd_boxes"] = c_boxes
            packed["crowd_labels"] = c_labels
            packed["crowd_batch"] = c_batch
            in_sz = int(t0["input_size"])
            if in_sz % 32 == 0:
                pts = _get_cpu_anchor_points(in_sz)
                n_a = int(pts.shape[0])
                in_c = (
                    (pts[None, :, 0] >= c_boxes[:, 0:1])
                    & (pts[None, :, 0] <= c_boxes[:, 2:3])
                    & (pts[None, :, 1] >= c_boxes[:, 1:2])
                    & (pts[None, :, 1] <= c_boxes[:, 3:4])
                )
                ci, li = in_c.nonzero(as_tuple=True)
                if len(ci):
                    bi = c_batch[ci]
                    cl = c_labels[ci]
                    m_cl = max(1, int(cl.max().item()) + 1)
                    flat_ig = torch.unique((bi * n_a + li) * m_cl + cl)
                    bi_u = flat_ig.div(n_a * m_cl, rounding_mode="floor")
                    rem_u = flat_ig.remainder(n_a * m_cl)
                    li_u = rem_u.div(m_cl, rounding_mode="floor")
                    cl_u = rem_u.remainder(m_cl)
                    packed["crowd_dedup"] = (bi_u, li_u, cl_u, n_a)
                else:
                    empty_l = torch.empty(0, dtype=torch.long)
                    packed["crowd_dedup"] = (empty_l, empty_l, empty_l, n_a)
        else:
            packed["crowd_boxes"] = torch.empty((0, 4), dtype=torch.float32)
            packed["crowd_labels"] = torch.empty((0,), dtype=torch.long)
            packed["crowd_batch"] = torch.empty((0,), dtype=torch.long)
            empty_l = torch.empty(0, dtype=torch.long)
            packed["crowd_dedup"] = (empty_l, empty_l, empty_l, 0)

    if any("_photo_params" in t for t in raw_targets):
        packed["photo_params"] = torch.tensor(
            [t.get("_photo_params", (1.0, 1.0, 1.0)) for t in raw_targets], dtype=torch.float32
        )

    light_targets = []
    for i, t in enumerate(raw_targets):
        lt = {
            "image_id": t["image_id"],
            "original_size": t["original_size"],
            "transform": t["transform"],
            "input_size": t["input_size"],
        }
        if "mask_roi_pad" in t:
            lt["mask_roi_pad"] = t["mask_roi_pad"]
        if i == 0:
            lt["_packed_batch"] = packed
        light_targets.append(lt)
    return stacked_images, light_targets


def _photometric_nhwc_to_nchw_eager(images_u8: torch.Tensor, params: torch.Tensor | None) -> torch.Tensor:
    # [B, H, W, 3] contiguous uint8 -> permute(0, 3, 1, 2) is ALREADY exact channels_last stride!
    x = images_u8.permute(0, 3, 1, 2).to(dtype=torch.float32).mul_(1.0 / 255.0)
    if params is None:
        return x
    c = params[:, 0].view(-1, 1, 1, 1)
    b = params[:, 1].view(-1, 1, 1, 1)
    ct = params[:, 2].view(-1, 1, 1, 1)
    luma1 = 0.298989 * x[:, 0:1] + 0.587005 * x[:, 1:2] + 0.114006 * x[:, 2:3]
    x = (luma1 + c * (x - luma1)).clamp_(0.0, 1.0)
    x = (x * b).clamp_(0.0, 1.0)
    luma2 = 0.298989 * x[:, 0:1] + 0.587005 * x[:, 1:2] + 0.114006 * x[:, 2:3]
    mean_l = luma2.mean(dim=(2, 3), keepdim=True)
    return (mean_l + ct * (x - mean_l)).clamp_(0.0, 1.0)


_COMPILED_PHOTO_FN = None


def gpu_prepare_batch(
    images: torch.Tensor, targets: list[dict], device: torch.device, side: int | None = None,
    *, compile_photo: bool = True,
):
    """Transfer batch to GPU, fuse NHWC uint8 -> channels_last float32 + PIL-equivalent photometric jitter + resize."""
    global _COMPILED_PHOTO_FN
    pre_packed = targets[0].get("_packed_batch") if targets else None
    if images.dtype == torch.uint8:
        img_gpu = images.to(device=device, non_blocking=True)
        params_gpu = None
        if pre_packed is not None and "photo_params" in pre_packed:
            params_gpu = pre_packed["photo_params"].to(device=device, dtype=torch.float32, non_blocking=True)
        elif targets and any("_photo_params" in t for t in targets):
            params_gpu = torch.tensor(
                [t.get("_photo_params", (1.0, 1.0, 1.0)) for t in targets], device=device, dtype=torch.float32
            )
        # Compilers can fail at first invocation even if torch.compile() returns
        # a callable. Eager training must work with a driver-only CUDA install.
        if compile_photo and img_gpu.is_cuda:
            if _COMPILED_PHOTO_FN is None:
                try:
                    _COMPILED_PHOTO_FN = torch.compile(_photometric_nhwc_to_nchw_eager, dynamic=True)
                except Exception:
                    _COMPILED_PHOTO_FN = _photometric_nhwc_to_nchw_eager
            out_images = _COMPILED_PHOTO_FN(img_gpu, params_gpu)
        else:
            out_images = _photometric_nhwc_to_nchw_eager(img_gpu, params_gpu)
    else:
        out_images = images.to(device=device, non_blocking=True, memory_format=torch.channels_last)

    if side is not None and side != out_images.shape[-1]:
        factor = float(side) / float(out_images.shape[-1])
        out_images = torch.nn.functional.interpolate(
            out_images, size=(side, side), mode="bilinear", align_corners=False
        )
        if pre_packed is not None:
            pre_packed.pop("crowd_dedup", None)
            pre_packed["boxes"] = pre_packed["boxes"].to(device=device, non_blocking=True) * factor
            if "crowd_boxes" in pre_packed and len(pre_packed["crowd_boxes"]):
                pre_packed["crowd_boxes"] = pre_packed["crowd_boxes"].to(device=device, non_blocking=True) * factor
        for target in targets:
            if "boxes" in target:
                target["boxes"] = target["boxes"] * factor
            if "crowd_boxes" in target:
                target["crowd_boxes"] = target["crowd_boxes"] * factor
            target["input_size"] = side
    return out_images, targets


def load_data_config(path):
    import yaml

    path = Path(path).resolve()
    with path.open() as f:
        config = yaml.safe_load(f)
    root = Path(config.get("path", "."))
    if not root.is_absolute():
        root = path.parent / root
    for split in ("train", "val", "test"):
        if not isinstance(config.get(split), dict):
            continue
        for key in ("images", "annotations"):
            if key in config[split]:
                item = Path(config[split][key])
                config[split][key] = str(item if item.is_absolute() else (root / item).resolve())
    return config

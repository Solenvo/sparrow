"""Box-local mask reconstruction with the same two-resize geometry as training.

Only the prototype crop and its affected output rectangle are processed. Keeping
ROI masks avoids an instances x image-height x image-width allocation entirely;
``to_full`` materializes a mask when an evaluator or application needs one.
"""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np


def _parse_input_hw(input_size: int | tuple[int, int]) -> tuple[int, int]:
    if np.isscalar(input_size):
        return int(input_size), int(input_size)
    return int(input_size[0]), int(input_size[1])


@lru_cache(maxsize=1)
def _opencv():
    try:
        import cv2

        return cv2
    except ImportError:
        return None


@dataclass
class RoiMask:
    x: int
    y: int
    mask: np.ndarray
    original_size: tuple
    score: float | None = None

    @property
    def crop(self) -> np.ndarray:
        return self.mask

    def to_full(self):
        width, height = self.original_size
        result = np.zeros((height, width), dtype=bool)
        h, w = self.mask.shape
        result[self.y : self.y + h, self.x : self.x + w] = self.mask
        return result


def _sample(image, xs, ys):
    """Separable bilinear sample, zero outside this local rectangle."""
    x0, y0 = np.floor(xs).astype(np.int32), np.floor(ys).astype(np.int32)
    wx, wy = (xs - x0).astype(np.float32), (ys - y0).astype(np.float32)
    h, w = image.shape
    left = image[:, x0.clip(0, w - 1)] * ((x0 >= 0) & (x0 < w))
    right = image[:, (x0 + 1).clip(0, w - 1)] * ((x0 + 1 >= 0) & (x0 + 1 < w))
    horizontal = left * (1 - wx) + right * wx
    upper = horizontal[y0.clip(0, h - 1)] * ((y0 >= 0) & (y0 < h))[:, None]
    lower = horizontal[(y0 + 1).clip(0, h - 1)] * ((y0 + 1 >= 0) & (y0 + 1 < h))[:, None]
    return upper * (1 - wy[:, None]) + lower * wy[:, None]


def decode_roi_masks(coefficients, prototypes, boxes, transform, original_size, input_size, logit_function=None):
    """FP32 NumPy counterpart of original_masks, without full-frame intermediates.

    Upsamples logits to input_size, applies sigmoid + pixel-center box crop at input_size,
    and resizes the active letterbox region to original_size (align_corners=False).
    When scaled_size == original_size, sigmoid(L) > 0.5 reduces directly to L > 0.0.
    """
    width, height = original_size
    sx, sy, left, top = map(float, transform)
    left, top = int(left), int(top)
    scaled_w, scaled_h = round(width * sx), round(height * sy)
    _, ph, pw = prototypes.shape
    prototypes = np.asarray(prototypes, dtype=np.float32)
    in_h, in_w = _parse_input_hw(input_size)
    inv_h, inv_w = 1.0 / in_h, 1.0 / in_w
    result = []
    for coefficient, box in zip(coefficients, boxes):
        bx0, by0, bx1, by1 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
        # Integer pixels in [left, left + scaled_w) x [top, top + scaled_h) retained by crop_masks at input_size.
        u0 = max(left, int(np.ceil(bx0 - 0.5)))
        u1 = min(left + scaled_w, int(np.ceil(bx1 - 0.5)))
        v0 = max(top, int(np.ceil(by0 - 0.5)))
        v1 = min(top + scaled_h, int(np.ceil(by1 - 0.5)))
        if u1 <= u0 or v1 <= v0:
            result.append(RoiMask(0, 0, np.zeros((0, 0), dtype=bool), original_size))
            continue

        if scaled_w == width and scaled_h == height:
            u = np.arange(u0, u1, dtype=np.float32)
            v = np.arange(v0, v1, dtype=np.float32)
            px_abs = ((u + 0.5) * (pw * inv_w) - 0.5).clip(0.0, pw - 1.0)
            py_abs = ((v + 0.5) * (ph * inv_h) - 0.5).clip(0.0, ph - 1.0)
            x0, x1 = max(0, int(np.floor(px_abs[0]))), min(pw, int(np.floor(px_abs[-1])) + 2)
            y0, y1 = max(0, int(np.floor(py_abs[0]))), min(ph, int(np.floor(py_abs[-1])) + 2)
            if logit_function is None:
                sub = np.ascontiguousarray(prototypes[:, y0:y1, x0:x1], dtype=np.float32)
                logits = (np.asarray(coefficient, dtype=np.float32) @ sub.reshape(sub.shape[0], -1)).reshape(y1 - y0, x1 - x0)
            else:
                logits = logit_function(coefficient, prototypes[:, y0:y1, x0:x1], np.asarray(box),
                                        (x0, y0, x1, y1, pw, ph), input_size)
            mask = _sample(logits, px_abs - x0, py_abs - y0) > 0.0
            result.append(RoiMask(u0 - left, v0 - top, mask, original_size))
            continue

        ox0 = 0 if u0 <= left else max(0, int(np.floor(((u0 - left - 1) + 0.5) * (width / scaled_w) - 0.5)))
        ox1 = width if u1 >= left + scaled_w else min(width, int(np.ceil(((u1 - left) + 0.5) * (width / scaled_w) - 0.5)) + 1)
        oy0 = 0 if v0 <= top else max(0, int(np.floor(((v0 - top - 1) + 0.5) * (height / scaled_h) - 0.5)))
        oy1 = height if v1 >= top + scaled_h else min(height, int(np.ceil(((v1 - top) + 0.5) * (height / scaled_h) - 0.5)) + 1)
        if ox1 <= ox0 or oy1 <= oy0:
            result.append(RoiMask(0, 0, np.zeros((0, 0), dtype=bool), original_size))
            continue

        sx_c = ((np.arange(ox0, ox1, dtype=np.float32) + 0.5) * (scaled_w / width) - 0.5).clip(0.0, scaled_w - 1.0)
        sy_c = ((np.arange(oy0, oy1, dtype=np.float32) + 0.5) * (scaled_h / height) - 0.5).clip(0.0, scaled_h - 1.0)
        ax = left + int(np.floor(sx_c[0]))
        bx = left + min(scaled_w, int(np.floor(sx_c[-1])) + 2)
        ay = top + int(np.floor(sy_c[0]))
        by = top + min(scaled_h, int(np.floor(sy_c[-1])) + 2)

        u = np.arange(ax, bx, dtype=np.float32)
        v = np.arange(ay, by, dtype=np.float32)
        px_abs = ((u + 0.5) * (pw * inv_w) - 0.5).clip(0.0, pw - 1.0)
        py_abs = ((v + 0.5) * (ph * inv_h) - 0.5).clip(0.0, ph - 1.0)
        x0, x1 = max(0, int(np.floor(px_abs[0]))), min(pw, int(np.floor(px_abs[-1])) + 2)
        y0, y1 = max(0, int(np.floor(py_abs[0]))), min(ph, int(np.floor(py_abs[-1])) + 2)
        if logit_function is None:
            sub = np.ascontiguousarray(prototypes[:, y0:y1, x0:x1], dtype=np.float32)
            logits = (np.asarray(coefficient, dtype=np.float32) @ sub.reshape(sub.shape[0], -1)).reshape(y1 - y0, x1 - x0)
        else:
            logits = logit_function(coefficient, prototypes[:, y0:y1, x0:x1], np.asarray(box),
                                    (x0, y0, x1, y1, pw, ph), input_size)

        inter_logits = _sample(logits, px_abs - x0, py_abs - y0)
        inter_prob = 1.0 / (1.0 + np.exp(-inter_logits.clip(-80.0, 80.0)))
        in_x = ((u + 0.5) >= bx0) & ((u + 0.5) < bx1)
        in_y = ((v + 0.5) >= by0) & ((v + 0.5) < by1)
        inter_prob *= in_y[:, None] & in_x[None, :]
        mask = _sample(inter_prob, (sx_c + left) - ax, (sy_c + top) - ay) > 0.5
        result.append(RoiMask(ox0, oy0, mask, original_size))
    return result

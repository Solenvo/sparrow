"""Encode binary masks as COCO run lengths in original image coordinates.

The optional C99 encoder accepts row-major masks or packed crops. It accounts
for background runs outside each window without scanning the full canvas.
Compact predictions also have a NumPy fallback that preserves holes and
disconnected regions without expanding a stack of full-resolution masks.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import subprocess
import threading

import numpy as np

from .utils import default_cache_dir

_C_SOURCE = r"""
#include <stdint.h>
#include <stdlib.h>

static int write_rle_counts_to_ascii(const uint32_t* cnts, int m, char* s) {
    int p = 0;
    for (int i = 0; i < m; i++) {
        int64_t x = (int64_t)cnts[i];
        if (i > 2) {
            x -= (int64_t)cnts[i - 2];
        }
        int more = 1;
        while (more) {
            char c = (char)(x & 0x1f);
            x >>= 5;
            more = (c & 0x10) ? (x != -1) : (x != 0);
            if (more) c |= 0x20;
            c += 48;
            s[p++] = c;
        }
    }
    s[p] = '\0';
    return p;
}

int encode_boxes_rowmajor(
    const uint8_t* masks, size_t input_bytes, int packed,
    int N, int H, int W,
    const int32_t* boxes,
    char* out_buf,
    int32_t* out_offsets,
    int max_out_bytes
) {
    const size_t plane = (size_t)H * (size_t)W;
    if (H < 0 || W < 0 || plane > INT32_MAX - 8) return -1;
    // At most two transitions per foreground pixel, plus a final run.
    // For sparse windows this avoids reserving an image-sized workspace.
    size_t max_counts = plane + 1;
    if (packed && input_bytes < plane / 2) max_counts = 2 * input_bytes + 1;
    uint32_t* cnts = (uint32_t*)malloc(max_counts * sizeof(uint32_t));
    if (!cnts) return -1;
    int pos = 0;
    out_offsets[0] = 0;
    size_t cursor = 0;

    for (int n = 0; n < N; n++) {
        int ix1 = boxes[4 * n + 0];
        int iy1 = boxes[4 * n + 1];
        int ix2 = boxes[4 * n + 2];
        int iy2 = boxes[4 * n + 3];
        if (ix1 < 0) ix1 = 0;
        if (iy1 < 0) iy1 = 0;
        if (ix2 > W) ix2 = W;
        if (iy2 > H) iy2 = H;

        // Packed input concatenates the actual crops, including zero-length
        // entries. COCO runs still span the original, uncropped image.
        const int valid = ix1 < ix2 && iy1 < iy2;
        const size_t stride = packed ? (valid ? ix2 - ix1 : 0) : W;
        const size_t span = packed ? (valid ? stride * (iy2 - iy1) : 0) : plane;
        if (span > input_bytes - cursor) {
            free(cnts);
            return -1;
        }
        const uint8_t* img = masks + cursor;
        cursor += span;
        int m = 0;
        if (!valid) {
            cnts[m++] = (uint32_t)(H * W);
        } else {
            uint8_t prev = 0;
            uint32_t run = (uint32_t)ix1 * (uint32_t)H;

            for (int x = ix1; x < ix2; x++) {
                if (iy1 > 0) {
                    if (prev == 0) {
                        run += (uint32_t)iy1;
                    } else {
                        cnts[m++] = run;
                        prev = 0;
                        run = (uint32_t)iy1;
                    }
                }
                const size_t column = packed ? (size_t)(x - ix1) : (size_t)iy1 * W + x;
                for (int y = iy1; y < iy2; y++) {
                    uint8_t v = img[column + (y - iy1) * stride] != 0;
                    if (v == prev) {
                        run++;
                    } else {
                        cnts[m++] = run;
                        prev = v;
                        run = 1;
                    }
                }
                int bot = H - iy2;
                if (bot > 0) {
                    if (prev == 0) {
                        run += (uint32_t)bot;
                    } else {
                        cnts[m++] = run;
                        prev = 0;
                        run = (uint32_t)bot;
                    }
                }
            }
            uint32_t tail = (uint32_t)(W - ix2) * (uint32_t)H;
            if (tail > 0) {
                if (prev == 0) {
                    run += tail;
                } else {
                    cnts[m++] = run;
                    prev = 0;
                    run = tail;
                }
            }
            cnts[m++] = run;
        }

        if ((size_t)pos + (size_t)m * 8 + 16 > (size_t)max_out_bytes) {
            free(cnts);
            return -2;
        }
        int written = write_rle_counts_to_ascii(cnts, m, out_buf + pos);
        pos += written;
        out_offsets[n + 1] = pos;
    }
    free(cnts);
    return cursor == input_bytes ? pos : -1;
}
"""

_LIB_LOCK = threading.Lock()
_LIB_HANDLE: ctypes.CDLL | None = None
_LIB_TRIED = False
_TLS = threading.local()


def get_sparse_rle_lib() -> ctypes.CDLL | None:
    """Compile (once per host) and load the GIL-free C99 sparse RLE encoder, or return None on fallback."""
    global _LIB_HANDLE, _LIB_TRIED
    if _LIB_TRIED:
        return _LIB_HANDLE
    with _LIB_LOCK:
        if _LIB_TRIED:
            return _LIB_HANDLE
        _LIB_TRIED = True
        if os.name == "nt":
            return None
        try:
            import shutil
            import sys

            cc = shutil.which("gcc") or shutil.which("clang")
            if cc is None or os.name == "nt":
                _LIB_HANDLE = None
                return None
            ext = ".dylib" if sys.platform == "darwin" else ".so"
            digest = hashlib.sha256(_C_SOURCE.encode("utf-8")).hexdigest()[:16]
            cache_dir = default_cache_dir("rle_ext")
            so_path = cache_dir / f"libsparse_rle_{digest}{ext}"
            if not so_path.exists():
                c_tmp = cache_dir / f"sparse_rle_{digest}_{os.getpid()}.c"
                so_tmp = cache_dir / f"libsparse_rle_{digest}_{os.getpid()}{ext}"
                c_tmp.write_text(_C_SOURCE, encoding="utf-8")
                try:
                    subprocess.run(
                        [cc, "-O3", "-shared", "-fPIC", str(c_tmp), "-o", str(so_tmp)],
                        check=True,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        timeout=20,
                    )
                    try:
                        os.replace(so_tmp, so_path)
                    except PermissionError:
                        if not so_path.exists():
                            raise
                finally:
                    c_tmp.unlink(missing_ok=True)
                    so_tmp.unlink(missing_ok=True)
            lib = ctypes.CDLL(str(so_path))
            lib.encode_boxes_rowmajor.argtypes = [
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int,
            ]
            lib.encode_boxes_rowmajor.restype = ctypes.c_int
            _LIB_HANDLE = lib
        except Exception:
            _LIB_HANDLE = None
        return _LIB_HANDLE


def nat_boxes_to_int_bounds(nat_boxes_np: np.ndarray, width: int, height: int, margin: int = 0) -> np.ndarray:
    """Convert `[N, 4]` float32 native boxes `(x1, y1, x2, y2)` to exact `[N, 4]` int32 `[ix1, iy1, ix2, iy2]`.

    Matches `(arange + 0.5 >= x1) & (arange + 0.5 < x2)` bit-for-bit via `ceil(x - 0.5)`.
    """
    if len(nat_boxes_np) == 0:
        return np.zeros((0, 4), dtype=np.int32)
    b = np.ceil(nat_boxes_np.astype(np.float64) - 0.5).astype(np.int64)
    if margin > 0:
        b[:, 0] -= margin
        b[:, 1] -= margin
        b[:, 2] += margin
        b[:, 3] += margin
    b[:, 0] = np.clip(b[:, 0], 0, width)
    b[:, 1] = np.clip(b[:, 1], 0, height)
    b[:, 2] = np.clip(b[:, 2], 0, width)
    b[:, 3] = np.clip(b[:, 3], 0, height)
    return np.ascontiguousarray(b, dtype=np.int32)


def _compressed_counts(counts: list[int]) -> str:
    """Encode COCO's signed, delta-coded run lengths as an ASCII string."""
    chars = []
    for k, val in enumerate(counts):
        x = int(val) - (int(counts[k - 2]) if k > 2 else 0)
        more = True
        while more:
            c = x & 0x1F
            x >>= 5
            more = (x != -1) if (c & 0x10) else (x != 0)
            if more:
                c |= 0x20
            chars.append(chr(c + 48))
    return "".join(chars)


def encode_crop(crop: np.ndarray, x: int, y: int, shape: tuple[int, int]) -> dict:
    """Encode a clipped binary crop in full-image coordinates, without a full-image canvas."""
    h, w = shape
    counts = [h * w]
    if crop.size:
        # A run starts or ends at a vertical transition. Translate each transition
        # directly to a column-major offset in the original image.
        crop = np.asarray(crop, dtype=bool)
        rows, cols = crop.shape
        transitions = np.empty((rows + 1, cols), dtype=bool, order="F")
        transitions[0] = crop[0]
        transitions[-1] = crop[-1]
        np.not_equal(crop[1:], crop[:-1], out=transitions[1:-1])
        if rows == h:
            # A foreground run can continue from one column straight into the next.
            joins = transitions[-1, :-1] & transitions[0, 1:]
            transitions[-1, :-1] &= ~joins
            transitions[0, 1:] &= ~joins
        dx, dy = np.nonzero(transitions.T)
        if dx.size:
            offsets = (dx + x) * h + (dy + y)
            counts = np.diff(offsets, prepend=0).tolist()
            if offsets[-1] < h * w:
                counts.append(int(h * w - offsets[-1]))
    return {"size": [h, w], "counts": _compressed_counts(counts)}


def _encode_native(lib, pixels, bounds, h, w, *, packed):
    """Share the output buffer between compact prediction masks and dense scorer masks."""
    n = len(bounds)
    offs = getattr(_TLS, "out_offs", None)
    if offs is None or offs.size < n + 1:
        offs = np.empty(max(256, n + 1), dtype=np.int32)
        _TLS.out_offs = offs
    need_bytes = max(65536, n * h * 8 + 4096)
    buf = getattr(_TLS, "out_buf", None)
    while need_bytes < 2**31:
        if buf is None or buf.size < need_bytes:
            buf = np.empty(need_bytes, dtype=np.uint8)
            _TLS.out_buf = buf
        rc = lib.encode_boxes_rowmajor(
            pixels.ctypes.data, pixels.nbytes, packed, n, h, w, bounds.ctypes.data,
            buf.ctypes.data, offs.ctypes.data, buf.size,
        )
        if rc == -2:
            # Very noisy masks. Grow with the actual output, not with N * H * W.
            need_bytes = buf.size * 2
            continue
        if rc < 0:
            return None
        raw = buf[:rc].tobytes()
        return [
            {"size": [h, w], "counts": raw[int(offs[i]):int(offs[i + 1])].decode("ascii")}
            for i in range(n)
        ]
    return None


def encode_crops(crops: list[tuple[np.ndarray, int, int]], shape: tuple[int, int], boxes=None) -> list[dict]:
    """Encode visible (mask, x, y) windows without expanding them to [N, H, W]."""
    if not crops:
        return []
    h, w = shape
    # Both encoders must scan the same pixel centers. JSON exports omit
    # boxes and preserve all foreground pixels inside the image.
    if boxes is not None and boxes.shape != (len(crops), 4):
        raise ValueError("Expected one native box per mask.")
    limits = nat_boxes_to_int_bounds(boxes, w, h) if boxes is not None else None
    bounds = np.empty((len(crops), 4), dtype=np.int32)
    windows = []
    for i, (mask, x, y) in enumerate(crops):
        left, top, right, bottom = (0, 0, w, h) if limits is None else map(int, limits[i])
        x0, y0 = max(x, left), max(y, top)
        x1, y1 = min(x + mask.shape[1], right), min(y + mask.shape[0], bottom)
        if x1 <= x0 or y1 <= y0:
            bounds[i] = 0
            windows.append(mask[:0, :0])
        else:
            bounds[i] = x0, y0, x1, y1
            windows.append(mask[y0 - y:y1 - y, x0 - x:x1 - x])

    lib = get_sparse_rle_lib()
    if lib is not None:
        pixels = np.concatenate([window.ravel() for window in windows], dtype=np.uint8)
        encoded = _encode_native(lib, pixels, bounds, h, w, packed=True)
        if encoded is not None:
            return encoded
    return [encode_crop(crop, int(b[0]), int(b[1]), shape) for crop, b in zip(windows, bounds)]


def encode_rowmajor_masks_sparse(
    masks_nhw: np.ndarray,
    nat_boxes_np: np.ndarray,
    margin: int = 0,
) -> list[dict]:
    """Encode contiguous row-major [N, H, W] uint8 binary masks bounded by native boxes."""
    n = int(masks_nhw.shape[0])
    if n == 0:
        return []
    h, w = int(masks_nhw.shape[1]), int(masks_nhw.shape[2])
    if nat_boxes_np.shape != (n, 4):
        raise ValueError("Expected one native box per mask.")
    bounds = nat_boxes_to_int_bounds(nat_boxes_np, w, h, margin=margin)
    lib = get_sparse_rle_lib()
    if lib is not None:
        pixels = masks_nhw.view(np.uint8) if masks_nhw.dtype == np.bool_ else masks_nhw
        pixels = np.ascontiguousarray(pixels, dtype=np.uint8)
        encoded = _encode_native(lib, pixels, bounds, h, w, packed=False)
        if encoded is not None:
            return encoded

    # Preserve the box bounds and optional margin even without a C compiler.
    try:
        from pycocotools import mask as mask_utils
    except ImportError:
        return [
            encode_crop(mask[y0:y1, x0:x1], int(x0), int(y0), (h, w))
            for mask, (x0, y0, x1, y1) in zip(masks_nhw, bounds)
        ]
    arr_f = np.zeros((h, w, n), dtype=np.uint8, order="F")
    for i, (x0, y0, x1, y1) in enumerate(bounds):
        arr_f[y0:y1, x0:x1, i] = masks_nhw[i, y0:y1, x0:x1] != 0
    rles = mask_utils.encode(arr_f)
    if isinstance(rles, dict):
        rles = [rles]
    for rle in rles:
        rle["counts"] = rle["counts"].decode("ascii")
    return rles

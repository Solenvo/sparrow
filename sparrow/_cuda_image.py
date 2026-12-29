"""Optional CUDA image operations for single-image prediction."""

from functools import lru_cache

import numpy as np
import torch
import triton
import triton.language as tl

from .data import letterbox_geometry


@lru_cache(maxsize=32)
def _weights(src: int, dst: int) -> torch.Tensor:
    """First source pixel and 22-bit filter weights for each output position."""
    scale = src / dst
    radius = max(scale, 1.0)
    centers = (np.arange(dst)[:, None] + 0.5) * scale
    starts = np.maximum((centers - radius + 0.5).astype(np.int32), 0)
    positions = starts + np.arange(int(np.ceil(2 * radius)) + 1)
    weights = (1 - np.abs((positions - centers + 0.5) * (1.0 / radius))).clip(min=0)
    weights[positions >= src] = 0
    # Accumulate in source order before rounding each tap independently.
    weights /= weights.cumsum(axis=1)[:, -1:]
    fixed = (weights * (1 << 22) + 0.5).astype(np.int32)
    return torch.from_numpy(np.concatenate((starts, fixed), axis=1))


@triton.jit(do_not_specialize=["count", "src", "dst", "stride", "taps"])
def _axis_kernel(image, table, output, count, src, dst, stride, taps, BLOCK: tl.constexpr):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = idx < count
    row = idx // stride
    coeff = (row % dst) * (taps + 1)
    start = tl.load(table + coeff, valid, other=0)
    base = (row // dst * src + start) * stride + idx % stride
    value = tl.full([BLOCK], 1 << 21, tl.int32)
    for tap in range(taps):
        weight = tl.load(table + coeff + tap + 1, valid, other=0)
        pixel = tl.load(image + base + tap * stride, valid & (start + tap < src), other=0)
        value += pixel.to(tl.int32) * weight
    tl.store(output + idx, value >> 22, valid)


@lru_cache(maxsize=32)
def _device_weights(src: int, dst: int, device: torch.device) -> torch.Tensor:
    return _weights(src, dst).to(device)


def _resize_axis(image: torch.Tensor, axis: int, dst: int) -> torch.Tensor:
    src = image.shape[axis]
    if src == dst:
        return image
    table = _device_weights(src, dst, image.device)
    table.record_stream(torch.cuda.current_stream(image.device))
    shape = list(image.shape)
    shape[axis] = dst
    out = torch.empty(shape, device=image.device, dtype=torch.uint8)
    block = 256
    _axis_kernel[(triton.cdiv(out.numel(), block),)](
        image, table, out, out.numel(), src, dst, image.stride(axis), table.shape[1] - 1, block
    )
    return out


_UNIT_RGB = torch.arange(256, dtype=torch.float32, device="cpu") / 255


@lru_cache(maxsize=8)
def _unit_rgb(device: torch.device) -> torch.Tensor:
    return _UNIT_RGB.to(device)


@triton.jit(do_not_specialize=["count", "stride", "left", "top", "width", "height"])
def _letterbox_kernel(image, table, output, count, stride, left, top, width, height, BLOCK: tl.constexpr):
    """Pad and normalize HWC pixels in one pass. Horizontal offsets count bytes, including RGB channels."""
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = i % stride - left
    y = i // stride - top
    inside = (x >= 0) & (x < width) & (y >= 0) & (y < height)
    pixel = tl.load(image + y * width + x, inside, other=114)
    tl.store(output + i, tl.load(table + pixel.to(tl.int32)), i < count)


def prepare_rgb(image, size, device):
    """Return a channels-last batch and the same transform as data.letterbox."""
    (w, h), (nw, nh), (left, top), transform = letterbox_geometry(image.size, size)
    # Avoid excessive upload and intermediate storage for panoramas and large originals.
    # Pillow may also reverse the pass order for exceptionally tall images.
    if max(image.size) > 4096 or max(w, h) > 2048 or image.height > 100 * image.width:
        return None
    with torch.cuda.device(device):
        rgb = torch.tensor(np.asarray(image), device=device)
        resized = _resize_axis(_resize_axis(rgb, 1, nw), 0, nh)
        # Reuse the CPU's exact float32 division by 255, keyed by the actual CUDA device.
        table = _unit_rgb(rgb.device)
        table.record_stream(torch.cuda.current_stream(rgb.device))
        canvas = torch.empty((1, h, w, 3), dtype=torch.float32, device=device)
        block = 256
        _letterbox_kernel[(triton.cdiv(canvas.numel(), block),)](
            resized, table, canvas, canvas.numel(), w * 3, left * 3, top, nw * 3, nh, block
        )
        return canvas.permute(0, 3, 1, 2), transform


@triton.jit
def _sample_kernel(logits, crops, gx, gy, output, stats, height, width, threshold, BLOCK: tl.constexpr):
    """Sample each native-size crop directly into its slice of a packed mask buffer."""
    n = tl.program_id(0)
    left = tl.load(crops + 6 * n)
    top = tl.load(crops + 6 * n + 1)
    h = tl.load(crops + 6 * n + 2)
    w = tl.load(crops + 6 * n + 3)
    start = tl.load(crops + 6 * n + 4)
    if stats is not None:
        inside = 0.0
        total = 0.0
        area = 0.0
    for tile in range(tl.program_id(1), tl.cdiv(w * h, BLOCK), tl.num_programs(1)):
        pixel = tile * BLOCK + tl.arange(0, BLOCK)
        valid = pixel < w * h
        x = tl.load(gx + left + pixel % w, valid, other=0.0)
        y = tl.load(gy + top + pixel // w, valid, other=0.0)
        # Match grid_sample with border padding and align_corners=False, including
        # the order of fused operations for logits close to the mask threshold.
        u = tl.fma(x + 1.0, width.to(tl.float32), -1.0) * 0.5
        v = tl.fma(y + 1.0, height.to(tl.float32), -1.0) * 0.5
        u = tl.minimum(tl.maximum(u, 0.0), width - 1.0)
        v = tl.minimum(tl.maximum(v, 0.0), height - 1.0)
        x0, y0 = u.to(tl.int32), v.to(tl.int32)
        ptr = logits + (n * height + y0) * width + x0
        dx = tl.minimum(1, width - 1 - x0)
        dy = tl.minimum(1, height - 1 - y0) * width
        nw = (x0 + 1.0 - u) * (y0 + 1.0 - v)
        ne = (u - x0) * (y0 + 1.0 - v)
        sw = (x0 + 1.0 - u) * (v - y0)
        se = (u - x0) * (v - y0)
        z = tl.fma(tl.load(ptr + dx), ne, tl.load(ptr) * nw)
        z = tl.fma(tl.load(ptr + dy), sw, z)
        z = tl.fma(tl.load(ptr + dy + dx), se, z)
        mask = z > threshold
        tl.store(output + start + pixel, mask, valid)
        if stats is not None:
            p = tl.where(valid, tl.sigmoid(z), 0.0)
            inside += tl.sum(tl.where(mask, p, 0.0), 0)
            total += tl.sum(p, 0)
            area += tl.sum((mask & valid).to(tl.float32), 0)
    if stats is not None:
        dest = stats + 3 * (n * tl.num_programs(1) + tl.program_id(1))
        tl.store(dest, inside)
        tl.store(dest + 1, total)
        tl.store(dest + 2, area)


def sample_crops(logits, specs, gx, gy, output, threshold, stats):
    n, _, height, width = logits.shape
    with torch.cuda.device(logits.device):
        crops = torch.tensor(specs, device=logits.device, dtype=torch.int32)
        blocks = 128
        partial = logits.new_empty((n, blocks, 3)) if stats is not None else None
        _sample_kernel[(n, blocks)](
            logits.contiguous(), crops, gx, gy, output, partial, height, width, threshold, 256, enable_fp_fusion=False
        )
        if stats is not None:
            torch.sum(partial, dim=1, out=stats)

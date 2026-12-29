"""Shared prototype decoding and exact inverse letterbox mapping for instance masks."""

import math

import numpy as np
import torch
from torch.nn import functional as F

from .cpu_masks import RoiMask, _parse_input_hw


def crop_masks(masks, boxes, image_size):
    """Zero outside XYXY boxes. Works with arbitrary mask resolution."""
    h, w = masks.shape[-2:]
    ih, iw = image_size
    x = (torch.arange(w, device=masks.device, dtype=boxes.dtype) + 0.5) * iw / w
    y = (torch.arange(h, device=masks.device, dtype=boxes.dtype) + 0.5) * ih / h
    inside = (
        (x[None, None, :] >= boxes[:, 0, None, None])
        & (x[None, None, :] < boxes[:, 2, None, None])
        & (y[None, :, None] >= boxes[:, 1, None, None])
        & (y[None, :, None] < boxes[:, 3, None, None])
    )
    return masks * inside, inside


def mask_logits(coefficients, prototypes):
    return (coefficients.float() @ prototypes.float().flatten(1)).reshape(-1, *prototypes.shape[-2:])


def original_masks(coefficients, prototypes, boxes, transform, original_size, input_size, return_maskness=False):
    """Return bool [instances, original_height, original_width], threshold after resizing.

    With return_maskness=True also return, per instance, the mean probability over
    the pixels of its final mask (0 for an empty mask): a mask-quality estimate
    that the frozen scorer multiplies into the mask score.
    """
    width, height = original_size
    in_h, in_w = _parse_input_hw(input_size)
    if len(coefficients) == 0:
        empty = torch.zeros((0, height, width), device=prototypes.device, dtype=torch.bool)
        return (empty, torch.zeros(0, device=prototypes.device)) if return_maskness else empty
    logits = mask_logits(coefficients, prototypes)
    logits = F.interpolate(
        logits[None], size=(in_h, in_w), mode="bilinear", align_corners=False
    )[0]
    probabilities, _ = crop_masks(logits.sigmoid(), boxes, (in_h, in_w))
    sx, sy, left, top = [float(v) for v in transform]
    left, top = int(left), int(top)
    scaled_w, scaled_h = round(width * sx), round(height * sy)
    probabilities = probabilities[:, top : top + scaled_h, left : left + scaled_w]
    probabilities = F.interpolate(probabilities[None], size=(height, width), mode="bilinear", align_corners=False)[0]
    masks = probabilities > 0.5
    if not return_maskness:
        return masks
    return masks, (probabilities * masks).sum((1, 2)) / masks.sum((1, 2)).clamp(min=1)


def direct_original_masks(
    coefficients,
    prototypes,
    boxes,
    transform,
    original_size,
    input_size,
    *,
    threshold: float = 0.47,
    return_maskness: bool = False,
    jaccard_fn_beta: float = 0.0,
    maskness_power: float = 1.0,
):
    """Single-pass prototype upsampling to native resolution + native-pixel box crop.

    Bilinear interpolation commutes with the prototype linear combination, so upsampling
    the 32 prototype channels once per image via inverse-letterbox `grid_sample` avoids
    both the double bilinear low-pass filter (160 -> 640 -> native) and box-edge zero
    erosion from cropping before the second resize.
    """
    from .data import restore_boxes

    width, height = original_size
    in_h, in_w = _parse_input_hw(input_size)
    n = len(coefficients)
    if n == 0:
        empty = torch.zeros((0, height, width), device=prototypes.device, dtype=torch.bool)
        return (empty, torch.zeros(0, device=prototypes.device)) if return_maskness else empty

    dev = prototypes.device
    sx, sy, left, top = [float(v) for v in transform]
    xs_canvas = left + (torch.arange(width, device=dev, dtype=torch.float32) + 0.5) * sx
    ys_canvas = top + (torch.arange(height, device=dev, dtype=torch.float32) + 0.5) * sy
    gx = xs_canvas * (2.0 / float(in_w)) - 1.0
    gy = ys_canvas * (2.0 / float(in_h)) - 1.0
    grid_y, grid_x = torch.meshgrid(gy, gx, indexing="ij")
    grid = torch.stack((grid_x, grid_y), dim=-1).unsqueeze(0)
    proto_native = F.grid_sample(
        prototypes.float().unsqueeze(0), grid, mode="bilinear", padding_mode="border", align_corners=False
    )[0]

    nat_boxes = restore_boxes(boxes.float(), transform, original_size).to(dev)
    x_idx = torch.arange(width, device=dev, dtype=torch.float32) + 0.5
    y_idx = torch.arange(height, device=dev, dtype=torch.float32) + 0.5

    # Chunk instance matmul at 128 so standard <=125 post-NMS detections run in a single pass
    mask_chunks = []
    qual_chunks = []
    proto_flat = proto_native.flatten(1)
    coef_f = coefficients.float()
    cpu_inference = (
        dev.type == "cpu" and torch.is_inference_mode_enabled()
        and not torch.jit.is_tracing() and not torch.compiler.is_compiling()
    )
    for off in range(0, n, 128):
        c_sub = coef_f[off : off + 128]
        b_sub = nat_boxes[off : off + 128]
        probs = (c_sub @ proto_flat).reshape(len(c_sub), height, width)
        reuse = cpu_inference and probs.dtype == torch.float32
        if reuse:
            # Keep the matmul and reduction shapes. On CPU the two broadcast
            # crops avoid another full [detections, height, width] allocation.
            valid_x = (x_idx >= b_sub[:, 0:1]) & (x_idx < b_sub[:, 2:3])
            valid_y = (y_idx >= b_sub[:, 1:2]) & (y_idx < b_sub[:, 3:4])
            probs.sigmoid_().mul_(valid_x[:, None, :]).mul_(valid_y[:, :, None])
        else:
            probs = probs.sigmoid()
            inside = (
                (x_idx[None, None, :] >= b_sub[:, 0, None, None])
                & (x_idx[None, None, :] < b_sub[:, 2, None, None])
                & (y_idx[None, :, None] >= b_sub[:, 1, None, None])
                & (y_idx[None, :, None] < b_sub[:, 3, None, None])
            )
            probs = probs * inside
        m_sub = probs > threshold
        mask_chunks.append(m_sub)
        if return_maskness:
            if reuse:
                # Count the boolean mask directly instead of first expanding
                # each pixel to int64. The probabilities are now disposable.
                total = probs.sum((1, 2)) if jaccard_fn_beta != 0.0 else None
                inter = F.threshold(probs, threshold, 0.0, inplace=True).sum((1, 2))
                area = torch.from_numpy(np.count_nonzero(m_sub.numpy(), axis=(1, 2))).float()
                if total is not None:
                    area.add_(jaccard_fn_beta * (total - inter).clamp(min=0.0))
                q = inter / area.clamp(min=1.0)
                qual_chunks.append(q if maskness_power == 1.0 else q.pow(maskness_power))
            elif jaccard_fn_beta == 0.0 and maskness_power == 1.0:
                qual_chunks.append((probs * m_sub).sum((1, 2)) / m_sub.sum((1, 2)).clamp(min=1))
            else:
                inter = (probs * m_sub).sum((1, 2))
                area = m_sub.sum((1, 2)).float()
                fn_exp = (probs.sum((1, 2)) - inter).clamp(min=0.0)
                q = inter / (area + jaccard_fn_beta * fn_exp).clamp(min=1.0)
                if maskness_power != 1.0:
                    q = q.pow(maskness_power)
                qual_chunks.append(q)

    masks = mask_chunks[0] if len(mask_chunks) == 1 else torch.cat(mask_chunks, dim=0)
    if not return_maskness:
        return masks
    maskness = qual_chunks[0] if len(qual_chunks) == 1 else torch.cat(qual_chunks, dim=0)
    return masks, maskness


@torch.inference_mode()
def fast_roi_masks(
    coefficients: torch.Tensor,
    prototypes: torch.Tensor,
    boxes: torch.Tensor,
    transform: tuple[float, float, float, float],
    original_size: tuple[int, int],
    input_size: int | tuple[int, int],
    *,
    threshold: float = 0.47,
    native_boxes: np.ndarray | None = None,
    return_stats: bool = False,
) -> list[RoiMask] | tuple[list[RoiMask], torch.Tensor]:
    """Decode compact crops and optionally return foreground probability sum, total and area."""
    from .data import restore_boxes

    orig_w, orig_h = int(original_size[0]), int(original_size[1])
    in_h, in_w = _parse_input_hw(input_size)
    n = int(len(coefficients))
    if n == 0:
        return ([], prototypes.new_zeros((0, 3), dtype=torch.float32)) if return_stats else []

    dev = prototypes.device
    ph, pw = int(prototypes.shape[-2]), int(prototypes.shape[-1])
    logits_p = (coefficients.to(device=dev, dtype=torch.float32) @ prototypes.float().flatten(1)).reshape(n, 1, ph, pw)

    nat_boxes = native_boxes
    if nat_boxes is None:
        nat_boxes = restore_boxes(boxes.detach().cpu().float(), transform, (orig_w, orig_h)).numpy()
    sx, sy, left, top = [float(v) for v in transform]
    gx_all = (left + (torch.arange(orig_w, device=dev, dtype=torch.float32) + 0.5) * sx) * (2.0 / float(in_w)) - 1.0
    gy_all = (top + (torch.arange(orig_h, device=dev, dtype=torch.float32) + 0.5) * sy) * (2.0 / float(in_h)) - 1.0

    roi_specs: list[tuple[int, int, int, int, int, int]] = []
    total_area = 0
    for i in range(n):
        ix1 = max(0, min(orig_w, int(math.ceil(float(nat_boxes[i, 0]) - 0.5))))
        ix2 = max(0, min(orig_w, int(math.ceil(float(nat_boxes[i, 2]) - 0.5))))
        iy1 = max(0, min(orig_h, int(math.ceil(float(nat_boxes[i, 1]) - 0.5))))
        iy2 = max(0, min(orig_h, int(math.ceil(float(nat_boxes[i, 3]) - 0.5))))
        rw = max(0, ix2 - ix1)
        rh = max(0, iy2 - iy1)
        off = total_area
        total_area += rw * rh
        roi_specs.append((ix1, iy1, rh, rw, off, off + rw * rh))

    if total_area == 0:
        empty = [RoiMask(0, 0, np.zeros((0, 0), dtype=bool), (orig_w, orig_h)) for _ in range(n)]
        return (empty, logits_p.new_zeros((n, 3))) if return_stats else empty

    logit_thr = math.log(threshold / max(1e-6, 1.0 - threshold))
    flat_u8 = torch.empty((total_area,), device=dev, dtype=torch.uint8)
    stats = logits_p.new_zeros((n, 3)) if return_stats else None
    if not _try_cuda_crops(logits_p, roi_specs, gx_all, gy_all, flat_u8, logit_thr, stats):
        _torch_crops(logits_p, roi_specs, gx_all, gy_all, flat_u8, logit_thr, stats)

    slab_bool = flat_u8.cpu().numpy().view(bool)
    out: list[RoiMask] = []
    for ix1, iy1, rh, rw, off, end in roi_specs:
        if rh <= 0 or rw <= 0:
            out.append(RoiMask(0, 0, np.zeros((0, 0), dtype=bool), (orig_w, orig_h)))
        else:
            out.append(RoiMask(ix1, iy1, slab_bool[off:end].reshape(rh, rw), (orig_w, orig_h)))
    return (out, stats) if return_stats else out


_unavailable_devices: set[torch.device] = set()


def _try_cuda_crops(logits, specs, gx, gy, output, threshold, stats):
    dev = logits.device
    if dev.type != "cuda" or torch.version.hip or dev in _unavailable_devices:
        return False
    if max(output.numel(), logits.numel()) >= 2**31 or torch.cuda.get_device_capability(dev)[0] < 8:
        return False
    try:
        from ._cuda_image import sample_crops

        sample_crops(logits, specs, gx, gy, output, threshold, stats)
        return True
    except Exception:
        _unavailable_devices.add(dev)
        return False


def _torch_crops(logits_p, roi_specs, gx_all, gy_all, flat_u8, logit_thr, stats):
    dev = logits_p.device
    orig_w, orig_h = len(gx_all), len(gy_all)

    def store(i, samples):
        off, end = roi_specs[i][4:]
        mask = samples > logit_thr
        flat_u8[off:end] = mask.reshape(-1)
        if stats is not None:
            p = samples.sigmoid()
            stats[i] = torch.stack(((p * mask).sum(), p.sum(), mask.sum()))

    small_ids = [i for i, (_, _, rh, rw, _, _) in enumerate(roi_specs) if 0 < rh <= 224 and 0 < rw <= 224]
    large_ids = [i for i, (_, _, rh, rw, _, _) in enumerate(roi_specs) if rh > 224 or rw > 224]
    if len(small_ids) == 1:
        large_ids.append(small_ids[0])
        small_ids.clear()

    if small_ids:
        max_rh = max(roi_specs[i][2] for i in small_ids)
        max_rw = max(roi_specs[i][3] for i in small_ids)
        sx1_t = torch.tensor([roi_specs[i][0] for i in small_ids], device=dev, dtype=torch.long)
        sy1_t = torch.tensor([roi_specs[i][1] for i in small_ids], device=dev, dtype=torch.long)
        small_idx_t = torch.tensor(small_ids, device=dev, dtype=torch.long)
        x_idx = (sx1_t[:, None] + torch.arange(max_rw, device=dev, dtype=torch.long)[None, :]).clamp_(0, orig_w - 1)
        y_idx = (sy1_t[:, None] + torch.arange(max_rh, device=dev, dtype=torch.long)[None, :]).clamp_(0, orig_h - 1)
        grid_b = torch.stack(
            (
                gx_all[x_idx][:, None, :].expand(-1, max_rh, -1),
                gy_all[y_idx][:, :, None].expand(-1, -1, max_rw),
            ),
            dim=-1,
        )
        sampled_b = F.grid_sample(
            logits_p[small_idx_t], grid_b, mode="bilinear", padding_mode="border", align_corners=False
        )
        for k, i in enumerate(small_ids):
            rh, rw = roi_specs[i][2:4]
            store(i, sampled_b[k, 0, :rh, :rw])

    for i in large_ids:
        ix1, iy1, rh, rw, off, end = roi_specs[i]
        if rh <= 0 or rw <= 0:
            continue
        gx_sub = gx_all[ix1 : ix1 + rw]
        gy_sub = gy_all[iy1 : iy1 + rh]
        grid_y, grid_x = torch.meshgrid(gy_sub, gx_sub, indexing="ij")
        grid_i = torch.stack((grid_x, grid_y), dim=-1).unsqueeze(0)
        sampled = F.grid_sample(
            logits_p[i : i + 1],
            grid_i,
            mode="bilinear",
            padding_mode="border",
            align_corners=False,
        )
        store(i, sampled)

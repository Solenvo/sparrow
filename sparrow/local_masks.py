"""Conditional mask kernels shared by NumPy inference and differentiable training."""

import numpy as np

from .cpu_masks import _parse_input_hw, decode_roi_masks


def local_logits_numpy(controller, features, box, extent, input_size, hidden=8):
    x0, y0, x1, y1, pw, ph = extent
    channels = features.shape[0] + 2
    controller = np.asarray(controller, np.float32)
    if controller.size != channels * hidden + 2 * hidden + 1:
        raise ValueError("Conditional mask controller has incorrect size")
    width, height = np.maximum(box[2:] - box[:2], 1.)
    center = (box[:2] + box[2:]) * .5
    in_h, in_w = _parse_input_hw(input_size)
    xs = ((np.arange(x0, x1, dtype=np.float32) + .5) * in_w / pw - center[0]) / width
    ys = ((np.arange(y0, y1, dtype=np.float32) + .5) * in_h / ph - center[1]) / height
    coordinates = np.stack(np.broadcast_arrays(xs[None, :], ys[:, None]))
    inputs = np.concatenate((features, coordinates), axis=0)
    count = channels * hidden
    w1 = controller[:count].reshape(hidden, channels)
    b1 = controller[count:count + hidden]
    w2 = controller[count + hidden:count + 2 * hidden]
    activation = np.maximum(np.einsum("hc,cij->hij", w1, inputs) + b1[:, None, None], 0)
    return np.einsum("h,hij->ij", w2, activation) + controller[-1]


def decode_local_masks(controllers, features, boxes, transform, original_size, input_size, hidden=8):
    return decode_roi_masks(controllers, features, boxes, transform, original_size, input_size,
                            logit_function=lambda *args: local_logits_numpy(*args, hidden=hidden))


def expand_roi_boxes(boxes, pad_frac: float, size: int | tuple[int, int]):
    """Expand xyxy boxes symmetrically by ``pad_frac`` of (w, h) per side, clipped to ``[0, size]``."""
    import torch

    if pad_frac <= 0.0 or len(boxes) == 0:
        return boxes
    boxes_f = boxes.float()
    wh = (boxes_f[:, 2:] - boxes_f[:, :2]).clamp(min=1.0)
    pad = wh * float(pad_frac)
    in_h, in_w = _parse_input_hw(size)
    if in_h != in_w:
        limits = boxes_f.new_tensor([in_w, in_h, in_w, in_h])
        padded = torch.cat((boxes_f[:, :2] - pad, boxes_f[:, 2:] + pad), 1)
        return torch.minimum(padded.clamp_min(0), limits).to(dtype=boxes.dtype)
    x1y1 = (boxes_f[:, :2] - pad).clamp(min=0.0, max=float(in_w))
    x2y2 = (boxes_f[:, 2:] + pad).clamp(min=0.0, max=float(in_w))
    return torch.cat((x1y1, x2y2), dim=-1).to(dtype=boxes.dtype)


def sample_rois(features, boxes, size, resolution=48):
    """Aligned uniform samples in input-pixel boxes; features [N,C,H,W]."""
    import torch
    from torch.nn import functional as F

    if features.device.type == "cpu" and len(boxes) > 8:
        return torch.cat(
            [sample_rois(features[i : i + 8], boxes[i : i + 8], size, resolution) for i in range(0, len(boxes), 8)],
            dim=0,
        )

    axis = (torch.arange(resolution, device=boxes.device, dtype=torch.float32) + .5) / resolution
    xs = boxes[:, 0, None] + axis * (boxes[:, 2] - boxes[:, 0])[:, None]
    ys = boxes[:, 1, None] + axis * (boxes[:, 3] - boxes[:, 1])[:, None]
    grid = torch.stack((xs[:, None, :].expand(-1, resolution, -1),
                        ys[:, :, None].expand(-1, -1, resolution)), dim=-1) * (2 / size) - 1
    return F.grid_sample(features.float(), grid, align_corners=False, padding_mode="zeros")


def sample_instance_rois(features, image_indices, boxes, size, resolution=48):
    """Sample many boxes without duplicating their full image feature maps.

    One aligned sample per bin matches uniform pixel-center sampling, with border
    padding at the image edge. Training boxes must be clipped to the input image.
    """
    import torch
    from torchvision.ops import roi_align

    rois = torch.cat((image_indices[:, None].float(), boxes.float()), 1)
    return roi_align(features.float(), rois, output_size=resolution,
                     spatial_scale=features.shape[-1] / size, sampling_ratio=1, aligned=True)


def local_logits_torch(controllers, sampled_features, coordinates, hidden=8):
    """Batched per-instance two-layer MLP; coordinates [N,2,H,W]."""
    import torch

    inputs = torch.cat((sampled_features.float(), coordinates.float()), 1)
    n, channels, h, w = inputs.shape
    count = channels * hidden
    controllers = controllers.float()
    w1 = controllers[:, :count].reshape(n, hidden, channels)
    b1 = controllers[:, count:count + hidden, None]
    w2 = controllers[:, count + hidden:count + 2 * hidden, None]
    activation = (w1 @ inputs.flatten(2) + b1).relu()
    return ((activation * w2).sum(1) + controllers[:, -1, None]).reshape(n, h, w)


def roi_logits(controllers, features, image_indices, boxes, size, resolution=48, hidden=8):
    import torch

    sampled = sample_instance_rois(features, image_indices, boxes, size, resolution)
    axis = (torch.arange(resolution, device=boxes.device, dtype=torch.float32) + .5) / resolution - .5
    yy, xx = torch.meshgrid(axis, axis, indexing="ij")
    coordinates = torch.stack((xx, yy))[None].expand(len(boxes), -1, -1, -1)
    widths = (boxes[:, 2:] - boxes[:, :2]).clamp(min=0)
    coordinates = coordinates * (widths / widths.clamp(min=1))[:, :, None, None]
    return local_logits_torch(controllers, sampled, coordinates, hidden)

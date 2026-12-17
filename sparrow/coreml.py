"""Static Core ML exports for tensors and camera pixel buffers."""

from __future__ import annotations

import copy
import json
from pathlib import Path
import warnings

import numpy as np
import torch
from torch import nn

from .onnx_hyper_export import SparrowFlipOnnxModel, SparrowHyperOnnxModel, SparrowNpuOnnxModel
from .utils import write_json


class _EdgeAverage(nn.Module):
    """Make the denominator of partial attention pooling windows explicit."""

    def __init__(self, height: int, width: int, stride: int):
        super().__init__()
        self.pad = nn.ZeroPad2d((0, -width % stride, 0, -height % stride))
        self.pool = nn.AvgPool2d(stride, stride)
        coverage = self.pool(self.pad(torch.ones(1, 1, height, width)))
        self.register_buffer("correction", coverage.reciprocal(), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pool(self.pad(x)) * self.correction


def _static_pooling(wrapper: nn.Module, size: tuple[int, int]) -> None:
    # The attention maps at 416 are 26 and 13 pixels wide. Core ML can
    # include implicit right/bottom padding in ceil-mode pool denominators.
    # PyTorch averages only the valid pixels in each partial window.
    for level, block in enumerate(wrapper.backbone.context):
        h, w = (side // (16 << level) for side in size)
        k = block.kv_stride
        if k > 1 and (h % k or w % k):
            block.pool = _EdgeAverage(h, w, k)


class _CameraDense(SparrowNpuOnnxModel):
    def _dfl_distance(self, logits: torch.Tensor, h: int, w: int, *, fp32: bool) -> torch.Tensor:
        # Keep each side's bin distribution on the channel axis. Flattening
        # large feature maps into the width of a 4D softmax loses localization
        # on some Core ML runtimes, including at a 640-pixel square input.
        probs = logits.reshape(-1, self.reg_max, h, w).softmax(dim=1)
        distance = torch.nn.functional.conv2d(probs, self.dfl_conv.weight[:1])
        return distance.reshape(-1, 4, h, w)


def _output_rows(module: nn.Conv2d, rows: list[int] | slice) -> nn.Conv2d:
    """Select independent outputs of a 1x1 projection without introducing a runtime gather."""
    if module.groups != 1 or module.kernel_size != (1, 1):
        raise ValueError("Core ML class selection requires independent 1x1 head projections.")
    result = copy.deepcopy(module)
    result.weight = nn.Parameter(module.weight.detach()[rows].clone(), requires_grad=False)
    if module.bias is not None:
        result.bias = nn.Parameter(module.bias.detach()[rows].clone(), requires_grad=False)
    result.out_channels = result.weight.shape[0]
    return result


def _dense_detector(model: nn.Module, size: tuple[int, int], class_index: int | None) -> SparrowNpuOnnxModel:
    """Keep the original box math and the selected class logit at every pyramid location."""
    graph = _CameraDense(model, size=size, include_masks=False)
    for i in range(len(graph.cls_readout)):
        if class_index is not None:
            rows = [*range(graph.c_coef), graph.c_coef + class_index]
            graph.cls_readout[i] = _output_rows(graph.cls_readout[i], rows)
            graph.cr_cls[i] = _output_rows(graph.cr_cls[i], [class_index])
        # The dense path never consumes Vernier features or per-instance mask
        # coefficients. Shared prototypes still contribute to the box scores.
        graph.geo_readout[i] = _output_rows(graph.geo_readout[i], slice(0, graph.c_coef + 4 * graph.reg_max))
        graph.cr_bm_conv[i] = _output_rows(graph.cr_bm_conv[i], slice(graph.mask_dim, None))
    graph.mask_dim = 0
    if class_index is not None:
        graph.num_classes = 1
    return graph.eval()


def export_coreml(
    model: nn.Module,
    destination: Path,
    *,
    size: tuple[int, int],
    metadata: dict,
    image_input: bool,
    class_name: str | None,
    half: bool,
    dense: bool,
    flip: bool,
    vernier_per_level: int | tuple[int, int, int] | list[int] | None,
    solver_top_k: int | None,
) -> Path:
    """Convert on CPU. Keep the optional Apple dependency out of the import path."""
    if destination.suffix.lower() != ".mlpackage":
        raise ValueError("Core ML output must end in .mlpackage")
    masks = metadata["task"] == "segment"
    meta = dict(metadata)
    index = None
    if class_name is not None:
        if not dense or masks:
            raise ValueError("coreml_class requires npu=True and masks=False.")
        names = meta["class_names"]
        if names.count(class_name) != 1:
            raise ValueError(f"Expected a unique checkpoint class named {class_name!r}. Check model.names.")
        index = names.index(class_name)
        meta.update(num_classes=1, class_names=[class_name], category_ids=[meta["category_ids"][index]])
    try:
        import coremltools as ct
    except ImportError as exc:
        raise ImportError(
            "Core ML export requires coremltools. Install with pip install 'sparrow-vision[coreml]'."
        ) from exc

    if dense:
        if masks:
            wrapper = _CameraDense(model, size=size, include_masks=True)
        else:
            wrapper = _dense_detector(model, size, index)
        outputs = ["boxes", "scores"]
        meta.pop("max_det")
        meta["export_variant"] = "dense"
    elif flip:
        wrapper = SparrowFlipOnnxModel(model, size=size, max_detections=meta["max_det"], include_masks=masks)
        outputs = ["detections"]
    else:
        wrapper = SparrowHyperOnnxModel(
            model,
            size=size,
            max_detections=meta["max_det"],
            include_masks=masks,
            vernier_per_level=vernier_per_level,
            solver_top_k=solver_top_k,
        )
        outputs = ["detections"]
    if masks:
        outputs.extend(["coefficients", "prototypes"])

    _static_pooling(wrapper, size)
    shape = (1, 3, *size)
    if image_input:
        # The wrapper already applies the network's mean and standard deviation.
        # The only extra transform needed for 8-bit RGB is scaling to [0, 1].
        input_type = ct.ImageType(name="images", shape=shape, color_layout=ct.colorlayout.RGB, scale=1 / 255)
    else:
        input_type = ct.TensorType(name="images", shape=shape, dtype=np.float32)
    with warnings.catch_warnings(), torch.no_grad():
        warnings.filterwarnings("ignore", category=torch.jit.TracerWarning)
        traced = torch.jit.trace(wrapper.cpu().eval(), torch.zeros(shape), check_trace=False)
    mlmodel = ct.convert(
        traced,
        inputs=[input_type],
        outputs=[ct.TensorType(name=n, dtype=np.float32) for n in outputs],
        convert_to="mlprogram",
        minimum_deployment_target=ct.target.iOS16 if image_input else ct.target.iOS15,
        compute_precision=ct.precision.FLOAT16 if half else ct.precision.FLOAT32,
        skip_model_load=True,
    )
    meta.update(
        input_type="image" if image_input else "tensor",
        outputs=outputs,
        box_format="xyxy",
        box_units="input_pixels",
        nms_in_graph=False,
        preprocessing="letterbox",
        pad_value=114,
    )
    mlmodel.user_defined_metadata["sparrow"] = json.dumps(meta, separators=(",", ":"))
    mlmodel.input_description["images"] = (
        "RGB image. Letterbox with gray 114. Input scaling is built in."
        if image_input
        else "RGB Float32 NCHW in [0, 1]. Letterbox with gray 114."
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    mlmodel.save(str(destination))
    write_json(meta, destination.with_suffix(".metadata.json"))
    if not image_input:
        write_json(meta, destination.parent / "sparrow_metadata.json")
    return destination.resolve()

"""Keep the optional Core ML path testable on Linux and macOS."""

from copy import deepcopy
import json
from pathlib import Path

import pytest
import torch

from sparrow import Sparrow
from sparrow.coreml import _dense_detector, _EdgeAverage
from sparrow.onnx_hyper_export import SparrowNpuOnnxModel

WEIGHTS = Path(__file__).resolve().parents[1] / "weights" / "sparrow.pt"


@pytest.mark.parametrize("height,width,stride", [(26, 26, 4), (13, 13, 2), (18, 32, 4), (16, 9, 2)])
def test_partial_pooling_edges(height, width, stride):
    values = torch.randn(1, 32, height, width)
    reference = torch.nn.AvgPool2d(stride, stride, ceil_mode=True)
    torch.testing.assert_close(_EdgeAverage(height, width, stride)(values), reference(values))


@pytest.fixture(scope="module")
def model():
    return Sparrow(
        str(WEIGHTS) if WEIGHTS.is_file() else "sparrow",
        pretrained=WEIGHTS.is_file(),
        device="cpu",
        backend="pytorch",
    )


@pytest.mark.parametrize("channel", [0, 15, 79])
@torch.inference_mode()
def test_single_class_keeps_dense_boxes_and_scores(model, channel):
    base = model.engine.raw_deployed_cpu
    shape = (128, 224)
    x = torch.rand(1, 3, *shape, generator=torch.Generator().manual_seed(765))
    boxes, scores = SparrowNpuOnnxModel(base, size=shape, include_masks=False).eval()(x)
    if channel == 0:
        # The Core ML and ONNX wrappers share geometry code. Check it against the native head.
        native = deepcopy(base).eval()
        native.head.vernier = native.head.proto_solver = None
        raw = native(x)["one"]
        torch.testing.assert_close(boxes, raw["boxes"], atol=0.05, rtol=0)
        torch.testing.assert_close(scores, raw["logits"].sigmoid(), atol=1e-4, rtol=0)
    projected = _dense_detector(base, shape, channel)
    selected_boxes, selected_scores = projected(x)
    torch.testing.assert_close(selected_boxes, boxes, atol=1e-4, rtol=1e-5)
    torch.testing.assert_close(selected_scores, scores[..., channel : channel + 1], atol=1e-6, rtol=1e-5)


def test_invalid_options(model):
    with pytest.raises(ValueError, match="coreml_input"):
        model.export(format="coreml", coreml_input="bgra")
    with pytest.raises(ValueError, match="npu=True"):
        model.export(format="coreml", coreml_class="person")
    with pytest.raises(ValueError, match="fixed"):
        model.export(format="coreml", dynamic=True)
    with pytest.raises(ValueError, match="coreml_class"):
        model.export(format="onnx", coreml_class="person")
    with pytest.warns(UserWarning, match="skips"), pytest.raises(ValueError, match="unique"):
        model.export(format="coreml", npu=True, masks=False, coreml_class="missing")


def test_image_package(tmp_path, model):
    ct = pytest.importorskip("coremltools")
    with pytest.warns(UserWarning, match="skips"):
        path = model.export(
            format="coreml",
            coreml_input="image",
            coreml_class=model.names[0],
            imgsz=(288, 512),
            half=True,
            masks=False,
            npu=True,
            output=tmp_path / "Person.mlpackage",
        )
    spec = ct.utils.load_spec(str(path))
    image = spec.description.input[0].type.imageType
    assert (image.height, image.width, image.colorSpace) == (
        288,
        512,
        ct.proto.FeatureTypes_pb2.ImageFeatureType.RGB,
    )
    assert {v.name: list(v.type.multiArrayType.shape) for v in spec.description.output} == {
        "boxes": [1, 3024, 4],
        "scores": [1, 3024, 1],
    }
    meta = json.loads(spec.description.metadata.userDefined["sparrow"])
    assert meta == json.loads(path.with_suffix(".metadata.json").read_text())
    assert meta["class_names"] == [model.names[0]]
    assert meta["category_ids"] == [model.category_ids[0]]
    assert not meta["nms_in_graph"]
    for function in spec.mlProgram.functions.values():
        for block in function.block_specializations.values():
            assert not {"topk", "resample", "gather_along_axis"}.intersection(op.type for op in block.operations)


def test_refined_tensor_package(tmp_path, model):
    ct = pytest.importorskip("coremltools")
    path = model.export(format="coreml", imgsz=416, masks=True, output=tmp_path / "Refined.mlpackage")
    spec = ct.utils.load_spec(str(path))
    assert list(spec.description.input[0].type.multiArrayType.shape) == [1, 3, 416, 416]
    assert [v.name for v in spec.description.output] == ["detections", "coefficients", "prototypes"]
    assert (tmp_path / "sparrow_metadata.json").is_file()

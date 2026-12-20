"""Build the Android assets on a CPU and compare them with the PyTorch graphs."""

from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path
import shutil

import numpy as np
import onnx
import onnxruntime as ort
from PIL import Image
import torch

from sparrow import Sparrow
from sparrow.data import letterbox

ANDROID = Path(__file__).resolve().parents[1]
PHOTOS = ANDROID.parent / "docs" / "media"
SHAPES = {"Sparrow416": (416, 416), "PersonWide512": (288, 512)}


@torch.inference_mode()
def export(sp: Sparrow, name: str, dest: Path):
    size = SHAPES[name]
    person = name.startswith("Person")
    path = sp.export(
        format="onnx-npu", output=dest / f"{name}.onnx", imgsz=size,
        masks=not person, onnx_class="person" if person else None,
    )
    onnx.checker.check_model(str(path))
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    meta = session.get_modelmeta().custom_metadata_map
    labels = ["person"] if person else list(sp.names.values())
    if meta["export_variant"] != "npu-pure-conv" or json.loads(meta["class_names"]) != labels:
        raise ValueError(f"Unexpected model metadata for {name}")
    outputs = ["boxes", "scores"] if person else ["boxes", "scores", "coefficients", "prototypes"]
    if [v.name for v in session.get_outputs()] != outputs:
        raise ValueError(f"Unexpected outputs for {name}")
    # Compare with the native head. Reusing the exporting wrapper here hides geometry errors.
    reference = deepcopy(sp.engine.raw_deployed_cpu).eval()
    reference.head.vernier = None
    reference.head.proto_solver = None
    for scene in ("skate", "avenue", "nook", "sparrow"):
        with Image.open(PHOTOS / f"scene_{scene}_raw.jpg") as image:
            canvas, _ = letterbox(image.convert("RGB"), size)
        x = torch.from_numpy(np.array(canvas)).permute(2, 0, 1).float().unsqueeze(0) / 255
        data = session.run(None, {"images": x.numpy()})
        native = reference(x)
        dense = native["one"]
        tensors = [dense["boxes"], dense["logits"].sigmoid()]
        if not person:
            tensors.extend((dense["coefficients"], native["prototypes"]))
        for key, actual, expected in zip(outputs, data, tensors, strict=True):
            if person and key == "scores":
                expected = expected[..., :1]
            if actual.shape != tuple(expected.shape):
                raise ValueError(f"Unexpected {key} shape in {name}")
            if not np.isfinite(actual).all():
                raise ValueError(f"{scene} produced non-finite {key}")
            np.testing.assert_allclose(
                actual, expected.numpy(), atol={"boxes": 0.25, "scores": 0.0001, "coefficients": 0.001, "prototypes": 0.01}[key], rtol=0
            )
        peak = data[1][0].max(axis=0)
        if scene == "skate" and peak[0] < 0.5:
            raise ValueError("Missing the skater in the reference image")
        print(name, scene, {labels[i]: round(float(peak[i]), 3) for i in np.flatnonzero(peak >= 0.3)}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", default="sparrow")
    parser.add_argument("--output", type=Path, help="Override the Android Studio asset directories")
    parser.add_argument("--models", nargs="+", choices=list(SHAPES), default=list(SHAPES))
    args = parser.parse_args()
    sp = Sparrow(args.weights, backend="pytorch", device="cpu")
    if sp.names[0] != "person" or sp.category_ids[0] != 1 or len(sp.names) != 80:
        raise ValueError("Use the standard Sparrow COCO checkpoint")
    for name in args.models:
        # Ship just one model in the sample app. The second graph exercises the boxes-only API.
        source_set = "androidTestOnnx" if name.startswith("Person") else "main"
        dest = args.output or ANDROID / "app/src" / source_set / "assets"
        dest.mkdir(parents=True, exist_ok=True)
        export(sp, name, dest)
        if source_set == "main":
            shutil.copyfile(PHOTOS / "scene_skate_raw.jpg", dest / "skate.jpg")


if __name__ == "__main__":
    main()

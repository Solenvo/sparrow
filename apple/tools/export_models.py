"""Build the static camera models. On macOS, compare Core ML with the source graphs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from sparrow import Sparrow
from sparrow.data import letterbox
from sparrow.onnx_hyper_export import SparrowHyperOnnxModel, SparrowNpuOnnxModel

SCENES = Path(__file__).resolve().parents[2] / "docs" / "media"
SHAPES = {"416": (416, 416), "512": (512, 512), "640": (640, 640), "Wide512": (288, 512)}


def iou(boxes, box):
    overlap = np.maximum(0, np.minimum(boxes[:, 2:], box[2:]) - np.maximum(boxes[:, :2], box[:2])).prod(axis=1)
    areas = np.maximum(0, boxes[:, 2:] - boxes[:, :2]).prod(axis=1)
    return overlap / np.maximum(1e-6, areas + np.prod(box[2:] - box[:2]) - overlap)


def people(output):
    if not all(np.isfinite(v).all() for v in output.values()):
        raise ValueError("Non-finite model output")
    if "detections" in output:
        rows = output["detections"][0]
        rows = rows[rows[:, 5] == 0]
        return rows[:, :4], rows[:, 4]
    return output["boxes"][0], output["scores"][0, :, 0]


@torch.inference_mode()
def verify(model, path, shape, dense):
    import coremltools as ct

    # Compare against all 80 classes, independently of single-class projection.
    reference = (
        SparrowNpuOnnxModel(model, size=shape, include_masks=False)
        if dense
        else SparrowHyperOnnxModel(model, size=shape, include_masks=False, max_detections=640)
    )
    reference.eval()
    runtime = ct.models.MLModel(str(path), compute_units=ct.ComputeUnit.ALL)
    checks = {}
    for scene in ("skate", "avenue", "nook", "sparrow"):
        with Image.open(SCENES / f"scene_{scene}_raw.jpg") as photo:
            canvas, _ = letterbox(photo.convert("RGB"), shape)
        x = torch.from_numpy(np.array(canvas)).permute(2, 0, 1).float()[None] / 255
        raw = reference(x)
        ref = dict(boxes=raw[0].numpy(), scores=raw[1].numpy()) if dense else dict(detections=raw.numpy())
        expected, scores = people(ref)
        actual, probabilities = people(runtime.predict({"images": canvas}))
        peak = float(scores.max(initial=0))
        ml_peak = float(probabilities.max(initial=0))
        check = {"torch": peak, "coreml": ml_peak}

        if peak >= 0.25:
            # Ties can change anchor order with half precision.
            similar = actual[probabilities >= peak - 0.06]
            check["best_iou"] = float(iou(similar, expected[scores.argmax()]).max(initial=0))

        if dense:
            index = scores.argmax()
            check["leading_box"] = [expected[index].round(2).tolist(), actual[index].round(2).tolist()]
            check["p99_pixel_error"] = float(np.quantile(np.abs(expected - actual), 0.99))
            error = np.abs(probabilities - scores)
            check["mean_score_error"] = float(error.mean())
            check["p99_score_error"] = float(np.quantile(error, 0.99))
            check["max_score_error"] = float(error.max())
            check["largest_change"] = [
                int(error.argmax()),
                float(scores[error.argmax()]),
                float(probabilities[error.argmax()]),
            ]
        checks[scene] = check
        print(path.stem, scene, check, flush=True)
    return checks


def check_results(results):
    failures = []
    for model, scenes in results.items():
        for scene, check in scenes.items():
            if (
                abs(check["torch"] - check["coreml"]) > 0.06
                or check.get("best_iou", 1) < 0.90
                or (scene == "skate" and "best_iou" not in check)
                or check.get("max_score_error", 0) > 0.08
            ):
                failures.append(f"{model} on {scene}")
    if failures:
        raise ValueError("Check parity.json for " + ", ".join(failures))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", default="sparrow")
    parser.add_argument("--output", type=Path, default=Path("apple/Models"))
    parser.add_argument("--verify", action="store_true", help="Run the exported models on macOS")
    parser.add_argument("--shapes", choices=list(SHAPES), nargs="+", default=list(SHAPES))
    parser.add_argument("--fp32", action="store_true", help="Export reference graphs with float32 compute")
    args = parser.parse_args()
    sp = Sparrow(args.weights, backend="pytorch", device="cpu")
    if sp.names[0] != "person" or sp.category_ids[0] != 1:
        raise ValueError("The camera demo requires the COCO checkpoint.")
    results = {}
    for dense in (True, False):
        for suffix in args.shapes:
            shape = SHAPES[suffix]
            name = ("Person" if dense else "Refined") + suffix
            print(f"Exporting {name}", flush=True)
            package = sp.export(
                format="coreml",
                output=args.output / f"{name}.mlpackage",
                imgsz=shape,
                half=not args.fp32,
                masks=False,
                coreml_input="image",
                npu=dense,
                coreml_class="person" if dense else None,
            )
            if args.verify:
                results[name] = verify(sp.engine.raw_deployed_cpu, package, shape, dense)
                (args.output / "parity.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    check_results(results)


if __name__ == "__main__":
    main()

"""Evaluate person boxes on COCO with PyTorch FP32 or converted Core ML image models."""

from __future__ import annotations

import argparse
import copy
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from torchvision.ops import nms

from sparrow import Sparrow
from sparrow.coreml import _dense_detector
from sparrow.data import letterbox
from sparrow.onnx_hyper_export import SparrowHyperOnnxModel


def measure(coco, samples, records, threshold):
    """Use COCO's own crowd and area handling for recall at a fixed confidence."""
    results = coco.loadRes(copy.deepcopy(records))
    scoring = COCOeval(coco, results, "bbox")
    scoring.params.catIds = [1]
    scoring.params.imgIds = [image["id"] for image in samples]
    scoring.evaluate()
    scoring.accumulate()
    scoring.summarize()
    output = dict(
        zip(
            ("ap", "ap50", "ap75", "ap_small", "ap_medium", "ap_large"),
            (round(float(x) * 100, 2) for x in scoring.stats[:6]),
        )
    )
    for label, area in zip(scoring.params.areaRngLbl, scoring.params.areaRng):
        matched = actual = false = 0
        for row in scoring.evalImgs:
            if row is None or row["aRng"] != area:
                continue
            actual += int((row["gtIgnore"] == 0).sum())
            selected = (np.asarray(row["dtScores"]) >= threshold) & ~row["dtIgnore"][0]
            matched += int((selected & (row["dtMatches"][0] > 0)).sum())
            false += int((selected & (row["dtMatches"][0] == 0)).sum())
        output[f"recall50_{label}"] = round(100 * matched / max(actual, 1), 2)
        if label == "all":
            output["precision50"] = round(100 * matched / max(matched + false, 1), 2)
            output["false_positives"] = false
            output["people"] = actual
    return output


def decode(boxes, scores, transform, image):
    # The Swift camera decoder uses the same class filter, clipping, IoU and cap.
    rows = np.flatnonzero(scores >= 0.001)
    rows = rows[np.argsort(-scores[rows], kind="stable")[:640]]
    boxes = boxes[rows].copy()
    boxes[:, ::2] = ((boxes[:, ::2] - transform[2]) / transform[0]).clip(0, image["width"])
    boxes[:, 1::2] = ((boxes[:, 1::2] - transform[3]) / transform[1]).clip(0, image["height"])
    valid = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
    boxes, scores = boxes[valid], scores[rows[valid]]
    keep = nms(torch.from_numpy(boxes), torch.from_numpy(scores), 0.65)[:100].numpy()
    boxes[:, 2:] -= boxes[:, :2]
    return [
        dict(image_id=image["id"], category_id=1, score=float(scores[i]), bbox=boxes[i].tolist()) for i in keep
    ]


@torch.inference_mode()
def evaluate(model, samples, args, name, size, refined):
    def load(image):
        with Image.open(args.images / image["file_name"]) as photo:
            canvas, transform = letterbox(photo.convert("RGB"), size)
        return canvas, transform

    records = []
    if args.packages:
        import coremltools as ct

        runtime = ct.models.MLModel(str(args.packages / f"{name}.mlpackage"))
        for image in samples:
            canvas, transform = load(image)
            result = runtime.predict({"images": canvas})
            if refined:
                y = result["detections"][0]
                boxes, scores = y[:, :4], y[:, 4] * (y[:, 5] == 0)
            else:
                boxes, scores = result["boxes"][0], result["scores"][0, :, 0]
            if not np.isfinite(boxes).all() or not np.isfinite(scores).all():
                raise ValueError(f"{name} returned a non-finite value on {image['file_name']}")
            records.extend(decode(boxes, scores, transform, image))
        return records

    graph = (
        SparrowHyperOnnxModel(model, size=size, max_detections=640, include_masks=False)
        if refined
        else _dense_detector(model, size, 0)
    )
    graph.eval().to(args.device)
    with ThreadPoolExecutor(max_workers=8) as pool:
        for i in range(0, len(samples), args.batch):
            batch = samples[i : i + args.batch]
            pixels, transforms = zip(*pool.map(load, batch))
            x = torch.from_numpy(np.stack(pixels)).to(args.device).permute(0, 3, 1, 2).float().div_(255)
            if refined:
                y = graph(x)
                boxes, scores = y[..., :4], y[..., 4] * (y[..., 5] == 0)
            else:
                boxes, probs = graph(x)
                scores = probs[..., 0]
            for image, box, score, transform in zip(batch, boxes.cpu().numpy(), scores.cpu().numpy(), transforms):
                records.extend(decode(box, score, transform, image))
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--weights", default="sparrow")
    parser.add_argument("--packages", type=Path, help="Run the exported packages on macOS instead of PyTorch")
    parser.add_argument("--sports", action="store_true", help="Restrict evaluation to the sports equipment subset")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--confidence", type=float, default=0.45)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", type=Path, default=Path("people.json"))
    args = parser.parse_args()
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    coco = COCO(str(args.annotations))
    samples = list(coco.imgs.values())
    if args.sports:
        categories = coco.getCatIds(
            catNms=["sports ball", "baseball bat", "baseball glove", "tennis racket", "frisbee"]
        )
        subset = {
            ann["image_id"]
            for ann in coco.anns.values()
            if ann["category_id"] in categories and not ann["iscrowd"]
        }
        samples = [img for img in samples if img["id"] in subset]
    model = None
    if not args.packages:
        sp = Sparrow(args.weights, device="cpu", backend="pytorch")
        if sp.names[0] != "person" or sp.category_ids[0] != 1:
            raise ValueError("This benchmark requires the COCO checkpoint.")
        model = sp.engine.raw_deployed_cpu
    results = {
        "runtime": "Core ML" if args.packages else "PyTorch FP32",
        "images": len(samples),
        "sports": args.sports,
        "confidence": args.confidence,
        "models": {},
    }
    for size in [(416, 416), (512, 512), (640, 640), (288, 512)]:
        for refined in [False, True]:
            name = ("Refined" if refined else "Person") + (str(size[0]) if size[0] == size[1] else "Wide512")
            print("Scoring", name, flush=True)
            records = evaluate(copy.deepcopy(model), samples, args, name, size, refined)
            metrics = measure(coco, samples, records, args.confidence)
            results["models"][name] = metrics
            print(name, metrics, flush=True)
            args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

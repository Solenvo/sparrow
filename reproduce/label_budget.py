"""One class, four annotation budgets. Run each size in a fresh process for peak memory."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import time
from zipfile import ZipFile

import numpy as np
import torch

from sparrow import Sparrow


def prepare(archive, root, count):
    """Use the original test split once. All training subsets share a deterministic order."""
    with ZipFile(archive) as z:
        prefix = next(
            name[: -len("data/train_labels.csv")]
            for name in z.namelist()
            if name.endswith("/data/train_labels.csv")
        )
        seen = set()
        for split in ("test", "train"):
            rows = {}
            with z.open(f"{prefix}data/{split}_labels.csv") as f:
                for r in csv.DictReader(io.TextIOWrapper(f)):
                    name = r["filename"]
                    if name != Path(name).name or r["class"] != "raccoon":
                        raise ValueError("Unexpected dataset entry")
                    w, h = int(r["width"]), int(r["height"])
                    x1, y1, x2, y2 = [int(r[k]) for k in ("xmin", "ymin", "xmax", "ymax")]
                    rows.setdefault(name, []).append(
                        f"0 {(x1 + x2) / (2 * w)} {(y1 + y2) / (2 * h)} {(x2 - x1) / w} {(y2 - y1) / h}"
                    )
            folder = root / split
            names = sorted(rows, key=lambda n: hashlib.sha256(n.encode()).digest())
            if split == "train":
                names = names[:count]
            for part in ("images", "labels"):
                (folder / part).mkdir(parents=True, exist_ok=True)
            for name in names:
                data = z.read(f"{prefix}images/{name}")
                key = hashlib.sha256(data).digest()
                if split == "train" and key in seen:
                    raise ValueError(f"{name} duplicates a test photo")
                if split == "test":
                    seen.add(key)
                (folder / "images" / name).write_bytes(data)
                (folder / "labels" / Path(name).with_suffix(".txt")).write_text("\n".join(rows[name]) + "\n")
            if len(names) != (40 if split == "test" else count):
                raise ValueError("Expected the original raccoon dataset splits")
    yaml = root / "data.yaml"
    yaml.write_text("train: train/images\ntest: test/images\nnames: [raccoon]\n")
    return yaml


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("count", type=int, choices=(10, 25, 50, 100))
    parser.add_argument("--weights", default="sparrow")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path, default=Path("runs/labels"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    root = args.output.resolve() / f"{args.count}-{args.seed}"
    root.mkdir(exist_ok=False, parents=True)
    data = prepare(args.archive, root, args.count)
    model = Sparrow(args.weights, device=args.device, quiet=True)
    if model.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(model.device)
    start = time.perf_counter()
    # Hold the update budget fixed and omit validation so selection never sees test labels.
    summary = model.train(
        data=data,
        task="detect",
        output_dir=root / "fit",
        imgsz=192,
        batch=5,
        epochs=1000 // args.count,
        warmup_epochs=50 / args.count,
        close_mosaic=0,
        lr=0.0005,
        mosaic=0,
        seed=args.seed,
        workers=0,
        amp=False,
        quiet=True,
    )
    metrics = dict(images=args.count, seed=args.seed, seconds=round(time.perf_counter() - start, 2))
    if model.device.type == "cuda":
        metrics["peak_cuda_mib"] = round(torch.cuda.max_memory_allocated(model.device) / 2**20, 1)
    if Path("/proc/self/status").exists():
        line = next(s for s in Path("/proc/self/status").read_text().splitlines() if s.startswith("VmHWM:"))
        metrics["peak_process_mib"] = round(int(line.split()[1]) / 1024, 1)
    # Keep the fixed-threshold counts on the same reference backend as AP.
    model = Sparrow(summary["last_pt"], device=args.device, backend="pytorch", quiet=True)
    result = model.val(data=data, split="test", imgsz=192, protocol="coco", quiet=True, output=root / "test.json")
    metrics["box_ap"] = float(result["mAP50_95"])
    tp = fp = fn = 0
    for path in sorted((root / "test/images").glob("*.jpg")):
        prediction = model(path, imgsz=192, rect=False, conf=0.25, iou=0.50)[0]
        h, w = prediction.orig_shape
        labels = np.loadtxt(root / "test/labels" / path.with_suffix(".txt").name, ndmin=2)
        xy, wh = labels[:, 1:3], labels[:, 3:5]
        boxes = np.hstack([xy - wh / 2, xy + wh / 2]) * [w, h, w, h]
        matched = np.zeros(len(boxes), dtype=bool)
        for b in prediction.boxes.xyxy[np.argsort(-prediction.boxes.conf)]:
            overlap = np.maximum(0, np.minimum(b[2:], boxes[:, 2:]) - np.maximum(b[:2], boxes[:, :2])).prod(1)
            union = (b[2:] - b[:2]).prod() + (boxes[:, 2:] - boxes[:, :2]).prod(1) - overlap
            iou = np.where(matched, 0, overlap / np.maximum(union, 1e-8))
            if iou.max() >= 0.5:
                matched[iou.argmax()] = True
                tp += 1
            else:
                fp += 1
        fn += int((~matched).sum())
    metrics.update(tp=tp, fp=fp, missed=fn)
    (root / "summary.json").write_text(json.dumps(metrics, indent=2))
    print(metrics)


if __name__ == "__main__":
    main()

"""Time decoded RGB photos through the installed Sparrow package, one at a time."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image, __version__ as pillow_version
import torch

import sparrow


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sources = parser.add_mutually_exclusive_group()
    sources.add_argument("--photos", nargs="+", type=Path, help="Defaults to the three demo photographs")
    sources.add_argument("--coco", type=Path, help="val2017 directory for the 64 archived timing inputs")
    parser.add_argument("--model", default="sparrow")
    parser.add_argument("--backend", default="auto")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--repeats", type=int, default=10, help="Timed passes over all images")
    parser.add_argument("--dense", action="store_true", help="Include reading full-size masks on the CPU")
    args = parser.parse_args()
    paths = args.photos or sorted((ROOT / "demo/examples").glob("*.jpg"))
    if args.coco:
        record = json.loads((ROOT / "runs/rtx4090_cuda_validation.json").read_text())
        paths = [args.coco / name for name in record["latency"]["image_files"]]
    if not paths or args.repeats < 1:
        parser.error("Provide at least one photo and a positive repeat count")

    photos = []
    for path in paths:
        with Image.open(path) as im:
            photos.append(im.convert("RGB"))
    model = sparrow.Sparrow(args.model, device=args.device, backend=args.backend, quiet=True)
    device = model.engine.device

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elif device.type == "mps":
            torch.mps.synchronize()

    def predict(photo):
        prediction = model(photo)[0]
        if args.dense and prediction.masks is not None:
            _ = prediction.masks.data
        return len(prediction)

    # Warm every shape and pay any compilation cost before measuring steady state.
    counts = [predict(photo) for photo in photos]
    for i in range(10):
        predict(photos[i % len(photos)])
    times = np.empty((args.repeats, len(photos)))
    for row in times:
        for i, photo in enumerate(photos):
            sync()
            start = perf_counter()
            count = predict(photo)
            sync()
            row[i] = (perf_counter() - start) * 1000
            if count != counts[i]:
                raise RuntimeError(f"Detection count changed on {paths[i].name}")

    print(json.dumps({
        "sparrow": sparrow.__version__, "torch": torch.__version__, "pillow": pillow_version,
        "threads": torch.get_num_threads(), "repeats": args.repeats,
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
        "model": Path(args.model).name, "backend": model.engine.active_tier,
        "fallback_reason": model.info()["fallback_reason"],
        "dense": args.dense, "calls": times.size, "median_ms": float(np.median(times)),
        "p95_ms": float(np.percentile(times, 95)),
        "photos": [
            {"file": p.name, "size": photo.size, "objects": n, "median_ms": float(np.median(times[:, i]))}
            for i, (p, photo, n) in enumerate(zip(paths, photos, counts))
        ],
    }, indent=2))


if __name__ == "__main__":
    main()

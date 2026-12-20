"""Measure Sparrow on the target device. Requires only Pillow, NumPy and ONNX Runtime."""

import argparse
import hashlib
import json
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps

from onnx_standalone import StandaloneSparrowOnnx


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--photo", type=Path, required=True)
    parser.add_argument("--provider", default="CPUExecutionProvider", help="Exact ONNX Runtime provider")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--runs", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--masks", action="store_true")
    parser.add_argument("--conf", type=float)
    parser.add_argument("--power-mode", help="Optional device power profile, e.g. 15W")
    args = parser.parse_args()
    if args.runs < 1 or args.warmup < 0 or args.threads < 1:
        parser.error("Use positive runs and threads and nonnegative warmup")
    if args.provider not in ort.get_available_providers():
        parser.error(f"Available providers: {ort.get_available_providers()}")
    if args.conf is not None and not 0 <= args.conf <= 1:
        parser.error("Confidence must be in [0, 1]")
    with Image.open(args.photo) as im:
        photo = ImageOps.exif_transpose(im).convert("RGB")
    board = Path("/proc/device-tree/model")
    start = perf_counter()
    model = StandaloneSparrowOnnx(args.model, providers=[args.provider], threads=args.threads)
    init_ms = (perf_counter() - start) * 1000
    providers = model.session.get_providers()
    if not providers or providers[0] != args.provider:
        parser.error(f"Provider changed during initialization: {providers}")
    if args.masks and model.task != "segment":
        parser.error("This model has no masks")
    times, forward, counts = [], [], []
    for i in range(-args.warmup - 1, args.runs):
        start = perf_counter()
        out = model(photo, conf=args.conf, masks=args.masks)
        ms = (perf_counter() - start) * 1000
        if out["provider"] != args.provider:
            raise RuntimeError("Provider changed during inference")
        if i == -args.warmup - 1:
            cold_ms = ms
        if i >= 0:
            times.append(ms)
            forward.append(out["infer_ms"])
            counts.append(len(out["boxes"]))

    def stats(values):
        return {f"p{p}": round(float(np.percentile(values, p)), 2) for p in (50, 95)}

    report = dict(
        board=board.read_text().strip("\0\n") if board.exists() else None,
        os=platform.system(),
        machine=platform.machine(),
        power_mode=args.power_mode,
        onnxruntime=ort.__version__,
        providers=providers,
        threads=args.threads,
        model_bytes=args.model.stat().st_size,
        model_sha256=hashlib.sha256(args.model.read_bytes()).hexdigest(),
        input_wh=[model.in_w, model.in_h],
        input_type=model.session.get_inputs()[0].type,
        photo_wh=list(photo.size),
        masks=args.masks,
        confidence=model.predict_conf if args.conf is None else args.conf,
        nms_iou=0.50,
        warmup=args.warmup,
        runs=args.runs,
        init_ms=round(init_ms, 2),
        first_prediction_ms=round(cold_ms, 2),
        prediction_ms=stats(times),
        forward_ms=stats(forward),
        count_range=[min(counts), max(counts)],
    )
    if Path("/proc/self/status").is_file():
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmHWM:"):
                report["peak_process_mib"] = round(int(line.split()[1]) / 1024, 1)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

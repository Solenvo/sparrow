#!/usr/bin/env python3
"""Zone Occupancy, Dwell-Time & Directional Line-Crossing Counter for Sparrow (`Apache-2.0`).

Counts objects (e.g. people, vehicles, packages) inside a 2D polygon region and/or crossing a
directional gate line across `.mp4` videos, live webcams (`--source 0`), RTSP streams, or images.

Examples:
    # 1. Count people inside a polygon zone AND crossing an entrance line on a video:
    python examples/zone_and_line_counting.py \
        --source traffic.mp4 \
        --classes person,car \
        --zone "120,240;1160,240;1220,700;60,700" \
        --line "100,480;1180,480" \
        --output runs/counting/annotated.mp4 \
        --csv runs/counting/counts.csv

    # 2. Live webcam footfall counter (auto-places a center horizontal gate line if --line/--zone omitted):
    python examples/zone_and_line_counting.py --source 0 --classes person --max-frames 300
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
if (_REPO_ROOT / "sparrow" / "__init__.py").is_file() and str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from sparrow import LineCounter, PolygonZone, Sparrow
from sparrow.video import VideoWriterHandle, is_video_or_stream_source


def _parse_points(spec: str) -> list[tuple[float, float]]:
    pts: list[tuple[float, float]] = []
    for tok in spec.replace("|", ";").split(";"):
        tok = tok.strip()
        if not tok:
            continue
        xy = [float(v.strip()) for v in tok.split(",")]
        if len(xy) != 2:
            raise ValueError(f"Expected 'x,y' point in '{spec}', got '{tok}'")
        pts.append((xy[0], xy[1]))
    return pts


def run_counting(
    source: str | Path | int,
    *,
    model_name: str = "sparrow",
    pretrained: bool = True,
    classes: list[str] | None = None,
    zone_pts: list[tuple[float, float]] | None = None,
    line_pts: list[tuple[float, float]] | tuple[tuple[float, float], tuple[float, float]] | None = None,
    conf: float | None = None,
    imgsz: int = 640,
    device: str = "auto",
    backend: str = "auto",
    max_frames: int | None = None,
    output_path: str | Path | None = None,
    csv_path: str | Path | None = None,
    fps_fallback: float = 30.0,
) -> dict[str, Any]:
    model = Sparrow(model_name, pretrained=pretrained, device=device, backend=backend, quiet=True)
    zone: PolygonZone | None = PolygonZone(zone_pts, classes=classes, name="Zone") if zone_pts else None
    gate: LineCounter | None = LineCounter(line_pts[0], line_pts[1], classes=classes, name="Gate") if line_pts else None

    use_video = is_video_or_stream_source(source)
    stream_iter = (
        model.track(source, conf=conf, imgsz=imgsz, classes=classes, stream=True, max_frames=max_frames, quiet=True)
        if use_video
        else model.predict(source, conf=conf, imgsz=imgsz, classes=classes, stream=True, quiet=True)
    )

    writer: VideoWriterHandle | None = None
    out_p = Path(output_path) if output_path else None
    csv_p = Path(csv_path) if csv_path else None
    if csv_p is not None:
        csv_p.parent.mkdir(parents=True, exist_ok=True)
    csv_f = csv_p.open("w", newline="", encoding="utf-8") if csv_p is not None else None
    csv_w = csv.writer(csv_f) if csv_f is not None else None
    if csv_w is not None:
        csv_w.writerow(["frame", "total_detections", "zone_count", "zone_unique", "line_in", "line_out", "crossed_in_ids", "crossed_out_ids"])

    n_frames = 0
    try:
        for idx, res in enumerate(stream_iter, start=1):
            n_frames = idx
            h, w = res.orig_shape
            # If neither --zone nor --line was supplied, auto-create a central horizontal gate line on frame 1
            if zone is None and gate is None:
                gate = LineCounter((0.08 * w, 0.55 * h), (0.92 * w, 0.55 * h), classes=classes, name="Gate")

            if zone is not None:
                zone.trigger(res)
            in_ids, out_ids = gate.trigger(res) if gate is not None else ([], [])

            if csv_w is not None:
                csv_w.writerow(
                    [
                        idx,
                        len(res),
                        zone.current_count if zone else 0,
                        zone.total_unique_count if zone else 0,
                        gate.in_count if gate else 0,
                        gate.out_count if gate else 0,
                        "|".join(map(str, in_ids)),
                        "|".join(map(str, out_ids)),
                    ]
                )

            if out_p is not None:
                frame_bgr = res.plot_bgr()
                if zone is not None:
                    frame_bgr = zone.annotate_bgr(frame_bgr)
                if gate is not None:
                    frame_bgr = gate.annotate_bgr(frame_bgr)
                if use_video:
                    if writer is None:
                        out_p.parent.mkdir(parents=True, exist_ok=True)
                        writer = VideoWriterHandle(out_p, fps_fallback, w, h)
                    writer.write_bgr(frame_bgr)
                else:
                    out_p.parent.mkdir(parents=True, exist_ok=True)
                    dest_img = out_p if out_p.suffix.lower() in (".jpg", ".jpeg", ".png") else (out_p / f"counted_{idx:04d}.jpg")
                    from PIL import Image

                    Image.fromarray(frame_bgr[:, :, ::-1]).save(dest_img)
    finally:
        if writer is not None:
            writer.close()
        if csv_f is not None:
            csv_f.close()

    dwell_s = zone.dwell_seconds(fps_fallback) if zone is not None else {}
    summary: dict[str, Any] = {
        "frames_processed": n_frames,
        "zone": (
            {
                "last_count": zone.current_count,
                "peak_count": zone.peak_count,
                "unique_tracked_ids": zone.total_unique_count,
                "per_class_last": zone.per_class_counts,
                "mean_dwell_seconds": round(sum(dwell_s.values()) / max(1, len(dwell_s)), 2) if dwell_s else 0.0,
            }
            if zone is not None
            else None
        ),
        "line": (
            {
                "in_count": gate.in_count,
                "out_count": gate.out_count,
                "net_count": gate.net_count,
                "per_class_in": dict(gate.per_class_in),
                "per_class_out": dict(gate.per_class_out),
            }
            if gate is not None
            else None
        ),
        "output": str(out_p) if out_p else None,
        "csv": str(csv_p) if csv_p else None,
    }
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Sparrow Zone Occupancy & Line-Crossing Counter")
    ap.add_argument("--source", required=True, help="Video file, webcam index ('0'), RTSP URL, or image/folder")
    ap.add_argument("--model", default="sparrow", help="Sparrow preset or checkpoint/ONNX path")
    ap.add_argument("--classes", default=None, help="Optional comma-separated classes, e.g. 'person,car'")
    ap.add_argument("--zone", default=None, help="Semicolon-separated polygon 'x1,y1;x2,y2;x3,y3;...'")
    ap.add_argument("--line", default=None, help="Two semicolon-separated gate points 'x1,y1;x2,y2'")
    ap.add_argument("--conf", type=float, default=None)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--backend", default="auto")
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--output", default=None, help="Optional output .mp4 or .jpg path")
    ap.add_argument("--csv", default=None, help="Optional per-frame CSV output path")
    args = ap.parse_args(argv)

    src_val: str | int = int(args.source) if str(args.source).strip().isdigit() else args.source
    cls_list = [c.strip() for c in args.classes.split(",") if c.strip()] if args.classes else None
    zone_pts = _parse_points(args.zone) if args.zone else None
    line_pts = _parse_points(args.line) if args.line else None
    if line_pts is not None and len(line_pts) != 2:
        raise ValueError("--line must specify exactly 2 points: 'x1,y1;x2,y2'")

    summary = run_counting(
        src_val,
        model_name=args.model,
        classes=cls_list,
        zone_pts=zone_pts,
        line_pts=line_pts,
        conf=args.conf,
        imgsz=args.imgsz,
        device=args.device,
        backend=args.backend,
        max_frames=args.max_frames,
        output_path=args.output,
        csv_path=args.csv,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

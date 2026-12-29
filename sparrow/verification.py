"""Local comparison of a Sparrow model and its ONNX export on the same RGB images."""

from __future__ import annotations

import base64
from collections import Counter
from html import escape
import io
import json
from pathlib import Path
from string import Template
from time import perf_counter

import numpy as np
from PIL import Image, ImageOps

from .api import Sparrow


def _pairs(a, b):
    """Match one-to-one at box IoU >= 0.5. Reserve same-class pairs before class changes."""
    x, y = a.boxes.xyxy[:, None, :], b.boxes.xyxy[None, :, :]
    intersection = np.maximum(0, np.minimum(x[..., 2:], y[..., 2:]) - np.maximum(x[..., :2], y[..., :2])).prod(-1)
    union = (x[..., 2:] - x[..., :2]).prod(-1) + (y[..., 2:] - y[..., :2]).prod(-1) - intersection
    iou = intersection / np.maximum(union, 1e-8)
    candidates = []
    for i, j in zip(*np.where(iou >= 0.5)):
        changed = a.names[int(a.boxes.cls[i])] != b.names[int(b.boxes.cls[j])]
        candidates.append((changed, -float(iou[i, j]), int(i), int(j)))
    left, right = set(range(len(a))), set(range(len(b)))
    for changed, neg_iou, i, j in sorted(candidates):
        if i in left and j in right:
            left.remove(i)
            right.remove(j)
            yield i, j, changed, -neg_iou


def _mask_iou(a, b):
    # Work in the intersection of two crops. Avoid allocating N full-frame masks.
    ma, x, y = a
    mb, u, v = b
    l, t = max(x, u), max(y, v)
    r, bot = min(x + ma.shape[1], u + mb.shape[1]), min(y + ma.shape[0], v + mb.shape[0])
    overlap = 0
    if r > l and bot > t:
        overlap = np.count_nonzero(ma[t - y : bot - y, l - x : r - x] & mb[t - v : bot - v, l - u : r - u])
    union = np.count_nonzero(ma) + np.count_nonzero(mb) - overlap
    return overlap / union if union else None


def compare(a, b):
    pairs = list(_pairs(a, b))
    same = [(i, j, q) for i, j, changed, q in pairs if not changed]
    masks = []
    if a.masks is not None and b.masks is not None:
        ma, mb = a.masks.iter_crops(), b.masks.iter_crops()
        masks = [_mask_iou(ma[i], mb[j]) for i, j, _ in same]
    return {
        "matched": len(same),
        "class_changes": len(pairs) - len(same),
        "only_source": len(a) - len(pairs),
        "only_export": len(b) - len(pairs),
        "min_box_iou": min((q for _, _, q in same), default=None),
        "min_mask_iou": min((q for q in masks if q is not None), default=None),
        "max_score_delta": max(
            (abs(float(a.boxes.conf[i]) - float(b.boxes.conf[j])) for i, j, _ in same), default=None
        ),
    }


def _differences(a, b):
    """Include class names only in the private preview, never in the JSON file."""
    left = {i: a.names[int(k)] for i, k in enumerate(a.boxes.cls)}
    right = {i: b.names[int(k)] for i, k in enumerate(b.boxes.cls)}
    changes = []
    for i, j, changed, _ in _pairs(a, b):
        x, y = left.pop(i), right.pop(j)
        if changed:
            changes.append(f"{x} → {y}")
    lines = []
    for title, items in (("Source only", left.values()), ("Export only", right.values()), ("Changed", changes)):
        counts = Counter(items)
        if counts:
            text = ", ".join(f"{escape(k)} × {v}" if v > 1 else escape(k) for k, v in counts.items())
            lines.append(f"<b>{title}</b> {text}")
    if not len(a) and not len(b):
        return "Neither model returned a detection at this threshold."
    return " · ".join(lines) or "All boxes matched with the same labels."


def _preview(result):
    image = result.plot()
    image.thumbnail((1280, 850))
    fp = io.BytesIO()
    image.save(fp, "JPEG", quality=90)
    return (
        '<img alt="Annotated prediction" src="data:image/jpeg;base64,'
        + base64.b64encode(fp.getvalue()).decode()
        + '">'
    )


def _timings(times):
    return {f"p{p}_ms": round(float(np.percentile(times, p)), 2) for p in (50, 95)}


def _priority(item):
    return (
        item["only_source"] + item["only_export"] + item["class_changes"],
        -min((v for v in (item["min_mask_iou"], item["min_box_iou"]) if v is not None), default=1),
        item["max_score_delta"] or 0,
    )


_EXPORT_MODES = {
    "peak3x3-asymmetric": "Standard",
    "tta-2view-flip": "Two-view flip (TTA)",
    "npu-pure-conv": "Dense (NPU)",
}


def _comparison_note(mode):
    if mode == "tta-2view-flip":
        return "This export combines the photo and its mirror. Expect some differences from a single-view prediction."
    if mode == "npu-pure-conv":
        return "This export uses the dense prediction head. It skips the final refinement used by the standard model."
    return ""


def _html(report, previews):
    totals = report["counts"]
    measurements = report["timing"]
    forward = measurements["forward"]
    prediction = measurements["prediction"]
    peak = report.get("combined_process_peak_mib")
    memory = f" · {peak:,.0f} MiB peak for both models and the process" if peak else ""
    labels = ""
    if "labeled" in report:
        rows = ""
        for role, result in report["labeled"].items():
            mask = f"{result['mask_ap']:.2f}" if "mask_ap" in result else "n/a"
            rows += f"""<tr><th>{role.title()}</th><td>{result["box_ap"]:.2f}</td><td>{mask}</td>
            <td>{result["precision_at_best_f1"]:.1f}%</td><td>{result["recall_at_best_f1"]:.1f}%</td>
            <td>{result["best_conf"]:.2f}</td></tr>"""
        n = report["labeled"]["source"]["images"]
        labels = f"""<h2>Accuracy against labels</h2><p>{n} labeled photos. Precision and recall use each model’s
        best F1 threshold on this split. Check your chosen threshold on a separate test set.</p>
        <div class="scroll"><table><thead><tr><th>Model</th><th>Box AP</th><th>Mask AP</th>
        <th>Precision</th><th>Recall</th><th>Threshold</th></tr></thead><tbody>{rows}</tbody></table></div>"""

    def count(value, unit):
        return f"{value:,} {unit}" + ("" if value == 1 else "s")

    matched = totals["matched"]
    nsource = matched + totals["class_changes"] + totals["only_source"]
    headline = f"{matched:,} of {count(nsource, 'source detection')} matched" if nsource else "No source detections"
    samples = ""
    for index in sorted(previews, key=lambda i: _priority(report["photos"][i]), reverse=True):
        row = report["photos"][index]
        name, left, right, differences = previews[index]
        details = ["1 match" if row["matched"] == 1 else f'{row["matched"]} matches']
        for key, label in (("min_box_iou", "Lowest box IoU"), ("min_mask_iou", "Lowest mask IoU"),
                           ("max_score_delta", "Largest score change")):
            if row[key] is not None:
                details.append(f"{label} {row[key]:.3f}")
        samples += f"""<section>
        <h3>{escape(name)}</h3><div class="pair"><figure>{left}<figcaption>Source</figcaption></figure>
        <figure>{right}<figcaption>ONNX</figcaption></figure>
        <input type="range" min="0" max="100" value="50" aria-label="Reveal source on the left or ONNX on the right">
        <span class="divider" aria-hidden="true"></span></div>
        <p>{differences}</p><p class="meta">{' &nbsp; · &nbsp; '.join(details)}</p></section>"""

    w, h = report["input_wh"]
    engine = escape(report["backend"])
    fallback = " · Fallback active" if report["fallback"] else ""
    technical = {k: v for k, v in report.items() if k not in ("photos", "timing")}
    template = Template(Path(__file__).with_name("export_report.html").read_text(encoding="utf-8"))
    mode = report.get("export_variant")
    note = _comparison_note(mode)
    return template.substitute(
        mode=_EXPORT_MODES.get(mode, "ONNX"),
        explanation=f"<p>{note}</p>" if note else "",
        headline=headline, photos=count(len(report["photos"]), "photo"),
        only_source=totals["only_source"], only_export=totals["only_export"], changed=totals["class_changes"],
        settings=f'{w} × {h} · Confidence {report["confidence"]:g} · NMS IoU {report["nms_iou"]:g}',
        engine=engine + fallback, samples=samples, labels=labels, memory=memory,
        session=f'{measurements["session_init_ms"]:.1f}', first=f'{measurements["first_prediction_ms"]:.1f}',
        timings="".join(
            f'<tr><th>{title}</th><td>{data["runs"]}</td><td>{data["p50_ms"]:.2f} ms</td>'
            f'<td>{data["p95_ms"]:.2f} ms</td></tr>'
            for title, data in (("Prediction", prediction), ("Model only", forward))
        ),
        technical=escape(json.dumps(technical, indent=2)),
    )


def verify_export(
    source: Sparrow, model, photos, *, output, device="cpu", conf=None, iou=0.5, data=None, split="val", previews=4
):
    """Write an offline comparison and a path-free JSON summary. Optional data supplies held-out labels."""
    path, where, out = Path(model), Path(photos), Path(output)
    if path.suffix.lower() != ".onnx" or not path.is_file():
        raise ValueError("Verification needs a local ONNX export")
    if not 0 <= iou <= 1 or (conf is not None and not 0 <= conf <= 1) or previews < 0:
        raise ValueError("Use threshold values in [0, 1] and a nonnegative preview count")
    files = (
        sorted(
            p
            for p in where.iterdir()
            if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".bmp"} and p.is_file()
        )
        if where.is_dir()
        else [where]
    )
    if not files or not files[0].is_file():
        raise ValueError("Choose a local image or a directory containing images")
    if out.exists():
        raise FileExistsError(f"Choose a new report directory. Already exists: {out}")
    start = perf_counter()
    exported = Sparrow(path, device=device, quiet=True)
    init_ms = (perf_counter() - start) * 1000
    hw = exported.engine._static_hw
    if not hw or len(hw) != 2 or not all(hw):
        raise ValueError("Verification requires fixed spatial dimensions")
    labels = list(exported.names.values())
    if source.names != exported.names and not (len(labels) == 1 and labels[0] in source.names.values()):
        raise ValueError("Class labels or order do not agree")
    if data and (source.names != exported.names or hw[0] != hw[1]):
        raise ValueError("Labeled comparisons require square inputs with a complete matching class list")
    threshold = exported._default_conf() if conf is None else conf
    opts = dict(imgsz=hw, rect=False, conf=threshold, iou=iou, masks=exported.task == "segment", quiet=True)
    classes = labels if exported.names != source.names else None
    rows, times, saved = [], [], {}
    timing = {"session_init_ms": round(init_ms, 2)}
    for index, file in enumerate(files):
        with Image.open(file) as im:
            image = ImageOps.exif_transpose(im).convert("RGB")
        if index == 0:
            start = perf_counter()
            exported(image, **opts)
            timing["first_prediction_ms"] = round((perf_counter() - start) * 1000, 2)
        a = source(image, classes=classes, **opts)[0]
        start = perf_counter()
        b = exported(image, **opts)[0]
        times.append((perf_counter() - start) * 1000)
        # Cycle small folders evenly so p95 never rests on a single prediction.
        for _ in range(index + len(files), 20, len(files)):
            start = perf_counter()
            exported(image, **opts)
            times.append((perf_counter() - start) * 1000)
        row = dict(index=index, **compare(a, b))
        rows.append(row)
        if previews:
            lowest = min(saved, key=lambda i: _priority(rows[i]), default=None)
            if len(saved) < previews or _priority(row) > _priority(rows[lowest]):
                if len(saved) == previews:
                    del saved[lowest]
                saved[index] = (file.name, _preview(a), _preview(b), _differences(a, b))
    bench = exported.benchmark(warmup=2, runs=20)
    timing.update(
        prediction={"runs": len(times), **_timings(times)},
        forward={k: bench[k] for k in ("runs", "p50_ms", "p95_ms")},
    )
    variant = getattr(exported.engine, "export_variant", "")
    report = dict(
        export_variant=variant if variant in _EXPORT_MODES else None,
        backend=exported.engine.active_tier,
        fallback=bool(getattr(exported.engine, "fallback_reason", None)),
        source_backend=source.engine.active_tier,
        input_wh=list(reversed(hw)),
        confidence=threshold,
        nms_iou=iou,
        mask_threshold=0.47 if opts["masks"] else None,
        model_bytes=path.stat().st_size,
        timing=timing,
        photos=rows,
        counts={
            k: sum(row[k] for row in rows) for k in ("matched", "class_changes", "only_source", "only_export")
        },
    )
    if data:
        report["labeled"] = {}
        for role, predictor in (("source", source), ("export", exported)):
            result = predictor.val(
                data=data, split=split, imgsz=hw[0], protocol="all", conf=0.001, iou=iou, quiet=True
            )
            optimum = result["f1_crddc"]
            report["labeled"][role] = dict(
                images=result["images"],
                box_ap=result["mAP50_95"],
                protocol=result["protocol"],
                precision_at_best_f1=optimum["Precision"],
                recall_at_best_f1=optimum["Recall"],
                best_conf=optimum["best_conf"],
            )
            if "mask_mAP50_95" in result:
                report["labeled"][role]["mask_ap"] = result["mask_mAP50_95"]
    if Path("/proc/self/status").is_file():
        with open("/proc/self/status") as status:
            for line in status:
                if line.startswith("VmHWM:"):
                    report["combined_process_peak_mib"] = round(int(line.split()[1]) / 1024, 1)
    out.mkdir(parents=True)
    (out / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if previews:
        (out / "index.html").write_text(_html(report, saved), encoding="utf-8")
    return report

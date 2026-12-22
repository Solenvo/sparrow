"""Measure runtime choices against labeled validation photos on the deployment machine."""
from __future__ import annotations

from html import escape
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np
from PIL import Image
import torch
import yaml

from ._reports import write_report
from .data import orient_image
from .datasets import resolve_dataset
from .evaluator import _build_pred_to_dataset_class_map
from .utils import detect_cpu_brand, write_json


def _peak_mib():
    """Peak resident host memory of the candidate worker, including validation."""
    try:
        if sys.platform.startswith("linux"):
            # VmHWM excludes the exporter's pre-exec address space inherited on fork.
            for line in Path("/proc/self/status").read_text().splitlines():
                if line.startswith("VmHWM:"):
                    return round(int(line.split()[1]) / 1024, 1)
        if sys.platform == "win32":
            import psutil
            return round(psutil.Process().memory_info().peak_wset / 2**20, 1)
        import resource
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return round(rss / (2**20 if sys.platform == "darwin" else 1024), 1)
    except (ImportError, AttributeError, OSError):
        return None


def _measure(*, load, data, size, target, runs, warmup, limit):
    from .api import Sparrow

    model = Sparrow(**load, quiet=True)
    engine = model.engine
    if model.model is None and engine.fallback_reason:
        raise RuntimeError(engine.fallback_reason)
    if model.model is not None and load["fp16"] and not engine.fp16:
        raise RuntimeError("The requested half precision is unavailable on this device.")
    result = model.val(data=data, split="val", imgsz=size, iou=.50, conf=.05, max_det=100,
                       protocol="auto", scorer="runtime", target_precision=target, limit=limit)
    point = result["confidence"]["overall"]
    conf = point["conf"] if point else .25
    spec = resolve_dataset(data).splits["val"]
    photos = json.loads(spec.annotations_json.read_text(encoding="utf-8"))["images"][:limit]

    def sync():
        if model.device.type == "cuda":
            torch.cuda.synchronize(model.device)
        elif model.device.type == "mps":
            torch.mps.synchronize()

    # Each candidate sees the same sequence. Exclude file I/O and decoding.
    times = []
    for i in range(-warmup, runs):
        row = photos[(i * len(photos) // min(len(photos), runs)) % len(photos)]
        with Image.open(spec.images_dir / row["file_name"]) as src:
            photo = orient_image(src, row).convert("RGB")
        sync()
        start = time.perf_counter()
        model.predict(photo, imgsz=size, conf=conf, iou=.50, max_det=100)
        sync()
        if i >= 0:
            times.append(1000 * (time.perf_counter() - start))
    return dict(runtime=engine.active_tier, images=result["images"], protocol=result["protocol"],
                point=point, timed_conf=conf, box_ap=result["mAP50_95"], mask_ap=result.get("mask_mAP50_95"),
                median_ms=float(np.median(times)), p95_ms=float(np.percentile(times, 95)),
                worker_peak_mib=_peak_mib(), fallback=getattr(engine, "fallback_reason", None))


def _worker(cfg, path):
    # Isolate native runtimes, allocator peaks and thread pools between measurements.
    proc = subprocess.run([sys.executable, "-m", "sparrow.optimization"], input=json.dumps(dict(cfg, path=str(path))),
                          text=True, capture_output=True, errors="replace")
    if proc.returncode:
        lines = (proc.stderr or proc.stdout).strip().splitlines()
        raise RuntimeError(lines[-1][:500] if lines else f"Worker exited with code {proc.returncode}")
    return json.loads(path.read_text(encoding="utf-8"))


def _choose(rows, target, max_latency, min_mask_ap):
    passed = []
    for row in rows:
        if "error" in row:
            continue
        point = row["point"]
        reasons = []
        if not point or point["precision"] < target:
            reasons.append("Precision below target")
        if max_latency is not None and row["p95_ms"] > max_latency:
            reasons.append("Over time limit")
        if min_mask_ap is not None and (row["mask_ap"] is None or row["mask_ap"] < min_mask_ap):
            reasons.append("Mask AP unavailable" if row["mask_ap"] is None else "Mask AP below target")
        row["excluded"] = reasons
        if not reasons:
            passed.append(row)
    # Equal recall on the same split means the same number of matches. Avoid
    # recommending more false alarms for a marginal speedup inside the budget.
    return max(passed, key=lambda r: (r["point"]["recall"], r["point"]["precision"], -r["p95_ms"]),
               default=None)


def _values(values):
    if isinstance(values, str):
        values = values.split(",")
    return list(dict.fromkeys(str(v).strip() for v in values))


def optimize(model, *, data, sizes, backends, target_precision, max_latency, min_mask_ap,
             runs, warmup, limit, output, quiet):
    if model.model is None:
        raise ValueError("Start with a Sparrow .pt checkpoint or preset to compare exports.")
    src = Path(str(model.metadata.get("source", ""))).expanduser()
    if not src.is_file():
        raise ValueError("Save the trained model to a .pt checkpoint before optimizing.")
    if not 0 < target_precision <= 1:
        raise ValueError("target_precision must be greater than 0 and at most 1.")
    if max_latency is not None and (not math.isfinite(max_latency) or max_latency <= 0):
        raise ValueError("max_latency must be a positive p95 budget in milliseconds.")
    if min_mask_ap is not None and not 0 <= min_mask_ap <= 100:
        raise ValueError("min_mask_ap must be in AP points from 0 to 100.")
    for value, minimum, name in [(warmup, 0, "warmup"), (runs, 1, "runs"), (limit, 1, "limit")]:
        if (value is not None or name != "limit") and (type(value) is not int or value < minimum):
            raise ValueError(f"{name} must be an integer of at least {minimum}.")
    sizes = [int(x) for x in _values(sizes)]
    if not sizes or any(s < 64 or s % 32 for s in sizes):
        raise ValueError("Use square sizes divisible by 32, starting at 64.")
    backends = _values(backends)
    allowed = ("auto", "pytorch", "pytorch-fp16", "onnx", "onnx-fp16", "dense", "dense-fp16")
    if not backends or not set(backends) <= set(allowed):
        raise ValueError("Choose backends from " + ", ".join(allowed))
    ds = resolve_dataset(data, _splits=("val",))
    spec = ds.splits.get("val")
    if not spec or not spec.num_images:
        raise ValueError("A separate labeled val split is required. Set aside test for final evaluation.")
    if min_mask_ap is not None and (model.task != "segment" or not spec.has_masks):
        raise ValueError("A mask AP floor needs a segmentation model and labeled validation masks.")
    mapping = _build_pred_to_dataset_class_map(list(model.names.values()), model.category_ids,
                                               ds.class_names, ds.category_ids)
    if mapping is not None and set(mapping.values()) != set(range(len(ds.class_names))):
        raise ValueError("Validation classes do not match the checkpoint. Check class names and IDs.")
    raw = json.loads(spec.annotations_json.read_text(encoding="utf-8"))
    ids = {im["id"] for im in raw["images"][:limit]}
    if len(ids) != len(raw["images"][:limit]):
        raise ValueError("Validation image IDs must be unique.")
    if not any(a["image_id"] in ids and not a.get("iscrowd") and not a.get("ignore")
               and a["category_id"] in ds.category_ids for a in raw["annotations"]):
        raise ValueError("No labeled objects in this validation selection. Check the split or increase limit.")
    del raw
    folder = Path(output).expanduser().resolve()
    if folder.is_dir() and any(folder.iterdir()):
        raise FileExistsError(f"Choose an empty output directory to keep the previous comparison in {folder}.")
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    hardware = torch.cuda.get_device_name(model.device) if model.device.type == "cuda" else detect_cpu_brand()
    report = dict(dataset=ds.name, checkpoint=src.name, task=model.task, device=str(model.device),
                  hardware=hardware, classes=ds.class_names,
                  target_precision=target_precision, max_latency=max_latency, min_mask_ap=min_mask_ap,
                  runs=runs, warmup=warmup, images=len(ids), split="val", limit=limit, candidates=rows,
                  report=str(folder / "index.html"))
    with tempfile.TemporaryDirectory() as work:
        # Give evaluators only the validation source. Never substitute train or test.
        cfg = Path(work) / "data.yaml"
        cfg.write_text(yaml.safe_dump({"val": {"images": str(spec.images_dir.resolve()),
                                             "annotations": str(spec.annotations_json.resolve())}}), encoding="utf-8")
        for size in sizes:
            for name in backends:
                if not quiet:
                    print(f"  {len(rows)+1}/{len(sizes)*len(backends)}  {name}  {size} px", flush=True)
                row = dict(backend=name, imgsz=size)
                rows.append(row)
                try:
                    kind = name.split("-")[0]
                    half = name.endswith("-fp16") or (name == "auto" and model.device.type in ("cuda", "mps"))
                    if half and model.device.type == "cpu":
                        raise ValueError("FP16 requested on CPU. Use an FP32 candidate.")
                    artifact = src
                    if kind in ("onnx", "dense"):
                        artifact = model.export(format="onnx", imgsz=size, half=half, npu=kind == "dense",
                                                output=folder / f"{name}-{size}.onnx")
                    load = dict(model=str(artifact.resolve()), device=str(model.device),
                                backend="pytorch" if kind == "pytorch" else "auto", fp16=half)
                    row.update(load=load, file_mib=round(artifact.stat().st_size/2**20, 2))
                    row.update(_worker(dict(load=load, data=str(cfg), size=size, runs=runs, warmup=warmup,
                                            target=target_precision, limit=limit), Path(work) / "result.json"))
                except (ImportError, RuntimeError, ValueError, OSError, TypeError) as exc:
                    row["error"] = str(exc)[:500] or type(exc).__name__
                    if not quiet:
                        print(f"  Skipped {name} at {size} px. {row['error']}", file=sys.stderr)
    report["recommendation"] = _choose(rows, target_precision, max_latency, min_mask_ap)
    write_json(report, folder / "summary.json")
    _render(report)
    if all("error" in r for r in rows):
        raise RuntimeError(f"No candidate completed. See {report['report']}. First failure was {rows[0]['error']}")
    return report


def _render(report):
    rows = report["candidates"]
    selected = report["recommendation"]
    sub = (f'{report["hardware"]}  ·  {report["device"].upper()}  ·  {report["images"]:,} validation images  ·  '
           f'{report["target_precision"]:.1%} minimum precision')
    if report["max_latency"] is not None:
        sub += f'  ·  {report["max_latency"]:g} ms p95 limit'
    if report["min_mask_ap"] is not None:
        sub += f'  ·  {report["min_mask_ap"]:g} minimum mask AP'

    def label(r):
        name = {"pytorch": "PyTorch", "auto": "Auto", "onnx": "ONNX", "dense": "Dense ONNX"}
        kind = r["backend"].split("-")[0]
        return name[kind] + (" FP16" if r["backend"].endswith("-fp16") else "") + f' · {r["imgsz"]} px'

    body = []
    if selected:
        p = selected["point"]
        body.append(f'<div class="note"><b>Recommended &nbsp; {label(selected)}</b>'
                    f'<p>Found {p["tp"]:,} of {p["tp"]+p["fn"]:,} objects with {p["fp"]:,} false positives. '
                    f'95% of predictions took {selected["p95_ms"]:.2f} ms or less.</p>')
        alternatives = (r for r in rows if "error" not in r and not r["excluded"]
                        and r["point"]["tp"] == p["tp"] and r["p95_ms"] < selected["p95_ms"])
        fast = min(alternatives, key=lambda r: r["p95_ms"], default=None)
        if fast:
            extra = fast["point"]["fp"] - p["fp"]
            body.append(f'<p>{label(fast)} was faster at {fast["p95_ms"]:.2f} ms p95. '
                        f'It found the same number of objects with {extra:,} more '
                        f'false positive{"s" if extra != 1 else ""}.</p>')
        body.append("</div>")
    else:
        body.append('<div class="note"><b>No recommendation</b>'
                    '<p>None of the measured settings met every target.</p></div>')
    masks = report["task"] == "segment"
    body.append('<h2>Speed and accuracy</h2><p>Choose a row to see the exact settings. '
                'Sparrow favors the most matches, then fewer false positives, then lower p95.</p>'
                '<div class="scroll"><table><thead><tr><th>Setting</th><th>Recall</th><th>Precision</th>'
                '<th>Median</th><th>p95</th><th>Box AP</th>' + ('<th>Mask AP</th>' if masks else '') +
                '<th>Cutoff</th><th>File</th><th>Peak RAM</th></tr></thead><tbody>')
    details = []
    available = [r for r in rows if "error" not in r]
    for i, row in enumerate(available):
        point = row["point"]
        active = row == selected or (not selected and i == 0)
        why = ", ".join(row["excluded"])
        recall = f'{point["recall"]:.1%}' if point else "N/A"
        precision = f'{point["precision"]:.1%}' if point else "N/A"
        cutoff = f'{point["conf"]:.4f}' if point else "N/A"
        peak = f'{row["worker_peak_mib"]:,.0f} MiB' if row["worker_peak_mib"] else "N/A"
        mask = f'{row["mask_ap"]:.2f}' if row["mask_ap"] is not None else "N/A"
        body.append(f'<tr><td><button aria-pressed="{str(active).lower()}" aria-controls="detail{i}">'
                    f'{label(row)}</button><small>{escape(why)}</small></td>'
                    f'<td>{recall}</td><td>{precision}</td><td>{row["median_ms"]:.2f} ms</td>'
                    f'<td>{row["p95_ms"]:.2f} ms</td><td>{row["box_ap"]:.2f}</td>'
                    + (f'<td>{mask}</td>' if masks else '') +
                    f'<td>{cutoff}</td><td>{row["file_mib"]:.1f} MiB</td><td>{peak}</td></tr>')
        panel = [f'<section id="detail{i}" {"" if active else "hidden"}><h3>{label(row)}</h3>',
                 f'<p>{escape(row["runtime"])} · {escape(row["protocol"])} evaluation</p>']
        if row.get("fallback"):
            panel.append(f'<p>{escape(row["fallback"])}</p>')
        if point:
            load = row["load"]
            snippet = ('from sparrow import Sparrow\n\n'
                       f'model = Sparrow({load["model"]!r}, device={load["device"]!r}, '
                       f'backend={load["backend"]!r}, fp16={load["fp16"]})\n'
                       f'results = model.predict("photo.jpg", imgsz={row["imgsz"]}, conf={point["conf"]!r}, iou=0.50)')
            panel.append(f'<p>{point["tp"]:,} detected · {point["fn"]:,} missed · {point["fp"]:,} false positives</p>'
                         f'<pre><code>{escape(snippet)}</code></pre>')
        else:
            panel.append('<p>No confidence cutoff met the precision target. Speed measured at 0.25.</p>')
        details.append("".join(panel) + "</section>")
    body.append("</tbody></table></div>" + "".join(details))
    if masks and report["min_mask_ap"] is None:
        body.append('<p class="note">The recommendation uses box recall. '
                    'Set a minimum mask AP if mask quality is essential.</p>')
    if any("error" in r for r in rows):
        body.append('<h2>Unavailable settings</h2>')
        body.extend(f'<p>{label(r)} · {escape(r["error"])}</p>' for r in rows if "error" in r)
    body.append(f'''<section><h2>How to read these numbers</h2>
<p>Each setting uses its own confidence cutoff at box IoU 0.50. Validation starts at a score of 0.05. Use the full cutoff in the code sample.
AP averages IoU thresholds 0.50 to 0.95. Mask AP requires labels and pycocotools.
Check your chosen settings on a separate test split.</p>
<p>Each of the {report["runs"]} timed predictions starts with a decoded photo. Timing includes resizing,
inference and postprocessing. It excludes loading, validation and {report["warmup"]} warmups.
Peak RAM is the whole worker’s host memory high-water mark including validation. GPU memory is excluded.</p>
<p>Dense ONNX skips refinement. Auto lets Sparrow choose the runtime on this device.</p></section>''')
    title = report["checkpoint"]
    if len(report["classes"]) == 1:
        title = report["classes"][0] + (" segmentation" if masks else " detection")
        title = title[:1].upper() + title[1:]
        sub = f'{report["checkpoint"]}  ·  {sub}'
    write_report(report["report"], "Deployment comparison", title, sub, "".join(body),
                 css="""
    td:first-child{padding:0 12px}td{padding:12px 10px}
    tbody tr{cursor:pointer}
    tr:has([aria-pressed=true]){background:#edf3ff;color:#173b8c}
    button{border:0;padding:0;background:none;font-weight:600}button:hover{text-decoration:underline}
    small:not(:empty){display:block;font-size:12px;margin:-4px 0 7px;color:#8a490e}
    section p{margin-bottom:16px}section{margin:24px 0}
    @media(max-width:600px){td:first-child,th:first-child{position:sticky;left:0;background:white}
    td:has([aria-pressed=true]){background:#edf3ff}}
    """, script="""
    const rows=[...document.querySelectorAll('tbody tr')];
    for(const row of rows) row.onclick=()=>{
      for(const r of rows){
        const b=r.querySelector('button');
        b.setAttribute('aria-pressed',String(r===row));
        document.getElementById(b.getAttribute('aria-controls')).hidden=r!==row;
      }
    };
    """)


if __name__ == "__main__":
    config = json.load(sys.stdin)
    destination = config.pop("path")
    write_json(_measure(**config), destination)

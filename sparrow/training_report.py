"""Self-contained training curves. No plotting library, web server or remote assets."""

from __future__ import annotations

from html import escape
import math
from pathlib import Path

from .ui import fmt_seconds
from .utils import _atomic_replace


def _metric(row, key):
    value = row.get(key)
    if value is None:
        return "-"
    if key == "lr":
        return f"{value:.2e}"
    if key == "time_s":
        return f"{value:.1f}s"
    if key.startswith("val_"):
        return f"{value:.2f}"
    return f"{value:.3f}"


def _chart(title, data, series, selected, caption):
    # All panels share the epoch scale, including epochs without validation.
    count = len(data)

    def x(i):
        return 264 if count == 1 else 48 + 432 * i / (count - 1)

    values = [r[k] for r in data for k, _, _ in series if r.get(k) is not None]
    peak = max(values, default=1.0) or 1.0
    if series[0][0].startswith("val_"):
        top = min(100, max(10, math.ceil(peak / 10) * 10))
    else:
        step = 10 ** math.floor(math.log10(peak))
        top = math.ceil(peak * 2 / step) * step / 2

    def y(v):
        return 194 - 170 * v / top

    svg, legend = [], []
    for i in range(5):
        val = top * i / 4
        ordinate = y(val)
        label = f"{val:.2g}" if 0 < val < 0.001 else f"{val:.4g}"
        svg.append(f'<path class="grid" d="M48 {ordinate}H480"/><text x="39" y="{ordinate+4}" text-anchor="end">{label}</text>')
    stride = math.ceil(count / 7)
    ticks = [1] + [e for e in range(stride, count, stride) if e > 1 and count - e >= stride / 2]
    if count > 1:
        ticks.append(count)
    for tick in ticks:
        ix = tick - 1
        svg.append(f'<text x="{x(ix):.2f}" y="218" text-anchor="middle">{int(data[ix]["epoch"])}</text>')
    svg.append(f'<path class="cursor" d="M0 16V194" transform="translate({x(selected):.2f},0)"/>')
    for key, name, color in series:
        points = [(i, f"{x(i):.2f}", f"{y(row[key]):.2f}") for i, row in enumerate(data) if row.get(key) is not None]
        if not points:
            continue
        legend.append(f'<span class="{color}">{name} <b data-key="{key}">{_metric(data[selected], key)}</b></span>')
        line = " ".join(f"{px},{py}" for _, px, py in points)
        svg.append(f'<polyline class="{color}" points="{line}" fill="none" stroke="currentColor" stroke-width="2.6"/>')
        for i, px, py in points:
            svg.append(f'<circle cx="{px}" cy="{py}" data-index="{i}" class="{color}" r="'
                       f'{5 if i == selected else 2.8 if count <= 40 else 0}" fill="currentColor" stroke="white" stroke-width="1.5"/>')
    return (
        f'<section><h2>{title}</h2><div class="legend">{"".join(legend)}</div>'
        f'<svg role="img" aria-label="{title} by epoch" viewBox="0 0 504 232">{"".join(svg)}</svg>'
        f'<p>{caption}</p></section>'
    )


def write_training_report(path: Path, history: list[dict], *, status: str, dataset: str, model: str,
                          task: str, epochs: int, best_epoch: int | None, imgsz: int, batch: int,
                          dataset_review: bool = False, manifest: bool = False) -> None:
    """Replace the report at each completed epoch, including after a resume."""
    completed = len(history)
    segment = task == "segment"
    cols = [("loss", "Loss"), ("cls_loss", "Class"), ("box_loss", "Box")]
    if segment:
        cols.append(("mask_loss", "Mask"))
    cols.extend([("val_mAP50_95", "Box AP"), ("val_mAP50", "Box AP50"), ("val_F1_50", "F1@50")])
    if segment:
        cols.append(("val_mask_mAP50_95", "Mask AP"))
    cols.extend([("lr", "LR"), ("time_s", "Time")])
    cols = [(key, name) for key, name in cols if any(r.get(key) is not None for r in history)]
    selected = next((i for i, row in enumerate(history) if row["epoch"] == best_epoch), completed - 1)
    elapsed = fmt_seconds(sum(row.get("time_s", 0) for row in history))
    state = {"running": "Training", "completed": "Complete", "interrupted": "Interrupted", "failed": "Stopped"}[status]
    refresh = '<meta http-equiv="refresh" content="20">' if status == "running" else ""
    mode = "Instance segmentation" if segment else "Object detection"
    data_link = '<a href="results.csv" download>Download CSV &#8595;</a>' if completed else ""
    if manifest:
        data_link = '<a href="run.json" download>Run settings</a>' + data_link
    if dataset_review:
        data_link = '<a href="dataset.html" target="_blank" rel="noopener">Dataset review</a>' + data_link
    html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
{refresh}<title>{escape(dataset)} · Sparrow training</title><style>{_CSS}</style></head>
<body><main><header><strong>Sparrow</strong> <span>Training report</span>{data_link}</header>
<div class="intro"><div><h1>{escape(dataset)}</h1>
<p>{mode} &nbsp;·&nbsp; {escape(model)} &nbsp;·&nbsp; {imgsz} px &nbsp;·&nbsp; Batch {batch}</p></div>
<div class="status">{state} &nbsp; {completed} / {epochs} epochs <p>{elapsed} elapsed</p></div></div>"""
    if completed:
        epoch = int(history[selected]["epoch"])
        best = f'Best checkpoint &nbsp; <b>Epoch {int(best_epoch)}</b>' if best_epoch else "Latest checkpoint"
        control = (f'<input type="range" min="1" max="{completed}" value="{selected+1}" aria-label="Inspect epoch">'
                   if completed > 1 else "")
        html += f'<div class="controls"><label>Epoch <output>{epoch}</output></label>{control}<span>{best}</span></div>'
        validation = next((r for r in reversed(history) if r.get("val_mAP50_95") is not None), None)
        html += '<article>'
        if validation:
            series = [("val_mAP50_95", "Box", "blue"), ("val_mask_mAP50_95", "Mask", "teal")]
            protocol = {"coco": "COCO", "yolo": "YOLO-style"}.get(validation.get("val_protocol"), "Validation")
            html += _chart("Validation AP", history, series, selected,
                           f"{protocol} AP at IoU 0.50 to 0.95, in percent. Higher is better.")
        else:
            html += _chart("Learning rate", history, [("lr", "LR", "blue")], selected,
                           "Rate at the last batch of each epoch.")
        html += _chart("Training loss", history, [("loss", "Loss", "ink")], selected,
                       "Mean training objective across batches. Lower is better.")
        html += '</article><h2>Epoch history</h2><div class="table"><table><thead><tr><th>Epoch</th>'
        html += "".join(f"<th>{name}</th>" for _, name in cols) + "</tr></thead><tbody>"
        rows = []
        for i, row in enumerate(history):
            flag = " best" if row["epoch"] == best_epoch else ""
            cells = "".join(f'<td data-key="{k}">{_metric(row, k)}</td>' for k, _ in cols)
            rows.append(f'<tr class="{"active" if i == selected else ""}"><th>{int(row["epoch"])}{flag}</th>{cells}</tr>')
        html += "".join(rows) + "</tbody></table></div>"
        if best_epoch:
            html += "<p>The best checkpoint uses a weighted average of AP50 and AP across IoU thresholds."
            if any(row.get("val_mask_mAP50_95") is not None for row in history):
                html += " Box and mask metrics count equally."
            html += "</p>"
        if status == "completed":
            html += f'<footer>Inference &nbsp; <code>weights/{"best" if best_epoch else "last"}.pt</code></footer>'
    else:
        html += "<p>Waiting for the first epoch to finish.</p>" if status == "running" else "<p>No epochs completed.</p>"
    if segment and any(r.get("val_protocol") == "yolo" for r in history):
        html += '<p>Validation uses box metrics. Install <code>sparrow-vision[coco]</code> to measure mask AP on labeled masks.</p>'
    if status == "running":
        html += "<p>This page reloads every 20 seconds. Curves update after each epoch.</p>"
    if status in ("interrupted", "failed"):
        html += "<p>Use <code>--resume</code> with the same output directory to repeat the unfinished epoch.</p>"
    html += f'<footer>Resume &nbsp; <code>weights/last_state.pt</code></footer></main><script>{_JS}</script></body></html>'
    temp = path.with_suffix(".html.tmp")
    temp.write_text(html, encoding="utf-8")
    _atomic_replace(temp, path)

_CSS = """
*{box-sizing:border-box}body{margin:0;color:#162636;background:#f6f7f9;font:15px/1.45 system-ui,sans-serif;
font-variant-numeric:tabular-nums}main{max-width:1180px;padding:24px 36px 56px;margin:auto}
header,.intro,.controls,.legend{display:flex;align-items:center;gap:16px;flex-wrap:wrap}
header{border-bottom:1px solid #d5dce1;padding-bottom:20px}strong{font-size:21px;letter-spacing:-.8px}
header span,p,footer{color:#526372;font-size:14px}
a:first-of-type{margin-left:auto}a{color:#214b86;text-underline-offset:4px;font-size:14px;font-weight:550}
.intro{justify-content:space-between;margin:32px 0}.status{text-align:right;font-weight:600}
h1,h2,p{margin:0}h1{font-size:clamp(29px,4.5vw,46px);line-height:1.15;letter-spacing:-.045em;overflow-wrap:anywhere}
.intro p{margin-top:7px;font-weight:400}h2{font-size:19px;font-weight:600;letter-spacing:-.025em}
.controls{margin:24px 0 16px;gap:12px}.controls label{font-weight:600;min-width:76px}
.controls span{margin-left:auto;color:#526372;font-size:14px}.controls b{color:#162636}
input{min-width:70px;flex:1;accent-color:#156e69;cursor:ew-resize}
article{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:18px;margin-bottom:32px}
section,.table{background:white;border:1px solid #dce1e6;border-radius:12px}
section{padding:22px 24px}section p,article+p{font-size:13px}
.legend{margin:8px 0;color:#526372;font-size:14px}.legend b{margin-left:3px;font-size:20px;letter-spacing:-.04em}
svg{display:block;width:100%;margin:12px 0 10px;overflow:visible;cursor:crosshair;touch-action:pan-y}
svg text{font:13px system-ui;fill:#536272}.blue{color:#325bc8}.teal{color:#04766a}.ink{color:#36445e}
.grid{stroke:#e2e7ec}.cursor{stroke:#758799;stroke-dasharray:3 4}
.table{overflow:auto;max-height:440px;margin:12px 0}table{width:100%;border-spacing:0;font-size:14px;white-space:nowrap}
th,td{text-align:right;padding:10px 12px;border-bottom:1px solid #ebeff3}th:first-child{text-align:left;padding-left:18px}
th{font-weight:550}thead th{font-size:13px;background:#f0f3f6;position:sticky;top:0}
tr.active{background:#e5f3ef;color:#075e53}tbody tr{cursor:pointer}tbody tr:hover{background:#ebf1fa}
footer{display:inline-block;margin:18px 26px 0 0}code{color:#243751;font-size:13px;overflow-wrap:anywhere}
@media(max-width:820px){main{padding:18px}article{grid-template-columns:1fr}section{padding:18px}.intro{margin:22px 0}}
@media(max-width:540px){.status{text-align:left}.status p{display:inline-block;margin:0 0 0 12px}
header span{display:none}.controls span{width:100%}svg text{font-size:17px}section{padding:16px}}
@media print{body{background:white}main{padding:0}.table{max-height:none}a,input{display:none}section{break-inside:avoid}}
"""

_JS = """
const slider = document.querySelector('input');
if (slider) {
  const rows = [...document.querySelectorAll('tbody tr')];
  const graphs = document.querySelectorAll('svg');
  const metrics = document.querySelectorAll('.legend b');
  let current = slider.value - 1;
  function select(index) {
    if (index === current) return;
    rows[current].classList.remove('active');
    rows[index].classList.add('active');
    slider.value = index + 1;
    document.querySelector('output').textContent = rows[index].firstChild.textContent.split(' ')[0];
    metrics.forEach(el => {
      el.textContent = rows[index].querySelector('[data-key="' + el.dataset.key + '"]').textContent;
    });
    graphs.forEach(svg => {
      svg.querySelector('.cursor').setAttribute('transform', 'translate(' + (48 + 432 * index / (rows.length-1)) + ',0)');
      svg.querySelectorAll('[data-index="' + current + '"]').forEach(dot =>
        dot.setAttribute('r', rows.length > 40 ? 0 : 2.8));
      svg.querySelectorAll('[data-index="' + index + '"]').forEach(dot => dot.setAttribute('r',5));
    });
    current = index;
  }
  slider.oninput = () => select(slider.value - 1);
  rows.forEach((row,i) => row.onclick = () => select(i));
  graphs.forEach(svg => {
    svg.onpointerdown = svg.onpointermove = event => {
      const box = svg.getBoundingClientRect();
      const f = ((event.clientX - box.left) * 504 / box.width - 48) / 432;
      select(Math.round(Math.min(1,Math.max(0,f)) * (rows.length-1)));
    };
  });
}
"""

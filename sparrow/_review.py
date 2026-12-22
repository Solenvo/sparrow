"""One-pass operating points and local prediction review for labeled splits."""
from __future__ import annotations

import base64
from collections import defaultdict
from contextlib import contextmanager
from io import BytesIO
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from PIL import Image, ImageDraw

from ._audit import _photo
from ._reports import write_report
from .datasets import _decode_coco_rle_to_bool
from .utils import _atomic_replace


@contextmanager
def _error_log(path):
    if path is None:
        yield None
        return
    path = Path(path).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as out:
        temp = Path(out.name)
        try:
            yield out
            out.close()
            _atomic_replace(temp, path)
        finally:
            out.close()
            temp.unlink(missing_ok=True)


def _counts(total, tp, fp):
    tp, fp, total = int(tp), int(fp), int(total)
    return dict(tp=tp, fp=fp, fn=total - tp, precision=tp / (tp + fp) if tp + fp else None,
                recall=tp / total if total else None)


def _errors(info, gt, pred, missed, extra, names, cutoff):
    boxes, classes = gt
    pb, scores, pc = pred
    return {
        "image_id": int(info["id"]), "file_name": info["file_name"], "conf": cutoff,
        "missed": [{"class": names[classes[i]], "xyxy": boxes[i].tolist()} for i in np.flatnonzero(missed)],
        "extra": [{"class": names[pc[i]], "xyxy": pb[i].tolist(), "score": float(scores[i])}
                  for i in np.flatnonzero(extra)],
    }


def review_predictions(result, images, folder, names, truth, preds, matches, *, floor, cutoff, size, nms_iou,
                       max_det, limit, path, previews, errors, annotations, masks, crowds):
    """Reuse the evaluator's score-ordered matching. Removing a suffix cannot change earlier matches."""
    suggested = (result.get("confidence") or {}).get("overall")
    if cutoff is None:
        cutoff = suggested["conf"] if suggested else max(.25, floor)
    cutoff = float(cutoff)
    # Include the exact validation cutoff, even between slider stops. Test stays fixed.
    steps = [cutoff]
    if path and result["split"] != "test":
        steps = sorted({cutoff, float(floor)} | {k / 100 for k in range(101) if k / 100 >= floor})
    start = steps.index(cutoff)
    levels = np.asarray(steps)
    fp32_levels = levels.astype(np.float32)
    totals = np.zeros(len(names), dtype=np.int64)
    hist = np.zeros((len(steps), len(names), 2), dtype=np.int64)
    groups = defaultdict(list)
    empty = ignored = 0
    alarm_bins = np.zeros(len(steps), dtype=np.int64)
    with _error_log(errors) as log:
        for info in images:
            iid = int(info["id"])
            _, labels = truth[iid]
            _, scores, classes = preds[iid]
            assigned = matches.get(iid, np.empty(0, dtype=np.int32))
            np.add.at(totals, labels, 1)
            use = assigned != -2
            # Integer histogram avoids a full detection array for each cutoff.
            # Compare at the decoder's precision. A float32 score of 0.70
            # otherwise falls just below the identical user-entered cutoff.
            grid = fp32_levels if scores.dtype == np.float32 else levels
            bins = np.searchsorted(grid, scores, side="right") - 1
            keep = use & (bins >= 0)
            np.add.at(hist, (bins[keep], classes[keep], (assigned[keep] == -1).astype(int)), 1)
            shown = bins >= start
            ignored += int((shown & ~use).sum())
            extra = shown & (assigned == -1)
            missed = np.ones(len(labels), dtype=bool)
            missed[assigned[shown & (assigned >= 0)]] = False
            if not len(labels) and not crowds.get(iid):
                empty += 1
                if keep.any():
                    alarm_bins[bins[keep].max()] += 1
            if log and (missed.any() or extra.any()):
                row = _errors(info, truth[iid], preds[iid], missed, extra, names, cutoff)
                log.write(json.dumps(row, allow_nan=False) + "\n")
            if path and previews:
                # Mix misses that a threshold can recover, categorical failures, extra
                # detections and successful examples, even on very imbalanced datasets.
                if extra.any():
                    group, rank = "extra", -float(scores[extra].max())
                elif missed.any():
                    below = scores[~shown & (assigned >= 0)]
                    group, rank = ("below", -float(below.max())) if below.size else ("miss", -int(missed.sum()))
                else:
                    group, rank = "other", -len(labels)
                groups[group].append((rank, iid, info))

    curves = hist[::-1].cumsum(axis=0)[::-1]
    alarms = alarm_bins[::-1].cumsum()[::-1]
    row = curves[start]
    point = dict(conf=cutoff, iou=.5, nms_iou=nms_iou, ignored=ignored, empty_images=empty,
                 false_alarm_images=int(alarms[start]),
                 imgsz=size, max_det=max_det, score_floor=floor, **_counts(totals.sum(), *row.sum(axis=0)))
    point["per_class"] = {name: _counts(totals[i], *row[i]) for i, name in enumerate(names)}
    result["operating_point"] = point
    if errors:
        result["errors"] = str(Path(errors).expanduser())
    if not path:
        return

    for pool in groups.values():
        pool.sort(reverse=True)
    selected = {}
    while len(selected) < previews and any(groups.values()):
        for key in ("below", "extra", "miss", "other"):
            if groups[key] and len(selected) < previews:
                _, iid, info = groups[key].pop()
                selected[iid] = info
    by_id = defaultdict(list)
    if selected and annotations is not None:
        for pred in masks:
            if int(pred["image_id"]) in selected:
                by_id[int(pred["image_id"])].append(pred)

    cases = []
    for iid, info in selected.items():
        boxes, labels = truth[iid]
        pb, scores, classes = preds[iid]
        photo = _photo(folder, info)
        width, height = photo.size
        photo.thumbnail((880, 660), Image.Resampling.LANCZOS)
        case = dict(file=Path(info["file_name"]).name, width=width, height=height, fp32=scores.dtype == np.float32,
                    photo=_encode(photo, "JPEG", quality=86, exif=b""),
                    labels=[[int(c), *b.tolist()] for c, b in zip(labels, boxes)],
                    detections=[[int(c), float(s), int(m), *b.tolist()] for c, s, m, b in
                                zip(classes, scores, matches.get(iid, ()), pb) if m != -2])
        if annotations is not None:
            case["truth"] = _mask_layer(annotations[iid], (width, height), photo.size, "#ffcb5b")
            case["masks"] = [[float(m["score"]), _mask_layer([m], (width, height), photo.size, "#66d9ff")]
                             for m in by_id[iid]]
        cases.append(case)

    payload = dict(names=names, steps=steps, start=start, curves=curves.tolist(), empty=empty,
                   floor=floor, scorer=result["scorer"], mode=result["mode"], size=size, nms=nms_iou,
                   split=result["split"], maxDet=max_det, limit=limit,
                   boxAP=result["mAP50_95"],
                   alarms=alarms.tolist(), unmet=bool(result.get("confidence") and not suggested),
                   totals=totals.tolist(), cases=cases, maskAP=result.get("mask_mAP50_95"))
    title = {"val": "Validation", "train": "Training", "test": "Test"}.get(result["split"], result["split"])
    subtitle = (f'{title} set · {len(images):,} images · {size} × {size} · {result["scorer"]} · '
                f'{result["backend"]}')
    # Dataset strings go only through textContent. No remote assets or local file paths.
    script = "const data=" + json.dumps(payload, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    result["review"] = write_report(path, "Evaluation", "Prediction review", subtitle, _BODY,
                                    css=_CSS, script=script + ";\n" + _SCRIPT)


def _encode(photo, kind, **kwargs):
    buf = BytesIO()
    photo.save(buf, format=kind, **kwargs)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _mask_layer(anns, original, small, color):
    alpha = Image.new("L", small)
    for ann in anns:
        seg = ann.get("segmentation")
        if isinstance(seg, list):
            for poly in seg:
                if isinstance(poly, list) and len(poly) >= 6 and len(poly) % 2 == 0:
                    coords = [v * small[i % 2] / original[i % 2] for i, v in enumerate(poly)]
                    ImageDraw.Draw(alpha).polygon(coords, fill=255)
        elif isinstance(seg, dict) and seg.get("size") == list(original[::-1]):
            bitmap = _decode_coco_rle_to_bool(seg)
            if bitmap is not None:
                alpha.paste(255, mask=Image.fromarray(bitmap).resize(small))
    if not alpha.getbbox():
        return None
    layer = Image.new("RGBA", small, color)
    layer.putalpha(alpha)
    return _encode(layer, "PNG")


_BODY = """
<section class="summary">
  <div>
    <div class="line"><label for="cut">Confidence</label><output id="value" for="cut"></output></div>
    <input id="cut" type="range" min="0" step="1">
    <div class="line"><small id="hint"></small><button id="reset">Reset</button></div>
  </div>
  <div>
    <div id="stats" aria-live="polite"></div>
    <div class="bar" aria-hidden="true"><div id="found"></div></div>
    <small id="explain"></small>
  </div>
</section>
<p id="unmet" class="note" hidden>No cutoff reached your precision target. The counts show the selected confidence.</p>
<section id="examples" hidden>
  <div class="line"><h2>Look closer</h2><div class="tools">
    <button id="recover" hidden></button>
    <select id="filter" aria-label="Filter examples"><option value="all">All examples</option>
      <option value="miss">Missed</option><option value="extra">Extra</option><option value="hit">Matched</option>
    </select>
    <select id="layer" aria-label="Show overlays"><option value="both">Labels + model</option>
      <option value="labels">Labels only</option><option value="model">Model only</option>
      <option value="off">Original photo</option></select>
    <button id="mode" hidden>See masks</button>
  </div></div>
  <div class="viewer">
    <div>
      <div id="stage"></div>
      <div class="line caption"><strong id="file"></strong>
        <span><i></i>Label <i></i>Model</span>
      </div>
      <div id="objects"></div>
    </div>
    <div id="rail" aria-label="Example photos"></div>
  </div>
  <p id="sample"></p>
</section>
<h2>By class</h2>
<div class="scroll"><table>
  <thead><tr><th>Class</th><th>Labeled</th><th>Matched</th><th>Missed</th><th>Extra</th><th>Precision</th><th>Recall</th></tr></thead>
  <tbody id="rows"></tbody>
</table></div>
<p id="empty"></p>
<p id="method"></p>
<section id="settings">
  <h2>Use this cutoff</h2>
  <p>Copy the full value to reproduce these counts. The first line is for Python and the second is for
     <code>sparrow val</code>. Keep the same images, model and backend.</p>
  <pre id="commands"></pre>
  <p>For predictions, use <code id="predict"></code>. Check the exported model on validation before deploying.
     The decoder and image resize can affect scores.</p>
</section>
<noscript>Enable JavaScript locally to use this interactive review.</noscript>
"""

_CSS = """
.line,#stats,.caption span{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap}
h1{font-size:clamp(28px,4vw,40px);margin-top:24px}
.summary,.viewer{display:grid;grid-template-columns:1fr 2fr;gap:5%}
.summary{margin:22px 0 0;padding:18px 0;border-block:1px solid #dfe4ec;align-items:center}
#settings{margin-bottom:20px;font-size:14px}
#settings pre{white-space:pre-wrap;overflow-wrap:anywhere}
.summary label{font-weight:600}output{color:#214fb0;font-size:19px;font-weight:650}
input{display:block;width:100%;margin:0;accent-color:#2256c1;cursor:pointer;height:36px}
#reset{padding:0 6px;color:#234d98;border:none;font-size:14px;min-height:28px}
#reset:hover{text-decoration:underline}
#stats{gap:6px;line-height:1.3}
#stats b{font-size:clamp(20px,2.1vw,30px);letter-spacing:-.04em;display:block;font-weight:600}
.bar{margin:12px 0 6px;height:7px;background:#e6eaf0;border-radius:4px;overflow:hidden}
#found{height:100%;background:#3562bc}
.line h2{margin:0}#examples .tools{gap:8px}#examples select,#mode{font-size:14px}
.viewer{margin:16px 0;grid-template-columns:minmax(0,1fr) 294px;gap:24px}
#stage{aspect-ratio:1.65;position:relative;background:#eff2f6;border-radius:9px;overflow:hidden;display:grid;place-items:center}
#stage>*{position:absolute;width:100%;height:100%;object-fit:contain}
#stage .overlay{opacity:.55}
.caption{margin:12px 0 4px;gap:4px;color:#465368;font-size:14px}
.caption span{gap:6px}.caption i{width:15px;height:9px;border-radius:2px;background:#f6bf43}
.caption i+i{margin-left:10px;background:#45c1f1}
#objects,#sample,#method{color:#54637a;font-size:14px}
#objects{max-height:86px;overflow:auto}
#recover{color:#244fae;border:0;padding:0 6px;font-size:14px}
#recover:hover{text-decoration:underline}
#rail{display:flex;flex-direction:column;gap:8px;height:0;min-height:100%;overflow:auto;padding-right:3px}
#rail button{display:flex;flex-shrink:0;align-items:center;gap:12px;text-align:left;padding:7px;font-size:14px;line-height:1.5;border-color:transparent}
#rail button:hover{background:#f3f6fa}#rail button[aria-pressed=true]{border-color:#5074bd;background:#f2f6ff}
#rail img{width:80px;height:66px;object-fit:cover;border-radius:4px}
#rail small{display:block;font-size:13px}
#sample,#method{max-width:95ch}
#empty{margin-bottom:8px}
@media(max-width:850px){
.summary,.viewer{grid-template-columns:100%;gap:16px}.summary{margin-top:20px;padding:18px 0}
#rail{flex-direction:row;height:auto;min-height:0;padding:0 0 6px}
#rail button{flex:0 0 168px;display:block}#rail img{width:100%;height:80px}
#stage{aspect-ratio:1.22}.tools{width:100%}#examples select{max-width:56%;padding:6px}
}
@media(max-width:490px){#stats small{font-size:12px}#stats b{font-size:18px}.line{gap:4px}#hint{max-width:80%}}
"""

_SCRIPT = r"""
const $ = id => document.getElementById(id);
const {steps, cases, names, totals, curves, start} = data;
const percent = (n, d) => d ? (100*n/d).toFixed(1)+'%' : '—';
const label = v => v.toFixed(2);
const make = (tag, text) => {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  return node;
};
const image = (encoded, kind='jpeg') => {
  const node = make('img');
  node.src = 'data:image/'+kind+';base64,'+encoded;
  node.alt = '';
  return node;
};
const cutoffFor = (item, value) => item.fp32 ? Math.fround(value) : value;
let selected=0, masks=false, threshold=steps[start];
const slider=$('cut');
slider.max=steps.length-1;
slider.value=start;
const locked=steps.length===1;
slider.hidden=$('reset').hidden=locked;
$('unmet').hidden=!data.unmet;
$('hint').textContent=locked ? 'Fixed for this evaluation.' : 'Lower it to include more predictions.';
$('mode').hidden=!cases.some(item => item.truth || item.masks?.length);
$('examples').hidden=!cases.length;
$('method').textContent='Boxes match one label of the same class at IoU 0.50 or higher, in descending score order. Unmatched boxes covered by a same-class crowd are ignored. A dash means there is no denominator. ' +
  'Box AP '+data.boxAP.toFixed(2)+(data.maskAP==null ? '' : ' and mask AP '+data.maskAP.toFixed(2))+
  ' use scores down to '+data.floor+' across IoU 0.50–0.95. Moving the slider leaves AP unchanged.';
function results() {
  const k=Number(slider.value);
  threshold=steps[k];
  $('value').textContent=Number(label(threshold))===threshold ? label(threshold) : String(+threshold.toPrecision(6));
  $('value').title=String(threshold);
  const args = {split:data.split, scorer:data.scorer, mode:data.mode, imgsz:data.size, conf:data.floor,
                max_det:data.maxDet, review_conf:threshold};
  if(data.limit) args.limit=data.limit;
  if(data.nms!=null) args.iou=data.nms;
  const entries = Object.entries(args);
  $('commands').textContent='model.val(data=dataset, '+entries.map(([key,v])=>key+'='+JSON.stringify(v)).join(', ')+')\n\n'+
    entries.map(([key,v])=>'--'+key.replaceAll('_','-')+' '+v).join(' ');
  $('predict').textContent='conf='+threshold;
  slider.setAttribute('aria-valuetext', $('value').textContent);
  let matched=0, extra=0, total=0;
  $('rows').replaceChildren();
  curves[k].forEach(([tp,fp],i) => {
    const n=totals[i], row=make('tr');
    matched+=tp; extra+=fp; total+=n;
    for(const v of [names[i],n,tp,n-tp,fp,percent(tp,tp+fp),percent(tp,n)]) row.append(make('td',v));
    $('rows').append(row);
  });
  $('stats').replaceChildren();
  for(const [name,value] of [['Matched',matched],['Missed',total-matched],['Extra',extra],
                            ['Precision',percent(matched,matched+extra)],['Recall',percent(matched,total)]]) {
    const stat=make('div');
    stat.append(make('small',name),make('b',value));
    $('stats').append(stat);
  }
  $('found').style.width=(total ? 100*matched/total : 0)+'%';
  const delta=(i,n)=>{const d=n-curves[start].reduce((v,r)=>v+r[i],0);return d>0?'+'+d:d;};
  $('explain').textContent=k===start ? matched+' of '+total+' labeled objects found across all images.' :
    delta(0,matched)+' matched · '+delta(1,extra)+' extra compared with the initial cutoff.';
  $('empty').textContent=data.empty ? data.alarms[k]+' of '+data.empty+' images with no labels triggered a detection.' :
    'This split has no unlabeled scenes to measure false alarms on empty backgrounds.';
  if(cases.length) gallery();
}
function gallery() {
  const rail=$('rail'), visible=[];
  const scroll=[rail.scrollLeft,rail.scrollTop];
  rail.replaceChildren();
  cases.forEach((item,i) => {
    const kept=item.detections.filter(p=>p[1]>=cutoffFor(item,threshold)), hit=kept.filter(p=>p[2]>=0).length;
    const miss=item.labels.length-hit, extra=kept.length-hit;
    if(!({all:true,miss,extra,hit}[$('filter').value])) return;
    visible.push(i);
    const button=make('button'), desc=make('span',item.file);
    desc.append(make('small',miss||extra ? miss+' missed · '+extra+' extra' : hit ? hit+' matched' : 'No boxes'));
    button.append(image(item.photo),desc);
    button.onclick=()=>{selected=i; show();};
    button.dataset.index=i;
    rail.append(button);
  });
  if(!visible.includes(selected)) selected=visible[0];
  rail.scrollTo(...scroll);
  show();
}
function show() {
  const stage=$('stage'), item=cases[selected], lines=[];
  stage.replaceChildren();
  $('file').textContent=item?.file || '';
  $('objects').textContent='';
  $('recover').hidden=true;
  $('sample').textContent='Showing '+cases.length+' examples selected at the initial cutoff. Counts above cover the entire evaluated split.'+
    (masks?' Mask scores can differ from box scores. The overlay uses each mask’s own score.':'');
  if(!item) {stage.textContent='No example matches this filter.';return;}
  for(const button of $('rail').children) button.setAttribute('aria-pressed', Number(button.dataset.index)===selected);
  const photo=image(item.photo);
  photo.alt=item.file;
  stage.append(photo);
  const choice=$('layer').value;
  const cutoff=cutoffFor(item,threshold);
  const labels=choice==='labels'||choice==='both', model=choice==='model'||choice==='both';
  if(masks) {
    const overlay=encoded=>{
      if(!encoded) return;
      const node=image(encoded,'png');
      node.className='overlay';
      stage.append(node);
    };
    if(labels) overlay(item.truth);
    if(model) for(const [score,img] of item.masks||[]) if(score>=cutoff) overlay(img);
    return;
  }
  const svg=document.createElementNS('http://www.w3.org/2000/svg','svg');
  svg.setAttribute('viewBox','0 0 '+item.width+' '+item.height);
  function draw([left,top,right,bottom],truth,caption) {
    const r=document.createElementNS(svg.namespaceURI,'rect');
    const x=Math.max(0,left), y=Math.max(0,top);
    const attrs={x,y,width:Math.max(0,Math.min(item.width,right)-x),height:Math.max(0,Math.min(item.height,bottom)-y),
                 fill:'none',stroke:truth?'#ffcb5b':'#66d9ff','stroke-width':truth?3:2.5,'vector-effect':'non-scaling-stroke'};
    if(truth) attrs['stroke-dasharray']='7 4';
    for(const [key,value] of Object.entries(attrs)) r.setAttribute(key,value);
    const title=document.createElementNS(svg.namespaceURI,'title');
    title.textContent=caption;
    r.append(title);
    svg.append(r);
  }
  const hits=new Set();
  const below=Math.max(-1,...item.detections.filter(p=>p[1]<cutoff && p[2]>=0).map(p=>p[1]));
  if(!locked && below>=cutoffFor(item,steps[0]) && $('filter').value==='all' && model) {
    const idx=steps.filter(s=>cutoffFor(item,s)<=below).length-1;
    $('recover').hidden=false;
    $('recover').textContent='Show another match at '+(+steps[idx].toPrecision(6));
    $('recover').onclick=()=>{slider.value=idx;results();};
  }
  for(const [c,score,gt,...box] of item.detections) {
    if(score<cutoff) continue;
    hits.add(gt);
    const text=names[c]+' '+label(score)+(gt<0?' (extra)':'');
    if(model) {draw(box,false,text);lines.push(text);}
  }
  item.labels.forEach(([c,...box],i)=>{
    if(!labels)return;
    const text=names[c]+(hits.has(i)?' (label)':' (missed)');
    draw(box,true,text);
    if(!hits.has(i)||!model) lines.push(text);
  });
  stage.append(svg);
  $('objects').textContent=lines.join(' · ');
}
slider.oninput=results;
$('reset').onclick=()=>{slider.value=start;results();};
$('filter').onchange=gallery;
$('layer').onchange=show;
$('mode').onclick=()=>{masks=!masks;$('mode').textContent=masks?'See boxes':'See masks';show();};
results();
"""

"""Label checks, optional image comparison and a local inspection sheet."""
from __future__ import annotations

import base64
from collections import Counter, defaultdict
from hashlib import sha256
from html import escape
from io import BytesIO
import json
import math

import numpy as np
from PIL import Image, ImageColor

from .data import orient_image
from .datasets import _decode_coco_rle_to_bool
from ._reports import write_report


# A finding describes what happened at import, or something worth reviewing.
_LABELS = {
    "missing_path": "Missing paths skipped in the image list",
    "repeated_path": "Repeated paths counted once during import",
    "unreadable": "Unreadable or missing image",
    "invalid_row": "Invalid numbers or class ID. Training cannot read this row.",
    "skipped_shape": "YOLO rows skipped because the field count is invalid",
    "skipped_size": "YOLO rows skipped because a side was under half a pixel after clipping",
    "clipped": "YOLO rows clipped to the image boundary",
    "extra_class": "YOLO rows with class IDs beyond the supplied names",
    "missing_label": "Missing YOLO label file. The image counts as background.",
    "missing_mask": "Box without a mask in a split that also contains masks",
    "dimensions": "Image size disagrees with annotation dimensions",
    "invalid_box": "Invalid or empty box",
    "bounds": "Box extends outside the image",
    "unknown_class": "Unknown class ID",
    "orphan": "Annotation without a matching image record",
    "duplicate_id": "Repeated image ID",
    "duplicate_label": "Repeated label on one image",
    "conflicting_class": "Same box with different classes",
    "cross_split": "Identical pixels in different splits",
    "duplicate": "Identical pixels within a split",
    "conflicting_labels": "Different boxes or classes on identical photos",
    "near_cross_split": "Visually similar photos in different splits",
    "near_duplicate": "Visually similar photos within a split",
    "tiny": "Very small object at this input size",
}


def _photo(folder, info):
    with Image.open(folder / info["file_name"]) as src:
        return orient_image(src, info).convert("RGB")


class _Index:
    """One exact representative per split. Bounded difference-hash lookup for similar scenes."""

    def __init__(self):
        self.exact = defaultdict(dict)
        self.bands = defaultdict(list)
        self.truncated = False
        self.checked = 0

    def add(self, photo, ref, signature, flag):
        self.checked += 1
        key = photo.size, sha256(photo.tobytes()).digest()
        split = ref[0]
        matches = self.exact[key]
        for sp, (other, labels) in matches.items():
            flag("duplicate" if sp == split else "cross_split", other=other)
            if signature != labels:
                flag("conflicting_labels", other=other)
        if matches:
            matches.setdefault(split, (ref, signature))
            return
        matches[split] = ref, signature
        # Flat images give large, meaningless neighborhoods.
        thumb = photo.resize((16, 16), Image.Resampling.BILINEAR)
        gray = np.asarray(thumb.convert("L"))
        if int(gray.max()) - int(gray.min()) < 16:
            return
        pixels = np.asarray(thumb, dtype=np.int16)
        grid = np.asarray(photo.convert("L").resize((9, 8), Image.Resampling.BILINEAR))
        bits = int.from_bytes(np.packbits(grid[:, 1:] > grid[:, :-1]).tobytes(), "big")
        ratio = photo.width / photo.height
        best = {}
        visited = set()
        for i in range(5):
            bucket = self.bands[i, (bits >> (13 * i)) & 8191]
            for other_bits, aspect, other_pixels, other in bucket:
                if other in visited:
                    continue
                visited.add(other)
                if (bits ^ other_bits).bit_count() > 5 or abs(ratio / aspect - 1) > .05:
                    continue
                error = float(np.abs(pixels - other_pixels).mean())
                if error <= 10 and (other[0] not in best or error < best[other[0]][0]):
                    best[other[0]] = error, other
            if len(bucket) < 64:
                bucket.append((bits, ratio, pixels, ref))
            else:
                self.truncated = True
        for sp, (_, other) in best.items():
            flag("near_duplicate" if sp == split else "near_cross_split", other=other)


def _box(ann):
    try:
        x, y, w, h = map(float, ann["bbox"])
        if w > 0 and h > 0 and all(map(math.isfinite, (x, y, w, h, x+w, y+h))):
            return x, y, w, h
    except (KeyError, TypeError, ValueError):
        pass
    return None


def inspect_dataset(ds, imgsz, deep, output, previews, *, training=None, limit_val=None):
    if type(imgsz) is not int or imgsz < 1:
        raise ValueError("imgsz must be a positive integer.")
    if type(previews) is not int or previews < 0:
        raise ValueError("previews must be a nonnegative integer.")
    budget = previews if output else 0
    index = _Index() if deep else None
    names = dict(zip(ds.category_ids, ds.class_names))
    reports, tips, examples = {}, [], {}
    counts, findings = Counter(), defaultdict(list)
    candidates, samples = defaultdict(list), []
    for split, spec in ds.splits.items():
        if training is not None and split != "train" and (split != "val" or not deep):
            continue
        issues, classes = Counter(), Counter()
        for code, paths in (spec.skipped_paths or {}).items():
            if paths:
                issues[code] += len(paths)
                counts[code] += len(paths)
                for file in paths[:100-len(findings[code])]:
                    findings[code].append({"split": split, "file": file, "count": 1})
        ratios = []
        empty = panoramic = n = ignored = 0
        if training is not None and split == "train":
            images, by_image, crowds = training.images, training.annotations, training.crowd_annotations
        else:
            raw = json.loads(spec.annotations_json.read_text(encoding="utf-8"))
            images = raw["images"]
            if training is not None and limit_val:
                images = sorted(images, key=lambda x: x["id"])[:limit_val]
            by_image, crowds = defaultdict(list), defaultdict(list)
            for ann in raw["annotations"]:
                dst = crowds if ann.get("iscrowd") or ann.get("ignore") else by_image
                dst[ann["image_id"]].append(ann)
            del raw
        ids = set()
        picks = set(np.linspace(0, len(images)-1, min(len(images), budget), dtype=int))
        for i, info in enumerate(images):
            iid = info["id"]
            ref = split, info["file_name"]
            labels = by_image.get(iid, ())
            group = crowds.get(iid, ())
            ignored += len(group)
            n += len(labels)
            empty += int(not labels and not group)
            iw, ih = float(info.get("width", 0)), float(info.get("height", 0))
            size = max(1, iw, ih)
            panoramic += int(iw >= 1600 and iw >= 1.5 * ih)

            def flag(code, count=1, other=None):
                counts[code] += count
                issues[code] += count
                previous = findings[code][-1] if findings[code] else None
                if previous and not other and (previous["split"], previous["file"]) == ref:
                    previous["count"] += count
                elif len(findings[code]) < 100:
                    row = {"split": split, "file": ref[1], "count": count}
                    if other:
                        row.update(other_split=other[0], other_file=other[1])
                    findings[code].append(row)
                if budget and len(candidates[code]) < budget and (not candidates[code] or candidates[code][-1][0] != ref):
                    candidates[code].append((ref, other))

            if iid in ids:
                flag("duplicate_id")
            ids.add(iid)
            imported = info.get("sparrow_import", {})
            for code, count in imported.items():
                if code in _LABELS and type(count) is int and count > 0:
                    flag(code, count)
            seen = set()
            boxes = {}
            for ann in labels:
                cid = ann["category_id"]
                classes[cid] += 1
                if spec.has_masks and not ann.get("segmentation"):
                    flag("missing_mask")
                if cid not in names:
                    flag("unknown_class")
                box = _box(ann)
                if box is None:
                    flag("invalid_box")
                    continue
                x, y, w, h = box
                if min(x, y) < -.01 or x+w > iw+.01 or y+h > ih+.01:
                    flag("bounds")
                if (cid, box) in seen:
                    flag("duplicate_label")
                elif box in boxes and cid != boxes[box]:
                    flag("conflicting_class")
                seen.add((cid, box))
                boxes[box] = cid
                ratios.append(max(w / h, h / w))
                if min(w, h) * imgsz / size < 8 and math.sqrt(w*h) * imgsz / size < 12:
                    flag("tiny")
            if index and not imported.get("unreadable"):
                try:
                    photo = _photo(spec.images_dir, info)
                    if photo.size != (iw, ih):
                        flag("dimensions")
                    index.add(photo, ref, frozenset(seen), flag)
                except (OSError, ValueError, Image.DecompressionBombError):
                    flag("unreadable")
            if budget:
                if i in picks:
                    samples.append(ref)
                if i in picks or any(rows[-1][0] == ref for rows in candidates.values()):
                    examples[ref] = (spec.images_dir, info, labels)
        if training is None:
            orphan = sum(len(rows) for key, rows in by_image.items() if key not in ids)
            if orphan:
                counts["orphan"] += orphan
                issues["orphan"] += orphan
        total = len(images)
        reports[split] = dict(
            images=total, instances=n, ignored_instances=ignored, empty_images=empty,
            empty_pct=round(100*empty/max(total, 1), 2),
            panoramic_pct=round(100*panoramic/max(total, 1), 2),
            tiny_boxes_lt8px_pct=round(100*issues["tiny"]/max(n, 1), 2),
            aspect_ratio_p90=round(float(np.percentile(ratios, 90)), 2) if ratios else 1.,
            has_masks=spec.has_masks, issues=dict(issues),
            per_class={names.get(k, str(k)): v for k, v in sorted(classes.items())})
        if split == "train":
            if total and empty < .01 * total:
                tips.append("Fewer than 1% of training photos are empty. If empty scenes are common in use, "
                            "include some verified background photos.")
            if empty and empty >= .25 * total:
                tips.append("At least a quarter of the training photos have no labels. Check for missing "
                            "annotations before treating them as background.")
            if panoramic >= .05 * total and panoramic:
                tips.append("For wide scenes, compare tiled inference with a single prediction.")
            if issues["tiny"]:
                tips.append(f"At {imgsz} px, {issues['tiny']:,} training boxes have a side below 8 px and an area "
                            "below 144 px². Inspect them before increasing the input size.")
        if issues["missing_mask"]:
            tips.append(f"Some {split} objects have only boxes. Finish their masks for segmentation "
                        "or choose task='detect' to train on all boxes.")
        missing = [v for k, v in names.items() if k not in classes]
        if missing:
            tips.append(f"No {split} labels for " + ", ".join(missing[:8]) + (" and more." if len(missing)>8 else "."))
        del images, by_image, crowds

    has_masks = ds.splits["train"].has_masks if "train" in ds.splits else ds.has_masks
    report = dict(dataset=ds.name, root=str(ds.root), imgsz=imgsz, num_classes=len(names),
                  class_names=ds.class_names, recommended_task="segment" if has_masks and not counts["missing_mask"] else "detect",
                  splits=reports, recommendations=tips, issues=dict(counts), findings=dict(findings),
                  issue_labels={k: _LABELS[k] for k in counts}, findings_limit_per_issue=100,
                  deep=deep, compared_images=index.checked if index else 0,
                  similarity_buckets_capped=bool(index and index.truncated))
    if output:
        picked = _choose(candidates, samples, budget)
        _complete_pairs(ds, examples, picked)
        report["report"] = _render(output, report, picked, examples, names)
    return report


def _choose(candidates, samples, budget):
    chosen = {}
    groups = sorted(candidates, key=lambda k: (not k.endswith("cross_split"), k == "tiny"))
    for i in range(budget):
        for code in groups:
            if i < len(candidates[code]):
                ref, other = candidates[code][i]
                for item in (other, ref):
                    if item and (item in chosen or len(chosen) < budget):
                        chosen.setdefault(item, set()).add(code)
    for ref in samples:
        if len(chosen) < budget:
            chosen.setdefault(ref, set())
    return chosen


def _complete_pairs(ds, examples, picked):
    # A match may reference an earlier split. Reload only if we need a second thumbnail.
    for split, spec in ds.splits.items():
        missing = {file for sp, file in picked if sp == split and (sp, file) not in examples}
        if missing:
            raw = json.loads(spec.annotations_json.read_text(encoding="utf-8"))
            labels = {}
            for im in raw["images"]:
                if im["file_name"] in missing:
                    rows = labels[im["id"]] = []
                    examples[split, im["file_name"]] = spec.images_dir, im, rows
            for row in raw["annotations"]:
                if row["image_id"] in labels and not row.get("ignore") and not row.get("iscrowd"):
                    labels[row["image_id"]].append(row)
            del raw


def _preview(example, names):
    folder, info, labels = example
    try:
        photo = _photo(folder, info)
    except (OSError, ValueError, Image.DecompressionBombError):
        return "<span>Image unavailable</span>"
    w, h = photo.size
    photo.thumbnail((800, 600), Image.Resampling.LANCZOS)
    buf = BytesIO()
    photo.save(buf, format="JPEG", quality=86, exif=b"")
    src = base64.b64encode(buf.getvalue()).decode("ascii")
    svg = []
    for ann in labels[:100]:
        box = _box(ann)
        if box is None:
            continue
        x, y, width, height = box
        cid = ann["category_id"]
        color = ("#ffce52", "#69deff", "#ff96b4", "#c5b2ff")[int(cid) % 4]
        label = escape(str(names.get(cid, cid)))
        seg = ann.get("segmentation")
        if isinstance(seg, dict) and seg.get("size") == [h, w]:
            mask = _decode_coco_rle_to_bool(seg)
            if mask is not None:
                overlay = Image.new("RGBA", photo.size, ImageColor.getrgb(color))
                overlay.putalpha(Image.fromarray(mask).resize(photo.size).convert("L"))
                layer = BytesIO()
                overlay.save(layer, format="PNG")
                encoded = base64.b64encode(layer.getvalue()).decode("ascii")
                svg.append(f'<image width="{w}" height="{h}" opacity=".28" href="data:image/png;base64,{encoded}"/>')
        if isinstance(seg, list):
            for poly in seg:
                if isinstance(poly, list) and all(type(p) in (float, int) and math.isfinite(p) for p in poly):
                    pts = " ".join(f"{p:.2f}" for p in poly)
                    svg.append(f'<polygon points="{pts}" fill="{color}" opacity=".28"/>')
        svg.append(f'<rect x="{x}" y="{y}" width="{width}" height="{height}" stroke="{color}" '
                   f'fill="none" stroke-width="2" vector-effect="non-scaling-stroke"><title>{label}</title></rect>')
        if len(labels) <= 12:
            unit = max(w, h*4/3) / 400
            left, top = max(x + 5*unit, 4*unit), max(16*unit, y - 6*unit if y > 24*unit else y + 17*unit)
            svg.append(f'<text x="{left}" y="{top}" font-size="{14*unit}" fill="white" '
                       f'stroke="#0a1125" stroke-width="{3*unit}" paint-order="stroke" font-weight="600">{label}</text>')
    return (f'<img alt="" src="data:image/jpeg;base64,{src}"><svg viewBox="0 0 {w} {h}" '
            f'aria-hidden="true">{"".join(svg)}</svg>')


def _render(output, report, picked, examples, names):
    splits, counts = report["splits"], report["issues"]
    total = sum(v["images"] for v in splits.values())
    sub = (f'{total:,} images  ·  {len(names):,} {"class" if len(names)==1 else "classes"}  ·  '
           f'{report["imgsz"]} px  ·  ' + ("Labels and image comparison" if report["deep"] else "Label check"))
    body = []
    if counts.get("cross_split") or counts.get("near_cross_split"):
        body.append('<div class="note"><b>Check the split before trusting validation scores.</b>'
                    '<p>Keep copies of the same photo together. Review similar scenes by eye.</p></div>')
    if picked:
        body.append('<h2>Examples</h2><div class="tools"><select aria-label="Filter examples">'
                    '<option value="">All examples</option>')
        for sp in splits:
            if any(k[0] == sp for k in picked):
                body.append(f'<option value="{escape(sp)}">{escape(sp.title())}</option>')
        for code in counts:
            if any(code in codes for codes in picked.values()):
                body.append(f'<option value="{code}">{_LABELS[code]}</option>')
        body.append('</select><label><input type="checkbox" checked> Show labels</label></div><div class="gallery">')
        for ref, codes in picked.items():
            sp, file = ref
            example = examples[ref]
            titles = sorted({str(names.get(a["category_id"], a["category_id"])) for a in example[2]})
            caption = ", ".join(titles[:4]) or "No active labels"
            if len(titles) > 4:
                caption += f" +{len(titles)-4}"
            why = ("Different labels on identical photos" if "conflicting_labels" in codes else
                   " · ".join(_LABELS[k] for k in sorted(codes)))
            body.append(f'<figure data-filter="{escape(sp)} {" ".join(sorted(codes))}">'
                        f'<button type="button" class="photo" aria-label="Enlarge {escape(file)}">'
                        f'{_preview(example, names)}</button><figcaption><small>{escape(sp.title())}</small>'
                        f'<b>{escape(file)}</b><p>{len(example[2])} {"label" if len(example[2])==1 else "labels"} · {escape(caption)}</p>'
                        f'<span>{why}</span></figcaption></figure>')
        body.append('</div><dialog><button type="button">Close</button><div></div></dialog>')
    body.append('<h2>Split details</h2><div class="scroll"><table><thead><tr><th>Split</th>'
                '<th>Images</th><th>Instances</th><th>Empty images</th><th>Ignored instances</th>'
                '<th>Tiny boxes</th></tr></thead><tbody>')
    for sp, row in splits.items():
        body.append(f'<tr><td>{escape(sp.title())}</td>' + "".join(
            f'<td>{row[k]:,}</td>' for k in ("images", "instances", "empty_images", "ignored_instances"))
            + f'<td>{row["tiny_boxes_lt8px_pct"]:.1f}%</td></tr>')
    body.append('</tbody></table></div><h2>Labels by class</h2><div class="scroll">'
                '<table><thead><tr><th>Class</th>' + ''.join(f'<th>{escape(s.title())}</th>' for s in splits)
                + '</tr></thead><tbody>')
    for name in names.values():
        body.append(f'<tr><td>{escape(str(name))}</td>' + ''.join(
            f'<td>{row["per_class"].get(name, 0):,}</td>' for row in splits.values()) + '</tr>')
    body.append('</tbody></table></div><h2>What to review</h2>')
    for code, desc in _LABELS.items():
        if counts.get(code):
            rows = report["findings"].get(code, [])
            body.append(f'<h3>{desc} ({counts[code]:,})</h3><div class="files">')
            for row in rows:
                text = f'{row["split"]}/{row["file"]}'
                if "other_file" in row:
                    text += f' ↔ {row["other_split"]}/{row["other_file"]}'
                if row["count"] > 1:
                    text += f' × {row["count"]}'
                body.append(f'<p>{escape(text)}</p>')
            if len(rows) == 100:
                body.append('<p>Showing the first 100 entries.</p>')
            body.append('</div>')
    if not counts:
        body.append("<p>No issues found in these checks.</p>")
    body.extend(f'<p class="tip">{escape(tip)}</p>' for tip in report["recommendations"])
    note = (f'Compared {report["compared_images"]:,} decoded photos. Similarity uses small thumbnails '
            'and can miss crops or other edits.' if report["deep"] else
            'Use --deep to check for repeated photos.')
    if report["similarity_buckets_capped"]:
        note += " Some very common patterns had too many matches to compare them all."
    body.append(f'<p class="note">{note}</p>')
    css = _CSS
    if any("duplicate" in k or k.endswith("cross_split") for k in counts):
        css += "@media(min-width:1000px){.gallery{grid-template-columns:repeat(4,minmax(0,1fr))}}"
    return write_report(output, "Dataset review", report["dataset"], sub,
                        "".join(body), css=css, script=_JS if picked else "")


_CSS = """
.gallery{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:22px;margin:18px 0}
.tools{justify-content:space-between}select{max-width:100%}input{accent-color:#294e96}
figure{margin:0}.photo{position:relative;display:grid;place-items:center;isolation:isolate;
 width:100%;aspect-ratio:4/3;background:#eff2f6;border:0;padding:0;cursor:zoom-in}
.photo img,.photo svg{position:absolute;width:100%;height:100%;inset:0;object-fit:contain}
.photo svg{filter:drop-shadow(0 1px 1px #0006)}.off svg{display:none}
figcaption{padding:10px 0 0;font-size:14px}figcaption b{font-weight:600}
figcaption small{float:right;padding:2px 0 2px 10px}figcaption span{color:#794a16;font-size:13px}
.files{max-height:14rem;overflow:auto}.files p{font-size:14px;margin:0 0 9px}.tip{margin-top:16px}
dialog{border:none;border-radius:12px;width:min(92%,900px);padding:16px}
dialog::backdrop{background:#0b1528cc}dialog .photo{max-height:68vh;cursor:zoom-out;margin-top:8px}
dialog>button{display:block;margin-left:auto}
@media(max-width:850px){.gallery{grid-template-columns:repeat(2,minmax(0,1fr))}}
@media(max-width:520px){.gallery{grid-template-columns:1fr}}
"""
_JS = """
const modal=document.querySelector('dialog');
document.querySelector('select').onchange=e=>{
  for(const f of document.querySelectorAll('.gallery figure'))
    f.hidden=!!e.target.value&&!f.dataset.filter.split(' ').includes(e.target.value);
};
document.querySelector('input').onchange=e=>document.body.classList.toggle('off',!e.target.checked);
document.querySelector('.gallery').onclick=e=>{
  const f=e.target.closest('figure');
  if(f){modal.querySelector('div').replaceChildren(f.cloneNode(true));modal.showModal();}
};
modal.onclick=()=>modal.close();
"""


def startup_lines(review):
    train = review["splits"]["train"]
    yield (f"  Training labels    {train['instances']:,} instances   {train['empty_images']:,} empty"
           f"   {train['ignored_instances']:,} ignored")
    if len(review["splits"]) > 1 and review["issues"]:
        yield "  Training and validation checks"
    for code, count in review["issues"].items():
        yield f"  {count:>6,}  {_LABELS[code]}"
    yield f"  Dataset review     {review['report']}"

"""Universal Dataset Auto-Discovery, Format Bridge (COCO / YOLO / VOC), Auditor & Stratified Splitter.

Supports out of the box:
  1. Sparrow YAML (`train: {images: ..., annotations: ...}`, `val: ...`)
  2. Ultralytics YOLO `data.yaml` (`path:`, `train:`, `val:`, `test:`, `names:` list or dict, `.txt` box or polygon labels)
  3. COCO directory or `.json` file (`instances_*.json` or Roboflow `_annotations.coco.json`)
  4. Pascal VOC directory (`images/` + `annotations/*.xml` or `JPEGImages/` + `Annotations/*.xml`)
  5. Deterministic multi-label + domain + empty-prior stratified dataset splitting (`split_dataset`)
"""

from __future__ import annotations

import collections
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import errno
import hashlib
import io
import json
import math
import os
from pathlib import Path
import random
import tempfile
from typing import Any
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image
import yaml

from .data import CocoDataset, _PolyMask, exif_orientation, orient_image, transform_boxes
from .utils import default_cache_dir

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


@dataclass
class SplitSpec:
    images_dir: Path
    annotations_json: Path
    num_images: int
    num_instances: int
    has_masks: bool
    skipped_paths: dict[str, list[str]] | None = None


@dataclass
class ResolvedDataset:
    name: str
    root: Path
    splits: dict[str, SplitSpec]
    class_names: list[str]
    category_ids: list[int]
    has_masks: bool


class SafeCocoDataset(CocoDataset):
    """CocoDataset with aspect-safe Mosaic clipping, pre-indexed labels, and smart RAM JPEG caching."""

    def __init__(self, *args: Any, cache: str | bool = "auto", cache_decoded: bool = False, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self._box_preindex: list[tuple[int, int, np.ndarray, np.ndarray] | None] | None = None
        self._ram_jpegs: list[bytes | None] | None = None
        self._ram_rgb: dict[int, Image.Image] = {}
        self._rgb_bytes_left = 0
        if not self.with_masks:
            self._build_box_preindex()
        self._maybe_populate_ram_cache(cache, cache_decoded)

    def _build_box_preindex(self) -> None:
        cache_list: list[tuple[int, int, np.ndarray, np.ndarray] | None] = [None] * len(self.images)
        for idx, info in enumerate(self.images):
            w, h = info.get("width"), info.get("height")
            if not w or not h:
                continue
            width, height = int(w), int(h)
            wf, hf = float(width), float(height)
            boxes, labels = [], []
            for ann in self.annotations.get(info["id"], []):
                cat_id = ann.get("category_id")
                if cat_id not in self.to_label:
                    continue
                x, y, bw, bh = ann["bbox"]
                x1, y1 = max(0.0, float(x)), max(0.0, float(y))
                x2, y2 = min(wf, float(x + bw)), min(hf, float(y + bh))
                if x2 > x1 and y2 > y1:
                    boxes.append([x1, y1, x2, y2])
                    labels.append(self.to_label[cat_id])
            cache_list[idx] = (
                width,
                height,
                np.asarray(boxes, dtype=np.float32).reshape(-1, 4),
                np.asarray(labels, dtype=np.int64),
            )
        self._box_preindex = cache_list

    def _maybe_populate_ram_cache(self, cache: str | bool, cache_decoded: bool) -> None:
        mode = str(cache).strip().lower() if not isinstance(cache, bool) else ("ram" if cache else "false")
        if mode in ("false", "0", "no", "none", "disk"):
            return
        n_imgs = len(self.images)
        if mode == "auto" and n_imgs > 6000:
            return

        max_side = max(768, int(round(self.size * 1.45)))
        max_ram_bytes = 1_500_000_000 if mode == "auto" else 8_000_000_000

        # Check if any segmentation uses RLE rather than polygons (if so, avoid resizing cached images)
        allow_downscale = True
        if self.with_masks and self._preindexed_poly is not None:
            for item in self._preindexed_poly:
                if item is None or any(not isinstance(m, _PolyMask) for m in item[4]):
                    allow_downscale = False
                    break
        elif self.with_masks:
            allow_downscale = False

        def _encode_one(idx: int) -> tuple[int, bytes | None, int, int, float, float]:
            fp = self.root / self.images[idx]["file_name"]
            try:
                raw_bytes = fp.read_bytes()
                with Image.open(io.BytesIO(raw_bytes)) as im:
                    # Preserve compressed bytes unless a resize/re-encode is needed.
                    record = self.images[idx]
                    w0, h0 = im.size
                    if allow_downscale and max(w0, h0) > max_side:
                        upright = orient_image(im, record)
                        w0, h0 = upright.size
                        r = float(max_side) / float(max(w0, h0))
                        nw, nh = max(1, int(round(w0 * r))), max(1, int(round(h0 * r)))
                        im_r = upright.convert("RGB").resize((nw, nh), Image.Resampling.BILINEAR)
                        buf = io.BytesIO()
                        im_r.save(buf, format="JPEG", quality=94)
                        return idx, buf.getvalue(), nw, nh, float(nw) / float(w0), float(nh) / float(h0)
                    if fp.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp"):
                        return idx, raw_bytes, w0, h0, 1.0, 1.0
                    buf = io.BytesIO()
                    upright = orient_image(im, record).convert("RGB")
                    upright.save(buf, format="JPEG", quality=95)
                    return idx, buf.getvalue(), upright.width, upright.height, 1.0, 1.0
            except Exception:
                return idx, None, 0, 0, 1.0, 1.0

        ram_list: list[bytes | None] = [None] * n_imgs
        used_bytes = 0
        n_workers = min(16, max(2, os.cpu_count() or 4))
        with ThreadPoolExecutor(max_workers=n_workers) as ex:
            for idx, jb, nw, nh, rx, ry in ex.map(_encode_one, range(n_imgs)):
                if jb is None:
                    continue
                if used_bytes + len(jb) > max_ram_bytes:
                    break
                ram_list[idx] = jb
                used_bytes += len(jb)
                if rx != 1.0 or ry != 1.0:
                    if self._box_preindex is not None and self._box_preindex[idx] is not None:
                        _, _, bx, lb = self._box_preindex[idx]  # type: ignore[misc]
                        bx_s = bx.copy()
                        bx_s[:, [0, 2]] *= rx
                        bx_s[:, [1, 3]] *= ry
                        self._box_preindex[idx] = (nw, nh, bx_s, lb)
                    elif self._preindexed_poly is not None and self._preindexed_poly[idx] is not None:
                        _, _, bx, lb, m_list = self._preindexed_poly[idx]
                        bx_s = bx.copy()
                        bx_s[:, [0, 2]] *= rx
                        bx_s[:, [1, 3]] *= ry
                        new_m = []
                        for pm in m_list:
                            s_polys = []
                            for p in pm.polys:
                                sp = p.copy()
                                sp[0::2] *= rx
                                sp[1::2] *= ry
                                s_polys.append(sp)
                            new_m.append(_PolyMask(s_polys, nw, nh))
                        self._preindexed_poly[idx] = (nw, nh, bx_s, lb, new_m)
        self._ram_jpegs = ram_list
        if cache_decoded:
            # Only the single-process loader uses this space. Worker processes
            # would each build a private copy. Stay inside the JPEG budget.
            self._rgb_bytes_left = min(512 * 1024**2, max_ram_bytes - used_bytes)

    def _open_rgb_cached(self, index: int) -> Image.Image:
        if index in self._ram_rgb:
            return self._ram_rgb[index].copy()
        jb = self._ram_jpegs[index] if self._ram_jpegs is not None else None
        if jb is not None:
            with Image.open(io.BytesIO(jb)) as im:
                rgb = orient_image(im, self.images[index]).convert("RGB")
            # Decode the exact cached bytes, including any earlier rescaling.
            # Pillow uses four bytes per RGB pixel internally.
            size = rgb.width * rgb.height * 4
            if size <= self._rgb_bytes_left:
                self._ram_rgb[index] = rgb.copy()
                self._rgb_bytes_left -= size
            return rgb
        with Image.open(self.root / self.images[index]["file_name"]) as im:
            return orient_image(im, self.images[index]).convert("RGB")

    def raw(self, index: int):
        if not self.with_masks and self._box_preindex is not None:
            image = self._open_rgb_cached(index)
            w, h = image.size
            cached = self._box_preindex[index]
            if cached is not None and cached[0] == w and cached[1] == h:
                return image, cached[2].copy(), cached[3].copy(), []
        return super().raw(index)

    def _raw_for_transform(self, index: int):
        if not self.vector_polygons or not self.with_masks:
            return self.raw(index)
        if self._ram_jpegs is not None and self._ram_jpegs[index] is not None and self._preindexed_poly is not None:
            image = self._open_rgb_cached(index)
            w, h = image.size
            cached = self._preindexed_poly[index]
            if cached is not None and cached[0] == w and cached[1] == h:
                return image, cached[2], cached[3], cached[4]
        return super()._raw_for_transform(index)

    def _clip_instances(self, boxes, labels, raw_masks, transform, detailed, scores=None):
        if self.with_masks or len(boxes) == 0:
            return super()._clip_instances(boxes, labels, raw_masks, transform, detailed, scores=scores)
        size = float(self.size)
        boxes_t = transform_boxes(boxes, transform)
        unclipped = boxes_t.copy()
        orig_area = np.maximum(unclipped[:, 2] - unclipped[:, 0], 1e-4) * np.maximum(
            unclipped[:, 3] - unclipped[:, 1], 1e-4
        )
        boxes_t[:, [0, 2]] = np.clip(boxes_t[:, [0, 2]], 0.0, size)
        boxes_t[:, [1, 3]] = np.clip(boxes_t[:, [1, 3]], 0.0, size)
        was_clipped = np.any(boxes_t != unclipped, axis=1)
        new_w = boxes_t[:, 2] - boxes_t[:, 0]
        new_h = boxes_t[:, 3] - boxes_t[:, 1]
        area_ratio = (np.maximum(new_w, 0.0) * np.maximum(new_h, 0.0)) / orig_area
        ar = np.maximum(new_w / np.maximum(new_h, 1e-4), new_h / np.maximum(new_w, 1e-4))
        keep = (
            (new_w >= np.where(was_clipped, 3.0, 2.0))
            & (new_h >= np.where(was_clipped, 3.0, 2.0))
            & ((~was_clipped) | ((area_ratio >= 0.16) & (ar <= 35.0)))
        )
        if scores is not None:
            return boxes_t[keep], labels[keep], None, None, scores[keep]
        return boxes_t[keep], labels[keep], None, None


def _parse_names_field(raw_names: Any, nc: int | None = None) -> list[str]:
    if isinstance(raw_names, list):
        return [str(x) for x in raw_names]
    if isinstance(raw_names, dict):
        items = sorted((int(k), str(v)) for k, v in raw_names.items())
        return [v for _, v in items]
    if nc is not None and nc > 0:
        return [f"class_{i}" for i in range(int(nc))]
    return []


def _list_images(source: Path, missing: list[str]) -> list[Path]:
    if source.is_file() and source.suffix.lower() == ".txt":
        base = source.parent
        out = []
        for line in source.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if not s:
                continue
            p = Path(s)
            if not p.is_absolute():
                p = (base / p).resolve()
            if p.exists():
                out.append(p)
            else:
                missing.append(s)
        return sorted(out)
    if source.is_dir():
        in_splits = "sparrow_splits" in source.parts
        return sorted(
            p
            for p in source.rglob("*")
            if p.is_file()
            and p.suffix.lower() in IMAGE_EXTS
            and ".sparrow_cache" not in p.parts
            and (in_splits or "sparrow_splits" not in p.parts)
        )
    return []


def _infer_yolo_label_path(img_path: Path) -> Path:
    parts = list(img_path.parts)
    for idx in range(len(parts) - 1, -1, -1):
        if parts[idx].lower() == "images":
            cand_parts = list(parts)
            cand_parts[idx] = "labels"
            cand = Path(*cand_parts).with_suffix(".txt")
            if cand.exists():
                return cand
    return img_path.with_suffix(".txt")


def _user_dataset_cache(local_dir: Path) -> Path:
    """Keep converted labels from different mounts and projects separate."""
    key = hashlib.sha256(os.fsencode(local_dir.resolve())).hexdigest()[:24]
    return default_cache_dir("datasets", key, create=False)


def _pixel_annotation_size(image: Image.Image, width: Any, height: Any) -> tuple[int, int]:
    """Use displayed dimensions only when a pixel-based annotation declares them."""
    w, h = image.size
    if w != h and (str(width), str(height)) == (str(h), str(w)) and exif_orientation(image) in (5, 6, 7, 8):
        return h, w
    return w, h


def _write_annotation_cache(local_path: Path, payload: dict) -> Path:
    """Publish complete JSON files, including on concurrent first use."""
    def write(path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = tempfile.NamedTemporaryFile(dir=path.parent, delete=False, mode="w", encoding="utf-8")
        try:
            with tmp:
                json.dump(payload, tmp)
            os.replace(tmp.name, path)
        finally:
            Path(tmp.name).unlink(missing_ok=True)

    if not os.environ.get("SPARROW_CACHE_DIR"):
        try:
            write(local_path)
            return local_path
        except OSError as exc:
            if exc.errno not in (errno.EROFS, errno.EACCES, errno.EPERM):
                raise
    fallback = _user_dataset_cache(local_path.parent) / local_path.name
    write(fallback)
    return fallback


def _build_coco_from_yolo_split(
    split_name: str,
    img_source: Path | list[Path],
    class_names: list[str],
    cache_dir: Path,
    *,
    exif_transpose: bool = True,
    audit: bool = False,
) -> SplitSpec:
    sources = img_source if isinstance(img_source, list) else [img_source]
    # File-list exclusions are per invocation. Several manifests can resolve to
    # the same cached annotations while differing in missing or repeated paths.
    missing, repeated = [], []
    unique: dict[Path, None] = {}
    for source in sources:
        for path in _list_images(source, missing):
            if path in unique:
                repeated.append(path.name)
            unique[path] = None
    imgs = list(unique)
    skipped = {"missing_path": missing, "repeated_path": repeated}
    if not imgs:
        raise FileNotFoundError(f"No images found for split '{split_name}' at {img_source}")

    # Cache fingerprint across full image membership + label files (exact bytes up to 5,000 images)
    h_sig = hashlib.sha1(b"yolo-displayed-coordinates-v3" if exif_transpose else b"yolo-stored-coordinates-v3")
    h_sig.update(json.dumps({"n": len(imgs), "names": class_names}, sort_keys=True).encode("utf-8"))
    read_label_bytes = len(imgs) <= 5000
    for ip in imgs:
        ist = ip.stat()
        h_sig.update(f"|I:{ip.as_posix()}:{ist.st_size}:{ist.st_mtime_ns}".encode("utf-8"))
        lp = _infer_yolo_label_path(ip)
        if lp.is_file():
            if read_label_bytes:
                h_sig.update(b"|L:")
                h_sig.update(lp.read_bytes())
            else:
                lst = lp.stat()
                h_sig.update(f"|L:{lp.name}:{lst.st_size}:{lst.st_mtime_ns}".encode("utf-8"))
        else:
            h_sig.update(b"|L:NONE")
    digest = h_sig.hexdigest()[:12]
    ann_json = cache_dir / f"{split_name}_yolo_{digest}.json"

    # Use the same base directory on a cache hit as on a fresh conversion.
    try:
        common_root = Path(os.path.commonpath([str(p.parent) for p in imgs]))
    except ValueError as exc:
        raise ValueError(f"Image directories for split '{split_name}' must share a filesystem root.") from exc

    cached = ann_json
    if os.environ.get("SPARROW_CACHE_DIR") or not cached.is_file():
        cached = _user_dataset_cache(cache_dir) / ann_json.name
    if cached.is_file():
        spec, names, _ = _inspect_coco_json(common_root, cached)
        class_names.extend(names[len(class_names):])
        spec.skipped_paths = skipped
        return spec

    def _read_one(idx_and_p: tuple[int, Path]):
        idx, ip = idx_and_p
        issues = collections.Counter()
        rel = ip.relative_to(common_root).as_posix()
        try:
            with Image.open(ip) as im:
                w, h = im.size
                orientation = exif_orientation(im) if exif_transpose else 1
        except (OSError, Image.DecompressionBombError):
            if not audit:
                raise
            return idx + 1, rel, 0, 0, [], False, 1, {"unreadable": 1}
        if orientation in (5, 6, 7, 8):
            w, h = h, w
        lp = _infer_yolo_label_path(ip)
        anns = []
        has_poly = False
        if not lp.is_file():
            issues["missing_label"] += 1
        else:
            for lineno, line in enumerate(lp.read_text(encoding="utf-8", errors="ignore").splitlines(), 1):
                toks = line.strip().split()
                if not toks:
                    continue
                if len(toks) != 5 and (len(toks) < 7 or len(toks) % 2 == 0):
                    issues["skipped_shape"] += 1
                    continue
                try:
                    cls, *vals = map(float, toks)
                    if not cls.is_integer() or not 0 <= cls < 100_000 or not all(map(math.isfinite, vals)):
                        raise ValueError
                    cid = int(cls)
                except ValueError:
                    if not audit:
                        raise ValueError(f"{lp} line {lineno} needs a nonnegative integer class ID "
                                         "and finite numeric coordinates.") from None
                    issues["invalid_row"] += 1
                    continue
                before = len(anns)
                if len(vals) == 4:
                    cx, cy, bw, bh = vals
                    clipped = (cx - bw / 2 < 0 or cy - bh / 2 < 0 or cx + bw / 2 > 1 or cy + bh / 2 > 1)
                    x0 = max(0.0, (cx - 0.5 * bw) * w)
                    y0 = max(0.0, (cy - 0.5 * bh) * h)
                    x1 = min(float(w), (cx + 0.5 * bw) * w)
                    y1 = min(float(h), (cy + 0.5 * bh) * h)
                    if x1 - x0 >= 0.5 and y1 - y0 >= 0.5:
                        anns.append((cid, [round(x0, 2), round(y0, 2), round(x1 - x0, 2), round(y1 - y0, 2)], []))
                else:
                    clipped = min(vals) < 0 or max(vals) > 1
                    xs = [min(float(w), max(0.0, vals[k] * w)) for k in range(0, len(vals), 2)]
                    ys = [min(float(h), max(0.0, vals[k] * h)) for k in range(1, len(vals), 2)]
                    x0, x1 = min(xs), max(xs)
                    y0, y1 = min(ys), max(ys)
                    if x1 - x0 >= 0.5 and y1 - y0 >= 0.5:
                        poly = []
                        for px, py in zip(xs, ys):
                            poly.extend([round(px, 2), round(py, 2)])
                        anns.append((cid, [round(x0, 2), round(y0, 2), round(x1 - x0, 2), round(y1 - y0, 2)], [poly]))
                        has_poly = True
                if len(anns) == before:
                    issues["skipped_size"] += 1
                else:
                    if clipped:
                        issues["clipped"] += 1
                    if class_names and cid >= len(class_names):
                        issues["extra_class"] += 1
        return idx + 1, rel, w, h, anns, has_poly, orientation, issues

    with ThreadPoolExecutor(max_workers=min(16, max(2, os.cpu_count() or 4))) as ex:
        parsed = list(ex.map(_read_one, enumerate(imgs)))

    max_cid = len(class_names) - 1
    for _, _, _, _, anns, _, _, _ in parsed:
        for cid, _, _ in anns:
            if cid > max_cid:
                max_cid = cid
    while len(class_names) <= max_cid:
        class_names.append(f"class_{len(class_names)}")

    coco_imgs = []
    coco_anns = []
    ann_id = 1
    any_poly = False
    for img_id, rel, w, h, anns, has_poly, orientation, issues in parsed:
        coco_imgs.append({"id": img_id, "file_name": rel, "width": w, "height": h})
        if issues:
            coco_imgs[-1]["sparrow_import"] = dict(issues)
        if 2 <= orientation <= 8:
            coco_imgs[-1]["sparrow_exif_transpose"] = True
        any_poly = any_poly or has_poly
        for cid, bbox, seg in anns:
            coco_anns.append(
                {
                    "id": ann_id,
                    "image_id": img_id,
                    "category_id": cid,
                    "bbox": bbox,
                    "area": round(bbox[2] * bbox[3], 2),
                    "iscrowd": 0,
                    "segmentation": seg,
                }
            )
            ann_id += 1

    payload = {
        "images": coco_imgs,
        "annotations": coco_anns,
        "categories": [{"id": i, "name": nm} for i, nm in enumerate(class_names)],
    }
    if audit and any("invalid_row" in row[7] or "unreadable" in row[7] for row in parsed):
        # A tolerant audit may inspect files that would stop training. Never use
        # that partial conversion as a training cache, even on a later invocation.
        ann_json = ann_json.with_suffix(".audit.json")
    ann_json = _write_annotation_cache(ann_json, payload)
    return SplitSpec(common_root, ann_json, len(coco_imgs), len(coco_anns), any_poly, skipped)


def _build_coco_from_voc_dir(
    split_name: str,
    root_dir: Path,
    cache_dir: Path,
    allowed_classes: list[str] | None = None,
) -> tuple[SplitSpec, list[str]]:
    xmls = sorted(root_dir.rglob("*.xml"))
    if not xmls:
        raise FileNotFoundError(f"No Pascal VOC XML files found under {root_dir}")

    imgs = sorted(p for p in root_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    by_stem = {p.stem: p for p in imgs}

    allowed_map = {c: i for i, c in enumerate(allowed_classes)} if allowed_classes else None
    discovered_names: list[str] = list(allowed_classes) if allowed_classes else []

    coco_imgs = []
    coco_anns = []
    ann_id = 1
    img_id = 1
    for xp in xmls:
        ip = by_stem.get(xp.stem)
        if ip is None:
            continue
        root = ET.parse(xp).getroot()
        with Image.open(ip) as im:
            w, h = _pixel_annotation_size(im, root.findtext("size/width"), root.findtext("size/height"))
        rel = ip.relative_to(root_dir).as_posix()
        coco_imgs.append({"id": img_id, "file_name": rel, "width": w, "height": h})
        for obj in root.findall("object"):
            cname = (obj.findtext("name") or "").strip()
            if not cname:
                continue
            if allowed_map is not None:
                if cname not in allowed_map:
                    continue
                cid = allowed_map[cname]
            else:
                if cname not in discovered_names:
                    discovered_names.append(cname)
                cid = discovered_names.index(cname)
            bb = obj.find("bndbox")
            if bb is None:
                continue
            x0 = max(0.0, min(float(w), float(bb.findtext("xmin") or 0)))
            y0 = max(0.0, min(float(h), float(bb.findtext("ymin") or 0)))
            x1 = max(0.0, min(float(w), float(bb.findtext("xmax") or 0)))
            y1 = max(0.0, min(float(h), float(bb.findtext("ymax") or 0)))
            if x1 - x0 >= 1.0 and y1 - y0 >= 1.0:
                coco_anns.append(
                    {
                        "id": ann_id,
                        "image_id": img_id,
                        "category_id": cid,
                        "bbox": [round(x0, 2), round(y0, 2), round(x1 - x0, 2), round(y1 - y0, 2)],
                        "area": round((x1 - x0) * (y1 - y0), 2),
                        "iscrowd": 0,
                        "segmentation": [],
                    }
                )
                ann_id += 1
        img_id += 1

    ann_json = cache_dir / f"{split_name}_voc.json"
    payload = {
        "images": coco_imgs,
        "annotations": coco_anns,
        "categories": [{"id": i, "name": nm} for i, nm in enumerate(discovered_names)],
    }
    ann_json = _write_annotation_cache(ann_json, payload)
    return SplitSpec(root_dir, ann_json, len(coco_imgs), len(coco_anns), False), discovered_names


def _build_coco_from_labelme_dir(
    split_name: str,
    root_dir: Path,
    cache_dir: Path,
    allowed_classes: list[str] | None = None,
) -> tuple[SplitSpec, list[str], bool]:
    """Convert a directory of images + LabelMe/AnyLabeling `.json` (`shapes` polygons or rectangles) to COCO."""
    imgs = sorted(p for p in root_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS and ".sparrow_cache" not in str(p))
    allowed_map = {c: i for i, c in enumerate(allowed_classes)} if allowed_classes else None
    discovered: list[str] = list(allowed_classes) if allowed_classes else []

    coco_imgs = []
    coco_anns = []
    ann_id = 1
    any_poly = False

    for img_id, ip in enumerate(imgs, start=1):
        jp = ip.with_suffix(".json")
        doc = json.loads(jp.read_text(encoding="utf-8")) if jp.is_file() else {}
        with Image.open(ip) as im:
            w, h = _pixel_annotation_size(im, doc.get("imageWidth"), doc.get("imageHeight"))
        rel = ip.relative_to(root_dir).as_posix()
        coco_imgs.append({"id": img_id, "file_name": rel, "width": w, "height": h})
        for sh in doc.get("shapes", []):
            cname = str(sh.get("label", "")).strip()
            pts = sh.get("points") or []
            stype = str(sh.get("shape_type", "polygon")).lower()
            if not cname or len(pts) < 2:
                continue
            if allowed_map is not None:
                if cname not in allowed_map:
                    continue
                cid = allowed_map[cname]
            else:
                if cname not in discovered:
                    discovered.append(cname)
                cid = discovered.index(cname)
            xs = [min(float(w), max(0.0, float(pt[0]))) for pt in pts]
            ys = [min(float(h), max(0.0, float(pt[1]))) for pt in pts]
            x0, x1 = min(xs), max(xs)
            y0, y1 = min(ys), max(ys)
            if x1 - x0 < 1.0 or y1 - y0 < 1.0:
                continue
            seg: list[list[float]] = []
            if stype == "polygon" and len(pts) >= 3:
                poly = []
                for px, py in zip(xs, ys):
                    poly.extend([round(px, 2), round(py, 2)])
                seg = [poly]
                any_poly = True
            coco_anns.append(
                {
                    "id": ann_id,
                    "image_id": img_id,
                    "category_id": cid,
                    "bbox": [round(x0, 2), round(y0, 2), round(x1 - x0, 2), round(y1 - y0, 2)],
                    "area": round((x1 - x0) * (y1 - y0), 2),
                    "iscrowd": 0,
                    "segmentation": seg,
                }
            )
            ann_id += 1

    ann_json = cache_dir / f"{split_name}_labelme.json"
    payload = {
        "images": coco_imgs,
        "annotations": coco_anns,
        "categories": [{"id": i, "name": nm} for i, nm in enumerate(discovered)],
    }
    ann_json = _write_annotation_cache(ann_json, payload)
    return SplitSpec(root_dir, ann_json, len(coco_imgs), len(coco_anns), any_poly), discovered, any_poly


def _inspect_coco_json(images_dir: Path, ann_json: Path) -> tuple[SplitSpec, list[str], list[int]]:
    data = json.loads(ann_json.read_text(encoding="utf-8"))
    cats = sorted(data.get("categories", []), key=lambda c: int(c["id"]))
    names = [str(c["name"]) for c in cats]
    cat_ids = [int(c["id"]) for c in cats]
    anns = data.get("annotations", [])
    has_masks = any(bool(a.get("segmentation")) for a in anns)
    return SplitSpec(images_dir, ann_json, len(data.get("images", [])), len(anns), has_masks), names, cat_ids


def _resolve_yolo_split_path(yaml_dir: Path, root: Path, rel_str: str) -> Path:
    p = Path(rel_str).expanduser()
    candidates = [root / p, yaml_dir / p]
    if p.parts and p.parts[0] == "..":
        # Roboflow exports can contain ../train/images when the YAML
        # and train/ actually sit next to each other.
        candidates.append(yaml_dir.joinpath(*p.parts[1:]))
    if not p.is_absolute() and (len(p.parts) == 1 or p.parent.name == "images"):
        candidates.extend([yaml_dir / p.name, root / "images" / p.name])
    for cand in candidates:
        if cand.exists():
            return cand.resolve()
    raise FileNotFoundError(f"Could not locate dataset split path '{rel_str}' relative to {root}")


def resolve_dataset(data: str | Path, *, classes: list[str] | None = None,
                    _audit: bool = False, _splits: tuple[str, ...] | None = None) -> ResolvedDataset:
    """Auto-detect and load any Sparrow YAML, Ultralytics YOLO YAML, COCO folder/JSON, VOC XML folder, or `roboflow://` URI."""
    s_raw = str(data).strip()
    if s_raw.lower().startswith(("roboflow://", "https://universe.roboflow.com/", "https://app.roboflow.com/")):
        from .integrations import download_roboflow_dataset

        data = download_roboflow_dataset(s_raw)
    p = Path(data).expanduser().resolve()
    if not p.exists():
        # Check relative to project configs/
        cand_cfg = Path(__file__).resolve().parent.parent / "configs" / str(data)
        if cand_cfg.exists():
            p = cand_cfg.resolve()
        else:
            raise FileNotFoundError(f"Dataset path or config not found: {data}")

    # Case 1: YAML configuration (Sparrow YAML or Ultralytics YOLO data.yaml)
    if p.is_file() and p.suffix.lower() in (".yaml", ".yml"):
        cfg = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        raw_root = Path(cfg.get("path", "."))
        root = raw_root if raw_root.is_absolute() else (p.parent / raw_root).resolve()
        cache_dir = root / ".sparrow_cache"

        # Subcase 1A: Native Sparrow YAML (`train/val/test: {images: ..., annotations: ...}`)
        if any(isinstance(cfg.get(sp_k), dict) and "annotations" in cfg[sp_k] for sp_k in ("train", "val", "valid", "test")):
            splits: dict[str, SplitSpec] = {}
            names: list[str] = []
            cat_ids: list[int] = []
            has_masks = False
            for sp_raw, sp_name in (("train", "train"), ("val", "val"), ("valid", "val"), ("test", "test")):
                if _splits and sp_name not in _splits:
                    continue
                sub = cfg.get(sp_raw)
                if not isinstance(sub, dict) or "annotations" not in sub:
                    continue
                im_p = Path(sub["images"])
                an_p = Path(sub["annotations"])
                im_dir = im_p if im_p.is_absolute() else (root / im_p).resolve()
                an_file = an_p if an_p.is_absolute() else (root / an_p).resolve()
                spec, nm, cids = _inspect_coco_json(im_dir, an_file)
                splits[sp_name] = spec
                if not names:
                    names, cat_ids = nm, cids
                has_masks = has_masks or spec.has_masks
            return ResolvedDataset(p.stem, root, splits, names, cat_ids, has_masks)

        # Subcase 1B: Ultralytics YOLO `data.yaml` (`train: images/train`, `val: images/val`, `names: ...`)
        names = _parse_names_field(cfg.get("names"), cfg.get("nc"))
        exif_transpose = cfg.get("exif_transpose", True)
        if not isinstance(exif_transpose, bool):
            raise ValueError("exif_transpose must be true or false in the dataset YAML.")
        splits = {}
        has_masks = False
        for sp_key, norm_key in (("train", "train"), ("val", "val"), ("valid", "val"), ("test", "test")):
            if (_splits and norm_key not in _splits) or sp_key not in cfg or not cfg[sp_key]:
                continue
            raw_paths = cfg[sp_key] if isinstance(cfg[sp_key], list) else [cfg[sp_key]]
            sp_src = [_resolve_yolo_split_path(p.parent, root, str(item)) for item in raw_paths]
            spec = _build_coco_from_yolo_split(norm_key, sp_src, names, cache_dir, exif_transpose=exif_transpose, audit=_audit)
            splits[norm_key] = spec
            has_masks = has_masks or spec.has_masks
        return ResolvedDataset(p.stem, root, splits, names, list(range(len(names))), has_masks)

    # Case 2: Single COCO JSON file
    if p.is_file() and p.suffix.lower() == ".json":
        spec, names, cat_ids = _inspect_coco_json(p.parent, p)
        return ResolvedDataset(p.stem, p.parent, {"val": spec}, names, cat_ids, spec.has_masks)

    # Case 3: Directory: inspect for data.yaml, Roboflow COCO JSONs, COCO annotations/, YOLO labels/, or VOC XMLs
    if p.is_dir():
        for yname in ("data.yaml", "dataset.yaml"):
            if (p / yname).is_file():
                return resolve_dataset(p / yname, classes=classes, _audit=_audit, _splits=_splits)

        # Check Roboflow COCO layout: `train/_annotations.coco.json`, `valid/_annotations.coco.json`
        rf_splits: dict[str, SplitSpec] = {}
        names, cat_ids, has_masks = [], [], False
        for sub_dir, norm_key in (("train", "train"), ("valid", "val"), ("val", "val"), ("test", "test")):
            if _splits and norm_key not in _splits:
                continue
            ann_cand = p / sub_dir / "_annotations.coco.json"
            if ann_cand.is_file():
                spec, nm, cids = _inspect_coco_json(p / sub_dir, ann_cand)
                rf_splits[norm_key] = spec
                if not names:
                    names, cat_ids = nm, cids
                has_masks = has_masks or spec.has_masks
        if rf_splits:
            return ResolvedDataset(p.name, p, rf_splits, names, cat_ids, has_masks)

        # Check standard COCO layout: `annotations/instances_train*.json`
        ann_dir = p / "annotations"
        if ann_dir.is_dir():
            jsons = sorted(ann_dir.glob("*.json"))
            if jsons:
                c_splits: dict[str, SplitSpec] = {}
                for jf in jsons:
                    low = jf.stem.lower()
                    sk = "train" if "train" in low else ("val" if "val" in low else ("test" if "test" in low else None))
                    if sk and (not _splits or sk in _splits):
                        img_sub = p / ("train2017" if (p / "train2017").exists() and sk == "train" else ("val2017" if (p / "val2017").exists() and sk == "val" else sk))
                        if not img_sub.exists():
                            img_sub = p / "images" / sk if (p / "images" / sk).exists() else p
                        spec, nm, cids = _inspect_coco_json(img_sub, jf)
                        c_splits[sk] = spec
                        if not names:
                            names, cat_ids = nm, cids
                        has_masks = has_masks or spec.has_masks
                if c_splits:
                    return ResolvedDataset(p.name, p, c_splits, names, cat_ids, has_masks)

        # Check Pascal VOC XMLs
        if list(p.rglob("*.xml")):
            cache_dir = p / ".sparrow_cache"
            spec, v_names = _build_coco_from_voc_dir("all", p, cache_dir, allowed_classes=classes)
            return ResolvedDataset(p.name, p, {"train": spec}, v_names, list(range(len(v_names))), False)

        # Check YOLO `images/` + `labels/`
        if (p / "images").is_dir():
            cache_dir = p / ".sparrow_cache"
            y_splits: dict[str, SplitSpec] = {}
            y_names: list[str] = list(classes) if classes else []
            for sub, nk in (("train", "train"), ("val", "val"), ("valid", "val"), ("test", "test")):
                if (not _splits or nk in _splits) and (p / "images" / sub).is_dir():
                    y_splits[nk] = _build_coco_from_yolo_split(nk, p / "images" / sub, y_names, cache_dir, audit=_audit)
            has_split_dirs = any((p / "images" / k).is_dir() for k in ("train", "val", "valid", "test"))
            if not has_split_dirs and (not _splits or "train" in _splits):
                y_splits["train"] = _build_coco_from_yolo_split("train", p / "images", y_names, cache_dir, audit=_audit)
            hm = any(s.has_masks for s in y_splits.values())
            return ResolvedDataset(p.name, p, y_splits, y_names, list(range(len(y_names))), hm)

        # Check LabelMe / AnyLabeling per-image JSON annotations (`{"shapes": [...]}`)
        lm_jsons = [j for j in sorted(p.rglob("*.json")) if ".sparrow_cache" not in str(j)]
        if lm_jsons:
            try:
                sample_lm = json.loads(lm_jsons[0].read_text(encoding="utf-8"))
            except Exception:
                sample_lm = {}
            if isinstance(sample_lm, dict) and "shapes" in sample_lm:
                cache_dir = p / ".sparrow_cache"
                spec, lm_names, lm_masks = _build_coco_from_labelme_dir("train", p, cache_dir, allowed_classes=classes)
                return ResolvedDataset(p.name, p, {"train": spec}, lm_names, list(range(len(lm_names))), lm_masks)

    raise ValueError(f"Could not auto-detect dataset format at: {p}")


def _decode_coco_rle_to_bool(rle: dict[str, Any]) -> np.ndarray | None:
    size = rle.get("size")
    counts = rle.get("counts")
    if not isinstance(size, (list, tuple)) or len(size) != 2 or counts is None:
        return None
    h, w = int(size[0]), int(size[1])
    if h <= 0 or w <= 0:
        return None
    if isinstance(counts, (bytes, bytearray)):
        counts = counts.decode("ascii", errors="ignore")
    if isinstance(counts, str):
        cnts: list[int] = []
        p = 0
        n = len(counts)
        while p < n:
            x = 0
            k = 0
            more = 1
            while more and p < n:
                c = ord(counts[p]) - 48
                x |= (c & 0x1F) << (5 * k)
                more = c & 0x20
                p += 1
                k += 1
                if not more and (c & 0x10):
                    x |= -1 << (5 * k)
            if len(cnts) > 2:
                x += cnts[-2]
            cnts.append(max(0, int(x)))
    elif isinstance(counts, list):
        cnts = [max(0, int(v)) for v in counts]
    else:
        return None
    total = h * w
    flat = np.zeros((total,), dtype=bool)
    pos = 0
    val = False
    for run in cnts:
        end = min(total, pos + run)
        if val and end > pos:
            flat[pos:end] = True
        pos = end
        val = not val
        if pos >= total:
            break
    return flat.reshape((w, h)).T


def _point_in_poly_2d(px: float, py: float, poly: np.ndarray) -> bool:
    """Even-odd ray casting test for `(px, py)` inside a 2D polygon `[N, 2]`."""
    x = poly[:, 0]
    y = poly[:, 1]
    x_next = np.roll(x, -1)
    y_next = np.roll(y, -1)
    cond = (y > py) != (y_next > py)
    if not np.any(cond):
        return False
    x_int = x[cond] + (py - y[cond]) * (x_next[cond] - x[cond]) / (y_next[cond] - y[cond])
    return bool(int(np.count_nonzero(px < x_int)) % 2 == 1)


def _trace_mask_polygons_exact(mask_bool: np.ndarray, *, max_points: int = 256) -> list[np.ndarray]:
    """Trace all connected-component boundary polygons (including interior holes via keyhole slits) on `[0..W] x [0..H]`."""
    m = np.asarray(mask_bool, dtype=bool)
    if m.ndim != 2 or not m.any():
        return []
    ys, xs = np.nonzero(m)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    sub = m[y0:y1, x0:x1]
    pad = np.pad(sub, 1, mode="constant", constant_values=False)
    fg = pad[1:-1, 1:-1]

    out_edges: dict[tuple[int, int], dict[int, tuple[int, int]]] = collections.defaultdict(dict)
    for ey, ex in zip(*np.nonzero(fg & ~pad[:-2, 1:-1])):
        vx, vy = int(ex) + x0, int(ey) + y0
        out_edges[(vx, vy)][0] = (vx + 1, vy)
    for ey, ex in zip(*np.nonzero(fg & ~pad[1:-1, 2:])):
        vx, vy = int(ex) + x0, int(ey) + y0
        out_edges[(vx + 1, vy)][1] = (vx + 1, vy + 1)
    for ey, ex in zip(*np.nonzero(fg & ~pad[2:, 1:-1])):
        vx, vy = int(ex) + x0, int(ey) + y0
        out_edges[(vx + 1, vy + 1)][2] = (vx, vy + 1)
    for ey, ex in zip(*np.nonzero(fg & ~pad[1:-1, :-2])):
        vx, vy = int(ex) + x0, int(ey) + y0
        out_edges[(vx, vy + 1)][3] = (vx, vy)

    exteriors: list[tuple[float, np.ndarray]] = []
    holes: list[np.ndarray] = []
    while out_edges:
        start_v = next(iter(out_edges))
        d_map0 = out_edges[start_v]
        cur_d = min(d_map0)
        cur_v = d_map0.pop(cur_d)
        if not d_map0:
            del out_edges[start_v]
        pts = [start_v]
        while cur_v != start_v:
            pts.append(cur_v)
            d_map_c = out_edges.get(cur_v)
            if not d_map_c:
                break
            nd = next((cand for cand in ((cur_d + 1) % 4, cur_d, (cur_d + 3) % 4, (cur_d + 2) % 4) if cand in d_map_c), None)
            if nd is None:
                break
            nxt_v = d_map_c.pop(nd)
            if not d_map_c:
                del out_edges[cur_v]
            cur_v, cur_d = nxt_v, nd

        if len(pts) < 3:
            continue
        # Drop intermediate collinear grid vertices
        simp: list[tuple[int, int]] = []
        n_p = len(pts)
        for k in range(n_p):
            p_prev = pts[(k - 1) % n_p]
            p_cur = pts[k]
            p_next = pts[(k + 1) % n_p]
            dx1, dy1 = p_cur[0] - p_prev[0], p_cur[1] - p_prev[1]
            dx2, dy2 = p_next[0] - p_cur[0], p_next[1] - p_cur[1]
            if dx1 * dy2 == dy1 * dx2 and (dx1 * dx2 + dy1 * dy2) > 0:
                continue
            simp.append(p_cur)
        if len(simp) < 3:
            continue
        arr = np.asarray(simp, dtype=np.float64)
        if len(arr) > max_points:
            arr = arr[np.linspace(0, len(arr) - 1, max_points, dtype=int)]
        s_area = 0.5 * float(np.dot(arr[:, 0], np.roll(arr[:, 1], -1)) - np.dot(arr[:, 1], np.roll(arr[:, 0], -1)))
        if s_area > 0.0:
            exteriors.append((s_area, arr))
        elif s_area < 0.0:
            holes.append(arr)

    if not exteriors:
        return []

    # Sort exteriors smallest-first so each hole attaches to its tightest enclosing exterior ring
    exteriors.sort(key=lambda item: item[0])
    ext_polys = [arr for _, arr in exteriors]
    ext_areas = [area for area, _ in exteriors]

    for hole in holes:
        p0, p1 = hole[0], hole[1]
        elen = float(np.hypot(p1[0] - p0[0], p1[1] - p0[1]))
        if elen > 0.0:
            ux, uy = (p1[0] - p0[0]) / elen, (p1[1] - p0[1]) / elen
            hx = 0.5 * (p0[0] + p1[0]) + 0.25 * uy
            hy = 0.5 * (p0[1] + p1[1]) - 0.25 * ux
        else:
            hx, hy = float(hole[:, 0].mean()), float(hole[:, 1].mean())
        h_xmin, h_xmax = float(hole[:, 0].min()), float(hole[:, 0].max())
        h_ymin, h_ymax = float(hole[:, 1].min()), float(hole[:, 1].max())

        parent_idx: int | None = None
        for e_idx, ext_p in enumerate(ext_polys):
            if (
                float(ext_p[:, 0].min()) <= h_xmin
                and float(ext_p[:, 0].max()) >= h_xmax
                and float(ext_p[:, 1].min()) <= h_ymin
                and float(ext_p[:, 1].max()) >= h_ymax
                and _point_in_poly_2d(hx, hy, ext_p)
            ):
                parent_idx = e_idx
                break
        if parent_idx is not None:
            ext_p = ext_polys[parent_idx]
            d2 = ((ext_p[:, None, :] - hole[None, :, :]) ** 2).sum(axis=-1)
            i, j = divmod(int(np.argmin(d2)), len(hole))
            # Keep `hole`'s negative winding so the retract slit carves out the interior hole
            loop_h = np.concatenate((hole[j:], hole[:j], hole[j : j + 1]), axis=0)
            ext_polys[parent_idx] = np.concatenate((ext_p[: i + 1], loop_h, ext_p[i:]), axis=0)

    order = sorted(range(len(ext_polys)), key=lambda idx: ext_areas[idx], reverse=True)
    return [ext_polys[idx] for idx in order]


def _merge_multi_polygons(polys: list[np.ndarray]) -> np.ndarray:
    """Connect multiple disjoint polygon components into a single YOLO polygon via zero-width retract bridges."""
    if len(polys) == 1:
        return polys[0]
    oriented: list[np.ndarray] = []
    for p in polys:
        s_area = 0.5 * float(np.dot(p[:, 0], np.roll(p[:, 1], -1)) - np.dot(p[:, 1], np.roll(p[:, 0], -1)))
        oriented.append(p[::-1] if s_area < 0.0 else p)
    merged = oriented[0]
    for pk in oriented[1:]:
        d2 = ((merged[:, None, :] - pk[None, :, :]) ** 2).sum(axis=-1)
        i, j = divmod(int(np.argmin(d2)), len(pk))
        loop_k = np.concatenate((pk[j:], pk[:j], pk[j : j + 1]), axis=0)
        merged = np.concatenate((merged[: i + 1], loop_k, merged[i:]), axis=0)
    return merged


def _ann_to_yolo_line(ann: dict[str, Any], cls_idx: int, iw: float, ih: float, *, want_masks: bool) -> str | None:
    bx, by, bw, bh = [float(v) for v in ann.get("bbox", (0.0, 0.0, 0.0, 0.0))]
    if bw <= 0.0 or bh <= 0.0:
        return None
    x1 = float(np.clip(bx, 0.0, iw))
    y1 = float(np.clip(by, 0.0, ih))
    x2 = float(np.clip(bx + bw, 0.0, iw))
    y2 = float(np.clip(by + bh, 0.0, ih))
    if x2 <= x1 or y2 <= y1:
        return None

    if not want_masks:
        cx = float(np.clip((x1 + x2) * 0.5 / iw, 0.0, 1.0))
        cy = float(np.clip((y1 + y2) * 0.5 / ih, 0.0, 1.0))
        wn = float(np.clip((x2 - x1) / iw, 0.0, 1.0))
        hn = float(np.clip((y2 - y1) / ih, 0.0, 1.0))
        return f"{cls_idx} {cx:.6f} {cy:.6f} {wn:.6f} {hn:.6f}"

    seg = ann.get("segmentation")
    pts_norm: np.ndarray | None = None
    if isinstance(seg, list) and seg:
        valid_polys: list[np.ndarray] = []
        for poly in seg:
            if isinstance(poly, (list, tuple)) and len(poly) >= 6 and len(poly) % 2 == 0:
                arr = np.asarray(poly, dtype=np.float64).reshape(-1, 2)
                area = 0.5 * abs(float(np.dot(arr[:, 0], np.roll(arr[:, 1], -1)) - np.dot(arr[:, 1], np.roll(arr[:, 0], -1))))
                if area > 0.0:
                    valid_polys.append(arr)
        if valid_polys:
            merged_px = _merge_multi_polygons(valid_polys)
            pts_norm = np.empty_like(merged_px, dtype=np.float64)
            pts_norm[:, 0] = np.clip(merged_px[:, 0] / iw, 0.0, 1.0)
            pts_norm[:, 1] = np.clip(merged_px[:, 1] / ih, 0.0, 1.0)
    elif isinstance(seg, dict):
        mask_bool = _decode_coco_rle_to_bool(seg)
        if mask_bool is not None and mask_bool.any():
            comp_polys = _trace_mask_polygons_exact(mask_bool)
            if comp_polys:
                merged_px = _merge_multi_polygons(comp_polys)
                pts_norm = np.empty_like(merged_px, dtype=np.float64)
                pts_norm[:, 0] = np.clip(merged_px[:, 0] / iw, 0.0, 1.0)
                pts_norm[:, 1] = np.clip(merged_px[:, 1] / ih, 0.0, 1.0)

    if pts_norm is None or len(pts_norm) < 3:
        pts_norm = np.array(
            [[x1 / iw, y1 / ih], [x2 / iw, y1 / ih], [x2 / iw, y2 / ih], [x1 / iw, y2 / ih]],
            dtype=np.float64,
        )
    coords = " ".join(f"{float(v):.6f}" for v in pts_norm.reshape(-1))
    return f"{cls_idx} {coords}"


def _link_or_copy_file(src: Path, dst: Path) -> None:
    import shutil

    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        try:
            if os.path.samefile(src, dst):
                return
        except OSError:
            pass
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def split_dataset(
    source: str | Path,
    output_dir: str | Path | None = None,
    *,
    ratios: tuple[float, float, float] = (0.80, 0.10, 0.10),
    seed: int = 2026,
    classes: list[str] | None = None,
    format: str = "coco",
) -> Path:
    """Deterministically split any dataset into stratified `train / val / test` splits.

    Args:
        format: `"coco"` (default zero-copy Sparrow COCO manifests + `dataset.yaml`),
            `"yolo"` (Ultralytics-compatible `images/{train,val,test}` + `labels/{train,val,test}` + string-path `dataset.yaml`),
            or `"both"` (writes both `dataset.yaml` for Sparrow COCO and `dataset_yolo.yaml` for Ultralytics YOLO).
    """
    fmt = format.strip().lower()
    if fmt not in ("coco", "yolo", "both"):
        raise ValueError(f"Unsupported split format '{format}'. Choose from: 'coco', 'yolo', 'both'.")
    r_train, r_val, r_test = [float(x) for x in ratios]
    tot_r = r_train + r_val + r_test
    r_train, r_val, r_test = r_train / tot_r, r_val / tot_r, r_test / tot_r

    ds = resolve_dataset(source, classes=classes)
    # Pool all unique images & annotations across discovered splits
    all_images: list[dict[str, Any]] = []
    anns_by_img: dict[int, list[dict[str, Any]]] = collections.defaultdict(list)
    seen_files: set[str] = set()
    next_img_id = 1
    base_images_root: Path | None = None

    for sp in ds.splits.values():
        raw = json.loads(sp.annotations_json.read_text(encoding="utf-8"))
        local_anns = collections.defaultdict(list)
        for a in raw.get("annotations", []):
            local_anns[int(a["image_id"])].append(a)
        for im in raw.get("images", []):
            abs_img = (sp.images_dir / im["file_name"]).resolve()
            if not abs_img.is_file():
                raise FileNotFoundError(
                    f"Source image '{im['file_name']}' referenced by '{sp.annotations_json}' does not exist at '{abs_img}'."
                )
            key = str(abs_img)
            if key in seen_files:
                continue
            seen_files.add(key)
            if base_images_root is None:
                base_images_root = sp.images_dir
            else:
                try:
                    base_images_root = Path(os.path.commonpath([str(base_images_root), str(abs_img.parent)]))
                except Exception:
                    pass
            im_entry = {"id": next_img_id, "_abs": abs_img, "width": im["width"], "height": im["height"]}
            if im.get("sparrow_exif_transpose"):
                im_entry["sparrow_exif_transpose"] = True
            all_images.append(im_entry)
            anns_by_img[next_img_id] = local_anns[int(im["id"])]
            next_img_id += 1

    assert base_images_root is not None and len(all_images) > 0, "No images found to split."

    # Compute class rarity so each image is stratified by `(domain_prefix, rarest_present_class_or_EMPTY)`
    cls_freq: collections.Counter[int] = collections.Counter()
    for anns in anns_by_img.values():
        for a in anns:
            cls_freq[int(a["category_id"])] += 1

    flat_prefixes: collections.Counter[str] = collections.Counter()
    for im in all_images:
        rel_parts = im["_abs"].relative_to(base_images_root).parts
        if len(rel_parts) == 1:
            stem = im["_abs"].stem
            pref = stem.split("_", 1)[0] if "_" in stem else ""
            if pref and not pref.isdigit():
                flat_prefixes[pref] += 1

    strata: dict[tuple[str, int], list[dict[str, Any]]] = collections.defaultdict(list)
    for im in all_images:
        rel_parts = im["_abs"].relative_to(base_images_root).parts
        if len(rel_parts) > 1:
            domain = rel_parts[0]
        else:
            stem = im["_abs"].stem
            pref = stem.split("_", 1)[0] if "_" in stem else ""
            domain = pref if (pref and not pref.isdigit() and flat_prefixes[pref] >= 5) else "default"
        anns = anns_by_img[im["id"]]
        if not anns:
            stratum_cls = -1  # Natural empty-background image!
        else:
            stratum_cls = min((int(a["category_id"]) for a in anns), key=lambda c: cls_freq[c])
        strata[(domain, stratum_cls)].append(im)

    rng = random.Random(seed)
    sorted_keys = sorted(strata.keys())
    groups: list[list[dict[str, Any]]] = []
    for key in sorted_keys:
        grp = list(strata[key])
        rng.shuffle(grp)
        groups.append(grp)

    total_n = len(all_images)
    target_val = int(round(total_n * r_val)) if r_val > 0 else 0
    target_test = int(round(total_n * r_test)) if r_test > 0 else 0
    if r_val > 0 and target_val == 0 and total_n >= 2:
        target_val = 1
    if r_test > 0 and target_test == 0 and total_n >= 3:
        target_test = 1
    if r_train > 0 and total_n >= 1 and (target_val + target_test >= total_n):
        overflow = (target_val + target_test) - (total_n - 1)
        take_t = min(target_test, overflow)
        target_test -= take_t
        target_val = max(0, target_val - (overflow - take_t))

    val_q = [0] * len(groups)
    test_q = [0] * len(groups)
    for idx, grp in enumerate(groups):
        n = len(grp)
        v_i = int(n * r_val) if r_val > 0 else 0
        t_i = int(n * r_test) if r_test > 0 else 0
        max_eval = max(0, n - 1) if (r_train > 0 and n >= 2) else n
        if v_i + t_i > max_eval:
            t_i = max(0, min(t_i, max_eval - v_i))
            v_i = max(0, min(v_i, max_eval - t_i))
        val_q[idx] = v_i
        test_q[idx] = t_i

    def _distribute_remainder(quotas: list[int], other_quotas: list[int], target: int, ratio: float) -> None:
        rem = target - sum(quotas)
        while rem > 0:
            # Prefer strata where assigning 1 more eval image still leaves >=1 image for train
            cands = [
                (len(groups[i]) * ratio - quotas[i], len(groups[i]) - quotas[i] - other_quotas[i], -i, i)
                for i in range(len(groups))
                if (len(groups[i]) - quotas[i] - other_quotas[i]) >= (2 if r_train > 0 else 1)
            ]
            if not cands:
                cands = [
                    (len(groups[i]) * ratio - quotas[i], len(groups[i]) - quotas[i] - other_quotas[i], -i, i)
                    for i in range(len(groups))
                    if (len(groups[i]) - quotas[i] - other_quotas[i]) >= 1
                ]
            if not cands:
                break
            cands.sort(reverse=True)
            best_i = cands[0][3]
            quotas[best_i] += 1
            rem -= 1

    if r_val > 0:
        _distribute_remainder(val_q, test_q, target_val, r_val)
    if r_test > 0:
        _distribute_remainder(test_q, val_q, target_test, r_test)

    buckets: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    for grp, n_val, n_test in zip(groups, val_q, test_q):
        n_train = max(0, len(grp) - n_val - n_test)
        buckets["train"].extend(grp[:n_train])
        buckets["val"].extend(grp[n_train : n_train + n_val])
        buckets["test"].extend(grp[n_train + n_val : n_train + n_val + n_test])

    import re
    import shutil
    import tempfile
    import time

    out_root = Path(output_dir).expanduser().resolve() if output_dir else (ds.root / "sparrow_splits").resolve()

    # 1. Reject any output_dir that overlaps or encloses any source image, label, annotation, or config file
    protected_files: set[Path] = set()
    for im in all_images:
        abs_im = im["_abs"].resolve()
        protected_files.add(abs_im)
        cand_lbl = _infer_yolo_label_path(abs_im)
        if cand_lbl.is_file():
            protected_files.add(cand_lbl.resolve())
        cand_json = abs_im.with_suffix(".json")
        if cand_json.is_file():
            protected_files.add(cand_json.resolve())
    for sp in ds.splits.values():
        if sp.annotations_json is not None and ".sparrow_cache" not in sp.annotations_json.parts:
            protected_files.add(sp.annotations_json.resolve())
    if isinstance(source, (str, Path)):
        src_p = Path(source).expanduser()
        if src_p.is_file():
            protected_files.add(src_p.resolve())

    for pf in protected_files:
        if out_root == pf or out_root in pf.parents:
            raise ValueError(
                f"Refusing to overwrite '{out_root}' in-place while reading source data from '{pf}'; "
                "pass a fresh, empty output_dir outside all source directories."
            )

    # 2. Verify ownership of ALL existing files in out_root (including .sparrow_cache) before modifying anything
    manifest_path = out_root / ".sparrow_split_manifest.json"
    transient_caches = {f"{kind}/{sp_c}.cache" for kind in ("images", "labels") for sp_c in ("train", "val", "test")}
    sparrow_cache_re = re.compile(r"^\.sparrow_cache/(train|val|test)_(yolo_[0-9a-f]{12}|voc|labelme)\.json$")

    def _is_transient_owned(rel_posix: str) -> bool:
        return rel_posix in transient_caches or bool(sparrow_cache_re.match(rel_posix))

    prev_owned_to_remove: set[str] = set()
    if out_root.exists():
        existing_files = [p for p in out_root.rglob("*") if p.is_file()]
        if existing_files:
            if not manifest_path.is_file():
                sample_rel = existing_files[0].relative_to(out_root).as_posix()
                raise ValueError(
                    f"Refusing to write into non-empty unowned directory '{out_root}' (found '{sample_rel}'); "
                    "pass a fresh, empty output_dir."
                )
            try:
                prev_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                owned_rels = set(prev_manifest.get("generated_files", [])) | {".sparrow_split_manifest.json"}
            except Exception as exc:
                raise ValueError(f"Could not verify ownership manifest '{manifest_path}': {exc}") from exc

            for ef in existing_files:
                rel_ef = ef.relative_to(out_root).as_posix()
                if rel_ef not in owned_rels and not _is_transient_owned(rel_ef):
                    raise ValueError(
                        f"Refusing to modify '{out_root}' because unowned file '{rel_ef}' is present; "
                        "pass a fresh, empty output_dir."
                    )
                prev_owned_to_remove.add(rel_ef)

    # 3. Build and verify the complete replacement split inside a sibling temporary directory before swapping
    out_root.parent.mkdir(parents=True, exist_ok=True)
    stage_dir = Path(tempfile.mkdtemp(prefix=f".{out_root.name}.sparrow_stage_", dir=str(out_root.parent)))
    names_map = {i: nm for i, nm in enumerate(ds.class_names)}
    cid_to_idx = {int(cid): i for i, cid in enumerate(ds.category_ids)}
    generated_rels: list[str] = []
    coco_yaml_path = out_root / "dataset.yaml"
    yolo_yaml_name = "dataset_yolo.yaml" if fmt == "both" else "dataset.yaml"
    yolo_yaml_final = out_root / yolo_yaml_name

    try:
        if fmt in ("coco", "both"):
            ann_stage_dir = stage_dir / "annotations"
            ann_stage_dir.mkdir(parents=True, exist_ok=True)
            cats = [{"id": cid, "name": nm} for cid, nm in zip(ds.category_ids, ds.class_names)]
            yaml_dict: dict[str, Any] = {
                "path": str(base_images_root),
                "names": names_map,
            }
            for sp_name in ("train", "val", "test"):
                ims = buckets[sp_name]
                if not ims:
                    continue
                out_imgs = []
                out_anns = []
                aid = 1
                for new_iid, im in enumerate(ims, start=1):
                    rel = im["_abs"].relative_to(base_images_root).as_posix()
                    out_imgs.append({"id": new_iid, "file_name": rel, "width": im["width"], "height": im["height"]})
                    if im.get("sparrow_exif_transpose"):
                        out_imgs[-1]["sparrow_exif_transpose"] = True
                    for a in anns_by_img[im["id"]]:
                        ac = dict(a)
                        ac["id"] = aid
                        ac["image_id"] = new_iid
                        out_anns.append(ac)
                        aid += 1
                sp_stage_json = ann_stage_dir / f"{sp_name}.json"
                sp_stage_json.write_text(
                    json.dumps({"info": {}, "licenses": [], "images": out_imgs, "annotations": out_anns, "categories": cats}),
                    encoding="utf-8",
                )
                generated_rels.append(sp_stage_json.relative_to(stage_dir).as_posix())
                yaml_dict[sp_name] = {
                    "images": str(base_images_root),
                    "annotations": str(out_root / "annotations" / f"{sp_name}.json"),
                }
            stage_coco_yaml = stage_dir / "dataset.yaml"
            stage_coco_yaml.write_text(yaml.safe_dump(yaml_dict, sort_keys=False), encoding="utf-8")
            generated_rels.append(stage_coco_yaml.relative_to(stage_dir).as_posix())

        if fmt in ("yolo", "both"):
            yolo_dict: dict[str, Any] = {"path": str(out_root)}
            for sp_name in ("train", "val", "test"):
                ims = buckets[sp_name]
                if not ims:
                    continue
                sp_img_dir = stage_dir / "images" / sp_name
                sp_lbl_dir = stage_dir / "labels" / sp_name
                sp_img_dir.mkdir(parents=True, exist_ok=True)
                sp_lbl_dir.mkdir(parents=True, exist_ok=True)
                seen_stems: set[str] = set()
                for idx_im, im in enumerate(ims, start=1):
                    abs_src: Path = im["_abs"]
                    rel_no_ext = abs_src.relative_to(base_images_root).with_suffix("").as_posix().replace("/", "__")
                    stem = rel_no_ext
                    suffix = idx_im
                    while stem.casefold() in seen_stems:
                        stem = f"{rel_no_ext}_{suffix:05d}"
                        suffix += 1
                    seen_stems.add(stem.casefold())
                    dst_img = sp_img_dir / f"{stem}{abs_src.suffix}"
                    dst_lbl = sp_lbl_dir / f"{stem}.txt"
                    # YOLO labels have no metadata to disambiguate raw versus
                    # displayed pixels. Bake orientation into tagged photos only.
                    with Image.open(abs_src) as source_image:
                        tagged = 2 <= exif_orientation(source_image) <= 8
                        if tagged:
                            upright = orient_image(source_image, im).convert("RGB")
                            upright.info.pop("exif", None)
                            dst_img = dst_img.with_suffix(".png")
                            with dst_img.open("xb") as target:
                                upright.save(target, format="PNG")
                    if not tagged:
                        _link_or_copy_file(abs_src, dst_img)
                    generated_rels.append(dst_img.relative_to(stage_dir).as_posix())

                    iw = max(1.0, float(im["width"]))
                    ih = max(1.0, float(im["height"]))
                    lines: list[str] = []
                    for a in anns_by_img[im["id"]]:
                        if int(a.get("iscrowd", 0)) != 0:
                            continue
                        cid = int(a["category_id"])
                        if cid not in cid_to_idx:
                            continue
                        ln = _ann_to_yolo_line(a, cid_to_idx[cid], iw, ih, want_masks=bool(ds.has_masks))
                        if ln is not None:
                            lines.append(ln)
                    dst_lbl.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
                    generated_rels.append(dst_lbl.relative_to(stage_dir).as_posix())
                yolo_dict[sp_name] = f"images/{sp_name}"
            yolo_dict["names"] = names_map
            stage_yolo_yaml = stage_dir / yolo_yaml_name
            stage_yolo_yaml.write_text(yaml.safe_dump(yolo_dict, sort_keys=False), encoding="utf-8")
            generated_rels.append(stage_yolo_yaml.relative_to(stage_dir).as_posix())

        unique_rels = sorted(set(generated_rels))
        for rel_chk in unique_rels:
            if not (stage_dir / rel_chk).is_file():
                raise RuntimeError(f"Staged split verification failed: missing '{rel_chk}' in '{stage_dir}'.")

        (stage_dir / ".sparrow_split_manifest.json").write_text(
            json.dumps(
                {
                    "generator": "sparrow.datasets.split_dataset",
                    "format": fmt,
                    "seed": int(seed),
                    "ratios": [r_train, r_val, r_test],
                    "generated_files": unique_rels,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

        # 4. Atomically swap stage_dir into out_root and remove only verified owned files from the old directory
        if not out_root.exists():
            os.rename(stage_dir, out_root)
        else:
            backup_dir = out_root.parent / f".{out_root.name}.sparrow_prev_{os.getpid()}_{time.time_ns()}"
            os.rename(out_root, backup_dir)
            try:
                os.rename(stage_dir, out_root)
            except Exception:
                if not out_root.exists() and backup_dir.exists():
                    os.rename(backup_dir, out_root)
                raise
            for rel_old in prev_owned_to_remove:
                (backup_dir / rel_old).unlink(missing_ok=True)
            for d_old in sorted((p for p in backup_dir.rglob("*") if p.is_dir()), key=lambda x: len(x.parts), reverse=True):
                if not any(d_old.iterdir()):
                    d_old.rmdir()
            if backup_dir.is_dir() and not any(backup_dir.iterdir()):
                backup_dir.rmdir()
    except Exception:
        if stage_dir.exists():
            shutil.rmtree(stage_dir, ignore_errors=True)
        raise

    if fmt == "yolo":
        return yolo_yaml_final
    return coco_yaml_path


def audit_dataset(
    data: str | Path, *, imgsz: int = 640, deep: bool = False,
    output: str | Path | None = None, previews: int = 12,
    splits: tuple[str, ...] | str | None = None,
) -> dict[str, Any]:
    """Inspect labels and geometry. Optionally compare pixels and write a local HTML report.

    By default includes all splits. Pass splits=("train", "val") to set test aside.
    Use previews=0 for a report without embedded images.
    The audit never edits source data or changes which examples are used for training.
    """
    from ._audit import inspect_dataset

    if isinstance(splits, str):
        splits = tuple(s.strip() for s in splits.split(","))
    if splits is not None and (not splits or set(splits) - {"train", "val", "test"}):
        raise ValueError("Choose splits from train, val and test.")
    ds = resolve_dataset(data, _audit=True, _splits=splits)
    if splits is not None:
        missing = set(splits) - ds.splits.keys()
        if missing:
            raise ValueError(f"Dataset has no {', '.join(sorted(missing))} split. Check your dataset paths.")
        ds.splits = {k: v for k, v in ds.splits.items() if k in splits}
        ds.has_masks = any(s.has_masks for s in ds.splits.values())
    return inspect_dataset(ds, imgsz, deep, output, previews)

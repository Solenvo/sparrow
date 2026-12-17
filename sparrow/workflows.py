"""Streaming Video / Webcam / RTSP Inference & Zero-Shot Apache-2.0 Auto-Labeling Workflows."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
from typing import Any, Iterator

import numpy as np
import yaml

from .datasets import IMAGE_EXTS, split_dataset
from .results import Boxes, Masks, PredictionResult
from .ui import AdaptiveProgressBar
from .video import (  # noqa: F401
    VIDEO_EXTS,
    VideoWriterHandle,
    is_live_stream_source,
    is_video_or_stream_source,
    iter_hyper_video,
)

_VideoWriterHandle = VideoWriterHandle


def iter_video_predictions(
    sparrow_obj: Any,
    source: Any,
    *,
    conf: float = 0.25,
    iou: float = 0.50,
    imgsz: int = 640,
    max_det: int = 100,
    mode: str = "standard",
    want_masks: bool = True,
    save: bool = False,
    save_path_or_dir: str | Path = "runs/predict",
    stride: int = 1,
    max_frames: int | None = None,
    batch: int = 1,
    rect: bool | str = "auto",
    drop_stale: bool | None = None,
    tracker: Any = None,
    quiet: bool = False,
) -> Iterator[PredictionResult]:
    """Stream predictions frame-by-frame over a video file, webcam, or RTSP stream with O(1) memory."""
    return iter_hyper_video(
        sparrow_obj,
        source,
        conf=conf,
        iou=iou,
        imgsz=imgsz,
        max_det=max_det,
        mode=mode,
        want_masks=want_masks,
        save=save,
        save_path_or_dir=save_path_or_dir,
        stride=stride,
        max_frames=max_frames,
        batch=batch,
        rect=rect,
        drop_stale=drop_stale,
        tracker=tracker,
        quiet=quiet,
    )


def autolabel_folder(
    sparrow_obj: Any,
    source: str | Path,
    output_dir: str | Path,
    *,
    conf: float = 0.35,
    iou: float = 0.50,
    imgsz: int = 640,
    mode: str = "standard",
    masks: bool | None = None,
    classes: list[str] | None = None,
    format: str = "yolo",
    ratios: tuple[float, float, float] = (80.0, 10.0, 10.0),
    seed: int = 2026,
    quiet: bool = False,
) -> dict[str, Any]:
    """Auto-label raw images with Sparrow (e.g. `sparrow-l`) into a ready-to-train YOLO or COCO dataset."""
    src_dir = Path(source).expanduser().resolve()
    if not src_dir.is_dir():
        raise FileNotFoundError(f"Auto-label source directory not found: {src_dir}")
    out_root = Path(output_dir).expanduser().resolve()
    # A previous run may have created copies and split images under the input folder.
    nested_output = out_root != src_dir and out_root.is_relative_to(src_dir)
    imgs = sorted(
        p for p in src_dir.rglob("*")
        if p.suffix.lower() in IMAGE_EXTS and p.is_file() and not (nested_output and p.is_relative_to(out_root))
    )
    if not imgs:
        raise FileNotFoundError(f"No images found inside directory: {src_dir}")

    out_root.mkdir(parents=True, exist_ok=True)
    want_masks = (sparrow_obj.task == "segment") if masks is None else bool(masks)

    # Optional class whitelist & contiguous remapping (e.g. classes=["person", "car"] -> 0, 1)
    model_names: dict[int, str] = sparrow_obj.names
    if classes:
        inv_map = {nm.lower(): cid for cid, nm in model_names.items()}
        keep_orig_ids: list[int] = []
        target_names: list[str] = []
        for req_nm in classes:
            key = req_nm.strip().lower()
            if key in inv_map:
                keep_orig_ids.append(inv_map[key])
                target_names.append(model_names[inv_map[key]])
            elif key.isdigit() and int(key) in model_names:
                keep_orig_ids.append(int(key))
                target_names.append(model_names[int(key)])
        if not keep_orig_ids:
            raise ValueError(f"None of requested classes {classes} match model classes: {list(model_names.values())[:15]}...")
        orig_to_new = {orig: idx for idx, orig in enumerate(keep_orig_ids)}
    else:
        target_names = [model_names[i] for i in range(len(model_names))]
        orig_to_new = {i: i for i in range(len(model_names))}

    fmt = format.strip().lower()
    img_stage = out_root / "images"
    lbl_stage = out_root / "labels"
    img_stage.mkdir(parents=True, exist_ok=True)
    if fmt == "yolo":
        lbl_stage.mkdir(parents=True, exist_ok=True)

    pbar = AdaptiveProgressBar(len(imgs), prefix="Auto-labeling", quiet=quiet)
    total_dets = 0
    staged_images: list[str] = []
    coco_images: list[dict[str, Any]] = []
    coco_anns: list[dict[str, Any]] = []
    next_ann_id = 1

    for idx, img_p in enumerate(imgs, start=1):
        res_list = sparrow_obj.predict(
            img_p, conf=conf, iou=iou, imgsz=imgsz, mode=mode, masks=want_masks, save=False, quiet=True
        )
        res: PredictionResult = res_list[0]
        # Filter & remap classes if requested
        if classes:
            keep_mask = np.array([int(c) in orig_to_new for c in res.boxes.cls], dtype=bool)
            new_xyxy = res.boxes.xyxy[keep_mask]
            new_conf = res.boxes.conf[keep_mask]
            new_cls = np.array([orig_to_new[int(c)] for c in res.boxes.cls[keep_mask]], dtype=np.int64)
            new_masks = None
            if res.masks is not None and len(res.masks) == len(res.boxes):
                if res.masks._roi_masks is not None:
                    new_masks = Masks([rm for rm, k in zip(res.masks._roi_masks, keep_mask) if k], res.orig_shape)
                else:
                    new_masks = Masks(res.masks.data[keep_mask], res.orig_shape)
            res = PredictionResult(
                boxes=Boxes(new_xyxy, new_conf, new_cls, res.orig_shape),
                masks=new_masks,
                names={i: nm for i, nm in enumerate(target_names)},
                orig_shape=res.orig_shape,
                path=res.path,
            )

        total_dets += len(res)
        rel_stem = img_p.relative_to(src_dir).with_suffix("").as_posix().replace("/", "__")
        dst_img = img_stage / f"{rel_stem}{img_p.suffix.lower()}"
        if dst_img.resolve() != img_p.resolve():
            shutil.copy2(img_p, dst_img)

        if fmt == "yolo":
            staged_images.append(dst_img.relative_to(out_root).as_posix())
            lines = res.to_yolo_lines(masks=want_masks)
            (lbl_stage / f"{rel_stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        else:
            coco_images.append(
                {
                    "id": idx,
                    "file_name": dst_img.name,
                    "width": res.orig_shape[1],
                    "height": res.orig_shape[0],
                    "sparrow_exif_transpose": True,
                }
            )
            anns = res.to_coco_annotations(image_id=idx, start_ann_id=next_ann_id)
            coco_anns.extend(anns)
            next_ann_id += len(anns)
        pbar.update(idx, {"dets": total_dets})
    pbar.close()

    # Resolve the source explicitly. A bare images/ directory is treated as YOLO
    # and loses both the class list and any COCO annotations outside that directory.
    raw_yaml = out_root / "raw_data.yaml"
    raw_spec: dict[str, Any] = {"path": str(out_root), "names": target_names}
    if fmt == "yolo":
        # Reusing the output directory must not include stale images.
        (out_root / "raw_images.txt").write_text("\n".join(staged_images) + "\n", encoding="utf-8")
        raw_spec["train"] = "raw_images.txt"
    else:
        ann_file = out_root / "annotations.json"
        raw_spec["train"] = {"images": "images", "annotations": ann_file.name}
        ann_file.write_text(
            json.dumps(
                {
                    "images": coco_images,
                    "annotations": coco_anns,
                    "categories": [{"id": i, "name": nm} for i, nm in enumerate(target_names)],
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    raw_yaml.write_text(yaml.safe_dump(raw_spec, sort_keys=False), encoding="utf-8")
    split_dir = out_root / "splits"
    dataset_yaml = split_dataset(raw_yaml, output_dir=split_dir, ratios=ratios, seed=seed, format=fmt)
    return {
        "source": str(src_dir),
        "output_dir": str(out_root),
        "dataset_yaml": str(dataset_yaml),
        "format": fmt,
        "task": "segment" if want_masks else "detect",
        "images": len(imgs),
        "detections": total_dets,
        "classes": target_names,
    }

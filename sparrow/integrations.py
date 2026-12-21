"""Ecosystem Integrations: Roboflow Dataset Download / Active-Learning Upload & SAHI Model Adapter."""

from __future__ import annotations

import os
from pathlib import Path
import re
import tempfile
from typing import Any

import numpy as np
import yaml

from .results import PredictionResult


def parse_roboflow_spec(spec: str) -> tuple[str, str, int]:
    """Parse `'roboflow://ws/proj/1'`, `'ws/proj/1'`, or a Roboflow Universe/App URL into `(workspace, project, version)`."""
    s = str(spec).strip()
    if s.lower().startswith("roboflow://"):
        s = s[len("roboflow://") :]
    elif s.lower().startswith(("http://", "https://")):
        # Handle https://universe.roboflow.com/<ws>/<proj>/dataset/<ver> or https://app.roboflow.com/<ws>/<proj>/<ver>
        m_uni = re.search(r"roboflow\.com/([^/?#]+)/([^/?#]+)/(?:dataset|model)/(\d+)", s, flags=re.IGNORECASE)
        if m_uni:
            return m_uni.group(1), m_uni.group(2), int(m_uni.group(3))
        m_app = re.search(r"roboflow\.com/([^/?#]+)/([^/?#]+)/(\d+)", s, flags=re.IGNORECASE)
        if m_app:
            return m_app.group(1), m_app.group(2), int(m_app.group(3))
        raise ValueError(
            f"Unrecognized Roboflow URL '{spec}'. Expected 'roboflow://<workspace>/<project>/<version>' "
            "or 'https://universe.roboflow.com/<workspace>/<project>/dataset/<version>'."
        )

    parts = [p for p in s.strip("/").split("/") if p]
    if len(parts) == 3 and parts[2].lstrip("vV").isdigit():
        return parts[0], parts[1], int(parts[2].lstrip("vV"))
    raise ValueError(
        f"Invalid Roboflow dataset specifier '{spec}'. Use 'roboflow://<workspace>/<project>/<version>' "
        "(e.g. 'roboflow://my-team/pcb-defects/2')."
    )


def download_roboflow_dataset(
    spec: str,
    *,
    api_key: str | None = None,
    format: str = "yolov8",
    output_dir: str | Path | None = None,
) -> Path:
    """Download a Roboflow dataset version and return its ready-to-train `data.yaml` (or root folder) path."""
    ws, proj, ver = parse_roboflow_spec(spec)
    dest_dir = (
        Path(output_dir).expanduser().resolve()
        if output_dir is not None
        else (Path.cwd() / "data" / "roboflow" / f"{ws}_{proj}_v{ver}").resolve()
    )
    yaml_cand = dest_dir / "data.yaml"
    if yaml_cand.is_file():
        return yaml_cand

    key = (api_key or os.environ.get("ROBOFLOW_API_KEY") or "").strip()
    if not key:
        raise ValueError(
            "Roboflow download requires an API key. Pass `api_key='...'` or set `ROBOFLOW_API_KEY` in your environment."
        )
    try:
        from roboflow import Roboflow  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "Roboflow integration requires the `roboflow` package. Install via: `pip install roboflow`"
        ) from exc

    dest_dir.parent.mkdir(parents=True, exist_ok=True)
    rf = Roboflow(api_key=key)
    dataset = rf.workspace(ws).project(proj).version(ver).download(model_format=format, location=str(dest_dir))
    loc = Path(getattr(dataset, "location", dest_dir)).resolve()
    if (loc / "data.yaml").is_file():
        return loc / "data.yaml"
    return loc


def upload_to_roboflow(
    results: PredictionResult | list[PredictionResult],
    *,
    project_spec: str,
    api_key: str | None = None,
    split: str = "train",
    tag: str = "sparrow-active-learning",
    min_conf: float = 0.0,
    max_conf: float = 1.0,
) -> dict[str, Any]:
    """Upload `PredictionResult` images + pre-annotations to a Roboflow project for active-learning curation."""
    key = (api_key or os.environ.get("ROBOFLOW_API_KEY") or "").strip()
    if not key:
        raise ValueError(
            "Roboflow upload requires an API key. Pass `api_key='...'` or set `ROBOFLOW_API_KEY` in your environment."
        )
    try:
        from roboflow import Roboflow  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "Roboflow integration requires the `roboflow` package. Install via: `pip install roboflow`"
        ) from exc

    s_clean = project_spec.strip()
    if s_clean.lower().startswith("roboflow://"):
        s_clean = s_clean[len("roboflow://") :]
    parts = [p for p in s_clean.strip("/").split("/") if p]
    if len(parts) < 2:
        raise ValueError(f"Expected '<workspace>/<project>' for `project_spec`, got '{project_spec}'.")
    ws, proj_name = parts[0], parts[1]

    rf_proj = Roboflow(api_key=key).workspace(ws).project(proj_name)
    res_list = [results] if isinstance(results, PredictionResult) else list(results)
    uploaded = 0
    skipped = 0

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        for idx, res in enumerate(res_list):
            if len(res) > 0:
                c_vals = res.boxes.conf
                if not np.any((c_vals >= min_conf) & (c_vals <= max_conf)):
                    skipped += 1
                    continue
            if res.path and Path(res.path).is_file():
                img_p = Path(res.path)
            elif res.orig_img is not None:
                img_p = td_p / f"sparrow_frame_{idx:05d}.jpg"
                res.orig_img.save(img_p, quality=94)
            else:
                skipped += 1
                continue

            lbl_p = td_p / f"{img_p.stem}.txt"
            lbl_lines = res.to_yolo_lines(masks=res.masks is not None)
            lbl_p.write_text("\n".join(lbl_lines) + ("\n" if lbl_lines else ""), encoding="utf-8")
            lbl_map_p = td_p / "data.yaml"
            if not lbl_map_p.is_file():
                lbl_map_p.write_text(
                    yaml.safe_dump({"names": [res.names[i] for i in sorted(res.names.keys())]}, sort_keys=False),
                    encoding="utf-8",
                )
            rf_proj.upload(
                image_path=str(img_p),
                annotation_path=str(lbl_p),
                annotation_labelmap=str(lbl_map_p),
                split=split,
                tag_names=[tag] if tag else None,
            )
            uploaded += 1

    return {"workspace": ws, "project": proj_name, "uploaded": uploaded, "skipped": skipped, "split": split}


def create_sahi_detection_model(
    model_or_path: Any = "sparrow",
    *,
    conf: float = 0.38,
    iou: float = 0.50,
    device: str = "auto",
    backend: str = "auto",
    masks: bool | None = None,
) -> Any:
    """Wrap a `Sparrow` model as a `sahi.models.base.DetectionModel` for `sahi.predict.get_sliced_prediction`."""
    try:
        from sahi.models.base import DetectionModel  # type: ignore
        from sahi.prediction import ObjectPrediction  # type: ignore
        from sahi.utils.compatibility import fix_full_shape_list, fix_shift_amount_list
        from sahi.utils.cv import get_coco_segmentation_from_bool_mask
    except ImportError as exc:
        raise ImportError(
            "SAHI adapter requires `sahi` (`pip install sahi`). Tip: Sparrow also includes built-in zero-dependency "
            "NxM sliced inference via `model.predict(img, mode='sliced', slice_size=640, overlap=0.20)`!"
        ) from exc

    from .api import Sparrow

    sp = model_or_path if isinstance(model_or_path, Sparrow) else Sparrow(
        model_or_path, device=device, backend=backend, quiet=True
    )

    class SparrowSahiDetectionModel(DetectionModel):  # type: ignore[misc]
        def load_model(self) -> None:
            self.model = sp
            self.category_mapping = {str(k): v for k, v in sp.names.items()}

        def perform_inference(self, image: np.ndarray) -> None:
            # SAHI passes RGB uint8 HWC numpy arrays to `perform_inference`
            self._original_predictions = sp.predict(
                image, conf=float(self.confidence_threshold), iou=iou, masks=masks, bgr=False, quiet=True
            )

        def _create_object_prediction_list_from_original_predictions(
            self,
            shift_amount_list: list[list[int]] | None = None,
            full_shape_list: list[list[int]] | None = None,
        ) -> None:
            shifts = fix_shift_amount_list(shift_amount_list)
            shapes = fix_full_shape_list(full_shape_list)
            all_preds: list[list[Any]] = []
            for idx, res in enumerate(self._original_predictions):
                sx, sy = shifts[idx] if idx < len(shifts) else (0, 0)
                shape = shapes[idx] if shapes and idx < len(shapes) else None
                fh, fw = shape or (res.orig_shape[0] + sy, res.orig_shape[1] + sx)
                crops = res.masks.iter_crops() if res.masks is not None and len(res.masks) == len(res.boxes) else []
                frame_objs = []
                for i in range(len(res.boxes)):
                    cid = int(res.boxes.cls[i])
                    cname = res.names.get(cid, f"class_{cid}")
                    # Polygons live in tile coordinates. SAHI adds the tile offset
                    # when it merges predictions, including disconnected regions.
                    segmentation = None
                    if crops:
                        crop, ox, oy = crops[i]
                        polygons = get_coco_segmentation_from_bool_mask(crop) if crop.size else []
                        if polygons:
                            segmentation = [
                                (np.asarray(p).reshape(-1, 2) + (ox, oy)).ravel().tolist() for p in polygons
                            ]
                    frame_objs.append(
                        ObjectPrediction(
                            bbox=res.boxes.xyxy[i].tolist(),
                            category_id=cid,
                            category_name=cname,
                            score=float(res.boxes.conf[i]),
                            segmentation=segmentation,
                            shift_amount=[int(sx), int(sy)],
                            full_shape=[int(fh), int(fw)],
                        )
                    )
                all_preds.append(frame_objs)
            self._object_prediction_list_per_image = all_preds

    sahi_m = SparrowSahiDetectionModel(confidence_threshold=conf, load_at_init=False)
    sahi_m.load_model()
    return sahi_m

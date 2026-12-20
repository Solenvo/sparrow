"""Regression tests for packaging markers, safe checkpoint loading, public validation, CPU backends, and dataset splitting."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any
import warnings

import numpy as np
from PIL import Image
import pytest
import torch
from torch.utils.data import DataLoader
import yaml

from sparrow import Sparrow
from sparrow.coco_eval import evaluate as coco_eval_reference
from sparrow.cpu_masks import RoiMask
from sparrow.data import CocoDataset, collate
from sparrow.datasets import split_dataset
from sparrow.evaluator import evaluate_split
from sparrow.hub import MODEL_REGISTRY, _safe_load_checkpoint, resolve_weights_path, verify_release_readiness
from sparrow.onnx_hyper_export import SparrowHyperOnnxModel
from sparrow.onnx_runtime import nms_and_decode_onnx_numpy


class _LegacyPicklePayload:
    """Custom class that requires unrestricted pickle (`weights_only=False`) to deserialize."""

    def __init__(self, tag: str = "legacy") -> None:
        self.tag = tag


def _write_two_image_coco_seg_fixture(root: Path) -> Path:
    img_dir = root / "images"
    ann_dir = root / "annotations"
    img_dir.mkdir(parents=True, exist_ok=True)
    ann_dir.mkdir(parents=True, exist_ok=True)

    for fname in ("img1.jpg", "img2.jpg"):
        arr = np.full((128, 128, 3), 120, dtype=np.uint8)
        arr[32:96, 32:96] = (220, 60, 40)
        Image.fromarray(arr).save(img_dir / fname, quality=95)

    coco = {
        "images": [
            {"id": 1, "file_name": "img1.jpg", "width": 128, "height": 128},
            {"id": 2, "file_name": "img2.jpg", "width": 128, "height": 128},
        ],
        "annotations": [
            {
                "id": 1,
                "image_id": 1,
                "category_id": 1,
                "bbox": [32.0, 32.0, 64.0, 64.0],
                "area": 4096.0,
                "iscrowd": 0,
                "segmentation": [[32.0, 32.0, 96.0, 32.0, 96.0, 96.0, 32.0, 96.0]],
            },
            {
                "id": 2,
                "image_id": 2,
                "category_id": 1,
                "bbox": [16.0, 16.0, 48.0, 48.0],
                "area": 2304.0,
                "iscrowd": 0,
                "segmentation": [[16.0, 16.0, 64.0, 16.0, 64.0, 64.0, 16.0, 64.0]],
            },
        ],
        "categories": [{"id": 1, "name": "target"}],
    }
    ann_path = ann_dir / "val.json"
    ann_path.write_text(json.dumps(coco), encoding="utf-8")
    yaml_path = root / "dataset.yaml"
    yaml_path.write_text(
        yaml.safe_dump(
            {
                "path": str(root),
                "names": {0: "target"},
                "val": {"images": str(img_dir), "annotations": str(ann_path)},
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    return yaml_path


class _PerfectSingleImageEngine:
    """Stub runtime engine returning an exact match on image 1."""

    is_exported_runtime = True
    requested_backend = "onnxruntime"
    active_tier = "stub-runtime"

    def infer_single_letterboxed(
        self,
        x_1chw: Any,
        transform: tuple[float, float, float, float],
        orig_wh: tuple[int, int],
        *,
        conf: float = 0.001,
        iou: float = 0.65,
        max_det: int = 100,
        want_masks: bool = True,
        sil_alpha: float = 0.0,
        return_mask_scores: bool = False,
    ) -> Any:
        boxes = np.array([[32.0, 32.0, 96.0, 96.0]], dtype=np.float32)
        scores = np.array([0.99], dtype=np.float32)
        labels = np.array([0], dtype=np.int64)
        masks = [RoiMask(32, 32, np.ones((64, 64), dtype=bool), orig_wh)] if want_masks else None
        if return_mask_scores:
            return boxes, scores, labels, masks, scores
        return boxes, scores, labels, masks


def test_pyproject_pep508_dependency_markers() -> None:
    from packaging.requirements import Requirement
    from setuptools.config.pyprojecttoml import read_configuration

    repo_root = Path(__file__).resolve().parent.parent
    data = read_configuration(repo_root / "pyproject.toml", ignore_option_errors=True)
    proj = data["project"]
    for dep in proj.get("dependencies", []):
        req = Requirement(dep)
        assert req.name
    for extra_name, deps in proj.get("optional-dependencies", {}).items():
        for dep in deps:
            req = Requirement(dep)
            assert req.name, f"Invalid requirement in extra '{extra_name}': {dep}"
            if req.marker is not None:
                _ = req.marker.evaluate()


def test_val_limit_restricts_coco_eval_image_ids(tmp_path: Path) -> None:
    pytest.importorskip("pycocotools")
    yaml_path = _write_two_image_coco_seg_fixture(tmp_path)
    res = evaluate_split(
        _PerfectSingleImageEngine(),  # type: ignore[arg-type]
        yaml_path,
        split="val",
        limit=1,
        protocol="coco",
        scorer="runtime",
        target_precision=0.90,
        quiet=True,
    )
    assert res["images"] == 1
    point = res["confidence"]["overall"]
    assert point == res["confidence"]["per_class"]["target"]
    assert point["tp"] == 1 and point["fp"] == point["fn"] == 0
    assert res["mAP50_95"] == 100.0
    assert res["mAP50"] == 100.0
    assert res["mask_mAP50_95"] == 100.0
    assert res["mask_mAP50"] == 100.0


def test_val_protocol_coco_raises_when_pycocotools_missing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    yaml_path = _write_two_image_coco_seg_fixture(tmp_path)
    monkeypatch.setitem(sys.modules, "pycocotools", None)
    monkeypatch.setitem(sys.modules, "pycocotools.coco", None)
    monkeypatch.setitem(sys.modules, "pycocotools.cocoeval", None)

    with pytest.raises(ImportError, match="pycocotools"):
        evaluate_split(
            _PerfectSingleImageEngine(),  # type: ignore[arg-type]
            yaml_path,
            split="val",
            limit=1,
            protocol="coco",
            scorer="runtime",
            quiet=True,
        )

    res_auto = evaluate_split(
        _PerfectSingleImageEngine(),  # type: ignore[arg-type]
        yaml_path,
        split="val",
        limit=1,
        protocol="auto",
        scorer="runtime",
        quiet=True,
    )
    assert res_auto["protocol"] == "yolo"
    assert res_auto["coco"] is None
    assert res_auto["mAP50"] >= 99.5


def test_split_dataset_flat_numeric_filenames_80_10_10(tmp_path: Path) -> None:
    src = tmp_path / "numeric_ds"
    img_dir = src / "images"
    lbl_dir = src / "labels"
    img_dir.mkdir(parents=True)
    lbl_dir.mkdir(parents=True)

    # Test both single-class and multi-class numeric stems (`0001.jpg` .. `0020.jpg`)
    names = {i: f"cls_{i}" for i in range(20)}
    for idx in range(1, 21):
        stem = f"{idx:04d}"
        Image.fromarray(np.zeros((64, 64, 3), dtype=np.uint8)).save(img_dir / f"{stem}.jpg")
        cls_id = idx - 1
        (lbl_dir / f"{stem}.txt").write_text(f"{cls_id} 0.5 0.5 0.4 0.4\n", encoding="utf-8")

    (src / "data.yaml").write_text(
        yaml.safe_dump({"path": str(src), "train": "images", "names": names}, sort_keys=False),
        encoding="utf-8",
    )

    out_yaml = split_dataset(src, output_dir=tmp_path / "split_out", ratios=(0.8, 0.1, 0.1), seed=2026)
    cfg = yaml.safe_load(out_yaml.read_text(encoding="utf-8"))
    assert set(cfg.keys()) >= {"train", "val", "test"}

    n_train = len(json.loads(Path(cfg["train"]["annotations"]).read_text(encoding="utf-8"))["images"])
    n_val = len(json.loads(Path(cfg["val"]["annotations"]).read_text(encoding="utf-8"))["images"])
    n_test = len(json.loads(Path(cfg["test"]["annotations"]).read_text(encoding="utf-8"))["images"])
    assert (n_train, n_val, n_test) == (16, 2, 2)


def test_safe_loader_rejects_unsafe_pickle_by_default_and_verifies_preset_hashes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    unsafe_pt = tmp_path / "legacy_unsafe.pt"
    torch.save({"state_dict": {"w": torch.ones(2)}, "legacy_obj": _LegacyPicklePayload("x")}, unsafe_pt)

    with pytest.raises(RuntimeError, match="weights_only=True"):
        _safe_load_checkpoint(unsafe_pt)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        loaded = _safe_load_checkpoint(unsafe_pt, allow_unsafe_pickle=True)
        assert isinstance(loaded["legacy_obj"], _LegacyPicklePayload)
        assert any("allow_unsafe_pickle=True" in str(w.message) for w in caught)

    # Corrupted official preset in SPARROW_WEIGHTS_DIR and SPARROW_CACHE_DIR must fail SHA-256 check
    bad_weights_dir = tmp_path / "bad_weights"
    bad_weights_dir.mkdir()
    bad_sparrow = bad_weights_dir / MODEL_REGISTRY["sparrow"].filename
    bad_sparrow.write_bytes(b"corrupted-preset-bytes")
    monkeypatch.setenv("SPARROW_WEIGHTS_DIR", str(bad_weights_dir))

    with pytest.raises(ValueError, match="SHA-256 checksum mismatch"):
        resolve_weights_path("sparrow", auto_download=False)

    monkeypatch.delenv("SPARROW_WEIGHTS_DIR", raising=False)
    cache_dir = tmp_path / "cache_root"
    cache_weights = cache_dir / "weights"
    cache_weights.mkdir(parents=True)
    cached_sparrow = cache_weights / MODEL_REGISTRY["sparrow"].filename
    cached_sparrow.write_bytes(b"corrupted-cached-preset")
    monkeypatch.setenv("SPARROW_CACHE_DIR", str(cache_dir))

    with pytest.raises(ValueError, match="SHA-256 checksum mismatch"):
        resolve_weights_path(cached_sparrow, auto_download=False)


def test_onnx_high_recall_budgets_and_maskness_rescoring() -> None:
    sp = Sparrow("sparrow-nano", pretrained=False, device="cpu", backend="pytorch", quiet=True)
    w_fast = SparrowHyperOnnxModel(sp.engine.raw_deployed_cpu, size=320, max_detections=100)
    w_eval = SparrowHyperOnnxModel(sp.engine.raw_deployed_cpu, size=320, max_detections=300)
    assert w_eval.k_v > w_fast.k_v
    assert w_eval.k_s > w_fast.k_s

    dets = np.zeros((1, 2, 6), dtype=np.float32)
    dets[0, 0] = [16.0, 16.0, 80.0, 80.0, 0.90, 0.0]
    coefs = np.zeros((1, 2, 32), dtype=np.float32)
    coefs[0, 0, 0] = 2.0  # Moderate foreground logit -> maskness strictly in (0, 1)
    protos = np.zeros((1, 32, 32, 32), dtype=np.float32)
    protos[0, 0, 4:20, 4:20] = 1.0

    boxes, scores, labels, masks, mask_scores = nms_and_decode_onnx_numpy(
        dets,
        coefs,
        protos,
        (1.0, 1.0, 0.0, 0.0),
        (128, 128),
        imgsz=128,
        conf_thres=0.05,
        iou_thres=0.60,
        max_det=10,
        want_masks=True,
        return_mask_scores=True,
    )
    assert len(boxes) == 1
    assert masks is not None and len(masks) == 1 and masks[0].mask.any()
    assert 0.0 < float(mask_scores[0]) < float(scores[0])


def test_public_val_matches_v4_reference_and_cpu_avx2_emits_masks(tmp_path: Path) -> None:
    pytest.importorskip("pycocotools")
    repo_root = Path(__file__).resolve().parent.parent
    weights_pt = repo_root / "weights" / "sparrow.pt"
    sample_img = repo_root / "demo" / "examples" / "street_scene.jpg"
    if not (weights_pt.is_file() and sample_img.is_file()):
        pytest.skip("Official weights or sample image unavailable in minimal checkout.")

    with Image.open(sample_img) as im:
        w, h = im.size
        img_copy = tmp_path / "images" / "street.jpg"
        img_copy.parent.mkdir(parents=True)
        im.save(img_copy)

    # Run public Sparrow("sparrow", device="cpu").predict to seed realistic GT on street_scene.jpg
    sp_cpu = Sparrow("sparrow", device="cpu", backend="auto", quiet=True)
    pred0 = sp_cpu.predict(img_copy, conf=0.50, quiet=True)[0]
    assert len(pred0) > 0 and pred0.masks is not None

    anns = []
    for idx in range(min(3, len(pred0))):
        x1, y1, x2, y2 = [float(v) for v in pred0.boxes.xyxy[idx].tolist()]
        cid = MODEL_REGISTRY["sparrow"] and sp_cpu.category_ids[int(pred0.boxes.cls[idx].item())]
        poly = pred0.masks.xy[idx].reshape(-1).tolist() if idx < len(pred0.masks.xy) and len(pred0.masks.xy[idx]) >= 3 else [
            x1, y1, x2, y1, x2, y2, x1, y2
        ]
        anns.append(
            {
                "id": idx + 1,
                "image_id": 1,
                "category_id": int(cid),
                "bbox": [x1, y1, max(1.0, x2 - x1), max(1.0, y2 - y1)],
                "area": max(1.0, (x2 - x1) * (y2 - y1)),
                "iscrowd": 0,
                "segmentation": [poly],
            }
        )
    cats = [{"id": cid, "name": nm} for cid, nm in zip(sp_cpu.category_ids, sp_cpu.names.values())]
    ann_json = tmp_path / "val.json"
    ann_json.write_text(
        json.dumps({"images": [{"id": 1, "file_name": "street.jpg", "width": w, "height": h}], "annotations": anns, "categories": cats}),
        encoding="utf-8",
    )
    yaml_p = tmp_path / "coco_mini.yaml"
    yaml_p.write_text(
        yaml.safe_dump(
            {
                "path": str(tmp_path),
                "names": {i: nm for i, nm in sp_cpu.names.items()},
                "val": {"images": str(tmp_path / "images"), "annotations": str(ann_json)},
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    # 1. Public `Sparrow(..., backend="auto").val()` must use `pytorch-v4` and match `coco_eval.evaluate(..., scorer="v4")`
    pub_metrics = sp_cpu.val(data=yaml_p, imgsz=640, protocol="coco", scorer="v4", quiet=True)
    assert pub_metrics["scorer"] == "v4"
    assert pub_metrics["backend"].startswith("pytorch-v4")

    loader = DataLoader(CocoDataset(str(tmp_path / "images"), str(ann_json), size=640), batch_size=1, collate_fn=collate)
    ref_metrics = coco_eval_reference(sp_cpu.engine.raw_deployed_cpu, loader, torch.device("cpu"), amp=False, scorer="v4")
    assert abs(pub_metrics["mAP50_95"] - round(ref_metrics["AP"] * 100.0, 2)) <= 0.05
    assert abs(pub_metrics["mask_mAP50_95"] - round(ref_metrics["mask_AP"] * 100.0, 2)) <= 0.05

    # 2. Explicit `cpu-avx2` runtime validation must emit masks (never 0 masks) when C++ compiler is available
    sp_avx2 = Sparrow("sparrow", device="cpu", backend="cpu-avx2", quiet=True)
    if sp_avx2.engine._get_cpu_float_engine((640, 640)) is not None:
        avx_metrics = sp_avx2.val(data=yaml_p, imgsz=640, protocol="coco", scorer="runtime", quiet=True)
        assert avx_metrics["scorer"] == "runtime"
        assert avx_metrics["mask_mAP50"] > 50.0


def test_cross_domain_json_contains_no_negative_coco_sentinels() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    data = json.loads((repo_root / "runs" / "cross_domain_benchmarks.json").read_text(encoding="utf-8"))

    def _walk(node: Any) -> None:
        if isinstance(node, dict):
            for v in node.values():
                _walk(v)
        elif isinstance(node, list):
            for item in node:
                _walk(item)
        elif isinstance(node, (int, float)) and not isinstance(node, bool):
            assert float(node) > -1.0, f"Found negative sentinel value {node} in cross_domain_benchmarks.json"

    _walk(data)
    rep = verify_release_readiness(check_remote=False)
    if (repo_root / "weights" / "sparrow.pt").is_file():
        assert rep["local_ready"] is True


def test_hungarian_fallback_exact_parity_and_base_train_without_scipy_or_pycocotools(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sparrow.local_assignment as la

    rng = np.random.default_rng(2026)
    for shape in ((1, 1), (4, 9), (7, 7), (10, 5), (12, 16)):
        cost = rng.uniform(-5.0, 25.0, size=shape).astype(np.float64)
        rr, cc = la._hungarian_lsa(cost)
        assert len(rr) == min(shape)
        assert len(set(rr.tolist())) == min(shape)
        assert len(set(cc.tolist())) == min(shape)
        if la._scipy_lsa is not None:
            sr, sc = la._scipy_lsa(cost)
            assert np.isclose(float(cost[rr, cc].sum()), float(cost[sr, sc].sum()), atol=1e-9)

    # Simulate a pure base wheel environment with neither SciPy nor pycocotools installed
    monkeypatch.setattr(la, "_scipy_lsa", None)
    for mod_name in ("scipy", "scipy.optimize", "pycocotools", "pycocotools.coco", "pycocotools.cocoeval"):
        monkeypatch.setitem(sys.modules, mod_name, None)

    ds_root = tmp_path / "base_train_ds"
    (ds_root / "images").mkdir(parents=True)
    (ds_root / "labels").mkdir(parents=True)
    for idx in range(4):
        arr = np.full((160, 160, 3), 90 + idx * 10, dtype=np.uint8)
        arr[40:110, 45:115] = (220, 80, 50)
        Image.fromarray(arr).save(ds_root / "images" / f"f{idx}.jpg")
        (ds_root / "labels" / f"f{idx}.txt").write_text(f"{idx % 2} 0.5 0.5 0.4 0.4\n", encoding="utf-8")
    data_yaml = ds_root / "data.yaml"
    data_yaml.write_text(
        yaml.safe_dump({"path": str(ds_root), "train": "images", "val": "images", "names": {0: "person", 1: "car"}}),
        encoding="utf-8",
    )

    sp = Sparrow(
        "sparrow-nano",
        pretrained=False,
        num_classes=2,
        class_names=["person", "car"],
        task="detect",
        device="cpu",
        backend="pytorch",
        quiet=True,
    )
    summary = sp.train(
        data=data_yaml,
        epochs=1,
        imgsz=160,
        batch=2,
        workers=0,
        val_every=1,
        output_dir=tmp_path / "base_run",
        quiet=True,
    )
    assert Path(summary["best_pt"]).is_file()
    val_res = sp.val(data=data_yaml, imgsz=160, protocol="auto", quiet=True)
    assert val_res["protocol"] == "yolo"


def test_val_max_det_300_and_non_100_caps_never_score_zero(tmp_path: Path) -> None:
    pytest.importorskip("pycocotools")
    yaml_path = _write_two_image_coco_seg_fixture(tmp_path)
    for md in (1, 50, 100, 300):
        res = evaluate_split(
            _PerfectSingleImageEngine(),  # type: ignore[arg-type]
            yaml_path,
            split="val",
            limit=1,
            max_det=md,
            protocol="coco",
            scorer="runtime",
            quiet=True,
        )
        assert res["mAP50_95"] == 100.0, f"max_det={md} returned mAP50_95={res['mAP50_95']}"
        assert res["mAP50"] == 100.0
        assert res["mask_mAP50_95"] == 100.0
        assert res["mask_mAP50"] == 100.0


def test_val_coco80_model_on_custom_id_single_class_yolo_person_and_car(tmp_path: Path) -> None:
    pytest.importorskip("pycocotools")
    from sparrow.hub import COCO80_CATEGORY_IDS, COCO80_NAMES

    class _PredClassEngine(_PerfectSingleImageEngine):
        def __init__(self, pred_cls_idx: int) -> None:
            self.pred_cls_idx = pred_cls_idx

        def infer_single_letterboxed(self, x_1chw: Any, transform: Any, orig_wh: tuple[int, int], **kw: Any) -> Any:
            out = super().infer_single_letterboxed(x_1chw, transform, orig_wh, **kw)
            labels = np.array([self.pred_cls_idx], dtype=np.int64)
            if len(out) == 5:
                return out[0], out[1], labels, out[3], out[4]
            return out[0], out[1], labels, out[3]

    for cls_name, coco80_idx in (("person", 0), ("car", 2)):
        ds_dir = tmp_path / f"yolo_1cls_{cls_name}"
        (ds_dir / "images").mkdir(parents=True)
        (ds_dir / "labels").mkdir(parents=True)
        Image.fromarray(np.full((128, 128, 3), 120, dtype=np.uint8)).save(ds_dir / "images" / "one.jpg")
        # Normalized polygon matching [32, 32, 96, 96] on 128x128 with YOLO class_id = 0
        (ds_dir / "labels" / "one.txt").write_text(
            "0 0.250000 0.250000 0.750000 0.250000 0.750000 0.750000 0.250000 0.750000\n",
            encoding="utf-8",
        )
        y_cfg = ds_dir / "data.yaml"
        y_cfg.write_text(
            yaml.safe_dump({"path": str(ds_dir), "val": "images", "names": {0: cls_name}}, sort_keys=False),
            encoding="utf-8",
        )
        res = evaluate_split(
            _PredClassEngine(coco80_idx),  # type: ignore[arg-type]
            y_cfg,
            split="val",
            protocol="coco",
            scorer="runtime",
            model_category_ids=COCO80_CATEGORY_IDS,
            model_class_names=COCO80_NAMES,
            quiet=True,
        )
        assert res["mAP50_95"] == 100.0
        assert res["mask_mAP50_95"] >= 95.0

    # Non-COCO class ("polyp") with category_id=1 must NOT falsely accept COCO "person" (category_id=1, idx=0)
    _write_two_image_coco_seg_fixture(tmp_path / "polyp_ds")
    polyp_data = json.loads((tmp_path / "polyp_ds" / "annotations" / "val.json").read_text(encoding="utf-8"))
    polyp_data["categories"] = [{"id": 1, "name": "polyp"}]
    (tmp_path / "polyp_ds" / "annotations" / "val.json").write_text(json.dumps(polyp_data), encoding="utf-8")
    (tmp_path / "polyp_ds" / "dataset.yaml").write_text(
        yaml.safe_dump(
            {
                "path": str(tmp_path / "polyp_ds"),
                "names": {0: "polyp"},
                "val": {
                    "images": str(tmp_path / "polyp_ds" / "images"),
                    "annotations": str(tmp_path / "polyp_ds" / "annotations" / "val.json"),
                },
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    res_disjoint = evaluate_split(
        _PredClassEngine(0),  # type: ignore[arg-type]
        tmp_path / "polyp_ds" / "dataset.yaml",
        split="val",
        limit=1,
        protocol="coco",
        scorer="runtime",
        model_category_ids=COCO80_CATEGORY_IDS,
        model_class_names=COCO80_NAMES,
        quiet=True,
    )
    assert res_disjoint["mAP50_95"] == 0.0


def test_split_dataset_yolo_and_both_formats_ultralytics_layout(tmp_path: Path) -> None:
    from sparrow.datasets import audit_dataset, resolve_dataset

    src = tmp_path / "seg_raw"
    (src / "images").mkdir(parents=True)
    anns = []
    imgs = []
    for i in range(1, 11):
        fname = f"im_{i:02d}.jpg"
        Image.fromarray(np.full((100, 100, 3), 80, dtype=np.uint8)).save(src / "images" / fname)
        imgs.append({"id": i, "file_name": fname, "width": 100, "height": 100})
        if i % 5 != 0:
            anns.append(
                {
                    "id": i,
                    "image_id": i,
                    "category_id": 1,
                    "bbox": [20.0, 20.0, 50.0, 50.0],
                    "area": 2500.0,
                    "iscrowd": 0,
                    "segmentation": [[20.0, 20.0, 70.0, 20.0, 70.0, 70.0, 20.0, 70.0]],
                }
            )
    ann_p = src / "annotations.json"
    ann_p.write_text(
        json.dumps({"images": imgs, "annotations": anns, "categories": [{"id": 1, "name": "polyp"}]}),
        encoding="utf-8",
    )
    src_yaml = src / "dataset.yaml"
    src_yaml.write_text(
        yaml.safe_dump(
            {"path": str(src), "names": {0: "polyp"}, "train": {"images": str(src / "images"), "annotations": str(ann_p)}},
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    both_out = tmp_path / "split_both"
    coco_yaml = split_dataset(src_yaml, output_dir=both_out, ratios=(0.6, 0.2, 0.2), seed=2026, format="both")
    yolo_yaml = both_out / "dataset_yolo.yaml"
    assert coco_yaml.is_file() and yolo_yaml.is_file()

    y_cfg = yaml.safe_load(yolo_yaml.read_text(encoding="utf-8"))
    assert y_cfg["train"] == "images/train"
    assert y_cfg["val"] == "images/val"
    assert y_cfg["test"] == "images/test"
    assert isinstance(y_cfg["train"], str)

    ds_y = resolve_dataset(yolo_yaml)
    assert ds_y.has_masks is True
    assert sum(sp.num_images for sp in ds_y.splits.values()) == 10
    aud = audit_dataset(yolo_yaml)
    assert aud["recommended_task"] == "segment"


def test_torch_26_security_floor_doctor_exit_codes_and_packaged_sums(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from packaging.requirements import Requirement
    from setuptools.config.pyprojecttoml import read_configuration
    from sparrow.cli import main as cli_main

    repo_root = Path(__file__).resolve().parent.parent
    cfg = read_configuration(repo_root / "pyproject.toml", ignore_option_errors=True)
    deps = {Requirement(d).name.lower(): Requirement(d) for d in cfg["project"]["dependencies"]}
    assert ">=2.6" in str(deps["torch"].specifier)
    assert ">=0.21" in str(deps["torchvision"].specifier)

    pkg_sums = repo_root / "sparrow" / "SHA256SUMS.txt"
    repo_sums = repo_root / "weights" / "SHA256SUMS.txt"
    assert pkg_sums.is_file() and repo_sums.is_file()
    assert pkg_sums.read_text(encoding="utf-8").strip() == repo_sums.read_text(encoding="utf-8").strip()

    safe_pt = tmp_path / "clean.pt"
    torch.save({"state_dict": {"w": torch.ones(2)}}, safe_pt)
    monkeypatch.setattr(torch, "__version__", "2.5.1+cpu")
    with pytest.raises(RuntimeError, match="2.6.0"):
        _safe_load_checkpoint(safe_pt)

    # Restore real torch version and verify `sparrow doctor --release-check` exit codes
    monkeypatch.undo()
    empty_dir = tmp_path / "empty_weights"
    empty_dir.mkdir()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("SPARROW_WEIGHTS_DIR", str(empty_dir))
    monkeypatch.setenv("SPARROW_CACHE_DIR", str(tmp_path / "empty_cache"))

    expected_ready = verify_release_readiness(check_remote=False)["local_ready"]
    assert cli_main(["doctor", "--release-check", "--json"]) == (0 if expected_ready else 1)


def test_flagship_selector_accepts_2717004_params_and_historical_teacher_staged(tmp_path: Path) -> None:
    pytest.importorskip("pycocotools")
    import subprocess

    repo_root = Path(__file__).resolve().parent.parent
    hist_teacher = (
        repo_root / "runs" / "sparrow-next-cycle5-family-apache" / "official_sparrow_large_apache_champion.pt"
    )
    if hist_teacher.is_file():
        import hashlib

        h = hashlib.sha256()
        with hist_teacher.open("rb") as f:
            while chunk := f.read(8 * 1024 * 1024):
                h.update(chunk)
        assert h.hexdigest() == "d258d35b177f94191460052c50243fc5be6b528f0943bebb3fff2bc94629ea8f"
        ck_hist = _safe_load_checkpoint(hist_teacher)
        assert ck_hist["format"] == "sparrow-next-v1"

    flagship_pt = repo_root / "weights" / "sparrow.pt"
    if not flagship_pt.is_file():
        pytest.skip("Flagship weights/sparrow.pt not present in minimal checkout.")

    # Stage a 1-candidate directory pointing to flagship weights and run select_swa_coco.py --expected-deployed-params 2717004
    stage_dir = tmp_path / "stage_s2"
    stage_dir.mkdir()
    import shutil

    shutil.copy2(flagship_pt, stage_dir / "best.pt")

    img_dir = tmp_path / "val_imgs"
    img_dir.mkdir()
    Image.fromarray(np.full((128, 128, 3), 120, dtype=np.uint8)).save(img_dir / "im1.jpg")
    cats = [{"id": cid, "name": nm} for cid, nm in zip(MODEL_REGISTRY["sparrow"] and Sparrow("sparrow", pretrained=False).category_ids, Sparrow("sparrow", pretrained=False).names.values())]
    ann_p = tmp_path / "val.json"
    ann_p.write_text(
        json.dumps(
            {
                "info": {},
                "licenses": [],
                "images": [{"id": 1, "file_name": "im1.jpg", "width": 128, "height": 128}],
                "annotations": [
                    {
                        "id": 1,
                        "image_id": 1,
                        "category_id": 1,
                        "bbox": [16.0, 16.0, 64.0, 64.0],
                        "area": 4096.0,
                        "iscrowd": 0,
                        "segmentation": [[16.0, 16.0, 80.0, 16.0, 80.0, 80.0, 16.0, 80.0]],
                    }
                ],
                "categories": cats,
            }
        ),
        encoding="utf-8",
    )
    val_yaml = tmp_path / "coco_mini.yaml"
    val_yaml.write_text(
        yaml.safe_dump(
            {"val": {"images": str(img_dir), "annotations": str(ann_p)}},
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    out_pt = tmp_path / "selected_s2.pt"
    plan = repo_root / "runs/sparrow-next-s2-max-ceiling-apache/official_sparrow_s2_apache_champion.selection.json"
    proc = subprocess.run(
        [
            sys.executable,
            str(repo_root / "reproduce" / "select_swa_coco.py"),
            "--stage-dir",
            str(stage_dir),
            "--val2017-yaml",
            str(val_yaml),
            "--batch",
            "1",
            "--workers",
            "0",
            "--expected-deployed-params",
            "2717004",
            "--candidate-plan",
            str(plan),
            "--output",
            str(out_pt),
        ],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"select_swa_coco.py failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert out_pt.is_file()
    sel_json = json.loads(out_pt.with_suffix(".selection.json").read_text(encoding="utf-8"))
    assert sel_json["deployed_parameters"] == 2717004
    assert sel_json["winner"] == "final_ema"
    assert len(sel_json["unavailable_or_duplicate_candidates"]) == 23


def test_split_dataset_rerun_with_new_seed_eliminates_yolo_leakage(tmp_path: Path) -> None:
    src = tmp_path / "forty_raw"
    (src / "images").mkdir(parents=True)
    imgs = []
    anns = []
    for idx in range(1, 41):
        fname = f"case-{idx:03d}.jpg"
        Image.fromarray(np.full((64, 64, 3), 40 + idx, dtype=np.uint8)).save(src / "images" / fname)
        imgs.append({"id": idx, "file_name": fname, "width": 64, "height": 64})
        anns.append(
            {
                "id": idx,
                "image_id": idx,
                "category_id": 1,
                "bbox": [12.0, 12.0, 28.0, 28.0],
                "area": 784.0,
                "iscrowd": 0,
                "segmentation": [[12.0, 12.0, 40.0, 12.0, 40.0, 40.0, 12.0, 40.0]],
            }
        )
    ann_p = src / "annotations.json"
    ann_p.write_text(
        json.dumps({"images": imgs, "annotations": anns, "categories": [{"id": 1, "name": "lesion"}]}),
        encoding="utf-8",
    )
    src_yaml = src / "dataset.yaml"
    src_yaml.write_text(
        yaml.safe_dump(
            {"path": str(src), "names": {0: "lesion"}, "train": {"images": str(src / "images"), "annotations": str(ann_p)}},
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Refusing to overwrite"):
        split_dataset(src_yaml, output_dir=src, ratios=(0.8, 0.1, 0.1), seed=2026, format="both")

    out_dir = tmp_path / "reused_split"
    split_dataset(src_yaml, output_dir=out_dir, ratios=(0.8, 0.1, 0.1), seed=2026, format="both")
    first_test = {p.name for p in (out_dir / "images" / "test").glob("*.jpg")}
    assert len(first_test) == 4

    # Rerun into the exact same output directory with a different seed
    split_dataset(src_yaml, output_dir=out_dir, ratios=(0.8, 0.1, 0.1), seed=9999, format="both")
    tr_imgs = {p.name for p in (out_dir / "images" / "train").glob("*.jpg")}
    va_imgs = {p.name for p in (out_dir / "images" / "val").glob("*.jpg")}
    te_imgs = {p.name for p in (out_dir / "images" / "test").glob("*.jpg")}
    assert (len(tr_imgs), len(va_imgs), len(te_imgs)) == (32, 4, 4)
    assert te_imgs != first_test
    assert tr_imgs.isdisjoint(va_imgs)
    assert tr_imgs.isdisjoint(te_imgs)
    assert va_imgs.isdisjoint(te_imgs)

    for sp_name, yolo_set in (("train", tr_imgs), ("val", va_imgs), ("test", te_imgs)):
        lbl_stems = {p.stem for p in (out_dir / "labels" / sp_name).glob("*.txt")}
        assert lbl_stems == {Path(n).stem for n in yolo_set}
        coco_names = {
            im["file_name"]
            for im in json.loads((out_dir / "annotations" / f"{sp_name}.json").read_text(encoding="utf-8"))["images"]
        }
        assert coco_names == yolo_set


def test_two_component_mask_yolo_conversion_and_external_yolo_json_coco_scoring(tmp_path: Path) -> None:
    pytest.importorskip("pycocotools")
    from pycocotools import mask as mask_utils
    from sparrow.cli import main as cli_main
    from sparrow.datasets import resolve_dataset
    from sparrow.evaluator import score_coco_predictions

    src = tmp_path / "two_comp_raw"
    (src / "images").mkdir(parents=True)
    gt_mask = np.zeros((128, 128), dtype=np.uint8)
    gt_mask[16:32, 16:32] = 1  # 256 px component A
    gt_mask[80:96, 80:96] = 1  # 256 px component B (total = 512 px)
    assert int(gt_mask.sum()) == 512

    rle_gt = mask_utils.encode(np.asfortranarray(gt_mask))
    rle_gt["counts"] = rle_gt["counts"].decode("ascii")

    for idx in range(1, 11):
        fname = f"case-{idx:03d}.jpg"
        Image.fromarray(np.full((128, 128, 3), 100, dtype=np.uint8)).save(src / "images" / fname)

    coco_raw = {
        "images": [{"id": idx, "file_name": f"case-{idx:03d}.jpg", "width": 128, "height": 128} for idx in range(1, 11)],
        "annotations": [
            {
                "id": idx,
                "image_id": idx,
                "category_id": 7,
                "bbox": [16.0, 16.0, 80.0, 80.0],
                "area": 512.0,
                "iscrowd": 0,
                "segmentation": rle_gt,
            }
            for idx in range(1, 11)
        ],
        "categories": [{"id": 7, "name": "lesion"}],
    }
    ann_p = src / "annotations.json"
    ann_p.write_text(json.dumps(coco_raw), encoding="utf-8")
    src_yaml = src / "dataset.yaml"
    src_yaml.write_text(
        yaml.safe_dump(
            {"path": str(src), "names": {0: "lesion"}, "train": {"images": str(src / "images"), "annotations": str(ann_p)}},
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    split_dir = tmp_path / "split_2comp"
    split_dataset(src_yaml, output_dir=split_dir, ratios=(0.8, 0.1, 0.1), seed=2026, format="both")

    # Verify the converted YOLO polygon retains BOTH components (100% pixel IoU vs original 512-px mask)
    ds_yolo = resolve_dataset(split_dir / "dataset_yolo.yaml")
    test_coco_from_yolo = json.loads(ds_yolo.splits["test"].annotations_json.read_text(encoding="utf-8"))
    ann0 = test_coco_from_yolo["annotations"][0]
    rles_conv = mask_utils.frPyObjects(ann0["segmentation"], 128, 128)
    mask_conv = mask_utils.decode(mask_utils.merge(rles_conv))
    inter = int(np.logical_and(gt_mask > 0, mask_conv > 0).sum())
    union = int(np.logical_or(gt_mask > 0, mask_conv > 0).sum())
    assert inter == 512 and union == 512, f"Expected exact 512/512 pixel preservation, got inter={inter}, union={union}"

    # Build Ultralytics 8.4+ native predictions.json (stem image_id + file_name + 1-based category_id)
    orig_test = json.loads((split_dir / "annotations" / "test.json").read_text(encoding="utf-8"))
    yolo_preds = [
        {
            "image_id": Path(im["file_name"]).stem,
            "file_name": im["file_name"],
            "category_id": 1,
            "bbox": [16.0, 16.0, 80.0, 80.0],
            "score": 0.99,
            "segmentation": rle_gt,
        }
        for im in orig_test["images"]
    ]
    preds_json = tmp_path / "predictions.json"
    preds_json.write_text(json.dumps(yolo_preds), encoding="utf-8")

    scored = score_coco_predictions(
        split_dir / "annotations" / "test.json",
        preds_json,
        pred_yaml=split_dir / "dataset_yolo.yaml",
        yolo_json=True,
        quiet=True,
    )
    assert scored["records_scored"] == len(orig_test["images"])
    assert scored["mAP50_95"] == 100.0
    assert scored["mask_mAP50_95"] == 100.0

    out_metrics = tmp_path / "cli_scored.json"
    rc = cli_main(
        [
            "data",
            "score-coco",
            "--gt",
            str(split_dir / "annotations" / "test.json"),
            "--preds",
            str(preds_json),
            "--pred-yaml",
            str(split_dir / "dataset_yolo.yaml"),
            "--yolo-json",
            "--output",
            str(out_metrics),
            "--quiet",
        ]
    )
    assert rc == 0
    assert json.loads(out_metrics.read_text(encoding="utf-8"))["mask_mAP50_95"] == 100.0


def test_cpu_avx2_respects_custom_iou_threshold_on_pil_and_u8_canvas() -> None:
    sp = Sparrow("sparrow-nano", pretrained=False, num_classes=1, device="cpu", backend="cpu-avx2", quiet=True)
    if sp.engine._get_cpu_float_engine((128, 128)) is None:
        pytest.skip("Native C++ CPU compiler unavailable on this host.")

    rng = np.random.default_rng(2026)
    arr_bgr = rng.integers(0, 255, size=(128, 128, 3), dtype=np.uint8)
    pil_rgb = Image.fromarray(arr_bgr[:, :, ::-1])

    # Single-class 128x128 grid has <100 non-overlapping cells at iou=0.05, avoiding the 100-detection ceiling
    res_pil_tight = sp.predict(pil_rgb, imgsz=128, conf=0.0001, iou=0.05, max_det=100, quiet=True)[0]
    res_pil_loose = sp.predict(pil_rgb, imgsz=128, conf=0.0001, iou=0.95, max_det=100, quiet=True)[0]
    assert len(res_pil_loose) > len(res_pil_tight), (
        f"Expected PIL cpu-avx2 predictions to grow from iou=0.05 ({len(res_pil_tight)}) to iou=0.95 ({len(res_pil_loose)})"
    )

    res_u8_tight = sp.predict(arr_bgr, imgsz=128, conf=0.0001, iou=0.05, max_det=100, quiet=True)[0]
    res_u8_loose = sp.predict(arr_bgr, imgsz=128, conf=0.0001, iou=0.95, max_det=100, quiet=True)[0]
    assert len(res_u8_loose) > len(res_u8_tight), (
        f"Expected uint8 cpu-avx2 predictions to grow from iou=0.05 ({len(res_u8_tight)}) to iou=0.95 ({len(res_u8_loose)})"
    )

    repo_root = Path(__file__).resolve().parent.parent
    weights_pt = repo_root / "weights" / "sparrow.pt"
    street_jpg = repo_root / "demo" / "examples" / "street_scene.jpg"
    if weights_pt.is_file() and street_jpg.is_file():
        sp_real = Sparrow("sparrow", device="cpu", backend="cpu-avx2", quiet=True)
        n_01 = len(sp_real.predict(street_jpg, iou=0.10, quiet=True)[0])
        n_06 = len(sp_real.predict(street_jpg, iou=0.60, quiet=True)[0])
        n_09 = len(sp_real.predict(street_jpg, iou=0.90, quiet=True)[0])
        assert n_01 < n_06 < n_09, f"Expected monotonic NMS counts on street_scene.jpg, got {(n_01, n_06, n_09)}"


def test_generic_class_names_equal_count_different_explicit_category_ids(tmp_path: Path) -> None:
    pytest.importorskip("pycocotools")

    class _ClassOneEngine(_PerfectSingleImageEngine):
        def infer_single_letterboxed(self, x_1chw: Any, transform: Any, orig_wh: tuple[int, int], **kw: Any) -> Any:
            out = super().infer_single_letterboxed(x_1chw, transform, orig_wh, **kw)
            labels = np.array([1], dtype=np.int64)  # Model index 1 -> explicit category_id = 3
            if len(out) == 5:
                return out[0], out[1], labels, out[3], out[4]
            return out[0], out[1], labels, out[3]

    for case_idx, ds_cat_ids in enumerate(([3, 8], [3, 1])):
        case_dir = tmp_path / f"generic_eq_{case_idx}"
        yaml_p = _write_two_image_coco_seg_fixture(case_dir)
        ann_p = case_dir / "annotations" / "val.json"
        coco = json.loads(ann_p.read_text(encoding="utf-8"))
        coco["categories"] = [
            {"id": ds_cat_ids[0], "name": "class_0"},
            {"id": ds_cat_ids[1], "name": "class_1"},
        ]
        for ann in coco["annotations"]:
            ann["category_id"] = ds_cat_ids[0]  # Ground truth has category_id = 3 (dataset index 0)
        ann_p.write_text(json.dumps(coco), encoding="utf-8")
        yaml_p.write_text(
            yaml.safe_dump(
                {
                    "path": str(case_dir),
                    "names": {0: "class_0", 1: "class_1"},
                    "val": {"images": str(case_dir / "images"), "annotations": str(ann_p)},
                },
                sort_keys=False,
            ),
            encoding="utf-8",
        )

        res = evaluate_split(
            _ClassOneEngine(),  # type: ignore[arg-type]
            yaml_p,
            split="val",
            limit=1,
            protocol="coco",
            scorer="runtime",
            model_category_ids=[1, 3],
            model_class_names=["class_0", "class_1"],
            quiet=True,
        )
        assert res["mAP50_95"] == 100.0
        assert res["mask_mAP50_95"] == 100.0


def test_gitignore_tracks_provenance_records_and_historical_teacher_manifest(tmp_path: Path) -> None:
    import shutil
    import subprocess

    repo_root = Path(__file__).resolve().parent.parent
    sums_txt = (repo_root / "weights" / "SHA256SUMS.txt").read_text(encoding="utf-8")
    assert "d258d35b177f94191460052c50243fc5be6b528f0943bebb3fff2bc94629ea8f  sparrow-l1-historical.pt" in sums_txt

    distilled_sh = (repo_root / "reproduce" / "reproduce_sparrow_distilled.sh").read_text(encoding="utf-8")
    assert "--extra-candidate s1_final" in distilled_sh

    repro_readme = (repo_root / "reproduce" / "README.md").read_text(encoding="utf-8")
    assert "/dev/shm/coco-full/dataset.yaml" not in repro_readme

    git_bin = shutil.which("git")
    if git_bin is None:
        return

    git_dir = tmp_path / "git_audit"
    git_dir.mkdir()
    shutil.copy2(repo_root / ".gitignore", git_dir / ".gitignore")
    subprocess.run([git_bin, "init", "-q"], cwd=git_dir, check=True)

    must_track = [
        ".github/workflows/release.yml",
        "runs/README.md",
        "runs/coco-category-scores.csv",
        "runs/cross_domain_benchmarks.json",
        "runs/sparrow-next-s2-max-ceiling-apache/official_sparrow_s2_apache_champion.selection.json",
        "runs/sparrow-next-s2-max-ceiling-apache/g4_trt11_benchmark.json",
        "runs/sparrow-next-s2-max-ceiling-apache/turbo_v6_coco_val2017_cert.json",
        "runs/sparrow-next-s2-max-ceiling-apache/stage1_s2_birth_kd128/run.json",
        "runs/sparrow-next-s2-max-ceiling-apache/stage2_s2_fliptta_settle12/run.json",
        "runs/sparrow-next-cycle5-family-apache/official_sparrow_large_apache_champion.selection.json",
        "runs/sparrow-next-cycle5-family-apache/stage_L1_large_mosaic/run.json",
        "runs/sparrow-next-cycle5-family-apache/stage_L2_large_human_settle/run.json",
        "runs/sparrow-next-clean172-settle/official_sparrow_small_clean160_champion.selection.json",
        "runs/sparrow-next-clean172-settle/RELEASE_PROVENANCE_AND_LESSONS.md",
        "runs/sparrow-l2-hyper-apache/official_sparrow_l2_apache_champion.selection.json",
        "weights/SHA256SUMS.txt",
    ]
    must_ignore = [
        ".env.local",
        ".pypirc",
        ".workspace/settings.json",
        ".sparrow_cache/review.md",
        "runs/sparrow-next-clean172-settle/notes.md",
        "runs/sparrow-next-s2-max-ceiling-apache/new_experiment.json",
        "runs/sparrow-next-s2-max-ceiling-apache/official_sparrow_s2_apache_champion.pt",
        "runs/sparrow-next-s2-max-ceiling-apache/stage1_s2_birth_kd128/metrics-1.json",
        "runs/sparrow-next-s2-max-ceiling-apache/stage1_s2_birth_kd128/progress.json",
        "runs/train/exp/summary.json",
        "weights/sparrow.pt",
        "weights/sparrow-l1-historical.pt",
    ]
    for rel in must_track:
        rc = subprocess.run([git_bin, "check-ignore", "-q", rel], cwd=git_dir).returncode
        assert rc == 1, f"Expected '{rel}' to be unignored in .gitignore, but git check-ignore returned {rc}"
    for rel in must_ignore:
        rc = subprocess.run([git_bin, "check-ignore", "-q", rel], cwd=git_dir).returncode
        assert rc == 0, f"Expected '{rel}' to be ignored in .gitignore, but git check-ignore returned {rc}"


def test_splitter_multisource_protection_unowned_dest_format_switch_label_cache_and_mask_holes(tmp_path: Path) -> None:
    from sparrow.datasets import resolve_dataset

    # 1. Two-source dataset where output_dir points at the first source's root must reject before deleting any image
    def _make_site(site: str, split: str, count: int) -> dict[str, str]:
        s_root = tmp_path / "multisrc" / site
        img_d = s_root / "images" / split
        img_d.mkdir(parents=True)
        members = []
        objs = []
        for idx in range(1, count + 1):
            nm = f"{site}-{idx}.png"
            Image.new("RGB", (32, 32), (idx, 20, 40)).save(img_d / nm)
            members.append({"id": idx, "file_name": nm, "width": 32, "height": 32})
            objs.append({"id": idx, "image_id": idx, "category_id": 1, "bbox": [4, 4, 12, 12], "area": 144, "iscrowd": 0})
        ann_p = s_root / "source.json"
        ann_p.write_text(json.dumps({"images": members, "annotations": objs, "categories": [{"id": 1, "name": "item"}]}), encoding="utf-8")
        return {"images": str(img_d), "annotations": str(ann_p)}

    multi_yaml = tmp_path / "multisrc" / "source.yaml"
    multi_yaml.parent.mkdir(parents=True, exist_ok=True)
    multi_yaml.write_text(
        yaml.safe_dump({"train": _make_site("first", "train", 10), "val": _make_site("second", "val", 4)}, sort_keys=False),
        encoding="utf-8",
    )
    orig_bytes = {p: p.read_bytes() for p in (tmp_path / "multisrc" / "first" / "images" / "train").glob("*.png")}
    with pytest.raises(ValueError, match="Refusing to"):
        split_dataset(multi_yaml, output_dir=tmp_path / "multisrc" / "first", format="both", seed=1)
    assert sum(p.is_file() and p.read_bytes() == b for p, b in orig_bytes.items()) == 10

    # 2. Pre-existing unrelated files in destination must be preserved and rejected before deletion
    unowned_dest = tmp_path / "unowned_dest"
    (unowned_dest / "images" / "train").mkdir(parents=True)
    (unowned_dest / "labels" / "train").mkdir(parents=True)
    unrel_img = unowned_dest / "images" / "train" / "keep_me.png"
    unrel_lbl = unowned_dest / "labels" / "train" / "keep_me.txt"
    Image.new("RGB", (16, 16), (9, 9, 9)).save(unrel_img)
    unrel_lbl.write_text("0 0.5 0.5 0.5 0.5\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unowned"):
        split_dataset(multi_yaml, output_dir=unowned_dest, format="both", seed=1)
    assert unrel_img.is_file() and unrel_lbl.is_file()

    # 3. Format switch (`both` -> `coco`) must remove obsolete `dataset_yolo.yaml` and stale YOLO directories
    clean_dest = tmp_path / "switch_dest"
    split_dataset(multi_yaml, output_dir=clean_dest, format="both", seed=1)
    assert (clean_dest / "dataset_yolo.yaml").is_file()
    assert (clean_dest / "images" / "test").is_dir()
    split_dataset(multi_yaml, output_dir=clean_dest, format="coco", seed=17)
    assert (clean_dest / "dataset.yaml").is_file()
    assert not (clean_dest / "dataset_yolo.yaml").exists()
    assert not (clean_dest / "images").exists()
    assert not (clean_dest / "labels").exists()

    # 4. Immediate source YOLO label edit (even identical byte length) must invalidate source cache
    yolo_src = tmp_path / "yolo_cache_check"
    (yolo_src / "images").mkdir(parents=True)
    (yolo_src / "labels").mkdir(parents=True)
    Image.new("RGB", (64, 64), (50, 60, 70)).save(yolo_src / "images" / "one.png")
    lbl_file = yolo_src / "labels" / "one.txt"
    lbl_file.write_text("0 0.500 0.500 0.250 0.250\n", encoding="utf-8")
    yolo_src_yaml = yolo_src / "data.yaml"
    yolo_src_yaml.write_text(
        yaml.safe_dump({"path": str(yolo_src), "train": "images", "names": {0: "alpha", 1: "beta"}}, sort_keys=False),
        encoding="utf-8",
    )
    split_a = split_dataset(yolo_src_yaml, output_dir=tmp_path / "out_a", ratios=(1.0, 0.0, 0.0), format="coco", seed=1)
    ann_a = json.loads((split_a.parent / "annotations" / "train.json").read_text(encoding="utf-8"))["annotations"][0]
    assert ann_a["category_id"] == 0 and ann_a["bbox"] == [24.0, 24.0, 16.0, 16.0]

    # Edit class and box immediately with identical string length
    lbl_file.write_text("1 0.500 0.500 0.500 0.500\n", encoding="utf-8")
    split_b = split_dataset(yolo_src_yaml, output_dir=tmp_path / "out_b", ratios=(1.0, 0.0, 0.0), format="coco", seed=1)
    ann_b = json.loads((split_b.parent / "annotations" / "train.json").read_text(encoding="utf-8"))["annotations"][0]
    assert ann_b["category_id"] == 1 and ann_b["bbox"] == [16.0, 16.0, 32.0, 32.0]

    # 5. Ring mask with interior hole (`48x48` outer minus `24x24` hole = `1,728` px)
    pycocotools_mask = pytest.importorskip("pycocotools.mask")
    ring = np.zeros((96, 96), dtype=np.uint8)
    ring[24:72, 24:72] = 1
    ring[36:60, 36:60] = 0
    assert int(ring.sum()) == 1728
    rle_ring = pycocotools_mask.encode(np.asfortranarray(ring))
    rle_ring["counts"] = rle_ring["counts"].decode("ascii")

    hole_src = tmp_path / "hole_src"
    (hole_src / "images").mkdir(parents=True)
    Image.new("RGB", (96, 96), (80, 80, 80)).save(hole_src / "images" / "ring.png")
    hole_ann = hole_src / "ann.json"
    hole_ann.write_text(
        json.dumps(
            {
                "images": [{"id": 1, "file_name": "ring.png", "width": 96, "height": 96}],
                "annotations": [
                    {"id": 1, "image_id": 1, "category_id": 1, "bbox": [24.0, 24.0, 48.0, 48.0], "area": 1728.0, "iscrowd": 0, "segmentation": rle_ring}
                ],
                "categories": [{"id": 1, "name": "ring"}],
            }
        ),
        encoding="utf-8",
    )
    hole_yaml = hole_src / "dataset.yaml"
    hole_yaml.write_text(
        yaml.safe_dump({"path": str(hole_src), "names": {0: "ring"}, "train": {"images": str(hole_src / "images"), "annotations": str(hole_ann)}}),
        encoding="utf-8",
    )
    hole_out = tmp_path / "hole_split"
    split_dataset(hole_yaml, output_dir=hole_out, ratios=(1.0, 0.0, 0.0), format="both", seed=1)
    ds_hole = resolve_dataset(hole_out / "dataset_yolo.yaml")
    conv_seg = json.loads(ds_hole.splits["train"].annotations_json.read_text(encoding="utf-8"))["annotations"][0]["segmentation"]
    dec_ring = pycocotools_mask.decode(pycocotools_mask.merge(pycocotools_mask.frPyObjects(conv_seg, 96, 96)))
    inter_h = int(np.logical_and(ring > 0, dec_ring > 0).sum())
    union_h = int(np.logical_or(ring > 0, dec_ring > 0).sum())
    assert inter_h == 1728 and union_h == 1728


def test_external_yolo_scorer_one_class_numeric_stems_and_wrong_class_controls(tmp_path: Path) -> None:
    pytest.importorskip("pycocotools")
    from sparrow.evaluator import score_coco_predictions

    # Control A: 1-class Ultralytics export (`category_id: 1`, GT `category_id: 9`) -> 100.0 AP
    c_perf = tmp_path / "perfect"
    c_perf.mkdir()
    (c_perf / "names.yaml").write_text("names:\n  0: person\n", encoding="utf-8")
    (c_perf / "gt.json").write_text(
        json.dumps(
            {
                "info": {},
                "images": [{"id": 1, "file_name": "case-001.jpg", "width": 64, "height": 64}],
                "annotations": [
                    {
                        "id": 1,
                        "image_id": 1,
                        "category_id": 9,
                        "bbox": [10.0, 10.0, 30.0, 30.0],
                        "area": 900.0,
                        "iscrowd": 0,
                        "segmentation": [[10.0, 10.0, 40.0, 10.0, 40.0, 40.0, 10.0, 40.0]],
                    }
                ],
                "categories": [{"id": 9, "name": "person"}],
            }
        ),
        encoding="utf-8",
    )
    (c_perf / "preds.json").write_text(
        json.dumps(
            [
                {
                    "image_id": "case-001",
                    "file_name": "case-001.jpg",
                    "category_id": 1,
                    "bbox": [10.0, 10.0, 30.0, 30.0],
                    "score": 0.95,
                    "segmentation": [[10.0, 10.0, 40.0, 10.0, 40.0, 40.0, 10.0, 40.0]],
                }
            ]
        ),
        encoding="utf-8",
    )
    m_perf = score_coco_predictions(c_perf / "gt.json", c_perf / "preds.json", pred_yaml=c_perf / "names.yaml", yolo_json=True, quiet=True)
    assert m_perf["records_scored"] == 1 and m_perf["mAP50_95"] == 100.0 and m_perf["mask_mAP50_95"] == 100.0

    # Control B: Swapped numeric stems (`id=1` is `0002.png`, `id=2` is `0001.png`) -> 100.0 AP
    c_num = tmp_path / "numeric"
    c_num.mkdir()
    (c_num / "names.yaml").write_text("names:\n  0: person\n", encoding="utf-8")
    (c_num / "gt.json").write_text(
        json.dumps(
            {
                "info": {},
                "images": [
                    {"id": 1, "file_name": "0002.png", "width": 64, "height": 64},
                    {"id": 2, "file_name": "0001.png", "width": 64, "height": 64},
                ],
                "annotations": [
                    {"id": 1, "image_id": 1, "category_id": 9, "bbox": [2, 2, 12, 12], "area": 144, "iscrowd": 0},
                    {"id": 2, "image_id": 2, "category_id": 9, "bbox": [40, 40, 12, 12], "area": 144, "iscrowd": 0},
                ],
                "categories": [{"id": 9, "name": "person"}],
            }
        ),
        encoding="utf-8",
    )
    (c_num / "preds.json").write_text(
        json.dumps(
            [
                {"image_id": 2, "file_name": "0002.png", "category_id": 1, "bbox": [2.0, 2.0, 12.0, 12.0], "score": 0.99},
                {"image_id": 1, "file_name": "0001.png", "category_id": 1, "bbox": [40.0, 40.0, 12.0, 12.0], "score": 0.99},
            ]
        ),
        encoding="utf-8",
    )
    m_num = score_coco_predictions(c_num / "gt.json", c_num / "preds.json", pred_yaml=c_num / "names.yaml", yolo_json=True, quiet=True)
    assert m_num["records_scored"] == 2 and m_num["mAP50_95"] == 100.0

    # Control C: Wrong class (`category_id: 1` = apple on GT `category_id: 17` = banana) + unmapped `99` -> 0.0 AP
    c_wrong = tmp_path / "wrong"
    c_wrong.mkdir()
    (c_wrong / "names.yaml").write_text("names:\n  0: apple\n  1: banana\n", encoding="utf-8")
    (c_wrong / "gt.json").write_text(
        json.dumps(
            {
                "info": {},
                "categories": [{"id": 9, "name": "apple"}, {"id": 17, "name": "banana"}],
                "images": [{"id": 91, "file_name": "case-fruit.png", "width": 64, "height": 64}],
                "annotations": [{"id": 1, "image_id": 91, "category_id": 17, "bbox": [2, 2, 20, 20], "area": 400, "iscrowd": 0}],
            }
        ),
        encoding="utf-8",
    )
    (c_wrong / "preds.json").write_text(
        json.dumps(
            [
                {"image_id": "case-fruit", "file_name": "case-fruit.png", "category_id": 1, "bbox": [2.0, 2.0, 20.0, 20.0], "score": 0.99},
                {"image_id": "case-fruit", "file_name": "case-fruit.png", "category_id": 99, "bbox": [2.0, 2.0, 20.0, 20.0], "score": 0.50},
            ]
        ),
        encoding="utf-8",
    )
    m_wrong = score_coco_predictions(c_wrong / "gt.json", c_wrong / "preds.json", pred_yaml=c_wrong / "names.yaml", yolo_json=True, quiet=True)
    assert m_wrong["records_scored"] == 1 and m_wrong["unmapped_records"] == 1 and m_wrong["mAP50_95"] == 0.0


def test_selector_bridge_names_match_archive_and_standalone_npu_box_voting(tmp_path: Path) -> None:
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")

    repo_root = Path(__file__).resolve().parent.parent
    distilled_sh = (repo_root / "reproduce" / "reproduce_sparrow_distilled.sh").read_text(encoding="utf-8")
    assert distilled_sh.index("--extra-candidate s1_best") < distilled_sh.index("--extra-candidate s1_final")

    sys.path.insert(0, str(repo_root / "examples"))
    import onnx_standalone

    has_real = (repo_root / "weights" / "sparrow.pt").is_file() and (repo_root / "demo" / "examples" / "street_scene.jpg").is_file()
    if has_real:
        sp = Sparrow("sparrow", device="cpu", quiet=True)
        npu_p = sp.export(format="onnx-npu", output=tmp_path / "s_npu.onnx", imgsz=640, simplify=False)
        img_in: Any = repo_root / "demo" / "examples" / "street_scene.jpg"
        sz = 640
    else:
        sp = Sparrow("sparrow-nano", pretrained=False, num_classes=3, device="cpu", quiet=True)
        npu_p = sp.export(format="onnx-npu", output=tmp_path / "n_npu.onnx", imgsz=160, simplify=False)
        img_in = Image.fromarray(np.random.default_rng(7).integers(0, 255, size=(160, 160, 3), dtype=np.uint8))
        sz = 160

    sp_npu = Sparrow(npu_p, device="cpu", quiet=True)
    res_sdk = sp_npu.predict(img_in, imgsz=sz, conf=0.25 if has_real else 0.001, quiet=True)[0]
    runner = onnx_standalone.StandaloneSparrowOnnx(npu_p, device="cpu")
    assert runner.predict_conf == sp_npu.info()["predict_conf"] == (0.38 if has_real else 0.25)
    res_std = runner(img_in, conf=0.25 if has_real else 0.001)
    assert len(res_sdk) == len(res_std["boxes"])
    if len(res_sdk) > 0:
        max_px_diff = float(np.max(np.abs(np.asarray(res_sdk.boxes.xyxy) - res_std["boxes"])))
        assert max_px_diff < 1e-2, f"Expected sub-0.01px box voting parity, got max_px_diff={max_px_diff}"


def test_coco80_scorer_category_conventions_and_ambiguity_guard(tmp_path: Path) -> None:
    pytest.importorskip("pycocotools")
    from sparrow.cli import main as cli_main
    from sparrow.evaluator import score_coco_predictions
    from sparrow.hub import COCO80_CATEGORY_IDS, COCO80_NAMES

    pm_idx = list(COCO80_NAMES).index("parking meter")  # idx = 12, 1-based = 13, coco91 = 14
    pm_gt_id = COCO80_CATEGORY_IDS[pm_idx]
    assert (pm_idx, pm_idx + 1, pm_gt_id) == (12, 13, 14)

    names_yaml = tmp_path / "coco_names.yaml"
    names_yaml.write_text(yaml.safe_dump({"names": list(COCO80_NAMES)}), encoding="utf-8")
    cats = [{"id": cid, "name": nm} for cid, nm in zip(COCO80_CATEGORY_IDS, COCO80_NAMES)]
    poly = [[3.0, 3.0, 18.0, 3.0, 18.0, 18.0, 3.0, 18.0]]
    gt_pm = tmp_path / "gt_pm.json"
    gt_pm.write_text(
        json.dumps(
            {
                "images": [{"id": 1, "width": 24, "height": 24, "file_name": "000000000001.jpg"}],
                "categories": cats,
                "annotations": [
                    {"id": 1, "image_id": 1, "category_id": pm_gt_id, "bbox": [3, 3, 15, 15], "segmentation": poly, "iscrowd": 0, "area": 225}
                ],
            }
        ),
        encoding="utf-8",
    )

    preds_1based = tmp_path / "preds_1based.json"
    preds_1based.write_text(
        json.dumps([{"image_id": 1, "file_name": "000000000001.jpg", "category_id": pm_idx + 1, "bbox": [3, 3, 15, 15], "segmentation": poly, "score": 1.0}]),
        encoding="utf-8",
    )

    # 1. Ambiguous single-record COCO-80 subset without explicit convention must raise ValueError (with or without pred_yaml)
    with pytest.raises(ValueError, match="Ambiguous COCO-80 category_id convention"):
        score_coco_predictions(gt_pm, preds_1based, pred_yaml=names_yaml, yolo_json=True, quiet=True)
    with pytest.raises(ValueError, match="Ambiguous COCO-80 category_id convention"):
        score_coco_predictions(gt_pm, preds_1based, yolo_json=True, quiet=True)

    # 2. Explicit 1-based convention and explicit class_map (dict, list, and CLI) must score 100/100 with 0 unmapped
    m_1b = score_coco_predictions(
        gt_pm, preds_1based, pred_yaml=names_yaml, yolo_json=True, category_indexing="1-based", quiet=True
    )
    assert (m_1b["input_records"], m_1b["records_scored"], m_1b["unmapped_records"]) == (1, 1, 0)
    assert m_1b["mAP50_95"] == 100.0 and m_1b["mask_mAP50_95"] == 100.0

    m_cm_list = score_coco_predictions(
        gt_pm, preds_1based, pred_yaml=names_yaml, yolo_json=True, class_map=list(range(1, 81)), quiet=True
    )
    assert m_cm_list["mAP50_95"] == 100.0 and m_cm_list["mask_mAP50_95"] == 100.0

    cli_out = tmp_path / "cli_pm.json"
    rc = cli_main(
        [
            "data",
            "score-coco",
            "--gt",
            str(gt_pm),
            "--preds",
            str(preds_1based),
            "--pred-yaml",
            str(names_yaml),
            "--yolo-json",
            "--category-indexing",
            "1-based",
            "--output",
            str(cli_out),
            "--quiet",
        ]
    )
    assert rc == 0 and json.loads(cli_out.read_text(encoding="utf-8"))["mAP50_95"] == 100.0

    # 3. Official COCO-91 (`category_id=14`) and 0-based (`category_id=12`) conventions
    preds_c91 = tmp_path / "preds_c91.json"
    preds_c91.write_text(
        json.dumps([{"image_id": 1, "file_name": "000000000001.jpg", "category_id": pm_gt_id, "bbox": [3, 3, 15, 15], "segmentation": poly, "score": 1.0}]),
        encoding="utf-8",
    )
    m_c91 = score_coco_predictions(
        gt_pm, preds_c91, pred_yaml=names_yaml, yolo_json=True, category_indexing="coco91", quiet=True
    )
    assert (m_c91["input_records"], m_c91["records_scored"], m_c91["unmapped_records"]) == (1, 1, 0)
    assert m_c91["mAP50_95"] == 100.0 and m_c91["mask_mAP50_95"] == 100.0

    preds_0b = tmp_path / "preds_0b.json"
    preds_0b.write_text(
        json.dumps([{"image_id": 1, "file_name": "000000000001.jpg", "category_id": pm_idx, "bbox": [3, 3, 15, 15], "segmentation": poly, "score": 1.0}]),
        encoding="utf-8",
    )
    m_0b = score_coco_predictions(
        gt_pm, preds_0b, pred_yaml=names_yaml, yolo_json=True, category_indexing="0-based", quiet=True
    )
    assert (m_0b["input_records"], m_0b["records_scored"], m_0b["unmapped_records"]) == (1, 1, 0)
    assert m_0b["mAP50_95"] == 100.0 and m_0b["mask_mAP50_95"] == 100.0

    # 4. Full 80-class contiguous 1..80 export auto-detects 1-based via COCO-91 gap IDs with 80/80 records retained
    gt_80 = tmp_path / "gt_all80.json"
    gt_80.write_text(
        json.dumps(
            {
                "images": [{"id": i + 1, "width": 24, "height": 24, "file_name": f"im_{i:03d}.jpg"} for i in range(80)],
                "categories": cats,
                "annotations": [
                    {
                        "id": i + 1,
                        "image_id": i + 1,
                        "category_id": COCO80_CATEGORY_IDS[i],
                        "bbox": [3, 3, 15, 15],
                        "segmentation": poly,
                        "iscrowd": 0,
                        "area": 225,
                    }
                    for i in range(80)
                ],
            }
        ),
        encoding="utf-8",
    )
    preds_80 = tmp_path / "preds_all80.json"
    preds_80.write_text(
        json.dumps(
            [
                {
                    "image_id": f"im_{i:03d}",
                    "file_name": f"im_{i:03d}.jpg",
                    "category_id": i + 1,
                    "bbox": [3, 3, 15, 15],
                    "segmentation": poly,
                    "score": 1.0,
                }
                for i in range(80)
            ]
        ),
        encoding="utf-8",
    )
    m_80 = score_coco_predictions(gt_80, preds_80, pred_yaml=names_yaml, yolo_json=True, quiet=True)
    assert (m_80["input_records"], m_80["records_scored"], m_80["unmapped_records"]) == (80, 80, 0)
    assert m_80["mAP50_95"] == 100.0 and m_80["mask_mAP50_95"] == 100.0


def test_split_dataset_preserves_previous_split_on_interrupted_rerun_and_retains_unrelated_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import hashlib
    import sparrow.datasets as ds_mod

    images = tmp_path / "source"
    images.mkdir()
    entries = []
    objs = []
    for idx in range(1, 13):
        nm = f"photo-{idx}.png"
        Image.new("RGB", (24, 24), color=(idx * 13, 30, 50)).save(images / nm)
        entries.append({"id": idx, "file_name": nm, "width": 24, "height": 24})
        objs.append({"id": idx, "image_id": idx, "category_id": 1, "bbox": [2, 2, 12, 12], "area": 144, "iscrowd": 0})
    ann_p = tmp_path / "source.json"
    ann_p.write_text(json.dumps({"images": entries, "annotations": objs, "categories": [{"id": 1, "name": "item"}]}), encoding="utf-8")
    src_yaml = tmp_path / "source.yaml"
    src_yaml.write_text(yaml.safe_dump({"train": {"images": str(images), "annotations": str(ann_p)}}), encoding="utf-8")

    def _snap(root: Path) -> dict[str, str]:
        return {f.relative_to(root).as_posix(): hashlib.sha256(f.read_bytes()).hexdigest() for f in root.rglob("*") if f.is_file()}

    out = tmp_path / "split"
    split_dataset(src_yaml, out, seed=1, format="both")
    before = _snap(out)
    assert len(before) == 30

    # 1. Missing source image before rerun must leave all 30 files untouched and allow clean retry once restored
    missing = images / "photo-4.png"
    moved = tmp_path / "photo-4.tmp"
    missing.rename(moved)
    try:
        with pytest.raises(FileNotFoundError):
            split_dataset(src_yaml, out, seed=2, format="both")
    finally:
        moved.rename(missing)
    assert _snap(out) == before

    # 2. Mid-copy failure after 5 staged links must ALSO leave all 30 files untouched and allow clean retry
    real_link = ds_mod._link_or_copy_file
    calls = {"n": 0}

    def _flaky_link(src_f: Path, dst_f: Path) -> None:
        calls["n"] += 1
        if calls["n"] == 6:
            raise OSError("Simulated mid-stage I/O failure")
        real_link(src_f, dst_f)

    monkeypatch.setattr(ds_mod, "_link_or_copy_file", _flaky_link)
    with pytest.raises(OSError, match="Simulated mid-stage"):
        split_dataset(src_yaml, out, seed=2, format="both")
    monkeypatch.setattr(ds_mod, "_link_or_copy_file", real_link)
    assert _snap(out) == before
    assert len(ds_mod.resolve_dataset(out / "dataset.yaml").splits) >= 2
    assert len(ds_mod.resolve_dataset(out / "dataset_yolo.yaml").splits) >= 2

    # Retry now succeeds cleanly and produces a complete new split with zero leftover temp directories
    split_dataset(src_yaml, out, seed=2, format="both")
    after_retry = _snap(out)
    assert len(after_retry) == 30 and after_retry != before
    assert not list(tmp_path.glob(".split.sparrow_*"))

    # 3. Unrelated file inside destination's .sparrow_cache must never be erased (both fresh dir and existing split)
    cache_dest = tmp_path / "unowned_cache"
    (cache_dest / ".sparrow_cache").mkdir(parents=True)
    marker = cache_dest / ".sparrow_cache" / "prior-experiment.json"
    payload = b'{"test": "unrelated user data"}'
    marker.write_bytes(payload)
    with pytest.raises(ValueError, match="Refusing to write into non-empty unowned"):
        split_dataset(src_yaml, cache_dest, format="coco")
    assert marker.is_file() and marker.read_bytes() == payload

    split_marker = out / ".sparrow_cache" / "prior-experiment.json"
    split_marker.parent.mkdir(parents=True, exist_ok=True)
    split_marker.write_bytes(payload)
    with pytest.raises(ValueError, match="unowned file"):
        split_dataset(src_yaml, out, seed=3, format="both")
    assert split_marker.is_file() and split_marker.read_bytes() == payload


def test_export_comparison_pairs_labels_once_and_aligns_cropped_masks() -> None:
    from sparrow.results import Boxes, PredictionResult
    from sparrow.verification import _mask_iou, compare

    def result(ids):
        boxes = Boxes(np.tile([0, 0, 4, 4], (len(ids), 1)), np.ones(len(ids)), ids, (6, 6))
        return PredictionResult(boxes, None, {0: "cat", 1: "dog", 2: "bird"}, (6, 6))

    metrics = compare(result([0, 1, 0]), result([1, 2]))
    assert metrics["matched"] == metrics["class_changes"] == metrics["only_source"] == 1
    assert metrics["only_export"] == 0
    assert compare(result([]), result([0]))["only_export"] == 1
    filled = np.ones((2, 2), bool)
    assert _mask_iou((filled, 3, 1), (filled, 4, 1)) == pytest.approx(1 / 3)
    assert _mask_iou((filled, 3, 1), (filled, 0, 1)) == 0
    assert _mask_iou((~filled, 0, 0), (~filled, 0, 0)) is None

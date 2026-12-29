"""End-to-end verification suite for the Sparrow v1.0 release platform."""

from __future__ import annotations

import ast
import contextlib
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import pytest
import yaml

from sparrow import PredictionResult, Sparrow, audit_dataset, doctor_report, split_dataset
from sparrow.cli import main as cli_main
from sparrow.ui import AdaptiveProgressBar, visible_len


def _make_synthetic_yolo_dataset(tmp_path: Path, n_imgs: int = 12) -> Path:
    root = tmp_path / "yolo_raw"
    img_dir = root / "images"
    lbl_dir = root / "labels"
    img_dir.mkdir(parents=True)
    lbl_dir.mkdir(parents=True)

    for i in range(n_imgs):
        # Mix normal (320x240) and wide panoramic (1680x600) images + empty backgrounds
        w, h = (1680, 600) if i == 0 else (320, 240)
        im = Image.new("RGB", (w, h), (60 + i * 5, 70, 80))
        draw = ImageDraw.Draw(im)
        lines: list[str] = []
        if i % 4 != 3:  # keep 25% natural empty background frames
            cid = i % 2
            x0, y0, x1, y1 = int(0.25 * w), int(0.45 * h), int(0.55 * w), int(0.80 * h)
            draw.rectangle((x0, y0, x1, y1), fill=(210, 180, 90))
            cx = ((x0 + x1) * 0.5) / w
            cy = ((y0 + y1) * 0.5) / h
            bw = (x1 - x0) / w
            bh = (y1 - y0) / h
            lines.append(f"{cid} {cx:.5f} {cy:.5f} {bw:.5f} {bh:.5f}\n")
        stem = f"dom{i % 2}_{i:03d}"
        im.save(img_dir / f"{stem}.jpg")
        (lbl_dir / f"{stem}.txt").write_text("".join(lines), encoding="utf-8")

    data_yaml = root / "data.yaml"
    data_yaml.write_text(
        yaml.safe_dump({"path": str(root), "train": "images", "names": {0: "crack", 1: "pothole"}}),
        encoding="utf-8",
    )
    return data_yaml


def _make_synthetic_voc_dataset(tmp_path: Path) -> Path:
    root = tmp_path / "voc_raw"
    (root / "images").mkdir(parents=True)
    (root / "annotations").mkdir(parents=True)
    for i in range(6):
        im = Image.new("RGB", (256, 256), (90, 90, 95))
        im.save(root / "images" / f"s_{i:02d}.jpg")
        obj_xml = ""
        if i < 4:
            cname = "D00" if i % 2 == 0 else "D44_ignored"
            obj_xml = (
                f"<object><name>{cname}</name>"
                f"<bndbox><xmin>30</xmin><ymin>40</ymin><xmax>150</xmax><ymax>180</ymax></bndbox></object>"
            )
        (root / "annotations" / f"s_{i:02d}.xml").write_text(
            f"<annotation><size><width>256</width><height>256</height></size>{obj_xml}</annotation>",
            encoding="utf-8",
        )
    return root


def test_package_hygiene_and_no_legacy_imports():
    """Verify zero non-Apache/AGPL vendor modules or broken legacy imports exist anywhere in release Python files."""
    repo_root = Path(__file__).resolve().parent.parent
    sp_dir = repo_root / "sparrow"
    assert not (sp_dir / "_vendor").exists()
    py_files = (
        sorted(sp_dir.glob("*.py"))
        + sorted((repo_root / "reproduce").glob("*.py"))
        + sorted((repo_root / "examples").glob("*.py"))
    )
    assert len(py_files) >= 18

    forbidden = {
        "_vendor",
        "hybrid_training",
        "edge_training",
        "edge_model",
        "local_model",
        "dinov3",
        "ultralytics",
        "edgecrafter",
        "apache_teachers",
    }
    for pf in py_files:
        src = pf.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(pf))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    parts = set(alias.name.split("."))
                    assert not (parts & forbidden), f"Forbidden import {alias.name} in {pf.relative_to(repo_root)}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                parts = set(node.module.split("."))
                assert not (parts & forbidden), f"Forbidden import {node.module} in {pf.relative_to(repo_root)}"


def test_terminal_ui_never_wraps_and_respects_non_tty():
    """Verify AdaptiveProgressBar strictly clamps width across narrow/medium/wide screens and non-TTY."""
    buf = io.StringIO()
    pbar = AdaptiveProgressBar(100, prefix="Ep 12/30", stream=buf)
    pbar.ansi = True
    for cols in (36, 48, 68, 80, 104, 140):
        line = pbar.format_line(47, {"loss": 5.4123, "cls": 2.104, "box": 2.981, "VRAM": "4.2G"}, cols=cols)
        assert visible_len(line) <= cols - 2, f"Overflowed width {cols}: visible={visible_len(line)}"
        assert "\n" not in line

    # Non-TTY stream: 100 updates should only emit ~4 clean milestone lines with zero `\r` spam
    log_buf = io.StringIO()
    non_tty_bar = AdaptiveProgressBar(40, prefix="Val", stream=log_buf)
    for step in range(1, 41):
        non_tty_bar.update(step, {"loss": 3.14})
    non_tty_bar.close()
    out_txt = log_buf.getvalue()
    assert "\r" not in out_txt
    lines = [ln for ln in out_txt.splitlines() if ln.strip()]
    assert 3 <= len(lines) <= 5


def test_dataset_autodetect_voc_filter_and_stratified_split(tmp_path: Path):
    yolo_yaml = _make_synthetic_yolo_dataset(tmp_path, n_imgs=12)
    split_yaml = split_dataset(yolo_yaml, output_dir=tmp_path / "splits", ratios=(0.67, 0.17, 0.16), seed=2026)
    assert split_yaml.is_file()

    audit = audit_dataset(split_yaml, imgsz=640)
    assert audit["num_classes"] == 2
    assert audit["recommended_task"] == "detect"
    assert set(audit["splits"].keys()) == {"train", "val", "test"}
    tot_imgs = sum(s["images"] for s in audit["splits"].values())
    assert tot_imgs == 12

    # VOC class whitelist filter (`D44_ignored` excluded cleanly)
    voc_dir = _make_synthetic_voc_dataset(tmp_path)
    voc_yaml = split_dataset(voc_dir, output_dir=tmp_path / "voc_splits", ratios=(0.7, 0.3, 0.0), classes=["D00"])
    voc_audit = audit_dataset(voc_yaml)
    assert voc_audit["class_names"] == ["D00"]


def test_end_to_end_sdk_and_dual_syntax_cli(tmp_path: Path):
    # 1. Doctor & scratch model creation
    doc = doctor_report(device="cpu")
    assert "recommended_backend" in doc

    yolo_yaml = _make_synthetic_yolo_dataset(tmp_path, n_imgs=10)
    split_yaml = split_dataset(yolo_yaml, output_dir=tmp_path / "ds", ratios=(0.6, 0.2, 0.2), seed=7)

    model = Sparrow(
        "sparrow",
        pretrained=False,
        num_classes=2,
        class_names=["crack", "pothole"],
        task="detect",
        device="cpu",
        quiet=True,
    )
    info = model.info()
    assert info["num_classes"] == 2
    assert info["deployed_parameters"] > 2_000_000

    # 2. Predict across PIL, NumPy, Tensor, and modes (`standard`, `foveated`, `multiscale`)
    pil_im = Image.new("RGB", (320, 240), (100, 110, 120))
    for m in ("standard", "foveated"):
        res_list = model.predict(pil_im, imgsz=320, conf=0.5, mode=m, quiet=True)
        assert isinstance(res_list, list) and len(res_list) == 1
        assert isinstance(res_list[0], PredictionResult)

    # Verify non-square native box restoration parity between cpu-avx2 and cpu-pytorch on 80-cls model if weights present
    pt_flagship = Path(__file__).resolve().parent.parent / "weights" / "sparrow.pt"
    if pt_flagship.is_file():
        from sparrow.data import letterbox, restore_boxes
        import torch

        wide_im = Image.new("RGB", (800, 450), (120, 130, 140))
        _, tf = letterbox(wide_im, 640)
        dummy_lb = torch.tensor([[320.0, 220.0, 480.0, 380.0]], dtype=torch.float32)
        restored = restore_boxes(dummy_lb, tf, (800, 450)).numpy()[0]
        assert np.allclose(restored, [400.0, 100.0, 600.0, 300.0], atol=1.5)
        m_auto = Sparrow(pt_flagship, device="cpu", backend="auto", quiet=True)
        r_a = m_auto.predict(wide_im, conf=0.25, quiet=True)[0]
        assert r_a.orig_shape == (450, 800)
        rendered = res_list[0].plot()
        assert rendered.size == (320, 240)

    np_res = model(np.zeros((240, 320, 3), dtype=np.uint8), imgsz=320, quiet=True)
    import torch as _torch

    t_res = model(_torch.zeros((3, 240, 320)), imgsz=320, quiet=True)
    assert len(np_res) == 1 and len(t_res) == 1

    # 3. 1-epoch CPU training + automatic reload + multi-protocol val + export
    run_dir = tmp_path / "train_run"
    summary = model.train(
        data=split_yaml,
        epochs=1,
        imgsz=320,
        batch=2,
        workers=0,
        val_every=1,
        output_dir=run_dir,
        quiet=True,
    )
    assert Path(summary["deployed_pt"]).is_file()
    assert (run_dir / "results.csv").is_file()

    metrics = model.val(data=split_yaml, split="test", imgsz=320, protocol="all", quiet=True)
    assert "yolo_style" in metrics and "f1_crddc" in metrics

    dep_export = model.export(format="deployed", output=tmp_path / "exported_dep.pt", imgsz=320)
    assert dep_export.is_file()

    # Reload exported deployed checkpoint and run CLI in YOLO `key=val` syntax
    img_file = tmp_path / "sample.jpg"
    pil_im.save(img_file)
    pred_out = tmp_path / "pred_out.jpg"
    rc = cli_main([
        "predict",
        f"model={dep_export}",
        f"source={img_file}",
        "imgsz=320",
        "device=cpu",
        f"output={pred_out}",
        "quiet=True",
    ])
    assert rc == 0 and pred_out.is_file()


@pytest.mark.skipif(
    not (
        (Path(__file__).resolve().parent.parent / "weights/sparrow.pt").is_file()
        or (Path(__file__).resolve().parent.parent / "runs/sparrow-next-s2-max-ceiling-apache/official_sparrow_s2_apache_champion.pt").is_file()
    ),
    reason="Local official weights not present",
)
def test_official_vault_presets_load_and_transfer():
    """Verify flagship `sparrow`, pure `sparrow-scratch`, and stable `sparrow-l` load cleanly."""
    sp_main = Sparrow("sparrow", device="cpu", quiet=True)
    assert sp_main.info()["status"] == "stable"
    assert sp_main.info()["num_classes"] == 80

    sp_scratch = Sparrow("sparrow-scratch", device="cpu", quiet=True)
    assert sp_scratch.info()["status"] == "stable"

    repo_root = Path(__file__).resolve().parent.parent
    if (repo_root / "weights/sparrow-l.pt").is_file() or (
        repo_root / "runs/sparrow-l2-hyper-apache/official_sparrow_l2_apache_champion.pt"
    ).is_file():
        sp_large = Sparrow("sparrow-l", device="cpu", quiet=True)
        assert sp_large.info()["status"] == "stable"
        assert sp_large.info()["deployed_parameters"] == 13_674_092

    # Transfer learning surgery from 80-class flagship -> 4-class detection
    sp_4cls = Sparrow("sparrow", num_classes=4, task="detect", device="cpu", quiet=True)
    assert sp_4cls.metadata["transferred_tensors"] > 350
    assert sp_4cls.info()["num_classes"] == 4


def test_custom_instance_segmentation_labelme_and_training(tmp_path: Path):
    """Verify end-to-end custom mask (`task='segment'`) splitting, training, validation, and mask prediction."""
    lm_dir = tmp_path / "labelme_seg"
    lm_dir.mkdir(parents=True)

    for i in range(8):
        im = Image.new("RGB", (256, 256), (45, 50, 60))
        draw = ImageDraw.Draw(im)
        shapes = []
        if i % 4 != 3:  # include natural empty images too!
            poly = [[48.0, 52.0], [160.0, 56.0], [154.0, 172.0], [44.0, 168.0]]
            draw.polygon([(p[0], p[1]) for p in poly], fill=(220, 120, 90))
            shapes.append({"label": "cell" if i % 2 == 0 else "nucleus", "points": poly, "shape_type": "polygon"})
        stem = f"cell_{i:02d}"
        im.save(lm_dir / f"{stem}.jpg")
        (lm_dir / f"{stem}.json").write_text(json.dumps({"shapes": shapes}), encoding="utf-8")

    seg_yaml = split_dataset(lm_dir, output_dir=tmp_path / "seg_splits", ratios=(0.5, 0.25, 0.25), seed=42)
    audit = audit_dataset(seg_yaml)
    assert audit["recommended_task"] == "segment"
    assert set(audit["class_names"]) == {"cell", "nucleus"}

    model = Sparrow(
        "sparrow",
        pretrained=False,
        num_classes=2,
        class_names=audit["class_names"],
        task="segment",
        device="cpu",
        quiet=True,
    )
    summary = model.train(
        data=seg_yaml,
        epochs=1,
        imgsz=256,
        batch=2,
        workers=0,
        val_every=1,
        output_dir=tmp_path / "seg_run",
        quiet=True,
    )
    assert Path(summary["deployed_pt"]).is_file()

    # Predict with instance masks enabled
    res = model.predict(Image.new("RGB", (256, 256), (50, 60, 70)), imgsz=256, conf=0.01, masks=True, quiet=True)
    assert len(res) == 1
    assert res[0].masks is not None


def test_coco_reproduce_suite_clean_syntax_and_imports():
    """Verify all COCO replication scripts parse cleanly and contain zero legacy vendor references."""
    repo_root = Path(__file__).resolve().parent.parent
    rep_dir = repo_root / "reproduce"
    assert (rep_dir / "README.md").is_file()
    for fname in ("prepare_coco2017.py", "train_coco_full.py", "select_swa_coco.py"):
        fpath = rep_dir / fname
        assert fpath.is_file()
        src = fpath.read_text(encoding="utf-8")
        assert "TaskFeatureTeacher" not in src and "_vendor" not in src
        ast.parse(src, filename=str(fpath))
    from sparrow.coco_eval import SCORERS

    assert "v4" in SCORERS


def test_windows_cp1252_and_ascii_terminal_safety_and_benchmark_harness():
    """Verify progress/doctor/eval terminal output never raises UnicodeEncodeError and benchmark reports harness."""
    from sparrow.cli import _print_doctor
    from sparrow.evaluator import print_eval_summary

    doc = doctor_report(device="cpu")
    eval_stub = {
        "dataset": "synthetic",
        "split": "val",
        "images": 4,
        "mode": "standard",
        "backend": "cpu-pytorch",
        "ms_per_image": 12.34,
        "fps": 81.0,
        "coco": {
            "bbox": {"mAP50": 50.0, "mAP50_95": 35.0, "mAP75": 38.0, "per_class": {}},
            "segm": {"mAP50": 48.0, "mAP50_95": 31.0, "mAP75": 34.0, "per_class": {}},
        },
        "yolo_style": {"mAP50": 50.0, "mAP50_95": 35.0, "Precision": 60.0, "Recall": 55.0, "per_class": {}},
        "f1_crddc": {"F1_50": 57.0, "Precision": 60.0, "Recall": 55.0, "best_conf": 0.25, "per_class": {}},
    }
    for enc in ("cp1252", "ascii"):
        raw = io.BytesIO()
        txt_stream = io.TextIOWrapper(raw, encoding=enc, errors="strict")
        for cols in (120, 80, 40):
            bar = AdaptiveProgressBar(4, prefix="Epoch 1/2", stream=txt_stream)
            line = bar.format_line(2, {"loss": 1.23, "mAP": 40.0}, cols=cols)
            txt_stream.write(line + "\n")
        bar_nontty = AdaptiveProgressBar(4, prefix="Val", stream=txt_stream)
        for st in range(1, 5):
            bar_nontty.update(st, {"loss": 1.0})
        with contextlib.redirect_stdout(txt_stream):
            _print_doctor(doc)
            print_eval_summary(eval_stub)
        txt_stream.flush()
        assert len(raw.getvalue()) > 0

    pt_model = Sparrow("sparrow", pretrained=False, num_classes=2, device="cpu", backend="pytorch", quiet=True)
    bench = pt_model.benchmark(imgsz=128, warmup=1, runs=2)
    assert bench["harness"] == "pytorch-eager"
    assert "harness_note" in bench and "sparrow" in bench["harness_note"].lower()
    assert bench["timed_operation"] == "forward_tensor"
    assert bench["input_device"] == "cpu"
    assert bench["input_dtype"] == "float32"
    assert bench["input_layout"] == "contiguous"


def test_release_readiness_and_safetensors_roundtrip(tmp_path: Path):
    """Verify `verify_release_readiness`, `sparrow doctor --release-check`, and pickle-free `.safetensors` export/load."""
    from sparrow import verify_release_readiness
    from sparrow.utils import load_safetensors_file, save_safetensors_file
    import torch

    rr = verify_release_readiness(check_remote=False)
    assert rr["package_name"] == "sparrow-vision"
    assert rr["import_name"] == "sparrow"
    assert rr["sha256sums_consistent"] is True
    repo_root = Path(__file__).resolve().parent.parent
    if all((repo_root / "weights" / fn).is_file() for fn in ("sparrow.pt", "sparrow-scratch.pt", "sparrow-l.pt")):
        assert rr["local_ready"] is True
        for mv in rr["models"].values():
            assert mv["sha256_ok"] is True and mv["weights_only_safe"] is True

    buf_out = io.StringIO()
    with contextlib.redirect_stdout(buf_out):
        rc = cli_main(["doctor", "--release-check", "--device", "cpu", "--json"])
    assert rc == (0 if rr["local_ready"] else 1)
    doc_json = json.loads(buf_out.getvalue())
    assert "release_readiness" in doc_json
    assert doc_json["release_readiness"]["local_ready"] is rr["local_ready"]

    # Direct multi-dtype safetensors file round-trip (including bfloat16, float16, int64, bool)
    raw_st = tmp_path / "unit.safetensors"
    t_in = {
        "w_f32": torch.randn(4, 3, dtype=torch.float32),
        "w_f16": torch.randn(2, 5, dtype=torch.float16),
        "w_bf16": torch.randn(3, 2, dtype=torch.bfloat16),
        "i_64": torch.tensor([10, 20, -5], dtype=torch.int64),
        "flag": torch.tensor([True, False, True], dtype=torch.bool),
    }
    save_safetensors_file(t_in, raw_st, metadata={"hello": "world"})
    t_out, m_out = load_safetensors_file(raw_st)
    assert m_out.get("hello") == "world"
    for k in t_in:
        assert torch.equal(t_in[k], t_out[k])

    # Full Sparrow export(format="safetensors") + Sparrow("...safetensors") reload parity
    sp_orig = Sparrow(
        "sparrow",
        pretrained=False,
        num_classes=3,
        class_names=["bolt", "nut", "washer"],
        device="cpu",
        backend="pytorch",
        quiet=True,
    )
    st_path = sp_orig.export(format="safetensors", output=tmp_path / "custom.safetensors")
    assert st_path.is_file()
    sp_reloaded = Sparrow(st_path, device="cpu", backend="pytorch", quiet=True)
    assert sp_reloaded.names == {0: "bolt", 1: "nut", 2: "washer"}
    test_im = Image.new("RGB", (192, 192), (90, 120, 150))
    r1 = sp_orig.predict(test_im, imgsz=192, conf=0.05, quiet=True)[0]
    r2 = sp_reloaded.predict(test_im, imgsz=192, conf=0.05, quiet=True)[0]
    assert np.allclose(r1.boxes.xyxy, r2.boxes.xyxy, atol=1e-4)


def test_exif_bgr_conf_duplicate_save_and_live_guard(tmp_path: Path):
    """Verify EXIF transpose, calibrated conf defaults, `color_format`, duplicate-name save guard, and live-stream guard."""
    sp_custom = Sparrow("sparrow", pretrained=False, num_classes=2, device="cpu", backend="pytorch", quiet=True)
    assert sp_custom._default_conf() == 0.25

    repo_root = Path(__file__).resolve().parent.parent
    if (repo_root / "weights" / "sparrow.pt").is_file():
        sp_pre = Sparrow("sparrow", device="cpu", quiet=True)
        assert sp_pre._default_conf() == 0.38

    # 1. Smartphone EXIF Orientation=6 (stored 100x200 rotated, displayed upright as 200x100 W=200, H=100)
    raw_rot = Image.new("RGB", (100, 200), (200, 80, 40))
    exif = raw_rot.getexif()
    exif[0x0112] = 6  # Rotate 90 CW on display -> width=200, height=100
    exif_jpg = tmp_path / "phone_portrait.jpg"
    raw_rot.save(exif_jpg, exif=exif.tobytes())
    res_exif = sp_custom.predict(exif_jpg, imgsz=192, conf=0.5, quiet=True)[0]
    assert res_exif.orig_shape == (100, 200)  # (orig_h=100, orig_w=200) after EXIF transpose!

    # 2. `color_format="bgr"` / `"rgb"` consistency across single array & list of arrays
    rgb_arr = np.zeros((128, 160, 3), dtype=np.uint8)
    rgb_arr[:, :, 0] = 220
    rgb_arr[:, :, 2] = 30
    bgr_arr = np.ascontiguousarray(rgb_arr[:, :, ::-1])
    r_rgb = sp_custom.predict(rgb_arr, imgsz=160, conf=0.05, color_format="rgb", quiet=True)[0]
    r_bgr = sp_custom.predict(bgr_arr, imgsz=160, conf=0.05, color_format="bgr", quiet=True)[0]
    r_bgr_list = sp_custom.predict([bgr_arr], imgsz=160, conf=0.05, color_format="bgr", mode="foveated", quiet=True)[0]
    assert np.allclose(r_rgb.boxes.xyxy, r_bgr.boxes.xyxy, atol=1e-4)
    assert np.allclose(r_rgb.boxes.xyxy, r_bgr_list.boxes.xyxy, atol=1e-4)
    with pytest.raises(ValueError, match="color_format"):
        sp_custom.predict(rgb_arr, color_format="hsv", quiet=True)

    # 3. Duplicate basename disambiguation when `save=True`
    d1 = tmp_path / "cam1"
    d2 = tmp_path / "cam2"
    d1.mkdir()
    d2.mkdir()
    Image.new("RGB", (128, 128), (40, 50, 60)).save(d1 / "frame.jpg")
    Image.new("RGB", (128, 128), (70, 80, 90)).save(d2 / "frame.jpg")
    save_out = tmp_path / "saved_preds"
    sp_custom.predict([d1 / "frame.jpg", d2 / "frame.jpg"], imgsz=128, conf=0.5, save=True, save_dir=save_out, quiet=True)
    saved_jpgs = sorted(p.name for p in save_out.glob("*.jpg"))
    assert len(saved_jpgs) == 2 and "frame.jpg" in saved_jpgs

    # 4. Unbounded live stream with `stream=False` raises immediate ValueError
    with pytest.raises(ValueError, match="stream=True"):
        sp_custom.predict("rtsp://127.0.0.1:8554/live", stream=False, quiet=True)


def test_thread_safe_concurrent_cpu_inference_and_lru_cache():
    """Verify concurrent multi-thread calls on a shared Sparrow CPU instance never race and shape caches stay bounded."""
    import concurrent.futures

    sp = Sparrow("sparrow", pretrained=False, num_classes=4, device="cpu", backend="auto", quiet=True)
    rng = np.random.default_rng(1234)
    arr = rng.integers(0, 255, size=(240, 320, 3), dtype=np.uint8)
    ref = sp.predict(arr, imgsz=320, conf=0.02, quiet=True)[0]

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futs = [pool.submit(lambda: sp.predict(arr, imgsz=320, conf=0.02, quiet=True)[0]) for _ in range(12)]
        outs = [f.result() for f in futs]

    for o in outs:
        assert len(o) == len(ref)
        if len(ref) > 0:
            assert np.allclose(o.boxes.xyxy, ref.boxes.xyxy, atol=1e-4)
            assert np.allclose(o.boxes.conf, ref.boxes.conf, atol=1e-4)

    # Bounded LRU cache eviction on dynamic shapes
    sp.engine.max_shape_cache = 2
    for h_sz in (192, 224, 256, 288):
        _ = sp.predict(np.zeros((h_sz, 320, 3), dtype=np.uint8), imgsz=(h_sz, 320), conf=0.5, quiet=True)
    assert len(sp.engine._cpu_float_engines) <= 2


def test_foveated_2d_and_multiscale_preserve_instance_masks():
    """Verify `mode='foveated'` (panoramic + 2D high-res) and `mode='multiscale'` return non-None `Masks`."""
    repo_root = Path(__file__).resolve().parent.parent
    has_weights = (repo_root / "weights" / "sparrow.pt").is_file()
    sp = (
        Sparrow("sparrow", device="cpu", quiet=True)
        if has_weights
        else Sparrow("sparrow", pretrained=False, num_classes=2, task="segment", device="cpu", quiet=True)
    )
    # 1800x1800 triggers the new 2x2 full-frame foveated tiling path
    hi_sq = Image.new("RGB", (1800, 1800), (114, 114, 114))
    draw = ImageDraw.Draw(hi_sq)
    draw.ellipse((200, 180, 520, 500), fill=(220, 60, 50))
    r_fov = sp.predict(hi_sq, imgsz=320, conf=0.001, max_det=10, mode="foveated", masks=True, quiet=True)[0]
    assert r_fov.masks is not None
    assert len(r_fov.masks) == len(r_fov.boxes)

    ms_im = Image.new("RGB", (640, 480), (114, 114, 114))
    ImageDraw.Draw(ms_im).rectangle((140, 120, 420, 360), fill=(40, 180, 90))
    r_ms = sp.predict(ms_im, imgsz=640, conf=0.001, max_det=10, mode="multiscale", masks=True, quiet=True)[0]
    assert r_ms.masks is not None
    assert len(r_ms.masks) == len(r_ms.boxes)


def test_cpu_native_engine_sparrow_l_sparrow_nano_and_high_res():
    """Verify C++17 CPU engine accelerates `sparrow-nano` (~1.0M), `sparrow-l` (13.67M), `1280px`, and odd-stride-32 shapes."""
    from sparrow.cpu_int8_engine import find_native_cxx
    from sparrow.utils import detect_cpu_isa

    isa = detect_cpu_isa()
    has_native = bool(find_native_cxx() and (isa.get("avx2") or isa.get("arm64")))

    # 1. `sparrow-nano` (~1.0M deployed params) + odd-multiple-of-32 `(352, 640)` + `1280x1280` high-res
    sp_nano = Sparrow("sparrow-nano", pretrained=False, num_classes=4, device="cpu", backend="auto", quiet=True)
    n_params = sp_nano.info()["deployed_parameters"]
    assert 700_000 <= n_params <= 1_500_000
    if has_native:
        assert "cpu-" in sp_nano.engine.active_tier and "pytorch" not in sp_nano.engine.active_tier

    if has_native:
        import torch

        dep_nano = sp_nano.engine.raw_deployed_cpu
        cpu_eng_odd = sp_nano.engine._get_cpu_float_engine((352, 640))
        assert cpu_eng_odd is not None
        torch.manual_seed(2026)
        x_odd = torch.rand(1, 3, 352, 640)
        _ = cpu_eng_odd(x_odd, confidence=0.5, decode_masks=False)
        p_cpp = cpu_eng_odd.debug_get_protos_nhwc()
        with torch.inference_mode():
            x_norm = x_odd * dep_nano._deploy_inv_std + dep_nano._deploy_neg_mean_std
            maps = dep_nano.backbone(x_norm)
            feats = dep_nano.fusion(maps)
            p_pt = dep_nano.proto_gen(maps[0], feats)[0].permute(1, 2, 0).numpy()
        assert p_cpp.shape == (88, 160, 32)
        assert float(np.abs(p_cpp - p_pt).max()) < 1e-3

    # High-res 1280x1280 (> previous 1024 cap)
    hi_arr = np.zeros((1280, 1280, 3), dtype=np.uint8)
    _ = sp_nano.predict(hi_arr, imgsz=1280, conf=0.5, masks=False, quiet=True)
    if has_native:
        assert (1280, 1280) in sp_nano.engine._cpu_float_engines

    # 2. `sparrow-l` (13.67M) on native `cpu-avx2` and `cpu-int8`
    repo_root = Path(__file__).resolve().parent.parent
    has_l_weights = (repo_root / "weights" / "sparrow-l.pt").is_file()
    sp_l_auto = Sparrow("sparrow-l", pretrained=has_l_weights, device="cpu", backend="auto", quiet=True)
    if has_native:
        assert "cpu-" in sp_l_auto.engine.active_tier and "pytorch" not in sp_l_auto.engine.active_tier
    examples = repo_root / "demo" / "examples"
    if not (has_l_weights and has_native):
        # Exercise the wide 128-channel border path even on a checkout without weights.
        sample_im = Image.new("RGB", (640, 480), (120, 130, 140))
        sp_l_auto.predict(sample_im, imgsz=640, conf=0.38, iou=0.60, quiet=True)
        if has_native:
            assert sp_l_auto.engine._cpu_float_engines
        return

    from sparrow.evaluator import _box_iou_matrix_np

    sp_l_pt = Sparrow("sparrow-l", device="cpu", backend="pytorch", quiet=True)
    sp_l_i8 = Sparrow("sparrow-l", device="cpu", backend="cpu-int8", quiet=True)
    # Always include the crowded street. A short pre-refinement list can lose
    # many objects there even when the top ten boxes line up perfectly.
    for name in ("street_scene.jpg", "skatepark_action.jpg", "sparrow_table.jpg"):
        with Image.open(examples / name) as image:
            sample_im = image.convert("RGB")
        kwargs = dict(imgsz=640, conf=0.38, iou=0.60, quiet=True)
        ref = sp_l_pt.predict(sample_im, **kwargs)[0]
        assert len(ref) > 0, name
        if name == "street_scene.jpg":
            assert len(ref) > 50
        for model, tolerance, min_iou in ((sp_l_auto, 2, 0.98), (sp_l_i8, 3, 0.96)):
            result = model.predict(sample_im, **kwargs)[0]
            tier = model.engine.active_tier
            assert abs(len(result) - len(ref)) <= tolerance, (name, tier, len(result), len(ref))
            ious = _box_iou_matrix_np(ref.boxes.xyxy[:10], result.boxes.xyxy).max(axis=1)
            assert float(ious.mean()) > min_iou, (name, tier, ious)
    assert sp_l_auto.engine._cpu_float_engines
    assert "int8" in sp_l_i8.engine.active_tier


def test_cli_version_and_help_without_runtime_dependencies():
    import subprocess
    import sys

    from sparrow import __version__

    root = Path(__file__).resolve().parent.parent
    for args, expected in ((["--version"], f"sparrow {__version__}"), (["-V"], f"sparrow {__version__}"),
                           (["export", "--help"], "--verify")):
        result = subprocess.run(
            [sys.executable, "-S", "-m", "sparrow", *args], cwd=root,
            text=True, capture_output=True, check=True, timeout=20,
        )
        assert expected in result.stdout


def test_doctor_warns_on_stale_metadata(monkeypatch, capsys):
    from importlib import metadata
    from sparrow import __version__
    from sparrow.cli import _print_doctor

    original = metadata.version
    monkeypatch.setattr(metadata, "version", lambda k: "0.0.1" if k == "sparrow-vision" else original(k))
    report = doctor_report(device="cpu")
    assert report["environment"]["sparrow"] == __version__
    assert report["environment"]["distribution_version"] == "0.0.1"
    _print_doctor(report)
    message = capsys.readouterr().out
    assert __version__ in message and "sparrow-vision 0.0.1" in message

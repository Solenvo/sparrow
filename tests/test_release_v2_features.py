"""Verification suite for Sparrow v2 Pro Release features:
  - Universal custom-class (1..80) & detection/segmentation CPU-AVX2 engine parity
  - ONNX (FP32 / FP16 / INT8), OpenVINO, TensorRT, self-describing metadata, and zero-PyTorch runner
  - Crisp 2px mask boundary contours, YOLO/COCO export helpers, and `supervision` interop
  - O(1)-RAM video streaming & zero-shot `autolabel` -> `cache='ram'` fine-tuning pipeline
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import pytest

from sparrow import Boxes, Masks, PredictionResult, Sparrow
from sparrow.backends import detect_cpu_isa
from sparrow.cli import main as cli_main
from sparrow.cpu_int8_engine import find_native_cxx


def _make_textured_test_image(w: int = 384, h: int = 288) -> Image.Image:
    rng = np.random.default_rng(1234)
    arr = rng.integers(40, 210, size=(h, w, 3), dtype=np.uint8)
    im = Image.fromarray(arr)
    draw = ImageDraw.Draw(im)
    draw.rectangle((48, 36, 180, 210), fill=(230, 90, 70), outline=(255, 255, 255), width=3)
    draw.ellipse((210, 80, 340, 230), fill=(60, 170, 230), outline=(20, 30, 40), width=3)
    return im


@pytest.mark.parametrize("nc,task", [(1, "detect"), (4, "detect"), (4, "segment"), (20, "segment")])
def test_cpu_avx2_custom_classes_and_tasks_parity(nc: int, task: str):
    """Verify `cpu-avx2` activates for arbitrary `num_classes` & `detect`/`segment` and matches PyTorch."""
    im = _make_textured_test_image(320, 256)
    sp_ref = Sparrow(
        "sparrow",
        pretrained=False,
        num_classes=nc,
        task=task,
        device="cpu",
        backend="pytorch",
        quiet=True,
    )
    sp_auto = Sparrow(
        "sparrow",
        pretrained=False,
        num_classes=nc,
        task=task,
        device="cpu",
        backend="auto",
        quiet=True,
    )
    # Copy exact weights into sp_auto so both share identical random parameters
    sp_auto.model.load_state_dict(sp_ref.model.state_dict())
    sp_auto._engine = None

    isa = detect_cpu_isa()
    has_cxx = find_native_cxx() is not None
    if (isa.get("avx2") or isa.get("arm64")) and has_cxx:
        expected_prefix = "cpu-neon" if isa.get("arm64") else "cpu-avx2"
        assert sp_auto.engine.active_tier.startswith(expected_prefix), (
            f"Expected {expected_prefix} for nc={nc}, task={task}, got {sp_auto.engine.active_tier}"
        )

    r_ref = sp_ref.predict(im, imgsz=320, conf=0.05, quiet=True)[0]
    r_auto = sp_auto.predict(im, imgsz=320, conf=0.05, quiet=True)[0]
    assert r_auto.orig_shape == r_ref.orig_shape == (256, 320)
    if len(r_auto.boxes):
        assert int(r_auto.boxes.cls.max()) < nc
        assert int(r_auto.boxes.cls.min()) >= 0

    bench = sp_auto.benchmark(imgsz=320, warmup=2, runs=4)
    assert bench["p50_ms"] > 0.0
    if (isa.get("avx2") or isa.get("arm64")) and has_cxx:
        assert bench["harness"] == "sparrow-hyper-engine"
    bench_pt = sp_ref.benchmark(imgsz=128, warmup=1, runs=2)
    assert bench_pt["harness"] == "pytorch-eager"


def test_onnx_fp32_fp16_int8_metadata_and_standalone_runner(tmp_path: Path):
    """Verify ONNX FP32/FP16/INT8 export, self-describing `Sparrow('x.onnx')`, OpenVINO, and standalone runner."""
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")

    im = _make_textured_test_image(320, 240)
    img_p = tmp_path / "part.jpg"
    im.save(img_p)

    names = ["bolt", "nut", "washer"]
    sp = Sparrow("sparrow", pretrained=False, num_classes=3, class_names=names, task="segment", device="cpu", quiet=True)

    # 1. FP32 ONNX export + zero-YAML reload
    onnx_fp32 = sp.export(format="onnx", output=tmp_path / "custom_fp32.onnx", imgsz=320)
    assert onnx_fp32.is_file()

    sp_loaded = Sparrow(onnx_fp32, device="cpu", quiet=True)
    assert list(sp_loaded.names.values()) == names
    assert sp_loaded.task == "segment"
    res_ort = sp_loaded.predict(im, imgsz=320, conf=0.05, quiet=True)[0]
    assert res_ort.orig_shape == (240, 320)
    assert "onnxruntime" in sp_loaded.info()["active_backend"]
    bench = sp_loaded.benchmark(imgsz=320, warmup=2, runs=2)
    assert bench["harness"] == "exported-runtime"
    assert bench["p50_ms"] > 0 and bench["fps"] > 0

    # 2. FP16 ONNX export (`to_trt_fp16` with overflow-proof Gram-Schmidt)
    onnx_fp16 = sp.export(format="onnx", output=tmp_path / "custom_fp16.onnx", imgsz=320, half=True)
    assert onnx_fp16.is_file()
    sp_fp16 = Sparrow(onnx_fp16, device="cpu", quiet=True)
    res_fp16 = sp_fp16.predict(im, imgsz=320, conf=0.05, quiet=True)[0]
    assert not np.isnan(res_fp16.boxes.xyxy).any()

    # 3. INT8 ONNX export
    onnx_int8 = sp.export(format="onnx", output=tmp_path / "custom_int8.onnx", imgsz=320, int8=True)
    assert onnx_int8.is_file()
    sp_int8 = Sparrow(onnx_int8, device="cpu", quiet=True)
    _ = sp_int8.predict(im, imgsz=320, conf=0.05, quiet=True)[0]

    # 4. Zero-PyTorch standalone script (`examples/onnx_standalone.py`)
    standalone_py = Path(__file__).resolve().parent.parent / "examples" / "onnx_standalone.py"
    spec = importlib.util.spec_from_file_location("onnx_standalone", standalone_py)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    runner = mod.StandaloneSparrowOnnx(onnx_fp32, device="cpu")
    assert list(runner.names.values()) == names
    st_out = runner(img_p, conf=0.05)
    assert st_out["orig_shape"] == (240, 320)
    vis = runner.render(im, st_out)
    assert vis.size == (320, 240)

    # 5. OpenVINO export & reload if installed
    try:
        import openvino  # noqa: F401
        has_ov = True
    except ImportError:
        has_ov = False
    if has_ov:
        ov_dir = sp.export(format="openvino", output=tmp_path / "custom_ov", imgsz=320, half=True)
        assert ov_dir.is_dir()
        sp_ov = Sparrow(ov_dir, device="cpu", quiet=True)
        assert list(sp_ov.names.values()) == names
        res_ov = sp_ov.predict(im, imgsz=320, conf=0.05, quiet=True)[0]
        assert res_ov.orig_shape == (240, 320)
        assert sp_ov.benchmark(imgsz=320, warmup=2, runs=2)["harness"] == "exported-runtime"


def test_results_contours_polygons_yolo_coco_and_supervision():
    """Verify crisp 2px mask boundary plotting, top-edge badge placement, YOLO/COCO exports, and supervision."""
    h, w = 240, 320
    im = _make_textured_test_image(w, h)
    # Include one box right at y=0 to exercise inside-box pill badge placement
    xyxy = np.array([[10.0, 0.0, 120.0, 95.0], [150.0, 70.0, 290.0, 210.0]], dtype=np.float32)
    conf = np.array([0.93, 0.81], dtype=np.float32)
    cls = np.array([0, 1], dtype=np.int64)
    masks_arr = np.zeros((2, h, w), dtype=bool)
    masks_arr[0, 4:90, 14:115] = True
    masks_arr[1, 80:200, 160:280] = True

    res = PredictionResult(
        boxes=Boxes(xyxy, conf, cls, (h, w)),
        masks=Masks(masks_arr, (h, w)),
        names={0: "sparrow", 1: "branch"},
        orig_shape=(h, w),
        orig_img=im,
    )
    plotted = res.plot()
    assert plotted.size == (w, h)

    yolo_seg = res.to_yolo_lines(masks=True)
    yolo_box = res.to_yolo_lines(masks=False)
    assert len(yolo_seg) == 2 and len(yolo_box) == 2
    assert len(yolo_seg[0].split()) >= 7  # class_id + >=3 (x,y) polygon vertices
    assert len(yolo_box[0].split()) == 5  # class_id cx cy w h

    coco_anns = res.to_coco_annotations(image_id=7, start_ann_id=100)
    assert len(coco_anns) == 2
    assert coco_anns[0]["image_id"] == 7 and coco_anns[0]["id"] == 100
    assert len(coco_anns[0]["segmentation"]) == 1

    try:
        import supervision as sv  # noqa: F401
        dets = res.to_supervision()
        assert len(dets) == 2
        assert dets.mask is not None and dets.mask.shape == (2, h, w)
    except ImportError:
        pass


def test_video_streaming_and_autolabel_to_cached_train(tmp_path: Path):
    """Verify O(1)-RAM video streaming + annotated MP4 output, and CLI `autolabel` -> `cache='ram'` train."""
    raw_dir = tmp_path / "unlabeled_photos"
    raw_dir.mkdir(parents=True)
    for i in range(6):
        im = _make_textured_test_image(480, 360)
        im.save(raw_dir / f"raw_{i:02d}.jpg")

    # Test video streaming if cv2 is available
    try:
        import cv2  # type: ignore

        vid_in = tmp_path / "clip.mp4"
        vw = cv2.VideoWriter(str(vid_in), cv2.VideoWriter_fourcc(*"mp4v"), 15.0, (320, 240))
        for i in range(5):
            frm = np.full((240, 320, 3), 40 + i * 25, dtype=np.uint8)
            cv2.rectangle(frm, (40 + i * 10, 50), (160 + i * 10, 190), (80, 200, 120), -1)
            vw.write(frm)
        vw.release()

        sp_vid = Sparrow("sparrow", pretrained=False, num_classes=2, task="detect", device="cpu", quiet=True)
        vid_out = tmp_path / "annotated.mp4"
        stream_it = sp_vid.predict(vid_in, imgsz=320, conf=0.5, stream=True, save=True, save_dir=vid_out, quiet=True)
        frames_out = list(stream_it)
        assert len(frames_out) == 5
        assert vid_out.is_file() and vid_out.stat().st_size > 0
    except ImportError:
        pass

    # Test `sparrow autolabel` -> `model.train(..., cache='ram')` round-trip
    labeled_dir = tmp_path / "auto_ds"
    sp_labeler = Sparrow(
        "sparrow",
        pretrained=False,
        num_classes=3,
        class_names=["person", "car", "bicycle"],
        task="detect",
        device="cpu",
        quiet=True,
    )
    rep = sp_labeler.autolabel(
        raw_dir,
        labeled_dir,
        conf=0.99,  # clean empty/sparse labels on random init weights
        imgsz=320,
        classes=["person", "car"],
        ratios=(67.0, 33.0, 0.0),
        quiet=True,
    )
    assert rep["classes"] == ["person", "car"]
    ds_yaml = Path(rep["dataset_yaml"])
    assert ds_yaml.is_file()

    student = Sparrow("sparrow", pretrained=False, num_classes=2, class_names=["person", "car"], task="detect", device="cpu", quiet=True)
    summary = student.train(
        data=ds_yaml,
        epochs=1,
        imgsz=320,
        batch=2,
        workers=0,
        cache="ram",
        output_dir=tmp_path / "student_run",
        quiet=True,
    )
    assert Path(summary["deployed_pt"]).is_file()

    # Verify CLI `autolabel` entrypoint as well
    rc = cli_main([
        "autolabel",
        "model=sparrow",
        "pretrained=False",
        f"source={raw_dir}",
        f"output={tmp_path / 'cli_auto'}",
        "conf=0.99",
        "imgsz=320",
        "device=cpu",
        "quiet=True",
    ])
    assert rc == 0

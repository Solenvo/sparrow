"""Verification suite for HyperVideo pipeline, commuted ROI masks, ByteTrack tracking & portability."""

from __future__ import annotations

from pathlib import Path
import threading
import time
import warnings

import numpy as np
from PIL import Image
import pytest
import torch

from sparrow import Boxes, Masks, PredictionResult, Sparrow, SparrowTracker
from sparrow.backends import align_imgsz
from sparrow.cli import main as cli_main
from sparrow.cpu_masks import RoiMask
from sparrow.masks import direct_original_masks, fast_roi_masks
from sparrow.onnx_runtime import OnnxInferenceBackend, select_ort_providers
from sparrow.video import LatestFrameGrabber, compute_letterbox_shape


@pytest.mark.parametrize("rect_hw", [(640, 640), (384, 640)])
def test_fast_roi_masks_parity_square_and_rect(rect_hw: tuple[int, int]):
    """Verify `fast_roi_masks` matches `direct_original_masks` pixel-for-pixel (>0.995 IoU)."""
    torch.manual_seed(7)
    in_h, in_w = rect_hw
    orig_w, orig_h = 1920, 1080
    r = min(in_w / orig_w, in_h / orig_h)
    nw, nh = round(orig_w * r), round(orig_h * r)
    tfm = (nw / orig_w, nh / orig_h, float((in_w - nw) // 2), float((in_h - nh) // 2))

    coefs = torch.randn(3, 32, dtype=torch.float32) * 0.6
    protos = torch.randn(32, in_h // 4, in_w // 4, dtype=torch.float32) * 0.6
    boxes_lb = torch.tensor(
        [
            [60.0, 50.0, 240.0, 220.0],
            [280.0, 120.0, 460.0, 340.0],
            [400.0, 40.0, 600.0, 360.0],
        ],
        dtype=torch.float32,
    )

    ref_dense = direct_original_masks(
        coefs, protos, boxes_lb, tfm, (orig_w, orig_h), (in_h, in_w), threshold=0.47
    ).numpy()
    rois = fast_roi_masks(coefs, protos, boxes_lb, tfm, (orig_w, orig_h), (in_h, in_w), threshold=0.47)
    assert len(rois) == 3
    got_dense = Masks(rois, (orig_h, orig_w)).data

    inter = np.logical_and(ref_dense, got_dense).sum()
    union = np.logical_or(ref_dense, got_dense).sum()
    assert union > 0
    assert (inter / float(union)) > 0.995


def test_align_imgsz_and_zero_tracer_warnings(tmp_path: Path):
    """Non-32-aligned sizes align cleanly without crash, and export emits zero TracerWarnings."""
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")

    assert align_imgsz(400) == 416
    assert align_imgsz(720) == 736
    assert align_imgsz(32) == 64

    sp = Sparrow("sparrow", pretrained=False, num_classes=2, task="detect", device="cpu", quiet=True)
    img = np.zeros((240, 320, 3), dtype=np.uint8)
    res = sp.predict(img, imgsz=400, quiet=True)[0]
    assert res.orig_shape == (240, 320)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", torch.jit.TracerWarning)
        out_onnx = sp.export(format="onnx", output=tmp_path / "aligned.onnx", imgsz=400, simplify=False)
    assert out_onnx.is_file()
    tracer_warns = [w for w in caught if issubclass(w.category, torch.jit.TracerWarning)]
    assert len(tracer_warns) == 0
    sp_det = Sparrow(out_onnx, device="cpu", quiet=True)
    assert sp_det.predict(img, quiet=True)[0].orig_shape == (240, 320)


def test_numpy_direct_path_lazy_pil_and_plot_bgr():
    """Verify fast NumPy `bgr=True` path keeps PIL lazy and `plot_bgr` / track IDs render cleanly."""
    sp = Sparrow("sparrow", pretrained=False, num_classes=3, task="segment", device="cpu", quiet=True)
    bgr = np.full((240, 320, 3), 120, dtype=np.uint8)
    bgr[40:140, 60:180] = (40, 180, 90)

    res = sp.predict(bgr, imgsz=320, conf=0.5, bgr=True, quiet=True)[0]
    assert res._orig_img is None
    pil_im = res.orig_img
    assert isinstance(pil_im, Image.Image) and pil_im.size == (320, 240)

    roi_m = np.zeros((60, 80), dtype=bool)
    roi_m[5:55, 5:75] = True
    manual = PredictionResult(
        boxes=Boxes(
            np.array([[20.0, 30.0, 100.0, 90.0]], dtype=np.float32),
            np.array([0.92], dtype=np.float32),
            np.array([0], dtype=np.int64),
            (240, 320),
            id=np.array([7], dtype=np.int64),
        ),
        masks=Masks([RoiMask(20, 30, roi_m, (320, 240))], (240, 320)),
        names={0: "person"},
        orig_shape=(240, 320),
        orig_bgr=bgr,
    )
    assert manual.summary()[0]["track_id"] == 7
    vis_bgr = manual.plot_bgr()
    assert vis_bgr.shape == (240, 320, 3) and vis_bgr.dtype == np.uint8 and vis_bgr.flags["C_CONTIGUOUS"]
    assert manual.plot().size == (320, 240)

    try:
        import supervision as sv  # noqa: F401

        dets = manual.to_supervision()
        assert dets.tracker_id is not None and int(dets.tracker_id[0]) == 7
    except ImportError:
        pass


def test_hyper_video_batch_padding_and_early_break_cleanup(tmp_path: Path):
    """Verify streaming, batched video (exercising tail padding on 7 frames), and clean thread exit on break."""
    cv2 = pytest.importorskip("cv2")

    clip = tmp_path / "sample_16_9.mp4"
    vw = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"mp4v"), 15.0, (640, 360))
    for i in range(7):
        frm = np.full((360, 640, 3), 30 + i * 20, dtype=np.uint8)
        cv2.rectangle(frm, (60 + i * 15, 60), (200 + i * 15, 260), (50, 210, 140), -1)
        vw.write(frm)
    vw.release()

    sp = Sparrow("sparrow", pretrained=False, num_classes=2, task="segment", device="cpu", quiet=True)
    # 1. Batch=1 & save=True on CPU
    out_vid = tmp_path / "out_cpu.mp4"
    frames = list(sp.predict(clip, imgsz=320, conf=0.6, stream=True, save=True, save_dir=out_vid, quiet=True))
    assert len(frames) == 7
    assert out_vid.is_file() and out_vid.stat().st_size > 0

    # 2. Early break after 2 frames must stop reader & writer threads cleanly
    it = sp.predict(clip, imgsz=320, conf=0.6, stream=True, save=True, save_dir=tmp_path / "early.mp4", quiet=True)
    for idx, _ in enumerate(it, start=1):
        if idx == 2:
            break
    it.close()
    time.sleep(0.15)
    active_sparrow_threads = [
        t for t in threading.enumerate()
        if t.is_alive() and t.name.startswith("SparrowVideo")
    ]
    assert len(active_sparrow_threads) == 0

    # 3. Direct batch=3 inference tail-pad path
    dh, dw, sx, sy, left, top, _, _ = compute_letterbox_shape(360, 640, 320, rect=True)
    x_b3 = torch.zeros((3, 3, dh, dw), dtype=torch.float32)
    b3_out = sp.engine.infer_batch_letterboxed(
        x_b3,
        [(sx, sy, float(left), float(top))] * 3,
        [(640, 360)] * 3,
        conf=0.5,
        want_masks=True,
    )
    assert len(b3_out) == 3

    if torch.cuda.is_available():
        sp_g = Sparrow("sparrow", pretrained=False, num_classes=2, task="segment", device="cuda", quiet=True)
        g_frames = list(sp_g.predict(clip, imgsz=640, conf=0.6, stream=True, save=False, batch=4, quiet=True))
        assert len(g_frames) == 7


def test_latest_frame_grabber_drops_stale_frames():
    """Verify LatestFrameGrabber drops intermediate frames so slow consumers always get fresh frames."""
    batch_ready = threading.Event()
    resume_cap = threading.Event()

    class _FakeCap:
        def __init__(self, total: int = 25) -> None:
            self.idx = 0
            self.total = total

        def read(self):
            if self.idx == 10:
                batch_ready.set()
                resume_cap.wait(timeout=2.0)
            if self.idx >= self.total:
                return False, None
            self.idx += 1
            frm = np.full((32, 32, 3), self.idx, dtype=np.uint8)
            return True, frm

    stop = threading.Event()
    grabber = LatestFrameGrabber(_FakeCap(25), stop, stride=1)
    grabber.start()
    seen_indices: list[int] = []
    last_seq = 0
    try:
        assert batch_ready.wait(timeout=2.0)
        got = grabber.read_latest(last_seq)
        assert got is not None
        last_seq, f_idx, _ = got
        seen_indices.append(f_idx)
        resume_cap.set()
        while True:
            got = grabber.read_latest(last_seq)
            if got is None:
                break
            last_seq, f_idx, _ = got
            seen_indices.append(f_idx)
    finally:
        resume_cap.set()
        grabber.stop()

    assert len(seen_indices) > 0 and len(seen_indices) < 25
    assert seen_indices[0] >= 9
    assert seen_indices == sorted(seen_indices)


def test_tracker_anti_flicker_persist_and_cli(tmp_path: Path):
    """Verify ByteTrack Stage-2 low-confidence recovery, mask alignment, `persist=True`, and `sparrow track` CLI."""
    tracker = SparrowTracker(high_thresh=0.50, low_thresh=0.20, iou_thresh=0.30, track_buffer=6)
    mask_template = np.ones((50, 60), dtype=bool)

    seq = [
        (np.array([[100.0, 100.0, 160.0, 150.0]], np.float32), np.array([0.85], np.float32), np.array([0], np.int64)),
        (np.array([[104.0, 101.0, 164.0, 151.0]], np.float32), np.array([0.82], np.float32), np.array([0], np.int64)),
        (np.array([[108.0, 102.0, 168.0, 152.0]], np.float32), np.array([0.28], np.float32), np.array([0], np.int64)),
        (np.array([[112.0, 103.0, 172.0, 153.0]], np.float32), np.array([0.31], np.float32), np.array([0], np.int64)),
        (np.array([[116.0, 104.0, 176.0, 154.0]], np.float32), np.array([0.88], np.float32), np.array([0], np.int64)),
    ]
    ids_seen: list[int] = []
    for boxes, scores, cls in seq:
        rois = [RoiMask(int(boxes[0, 0]), int(boxes[0, 1]), mask_template, (320, 240))]
        tb, ts, tc, tids, tmasks = tracker.update(boxes, scores, cls, rois, orig_shape=(240, 320))
        assert len(tb) == 1 and len(tids) == 1 and len(tmasks) == 1
        ids_seen.append(int(tids[0]))
    assert ids_seen == [1, 1, 1, 1, 1]

    # SDK persist=True + reset_tracker + CLI `track`
    sp = Sparrow("sparrow", pretrained=False, num_classes=2, task="detect", device="cpu", quiet=True)
    f0 = np.zeros((240, 320, 3), dtype=np.uint8)
    _ = sp.track(f0, persist=True, bgr=True, imgsz=320, quiet=True)
    assert sp._tracker is not None
    sp.reset_tracker()
    assert sp._tracker is None

    img_p = tmp_path / "trk.jpg"
    Image.fromarray(f0).save(img_p)
    rc = cli_main([
        "track",
        "model=sparrow",
        "pretrained=False",
        f"source={img_p}",
        f"output={tmp_path / 'cli_trk_out.jpg'}",
        "imgsz=320",
        "device=cpu",
        "quiet=True",
    ])
    assert rc == 0 and (tmp_path / "cli_trk_out.jpg").is_file()


def test_tracker_suppresses_nested_subbox_preserves_overlapping_pair():
    """Verify 1-pass tracker suppresses nested backpack/torso sub-boxes while keeping two close overlapping walkers distinct."""
    tracker = SparrowTracker(high_thresh=0.35, low_thresh=0.12, iou_thresh=0.28, track_buffer=20, coast_frames=6)
    for step in range(6):
        dx = float(step)
        # Person A (front walker), Person B (close walker behind sticking 57px above A), and parasitic torso sub-box inside B
        boxes = np.array(
            [
                [350.0 + dx, 375.0, 448.0 + dx, 573.0],  # Person A full body
                [399.0 + dx, 318.0, 457.0 + dx, 480.0],  # Person B behind A (protrudes 57px above A)
                [401.0 + dx, 319.0, 452.0 + dx, 428.0],  # Parasitic torso sub-box strictly inside Person B
            ],
            dtype=np.float32,
        )
        scores = np.array([0.74, 0.51, 0.39], dtype=np.float32)
        cls = np.array([0, 0, 0], dtype=np.int64)
        tb, ts, tc, tids, _ = tracker.update(boxes, scores, cls, None, orig_shape=(720, 1280))
        if step >= 2:
            assert len(tids) == 2, f"Expected 2 distinct people, got {len(tids)} on step {step}"
            assert len(set(tids.tolist())) == 2

    # Also verify a roof-fairing `car` sub-box (cls=2) enclosed inside a full `truck` box (cls=7) is suppressed causally
    v_trk = SparrowTracker(high_thresh=0.34, low_thresh=0.12)
    for _ in range(4):
        v_boxes = np.array([[220.0, 120.0, 380.0, 420.0], [230.0, 124.0, 372.0, 240.0]], dtype=np.float32)
        v_scores = np.array([0.88, 0.42], dtype=np.float32)
        v_cls = np.array([7, 2], dtype=np.int64)
        _, _, out_c, out_ids, _ = v_trk.update(v_boxes, v_scores, v_cls, None, orig_shape=(720, 1280))
        assert len(out_ids) == 1 and int(out_c[0]) == 7


def test_tracker_uses_checkpoint_labels_for_vehicle_grouping():
    model = Sparrow.__new__(Sparrow)
    model.names = {i: f"part_{i}" for i in range(8)}
    tracker = model._resolve_tracker(track=True, persist=False, conf=0.4, tracker_buffer=30)
    box = [40, 50, 90, 110]
    for _ in range(2):
        _, _, labels, ids, _ = tracker.update([box] * 3, [0.9, 0.8, 0.7], [2, 5, 7])
        assert labels.tolist() == [2, 5, 7] and len(set(ids)) == 3
    model.names = {0: "truck", 1: "Car"}
    tracker = model._resolve_tracker(track=True, persist=False, conf=0.4, tracker_buffer=30)
    assert tracker.update([box, box], [0.8, 0.9], [0, 1])[2].tolist() == [1]


def test_tracker_coasts_through_empty_frames_then_expires():
    tracker = SparrowTracker(coast_frames=2, track_buffer=3)
    shape = (180, 320)
    mask = RoiMask(40, 50, np.ones((60, 50), bool), (320, 180))
    for _ in range(8):
        tracker.update([[40, 50, 90, 110]], [0.9], [0], [mask], shape)
    for gap in range(1, 5):
        _, _, _, ids, masks = tracker.update([], [], [], [], shape)
        assert ids.tolist() == ([1] if gap <= 2 else [])
        assert len(masks) == len(ids)
        if masks:
            np.testing.assert_array_equal(masks[0].to_full(), mask.to_full())


def test_tracker_rejects_duplicate_spawns_scale_anomalies_and_border_slivers():
    """Verify 1-pass causal rejection of duplicate child tracks, tiny foreground lamp ornaments, and clipped border slivers."""
    trk = SparrowTracker(high_thresh=0.35, low_thresh=0.13, min_hits=3, coast_frames=4)

    for step in range(8):
        dy = float(step * 2)
        # 1. Real 198px foreground adult walker (#1)
        # 2. Stationary 19x20px streetlamp ornament right beside #1 in the same depth band -> must never spawn
        # 3. Stationary 41x16px top-edge highway/gantry border sliver [633, 0.1, 674, 16.1] -> must never activate
        # 4. Distant 26x52px horizon walker well above #1's head (y=120..172) -> legitimate distant actor (#2)
        boxes_list = [
            [345.0, 367.0 + dy, 443.0, 565.0 + dy],
            [310.0, 401.0, 329.7, 420.6],
            [632.9, 0.1, 674.4, 16.1],
            [610.0 + dy, 120.0, 636.0 + dy, 172.0],
        ]
        scores_list = [0.84, 0.54, 0.49, 0.68]
        cls_list = [0, 0, 0, 0]
        if step >= 3:
            # Slightly larger co-moving duplicate detection overlapping #1 (IoU ~ 0.60, slipped under NMS) -> must not spawn child ID
            boxes_list.append([338.0, 361.0 + dy, 450.0, 571.0 + dy])
            scores_list.append(0.46)
            cls_list.append(0)

        out_b, _, _, out_ids, _ = trk.update(
            np.asarray(boxes_list, dtype=np.float32),
            np.asarray(scores_list, dtype=np.float32),
            np.asarray(cls_list, dtype=np.int64),
            None,
            orig_shape=(720, 1280),
        )
        # Only the foreground walker and the distant horizon walker may ever receive public IDs
        assert len(out_ids) == 2, f"Expected exactly 2 real walkers on step {step}, got IDs={out_ids.tolist()} boxes={out_b.tolist()}"
        assert set(out_ids.tolist()) == {1, 2}


def test_qnn_provider_and_ep_fallback(monkeypatch):
    """Verify QNN provider selection and safe fallback to CPUExecutionProvider when EP init fails."""
    ort = pytest.importorskip("onnxruntime")

    monkeypatch.setattr(ort, "get_available_providers", lambda: ["QNNExecutionProvider", "CPUExecutionProvider"])
    provs = select_ort_providers("cpu", "qnn")
    assert any((p == "QNNExecutionProvider" or (isinstance(p, tuple) and p[0] == "QNNExecutionProvider")) for p in provs)
    assert provs[-1] == "CPUExecutionProvider"

    # Build tiny valid ONNX model in memory and verify fallback when first InferenceSession attempt raises
    pytest.importorskip("onnx")
    sp = Sparrow("sparrow", pretrained=False, num_classes=2, task="detect", device="cpu", quiet=True)
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        m_p = sp.export(format="onnx", output=Path(td) / "ep.onnx", imgsz=64, simplify=False)
        real_sess = ort.InferenceSession
        calls: list[list] = []

        def _flaky_sess(src, sess_options=None, providers=None, **kw):
            calls.append(list(providers or []))
            if len(calls) == 1 and providers != ["CPUExecutionProvider"]:
                raise RuntimeError("Simulated missing NPU driver")
            return real_sess(src, sess_options=sess_options, providers=["CPUExecutionProvider"], **kw)

        monkeypatch.setattr(ort, "InferenceSession", _flaky_sess)
        with pytest.warns(RuntimeWarning, match="Simulated missing NPU driver"):
            eng = OnnxInferenceBackend(m_p, device_type="cpu", backend="qnn", imgsz=64)
        assert "Simulated missing NPU driver" in eng.fallback_reason
        assert len(calls) == 2
        assert eng.active_tier == "onnxruntime (CPUExecutionProvider)"


def test_multi_shape_cpu_engine_and_rect_onnx_export(tmp_path: Path):
    """Verify rectangular CPU-AVX2 engine caching across sizes, detection-only skip, and rect ONNX export."""
    import importlib.util
    import shutil
    from sparrow.backends import detect_cpu_isa

    assert align_imgsz((360, 640)) == (384, 640)

    sp = Sparrow("sparrow", pretrained=False, num_classes=3, task="segment", device="cpu", quiet=True)
    bgr = np.full((360, 640, 3), 90, dtype=np.uint8)
    bgr[80:260, 100:300] = (50, 210, 140)

    for sz in (640, 416, 320):
        r_seg = sp.predict(bgr, imgsz=sz, rect=True, bgr=True, masks=True, conf=0.05, quiet=True)[0]
        r_det = sp.predict(bgr, imgsz=sz, rect=True, bgr=True, masks=False, conf=0.05, quiet=True)[0]
        assert r_seg.orig_shape == (360, 640)
        assert r_det.orig_shape == (360, 640) and r_det.masks is None

    isa = detect_cpu_isa()
    has_gxx = bool(shutil.which("g++") or shutil.which("clang++"))
    if isa.get("avx2") and has_gxx:
        assert {(384, 640), (256, 416), (192, 320)}.issubset(set(sp.engine._cpu_float_engines.keys()))
        assert sp.benchmark(imgsz=(192, 320), warmup=1, runs=2)["p50_ms"] > 0.0

    ort = pytest.importorskip("onnxruntime")
    pytest.importorskip("onnx")

    rect_seg = sp.export(format="onnx", output=tmp_path / "rect_seg.onnx", imgsz=320, rect=True, simplify=False)
    sess_seg = ort.InferenceSession(str(rect_seg), providers=["CPUExecutionProvider"])
    assert list(sess_seg.get_inputs()[0].shape) == [1, 3, 192, 320]
    assert len(sess_seg.get_outputs()) == 3

    sp_rect_seg = Sparrow(rect_seg, device="cpu", quiet=True)
    assert sp_rect_seg.engine._static_hw == (192, 320)
    bench = sp_rect_seg.benchmark(runs=1, warmup=0)
    assert bench["input_hw"] == [192, 320] and bench["p95_ms"] == bench["p50_ms"]
    with pytest.raises(ValueError, match="Fixed input"):
        sp_rect_seg.benchmark(imgsz=640, runs=1)
    assert sp_rect_seg.predict(bgr, bgr=True, conf=0.05, quiet=True)[0].orig_shape == (360, 640)
    assert sp_rect_seg.predict(Image.fromarray(bgr[:, :, ::-1]), conf=0.05, quiet=True)[0].orig_shape == (360, 640)

    standalone_py = Path(__file__).resolve().parent.parent / "examples" / "onnx_standalone.py"
    spec = importlib.util.spec_from_file_location("onnx_standalone_rect", standalone_py)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    runner = mod.StandaloneSparrowOnnx(rect_seg, device="cpu")
    assert (runner.in_h, runner.in_w) == (192, 320)
    assert runner(Image.fromarray(bgr[:, :, ::-1]), conf=0.05)["orig_shape"] == (360, 640)

    rect_det = sp.export(
        format="onnx", output=tmp_path / "rect_det.onnx", imgsz=320, rect=True, masks=False, simplify=False
    )
    sess_det = ort.InferenceSession(str(rect_det), providers=["CPUExecutionProvider"])
    assert list(sess_det.get_inputs()[0].shape) == [1, 3, 192, 320]
    assert [o.name for o in sess_det.get_outputs()] == ["detections"]

    sp_rect_det = Sparrow(rect_det, device="cpu", quiet=True)
    assert sp_rect_det.task == "detect"
    assert sp_rect_det.engine._static_hw == (192, 320)
    res_det = sp_rect_det.predict(bgr, bgr=True, conf=0.05, quiet=True)[0]
    assert res_det.orig_shape == (360, 640) and res_det.masks is None


def test_zero_copy_u8_dwpw_and_dynamic_int8_engine():
    """Verify zero-copy u8 Stem0 parity, coalesced <35 MB arena, and zero-calibration W8A8 Dynamic-INT8."""
    import shutil
    from sparrow.backends import detect_cpu_isa

    isa = detect_cpu_isa()
    has_cxx = bool(shutil.which("g++") or shutil.which("clang++"))
    if not (has_cxx and (isa.get("avx2") or isa.get("arm64"))):
        pytest.skip("Native C++17 CPU compiler or SIMD ISA unavailable.")

    repo_root = Path(__file__).resolve().parent.parent
    weights_p = repo_root / "weights" / "sparrow.pt"
    street_p = repo_root / "demo" / "examples" / "street_scene.jpg"
    skate_p = repo_root / "demo" / "examples" / "skatepark_action.jpg"
    if weights_p.is_file() and street_p.is_file() and skate_p.is_file():
        sp_fp32 = Sparrow(weights_p, device="cpu", backend="auto", quiet=True)
        sp_i8 = Sparrow(weights_p, device="cpu", backend="cpu-int8", quiet=True)
    else:
        sp_fp32 = Sparrow("sparrow", pretrained=False, num_classes=3, task="segment", device="cpu", backend="auto", quiet=True)
        sp_i8 = Sparrow("sparrow", pretrained=False, num_classes=3, task="segment", device="cpu", backend="cpu-int8", quiet=True)

    # 1. Exact zero-copy uint8 canvas vs float32 NCHW parity + coalesced arena size
    eng_fp32 = sp_fp32.engine._get_cpu_float_engine((640, 640))
    assert eng_fp32 is not None
    assert eng_fp32.arena_bytes < 35 * 1024 * 1024, f"Expected <35 MB arena, got {eng_fp32.arena_bytes}"

    if street_p.is_file() and skate_p.is_file() and weights_p.is_file():
        bgr = np.array(Image.open(street_p).convert("RGB"))[:, :, ::-1].copy()
    else:
        bgr = np.full((360, 640, 3), 110, dtype=np.uint8)
        bgr[80:260, 140:340] = (40, 200, 120)

    oh, ow = bgr.shape[:2]
    dh, dw, sx, sy, left, top, nw, nh = compute_letterbox_shape(oh, ow, 640, rect=False)
    canvas_bgr = np.full((dh, dw, 3), 114, dtype=np.uint8)
    resized = np.array(Image.fromarray(bgr).resize((nw, nh), Image.BILINEAR), dtype=np.uint8)
    canvas_bgr[top : top + nh, left : left + nw] = resized
    x_nchw = np.ascontiguousarray(canvas_bgr[:, :, ::-1].astype(np.float32) * (1.0 / 255.0)).transpose(2, 0, 1)[None]

    dets_f32, masks_f32 = eng_fp32(
        x_nchw, confidence=0.25, decode_masks=True, transform=(sx, sy, float(left), float(top)), original_size=(ow, oh)
    )
    dets_u8, masks_u8 = eng_fp32.infer_u8_canvas(
        canvas_bgr, is_bgr=True, confidence=0.25, decode_masks=True, transform=(sx, sy, float(left), float(top)), original_size=(ow, oh)
    )
    assert len(dets_f32) == len(dets_u8)
    if len(dets_f32) > 0:
        assert float(np.max(np.abs(dets_f32[:, :4] - dets_u8[:, :4]))) < 0.05
        assert float(np.max(np.abs(dets_f32[:, 4] - dets_u8[:, 4]))) < 1e-4
        assert np.array_equal(dets_f32[:, 5], dets_u8[:, 5])
        d_f = Masks(masks_f32, (oh, ow)).data
        d_u = Masks(masks_u8, (oh, ow)).data
        inter = np.logical_and(d_f, d_u).sum()
        union = np.logical_or(d_f, d_u).sum()
        assert (inter / max(1, union)) > 0.999

    # 2. Multi-shape zero-calibration Dynamic INT8 engine + quality parity
    res_rect_i8 = sp_i8.predict(np.zeros((360, 640, 3), dtype=np.uint8), imgsz=640, rect=True, bgr=True, conf=0.25, quiet=True)[0]
    assert res_rect_i8.orig_shape == (360, 640)
    assert (384, 640) in sp_i8.engine._cpu_dyn_int8_engines
    assert "Dynamic-INT8" in sp_i8.engine.active_tier

    if weights_p.is_file() and street_p.is_file() and skate_p.is_file():
        eng_i8 = sp_i8.engine._get_cpu_float_engine((640, 640))
        assert eng_i8 is not None
        assert eng_i8.blob_bytes < eng_fp32.blob_bytes
        for img_p in (street_p, skate_p):
            r_fp = sp_fp32.predict(img_p, imgsz=640, conf=0.48, quiet=True)[0]
            r_i8 = sp_i8.predict(img_p, imgsz=640, conf=0.25, quiet=True)[0]
            assert len(r_fp) > 0 and len(r_i8) > 0
            b_fp = r_fp.boxes.xyxy
            l_fp = r_fp.boxes.cls
            b_i8 = r_i8.boxes.xyxy
            l_i8 = r_i8.boxes.cls
            assert set(l_fp.tolist()).issubset(set(l_i8.tolist()))
            m_fp = r_fp.masks.data
            m_i8 = r_i8.masks.data
            box_ious: list[float] = []
            mask_ious: list[float] = []
            for j, cls_j in enumerate(l_fp):
                # Match against same-class candidates first; fall back to class-agnostic box match if a vehicle/object sits on a car/truck class tie
                cands = np.where(l_i8 == cls_j)[0]
                if len(cands) == 0:
                    cands = np.arange(len(l_i8))
                ix1 = np.maximum(b_fp[j, 0], b_i8[cands, 0])
                iy1 = np.maximum(b_fp[j, 1], b_i8[cands, 1])
                ix2 = np.minimum(b_fp[j, 2], b_i8[cands, 2])
                iy2 = np.minimum(b_fp[j, 3], b_i8[cands, 3])
                inter_a = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
                a_fp = max(1e-6, (b_fp[j, 2] - b_fp[j, 0]) * (b_fp[j, 3] - b_fp[j, 1]))
                a_i8 = (b_i8[cands, 2] - b_i8[cands, 0]) * (b_i8[cands, 3] - b_i8[cands, 1])
                ious = inter_a / np.maximum(1e-6, a_fp + a_i8 - inter_a)
                if float(np.max(ious)) < 0.50 and len(b_i8) > 0:
                    # Check class-agnostic geometric counterpart (e.g. semi-trailer `truck 0.51` vs `car 0.50`)
                    all_ix1 = np.maximum(b_fp[j, 0], b_i8[:, 0])
                    all_iy1 = np.maximum(b_fp[j, 1], b_i8[:, 1])
                    all_ix2 = np.minimum(b_fp[j, 2], b_i8[:, 2])
                    all_iy2 = np.minimum(b_fp[j, 3], b_i8[:, 3])
                    all_inter = np.maximum(0.0, all_ix2 - all_ix1) * np.maximum(0.0, all_iy2 - all_iy1)
                    all_a_i8 = (b_i8[:, 2] - b_i8[:, 0]) * (b_i8[:, 3] - b_i8[:, 1])
                    ious = all_inter / np.maximum(1e-6, a_fp + all_a_i8 - all_inter)
                    best_k = int(np.argmax(ious))
                else:
                    best_k = int(cands[int(np.argmax(ious))])
                box_ious.append(float(np.max(ious)))
                mi = np.logical_and(m_fp[j], m_i8[best_k]).sum()
                mu = np.logical_or(m_fp[j], m_i8[best_k]).sum()
                mask_ious.append(float(mi) / max(1.0, float(mu)))
            assert float(np.median(box_ious)) >= 0.98 and float(np.mean(box_ious)) >= 0.90, (
                f"{img_p.name} box IoU parity too low: median={np.median(box_ious):.4f}, mean={np.mean(box_ious):.4f}"
            )
            assert float(np.median(mask_ious)) >= 0.95 and float(np.mean(mask_ious)) >= 0.88, (
                f"{img_p.name} mask IoU parity too low: median={np.median(mask_ious):.4f}, mean={np.mean(mask_ious):.4f}"
            )

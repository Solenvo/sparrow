"""Comprehensive tests for ecosystem compatibility, Roboflow, Zone/Line counting, SAHI slicing, HTTP serve, and NPU ONNX."""

from __future__ import annotations

import io
import json
from pathlib import Path
import sys
import threading
import types
from unittest.mock import Mock
import urllib.request

import numpy as np
import onnx
from PIL import Image
import pytest

from sparrow import LineCounter, PolygonZone, Sparrow
from sparrow.evaluator import infer_pil_advanced
from sparrow.integrations import create_sahi_detection_model, parse_roboflow_spec
from sparrow.masks import RoiMask
from sparrow.results import Boxes, Masks, PredictionResult, filter_raw_detections
from sparrow.server import make_stdlib_http_server


def _synthetic_prediction(h: int = 200, w: int = 300) -> PredictionResult:
    orig_rgb = np.full((h, w, 3), 180, dtype=np.uint8)
    orig_rgb[40:120, 50:130] = [220, 60, 40]
    orig_rgb[60:150, 170:250] = [40, 110, 230]

    xyxy = np.array(
        [
            [50.0, 40.0, 130.0, 120.0],
            [170.0, 60.0, 250.0, 150.0],
            [55.0, 45.0, 128.0, 118.0],
        ],
        dtype=np.float32,
    )
    conf = np.array([0.91, 0.78, 0.42], dtype=np.float32)
    cls = np.array([0, 2, 0], dtype=np.int64)
    ids = np.array([10, 20, 30], dtype=np.int64)

    rois = [
        RoiMask(50, 40, np.ones((80, 80), dtype=bool), (w, h)),
        RoiMask(170, 60, np.ones((90, 80), dtype=bool), (w, h)),
        RoiMask(55, 45, np.ones((73, 73), dtype=bool), (w, h)),
    ]
    names = {0: "person", 1: "bicycle", 2: "car"}
    return PredictionResult(
        boxes=Boxes(xyxy=xyxy, conf=conf, cls=cls, orig_shape=(h, w), id=ids),
        masks=Masks(rois, (h, w)),
        names=names,
        orig_shape=(h, w),
        path="sample.jpg",
        orig_img=Image.fromarray(orig_rgb),
        speed={"preprocess_ms": 0.5, "inference_ms": 2.0, "postprocess_ms": 0.3, "total_ms": 2.8, "backend": "test"},
    )


def test_sahi_tile_offset_applied_once() -> None:
    pytest.importorskip("sahi")
    result = _synthetic_prediction()
    model = Mock(spec=Sparrow, names=result.names)
    model.predict.return_value = [result]
    for masks in (True, False):
        if not masks:
            result.masks = None
        adapter = create_sahi_detection_model(model, masks=masks)
        adapter.perform_inference(np.asarray(result.orig_img))
        adapter.convert_original_predictions(shift_amount=[101, 37], full_shape=[280, 480])
        first = adapter.object_prediction_list[0].get_shifted_object_prediction()
        assert first.bbox.to_xyxy() == [151, 77, 231, 157]
        if masks:
            expected = np.zeros((280, 480), dtype=bool)
            expected[77:157, 151:231] = True
            np.testing.assert_array_equal(first.mask.bool_mask, expected)
        else:
            assert first.mask is None


def test_yolo_ergonomics_crops_anonymize_and_hub_exports(tmp_path: Path) -> None:
    res = _synthetic_prediction()

    # 1. Boxes.data ([N, 7] when track IDs present, [N, 6] without)
    assert res.boxes.data.shape == (3, 7)
    assert float(res.boxes.data[0, 4]) == pytest.approx(10.0)
    boxes_no_id = Boxes(res.boxes.xyxy, res.boxes.conf, res.boxes.cls, res.orig_shape)
    assert boxes_no_id.data.shape == (3, 6)

    # 2. Indexing, slicing, boolean masks & iteration
    single = res[0]
    assert len(single) == 1 and int(single.boxes.id[0]) == 10
    high_conf = res[res.boxes.conf > 0.50]
    assert len(high_conf) == 2
    assert len(list(res)) == 3

    # 3. classes= & agnostic_nms= filtering
    raw_b = np.array([[10.0, 10.0, 90.0, 90.0], [12.0, 12.0, 88.0, 88.0], [140.0, 20.0, 200.0, 90.0]], dtype=np.float32)
    raw_s = np.array([0.90, 0.85, 0.75], dtype=np.float32)
    raw_l = np.array([0, 2, 1], dtype=np.int64)
    b_c, _, _, _ = filter_raw_detections(raw_b, raw_s, raw_l, None, allowed_classes={0, 2}, agnostic_nms=False, iou=0.50)
    assert len(b_c) == 2
    b_a, _, l_a, _ = filter_raw_detections(raw_b, raw_s, raw_l, None, allowed_classes={0, 2}, agnostic_nms=True, iou=0.50)
    assert len(b_a) == 1 and int(l_a[0]) == 0

    # 4. CSV, DataFrame, Label Studio & CVAT XML
    csv_text = res.to_csv()
    assert "class,name,confidence" in csv_text and "person" in csv_text and "car" in csv_text
    try:
        import pandas  # noqa: F401

        df = res.to_df()
        assert len(df) == 3
    except ImportError:
        pass

    ls = res.to_label_studio()
    assert isinstance(ls, dict) and len(ls["result"]) >= 3
    cvat = res.to_cvat_xml()
    assert "<image " in cvat and 'label="person"' in cvat and "<polygon " in cvat

    # 5. RGBA mask cutouts & save_dir crops
    crop_dir = tmp_path / "crops"
    cutouts = res.crops(mask_cutout=True, pad=4, save_dir=crop_dir)
    assert len(cutouts) == 3
    assert cutouts[0]["image"].mode == "RGBA"
    alpha_arr = np.asarray(cutouts[0]["image"])[:, :, 3]
    assert int(alpha_arr[0, 0]) == 0 and int(alpha_arr[alpha_arr.shape[0] // 2, alpha_arr.shape[1] // 2]) == 255
    assert any(crop_dir.rglob("*.png"))

    # 6. Mask-guided anonymization (blur & pixelate)
    # Put high-frequency checkerboard inside first ROI so blur measurably alters it
    checker = np.asarray(res.orig_img).copy()
    yy, xx = np.indices((80, 80))
    checker[40:120, 50:130] = np.where(((yy + xx) % 2 == 0)[..., None], 250, 10).astype(np.uint8)
    res.orig_img = Image.fromarray(checker)
    res._orig_bgr = None
    blurred = np.asarray(res.anonymize(mode="blur"))
    assert not np.array_equal(blurred[45:115, 55:125], checker[45:115, 55:125])
    assert np.array_equal(blurred[0:20, 0:20], checker[0:20, 0:20])
    pix = np.asarray(res.anonymize(mode="pixelate"))
    assert not np.array_equal(pix[45:115, 55:125], checker[45:115, 55:125])


@pytest.mark.parametrize("dense", [False, True])
def test_fiftyone_pixel_alignment(monkeypatch, dense):
    labels = types.SimpleNamespace(Detection=types.SimpleNamespace, Detections=types.SimpleNamespace)
    core = types.SimpleNamespace(labels=labels)
    monkeypatch.setitem(sys.modules, "fiftyone", types.SimpleNamespace(core=core))
    monkeypatch.setitem(sys.modules, "fiftyone.core", core)
    monkeypatch.setitem(sys.modules, "fiftyone.core.labels", labels)

    h, w = 61, 100
    boxes = Boxes(
        [[8.9, 7.8, 24.2, 20.1], [4.8, 3.9, 31.7, 24.5], [90, 51, 100, 61]],
        [0.9, 0.8, 0.7], [0, 0, 0], (h, w), id=[10, 20, 30],
    )
    expected = np.zeros((3, h, w), dtype=bool)
    expected[0, 6:23, 3:29] = True  # 29 / 100 * 100 rounds just below 29
    expected[0, 10:17, 7:21] = False
    expected[1, 5, 6] = expected[1, 23, 28] = True
    crops = [
        RoiMask(-2, -1, np.pad(expected[0, :30, :36], ((1, 0), (2, 0))), (w, h)),
        RoiMask(2, 2, expected[1, 2:30, 2:37], (w, h)),
        RoiMask(90, 51, np.zeros((15, 15), dtype=bool), (w, h)),
    ]
    masks = Masks(expected if dense else crops, (h, w))
    res = PredictionResult(boxes, masks, {0: "person"}, (h, w))
    dets = res.to_fiftyone().detections
    assert len(dets) == 3
    if not dense:
        assert masks._dense is None
    for i, det in enumerate(dets):
        assert det.label == "person" and det.index == int(boxes.id[i])
        assert det.confidence == pytest.approx(boxes.conf[i])
        # FiftyOne renders a crop by truncating the two endpoints independently.
        x, y, bw, bh = det.bounding_box
        x1, y1, x2, y2 = int(x * w), int(y * h), int((x + bw) * w), int((y + bh) * h)
        assert det.mask.shape == (y2 - y1, x2 - x1)
        frame = np.zeros((h, w), dtype=bool)
        frame[y1:y2, x1:x2] = det.mask
        np.testing.assert_array_equal(frame, expected[i])
    assert dets[0].bounding_box == pytest.approx([3 / w, 6 / h, 26 / w, 17 / h])
    assert dets[1].bounding_box == pytest.approx([4.8 / w, 3.9 / h, 26.9 / w, 20.6 / h])
    res.masks = None
    box_only = res.to_fiftyone().detections[0]
    assert not hasattr(box_only, "mask")
    assert box_only.bounding_box == pytest.approx([8.9 / w, 7.8 / h, 15.3 / w, 12.3 / h])


def test_hubconf_and_huggingface_pretrained_roundtrip(tmp_path: Path) -> None:
    import torch

    m_hub = torch.hub.load(
        str(Path(__file__).resolve().parents[1]), "sparrow_nano",
        source="local", pretrained=False, num_classes=4, device="cpu",
    )
    img = Image.fromarray(np.full((160, 160, 3), 128, dtype=np.uint8))
    r_hub = m_hub.predict(img, imgsz=160, conf=0.01, quiet=True)
    assert len(r_hub) == 1

    hf_dir = tmp_path / "hf_sparrow_nano"
    m_hub.save_pretrained(hf_dir)
    assert (hf_dir / "config.json").is_file()
    assert (hf_dir / "model.safetensors").is_file()
    assert (hf_dir / "README.md").is_file()

    m_reloaded = Sparrow.from_pretrained(hf_dir, device="cpu", quiet=True)
    assert len(m_reloaded.names) == 4
    r_rel = m_reloaded.predict(img, imgsz=160, conf=0.01, quiet=True)
    assert len(r_rel) == 1


def test_roboflow_spec_parsing_and_mocked_sdk(tmp_path: Path) -> None:
    assert parse_roboflow_spec("roboflow://acme/widgets/3") == ("acme", "widgets", 3)
    assert parse_roboflow_spec("acme/widgets/2") == ("acme", "widgets", 2)
    assert parse_roboflow_spec("https://universe.roboflow.com/acme/widgets/dataset/5") == ("acme", "widgets", 5)
    assert parse_roboflow_spec("https://app.roboflow.com/acme/widgets/4") == ("acme", "widgets", 4)

    uploaded_calls: list[dict] = []

    class _FakeDataset:
        def __init__(self, location: str):
            self.location = location

    class _FakeVersion:
        def download(self, model_format: str = "yolov8", location: str | None = None):
            loc = Path(location or (tmp_path / "rf_dl"))
            (loc / "train" / "images").mkdir(parents=True, exist_ok=True)
            (loc / "train" / "labels").mkdir(parents=True, exist_ok=True)
            (loc / "valid" / "images").mkdir(parents=True, exist_ok=True)
            (loc / "valid" / "labels").mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (64, 64), (90, 90, 90)).save(loc / "train" / "images" / "a.jpg")
            (loc / "train" / "labels" / "a.txt").write_text("0 0.5 0.5 0.4 0.4\n", encoding="utf-8")
            Image.new("RGB", (64, 64), (90, 90, 90)).save(loc / "valid" / "images" / "b.jpg")
            (loc / "valid" / "labels" / "b.txt").write_text("0 0.5 0.5 0.4 0.4\n", encoding="utf-8")
            (loc / "data.yaml").write_text(
                "train: train/images\nval: valid/images\nnc: 1\nnames: ['widget']\n",
                encoding="utf-8",
            )
            return _FakeDataset(str(loc))

    class _FakeProject:
        def version(self, ver: int):
            assert ver == 2
            return _FakeVersion()

        def upload(self, **kwargs):
            uploaded_calls.append(kwargs)

    class _FakeWorkspace:
        def project(self, proj: str):
            assert proj == "widgets"
            return _FakeProject()

    class _FakeRoboflow:
        def __init__(self, api_key: str):
            assert api_key == "rf_dummy_key"

        def workspace(self, ws: str):
            assert ws == "acme"
            return _FakeWorkspace()

    fake_rf_mod = types.ModuleType("roboflow")
    fake_rf_mod.Roboflow = _FakeRoboflow  # type: ignore[attr-defined]
    old_rf = sys.modules.get("roboflow")
    sys.modules["roboflow"] = fake_rf_mod
    try:
        yaml_p = Sparrow.download_roboflow(
            "roboflow://acme/widgets/2",
            api_key="rf_dummy_key",
            output_dir=tmp_path / "rf_out",
        )
        assert yaml_p.is_file()

        res = _synthetic_prediction()
        up_info = Sparrow.upload_roboflow(
            res,
            project="acme/widgets",
            api_key="rf_dummy_key",
            split="train",
        )
        assert up_info["uploaded"] == 1
        assert len(uploaded_calls) == 1
        assert uploaded_calls[0]["annotation_path"] is not None
    finally:
        if old_rf is None:
            sys.modules.pop("roboflow", None)
        else:
            sys.modules["roboflow"] = old_rf


def test_polygon_zone_and_line_counter_and_example_script(tmp_path: Path) -> None:
    zone = PolygonZone([(100, 100), (300, 100), (300, 300), (100, 300)], name="Room")
    gate = LineCounter((100, 200), (300, 200), name="Door")

    def _frame_pred(boxes_xyxy: list[list[float]], track_ids: list[int]) -> PredictionResult:
        arr = np.asarray(boxes_xyxy, dtype=np.float32).reshape(-1, 4)
        conf = np.full((len(arr),), 0.9, dtype=np.float32)
        cls = np.zeros((len(arr),), dtype=np.int64)
        ids = np.asarray(track_ids, dtype=np.int64)
        return PredictionResult(
            boxes=Boxes(arr, conf, cls, (400, 400), id=ids),
            masks=None,
            names={0: "person"},
            orig_shape=(400, 400),
            path=None,
            orig_bgr=np.zeros((400, 400, 3), dtype=np.uint8),
            speed={},
        )

    # Frame 1: #1 above gate inside zone (bottom-center 180, 170), #2 below gate inside zone (240, 230), #3 outside x-span (40, 170)
    f1 = _frame_pred([[160, 110, 200, 170], [220, 170, 260, 230], [20, 110, 60, 170]], [1, 2, 3])
    z1_mask = zone.trigger(f1)
    in_1, out_1 = gate.trigger(f1)
    assert int(z1_mask.sum()) == 2 and zone.current_count == 2 and zone.total_unique_count == 2
    assert len(in_1) == 0 and len(out_1) == 0 and gate.in_count == 0 and gate.out_count == 0

    # Frame 2: #1 crosses downward to y=225 (IN), #2 crosses upward to y=175 (OUT), #3 crosses y=200 at x=40 (OUTSIDE segment -> 0 count!)
    f2 = _frame_pred([[160, 165, 200, 225], [220, 115, 260, 175], [20, 165, 60, 225]], [1, 2, 3])
    zone.trigger(f2)
    gate.trigger(f2)
    assert zone.current_count == 2 and zone.dwell_seconds(25.0)[1] == pytest.approx(2.0 / 25.0)
    assert gate.in_count == 1 and gate.out_count == 1 and gate.net_count == 0

    canvas = np.zeros((400, 400, 3), dtype=np.uint8)
    canvas = zone.annotate_bgr(canvas)
    canvas = gate.annotate_bgr(canvas)
    assert int(canvas.sum()) > 0

    # Also test examples/zone_and_line_counting.py end-to-end on a 4-frame MP4 when OpenCV is installed
    cv2 = pytest.importorskip("cv2")
    vid_path = tmp_path / "mini.mp4"
    vw = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (320, 240))
    for i in range(4):
        frm = np.full((240, 320, 3), 120, dtype=np.uint8)
        cv2.rectangle(frm, (80 + i * 10, 60), (140 + i * 10, 180), (30, 200, 50), -1)
        vw.write(frm)
    vw.release()

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
    import zone_and_line_counting as zlc

    out_vid = tmp_path / "counted.mp4"
    out_csv = tmp_path / "counts.csv"
    summary = zlc.run_counting(
        str(vid_path),
        model_name="sparrow-nano",
        pretrained=False,
        zone_pts=[(40, 40), (280, 40), (280, 200), (40, 200)],
        line_pts=[(40, 120), (280, 120)],
        conf=0.01,
        imgsz=160,
        output_path=out_vid,
        csv_path=out_csv,
    )
    assert summary["frames_processed"] == 4
    assert out_vid.is_file() and out_csv.is_file()


def test_sliced_inference_and_border_ios_merge() -> None:
    # 1. Verify IoS >= 0.75 border-fragment merge suppresses truncated slice fragment
    class _DummySlicedEngine:
        _static_hw = None

        def __init__(self) -> None:
            self.calls = 0

        def infer_single_letterboxed(self, x_1chw, tfm, orig_wh, **kw):
            self.calls += 1
            if self.calls == 1:
                # Global pass: full box [100, 100, 220, 200]
                return (
                    np.array([[100.0, 100.0, 220.0, 200.0]], dtype=np.float32),
                    np.array([0.88], dtype=np.float32),
                    np.array([0], dtype=np.int64),
                    [RoiMask(100, 100, np.ones((100, 120), dtype=bool), orig_wh)],
                )
            if self.calls == 2:
                # First tile (x0=0, y0=0): truncated half-box [100, 100, 160, 200] (IoU=0.50 < 0.60, IoS=1.0 >= 0.75!)
                return (
                    np.array([[100.0, 100.0, 160.0, 200.0]], dtype=np.float32),
                    np.array([0.75], dtype=np.float32),
                    np.array([0], dtype=np.int64),
                    [RoiMask(100, 100, np.ones((100, 60), dtype=bool), orig_wh)],
                )
            return (
                np.zeros((0, 4), dtype=np.float32),
                np.zeros((0,), dtype=np.float32),
                np.zeros((0,), dtype=np.int64),
                [],
            )

    dummy_img = Image.new("RGB", (480, 360), (114, 114, 114))
    b_m, s_m, l_m, m_m = infer_pil_advanced(
        _DummySlicedEngine(),  # type: ignore[arg-type]
        dummy_img,
        imgsz=160,
        conf=0.25,
        iou=0.60,
        mode="sliced",
        slice_size=224,
        overlap=0.25,
        want_masks=True,
    )
    assert len(b_m) == 1 and len(m_m) == 1
    assert np.allclose(b_m[0], [100.0, 100.0, 220.0, 200.0])

    # 2. End-to-end mode="sliced" preserving shifted RoiMask on a multi-tile image
    sp = Sparrow("sparrow-nano", pretrained=False, num_classes=3, device="cpu", quiet=True)
    big_pil = Image.fromarray(np.random.default_rng(7).integers(0, 255, size=(360, 480, 3), dtype=np.uint8))
    res = sp.predict(big_pil, mode="sliced", slice_size=224, overlap=0.25, imgsz=160, conf=0.001, quiet=True)[0]
    assert res.orig_shape == (360, 480)
    if res.masks is not None and len(res.masks) > 0:
        assert res.masks.orig_shape == (360, 480)


def test_stdlib_http_server_endpoints_and_multipart() -> None:
    sp = Sparrow("sparrow-nano", pretrained=False, num_classes=2, device="cpu", quiet=True)
    try:
        httpd = make_stdlib_http_server(sp, host="127.0.0.1", port=0)
    except PermissionError as exc:
        pytest.skip(f"Loopback sockets blocked by sandbox environment: {exc}")
    port = httpd.server_address[1]
    th = threading.Thread(target=httpd.serve_forever, daemon=True)
    th.start()
    try:
        base_url = f"http://127.0.0.1:{port}"
        with urllib.request.urlopen(f"{base_url}/health", timeout=10) as resp:
            health = json.loads(resp.read().decode("utf-8"))
            assert health["status"] == "ok"

        buf = io.BytesIO()
        Image.fromarray(np.full((128, 128, 3), 140, dtype=np.uint8)).save(buf, format="JPEG")
        jpg_bytes = buf.getvalue()

        # Raw binary POST -> JSON
        req_json = urllib.request.Request(
            f"{base_url}/predict?conf=0.001",
            data=jpg_bytes,
            headers={"Content-Type": "image/jpeg"},
            method="POST",
        )
        with urllib.request.urlopen(req_json, timeout=15) as resp:
            pred_json = json.loads(resp.read().decode("utf-8"))
            assert "detections" in pred_json

        # Multipart/form-data POST (Python 3.13+ stdlib parser) with anonymize=blur -> JPEG
        boundary = "----SparrowTestBoundary99"
        mp_body = (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="file"; filename="test.jpg"\r\n'
            f"Content-Type: image/jpeg\r\n\r\n"
        ).encode("latin-1") + jpg_bytes + f"\r\n--{boundary}--\r\n".encode("latin-1")

        req_mp = urllib.request.Request(
            f"{base_url}/predict?conf=0.001&render=true&anonymize=blur",
            data=mp_body,
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
            method="POST",
        )
        with urllib.request.urlopen(req_mp, timeout=15) as resp:
            assert resp.headers.get("Content-Type") == "image/jpeg"
            out_im = Image.open(io.BytesIO(resp.read()))
            assert out_im.size == (128, 128)
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_pure_conv_npu_onnx_export_and_standalone_runtime(tmp_path: Path) -> None:
    sp = Sparrow("sparrow-nano", pretrained=False, num_classes=4, device="cpu", quiet=True)
    npu_onnx = sp.export(format="onnx-npu", output=tmp_path / "nano_npu.onnx", imgsz=160, simplify=False)
    assert npu_onnx.is_file()

    # Verify ZERO GridSample, TopK, NonMaxSuppression, or ScatterND nodes in NPU graph
    model_proto = onnx.load(str(npu_onnx))
    op_types = {node.op_type for node in model_proto.graph.node}
    forbidden_ops = {"GridSample", "TopK", "NonMaxSuppression", "ScatterND"}
    assert op_types.isdisjoint(forbidden_ops), f"Found forbidden NPU ops: {op_types & forbidden_ops}"
    # Older Android runtimes count implicit padding in partial attention windows.
    for node in model_proto.graph.node:
        if node.op_type == "AveragePool":
            attrs = {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}
            if attrs.get("ceil_mode") and not any(attrs.get("pads", [])):
                assert not attrs.get("count_include_pad")

    img = Image.fromarray(np.random.default_rng(19).integers(0, 255, size=(160, 160, 3), dtype=np.uint8))

    # 1. Load & run via unified Sparrow(...) SDK
    sp_npu = Sparrow(npu_onnx, device="cpu", quiet=True)
    res_sdk = sp_npu.predict(img, imgsz=160, conf=0.001, quiet=True)[0]
    assert res_sdk.orig_shape == (160, 160)

    # 2. Load & run via zero-PyTorch StandaloneSparrowOnnx (both default max_det=100 and explicit max_det=300)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
    import onnx_standalone

    runner = onnx_standalone.StandaloneSparrowOnnx(npu_onnx, device="cpu")
    dets_standalone = runner(img, conf=0.001)
    assert len(dets_standalone["boxes"]) == len(res_sdk)
    res_sdk_300 = sp_npu.predict(img, imgsz=160, conf=0.001, max_det=300, quiet=True)[0]
    dets_standalone_300 = runner(img, conf=0.001, max_det=300)
    assert len(dets_standalone_300["boxes"]) == len(res_sdk_300)

"""Prediction contracts shared by custom checkpoints, photos and video."""

import io
import json
import threading

import numpy as np
from PIL import Image
import pytest
import torch

from sparrow import Sparrow, cli
from sparrow.cpu_int8_engine import SparrowCpuDynamicInt8Engine, SparrowCpuFloatEngine, find_native_cxx
from sparrow.next_fast_infer import FovealWavefrontRunner
from sparrow.next_model import NextConfig, SparrowNext
from sparrow.onnx_hyper_export import SparrowHyperOnnxModel
from sparrow.onnx_runtime import nms_and_decode_onnx_numpy
from sparrow.video import FastFramePreprocessor, compute_letterbox_shape


@pytest.mark.skipif(not torch.cuda.is_available() or torch.version.hip is not None, reason="NVIDIA GPU required")
def test_cuda_image_kernels_match_pillow_and_grid_sample():
    pytest.importorskip("triton")
    if torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("CUDA resize requires compute capability 8 or later")
    from sparrow._cuda_image import prepare_rgb, sample_crops
    from sparrow.data import image_tensor, letterbox
    from sparrow.masks import _torch_crops

    rng = np.random.default_rng(42)
    for hw in [(185, 301), (31, 17), (96, 128), (1, 1), (64, 97), (1, 3072)]:
        photo = Image.fromarray(rng.integers(0, 256, (*hw, 3), dtype=np.uint8))
        canvas, expected = letterbox(photo, (96, 128))
        actual, transform = prepare_rgb(photo, (96, 128), torch.device("cuda"))
        np.testing.assert_array_equal(transform, expected)
        assert torch.equal(actual[0].cpu(), image_tensor(canvas))

    logits = torch.from_numpy(rng.standard_normal((3, 1, 24, 32), dtype=np.float32)).cuda()
    specs = [(0, 0, 47, 21, 0, 987), (4, 3, 3, 3, 987, 996), (1, 0, 0, 0, 996, 996)]
    axis = torch.linspace(-1.1, 1.1, 47, device="cuda")
    a = torch.empty(996, dtype=torch.uint8, device="cuda")
    b = torch.empty_like(a)
    s = torch.zeros(3, 3, device="cuda")
    t = torch.zeros_like(s)
    _torch_crops(logits, specs, axis, axis, a, -0.12, s)
    sample_crops(logits, specs, axis, axis, b, -0.12, t)
    assert torch.equal(a, b)
    torch.testing.assert_close(s, t)


@pytest.mark.skipif(not torch.cuda.is_available() or torch.version.hip is not None, reason="NVIDIA GPU required")
@torch.inference_mode()
def test_cuda_refinement_ties_keep_lowest_anchor_indices(monkeypatch):
    pytest.importorskip("triton")
    from sparrow.cuda_turbo_v6 import load_cuda_turbo_v6

    if load_cuda_turbo_v6() is None:
        pytest.skip("CUDA Turbo extension unavailable")
    engine = Sparrow("sparrow", pretrained=False, device="cuda", quiet=True).engine
    runner = engine._get_turbo_runner(1, 640)
    assert runner is not None
    tail = runner.model.tail8w
    run = tail.run_vernier_solver_fused
    levels = runner.model.flat_hws
    # Split ties across warps and tiles. Higher scores near the end must
    # still displace lower indices. The final level fits in its entirety.
    scores = torch.zeros((1, sum(levels)), dtype=torch.float16, device="cuda")
    scores[:, 500::23] = 1
    scores[:, 3::7] = -8
    selected = []
    offset = 0
    for level, budget in zip(scores[0].split(levels), tail.v.budgets):
        selected.append(level.argsort(descending=True, stable=True)[:budget] + offset)
        offset += level.numel()
    expected = torch.cat(selected).sort().values

    def inject_scores(pv, geo, boxes, logits, coefs, amax, *args):
        amax.copy_(scores)
        run(pv, geo, boxes, logits, coefs, amax, *args)

    monkeypatch.setattr(tail, "run_vernier_solver_fused", inject_scores)
    for _ in range(4):
        runner.model(runner.static_in)
        queue = tail._idx_i32_buf
        assert torch.equal(queue[1:].sort().values, expected)
        active = scores[0, queue[1:].long()] >= runner.model.min_logit_gate
        assert torch.equal(active, torch.arange(len(expected), device="cuda") < queue[0])


@pytest.fixture(scope="module")
def late_scoring_model():
    """A one-class head with an initial logit of -4 and a final logit of +2."""
    config = NextConfig(
        num_classes=1, vernier_align=48, vernier_passes=2, box_proto_coef=64,
        gs_bleed=True, dual_silu_coef=True, detach_aux_proto=True, const_proto=True,
        sign_split_dcls=False,
    )
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(333)
        model = SparrowNext(config).eval()
        for layer in model.head.cls_preds:
            layer.weight.zero_()
            layer.bias.fill_(-4)
        for stage in model.head.vernier_align:
            stage.aux_out.weight.zero_()
            stage.aux_out.bias.zero_()
        model.head.box_proto_solver.cls_out.weight.zero_()
        model.head.box_proto_solver.cls_out.bias.fill_(6)
        return model.deploy(default_size=640).eval()


@pytest.mark.parametrize("engine_cls", [SparrowCpuFloatEngine, SparrowCpuDynamicInt8Engine])
def test_cpu_scores_after_refinement_with_or_without_masks(late_scoring_model, engine_cls):
    if not find_native_cxx():
        pytest.skip("No native C++17 compiler")
    engine = engine_cls(late_scoring_model, n_threads=2, in_hw=(128, 128))
    canvas = np.zeros((128, 128, 3), dtype=np.uint8)
    options = dict(confidence=0.65, original_size=(128, 128))
    det, masks = engine.infer_u8_canvas(canvas, decode_masks=True, **options)
    assert len(det) == len(masks) > 0
    np.testing.assert_allclose(det[:, 4], 1 / (1 + np.exp(-2)), atol=1e-5)
    boxes, empty = engine.infer_u8_canvas(canvas, decode_masks=False, **options)
    np.testing.assert_array_equal(boxes, det)
    assert not empty
    floats, _ = engine(np.zeros((1, 3, 128, 128), np.float32), decode_masks=False, **options)
    np.testing.assert_allclose(floats, det, atol=1e-5)
    assert not len(engine.infer_u8_canvas(canvas, confidence=0.95)[0])


def test_one_class_wavefront_at_low_and_high_confidence(late_scoring_model):
    runner = FovealWavefrontRunner(late_scoring_model)
    frame = torch.zeros((1, 3, 640, 640))
    for confidence in (0.01, 0.65):
        boxes, _ = runner(frame, confidence=confidence, decode_masks=False)
        assert len(boxes) > 0
        np.testing.assert_allclose(boxes[:, 4], 1 / (1 + np.exp(-2)), atol=1e-5)


@torch.inference_mode()
def test_onnx_box_only_export_preserves_refined_logits(late_scoring_model):
    images = torch.zeros((1, 3, 128, 128))
    with_masks = SparrowHyperOnnxModel(late_scoring_model, size=128, include_masks=True).eval()
    boxes_only = SparrowHyperOnnxModel(late_scoring_model, size=128, include_masks=False).eval()
    detections, _, _ = with_masks(images)
    assert detections[..., 4].max().item() == pytest.approx(1 / (1 + np.exp(-2)))
    torch.testing.assert_close(boxes_only(images), detections)


def test_onnx_best_label_for_prediction_but_multilabel_for_evaluation():
    # One anchor has two possible labels. A nearby, distinct box of the
    # other class should survive even with almost complete overlap.
    dets = np.array([[
        [5, 5, 27, 27, 0.6, 1],
        [5, 5, 27, 27, 0.9, 0],
        [5, 5, 27, 27.1, 0.5, 1],
    ]], dtype=np.float32)

    def decode(conf):
        return nms_and_decode_onnx_numpy(
            dets, None, None, (1, 1, 0, 0), (32, 32), imgsz=32,
            conf_thres=conf, want_masks=False,
        )

    boxes, scores, labels, _ = decode(0.25)
    np.testing.assert_allclose(scores, [0.9, 0.5])
    np.testing.assert_allclose(boxes[:, 3], [27, 27.1])
    assert labels.tolist() == [0, 1]
    np.testing.assert_allclose(decode(0.001)[1], [0.9, 0.6])


def test_onnx_padding_cannot_displace_a_visible_detection():
    dets = np.array([[[0, 0, 32, 8, 0.9, 0], [1, 7, 18, 12, 0.6, 1]]], dtype=np.float32)
    boxes, _, labels, _ = nms_and_decode_onnx_numpy(
        dets, None, None, (2, 2, 0, 8), (16, 8), imgsz=32, max_det=1, want_masks=False
    )
    assert labels.tolist() == [1]
    np.testing.assert_allclose(boxes, [[0.5, 0, 9, 2]])


@pytest.mark.parametrize("pillow_only", [True, False])
def test_recycled_canvas_padding_is_independent_of_previous_frame(pillow_only):
    prep = FastFramePreprocessor(torch.device("cpu"))
    if pillow_only:
        prep._cv2 = None
    canvas = prep.make_canvas(64, 64)
    for h, w in [(64, 64), (31, 64), (64, 31), (24, 80)]:
        dh, dw, _, _, left, top, nw, nh = compute_letterbox_shape(h, w, 64, False)
        frame = np.full((h, w, 3), 213, np.uint8)
        prep.letterbox_into(frame, canvas, h, w, dh, dw, left, top, nw, nh)
        expected = np.full_like(canvas, 114)
        expected[top:top + nh, left:left + nw] = 213
        np.testing.assert_array_equal(canvas, expected)


class _RankedEngine:
    device = torch.device("cpu")
    active_tier = "test"

    def infer_single_letterboxed(self, _x, _transform, wh, *, max_det, want_masks, **kwargs):
        # A bus ranks first. Both bicycles should still be eligible for a bicycle-only request.
        xyxy = np.array([[0, 0, 10, 10], [10, 10, 20, 20], [20, 20, 30, 30]], dtype=np.float32)
        scores = np.array([0.96, 0.87, 0.78], dtype=np.float32)
        labels = np.array([0, 1, 1], dtype=np.int64)
        masks = None
        if want_masks:
            masks = np.zeros((3, wh[1], wh[0]), dtype=bool)
            for i in range(3):
                masks[i, i, i] = True
            masks = masks[:max_det]
        return xyxy[:max_det], scores[:max_det], labels[:max_det], masks


@pytest.fixture
def model():
    sp = Sparrow(pretrained=False, class_names=["bus", "bicycle"], num_classes=2, device="cpu", quiet=True)
    sp._engine = _RankedEngine()
    return sp


@pytest.mark.parametrize("camera", [False, True])
def test_cutout_matches_native_pixels_and_does_not_modify_source(camera, tmp_path):
    from sparrow.cpu_masks import RoiMask
    from sparrow.results import Boxes, Masks, PredictionResult

    h, w = 17, 32
    rgb = np.arange(h * w * 3, dtype=np.uint8).reshape(h, w, 3)
    window = np.zeros((7, 9), dtype=bool)
    window[1:-1, 1:-1] = True
    window[3, 5] = False
    masks = Masks([RoiMask(22, 1, window, (w, h))], (h, w))
    src = {"orig_bgr": rgb[:, :, ::-1]} if camera else {"orig_img": Image.fromarray(rgb)}
    result = PredictionResult(
        Boxes([[24.7, 0.1, 31.7, 6.2]], [0.8], [0], (h, w), id=[71]), masks,
        {0: "road/sign"}, (h, w), path="road.jpg", **src,
    )
    saved, = result.save_crops(tmp_path, pad=2, mask_cutout=True)
    assert saved == tmp_path / "road_sign" / "road_crop_0001.png"
    item, = result.crops(pad=2, mask_cutout=True, save_dir=tmp_path / "legacy")
    assert item["box"] == [22, 0, w, 9] and item["track_id"] == 71
    alpha = np.zeros((9, 10), dtype=bool)
    alpha[1:8, :9] = window
    expected = rgb[:9, 22:].copy()
    with Image.open(item["saved_path"]) as png:
        np.testing.assert_array_equal(np.asarray(png), np.asarray(item["image"]))
        np.testing.assert_array_equal(np.asarray(png)[:, :, :3], expected)
        np.testing.assert_array_equal(np.asarray(png)[:, :, 3], alpha * 255)
    with Image.open(saved) as png:
        np.testing.assert_array_equal(np.asarray(png)[:, :, :3], expected * alpha[:, :, None])
        np.testing.assert_array_equal(np.asarray(png)[:, :, 3], alpha * 255)
    np.testing.assert_array_equal(item["bgr"], expected[:, :, ::-1] * alpha[:, :, None])
    item["bgr"][:] = 0
    item["image"].putpixel((3, 3), (0, 0, 0, 0))
    np.testing.assert_array_equal(np.asarray(result.orig_img), rgb)
    assert masks._dense is None


def test_class_filter_precedes_limit_and_preserves_mask(model):
    img = np.zeros((32, 48, 3), dtype=np.uint8)
    for source in (img, Image.fromarray(img), [img]):
        pred = model(source, classes="bicycle", max_det=1, imgsz=64, masks=True)[0]
        assert pred.boxes.cls.tolist() == [1]
        assert pred.boxes.conf[0] == pytest.approx(0.87)
        assert len(pred.masks) == 1 and pred.masks.data[0, 1, 1]


def test_grayscale_array_and_tensor_inputs(model):
    gray = np.arange(32 * 48, dtype=np.uint8).reshape(32, 48)
    mono = gray[:, :, None]
    normalized = gray.astype(np.float32) / 255.0
    for source in (gray, mono, [mono], [normalized], torch.tensor(gray), torch.tensor(gray)[None, None]):
        result = model(source, imgsz=64)[0]
        np.testing.assert_array_equal(np.asarray(result.orig_img), np.repeat(mono, 3, axis=2))
    with pytest.raises(ValueError, match="non-empty"):
        model(np.zeros((0, 24, 3), np.uint8))


@pytest.mark.parametrize("with_cv2", [False, True])
def test_redaction_blends_only_mask_pixels_in_detection_order(monkeypatch, with_cv2):
    from sparrow import Boxes, Masks, PredictionResult
    from sparrow import results

    if with_cv2:
        pytest.importorskip("cv2")
    else:
        monkeypatch.setattr(results, "_try_cv2", lambda: None)
    h, w = 36, 61
    img = np.random.default_rng(42).integers(0, 256, (h, w, 3), dtype=np.uint8)
    original = img.copy()
    xy = np.array([[0, 1, 21, 28], [5, 6, 32, 29], [13, 10, 59, 35]], dtype=np.int32)
    masks = np.zeros((3, h, w), bool)
    for i, (x0, y0, x1, y1) in enumerate(xy):
        masks[i, y0:y1, x0:x1] = True
        masks[i, y0 + 1:y1 - 1:3, x0 + 1:x1 - 1:3] = False
    masks.setflags(write=False)

    def prediction(boxes, pixels, instances=None):
        classes = np.arange(len(boxes)) % 2
        return PredictionResult(
            Boxes(np.asarray(boxes), np.ones(len(boxes)), classes, (h, w)), instances,
            {0: "target", 1: "keep"}, (h, w), orig_bgr=pixels,
        )

    r = prediction(xy, img, Masks(masks, (h, w)))
    for mode in ("solid", "blur", "pixelate"):
        expected = original.copy()
        for i in (0, 2):
            rectangle = prediction([xy[i]], expected).anonymize_bgr(mode=mode, strength=9, use_masks=False)
            expected[masks[i]] = rectangle[masks[i]]
        actual = r.anonymize_bgr(classes=["target"], mode=mode, strength=9)
        np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(img, original)


def test_save_json_and_crops_keep_duplicate_stems_without_rendering(model, tmp_path):
    images = [tmp_path / "a.jpg", tmp_path / "a_0003.png", tmp_path / "a.png"]
    for i, path in enumerate(images):
        Image.new("RGB", (40, 32), (i * 50, 0, 0)).save(path)
    out = tmp_path / "predictions"
    model(images, imgsz=64, save_dir=out, save_json=True, save_crop=True, max_det=1)
    records = [json.loads(p.read_text()) for p in out.glob("*.json")]
    assert {r["path"] for r in records} == {str(p.resolve()) for p in images}
    assert len(list((out / "crops" / "bus").glob("*.jpg"))) == 3
    assert not list(out.glob("*.jpg"))


def test_stream_reads_one_photo_at_a_time_by_default(model, tmp_path, monkeypatch):
    import sparrow.api as api

    images = [tmp_path / f"{i}.jpg" for i in range(12)]
    for image in images:
        Image.new("RGB", (40, 32)).save(image)
    opened = []
    original = api._open_image

    def observe(source, bgr):
        opened.append(source)
        return original(source, bgr)

    monkeypatch.setattr(api, "_open_image", observe)
    results = model([images[:1], images[1:]], imgsz=64, stream=True)
    assert not opened
    assert next(results).path == str(images[0].resolve())
    results.close()
    assert opened == images[:1]

    opened.clear()
    results = model(images, imgsz=64, stream=True, batch=3)
    assert next(results).path == str(images[0].resolve())
    results.close()
    assert 1 <= len(opened) <= 4
    assert not any(t.name.startswith("SparrowImage") for t in threading.enumerate())


def test_stream_resolves_relative_paths_before_first_read(model, tmp_path, monkeypatch):
    a = tmp_path / "a"
    b = tmp_path / "b"
    a.mkdir()
    b.mkdir()
    Image.new("RGB", (40, 32)).save(a / "image.png")
    Image.new("RGB", (32, 32)).save(b / "image.png")
    monkeypatch.chdir(a)
    results = model("image.png", stream=True, imgsz=64)
    monkeypatch.chdir(b)
    result, = results
    assert result.path == str((a / "image.png").resolve())
    assert result.orig_shape == (32, 40)


def test_file_prefetch_orders_photos_and_propagates_read_errors(model, tmp_path):
    images = [tmp_path / f"{n}.png" for n in (3, 5, 1, 4, 2)]
    for i, f in enumerate(images):
        Image.new("RGB", (64 + i, 48), (i, 127, 21)).save(f)
    results = list(model(images, batch=3, stream=True, imgsz=(64, 96)))
    assert [r.path for r in results] == [str(f.resolve()) for f in images]
    for i, r in enumerate(results):
        assert r.orig_shape == (48, 64 + i) and r.orig_img.getpixel((0, 0)) == (i, 127, 21)
        assert r.masks.data.shape == (3, 48, 64 + i)
    images[1].write_bytes(b"bad image")
    results = model(images, batch=3, stream=True, imgsz=64)
    assert next(results).path == str(images[0].resolve())
    with pytest.raises(OSError):
        next(results)
    assert not any(t.name.startswith("SparrowImage") for t in threading.enumerate())


def test_image_json_omits_temporary_url_credentials(model, monkeypatch, tmp_path):
    photo = io.BytesIO()
    Image.new("RGB", (64, 64)).save(photo, format="PNG")
    photo.seek(0)
    monkeypatch.setattr("urllib.request.urlopen", lambda *args, **kwargs: photo)
    model("https://cdn.example/photo.png?sig=private", imgsz=64, save_dir=tmp_path, save_json=True)
    record = json.loads((tmp_path / "pred_0001.json").read_text())
    assert record["path"] == "https://cdn.example/photo.png"


def test_cli_json_only_and_no_save(model, tmp_path, monkeypatch):
    monkeypatch.setattr("sparrow.api.Sparrow", lambda *args, **kwargs: model)
    img = tmp_path / "street.png"
    Image.new("RGB", (64, 64)).save(img)
    out = tmp_path / "output"
    args = ["predict", f"source={img}", "imgsz=64", "--quiet"]
    assert cli.main([*args, f"output={out}", "save=False"]) == 0
    assert not out.exists()
    assert cli.main([*args, f"output={out}", "save=False", "save_json=True"]) == 0
    assert (out / "street.json").is_file() and not (out / "street.png").exists()
    assert cli.main([*args, "--output", str(out / "custom.png"), "--no-save", "--save-json"]) == 0
    assert (out / "custom.json").is_file() and not (out / "custom.png").exists()


def test_cli_jsonl_rectangular_inputs_and_optional_cutouts(model, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr("sparrow.api.Sparrow", lambda *args, **kwargs: model)
    shapes = []
    infer = model.engine.infer_single_letterboxed

    def observed(x, *args, **kwargs):
        shapes.append((tuple(x.shape), kwargs["want_masks"]))
        return infer(x, *args, **kwargs)

    monkeypatch.setattr(model.engine, "infer_single_letterboxed", observed)
    for name in ("b.png", "a.png"):
        Image.new("RGB", (40, 32), (21, 33, 99)).save(tmp_path / name)
    out = tmp_path / "output"
    args = ["predict", f"source={tmp_path}", "imgsz=96x64", f"output={out}", "--jsonl", "max_det=1", "batch=2"]
    assert cli.main([*args, "masks=False", "classes=bicycle"]) == 0
    records = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [r["path"] for r in records] == [str((tmp_path / f"{s}.png").resolve()) for s in ("a", "b")]
    assert shapes == [((1, 3, 64, 96), False)] * 2
    assert not out.exists()
    for row in records:
        assert len(row["detections"]) == 1
        assert row["detections"][0]["name"] == "bicycle"
        assert "segmentation" not in row["detections"][0]

    assert cli.main([*args, "json_masks=True", "save_cutout=True", "--classes", "bus"]) == 0
    records = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert len(records) == 2 and shapes[-2:] == [((1, 3, 64, 96), True)] * 2
    assert records[0]["detections"][0]["segmentation"]["size"] == [32, 40]
    cutouts = sorted((out / "cutouts" / "bus").glob("*.png"))
    assert [f.name for f in cutouts] == ["a_crop_0001.png", "b_crop_0001.png"]
    assert not list(out.glob("*.*"))
    with Image.open(cutouts[0]) as crop:
        assert crop.mode == "RGBA" and crop.size == (10, 10)
        assert crop.getpixel((0, 0)) == (21, 33, 99, 255)
        assert crop.getpixel((1, 1)) == (0, 0, 0, 0)


@pytest.mark.parametrize("opts", [
    ["--json-masks"], ["--no-masks", "--save-cutout"], ["--jsonl", "--json-masks", "--no-masks"],
    ["--max-det", "0"], ["--batch", "-1"], ["--imgsz", "640x0"],
])
def test_cli_rejects_bad_prediction_options_before_loading_weights(opts, capsys):
    with pytest.raises(SystemExit) as exc:
        cli.main(["predict", "--source", "irrelevant.png", *opts])
    assert exc.value.code == 2 and not capsys.readouterr().out


def test_save_cutout_with_json_preserves_both_stems_and_empty_results(model, tmp_path):
    out = tmp_path / "instances"
    sources = [tmp_path / "day.png", tmp_path / "day.jpg"]
    for f in sources:
        Image.new("RGB", (64, 64)).save(f)
    preds = model(sources, imgsz=64, save_dir=out, save_cutout=True, save_json=True, json_masks=True)
    assert len(list((out / "cutouts").rglob("*.png"))) == 6
    records = [json.loads(p.read_text()) for p in out.glob("*.json")]
    assert len(records) == len(preds) == 2
    for pred in preds:
        assert pred.to_dict(include_masks=True) in records
    assert not list(out.glob("*.jpg"))
    empty = model(sources[:1], imgsz=64, classes=[])[0][:0]
    assert empty.to_dict(include_masks=True)["detections"] == []
    assert empty.save_crops(tmp_path / "unused", mask_cutout=True) == []
    assert not (tmp_path / "unused").exists()
    with pytest.raises(ValueError, match="masks enabled"):
        model(sources, masks=False, save_cutout=True)
    with pytest.raises(ValueError, match="save_json"):
        model(sources, json_masks=True)


def test_annotated_output_cannot_overwrite_source_media(model, tmp_path, monkeypatch):
    img = tmp_path / "photo.png"
    Image.new("RGB", (64, 64)).save(img)
    original = img.read_bytes()
    with monkeypatch.context() as patch:
        patch.setattr("sparrow.api.Sparrow", lambda *args, **kwargs: model)
        with pytest.raises(ValueError, match="overwrite"):
            cli.main(["predict", "--source", str(img), "--output", str(img), "--quiet"])
    with pytest.raises(ValueError, match="overwrite"):
        model([Image.new("RGB", (64, 64)), img], save=True, save_dir=tmp_path)
    assert img.read_bytes() == original and not (tmp_path / "pred_0001.jpg").exists()
    video = tmp_path / "walk.mp4"
    video.write_bytes(b"check before opening the decoder")
    with pytest.raises(ValueError, match="overwrite"):
        model(video, save=True, save_dir=video, max_frames=1)
    assert video.read_bytes() == b"check before opening the decoder"


def test_video_crop_and_json_output_preserve_source_frame_numbers(model, tmp_path, monkeypatch, capsys):
    cv2 = pytest.importorskip("cv2")
    clip = tmp_path / "people.mp4"
    writer = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"mp4v"), 12, (64, 64))
    if not writer.isOpened():
        pytest.skip("mp4v unavailable")
    try:
        for i in range(5):
            writer.write(np.full((64, 64, 3), i * 40, dtype=np.uint8))
    finally:
        writer.release()
    out = tmp_path / "predictions"
    frames = model(clip, imgsz=64, save_dir=out, save_json=True, save_crop=True,
                   classes="bicycle", max_det=1, vid_stride=2)
    assert len(frames) == 3
    records = [json.loads(line) for line in (out / "people_pred.jsonl").read_text().splitlines()]
    assert [r["speed"]["frame"] for r in records] == [1, 3, 5]
    assert [r["detections"] for r in records] == [f.summary() for f in frames]
    crops = sorted((out / "crops" / "bicycle").glob("*.jpg"))
    assert len(crops) == 3
    assert not list(out.glob("*.mp4"))
    monkeypatch.setattr("sparrow.api.Sparrow", lambda *args, **kwargs: model)
    assert cli.main(["track", "--source", str(clip), "--imgsz", "64", "--vid-stride", "2",
                     "--output", str(out), "--classes", "bus", "--jsonl", "--json-masks",
                     "--save-cutout", "--save-json"]) == 0
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [row["speed"]["frame"] for row in rows] == [1, 3, 5]
    assert rows == [json.loads(line) for line in (out / "people_pred.jsonl").read_text().splitlines()]
    assert all(row["detections"][0]["segmentation"]["size"] == [64, 64] for row in rows)
    assert all("track_id" in row["detections"][0] for row in rows)
    cutouts = sorted((out / "cutouts" / "bus").glob("*.png"))
    assert [f.name for f in cutouts] == [f"people_frame_{i:06d}_crop_0001.png" for i in (1, 3, 5)]
    assert not list(out.glob("*.mp4"))

"""Prediction contracts shared by custom checkpoints, photos and video."""

import io
import json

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
    for hw in [(185, 301), (31, 17)]:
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


def test_image_json_omits_temporary_url_credentials(model, monkeypatch, tmp_path):
    photo = io.BytesIO()
    Image.new("RGB", (64, 64)).save(photo, format="PNG")
    photo.seek(0)
    monkeypatch.setattr("urllib.request.urlopen", lambda *args, **kwargs: photo)
    model("https://cdn.example/photo.png?sig=private", imgsz=64, save_dir=tmp_path, save_json=True)
    record = json.loads((tmp_path / "pred_0001.json").read_text())
    assert record["path"] == "https://cdn.example/photo.png"


def test_cli_json_only_and_no_save(model, tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "Sparrow", lambda *args, **kwargs: model)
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


def test_annotated_output_cannot_overwrite_source_media(model, tmp_path, monkeypatch):
    img = tmp_path / "photo.png"
    Image.new("RGB", (64, 64)).save(img)
    original = img.read_bytes()
    monkeypatch.setattr(cli, "Sparrow", lambda *args, **kwargs: model)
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


def test_video_crop_and_json_output_preserve_source_frame_numbers(model, tmp_path):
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

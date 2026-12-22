"""Compatibility checks for user datasets and hardware without release weights."""

import errno
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageOps
import pytest
import torch
import yaml

from sparrow import Sparrow
from sparrow.data import orient_image
from sparrow.datasets import SafeCocoDataset, resolve_dataset, split_dataset
from sparrow.onnx_runtime import select_ort_providers


def _photo(root, name="frame", orientation=1, size=(100, 200)):
    (root / "images").mkdir(parents=True, exist_ok=True)
    (root / "labels").mkdir(exist_ok=True)
    photo = Image.new("RGB", size, "black")
    photo.paste("red", (0, 0, size[0] // 2, size[1] // 3))
    exif = photo.getexif()
    exif[274] = orientation
    path = root / "images" / f"{name}.jpg"
    photo.save(path, exif=exif.tobytes())
    (root / "labels" / f"{name}.txt").write_text("0 0.25 0.5 0.5 0.5\n")
    return path


def _yaml(root, train="images"):
    path = root / "data.yaml"
    path.write_text(yaml.safe_dump({"train": train, "names": ["widget"]}), encoding="utf-8")
    return path


def test_read_only_dataset_cache_is_isolated_and_reusable(tmp_path, monkeypatch):
    monkeypatch.delenv("SPARROW_CACHE_DIR", raising=False)
    monkeypatch.setattr(
        "sparrow.datasets.default_cache_dir", lambda *parts, **kw: tmp_path.joinpath("user", *parts)
    )
    mkdir = Path.mkdir

    def deny_local_cache(self, *args, **kwargs):
        if self.name == ".sparrow_cache":
            raise OSError(errno.EROFS, "read-only mount")
        return mkdir(self, *args, **kwargs)

    monkeypatch.setattr(Path, "mkdir", deny_local_cache)
    paths = []
    for folder in ("set1", "set2"):
        root = tmp_path / folder
        _photo(root)
        config = _yaml(root)
        spec = resolve_dataset(config).splits["train"]
        paths.append(spec.annotations_json)
        assert spec.annotations_json.is_relative_to(tmp_path / "user")
        assert not (root / ".sparrow_cache").exists()
        with monkeypatch.context() as m:
            m.setattr(Image, "open", lambda *args: pytest.fail("cache miss"))
            assert resolve_dataset(config).splits["train"] == spec
    assert paths[0].parent != paths[1].parent


def test_yolo_directory_and_manifest_list_preserves_same_named_files(tmp_path, monkeypatch):
    monkeypatch.setenv("SPARROW_CACHE_DIR", str(tmp_path / "cache"))
    _photo(tmp_path / "a")
    _photo(tmp_path / "b")
    (tmp_path / "batch.txt").write_text("./a/images/frame.jpg\n./b/images/frame.jpg\n")
    config = _yaml(tmp_path, ["a/images", "batch.txt", "b/images"])
    spec = resolve_dataset(config).splits["train"]
    assert spec.num_images == spec.num_instances == 2
    assert spec.annotations_json.is_relative_to(tmp_path / "cache")
    rows = json.loads(spec.annotations_json.read_text())["images"]
    assert [r["file_name"] for r in rows] == ["a/images/frame.jpg", "b/images/frame.jpg"]
    assert resolve_dataset(config).splits["train"] == spec


def test_mixed_labels_and_inferred_names_survive_cache_hit(tmp_path):
    _photo(tmp_path)
    (tmp_path / "labels/frame.txt").write_text("0 0.25 0.5 0.5 0.5\n" * 200 + "1 0 0 0.5 0 0.5 0.5\n")
    for _ in range(2):
        ds = resolve_dataset(tmp_path)
        assert ds.class_names == ["class_0", "class_1"]
        assert ds.has_masks and ds.splits["train"].has_masks
        assert ds.splits["train"].num_instances == 201


def test_roboflow_sibling_paths_do_not_merge_splits(tmp_path):
    _photo(tmp_path / "train")
    _photo(tmp_path / "valid")
    _photo(tmp_path)
    config = tmp_path / "data.yaml"
    config.write_text("train: ../train/images\nval: ../valid/images\nnames: [widget]\n")
    ds = resolve_dataset(config)
    assert ds.splits["train"].images_dir == tmp_path / "train/images"
    assert ds.splits["val"].images_dir == tmp_path / "valid/images"


@pytest.mark.parametrize("transpose", [True, False])
def test_split_keeps_annotation_orientation_and_original_bytes(tmp_path, transpose):
    folder = tmp_path / "input"
    source = _photo(folder, orientation=6)
    original = source.read_bytes()
    config = _yaml(folder)
    resolve_dataset(config)
    config.write_text(config.read_text() + f"exif_transpose: {str(transpose).lower()}\n")
    out = tmp_path / "split"
    split_dataset(config, output_dir=out, format="both", ratios=(1, 0, 0))
    with Image.open(source) as raw:
        expected = np.array(ImageOps.exif_transpose(raw) if transpose else raw)
    for spec_path in [out / "dataset.yaml", out / "dataset_yolo.yaml"]:
        spec = resolve_dataset(spec_path).splits["train"]
        image, boxes, *_ = SafeCocoDataset(spec.images_dir, spec.annotations_json).raw(0)
        np.testing.assert_array_equal(image, expected)
        w, h = image.size
        np.testing.assert_allclose(boxes, [[0, 0.25 * h, 0.5 * w, 0.75 * h]])
    assert source.read_bytes() == original


@pytest.mark.parametrize("orientation", [2, 3, 4, 5, 6, 7, 8])
def test_yolo_exif_matches_prediction_with_and_without_ram_cache(tmp_path, orientation):
    photo = _photo(tmp_path, orientation=orientation)
    with Image.open(photo) as raw:
        expected = np.asarray(ImageOps.exif_transpose(raw).convert("RGB"))
    np.testing.assert_array_equal(Sparrow._iter_sources(photo)[0][0], expected)
    spec = resolve_dataset(_yaml(tmp_path)).splits["train"]
    for cache in [False, "auto"]:
        ds = SafeCocoDataset(spec.images_dir, spec.annotations_json, cache=cache, cache_decoded=True)
        image, boxes, *_ = ds.raw(0)
        np.testing.assert_array_equal(image, expected)
        w, h = image.size
        np.testing.assert_allclose(boxes, [[0, 0.25 * h, 0.5 * w, 0.75 * h]])
        np.testing.assert_array_equal(ds.raw(0)[0], expected)


def test_exif_resized_polygon_and_explicit_coco_coordinates(tmp_path):
    path = _photo(tmp_path, orientation=6, size=(600, 1200))
    with Image.open(path) as raw:
        assert orient_image(raw, {"width": 600, "height": 1200}).size == (600, 1200)
        assert orient_image(raw, {"width": 1200, "height": 600}).size == (1200, 600)
    (tmp_path / "labels/frame.txt").write_text("0 0 0 0.5 0 0.5 1 0 1\n")
    spec = resolve_dataset(_yaml(tmp_path)).splits["train"]
    for cache, width in [(False, 1200), ("auto", 768)]:
        ds = SafeCocoDataset(
            spec.images_dir, spec.annotations_json, size=320, cache=cache, with_masks=True, vector_polygons=True
        )
        image, boxes, _, masks = ds._raw_for_transform(0)
        assert image.size == (width, width // 2)
        np.testing.assert_allclose(boxes, [[0, 0, width // 2, width // 2]])
        assert len(masks) == 1


def test_onnx_device_selection_and_failed_move(tmp_path, monkeypatch):
    ort = pytest.importorskip("onnxruntime")
    accelerators = ["TensorrtExecutionProvider", "CUDAExecutionProvider", "ROCMExecutionProvider"]
    monkeypatch.setattr(ort, "get_available_providers", lambda: accelerators + ["CPUExecutionProvider"])
    assert select_ort_providers("cuda", device_id=0)[0] == "CUDAExecutionProvider"
    providers = select_ort_providers("cuda", "onnx-trt", device_id=1)
    assert [name for name, options in providers[:-1] if options["device_id"] == 1] == accelerators
    assert providers[-1] == "CPUExecutionProvider"
    monkeypatch.setattr("sparrow.api.resolve_device", torch.device)
    calls = []

    def setup(self, path, **kwargs):
        self.metadata = {}
        calls.append((kwargs["device_type"], kwargs["device_id"]))
        assert kwargs["backend"] == ("cpu" if kwargs["device_type"] == "cpu" else "onnx-cuda")
        if kwargs["device_id"] == 3:
            raise RuntimeError("unavailable device")

    monkeypatch.setattr("sparrow.api.OnnxInferenceBackend.__init__", setup)
    path = tmp_path / "export.onnx"
    path.touch()
    model = Sparrow(path, device="cuda:1", backend="onnx-cuda")
    model.to("cuda:1").to("cuda:2")
    previous = model.engine
    with pytest.raises(RuntimeError, match="unavailable device"):
        model.to("cuda:3")
    assert model.device == torch.device("cuda:2") and model.engine is previous
    model.to("cpu")
    assert calls == [("cuda", 1), ("cuda", 2), ("cuda", 3), ("cpu", None)]


def test_onnx_session_roundtrip_and_provider_fallback(tmp_path, monkeypatch):
    """Run a real export on every host and exercise the CUDA provider where installed."""
    pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        model = Sparrow("sparrow-nano", pretrained=False, num_classes=2, task="segment", device="cpu", quiet=True)
    graph = model.export(format="onnx", output=tmp_path / "small.onnx", imgsz=64, simplify=False, conf=0.37)
    with patch.object(ort, "InferenceSession", wraps=ort.InferenceSession) as create:
        exported = Sparrow(graph, device="cpu", backend="onnx", quiet=True)
        assert create.call_count == 1
    assert exported.names == model.names
    assert exported._default_conf() == pytest.approx(0.37)
    image = np.random.default_rng(42).random((1, 3, 64, 64), dtype=np.float32)
    reference = exported.engine.run_numpy(image)[2]
    assert reference is not None
    if torch.cuda.is_available() and "CUDAExecutionProvider" in ort.get_available_providers():
        exported.to("cuda:0")
        assert exported.engine.session.get_providers()[0] == "CUDAExecutionProvider"
        assert exported.info()["fallback_reason"] is None
        # Compare prototypes before top-k ordering or mask thresholding.
        np.testing.assert_allclose(exported.engine.run_numpy(image)[2], reference, rtol=0.01, atol=0.01)
    else:
        # Simulate a CUDA-enabled torch install paired with the CPU-only ORT wheel.
        monkeypatch.setattr("sparrow.api.resolve_device", torch.device)
        monkeypatch.setattr(ort, "get_available_providers", lambda: ["CPUExecutionProvider"])
        with pytest.warns(RuntimeWarning, match="No ONNX Runtime accelerator"):
            exported.to("cuda:0")
        assert "CPUExecutionProvider" in exported.info()["active_backend"]
        assert "cuda" in exported.info()["fallback_reason"]
    exported.to("cpu")
    assert exported.info()["fallback_reason"] is None
    np.testing.assert_allclose(exported.engine.run_numpy(image)[2], reference)


def test_local_checkpoint_does_not_create_cache(tmp_path, monkeypatch):
    from sparrow.hub import resolve_weights_path

    unavailable = tmp_path / "read-only"
    unavailable.touch()
    monkeypatch.setenv("SPARROW_CACHE_DIR", str(unavailable))
    weights = tmp_path / "custom.pt"
    weights.touch()
    assert resolve_weights_path(weights) == weights.resolve()


def test_native_cpu_failure_falls_back_once_and_reports_why(monkeypatch):
    import sparrow.cpu_int8_engine as native

    calls = []

    def no_compiler(*args, **kwargs):
        calls.append(True)
        raise RuntimeError("C++17 compiler missing")

    monkeypatch.setattr(native, "SparrowCpuFloatEngine", no_compiler)
    m = Sparrow(
        "sparrow-nano",
        pretrained=False,
        num_classes=2,
        task="detect",
        device="cpu",
        backend="cpu-avx2",
        quiet=True,
    )
    with pytest.warns(RuntimeWarning, match=r"C\+\+17 compiler missing"):
        first = m(np.zeros((64, 64, 3), np.uint8), imgsz=64)
    assert len(first) == len(m(np.zeros((64, 64, 3), np.uint8), imgsz=64)) == 1
    assert calls == [True]
    assert m.info()["active_backend"] == "cpu-pytorch"
    assert "compiler missing" in m.info()["fallback_reason"]


def test_capture_metadata_and_release_after_failed_flush(tmp_path, monkeypatch):
    cv2 = pytest.importorskip("cv2")
    from sparrow import video

    class Capture:
        closed = False
        read_count = 0

        def isOpened(self):
            return True

        def get(self, prop):
            return float("inf") if prop == cv2.CAP_PROP_FPS else float("nan")

        def read(self):
            self.read_count += 1
            return (True, np.zeros((64, 64, 3), np.uint8)) if self.read_count == 1 else (False, None)

        def release(self):
            self.closed = True

    class FullDisk:
        def __init__(self, path, fps, *args, **kwargs):
            assert fps == 30

        def submit(self, result):
            pass

        def finish(self, flush):
            assert flush
            raise OSError("disk full")

    cap = Capture()
    assert video._capture_metadata(cap, cv2, is_live=False) == (30, 0)
    monkeypatch.setattr(video, "_open_cv2_capture", lambda *args, **kwargs: cap)
    monkeypatch.setattr(video, "_AsyncVideoWriter", FullDisk)
    m = Sparrow(
        "sparrow-nano", pretrained=False, num_classes=2, task="detect", device="cpu", backend="pytorch", quiet=True
    )
    with pytest.raises(OSError, match="disk full"):
        list(m("input.mp4", stream=True, save=True, save_dir=tmp_path, imgsz=64))
    assert cap.closed

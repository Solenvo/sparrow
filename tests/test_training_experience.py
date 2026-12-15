"""Exercise training and export without downloading presets or datasets."""

import csv
import io
import json
from pathlib import Path
import sys

from PIL import Image
import pytest
import torch
import yaml

from sparrow import Sparrow, cli, trainer
from sparrow.api import _calibration_images
from sparrow.hub import _safe_load_checkpoint
from sparrow.onnx_hyper_export import SparrowNpuOnnxModel
from sparrow.training_report import write_training_report
from sparrow.ui import AdaptiveProgressBar, TrainingTable, visible_len


@pytest.fixture
def dataset(tmp_path):
    # All three splits share the same directory. Only the JSON defines membership.
    splits = {}
    for part, ids in (("train", range(6)), ("val", [6]), ("test", [7])):
        images, labels = [], []
        for i in ids:
            name = f"item_{i}.png"
            image = Image.new("RGB", (96, 96), (10 * i, 20, 40))
            image.paste((186, 98, 56), (16, 16, 56, 56))
            image.save(tmp_path / name)
            images.append(dict(id=i + 1, file_name=name, width=96, height=96))
            labels.append(dict(id=i + 1, image_id=i + 1, category_id=7, area=1600, iscrowd=0,
                               bbox=[16, 16, 40, 40], segmentation=[[16, 16, 56, 16, 56, 56, 16, 56]]))
        payload = dict(images=images, annotations=labels, categories=[dict(id=7, name="square")])
        (tmp_path / f"{part}.json").write_text(json.dumps(payload), encoding="utf-8")
        splits[part] = dict(images=".", annotations=f"{part}.json")
    config = tmp_path / "dataset.yaml"
    config.write_text(yaml.safe_dump(splits), encoding="utf-8")
    return config


@pytest.mark.parametrize("masks", [False, True])
@pytest.mark.parametrize("batch_size,drop_last,sizes", [(4, False, [4, 2]), (3, True, [3, 3])])
def test_prefetch_preserves_augmented_batches_and_sampler_state(dataset, masks, batch_size, drop_last, sizes):
    def loader(decoded):
        samples = trainer.SafeCocoDataset(
            dataset.parent, dataset.with_name("train.json"), size=96, seed=237,
            with_masks=masks, vector_polygons=masks, gpu_photo=True,
            augment=True, mosaic=1.0, cache="auto", cache_decoded=decoded,
        )
        return torch.utils.data.DataLoader(
            samples, batch_size=batch_size, drop_last=drop_last, shuffle=True, generator=torch.Generator().manual_seed(7),
            collate_fn=trainer.collate_fast, num_workers=0,
        )

    reference, pipeline = loader(False), loader(True)
    for epoch in (1, 2):
        reference.dataset.epoch = pipeline.dataset.epoch = epoch
        # Only CPU work is prefetched. Exercise that branch on CPU-only CI.
        actual = list(trainer._training_batches(pipeline, torch.device("cuda")))
        assert [len(images) for images, _ in actual] == sizes
        torch.testing.assert_close(actual, list(reference), rtol=0, atol=0)
        assert torch.equal(reference.generator.get_state(), pipeline.generator.get_state())
    assert not reference.dataset._ram_rgb and pipeline.dataset._ram_rgb
    rgb = pipeline.dataset._open_rgb_cached(0)
    rgb.putpixel((0, 0), (1, 2, 3))
    assert pipeline.dataset._open_rgb_cached(0).getpixel((0, 0)) == (0, 20, 40)


def test_training_prefetch_delivers_exceptions_in_order():
    class BrokenLoader:
        num_workers = 0

        def __len__(self):
            return 2

        def __iter__(self):
            yield "first"
            raise OSError("bad image")

    batches = trainer._training_batches(BrokenLoader(), torch.device("cuda"))
    assert next(batches) == "first"
    with pytest.raises(OSError, match="bad image"):
        next(batches)


def test_detection_targets_equal_winners_only_including_collisions():
    logits = torch.empty(2, 3, 2)
    indices = torch.tensor([[2, 4, 6], [2, 5, 6], [3, 5, 9]])
    quality = torch.tensor([[0.7, 0.1, 0.4], [0.8, 0.5, 0.3], [0.5, 0.1, 0.2]])
    winners = torch.tensor([[True, True, False], [False, False, True], [False, True, False]])
    for keep in (winners, torch.zeros_like(winners)):
        expected = torch.zeros_like(logits)
        expected.view(-1)[indices[keep]] = quality[keep]
        assert torch.equal(trainer._detection_targets(logits, indices, keep, quality), expected)


def test_training_resumes_live_weights_history_and_best(tmp_path, dataset, monkeypatch):
    cfg = dict(data=dataset, model_or_path="sparrow-nano", pretrained=False,
               workers=0, device="cpu", quiet=True)
    setup = dict(epochs=2, seed=103, batch=2, accumulate=2, imgsz=96, val_every=1, mosaic=0)
    # Force the first validation to win. Resume must preserve that selection.
    scores = iter((60.0, 40.0, 60.0, 40.0))

    def validate(*args, **kwargs):
        score = next(scores)
        return dict(mAP50=score, mAP50_95=score, mask_mAP50=score, mask_mAP50_95=score,
                    F1_50=score, protocol="coco")

    monkeypatch.setattr(trainer, "evaluate_split", validate)
    reference = trainer.run_training(output_dir=tmp_path / "reference", **cfg, **setup)
    folder = tmp_path / "cut"
    original_update = AdaptiveProgressBar.update

    def stop_after_update(self, step, *args, **kwargs):
        if self.prefix.endswith("2/2") and step == 2:
            raise KeyboardInterrupt
        original_update(self, step, *args, **kwargs)

    with monkeypatch.context() as ctx:
        ctx.setattr(AdaptiveProgressBar, "update", stop_after_update)
        with pytest.raises(KeyboardInterrupt):
            trainer.run_training(output_dir=folder, **cfg, **setup)
    assert json.loads((folder / "progress.json").read_text())["status"] == "interrupted"
    state = _safe_load_checkpoint(folder / "weights/interrupted.pt")
    assert state["epoch"] == 1 and state["best_epoch"] == 1
    assert any(not torch.equal(val, state["ema"][k]) for k, val in state["model"].items())
    del state
    with pytest.raises(ValueError, match="last_state"):
        trainer.run_training(output_dir=folder, resume=folder / "weights/best.pt", **cfg)

    done = trainer.run_training(output_dir=folder, resume=True, **cfg)
    assert done["best_epoch"] == 1 and done["best_metrics"]["mAP50_95"] == 60.0
    assert done["epochs_completed"] == 2 and done["task"] == "segment"
    assert [r["loss"] for r in reference["history"]] == [r["loss"] for r in done["history"]]
    with (folder / "results.csv").open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert [r["epoch"] for r in rows] == ["1", "2"]
    assert rows[-1]["mask_loss"] and float(rows[-1]["val_mask_mAP50_95"]) == 40
    a = _safe_load_checkpoint(Path(reference["last_state_pt"]))
    b = _safe_load_checkpoint(Path(done["last_state_pt"]))
    assert b["ema_updates"] == a["ema_updates"] == 4
    for part in ("model", "ema", "criterion"):
        for name, value in a[part].items():
            torch.testing.assert_close(value, b[part][name])
    report = Path(done["report"]).read_text(encoding="utf-8")
    assert "Validation AP" in report and "Mask AP" in report and "Epoch 1" in report
    assert 'http-equiv="refresh"' not in report
    assert json.loads((folder / "progress.json").read_text())["status"] == "completed"


def test_first_epoch_interrupt_repeats_epoch_one(tmp_path, dataset, monkeypatch):
    out = tmp_path / "run"
    cfg = dict(data=dataset, output_dir=out, model_or_path="sparrow-nano", task="detect",
               epochs=1, batch=2, imgsz=96, workers=0, pretrained=False, device="cpu", quiet=True)

    def interrupt(*args, **kwargs):
        assert "Waiting for the first epoch" in (out / "results.html").read_text(encoding="utf-8")
        raise KeyboardInterrupt

    with monkeypatch.context() as ctx:
        ctx.setattr(AdaptiveProgressBar, "update", interrupt)
        with pytest.raises(KeyboardInterrupt):
            trainer.run_training(**cfg)
    assert _safe_load_checkpoint(out / "weights/interrupted.pt")["epoch"] == 0
    done = trainer.run_training(resume=out / "weights/interrupted.pt", **cfg)
    assert done["task"] == "detect" and done["epochs_completed"] == 1
    assert done["history"][0]["mask_loss"] is None
    deployed = Sparrow(done["deployed_pt"], device="cpu", quiet=True)
    assert deployed.task == "detect" and deployed.names == {0: "square"} and deployed.category_ids == [7]
    with pytest.raises(ValueError, match="original checkpoint"):
        deployed.train(data=dataset)
    with pytest.raises(ValueError, match="larger total"):
        trainer.run_training(**cfg, resume=True)
    assert trainer._run_location(out, False)[0] == tmp_path / "run2"


@pytest.mark.parametrize("args,expected", [
    (["--resume"], True), (["resume=True"], True), (["resume=False"], False),
    (["--resume", "runs/weights/last_state.pt"], "runs/weights/last_state.pt"),
])
def test_cli_train_honors_task_and_resume_without_initial_preset_download(monkeypatch, args, expected):
    options = {}
    monkeypatch.setattr(cli, "run_training", lambda **kwargs: options.update(kwargs))
    assert cli.main(["train", "data=dataset.yaml", "--task", "detect", *args]) == 0
    assert options["resume"] == expected and options["task"] == "detect"


def test_cli_interrupt_reports_standard_exit_code(monkeypatch):
    def interrupt(**kwargs):
        assert kwargs["amp"] is False
        raise KeyboardInterrupt
    monkeypatch.setattr(cli, "run_training", interrupt)
    assert cli.main(["train", "data=dataset.yaml", "--no-amp"]) == 130


def test_legacy_scores_require_a_matching_run(tmp_path):
    history = [{"epoch": 1, "val_mAP50_95": 35.2, "val_F1_50": 40.1}]
    scores = {"mAP50_95": 35.2, "F1_50": 40.1}
    complete = {**scores, "mask_mAP50_95": 32.1, "protocol": "coco"}
    summary = tmp_path / "summary.json"
    assert trainer._legacy_best_metrics(tmp_path, history, 1) == scores
    summary.write_text(json.dumps({"history": [], "best_metrics": complete}), encoding="utf-8")
    assert trainer._legacy_best_metrics(tmp_path, history, 1) == scores
    summary.write_text(json.dumps({"history": history, "best_metrics": complete}), encoding="utf-8")
    assert trainer._legacy_best_metrics(tmp_path, history, 1) == complete
    assert history[0]["val_mask_mAP50_95"] == 32.1


def test_sparse_report_is_offline_and_escapes_text(tmp_path):
    path = tmp_path / "results.html"
    write_training_report(path, [dict(epoch=1, loss=1.125, lr=0.0005)], status="running",
                          dataset="</title><script>alert(1)</script>", model="custom", task="detect",
                          epochs=5, best_epoch=None, imgsz=160, batch=4)
    html = path.read_text(encoding="utf-8")
    assert "<script>alert(1)" not in html and "&lt;script&gt;" in html
    assert 'http-equiv="refresh"' in html and "https://" not in html
    assert "Learning rate" in html and "Training loss" in html and "Validation AP" not in html


def test_terminal_table_shows_mask_ap_on_best_epochs_and_resizes(monkeypatch):
    stream = io.StringIO()
    table = TrainingTable(stream=stream, segment=True)
    for width in (114, 97, 80, 48, 36):
        stream.seek(0)
        stream.truncate()
        monkeypatch.setenv("COLUMNS", str(width))
        table.print_epoch(2, 4, 2.1, 0.00015, 2, 1, 0.2, map50_95=51.2, mask_ap=38.6, is_best=True)
        text = stream.getvalue()
        assert "\x1b" not in text and all(visible_len(s) <= width - 2 for s in text.splitlines())
        if width >= 48:
            assert "51.20%" in text and "38.60%" in text and "best" in text


def test_calibration_only_reads_training_manifest_and_detects_missing_data(dataset, tmp_path):
    expected = [f"item_{i}.png" for i in range(6)]
    for src in (dataset, tmp_path):
        assert [p.name for p in _calibration_images(src)] == expected
    with pytest.raises(FileNotFoundError):
        _calibration_images(tmp_path / "missing.yaml")
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(ValueError, match="No images"):
        _calibration_images(empty)


def test_failed_export_preserves_original_files(tmp_path, monkeypatch):
    sp = Sparrow("sparrow-nano", pretrained=False, quiet=True, device="cpu")
    dest = tmp_path / "existing.onnx"
    dest.write_bytes(b"previous")
    def fail(model, dummy, path, **kwargs):
        Path(path).write_bytes(b"partial")
        raise RuntimeError("export failed")
    monkeypatch.setattr(torch.onnx, "export", fail)
    with pytest.raises(RuntimeError, match="export failed"):
        sp.export(output=dest, imgsz=128, format="onnx")
    assert dest.read_bytes() == b"previous"
    assert list(tmp_path.iterdir()) == [dest]

    # Conversion must leave unrelated files alone, even on an export failure.
    neighbor = tmp_path / f".{sp.metadata['preset']}_tmp-notes"
    neighbor.write_text("keep", encoding="utf-8")
    monkeypatch.setitem(sys.modules, "openvino", object())
    with pytest.raises(RuntimeError, match="export failed"):
        sp.export(output=tmp_path, imgsz=128, format="openvino")
    assert neighbor.read_text(encoding="utf-8") == "keep"


@torch.inference_mode()
def test_half_npu_export_keeps_shared_dfl_weights_in_half():
    sp = Sparrow("sparrow-nano", pretrained=False, quiet=True, device="cpu")
    wrapper = SparrowNpuOnnxModel(sp.engine.raw_deployed_cpu, size=128).eval().to_trt_fp16()
    result = wrapper(torch.zeros((1, 3, 128, 128)))
    assert len(result) == 4 and all(torch.isfinite(t).all() for t in result)
    assert wrapper.dfl_conv.weight.dtype == torch.float16

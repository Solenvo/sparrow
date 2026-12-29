"""Exercise training and export without downloading presets or datasets."""

import csv
import io
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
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
    reference = trainer.run_training(output_dir=tmp_path / "reference", audit="off", **cfg, **setup)
    assert reference["dataset_report"] is None
    assert not (tmp_path / "reference/dataset.html").exists()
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
    record = json.loads(Path(done["manifest"]).read_text())
    assert [r["first_epoch"] for r in record["runs"]] == [1, 2]
    assert set(record["runs"][0]["splits"]) == {"train", "val"}
    assert record["runs"][0]["splits"] == record["runs"][1]["splits"]
    assert record["runs"][1]["settings"]["accumulate"] == 2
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
    assert 'href="dataset.html"' in report
    review = Path(done["dataset_report"]).read_text(encoding="utf-8")
    assert "data:image/jpeg" in review and "item_7.png" not in review
    assert "Validation AP" in report and "Mask AP" in report and "Epoch 1" in report
    assert 'http-equiv="refresh"' not in report
    assert json.loads((folder / "progress.json").read_text())["status"] == "completed"


def test_dataset_review_reports_imports_without_changing_labels(tmp_path):
    from sparrow.datasets import audit_dataset, resolve_dataset

    for split in ("train", "val"):
        root = tmp_path / split
        (root / "images").mkdir(parents=True)
        (root / "labels").mkdir()
        Image.new("RGB", (96, 96), "orange").save(root / "images/photo.png")
    labels = tmp_path / "train/labels/photo.txt"
    original = "0 0.1 0.1 0.5 0.5\n0 0 0 0 0\n0 bad 0 0 0\n"
    labels.write_text(original)
    cfg = tmp_path / "data.yaml"
    cfg.write_text("train: train/images\nval: val/images\nnames: [object]\n")
    html = tmp_path / "audit.html"
    report = audit_dataset(cfg, deep=True, output=html, previews=0)
    assert report["issues"] == dict(clipped=1, skipped_size=1, invalid_row=1, missing_label=1,
                                     cross_split=1, conflicting_labels=1)
    assert "data:image" not in html.read_text(encoding="utf-8")
    assert labels.read_text() == original
    with pytest.raises(ValueError, match="line 3"):
        resolve_dataset(cfg)


def test_review_reuses_matches_handles_crowds_and_keeps_test_separate(dataset, tmp_path, monkeypatch):
    from sparrow import evaluator

    raw = json.loads((tmp_path / "val.json").read_text())
    raw["categories"][0]["name"] = "</script><img src=x>"
    raw["images"].append(dict(raw["images"][0], id=99, file_name="item_5.png"))
    raw["annotations"].append(dict(raw["annotations"][0], id=42, iscrowd=1, bbox=[60, 60, 32, 32]))
    (tmp_path / "val.json").write_text(json.dumps(raw))
    (tmp_path / "test.json").write_text("deliberately unreadable")
    calls = []

    def predict(*args, **kwargs):
        calls.append(True)
        if len(calls) == 1:  # Duplicate below cutoff, correct box and an ignored crowd.
            return (np.array([[16, 16, 55, 55], [16, 16, 56, 56], [70, 70, 80, 80]]),
                    np.array([.3, .7, .9], dtype=np.float32), np.zeros(3, dtype=int), None)
        return np.array([[2, 2, 8, 8]]), np.array([.7], dtype=np.float32), np.zeros(1, dtype=int), None

    monkeypatch.setattr(evaluator, "infer_pil_advanced", predict)
    engine = type("Engine", (), {"active_tier": "test"})()
    report, errors = tmp_path / "review.html", tmp_path / "errors.jsonl"
    r = evaluator.evaluate_split(engine, dataset, protocol="yolo", target_precision=.50, review=report,
                                 errors=errors, task="detect", quiet=True)
    point = r["operating_point"]
    assert len(calls) == 2
    assert all(point[k] == v for k, v in r["confidence"]["overall"].items())
    assert (point["tp"], point["fp"], point["ignored"], point["false_alarm_images"]) == (1, 1, 1, 1)
    assert .3 < point["conf"] < np.float32(.7)  # Leave a margin for export rounding.
    hi = np.float32(.75)
    close = np.array([hi, np.nextafter(hi, np.float32(0))])
    selected = evaluator._choose_confidence(close, np.array([True, False]), 1, 1.0)
    assert np.float32(selected["conf"]) == hi  # No representable margin without admitting the extra box.
    assert json.loads(errors.read_text())["image_id"] == 99
    assert "</script><img" not in report.read_text() and '"photo":' in report.read_text()
    calls.clear()
    tied = evaluator.evaluate_split(engine, dataset, protocol="yolo", review_conf=.7, task="detect", quiet=True)
    assert tied["operating_point"]["tp"] == tied["operating_point"]["fp"] == 1
    calls.clear()
    other = evaluator.evaluate_split(engine, dataset, protocol="yolo", review_conf=.8,
                                     review=report, previews=0, task="detect", quiet=True)
    assert other["operating_point"]["conf"] == .8
    assert other["operating_point"]["fn"] == 1 and other["mAP50_95"] == r["mAP50_95"]
    assert '"photo":' not in report.read_text() and "item_5.png" not in report.read_text()
    with pytest.raises(ValueError, match="review_conf"):
        evaluator.evaluate_split(engine, dataset, conf=.5, review_conf=.1)
    with pytest.raises(ValueError, match="target_precision on val"):
        evaluator.evaluate_split(engine, dataset, split="test", target_precision=.5, review=report)


def test_deployment_choice_respects_every_limit_and_handles_ties():
    from sparrow.optimization import _choose

    def candidate(ms, recall, mask=40):
        return dict(point=dict(precision=.95, recall=recall), p95_ms=ms, mask_ap=mask)

    rows = [candidate(10, .7), candidate(4, .6), candidate(9, .7),
            candidate(11, .8), candidate(2, .9, None), {"error": "Unavailable"}]
    assert _choose(rows, .9, 10, 35) is rows[2]
    assert _choose(rows, .9, 1, None) is None
    assert _choose(rows, 1, None, None) is None
    rows[0]["point"]["precision"] = 1.0
    assert _choose(rows, .9, 10, 35) is rows[0]
    assert _choose(rows, .9, 9, 35) is rows[2]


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
    monkeypatch.setattr("sparrow.trainer.run_training", lambda **kwargs: options.update(kwargs))
    assert cli.main(["train", "data=dataset.yaml", "--task", "detect", *args]) == 0
    assert options["resume"] == expected and options["task"] == "detect"


def test_cli_interrupt_reports_standard_exit_code(monkeypatch):
    def interrupt(**kwargs):
        assert kwargs["amp"] is False
        raise KeyboardInterrupt
    monkeypatch.setattr("sparrow.trainer.run_training", interrupt)
    assert cli.main(["train", "data=dataset.yaml", "--no-amp"]) == 130


def test_training_plan_is_read_only(dataset, tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(trainer, "load_sparrow_model", lambda *a, **k: pytest.fail("loaded weights"))
    out = tmp_path / "planned"
    args = ["train", "--data", str(dataset), "--device", "cpu", "--output", str(out),
            "--dry-run", "--jsonl", "--limit-train", "4", "--epochs", "5"]
    assert cli.main(args) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["event"] == "plan" and plan["epochs"] == 5
    assert (plan["train_images"], plan["val_images"]) == (4, 1)
    assert set(plan["splits"]) == {"train", "val"}
    assert not out.exists()
    assert cli.main([*args, "--epochs", "0"]) == 2
    assert json.loads(capsys.readouterr().out)["event"] == "error"


def test_lesson_box_dataset_round_trip_and_split_checks(tmp_path):
    from sparrow._lesson_data import dataset_zip, from_zip, write_dataset

    def item(split, color):
        image = io.BytesIO()
        Image.new("RGB", (40, 30), color).save(image, format="PNG")
        return split, image.getvalue(), [[0, .5, .5, .8, .7]]

    rows = [item("train", "red"), item("train", "blue"), item("val", "orange")]
    root = tmp_path / "lesson"
    first = write_dataset(root, ["cup"], rows)
    names, samples = from_zip(dataset_zip(root))
    assert first == write_dataset(tmp_path / "import", names, samples)
    with pytest.raises(ValueError, match="twice"):
        write_dataset(tmp_path / "duplicate", names, rows[:2] + [item("val", "red")])
    rows[0][2][0][1] = float("nan")
    with pytest.raises(ValueError, match="boxes"):
        write_dataset(tmp_path / "invalid", names, rows)


def test_lesson_accepts_box_exports_and_ignores_test_photos():
    from sparrow._lesson_data import from_zip

    for layout, names, val in [
        ("{split}/{kind}", ["cup"], "valid"),   # Roboflow
        ("{kind}/{split}", {0: "cup"}, "val"),  # CVAT
        ("{kind}/{split}", ["cup"], "val"),     # PreAnnotate
    ]:
        buf = io.BytesIO()
        with ZipFile(buf, "w") as archive:
            archive.writestr("data.yaml", yaml.safe_dump({"names": names}))
            for split in ("train", val, "test"):
                archive.writestr(layout.format(split=split, kind="images") + "/a.jpg", split)
                archive.writestr(layout.format(split=split, kind="labels") + "/a.txt", "0 .5 .5 .4 .4")
        classes, rows = from_zip(buf.getvalue())
        assert classes == ["cup"]
        assert [(group, blob.decode()) for group, blob, _ in rows] == [("train", "train"), ("val", val)]


def test_lesson_preannotate_round_trip(tmp_path):
    from sparrow._lesson_data import dataset_zip, extend_dataset, review_project, reviewed_photos, write_dataset

    def photo(color):
        blob = io.BytesIO()
        Image.new("RGB", (50, 40), color).save(blob, "PNG")
        return blob.getvalue()

    root = tmp_path / "original"
    box = [0, .5, .5, .5, .5]
    original = write_dataset(root, ["cup"], [
        ("train", photo("blue"), [box]), ("train", photo("green"), []), ("val", photo("red"), [box])])
    predict = lambda image: [dict(box=box, score=.91)]
    with pytest.raises(ValueError, match="repeat"):
        review_project(root, original, [photo("red")], predict)
    project, issued, n = review_project(root, original, [photo("yellow"), photo("purple")], predict)
    assert n == 2
    with ZipFile(io.BytesIO(project)) as archive:
        doc = json.loads(archive.read("project.json"))
        photos = {k: archive.read(k) for k in archive.namelist() if k.startswith("images/")}

    def read():
        buf = io.BytesIO()
        with ZipFile(buf, "w") as archive:
            for name, blob in photos.items():
                archive.writestr(name, blob)
            archive.writestr("project.json", json.dumps(doc))
        return reviewed_photos(buf.getvalue(), original, issued)

    first = doc["frames"][0]
    assert not first["checked"] and first["marks"][0]["pending"]
    with pytest.raises(ValueError, match="reviewed"):
        read()
    first["checked"] = True
    with pytest.raises(ValueError, match="dismiss"):
        read()
    first["marks"] = [{"label": "cup", "points": [[0, 0], [.5, .5]]}]
    rows, skipped = read()
    assert skipped == 1 and len(rows) == 1
    dest = tmp_path / "expanded"
    updated = extend_dataset(dest, root, original, rows)
    assert updated["train"][-1]["boxes"] == [[0, .25, .25, .5, .5]]
    assert updated["val"] == original["val"] and len(original["train"]) == 2
    with ZipFile(io.BytesIO(dataset_zip(root))) as old, ZipFile(io.BytesIO(dataset_zip(dest))) as new:
        assert all(old.read(k) == new.read(k) for k in old.namelist())
    photos["images/" + first["name"]] = (root / "val/images" / original["val"][0]["file"]).read_bytes()
    with pytest.raises(ValueError, match="from this run"):
        read()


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


def test_export_report_distinguishes_inference_modes():
    from sparrow.verification import _html

    bench = dict(runs=20, p50_ms=2, p95_ms=3)
    report = dict(
        photos=[], counts=dict(matched=0, class_changes=0, only_source=0, only_export=0),
        input_wh=[640, 640], backend="cpu", fallback=False, confidence=0.25, nms_iou=0.5,
        timing=dict(session_init_ms=2, first_prediction_ms=4, forward=bench, prediction=bench),
    )
    for mode, explanation in [
        ("tta-2view-flip", "photo and its mirror"),
        ("npu-pure-conv", "dense prediction head"),
        ("peak3x3-asymmetric", "Standard"),
    ]:
        page = _html(dict(report, export_variant=mode), {})
        assert explanation in page
        assert ("its mirror" in page) == (mode == "tta-2view-flip")
    assert "its mirror" not in _html(report, {})

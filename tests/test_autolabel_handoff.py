"""Regression checks for the auto-label-to-training handoff."""
import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from sparrow.datasets import resolve_dataset
from sparrow.results import Boxes, Masks, PredictionResult
from sparrow.workflows import autolabel_folder


class _Teacher:
    names = {0: "cat", 1: "dog", 2: "horse"}

    def __init__(self, task):
        self.task = task

    def predict(self, path, **kwargs):
        boxes = Boxes(np.array([[4, 4, 24, 24]], np.float32), np.array([0.9]), np.array([2]), (32, 32))
        masks = None
        if self.task == "segment":
            pixels = np.zeros((1, 32, 32), dtype=bool)
            pixels[:, 4:24, 4:24] = True
            masks = Masks(pixels, (32, 32))
        return [PredictionResult(boxes=boxes, masks=masks, names=self.names, orig_shape=(32, 32), path=path)]


@pytest.mark.parametrize("fmt", ["coco", "yolo"])
@pytest.mark.parametrize("task", ["detect", "segment"])
def test_autolabel_keeps_classes_and_annotations(tmp_path, fmt, task):
    src = tmp_path / "source"
    src.mkdir()
    for i in range(10):
        Image.new("RGB", (32, 32)).save(src / f"{i}.jpg")

    for count in (10, 9):
        report = autolabel_folder(
            _Teacher(task), src, src / "out", classes=["dog", "horse", "cat"], format=fmt, quiet=True,
        )
        ds = resolve_dataset(Path(report["dataset_yaml"]))
        assert ds.class_names == ["dog", "horse", "cat"]
        assert set(ds.splits) == {"train", "val", "test"}
        anns = [
            a for sp in ds.splits.values()
            for a in json.loads(sp.annotations_json.read_text(encoding="utf-8"))["annotations"]
        ]
        assert len(anns) == report["detections"] == report["images"] == count
        assert {a["category_id"] for a in anns} == {1}
        if task == "segment":
            assert ds.has_masks and all(a.get("segmentation") for a in anns)
        if count == 10:
            (src / "9.jpg").unlink()

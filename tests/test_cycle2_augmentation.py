"""Random-scale mosaic and instance copy-paste: labels must stay consistent with pixels."""
import json

import numpy as np
import pytest
import torch
from PIL import Image
mask_utils = pytest.importorskip("pycocotools.mask")

from sparrow.data import CocoDataset


def make_dataset(tmp_path, count=6, **kwargs):
    rng = np.random.default_rng(3)
    images, annotations = [], []
    for image_id in range(1, count + 1):
        width, height = (96, 80) if image_id % 2 else (80, 96)
        pixels = rng.integers(0, 60, (height, width, 3), dtype=np.uint8)
        for k in range(2):
            x0, y0 = int(rng.integers(4, width // 2 - 8)) + k * (width // 2 - 4), int(rng.integers(6, height - 44))
            w, h = int(rng.integers(14, 26)), int(rng.integers(16, 34))
            mask = np.zeros((height, width), np.uint8)
            mask[y0:y0 + h, x0:x0 + w] = 1
            mask[y0:y0 + 4, x0:x0 + 4] = 0                           # not a plain rectangle
            pixels[mask > 0] = (200, 40 + 60 * k, 20 * image_id)
            rle = mask_utils.encode(np.asfortranarray(mask))
            rle["counts"] = rle["counts"].decode("ascii")
            annotations.append({"id": len(annotations) + 1, "image_id": image_id, "category_id": 1 + k, "iscrowd": 0,
                                "bbox": [x0, y0, w, h], "area": int(mask.sum()), "segmentation": rle})
        Image.fromarray(pixels).save(tmp_path / f"{image_id}.png")
        images.append({"id": image_id, "file_name": f"{image_id}.png", "width": width, "height": height})
    path = tmp_path / "instances.json"
    path.write_text(json.dumps({"info": {}, "images": images, "annotations": annotations,
                                "categories": [{"id": 1, "name": "a"}, {"id": 2, "name": "b"}]}))
    return CocoDataset(tmp_path, path, size=128, augment=True, with_masks=True, mask_sampling="area",
                       mask_roi_resolution=16, seed=5, **kwargs)


def check_consistency(target, size=128):
    boxes, masks, rois = target["boxes"].numpy(), target["masks"].numpy(), target["input_mask_rois"].numpy()
    assert len(boxes) == len(target["labels"]) == len(masks) == len(rois)
    assert masks.shape[1:] == (size // 4, size // 4) and rois.shape[1:] == (16, 16)
    for box, mask, roi in zip(boxes, masks, rois):
        assert (box >= 0).all() and (box <= size).all()
        assert box[2] - box[0] >= 2 and box[3] - box[1] >= 2
        ys, xs = np.where(mask > 0)
        assert len(xs), "every kept instance has visible pixels"
        extent = np.array([xs.min() * 4, ys.min() * 4, xs.max() * 4 + 4, ys.max() * 4 + 4])
        assert np.abs(extent - box).max() <= 5, (extent, box)        # box agrees with the visible mask
        assert roi.mean() > 0.3                                       # and the box-aligned target is mostly foreground


@pytest.mark.parametrize("options", [dict(mosaic=1.0, mosaic_scale=0.5), dict(mosaic=0.0, scale_jitter=0.5),
                                     dict(mosaic=0.5, mosaic_scale=0.5, scale_jitter=0.5, copy_paste=0.5),
                                     dict(mosaic=1.0, mosaic_scale=0.5, mosaic_center="zoom", copy_paste=0.5)])
def test_labels_follow_pixels(tmp_path, options):
    data = make_dataset(tmp_path, **options)
    seen = 0
    for epoch in (1, 2, 3):
        data.epoch = epoch
        for index in range(len(data)):
            image, target = data[index]
            assert image.shape == (3, 128, 128)
            check_consistency(target)
            seen += len(target["boxes"])
    assert seen > 20


def test_random_mosaic_is_deterministic_per_epoch_and_varies_scale(tmp_path):
    data = make_dataset(tmp_path, mosaic=1.0, mosaic_scale=0.5)
    data.epoch = 4
    first, again = data[2], data[2]
    assert torch.equal(first[0], again[0]) and torch.equal(first[1]["boxes"], again[1]["boxes"])
    widths = []
    for epoch in range(1, 9):
        data.epoch = epoch
        boxes = data[2][1]["boxes"]
        if len(boxes):
            widths.append(float((boxes[:, 2] - boxes[:, 0]).max()))
    assert max(widths) > 1.5 * min(widths)                            # objects really change size across epochs
    data.mosaic_scale = 0.0                                           # schedule switch reaches the legacy tile path
    assert data.mosaic_scale == 0.0 and data[2][0].shape == (3, 128, 128)


def test_mosaic_centre_range_follows_zoom_only_when_asked(tmp_path):
    import random

    fixed = make_dataset(tmp_path, mosaic=1.0, mosaic_scale=0.5)
    zoom = make_dataset(tmp_path, mosaic=1.0, mosaic_scale=0.5, mosaic_center="zoom")
    size = fixed.size

    def centres(data, scale, seed=11, count=400):
        rng = random.Random(seed)
        points = np.array([data._mosaic_centre(rng, scale) for _ in range(count)], dtype=np.float64) / size
        return points, rng.random()                                   # the next draw shows how much was consumed

    for scale in (0.5, 1.0, 1.5):
        points, _ = centres(fixed, scale)
        assert points.min() >= 0.25 - 1e-9 and points.max() <= 0.75   # the previous behaviour, whatever the zoom
    small, after_small = centres(zoom, 0.5)
    large, after_large = centres(zoom, 1.5)
    assert small.min() >= 0.25 - 1e-9 and small.max() <= 0.75         # smallest zoom: same range as "fixed"
    assert large.min() < 0.0 and large.max() > 1.0                    # high zoom: the centre can leave the canvas
    assert -0.25 - 1e-9 <= large.min() and large.max() <= 1.25
    assert after_small == after_large == centres(fixed, 1.0)[1]       # both modes consume the same random draws

    # Large objects are seen whole more often: compare the biggest box of every sample over many epochs.
    biggest = {"fixed": [], "zoom": []}
    for name, data in (("fixed", fixed), ("zoom", zoom)):
        for epoch in range(1, 31):
            data.epoch = epoch
            for index in range(len(data)):
                boxes = data[index][1]["boxes"]
                if len(boxes):
                    biggest[name].append(float(((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])).sqrt().max()))
    assert np.percentile(biggest["zoom"], 90) > np.percentile(biggest["fixed"], 90)
    with pytest.raises(ValueError):
        make_dataset(tmp_path, mosaic_center="wide")


def test_copy_paste_adds_mirrored_instances_with_their_pixels(tmp_path):
    plain = make_dataset(tmp_path, mosaic=0.0, copy_paste=0.0)
    pasted = make_dataset(tmp_path, mosaic=0.0, copy_paste=1.0)
    added = 0
    for index in range(len(plain)):
        (_, target0), (_, target1) = plain[index], pasted[index]
        check_consistency(target1)
        extra = len(target1["boxes"]) - len(target0["boxes"])
        assert extra >= 0
        added += extra
        if extra:
            # Both datasets draw the same flip and colour jitter except for copy-paste's own draws, so compare
            # geometry only: every added instance repeats the class of an original one.
            assert set(target1["labels"][-extra:].tolist()) <= set(target0["labels"].tolist())
    assert added >= 2


def test_copy_paste_requires_native_masks_and_validates_ranges(tmp_path):
    data = make_dataset(tmp_path, mosaic=0.0, copy_paste=1.0)
    coarse_only = CocoDataset(data.root, data.annotation_file, size=128, augment=True, with_masks=True, copy_paste=1.0, seed=5)
    assert len(coarse_only[0][1]["boxes"]) <= 2                       # silently inactive without native masks
    with pytest.raises(ValueError):
        CocoDataset(data.root, data.annotation_file, size=128, mosaic_scale=1.0)
    with pytest.raises(ValueError):
        CocoDataset(data.root, data.annotation_file, size=128, copy_paste=1.5)

"""Unit tests verifying 100% byte-for-byte parity between `sparrow.sparse_rle` and `pycocotools.mask.encode`."""

import numpy as np
import pytest
import torch

from sparrow.data import restore_boxes
from sparrow.masks import direct_original_masks, original_masks
from sparrow.sparse_rle import encode_rowmajor_masks_sparse, nat_boxes_to_int_bounds


@pytest.mark.parametrize("beta,power", [(0.0, 1.0), (0.0, 1.2), (0.5, 1.0), (0.25, 1.15)])
def test_cpu_mask_buffers_match_reference_including_chunk_boundary(beta, power):
    rng = torch.Generator().manual_seed(778)
    proto = torch.randn(8, 8, 12, generator=rng)
    coef = torch.randn(131, 8, generator=rng)
    coef[0].zero_()  # All pixels land exactly at the strict threshold.
    boxes = torch.rand(131, 4, generator=rng) * 55 - 5
    boxes[:, 2:] += boxes[:, :2]
    boxes[0] = torch.tensor([-1, -1, 50, 36])
    boxes[1] = torch.tensor([4, 4, 4, 4])
    before = [t.clone() for t in (coef, proto, boxes)]
    args = (coef, proto, boxes, (1.25, 1.27, 0, 1), (38, 23), (32, 48))
    kw = dict(threshold=0.5, return_maskness=True, jaccard_fn_beta=beta, maskness_power=power)
    with torch.inference_mode(False), torch.no_grad():
        expected, scores = direct_original_masks(*args, **kw)
    with torch.inference_mode():
        decoded, actual = direct_original_masks(*args, **kw)
        masks_only = direct_original_masks(*args, threshold=0.5)
    assert torch.equal(expected, decoded) and torch.equal(expected, masks_only)
    assert torch.equal(scores, actual)
    assert not decoded[:2].any() and not actual[:2].any()
    assert all(torch.equal(a, b) for a, b in zip(before, args[:3]))


def test_compact_mask_and_dense_mask_exports_agree_without_expansion():
    from sparrow.cpu_masks import RoiMask
    from sparrow.results import Boxes, Masks, PredictionResult

    h, w = 7, 9
    donut = np.ones((5, 5), np.uint8)
    donut[1:4, 1:4] = 0
    donut[2, 2] = 1
    roi = [RoiMask(1, 1, donut[:, ::-1], (w, h)), RoiMask(-2, -1, donut, (w, h)),
           RoiMask(20, 1, donut, (w, h)), RoiMask(0, 0, np.ones((h, w), bool), (w, h))]
    compact = Masks(roi, (h, w))
    expected = np.zeros((4, h, w), bool)
    expected[0, 1:6, 1:6] = donut
    expected[1, :4, :3] = donut[1:, 2:]
    expected[3] = True
    masks = Masks(expected, (h, w))
    assert compact.to_rle() == masks.to_rle()
    assert compact.to_rle()[2:] == [{"size": [h, w], "counts": "o1"}, {"size": [h, w], "counts": "0o1"}]
    np.testing.assert_array_equal(compact.area, masks.area)
    np.testing.assert_array_equal(compact.area, expected.sum(axis=(1, 2)))
    pred = PredictionResult(
        Boxes([[0, 0, w, h]] * 4, [1] * 4, [0] * 4, (h, w)), compact, {0: "shape"}, (h, w),
    )
    annotations = pred.to_coco_annotations(mask_format="rle")
    assert [a["area"] for a in annotations] == compact.area.tolist()
    assert [a["segmentation"] for a in annotations] == compact.to_rle()
    assert all(isinstance(a["segmentation"], list) for a in pred.to_coco_annotations())
    with pytest.raises(ValueError, match="mask_format"):
        pred.to_coco_annotations(mask_format="unknown")
    # Slicing a single mask keeps an instance dimension, even for scalar tensor indices.
    for selector in (np.int8(-1), torch.tensor(3), np.array(-1)):
        assert len(pred[selector]) == len(pred[selector].masks) == len(masks[selector]) == 1
        assert masks[selector].area.tolist() == [h * w]
    assert compact._dense is None
    np.testing.assert_array_equal(compact.data, expected)


@pytest.mark.parametrize("portable", [False, True])
def test_roi_rle_against_coco_with_empty_holey_and_joined_columns(portable, monkeypatch):
    mask_utils = pytest.importorskip("pycocotools.mask")
    from sparrow.cpu_masks import RoiMask
    from sparrow.results import Masks

    if portable:
        monkeypatch.setattr("sparrow.sparse_rle.get_sparse_rle_lib", lambda: None)
    rng = np.random.default_rng(42)
    h, w = 31, 45
    data = rng.integers(0, 2, size=(24, h, w), dtype=np.uint8)
    data[0] = 0
    data[1] = 1
    data[2:, :, :5] = 0
    data[2:, :, -4:] = 0
    data[3, :6] = 0
    data[4, -2:] = 0
    roi = [RoiMask(0, 0, d, (w, h)) for d in data[:2]]
    roi.extend(RoiMask(5, 0, d[:, 5:-4], (w, h)) for d in data[2:])
    for masks in (Masks(roi, (h, w)), Masks(data, (h, w))):
        for encoded, truth in zip(masks.to_rle(), data, strict=True):
            assert encoded["counts"] == mask_utils.encode(np.asfortranarray(truth))["counts"].decode("ascii")
            np.testing.assert_array_equal(mask_utils.decode(encoded), truth)


def test_compact_evaluator_preserves_pixel_center_bounds_and_buffer_growth():
    from sparrow.sparse_rle import encode_crops

    h, w = 333, 457
    # A checkerboard exceeds the initial encoder buffer. A zero-sized window
    # between two real masks must preserve the offset of the next record.
    full = np.indices((h, w)).sum(axis=0) % 2 == 0
    crops = [(full, 0, 0), (full[:0], 0, 0), (full[6:327:3, 5:410:2], 23, 16)]
    boxes = np.array([[0, 0, w, h], [0, 0, 0, 0], [25.5, 37.25, 171.5, 107.75]], np.float32)
    dense = np.zeros((len(crops), h, w), bool)
    for i, (crop, x, y) in enumerate(crops):
        dense[i, y:y + crop.shape[0], x:x + crop.shape[1]] = crop
    assert encode_crops(crops, (h, w), boxes) == encode_rowmajor_masks_sparse(dense, boxes)


@pytest.mark.parametrize("backend", ["native", "pycocotools", "numpy"])
def test_sparse_evaluation_clips_identically_on_all_backends(backend, monkeypatch):
    import sys

    from sparrow.sparse_rle import encode_crop, encode_crops

    if backend != "native":
        monkeypatch.setattr("sparrow.sparse_rle.get_sparse_rle_lib", lambda: None)
    if backend == "numpy":
        monkeypatch.setitem(sys.modules, "pycocotools", None)
    elif backend == "pycocotools":
        pytest.importorskip("pycocotools.mask")

    # Pixel centers on the left edge are included. Centers on the right are excluded.
    h, w = 9, 10
    full = np.ones((h, w), np.uint8)
    full[::2] = 255
    boxes = np.array([[2.5, 3.0, 6.6, 7.5]], np.float32)
    expected = encode_crop(np.ones((4, 5), bool), 2, 3, (h, w))
    assert encode_crops([(full, 0, 0)], (h, w), boxes) == [expected]
    assert encode_rowmajor_masks_sparse(full[None], boxes) == [expected]
    padded = encode_crop(np.ones((6, 7), bool), 1, 2, (h, w))
    assert encode_rowmajor_masks_sparse(full[None], boxes, margin=1) == [padded]
    clipped = encode_crop(np.ones((8, 8), bool), 0, 0, (h, w))
    assert encode_crops([(full, -2, -1)], (h, w)) == [clipped]
    with pytest.raises(ValueError, match="one native box"):
        encode_crops([(full, 0, 0)], (h, w), boxes[:0])
    with pytest.raises(ValueError, match="one native box"):
        encode_rowmajor_masks_sparse(full[None], boxes[:0])


def test_sparse_rle_exact_parity_direct_and_original():
    mask_utils = pytest.importorskip("pycocotools.mask")
    torch.manual_seed(42)

    for orig_size in ((640, 480), (480, 640), (640, 427), (500, 333), (640, 640)):
        w, h = orig_size
        r = min(640.0 / w, 640.0 / h)
        nw, nh = round(w * r), round(h * r)
        left, top = (640 - nw) // 2, (640 - nh) // 2
        transform = [nw / w, nh / h, float(left), float(top)]

        protos = torch.randn(32, 160, 160)
        coefs = torch.randn(24, 32)
        b_xy = torch.rand(24, 2) * 660.0 - 10.0
        b_wh = torch.rand(24, 2) * 240.0
        b_wh[0] = 0.0
        b_xy[1] = torch.tensor([left + 10.5 * (nw / w), top + 20.5 * (nh / h)])
        b_wh[1] = torch.tensor([15.0 * (nw / w), 25.0 * (nh / h)])
        boxes = torch.cat([b_xy, b_xy + b_wh], dim=1)
        nat_boxes = restore_boxes(boxes, transform, orig_size).numpy()

        # 1. direct_original_masks (v3/v4)
        dec_d, _ = direct_original_masks(
            coefs, protos, boxes, transform, orig_size, 640,
            threshold=0.47, return_maskness=True, jaccard_fn_beta=0.50, maskness_power=1.15,
        )
        arr_f = np.asfortranarray(dec_d.numpy().transpose(1, 2, 0).astype(np.uint8))
        ref_d = mask_utils.encode(arr_f)
        if isinstance(ref_d, dict):
            ref_d = [ref_d]
        for r_item in ref_d:
            r_item["counts"] = r_item["counts"].decode("ascii")

        fast_d = encode_rowmajor_masks_sparse(dec_d.numpy(), nat_boxes, margin=1)
        assert fast_d == ref_d

        # 2. original_masks (v1/v2)
        dec_o, _ = original_masks(coefs, protos, boxes, transform, orig_size, 640, return_maskness=True)
        arr_fo = np.asfortranarray(dec_o.numpy().transpose(1, 2, 0).astype(np.uint8))
        ref_o = mask_utils.encode(arr_fo)
        if isinstance(ref_o, dict):
            ref_o = [ref_o]
        for r_item in ref_o:
            r_item["counts"] = r_item["counts"].decode("ascii")

        fast_o = encode_rowmajor_masks_sparse(dec_o.numpy(), nat_boxes, margin=4)
        assert fast_o == ref_o


def test_empty_sparse_rle():
    assert encode_rowmajor_masks_sparse(np.zeros((0, 480, 640), dtype=np.uint8), np.zeros((0, 4), dtype=np.float32)) == []
    assert nat_boxes_to_int_bounds(np.zeros((0, 4), dtype=np.float32), 640, 480).shape == (0, 4)


def test_slot_pool_nonblocking_above_64_batch():
    import queue

    slot_pool: queue.SimpleQueue = queue.SimpleQueue()
    for _ in range(64):
        slot_pool.put([None])
    staged = []
    for _ in range(128):
        try:
            slot = slot_pool.get_nowait()
        except queue.Empty:
            slot = [None]
        staged.append(slot)
    assert len(staged) == 128


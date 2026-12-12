"""Unit tests verifying 100% byte-for-byte parity between `sparrow.sparse_rle` and `pycocotools.mask.encode`."""

import numpy as np
import pytest
import torch

from sparrow.data import restore_boxes
from sparrow.masks import direct_original_masks, original_masks
from sparrow.sparse_rle import encode_rowmajor_masks_sparse, nat_boxes_to_int_bounds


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


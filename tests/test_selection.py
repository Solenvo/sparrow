import numpy as np
import pytest
import torch
from torchvision.ops import batched_nms

from sparrow.selection import nms_indices, nms_vote, nms_vote_torch


def test_class_aware_suppression_matches_torchvision():
    rng = np.random.default_rng(4381)
    low = rng.uniform(0, 300, (300, 2)).astype(np.float32)
    high = low + rng.uniform(1, 100, (300, 2)).astype(np.float32)
    boxes = np.concatenate([low, high], 1)
    scores = rng.permutation(np.arange(1, 301)).astype(np.float32) / 300
    classes = rng.integers(0, 4, 300).astype(np.float32)
    detections = np.column_stack([boxes, scores, classes])
    expected = batched_nms(torch.from_numpy(boxes), torch.from_numpy(scores),
                           torch.from_numpy(classes), .6).numpy()[:100]
    np.testing.assert_array_equal(nms_indices(detections, .6, 100), expected)


def test_duplicates_class_boundaries_ties_and_empty():
    detections = np.array([[0, 0, 10, 10, .9, 0], [0, 0, 10, 10, .9, 0],
                           [0, 0, 10, 10, .8, 1], [20, 20, 30, 30, .7, 0]], np.float32)
    np.testing.assert_array_equal(nms_indices(detections), [0, 2, 3])
    np.testing.assert_array_equal(nms_indices(detections, max_detections=2), [0, 2])
    assert nms_indices(np.zeros((0, 6), np.float32)).shape == (0,)
    with pytest.raises(ValueError):
        nms_indices(detections, 0)


def test_nms_vote_v4_numpy_torch_parity():
    rng = np.random.default_rng(7719)
    low = rng.uniform(0, 200, (120, 2)).astype(np.float32)
    high = low + rng.uniform(20, 80, (120, 2)).astype(np.float32)
    boxes = np.concatenate([low, high], 1)
    scores = rng.uniform(0.05, 0.95, 120).astype(np.float32)
    classes = rng.integers(0, 3, 120).astype(np.float32)
    coefs = rng.standard_normal((120, 32)).astype(np.float32)
    dets = np.column_stack([boxes, scores, classes])

    k_np, b_np, c_np, s_np = nms_vote(
        dets, coefs, iou_threshold=0.6, max_detections=50,
        vote_iou=0.65, vote_power=4.0, coef_vote_iou=0.75, coef_vote_power=6.0,
        vote_iou_power=4.0, cluster_prior_alpha=0.03, return_scores=True,
    )
    k_pt, b_pt, c_pt, s_pt = nms_vote_torch(
        torch.from_numpy(boxes), torch.from_numpy(scores), torch.from_numpy(classes),
        torch.from_numpy(coefs), iou_threshold=0.6, max_detections=50,
        vote_iou=0.65, vote_power=4.0, coef_vote_iou=0.75, coef_vote_power=6.0,
        vote_iou_power=4.0, cluster_prior_alpha=0.03, return_scores=True,
    )
    np.testing.assert_array_equal(k_np, k_pt.numpy())
    np.testing.assert_allclose(b_np, b_pt.numpy(), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(c_np, c_pt.numpy(), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(s_np, s_pt.numpy(), rtol=1e-6, atol=1e-6)


def test_onnx_runtime_low_score_vote_preserves_geometry_and_masks():
    from sparrow.onnx_runtime import nms_and_decode_onnx_numpy

    dets = np.array(
        [
            [
                [100.0, 120.0, 260.0, 300.0, 0.002, 0.0],
                [420.0, 420.0, 520.0, 520.0, 0.0015, 1.0],
            ]
        ],
        dtype=np.float32,
    )
    coefs = np.zeros((1, 2, 32), dtype=np.float32)
    coefs[0, 0, 0] = 6.0
    coefs[0, 1, 0] = 6.0
    protos = np.zeros((1, 32, 160, 160), dtype=np.float32)
    protos[0, 0, :, :] = -1.0
    protos[0, 0, 40:65, 35:55] = 1.0

    boxes, scores, labels, masks = nms_and_decode_onnx_numpy(
        dets,
        coefs,
        protos,
        (1.0, 1.0, 0.0, 0.0),
        (640, 640),
        imgsz=640,
        conf_thres=0.0018,
        iou_thres=0.65,
        max_det=100,
        want_masks=True,
    )
    assert len(boxes) == 1
    np.testing.assert_allclose(boxes[0], [100.0, 120.0, 260.0, 300.0], rtol=1e-5, atol=1e-5)
    assert float(scores[0]) == pytest.approx(0.002, rel=1e-5)
    assert int(labels[0]) == 0
    full_mask = masks[0].to_full()
    fg_frac = float(full_mask[120:300, 100:260].mean())
    assert 0.05 < fg_frac < 0.50


import numpy as np
import pytest
import torch
from torchvision.ops import batched_nms

from sparrow.selection import nms_indices, nms_vote, nms_vote_torch


def test_high_recall_keeps_instance_rows_aligned_and_skips_padding():
    from sparrow.backends import _high_recall_masks
    from sparrow.results import Masks

    raw = {
        "one": {
            "boxes": torch.tensor([[[0., 0., 12., 3.], [1., 5., 8., 10.], [1., 5., 8., 10.], [9., 5., 15., 11.]]]),
            "logits": torch.tensor([[[9., -20.], [4., -20.], [3., -20.], [-20., 2.]]]),
            "coefficients": torch.ones(1, 4, 1),
        },
        "prototypes": torch.ones(1, 1, 4, 4),
    }
    args = (raw, [(1., 1., 0., 4.)], [(16, 8)], (16, 16), 0.001, 0.60, 2)
    boxes, scores, classes, crops = _high_recall_masks(*args)[0]
    np.testing.assert_allclose(boxes, [[1, 1, 8, 6], [9, 1, 15, 7]])
    assert classes.tolist() == [0, 1]
    b, s, c, masks, quality = _high_recall_masks(*args, return_mask_scores=True)[0]
    for left, right in zip((b, s, c, masks), (boxes, scores, classes, [m.to_full() for m in crops])):
        np.testing.assert_array_equal(left, right)
    assert masks.sum(axis=(1, 2)).tolist() == [35, 36]
    np.testing.assert_allclose(quality, scores * torch.sigmoid(torch.tensor(1.)).item() ** 1.15, rtol=1e-5)
    *_, windows, scores_roi = _high_recall_masks(*args, return_mask_scores=True, compact_masks=True)[0]
    np.testing.assert_array_equal(scores_roi, quality)
    assert sum(m.mask.size for m in windows) == 71
    np.testing.assert_array_equal(Masks(windows, (8, 16)).data, masks)
    np.testing.assert_array_equal(Masks(crops, (8, 16))[[1, 0]].conf, quality[::-1])
    raw["one"]["logits"].fill_(-20.)
    assert _high_recall_masks(*args, return_mask_scores=True)[0][3].shape == (0, 8, 16)


def test_duplicate_silhouettes_do_not_suppress_distinct_boxes():
    from sparrow.backends import _high_recall_masks

    proto = torch.full((1, 1, 4, 4), -2.)
    proto[..., 1:3] = 2.
    raw = {
        "one": {
            "boxes": torch.tensor([[[0., 0., 12., 16.], [4., 0., 16., 16.]]]),
            "logits": torch.tensor([[[4.], [2.]]]),
            "coefficients": torch.ones(1, 2, 1),
        },
        "prototypes": proto,
    }
    boxes, scores, _, masks, quality = _high_recall_masks(
        raw, [(1., 1., 0., 0.)], [(16, 16)], (16, 16), 0.001, 0.60, 2, return_mask_scores=True
    )[0]
    np.testing.assert_allclose(boxes, raw["one"]["boxes"][0])
    np.testing.assert_array_equal(masks[0], masks[1])
    assert scores[0] > scores[1] > 0 and quality[0] > quality[1] == 0


def test_low_score_single_vote_does_not_shrink_coefficients():
    from sparrow.backends import decode_raw_output

    raw = {"boxes": torch.tensor([[[0., 0., 4., 4.], [6., 6., 9., 9.]]]),
           "logits": torch.full((1, 2, 1), -5.), "coefficients": torch.ones(1, 2, 1)}
    boxes, _, _, coefficients = decode_raw_output(raw, conf_thres=0.001)[0]
    torch.testing.assert_close(boxes, raw["boxes"][0])
    torch.testing.assert_close(coefficients, raw["coefficients"][0])


def test_rectangular_mask_vote_and_decode_use_input_height():
    from sparrow.cpu_masks import decode_roi_masks
    from sparrow.selection import proto_silhouette_iou_torch

    boxes = torch.tensor([[0., 0., 64., 16.], [0., 0., 64., 32.]])
    coefs = torch.ones(2, 1)
    proto = torch.ones(1, 8, 16)
    proto[:, 4:] = -1
    overlap = proto_silhouette_iou_torch(coefs, proto, boxes, (32, 64))
    torch.testing.assert_close(overlap, torch.ones_like(overlap))
    masks = decode_roi_masks(coefs.numpy(), proto.numpy(), boxes.numpy(), (1, 1, 0, 0), (64, 32), (32, 64))
    np.testing.assert_array_equal(masks[0].to_full(), masks[1].to_full())
    assert masks[1].to_full().sum() == 64 * 16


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


def test_pillow_decodes_mask_logits_at_pixel_centres(monkeypatch):
    import sys

    from sparrow.onnx_runtime import nms_and_decode_onnx_numpy

    monkeypatch.setitem(sys.modules, "cv2", None)
    boxes = np.array([[[0.6, 0.6, 3.6, 3.6, 0.9, 0]]], dtype=np.float32)
    coefs = np.ones((1, 1, 1), dtype=np.float32)
    prototypes = np.array([[[[-1, 4], [-1, 4]]]], dtype=np.float32)
    _, _, _, masks = nms_and_decode_onnx_numpy(
        boxes, coefs, prototypes, (1, 1, 0, 0), (4, 4), imgsz=4,
    )
    expected = np.zeros((4, 4), dtype=bool)
    expected[1:, 1:] = True  # First included column has logit 0.25 after interpolation.
    np.testing.assert_array_equal(masks[0].to_full(), expected)

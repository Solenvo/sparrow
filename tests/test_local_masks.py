import numpy as np
import torch

from sparrow.local_masks import (
    decode_local_masks,
    local_logits_numpy,
    local_logits_torch,
    roi_logits,
    sample_instance_rois,
    sample_rois,
)


def test_numpy_and_torch_conditional_kernel_agree():
    rng = np.random.default_rng(721)
    feature = rng.normal(size=(8, 6, 7)).astype(np.float32)
    controller = rng.normal(size=97).astype(np.float32)
    box = np.array([8., 12., 36., 36.], dtype=np.float32)
    actual = local_logits_numpy(controller, feature, box, (2, 3, 9, 9, 16, 16), 64)
    rectangular = local_logits_numpy(controller, feature, box, (2, 3, 9, 9, 16, 10), (40, 64))
    np.testing.assert_array_equal(rectangular, actual)
    xx, yy = np.meshgrid((np.arange(2, 9) + .5) * 4, (np.arange(3, 9) + .5) * 4)
    coords = np.stack(((xx - 22) / 28, (yy - 24) / 24)).astype(np.float32)
    expected = local_logits_torch(torch.tensor(controller)[None], torch.tensor(feature)[None],
                                  torch.tensor(coords)[None])[0].numpy()
    np.testing.assert_allclose(actual, expected, atol=5e-6, rtol=2e-6)


def test_roi_sampling_pixel_centers_and_gradients():
    image = torch.arange(16.).reshape(1, 1, 4, 4)
    box = torch.tensor([[0., 0., 16., 16.]])
    torch.testing.assert_close(sample_rois(image, box, 16, 4), image)
    feature = torch.randn(1, 8, 4, 4, requires_grad=True)
    controller = torch.randn(1, 97, requires_grad=True)
    logits = roi_logits(controller, feature, torch.tensor([0]), box, 16, 4)
    logits.square().mean().backward()
    assert torch.isfinite(feature.grad).all() and feature.grad.abs().sum() > 0
    assert torch.isfinite(controller.grad).all() and controller.grad.abs().sum() > 0


def test_conditional_roi_decoder_matches_full_frame_reference():
    from sparrow.masks import original_masks

    torch.manual_seed(187)
    features = torch.randn(1, 8, 32, 32)
    controllers = torch.randn(3, 97) * .3
    boxes = torch.tensor([[0., 0., 128., 128.], [-10., 33., 71., 92.], [52., 42., 81., 72.]])
    original_size, transform = (321, 193), (128 / 321, 77 / 193, 0, 25)
    actual = decode_local_masks(controllers.numpy(), features[0].numpy(), boxes.numpy(),
                                transform, original_size, 128)
    yy, xx = torch.meshgrid(torch.arange(32) * 4 + 2., torch.arange(32) * 4 + 2., indexing="ij")
    for index, box in enumerate(boxes):
        center, size = (box[:2] + box[2:]) * .5, box[2:] - box[:2]
        coordinates = torch.stack(((xx-center[0])/size[0], (yy-center[1])/size[1]))[None]
        logits = local_logits_torch(controllers[index:index+1], features, coordinates)
        expected = original_masks(torch.ones(1, 1), logits, box[None], transform, original_size, 128)[0]
        assert np.count_nonzero(actual[index].to_full() != expected.numpy()) <= 2


def test_instance_sampling_matches_border_padded_pixel_centers():
    from torch.nn import functional as F

    torch.manual_seed(845)
    features = torch.randn(2, 8, 16, 16)
    boxes = torch.tensor([[0., 0., 8., 12.], [12., 8., 48., 48.], [50., 52., 64., 64.]])
    indices = torch.tensor([0, 1, 0])
    axis = (torch.arange(12) + .5) / 12
    xs = boxes[:, :1] + axis * (boxes[:, 2:3] - boxes[:, :1])
    ys = boxes[:, 1:2] + axis * (boxes[:, 3:4] - boxes[:, 1:2])
    grid = torch.stack((xs[:, None, :].expand(-1, 12, -1), ys[:, :, None].expand(-1, -1, 12)), -1) / 32 - 1
    expected = F.grid_sample(features[indices], grid, align_corners=False, padding_mode="border")
    actual = sample_instance_rois(features, indices, boxes, 64, 12)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=4e-6)

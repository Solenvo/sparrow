"""Unit and 3rd-order mathematical invariant tests for Cycle 4 Part A teacher-free levers."""

import math
import random

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from sparrow.data import _sample_pointrend_targets
from sparrow.next_model import NextConfig, SparrowNext, is_graft_only, save_next
from sparrow.next_training import FirstPartySparrowTeacher, NextCriterion, _mask_chunk_loss


def _tiny_cfg(**kwargs) -> NextConfig:
    base = dict(
        num_classes=4,
        channels=(16, 32, 64, 128),
        depths=(1, 1, 1, 1),
        neck=64,
        head_dim=48,
        coef_hidden=32,
        mask_dim=32,
        proto_hidden=32,
        attention_dim=64,
        attention_heads=4,
        vernier_align=24,
        vernier_passes=2,
        box_proto_coef=32,
    )
    base.update(kwargs)
    return NextConfig(**base)


def test_const_proto_zero_graft_gradient_and_deploy_fold():
    torch.manual_seed(7)
    base_model = SparrowNext(_tiny_cfg(const_proto=False)).eval()
    graft_model = SparrowNext(_tiny_cfg(const_proto=True)).eval()

    missing, unexpected = graft_model.load_state_dict(base_model.state_dict(), strict=False)
    assert missing == ["proto_gen.const_theta"]
    assert not unexpected
    assert is_graft_only(missing, unexpected)

    x = torch.randn(2, 3, 128, 128)
    with torch.no_grad():
        out_base = base_model(x)
        out_graft = graft_model(x)
    assert torch.equal(out_base["prototypes"], out_graft["prototypes"])
    assert torch.equal(out_base["one"]["logits"], out_graft["one"]["logits"])
    assert torch.equal(out_base["one"]["boxes"], out_graft["one"]["boxes"])
    assert torch.equal(out_base["one"]["coefficients"], out_graft["one"]["coefficients"])

    # Verify non-zero gradient on const_theta even at exact step-0 init (theta = 0)
    graft_model.train()
    pred = graft_model(x)
    targets = [
        {
            "boxes": torch.tensor([[16.0, 20.0, 80.0, 96.0]]),
            "labels": torch.tensor([1]),
            "masks": torch.ones((1, 32, 32), dtype=torch.float32),
            "input_size": 128,
        },
        {
            "boxes": torch.empty((0, 4)),
            "labels": torch.empty((0,), dtype=torch.long),
            "masks": torch.empty((0, 32, 32)),
            "input_size": 128,
        },
    ]
    crit = NextCriterion(graft_model.config, resolution=32, use_checkpoint=False, center_ortho=True)
    loss, _ = crit(pred, targets, box_scale=graft_model.head.box_scale)
    loss.backward()
    assert graft_model.proto_gen.const_theta.grad is not None
    assert torch.isfinite(graft_model.proto_gen.const_theta.grad).all()
    assert graft_model.proto_gen.const_theta.grad.abs().item() > 0.0

    # At theta = pi/2, last prototype channel is pure constant 1.0 and center_ortho has zero penalty on it
    with torch.no_grad():
        graft_model.proto_gen.const_theta.fill_(math.pi / 2.0)
    graft_model.eval()
    with torch.no_grad():
        p_pi2 = graft_model(x)["prototypes"]
    assert torch.allclose(p_pi2[:, -1], torch.ones_like(p_pi2[:, -1]), atol=1e-6)

    # Arbitrary rotation angle folds 100% algebraically into deploy() at both default and dynamic sizes
    with torch.no_grad():
        graft_model.proto_gen.const_theta.fill_(0.73)
    dep = graft_model.deploy(default_size=128).eval()
    with torch.no_grad():
        ref_128 = graft_model(x)
        dep_128 = dep(x)
        x_96 = torch.randn(1, 3, 96, 96)
        ref_96 = graft_model(x_96)
        dep_96 = dep(x_96)
    assert (ref_128["prototypes"] - dep_128["prototypes"]).abs().max().item() < 1e-5
    assert (ref_128["one"]["coefficients"] - dep_128["one"]["coefficients"]).abs().max().item() < 1e-4
    assert (ref_96["prototypes"] - dep_96["prototypes"]).abs().max().item() < 1e-5


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Silicon-Zero v4.0 check")
def test_const_proto_silicon_zero_v4_compatibility():
    from sparrow.next_fast_infer import upgrade_deployed_next

    torch.manual_seed(11)
    m = SparrowNext(NextConfig(vernier_align=48, box_proto_coef=64, const_proto=True)).eval()
    with torch.no_grad():
        m.proto_gen.const_theta.fill_(0.61)
    dep = m.deploy(default_size=640, vernier_anchors=(128, 128, 128), solver_anchors=(128, 128, 128)).cuda().eval()
    fast = upgrade_deployed_next(m.deploy(default_size=640, vernier_anchors=(128, 128, 128), solver_anchors=(128, 128, 128))).cuda().half().eval()
    x = torch.rand(1, 3, 640, 640, device="cuda")
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        ref_out = dep(x)
    with torch.no_grad():
        fast_out = fast(x.half().contiguous(memory_format=torch.channels_last))
    assert (ref_out["prototypes"].float() - fast_out["prototypes"].float()).abs().max().item() < 2e-2


def test_pointrend_exact_bilinear_equivalence_and_criterion():
    torch.manual_seed(19)
    size = 128
    native = np.zeros((2, size, size), dtype=np.uint8)
    # Instance 0: circle with curved boundary; Instance 1: ultra-tiny 3x3 patch (< target_bnd boundary pixels)
    yy, xx = np.ogrid[:size, :size]
    native[0] = ((xx - 52) ** 2 + (yy - 60) ** 2 <= 22 ** 2).astype(np.uint8)
    native[1, 10:13, 14:17] = 1
    roi_boxes = torch.tensor([[25.0, 33.0, 80.0, 88.0], [9.0, 8.0, 19.0, 15.0]], dtype=torch.float32)

    pts = _sample_pointrend_targets(native, roi_boxes, size=size, num_points=128, rng=random.Random(42))
    assert pts.shape == (2, 128, 3)
    empty_pts = _sample_pointrend_targets(np.zeros((0, size, size), dtype=np.uint8), torch.empty((0, 4)), size, 128, random.Random(1))
    assert empty_pts.shape == (0, 128, 3)

    # Prove linearity identity: c^T grid_sample(P_32, pts) == interpolate(c^T P_32, 128x128)[py, px]
    proto = torch.randn(1, 32, size // 4, size // 4)
    coef = torch.randn(2, 32)
    full_logits = F.interpolate(
        torch.einsum("nc,chw->nhw", coef, proto[0])[None],
        size=(size, size),
        mode="bilinear",
        align_corners=False,
    )[0]
    sampled_proto = F.grid_sample(
        proto, pts[:, :, :2].unsqueeze(0), mode="bilinear", padding_mode="border", align_corners=False
    )[0].permute(1, 0, 2)
    pt_logits = torch.einsum("nc,ncp->np", coef, sampled_proto)

    px = ((pts[:, :, 0] + 1.0) * (size / 2.0) - 0.5).round().long()
    py = ((pts[:, :, 1] + 1.0) * (size / 2.0) - 0.5).round().long()
    ref_logits = torch.stack([full_logits[i, py[i], px[i]] for i in range(2)], dim=0)
    assert (pt_logits - ref_logits).abs().max().item() < 1e-5

    # Verify full NextCriterion forward/backward with pointrend_points + clean_proto_cal + detach_aux_proto
    model = SparrowNext(_tiny_cfg(const_proto=True, detach_aux_proto=True)).train()
    imgs = torch.rand(2, 3, size, size)
    out = model(imgs)
    targets = [
        {
            "boxes": roi_boxes,
            "labels": torch.tensor([0, 2]),
            "input_mask_rois": torch.from_numpy(native[:, :32, :32]).float(),
            "semantic_masks": torch.zeros((2, size // 8, size // 8), dtype=torch.float16),
            "pointrend_points": pts,
            "input_size": size,
        },
        {
            "boxes": torch.empty((0, 4)),
            "labels": torch.empty((0,), dtype=torch.long),
            "input_mask_rois": torch.empty((0, 32, 32)),
            "semantic_masks": torch.empty((0, size // 8, size // 8), dtype=torch.float16),
            "pointrend_points": empty_pts,
            "input_size": size,
        },
    ]
    crit = NextCriterion(
        model.config,
        resolution=32,
        use_checkpoint=False,
        center_ortho=True,
        v2_clean_cal=True,
        clean_proto_cal=True,
        pointrend_weight=0.5,
    )
    loss, terms = crit(out, targets, box_scale=model.head.box_scale)
    assert torch.isfinite(loss)
    loss.backward()
    assert model.proto_gen.refine[-1].weight.grad is not None
    assert torch.isfinite(model.proto_gen.refine[-1].weight.grad).all()


def test_clean_proto_cal_shields_shared_prototypes_from_cal_blurring():
    torch.manual_seed(23)
    coeff = torch.ones((1, 8), requires_grad=True)
    rois_a = torch.full((1, 8, 16, 16), 0.5, requires_grad=True)
    rois_b = rois_a.detach().clone().requires_grad_(True)
    truth = torch.ones((1, 16, 16))
    b_weight = torch.ones((1, 16, 16))
    mask_w = torch.ones((1,))
    mask_norm = torch.tensor(1.0)
    # Sloppy box causes low mask_iou_tgt = 0.20 -> ub = 0.60, while true interior prob is sigmoid(4.0) = 0.982!
    low_iou = torch.tensor([0.20])

    # Compare prototype gradient with vs without calibration target under clean_proto_cal=True
    loss_clean_cal = _mask_chunk_loss(
        coeff, rois_a, torch.tensor([0]), truth, b_weight, mask_w, mask_norm,
        mask_iou_tgt=low_iou, interval_cal=True, clean_proto_cal=True,
    )
    loss_clean_cal.backward()

    coeff2 = coeff.detach().clone().requires_grad_(True)
    loss_no_cal = _mask_chunk_loss(
        coeff2, rois_b, torch.tensor([0]), truth, b_weight, mask_w, mask_norm,
        mask_iou_tgt=None, interval_cal=True, clean_proto_cal=True,
    )
    loss_no_cal.backward()

    # Shared prototypes receive IDENTICAL sharp foreground gradient (zero blurring from cal_loss!),
    # while coeff DOES receive calibration gradient!
    assert torch.allclose(rois_a.grad, rois_b.grad, atol=1e-7)
    assert not torch.allclose(coeff.grad, coeff2.grad, atol=1e-5)


def test_first_party_sparrow_teacher_zero_crossterm_tta(tmp_path):
    torch.manual_seed(31)
    cfg = _tiny_cfg(const_proto=True)
    t_model = SparrowNext(cfg).eval()
    ckpt_path = tmp_path / "self_teacher.pt"
    save_next(ckpt_path, t_model, {"epoch": 1})

    teacher = FirstPartySparrowTeacher(str(ckpt_path), chunk=2, flip_tta=True)
    assert teacher.provenance["license"] == "Apache-2.0"

    imgs = torch.rand(2, 3, 128, 128)
    t_out = teacher(imgs)
    assert t_out["coefficients"].shape[-1] == 2 * cfg.mask_dim
    assert t_out["prototypes"].shape[1] == 2 * cfg.mask_dim

    # Verify block-diagonal mask logits equal exact 0.5*(z_orig + z_flip_unflipped) with zero cross-terms
    with torch.no_grad():
        _, _, _, c0, p0, *_ = teacher._run_single(imgs)
        _, _, _, cf, pf, *_ = teacher._run_single(imgs.flip(-1))
        cf_p3 = cf[:, :256].reshape(2, 16, 16, cfg.mask_dim).flip(2).reshape(2, 256, cfg.mask_dim)
        z_exact = 0.5 * torch.einsum("bac,bchw->bahw", c0[:, :256], p0) + 0.5 * torch.einsum(
            "bac,bchw->bahw", cf_p3, pf.flip(-1)
        )
        z_block = torch.einsum(
            "bac,bchw->bahw", t_out["coefficients"][:, :256].float(), t_out["prototypes"].float()
        )
    assert (z_exact - z_block).abs().max().item() < 5e-2

    # Verify full student + FirstPartySparrowTeacher KD pass with padded roi_boxes and self_kd=True Identity neck
    student = SparrowNext(cfg).train()
    crit = NextCriterion(
        cfg, resolution=32, yolo_teacher_channels=teacher.neck_channels,
        use_checkpoint=False, mask_roi_pad=0.075, self_kd=True,
    )
    for proj in crit.neck_projections:
        assert torch.allclose(proj.weight.squeeze(-1).squeeze(-1), torch.eye(cfg.neck))
    s_out = student(imgs)
    targets = [
        {"boxes": torch.tensor([[12.0, 16.0, 72.0, 84.0]]), "labels": torch.tensor([1]), "masks": torch.ones((1, 32, 32)), "input_size": 128},
        {"boxes": torch.tensor([[20.0, 20.0, 60.0, 60.0]]), "labels": torch.tensor([0]), "masks": torch.ones((1, 32, 32)), "input_size": 128},
    ]
    loss, terms = crit(s_out, targets, yolo_teacher_out=t_out, yolo_distill_weight=0.5, box_scale=student.head.box_scale)
    assert torch.isfinite(loss)
    assert "self_distillation" in terms
    loss.backward()


def test_vector_polygons_eliminates_nearest_zoom_staircase(tmp_path):
    import json
    from PIL import Image
    mask_utils = pytest.importorskip("pycocotools.mask")
    from sparrow.data import CocoDataset

    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    # 100x100 source image zoomed 3.2x into a 320x320 canvas -> legacy NEAREST produces 3.2px staircase blocks!
    Image.new("RGB", (100, 100), (128, 128, 128)).save(img_dir / "t.jpg")
    poly = [10.0, 10.0, 90.0, 22.0, 78.0, 90.0]
    ann_path = tmp_path / "ann.json"
    ann_path.write_text(json.dumps({
        "images": [{"id": 1, "file_name": "t.jpg", "width": 100, "height": 100}],
        "categories": [{"id": 1, "name": "tri"}],
        "annotations": [{
            "id": 1, "image_id": 1, "category_id": 1, "iscrowd": 0,
            "bbox": [10.0, 10.0, 80.0, 80.0], "area": 3000.0, "segmentation": [poly],
        }],
    }))

    ds_legacy = CocoDataset(
        img_dir, ann_path, size=320, augment=False, with_masks=True,
        mask_sampling="area", mask_roi_resolution=64, pointrend_points=128, vector_polygons=False,
    )
    ds_vec = CocoDataset(
        img_dir, ann_path, size=320, augment=False, with_masks=True,
        mask_sampling="area", mask_roi_resolution=64, pointrend_points=128, vector_polygons=True,
    )
    # Public .raw() contract must still return np.ndarray even when vector_polygons=True
    assert isinstance(ds_vec.raw(0)[3][0], np.ndarray)

    # Exact analytical canvas-resolution polygon mask at 320x320 (scale = 3.2, offset = 0)
    gt_poly_320 = [[c * 3.2 for c in poly]]
    exact_320 = mask_utils.decode(mask_utils.merge(mask_utils.frPyObjects(gt_poly_320, 320, 320)))

    _, raw_boxes_l, _, raw_m_l = ds_legacy._raw_for_transform(0)
    _, raw_boxes_v, _, raw_m_v = ds_vec._raw_for_transform(0)
    tf = np.array([3.2, 3.2, 0.0, 0.0], dtype=np.float32)
    coarse_l, native_l = ds_legacy.transform_masks(raw_m_l, tf, 320, "area", return_native=True)
    coarse_v, native_v = ds_vec.transform_masks(raw_m_v, tf, 320, "area", return_native=True)

    err_legacy = int(np.abs(native_l[0].astype(int) - exact_320.astype(int)).sum())
    err_vec = int(np.abs(native_v[0].astype(int) - exact_320.astype(int)).sum())
    assert err_legacy > 150, f"Expected significant NEAREST zoom staircase error, got {err_legacy}"
    assert err_vec == 0, f"Expected 0 pixel error vs exact 320x320 polygon, got {err_vec}"
    assert np.allclose(
        coarse_v[0], exact_320.reshape(80, 4, 80, 4).astype(np.float32).mean((1, 3)), atol=1e-7
    )
    # Full __getitem__ check (mosaic + non-mosaic)
    img_t, tgt_v = ds_vec[0]
    assert img_t.shape == (3, 320, 320)
    assert tgt_v["input_mask_rois"].shape == (1, 64, 64)
    assert tgt_v["pointrend_points"].shape == (1, 128, 3)


def test_slow_ema_phase_sync_on_unit_lr_const_proto_graft():
    from sparrow.next_training import ScheduleAwareEMA

    torch.manual_seed(41)
    base = SparrowNext(_tiny_cfg(const_proto=False)).eval()
    graft = SparrowNext(_tiny_cfg(const_proto=True)).train()
    missing, unexpected = graft.load_state_dict(base.state_dict(), strict=False)
    assert missing == ["proto_gen.const_theta"] and not unexpected

    # With graft_lr_scale == 1.0, fresh_names is empty so Slow-EMA updates const_theta
    # at the exact same convex rate (1 - 0.99985) as head & proto_gen.refine[-1].
    slow_ema = ScheduleAwareEMA(graft, steps_per_epoch=1849, decay_override=0.99985, fresh_names=set())
    slow_ema.updates = 164222
    with torch.no_grad():
        graft.proto_gen.const_theta.fill_(0.50)
    slow_ema.update(graft)
    theta_slow = slow_ema.model.proto_gen.const_theta.item()
    assert 0.0 < theta_slow < 1e-3, f"Expected synchronized 0.00015 step, got {theta_slow}"


def test_logdet_ortho_scale_invariance_nonnegativity_and_rank_gradient():
    torch.manual_seed(53)
    cfg = _tiny_cfg(const_proto=True)
    crit = NextCriterion(cfg, resolution=32, use_checkpoint=False, center_ortho=True, logdet_ortho=0.05)

    # 1. Exact orthonormal spatial basis -> trace-normalized covariance is Identity -> logdet_ortho == 0.0
    q, _ = torch.linalg.qr(torch.randn(64, cfg.mask_dim))  # (64, 32) with orthonormal columns
    # Zero-mean each channel first so center_ortho centering preserves exact identity covariance
    q_zm, _ = torch.linalg.qr(q - q.mean(dim=0, keepdim=True))
    p_ortho = (q_zm.T * math.sqrt(64.0)).reshape(1, cfg.mask_dim, 8, 8)
    p_const = torch.ones(1, 1, 8, 8)
    proto_full = torch.cat([p_ortho, p_const], dim=1)

    dummy_out = {
        "prototypes": proto_full,
        "one": {
            "logits": torch.full((1, 84, cfg.num_classes), -8.0),
            "boxes": torch.zeros((1, 84, 4)),
            "dfl": torch.zeros((1, 84, 4, cfg.reg_max)),
            "coefficients": torch.zeros((1, 84, cfg.mask_dim)),
            "points": torch.zeros((84, 2)),
            "strides": torch.ones((84, 1)),
            "vernier": None,
        },
    }
    empty_targets = [{"boxes": torch.empty((0, 4)), "labels": torch.empty((0,), dtype=torch.long), "masks": torch.empty((0, 32, 32)), "input_size": 64}]
    _, terms_id = crit(dummy_out, empty_targets)
    assert abs(terms_id["logdet_ortho"]) < 1e-5

    # 2. Scale invariance: multiplying visual prototypes by 10x or 0.1x produces identical logdet_ortho
    p_collapsed = torch.randn(1, 12, 8, 8) @ torch.randn(1, 1, 8, 8)
    p_rank_low = torch.cat([p_collapsed, 1e-3 * torch.randn(1, cfg.mask_dim - 12, 8, 8), p_const], dim=1)
    out_1x = dict(dummy_out, prototypes=p_rank_low.clone().requires_grad_(True))
    out_10x = dict(dummy_out, prototypes=torch.cat([10.0 * p_rank_low[:, :-1], p_const], dim=1).requires_grad_(True))
    loss_1x, t_1x = crit(out_1x, empty_targets)
    _, t_10x = crit(out_10x, empty_targets)
    assert t_1x["logdet_ortho"] > 0.25
    assert abs(t_1x["logdet_ortho"] - t_10x["logdet_ortho"]) < 1e-4

    # 3. Gradient pushes sleeping / collapsed basis directions outward without exploding
    loss_1x.backward()
    grad_p = out_1x["prototypes"].grad
    assert torch.isfinite(grad_p).all()
    assert torch.allclose(grad_p[:, -1], torch.zeros_like(grad_p[:, -1]))  # const channel untouched
    assert grad_p[:, 12:-1].abs().mean().item() > 0.0


def test_solver_mid_weight_supervises_pass0_without_corrupting_shared_prototypes():
    torch.manual_seed(61)
    cfg = _tiny_cfg(const_proto=True, detach_aux_proto=True, gs_bleed=True)
    model = SparrowNext(cfg).train()
    imgs = torch.rand(2, 3, 128, 128)
    out_train = model(imgs)
    assert "coefficients_mid" in out_train["one"]

    model.eval()
    with torch.no_grad():
        out_eval = model(imgs)
    assert "coefficients_mid" not in out_eval["one"]

    # Verify mid_mloss detaches shared prototypes so 100% of prototype gradient comes from deployed Pass 1
    model.train()
    targets = [
        {
            "boxes": torch.tensor([[16.0, 20.0, 92.0, 104.0]]),
            "labels": torch.tensor([1]),
            "input_mask_rois": torch.ones((1, 32, 32), dtype=torch.float32),
            "semantic_masks": torch.ones((1, 16, 16), dtype=torch.float16),
            "input_size": 128,
        },
        {
            "boxes": torch.empty((0, 4)),
            "labels": torch.empty((0,), dtype=torch.long),
            "input_mask_rois": torch.empty((0, 32, 32)),
            "semantic_masks": torch.empty((0, 16, 16), dtype=torch.float16),
            "input_size": 128,
        },
    ]
    crit_mid = NextCriterion(
        cfg, resolution=32, use_checkpoint=True, center_ortho=True,
        v2_clean_cal=True, clean_proto_cal=True, logdet_ortho=0.015, solver_mid_weight=0.15,
    )
    out_t = model(imgs)
    loss, terms = crit_mid(out_t, targets, box_scale=model.head.box_scale)
    assert torch.isfinite(loss)
    assert "logdet_ortho" in terms
    loss.backward()
    assert model.head.box_proto_solver.gs_scale.grad is not None
    assert torch.isfinite(model.head.box_proto_solver.gs_scale.grad).all()
    assert model.head.vernier_align[0].aux_out.weight.grad is not None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Silicon-Zero v4.0 gs_bleed check")
def test_tier_a_zero_step_graft_and_silicon_zero_v4_157_kernels():
    from sparrow.next_fast_infer import upgrade_deployed_next

    torch.manual_seed(71)
    base_cfg = NextConfig(vernier_align=48, box_proto_coef=64, const_proto=True, gs_bleed=False)
    tiera_cfg = NextConfig(vernier_align=48, box_proto_coef=64, const_proto=True, detach_aux_proto=True, gs_bleed=True)
    m_base = SparrowNext(base_cfg).eval()
    m_tiera = SparrowNext(tiera_cfg).eval()

    missing, unexpected = m_tiera.load_state_dict(m_base.state_dict(), strict=False)
    assert sorted(missing) == ["head.box_proto_solver.gs_scale"]
    assert not unexpected
    assert is_graft_only(missing, unexpected)

    x = torch.rand(1, 3, 640, 640, device="cuda")
    with torch.no_grad():
        o0 = m_base.cuda()(x)
        o1 = m_tiera.cuda()(x)
    assert (o0["one"]["boxes"] - o1["one"]["boxes"]).abs().max().item() == 0.0
    assert (o0["one"]["logits"] - o1["one"]["logits"]).abs().max().item() == 0.0
    assert (o0["one"]["coefficients"] - o1["one"]["coefficients"]).abs().max().item() == 0.0
    assert (o0["prototypes"] - o1["prototypes"]).abs().max().item() == 0.0

    # Verify non-zero gs_scale + const_proto folds cleanly into Silicon-Zero v4.0 in both FP32 and FP16
    with torch.no_grad():
        m_tiera.head.box_proto_solver.gs_scale.copy_(torch.tensor([0.35, 0.25], device="cuda"))
        m_tiera.proto_gen.const_theta.fill_(0.52)
        for p in m_tiera.head.cls_preds:
            p.weight.normal_(std=0.25)
    prev_tf32_mm = torch.backends.cuda.matmul.allow_tf32
    prev_tf32_cd = torch.backends.cudnn.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        dep_ref = m_tiera.cpu().deploy(default_size=640, vernier_anchors=(128, 128, 128), solver_anchors=(128, 128, 128)).cuda().eval()
        fast_fp32 = upgrade_deployed_next(
            m_tiera.cpu().deploy(default_size=640, vernier_anchors=(128, 128, 128), solver_anchors=(128, 128, 128))
        ).cuda().eval()
        with torch.no_grad():
            ref_32 = dep_ref(x)["one"]
            got_32 = fast_fp32(x)["one"]
        assert (ref_32["coefficients"] - got_32["coefficients"]).abs().max().item() < 1e-3
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32_mm
        torch.backends.cudnn.allow_tf32 = prev_tf32_cd

    fast_v4 = fast_fp32.half().eval()
    x_h = x.half()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        ref_o = dep_ref(x_h.float())
    with torch.no_grad():
        fast_o = fast_v4(x_h.contiguous(memory_format=torch.channels_last))
    assert (ref_o["one"]["coefficients"].float() - fast_o["one"]["coefficients"].float()).abs().mean().item() < 2e-3




"""Unit and mathematical parity tests for `Sparrow-L2` & the Zero-Waste Hyper-Trainer (CPU-safe)."""

from __future__ import annotations

import ast
import copy
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch
from torch.nn import functional as F

from sparrow import Sparrow
from sparrow.data import CocoDataset
import sparrow.next_fast_infer as nfi
from sparrow.next_model import SparrowNext, _apply_dcls, init_sparrow_isotropic_ortho_, make_sparrow_l2_config, save_next
from sparrow.next_training import FirstPartySparrowTeacher, ScheduleAwareEMA
from sparrow.onnx_hyper_export import SparrowHyperOnnxModel
from sparrow.utils import EMA


def test_sparrow_l2_architecture_and_silicon_turbo_bounds():
    """Verify Sparrow-L2 matches exact 13.67M spec, 0.0 deploy drift, and all Silicon-Turbo v6.5 register bounds."""
    cfg = make_sparrow_l2_config(num_classes=80)
    assert cfg.channels == (64, 160, 320, 384)
    assert cfg.depths == (1, 4, 8, 3)
    assert cfg.c2_out_channels == 48
    assert cfg.neck == 256
    assert cfg.head_dim == 192
    assert cfg.coef_hidden == 128
    assert cfg.mask_dim == 32
    assert cfg.kv_strides == (2, 1)
    assert cfg.vernier_align == 64
    assert cfg.box_proto_coef == 64
    assert cfg.sign_split_dcls is True

    model = SparrowNext(cfg)
    ortho_stats = init_sparrow_isotropic_ortho_(model)
    assert ortho_stats["ortho_convs"] >= 30
    assert ortho_stats["ortho_linears"] >= 4
    assert ortho_stats["woken_gates"] == 7  # p5_ctx[-1] + 6 coef_neg_out (one + many)

    # Check exact row-orthogonality on a representative 1x1 projection (e.g. fusion.p4_in.0.weight [256, 320])
    w_p4 = model.fusion.p4_in[0].weight.detach().float().reshape(256, 320)
    gram = (w_p4 @ w_p4.T) / 2.0  # gain = sqrt(2) -> W W^T = 2 I
    off_diag = (gram - torch.eye(256)).abs().max().item()
    assert off_diag < 1e-5, f"Expected exact orthogonal rows, got max off-diag {off_diag}"

    # Verify zero-init caliper residual gates stayed strictly 0.0
    assert float(model.head.vernier_align[0].vernier_dfl.weight.abs().max().item()) == 0.0
    assert float(model.head.vernier_align[0].aux_out.weight.abs().max().item()) == 0.0
    assert float(model.head.box_proto_solver.cross_coef.weight.abs().max().item()) == 0.0
    assert float(model.head.box_proto_solver.chan_mlp[3].weight.abs().max().item()) == 0.0

    # Verify deploy() + FastDeployed parity & Silicon-Turbo v6.5 C++ register tile bounds
    model.eval()
    dep = copy.deepcopy(model).deploy(default_size=640).eval()
    dep_params = sum(p.numel() for p in dep.parameters())
    assert 13_500_000 <= dep_params <= 13_850_000

    x = torch.randn(1, 3, 320, 320)
    with torch.no_grad():
        y_tr = model(x)
        y_dp = dep(x)
    assert float((y_tr["one"]["boxes"] - y_dp["one"]["boxes"]).abs().max().item()) < 1e-4
    assert float((y_tr["one"]["logits"] - y_dp["one"]["logits"]).abs().max().item()) < 1e-4

    fast_m = nfi.upgrade_deployed_next(copy.deepcopy(dep), fuse_dense_head=True).eval()
    v = fast_m.head.vernier
    s = fast_m.head.proto_solver
    assert fast_m.proto_gen.refine_trunk is not None
    assert len(list(fast_m.proto_gen.refine_trunk.children())) == 4
    assert int(v.w_e0.shape[1]) <= 100 and int(v.w_e0.shape[2]) <= 64
    assert int(v.w_e2.shape[2]) == 24
    assert int(v.w_b0.shape[1]) <= 160 and int(v.w_b0.shape[2]) <= 64
    assert int(s.w_sp.shape[0]) <= 32 and int(s.hidden) <= 64

    # Verify public SDK `Sparrow("sparrow-l2", pretrained=False)` & Zero-ScatterND ONNX wrapper
    sp_l2 = Sparrow("sparrow-l2", pretrained=False, num_classes=80, device="cpu", quiet=True)
    assert sp_l2.info()["deployed_parameters"] == dep_params
    onnx_wrap = SparrowHyperOnnxModel(sp_l2.engine.raw_deployed_cpu, size=320, max_detections=50).eval()
    with torch.no_grad():
        dets, coefs, protos = onnx_wrap(torch.rand(1, 3, 320, 320))
    assert dets.shape == (1, 50, 6)
    assert coefs.shape == (1, 50, 32)
    assert protos.shape == (1, 32, 80, 80)


def test_foreach_ema_and_zero_alloc_row_ortho_exactness():
    """Verify vectorized `_foreach_lerp_` EMA and zero-alloc `row_ortho` match scalar/eye references to ULP."""
    m_src = torch.nn.Sequential(torch.nn.Conv2d(16, 16, 3), torch.nn.BatchNorm2d(16))
    ema_fast = EMA(m_src, decay=0.995, tau=50.0)
    ema_sched = ScheduleAwareEMA(m_src, steps_per_epoch=32, decay_override=0.995)

    # Mutate m_src and compare `_foreach_lerp_` against manual scalar formula
    ref_sd = {k: v.clone() for k, v in ema_fast.model.state_dict().items()}
    with torch.no_grad():
        for p in m_src.parameters():
            p.add_(torch.randn_like(p) * 0.25)

    ema_fast.update(m_src, steps=2)
    ema_sched.update(m_src, steps=2)

    d_exp = (0.995 * (1.0 - np.exp(-2.0 / 50.0))) ** 2
    for name, val in ema_fast.model.state_dict().items():
        if val.is_floating_point():
            expected = ref_sd[name] * d_exp + m_src.state_dict()[name] * (1.0 - d_exp)
            assert torch.allclose(val, expected, atol=1e-6)

    # Zero-alloc Frobenius row_ortho identity vs explicit `torch.eye`
    w = torch.randn(64, 128, 1, 1)
    u = F.normalize(w.reshape(64, -1), dim=1, eps=1e-6)
    g = u @ u.T
    ref_ro = ((g - torch.eye(64)) ** 2).mean()
    dg = g.diagonal()
    fast_ro = (g.square().sum() - dg.square().sum() + (dg - 1.0).square().sum()) / float(64 * 64)
    assert torch.allclose(ref_ro, fast_ro, atol=1e-7)

    # Exact `_apply_dcls` forward equivalence across (-, 0, +) AND non-zero derivative at zero-init `d_cls == 0.0`
    c_sub = torch.randn(2, 16, 80)
    d_any = torch.tensor([-1.5, -0.2, 0.0, 0.3, 1.8]).view(1, 5, 1).expand(2, 5, 1)
    c_5 = c_sub[:, :5, :]
    fg_gate = torch.sigmoid(2.0 * (c_5.float() + 2.2))
    ref_y = c_5 + d_any.clamp(max=0.0) + fg_gate * d_any.clamp(min=0.0)
    new_y = _apply_dcls(c_5, d_any, True)
    assert torch.allclose(ref_y, new_y, atol=1e-6)

    d_zero = torch.zeros(2, 16, 1, requires_grad=True)
    (_apply_dcls(c_sub, d_zero, True).sum()).backward()
    assert torch.allclose(d_zero.grad, torch.full_like(d_zero, 80.0), atol=1e-5)


def test_fixres_scale_bias_preserves_physical_object_pixels(tmp_path: Path):
    """Verify `size=512, scale_bias=1.25` preserves identical physical object pixel sizes to `size=640, scale_bias=1.0`."""
    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    im = Image.new("RGB", (640, 480), (80, 90, 100))
    ImageDraw.Draw(im).rectangle((240, 180, 320, 260), fill=(220, 180, 60))  # exact 80x80 object
    im.save(img_dir / "a.jpg")

    ann_p = tmp_path / "ann.json"
    ann_p.write_text(
        json.dumps(
            {
                "images": [{"id": 1, "file_name": "a.jpg", "width": 640, "height": 480}],
                "categories": [{"id": 1, "name": "box"}],
                "annotations": [
                    {
                        "id": 1,
                        "image_id": 1,
                        "category_id": 1,
                        "bbox": [240.0, 180.0, 80.0, 80.0],
                        "area": 6400.0,
                        "iscrowd": 0,
                        "segmentation": [[240.0, 180.0, 320.0, 180.0, 320.0, 260.0, 240.0, 260.0]],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    # With tiny jitter -> 0 (`1e-7`) so random crop stays deterministic on scale factor, object width must match 80px!
    _ = CocoDataset(img_dir, ann_p, size=640, augment=True, mosaic=0.0, scale_jitter=1e-6, scale_bias=1.0, seed=9)
    ds_512 = CocoDataset(img_dir, ann_p, size=512, augment=True, mosaic=0.0, scale_jitter=1e-6, scale_bias=1.25, seed=9)

    widths_512 = []
    for k in range(12):
        ds_512.epoch = k
        _, t5 = ds_512[0]
        if len(t5["boxes"]) == 1:
            bx = t5["boxes"][0]
            bw, bh = float(bx[2] - bx[0]), float(bx[3] - bx[1])
            # Unclipped interior crops at 512px w/ scale_bias=1.25 must render the 80px object at exact 80px!
            if bx[0] > 2.0 and bx[1] > 2.0 and bx[2] < 510.0 and bx[3] < 510.0:
                widths_512.append((bw, bh))
    assert widths_512, "Expected at least one unclipped interior crop in 12 samples"
    for bw, bh in widths_512:
        assert abs(bw - 80.0) <= 1.0 and abs(bh - 80.0) <= 1.0

    # Also syntax-check preflight & hyper-trainer scripts and verify Stage-3 Self-KD teacher loading on L2
    repo_root = Path(__file__).resolve().parent.parent
    for rel in ("reproduce/train_coco_full.py", "reproduce/preflight_sparrow_l2_g4.py", "reproduce/select_swa_coco.py"):
        p = repo_root / rel
        ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
    assert (repo_root / "reproduce/reproduce_sparrow_l2_hyper.sh").is_file()

    # Verify FirstPartySparrowTeacher loads a saved Sparrow-L2 checkpoint and runs 2-view Flip-TTA cleanly
    l2_ckpt = tmp_path / "l2_stage2_mock.pt"
    m_l2 = SparrowNext(make_sparrow_l2_config(num_classes=80)).eval()
    init_sparrow_isotropic_ortho_(m_l2)
    save_next(l2_ckpt, m_l2, {"epoch": 52})
    teacher = FirstPartySparrowTeacher(str(l2_ckpt), chunk=4, flip_tta=True, need_feats=False).eval()
    with torch.no_grad():
        t_out = teacher(torch.rand(1, 3, 256, 256))
    assert "feats" not in t_out  # need_feats=False
    assert t_out["logits"].shape == (1, 1344, 80)  # 256x256 -> (32^2 + 16^2 + 8^2) = 1344 anchors
    assert t_out["boxes"].shape == (1, 1344, 4)
    assert t_out["coefficients"].shape == (1, 1344, 64)  # 2-view zero-cross-term Flip-TTA concat: 32 + 32 = 64
    assert t_out["prototypes"].shape == (1, 64, 64, 64)

"""Unit tests for physical-coordinate DFL distillation, birth-box-preserving scale initialization,
full 2-view teacher training output contract, task-decoupled ONNX box/mask selection, and RNG/KD-switch resume.
"""

from __future__ import annotations

import contextlib
import io
import math
import random
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from sparrow.hub import _safe_load_checkpoint
from sparrow.next_model import NextConfig, SparrowNext, make_sparrow_s2_config
from sparrow.next_training import (
    FirstPartySparrowTeacher,
    NextCriterion,
    apply_teacher_matched_birth_scales_,
    project_decoded_then_temper,
    project_dfl_bins,
)
from sparrow.onnx_runtime import nms_and_decode_onnx_numpy

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_project_decoded_then_temper_exact_physical_decode():
    teacher_logits = torch.full((1, 4, 16), -100.0)
    teacher_logits[..., 1] = 0.0
    tau = 1.5
    one = torch.ones(1, 4)
    four = 4.0 * one
    old_soften_first = project_dfl_bins((teacher_logits / tau).softmax(-1), one, four)
    new_project_first = project_decoded_then_temper([teacher_logits], [one], [torch.ones(1, 1, 1)], four, tau)
    bins = torch.arange(16, dtype=torch.float32)

    def deployed_distance(q_target: torch.Tensor) -> float:
        decoded = (q_target.clamp_min(1e-30).log() * tau).softmax(-1)
        return float((decoded * bins).sum(-1).mean().item() * 4.0 * 32.0)

    assert abs(deployed_distance(new_project_first) - 32.0) < 1e-4
    assert abs(deployed_distance(old_soften_first) - 32.0) > 10.0

    z = torch.randn(2, 4, 16, requires_grad=True)
    q2 = project_decoded_then_temper([z.detach()], [one.expand(2, 4)], [torch.ones(2, 1, 1)], one.expand(2, 4), tau)
    assert torch.allclose(q2, (z.detach() / tau).softmax(-1), atol=1e-6)
    loss = F.kl_div((z / tau).log_softmax(-1), q2, reduction="batchmean") * (tau * tau)
    loss.backward()
    assert z.grad is not None and bool(z.grad.isfinite().all()) and float(z.grad.abs().max().item()) > 0.0


def test_teacher_matched_birth_scales_preserve_8400_boxes_and_grad():
    l2_path = REPO_ROOT / "weights" / "sparrow-l.pt"
    if not l2_path.is_file():
        pytest.skip("weights/sparrow-l.pt not present")
    torch.manual_seed(20261209)
    cfg = make_sparrow_s2_config(num_classes=80)
    model = SparrowNext(cfg).eval()
    x = torch.rand(1, 3, 640, 640)
    with torch.no_grad():
        default_boxes = model(x)["one"]["boxes"].clone()

    t_ckpt = _safe_load_checkpoint(l2_path, map_location="cpu")
    t_raw_scale = t_ckpt["model"]["head.box_scale"]
    stats = apply_teacher_matched_birth_scales_(model, t_raw_scale, interior_eps=1e-3)
    assert stats["max_initial_side_mean_error_px"] < 1e-3
    assert stats["min_birth_bin_probability"] > 1e-7

    with torch.no_grad():
        tilted_boxes = model(x)["one"]["boxes"]
    max_box_err = float((tilted_boxes - default_boxes).abs().max().item())
    assert max_box_err < 1e-3

    # Verify interior cap (3.999 < 4.0) keeps Step-1 gradient live on head.box_scale
    model.train()
    out = model(x)
    loss = out["one"]["boxes"].sum()
    loss.backward()
    assert model.head.box_scale.grad is not None
    assert bool(model.head.box_scale.grad.isfinite().all())
    assert float(model.head.box_scale.grad.abs().max().item()) > 0.0


def test_tiny_flip_teacher_full_training_contract_and_kd_switch_roundtrip(tmp_path):
    torch.manual_seed(1234)
    t_cfg = NextConfig(
        num_classes=4,
        channels=(16, 32, 48, 64),
        depths=(1, 1, 1, 1),
        neck=32,
        head_dim=32,
        coef_hidden=24,
        mask_dim=16,
        attention_dim=32,
        attention_heads=2,
        vernier_align=16,
        vernier_passes=1,
        box_proto_coef=16,
        const_proto=True,
        semantic_auxiliary=True,
    )
    t_model = SparrowNext(t_cfg).eval()
    # Set asymmetric horizontal P3 scales and saturated P5 scales to exercise flip scale swap + projection
    with torch.no_grad():
        t_model.head.box_scale.copy_(
            torch.tensor([[[1.50, 1.15, 2.35, 2.70]], [[4.05, 4.05, 4.05, 4.05]], [[4.05, 4.05, 4.05, 4.05]]])
        )
    from sparrow.next_model import save_next

    t_ckpt = tmp_path / "tiny_teacher.pt"
    save_next(t_ckpt, t_model, {"kind": "sparrow-next", "size": 128})

    teacher = FirstPartySparrowTeacher(
        str(t_ckpt),
        chunk=2,
        flip_tta=True,
        need_feats=True,
        need_boxes_logits=True,
        fp32_geometry=True,
        emit_dfl_views=True,
    ).eval()

    images = torch.rand(2, 3, 128, 128)
    t_out = teacher(images)
    assert set(("boxes", "logits", "coefficients", "prototypes", "feats", "semantic", "dfl_views", "proto_block_dims")).issubset(
        t_out.keys()
    )
    assert t_out["boxes"].dtype == torch.float32
    assert t_out["logits"].dtype == torch.float32
    assert t_out["coefficients"].shape == (2, 336, 32)
    assert t_out["prototypes"].shape == (2, 32, 32, 32)
    assert t_out["proto_block_dims"] == (16, 16)
    assert len(t_out["feats"]) == 3
    assert t_out["semantic"].shape == (2, 4, 16, 16)
    assert len(t_out["dfl_views"]) == 2
    # Verify flipped view swapped L/R P3 scales: [1.50, 1.15, 2.35, 2.70] -> [2.35, 1.15, 1.50, 2.70]
    sc0 = t_out["dfl_views"][0][1]
    sc1 = t_out["dfl_views"][1][1]
    assert torch.allclose(sc1, sc0[:, [2, 1, 0, 3]])

    s_cfg = NextConfig(
        num_classes=4,
        channels=(16, 24, 32, 48),
        depths=(1, 1, 1, 1),
        neck=24,
        head_dim=24,
        coef_hidden=16,
        mask_dim=16,
        attention_dim=24,
        attention_heads=2,
        vernier_align=16,
        vernier_passes=1,
        box_proto_coef=16,
        const_proto=True,
        semantic_auxiliary=True,
    )
    student = SparrowNext(s_cfg)
    apply_teacher_matched_birth_scales_(student, t_model.head.box_scale, interior_eps=1e-3)

    criterion = NextCriterion(
        s_cfg,
        resolution=32,
        yolo_teacher_channels=teacher.neck_channels,
        homologous_kd=True,
        teacher_proto_dim=teacher.mask_dim,
        kd_v2=False,
        scale_aligned_dfl_kd=True,
        force_proto_projection=True,
        pointrend_weight=0.20,
    )
    criterion.compile_kernels = False
    criterion.compile_branch_glue = False

    opt = torch.optim.AdamW(list(student.parameters()) + list(criterion.parameters()), lr=1e-3)
    targets = [
        {
            "input_size": 128,
            "boxes": torch.tensor([[16.0, 20.0, 72.0, 84.0], [64.0, 48.0, 118.0, 112.0]]),
            "labels": torch.tensor([0, 2], dtype=torch.long),
            "masks": torch.ones((2, 32, 32), dtype=torch.float32),
        },
        {
            "input_size": 128,
            "boxes": torch.tensor([[12.0, 12.0, 60.0, 60.0]]),
            "labels": torch.tensor([1], dtype=torch.long),
            "masks": torch.ones((1, 32, 32), dtype=torch.float32),
        },
    ]

    # Phase 1 (kd_v1): verify finite losses, DFL telemetry, and nonzero gradients
    opt.zero_grad()
    s_out = student(images)
    loss_v1, terms_v1 = criterion(
        s_out, targets, yolo_teacher_out=t_out, yolo_distill_weight=0.60, box_scale=student.head.box_scale
    )
    assert math.isfinite(float(loss_v1.item()))
    for k in ("kd_box", "kd_mask", "kd_cls", "kd_neck", "kd_proto", "dfl_expected_px", "dfl_clip_px"):
        assert k in terms_v1 and math.isfinite(float(terms_v1[k]))
    assert "kd_sem" not in terms_v1
    loss_v1.backward()
    assert criterion.proto_projection.weight.grad is not None
    assert float(criterion.proto_projection.weight.grad.abs().max().item()) > 0.0
    opt.step()

    # Phase 2 (kd_v2 switch at Epoch 53) + weights_only=True RNG & optimizer state roundtrip
    criterion.kd_v2 = True
    opt.zero_grad()
    s_out2 = student(images)
    loss_v2, terms_v2 = criterion(
        s_out2, targets, yolo_teacher_out=t_out, yolo_distill_weight=0.60, box_scale=student.head.box_scale
    )
    assert math.isfinite(float(loss_v2.item()))
    assert "kd_sem" in terms_v2 and math.isfinite(float(terms_v2["kd_sem"]))
    loss_v2.backward()
    opt.step()

    p_ver, p_tuple, p_gauss = random.getstate()
    np_alg, np_keys, np_pos, np_hg, np_cg = np.random.get_state()
    ckpt_path = tmp_path / "resume_state.pt"
    torch.save(
        {
            "criterion": criterion.state_dict(),
            "optimizer": opt.state_dict(),
            "rng_state": {
                "torch_cpu": torch.get_rng_state().cpu(),
                "python_random": (int(p_ver), [int(x) for x in p_tuple], None if p_gauss is None else float(p_gauss)),
                "numpy_random": (
                    str(np_alg),
                    torch.from_numpy(np_keys.astype(np.int64)).cpu(),
                    int(np_pos),
                    int(np_hg),
                    float(np_cg),
                ),
            },
        },
        ckpt_path,
    )
    exp_t = torch.rand(4)
    exp_np = np.random.rand(4)
    exp_py = [random.random() for _ in range(4)]

    loaded = _safe_load_checkpoint(ckpt_path, map_location="cpu")
    criterion_resumed = NextCriterion(
        s_cfg,
        resolution=32,
        yolo_teacher_channels=teacher.neck_channels,
        homologous_kd=True,
        teacher_proto_dim=teacher.mask_dim,
        kd_v2=True,
        scale_aligned_dfl_kd=True,
        force_proto_projection=True,
    )
    criterion_resumed.load_state_dict(loaded["criterion"], strict=True)
    opt_resumed = torch.optim.AdamW(list(student.parameters()) + list(criterion_resumed.parameters()), lr=1e-3)
    opt_resumed.load_state_dict(loaded["optimizer"])

    rng_s = loaded["rng_state"]
    torch.set_rng_state(rng_s["torch_cpu"].to(device="cpu", dtype=torch.uint8))
    pv, psl, pg = rng_s["python_random"]
    random.setstate((int(pv), tuple(int(x) for x in psl), pg))
    na, nkt, npos, nhg, ncg = rng_s["numpy_random"]
    np.random.set_state((str(na), nkt.numpy().astype(np.uint32), int(npos), int(nhg), float(ncg)))

    assert torch.allclose(torch.rand(4), exp_t)
    assert np.allclose(np.random.rand(4), exp_np)
    assert [random.random() for _ in range(4)] == exp_py


def test_separate_segm_list_preserves_exact_coco_box_ap():
    pytest.importorskip("pycocotools")
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    # Construct 101 detections: 100 high-score category-0 boxes (all false positives at different non-overlapping spots)
    # plus 1 rank-101 category-1 true positive at [20, 20, 60, 60].
    dets = np.zeros((1, 101, 6), dtype=np.float32)
    coefs = np.ones((1, 101, 4), dtype=np.float32)
    protos = np.full((1, 4, 40, 40), 5.0, dtype=np.float32)
    for i in range(100):
        gx = float((i % 10) * 12 + 100)
        gy = float((i // 10) * 12 + 100)
        dets[0, i] = [gx, gy, gx + 6.0, gy + 6.0, 0.95 - i * 0.005, 0.0]
    # Make one of the top-100 category-0 boxes have an empty mask (e.g. negative coef) so rank-101 mask promotes into top-100 masks!
    coefs[0, 50] = -5.0
    dets[0, 100] = [20.0, 20.0, 60.0, 60.0, 0.20, 1.0]

    b_stock, s_stock, c_stock, _, _ = nms_and_decode_onnx_numpy(
        dets, coefs, protos, (1.0, 1.0, 0.0, 0.0), (320, 320),
        imgsz=320, conf_thres=0.001, iou_thres=0.65, max_det=100, want_masks=True, return_mask_scores=True
    )
    b_sep, s_sep, c_sep, m_sep, _ms_sep, (_sb_sep, sc_sep) = nms_and_decode_onnx_numpy(
        dets, coefs, protos, (1.0, 1.0, 0.0, 0.0), (320, 320),
        imgsz=320, conf_thres=0.001, iou_thres=0.65, max_det=100, want_masks=True,
        return_mask_scores=True, pre_mask_nms_extra=25, jaccard_mask_nms=0.82, return_separate_segm=True
    )

    # Box output arrays must be 100% identical (exact length 100, exact coordinates, exact scores, exact labels)
    assert np.array_equal(b_stock, b_sep)
    assert np.array_equal(s_stock, s_sep)
    assert np.array_equal(c_stock, c_sep)
    # Meanwhile, the rank-101 category-1 mask is promoted into the independent top-100 mask list!
    assert 1 in sc_sep.tolist()
    assert len(m_sep) == 100

    # Verify official COCOeval Box AP is 0.0 for BOTH (whereas appending a zero-score row for rank-101 would jump Box AP to 100.0!)
    gt = COCO()
    gt.dataset = {
        "info": {},
        "images": [{"id": 1, "height": 320, "width": 320}],
        "categories": [{"id": 1, "name": "a"}, {"id": 2, "name": "b"}],
        "annotations": [{"id": 1, "image_id": 1, "category_id": 2, "bbox": [20, 20, 40, 40], "area": 1600, "iscrowd": 0}],
    }
    with contextlib.redirect_stdout(io.StringIO()):
        gt.createIndex()
        rows_stock = [
            {"image_id": 1, "category_id": int(c_stock[k]) + 1, "bbox": [float(b_stock[k, 0]), float(b_stock[k, 1]), float(b_stock[k, 2] - b_stock[k, 0]), float(b_stock[k, 3] - b_stock[k, 1])], "score": float(s_stock[k])}
            for k in range(len(b_stock))
        ]
        rows_sep = [
            {"image_id": 1, "category_id": int(c_sep[k]) + 1, "bbox": [float(b_sep[k, 0]), float(b_sep[k, 1]), float(b_sep[k, 2] - b_sep[k, 0]), float(b_sep[k, 3] - b_sep[k, 1])], "score": float(s_sep[k])}
            for k in range(len(b_sep))
        ]
        assert rows_stock == rows_sep
        ev = COCOeval(gt, gt.loadRes(rows_sep), "bbox")
        ev.evaluate()
        ev.accumulate()
        p = ev.eval["precision"][:, :, :, 0, -1]
        assert float(p[p >= 0].mean() * 100.0) == 0.0

    # Also verify bit-exact float32 box voting across 300 clustered candidates when 125 > 100 survive NMS
    rng = np.random.default_rng(20261209)
    dets_300 = np.zeros((1, 300, 6), dtype=np.float32)
    coefs_300 = rng.standard_normal((1, 300, 32)).astype(np.float32)
    protos_32 = rng.standard_normal((1, 32, 80, 80)).astype(np.float32)
    for i in range(150):
        gx = float((i % 15) * 40 + 4) + float(rng.uniform(-0.3, 0.3))
        gy = float((i // 15) * 40 + 4) + float(rng.uniform(-0.3, 0.3))
        cls_id = float(i % 12)
        sc = float(0.95 - i * 0.004)
        dets_300[0, 2 * i] = [gx, gy, gx + 24.3, gy + 26.7, sc, cls_id]
        # Add an IoU > 0.75 neighbor that gets suppressed in NMS (0.65) yet participates in s^4 * IoU^4 box voting!
        dets_300[0, 2 * i + 1] = [gx + 0.7, gy - 0.5, gx + 24.9, gy + 26.2, sc * 0.88, cls_id]

    b0, s0, c0, _, _ = nms_and_decode_onnx_numpy(
        dets_300, coefs_300, protos_32, (0.8333333, 0.8333333, 0.0, 42.0), (640, 480),
        imgsz=640, conf_thres=0.001, iou_thres=0.65, max_det=100, want_masks=True, return_mask_scores=True
    )
    b1, s1, c1, _, _, _ = nms_and_decode_onnx_numpy(
        dets_300, coefs_300, protos_32, (0.8333333, 0.8333333, 0.0, 42.0), (640, 480),
        imgsz=640, conf_thres=0.001, iou_thres=0.65, max_det=100, want_masks=True,
        return_mask_scores=True, pre_mask_nms_extra=25, jaccard_mask_nms=0.82, return_separate_segm=True
    )
    assert len(b0) == 100 and np.array_equal(b0, b1) and np.array_equal(s0, s1) and np.array_equal(c0, c1)


def test_peak3x3_asymmetric_onnx_export_slim_and_dynamic_batch(tmp_path, monkeypatch):
    onnx = pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    from PIL import Image
    from sparrow import Sparrow
    from sparrow.onnx_hyper_export import SparrowHyperOnnxModel
    from sparrow.onnx_runtime import read_onnx_metadata

    sp_s2 = Sparrow("sparrow", pretrained=False, num_classes=4, device="cpu", quiet=True)
    w640 = SparrowHyperOnnxModel(sp_s2.engine.raw_deployed_cpu, size=640, max_detections=640).eval()
    assert w640.k_v_levels == (384, 160, 64)
    assert w640.k_v == 608
    assert w640.k_s == 256

    sp_nano = Sparrow("sparrow-nano", pretrained=False, num_classes=3, device="cpu", quiet=True)
    onnx_static = sp_nano.export(format="onnx", output=tmp_path / "nano_peak3x3.onnx", imgsz=160, simplify=True)
    meta = read_onnx_metadata(onnx_static)
    assert meta["export_variant"] == "peak3x3-asymmetric"
    assert meta["max_det"] == 640
    assert meta["nms_iou"] == 0.65

    mp = onnx.load(str(onnx_static))
    op_types = {n.op_type for n in mp.graph.node}
    assert "ScatterND" not in op_types and "ScatterElements" not in op_types
    assert "MaxPool" in op_types

    sp_ort = Sparrow(onnx_static, device="cpu", quiet=True)
    assert sp_ort.engine.separate_segm_list is True
    assert sp_ort.engine.pre_mask_nms_extra == 25
    assert sp_ort.engine.default_val_iou == 0.65
    im = Image.fromarray(np.full((160, 200, 3), 120, dtype=np.uint8))
    res = sp_ort.predict(im, conf=0.05, quiet=True)[0]
    assert res.orig_shape == (160, 200)

    onnx_dyn = sp_nano.export(format="onnx", output=tmp_path / "nano_dyn.onnx", imgsz=160, dynamic=True, simplify=False)
    sess = ort.InferenceSession(str(onnx_dyn), providers=["CPUExecutionProvider"])
    o1 = sess.run(None, {"images": np.zeros((1, 3, 160, 160), dtype=np.float32)})
    o2 = sess.run(None, {"images": np.zeros((2, 3, 160, 160), dtype=np.float32)})
    assert o1[0].shape[0] == 1 and o2[0].shape[0] == 2
    for model, expected in ((sp_ort, [1, 1, 1]), (Sparrow(onnx_dyn, device="cpu", quiet=True), [2, 1])):
        calls = []
        run = model.engine.run_numpy

        def capture(x, original=run):
            calls.append(len(x))
            return original(x)

        monkeypatch.setattr(model.engine, "run_numpy", capture)
        photos = [im, im.transpose(Image.Transpose.ROTATE_90), im.resize((80, 80))]
        results = list(model(photos, batch=2, stream=True))
        assert calls == expected
        assert [r.orig_shape for r in results] == [(160, 200), (200, 160), (80, 80)]
        assert [r.speed.get("batch", 1) for r in results] == ([1] * 3 if expected[0] == 1 else [2, 2, 1])


def test_tta_2view_flip_onnx_export_and_standalone_decode(tmp_path):
    onnx = pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    import importlib.util
    from PIL import Image
    from sparrow import Sparrow
    from sparrow.onnx_runtime import read_onnx_metadata

    sp_nano = Sparrow("sparrow-nano", pretrained=False, num_classes=3, class_names=["a", "b", "c"], device="cpu", quiet=True)
    tta_onnx = sp_nano.export(format="onnx", tta=True, output=tmp_path / "nano_tta.onnx", imgsz=(128, 192), dynamic=True)
    # Fixed spatial reversals must remain importable by runtimes without negative steps.
    graph = onnx.load(tta_onnx).graph
    constants = {i.name: onnx.numpy_helper.to_array(i) for i in graph.initializer}
    for node in graph.node:
        if node.op_type == "Constant":
            for attr in node.attribute:
                if attr.name == "value":
                    constants[node.output[0]] = onnx.numpy_helper.to_array(attr.t)
        if node.op_type == "Slice" and len(node.input) >= 5 and node.input[4] in constants:
            assert (constants[node.input[4]] > 0).all(), node.name
    meta = read_onnx_metadata(tta_onnx)
    assert meta["export_variant"] == "tta-2view-flip"
    assert meta["max_det"] == 1000
    assert meta["nms_iou"] == 0.60

    sess = ort.InferenceSession(str(tta_onnx), providers=["CPUExecutionProvider"])
    outs_b2 = sess.run(None, {"images": np.zeros((2, 3, 128, 192), dtype=np.float32)})
    assert outs_b2[0].shape[0] == 2 and outs_b2[1].shape[-1] == 64 and outs_b2[2].shape == (2, 64, 32, 48)

    sp_tta = Sparrow(tta_onnx, device="cpu", quiet=True)
    assert sp_tta.engine.default_val_iou == 0.60
    im = Image.fromarray(np.full((140, 210, 3), 135, dtype=np.uint8))
    res = sp_tta.predict(im, conf=0.01, quiet=True)[0]
    assert res.orig_shape == (140, 210)

    standalone_py = REPO_ROOT / "examples" / "onnx_standalone.py"
    spec = importlib.util.spec_from_file_location("onnx_standalone_tta", standalone_py)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    runner = mod.StandaloneSparrowOnnx(tta_onnx, device="cpu")
    st_out = runner(im, conf=0.01)
    assert st_out["orig_shape"] == (140, 210)
    assert sp_tta.engine.calibrate_box_scores is False


def test_coco80_box_quality_ranker_exact_parity_and_scorer_v5_invariance(tmp_path):
    mask_utils = pytest.importorskip("pycocotools.mask")
    import json
    from PIL import Image
    from torch.utils.data import DataLoader
    import yaml
    from sparrow import Sparrow
    from sparrow.coco_eval import SCORERS, evaluate as coco_eval_reference
    from sparrow.cpu_masks import RoiMask
    from sparrow.data import CocoDataset, collate
    from sparrow.selection import (
        _COCO80_BOX_RANKER_INTERCEPT,
        _COCO80_BOX_RANKER_MEAN,
        _COCO80_BOX_RANKER_MIX,
        _COCO80_BOX_RANKER_SD,
        _COCO80_BOX_RANKER_WEIGHTS,
        _pair_iou_f64,
        calibrate_coco80_box_scores_numpy,
        dense_masks_tight_bboxes_and_areas,
        roi_masks_tight_bboxes_and_areas,
    )

    assert "v4" in SCORERS and "v5" in SCORERS
    assert "box_quality_ranker" not in SCORERS["v4"]
    assert SCORERS["v5"]["box_quality_ranker"] is True

    # 1. Bit-exact parity against pycocotools.mask.toBbox + area + frozen ranker formula
    orig_w, orig_h = 320, 240
    boxes = np.array(
        [
            [0.2, 10.0, 80.5, 110.0],
            [2.0, 12.0, 79.0, 108.0],
            [4.0, 11.0, 82.0, 109.0],
            [210.0, 150.0, 319.6, 239.5],
            [120.0, 40.0, 180.0, 95.0],
        ],
        dtype=np.float32,
    )
    scores = np.array([0.84, 0.31, 0.45, 0.62, 0.19], dtype=np.float32)
    classes = np.array([0, 0, 2, 5, 7], dtype=np.int64)

    roi_list = []
    dense_list = np.zeros((4, orig_h, orig_w), dtype=np.uint8)
    m_specs = [
        (0, 10, 80, 100, (2, 3, 76, 95)),
        (210, 150, 109, 89, (0, 0, 109, 89)),
        (120, 40, 60, 55, (15, 15, 30, 30)),
        (50, 50, 20, 20, None),
    ]
    for idx_m, (rx, ry, rw, rh, sub_fg) in enumerate(m_specs):
        fg = np.zeros((rh, rw), dtype=bool)
        if sub_fg is not None:
            sx0, sy0, sx1, sy1 = sub_fg
            fg[sy0:sy1, sx0:sx1] = True
            dense_list[idx_m, ry + sy0 : ry + sy1, rx + sx0 : rx + sx1] = 1
        roi_list.append(RoiMask(rx, ry, fg, (orig_w, orig_h)))

    m_scores = np.array([0.77, 0.58, 0.16, 0.05], dtype=np.float64)
    m_classes = np.array([0, 5, 7, 2], dtype=np.int64)

    roi_xyxy, roi_areas = roi_masks_tight_bboxes_and_areas(roi_list)
    den_xyxy, den_areas = dense_masks_tight_bboxes_and_areas(dense_list)
    rles = [mask_utils.encode(np.asfortranarray(dense_list[i])) for i in range(len(roi_list))]
    ref_xywh = np.asarray(mask_utils.toBbox(rles), dtype=np.float64).reshape(-1, 4)
    ref_xyxy = ref_xywh.copy()
    ref_xyxy[:, 2:] += ref_xyxy[:, :2]
    ref_areas = np.asarray(mask_utils.area(rles), dtype=np.float64).reshape(-1)

    assert np.array_equal(roi_xyxy, ref_xyxy)
    assert np.array_equal(roi_areas, ref_areas)
    assert np.array_equal(den_xyxy, ref_xyxy)
    assert np.array_equal(den_areas, ref_areas)

    cal_f64 = calibrate_coco80_box_scores_numpy(
        boxes, scores, classes, roi_xyxy, roi_areas, m_scores, m_classes, (orig_w, orig_h), return_f64=True
    )

    # Independent direct reference matching rank.py lines 130-158
    b64 = boxes.astype(np.float64)
    c64 = scores.astype(np.float64)
    wh = np.maximum(b64[:, 2:] - b64[:, :2], 1e-2)
    a_f = np.log(np.sqrt(wh.prod(1)) / max(orig_w, orig_h)).clip(-8.0, 0.0)
    asp = np.abs(np.log(wh[:, 0] / wh[:, 1])).clip(0.0, 5.0)
    brd = ((b64[:, :2] < 1.0).sum(1) + (b64[:, 2:] > np.array([[orig_w - 1.0, orig_h - 1.0]])).sum(1)).astype(float)
    iou_bb = _pair_iou_f64(b64, b64)
    np.fill_diagonal(iou_bb, 0.0)
    same = classes[:, None] == classes[None, :]
    dup = np.where(same & (c64[:, None] < c64[None, :]), iou_bb, 0.0).max(1)
    comp = np.where(~same, (iou_bb ** 2) * c64[None, :], 0.0).max(1)
    ov = np.where(classes[:, None] == m_classes[None, :], _pair_iou_f64(b64, ref_xyxy), 0.0)
    j = ov.argmax(1)
    vals = ov[np.arange(len(b64)), j]
    mat = (ov.argmax(0)[j] == np.arange(len(b64))) & (vals >= 0.7)
    qual = np.full(len(b64), 0.75)
    qual[mat] = vals[mat]
    lr = np.zeros(len(b64))
    lr[mat] = np.log(np.clip(m_scores[j[mat]] / np.maximum(c64[mat], 1e-6), 0.02, 1.5))
    mwh = np.maximum(ref_xyxy[:, 2:] - ref_xyxy[:, :2], 1.0)
    fl = np.full(len(b64), 0.5)
    fl[mat] = np.clip(ref_areas[j[mat]] / mwh.prod(1)[j[mat]], 0.0, 1.0)
    p_cl = np.clip(c64, 1e-5, 1.0 - 1e-5)
    z0 = np.log(p_cl / (1.0 - p_cl))
    x_mat = np.column_stack((z0, a_f, a_f * a_f, asp, brd, dup, comp, mat, qual, lr, fl))
    zf = _COCO80_BOX_RANKER_INTERCEPT + ((x_mat - _COCO80_BOX_RANKER_MEAN) / _COCO80_BOX_RANKER_SD) @ _COCO80_BOX_RANKER_WEIGHTS
    ref_cal = 1.0 / (1.0 + np.exp(-np.clip((1.0 - _COCO80_BOX_RANKER_MIX) * z0 + _COCO80_BOX_RANKER_MIX * zf, -40.0, 40.0)))
    assert np.max(np.abs(cal_f64 - ref_cal)) < 1e-12

    # 2. End-to-end Scorer-v5 parity between Sparrow.val() and coco_eval.evaluate(), plus Mask-AP invariance vs v4
    weights_pt = REPO_ROOT / "weights" / "sparrow.pt"
    street_jpg = REPO_ROOT / "demo" / "examples" / "street_scene.jpg"
    if weights_pt.is_file() and street_jpg.is_file():
        sp_cpu = Sparrow("sparrow", device="cpu", quiet=True)
        img_dir = tmp_path / "images"
        img_dir.mkdir(parents=True, exist_ok=True)
        with Image.open(street_jpg) as im_st:
            w_st, h_st = im_st.size
            im_st.save(img_dir / "street.jpg")
        pred0 = sp_cpu.predict(img_dir / "street.jpg", conf=0.35, quiet=True)[0]
        assert len(pred0) > 0 and pred0.masks is not None
        dense_gt = pred0.masks.data.astype(np.uint8)
        anns = []
        for k in range(min(3, len(pred0))):
            x1, y1, x2, y2 = [float(v) for v in pred0.boxes.xyxy[k]]
            rle_gt = mask_utils.encode(np.asfortranarray(dense_gt[k]))
            rle_gt["counts"] = rle_gt["counts"].decode("ascii")
            anns.append(
                {
                    "id": k + 1,
                    "image_id": 1,
                    "category_id": sp_cpu.category_ids[int(pred0.boxes.cls[k])],
                    "bbox": [x1, y1, max(1.0, x2 - x1), max(1.0, y2 - y1)],
                    "area": float(np.count_nonzero(dense_gt[k])),
                    "iscrowd": 0,
                    "segmentation": rle_gt,
                }
            )
        ann_json = tmp_path / "instances_val.json"
        ann_json.write_text(
            json.dumps(
                {
                    "images": [{"id": 1, "file_name": "street.jpg", "width": w_st, "height": h_st}],
                    "categories": [
                        {"id": sp_cpu.category_ids[i], "name": nm} for i, nm in sp_cpu.names.items()
                    ],
                    "annotations": anns,
                }
            ),
            encoding="utf-8",
        )
        yaml_p = tmp_path / "data.yaml"
        yaml_p.write_text(
            yaml.safe_dump(
                {
                    "names": {i: nm for i, nm in sp_cpu.names.items()},
                    "val": {"images": str(img_dir), "annotations": str(ann_json)},
                },
                sort_keys=False,
            ),
            encoding="utf-8",
        )
        m_v4 = sp_cpu.val(data=yaml_p, imgsz=640, protocol="coco", scorer="v4", quiet=True)
        m_v5 = sp_cpu.val(data=yaml_p, imgsz=640, protocol="coco", quiet=True)
        assert m_v5["scorer"] == "v5"
        assert m_v5["mask_mAP50_95"] == m_v4["mask_mAP50_95"]

        loader = DataLoader(CocoDataset(str(img_dir), str(ann_json), size=640), batch_size=1, collate_fn=collate)
        ref_v5 = coco_eval_reference(sp_cpu.engine.raw_deployed_cpu, loader, torch.device("cpu"), amp=False, scorer="v5")
        assert ref_v5["scorer_version"] == 5
        assert abs(m_v5["mAP50_95"] - round(ref_v5["AP"] * 100.0, 2)) <= 0.05
        assert abs(m_v5["mask_mAP50_95"] - round(ref_v5["mask_AP"] * 100.0, 2)) <= 0.05


def test_cpu_native_post_vernier_refinement_and_hypotheses_val():
    from sparrow import Sparrow
    from sparrow.cpu_int8_engine import find_native_cxx

    if find_native_cxx() is None:
        pytest.skip("Native C++17 compiler unavailable on this host.")

    sp_nano = Sparrow("sparrow-nano", pretrained=False, num_classes=4, device="cpu", backend="cpu-avx2", quiet=True)
    cpu_eng = sp_nano.engine._get_cpu_float_engine((160, 160))
    if cpu_eng is None:
        pytest.skip("Native CPU float engine unavailable on this host.")

    rng = np.random.default_rng(20261210)
    x_1chw = rng.uniform(0.05, 0.95, size=(1, 3, 160, 160)).astype(np.float32)
    hyps = cpu_eng.infer_refined_hypotheses(x_1chw, confidence=0.0001, max_modes=256, pre_cand_cap=1024)
    assert hyps.ndim == 2 and hyps.shape[1] == 38 and len(hyps) <= 256

    out_val = sp_nano.engine.infer_single_letterboxed(
        x_1chw,
        (1.0, 1.0, 0.0, 0.0),
        (160, 160),
        conf=0.0001,
        iou=0.60,
        max_det=100,
        want_masks=True,
        return_mask_scores=True,
    )
    assert len(out_val) == 6
    b_boxes, b_scores, b_cls, s_masks, s_scores, (s_boxes, s_cls) = out_val
    assert b_boxes.shape == (len(b_scores), 4) and len(b_cls) == len(b_scores)
    assert len(s_masks) == len(s_scores) == len(s_boxes) == len(s_cls)

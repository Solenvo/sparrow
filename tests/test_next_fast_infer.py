"""Tests for FastVernierAlign, FastProtoSolver, ExportableFieldTrunk, and FovealWavefrontRunner."""

import copy

import numpy as np
import pytest
import torch

from torch import nn

from sparrow.next_fast_infer import (
    CUDAGraphRunner,
    ExportableFieldTrunk,
    FastDeployedNextHead,
    FovealWavefrontRunner,
    upgrade_deployed_next,
)
from sparrow.next_model import NextConfig, SparrowNext


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA storage packing")
@pytest.mark.parametrize("turbo", [False, True])
def test_pack_cuda_weights_rebinds_parameters_and_inference_cache(turbo):
    from sparrow.cuda_hyper_tail import pack_and_pin_model_weights_in_l2

    model = nn.Conv2d(8, 4, 1, device="cuda").to(memory_format=torch.channels_last).eval()
    strides = model.weight.stride()
    model.register_buffer("offset", torch.arange(4, device="cuda"))
    with torch.inference_mode():
        cached = model.weight.half()
        model._typed_cache = {"half": (cached,)}
    original = [t.detach().clone() for t in (model.weight, model.bias, model.offset, cached)]
    if turbo:
        from sparrow.cuda_turbo_v6 import pin_turbo_weights_in_l2

        model.dev = model.weight.device
        model.s_aux = torch.cuda.Stream(device=model.dev)
        slab, _ = pin_turbo_weights_in_l2(model)
    else:
        slab, _ = pack_and_pin_model_weights_in_l2(model)
    assert slab is not None
    assert model.weight.stride() == strides
    for t, expected in zip((model.weight, model.bias, model.offset, cached), original):
        assert t.untyped_storage().data_ptr() == slab.data_ptr()
        assert (t.data_ptr() - slab.data_ptr()) % 256 == 0
        assert torch.equal(t, expected)


def _randomize_zero_init_heads(model: SparrowNext):
    with torch.no_grad():
        for m in model.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                if float(m.weight.abs().max()) == 0.0:
                    nn.init.normal_(m.weight, std=0.05)
                if m.bias is not None and float(m.bias.abs().max()) == 0.0:
                    nn.init.normal_(m.bias, std=0.02)
            elif isinstance(m, nn.BatchNorm2d):
                m.running_mean.normal_(0.0, 0.2)
                m.running_var.uniform_(0.5, 1.8)
                m.weight.uniform_(0.7, 1.4)
                m.bias.normal_(0.0, 0.1)
        if model.head.box_proto_solver is not None and model.head.box_proto_solver.gs_scale is not None:
            model.head.box_proto_solver.gs_scale.uniform_(0.1, 0.4)
        if model.proto_gen.coord_gain is not None:
            model.proto_gen.coord_gain.normal_(0.0, 0.15)


@pytest.mark.parametrize("sign_split,gs_bleed,dual_silu", [(False, False, False), (True, True, True)])
def test_upgrade_deployed_next_exact_equivalence(sign_split: bool, gs_bleed: bool, dual_silu: bool):
    torch.manual_seed(42)
    cfg = NextConfig(
        num_classes=6,
        channels=(16, 32, 64, 96),
        neck=48,
        head_dim=32,
        coef_hidden=24,
        mask_dim=32,
        vernier_align=24,
        box_proto_coef=32,
        sign_split_dcls=sign_split,
        gs_bleed=gs_bleed,
        dual_silu_coef=dual_silu,
    )
    model = SparrowNext(cfg).eval()
    for v in model.head.vernier_align:
        v.max_anchors = 48
    model.head.box_proto_solver.max_anchors = 48
    _randomize_zero_init_heads(model)

    dep_ref = model.deploy(default_size=128).eval()
    dep_fast = upgrade_deployed_next(copy.deepcopy(dep_ref)).eval()
    assert isinstance(dep_fast.head, FastDeployedNextHead)

    x = torch.rand(2, 3, 128, 128)
    with torch.no_grad():
        ref = dep_ref(x)["one"]
        got = dep_fast(x)["one"]
    assert torch.allclose(ref["boxes"], got["boxes"], atol=3e-4, rtol=3e-4)
    assert torch.allclose(ref["logits"], got["logits"], atol=2e-4, rtol=2e-4)
    assert torch.allclose(ref["coefficients"], got["coefficients"], atol=3e-4, rtol=3e-4)

    if torch.cuda.is_available():
        prev_tf32_mm = torch.backends.cuda.matmul.allow_tf32
        prev_tf32_cd = torch.backends.cudnn.allow_tf32
        try:
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            dep_ref_cu = dep_ref.cuda()
            dep_fast_cu = dep_fast.cuda()
            xc = x.cuda()
            with torch.no_grad():
                ref_cu = dep_ref_cu(xc)["one"]
                got_cu = dep_fast_cu(xc)["one"]
            assert torch.allclose(ref_cu["boxes"], got_cu["boxes"], atol=1e-3, rtol=1e-3)
            assert torch.allclose(ref_cu["logits"], got_cu["logits"], atol=5e-4, rtol=5e-4)
            assert torch.allclose(ref_cu["coefficients"], got_cu["coefficients"], atol=5e-4, rtol=5e-4)

            # Dynamic non-default resolution check (160x160 on default_size=128)
            xc_dyn = torch.rand(1, 3, 160, 160, device="cuda")
            with torch.no_grad():
                ref_dyn = dep_ref_cu(xc_dyn)["one"]
                got_dyn = dep_fast_cu(xc_dyn)["one"]
            assert torch.allclose(ref_dyn["boxes"], got_dyn["boxes"], atol=1e-3, rtol=1e-3)
            assert torch.allclose(ref_dyn["logits"], got_dyn["logits"], atol=5e-4, rtol=5e-4)
            assert torch.allclose(ref_dyn["coefficients"], got_dyn["coefficients"], atol=5e-4, rtol=5e-4)

            # NHWC (channels_last) memory-format check (both FP32 and Autocast FP16)
            dep_nhwc = copy.deepcopy(dep_fast_cu).to(memory_format=torch.channels_last)
            xc_nhwc = xc.contiguous(memory_format=torch.channels_last)
            with torch.no_grad():
                got_nhwc = dep_nhwc(xc_nhwc)["one"]
                with torch.autocast("cuda", dtype=torch.float16):
                    got_ac = dep_nhwc(xc_nhwc)["one"]
            assert torch.allclose(ref_cu["boxes"], got_nhwc["boxes"], atol=1e-3, rtol=1e-3)
            assert torch.allclose(ref_cu["logits"], got_nhwc["logits"], atol=5e-4, rtol=5e-4)
            assert torch.allclose(ref_cu["coefficients"], got_nhwc["coefficients"], atol=5e-4, rtol=5e-4)
            assert float((ref_cu["coefficients"] - got_ac["coefficients"].float()).abs().median()) < 2e-3

            # Native FP16 CUDAGraphRunner check (exact parity vs Eager .half() + p95 parity vs FP32)
            cg_runner = CUDAGraphRunner(dep_fast_cu, batch_size=2, img_size=128, fp16=True, channels_last=True, native_fp16=True)
            assert cg_runner.native_fp16 is True
            xc_half = xc_nhwc.half().contiguous(memory_format=torch.channels_last)
            got_cg = cg_runner(xc_half)["one"]
            dep_half_eager = copy.deepcopy(dep_fast_cu).half().to(memory_format=torch.channels_last).eval()
            with torch.no_grad():
                got_half_e = dep_half_eager(xc_half)["one"]
            assert torch.allclose(got_half_e["boxes"], got_cg["boxes"], atol=1e-4, rtol=1e-4)
            assert torch.allclose(got_half_e["logits"], got_cg["logits"], atol=1e-3, rtol=1e-3)
            assert torch.allclose(got_half_e["coefficients"], got_cg["coefficients"], atol=1e-3, rtol=1e-3)
            assert float((ref_cu["coefficients"] - got_cg["coefficients"].float()).abs().median()) < 1e-3
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32_mm
            torch.backends.cudnn.allow_tf32 = prev_tf32_cd


def test_exportable_field_trunk_onnx_and_foveal_runner(tmp_path):
    onnx = pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")

    torch.manual_seed(99)
    cfg = NextConfig(
        num_classes=6,
        channels=(16, 32, 64, 96),
        neck=48,
        head_dim=32,
        coef_hidden=24,
        mask_dim=32,
        vernier_align=24,
        box_proto_coef=32,
        sign_split_dcls=True,
        gs_bleed=True,
    )
    model = SparrowNext(cfg).eval()
    _randomize_zero_init_heads(model)
    dep = model.deploy(default_size=640).eval()
    trunk = ExportableFieldTrunk(copy.deepcopy(dep)).eval()

    onnx_path = tmp_path / "field_trunk.onnx"
    x = torch.rand(1, 3, 640, 640)
    out_names = ["protos", "vis_protos", "cls_max", "cls_all", "dfl_all", "ref_all", "coef_all", "gr0", "gr1", "gr2"]
    torch.onnx.export(
        trunk,
        x,
        onnx_path,
        input_names=["images"],
        output_names=out_names,
        opset_version=17,
        dynamo=False,
    )
    loaded = onnx.load(onnx_path)
    onnx.checker.check_model(loaded)
    op_types = {node.op_type for node in loaded.graph.node}
    assert "GridSample" not in op_types
    assert "ScatterElements" not in op_types
    assert "TopK" not in op_types

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    runner_pt = FovealWavefrontRunner(copy.deepcopy(dep), ort_session=None)
    runner_ort = FovealWavefrontRunner(copy.deepcopy(dep), ort_session=sess)

    dets_pt, _ = runner_pt(x, confidence=0.25, decode_masks=False)
    dets_ort, _ = runner_ort(x, confidence=0.25, decode_masks=False)
    assert dets_pt.shape == dets_ort.shape
    if len(dets_pt) > 0:
        np.testing.assert_allclose(dets_pt[:, :5], dets_ort[:, :5], rtol=1e-3, atol=2e-3)

"""Unit tests for SparrowCpuInt8Engine (native C++17 AVX-VNNI + int16-DW + Sparse Stencil CPU INT8 runtime)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from sparrow.cpu_int8_engine import (
    SparrowCpuDynamicInt8Engine,
    SparrowCpuFloatEngine,
    SparrowCpuInt8Engine,
    find_native_cxx,
)
from sparrow.next_model import NextConfig, SparrowNext
from sparrow.utils import detect_cpu_isa


def test_mingw_avx512_uses_and_reports_avx2(monkeypatch):
    from types import SimpleNamespace

    import sparrow.cpu_int8_engine as native
    from sparrow.backends import _format_cpu_native_tier

    hardware = dict(x86_64=True, avx2=True, avx512f=True, avx512bw=True, avx512_vnni=True)
    monkeypatch.setattr(native, "os", SimpleNamespace(name="nt"))
    monkeypatch.setattr(native, "find_native_cxx", lambda: ("gnu", "g++.exe", None))
    target = native.native_cpu_isa(hardware)
    assert target["mingw_avx2"] and target["avx2"]
    assert not any(target[k] for k in ("avx512f", "avx512bw", "avx512_vnni"))
    assert "AVX2" in _format_cpu_native_tier(hardware)
    assert "AVX2" in _format_cpu_native_tier(hardware, dyn_int8=True)

    monkeypatch.setattr(native, "find_native_cxx", lambda: ("msvc", "cl.exe", None))
    assert "AVX-512" in _format_cpu_native_tier(hardware)
    assert hardware["avx512f"]


def test_cpu_int8_engine_build_and_end_to_end_shapes():
    if find_native_cxx() is None:
        pytest.skip("No native C++17 compiler installed")

    isa = detect_cpu_isa()
    torch.manual_seed(0)
    cfg = NextConfig(
        num_classes=80,
        vernier_align=48,
        vernier_passes=2,
        box_proto_coef=64,
        gs_bleed=True,
        dual_silu_coef=True,
        detach_aux_proto=True,
        const_proto=True,
    )
    model = SparrowNext(cfg).eval()
    dep = model.deploy(default_size=640).cpu().eval()

    x = np.random.RandomState(42).rand(4, 3, 640, 640).astype(np.float32)

    # Lossless native float + zero-calibration Dynamic-INT8 work on both x86_64 and ARM64
    for eng_cls in (SparrowCpuFloatEngine, SparrowCpuDynamicInt8Engine):
        eng_native = eng_cls(dep, n_threads=2, in_hw=(320, 320))
        dets_n, masks_n = eng_native.infer_u8_canvas(
            np.zeros((320, 320, 3), dtype=np.uint8),
            is_bgr=True,
            confidence=0.25,
            decode_masks=True,
            transform=(0.5, 0.5, 0.0, 0.0),
            original_size=(640, 640),
        )
        assert dets_n.ndim == 2 and dets_n.shape[1] == 6
        assert len(masks_n) == len(dets_n)

    if not isa.get("x86_64"):
        with pytest.raises(RuntimeError):
            SparrowCpuInt8Engine(dep, x, n_threads=2)
        return

    eng = SparrowCpuInt8Engine(dep, x, n_threads=2)

    assert eng.arena_bytes < 24 * 1024 * 1024
    assert eng.blob_bytes < 12 * 1024 * 1024

    dets, masks = eng(
        x[0],
        confidence=0.25,
        decode_masks=True,
        transform=(0.8, 0.8, 0.0, 64.0),
        original_size=(800, 640),
    )
    assert dets.ndim == 2 and dets.shape[1] == 6
    assert len(masks) == len(dets)
    for m in masks:
        full = m.to_full()
        assert full.shape == (640, 800)
        assert full.dtype == np.bool_

    # Low-confidence Top-2 class expansion path (pre_cand_cap=400, max_modes=80)
    dets_low, masks_low = eng(
        x[0],
        confidence=0.01,
        max_modes=80,
        pre_cand_cap=400,
        decode_masks=True,
        transform=(1.0, 1.0, 0.0, 0.0),
        original_size=(640, 640),
    )
    assert dets_low.ndim == 2 and dets_low.shape[1] == 6
    assert len(masks_low) == len(dets_low)

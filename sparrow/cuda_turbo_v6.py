"""Sparrow-HyperEngine v6.5 ("Silicon-Turbo"): Zero-Loss Sub-0.55ms GPU Inference Engine.

Every single kernel is engineered for 1-wave SM saturation, exact FP16 rounding parity, & zero redundant compute:
  1. 2D 8x8 / 4x8 Halo-Cached SMEM Depthwise Conv (`sparrow_dwconv2d_smem_nhwc`: 1 __syncthreads(), exact bias order).
  2. Horizontal 3-Level Multi-Scale Head Fusion (flattens P3 80x80 + P4 40x40 + P5 20x20 = 8,400 anchors
     into single full-GPU-wave kernels: collapses 36 sequential head launches -> 11 launches!).
  3. Small-M Native cuBLASLt `s161616gemm` (`addmm_`) + Fused Context 2D-RoPE (`TurboDwOp` CPE/FFN).
  4. Two-Ended Contiguous Active Compactor (`sparrow_topk_compact_3lvl_i32_kernel`) + Zero-Spill 4-Warp/8-Warp
     Single-CTA Fused `Vernier + Solver` + Monotone Zero-`out_logits` E2E Path + Sub-8us `384`-Candidate
     Parallel-Bitmask NMS & High-Occupancy Tensor-Core `160x160` Mask Decode.
  5. 2-Stream Fork-Join `CUDAGraph` overlapping Pre-Projected `ProtoGen` (`sparrow_proto_4way_sum`) with
     `3-Level DualTowers + TowerReadout` and `BiFPN Lateral Projections` with `Stage3 + Context1`,
     all with Multi-Stream L2 SRAM Weight Pinning.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:
    HAS_TRITON = False

    class _TritonStub:
        @staticmethod
        def jit(fn=None, **_kwargs):
            return fn if fn is not None else (lambda f: f)

        @staticmethod
        def cdiv(a: int, b: int) -> int:
            return (a + b - 1) // b

        @staticmethod
        def next_power_of_2(n: int) -> int:
            return 1 if n <= 1 else 1 << (int(n) - 1).bit_length()

    class _TlStub:
        constexpr = int

    triton = _TritonStub()  # type: ignore[assignment]
    tl = _TlStub()  # type: ignore[assignment]

from .cuda_hyper_tail import (
    _CudaStreamAttrValue,
    _compile_nvcc_shared,
    _default_cuda_cache_dir,
    _find_nvcc,
    _get_cudart,
    _shared_lib_ext,
)
from .utils import is_rocm_available
import sparrow.next_fast_infer as nfi


_TURBO_LIBS: dict[tuple[str, str], ctypes.CDLL] = {}


def load_cuda_turbo_v6(dev: torch.device | int = 0) -> ctypes.CDLL | None:
    if not HAS_TRITON or not torch.cuda.is_available() or is_rocm_available() or os.name == "nt":
        return None
    cc_maj, cc_min = torch.cuda.get_device_capability(dev)
    if cc_maj < 8:
        # Silicon-Turbo v6.5 uses Ampere+ (sm_80+) Tensor-Core & SMEM halo budgets;
        # Turing (sm_75) and earlier GPUs fall back cleanly to CUDAGraph / ATen.
        return None
    arch_str = f"{cc_maj}{cc_min}"
    cu_path = Path(__file__).resolve().parent / "_cuda_turbo_v6.cu"
    if not cu_path.exists():
        return None

    digest = hashlib.sha1(cu_path.read_bytes()).hexdigest()[:16]
    key = (digest, arch_str)
    if key in _TURBO_LIBS:
        return _TURBO_LIBS[key]

    cache_dir = _default_cuda_cache_dir()
    ext = _shared_lib_ext()
    so_path = cache_dir / f"libsparrow_turbo_v6_{digest}_sm{arch_str}{ext}"

    if not so_path.exists():
        nvcc_bin = _find_nvcc()
        if nvcc_bin is None:
            return None
        if not _compile_nvcc_shared(nvcc_bin, cu_path, so_path, cc_maj, cc_min):
            return None

    try:
        _get_cudart()
        lib = ctypes.CDLL(str(so_path))
    except Exception:
        return None
    vp, i32, i64, f32 = ctypes.c_void_p, ctypes.c_int, ctypes.c_int64, ctypes.c_float

    lib.sparrow_launch_dwconv2d_smem.argtypes = [
        i32, i32, i32, vp, vp, vp, vp,
        i32, i32, i32, i32, i32, i32, i32, i32, vp,
    ]
    lib.sparrow_launch_dwconv2d_smem.restype = None

    lib.sparrow_launch_3lvl_dwconv2d_smem.argtypes = [
        i32, i32, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp,
        i32, i32, i32, i32, i32, i32, i32, i32, i32, vp,
    ]
    lib.sparrow_launch_3lvl_dwconv2d_smem.restype = None

    lib.sparrow_launch_3lvl_avgpool_cp_tc.argtypes = [
        vp, vp, vp, vp, vp, vp, vp, vp, vp, vp,
        i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, vp,
    ]
    lib.sparrow_launch_3lvl_avgpool_cp_tc.restype = None

    lib.sparrow_launch_vernier_8w.argtypes = [
        vp,
        vp, i64, i64, i64, i64, i32, i32,
        vp, i64, i64, i64, i64, i32, i32,
        vp, i64, i64, i64, i64, i32, i32,
        vp, vp, vp, vp, vp, vp, vp,
        vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp,
        i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32,
        i32, i32, f32, f32, i32, i32, i32, i32, i32, i32, i32, vp,
    ]
    lib.sparrow_launch_vernier_8w.restype = None

    lib.sparrow_launch_solver_8w.argtypes = [
        vp, vp, vp, vp, vp, vp, vp, vp,
        vp, vp, vp, vp, vp, vp, vp, vp, vp,
        vp, vp, vp, vp, vp, vp, vp, vp, vp,
        i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32,
        i32, i32, f32, f32, f32, f32, f32,
        i32, i32, i32, i32, f32, f32, i32, i32, vp,
    ]
    lib.sparrow_launch_solver_8w.restype = None

    lib.sparrow_launch_vernier_solver_8w_fused.argtypes = [
        vp,
        vp, i64, i64, i64, i64, i32, i32,
        vp, i64, i64, i64, i64, i32, i32,
        vp, i64, i64, i64, i64, i32, i32,
        vp, vp, vp, vp, vp, vp, vp,
        vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp,
        vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp,
        i32, i32, i32, i32, i32,
        i32, i32, i32, i32, i32, i32,
        i32, i32, f32, f32,
        f32, f32, f32,
        i32, i32, i32, i32, i32,
        i32, i32, i32, f32, f32, i32, i32,
        i32, vp,
    ]
    lib.sparrow_launch_vernier_solver_8w_fused.restype = None

    lib.sparrow_launch_proto_4way_sum.argtypes = [vp, vp, vp, vp, vp, i32, i32, i32, i32, vp]
    lib.sparrow_launch_proto_4way_sum.restype = None

    lib.sparrow_launch_fast_e2e_nms_masks.argtypes = [
        vp, vp, vp, vp, vp, vp, vp, vp, vp,
        i32, i32, i32, i32, f32, f32, f32, vp,
    ]
    lib.sparrow_launch_fast_e2e_nms_masks.restype = None

    lib.sparrow_launch_topk_vernier_solver_1w_fused.argtypes = [
        vp,
        vp, i64, i64, i64, i64, i32, i32,
        vp, i64, i64, i64, i64, i32, i32,
        vp, i64, i64, i64, i64, i32, i32,
        vp, vp, vp, vp, vp,
        vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp,
        vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp,
        i32, i32, i32, i32, i32,
        i32, i32, i32,
        i32, i32, f32, f32,
        f32, f32, f32,
        i32, i32, i32, i32, i32,
        i32, i32, i32, f32, f32, i32, i32,
        i32, f32, f32, i32, vp,
    ]
    lib.sparrow_launch_topk_vernier_solver_1w_fused.restype = None

    _TURBO_LIBS[key] = lib
    return lib


@triton.jit
def _pw_silu_add2_epilogue_kernel(
    x_ptr, w_ptr, b_ptr, a_ptr, r_ptr, y_ptr,
    M,
    K_IN: tl.constexpr,
    N_OUT: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_n = tl.cdiv(N_OUT, BLOCK_N)
    pid_m = pid // num_pid_n
    pid_n = pid % num_pid_n

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < M
    mask_n = offs_n < N_OUT

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in tl.static_range(0, K_IN, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        mk = offs_k < K_IN
        a = tl.load(x_ptr + offs_m[:, None] * K_IN + offs_k[None, :], mask=mask_m[:, None] & mk[None, :], other=0.0)
        b = tl.load(w_ptr + offs_k[:, None] * N_OUT + offs_n[None, :], mask=mk[:, None] & mask_n[None, :], other=0.0)
        acc += tl.dot(a, b)

    if HAS_BIAS:
        acc += tl.load(b_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)[None, :]
    acc = (acc * tl.sigmoid(acc)).to(y_ptr.dtype.element_ty).to(tl.float32)
    mask_io = mask_m[:, None] & mask_n[None, :]
    acc += tl.load(a_ptr + offs_m[:, None] * N_OUT + offs_n[None, :], mask=mask_io, other=0.0).to(tl.float32)
    acc += tl.load(r_ptr + offs_m[:, None] * N_OUT + offs_n[None, :], mask=mask_io, other=0.0).to(tl.float32)
    tl.store(y_ptr + offs_m[:, None] * N_OUT + offs_n[None, :], acc.to(y_ptr.dtype.element_ty), mask=mask_io)


# ============================================================================
# Horizontal 3-Level Software-Pipelined Triton Kernels (P3 + P4 + P5 = 1 Wave!)
# ============================================================================
@triton.jit
def _3lvl_pw_epilogue_kernel(
    x0_ptr, x1_ptr, x2_ptr,
    w0_ptr, b0_ptr, w1_ptr, b1_ptr, w2_ptr, b2_ptr,
    r0_ptr, r1_ptr, r2_ptr,
    y0_ptr, y1_ptr, y2_ptr,
    M0, M1, M2,
    t0_m, t1_m, tot_m,
    K_IN: tl.constexpr,
    N_OUT: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    HAS_SILU: tl.constexpr,
    HAS_RES: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_n = tl.cdiv(N_OUT, BLOCK_N)
    bm_tile = pid // num_pid_n
    pid_n = pid % num_pid_n

    b_idx = bm_tile // tot_m
    rem_m = bm_tile % tot_m

    if rem_m < t0_m:
        M_l = M0
        loc_m = rem_m
        x_p = x0_ptr + b_idx * M0 * K_IN
        w_p = w0_ptr
        b_p = b0_ptr
        r_p = r0_ptr + b_idx * M0 * N_OUT
        y_p = y0_ptr + b_idx * M0 * N_OUT
    elif rem_m < t0_m + t1_m:
        M_l = M1
        loc_m = rem_m - t0_m
        x_p = x1_ptr + b_idx * M1 * K_IN
        w_p = w1_ptr
        b_p = b1_ptr
        r_p = r1_ptr + b_idx * M1 * N_OUT
        y_p = y1_ptr + b_idx * M1 * N_OUT
    else:
        M_l = M2
        loc_m = rem_m - (t0_m + t1_m)
        x_p = x2_ptr + b_idx * M2 * K_IN
        w_p = w2_ptr
        b_p = b2_ptr
        r_p = r2_ptr + b_idx * M2 * N_OUT
        y_p = y2_ptr + b_idx * M2 * N_OUT

    offs_m = loc_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < M_l
    mask_n = offs_n < N_OUT

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in tl.static_range(0, K_IN, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        mk = offs_k < K_IN
        a = tl.load(x_p + offs_m[:, None] * K_IN + offs_k[None, :], mask=mask_m[:, None] & mk[None, :], other=0.0)
        b = tl.load(w_p + offs_k[:, None] * N_OUT + offs_n[None, :], mask=mk[:, None] & mask_n[None, :], other=0.0)
        acc += tl.dot(a, b)

    if HAS_BIAS:
        acc += tl.load(b_p + offs_n, mask=mask_n, other=0.0).to(tl.float32)[None, :]
    if HAS_RES:
        acc += tl.load(r_p + offs_m[:, None] * N_OUT + offs_n[None, :], mask=mask_m[:, None] & mask_n[None, :], other=0.0).to(tl.float32)
    if HAS_SILU:
        acc = acc * tl.sigmoid(acc)

    tl.store(y_p + offs_m[:, None] * N_OUT + offs_n[None, :], acc.to(y0_ptr.dtype.element_ty), mask=mask_m[:, None] & mask_n[None, :])


@triton.jit
def _3lvl_grouped2_pw_silu_kernel(
    x0_ptr, x1_ptr, x2_ptr,
    w0_ptr, b0_ptr, w1_ptr, b1_ptr, w2_ptr, b2_ptr,
    y0_ptr, y1_ptr, y2_ptr,
    M0, M1, M2,
    t0_m, t1_m, tot_m,
    C_IN_G: tl.constexpr,
    C_OUT_G: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    n_tiles_g = tl.cdiv(C_OUT_G, BLOCK_N)
    tot_n = 2 * n_tiles_g
    bm_tile = pid // tot_n
    pid_n_tot = pid % tot_n
    g = pid_n_tot // n_tiles_g
    pid_n = pid_n_tot % n_tiles_g

    b_idx = bm_tile // tot_m
    rem_m = bm_tile % tot_m
    C_IN: tl.constexpr = 2 * C_IN_G
    C_OUT: tl.constexpr = 2 * C_OUT_G

    if rem_m < t0_m:
        M_l = M0
        loc_m = rem_m
        x_p = x0_ptr + b_idx * M0 * C_IN + g * C_IN_G
        w_p = w0_ptr + g * C_IN_G * C_OUT_G
        b_p = b0_ptr + g * C_OUT_G
        y_p = y0_ptr + b_idx * M0 * C_OUT + g * C_OUT_G
    elif rem_m < t0_m + t1_m:
        M_l = M1
        loc_m = rem_m - t0_m
        x_p = x1_ptr + b_idx * M1 * C_IN + g * C_IN_G
        w_p = w1_ptr + g * C_IN_G * C_OUT_G
        b_p = b1_ptr + g * C_OUT_G
        y_p = y1_ptr + b_idx * M1 * C_OUT + g * C_OUT_G
    else:
        M_l = M2
        loc_m = rem_m - (t0_m + t1_m)
        x_p = x2_ptr + b_idx * M2 * C_IN + g * C_IN_G
        w_p = w2_ptr + g * C_IN_G * C_OUT_G
        b_p = b2_ptr + g * C_OUT_G
        y_p = y2_ptr + b_idx * M2 * C_OUT + g * C_OUT_G

    offs_m = loc_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < M_l
    mask_n = offs_n < C_OUT_G

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in tl.static_range(0, C_IN_G, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        mk = offs_k < C_IN_G
        a = tl.load(x_p + offs_m[:, None] * C_IN + offs_k[None, :], mask=mask_m[:, None] & mk[None, :], other=0.0)
        b = tl.load(w_p + offs_k[:, None] * C_OUT_G + offs_n[None, :], mask=mk[:, None] & mask_n[None, :], other=0.0)
        acc += tl.dot(a, b)

    acc += tl.load(b_p + offs_n, mask=mask_n, other=0.0).to(tl.float32)[None, :]
    acc = acc * tl.sigmoid(acc)
    tl.store(y_p + offs_m[:, None] * C_OUT + offs_n[None, :], acc.to(y0_ptr.dtype.element_ty), mask=mask_m[:, None] & mask_n[None, :])


@triton.jit
def _3lvl_coef_readout_fused_neg_kernel(
    h0_ptr, n0_ptr, h1_ptr, n1_ptr, h2_ptr, n2_ptr,
    w0_ptr, wn0_ptr, b0_ptr,
    w1_ptr, wn1_ptr, b1_ptr,
    w2_ptr, wn2_ptr, b2_ptr,
    y0_ptr, y1_ptr, y2_ptr,
    M0, M1, M2, t0_m, t1_m, tot_m,
    C_IN: tl.constexpr,
    N_OUT: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_n = tl.cdiv(N_OUT, 64)
    bm_tile = pid // num_pid_n
    pid_n = pid % num_pid_n

    b_idx = bm_tile // tot_m
    rem_m = bm_tile % tot_m

    if rem_m < t0_m:
        M_l = M0
        loc_m = rem_m
        h_p = h0_ptr + b_idx * M0 * C_IN
        n_p = n0_ptr + b_idx * M0 * C_IN
        w_p = w0_ptr; wn_p = wn0_ptr; b_p = b0_ptr
        y_p = y0_ptr + b_idx * M0 * N_OUT
    elif rem_m < t0_m + t1_m:
        M_l = M1
        loc_m = rem_m - t0_m
        h_p = h1_ptr + b_idx * M1 * C_IN
        n_p = n1_ptr + b_idx * M1 * C_IN
        w_p = w1_ptr; wn_p = wn1_ptr; b_p = b1_ptr
        y_p = y1_ptr + b_idx * M1 * N_OUT
    else:
        M_l = M2
        loc_m = rem_m - (t0_m + t1_m)
        h_p = h2_ptr + b_idx * M2 * C_IN
        n_p = n2_ptr + b_idx * M2 * C_IN
        w_p = w2_ptr; wn_p = wn2_ptr; b_p = b2_ptr
        y_p = y2_ptr + b_idx * M2 * N_OUT

    offs_m = loc_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * 64 + tl.arange(0, 64)
    mask_m = offs_m < M_l
    mask_n = offs_n < N_OUT

    acc = tl.zeros((BLOCK_M, 64), dtype=tl.float32)
    for k0 in tl.static_range(0, C_IN, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        mk = offs_k < C_IN
        ah = tl.load(h_p + offs_m[:, None] * C_IN + offs_k[None, :], mask=mask_m[:, None] & mk[None, :], other=0.0)
        bh = tl.load(w_p + offs_k[:, None] * N_OUT + offs_n[None, :], mask=mk[:, None] & mask_n[None, :], other=0.0)
        acc += tl.dot(ah, bh)
        if pid_n == 0:
            an = tl.load(n_p + offs_m[:, None] * C_IN + offs_k[None, :], mask=mask_m[:, None] & mk[None, :], other=0.0)
            bn = tl.load(wn_p + offs_k[:, None] * 64 + tl.arange(0, 64)[None, :], mask=mk[:, None], other=0.0)
            acc += tl.dot(an, bn)

    acc += tl.load(b_p + offs_n, mask=mask_n, other=0.0).to(tl.float32)[None, :]
    tl.store(y_p + offs_m[:, None] * N_OUT + offs_n[None, :], acc.to(y0_ptr.dtype.element_ty), mask=mask_m[:, None] & mask_n[None, :])


@triton.jit
def _3lvl_dense_pass1_nhwc_kernel(
    ro0_ptr, ro1_ptr, ro2_ptr,
    cp0_ptr, cp1_ptr, cp2_ptr,
    xy0_ptr, xy1_ptr, xy2_ptr,
    wcm0_ptr, wcm1_ptr, wcm2_ptr,
    sxs0_ptr, sxs1_ptr, sxs2_ptr,
    hid0_ptr, hid1_ptr, hid2_ptr,
    neg0_ptr, neg1_ptr, neg2_ptr,
    W0, HW0, W1, HW1, W2, HW2,
    t0_hw, t1_hw,
    inv_w, inv_h,
    RO_STRIDE: tl.constexpr,
    C_coef: tl.constexpr,
    C_dfl_off: tl.constexpr,
    HAS_NEG: tl.constexpr,
    BLOCK_HW: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_t = tl.program_id(1)

    if pid_t < t0_hw:
        loc_t = pid_t
        W = W0; HW = HW0; stride_px = 8.0
        ro_p = ro0_ptr + pid_b * HW0 * RO_STRIDE
        cp_p = cp0_ptr + pid_b * HW0 * C_coef
        xy_p = xy0_ptr; wcm_p = wcm0_ptr; sxs_p = sxs0_ptr
        hid_p = hid0_ptr + pid_b * HW0 * C_coef
        neg_p = neg0_ptr + pid_b * HW0 * C_coef
    elif pid_t < t0_hw + t1_hw:
        loc_t = pid_t - t0_hw
        W = W1; HW = HW1; stride_px = 16.0
        ro_p = ro1_ptr + pid_b * HW1 * RO_STRIDE
        cp_p = cp1_ptr + pid_b * HW1 * C_coef
        xy_p = xy1_ptr; wcm_p = wcm1_ptr; sxs_p = sxs1_ptr
        hid_p = hid1_ptr + pid_b * HW1 * C_coef
        neg_p = neg1_ptr + pid_b * HW1 * C_coef
    else:
        loc_t = pid_t - (t0_hw + t1_hw)
        W = W2; HW = HW2; stride_px = 32.0
        ro_p = ro2_ptr + pid_b * HW2 * RO_STRIDE
        cp_p = cp2_ptr + pid_b * HW2 * C_coef
        xy_p = xy2_ptr; wcm_p = wcm2_ptr; sxs_p = sxs2_ptr
        hid_p = hid2_ptr + pid_b * HW2 * C_coef
        neg_p = neg2_ptr + pid_b * HW2 * C_coef

    offs_hw = loc_t * BLOCK_HW + tl.arange(0, BLOCK_HW)
    m_hw = offs_hw < HW
    k16 = tl.arange(0, 16)
    k16_f = k16.to(tl.float32)[None, :]

    d0 = tl.zeros([BLOCK_HW], dtype=tl.float32)
    d1 = tl.zeros([BLOCK_HW], dtype=tl.float32)
    d2 = tl.zeros([BLOCK_HW], dtype=tl.float32)
    d3 = tl.zeros([BLOCK_HW], dtype=tl.float32)

    for s in tl.static_range(0, 4):
        c_off = C_dfl_off + s * 16 + k16[None, :]
        v = tl.load(ro_p + offs_hw[:, None] * RO_STRIDE + c_off, mask=m_hw[:, None], other=0.0).to(tl.float32)
        vmax = tl.max(v, axis=1, keep_dims=True)
        p = tl.exp(v - vmax)
        exp_b = tl.sum(p * k16_f, axis=1) / tl.sum(p, axis=1)
        sxs = tl.load(sxs_p + s).to(tl.float32)
        dp = exp_b * sxs
        if s == 0: d0 = dp
        elif s == 1: d1 = dp
        elif s == 2: d2 = dp
        else: d3 = dp

    y_idx = offs_hw // W
    x_idx = offs_hw % W
    cx = (x_idx.to(tl.float32) + 0.5) * stride_px
    cy = (y_idx.to(tl.float32) + 0.5) * stride_px

    xc = (2.0 * cx + (d2 - d0)) * inv_w - 1.0
    yc = (2.0 * cy + (d3 - d1)) * inv_h - 1.0
    bw = tl.minimum(tl.maximum((d0 + d2) * inv_w, 1.0e-3), 2.0)
    bh = tl.minimum(tl.maximum((d1 + d3) * inv_h, 1.0e-3), 2.0)
    c13 = 1.0 / 3.0
    g4 = xc * xc - c13
    g5 = yc * yc - c13
    g6 = xc * yc
    g7 = tl.sqrt(bw * bh)

    for c0 in tl.static_range(0, C_coef, 32):
        offs_c = c0 + tl.arange(0, 32)
        mc = offs_c < C_coef
        m_io = m_hw[:, None] & mc[None, :]

        cb = tl.load(ro_p + offs_hw[:, None] * RO_STRIDE + offs_c[None, :], mask=m_io, other=0.0).to(tl.float32)
        cp = tl.load(cp_p + offs_hw[:, None] * C_coef + offs_c[None, :], mask=m_io, other=0.0).to(tl.float32)
        xy = tl.load(xy_p + offs_hw[:, None] * C_coef + offs_c[None, :], mask=m_io, other=0.0).to(tl.float32)

        w0 = tl.load(wcm_p + 0 * C_coef + offs_c, mask=mc, other=0.0).to(tl.float32)
        w1 = tl.load(wcm_p + 1 * C_coef + offs_c, mask=mc, other=0.0).to(tl.float32)
        w2 = tl.load(wcm_p + 2 * C_coef + offs_c, mask=mc, other=0.0).to(tl.float32)
        w3 = tl.load(wcm_p + 3 * C_coef + offs_c, mask=mc, other=0.0).to(tl.float32)
        w4 = tl.load(wcm_p + 4 * C_coef + offs_c, mask=mc, other=0.0).to(tl.float32)
        w5 = tl.load(wcm_p + 5 * C_coef + offs_c, mask=mc, other=0.0).to(tl.float32)
        w6 = tl.load(wcm_p + 6 * C_coef + offs_c, mask=mc, other=0.0).to(tl.float32)
        w7 = tl.load(wcm_p + 7 * C_coef + offs_c, mask=mc, other=0.0).to(tl.float32)

        gm = (
            xc[:, None] * w0[None, :] + yc[:, None] * w1[None, :]
            + bw[:, None] * w2[None, :] + bh[:, None] * w3[None, :]
            + g4[:, None] * w4[None, :] + g5[:, None] * w5[None, :]
            + g6[:, None] * w6[None, :] + g7[:, None] * w7[None, :]
        )
        u = cb + cp + xy + gm
        sig_u = tl.sigmoid(u)
        pos = u * sig_u
        tl.store(hid_p + offs_hw[:, None] * C_coef + offs_c[None, :], pos.to(hid0_ptr.dtype.element_ty), mask=m_io)
        if HAS_NEG:
            neg = pos - u
            tl.store(neg_p + offs_hw[:, None] * C_coef + offs_c[None, :], neg.to(neg0_ptr.dtype.element_ty), mask=m_io)


@triton.jit
def _3lvl_dense_pass2_nhwc_kernel(
    ro0_ptr, ro1_ptr, ro2_ptr,
    cr0_ptr, cr1_ptr, cr2_ptr,
    sc0_ptr, sc1_ptr, sc2_ptr,
    out_boxes_ptr, out_logits_ptr, out_coefs_ptr, out_amax_ptr, out_argmax_ptr,
    W0, HW0, W1, HW1, W2, HW2,
    HW_tot, t0_hw, t1_hw,
    RO_STRIDE: tl.constexpr,
    CR_STRIDE: tl.constexpr,
    C_coef: tl.constexpr,
    C_cls: tl.constexpr,
    WRITE_LOGITS: tl.constexpr,
    WRITE_ARGMAX: tl.constexpr,
    BLOCK_HW: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_t = tl.program_id(1)

    if pid_t < t0_hw:
        loc_t = pid_t
        W = W0; HW = HW0; anch_off = 0; stride_px = 8.0
        ro_p = ro0_ptr + pid_b * HW0 * RO_STRIDE
        cr_p = cr0_ptr + pid_b * HW0 * CR_STRIDE
        sc_p = sc0_ptr
    elif pid_t < t0_hw + t1_hw:
        loc_t = pid_t - t0_hw
        W = W1; HW = HW1; anch_off = HW0; stride_px = 16.0
        ro_p = ro1_ptr + pid_b * HW1 * RO_STRIDE
        cr_p = cr1_ptr + pid_b * HW1 * CR_STRIDE
        sc_p = sc1_ptr
    else:
        loc_t = pid_t - (t0_hw + t1_hw)
        W = W2; HW = HW2; anch_off = HW0 + HW1; stride_px = 32.0
        ro_p = ro2_ptr + pid_b * HW2 * RO_STRIDE
        cr_p = cr2_ptr + pid_b * HW2 * CR_STRIDE
        sc_p = sc2_ptr

    offs_hw = loc_t * BLOCK_HW + tl.arange(0, BLOCK_HW)
    m_hw = offs_hw < HW
    anch_idx = pid_b * HW_tot + anch_off + offs_hw

    offs_c32 = tl.arange(0, 32)
    cf = tl.load(cr_p + offs_hw[:, None] * CR_STRIDE + offs_c32[None, :], mask=m_hw[:, None], other=0.0)
    tl.store(out_coefs_ptr + anch_idx[:, None] * 32 + offs_c32[None, :], cf, mask=m_hw[:, None])

    cls_max_acc = tl.full([BLOCK_HW], -1.0e9, dtype=tl.float32)
    cls_arg_acc = tl.zeros([BLOCK_HW], dtype=tl.int32)
    for c_blk in tl.static_range(0, C_cls, 32):
        c_idx = c_blk + offs_c32
        mc = c_idx < C_cls
        m_io = m_hw[:, None] & mc[None, :]
        c0 = tl.load(ro_p + offs_hw[:, None] * RO_STRIDE + (C_coef + c_idx[None, :]), mask=m_io, other=0.0).to(tl.float32)
        cd = tl.load(cr_p + offs_hw[:, None] * CR_STRIDE + (32 + c_idx[None, :]), mask=m_io, other=0.0).to(tl.float32)
        csum = c0 + cd
        if WRITE_LOGITS:
            tl.store(out_logits_ptr + anch_idx[:, None] * C_cls + c_idx[None, :], csum.to(out_logits_ptr.dtype.element_ty), mask=m_io)
        valid_c = tl.where(mc[None, :], csum, -1.0e9)
        if WRITE_ARGMAX:
            cur_max = tl.max(valid_c, axis=1)
            cur_arg = tl.argmax(valid_c, axis=1)
            better = cur_max > cls_max_acc
            cls_arg_acc = tl.where(better, c_blk + cur_arg, cls_arg_acc)
            cls_max_acc = tl.maximum(cls_max_acc, cur_max)
        else:
            cls_max_acc = tl.maximum(cls_max_acc, tl.max(valid_c, axis=1))
    tl.store(out_amax_ptr + anch_idx, cls_max_acc.to(out_amax_ptr.dtype.element_ty), mask=m_hw)
    if WRITE_ARGMAX:
        tl.store(out_argmax_ptr + anch_idx, cls_arg_acc.to(tl.uint8), mask=m_hw)

    k16 = tl.arange(0, 16)
    k16_f = k16.to(tl.float32)[None, :]
    ro_dfl_off = C_coef + C_cls
    cr_dfl_off = 32 + C_cls
    cr_ref_off = 32 + C_cls + 64

    d0 = tl.zeros([BLOCK_HW], dtype=tl.float32)
    d1 = tl.zeros([BLOCK_HW], dtype=tl.float32)
    d2 = tl.zeros([BLOCK_HW], dtype=tl.float32)
    d3 = tl.zeros([BLOCK_HW], dtype=tl.float32)

    for s in tl.static_range(0, 4):
        v0 = tl.load(ro_p + offs_hw[:, None] * RO_STRIDE + (ro_dfl_off + s * 16 + k16[None, :]), mask=m_hw[:, None], other=0.0).to(tl.float32)
        vd = tl.load(cr_p + offs_hw[:, None] * CR_STRIDE + (cr_dfl_off + s * 16 + k16[None, :]), mask=m_hw[:, None], other=0.0).to(tl.float32)
        v = v0 + vd
        vmax = tl.max(v, axis=1, keep_dims=True)
        p = tl.exp(v - vmax)
        exp_b = tl.sum(p * k16_f, axis=1) / tl.sum(p, axis=1)
        sc_s = tl.load(sc_p + s).to(tl.float32)
        ref_s = tl.load(cr_p + offs_hw * CR_STRIDE + (cr_ref_off + s), mask=m_hw, other=0.0).to(tl.float32)
        fine_s = 2.0 * tl.sigmoid(2.0 * ref_s) - 1.0
        dp = (exp_b * sc_s + fine_s) * stride_px
        if s == 0: d0 = dp
        elif s == 1: d1 = dp
        elif s == 2: d2 = dp
        else: d3 = dp

    y_idx = offs_hw // W
    x_idx = offs_hw % W
    cx = (x_idx.to(tl.float32) + 0.5) * stride_px
    cy = (y_idx.to(tl.float32) + 0.5) * stride_px
    bb = out_boxes_ptr + anch_idx * 4
    tl.store(bb + 0, cx - d0, mask=m_hw)
    tl.store(bb + 1, cy - d1, mask=m_hw)
    tl.store(bb + 2, cx + d2, mask=m_hw)
    tl.store(bb + 3, cy + d3, mask=m_hw)


def _pack_dw_f2(dw_mod: nn.Module, dev: torch.device) -> tuple[torch.Tensor, torch.Tensor, int, int, int, int]:
    if hasattr(dw_mod, "reparam") and isinstance(dw_mod.reparam, nn.Conv2d):
        c_dw = dw_mod.reparam
        has_silu = 1 if isinstance(getattr(dw_mod, "activation", None), nn.SiLU) else 0
    elif isinstance(dw_mod, nn.Sequential):
        c_dw = dw_mod[0]
        has_silu = 1 if (len(dw_mod) >= 2 and isinstance(dw_mod[1], nn.SiLU)) else 0
    else:
        c_dw = dw_mod
        has_silu = 0
    k = int(c_dw.kernel_size[0])
    st = int(c_dw.stride[0])
    c = int(c_dw.in_channels)
    c_pad = ((c + 31) // 32) * 32
    w = torch.zeros((k * k, c_pad), device=dev, dtype=torch.float32)
    w[:, :c].copy_(c_dw.weight.detach().float().reshape(c, k * k).t())
    b = torch.zeros((c_pad,), device=dev, dtype=torch.float32)
    if c_dw.bias is not None:
        b[:c].copy_(c_dw.bias.detach().float())
    return w, b, k, st, has_silu, c_pad // 2


class TurboDwOp(nn.Module):
    """Single-Sync 2D 8x8 Halo-Cached SMEM Depthwise Conv Op."""

    def __init__(self, dw_mod: nn.Module, dev: torch.device):
        super().__init__()
        self.lib = load_cuda_turbo_v6(dev)
        w, b, k, st, has_silu, c_pad_h2 = _pack_dw_f2(dw_mod, dev)
        self.k_dw = k
        self.stride = st
        self.has_silu = has_silu
        self.c = int(dw_mod.reparam.in_channels if hasattr(dw_mod, "reparam") else (dw_mod[0].in_channels if isinstance(dw_mod, nn.Sequential) else dw_mod.in_channels))
        self.c_pad_h2 = c_pad_h2
        self.register_buffer("w_f2", w, persistent=False)
        self.register_buffer("b_f2", b, persistent=False)

    def forward_2d(self, x_2d: torch.Tensor, b: int, h_in: int, w_in: int, c_stride: int | None = None) -> torch.Tensor:
        cs = self.c if c_stride is None else int(c_stride)
        h_out = (h_in - 1) // self.stride + 1
        w_out = (w_in - 1) // self.stride + 1
        y_2d = torch.empty((b * h_out * w_out, self.c), device=x_2d.device, dtype=torch.float16)
        strm = torch.cuda.current_stream(x_2d.device).cuda_stream
        self.lib.sparrow_launch_dwconv2d_smem(
            self.k_dw, self.stride, self.has_silu,
            ctypes.c_void_p(x_2d.data_ptr()),
            ctypes.c_void_p(self.w_f2.data_ptr()),
            ctypes.c_void_p(self.b_f2.data_ptr()),
            ctypes.c_void_p(y_2d.data_ptr()),
            b, h_in, w_in, h_out, w_out, self.c, cs, self.c_pad_h2,
            ctypes.c_void_p(strm),
        )
        return y_2d

    def forward_4d(self, x_cl: torch.Tensor) -> torch.Tensor:
        b, c, h_in, w_in = x_cl.shape
        h_out = (h_in - 1) // self.stride + 1
        w_out = (w_in - 1) // self.stride + 1
        y_cl = torch.empty((b, self.c, h_out, w_out), device=x_cl.device, dtype=torch.float16, memory_format=torch.channels_last)
        strm = torch.cuda.current_stream(x_cl.device).cuda_stream
        self.lib.sparrow_launch_dwconv2d_smem(
            self.k_dw, self.stride, self.has_silu,
            ctypes.c_void_p(x_cl.data_ptr()),
            ctypes.c_void_p(self.w_f2.data_ptr()),
            ctypes.c_void_p(self.b_f2.data_ptr()),
            ctypes.c_void_p(y_cl.data_ptr()),
            b, h_in, w_in, h_out, w_out, self.c, int(c), self.c_pad_h2,
            ctypes.c_void_p(strm),
        )
        return y_cl


def _run_pw_turbo(
    lib: ctypes.CDLL,
    x_2d: torch.Tensor,
    conv: nn.Conv2d,
    has_silu: bool,
    res_2d: torch.Tensor | None = None,
) -> torch.Tensor:
    m = x_2d.shape[0]
    if m <= 1600 and not has_silu and res_2d is not None and conv.bias is None:
        w_kn, _ = nfi._get_pw_weights(conv, torch.float16)
        res_2d.addmm_(x_2d, w_kn)
        return res_2d
    return nfi._run_pw_epilogue(x_2d, conv, has_silu=has_silu, res_2d=res_2d)


class TurboContextOp(nn.Module):
    """Fast Context 2D-RoPE combining cuBLASLt / Native WMMA small-M GEMMs with 1-sync 2D SMEM DW."""

    def __init__(self, ctx: nfi.FastDeployedContext, dev: torch.device):
        super().__init__()
        self.lib = load_cuda_turbo_v6(dev)
        self.ctx = ctx
        self.cpe_dw = TurboDwOp(ctx.cpe, dev)
        self.ffn_dw = TurboDwOp(ctx.ffn[1], dev)
        self.ffn0 = ctx.ffn[0][0] if isinstance(ctx.ffn[0], nn.Sequential) else ctx.ffn[0]
        self.ffn2 = ctx.ffn[2][0] if isinstance(ctx.ffn[2], nn.Sequential) else ctx.ffn[2]
        nfi._get_pw_weights(self.ffn0, torch.float16)
        nfi._get_pw_weights(self.ffn2, torch.float16)

    def forward(self, x_cl: torch.Tensor) -> torch.Tensor:
        ctx = self.ctx
        b, c, h, w = x_cl.shape
        hw = h * w
        d_half = ctx.head_dim // 2

        cpe_out = self.cpe_dw.forward_4d(x_cl)
        n_elem = int(c) * hw
        n_blks = 32
        y = torch.empty_like(cpe_out, memory_format=torch.channels_last)
        z = torch.empty_like(cpe_out, memory_format=torch.channels_last)
        stats = torch.empty((b, 2 * n_blks), device=x_cl.device, dtype=torch.float32)

        nfi._cpe_add_gn1_stats_kernel[(b, n_blks)](
            x_cl, cpe_out, y, stats, n_elem, CHUNK=512, N_BLKS=n_blks, num_warps=4,
        )
        nfi._gn1_apply_kernel[(b, n_blks)](
            y, stats, z, n_elem, 1.0 / float(n_elem), ctx.gn_eps, CHUNK=512, N_BLKS=n_blks, num_warps=4,
        )

        if ctx.has_sep_kv:
            q_raw = ctx.query(z)
            pooled = ctx.pool(z)
            hk, wk = int(pooled.shape[-2]), int(pooled.shape[-1])
            kv_raw = ctx.key_value(pooled)
        else:
            q_raw = ctx.qkv(z)
            kv_raw = q_raw
            hk, wk = h, w
        hkwk = hk * wk

        q_out = torch.empty((b, ctx.heads, hw, ctx.head_dim), device=x_cl.device, dtype=q_raw.dtype)
        k_out = torch.empty((b, ctx.heads, hkwk, ctx.head_dim), device=x_cl.device, dtype=q_raw.dtype)
        v_out = torch.empty((b, ctx.heads, hkwk, ctx.head_dim), device=x_cl.device, dtype=q_raw.dtype)

        nfi._qkv_2d_rope_pack_kernel[(b * ctx.heads, triton.cdiv(hw, 32))](
            q_raw, kv_raw, ctx.sin_q0_half, ctx.cos_q0_half, ctx.sin_k0_half, ctx.cos_k0_half,
            q_out, k_out, v_out,
            q_raw.stride(0), q_raw.stride(1), q_raw.stride(2), q_raw.stride(3),
            kv_raw.stride(0), kv_raw.stride(1), kv_raw.stride(2), kv_raw.stride(3),
            w, hw, wk, hkwk, H_HEADS=ctx.heads, D_HALF=d_half, HAS_SEP_KV=ctx.has_sep_kv, num_warps=2,
        )

        val = F.scaled_dot_product_attention(q_out, k_out, v_out)
        val_flat = val.transpose(1, 2).reshape(b * hw, ctx.dimension)
        y_2d = y.permute(0, 2, 3, 1).reshape(b * hw, int(c))
        y_2d.addmm_(val_flat, ctx.project.weight.view(int(c), ctx.dimension).t())
        h_f0 = _run_pw_turbo(self.lib, y_2d, self.ffn0, has_silu=True)
        h_dw = self.ffn_dw.forward_2d(h_f0, b, h, w)
        out_2d = _run_pw_turbo(self.lib, h_dw, self.ffn2, has_silu=False, res_2d=y_2d)
        return out_2d.view(b, h, w, int(c)).permute(0, 3, 1, 2)


class TurboTail8W(nn.Module):
    """8-Warp __half2-Weight 1-Box/CTA Fused Vernier+Solver + Sub-8us Parallel-Bitmask E2E NMS/Mask Decode."""

    def __init__(self, head: nfi.FastDeployedNextHead, dev: torch.device):
        super().__init__()
        self.lib = load_cuda_turbo_v6(dev)
        v = head.vernier
        s = head.proto_solver
        self.v = v
        self.s = s
        self.can_fuse_vs = (v is not None) and (s is not None) and (tuple(v.budgets) == tuple(s.budgets))
        self.num_classes = int(head.num_classes)

        if v is not None:
            he = int(v.w_e0.shape[2])
            hb = int(v.w_b0.shape[2])
            vd_tot = 4 * int(v.bins)
            self.v_he = he
            self.v_hb = hb
            self.v_passes = int(v.passes)
            self.v_bins = int(v.bins)
            self.v_sign_split = 1 if v.sign_split_dcls else 0

            def _pad64_h(t_src, rows, cols):
                out = torch.zeros((3, rows, 64), device=dev, dtype=torch.float16)
                out[:, : t_src.shape[1], :cols].copy_(t_src.detach().half())
                return out

            def _pad64_b(t_src, cols):
                out = torch.zeros((3, 64), device=dev, dtype=torch.float32)
                out[:, :cols].copy_(t_src.detach().float().squeeze(1))
                return out

            we2_h = torch.zeros((3, 64, 32), device=dev, dtype=torch.float16)
            we2_h[:, :he, :24].copy_(v.w_e2.detach().half())
            be2_f = torch.zeros((3, 32), device=dev, dtype=torch.float32)
            be2_f[:, :24].copy_(v.b_e2.detach().float().squeeze(1))

            self.register_buffer("we0_h", _pad64_h(v.w_e0, 100, he), persistent=False)
            self.register_buffer("be0_f", _pad64_b(v.b_e0, he), persistent=False)
            self.register_buffer("we2_h", we2_h, persistent=False)
            self.register_buffer("be2_f", be2_f, persistent=False)
            self.register_buffer("wb0_h", _pad64_h(v.w_b0, 160, hb), persistent=False)
            self.register_buffer("bb0_f", _pad64_b(v.b_b0, hb), persistent=False)
            self.register_buffer("wb2_h", _pad64_h(v.w_b2, 64, hb), persistent=False)
            self.register_buffer("bb2_f", _pad64_b(v.b_b2, hb), persistent=False)
            self.register_buffer("wvd_h", _pad64_h(v.w_vd, 64, vd_tot), persistent=False)
            self.register_buffer("bvd_f", _pad64_b(v.b_vd, vd_tot), persistent=False)
            self.register_buffer("wao_h", _pad64_h(v.w_ao, 64, 33), persistent=False)
            self.register_buffer("bao_f", _pad64_b(v.b_ao, 33), persistent=False)
            self.register_buffer("dfl_grid", v.dfl_grid.detach().float().contiguous().to(dev), persistent=False)

        if s is not None:
            c_hid = int(s.w_sp.shape[0])
            hx = int(s.hidden)
            self.s_chid = c_hid
            self.s_hx = hx
            self.s_passes = int(s.passes)
            self.s_pad_frac = float(s.pad_frac)
            self.s_sign_split = 1 if s.sign_split_dcls else 0
            self.s_has_gs = 1 if s.gs_scale is not None else 0

            w_sp_t = torch.zeros((49, 32), device=dev, dtype=torch.float32)
            w_sp_t[:, :c_hid].copy_(s.w_sp.detach().float().t())
            w_spm_t = torch.zeros((49, 32), device=dev, dtype=torch.float32)
            w_spm_t[:, :c_hid].copy_(s.w_spm.detach().float().t())
            b0_f = torch.zeros((32,), device=dev, dtype=torch.float32)
            b0_f[:c_hid].copy_(s.b_0.detach().float().reshape(-1))
            w_rms_f = torch.zeros((32,), device=dev, dtype=torch.float32)
            w_rms_f[:c_hid].copy_(s.w_rms.detach().float().reshape(-1))
            w_c_f = torch.zeros((32,), device=dev, dtype=torch.float32)
            w_c_f[:c_hid].copy_(s.w_c.detach().float().reshape(-1))

            ln0: nn.LayerNorm = s.chan_tail[0]
            ct2: nn.Linear = s.chan_tail[2]
            self.s_ln_eps = float(ln0.eps)
            ln_w = torch.zeros((32,), device=dev, dtype=torch.float32); ln_w[:c_hid].copy_(ln0.weight.detach().float())
            ln_b = torch.zeros((32,), device=dev, dtype=torch.float32); ln_b[:c_hid].copy_(ln0.bias.detach().float())
            ct_w = torch.zeros((2, 32), device=dev, dtype=torch.float32); ct_w[:, :c_hid].copy_(ct2.weight.detach().float())
            ct_b = ct2.bias.detach().float().contiguous().to(dev)

            cb0: nn.Linear = s.cross_body[0]
            cbln: nn.LayerNorm = s.cross_body[1]
            cb3: nn.Linear = s.cross_body[3]
            self.s_cbln_eps = float(cbln.eps)

            w_cb0_h = torch.zeros((204, 64), device=dev, dtype=torch.float16)
            w_cb0_h[:203, :hx].copy_(cb0.weight.detach().half().t())
            b_cb0_f = torch.zeros((64,), device=dev, dtype=torch.float32); b_cb0_f[:hx].copy_(cb0.bias.detach().float())
            cbln_w = torch.zeros((64,), device=dev, dtype=torch.float32); cbln_w[:hx].copy_(cbln.weight.detach().float())
            cbln_b = torch.zeros((64,), device=dev, dtype=torch.float32); cbln_b[:hx].copy_(cbln.bias.detach().float())
            w_cb3_h = torch.zeros((64, 64), device=dev, dtype=torch.float16); w_cb3_h[:hx, :hx].copy_(cb3.weight.detach().half().t())
            b_cb3_f = torch.zeros((64,), device=dev, dtype=torch.float32); b_cb3_f[:hx].copy_(cb3.bias.detach().float())

            w_cc_cls_h = torch.zeros((64, 64), device=dev, dtype=torch.float16)
            w_cc_cls_h[:hx, :32].copy_(s.cross_coef.weight.detach().half().t())
            w_cc_cls_h[:hx, 32:33].copy_(s.cls_out.weight.detach().half().t())
            b_cc_cls_f = torch.zeros((64,), device=dev, dtype=torch.float32)
            b_cc_cls_f[:32].copy_(s.cross_coef.bias.detach().float())
            b_cc_cls_f[32:33].copy_(s.cls_out.bias.detach().float())
            gs_f = s.gs_scale.detach().float().contiguous().to(dev) if self.s_has_gs else torch.zeros((2,), device=dev, dtype=torch.float32)

            self.register_buffer("w_sp_t", w_sp_t, persistent=False)
            self.register_buffer("w_spm_t", w_spm_t, persistent=False)
            self.register_buffer("b0_f", b0_f, persistent=False)
            self.register_buffer("w_rms_f", w_rms_f, persistent=False)
            self.register_buffer("w_c_f", w_c_f, persistent=False)
            self.register_buffer("ln_w", ln_w, persistent=False)
            self.register_buffer("ln_b", ln_b, persistent=False)
            self.register_buffer("ct_w", ct_w, persistent=False)
            self.register_buffer("ct_b", ct_b, persistent=False)
            self.register_buffer("w_cb0_h", w_cb0_h, persistent=False)
            self.register_buffer("b_cb0_f", b_cb0_f, persistent=False)
            self.register_buffer("cbln_w", cbln_w, persistent=False)
            self.register_buffer("cbln_b", cbln_b, persistent=False)
            self.register_buffer("w_cb3_h", w_cb3_h, persistent=False)
            self.register_buffer("b_cb3_f", b_cb3_f, persistent=False)
            self.register_buffer("w_cc_cls_h", w_cc_cls_h, persistent=False)
            self.register_buffer("b_cc_cls_f", b_cc_cls_f, persistent=False)
            self.register_buffer("gs_f", gs_f, persistent=False)

    def _select_triton_3lvl(self, cls_amax: torch.Tensor, budgets, flat_hws: list[int]):
        b = int(cls_amax.shape[0])
        dev = cls_amax.device
        k0 = min(int(budgets[0]), flat_hws[0])
        k1 = min(int(budgets[1]), flat_hws[1])
        k2 = min(int(budgets[2]), flat_hws[2])
        has0 = k0 < flat_hws[0]
        has1 = k1 < flat_hws[1]
        has2 = k2 < flat_hws[2]
        idx0 = torch.empty((b, k0), device=dev, dtype=torch.int64) if has0 else None
        idx1 = torch.empty((b, k1), device=dev, dtype=torch.int64) if has1 else None
        idx2 = torch.empty((b, k2), device=dev, dtype=torch.int64) if has2 else None
        if has0 or has1 or has2:
            dummy = idx0 if idx0 is not None else (idx1 if idx1 is not None else idx2)
            nfi._bit_topk_3lvl_kernel[(b, 3)](
                cls_amax,
                idx0 if idx0 is not None else dummy,
                idx1 if idx1 is not None else dummy,
                idx2 if idx2 is not None else dummy,
                sum(flat_hws), 0, flat_hws[0], flat_hws[0] + flat_hws[1],
                N0=flat_hws[0], N1=flat_hws[1], N2=flat_hws[2],
                K0=k0, K1=k1, K2=k2,
                HAS_IDX0=has0, HAS_IDX1=has1, HAS_IDX2=has2,
                IS_FP16=(cls_amax.dtype == torch.float16), num_warps=8,
            )
        return k0, k1, k2, idx0, idx1, idx2, 1 if has0 else 0, 1 if has1 else 0, 1 if has2 else 0

    def run_vernier(self, pv56_cl, geo_reds, out_boxes, out_logits, out_coefs, cls_amax, flat_hws, hws):
        b = int(pv56_cl.shape[0])
        hp, wp = int(pv56_cl.shape[2]), int(pv56_cl.shape[3])
        img_h, img_w = hws[0][0] * 8, hws[0][1] * 8
        k0, k1, k2, idx0, idx1, idx2, h0, h1, h2 = self._select_triton_3lvl(cls_amax, self.v.budgets, flat_hws)
        strm = torch.cuda.current_stream(pv56_cl.device).cuda_stream
        g0, g1, g2 = geo_reds
        self.lib.sparrow_launch_vernier_8w(
            ctypes.c_void_p(pv56_cl.data_ptr()),
            ctypes.c_void_p(g0.data_ptr()), g0.stride(0), g0.stride(1), g0.stride(2), g0.stride(3), hws[0][0], hws[0][1],
            ctypes.c_void_p(g1.data_ptr()), g1.stride(0), g1.stride(1), g1.stride(2), g1.stride(3), hws[1][0], hws[1][1],
            ctypes.c_void_p(g2.data_ptr()), g2.stride(0), g2.stride(1), g2.stride(2), g2.stride(3), hws[2][0], hws[2][1],
            ctypes.c_void_p(idx0.data_ptr()) if idx0 is not None else ctypes.c_void_p(0),
            ctypes.c_void_p(idx1.data_ptr()) if idx1 is not None else ctypes.c_void_p(0),
            ctypes.c_void_p(idx2.data_ptr()) if idx2 is not None else ctypes.c_void_p(0),
            ctypes.c_void_p(out_boxes.data_ptr()),
            ctypes.c_void_p(out_logits.data_ptr()) if out_logits is not None else ctypes.c_void_p(0),
            ctypes.c_void_p(out_coefs.data_ptr()), ctypes.c_void_p(cls_amax.data_ptr()),
            ctypes.c_void_p(self.we0_h.data_ptr()), ctypes.c_void_p(self.be0_f.data_ptr()),
            ctypes.c_void_p(self.we2_h.data_ptr()), ctypes.c_void_p(self.be2_f.data_ptr()),
            ctypes.c_void_p(self.wb0_h.data_ptr()), ctypes.c_void_p(self.bb0_f.data_ptr()),
            ctypes.c_void_p(self.wb2_h.data_ptr()), ctypes.c_void_p(self.bb2_f.data_ptr()),
            ctypes.c_void_p(self.wvd_h.data_ptr()), ctypes.c_void_p(self.bvd_f.data_ptr()),
            ctypes.c_void_p(self.wao_h.data_ptr()), ctypes.c_void_p(self.bao_f.data_ptr()),
            ctypes.c_void_p(self.dfl_grid.data_ptr()),
            b, sum(flat_hws), 0, flat_hws[0], flat_hws[0] + flat_hws[1],
            k0, k1, k2, h0, h1, h2, hp, wp, float(wp) / float(img_w), float(hp) / float(img_h),
            self.v_passes, self.v_bins, self.v_he, self.v_hb, self.num_classes,
            self.v_sign_split, 1, ctypes.c_void_p(strm),
        )

    def run_solver(self, pv56_cl, out_boxes, out_logits, out_coefs, cls_amax, flat_hws, hws):
        b = int(pv56_cl.shape[0])
        hp, wp = int(pv56_cl.shape[2]), int(pv56_cl.shape[3])
        img_h, img_w = hws[0][0] * 8, hws[0][1] * 8
        k0, k1, k2, idx0, idx1, idx2, h0, h1, h2 = self._select_triton_3lvl(cls_amax, self.s.budgets, flat_hws)
        strm = torch.cuda.current_stream(pv56_cl.device).cuda_stream
        self.lib.sparrow_launch_solver_8w(
            ctypes.c_void_p(pv56_cl.data_ptr()),
            ctypes.c_void_p(out_boxes.data_ptr()),
            ctypes.c_void_p(out_logits.data_ptr()) if out_logits is not None else ctypes.c_void_p(0),
            ctypes.c_void_p(out_coefs.data_ptr()), ctypes.c_void_p(cls_amax.data_ptr()),
            ctypes.c_void_p(idx0.data_ptr()) if idx0 is not None else ctypes.c_void_p(0),
            ctypes.c_void_p(idx1.data_ptr()) if idx1 is not None else ctypes.c_void_p(0),
            ctypes.c_void_p(idx2.data_ptr()) if idx2 is not None else ctypes.c_void_p(0),
            ctypes.c_void_p(self.w_sp_t.data_ptr()), ctypes.c_void_p(self.w_spm_t.data_ptr()),
            ctypes.c_void_p(self.b0_f.data_ptr()), ctypes.c_void_p(self.w_rms_f.data_ptr()), ctypes.c_void_p(self.w_c_f.data_ptr()),
            ctypes.c_void_p(self.ln_w.data_ptr()), ctypes.c_void_p(self.ln_b.data_ptr()),
            ctypes.c_void_p(self.ct_w.data_ptr()), ctypes.c_void_p(self.ct_b.data_ptr()),
            ctypes.c_void_p(self.w_cb0_h.data_ptr()), ctypes.c_void_p(self.b_cb0_f.data_ptr()),
            ctypes.c_void_p(self.cbln_w.data_ptr()), ctypes.c_void_p(self.cbln_b.data_ptr()),
            ctypes.c_void_p(self.w_cb3_h.data_ptr()), ctypes.c_void_p(self.b_cb3_f.data_ptr()),
            ctypes.c_void_p(self.w_cc_cls_h.data_ptr()), ctypes.c_void_p(self.b_cc_cls_f.data_ptr()),
            ctypes.c_void_p(self.gs_f.data_ptr()),
            b, sum(flat_hws), 0, flat_hws[0], flat_hws[0] + flat_hws[1],
            k0, k1, k2, h0, h1, h2, hp, wp, float(wp) / float(img_w), float(hp) / float(img_h),
            1.0 / float(img_w), 1.0 / float(img_h), self.s_pad_frac,
            self.s_passes, self.s_chid, self.s_hx, self.num_classes,
            self.s_ln_eps, self.s_cbln_eps, self.s_has_gs, self.s_sign_split, ctypes.c_void_p(strm),
        )

    def run_vernier_solver_fused(
        self, pv56_cl, geo_reds, out_boxes, out_logits, out_coefs, cls_amax, flat_hws, hws,
        min_logit_gate: float = -3.15, bg_demote: float = 0.0, tail_warps: int = 0,
    ):
        b = int(pv56_cl.shape[0])
        hp, wp = int(pv56_cl.shape[2]), int(pv56_cl.shape[3])
        img_h, img_w = hws[0][0] * 8, hws[0][1] * 8
        k0 = min(int(self.v.budgets[0]), flat_hws[0])
        k1 = min(int(self.v.budgets[1]), flat_hws[1])
        k2 = min(int(self.v.budgets[2]), flat_hws[2])
        need_i32 = max(1, b * (k0 + k1 + k2 + 1))
        idx_buf = self.__dict__.get("_idx_i32_buf")
        if idx_buf is None or idx_buf.numel() < need_i32 or idx_buf.device != pv56_cl.device:
            idx_buf = torch.empty((need_i32,), device=pv56_cl.device, dtype=torch.int32)
            self.__dict__["_idx_i32_buf"] = idx_buf
        strm = torch.cuda.current_stream(pv56_cl.device).cuda_stream
        g0, g1, g2 = geo_reds
        self.lib.sparrow_launch_topk_vernier_solver_1w_fused(
            ctypes.c_void_p(pv56_cl.data_ptr()),
            ctypes.c_void_p(g0.data_ptr()), g0.stride(0), g0.stride(1), g0.stride(2), g0.stride(3), hws[0][0], hws[0][1],
            ctypes.c_void_p(g1.data_ptr()), g1.stride(0), g1.stride(1), g1.stride(2), g1.stride(3), hws[1][0], hws[1][1],
            ctypes.c_void_p(g2.data_ptr()), g2.stride(0), g2.stride(1), g2.stride(2), g2.stride(3), hws[2][0], hws[2][1],
            ctypes.c_void_p(idx_buf.data_ptr()),
            ctypes.c_void_p(out_boxes.data_ptr()),
            ctypes.c_void_p(out_logits.data_ptr()) if out_logits is not None else ctypes.c_void_p(0),
            ctypes.c_void_p(out_coefs.data_ptr()), ctypes.c_void_p(cls_amax.data_ptr()),
            ctypes.c_void_p(self.we0_h.data_ptr()), ctypes.c_void_p(self.be0_f.data_ptr()),
            ctypes.c_void_p(self.we2_h.data_ptr()), ctypes.c_void_p(self.be2_f.data_ptr()),
            ctypes.c_void_p(self.wb0_h.data_ptr()), ctypes.c_void_p(self.bb0_f.data_ptr()),
            ctypes.c_void_p(self.wb2_h.data_ptr()), ctypes.c_void_p(self.bb2_f.data_ptr()),
            ctypes.c_void_p(self.wvd_h.data_ptr()), ctypes.c_void_p(self.bvd_f.data_ptr()),
            ctypes.c_void_p(self.wao_h.data_ptr()), ctypes.c_void_p(self.bao_f.data_ptr()),
            ctypes.c_void_p(self.dfl_grid.data_ptr()),
            ctypes.c_void_p(self.w_sp_t.data_ptr()), ctypes.c_void_p(self.w_spm_t.data_ptr()),
            ctypes.c_void_p(self.b0_f.data_ptr()), ctypes.c_void_p(self.w_rms_f.data_ptr()), ctypes.c_void_p(self.w_c_f.data_ptr()),
            ctypes.c_void_p(self.ln_w.data_ptr()), ctypes.c_void_p(self.ln_b.data_ptr()),
            ctypes.c_void_p(self.ct_w.data_ptr()), ctypes.c_void_p(self.ct_b.data_ptr()),
            ctypes.c_void_p(self.w_cb0_h.data_ptr()), ctypes.c_void_p(self.b_cb0_f.data_ptr()),
            ctypes.c_void_p(self.cbln_w.data_ptr()), ctypes.c_void_p(self.cbln_b.data_ptr()),
            ctypes.c_void_p(self.w_cb3_h.data_ptr()), ctypes.c_void_p(self.b_cb3_f.data_ptr()),
            ctypes.c_void_p(self.w_cc_cls_h.data_ptr()), ctypes.c_void_p(self.b_cc_cls_f.data_ptr()),
            ctypes.c_void_p(self.gs_f.data_ptr()),
            b, sum(flat_hws), flat_hws[0], flat_hws[1], flat_hws[2],
            k0, k1, k2,
            hp, wp, float(wp) / float(img_w), float(hp) / float(img_h),
            1.0 / float(img_w), 1.0 / float(img_h), self.s_pad_frac,
            self.v_passes, self.v_bins, self.v_he, self.v_hb, self.v_sign_split,
            self.s_passes, self.s_chid, self.s_hx, self.s_ln_eps, self.s_cbln_eps, self.s_has_gs, self.s_sign_split,
            self.num_classes, float(min_logit_gate), float(bg_demote), int(tail_warps), ctypes.c_void_p(strm),
        )


class TurboSparrowModel(nn.Module):
    """Silicon-Turbo v6.5 Model: 2D SMEM DW + Horizontal 3-Lvl Head + Pre-Projected DAG + Fused 4W/8W Tail + Bitmask NMS."""

    def __init__(
        self,
        fast_model: nfi.FastDeployedSparrowNext,
        img_size: int = 640,
        use_dag: bool = True,
        fuse_vs: bool = True,
        min_logit_gate: float | None = None,
        bg_demote: float = 0.0,
        tail_warps: int = 0,
    ):
        super().__init__()
        dev = next(fast_model.parameters()).device
        self.dev = dev
        self.config = fast_model.config
        self.lib = load_cuda_turbo_v6(dev)
        self.img_size = int(img_size)
        self.use_dag = bool(use_dag)
        self.fuse_vs = bool(fuse_vs)
        has_res_pg = fast_model.proto_gen.refine_trunk is not None
        if min_logit_gate is None:
            import math as _math
            base_gate = -3.45 if has_res_pg else -2.55
            nc = max(1, int(getattr(fast_model.config, "num_classes", 80)))
            cls_shift = 0.80 * _math.log(80.0 / float(min(80, nc))) if nc < 80 else 0.0
            self.min_logit_gate = float(base_gate - cls_shift)
        else:
            self.min_logit_gate = float(min_logit_gate)
        self.bg_demote = float(bg_demote)
        self.tail_warps = int(tail_warps)

        _, h3, h4, h5 = img_size // 4, img_size // 8, img_size // 16, img_size // 32
        self.hws = [(h3, h3), (h4, h4), (h5, h5)]
        self.flat_hws = [h3 * h3, h4 * h4, h5 * h5]

        # 1. Backbone (replaces every 1D _dwconv_nhwc with 1-sync 2D 8x8 SMEM TurboDwOp!)
        bb = fast_model.backbone
        self.stem = bb.stem
        self.stages = nn.ModuleList()
        for stg in bb.stages:
            blks = nn.ModuleList()
            for blk in stg.blocks:
                c0: nn.Conv2d = blk.layers[0][0]
                c2: nn.Conv2d = blk.layers[2]
                nfi._get_pw_weights(c0, torch.float16)
                nfi._get_pw_weights(c2, torch.float16)
                blks.append(nn.ModuleList([c0, TurboDwOp(blk.layers[1], dev), c2]))
            self.stages.append(blks)

        self.downs = nn.ModuleList()
        for dn in bb.down:
            pw_c = dn[1][0]
            nfi._get_pw_weights(pw_c, torch.float16)
            self.downs.append(nn.ModuleList([TurboDwOp(dn[0], dev), pw_c]))

        self.contexts = nn.ModuleList([TurboContextOp(bb.context[0], dev), TurboContextOp(bb.context[1], dev)])

        # 2. BiFPN (with 2D SMEM DW + fused _pw_silu_add2 on downs)
        fus = fast_model.fusion
        self.fus = fus
        if isinstance(fus.p4_in, nn.Sequential):
            nfi._get_pw_weights(fus.p4_in[0], torch.float16)
        if isinstance(fus.p5_in, nn.Sequential):
            nfi._get_pw_weights(fus.p5_in[0], torch.float16)
        self.bifpn_downs = nn.ModuleList()
        for dn in fus.down:
            pw_c = dn[1][0]
            nfi._get_pw_weights(pw_c, torch.float16)
            self.bifpn_downs.append(nn.ModuleList([TurboDwOp(dn[0], dev), pw_c]))

        # 3. ProtoGen (with 2D SMEM DW on refine + prepacked scale projections)
        pg = fast_model.proto_gen
        self.pg = pg
        nfi._get_pw_weights(pg.detail[0], torch.float16)
        nfi._get_pw_weights(pg.p3_ctx[0], torch.float16)
        nfi._get_pw_weights(pg.p4_ctx[0], torch.float16)
        if pg.p5_ctx is not None and isinstance(pg.p5_ctx, nn.Sequential):
            c5_0 = pg.p5_ctx[0][0] if isinstance(pg.p5_ctx[0], nn.Sequential) else pg.p5_ctx[0]
            if isinstance(c5_0, nn.Conv2d):
                nfi._get_pw_weights(c5_0, torch.float16)
        self.pg_has_res = pg.refine_trunk is not None
        if self.pg_has_res:
            rt = pg.refine_trunk
            nfi._get_pw_weights(rt[1][0], torch.float16)
            nfi._get_pw_weights(rt[3][0], torch.float16)
            self.pg_dw0 = TurboDwOp(rt[0], dev)
            self.pg_pw0 = rt[1][0]
            self.pg_dw1 = TurboDwOp(rt[2], dev)
            self.pg_pw1 = rt[3][0]
            self.pg_res_dw = TurboDwOp(pg.res_dw, dev)
            pg._get_res_split_weights(torch.float16)
            pg._get_coord_bias(torch.float16, True)
        else:
            rp = pg.refine_pre
            self.pg_seq_ops = nn.ModuleList()
            for m in rp:
                if isinstance(m, (nfi.FastDepthwiseConvSilu, nfi.FastRepDWConv)):
                    self.pg_seq_ops.append(TurboDwOp(m, dev))
                else:
                    pw_c = m[0] if isinstance(m, nn.Sequential) else m
                    nfi._get_pw_weights(pw_c, torch.float16)
                    self.pg_seq_ops.append(pw_c)
            nfi._get_pw_weights(pg.refine_out, torch.float16)
            pg._get_coord_bias(torch.float16, True)

        # 4. Horizontal 3-Level Head Prepacked Weights!
        hd = fast_model.head
        self.hd = hd
        self.has_neg = hd.coef_neg_out is not None
        c_coef = hd.c_coef
        self.cp_npad = ((c_coef + 63) // 64) * 64

        for l in range(3):
            dt = hd.dual_towers[l]
            w_dt0, b_dt0 = nfi._get_pw_weights(dt[0][0], torch.float16)
            self.register_buffer(f"dt0_w_{l}", w_dt0, persistent=False)
            self.register_buffer(f"dt0_b_{l}", b_dt0, persistent=False)

            w_dw1, b_dw1, _, _, _, pad_h2_1 = _pack_dw_f2(dt[1], dev)
            self.dt_pad_h2 = pad_h2_1
            self.register_buffer(f"dt1_w_{l}", w_dw1, persistent=False)
            self.register_buffer(f"dt1_b_{l}", b_dw1, persistent=False)

            g2_conv: nn.Conv2d = dt[2][0]
            cg_in = g2_conv.in_channels // 2
            cg_out = g2_conv.out_channels // 2
            self.cg_in = cg_in
            self.cg_out = cg_out
            wg2 = g2_conv.weight.detach().half().reshape(2, cg_out, cg_in).transpose(1, 2).contiguous().to(dev)
            bg2 = g2_conv.bias.detach().float().contiguous().to(dev)
            self.register_buffer(f"dt2_w_{l}", wg2, persistent=False)
            self.register_buffer(f"dt2_b_{l}", bg2, persistent=False)

            w_dw3, b_dw3, _, _, _, _ = _pack_dw_f2(dt[3], dev)
            self.register_buffer(f"dt3_w_{l}", w_dw3, persistent=False)
            self.register_buffer(f"dt3_b_{l}", b_dw3, persistent=False)

            w_ro, b_ro = nfi._get_pw_weights(hd.tower_readout[l], torch.float16)
            self.register_buffer(f"ro_w_{l}", w_ro, persistent=False)
            self.register_buffer(f"ro_b_{l}", b_ro, persistent=False)

            cp_c: nn.Conv2d = hd.coef_proto_bn[l]
            w_cp = torch.zeros((32, self.cp_npad), device=dev, dtype=torch.float16)
            w_cp[:, :c_coef].copy_(cp_c.weight.detach().half().reshape(c_coef, 32).t())
            b_cp = torch.zeros((self.cp_npad,), device=dev, dtype=torch.float32)
            if cp_c.bias is not None:
                b_cp[:c_coef].copy_(cp_c.bias.detach().float())
            self.register_buffer(f"cp_w_{l}", w_cp, persistent=False)
            self.register_buffer(f"cp_b_{l}", b_cp, persistent=False)

            w_cs0, b_cs0, _, _, _, cs_pad_h2 = _pack_dw_f2(hd.coef_spatial[l][0], dev)
            self.cs_pad_h2 = cs_pad_h2
            self.register_buffer(f"cs0_w_{l}", w_cs0, persistent=False)
            self.register_buffer(f"cs0_b_{l}", b_cs0, persistent=False)

            w_cs1, b_cs1 = nfi._get_pw_weights(hd.coef_spatial[l][1], torch.float16)
            self.register_buffer(f"cs1_w_{l}", w_cs1, persistent=False)
            self.register_buffer(f"cs1_b_{l}", b_cs1 if hd.coef_spatial[l][1].bias is not None else torch.zeros(c_coef, device=dev, dtype=torch.float32), persistent=False)
            self.cs1_has_bias = hd.coef_spatial[l][1].bias is not None

            w_cr, b_cr = nfi._get_pw_weights(hd.coef_readout[l], torch.float16)
            self.register_buffer(f"cr_w_{l}", w_cr, persistent=False)
            self.register_buffer(f"cr_b_{l}", b_cr, persistent=False)
            wn = torch.zeros((c_coef, 64), device=dev, dtype=torch.float16)
            if self.has_neg:
                wn[:, :32].copy_(hd.coef_neg_out[l].weight.detach().half().view(32, c_coef).t())
            self.register_buffer(f"wn64_{l}", wn, persistent=False)

        self.tail8w = TurboTail8W(hd, dev)

        # Clean 2-Stream Fork-Join Topology (s_main || s_aux)
        self.s_aux = torch.cuda.Stream(device=dev)
        self.ev_c2 = torch.cuda.Event()
        self.ev_c3 = torch.cuda.Event()
        self.ev_c4 = torch.cuda.Event()
        self.ev_lat_done = torch.cuda.Event()
        self.ev_p3 = torch.cuda.Event()
        self.ev_p4_out = torch.cuda.Event()
        self.ev_bifpn_done = torch.cuda.Event()
        self.ev_pv56_done = torch.cuda.Event()

    def _run_stage(self, idx: int, x_cl: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x_cl.shape
        m = b * h * w
        u_2d = x_cl.permute(0, 2, 3, 1).reshape(m, c)
        for c0, dw_op, c2 in self.stages[idx]:
            h0 = _run_pw_turbo(self.lib, u_2d, c0, has_silu=True)
            hdw = dw_op.forward_2d(h0, b, h, w)
            u_2d = _run_pw_turbo(self.lib, hdw, c2, has_silu=False, res_2d=u_2d)
        return u_2d.view(b, h, w, c).permute(0, 3, 1, 2)

    def _run_down(self, op_pair: nn.ModuleList, x_cl: torch.Tensor) -> torch.Tensor:
        dw_op, pw_c = op_pair[0], op_pair[1]
        b, _, h_in, w_in = x_cl.shape
        y_dw_2d = dw_op.forward_2d(x_cl, b, h_in, w_in)
        h_out = (h_in - 1) // dw_op.stride + 1
        w_out = (w_in - 1) // dw_op.stride + 1
        y_2d = _run_pw_turbo(self.lib, y_dw_2d, pw_c, has_silu=True)
        return y_2d.view(b, h_out, w_out, pw_c.out_channels).permute(0, 3, 1, 2)

    def _run_down_add2(self, op_pair: nn.ModuleList, x_cl: torch.Tensor, a_cl: torch.Tensor, r_cl: torch.Tensor) -> torch.Tensor:
        dw_op, pw_c = op_pair[0], op_pair[1]
        b, _, h_in, w_in = x_cl.shape
        y_dw_2d = dw_op.forward_2d(x_cl, b, h_in, w_in)
        _, n_out, h_out, w_out = a_cl.shape
        m = b * h_out * w_out
        k_in = int(pw_c.in_channels)
        w_kn, b_f32 = nfi._get_pw_weights(pw_c, torch.float16)
        out_cl = torch.empty_like(a_cl, memory_format=torch.channels_last)
        bm = 32 if m <= 1600 else 64
        bn = 64
        bk = 64 if k_in >= 64 and (k_in % 64 == 0) else 32
        _pw_silu_add2_epilogue_kernel[(triton.cdiv(m, bm) * triton.cdiv(n_out, bn),)](
            y_dw_2d, w_kn, b_f32,
            a_cl.permute(0, 2, 3, 1).reshape(m, n_out),
            r_cl.permute(0, 2, 3, 1).reshape(m, n_out),
            out_cl.permute(0, 2, 3, 1).reshape(m, n_out),
            m, K_IN=k_in, N_OUT=n_out, HAS_BIAS=(pw_c.bias is not None),
            BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk,
            num_warps=2 if bm * bn <= 2048 else 4, num_stages=2,
        )
        return out_cl

    def _run_proto_refine(self, u: torch.Tensor) -> torch.Tensor:
        pg = self.pg
        b, _, h, w = u.shape
        m_px = b * h * w
        if self.pg_has_res:
            u0_2d = self.pg_dw0.forward_2d(u, b, h, w)
            u0_2d = nfi._run_pw_epilogue(u0_2d, self.pg_pw0, has_silu=True)
            u1_2d = self.pg_dw1.forward_2d(u0_2d, b, h, w)
            u_2d = nfi._run_pw_epilogue(u1_2d, self.pg_pw1, has_silu=True)
            d_2d = self.pg_res_dw.forward_2d(u_2d, b, h, w)
            out_ch = pg.refine_out.out_channels
            in_ch = pg.refine_out.in_channels
            wu_kn, wd_kn, b_tot = pg._get_res_split_weights(torch.float16)
            cb_2d = pg._get_coord_bias(torch.float16, True).permute(0, 2, 3, 1).reshape(h * w, out_ch)
            pv_2d = torch.empty((m_px, out_ch), device=u.device, dtype=torch.float16)
            nfi._split_pw_coord_epilogue_kernel[(triton.cdiv(m_px, 128) * triton.cdiv(out_ch, 64),)](
                u_2d, d_2d, wu_kn, wd_kn, b_tot, cb_2d, pv_2d,
                m_px, HW=h * w, C_IN=in_ch, N_OUT=out_ch,
                BLOCK_M=128, BLOCK_N=64, BLOCK_K=32, num_warps=4,
            )
            return pv_2d.view(b, h, w, out_ch).permute(0, 3, 1, 2)
        else:
            u_2d = u.permute(0, 2, 3, 1).reshape(m_px, u.shape[1])
            for op in self.pg_seq_ops:
                if isinstance(op, TurboDwOp):
                    u_2d = op.forward_2d(u_2d, b, h, w)
                else:
                    u_2d = nfi._run_pw_epilogue(u_2d, op, has_silu=True)
            out_ch = pg.refine_out.out_channels
            cb_2d = pg._get_coord_bias(torch.float16, True).permute(0, 2, 3, 1).reshape(h * w, out_ch)
            pv_2d = nfi._run_pw_epilogue(u_2d, pg.refine_out, has_silu=False, res_2d=cb_2d, res_mod_hw=h * w)
            return pv_2d.view(b, h, w, out_ch).permute(0, 3, 1, 2)

    def _run_proto_gen(self, c2: torch.Tensor, p3: torch.Tensor, p4: torch.Tensor, p5: torch.Tensor) -> torch.Tensor:
        pg = self.pg
        if pg.p5_ctx is not None:
            p5_f = pg.p5_ctx(p5)
            p4_f = nfi._run_pw_up2x_add(p4, pg.p4_ctx[0], p5_f, pre_silu=True)
        else:
            p4_f = pg.p4_ctx(p4)
        ctx = nfi._run_pw_up2x_add(p3, pg.p3_ctx[0], p4_f, pre_silu=True)
        u = nfi._run_pw_up2x_add(c2, pg.detail[0], ctx, pre_silu=True)
        return self._run_proto_refine(u)

    def _run_3lvl_towers(self, p3: torch.Tensor, p4: torch.Tensor, p5: torch.Tensor):
        b = int(p3.shape[0])
        m0, m1, m2 = self.flat_hws
        h0, w0 = self.hws[0]; h1, w1 = self.hws[1]; h2, w2 = self.hws[2]
        c_in = int(p3.shape[1])
        c_dt = 2 * self.cg_in
        c_ro = int(self.ro_w_0.shape[1])
        strm = torch.cuda.current_stream(self.dev).cuda_stream

        t0_m, t1_m, t2_m = triton.cdiv(m0, 64), triton.cdiv(m1, 64), triton.cdiv(m2, 64)
        tot_m = t0_m + t1_m + t2_m

        # 1. 3-Level dt[0] (1x1 + SiLU) in 1 wave!
        u0 = torch.empty((b, c_dt, h0, w0), device=self.dev, dtype=torch.float16, memory_format=torch.channels_last)
        u1 = torch.empty((b, c_dt, h1, w1), device=self.dev, dtype=torch.float16, memory_format=torch.channels_last)
        u2 = torch.empty((b, c_dt, h2, w2), device=self.dev, dtype=torch.float16, memory_format=torch.channels_last)
        _3lvl_pw_epilogue_kernel[(b * tot_m * triton.cdiv(c_dt, 64),)](
            p3.permute(0, 2, 3, 1), p4.permute(0, 2, 3, 1), p5.permute(0, 2, 3, 1),
            self.dt0_w_0, self.dt0_b_0, self.dt0_w_1, self.dt0_b_1, self.dt0_w_2, self.dt0_b_2,
            u0, u1, u2, u0.permute(0, 2, 3, 1), u1.permute(0, 2, 3, 1), u2.permute(0, 2, 3, 1),
            m0, m1, m2, t0_m, t1_m, tot_m,
            K_IN=c_in, N_OUT=c_dt, HAS_BIAS=True, HAS_SILU=True, HAS_RES=False,
            BLOCK_M=64, BLOCK_N=64, BLOCK_K=64 if c_in > 64 else 32, num_warps=4, num_stages=2,
        )

        # 2. 3-Level dt[1] (DW 5x5 + SiLU) in 1 wave!
        v0 = torch.empty_like(u0, memory_format=torch.channels_last)
        v1 = torch.empty_like(u1, memory_format=torch.channels_last)
        v2 = torch.empty_like(u2, memory_format=torch.channels_last)
        self.lib.sparrow_launch_3lvl_dwconv2d_smem(
            5, 1,
            ctypes.c_void_p(u0.data_ptr()), ctypes.c_void_p(u1.data_ptr()), ctypes.c_void_p(u2.data_ptr()),
            ctypes.c_void_p(self.dt1_w_0.data_ptr()), ctypes.c_void_p(self.dt1_b_0.data_ptr()),
            ctypes.c_void_p(self.dt1_w_1.data_ptr()), ctypes.c_void_p(self.dt1_b_1.data_ptr()),
            ctypes.c_void_p(self.dt1_w_2.data_ptr()), ctypes.c_void_p(self.dt1_b_2.data_ptr()),
            ctypes.c_void_p(v0.data_ptr()), ctypes.c_void_p(v1.data_ptr()), ctypes.c_void_p(v2.data_ptr()),
            b, h0, w0, h1, w1, h2, w2, c_dt, self.dt_pad_h2, ctypes.c_void_p(strm),
        )

        # 3. 3-Level dt[2] (Grouped=2 PW + SiLU) in 1 wave!
        _3lvl_grouped2_pw_silu_kernel[(b * tot_m * 2 * triton.cdiv(self.cg_out, 64),)](
            v0.permute(0, 2, 3, 1), v1.permute(0, 2, 3, 1), v2.permute(0, 2, 3, 1),
            self.dt2_w_0, self.dt2_b_0, self.dt2_w_1, self.dt2_b_1, self.dt2_w_2, self.dt2_b_2,
            u0.permute(0, 2, 3, 1), u1.permute(0, 2, 3, 1), u2.permute(0, 2, 3, 1),
            m0, m1, m2, t0_m, t1_m, tot_m,
            C_IN_G=self.cg_in, C_OUT_G=self.cg_out,
            BLOCK_M=64, BLOCK_N=64, BLOCK_K=32, num_warps=4, num_stages=2,
        )

        # 4. 3-Level dt[3] (DW 5x5 + SiLU) in 1 wave!
        self.lib.sparrow_launch_3lvl_dwconv2d_smem(
            5, 1,
            ctypes.c_void_p(u0.data_ptr()), ctypes.c_void_p(u1.data_ptr()), ctypes.c_void_p(u2.data_ptr()),
            ctypes.c_void_p(self.dt3_w_0.data_ptr()), ctypes.c_void_p(self.dt3_b_0.data_ptr()),
            ctypes.c_void_p(self.dt3_w_1.data_ptr()), ctypes.c_void_p(self.dt3_b_1.data_ptr()),
            ctypes.c_void_p(self.dt3_w_2.data_ptr()), ctypes.c_void_p(self.dt3_b_2.data_ptr()),
            ctypes.c_void_p(v0.data_ptr()), ctypes.c_void_p(v1.data_ptr()), ctypes.c_void_p(v2.data_ptr()),
            b, h0, w0, h1, w1, h2, w2, c_dt, self.dt_pad_h2, ctypes.c_void_p(strm),
        )

        # 5. 3-Level tower_readout in 1 wave!
        ro0 = torch.empty((b, c_ro, h0, w0), device=self.dev, dtype=torch.float16, memory_format=torch.channels_last)
        ro1 = torch.empty((b, c_ro, h1, w1), device=self.dev, dtype=torch.float16, memory_format=torch.channels_last)
        ro2 = torch.empty((b, c_ro, h2, w2), device=self.dev, dtype=torch.float16, memory_format=torch.channels_last)
        _3lvl_pw_epilogue_kernel[(b * tot_m * triton.cdiv(c_ro, 64),)](
            v0.permute(0, 2, 3, 1), v1.permute(0, 2, 3, 1), v2.permute(0, 2, 3, 1),
            self.ro_w_0, self.ro_b_0, self.ro_w_1, self.ro_b_1, self.ro_w_2, self.ro_b_2,
            ro0, ro1, ro2, ro0.permute(0, 2, 3, 1), ro1.permute(0, 2, 3, 1), ro2.permute(0, 2, 3, 1),
            m0, m1, m2, t0_m, t1_m, tot_m,
            K_IN=c_dt, N_OUT=c_ro, HAS_BIAS=True, HAS_SILU=False, HAS_RES=False,
            BLOCK_M=64, BLOCK_N=64, BLOCK_K=64, num_warps=4, num_stages=2,
        )
        return ro0, ro1, ro2

    def _run_3lvl_coef_decode(
        self, pv56: torch.Tensor, ro0: torch.Tensor, ro1: torch.Tensor, ro2: torch.Tensor,
        out_boxes: torch.Tensor, out_logits: torch.Tensor | None, out_coefs: torch.Tensor,
        cls_amax: torch.Tensor, cls_argmax: torch.Tensor | None = None,
    ):
        hd = self.hd
        b = int(pv56.shape[0])
        hp, wp = int(pv56.shape[2]), int(pv56.shape[3])
        h0, w0 = self.hws[0]; h1, w1 = self.hws[1]; h2, w2 = self.hws[2]
        m0, m1, m2 = self.flat_hws
        c_coef = hd.c_coef
        c_cls = hd.num_classes
        n_cr = int(hd.coef_readout[0].out_channels)
        strm = torch.cuda.current_stream(self.dev).cuda_stream

        # 6. Fused 3-Level AvgPool(2x2, 4x4, 8x8) + CoefProtoBN in 1 single kernel!
        cp0 = torch.empty((b, c_coef, h0, w0), device=self.dev, dtype=torch.float16, memory_format=torch.channels_last)
        cp1 = torch.empty((b, c_coef, h1, w1), device=self.dev, dtype=torch.float16, memory_format=torch.channels_last)
        cp2 = torch.empty((b, c_coef, h2, w2), device=self.dev, dtype=torch.float16, memory_format=torch.channels_last)
        self.lib.sparrow_launch_3lvl_avgpool_cp_tc(
            ctypes.c_void_p(pv56.data_ptr()),
            ctypes.c_void_p(self.cp_w_0.data_ptr()), ctypes.c_void_p(self.cp_b_0.data_ptr()),
            ctypes.c_void_p(self.cp_w_1.data_ptr()), ctypes.c_void_p(self.cp_b_1.data_ptr()),
            ctypes.c_void_p(self.cp_w_2.data_ptr()), ctypes.c_void_p(self.cp_b_2.data_ptr()),
            ctypes.c_void_p(cp0.data_ptr()), ctypes.c_void_p(cp1.data_ptr()), ctypes.c_void_p(cp2.data_ptr()),
            b, hp, wp, int(pv56.shape[1]), h0, w0, h1, w1, h2, w2, c_coef, self.cp_npad,
            ctypes.c_void_p(strm),
        )

        # 7. 3-Level _dense_pass1 in 1 wave!
        hid0_0 = torch.empty_like(cp0, memory_format=torch.channels_last)
        hid0_1 = torch.empty_like(cp1, memory_format=torch.channels_last)
        hid0_2 = torch.empty_like(cp2, memory_format=torch.channels_last)
        neg0 = torch.empty_like(cp0, memory_format=torch.channels_last) if self.has_neg else hid0_0
        neg1 = torch.empty_like(cp1, memory_format=torch.channels_last) if self.has_neg else hid0_1
        neg2 = torch.empty_like(cp2, memory_format=torch.channels_last) if self.has_neg else hid0_2

        bhw = 32
        thw0, thw1, thw2 = triton.cdiv(m0, bhw), triton.cdiv(m1, bhw), triton.cdiv(m2, bhw)
        inv_s = 1.0 / float(self.img_size)
        _3lvl_dense_pass1_nhwc_kernel[(b, thw0 + thw1 + thw2)](
            ro0.permute(0, 2, 3, 1), ro1.permute(0, 2, 3, 1), ro2.permute(0, 2, 3, 1),
            cp0.permute(0, 2, 3, 1), cp1.permute(0, 2, 3, 1), cp2.permute(0, 2, 3, 1),
            hd._get_xy_bias_nhwc(0, h0, w0, 8, self.dev),
            hd._get_xy_bias_nhwc(1, h1, w1, 16, self.dev),
            hd._get_xy_bias_nhwc(2, h2, w2, 32, self.dev),
            getattr(hd, "w_cm8_nhwc_0"), getattr(hd, "w_cm8_nhwc_1"), getattr(hd, "w_cm8_nhwc_2"),
            hd.scale_x_stride[0], hd.scale_x_stride[1], hd.scale_x_stride[2],
            hid0_0.permute(0, 2, 3, 1), hid0_1.permute(0, 2, 3, 1), hid0_2.permute(0, 2, 3, 1),
            neg0.permute(0, 2, 3, 1), neg1.permute(0, 2, 3, 1), neg2.permute(0, 2, 3, 1),
            w0, m0, w1, m1, w2, m2, thw0, thw1, inv_s, inv_s,
            RO_STRIDE=int(ro0.shape[1]), C_coef=c_coef, C_dfl_off=c_coef + c_cls,
            HAS_NEG=self.has_neg, BLOCK_HW=bhw, num_warps=4,
        )

        # 8. 3-Level coef_spatial DW 3x3 + SiLU in 1 wave!
        cs0 = torch.empty_like(cp0, memory_format=torch.channels_last)
        cs1 = torch.empty_like(cp1, memory_format=torch.channels_last)
        cs2 = torch.empty_like(cp2, memory_format=torch.channels_last)
        self.lib.sparrow_launch_3lvl_dwconv2d_smem(
            3, 1,
            ctypes.c_void_p(hid0_0.data_ptr()), ctypes.c_void_p(hid0_1.data_ptr()), ctypes.c_void_p(hid0_2.data_ptr()),
            ctypes.c_void_p(self.cs0_w_0.data_ptr()), ctypes.c_void_p(self.cs0_b_0.data_ptr()),
            ctypes.c_void_p(self.cs0_w_1.data_ptr()), ctypes.c_void_p(self.cs0_b_1.data_ptr()),
            ctypes.c_void_p(self.cs0_w_2.data_ptr()), ctypes.c_void_p(self.cs0_b_2.data_ptr()),
            ctypes.c_void_p(cs0.data_ptr()), ctypes.c_void_p(cs1.data_ptr()), ctypes.c_void_p(cs2.data_ptr()),
            b, h0, w0, h1, w1, h2, w2, c_coef, self.cs_pad_h2, ctypes.c_void_p(strm),
        )

        # 9. 3-Level coef_spatial PW + Residual in 1 wave!
        t0_m, t1_m, t2_m = triton.cdiv(m0, 64), triton.cdiv(m1, 64), triton.cdiv(m2, 64)
        tot_m = t0_m + t1_m + t2_m
        _3lvl_pw_epilogue_kernel[(b * tot_m * triton.cdiv(c_coef, 64),)](
            cs0.permute(0, 2, 3, 1), cs1.permute(0, 2, 3, 1), cs2.permute(0, 2, 3, 1),
            self.cs1_w_0, self.cs1_b_0, self.cs1_w_1, self.cs1_b_1, self.cs1_w_2, self.cs1_b_2,
            hid0_0.permute(0, 2, 3, 1), hid0_1.permute(0, 2, 3, 1), hid0_2.permute(0, 2, 3, 1),
            cp0.permute(0, 2, 3, 1), cp1.permute(0, 2, 3, 1), cp2.permute(0, 2, 3, 1),
            m0, m1, m2, t0_m, t1_m, tot_m,
            K_IN=c_coef, N_OUT=c_coef, HAS_BIAS=self.cs1_has_bias, HAS_SILU=False, HAS_RES=True,
            BLOCK_M=64, BLOCK_N=64, BLOCK_K=32, num_warps=4, num_stages=2,
        )

        # 10. 3-Level coef_readout + coef_neg_out in 1 wave!
        cr0 = torch.empty((b, n_cr, h0, w0), device=self.dev, dtype=torch.float16, memory_format=torch.channels_last)
        cr1 = torch.empty((b, n_cr, h1, w1), device=self.dev, dtype=torch.float16, memory_format=torch.channels_last)
        cr2 = torch.empty((b, n_cr, h2, w2), device=self.dev, dtype=torch.float16, memory_format=torch.channels_last)
        if self.has_neg:
            _3lvl_coef_readout_fused_neg_kernel[(b * tot_m * triton.cdiv(n_cr, 64),)](
                cp0.permute(0, 2, 3, 1), neg0.permute(0, 2, 3, 1),
                cp1.permute(0, 2, 3, 1), neg1.permute(0, 2, 3, 1),
                cp2.permute(0, 2, 3, 1), neg2.permute(0, 2, 3, 1),
                self.cr_w_0, self.wn64_0, self.cr_b_0,
                self.cr_w_1, self.wn64_1, self.cr_b_1,
                self.cr_w_2, self.wn64_2, self.cr_b_2,
                cr0.permute(0, 2, 3, 1), cr1.permute(0, 2, 3, 1), cr2.permute(0, 2, 3, 1),
                m0, m1, m2, t0_m, t1_m, tot_m,
                C_IN=c_coef, N_OUT=n_cr, BLOCK_M=64, BLOCK_K=32, num_warps=4, num_stages=2,
            )
        else:
            _3lvl_pw_epilogue_kernel[(b * tot_m * triton.cdiv(n_cr, 64),)](
                cp0.permute(0, 2, 3, 1), cp1.permute(0, 2, 3, 1), cp2.permute(0, 2, 3, 1),
                self.cr_w_0, self.cr_b_0, self.cr_w_1, self.cr_b_1, self.cr_w_2, self.cr_b_2,
                cr0, cr1, cr2, cr0.permute(0, 2, 3, 1), cr1.permute(0, 2, 3, 1), cr2.permute(0, 2, 3, 1),
                m0, m1, m2, t0_m, t1_m, tot_m,
                K_IN=c_coef, N_OUT=n_cr, HAS_BIAS=True, HAS_SILU=False, HAS_RES=False,
                BLOCK_M=64, BLOCK_N=64, BLOCK_K=32, num_warps=4, num_stages=2,
            )

        # 11. 3-Level _dense_pass2 in 1 wave!
        write_logits = out_logits is not None
        write_argmax = cls_argmax is not None
        _3lvl_dense_pass2_nhwc_kernel[(b, thw0 + thw1 + thw2)](
            ro0.permute(0, 2, 3, 1), ro1.permute(0, 2, 3, 1), ro2.permute(0, 2, 3, 1),
            cr0.permute(0, 2, 3, 1), cr1.permute(0, 2, 3, 1), cr2.permute(0, 2, 3, 1),
            hd.box_scale_clamped[0], hd.box_scale_clamped[1], hd.box_scale_clamped[2],
            out_boxes,
            out_logits if write_logits else cls_amax,
            out_coefs,
            cls_amax,
            cls_argmax if write_argmax else cls_amax.view(torch.uint8),
            w0, m0, w1, m1, w2, m2, m0 + m1 + m2, thw0, thw1,
            RO_STRIDE=int(ro0.shape[1]), CR_STRIDE=n_cr, C_coef=c_coef, C_cls=c_cls,
            WRITE_LOGITS=write_logits, WRITE_ARGMAX=write_argmax,
            BLOCK_HW=bhw, num_warps=4,
        )

    def _pw_cl_turbo(self, x_cl: torch.Tensor, mod: nn.Module) -> torch.Tensor:
        if isinstance(mod, nfi.FastPointwiseSilu):
            b, cin, h, w = x_cl.shape
            conv: nn.Conv2d = mod[0]
            y_2d = _run_pw_turbo(self.lib, x_cl.permute(0, 2, 3, 1).reshape(b * h * w, cin), conv, has_silu=True)
            return y_2d.view(b, h, w, conv.out_channels).permute(0, 3, 1, 2)
        return mod(x_cl)

    def _run_p3_in(self, c3: torch.Tensor, c2r: torch.Tensor) -> torch.Tensor:
        fus = self.fus
        p3_conv = fus.p3_in[0] if isinstance(fus.p3_in, nn.Sequential) else fus.p3_in
        b, c3_ch, h3, w3 = c3.shape
        c2r_ch = int(c2r.shape[1])
        n_out = int(p3_conv.out_channels)
        b_hw = b * h3 * w3
        wc3, wc2t, wc2b, b_f32, c3_pad, c2p_pad = fus._get_p3_in_weights(p3_conv, c3_ch, c2r_ch, torch.float16)
        p3_0_2d = torch.empty((b_hw, n_out), device=c3.device, dtype=torch.float16)
        bm = 32 if b_hw <= 1600 else (128 if b_hw >= 16384 else 64)
        nfi._c2_unshuffle_p3_in_general_silu_kernel[(triton.cdiv(b_hw, bm),)](
            c3.permute(0, 2, 3, 1), c2r.permute(0, 2, 3, 1),
            wc3, wc2t, wc2b, b_f32, p3_0_2d,
            b_hw, h3, w3, C3_CH=c3_ch, C3_PAD=c3_pad, C2R_CH=c2r_ch, C2P_PAD=c2p_pad, N_OUT=n_out,
            HAS_BIAS=p3_conv.bias is not None, BLOCK_M=bm, num_warps=4,
        )
        return p3_0_2d.view(b, h3, w3, n_out).permute(0, 3, 1, 2)

    def forward(self, images: torch.Tensor, decode_e2e_masks: bool = False):
        if images.dtype != torch.float16 or not images.is_contiguous(memory_format=torch.channels_last):
            images = images.to(dtype=torch.float16, memory_format=torch.channels_last)
        b = int(images.shape[0])
        hw_tot = sum(self.flat_hws)
        hd = self.hd
        c_coef, c_cls, c_dfl = hd.c_coef, hd.num_classes, 4 * hd.reg_max
        s_main = torch.cuda.current_stream(self.dev)
        dag = self.use_dag and (b == 1)

        # 1. Backbone + Asynchronous BiFPN Lateral Projections + Early ProtoGen Scale Pre-Projections
        x = self.stem.forward_from_raw_images(images)
        c2 = self._run_stage(0, x)
        if dag:
            self.ev_c2.record(s_main)
            with torch.cuda.stream(self.s_aux):
                self.s_aux.wait_event(self.ev_c2)
                c2r = self.fus.c2_reduce(c2)

        c3 = self._run_stage(1, self._run_down(self.downs[0], c2))
        if dag:
            self.ev_c3.record(s_main)
            with torch.cuda.stream(self.s_aux):
                self.s_aux.wait_event(self.ev_c3)
                p3_0 = self._run_p3_in(c3, c2r)

        c4 = self.contexts[0](self._run_stage(2, self._run_down(self.downs[1], c3)))
        if dag:
            self.ev_c4.record(s_main)
            with torch.cuda.stream(self.s_aux):
                self.s_aux.wait_event(self.ev_c4)
                p4_0 = self._pw_cl_turbo(c4, self.fus.p4_in)
                self.ev_lat_done.record(self.s_aux)
                # Hide 160x160 detail(c2) inside Stage3 + Context1 (20x20, 75% idle SMs)!
                det_f = self.pg.detail(c2)

        c5 = self.contexts[1](self._run_stage(3, self._run_down(self.downs[2], c4)))
        if not dag:
            c2r = self.fus.c2_reduce(c2)
            p3_0 = self._run_p3_in(c3, c2r)
            p4_0 = self._pw_cl_turbo(c4, self.fus.p4_in)

        # 2. BiFPN (with Fused _pw_silu_add2 on downs + Concurrent ProtoGen p3_ctx & p4_ctx on s_aux!)
        p5_0 = self._pw_cl_turbo(c5, self.fus.p5_in)
        p5 = self.fus.top[2](p5_0)
        if dag:
            s_main.wait_event(self.ev_lat_done)
        p4 = self.fus.top[1](nfi._run_upsample2x_add_nhwc(p4_0, p5))
        p3 = self.fus.top[0](nfi._run_upsample2x_add_nhwc(p3_0, p4))

        if dag:
            self.ev_p3.record(s_main)
            with torch.cuda.stream(self.s_aux):
                self.s_aux.wait_event(self.ev_p3)
                p3_f = self.pg.p3_ctx(p3)

        p4_out = self.fus.bottom[0](self._run_down_add2(self.bifpn_downs[0], p3, p4, p4_0))
        if dag:
            self.ev_p4_out.record(s_main)
            with torch.cuda.stream(self.s_aux):
                self.s_aux.wait_event(self.ev_p4_out)
                p4_f = self._pw_cl_turbo(p4_out, self.pg.p4_ctx)

        p5_out = self.fus.bottom[1](self._run_down_add2(self.bifpn_downs[1], p4_out, p5, p5_0))

        # 3. Fork Remaining ProtoGen Refine on s_aux || 3-Level DualTowers + TowerReadout on s_main!
        if dag:
            self.ev_bifpn_done.record(s_main)
            with torch.cuda.stream(self.s_aux):
                self.s_aux.wait_event(self.ev_bifpn_done)
                if self.pg.p5_ctx is not None:
                    p5_f = self._pw_cl_turbo(p5_out, self.pg.p5_ctx).contiguous(memory_format=torch.channels_last)
                else:
                    p5_f = None
                u_proto = torch.empty_like(det_f, memory_format=torch.channels_last)
                self.lib.sparrow_launch_proto_4way_sum(
                    ctypes.c_void_p(det_f.data_ptr()),
                    ctypes.c_void_p(p3_f.data_ptr()),
                    ctypes.c_void_p(p4_f.data_ptr()),
                    ctypes.c_void_p(p5_f.data_ptr()) if p5_f is not None else ctypes.c_void_p(0),
                    ctypes.c_void_p(u_proto.data_ptr()),
                    b, int(det_f.shape[2]), int(det_f.shape[3]), int(det_f.shape[1]),
                    ctypes.c_void_p(self.s_aux.cuda_stream),
                )
                pv56 = self._run_proto_refine(u_proto)
                self.ev_pv56_done.record(self.s_aux)
            ro0, ro1, ro2 = self._run_3lvl_towers(p3, p4_out, p5_out)
            s_main.wait_event(self.ev_pv56_done)
        else:
            pv56 = self._run_proto_gen(c2, p3, p4_out, p5_out)
            ro0, ro1, ro2 = self._run_3lvl_towers(p3, p4_out, p5_out)

        # 4. 3-Level Coef + Decode (6 full-GPU-wave kernels instead of 21!)
        elide_logits = bool(decode_e2e_masks and self.fuse_vs and self.tail8w.can_fuse_vs)
        out_boxes = torch.empty((b, hw_tot, 4), device=self.dev, dtype=torch.float32)
        out_logits = None if elide_logits else torch.empty((b, hw_tot, c_cls), device=self.dev, dtype=torch.float16)
        out_coefs = torch.empty((b, hw_tot, 32), device=self.dev, dtype=torch.float16)
        cls_amax = torch.empty((b, hw_tot), device=self.dev, dtype=torch.float16)
        cls_argmax = torch.empty((b, hw_tot), device=self.dev, dtype=torch.uint8) if decode_e2e_masks else None
        self._run_3lvl_coef_decode(pv56, ro0, ro1, ro2, out_boxes, out_logits, out_coefs, cls_amax, cls_argmax)

        # 5. Single-CTA Fused 8-Warp Vernier + Solver (or Separate Fallback)
        geo_reds = [
            ro0[:, c_coef + c_cls + c_dfl :],
            ro1[:, c_coef + c_cls + c_dfl :],
            ro2[:, c_coef + c_cls + c_dfl :],
        ]
        if self.fuse_vs and self.tail8w.can_fuse_vs:
            self.tail8w.run_vernier_solver_fused(
                pv56, geo_reds, out_boxes, out_logits, out_coefs, cls_amax,
                self.flat_hws, self.hws, self.min_logit_gate, self.bg_demote, self.tail_warps,
            )
        else:
            if hd.vernier is not None:
                self.tail8w.run_vernier(pv56, geo_reds, out_boxes, out_logits, out_coefs, cls_amax, self.flat_hws, self.hws)
            if hd.proto_solver is not None:
                self.tail8w.run_solver(pv56, out_boxes, out_logits, out_coefs, cls_amax, self.flat_hws, self.hws)

        prototypes = pv56[:, :32]
        if decode_e2e_masks:
            det_out = torch.empty((b, 32, 6), device=self.dev, dtype=torch.float32)
            coef_sel = torch.empty((b, 32, 32), device=self.dev, dtype=torch.float16)
            masks_out = torch.empty((b, 32, 160, 160), device=self.dev, dtype=torch.uint8)
            self.lib.sparrow_launch_fast_e2e_nms_masks(
                ctypes.c_void_p(cls_amax.data_ptr()),
                ctypes.c_void_p(cls_argmax.data_ptr()) if cls_argmax is not None else ctypes.c_void_p(0),
                ctypes.c_void_p(out_boxes.data_ptr()),
                ctypes.c_void_p(out_logits.data_ptr()) if out_logits is not None else ctypes.c_void_p(0),
                ctypes.c_void_p(out_coefs.data_ptr()),
                ctypes.c_void_p(pv56.data_ptr()),
                ctypes.c_void_p(det_out.data_ptr()),
                ctypes.c_void_p(coef_sel.data_ptr()),
                ctypes.c_void_p(masks_out.data_ptr()),
                b, hw_tot, c_cls, int(pv56.shape[1]),
                -1.0986123, 0.60, 0.47,
                ctypes.c_void_p(s_main.cuda_stream),
            )
            return {"detections": det_out, "masks": masks_out, "prototypes": prototypes}

        return {
            "one": {"logits": out_logits, "boxes": out_boxes, "coefficients": out_coefs, "cls_amax": cls_amax},
            "prototypes": prototypes,
        }


@torch.inference_mode()
def pin_turbo_weights_in_l2(turbo_model: TurboSparrowModel) -> tuple[torch.Tensor | None, int]:
    seen: set[int] = set()
    tensors: list[torch.Tensor] = []

    def _collect(t: torch.Tensor):
        if isinstance(t, torch.Tensor) and t.is_cuda and t.numel() > 0 and t.is_contiguous() and t.data_ptr() not in seen:
            seen.add(t.data_ptr())
            # Rebind the parameter itself so kernels use the storage in the packed slab.
            tensors.append(t)

    for p in turbo_model.parameters():
        _collect(p)
    for b in turbo_model.buffers():
        _collect(b)
    for m in turbo_model.modules():
        for attr in ("_pw_cache", "_dw_cache", "_tc_cache", "_p3_cache", "_typed_cache", "_hyper_w_cache", "_s0_cache", "_s1_cache", "_res_split_cache", "_cb_cache"):
            cache = m.__dict__.get(attr)
            if isinstance(cache, dict):
                for val in cache.values():
                    for item in (val if isinstance(val, (tuple, list)) else (val,)):
                        _collect(item)

    if not tensors:
        return None, 0

    total_bytes = sum(((t.numel() * t.element_size() + 255) // 256) * 256 for t in tensors)
    slab = torch.empty((total_bytes,), device=turbo_model.dev, dtype=torch.uint8)
    off = 0
    for t in tensors:
        nb = t.numel() * t.element_size()
        tv = slab[off : off + nb].view(t.dtype).as_strided(t.shape, t.stride())
        tv.copy_(t)
        t.set_(tv.untyped_storage(), tv.storage_offset(), tv.shape, tv.stride())
        off += ((nb + 255) // 256) * 256

    pinned = 0
    cudart = _get_cudart()
    if cudart is not None:
        dev_idx = turbo_model.dev.index or 0
        max_l2 = ctypes.c_int(0)
        if cudart.cudaDeviceGetAttribute(ctypes.byref(max_l2), 108, int(dev_idx)) == 0 and max_l2.value > 0:
            cudart.cudaDeviceSetLimit(0x06, int(max_l2.value))
            pin_bytes = min(int(max_l2.value), int(total_bytes))
            attr = _CudaStreamAttrValue()
            attr.accessPolicyWindow.base_ptr = ctypes.c_void_p(int(slab.data_ptr()))
            attr.accessPolicyWindow.num_bytes = int(pin_bytes)
            attr.accessPolicyWindow.hitRatio = 1.0
            attr.accessPolicyWindow.hitProp = 2
            attr.accessPolicyWindow.missProp = 1
            for strm in (torch.cuda.current_stream(turbo_model.dev), turbo_model.s_aux):
                rc = cudart.cudaStreamSetAttribute(ctypes.c_void_p(int(strm.cuda_stream)), 1, ctypes.byref(attr))
                if rc == 0:
                    pinned = pin_bytes
    return slab, pinned


class TurboGraphRunner:
    """Zero-Overhead Captured 2-Stream Fork-Join CUDAGraph Runner for `TurboSparrowModel`."""

    def __init__(self, turbo_model: TurboSparrowModel, batch_size: int = 1, decode_e2e_masks: bool = False):
        self.model = turbo_model.eval()
        self.dev = turbo_model.dev
        self.batch_size = int(batch_size)
        self.decode_e2e_masks = bool(decode_e2e_masks)
        self.static_in = torch.empty(
            (self.batch_size, 3, turbo_model.img_size, turbo_model.img_size),
            device=self.dev, dtype=torch.float16, memory_format=torch.channels_last,
        ).zero_()

        self.capture_stream = torch.cuda.Stream(device=self.dev)
        with torch.inference_mode(), torch.cuda.stream(self.capture_stream):
            for _ in range(3):
                self.model(self.static_in, decode_e2e_masks=self.decode_e2e_masks)
            self.capture_stream.synchronize()
            self._l2_slab, self.pinned_l2_bytes = pin_turbo_weights_in_l2(self.model)
            for _ in range(10):
                self.model(self.static_in, decode_e2e_masks=self.decode_e2e_masks)
            self.capture_stream.synchronize()

            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=self.capture_stream):
                self.static_out = self.model(self.static_in, decode_e2e_masks=self.decode_e2e_masks)
            for _ in range(10):
                self.graph.replay()
        torch.cuda.synchronize(self.dev)

    @torch.inference_mode()
    def __call__(self, x: torch.Tensor):
        if x.data_ptr() != self.static_in.data_ptr():
            self.static_in.copy_(x, non_blocking=x.is_cuda or x.is_pinned())
        self.graph.replay()
        return self.static_out

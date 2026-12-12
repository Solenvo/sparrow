"""Warp-coalesced NHWC Triton bilinear border samplers for VernierAlign and BoxProtoSolver.

Eliminates:
1. Forced NHWC -> NCHW -> NHWC prototype transposes when model runs in channels_last.
2. Uncoalesced 102.4 KB-strided NCHW global atomicAdd scatter in F.grid_sample backward (1.4B atomics/step at B=128),
   replacing it with [BLOCK_N=32, BLOCK_C=32] register-transposed warp-coalesced 128-byte L2 cache-line atomics.
3. The 1.14 GB intermediate [B, C, K, 49] allocation + permute(0, 2, 1, 3).contiguous() copy in BoxProtoSolver.

Matches F.grid_sample(..., mode="bilinear", padding_mode="border", align_corners=False) to < 1e-6 float32 precision.
"""

from __future__ import annotations

import torch
from torch.nn import functional as F

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:
    HAS_TRITON = False


if HAS_TRITON:

    @triton.jit
    def _grid_sample_nhwc_to_nckp_fwd_kernel(
        proto_ptr,  # [B, H, W, C] contiguous float32
        grid_ptr,   # [B, KP, 2] contiguous float32
        out_ptr,    # [B, C, KP] contiguous float32
        H: tl.constexpr,
        W: tl.constexpr,
        C: tl.constexpr,
        KP,
        BLOCK_N: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_b = tl.program_id(1)

        kp_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        kp_mask = kp_offs < KP
        c_offs = tl.arange(0, BLOCK_C)
        c_mask = c_offs < C

        g_base = grid_ptr + pid_b * KP * 2 + kp_offs * 2
        gx = tl.load(g_base, mask=kp_mask, other=0.0)
        gy = tl.load(g_base + 1, mask=kp_mask, other=0.0)

        w_f = float(W)
        h_f = float(H)
        ix = tl.minimum(tl.maximum(((gx + 1.0) * w_f - 1.0) * 0.5, 0.0), w_f - 1.0)
        iy = tl.minimum(tl.maximum(((gy + 1.0) * h_f - 1.0) * 0.5, 0.0), h_f - 1.0)

        ix0_f = tl.math.floor(ix)
        iy0_f = tl.math.floor(iy)
        wx1 = ix - ix0_f
        wy1 = iy - iy0_f
        wx0 = 1.0 - wx1
        wy0 = 1.0 - wy1

        x0 = ix0_f.to(tl.int32)
        y0 = iy0_f.to(tl.int32)
        x1 = tl.minimum(x0 + 1, W - 1)
        y1 = tl.minimum(y0 + 1, H - 1)

        p_batch = proto_ptr + pid_b * (H * W * C)
        nc_mask = kp_mask[:, None] & c_mask[None, :]

        off00 = (y0 * W + x0)[:, None] * C + c_offs[None, :]
        off01 = (y0 * W + x1)[:, None] * C + c_offs[None, :]
        off10 = (y1 * W + x0)[:, None] * C + c_offs[None, :]
        off11 = (y1 * W + x1)[:, None] * C + c_offs[None, :]

        v00 = tl.load(p_batch + off00, mask=nc_mask, other=0.0)
        v01 = tl.load(p_batch + off01, mask=nc_mask, other=0.0)
        v10 = tl.load(p_batch + off10, mask=nc_mask, other=0.0)
        v11 = tl.load(p_batch + off11, mask=nc_mask, other=0.0)

        w00 = (wx0 * wy0)[:, None]
        w01 = (wx1 * wy0)[:, None]
        w10 = (wx0 * wy1)[:, None]
        w11 = (wx1 * wy1)[:, None]

        val_nc = w00 * v00 + w01 * v01 + w10 * v10 + w11 * v11
        val_cn = tl.trans(val_nc)

        out_base = out_ptr + pid_b * (C * KP) + c_offs[:, None] * KP + kp_offs[None, :]
        cn_mask = c_mask[:, None] & kp_mask[None, :]
        tl.store(out_base, val_cn, mask=cn_mask)

    @triton.jit
    def _grid_sample_nhwc_to_nckp_bwd_kernel(
        grad_out_ptr,    # [B, C, KP] contiguous float32
        grid_ptr,        # [B, KP, 2] contiguous float32
        grad_proto_ptr,  # [B, H, W, C] contiguous float32 (zero-initialized)
        H: tl.constexpr,
        W: tl.constexpr,
        C: tl.constexpr,
        KP,
        BLOCK_N: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_b = tl.program_id(1)

        kp_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        kp_mask = kp_offs < KP
        c_offs = tl.arange(0, BLOCK_C)
        c_mask = c_offs < C

        cn_mask = c_mask[:, None] & kp_mask[None, :]
        go_base = grad_out_ptr + pid_b * (C * KP) + c_offs[:, None] * KP + kp_offs[None, :]
        g_cn = tl.load(go_base, mask=cn_mask, other=0.0)
        g_nc = tl.trans(g_cn)

        g_base = grid_ptr + pid_b * KP * 2 + kp_offs * 2
        gx = tl.load(g_base, mask=kp_mask, other=0.0)
        gy = tl.load(g_base + 1, mask=kp_mask, other=0.0)

        w_f = float(W)
        h_f = float(H)
        ix = tl.minimum(tl.maximum(((gx + 1.0) * w_f - 1.0) * 0.5, 0.0), w_f - 1.0)
        iy = tl.minimum(tl.maximum(((gy + 1.0) * h_f - 1.0) * 0.5, 0.0), h_f - 1.0)

        ix0_f = tl.math.floor(ix)
        iy0_f = tl.math.floor(iy)
        wx1 = ix - ix0_f
        wy1 = iy - iy0_f
        wx0 = 1.0 - wx1
        wy0 = 1.0 - wy1

        x0 = ix0_f.to(tl.int32)
        y0 = iy0_f.to(tl.int32)
        x1 = tl.minimum(x0 + 1, W - 1)
        y1 = tl.minimum(y0 + 1, H - 1)

        w00 = (wx0 * wy0)[:, None]
        w01 = (wx1 * wy0)[:, None]
        w10 = (wx0 * wy1)[:, None]
        w11 = (wx1 * wy1)[:, None]

        gp_batch = grad_proto_ptr + pid_b * (H * W * C)
        nc_mask = kp_mask[:, None] & c_mask[None, :]

        off00 = (y0 * W + x0)[:, None] * C + c_offs[None, :]
        off01 = (y0 * W + x1)[:, None] * C + c_offs[None, :]
        off10 = (y1 * W + x0)[:, None] * C + c_offs[None, :]
        off11 = (y1 * W + x1)[:, None] * C + c_offs[None, :]

        tl.atomic_add(gp_batch + off00, g_nc * w00, mask=nc_mask)
        tl.atomic_add(gp_batch + off01, g_nc * w01, mask=nc_mask)
        tl.atomic_add(gp_batch + off10, g_nc * w10, mask=nc_mask)
        tl.atomic_add(gp_batch + off11, g_nc * w11, mask=nc_mask)

    @triton.jit
    def _grid_sample_nhwc_to_bkcp_nograd_kernel(
        proto_ptr,  # [B, H, W, C] contiguous float32
        grid_ptr,   # [B, K, P, 2] contiguous float32
        out_ptr,    # [B, K, C, P] contiguous float32
        H: tl.constexpr,
        W: tl.constexpr,
        C: tl.constexpr,
        K,
        P: tl.constexpr,
        BLOCK_P: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        pid_bk = tl.program_id(0)
        b_idx = pid_bk // K
        k_idx = pid_bk % K

        p_offs = tl.arange(0, BLOCK_P)
        p_mask = p_offs < P
        c_offs = tl.arange(0, BLOCK_C)
        c_mask = c_offs < C

        g_base = grid_ptr + pid_bk * (P * 2) + p_offs * 2
        gx = tl.load(g_base, mask=p_mask, other=0.0)
        gy = tl.load(g_base + 1, mask=p_mask, other=0.0)

        w_f = float(W)
        h_f = float(H)
        ix = tl.minimum(tl.maximum(((gx + 1.0) * w_f - 1.0) * 0.5, 0.0), w_f - 1.0)
        iy = tl.minimum(tl.maximum(((gy + 1.0) * h_f - 1.0) * 0.5, 0.0), h_f - 1.0)

        ix0_f = tl.math.floor(ix)
        iy0_f = tl.math.floor(iy)
        wx1 = ix - ix0_f
        wy1 = iy - iy0_f
        wx0 = 1.0 - wx1
        wy0 = 1.0 - wy1

        x0 = ix0_f.to(tl.int32)
        y0 = iy0_f.to(tl.int32)
        x1 = tl.minimum(x0 + 1, W - 1)
        y1 = tl.minimum(y0 + 1, H - 1)

        p_batch = proto_ptr + b_idx * (H * W * C)
        pc_mask = p_mask[:, None] & c_mask[None, :]

        off00 = (y0 * W + x0)[:, None] * C + c_offs[None, :]
        off01 = (y0 * W + x1)[:, None] * C + c_offs[None, :]
        off10 = (y1 * W + x0)[:, None] * C + c_offs[None, :]
        off11 = (y1 * W + x1)[:, None] * C + c_offs[None, :]

        v00 = tl.load(p_batch + off00, mask=pc_mask, other=0.0)
        v01 = tl.load(p_batch + off01, mask=pc_mask, other=0.0)
        v10 = tl.load(p_batch + off10, mask=pc_mask, other=0.0)
        v11 = tl.load(p_batch + off11, mask=pc_mask, other=0.0)

        w00 = (wx0 * wy0)[:, None]
        w01 = (wx1 * wy0)[:, None]
        w10 = (wx0 * wy1)[:, None]
        w11 = (wx1 * wy1)[:, None]

        val_pc = w00 * v00 + w01 * v01 + w10 * v10 + w11 * v11
        val_cp = tl.trans(val_pc)

        out_base = out_ptr + (b_idx * K + k_idx) * (C * P) + c_offs[:, None] * P + p_offs[None, :]
        cp_mask = c_mask[:, None] & p_mask[None, :]
        tl.store(out_base, val_cp, mask=cp_mask)


class _TritonGridSampleNhwcToNckp(torch.autograd.Function):
    """Differentiable W.R.T. proto_nhwc ([B, H, W, C]) -> [B, C, K, P] for detached v_grid ([B, K, P, 2])."""

    @staticmethod
    def forward(ctx, proto_nhwc: torch.Tensor, grid: torch.Tensor):
        b, h, w, c = proto_nhwc.shape
        _, k, p, _ = grid.shape
        kp = k * p
        proto_c = proto_nhwc if proto_nhwc.is_contiguous() else proto_nhwc.contiguous()
        grid_c = (grid if grid.is_contiguous() else grid.contiguous()).view(b, kp, 2)
        out = torch.empty((b, c, kp), device=proto_c.device, dtype=torch.float32)

        block_n = 32
        block_c = triton.next_power_of_2(c)
        n_blocks = triton.cdiv(kp, block_n)
        _grid_sample_nhwc_to_nckp_fwd_kernel[(n_blocks, b)](
            proto_c,
            grid_c,
            out,
            H=h,
            W=w,
            C=c,
            KP=kp,
            BLOCK_N=block_n,
            BLOCK_C=block_c,
            num_warps=4,
        )
        ctx.save_for_backward(grid_c)
        ctx.meta = (b, h, w, c, kp, block_n, block_c)
        return out.view(b, c, k, p)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        if not ctx.needs_input_grad[0]:
            return None, None
        (grid_c,) = ctx.saved_tensors
        b, h, w, c, kp, block_n, block_c = ctx.meta
        go_c = grad_out.float().reshape(b, c, kp)
        if not go_c.is_contiguous():
            go_c = go_c.contiguous()
        grad_proto = torch.zeros((b, h, w, c), device=go_c.device, dtype=torch.float32)
        n_blocks = triton.cdiv(kp, block_n)
        _grid_sample_nhwc_to_nckp_bwd_kernel[(n_blocks, b)](
            go_c,
            grid_c,
            grad_proto,
            H=h,
            W=w,
            C=c,
            KP=kp,
            BLOCK_N=block_n,
            BLOCK_C=block_c,
            num_warps=4,
        )
        return grad_proto, None


def sample_vernier_proto_border(
    proto_f32: torch.Tensor,
    v_grid: torch.Tensor,
    proto_nhwc: torch.Tensor | None = None,
) -> torch.Tensor:
    """Sample [B, C, H, W] (or pre-converted [B, H, W, C] float32) at detached [B, K, P, 2] -> [B, C, K, P]."""
    if (
        HAS_TRITON
        and v_grid.is_cuda
        and not v_grid.requires_grad
        and not torch.jit.is_tracing()
        and not torch.compiler.is_compiling()
    ):
        if proto_nhwc is None:
            proto_nhwc = proto_f32.permute(0, 2, 3, 1).contiguous()
        return _TritonGridSampleNhwcToNckp.apply(proto_nhwc, v_grid)
    return F.grid_sample(proto_f32, v_grid, mode="bilinear", padding_mode="border", align_corners=False)


def sample_solver_proto_bkcp_nograd(
    proto_f32_det: torch.Tensor | None,
    grid: torch.Tensor,
    proto_nhwc_det: torch.Tensor | None = None,
) -> torch.Tensor:
    """Sample detached prototypes at [B, K, P, 2] directly into [B, K, C, P] without 1.14 GB transpose copy."""
    if (
        HAS_TRITON
        and grid.is_cuda
        and proto_nhwc_det is not None
        and not torch.jit.is_tracing()
        and not torch.compiler.is_compiling()
    ):
        b, h, w, c = proto_nhwc_det.shape
        _, k, p, _ = grid.shape
        if k > 0 and p <= 64:
            p_c = proto_nhwc_det if proto_nhwc_det.is_contiguous() else proto_nhwc_det.contiguous()
            g_c = grid if grid.is_contiguous() else grid.contiguous()
            out = torch.empty((b, k, c, p), device=p_c.device, dtype=torch.float32)
            block_p = triton.next_power_of_2(p)
            block_c = triton.next_power_of_2(c)
            _grid_sample_nhwc_to_bkcp_nograd_kernel[(b * k,)](
                p_c,
                g_c,
                out,
                H=h,
                W=w,
                C=c,
                K=k,
                P=p,
                BLOCK_P=block_p,
                BLOCK_C=block_c,
                num_warps=4,
            )
            return out
    assert proto_f32_det is not None
    sp = F.grid_sample(proto_f32_det, grid, mode="bilinear", padding_mode="border", align_corners=False)
    return sp.permute(0, 2, 1, 3).contiguous()

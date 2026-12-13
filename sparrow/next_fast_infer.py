"""Causal Wavefront & Register-Fused Field Inference for Sparrow-Next.

Combines four post-training mathematical and hardware-level breakthroughs with
zero retraining:

1. Operator Commutativity of Bilinear Sampling & Linear Readouts:
   Since border-clamped bilinear interpolation I_g satisfies sum_q alpha_q = 1,
   I_g(P) @ W_pr[l] + b_pr[l] == I_g(conv1x1(P, W_pr[l], b_pr[l])). Pre-projecting
   the 160x160 prototype map once outside the 2-pass Vernier loop eliminates
   184,320 per-tap 32->8 matrix multiplications per image.

2. Register-Resident Dense-Head Fusion (`FastDeployedNextHead`):
   - Un-groups `dual_towers[l][4]` (`groups=2 -> groups=1` block-diagonal 1x1 conv)
     for un-strided cuDNN Tensor-Core execution (~1.89x faster).
   - Fuses `cls_readout`, `geo_readout`, and `coef_cc + coef_cg` into one single
     contiguous `tower_readout` 1x1 conv while folding static `(xa, ya)` grids into
     2D spatial bias tables.
   - Replaces the 112-kernel two-pass dense decode/transpose/concat storm with two
     register-fused 2D-tiled Triton kernels (`_dense_pass1_ucoef_kernel` and
     `_dense_pass2_decode_kernel`) that write directly into pre-allocated `[B, 8400, ...]`
     slices while propagating L1-compact `cls_amax` in registers.

3. Register-Resident Spatial Refiner Reduction (Zero-Materialization Triton Kernels):
   - `_vernier_caliper_fused_kernel`: fuses box-edge coordinate generation,
     NHWC cache-line-coalesced bilinear sampling of `proto` (32 ch) + pre-projected
     `vis_proto` (8 ch), mask-coefficient inner product, sigmoid/tanh activations,
     and tangent-axis (amax, mean) reduction inside registers.
   - `_solver_sample_stats_kernel` & `_solver_chan_tail_kernel`: fuse `BoxProtoSolver`'s
     7x7 bilinear sampling + core/ring statistics and channel-equivariant LayerNorm+MLP.

4. Foveal Wavefront ("Coalesce-Then-Solve") Edge Runtime (CPU / Raspberry Pi / ONNX):
   Splits the pure-CNN/Attention `ExportableFieldTrunk` (zero GridSample, zero
   ScatterElements, zero 672k-logit transposes, zero background DFL softmaxes)
   from host-side Sparse Reachability Gating + Spatial Mode Coalescing (`C -> R`),
   evaluating Vernier + BoxProtoSolver + ROI mask decoding exclusively on the
   surviving physical objects (~5-25 modes instead of 1,536 anchor slots).
"""

from __future__ import annotations

import copy
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .blocks import RepSpatial
from .cuda_hyper_tail import load_cuda_hyper_tail, pack_and_pin_model_weights_in_l2
from .next_deploy import DeployedContext, DeployedProtoGenerator, _apply_dcls, _compose_1x1
from .next_model import NextBiFPN, PreActPartialRepBlock, ProtoResBlock, RepDWConv, RepInvertedSpatial, SparrowNext

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:
    HAS_TRITON = False


if HAS_TRITON:

    @triton.jit
    def _vernier_caliper_fused_kernel(
        proto_nhwc_ptr,   # [B, Hp, Wp, 32] contiguous (fp16 or fp32)
        vis_nhwc_ptr,     # [B, Hp, Wp, 24] contiguous (fp16 or fp32), 8 ch per level l in {0,1,2}
        boxes_ptr,        # [3, B, K, 4] float32 contiguous
        coefs_ptr,        # [3, B, K, 32] float32 contiguous
        out_efeat_ptr,    # [3, B * K * 4, 100] (fp16 or fp32) contiguous
        B: tl.constexpr,
        K: tl.constexpr,
        Hp: tl.constexpr,
        Wp: tl.constexpr,
        scale_x,
        scale_y,
        pass_scale,
    ):
        # Program ID covers (level l in 0..2, batch*k bk in 0..B*K-1, edge e in 0..3)
        pid = tl.program_id(0)
        e = pid % 4
        bk = (pid // 4) % (B * K)
        l = pid // (4 * B * K)
        b_idx = bk // K

        cand_idx = l * (B * K) + bk
        box_base = boxes_ptr + cand_idx * 4
        x1 = tl.load(box_base + 0).to(tl.float32)
        y1 = tl.load(box_base + 1).to(tl.float32)
        x2 = tl.load(box_base + 2).to(tl.float32)
        y2 = tl.load(box_base + 3).to(tl.float32)

        bw = tl.maximum(x2 - x1, 2.0)
        bh = tl.maximum(y2 - y1, 2.0)
        sx = tl.minimum(tl.maximum(0.045 * bw, 2.5), 9.0) * pass_scale
        sy = tl.minimum(tl.maximum(0.045 * bh, 2.5), 9.0) * pass_scale

        cid32 = tl.arange(0, 32)
        cid8 = tl.arange(0, 8)
        coef_vec = tl.load(coefs_ptr + cand_idx * 32 + cid32).to(tl.float32)

        p_batch_base = proto_nhwc_ptr + b_idx * (Hp * Wp * 32)
        v_batch_base = vis_nhwc_ptr + b_idx * (Hp * Wp * 24) + l * 8

        out_base = out_efeat_ptr + (l * (B * K * 4) + bk * 4 + e) * 100

        # Loop over 5 normal taps n in 0..4 (nu = -2, -1, 0, 1, 2)
        for n_i in tl.static_range(0, 5):
            nu_val = float(n_i - 2)

            # Accumulators across 3 tangent positions tau = (0.25, 0.50, 0.75)
            max_m0 = -1.0e9
            max_m1 = -1.0e9
            sum_m0 = 0.0
            sum_m1 = 0.0
            max_v = tl.full([8], -1.0e9, dtype=tl.float32)
            sum_v = tl.zeros([8], dtype=tl.float32)

            for t_i in tl.static_range(0, 3):
                tau_val = 0.25 * float(t_i + 1)

                if e == 0:  # Left
                    px = x1 - nu_val * sx
                    py = y1 + tau_val * bh
                elif e == 1:  # Top
                    px = x1 + tau_val * bw
                    py = y1 - nu_val * sy
                elif e == 2:  # Right
                    px = x2 + nu_val * sx
                    py = y1 + tau_val * bh
                else:  # Bottom
                    px = x1 + tau_val * bw
                    py = y2 + nu_val * sy

                u = tl.minimum(tl.maximum(px * scale_x - 0.5, 0.0), float(Wp - 1))
                v = tl.minimum(tl.maximum(py * scale_y - 0.5, 0.0), float(Hp - 1))

                x0 = tl.math.floor(u).to(tl.int32)
                y0 = tl.math.floor(v).to(tl.int32)
                x1_i = tl.minimum(x0 + 1, Wp - 1)
                y1_i = tl.minimum(y0 + 1, Hp - 1)
                wx = u - x0.to(tl.float32)
                wy = v - y0.to(tl.float32)

                w00 = (1.0 - wx) * (1.0 - wy)
                w01 = wx * (1.0 - wy)
                w10 = (1.0 - wx) * wy
                w11 = wx * wy

                idx00 = y0 * Wp + x0
                idx01 = y0 * Wp + x1_i
                idx10 = y1_i * Wp + x0
                idx11 = y1_i * Wp + x1_i

                p00 = tl.load(p_batch_base + idx00 * 32 + cid32).to(tl.float32)
                p01 = tl.load(p_batch_base + idx01 * 32 + cid32).to(tl.float32)
                p10 = tl.load(p_batch_base + idx10 * 32 + cid32).to(tl.float32)
                p11 = tl.load(p_batch_base + idx11 * 32 + cid32).to(tl.float32)
                sp_vec = w00 * p00 + w01 * p01 + w10 * p10 + w11 * p11

                m_logit = tl.sum(sp_vec * coef_vec, axis=0)
                m0 = tl.sigmoid(m_logit)
                # tanh(z) = 2 * sigmoid(2*z) - 1
                m1 = 2.0 * tl.sigmoid(0.5 * m_logit) - 1.0

                v00 = tl.load(v_batch_base + idx00 * 24 + cid8).to(tl.float32)
                v01 = tl.load(v_batch_base + idx01 * 24 + cid8).to(tl.float32)
                v10 = tl.load(v_batch_base + idx10 * 24 + cid8).to(tl.float32)
                v11 = tl.load(v_batch_base + idx11 * 24 + cid8).to(tl.float32)
                vis_vec = w00 * v00 + w01 * v01 + w10 * v10 + w11 * v11

                max_m0 = tl.maximum(max_m0, m0)
                max_m1 = tl.maximum(max_m1, m1)
                sum_m0 += m0
                sum_m1 += m1
                max_v = tl.maximum(max_v, vis_vec)
                sum_v += vis_vec

            mean_m0 = sum_m0 * (1.0 / 3.0)
            mean_m1 = sum_m1 * (1.0 / 3.0)
            mean_v = sum_v * (1.0 / 3.0)

            # Layout matches torch.cat((amax(dim=3), mean(dim=3)), dim=-1) -> [5_nu, 20]
            nu_off = out_base + n_i * 20
            tl.store(nu_off + 0, max_m0)
            tl.store(nu_off + 1, max_m1)
            tl.store(nu_off + 2 + cid8, max_v)
            tl.store(nu_off + 10, mean_m0)
            tl.store(nu_off + 11, mean_m1)
            tl.store(nu_off + 12 + cid8, mean_v)

    @triton.jit
    def _solver_chan_tail_kernel(
        base_chan_ptr,  # [R, 24] fp16/fp32 contiguous
        lin_spm_ptr,    # [R, 24] fp16/fp32 contiguous
        c_cur_ptr,      # [R] float32 contiguous
        w_c_ptr,        # [24] float32 contiguous
        ln_w_ptr,       # [24] float32 contiguous
        ln_b_ptr,       # [24] float32 contiguous
        w_out_ptr,      # [2, 24] float32 contiguous
        b_out_ptr,      # [2] float32 contiguous
        dc_equiv_ptr,   # [R] fp16/fp32 contiguous
        ctx_c_ptr,      # [R] float32 contiguous
        R_tot,
        eps: tl.constexpr,
    ):
        # Each program processes 4 rows of length 24 in a single 4-warp / vectorized pass
        pid = tl.program_id(0)
        hid32 = tl.arange(0, 32)
        mask24 = hid32 < 24

        wc = tl.load(w_c_ptr + hid32, mask=mask24, other=0.0).to(tl.float32)
        ln_w = tl.load(ln_w_ptr + hid32, mask=mask24, other=0.0).to(tl.float32)
        ln_b = tl.load(ln_b_ptr + hid32, mask=mask24, other=0.0).to(tl.float32)
        w0 = tl.load(w_out_ptr + 0 * 24 + hid32, mask=mask24, other=0.0).to(tl.float32)
        w1 = tl.load(w_out_ptr + 1 * 24 + hid32, mask=mask24, other=0.0).to(tl.float32)
        b0 = tl.load(b_out_ptr + 0).to(tl.float32)
        b1 = tl.load(b_out_ptr + 1).to(tl.float32)

        for sub in tl.static_range(0, 4):
            row = pid * 4 + sub
            if row < R_tot:
                bc = tl.load(base_chan_ptr + row * 24 + hid32, mask=mask24, other=0.0).to(tl.float32)
                ls = tl.load(lin_spm_ptr + row * 24 + hid32, mask=mask24, other=0.0).to(tl.float32)
                c_val = tl.load(c_cur_ptr + row).to(tl.float32)
                acc = bc + ls + c_val * wc

                mean = tl.sum(tl.where(mask24, acc, 0.0), axis=0) * (1.0 / 24.0)
                diff = tl.where(mask24, acc - mean, 0.0)
                var = tl.sum(diff * diff, axis=0) * (1.0 / 24.0)
                rstd = tl.math.rsqrt(var + eps)
                normed = diff * rstd * ln_w + ln_b
                act = tl.where(mask24, normed * tl.sigmoid(normed), 0.0)

                out0 = tl.sum(act * w0, axis=0) + b0
                out1 = tl.sum(act * w1, axis=0) + b1
                tl.store(dc_equiv_ptr + row, out0)
                tl.store(ctx_c_ptr + row, out1)

    @triton.jit
    def _solver_sample_stats_kernel(
        proto_nhwc_ptr,  # [B, Hp, Wp, 32] fp16/fp32 contiguous
        boxes_ptr,       # [N_tot, 4] float32 contiguous
        sp_nf_ptr,       # [N_tot, 32, 49] float32 contiguous
        sp_nh_ptr,       # [N_tot, 32, 49] fp16/fp32 contiguous
        mu_core_ptr,     # [N_tot, 32] float32 contiguous
        mu_ring_ptr,     # [N_tot, 32] float32 contiguous
        rms_p_ptr,       # [N_tot, 32] float32 contiguous
        K_tot: tl.constexpr,
        Hp: tl.constexpr,
        Wp: tl.constexpr,
        scale_x,
        scale_y,
        pad_frac: tl.constexpr,
    ):
        # 1 program (1 warp = 32 lanes) per candidate box n in 0..N_tot-1
        n = tl.program_id(0)
        b_idx = n // K_tot
        cid32 = tl.arange(0, 32)

        box_base = boxes_ptr + n * 4
        x1 = tl.load(box_base + 0).to(tl.float32)
        y1 = tl.load(box_base + 1).to(tl.float32)
        x2 = tl.load(box_base + 2).to(tl.float32)
        y2 = tl.load(box_base + 3).to(tl.float32)
        bw = tl.maximum(x2 - x1, 2.0)
        bh = tl.maximum(y2 - y1, 2.0)

        p_batch_base = proto_nhwc_ptr + b_idx * (Hp * Wp * 32)
        sp_base_off = n * (32 * 49) + cid32 * 49

        mu_core = tl.zeros([32], dtype=tl.float32)
        mu_ring = tl.zeros([32], dtype=tl.float32)
        sum_sq = tl.zeros([32], dtype=tl.float32)
        step_uv = (1.0 + 2.0 * pad_frac) / 6.0

        for row in tl.static_range(0, 7):
            gv = -pad_frac + float(row) * step_uv
            for col in tl.static_range(0, 7):
                t = row * 7 + col
                gu = -pad_frac + float(col) * step_uv

                px = x1 + gu * bw
                py = y1 + gv * bh
                u = tl.minimum(tl.maximum(px * scale_x - 0.5, 0.0), float(Wp - 1))
                v = tl.minimum(tl.maximum(py * scale_y - 0.5, 0.0), float(Hp - 1))

                x0 = tl.math.floor(u).to(tl.int32)
                y0 = tl.math.floor(v).to(tl.int32)
                x1_i = tl.minimum(x0 + 1, Wp - 1)
                y1_i = tl.minimum(y0 + 1, Hp - 1)
                wx = u - x0.to(tl.float32)
                wy = v - y0.to(tl.float32)

                w00 = (1.0 - wx) * (1.0 - wy)
                w01 = wx * (1.0 - wy)
                w10 = (1.0 - wx) * wy
                w11 = wx * wy

                p00 = tl.load(p_batch_base + (y0 * Wp + x0) * 32 + cid32).to(tl.float32)
                p01 = tl.load(p_batch_base + (y0 * Wp + x1_i) * 32 + cid32).to(tl.float32)
                p10 = tl.load(p_batch_base + (y1_i * Wp + x0) * 32 + cid32).to(tl.float32)
                p11 = tl.load(p_batch_base + (y1_i * Wp + x1_i) * 32 + cid32).to(tl.float32)
                sp_val = w00 * p00 + w01 * p01 + w10 * p10 + w11 * p11

                tl.store(sp_nf_ptr + sp_base_off + t, sp_val)
                tl.store(sp_nh_ptr + sp_base_off + t, sp_val)

                sum_sq += sp_val * sp_val
                if row == 0 or row == 6 or col == 0 or col == 6:
                    mu_ring += sp_val * (1.0 / 24.0)
                else:
                    mu_core += sp_val * (1.0 / 25.0)

        out_off = n * 32 + cid32
        tl.store(mu_core_ptr + out_off, mu_core)
        tl.store(mu_ring_ptr + out_off, mu_ring)
        tl.store(rms_p_ptr + out_off, tl.math.sqrt(sum_sq * (1.0 / 49.0) + 1.0e-6))

    @triton.jit
    def _dense_pass1_ucoef_kernel(
        ro_ptr,
        cp_ptr,
        xy_bias_ptr,
        w_cm8_ptr,
        scale_stride_ptr,
        out_hid_ptr,
        out_neg_ptr,
        ro_sb,
        ro_sc,
        ro_sh,
        ro_sw,
        cp_sb,
        cp_sc,
        cp_sh,
        cp_sw,
        oh_sb,
        oh_sc,
        oh_sh,
        oh_sw,
        H,
        W,
        HW,
        stride_px,
        inv_w,
        inv_h,
        C_coef: tl.constexpr,
        C_dfl_off: tl.constexpr,
        HAS_NEG: tl.constexpr,
    ):
        pid_b = tl.program_id(0)
        pid_hw = tl.program_id(1)
        offs_hw = pid_hw * 32 + tl.arange(0, 32)
        mask_hw = offs_hw < HW

        y_idx = offs_hw // W
        x_idx = offs_hw % W

        ro_pix = pid_b * ro_sb + y_idx[None, :] * ro_sh + x_idx[None, :] * ro_sw
        cp_pix = pid_b * cp_sb + y_idx[None, :] * cp_sh + x_idx[None, :] * cp_sw
        oh_pix = pid_b * oh_sb + y_idx[None, :] * oh_sh + x_idx[None, :] * oh_sw

        k16 = tl.arange(0, 16)
        k16_f = k16.to(tl.float32)[:, None]

        dist0 = tl.zeros([32], dtype=tl.float32)
        dist1 = tl.zeros([32], dtype=tl.float32)
        dist2 = tl.zeros([32], dtype=tl.float32)
        dist3 = tl.zeros([32], dtype=tl.float32)

        for s in tl.static_range(0, 4):
            c_ro = C_dfl_off + s * 16 + k16[:, None]
            v = tl.load(ro_ptr + ro_pix + c_ro * ro_sc, mask=mask_hw[None, :], other=0.0).to(tl.float32)
            vmax = tl.max(v, axis=0, keep_dims=True)
            p = tl.exp(v - vmax)
            exp_bin = tl.sum(p * k16_f, axis=0) / tl.sum(p, axis=0)
            sc_s = tl.load(scale_stride_ptr + s).to(tl.float32)
            d_val = exp_bin * sc_s
            if s == 0:
                dist0 = d_val
            elif s == 1:
                dist1 = d_val
            elif s == 2:
                dist2 = d_val
            else:
                dist3 = d_val

        cx = (x_idx.to(tl.float32) + 0.5) * stride_px
        cy = (y_idx.to(tl.float32) + 0.5) * stride_px
        bx0 = cx - dist0
        by0 = cy - dist1
        bx2 = cx + dist2
        by2 = cy + dist3

        xc = (bx0 + bx2) * inv_w - 1.0
        yc = (by0 + by2) * inv_h - 1.0
        bw = tl.minimum(tl.maximum((bx2 - bx0) * inv_w, 1.0e-3), 2.0)
        bh = tl.minimum(tl.maximum((by2 - by0) * inv_h, 1.0e-3), 2.0)
        xc2 = xc * xc - (1.0 / 3.0)
        yc2 = yc * yc - (1.0 / 3.0)
        xcyc = xc * yc
        area = tl.math.sqrt(bw * bh)

        offs_c32 = tl.arange(0, 32)
        for c_blk in range(0, C_coef, 32):
            c_idx = c_blk + offs_c32
            mask_c = c_idx < C_coef
            mask_2d = mask_c[:, None] & mask_hw[None, :]

            w_base = w_cm8_ptr + c_idx * 8
            w0 = tl.load(w_base + 0, mask=mask_c, other=0.0).to(tl.float32)
            w1 = tl.load(w_base + 1, mask=mask_c, other=0.0).to(tl.float32)
            w2 = tl.load(w_base + 2, mask=mask_c, other=0.0).to(tl.float32)
            w3 = tl.load(w_base + 3, mask=mask_c, other=0.0).to(tl.float32)
            w4 = tl.load(w_base + 4, mask=mask_c, other=0.0).to(tl.float32)
            w5 = tl.load(w_base + 5, mask=mask_c, other=0.0).to(tl.float32)
            w6 = tl.load(w_base + 6, mask=mask_c, other=0.0).to(tl.float32)
            w7 = tl.load(w_base + 7, mask=mask_c, other=0.0).to(tl.float32)

            g_dot = (
                w0[:, None] * xc[None, :]
                + w1[:, None] * yc[None, :]
                + w2[:, None] * bw[None, :]
                + w3[:, None] * bh[None, :]
                + w4[:, None] * xc2[None, :]
                + w5[:, None] * yc2[None, :]
                + w6[:, None] * xcyc[None, :]
                + w7[:, None] * area[None, :]
            )
            cb = tl.load(ro_ptr + ro_pix + c_idx[:, None] * ro_sc, mask=mask_2d, other=0.0).to(tl.float32)
            cp_v = tl.load(cp_ptr + cp_pix + c_idx[:, None] * cp_sc, mask=mask_2d, other=0.0).to(tl.float32)
            xy_b = tl.load(xy_bias_ptr + c_idx[:, None] * HW + offs_hw[None, :], mask=mask_2d, other=0.0).to(tl.float32)

            u = cb + cp_v + xy_b + g_dot
            hid = u * tl.sigmoid(u)
            tl.store(out_hid_ptr + oh_pix + c_idx[:, None] * oh_sc, hid, mask=mask_2d)
            if HAS_NEG:
                nu = -u
                tl.store(out_neg_ptr + oh_pix + c_idx[:, None] * oh_sc, nu * tl.sigmoid(nu), mask=mask_2d)

    @triton.jit
    def _dense_pass2_decode_kernel(
        ro_ptr,
        cr_ptr,
        neg_ptr,
        scale4_ptr,
        out_boxes_ptr,
        out_logits_ptr,
        out_coefs_ptr,
        out_amax_ptr,
        ro_sb,
        ro_sc,
        ro_sh,
        ro_sw,
        cr_sb,
        cr_sc,
        cr_sh,
        cr_sw,
        ng_sb,
        ng_sc,
        ng_sh,
        ng_sw,
        H,
        W,
        HW,
        HW_tot,
        anch_off,
        stride_px,
        C_coef: tl.constexpr,
        C_cls: tl.constexpr,
        HAS_NEG: tl.constexpr,
    ):
        pid_b = tl.program_id(0)
        pid_hw = tl.program_id(1)
        offs_hw = pid_hw * 32 + tl.arange(0, 32)
        mask_hw = offs_hw < HW

        y_idx = offs_hw // W
        x_idx = offs_hw % W
        anch_idx = pid_b * HW_tot + anch_off + offs_hw

        ro_pix = pid_b * ro_sb + y_idx[None, :] * ro_sh + x_idx[None, :] * ro_sw
        cr_pix = pid_b * cr_sb + y_idx[None, :] * cr_sh + x_idx[None, :] * cr_sw
        offs_c32 = tl.arange(0, 32)

        # 1. Decode & transpose mask coefficients [32_c, 32_hw] -> [32_hw, 32_c]
        coef_c_hw = tl.load(cr_ptr + cr_pix + offs_c32[:, None] * cr_sc, mask=mask_hw[None, :], other=0.0).to(tl.float32)
        if HAS_NEG:
            ng_pix = pid_b * ng_sb + y_idx[None, :] * ng_sh + x_idx[None, :] * ng_sw
            coef_c_hw += tl.load(neg_ptr + ng_pix + offs_c32[:, None] * ng_sc, mask=mask_hw[None, :], other=0.0).to(tl.float32)
        coef_hw_c = tl.trans(coef_c_hw)
        tl.store(out_coefs_ptr + anch_idx[:, None] * 32 + offs_c32[None, :], coef_hw_c, mask=mask_hw[:, None])

        # 2. Decode & transpose class logits + compute L1-compact cls_amax in registers
        cls_max_acc = tl.full([32], -1.0e9, dtype=tl.float32)
        for c_blk in range(0, C_cls, 32):
            c_idx = c_blk + offs_c32
            mask_c = c_idx < C_cls
            mask_in = mask_c[:, None] & mask_hw[None, :]
            c0 = tl.load(ro_ptr + ro_pix + (C_coef + c_idx[:, None]) * ro_sc, mask=mask_in, other=0.0).to(tl.float32)
            cd = tl.load(cr_ptr + cr_pix + (32 + c_idx[:, None]) * cr_sc, mask=mask_in, other=0.0).to(tl.float32)
            cls_hw_c = tl.trans(c0 + cd)
            mask_out = mask_hw[:, None] & mask_c[None, :]
            tl.store(out_logits_ptr + anch_idx[:, None] * C_cls + c_idx[None, :], cls_hw_c, mask=mask_out)
            valid_cls = tl.where(mask_c[None, :], cls_hw_c, -1.0e9)
            cls_max_acc = tl.maximum(cls_max_acc, tl.max(valid_cls, axis=1))
        tl.store(out_amax_ptr + anch_idx, cls_max_acc, mask=mask_hw)

        # 3. Decode final DFL + tanh(box_refine) -> [32_hw, 4] boxes directly into out_boxes
        k16 = tl.arange(0, 16)
        k16_f = k16.to(tl.float32)[:, None]
        ro_dfl_off = C_coef + C_cls
        cr_dfl_off = 32 + C_cls
        cr_ref_off = 32 + C_cls + 64
        cr_pix_1d = pid_b * cr_sb + y_idx * cr_sh + x_idx * cr_sw

        dist0 = tl.zeros([32], dtype=tl.float32)
        dist1 = tl.zeros([32], dtype=tl.float32)
        dist2 = tl.zeros([32], dtype=tl.float32)
        dist3 = tl.zeros([32], dtype=tl.float32)

        for s in tl.static_range(0, 4):
            c_ro = ro_dfl_off + s * 16 + k16[:, None]
            c_cr = cr_dfl_off + s * 16 + k16[:, None]
            v0 = tl.load(ro_ptr + ro_pix + c_ro * ro_sc, mask=mask_hw[None, :], other=0.0).to(tl.float32)
            vd = tl.load(cr_ptr + cr_pix + c_cr * cr_sc, mask=mask_hw[None, :], other=0.0).to(tl.float32)
            v = v0 + vd
            vmax = tl.max(v, axis=0, keep_dims=True)
            p = tl.exp(v - vmax)
            exp_bin = tl.sum(p * k16_f, axis=0) / tl.sum(p, axis=0)
            sc_s = tl.load(scale4_ptr + s).to(tl.float32)
            ref_s = tl.load(cr_ptr + cr_pix_1d + (cr_ref_off + s) * cr_sc, mask=mask_hw, other=0.0).to(tl.float32)
            fine_s = 2.0 * tl.sigmoid(2.0 * ref_s) - 1.0
            d_px = (exp_bin * sc_s + fine_s) * stride_px
            if s == 0:
                dist0 = d_px
            elif s == 1:
                dist1 = d_px
            elif s == 2:
                dist2 = d_px
            else:
                dist3 = d_px

        cx = (x_idx.to(tl.float32) + 0.5) * stride_px
        cy = (y_idx.to(tl.float32) + 0.5) * stride_px
        box_base = out_boxes_ptr + anch_idx * 4
        tl.store(box_base + 0, cx - dist0, mask=mask_hw)
        tl.store(box_base + 1, cy - dist1, mask=mask_hw)
        tl.store(box_base + 2, cx + dist2, mask=mask_hw)
        tl.store(box_base + 3, cy + dist3, mask=mask_hw)

    # =========================================================================
    # Triton v3 Silicon-Zero Kernels (Context 2D-RoPE + Unified Refiner)
    # =========================================================================

    @triton.jit
    def _cpe_add_gn1_stats_kernel(
        x_ptr,
        cpe_ptr,
        y_ptr,
        stats_ptr,  # [B, 64] float32: [0..31] partial sum, [32..63] partial sum_sq
        N_elem,
        CHUNK: tl.constexpr,
        N_BLKS: tl.constexpr,
    ):
        pid_b = tl.program_id(0)
        pid_k = tl.program_id(1)
        base = pid_b * N_elem
        acc_sum = 0.0
        acc_sq = 0.0
        lane = tl.arange(0, CHUNK)
        base_off = pid_k * CHUNK
        step = N_BLKS * CHUNK
        while base_off < N_elem:
            offs = base_off + lane
            m = offs < N_elem
            xv = tl.load(x_ptr + base + offs, mask=m, other=0.0).to(tl.float32)
            cv = tl.load(cpe_ptr + base + offs, mask=m, other=0.0).to(tl.float32)
            yv = xv + cv
            tl.store(y_ptr + base + offs, yv, mask=m)
            yv_m = tl.where(m, yv, 0.0)
            acc_sum += tl.sum(yv_m, axis=0)
            acc_sq += tl.sum(yv_m * yv_m, axis=0)
            base_off += step
        tl.store(stats_ptr + pid_b * (2 * N_BLKS) + pid_k, acc_sum)
        tl.store(stats_ptr + pid_b * (2 * N_BLKS) + N_BLKS + pid_k, acc_sq)

    @triton.jit
    def _gn1_apply_kernel(
        y_ptr,
        stats_ptr,
        norm_ptr,
        N_elem,
        inv_n,
        eps,
        CHUNK: tl.constexpr,
        N_BLKS: tl.constexpr,
    ):
        pid_b = tl.program_id(0)
        pid_k = tl.program_id(1)
        k_idx = tl.arange(0, N_BLKS)
        s1 = tl.sum(tl.load(stats_ptr + pid_b * (2 * N_BLKS) + k_idx), axis=0)
        s2 = tl.sum(tl.load(stats_ptr + pid_b * (2 * N_BLKS) + N_BLKS + k_idx), axis=0)
        mean = s1 * inv_n
        var = tl.maximum(s2 * inv_n - mean * mean, 0.0)
        rstd = tl.math.rsqrt(var + eps)

        base = pid_b * N_elem
        lane = tl.arange(0, CHUNK)
        base_off = pid_k * CHUNK
        step = N_BLKS * CHUNK
        while base_off < N_elem:
            offs = base_off + lane
            m = offs < N_elem
            yv = tl.load(y_ptr + base + offs, mask=m, other=0.0).to(tl.float32)
            tl.store(norm_ptr + base + offs, (yv - mean) * rstd, mask=m)
            base_off += step

    @triton.jit
    def _qkv_2d_rope_pack_kernel(
        q_ptr,       # [B, D, H, W] if HAS_SEP_KV else [B, 3*D, H, W]
        kv_ptr,      # [B, 2*D, Hk, Wk] if HAS_SEP_KV else dummy
        sin_q_ptr,   # [HW, D_HALF]
        cos_q_ptr,   # [HW, D_HALF]
        sin_k_ptr,   # [HKWK, D_HALF]
        cos_k_ptr,   # [HKWK, D_HALF]
        q_out_ptr,   # [B, H_HEADS, HW, 2*D_HALF]
        k_out_ptr,   # [B, H_HEADS, HKWK, 2*D_HALF]
        v_out_ptr,   # [B, H_HEADS, HKWK, 2*D_HALF]
        q_sb, q_sc, q_sh, q_sw,
        kv_sb, kv_sc, kv_sh, kv_sw,
        W, HW, Wk, HKWK,
        H_HEADS: tl.constexpr,
        D_HALF: tl.constexpr,
        HAS_SEP_KV: tl.constexpr,
    ):
        pid_bh = tl.program_id(0)
        pid_hw = tl.program_id(1)
        b_idx = pid_bh // H_HEADS
        h_idx = pid_bh % H_HEADS
        HD: tl.constexpr = 2 * D_HALF
        D_TOT: tl.constexpr = H_HEADS * HD

        offs_hw = pid_hw * 32 + tl.arange(0, 32)
        m_hw = offs_hw < HW
        d_idx = tl.arange(0, D_HALF)

        yq = offs_hw // W
        xq = offs_hw % W
        q_pix = b_idx * q_sb + yq[:, None] * q_sh + xq[:, None] * q_sw
        c_q1 = h_idx * HD + d_idx[None, :]
        c_q2 = c_q1 + D_HALF

        q1 = tl.load(q_ptr + q_pix + c_q1 * q_sc, mask=m_hw[:, None], other=0.0).to(tl.float32)
        q2 = tl.load(q_ptr + q_pix + c_q2 * q_sc, mask=m_hw[:, None], other=0.0).to(tl.float32)
        sq = tl.load(sin_q_ptr + offs_hw[:, None] * D_HALF + d_idx[None, :], mask=m_hw[:, None], other=0.0).to(tl.float32)
        cq = tl.load(cos_q_ptr + offs_hw[:, None] * D_HALF + d_idx[None, :], mask=m_hw[:, None], other=0.0).to(tl.float32)

        q_out_base = q_out_ptr + pid_bh * (HW * HD) + offs_hw[:, None] * HD
        tl.store(q_out_base + d_idx[None, :], q1 * cq - q2 * sq, mask=m_hw[:, None])
        tl.store(q_out_base + D_HALF + d_idx[None, :], q2 * cq + q1 * sq, mask=m_hw[:, None])

        if pid_hw * 32 < HKWK:
            m_kv = offs_hw < HKWK
            kv_out_base = pid_bh * (HKWK * HD) + offs_hw[:, None] * HD
            if HAS_SEP_KV:
                yk = offs_hw // Wk
                xk = offs_hw % Wk
                kv_pix = b_idx * kv_sb + yk[:, None] * kv_sh + xk[:, None] * kv_sw
                k1 = tl.load(kv_ptr + kv_pix + c_q1 * kv_sc, mask=m_kv[:, None], other=0.0).to(tl.float32)
                k2 = tl.load(kv_ptr + kv_pix + c_q2 * kv_sc, mask=m_kv[:, None], other=0.0).to(tl.float32)
                v1 = tl.load(kv_ptr + kv_pix + (D_TOT + c_q1) * kv_sc, mask=m_kv[:, None], other=0.0)
                v2 = tl.load(kv_ptr + kv_pix + (D_TOT + c_q2) * kv_sc, mask=m_kv[:, None], other=0.0)
                sk = tl.load(sin_k_ptr + offs_hw[:, None] * D_HALF + d_idx[None, :], mask=m_kv[:, None], other=0.0).to(tl.float32)
                ck = tl.load(cos_k_ptr + offs_hw[:, None] * D_HALF + d_idx[None, :], mask=m_kv[:, None], other=0.0).to(tl.float32)
            else:
                k1 = tl.load(q_ptr + q_pix + (D_TOT + c_q1) * q_sc, mask=m_kv[:, None], other=0.0).to(tl.float32)
                k2 = tl.load(q_ptr + q_pix + (D_TOT + c_q2) * q_sc, mask=m_kv[:, None], other=0.0).to(tl.float32)
                v1 = tl.load(q_ptr + q_pix + (2 * D_TOT + c_q1) * q_sc, mask=m_kv[:, None], other=0.0)
                v2 = tl.load(q_ptr + q_pix + (2 * D_TOT + c_q2) * q_sc, mask=m_kv[:, None], other=0.0)
                sk = sq
                ck = cq
            tl.store(k_out_ptr + kv_out_base + d_idx[None, :], k1 * ck - k2 * sk, mask=m_kv[:, None])
            tl.store(k_out_ptr + kv_out_base + D_HALF + d_idx[None, :], k2 * ck + k1 * sk, mask=m_kv[:, None])
            tl.store(v_out_ptr + kv_out_base + d_idx[None, :], v1, mask=m_kv[:, None])
            tl.store(v_out_ptr + kv_out_base + D_HALF + d_idx[None, :], v2, mask=m_kv[:, None])

    @triton.jit
    def _vernier_gather_init_kernel(
        out_boxes_ptr,  # [B, HW_tot, 4] float32
        out_coefs_ptr,  # [B, HW_tot, 32] fp16/fp32
        idx0_ptr,
        idx1_ptr,
        idx2_ptr,
        cur_box_ptr,    # [3, B, K_max, 4] float32
        sel_coef_ptr,   # [3, B, K_max, 32] float32
        HW_tot,
        off0, off1, off2,
        B: tl.constexpr,
        K_max: tl.constexpr,
        K0: tl.constexpr,
        K1: tl.constexpr,
        K2: tl.constexpr,
        HAS_IDX0: tl.constexpr,
        HAS_IDX1: tl.constexpr,
        HAS_IDX2: tl.constexpr,
    ):
        pid = tl.program_id(0)
        k = pid % K_max
        bk = pid % (B * K_max)
        b_idx = bk // K_max
        l = pid // (B * K_max)
        cid32 = tl.arange(0, 32)

        if l == 0:
            k_src = tl.where(k < K0, k, 0)
            anch_local = tl.load(idx0_ptr + b_idx * K0 + k_src).to(tl.int32) if HAS_IDX0 else k_src
            anch = off0 + anch_local
        elif l == 1:
            k_src = tl.where(k < K1, k, 0)
            anch_local = tl.load(idx1_ptr + b_idx * K1 + k_src).to(tl.int32) if HAS_IDX1 else k_src
            anch = off1 + anch_local
        else:
            k_src = tl.where(k < K2, k, 0)
            anch_local = tl.load(idx2_ptr + b_idx * K2 + k_src).to(tl.int32) if HAS_IDX2 else k_src
            anch = off2 + anch_local

        src_row = b_idx * HW_tot + anch
        m4 = cid32 < 4
        bv = tl.load(out_boxes_ptr + src_row * 4 + cid32, mask=m4, other=0.0).to(tl.float32)
        tl.store(cur_box_ptr + pid * 4 + cid32, bv, mask=m4)
        cv = tl.load(out_coefs_ptr + src_row * 32 + cid32).to(tl.float32)
        tl.store(sel_coef_ptr + pid * 32 + cid32, cv)

    @triton.jit
    def _vernier_caliper_v3_kernel(
        pv_ptr,         # [B, Hp, Wp, 56] if FUSED_PV56 else [B, Hp, Wp, 32]
        vis_ptr,        # [B, Hp, Wp, 24] if not FUSED_PV56 else dummy
        boxes_ptr,      # [3, B, K, 4] float32
        coefs_ptr,      # [3, B, K, 32] float32
        out_efeat_ptr,  # [3, B * K * 4, 100] fp16/fp32
        B: tl.constexpr,
        K: tl.constexpr,
        Hp: tl.constexpr,
        Wp: tl.constexpr,
        scale_x,
        scale_y,
        pass_scale,
        FUSED_PV56: tl.constexpr,
    ):
        pid = tl.program_id(0)
        e = pid % 4
        bk = (pid // 4) % (B * K)
        l = pid // (4 * B * K)
        b_idx = bk // K

        cand_idx = l * (B * K) + bk
        box_base = boxes_ptr + cand_idx * 4
        x1 = tl.load(box_base + 0).to(tl.float32)
        y1 = tl.load(box_base + 1).to(tl.float32)
        x2 = tl.load(box_base + 2).to(tl.float32)
        y2 = tl.load(box_base + 3).to(tl.float32)

        bw = tl.maximum(x2 - x1, 2.0)
        bh = tl.maximum(y2 - y1, 2.0)
        sx = tl.minimum(tl.maximum(0.045 * bw, 2.5), 9.0) * pass_scale
        sy = tl.minimum(tl.maximum(0.045 * bh, 2.5), 9.0) * pass_scale

        cid32 = tl.arange(0, 32)
        cid8 = tl.arange(0, 8)
        coef_vec = tl.load(coefs_ptr + cand_idx * 32 + cid32).to(tl.float32)

        P_STRIDE: tl.constexpr = 56 if FUSED_PV56 else 32
        p_batch_base = pv_ptr + b_idx * (Hp * Wp * P_STRIDE)
        if FUSED_PV56:
            v_batch_base = p_batch_base + 32 + l * 8
        else:
            v_batch_base = vis_ptr + b_idx * (Hp * Wp * 24) + l * 8
        V_STRIDE: tl.constexpr = 56 if FUSED_PV56 else 24

        out_base = out_efeat_ptr + (l * (B * K * 4) + bk * 4 + e) * 100

        for n_i in tl.static_range(0, 5):
            nu_val = float(n_i - 2)
            max_m0 = -1.0e9
            max_m1 = -1.0e9
            sum_m0 = 0.0
            sum_m1 = 0.0
            max_v = tl.full([8], -1.0e9, dtype=tl.float32)
            sum_v = tl.zeros([8], dtype=tl.float32)

            for t_i in tl.static_range(0, 3):
                tau_val = 0.25 * float(t_i + 1)
                if e == 0:
                    px = x1 - nu_val * sx
                    py = y1 + tau_val * bh
                elif e == 1:
                    px = x1 + tau_val * bw
                    py = y1 - nu_val * sy
                elif e == 2:
                    px = x2 + nu_val * sx
                    py = y1 + tau_val * bh
                else:
                    px = x1 + tau_val * bw
                    py = y2 + nu_val * sy

                u = tl.minimum(tl.maximum(px * scale_x - 0.5, 0.0), float(Wp - 1))
                v = tl.minimum(tl.maximum(py * scale_y - 0.5, 0.0), float(Hp - 1))
                x0 = tl.math.floor(u).to(tl.int32)
                y0 = tl.math.floor(v).to(tl.int32)
                x1_i = tl.minimum(x0 + 1, Wp - 1)
                y1_i = tl.minimum(y0 + 1, Hp - 1)
                wx = u - x0.to(tl.float32)
                wy = v - y0.to(tl.float32)

                w00 = (1.0 - wx) * (1.0 - wy)
                w01 = wx * (1.0 - wy)
                w10 = (1.0 - wx) * wy
                w11 = wx * wy

                idx00 = y0 * Wp + x0
                idx01 = y0 * Wp + x1_i
                idx10 = y1_i * Wp + x0
                idx11 = y1_i * Wp + x1_i

                p00 = tl.load(p_batch_base + idx00 * P_STRIDE + cid32).to(tl.float32)
                p01 = tl.load(p_batch_base + idx01 * P_STRIDE + cid32).to(tl.float32)
                p10 = tl.load(p_batch_base + idx10 * P_STRIDE + cid32).to(tl.float32)
                p11 = tl.load(p_batch_base + idx11 * P_STRIDE + cid32).to(tl.float32)
                sp_vec = w00 * p00 + w01 * p01 + w10 * p10 + w11 * p11

                m_logit = tl.sum(sp_vec * coef_vec, axis=0)
                m0 = tl.sigmoid(m_logit)
                m1 = 2.0 * tl.sigmoid(0.5 * m_logit) - 1.0

                v00 = tl.load(v_batch_base + idx00 * V_STRIDE + cid8).to(tl.float32)
                v01 = tl.load(v_batch_base + idx01 * V_STRIDE + cid8).to(tl.float32)
                v10 = tl.load(v_batch_base + idx10 * V_STRIDE + cid8).to(tl.float32)
                v11 = tl.load(v_batch_base + idx11 * V_STRIDE + cid8).to(tl.float32)
                vis_vec = w00 * v00 + w01 * v01 + w10 * v10 + w11 * v11

                max_m0 = tl.maximum(max_m0, m0)
                max_m1 = tl.maximum(max_m1, m1)
                sum_m0 += m0
                sum_m1 += m1
                max_v = tl.maximum(max_v, vis_vec)
                sum_v += vis_vec

            nu_off = out_base + n_i * 20
            tl.store(nu_off + 0, max_m0)
            tl.store(nu_off + 1, max_m1)
            tl.store(nu_off + 2 + cid8, max_v)
            tl.store(nu_off + 10, sum_m0 * (1.0 / 3.0))
            tl.store(nu_off + 11, sum_m1 * (1.0 / 3.0))
            tl.store(nu_off + 12 + cid8, sum_v * (1.0 / 3.0))

    @triton.jit
    def _vernier_geo5_meta_cat_kernel(
        e_enc_ptr,     # [3, B * K, E_DIM]
        boxes_ptr,     # [3, B, K, 4] float32
        ro0_ptr, ro1_ptr, ro2_ptr,
        ro0_sb, ro0_sc, ro0_sh, ro0_sw,
        ro1_sb, ro1_sc, ro1_sh, ro1_sw,
        ro2_sb, ro2_sc, ro2_sh, ro2_sw,
        joint_out_ptr, # [3, B * K, E_DIM + 63]
        pass_f,
        B: tl.constexpr,
        K: tl.constexpr,
        H0: tl.constexpr,
        W0: tl.constexpr,
        H1: tl.constexpr,
        W1: tl.constexpr,
        H2: tl.constexpr,
        W2: tl.constexpr,
        E_DIM: tl.constexpr,
        C_GEO_OFF: tl.constexpr,
    ):
        pid = tl.program_id(0)
        bk = pid % (B * K)
        l = pid // (B * K)
        b_idx = bk // K

        J_DIM: tl.constexpr = E_DIM + 63
        e_base = e_enc_ptr + pid * E_DIM
        j_base = joint_out_ptr + pid * J_DIM

        cid32 = tl.arange(0, 32)
        for off in tl.static_range(0, E_DIM, 32):
            idx = off + cid32
            m = idx < E_DIM
            v = tl.load(e_base + idx, mask=m, other=0.0)
            tl.store(j_base + idx, v, mask=m)

        box_base = boxes_ptr + pid * 4
        x1 = tl.load(box_base + 0).to(tl.float32)
        y1 = tl.load(box_base + 1).to(tl.float32)
        x2 = tl.load(box_base + 2).to(tl.float32)
        y2 = tl.load(box_base + 3).to(tl.float32)
        bw = tl.maximum(x2 - x1, 2.0)
        bh = tl.maximum(y2 - y1, 2.0)
        xc = 0.5 * (x1 + x2)
        yc = 0.5 * (y1 + y2)

        if l == 0:
            ro_p = ro0_ptr
            sb, sc, sh, sw = ro0_sb, ro0_sc, ro0_sh, ro0_sw
            Hl = H0
            Wl = W0
            max_w = float(W0 - 1)
            max_h = float(H0 - 1)
            stride_f = 8.0
            inv_s = 0.125
        elif l == 1:
            ro_p = ro1_ptr
            sb, sc, sh, sw = ro1_sb, ro1_sc, ro1_sh, ro1_sw
            Hl = H1
            Wl = W1
            max_w = float(W1 - 1)
            max_h = float(H1 - 1)
            stride_f = 16.0
            inv_s = 0.0625
        else:
            ro_p = ro2_ptr
            sb, sc, sh, sw = ro2_sb, ro2_sc, ro2_sh, ro2_sw
            Hl = H2
            Wl = W2
            max_w = float(W2 - 1)
            max_h = float(H2 - 1)
            stride_f = 32.0
            inv_s = 0.03125

        cid16 = tl.arange(0, 16)
        m12 = cid16 < 12
        c_offs = (C_GEO_OFF + cid16) * sc
        b_base_off = b_idx * sb

        for tap in tl.static_range(0, 5):
            if tap == 0:
                px, py = xc, yc
            elif tap == 1:
                px, py = x1, yc
            elif tap == 2:
                px, py = xc, y1
            elif tap == 3:
                px, py = x2, yc
            else:
                px, py = xc, y2

            u = tl.minimum(tl.maximum(px * inv_s - 0.5, 0.0), max_w)
            v = tl.minimum(tl.maximum(py * inv_s - 0.5, 0.0), max_h)
            x0 = tl.math.floor(u).to(tl.int32)
            y0 = tl.math.floor(v).to(tl.int32)
            x1_i = tl.minimum(x0 + 1, Wl - 1)
            y1_i = tl.minimum(y0 + 1, Hl - 1)
            wx = u - x0.to(tl.float32)
            wy = v - y0.to(tl.float32)

            p00 = tl.load(ro_p + b_base_off + y0 * sh + x0 * sw + c_offs, mask=m12, other=0.0).to(tl.float32)
            p01 = tl.load(ro_p + b_base_off + y0 * sh + x1_i * sw + c_offs, mask=m12, other=0.0).to(tl.float32)
            p10 = tl.load(ro_p + b_base_off + y1_i * sh + x0 * sw + c_offs, mask=m12, other=0.0).to(tl.float32)
            p11 = tl.load(ro_p + b_base_off + y1_i * sh + x1_i * sw + c_offs, mask=m12, other=0.0).to(tl.float32)

            gv = (1.0 - wx) * (1.0 - wy) * p00 + wx * (1.0 - wy) * p01 + (1.0 - wx) * wy * p10 + wx * wy * p11
            tl.store(j_base + E_DIM + tap * 12 + cid16, gv, mask=m12)

        tl.store(j_base + E_DIM + 60, tl.math.log(bw / stride_f))
        tl.store(j_base + E_DIM + 61, tl.math.log(bh / stride_f))
        tl.store(j_base + E_DIM + 62, pass_f)

    @triton.jit
    def _vernier_vdfl_step_kernel(
        vdfl_ptr,      # [3, B * K, 4 * BINS]
        dfl_grid_ptr,  # [BINS] float32/fp16
        boxes_ptr,     # [3, B, K, 4] float32 (in-place update)
        pass_scale,
        BINS: tl.constexpr,
        BINS_PAD: tl.constexpr,
    ):
        pid = tl.program_id(0)
        box_base = boxes_ptr + pid * 4
        x1 = tl.load(box_base + 0).to(tl.float32)
        y1 = tl.load(box_base + 1).to(tl.float32)
        x2 = tl.load(box_base + 2).to(tl.float32)
        y2 = tl.load(box_base + 3).to(tl.float32)

        bw = tl.maximum(x2 - x1, 2.0)
        bh = tl.maximum(y2 - y1, 2.0)
        sx = tl.minimum(tl.maximum(0.045 * bw, 2.5), 9.0) * pass_scale
        sy = tl.minimum(tl.maximum(0.045 * bh, 2.5), 9.0) * pass_scale

        j = tl.arange(0, BINS_PAD)
        mj = j < BINS
        grid_v = tl.load(dfl_grid_ptr + j, mask=mj, other=0.0).to(tl.float32)
        v_base = vdfl_ptr + pid * (4 * BINS)

        d0 = 0.0
        d1 = 0.0
        d2 = 0.0
        d3 = 0.0
        for s in tl.static_range(0, 4):
            logits = tl.load(v_base + s * BINS + j, mask=mj, other=-1.0e9).to(tl.float32)
            lmax = tl.max(logits, axis=0)
            p = tl.where(mj, tl.exp(logits - lmax), 0.0)
            enu = tl.sum(p * grid_v, axis=0) / tl.sum(p, axis=0)
            if s == 0:
                d0 = enu * sx
            elif s == 1:
                d1 = enu * sy
            elif s == 2:
                d2 = enu * sx
            else:
                d3 = enu * sy

        tl.store(box_base + 0, x1 - d0)
        tl.store(box_base + 1, y1 - d1)
        tl.store(box_base + 2, x2 + d2)
        tl.store(box_base + 3, y2 + d3)

    @triton.jit
    def _vernier_commit_scatter_kernel(
        cur_box_ptr,     # [3, B, K_max, 4] float32
        aux_ptr,         # [3, B, K_max, 33] fp16/fp32
        idx0_ptr, idx1_ptr, idx2_ptr,
        out_boxes_ptr,   # [B, HW_tot, 4] float32
        out_logits_ptr,  # [B, HW_tot, C_cls] fp16/fp32
        out_coefs_ptr,   # [B, HW_tot, 32] fp16/fp32
        out_amax_ptr,    # [B, HW_tot] fp16/fp32
        HW_tot,
        off0, off1, off2,
        B: tl.constexpr,
        K_max: tl.constexpr,
        K0: tl.constexpr,
        K1: tl.constexpr,
        K2: tl.constexpr,
        C_cls: tl.constexpr,
        SIGN_SPLIT: tl.constexpr,
        HAS_IDX0: tl.constexpr,
        HAS_IDX1: tl.constexpr,
        HAS_IDX2: tl.constexpr,
        UPDATE_AMAX: tl.constexpr,
    ):
        pid = tl.program_id(0)
        k = pid % K_max
        bk = pid % (B * K_max)
        b_idx = bk // K_max
        l = pid // (B * K_max)

        if l == 0:
            if k >= K0:
                return
            anch_local = tl.load(idx0_ptr + b_idx * K0 + k).to(tl.int32) if HAS_IDX0 else k
            anch = off0 + anch_local
        elif l == 1:
            if k >= K1:
                return
            anch_local = tl.load(idx1_ptr + b_idx * K1 + k).to(tl.int32) if HAS_IDX1 else k
            anch = off1 + anch_local
        else:
            if k >= K2:
                return
            anch_local = tl.load(idx2_ptr + b_idx * K2 + k).to(tl.int32) if HAS_IDX2 else k
            anch = off2 + anch_local

        dst_row = b_idx * HW_tot + anch
        cid32 = tl.arange(0, 32)
        m4 = cid32 < 4

        bv = tl.load(cur_box_ptr + pid * 4 + cid32, mask=m4, other=0.0).to(tl.float32)
        tl.store(out_boxes_ptr + dst_row * 4 + cid32, bv, mask=m4)

        aux_base = aux_ptr + pid * 33
        d_cls = tl.load(aux_base + 0).to(tl.float32)
        d_coef = tl.load(aux_base + 1 + cid32).to(tl.float32)
        old_cf = tl.load(out_coefs_ptr + dst_row * 32 + cid32).to(tl.float32)
        tl.store(out_coefs_ptr + dst_row * 32 + cid32, old_cf + d_coef)

        d_neg = tl.minimum(d_cls, 0.0)
        d_pos = tl.maximum(d_cls, 0.0)
        cls_max_acc = -1.0e9
        cls_row_ptr = out_logits_ptr + dst_row * C_cls
        for c_blk in tl.static_range(0, C_cls, 32):
            c_idx = c_blk + cid32
            mc = c_idx < C_cls
            c_old = tl.load(cls_row_ptr + c_idx, mask=mc, other=-1.0e9).to(tl.float32)
            if SIGN_SPLIT:
                fg_gate = tl.sigmoid(2.0 * (c_old + 2.2))
                c_new = c_old + d_neg + fg_gate * d_pos
            else:
                c_new = c_old + d_cls
            tl.store(cls_row_ptr + c_idx, c_new, mask=mc)
            if UPDATE_AMAX:
                cls_max_acc = tl.maximum(cls_max_acc, tl.max(tl.where(mc, c_new, -1.0e9), axis=0))

        if UPDATE_AMAX:
            tl.store(out_amax_ptr + dst_row, cls_max_acc)

    @triton.jit
    def _solver_gather_sample_stats_v3_kernel(
        pv_ptr,          # [B, Hp, Wp, 56] if FUSED_PV56 else [B, Hp, Wp, 32]
        out_boxes_ptr,   # [B, HW_tot, 4] float32
        out_coefs_ptr,   # [B, HW_tot, 32] fp16/fp32
        idx0_ptr, idx1_ptr, idx2_ptr,
        w_sp_pad_ptr,    # [49, 32] float32 (padded from w_sp.T [49, C_HID])
        b0_ptr,          # [C_HID] float32
        w_rms_ptr,       # [C_HID] float32
        cur_coef_ptr,    # [N_tot, 32] act_dtype
        sp_t_ptr,        # [N_tot, 49, 32] act_dtype (100% coalesced!)
        base_chan_t_ptr, # [N_tot, C_HID, 32] act_dtype (fused in registers!)
        mu_core_ptr,     # [N_tot, 32] float32
        mu_ring_ptr,     # [N_tot, 32] float32
        rms_p_ptr,       # [N_tot, 32] float32
        geom_lvl_ptr,    # [N_tot, 7] float32: [log(bw/s), log(bh/s), bw/W, bh/H, oh0, oh1, oh2]
        HW_tot,
        off0, off1, off2,
        K0: tl.constexpr,
        K1: tl.constexpr,
        K2: tl.constexpr,
        Hp: tl.constexpr,
        Wp: tl.constexpr,
        C_HID: tl.constexpr,
        scale_x,
        scale_y,
        inv_img_w,
        inv_img_h,
        pad_frac: tl.constexpr,
        HAS_IDX0: tl.constexpr,
        HAS_IDX1: tl.constexpr,
        HAS_IDX2: tl.constexpr,
        FUSED_PV56: tl.constexpr,
    ):
        n = tl.program_id(0)
        K_tot: tl.constexpr = K0 + K1 + K2
        b_idx = n // K_tot
        k_in_b = n % K_tot
        cid32 = tl.arange(0, 32)
        hid = tl.arange(0, 32)
        mh = hid < C_HID

        if k_in_b < K0:
            k_loc = k_in_b
            anch_loc = tl.load(idx0_ptr + b_idx * K0 + k_loc).to(tl.int32) if HAS_IDX0 else k_loc
            anch = off0 + anch_loc
            stride_f = 8.0
            oh0, oh1, oh2 = 1.0, 0.0, 0.0
        elif k_in_b < K0 + K1:
            k_loc = k_in_b - K0
            anch_loc = tl.load(idx1_ptr + b_idx * K1 + k_loc).to(tl.int32) if HAS_IDX1 else k_loc
            anch = off1 + anch_loc
            stride_f = 16.0
            oh0, oh1, oh2 = 0.0, 1.0, 0.0
        else:
            k_loc = k_in_b - (K0 + K1)
            anch_loc = tl.load(idx2_ptr + b_idx * K2 + k_loc).to(tl.int32) if HAS_IDX2 else k_loc
            anch = off2 + anch_loc
            stride_f = 32.0
            oh0, oh1, oh2 = 0.0, 0.0, 1.0

        src_row = b_idx * HW_tot + anch
        box_base = out_boxes_ptr + src_row * 4
        x1 = tl.load(box_base + 0).to(tl.float32)
        y1 = tl.load(box_base + 1).to(tl.float32)
        x2 = tl.load(box_base + 2).to(tl.float32)
        y2 = tl.load(box_base + 3).to(tl.float32)
        bw = tl.maximum(x2 - x1, 2.0)
        bh = tl.maximum(y2 - y1, 2.0)

        cf_v = tl.load(out_coefs_ptr + src_row * 32 + cid32)
        tl.store(cur_coef_ptr + n * 32 + cid32, cf_v)

        P_STRIDE: tl.constexpr = 56 if FUSED_PV56 else 32
        p_batch_base = pv_ptr + b_idx * (Hp * Wp * P_STRIDE)
        sp_box_base = sp_t_ptr + n * (49 * 32)

        mu_core = tl.zeros([32], dtype=tl.float32)
        mu_ring = tl.zeros([32], dtype=tl.float32)
        sum_sq = tl.zeros([32], dtype=tl.float32)
        acc_base = tl.zeros([32, 32], dtype=tl.float32)
        step_uv = (1.0 + 2.0 * pad_frac) / 6.0

        for row in tl.static_range(0, 7):
            gv = -pad_frac + float(row) * step_uv
            for col in tl.static_range(0, 7):
                t = row * 7 + col
                gu = -pad_frac + float(col) * step_uv
                px = x1 + gu * bw
                py = y1 + gv * bh
                u = tl.minimum(tl.maximum(px * scale_x - 0.5, 0.0), float(Wp - 1))
                v = tl.minimum(tl.maximum(py * scale_y - 0.5, 0.0), float(Hp - 1))

                x0 = tl.math.floor(u).to(tl.int32)
                y0 = tl.math.floor(v).to(tl.int32)
                x1_i = tl.minimum(x0 + 1, Wp - 1)
                y1_i = tl.minimum(y0 + 1, Hp - 1)
                wx = u - x0.to(tl.float32)
                wy = v - y0.to(tl.float32)

                w00 = (1.0 - wx) * (1.0 - wy)
                w01 = wx * (1.0 - wy)
                w10 = (1.0 - wx) * wy
                w11 = wx * wy

                p00 = tl.load(p_batch_base + (y0 * Wp + x0) * P_STRIDE + cid32).to(tl.float32)
                p01 = tl.load(p_batch_base + (y0 * Wp + x1_i) * P_STRIDE + cid32).to(tl.float32)
                p10 = tl.load(p_batch_base + (y1_i * Wp + x0) * P_STRIDE + cid32).to(tl.float32)
                p11 = tl.load(p_batch_base + (y1_i * Wp + x1_i) * P_STRIDE + cid32).to(tl.float32)
                sp_val = w00 * p00 + w01 * p01 + w10 * p10 + w11 * p11

                # 100% coalesced 32-lane contiguous store!
                tl.store(sp_box_base + t * 32 + cid32, sp_val)

                w_sp_col = tl.load(w_sp_pad_ptr + t * 32 + hid).to(tl.float32)
                acc_base += w_sp_col[:, None] * sp_val[None, :]

                sum_sq += sp_val * sp_val
                if row == 0 or row == 6 or col == 0 or col == 6:
                    mu_ring += sp_val * (1.0 / 24.0)
                else:
                    mu_core += sp_val * (1.0 / 25.0)

        rms_v = tl.math.sqrt(sum_sq * (1.0 / 49.0) + 1.0e-6)
        b0 = tl.load(b0_ptr + hid, mask=mh, other=0.0).to(tl.float32)
        w_rms = tl.load(w_rms_ptr + hid, mask=mh, other=0.0).to(tl.float32)
        bc_out = acc_base + b0[:, None] + rms_v[None, :] * w_rms[:, None]
        tl.store(
            base_chan_t_ptr + n * (C_HID * 32) + hid[:, None] * 32 + cid32[None, :],
            bc_out,
            mask=mh[:, None],
        )

        out_off = n * 32 + cid32
        tl.store(mu_core_ptr + out_off, mu_core)
        tl.store(mu_ring_ptr + out_off, mu_ring)
        tl.store(rms_p_ptr + out_off, rms_v)

        gm_base = geom_lvl_ptr + n * 7
        tl.store(gm_base + 0, tl.math.log(bw / stride_f))
        tl.store(gm_base + 1, tl.math.log(bh / stride_f))
        tl.store(gm_base + 2, bw * inv_img_w)
        tl.store(gm_base + 3, bh * inv_img_h)
        tl.store(gm_base + 4, oh0)
        tl.store(gm_base + 5, oh1)
        tl.store(gm_base + 6, oh2)

    @triton.jit
    def _solver_fused_pass_front_kernel(
        cur_coef_ptr,     # [N_tot, 32]
        sp_t_ptr,         # [N_tot, 49, 32]
        base_chan_t_ptr,  # [N_tot, C_HID, 32] (already includes b0 + rms * w_rms)
        mu_core_ptr,      # [N_tot, 32]
        mu_ring_ptr,      # [N_tot, 32]
        geom_lvl_ptr,     # [N_tot, 7]
        w_spm_pad_ptr,    # [49, 32] float32 (padded from [49, C_HID])
        w_c_ptr,          # [C_HID]
        ln_w_ptr,         # [C_HID]
        ln_b_ptr,         # [C_HID]
        w_out_ptr,        # [2, C_HID]
        b_out_ptr,        # [2]
        dc_equiv_ptr,     # [N_tot, 32]
        g_bleed_ptr,      # [N_tot, 32] float32
        g_fg_ptr,         # [N_tot, 32] float32
        cross_in_ptr,     # [N_tot, 203] act_dtype
        pass_f,
        C_HID: tl.constexpr,
        eps: tl.constexpr,
    ):
        n = tl.program_id(0)
        cid = tl.arange(0, 32)
        hid = tl.arange(0, 32)
        mh = hid < C_HID

        c_val = tl.load(cur_coef_ptr + n * 32 + cid).to(tl.float32)
        sp_box = sp_t_ptr + n * (49 * 32)

        g_bleed = tl.zeros([32], dtype=tl.float32)
        g_fg_num = tl.zeros([32], dtype=tl.float32)
        m_ring_mean = 0.0
        m_core_mean = 0.0
        m_ring_max = -1.0e9
        acc_spm = tl.zeros([32, 32], dtype=tl.float32)

        for row in tl.static_range(0, 7):
            for col in tl.static_range(0, 7):
                t = row * 7 + col
                sp_val = tl.load(sp_box + t * 32 + cid).to(tl.float32)
                z_t = tl.sum(sp_val * c_val, axis=0)
                m_t = tl.sigmoid(z_t)
                spm_v = sp_val * m_t

                if row == 0 or row == 6 or col == 0 or col == 6:
                    mw = m_t * (1.0 / 24.0)
                    g_bleed += sp_val * mw
                    m_ring_mean += mw
                    m_ring_max = tl.maximum(m_ring_max, m_t)
                else:
                    mw = m_t * (1.0 / 25.0)
                    g_fg_num += sp_val * mw
                    m_core_mean += mw

                w_col = tl.load(w_spm_pad_ptr + t * 32 + hid).to(tl.float32)
                acc_spm += w_col[:, None] * spm_v[None, :]

        g_fg = g_fg_num / tl.maximum(m_core_mean, 1.0e-4)

        bc = tl.load(base_chan_t_ptr + n * (C_HID * 32) + hid[:, None] * 32 + cid[None, :], mask=mh[:, None], other=0.0).to(tl.float32)
        w_c = tl.load(w_c_ptr + hid, mask=mh, other=0.0).to(tl.float32)

        h_2d = bc + acc_spm + c_val[None, :] * w_c[:, None]
        inv_h: tl.constexpr = 1.0 / float(C_HID)
        mean_c = tl.sum(tl.where(mh[:, None], h_2d, 0.0), axis=0) * inv_h
        diff_c = tl.where(mh[:, None], h_2d - mean_c[None, :], 0.0)
        var_c = tl.sum(diff_c * diff_c, axis=0) * inv_h
        rstd_c = tl.math.rsqrt(var_c + eps)

        ln_w = tl.load(ln_w_ptr + hid, mask=mh, other=0.0).to(tl.float32)
        ln_b = tl.load(ln_b_ptr + hid, mask=mh, other=0.0).to(tl.float32)
        normed = diff_c * rstd_c[None, :] * ln_w[:, None] + ln_b[:, None]
        act = tl.where(mh[:, None], normed * tl.sigmoid(normed), 0.0)

        w0 = tl.load(w_out_ptr + 0 * C_HID + hid, mask=mh, other=0.0).to(tl.float32)
        w1 = tl.load(w_out_ptr + 1 * C_HID + hid, mask=mh, other=0.0).to(tl.float32)
        b_o0 = tl.load(b_out_ptr + 0).to(tl.float32)
        b_o1 = tl.load(b_out_ptr + 1).to(tl.float32)

        dc_eq = tl.sum(act * w0[:, None], axis=0) + b_o0
        ctx_c = tl.sum(act * w1[:, None], axis=0) + b_o1

        tl.store(dc_equiv_ptr + n * 32 + cid, dc_eq)
        tl.store(g_bleed_ptr + n * 32 + cid, g_bleed)
        tl.store(g_fg_ptr + n * 32 + cid, g_fg)

        mu_c = tl.load(mu_core_ptr + n * 32 + cid).to(tl.float32)
        mu_r = tl.load(mu_ring_ptr + n * 32 + cid).to(tl.float32)

        ci_base = cross_in_ptr + n * 203
        tl.store(ci_base + 0 + cid, c_val)
        tl.store(ci_base + 32 + cid, mu_c)
        tl.store(ci_base + 64 + cid, mu_r)
        tl.store(ci_base + 96 + cid, g_bleed)
        tl.store(ci_base + 128 + cid, g_fg)
        tl.store(ci_base + 160 + cid, ctx_c)

        m7 = cid < 7
        gm = tl.load(geom_lvl_ptr + n * 7 + cid, mask=m7, other=0.0).to(tl.float32)
        tl.store(ci_base + 192 + cid, gm, mask=m7)
        tl.store(ci_base + 199, m_core_mean)
        tl.store(ci_base + 200, m_ring_mean)
        tl.store(ci_base + 201, m_ring_max)
        tl.store(ci_base + 202, pass_f)

    @triton.jit
    def _ln_silu_1d_kernel(
        x_ptr,
        w_ptr,
        b_ptr,
        y_ptr,
        N_rows,
        H_DIM: tl.constexpr,
        H_PAD: tl.constexpr,
        eps: tl.constexpr,
    ):
        row = tl.program_id(0)
        if row >= N_rows:
            return
        offs = tl.arange(0, H_PAD)
        m = offs < H_DIM
        xv = tl.load(x_ptr + row * H_DIM + offs, mask=m, other=0.0).to(tl.float32)
        inv_h: tl.constexpr = 1.0 / float(H_DIM)
        mean = tl.sum(xv, axis=0) * inv_h
        diff = tl.where(m, xv - mean, 0.0)
        var = tl.sum(diff * diff, axis=0) * inv_h
        rstd = tl.math.rsqrt(var + eps)
        wv = tl.load(w_ptr + offs, mask=m, other=0.0).to(tl.float32)
        bv = tl.load(b_ptr + offs, mask=m, other=0.0).to(tl.float32)
        nv = diff * rstd * wv + bv
        tl.store(y_ptr + row * H_DIM + offs, nv * tl.sigmoid(nv), mask=m)

    @triton.jit
    def _solver_fused_gs_step_kernel(
        cur_coef_ptr,   # [N_tot, 32] in-place update
        dc_equiv_ptr,   # [N_tot, 32]
        dc_cross_ptr,   # [N_tot, DC_STRIDE] (32 on pass 0, 33 on pass 1)
        g_bleed_ptr,    # [N_tot, 32] float32
        g_fg_ptr,       # [N_tot, 32] float32
        rms_p_ptr,      # [N_tot, 32] float32
        sp_t_ptr,       # [N_tot, 49, 32]
        gs_scale_ptr,   # [passes]
        pass_idx: tl.constexpr,
        DC_STRIDE: tl.constexpr,
        HAS_GS: tl.constexpr,
    ):
        n = tl.program_id(0)
        cid = tl.arange(0, 32)
        c_cur = tl.load(cur_coef_ptr + n * 32 + cid).to(tl.float32)
        dc_eq = tl.load(dc_equiv_ptr + n * 32 + cid).to(tl.float32)
        dc_cr = tl.load(dc_cross_ptr + n * DC_STRIDE + cid).to(tl.float32)
        dc_tot = dc_eq + dc_cr

        if HAS_GS:
            gb = tl.load(g_bleed_ptr + n * 32 + cid).to(tl.float32)
            gf = tl.load(g_fg_ptr + n * 32 + cid).to(tl.float32)
            fg_norm_sq = tl.sum(gf * gf, axis=0) + 1.0e-5
            proj_coef = tl.sum(gb * gf, axis=0) / fg_norm_sq
            d_perp = gb - proj_coef * gf
            d_norm = tl.math.sqrt(tl.sum(d_perp * d_perp, axis=0))
            d_hat = d_perp / (d_norm + 1.0e-6)

            sp_box = sp_t_ptr + n * (49 * 32)
            ring_sq_sum = 0.0
            # Read ONLY the 24 perimeter ring taps (skips all 25 interior core taps!)
            for row in tl.static_range(0, 7):
                for col in tl.static_range(0, 7):
                    if row == 0 or row == 6 or col == 0 or col == 6:
                        t = row * 7 + col
                        sp_v = tl.load(sp_box + t * 32 + cid).to(tl.float32)
                        proj = tl.sum(sp_v * d_hat, axis=0)
                        ring_sq_sum += proj * proj

            ring_curv = 0.25 * ring_sq_sum * (1.0 / 24.0)
            rms_v = tl.load(rms_p_ptr + n * 32 + cid).to(tl.float32)
            lm_damp = 0.0625 * (tl.sum(rms_v * rms_v, axis=0) * (1.0 / 32.0)) + 1.0e-5
            gs_s = tl.load(gs_scale_ptr + pass_idx).to(tl.float32)
            dc_tot -= gs_s * (d_norm / (ring_curv + lm_damp)) * d_hat

        tl.store(cur_coef_ptr + n * 32 + cid, c_cur + dc_tot)

    @triton.jit
    def _solver_commit_scatter_kernel(
        cur_coef_ptr,    # [N_tot, 32]
        dc_cls_ptr,      # [N_tot, DC_STRIDE] where d_cls is at column 32
        idx0_ptr, idx1_ptr, idx2_ptr,
        out_logits_ptr,  # [B, HW_tot, C_cls]
        out_coefs_ptr,   # [B, HW_tot, 32]
        HW_tot,
        off0, off1, off2,
        K0: tl.constexpr,
        K1: tl.constexpr,
        K2: tl.constexpr,
        C_cls: tl.constexpr,
        DC_STRIDE: tl.constexpr,
        SIGN_SPLIT: tl.constexpr,
        HAS_IDX0: tl.constexpr,
        HAS_IDX1: tl.constexpr,
        HAS_IDX2: tl.constexpr,
    ):
        n = tl.program_id(0)
        K_tot: tl.constexpr = K0 + K1 + K2
        b_idx = n // K_tot
        k_in_b = n % K_tot
        cid32 = tl.arange(0, 32)

        if k_in_b < K0:
            k_loc = k_in_b
            anch_loc = tl.load(idx0_ptr + b_idx * K0 + k_loc).to(tl.int32) if HAS_IDX0 else k_loc
            anch = off0 + anch_loc
        elif k_in_b < K0 + K1:
            k_loc = k_in_b - K0
            anch_loc = tl.load(idx1_ptr + b_idx * K1 + k_loc).to(tl.int32) if HAS_IDX1 else k_loc
            anch = off1 + anch_loc
        else:
            k_loc = k_in_b - (K0 + K1)
            anch_loc = tl.load(idx2_ptr + b_idx * K2 + k_loc).to(tl.int32) if HAS_IDX2 else k_loc
            anch = off2 + anch_loc

        dst_row = b_idx * HW_tot + anch
        cf_v = tl.load(cur_coef_ptr + n * 32 + cid32)
        tl.store(out_coefs_ptr + dst_row * 32 + cid32, cf_v)

        d_cls = tl.load(dc_cls_ptr + n * DC_STRIDE + 32).to(tl.float32)
        d_neg = tl.minimum(d_cls, 0.0)
        d_pos = tl.maximum(d_cls, 0.0)
        cls_row_ptr = out_logits_ptr + dst_row * C_cls
        for c_blk in tl.static_range(0, C_cls, 32):
            c_idx = c_blk + cid32
            mc = c_idx < C_cls
            c_old = tl.load(cls_row_ptr + c_idx, mask=mc, other=0.0).to(tl.float32)
            if SIGN_SPLIT:
                fg_gate = tl.sigmoid(2.0 * (c_old + 2.2))
                c_new = c_old + d_neg + fg_gate * d_pos
            else:
                c_new = c_old + d_cls
            tl.store(cls_row_ptr + c_idx, c_new, mask=mc)

    @triton.jit
    def _vernier_edge_mlp_kernel(
        e_feat_ptr,   # [3, N_ROWS, 100]
        we0_ptr,      # [3, 128, H_PAD]
        be0_ptr,      # [3, H_PAD] float32
        we2_ptr,      # [3, H_PAD, 32]
        be2_ptr,      # [3, 32] float32
        e_enc_ptr,    # [3, N_ROWS, 24]
        N_ROWS,
        H_V: tl.constexpr,
        H_PAD: tl.constexpr,
    ):
        pid_l = tl.program_id(0)
        pid_m = tl.program_id(1)
        offs_m = pid_m * 64 + tl.arange(0, 64)
        mask_m = offs_m < N_ROWS
        row_g = pid_l * N_ROWS + offs_m

        c0 = tl.arange(0, 64)
        c1 = 64 + tl.arange(0, 64)
        x0 = tl.load(e_feat_ptr + row_g[:, None] * 100 + c0[None, :], mask=mask_m[:, None], other=0.0)
        x1 = tl.load(e_feat_ptr + row_g[:, None] * 100 + c1[None, :], mask=mask_m[:, None] & (c1[None, :] < 100), other=0.0)

        offs_h = tl.arange(0, H_PAD)
        mh = offs_h < H_V
        w0_base = we0_ptr + pid_l * (128 * H_PAD)
        w0_0 = tl.load(w0_base + c0[:, None] * H_PAD + offs_h[None, :])
        w0_1 = tl.load(w0_base + c1[:, None] * H_PAD + offs_h[None, :])
        b0 = tl.load(be0_ptr + pid_l * H_PAD + offs_h, mask=mh, other=0.0).to(tl.float32)

        u0 = tl.dot(x0, w0_0, input_precision="ieee") + tl.dot(x1, w0_1, input_precision="ieee") + b0[None, :]
        h0 = tl.where(mh[None, :], u0 * tl.sigmoid(u0), 0.0).to(x0.dtype)

        offs_o = tl.arange(0, 32)
        mo = offs_o < 24
        w2 = tl.load(we2_ptr + pid_l * (H_PAD * 32) + offs_h[:, None] * 32 + offs_o[None, :])
        b2 = tl.load(be2_ptr + pid_l * 32 + offs_o, mask=mo, other=0.0).to(tl.float32)
        u2 = tl.dot(h0, w2, input_precision="ieee") + b2[None, :]
        out = (u2 * tl.sigmoid(u2)).to(x0.dtype)
        tl.store(e_enc_ptr + row_g[:, None] * 24 + offs_o[None, :], out, mask=mask_m[:, None] & mo[None, :])

    @triton.jit
    def _vernier_box_mlp_step_kernel(
        joint_ptr,     # [3, BK, 159]
        wb0_ptr,       # [3, 192, H_PAD]
        bb0_ptr,       # [3, H_PAD] float32
        wb2_ptr,       # [3, H_PAD, H_PAD]
        bb2_ptr,       # [3, H_PAD] float32
        wvd_ptr,       # [3, H_PAD, VD_COLS] (4 * BINS_PAD)
        bvd_ptr,       # [3, VD_COLS] float32 (-1e20 on padded bin cols)
        wao_ptr,       # [3, H_PAD, 64]
        bao_ptr,       # [3, 64] float32
        grid_pad_ptr,  # [BINS_PAD] float32
        boxes_ptr,     # [3, B, K, 4] float32
        aux_ptr,       # [3, BK, C_AO]
        BK,
        pass_scale,
        H_B: tl.constexpr,
        H_PAD: tl.constexpr,
        BINS_PAD: tl.constexpr,
        VD_COLS: tl.constexpr,
        C_AO: tl.constexpr,
        IS_LAST: tl.constexpr,
    ):
        pid_l = tl.program_id(0)
        pid_m = tl.program_id(1)
        offs_m = pid_m * 64 + tl.arange(0, 64)
        mask_m = offs_m < BK
        row_g = pid_l * BK + offs_m

        c0 = tl.arange(0, 64)
        c1 = 64 + tl.arange(0, 64)
        c2 = 128 + tl.arange(0, 64)
        j0 = tl.load(joint_ptr + row_g[:, None] * 159 + c0[None, :], mask=mask_m[:, None], other=0.0)
        j1 = tl.load(joint_ptr + row_g[:, None] * 159 + c1[None, :], mask=mask_m[:, None], other=0.0)
        j2 = tl.load(joint_ptr + row_g[:, None] * 159 + c2[None, :], mask=mask_m[:, None] & (c2[None, :] < 159), other=0.0)

        offs_h = tl.arange(0, H_PAD)
        mh = offs_h < H_B
        wb0_base = wb0_ptr + pid_l * (192 * H_PAD)
        w0 = tl.load(wb0_base + c0[:, None] * H_PAD + offs_h[None, :])
        w1 = tl.load(wb0_base + c1[:, None] * H_PAD + offs_h[None, :])
        w2 = tl.load(wb0_base + c2[:, None] * H_PAD + offs_h[None, :])
        bb0 = tl.load(bb0_ptr + pid_l * H_PAD + offs_h, mask=mh, other=0.0).to(tl.float32)

        u0 = (
            tl.dot(j0, w0, input_precision="ieee")
            + tl.dot(j1, w1, input_precision="ieee")
            + tl.dot(j2, w2, input_precision="ieee")
            + bb0[None, :]
        )
        h0 = tl.where(mh[None, :], u0 * tl.sigmoid(u0), 0.0).to(j0.dtype)

        wb2 = tl.load(wb2_ptr + pid_l * (H_PAD * H_PAD) + offs_h[:, None] * H_PAD + offs_h[None, :])
        bb2 = tl.load(bb2_ptr + pid_l * H_PAD + offs_h, mask=mh, other=0.0).to(tl.float32)
        u1 = tl.dot(h0, wb2, input_precision="ieee") + bb2[None, :]
        h1 = tl.where(mh[None, :], u1 * tl.sigmoid(u1), 0.0).to(j0.dtype)

        offs_vd = tl.arange(0, VD_COLS)
        wvd = tl.load(wvd_ptr + pid_l * (H_PAD * VD_COLS) + offs_h[:, None] * VD_COLS + offs_vd[None, :])
        bvd = tl.load(bvd_ptr + pid_l * VD_COLS + offs_vd).to(tl.float32)
        vd = tl.dot(h1, wvd, input_precision="ieee") + bvd[None, :]

        vd_4xb = tl.reshape(vd, (64, 4, BINS_PAD))
        vmax = tl.max(vd_4xb, axis=2, keep_dims=True)
        ex = tl.exp(vd_4xb - vmax)
        prob = ex / tl.sum(ex, axis=2, keep_dims=True)
        grid_b = tl.load(grid_pad_ptr + tl.arange(0, BINS_PAD)).to(tl.float32)
        enu = tl.sum(prob * grid_b[None, None, :], axis=2)

        c4 = tl.arange(0, 4)
        box_old = tl.load(boxes_ptr + row_g[:, None] * 4 + c4[None, :], mask=mask_m[:, None], other=0.0).to(tl.float32)
        x1_b = tl.load(boxes_ptr + row_g * 4 + 0, mask=mask_m, other=0.0).to(tl.float32)
        y1_b = tl.load(boxes_ptr + row_g * 4 + 1, mask=mask_m, other=0.0).to(tl.float32)
        x2_b = tl.load(boxes_ptr + row_g * 4 + 2, mask=mask_m, other=0.0).to(tl.float32)
        y2_b = tl.load(boxes_ptr + row_g * 4 + 3, mask=mask_m, other=0.0).to(tl.float32)
        bw = tl.maximum(x2_b - x1_b, 2.0)
        bh = tl.maximum(y2_b - y1_b, 2.0)
        sx = tl.minimum(tl.maximum(0.045 * bw, 2.5), 9.0) * pass_scale
        sy = tl.minimum(tl.maximum(0.045 * bh, 2.5), 9.0) * pass_scale
        is_y = (c4 == 1) | (c4 == 3)
        sgn = tl.where(c4 < 2, -1.0, 1.0)
        step_s = tl.where(is_y[None, :], sy[:, None], sx[:, None]) * sgn[None, :]
        tl.store(boxes_ptr + row_g[:, None] * 4 + c4[None, :], box_old + enu * step_s, mask=mask_m[:, None])

        if IS_LAST:
            offs64 = tl.arange(0, 64)
            mao = offs64 < C_AO
            wao = tl.load(wao_ptr + pid_l * (H_PAD * 64) + offs_h[:, None] * 64 + offs64[None, :])
            bao = tl.load(bao_ptr + pid_l * 64 + offs64, mask=mao, other=0.0).to(tl.float32)
            aux = (tl.dot(h1, wao, input_precision="ieee") + bao[None, :]).to(j0.dtype)
            tl.store(aux_ptr + row_g[:, None] * C_AO + offs64[None, :], aux, mask=mask_m[:, None] & mao[None, :])

    @triton.jit
    def _solver_cross_mlp_kernel(
        cross_in_ptr,  # [N_TOT, 203]
        wcb0_ptr,      # [256, H_PAD]
        bcb0_ptr,      # [H_PAD] float32
        lnw_ptr,       # [H_PAD] float32
        lnb_ptr,       # [H_PAD] float32
        wcb3_ptr,      # [H_PAD, H_PAD]
        bcb3_ptr,      # [H_PAD] float32
        wcc_ptr,       # [H_PAD, 64]
        bcc_ptr,       # [64] float32
        dc_out_ptr,    # [N_TOT, OUT_DIM]
        N_TOT,
        eps,
        H_DIM: tl.constexpr,
        H_PAD: tl.constexpr,
        OUT_DIM: tl.constexpr,
        BLOCK_M: tl.constexpr = 64,
    ):
        pid_m = tl.program_id(0)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        mask_m = offs_m < N_TOT

        c0 = tl.arange(0, 64)
        c1 = 64 + tl.arange(0, 64)
        c2 = 128 + tl.arange(0, 64)
        c3 = 192 + tl.arange(0, 64)
        x0 = tl.load(cross_in_ptr + offs_m[:, None] * 203 + c0[None, :], mask=mask_m[:, None], other=0.0)
        x1 = tl.load(cross_in_ptr + offs_m[:, None] * 203 + c1[None, :], mask=mask_m[:, None], other=0.0)
        x2 = tl.load(cross_in_ptr + offs_m[:, None] * 203 + c2[None, :], mask=mask_m[:, None], other=0.0)
        x3 = tl.load(cross_in_ptr + offs_m[:, None] * 203 + c3[None, :], mask=mask_m[:, None] & (c3[None, :] < 203), other=0.0)

        offs_h = tl.arange(0, H_PAD)
        mh = offs_h < H_DIM
        w0 = tl.load(wcb0_ptr + c0[:, None] * H_PAD + offs_h[None, :])
        w1 = tl.load(wcb0_ptr + c1[:, None] * H_PAD + offs_h[None, :])
        w2 = tl.load(wcb0_ptr + c2[:, None] * H_PAD + offs_h[None, :])
        w3 = tl.load(wcb0_ptr + c3[:, None] * H_PAD + offs_h[None, :])
        bcb0 = tl.load(bcb0_ptr + offs_h, mask=mh, other=0.0).to(tl.float32)

        h0_raw = (
            tl.dot(x0, w0, input_precision="ieee")
            + tl.dot(x1, w1, input_precision="ieee")
            + tl.dot(x2, w2, input_precision="ieee")
            + tl.dot(x3, w3, input_precision="ieee")
            + bcb0[None, :]
        )
        h0_m = tl.where(mh[None, :], h0_raw, 0.0)
        inv_hd: tl.constexpr = 1.0 / H_DIM
        mean = tl.sum(h0_m, axis=1, keep_dims=True) * inv_hd
        diff = tl.where(mh[None, :], h0_m - mean, 0.0)
        rstd = tl.rsqrt(tl.sum(diff * diff, axis=1, keep_dims=True) * inv_hd + eps)
        lnw = tl.load(lnw_ptr + offs_h, mask=mh, other=0.0).to(tl.float32)
        lnb = tl.load(lnb_ptr + offs_h, mask=mh, other=0.0).to(tl.float32)
        u0 = diff * rstd * lnw[None, :] + lnb[None, :]
        h0 = tl.where(mh[None, :], u0 * tl.sigmoid(u0), 0.0).to(x0.dtype)

        wcb3 = tl.load(wcb3_ptr + offs_h[:, None] * H_PAD + offs_h[None, :])
        bcb3 = tl.load(bcb3_ptr + offs_h, mask=mh, other=0.0).to(tl.float32)
        u1 = tl.dot(h0, wcb3, input_precision="ieee") + bcb3[None, :]
        h1 = tl.where(mh[None, :], u1 * tl.sigmoid(u1), 0.0).to(x0.dtype)

        offs64 = tl.arange(0, 64)
        mo = offs64 < OUT_DIM
        wcc = tl.load(wcc_ptr + offs_h[:, None] * 64 + offs64[None, :])
        bcc = tl.load(bcc_ptr + offs64, mask=mo, other=0.0).to(tl.float32)
        dc = (tl.dot(h1, wcc, input_precision="ieee") + bcc[None, :]).to(x0.dtype)
        tl.store(dc_out_ptr + offs_m[:, None] * OUT_DIM + offs64[None, :], dc, mask=mask_m[:, None] & mo[None, :])

    @triton.jit
    def _bit_topk_3lvl_kernel(
        amax_ptr,       # [B, HW_tot] fp16 or fp32
        idx0_ptr,       # [B, K0] int64
        idx1_ptr,       # [B, K1] int64
        idx2_ptr,       # [B, K2] int64
        HW_tot,
        off0,
        off1,
        off2,
        N0: tl.constexpr,
        N1: tl.constexpr,
        N2: tl.constexpr,
        K0: tl.constexpr,
        K1: tl.constexpr,
        K2: tl.constexpr,
        HAS_IDX0: tl.constexpr,
        HAS_IDX1: tl.constexpr,
        HAS_IDX2: tl.constexpr,
        IS_FP16: tl.constexpr,
    ):
        """IEEE-754 sign-magnitude-to-lexicographic bit-twiddle 3-level Top-K in 1 launch (zero sort, zero atomics)."""
        pid_b = tl.program_id(0)
        pid_l = tl.program_id(1)

        if pid_l == 0:
            if not HAS_IDX0:
                return
            n_lvl = N0
            k_lvl = K0
            off_lvl = off0
            out_base = idx0_ptr + pid_b * K0
        elif pid_l == 1:
            if not HAS_IDX1:
                return
            n_lvl = N1
            k_lvl = K1
            off_lvl = off1
            out_base = idx1_ptr + pid_b * K1
        else:
            if not HAS_IDX2:
                return
            n_lvl = N2
            k_lvl = K2
            off_lvl = off2
            out_base = idx2_ptr + pid_b * K2

        offs = tl.arange(0, 8192)
        valid = offs < n_lvl
        row_ptr = amax_ptr + pid_b * HW_tot + off_lvl

        if IS_FP16:
            val16 = tl.load(row_ptr + offs, mask=valid, other=-65504.0).to(tl.float16)
            u16 = val16.to(tl.int16, bitcast=True).to(tl.int32) & 0xFFFF
            key = tl.where(valid, tl.where((u16 & 0x8000) != 0, (~u16) & 0xFFFF, u16 ^ 0x8000), -1)
            thresh = 0
            for bit in tl.static_range(15, -1, -1):
                cand = thresh | (1 << bit)
                cnt = tl.sum((key >= cand).to(tl.int32), axis=0)
                thresh = tl.where(cnt >= k_lvl, cand, thresh)
        else:
            val32 = tl.load(row_ptr + offs, mask=valid, other=-3.4e38).to(tl.float32)
            u32 = val32.to(tl.uint32, bitcast=True)
            k_raw = tl.where((u32 & 0x80000000) != 0, ~u32, u32 ^ 0x80000000)
            key = tl.where(valid, tl.maximum(k_raw, tl.full((), 1, tl.uint32)), tl.full((), 0, tl.uint32))
            thresh = tl.full((), 0, tl.uint32)
            for bit in tl.static_range(31, -1, -1):
                cand = thresh | (tl.full((), 1, tl.uint32) << bit)
                cnt = tl.sum((key >= cand).to(tl.int32), axis=0)
                thresh = tl.where(cnt >= k_lvl, cand, thresh)

        is_gt = (key > thresh).to(tl.int32)
        cnt_gt = tl.sum(is_gt, axis=0)
        pos_gt = tl.cumsum(is_gt, axis=0) - 1

        is_eq = (key == thresh).to(tl.int32)
        pos_eq = cnt_gt + tl.cumsum(is_eq, axis=0) - 1

        take_gt = key > thresh
        take_eq = (key == thresh) & (pos_eq < k_lvl)
        out_pos = tl.where(take_gt, pos_gt, pos_eq)
        tl.store(out_base + out_pos, offs.to(tl.int64), mask=take_gt | take_eq)

    @triton.jit
    def _dwconv_nhwc_kernel(
        x_ptr,      # [B, H_in, W_in, C_STRIDE] contiguous along channel axis
        w_ptr,      # [K * K, C] contiguous (r * K + s, c)
        b_ptr,      # [C] float32
        y_ptr,      # [B, H_out, W_out, C] contiguous
        H_in,
        W_in,
        H_out,
        W_out,
        C: tl.constexpr,
        C_STRIDE: tl.constexpr,
        K: tl.constexpr,
        STRIDE: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        HAS_SILU: tl.constexpr,
        BLOCK_W: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        pid_c = tl.program_id(0)
        pid_w = tl.program_id(1)
        pid_bh = tl.program_id(2)

        b_idx = pid_bh // H_out
        oh = pid_bh % H_out

        offs_w = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)
        mask_w = offs_w < W_out
        offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mask_c = offs_c < C
        mask_wc = mask_w[:, None] & mask_c[None, :]

        acc = tl.zeros((BLOCK_W, BLOCK_C), dtype=tl.float32)
        if HAS_BIAS:
            bv = tl.load(b_ptr + offs_c, mask=mask_c, other=0.0).to(tl.float32)
            acc += bv[None, :]

        x_batch_base = x_ptr + b_idx * (H_in * W_in * C_STRIDE)
        PAD: tl.constexpr = K // 2

        for r in tl.static_range(0, K):
            ih = oh * STRIDE + r - PAD
            valid_h = (ih >= 0) & (ih < H_in)
            row_base = x_batch_base + ih * (W_in * C_STRIDE)
            for s in tl.static_range(0, K):
                iw = offs_w * STRIDE + s - PAD
                valid_w = valid_h & (iw >= 0) & (iw < W_in) & mask_w
                m_ld = valid_w[:, None] & mask_c[None, :]
                xv = tl.load(row_base + iw[:, None] * C_STRIDE + offs_c[None, :], mask=m_ld, other=0.0).to(tl.float32)
                wv = tl.load(w_ptr + (r * K + s) * C + offs_c, mask=mask_c, other=0.0).to(tl.float32)
                acc += xv * wv[None, :]

        if HAS_SILU:
            acc = acc * tl.sigmoid(acc)

        out_base = y_ptr + (b_idx * (H_out * W_out) + oh * W_out) * C
        tl.store(out_base + offs_w[:, None] * C + offs_c[None, :], acc.to(y_ptr.dtype.element_ty), mask=mask_wc)

    @triton.jit
    def _pw_gemm_epilogue_kernel(
        x_ptr,      # [M, K_IN] (row stride X_STRIDE)
        w_ptr,      # [K_IN, N_OUT] contiguous
        b_ptr,      # [N_OUT] float32
        res_ptr,    # [M or RES_MOD_HW, N_OUT] contiguous
        y_ptr,      # [M, N_OUT] contiguous
        M,
        K_IN: tl.constexpr,
        N_OUT: tl.constexpr,
        X_STRIDE: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        HAS_SILU: tl.constexpr,
        HAS_RES: tl.constexpr,
        RES_MOD_HW: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        EVEN_M: tl.constexpr,
        EVEN_N: tl.constexpr,
        EVEN_K: tl.constexpr,
    ):
        pid = tl.program_id(0)
        num_pid_m = tl.cdiv(M, BLOCK_M)
        num_pid_n = tl.cdiv(N_OUT, BLOCK_N)
        GROUP_M: tl.constexpr = 8
        num_pid_in_group = GROUP_M * num_pid_n
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * GROUP_M
        group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
        pid_m = first_pid_m + (pid % group_size_m)
        pid_n = (pid % num_pid_in_group) // group_size_m

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        if EVEN_M:
            offs_m = tl.max_contiguous(tl.multiple_of(offs_m, BLOCK_M), BLOCK_M)
        if EVEN_N:
            offs_n = tl.max_contiguous(tl.multiple_of(offs_n, BLOCK_N), BLOCK_N)
        mask_m = offs_m < M
        mask_n = offs_n < N_OUT

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k0 in tl.static_range(0, K_IN, BLOCK_K):
            offs_k = k0 + tl.arange(0, BLOCK_K)
            if EVEN_K:
                offs_k = tl.max_contiguous(tl.multiple_of(offs_k, BLOCK_K), BLOCK_K)
            a_ptrs = x_ptr + offs_m[:, None] * X_STRIDE + offs_k[None, :]
            b_ptrs = w_ptr + offs_k[:, None] * N_OUT + offs_n[None, :]
            if EVEN_M and EVEN_K:
                a = tl.load(a_ptrs)
            else:
                mk = offs_k < K_IN
                a = tl.load(a_ptrs, mask=mask_m[:, None] & mk[None, :], other=0.0)
            if EVEN_N and EVEN_K:
                b = tl.load(b_ptrs)
            else:
                mk = offs_k < K_IN
                b = tl.load(b_ptrs, mask=mk[:, None] & mask_n[None, :], other=0.0)
            acc += tl.dot(a, b)

        if HAS_BIAS:
            if EVEN_N:
                bv = tl.load(b_ptr + offs_n).to(tl.float32)
            else:
                bv = tl.load(b_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
            acc += bv[None, :]
        if HAS_RES:
            r_m = (offs_m % RES_MOD_HW) if RES_MOD_HW > 0 else offs_m
            if EVEN_M and EVEN_N:
                rv = tl.load(res_ptr + r_m[:, None] * N_OUT + offs_n[None, :]).to(tl.float32)
            else:
                rv = tl.load(res_ptr + r_m[:, None] * N_OUT + offs_n[None, :], mask=mask_m[:, None] & mask_n[None, :], other=0.0).to(tl.float32)
            acc += rv
        if HAS_SILU:
            acc = acc * tl.sigmoid(acc)

        y_ptrs = y_ptr + offs_m[:, None] * N_OUT + offs_n[None, :]
        if EVEN_M and EVEN_N:
            tl.store(y_ptrs, acc.to(y_ptr.dtype.element_ty))
        else:
            tl.store(y_ptrs, acc.to(y_ptr.dtype.element_ty), mask=mask_m[:, None] & mask_n[None, :])

    @triton.jit
    def _split_pw_gemm_silu_kernel(
        sa_ptr,     # [M, P] contiguous
        xb_ptr,     # [M, C_TOT - P] at offset P with row stride C_TOT
        wa_ptr,     # [P, N_OUT] contiguous
        wb_ptr,     # [C_TOT - P, N_OUT] contiguous
        b_ptr,      # [N_OUT] float32
        y_ptr,      # [M, N_OUT] contiguous
        M,
        P: tl.constexpr,
        KB: tl.constexpr,
        C_TOT: tl.constexpr,
        N_OUT: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid = tl.program_id(0)
        num_pid_m = tl.cdiv(M, BLOCK_M)
        num_pid_n = tl.cdiv(N_OUT, BLOCK_N)
        GROUP_M: tl.constexpr = 8
        num_pid_in_group = GROUP_M * num_pid_n
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * GROUP_M
        group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
        pid_m = first_pid_m + (pid % group_size_m)
        pid_n = (pid % num_pid_in_group) // group_size_m

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_m = offs_m < M
        mask_n = offs_n < N_OUT

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k0 in tl.static_range(0, P, BLOCK_K):
            offs_k = k0 + tl.arange(0, BLOCK_K)
            mk = offs_k < P
            a = tl.load(sa_ptr + offs_m[:, None] * P + offs_k[None, :], mask=mask_m[:, None] & mk[None, :], other=0.0)
            w = tl.load(wa_ptr + offs_k[:, None] * N_OUT + offs_n[None, :], mask=mk[:, None] & mask_n[None, :], other=0.0)
            acc += tl.dot(a, w)

        for k0 in tl.static_range(0, KB, BLOCK_K):
            offs_k = k0 + tl.arange(0, BLOCK_K)
            mk = offs_k < KB
            xb = tl.load(xb_ptr + offs_m[:, None] * C_TOT + (P + offs_k[None, :]), mask=mask_m[:, None] & mk[None, :], other=0.0)
            w = tl.load(wb_ptr + offs_k[:, None] * N_OUT + offs_n[None, :], mask=mk[:, None] & mask_n[None, :], other=0.0)
            acc += tl.dot(xb, w)

        if HAS_BIAS:
            bv = tl.load(b_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
            acc += bv[None, :]
        acc = acc * tl.sigmoid(acc)
        tl.store(y_ptr + offs_m[:, None] * N_OUT + offs_n[None, :], acc.to(y_ptr.dtype.element_ty), mask=mask_m[:, None] & mask_n[None, :])

    @triton.jit
    def _conv3x3_dense64_strided_silu_kernel(
        x_ptr,      # [B, H, W, C_STRIDE]
        w_ptr,      # [9, 64, 64] contiguous
        b_ptr,      # [64] float32
        y_ptr,      # [B * H * W, 64] contiguous
        B_HW,
        H,
        W,
        HAS_BIAS: tl.constexpr,
        HAS_SILU: tl.constexpr,
        C_STRIDE: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        mask_m = offs_m < B_HW

        hw = H * W
        b_idx = offs_m // hw
        rem = offs_m % hw
        oh = rem // W
        ow = rem % W

        offs_c = tl.arange(0, 64)
        acc = tl.zeros((BLOCK_M, 64), dtype=tl.float32)
        if HAS_BIAS:
            bv = tl.load(b_ptr + offs_c).to(tl.float32)
            acc += bv[None, :]

        x_b_off = b_idx * (hw * C_STRIDE)
        for r in tl.static_range(0, 3):
            ih = oh + r - 1
            vh = (ih >= 0) & (ih < H) & mask_m
            for s in tl.static_range(0, 3):
                iw = ow + s - 1
                valid = vh & (iw >= 0) & (iw < W)
                pix_off = x_b_off + (ih * W + iw) * C_STRIDE
                xv = tl.load(x_ptr + pix_off[:, None] + offs_c[None, :], mask=valid[:, None], other=0.0)
                wv = tl.load(w_ptr + (r * 3 + s) * 4096 + offs_c[:, None] * 64 + offs_c[None, :])
                acc += tl.dot(xv, wv)

        if HAS_SILU:
            acc = acc * tl.sigmoid(acc)
        tl.store(y_ptr + offs_m[:, None] * 64 + offs_c[None, :], acc.to(y_ptr.dtype.element_ty), mask=mask_m[:, None])

    @triton.jit
    def _upsample2x_add_nhwc_kernel(
        hi_ptr,     # [B, H_hi, W_hi, C]
        lo_ptr,     # [B, H_hi // 2, W_hi // 2, C]
        out_ptr,    # [B, H_hi, W_hi, C]
        H_hi,
        W_hi,
        C: tl.constexpr,
        BLOCK_W: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        pid_c = tl.program_id(0)
        pid_w = tl.program_id(1)
        pid_bh = tl.program_id(2)

        b_idx = pid_bh // H_hi
        yh = pid_bh % H_hi
        yl = yh >> 1
        H_lo = H_hi >> 1
        W_lo = W_hi >> 1

        offs_w = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)
        mw = offs_w < W_hi
        xl = offs_w >> 1
        offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mc = offs_c < C
        m = mw[:, None] & mc[None, :]

        hi_off = ((b_idx * H_hi + yh) * W_hi + offs_w[:, None]) * C + offs_c[None, :]
        lo_off = ((b_idx * H_lo + yl) * W_lo + xl[:, None]) * C + offs_c[None, :]

        hv = tl.load(hi_ptr + hi_off, mask=m, other=0.0).to(tl.float32)
        lv = tl.load(lo_ptr + lo_off, mask=m, other=0.0).to(tl.float32)
        tl.store(out_ptr + hi_off, (hv + lv).to(out_ptr.dtype.element_ty), mask=m)

    @triton.jit
    def _add3_nhwc_kernel(
        a_ptr,
        b_ptr,
        c_ptr,
        out_ptr,
        N_ELEM,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        m = offs < N_ELEM
        av = tl.load(a_ptr + offs, mask=m, other=0.0).to(tl.float32)
        bv = tl.load(b_ptr + offs, mask=m, other=0.0).to(tl.float32)
        cv = tl.load(c_ptr + offs, mask=m, other=0.0).to(tl.float32)
        tl.store(out_ptr + offs, (av + bv + cv).to(out_ptr.dtype.element_ty), mask=m)

    @triton.jit
    def _avgpool2x2_nhwc_kernel(
        x_ptr,      # [B, 2*H_out, 2*W_out, C_STRIDE]
        out_ptr,    # [B, H_out, W_out, C]
        H_out,
        W_out,
        C: tl.constexpr,
        C_STRIDE: tl.constexpr,
        BLOCK_W: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        pid_c = tl.program_id(0)
        pid_w = tl.program_id(1)
        pid_bh = tl.program_id(2)

        b_idx = pid_bh // H_out
        yo = pid_bh % H_out
        H_in = H_out * 2
        W_in = W_out * 2
        yi = yo * 2

        offs_w = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)
        mw = offs_w < W_out
        xi = offs_w * 2
        offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mc = offs_c < C
        m = mw[:, None] & mc[None, :]

        base = x_ptr + b_idx * (H_in * W_in * C_STRIDE)
        r0 = base + yi * (W_in * C_STRIDE)
        r1 = base + (yi + 1) * (W_in * C_STRIDE)
        p00 = tl.load(r0 + xi[:, None] * C_STRIDE + offs_c[None, :], mask=m, other=0.0).to(tl.float32)
        p01 = tl.load(r0 + (xi[:, None] + 1) * C_STRIDE + offs_c[None, :], mask=m, other=0.0).to(tl.float32)
        p10 = tl.load(r1 + xi[:, None] * C_STRIDE + offs_c[None, :], mask=m, other=0.0).to(tl.float32)
        p11 = tl.load(r1 + (xi[:, None] + 1) * C_STRIDE + offs_c[None, :], mask=m, other=0.0).to(tl.float32)

        avg = 0.25 * (p00 + p01 + p10 + p11)
        out_off = ((b_idx * H_out + yo) * W_out + offs_w[:, None]) * C + offs_c[None, :]
        tl.store(out_ptr + out_off, avg.to(out_ptr.dtype.element_ty), mask=m)

    @triton.jit
    def _c2_unshuffle_p3_in_silu_kernel(
        c3_ptr,      # [B, H, W, 64] contiguous
        c2r_ptr,     # [B, 2*H, 2*W, 16] contiguous
        wc3_ptr,     # [64, 128] contiguous
        wc2t_ptr,    # [32, 128] contiguous (dy=0, dx=0..1, c=0..15)
        wc2b_ptr,    # [32, 128] contiguous (dy=1, dx=0..1, c=0..15)
        b_ptr,       # [128] float32
        out_ptr,     # [B * H * W, 128] contiguous
        B_HW,
        H,
        W,
        HAS_BIAS: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        mask_m = offs_m < B_HW

        hw = H * W
        b_idx = offs_m // hw
        rem = offs_m % hw
        y = rem // W
        x = rem % W

        c64 = tl.arange(0, 64)
        c32 = tl.arange(0, 32)
        n128 = tl.arange(0, 128)

        a_c3 = tl.load(c3_ptr + offs_m[:, None] * 64 + c64[None, :], mask=mask_m[:, None], other=0.0)
        w_c3 = tl.load(wc3_ptr + c64[:, None] * 128 + n128[None, :])
        acc = tl.dot(a_c3, w_c3)

        w2 = W * 2
        c2_base = c2r_ptr + b_idx * (4 * hw * 16)
        top_off = ((2 * y) * w2 + (2 * x)) * 16
        bot_off = ((2 * y + 1) * w2 + (2 * x)) * 16

        a_top = tl.load(c2_base[:, None] + top_off[:, None] + c32[None, :], mask=mask_m[:, None], other=0.0)
        w_top = tl.load(wc2t_ptr + c32[:, None] * 128 + n128[None, :])
        acc += tl.dot(a_top, w_top)

        a_bot = tl.load(c2_base[:, None] + bot_off[:, None] + c32[None, :], mask=mask_m[:, None], other=0.0)
        w_bot = tl.load(wc2b_ptr + c32[:, None] * 128 + n128[None, :])
        acc += tl.dot(a_bot, w_bot)

        if HAS_BIAS:
            bv = tl.load(b_ptr + n128).to(tl.float32)
            acc += bv[None, :]
        acc = acc * tl.sigmoid(acc)
        tl.store(out_ptr + offs_m[:, None] * 128 + n128[None, :], acc.to(out_ptr.dtype.element_ty), mask=mask_m[:, None])

    # =========================================================================
    # Silicon-Zero v5.0 HyperEngine Kernels (100% Coalesced NHWC + S2 Fusion)
    # =========================================================================

    @triton.jit
    def _dense_pass1_nhwc_kernel(
        ro_ptr,           # [B, H, W, RO_STRIDE] contiguous along C
        cp_ptr,           # [B, H, W, C_coef] contiguous along C
        xy_bias_ptr,      # [H * W, C_coef] float32 contiguous along C!
        w_cm8_ptr,        # [8, C_coef] float32 contiguous along C!
        scale_stride_ptr, # [4] float32
        out_hid_ptr,      # [B, H, W, C_coef] contiguous along C
        out_neg_ptr,      # [B, H, W, C_coef] contiguous along C (if HAS_NEG)
        W,
        HW,
        stride_px,
        inv_w,
        inv_h,
        RO_STRIDE: tl.constexpr,
        C_coef: tl.constexpr,
        C_dfl_off: tl.constexpr,
        HAS_NEG: tl.constexpr,
        BLOCK_HW: tl.constexpr,
    ):
        pid_b = tl.program_id(0)
        pid_hw = tl.program_id(1)
        offs_hw = pid_hw * BLOCK_HW + tl.arange(0, BLOCK_HW)
        mask_hw = offs_hw < HW

        y_idx = offs_hw // W
        x_idx = offs_hw % W

        ro_row = (pid_b * HW + offs_hw) * RO_STRIDE
        cp_row = (pid_b * HW + offs_hw) * C_coef

        k16 = tl.arange(0, 16)
        k16_f = k16.to(tl.float32)[None, :]

        dist0 = tl.zeros([BLOCK_HW], dtype=tl.float32)
        dist1 = tl.zeros([BLOCK_HW], dtype=tl.float32)
        dist2 = tl.zeros([BLOCK_HW], dtype=tl.float32)
        dist3 = tl.zeros([BLOCK_HW], dtype=tl.float32)

        # 100% coalesced [BLOCK_HW, 16] loads along channel stride 1!
        for s in tl.static_range(0, 4):
            c_ro = C_dfl_off + s * 16 + k16[None, :]
            v = tl.load(ro_ptr + ro_row[:, None] + c_ro, mask=mask_hw[:, None], other=0.0).to(tl.float32)
            vmax = tl.max(v, axis=1, keep_dims=True)
            p = tl.exp(v - vmax)
            exp_bin = tl.sum(p * k16_f, axis=1) / tl.sum(p, axis=1)
            sc_s = tl.load(scale_stride_ptr + s).to(tl.float32)
            d_val = exp_bin * sc_s
            if s == 0:
                dist0 = d_val
            elif s == 1:
                dist1 = d_val
            elif s == 2:
                dist2 = d_val
            else:
                dist3 = d_val

        cx = (x_idx.to(tl.float32) + 0.5) * stride_px
        cy = (y_idx.to(tl.float32) + 0.5) * stride_px
        bx0 = cx - dist0
        by0 = cy - dist1
        bx2 = cx + dist2
        by2 = cy + dist3

        xc = (bx0 + bx2) * inv_w - 1.0
        yc = (by0 + by2) * inv_h - 1.0
        bw = tl.minimum(tl.maximum((bx2 - bx0) * inv_w, 1.0e-3), 2.0)
        bh = tl.minimum(tl.maximum((by2 - by0) * inv_h, 1.0e-3), 2.0)
        xc2 = xc * xc - (1.0 / 3.0)
        yc2 = yc * yc - (1.0 / 3.0)
        xcyc = xc * yc
        area = tl.math.sqrt(bw * bh)

        offs_c32 = tl.arange(0, 32)
        for c_blk in tl.static_range(0, C_coef, 32):
            c_idx = c_blk + offs_c32
            mc = c_idx < C_coef
            m2d = mask_hw[:, None] & mc[None, :]

            w0 = tl.load(w_cm8_ptr + 0 * C_coef + c_idx, mask=mc, other=0.0).to(tl.float32)
            w1 = tl.load(w_cm8_ptr + 1 * C_coef + c_idx, mask=mc, other=0.0).to(tl.float32)
            w2 = tl.load(w_cm8_ptr + 2 * C_coef + c_idx, mask=mc, other=0.0).to(tl.float32)
            w3 = tl.load(w_cm8_ptr + 3 * C_coef + c_idx, mask=mc, other=0.0).to(tl.float32)
            w4 = tl.load(w_cm8_ptr + 4 * C_coef + c_idx, mask=mc, other=0.0).to(tl.float32)
            w5 = tl.load(w_cm8_ptr + 5 * C_coef + c_idx, mask=mc, other=0.0).to(tl.float32)
            w6 = tl.load(w_cm8_ptr + 6 * C_coef + c_idx, mask=mc, other=0.0).to(tl.float32)
            w7 = tl.load(w_cm8_ptr + 7 * C_coef + c_idx, mask=mc, other=0.0).to(tl.float32)

            g_dot = (
                xc[:, None] * w0[None, :]
                + yc[:, None] * w1[None, :]
                + bw[:, None] * w2[None, :]
                + bh[:, None] * w3[None, :]
                + xc2[:, None] * w4[None, :]
                + yc2[:, None] * w5[None, :]
                + xcyc[:, None] * w6[None, :]
                + area[:, None] * w7[None, :]
            )
            cb = tl.load(ro_ptr + ro_row[:, None] + c_idx[None, :], mask=m2d, other=0.0).to(tl.float32)
            cp_v = tl.load(cp_ptr + cp_row[:, None] + c_idx[None, :], mask=m2d, other=0.0).to(tl.float32)
            xy_b = tl.load(xy_bias_ptr + offs_hw[:, None] * C_coef + c_idx[None, :], mask=m2d, other=0.0).to(tl.float32)

            u = cb + cp_v + xy_b + g_dot
            hid = u * tl.sigmoid(u)
            tl.store(out_hid_ptr + cp_row[:, None] + c_idx[None, :], hid, mask=m2d)
            if HAS_NEG:
                # Exact algebraic identity: SiLU(-u) == SiLU(u) - u! Saves sigmoid + exp!
                tl.store(out_neg_ptr + cp_row[:, None] + c_idx[None, :], hid - u, mask=m2d)

    @triton.jit
    def _dense_pass2_nhwc_kernel(
        ro_ptr,          # [B, H, W, RO_STRIDE] contiguous along C
        cr_ptr,          # [B, H, W, CR_STRIDE] contiguous along C (includes folded coef_neg!)
        scale4_ptr,      # [4] float32
        out_boxes_ptr,   # [B, HW_tot, 4] float32
        out_logits_ptr,  # [B, HW_tot, C_cls] act_dtype
        out_coefs_ptr,   # [B, HW_tot, 32] act_dtype
        out_amax_ptr,    # [B, HW_tot] act_dtype
        W,
        HW,
        HW_tot,
        anch_off,
        stride_px,
        RO_STRIDE: tl.constexpr,
        CR_STRIDE: tl.constexpr,
        C_coef: tl.constexpr,
        C_cls: tl.constexpr,
        BLOCK_HW: tl.constexpr,
    ):
        pid_b = tl.program_id(0)
        pid_hw = tl.program_id(1)
        offs_hw = pid_hw * BLOCK_HW + tl.arange(0, BLOCK_HW)
        mask_hw = offs_hw < HW

        y_idx = offs_hw // W
        x_idx = offs_hw % W
        anch_idx = pid_b * HW_tot + anch_off + offs_hw

        ro_row = (pid_b * HW + offs_hw) * RO_STRIDE
        cr_row = (pid_b * HW + offs_hw) * CR_STRIDE
        offs_c32 = tl.arange(0, 32)

        # 1. Coalesced [BLOCK_HW, 32] load & store of mask coefficients (ZERO tl.trans!)
        coef_v = tl.load(cr_ptr + cr_row[:, None] + offs_c32[None, :], mask=mask_hw[:, None], other=0.0)
        tl.store(out_coefs_ptr + anch_idx[:, None] * 32 + offs_c32[None, :], coef_v, mask=mask_hw[:, None])

        # 2. Coalesced [BLOCK_HW, 32] class logits + register cls_amax (ZERO tl.trans!)
        cls_max_acc = tl.full([BLOCK_HW], -1.0e9, dtype=tl.float32)
        for c_blk in tl.static_range(0, C_cls, 32):
            c_idx = c_blk + offs_c32
            mc = c_idx < C_cls
            m2d = mask_hw[:, None] & mc[None, :]
            c0 = tl.load(ro_ptr + ro_row[:, None] + (C_coef + c_idx[None, :]), mask=m2d, other=0.0).to(tl.float32)
            cd = tl.load(cr_ptr + cr_row[:, None] + (32 + c_idx[None, :]), mask=m2d, other=0.0).to(tl.float32)
            cls_v = c0 + cd
            tl.store(out_logits_ptr + anch_idx[:, None] * C_cls + c_idx[None, :], cls_v, mask=m2d)
            valid_cls = tl.where(mc[None, :], cls_v, -1.0e9)
            cls_max_acc = tl.maximum(cls_max_acc, tl.max(valid_cls, axis=1))
        tl.store(out_amax_ptr + anch_idx, cls_max_acc, mask=mask_hw)

        # 3. Coalesced [BLOCK_HW, 16] DFL + tanh(box_refine) -> [BLOCK_HW, 4] boxes
        k16 = tl.arange(0, 16)
        k16_f = k16.to(tl.float32)[None, :]
        ro_dfl_off: tl.constexpr = C_coef + C_cls
        cr_dfl_off: tl.constexpr = 32 + C_cls
        cr_ref_off: tl.constexpr = 32 + C_cls + 64

        dist0 = tl.zeros([BLOCK_HW], dtype=tl.float32)
        dist1 = tl.zeros([BLOCK_HW], dtype=tl.float32)
        dist2 = tl.zeros([BLOCK_HW], dtype=tl.float32)
        dist3 = tl.zeros([BLOCK_HW], dtype=tl.float32)

        for s in tl.static_range(0, 4):
            c_ro = ro_dfl_off + s * 16 + k16[None, :]
            c_cr = cr_dfl_off + s * 16 + k16[None, :]
            v0 = tl.load(ro_ptr + ro_row[:, None] + c_ro, mask=mask_hw[:, None], other=0.0).to(tl.float32)
            vd = tl.load(cr_ptr + cr_row[:, None] + c_cr, mask=mask_hw[:, None], other=0.0).to(tl.float32)
            v = v0 + vd
            vmax = tl.max(v, axis=1, keep_dims=True)
            p = tl.exp(v - vmax)
            exp_bin = tl.sum(p * k16_f, axis=1) / tl.sum(p, axis=1)
            sc_s = tl.load(scale4_ptr + s).to(tl.float32)
            ref_s = tl.load(cr_ptr + cr_row + (cr_ref_off + s), mask=mask_hw, other=0.0).to(tl.float32)
            fine_s = 2.0 * tl.sigmoid(2.0 * ref_s) - 1.0
            d_px = (exp_bin * sc_s + fine_s) * stride_px
            if s == 0:
                dist0 = d_px
            elif s == 1:
                dist1 = d_px
            elif s == 2:
                dist2 = d_px
            else:
                dist3 = d_px

        cx = (x_idx.to(tl.float32) + 0.5) * stride_px
        cy = (y_idx.to(tl.float32) + 0.5) * stride_px
        box_base = out_boxes_ptr + anch_idx * 4
        tl.store(box_base + 0, cx - dist0, mask=mask_hw)
        tl.store(box_base + 1, cy - dist1, mask=mask_hw)
        tl.store(box_base + 2, cx + dist2, mask=mask_hw)
        tl.store(box_base + 3, cy + dist3, mask=mask_hw)

    @triton.jit
    def _grouped2_pw_gemm_silu_kernel(
        x_ptr,      # [M, 2 * C_HALF] contiguous
        w_ptr,      # [2, C_HALF, C_HALF] contiguous
        b_ptr,      # [2, C_HALF] float32
        y_ptr,      # [M, 2 * C_HALF] contiguous
        M,
        C_HALF: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid_mn = tl.program_id(0)
        pid_g = tl.program_id(1)
        num_pid_n = tl.cdiv(C_HALF, BLOCK_N)
        pid_m = pid_mn // num_pid_n
        pid_n = pid_mn % num_pid_n

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_m = offs_m < M
        mask_n = offs_n < C_HALF

        C_TOT: tl.constexpr = 2 * C_HALF
        x_g_base = x_ptr + pid_g * C_HALF
        w_g_base = w_ptr + pid_g * (C_HALF * C_HALF)

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k0 in tl.static_range(0, C_HALF, BLOCK_K):
            offs_k = k0 + tl.arange(0, BLOCK_K)
            mk = offs_k < C_HALF
            a = tl.load(x_g_base + offs_m[:, None] * C_TOT + offs_k[None, :], mask=mask_m[:, None] & mk[None, :], other=0.0)
            b = tl.load(w_g_base + offs_k[:, None] * C_HALF + offs_n[None, :], mask=mk[:, None] & mask_n[None, :], other=0.0)
            acc += tl.dot(a, b)

        if HAS_BIAS:
            bv = tl.load(b_ptr + pid_g * C_HALF + offs_n, mask=mask_n, other=0.0).to(tl.float32)
            acc += bv[None, :]
        acc = acc * tl.sigmoid(acc)
        tl.store(
            y_ptr + offs_m[:, None] * C_TOT + pid_g * C_HALF + offs_n[None, :],
            acc.to(y_ptr.dtype.element_ty),
            mask=mask_m[:, None] & mask_n[None, :],
        )

    @triton.jit
    def _stem0_norm_3x3s2_nhwc_kernel(
        img_ptr,       # [B, H_in, W_in, 3] NHWC contiguous
        w_eff_ptr,     # [27, C_PAD] float32 (pre-multiplied by inv_std!)
        b_int_ptr,     # [C_PAD] float32 (bias + sum(W * neg_mean) for interior pixels!)
        b_raw_ptr,     # [C_PAD] float32 (raw bias for border pixels!)
        inv_std_ptr,   # [3] float32
        neg_mean_ptr,  # [3] float32
        y_ptr,         # [B, H_out, W_out, C_OUT] NHWC contiguous
        H_in,
        W_in,
        H_out,
        W_out,
        C_OUT: tl.constexpr,
        C_PAD: tl.constexpr,
        BLOCK_W: tl.constexpr,
    ):
        pid_w = tl.program_id(0)
        pid_bh = tl.program_id(1)
        b_idx = pid_bh // H_out
        oy = pid_bh % H_out

        offs_w = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)
        mw = offs_w < W_out
        offs_c = tl.arange(0, C_PAD)
        mc = offs_c < C_OUT

        iy0 = oy * 2 - 1
        ix0 = offs_w * 2 - 1
        is_int = (oy > 0) & (oy < H_out - 1) & (offs_w > 0) & (offs_w < W_out - 1) & mw

        b_int = tl.load(b_int_ptr + offs_c, mask=mc, other=0.0).to(tl.float32)
        b_raw = tl.load(b_raw_ptr + offs_c, mask=mc, other=0.0).to(tl.float32)
        acc = tl.where(is_int[:, None], b_int[None, :], b_raw[None, :])

        invs0 = tl.load(inv_std_ptr + 0).to(tl.float32)
        invs1 = tl.load(inv_std_ptr + 1).to(tl.float32)
        invs2 = tl.load(inv_std_ptr + 2).to(tl.float32)
        nm0 = tl.load(neg_mean_ptr + 0).to(tl.float32)
        nm1 = tl.load(neg_mean_ptr + 1).to(tl.float32)
        nm2 = tl.load(neg_mean_ptr + 2).to(tl.float32)

        img_b = img_ptr + b_idx * (H_in * W_in * 3)
        for ky in tl.static_range(0, 3):
            iy = iy0 + ky
            vy = (iy >= 0) & (iy < H_in)
            row_p = img_b + iy * (W_in * 3)
            for kx in tl.static_range(0, 3):
                ix = ix0 + kx
                vxy = vy & (ix >= 0) & (ix < W_in) & mw
                pix_p = row_p + ix * 3
                p0 = tl.load(pix_p + 0, mask=vxy, other=0.0).to(tl.float32)
                p1 = tl.load(pix_p + 1, mask=vxy, other=0.0).to(tl.float32)
                p2 = tl.load(pix_p + 2, mask=vxy, other=0.0).to(tl.float32)
                # For interior pixels, neg_mean is already folded into b_int; for valid border taps, add neg_mean/inv_std!
                adj0 = tl.where(is_int, p0, tl.where(vxy, p0 + nm0 / invs0, 0.0))
                adj1 = tl.where(is_int, p1, tl.where(vxy, p1 + nm1 / invs1, 0.0))
                adj2 = tl.where(is_int, p2, tl.where(vxy, p2 + nm2 / invs2, 0.0))
                t = ky * 3 + kx
                w0 = tl.load(w_eff_ptr + (0 * 9 + t) * C_PAD + offs_c, mask=mc, other=0.0).to(tl.float32)
                w1 = tl.load(w_eff_ptr + (1 * 9 + t) * C_PAD + offs_c, mask=mc, other=0.0).to(tl.float32)
                w2 = tl.load(w_eff_ptr + (2 * 9 + t) * C_PAD + offs_c, mask=mc, other=0.0).to(tl.float32)
                acc += adj0[:, None] * w0[None, :] + adj1[:, None] * w1[None, :] + adj2[:, None] * w2[None, :]

        acc = acc * tl.sigmoid(acc)
        out_p = y_ptr + ((b_idx * H_out + oy) * W_out + offs_w[:, None]) * C_OUT + offs_c[None, :]
        tl.store(out_p, acc.to(y_ptr.dtype.element_ty), mask=mw[:, None] & mc[None, :])

    @triton.jit
    def _stem1_tc_3x3s2_nhwc_kernel(
        x_ptr,      # [B, 2*H_out, 2*W_out, C_IN] NHWC contiguous (C_IN <= 32)
        w_ptr,      # [9, C_IN_PAD, C_OUT_PAD] fp16/bf16 contiguous
        b_ptr,      # [C_OUT_PAD] float32
        y_ptr,      # [B * H_out * W_out, C_OUT] contiguous
        B_HW,
        H_in,
        W_in,
        H_out,
        W_out,
        C_IN: tl.constexpr,
        C_IN_PAD: tl.constexpr,
        C_OUT: tl.constexpr,
        C_OUT_PAD: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        mask_m = offs_m < B_HW

        hw_out = H_out * W_out
        b_idx = offs_m // hw_out
        rem = offs_m % hw_out
        oy = rem // W_out
        ox = rem % W_out

        offs_k = tl.arange(0, C_IN_PAD)
        mk = offs_k < C_IN
        offs_n = tl.arange(0, C_OUT_PAD)
        mn = offs_n < C_OUT

        acc = tl.zeros((BLOCK_M, C_OUT_PAD), dtype=tl.float32)
        if HAS_BIAS:
            bv = tl.load(b_ptr + offs_n, mask=mn, other=0.0).to(tl.float32)
            acc += bv[None, :]

        x_b_off = b_idx * (H_in * W_in * C_IN)
        for ky in tl.static_range(0, 3):
            iy = oy * 2 + ky - 1
            vy = (iy >= 0) & (iy < H_in) & mask_m
            for kx in tl.static_range(0, 3):
                ix = ox * 2 + kx - 1
                valid = vy & (ix >= 0) & (ix < W_in)
                pix_off = x_b_off + (iy * W_in + ix) * C_IN
                xv = tl.load(x_ptr + pix_off[:, None] + offs_k[None, :], mask=valid[:, None] & mk[None, :], other=0.0)
                wv = tl.load(w_ptr + (ky * 3 + kx) * (C_IN_PAD * C_OUT_PAD) + offs_k[:, None] * C_OUT_PAD + offs_n[None, :])
                acc += tl.dot(xv, wv)

        acc = acc * tl.sigmoid(acc)
        tl.store(y_ptr + offs_m[:, None] * C_OUT + offs_n[None, :], acc.to(y_ptr.dtype.element_ty), mask=mask_m[:, None] & mn[None, :])

    @triton.jit
    def _c2_unshuffle_p3_in_general_silu_kernel(
        c3_ptr,      # [B, H, W, C3_CH] contiguous
        c2r_ptr,     # [B, 2*H, 2*W, C2R_CH] contiguous
        wc3_ptr,     # [C3_PAD, N_OUT] contiguous
        wc2t_ptr,    # [C2P_PAD, N_OUT] contiguous (2 * C2R_CH padded to multiple of 32)
        wc2b_ptr,    # [C2P_PAD, N_OUT] contiguous
        b_ptr,       # [N_OUT] float32
        out_ptr,     # [B * H * W, N_OUT] contiguous
        B_HW,
        H,
        W,
        C3_CH: tl.constexpr,
        C3_PAD: tl.constexpr,
        C2R_CH: tl.constexpr,
        C2P_PAD: tl.constexpr,
        N_OUT: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        mask_m = offs_m < B_HW

        hw = H * W
        b_idx = offs_m // hw
        rem = offs_m % hw
        y = rem // W
        x = rem % W

        n_offs = tl.arange(0, N_OUT)
        acc = tl.zeros((BLOCK_M, N_OUT), dtype=tl.float32)

        for k0 in tl.static_range(0, C3_PAD, 32):
            offs_k = k0 + tl.arange(0, 32)
            mk = offs_k < C3_CH
            a_c3 = tl.load(c3_ptr + offs_m[:, None] * C3_CH + offs_k[None, :], mask=mask_m[:, None] & mk[None, :], other=0.0)
            w_c3 = tl.load(wc3_ptr + offs_k[:, None] * N_OUT + n_offs[None, :])
            acc += tl.dot(a_c3, w_c3)

        C2_PAIR: tl.constexpr = 2 * C2R_CH
        w2 = W * 2
        c2_base = c2r_ptr + b_idx * (4 * hw * C2R_CH)
        top_off = ((2 * y) * w2 + (2 * x)) * C2R_CH
        bot_off = ((2 * y + 1) * w2 + (2 * x)) * C2R_CH

        for k0 in tl.static_range(0, C2P_PAD, 32):
            offs_k = k0 + tl.arange(0, 32)
            mk = offs_k < C2_PAIR
            a_top = tl.load(c2_base[:, None] + top_off[:, None] + offs_k[None, :], mask=mask_m[:, None] & mk[None, :], other=0.0)
            w_top = tl.load(wc2t_ptr + offs_k[:, None] * N_OUT + n_offs[None, :])
            acc += tl.dot(a_top, w_top)

            a_bot = tl.load(c2_base[:, None] + bot_off[:, None] + offs_k[None, :], mask=mask_m[:, None] & mk[None, :], other=0.0)
            w_bot = tl.load(wc2b_ptr + offs_k[:, None] * N_OUT + n_offs[None, :])
            acc += tl.dot(a_bot, w_bot)

        if HAS_BIAS:
            bv = tl.load(b_ptr + n_offs).to(tl.float32)
            acc += bv[None, :]
        acc = acc * tl.sigmoid(acc)
        tl.store(out_ptr + offs_m[:, None] * N_OUT + n_offs[None, :], acc.to(out_ptr.dtype.element_ty), mask=mask_m[:, None])

    @triton.jit
    def _pw_upsample2x_add_epilogue_kernel(
        x_ptr,       # [B * H_hi * W_hi, K_IN] contiguous
        w_ptr,       # [K_IN, N_OUT] contiguous
        b_ptr,       # [N_OUT] float32
        lo_ptr,      # [B, H_hi // 2, W_hi // 2, N_OUT] contiguous
        y_ptr,       # [B * H_hi * W_hi, N_OUT] contiguous
        M,
        H_hi,
        W_hi,
        K_IN: tl.constexpr,
        N_OUT: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        PRE_SILU: tl.constexpr,  # True: SiLU(W*x + b) + up2x(lo); False: SiLU(W*x + b + up2x(lo))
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
            bv = tl.load(b_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
            acc += bv[None, :]
        if PRE_SILU:
            acc = acc * tl.sigmoid(acc)

        hw_hi = H_hi * W_hi
        b_idx = offs_m // hw_hi
        rem = offs_m % hw_hi
        yh = rem // W_hi
        xh = rem % W_hi
        H_lo = H_hi >> 1
        W_lo = W_hi >> 1
        lo_row = (b_idx * H_lo + (yh >> 1)) * W_lo + (xh >> 1)
        lv = tl.load(lo_ptr + lo_row[:, None] * N_OUT + offs_n[None, :], mask=mask_m[:, None] & mask_n[None, :], other=0.0).to(tl.float32)
        acc += lv
        if not PRE_SILU:
            acc = acc * tl.sigmoid(acc)

        tl.store(y_ptr + offs_m[:, None] * N_OUT + offs_n[None, :], acc.to(y_ptr.dtype.element_ty), mask=mask_m[:, None] & mask_n[None, :])

    @triton.jit
    def _split_pw_coord_epilogue_kernel(
        u_ptr,       # [M, C_IN] contiguous
        d_ptr,       # [M, C_IN] contiguous
        wu_ptr,      # [C_IN, N_OUT] contiguous
        wd_ptr,      # [C_IN, N_OUT] contiguous
        b_ptr,       # [N_OUT] float32
        cb_ptr,      # [HW, N_OUT] contiguous
        y_ptr,       # [M, N_OUT] contiguous
        M,
        HW: tl.constexpr,
        C_IN: tl.constexpr,
        N_OUT: tl.constexpr,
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
        for k0 in tl.static_range(0, C_IN, BLOCK_K):
            offs_k = k0 + tl.arange(0, BLOCK_K)
            mk = offs_k < C_IN
            au = tl.load(u_ptr + offs_m[:, None] * C_IN + offs_k[None, :], mask=mask_m[:, None] & mk[None, :], other=0.0)
            wu = tl.load(wu_ptr + offs_k[:, None] * N_OUT + offs_n[None, :], mask=mk[:, None] & mask_n[None, :], other=0.0)
            acc += tl.dot(au, wu)

            ad = tl.load(d_ptr + offs_m[:, None] * C_IN + offs_k[None, :], mask=mask_m[:, None] & mk[None, :], other=0.0)
            wd = tl.load(wd_ptr + offs_k[:, None] * N_OUT + offs_n[None, :], mask=mk[:, None] & mask_n[None, :], other=0.0)
            acc += tl.dot(ad, wd)

        bv = tl.load(b_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
        r_m = offs_m % HW
        cv = tl.load(cb_ptr + r_m[:, None] * N_OUT + offs_n[None, :], mask=mask_m[:, None] & mask_n[None, :], other=0.0).to(tl.float32)
        acc += bv[None, :] + cv
        tl.store(y_ptr + offs_m[:, None] * N_OUT + offs_n[None, :], acc.to(y_ptr.dtype.element_ty), mask=mask_m[:, None] & mask_n[None, :])

    @triton.jit
    def _coef_readout_fused_neg_kernel(
        hid_ptr,     # [M, C_IN] contiguous
        neg_ptr,     # [M, C_IN] contiguous
        w_cr_ptr,    # [C_IN, N_OUT] contiguous
        w_neg64_ptr, # [C_IN, 64] contiguous (cols 0..31 = w_neg, cols 32..63 = 0)
        b_cr_ptr,    # [N_OUT] float32
        y_ptr,       # [M, N_OUT] contiguous
        M,
        C_IN: tl.constexpr,
        N_OUT: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid = tl.program_id(0)
        num_pid_n = tl.cdiv(N_OUT, 64)
        pid_m = pid // num_pid_n
        pid_n = pid % num_pid_n

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * 64 + tl.arange(0, 64)
        mask_m = offs_m < M
        mask_n = offs_n < N_OUT

        acc = tl.zeros((BLOCK_M, 64), dtype=tl.float32)
        if pid_n == 0:
            offs_64 = tl.arange(0, 64)
            for k0 in tl.static_range(0, C_IN, BLOCK_K):
                offs_k = k0 + tl.arange(0, BLOCK_K)
                mk = offs_k < C_IN
                ah = tl.load(hid_ptr + offs_m[:, None] * C_IN + offs_k[None, :], mask=mask_m[:, None] & mk[None, :], other=0.0)
                wc = tl.load(w_cr_ptr + offs_k[:, None] * N_OUT + offs_n[None, :], mask=mk[:, None] & mask_n[None, :], other=0.0)
                acc += tl.dot(ah, wc)

                an = tl.load(neg_ptr + offs_m[:, None] * C_IN + offs_k[None, :], mask=mask_m[:, None] & mk[None, :], other=0.0)
                wn = tl.load(w_neg64_ptr + offs_k[:, None] * 64 + offs_64[None, :], mask=mk[:, None], other=0.0)
                acc += tl.dot(an, wn)
        else:
            for k0 in tl.static_range(0, C_IN, BLOCK_K):
                offs_k = k0 + tl.arange(0, BLOCK_K)
                mk = offs_k < C_IN
                ah = tl.load(hid_ptr + offs_m[:, None] * C_IN + offs_k[None, :], mask=mask_m[:, None] & mk[None, :], other=0.0)
                wc = tl.load(w_cr_ptr + offs_k[:, None] * N_OUT + offs_n[None, :], mask=mk[:, None] & mask_n[None, :], other=0.0)
                acc += tl.dot(ah, wc)

        if HAS_BIAS:
            bv = tl.load(b_cr_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
            acc += bv[None, :]
        tl.store(y_ptr + offs_m[:, None] * N_OUT + offs_n[None, :], acc.to(y_ptr.dtype.element_ty), mask=mask_m[:, None] & mask_n[None, :])


def bilinear_gather_nchw_1(feat_nchw: torch.Tensor, px: torch.Tensor, py: torch.Tensor, scale_x: float, scale_y: float) -> torch.Tensor:
    """Zero-transpose L1-resident bilinear gather directly on `[1, C, H, W]` CPU tensors.

    Avoids full-map `permute(0,2,3,1).contiguous()` and `torch.cat` (~0.66ms saved per frame on CPU!).
    `px`, `py`: `[M, T]`. Returns `[M, T, C]`.
    """
    _, c, h, w = feat_nchw.shape
    m, t = px.shape
    u = (px * scale_x - 0.5).clamp(0.0, float(w - 1))
    v = (py * scale_y - 0.5).clamp(0.0, float(h - 1))
    x0 = u.floor().long()
    y0 = v.floor().long()
    x1 = (x0 + 1).clamp(max=w - 1)
    y1 = (y0 + 1).clamp(max=h - 1)
    wx = (u - x0.float()).reshape(1, m * t)
    wy = (v - y0.float()).reshape(1, m * t)

    flat = feat_nchw.reshape(c, h * w)
    i00 = (y0 * w + x0).reshape(-1)
    i01 = (y0 * w + x1).reshape(-1)
    i10 = (y1 * w + x0).reshape(-1)
    i11 = (y1 * w + x1).reshape(-1)

    p00 = flat.index_select(1, i00)
    p01 = flat.index_select(1, i01)
    p10 = flat.index_select(1, i10)
    p11 = flat.index_select(1, i11)

    top = p00 + wx * (p01 - p00)
    bot = p10 + wx * (p11 - p10)
    return (top + wy * (bot - top)).T.contiguous().view(m, t, c)


def bilinear_gather_pair_nchw_1(
    feat_a_nchw: torch.Tensor,
    feat_b_nchw: torch.Tensor,
    px: torch.Tensor,
    py: torch.Tensor,
    scale_x: float,
    scale_y: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Shared-index zero-transpose bilinear gather on two co-registered `[1, C, H, W]` CPU maps."""
    _, ca, h, w = feat_a_nchw.shape
    cb = feat_b_nchw.shape[1]
    m, t = px.shape
    u = (px * scale_x - 0.5).clamp(0.0, float(w - 1))
    v = (py * scale_y - 0.5).clamp(0.0, float(h - 1))
    x0 = u.floor().long()
    y0 = v.floor().long()
    x1 = (x0 + 1).clamp(max=w - 1)
    y1 = (y0 + 1).clamp(max=h - 1)
    wx = (u - x0.float()).reshape(1, m * t)
    wy = (v - y0.float()).reshape(1, m * t)

    i00 = (y0 * w + x0).reshape(-1)
    i01 = (y0 * w + x1).reshape(-1)
    i10 = (y1 * w + x0).reshape(-1)
    i11 = (y1 * w + x1).reshape(-1)

    fa = feat_a_nchw.reshape(ca, h * w)
    a00, a01, a10, a11 = fa.index_select(1, i00), fa.index_select(1, i01), fa.index_select(1, i10), fa.index_select(1, i11)
    atop = a00 + wx * (a01 - a00)
    abot = a10 + wx * (a11 - a10)
    out_a = (atop + wy * (abot - atop)).T.contiguous().view(m, t, ca)

    fb = feat_b_nchw.reshape(cb, h * w)
    b00, b01, b10, b11 = fb.index_select(1, i00), fb.index_select(1, i01), fb.index_select(1, i10), fb.index_select(1, i11)
    btop = b00 + wx * (b01 - b00)
    bbot = b10 + wx * (b11 - b10)
    out_b = (btop + wy * (bbot - btop)).T.contiguous().view(m, t, cb)
    return out_a, out_b


def _invert_dcls_floor(t_logit: float, margins: tuple[float, ...], sign_splits: tuple[bool, ...]) -> float:
    """Exact monotone bisection inverse for 1- or 2-stage `sign_split_dcls` upper envelope."""
    tot_m = sum(m for m in margins if m > 0.0)
    if tot_m <= 0.0 or not any(sign_splits):
        return t_logit - tot_m
    lo = t_logit - tot_m
    hi = t_logit
    for _ in range(28):
        mid = 0.5 * (lo + hi)
        cur = mid
        for mg, ss in zip(margins, sign_splits):
            if mg <= 0.0:
                continue
            if ss:
                z = 2.0 * (cur + 2.2)
                fg = 1.0 / (1.0 + math.exp(-z)) if z >= -40.0 else 0.0
                cur = cur + fg * mg
            else:
                cur = cur + mg
        if cur >= t_logit:
            hi = mid
        else:
            lo = mid
    return lo


def bilinear_gather_nhwc(feat_nhwc: torch.Tensor, b_idx: torch.Tensor, px: torch.Tensor, py: torch.Tensor, scale_x: float, scale_y: float) -> torch.Tensor:
    """Fast border-clamped bilinear gather on NHWC tensor `[B, H, W, C]` without grid_sample overhead.

    `px`, `py`: `[M, T]`, `b_idx`: `[M]` (or None when `B == 1`). Returns `[M, T, C]`.
    """
    _, h, w, c = feat_nhwc.shape
    u = (px * scale_x - 0.5).clamp(0.0, float(w - 1))
    v = (py * scale_y - 0.5).clamp(0.0, float(h - 1))
    x0 = u.floor().long()
    y0 = v.floor().long()
    x1 = (x0 + 1).clamp(max=w - 1)
    y1 = (y0 + 1).clamp(max=h - 1)
    wx = (u - x0.float()).unsqueeze(-1)
    wy = (v - y0.float()).unsqueeze(-1)

    flat = feat_nhwc.reshape(-1, c)
    hw = h * w
    base = (b_idx[:, None] * hw) if (b_idx is not None and feat_nhwc.shape[0] > 1) else 0
    i00 = (base + y0 * w + x0).reshape(-1)
    i01 = (base + y0 * w + x1).reshape(-1)
    i10 = (base + y1 * w + x0).reshape(-1)
    i11 = (base + y1 * w + x1).reshape(-1)

    m, t = px.shape
    p00 = flat.index_select(0, i00).view(m, t, c)
    p01 = flat.index_select(0, i01).view(m, t, c)
    p10 = flat.index_select(0, i10).view(m, t, c)
    p11 = flat.index_select(0, i11).view(m, t, c)

    top = p00 + wx * (p01 - p00)
    bot = p10 + wx * (p11 - p10)
    return top + wy * (bot - top)


class FastVernierAlign(nn.Module):
    """Operator-commuted & Triton register-fused drop-in replacement for DeployedVernierAlign."""

    def __init__(self, src_deployed_vernier: nn.Module):
        super().__init__()
        self.passes = src_deployed_vernier.passes
        self.bins = src_deployed_vernier.bins
        self.sign_split_dcls = src_deployed_vernier.sign_split_dcls
        self.budgets = src_deployed_vernier.budgets

        self.register_buffer("tau", src_deployed_vernier.tau.clone(), persistent=False)
        self.register_buffer("nu", src_deployed_vernier.nu.clone(), persistent=False)
        self.register_buffer("dfl_grid", src_deployed_vernier.dfl_grid.clone(), persistent=False)
        self.register_buffer("strides_3", src_deployed_vernier.strides_3.clone(), persistent=False)

        # Build 1x1 Conv2d [24, 32, 1, 1] for operator-commuted prototype pre-projection!
        # src.w_pr is [3, 32, 8] (transposed weight), src.b_pr is [3, 1, 8]
        w_pr_3 = src_deployed_vernier.w_pr.detach()  # [3, 32, 8]
        b_pr_3 = src_deployed_vernier.b_pr.detach()  # [3, 1, 8]
        w_conv = w_pr_3.permute(0, 2, 1).reshape(24, 32, 1, 1).contiguous()
        b_conv = b_pr_3.reshape(24).contiguous()
        self.vis_preproj = nn.Conv2d(32, 24, 1, bias=True).to(device=w_conv.device, dtype=w_conv.dtype)
        self.vis_preproj.weight.data.copy_(w_conv)
        self.vis_preproj.bias.data.copy_(b_conv)
        for p in self.vis_preproj.parameters():
            p.requires_grad_(False)

        for name in ("w_pr", "b_pr", "w_e0", "b_e0", "w_e2", "b_e2", "w_b0", "b_b0", "w_b2", "b_b2", "w_vd", "b_vd", "w_ao", "b_ao"):
            setattr(self, name, nn.Parameter(getattr(src_deployed_vernier, name).detach().clone(), requires_grad=False))
        self._typed_cache: dict[tuple[int, torch.dtype], tuple[torch.Tensor, ...]] = {}
        self._hyper_w_cache: dict[int, tuple[torch.Tensor, ...]] = {}

    def _apply(self, fn):
        super()._apply(fn)
        for name in ("tau", "nu", "dfl_grid", "strides_3"):
            buf = getattr(self, name, None)
            if buf is not None and buf.dtype != torch.float32:
                setattr(self, name, buf.float())
        return self

    def _get_typed_weights(self, dtype: torch.dtype) -> tuple[torch.Tensor, ...]:
        key = (self.w_e0.data_ptr(), dtype)
        cached = self._typed_cache.get(key)
        if cached is not None:
            return cached
        dev = self.w_e0.device
        h_e = int(self.w_e0.shape[2])
        h_e_pad = max(32, triton.next_power_of_2(h_e)) if HAS_TRITON else h_e
        h_b = int(self.w_b0.shape[2])
        h_b_pad = max(32, triton.next_power_of_2(h_b)) if HAS_TRITON else h_b
        bins_pad = max(8, triton.next_power_of_2(self.bins)) if HAS_TRITON else self.bins
        vd_cols = 4 * bins_pad
        c_ao = int(self.w_ao.shape[2])
        ao_cols = max(64, triton.next_power_of_2(c_ao)) if HAS_TRITON else c_ao

        w_e0_pad = torch.zeros((3, 128, h_e_pad), device=dev, dtype=dtype)
        w_e0_pad[:, :100, :h_e].copy_(self.w_e0.detach().to(dtype=dtype))
        b_e0_pad = torch.zeros((3, h_e_pad), device=dev, dtype=torch.float32)
        b_e0_pad[:, :h_e].copy_(self.b_e0.detach().float().squeeze(1))

        w_e2_pad = torch.zeros((3, h_e_pad, 32), device=dev, dtype=dtype)
        w_e2_pad[:, :h_e, :24].copy_(self.w_e2.detach().to(dtype=dtype))
        b_e2_pad = torch.zeros((3, 32), device=dev, dtype=torch.float32)
        b_e2_pad[:, :24].copy_(self.b_e2.detach().float().squeeze(1))

        w_b0_pad = torch.zeros((3, 192, h_b_pad), device=dev, dtype=dtype)
        w_b0_pad[:, :159, :h_b].copy_(self.w_b0.detach().to(dtype=dtype))
        b_b0_pad = torch.zeros((3, h_b_pad), device=dev, dtype=torch.float32)
        b_b0_pad[:, :h_b].copy_(self.b_b0.detach().float().squeeze(1))

        w_b2_pad = torch.zeros((3, h_b_pad, h_b_pad), device=dev, dtype=dtype)
        w_b2_pad[:, :h_b, :h_b].copy_(self.w_b2.detach().to(dtype=dtype))
        b_b2_pad = torch.zeros((3, h_b_pad), device=dev, dtype=torch.float32)
        b_b2_pad[:, :h_b].copy_(self.b_b2.detach().float().squeeze(1))

        w_vd_pad = torch.zeros((3, h_b_pad, vd_cols), device=dev, dtype=dtype)
        b_vd_pad = torch.full((3, vd_cols), -1.0e20, device=dev, dtype=torch.float32)
        w_vd_src = self.w_vd.detach().to(dtype=dtype)
        b_vd_src = self.b_vd.detach().float().squeeze(1)
        for s in range(4):
            w_vd_pad[:, :h_b, s * bins_pad : s * bins_pad + self.bins].copy_(
                w_vd_src[:, :, s * self.bins : (s + 1) * self.bins]
            )
            b_vd_pad[:, s * bins_pad : s * bins_pad + self.bins].copy_(
                b_vd_src[:, s * self.bins : (s + 1) * self.bins]
            )

        w_ao_pad = torch.zeros((3, h_b_pad, ao_cols), device=dev, dtype=dtype)
        w_ao_pad[:, :h_b, :c_ao].copy_(self.w_ao.detach().to(dtype=dtype))
        b_ao_pad = torch.zeros((3, ao_cols), device=dev, dtype=torch.float32)
        b_ao_pad[:, :c_ao].copy_(self.b_ao.detach().float().squeeze(1))

        grid_pad = torch.zeros((bins_pad,), device=dev, dtype=torch.float32)
        grid_pad[: self.bins].copy_(self.dfl_grid.detach().float())

        vals = (
            w_e0_pad,
            b_e0_pad,
            w_e2_pad,
            b_e2_pad,
            w_b0_pad,
            b_b0_pad,
            w_b2_pad,
            b_b2_pad,
            w_vd_pad,
            b_vd_pad,
            w_ao_pad,
            b_ao_pad,
            grid_pad,
        )
        if len(self._typed_cache) >= 4:
            self._typed_cache.clear()
        self._typed_cache[key] = vals
        return vals

    def _get_hyper_f32_weights(self) -> tuple[torch.Tensor, ...]:
        dev = self.w_e0.device
        key = int(self.w_e0.data_ptr())
        cached = self._hyper_w_cache.get(key)
        if cached is not None:
            return cached
        h_e = int(self.w_e0.shape[2])
        h_b = int(self.w_b0.shape[2])
        vd_tot = 4 * int(self.bins)
        c_ao = int(self.w_ao.shape[2])

        w_e0_f = torch.zeros((3, 100, 64), device=dev, dtype=torch.float32)
        w_e0_f[:, :, :h_e].copy_(self.w_e0.detach().float())
        b_e0_f = torch.zeros((3, 64), device=dev, dtype=torch.float32)
        b_e0_f[:, :h_e].copy_(self.b_e0.detach().float().squeeze(1))

        w_e2_f = torch.zeros((3, 64, 32), device=dev, dtype=torch.float32)
        w_e2_f[:, :h_e, :24].copy_(self.w_e2.detach().float())
        b_e2_f = torch.zeros((3, 32), device=dev, dtype=torch.float32)
        b_e2_f[:, :24].copy_(self.b_e2.detach().float().squeeze(1))

        w_b0_f = torch.zeros((3, 160, 64), device=dev, dtype=torch.float32)
        w_b0_f[:, :159, :h_b].copy_(self.w_b0.detach().float())
        b_b0_f = torch.zeros((3, 64), device=dev, dtype=torch.float32)
        b_b0_f[:, :h_b].copy_(self.b_b0.detach().float().squeeze(1))

        w_b2_f = torch.zeros((3, 64, 64), device=dev, dtype=torch.float32)
        w_b2_f[:, :h_b, :h_b].copy_(self.w_b2.detach().float())
        b_b2_f = torch.zeros((3, 64), device=dev, dtype=torch.float32)
        b_b2_f[:, :h_b].copy_(self.b_b2.detach().float().squeeze(1))

        w_vd_f = torch.zeros((3, 64, 64), device=dev, dtype=torch.float32)
        w_vd_f[:, :h_b, :vd_tot].copy_(self.w_vd.detach().float())
        b_vd_f = torch.zeros((3, 64), device=dev, dtype=torch.float32)
        b_vd_f[:, :vd_tot].copy_(self.b_vd.detach().float().squeeze(1))

        w_ao_f = torch.zeros((3, 64, 64), device=dev, dtype=torch.float32)
        w_ao_f[:, :h_b, :c_ao].copy_(self.w_ao.detach().float())
        b_ao_f = torch.zeros((3, 64), device=dev, dtype=torch.float32)
        b_ao_f[:, :c_ao].copy_(self.b_ao.detach().float().squeeze(1))

        grid_f = self.dfl_grid.detach().float().contiguous()
        vals = (
            w_e0_f, b_e0_f, w_e2_f, b_e2_f,
            w_b0_f, b_b0_f, w_b2_f, b_b2_f,
            w_vd_f, b_vd_f, w_ao_f, b_ao_f,
            grid_f,
        )
        self._hyper_w_cache[key] = vals
        return vals

    @staticmethod
    def _baddbmm(bias: torch.Tensor, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        return torch.baddbmm(bias.to(dtype=x.dtype), x, weight.to(dtype=x.dtype))

    def forward_v3_inplace(
        self,
        geo_reds: list[torch.Tensor],
        prototypes: torch.Tensor,
        pv56: torch.Tensor | None,
        out_boxes: torch.Tensor,
        out_logits: torch.Tensor,
        out_coefs: torch.Tensor,
        cls_amax: torch.Tensor,
        amax_views: list[torch.Tensor],
        hws: list[tuple[int, int]],
        flat_hws: list[int],
        img_w: int,
        img_h: int,
        update_amax: bool = True,
    ) -> torch.Tensor | None:
        """Zero-sync Silicon-Zero v3.5 Vernier refiner (11 kernel launches across 2 passes vs 194)."""
        b, hw_tot, _ = out_boxes.shape
        c_cls = int(out_logits.shape[-1])
        act_dtype = out_coefs.dtype
        hp, wp = int(prototypes.shape[-2]), int(prototypes.shape[-1])
        dev = out_boxes.device

        ks = [min(self.budgets[l], flat_hws[l]) for l in range(3)]
        k0, k1, k2 = ks
        k_max = max(ks)
        bk = b * k_max

        off0 = 0
        off1 = flat_hws[0]
        off2 = flat_hws[0] + flat_hws[1]

        has_idx0 = k0 < flat_hws[0]
        has_idx1 = k1 < flat_hws[1]
        has_idx2 = k2 < flat_hws[2]
        if max(flat_hws) <= 8192 and (has_idx0 or has_idx1 or has_idx2):
            idx0 = torch.empty((b, k0), device=dev, dtype=torch.int64) if has_idx0 else None
            idx1 = torch.empty((b, k1), device=dev, dtype=torch.int64) if has_idx1 else None
            idx2 = torch.empty((b, k2), device=dev, dtype=torch.int64) if has_idx2 else None
            dummy_i64 = idx0 if idx0 is not None else (idx1 if idx1 is not None else idx2)
            idx0 = idx0 if idx0 is not None else dummy_i64
            idx1 = idx1 if idx1 is not None else dummy_i64
            idx2 = idx2 if idx2 is not None else dummy_i64
            _bit_topk_3lvl_kernel[(b, 3)](
                cls_amax,
                idx0,
                idx1,
                idx2,
                hw_tot,
                off0,
                off1,
                off2,
                N0=flat_hws[0],
                N1=flat_hws[1],
                N2=flat_hws[2],
                K0=k0,
                K1=k1,
                K2=k2,
                HAS_IDX0=has_idx0,
                HAS_IDX1=has_idx1,
                HAS_IDX2=has_idx2,
                IS_FP16=(cls_amax.dtype == torch.float16),
                num_warps=8,
            )
        else:
            idx0 = amax_views[0].topk(k0, dim=1).indices if has_idx0 else out_boxes
            idx1 = amax_views[1].topk(k1, dim=1).indices if has_idx1 else out_boxes
            idx2 = amax_views[2].topk(k2, dim=1).indices if has_idx2 else out_boxes

        if pv56 is not None:
            pv_nhwc = pv56.permute(0, 2, 3, 1).contiguous()
            vis_nhwc = pv_nhwc
            fused_pv56 = True
        else:
            pv_nhwc = prototypes.permute(0, 2, 3, 1).contiguous()
            vis_proto = self.vis_preproj(prototypes.to(dtype=act_dtype))
            vis_nhwc = vis_proto.permute(0, 2, 3, 1).contiguous()
            fused_pv56 = False

        h_e = int(self.w_e0.shape[2])
        h_b = int(self.w_b0.shape[2])
        c_ao = int(self.w_ao.shape[2])
        scale_x = float(wp) / float(img_w)
        scale_y = float(hp) / float(img_h)
        g0, g1, g2 = geo_reds
        (h0, w0), (h1, w1), (h2, w2) = hws

        hyper_lib = (
            load_cuda_hyper_tail(dev)
            if (act_dtype in (torch.float16, torch.float32) and h_e <= 64 and h_b <= 64 and 4 * self.bins <= 64 and c_ao == 33)
            else None
        )
        if hyper_lib is not None:
            (
                w_e0_f, b_e0_f, w_e2_f, b_e2_f,
                w_b0_f, b_b0_f, w_b2_f, b_b2_f,
                w_vd_f, b_vd_f, w_ao_f, b_ao_f,
                grid_f,
            ) = self._get_hyper_f32_weights()
            stream_ptr = torch.cuda.current_stream(dev).cuda_stream
            hyper_lib.sparrow_launch_vernier_2pass(
                1 if act_dtype == torch.float16 else 0,
                1 if fused_pv56 else 0,
                pv_nhwc.data_ptr(),
                vis_nhwc.data_ptr(),
                g0.data_ptr(), g0.stride(0), g0.stride(1), g0.stride(2), g0.stride(3), h0, w0,
                g1.data_ptr(), g1.stride(0), g1.stride(1), g1.stride(2), g1.stride(3), h1, w1,
                g2.data_ptr(), g2.stride(0), g2.stride(1), g2.stride(2), g2.stride(3), h2, w2,
                idx0.data_ptr() if has_idx0 else 0,
                idx1.data_ptr() if has_idx1 else 0,
                idx2.data_ptr() if has_idx2 else 0,
                out_boxes.data_ptr(),
                out_logits.data_ptr(),
                out_coefs.data_ptr(),
                cls_amax.data_ptr(),
                w_e0_f.data_ptr(), b_e0_f.data_ptr(), w_e2_f.data_ptr(), b_e2_f.data_ptr(),
                w_b0_f.data_ptr(), b_b0_f.data_ptr(), w_b2_f.data_ptr(), b_b2_f.data_ptr(),
                w_vd_f.data_ptr(), b_vd_f.data_ptr(), w_ao_f.data_ptr(), b_ao_f.data_ptr(),
                grid_f.data_ptr(),
                b, hw_tot, off0, off1, off2,
                k_max, k0, k1, k2,
                1 if has_idx0 else 0, 1 if has_idx1 else 0, 1 if has_idx2 else 0,
                hp, wp, scale_x, scale_y,
                int(self.passes), int(self.bins), h_e, h_b, c_cls,
                1 if self.sign_split_dcls else 0,
                1 if update_amax else 0,
                stream_ptr,
            )
            return pv_nhwc

        cur_box = torch.empty((3, b, k_max, 4), device=dev, dtype=torch.float32)
        sel_coef = torch.empty((3, b, k_max, 32), device=dev, dtype=torch.float32)

        _vernier_gather_init_kernel[(3 * bk,)](
            out_boxes,
            out_coefs,
            idx0,
            idx1,
            idx2,
            cur_box,
            sel_coef,
            hw_tot,
            off0,
            off1,
            off2,
            B=b,
            K_max=k_max,
            K0=k0,
            K1=k1,
            K2=k2,
            HAS_IDX0=has_idx0,
            HAS_IDX1=has_idx1,
            HAS_IDX2=has_idx2,
            num_warps=1,
        )

        (
            w_e0_pad,
            b_e0_pad,
            w_e2_pad,
            b_e2_pad,
            w_b0_pad,
            b_b0_pad,
            w_b2_pad,
            b_b2_pad,
            w_vd_pad,
            b_vd_pad,
            w_ao_pad,
            b_ao_pad,
            grid_pad,
        ) = self._get_typed_weights(act_dtype)
        h_e_pad = int(w_e0_pad.shape[2])
        h_b_pad = int(w_b0_pad.shape[2])
        bins_pad = int(grid_pad.shape[0])
        vd_cols = 4 * bins_pad

        n_rows_e = bk * 4
        e_feat = torch.empty((3, n_rows_e, 100), device=dev, dtype=act_dtype)
        e_enc_4 = torch.empty((3, n_rows_e, 24), device=dev, dtype=act_dtype)
        e_enc = e_enc_4.view(3, bk, 96)
        joint_in = torch.empty((3, bk, 159), device=dev, dtype=act_dtype)
        aux_all = torch.empty((3, bk, c_ao), device=dev, dtype=act_dtype)

        for p in range(self.passes):
            pass_scale = float(0.5 ** p)
            _vernier_caliper_v3_kernel[(3 * n_rows_e,)](
                pv_nhwc,
                vis_nhwc,
                cur_box,
                sel_coef,
                e_feat,
                B=b,
                K=k_max,
                Hp=hp,
                Wp=wp,
                scale_x=scale_x,
                scale_y=scale_y,
                pass_scale=pass_scale,
                FUSED_PV56=fused_pv56,
                num_warps=1,
            )

            _vernier_edge_mlp_kernel[(3, triton.cdiv(n_rows_e, 64))](
                e_feat,
                w_e0_pad,
                b_e0_pad,
                w_e2_pad,
                b_e2_pad,
                e_enc_4,
                n_rows_e,
                H_V=h_e,
                H_PAD=h_e_pad,
                num_warps=4,
            )

            _vernier_geo5_meta_cat_kernel[(3 * bk,)](
                e_enc,
                cur_box,
                g0,
                g1,
                g2,
                g0.stride(0),
                g0.stride(1),
                g0.stride(2),
                g0.stride(3),
                g1.stride(0),
                g1.stride(1),
                g1.stride(2),
                g1.stride(3),
                g2.stride(0),
                g2.stride(1),
                g2.stride(2),
                g2.stride(3),
                joint_in,
                float(p),
                B=b,
                K=k_max,
                H0=h0,
                W0=w0,
                H1=h1,
                W1=w1,
                H2=h2,
                W2=w2,
                E_DIM=96,
                C_GEO_OFF=0,
                num_warps=1,
            )

            _vernier_box_mlp_step_kernel[(3, triton.cdiv(bk, 64))](
                joint_in,
                w_b0_pad,
                b_b0_pad,
                w_b2_pad,
                b_b2_pad,
                w_vd_pad,
                b_vd_pad,
                w_ao_pad,
                b_ao_pad,
                grid_pad,
                cur_box,
                aux_all,
                bk,
                pass_scale,
                H_B=h_b,
                H_PAD=h_b_pad,
                BINS_PAD=bins_pad,
                VD_COLS=vd_cols,
                C_AO=c_ao,
                IS_LAST=(p == self.passes - 1),
                num_warps=4,
            )

        _vernier_commit_scatter_kernel[(3 * bk,)](
            cur_box,
            aux_all,
            idx0,
            idx1,
            idx2,
            out_boxes,
            out_logits,
            out_coefs,
            cls_amax,
            hw_tot,
            off0,
            off1,
            off2,
            B=b,
            K_max=k_max,
            K0=k0,
            K1=k1,
            K2=k2,
            C_cls=c_cls,
            SIGN_SPLIT=self.sign_split_dcls,
            HAS_IDX0=has_idx0,
            HAS_IDX1=has_idx1,
            HAS_IDX2=has_idx2,
            UPDATE_AMAX=update_amax,
            num_warps=1,
        )
        return pv_nhwc if fused_pv56 else pv_nhwc

    def forward(
        self,
        geo_reds: list[torch.Tensor],
        proto_src: torch.Tensor,
        boxes: list[torch.Tensor],
        cls_logits: list[torch.Tensor],
        coefs: list[torch.Tensor],
        img_w: int,
        img_h: int,
        cls_amaxs: list[torch.Tensor] | None = None,
        proto_nhwc: torch.Tensor | None = None,
        inplace: bool = False,
    ):
        b = boxes[0].shape[0]
        c_dim = coefs[0].shape[-1]
        act_dtype = geo_reds[0].dtype
        hp, wp = int(proto_src.shape[-2]), int(proto_src.shape[-1])

        ks = [min(self.budgets[l], int(boxes[l].shape[1])) for l in range(3)]
        k_max = max(ks)

        sel_indices, box_list, coef_list = [], [], []
        for l in range(3):
            hw = int(boxes[l].shape[1])
            kl = ks[l]
            if kl < hw:
                amax_l = cls_amaxs[l] if cls_amaxs is not None else cls_logits[l].amax(dim=-1)
                idx = amax_l.topk(kl, dim=1).indices
                sel_indices.append(idx)
                cb = boxes[l].gather(1, idx.unsqueeze(-1).expand(-1, -1, 4))
                sc = coefs[l].gather(1, idx.unsqueeze(-1).expand(-1, -1, c_dim)).float()
            else:
                sel_indices.append(None)
                cb = boxes[l]
                sc = coefs[l].float()
            if kl < k_max:
                pad = k_max - kl
                cb = torch.cat((cb, cb[:, :1].expand(-1, pad, -1)), dim=1)
                sc = torch.cat((sc, sc[:, :1].expand(-1, pad, -1)), dim=1)
            box_list.append(cb)
            coef_list.append(sc)

        cur_box = torch.stack(box_list, dim=0).float().contiguous()   # [3, B, K_max, 4]
        sel_coef = torch.stack(coef_list, dim=0).float().contiguous() # [3, B, K_max, 32]
        bk = b * k_max
        inv_w, inv_h = 2.0 / img_w, 2.0 / img_h

        # Operator Commutativity: project 160x160 prototypes ONCE (32 -> 24) before the 2-pass loop!
        vis_proto = self.vis_preproj(proto_src.to(dtype=act_dtype))

        use_triton = HAS_TRITON and proto_src.is_cuda and c_dim == 32
        if use_triton:
            if proto_nhwc is None:
                proto_nhwc = proto_src.permute(0, 2, 3, 1).contiguous()
            vis_nhwc = vis_proto.permute(0, 2, 3, 1).contiguous()
            scale_x = float(wp) / float(img_w)
            scale_y = float(hp) / float(img_h)
            grid_triton = (3 * bk * 4,)

        h_vec = None
        for p in range(self.passes):
            x1, y1, x2, y2 = cur_box.unbind(-1)
            bw = (x2 - x1).clamp(min=2.0)
            bh = (y2 - y1).clamp(min=2.0)
            pass_scale = 0.5 ** p
            sx = (0.045 * bw).clamp(min=2.5, max=9.0) * pass_scale
            sy = (0.045 * bh).clamp(min=2.5, max=9.0) * pass_scale
            step_ltrb = torch.stack((sx, sy, sx, sy), dim=-1)

            if use_triton:
                e_feat = torch.empty((3, bk * 4, 100), device=proto_src.device, dtype=act_dtype)
                _vernier_caliper_fused_kernel[grid_triton](
                    proto_nhwc,
                    vis_nhwc,
                    cur_box,
                    sel_coef,
                    e_feat,
                    B=b,
                    K=k_max,
                    Hp=hp,
                    Wp=wp,
                    scale_x=scale_x,
                    scale_y=scale_y,
                    pass_scale=float(pass_scale),
                    num_warps=1,
                )
            else:
                tx = x1[..., None, None] + self.tau[None, None, None, :, None] * bw[..., None, None]
                ty = y1[..., None, None] + self.tau[None, None, None, :, None] * bh[..., None, None]
                nx_l = (x1[..., None, None] - self.nu[None, None, None, None, :] * sx[..., None, None]).expand(-1, -1, -1, 3, -1)
                ny_l = ty.expand(-1, -1, -1, -1, 5)
                nx_t = tx.expand(-1, -1, -1, -1, 5)
                ny_t = (y1[..., None, None] - self.nu[None, None, None, None, :] * sy[..., None, None]).expand(-1, -1, -1, 3, -1)
                nx_r = (x2[..., None, None] + self.nu[None, None, None, None, :] * sx[..., None, None]).expand(-1, -1, -1, 3, -1)
                ny_b = (y2[..., None, None] + self.nu[None, None, None, None, :] * sy[..., None, None]).expand(-1, -1, -1, 3, -1)
                px = torch.stack((nx_l, nx_t, nx_r, nx_t), dim=3)
                py = torch.stack((ny_l, ny_t, ny_l, ny_b), dim=3)
                v_grid = (
                    torch.stack((px * inv_w - 1.0, py * inv_h - 1.0), dim=-1)
                    .reshape(3, b, k_max, 60, 2)
                    .transpose(0, 1)
                    .reshape(b, 3 * k_max, 60, 2)
                )
                # Sample in float32 on non-Triton fallback
                sp = F.grid_sample(proto_src.float(), v_grid, mode="bilinear", padding_mode="border", align_corners=False)
                sp_3 = sp.reshape(b, c_dim, 3, k_max, 60).permute(2, 0, 3, 4, 1).contiguous()
                m_logit = torch.bmm(sp_3.float().view(3 * bk, 60, c_dim), sel_coef.view(3 * bk, c_dim, 1)).view(3, bk, 60, 1)
                p_vis = self._baddbmm(self.b_pr, sp_3.to(dtype=act_dtype).view(3, bk * 60, c_dim), self.w_pr).view(3, bk, 60, 8)
                m_act = torch.cat((m_logit.sigmoid(), torch.tanh(0.25 * m_logit)), dim=-1).to(dtype=act_dtype)
                e_tap = torch.cat((m_act, p_vis), dim=-1).view(3, bk, 4, 3, 5, 10)
                e_feat = torch.cat((e_tap.amax(dim=3), e_tap.mean(dim=3)), dim=-1).view(3, bk * 4, 100)

            e_h = F.silu(self._baddbmm(self.b_e0, e_feat, self.w_e0), inplace=True)
            e_enc = F.silu(self._baddbmm(self.b_e2, e_h, self.w_e2), inplace=True).view(3, bk, 96)

            xc, yc = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
            gx = torch.stack((xc, x1, xc, x2, xc), dim=-1) * inv_w - 1.0
            gy = torch.stack((yc, yc, y1, yc, y2), dim=-1) * inv_h - 1.0
            g_grid = torch.stack((gx, gy), dim=-1).to(dtype=act_dtype)

            gs = [
                F.grid_sample(geo_reds[l], g_grid[l], mode="bilinear", padding_mode="border", align_corners=False)
                for l in range(3)
            ]
            g_all = torch.stack(gs, dim=0).permute(0, 1, 3, 4, 2).reshape(3, bk, 60)

            meta = (
                torch.stack(((bw / self.strides_3).log(), (bh / self.strides_3).log(), torch.full_like(bw, float(p))), dim=-1)
                .view(3, bk, 3)
                .to(dtype=act_dtype)
            )
            joint_in = torch.cat((e_enc, g_all, meta), dim=-1)
            bh0 = F.silu(self._baddbmm(self.b_b0, joint_in, self.w_b0), inplace=True)
            h_vec = F.silu(self._baddbmm(self.b_b2, bh0, self.w_b2), inplace=True)

            vdfl = self._baddbmm(self.b_vd, h_vec, self.w_vd).float().view(3, b, k_max, 4, self.bins)
            expected_nu = torch.matmul(vdfl.softmax(dim=-1), self.dfl_grid)
            delta_px = expected_nu * step_ltrb
            cur_box = torch.cat((cur_box[..., :2] - delta_px[..., :2], cur_box[..., 2:] + delta_px[..., 2:]), dim=-1).contiguous()

        aux_all = self._baddbmm(self.b_ao, h_vec, self.w_ao).view(3, b, k_max, 1 + c_dim)
        out_boxes, out_logits, out_coefs = [], [], []
        for l in range(3):
            kl = ks[l]
            cb_l = cur_box[l, :, :kl].to(dtype=boxes[l].dtype)
            aux_l = aux_all[l, :, :kl]
            d_cls = aux_l[..., :1].to(dtype=cls_logits[l].dtype)
            d_coef = aux_l[..., 1:].to(dtype=coefs[l].dtype)
            idx = sel_indices[l]
            if idx is not None:
                idx_4 = idx.unsqueeze(-1).expand(-1, -1, 4)
                idx_cls = idx.unsqueeze(-1).expand(-1, -1, cls_logits[l].shape[-1])
                cls_sub = cls_logits[l].gather(1, idx_cls)
                cls_new = _apply_dcls(cls_sub, d_cls, self.sign_split_dcls)
                idx_cf = idx.unsqueeze(-1).expand(-1, -1, c_dim)
                cf_new = coefs[l].gather(1, idx_cf) + d_coef
                if inplace:
                    boxes[l].scatter_(1, idx_4, cb_l)
                    cls_logits[l].scatter_(1, idx_cls, cls_new)
                    coefs[l].scatter_(1, idx_cf, cf_new)
                    if cls_amaxs is not None:
                        cls_amaxs[l].scatter_(1, idx, cls_new.amax(dim=-1))
                    b_out, c_out, cf_out = boxes[l], cls_logits[l], coefs[l]
                else:
                    b_out = boxes[l].scatter(1, idx_4, cb_l)
                    c_out = cls_logits[l].scatter(1, idx_cls, cls_new)
                    cf_out = coefs[l].scatter(1, idx_cf, cf_new)
            else:
                cls_new = _apply_dcls(cls_logits[l], d_cls, self.sign_split_dcls)
                if inplace:
                    boxes[l].copy_(cb_l)
                    cls_logits[l].copy_(cls_new)
                    coefs[l].add_(d_coef)
                    if cls_amaxs is not None:
                        cls_amaxs[l].copy_(cls_new.amax(dim=-1))
                    b_out, c_out, cf_out = boxes[l], cls_logits[l], coefs[l]
                else:
                    b_out = cb_l
                    c_out = cls_new
                    cf_out = coefs[l] + d_coef
            out_boxes.append(b_out)
            out_logits.append(c_out)
            out_coefs.append(cf_out)
        return out_boxes, out_logits, out_coefs


class FastProtoSolver(nn.Module):
    """Register-fused drop-in replacement for DeployedProtoSolver."""

    def __init__(self, src_solver: nn.Module):
        super().__init__()
        self.mask_dim = src_solver.mask_dim
        self.hidden = src_solver.hidden
        self.passes = src_solver.passes
        self.budgets = src_solver.budgets
        self.sign_split_dcls = src_solver.sign_split_dcls
        self.default_ks = src_solver.default_ks
        self.gs_scale = copy.deepcopy(src_solver.gs_scale) if src_solver.gs_scale is not None else None

        for buf in ("grid_u", "grid_v", "core_ring_w", "ring_core_w", "ring_w", "ring_mask", "eye3", "strides_3", "stride_vec0", "lvl_oh0"):
            self.register_buffer(buf, getattr(src_solver, buf).clone(), persistent=False)

        for par in ("w_sp", "w_spm", "w_c", "w_rms", "b_0"):
            setattr(self, par, nn.Parameter(getattr(src_solver, par).detach().contiguous().clone(), requires_grad=False))

        self.chan_tail = copy.deepcopy(src_solver.chan_tail)
        self.cross_body = copy.deepcopy(src_solver.cross_body)
        self.cross_coef = copy.deepcopy(src_solver.cross_coef)
        self.cls_out = copy.deepcopy(src_solver.cls_out)

        # Extract contiguous float32 buffers for register-fused Triton chan_mlp kernel
        ln_mod = self.chan_tail[0]
        lin_out = self.chan_tail[2]
        self.ln_eps = float(ln_mod.eps)
        self.pad_frac = float(-src_solver.grid_u[0].item())
        self.register_buffer("w_spm_f32", self.w_spm.detach().float().contiguous(), persistent=False)
        self.register_buffer("w_c_f32", self.w_c.detach().float().contiguous(), persistent=False)
        self.register_buffer("ln_w_f32", ln_mod.weight.detach().float().contiguous(), persistent=False)
        self.register_buffer("ln_b_f32", ln_mod.bias.detach().float().contiguous(), persistent=False)
        self.register_buffer("w_out_f32", lin_out.weight.detach().float().contiguous(), persistent=False)
        self.register_buffer("b_out_f32", lin_out.bias.detach().float().contiguous(), persistent=False)

        c_hid = int(self.w_sp.shape[0])
        w_sp_pad = torch.zeros((49, 32), device=self.w_sp.device, dtype=torch.float32)
        w_spm_pad = torch.zeros((49, 32), device=self.w_spm.device, dtype=torch.float32)
        if c_hid <= 32:
            w_sp_pad[:, :c_hid].copy_(self.w_sp.detach().float().t())
            w_spm_pad[:, :c_hid].copy_(self.w_spm.detach().float().t())
        self.register_buffer("w_sp_pad_f32", w_sp_pad, persistent=False)
        self.register_buffer("w_spm_pad_f32", w_spm_pad, persistent=False)
        self.register_buffer("b0_f32", self.b_0.detach().float().reshape(-1).contiguous(), persistent=False)
        self.register_buffer("w_rms_f32", self.w_rms.detach().float().reshape(-1).contiguous(), persistent=False)
        self.cb_ln_eps = float(self.cross_body[1].eps)
        self._typed_cache: dict[tuple[int, torch.dtype], tuple[torch.Tensor, ...]] = {}
        self._hyper_w_cache: dict[int, tuple[torch.Tensor, ...]] = {}

    def _apply(self, fn):
        super()._apply(fn)
        for name in (
            "w_sp_pad_f32",
            "w_spm_pad_f32",
            "b0_f32",
            "w_rms_f32",
            "w_spm_f32",
            "w_c_f32",
            "ln_w_f32",
            "ln_b_f32",
            "w_out_f32",
            "b_out_f32",
        ):
            buf = getattr(self, name, None)
            if buf is not None and buf.dtype != torch.float32:
                setattr(self, name, buf.float())
        return self

    def _get_typed_weights(self, dtype: torch.dtype) -> tuple[torch.Tensor, ...]:
        cb0: nn.Linear = self.cross_body[0]
        key = (cb0.weight.data_ptr(), dtype)
        cached = self._typed_cache.get(key)
        if cached is not None:
            return cached
        cb1: nn.LayerNorm = self.cross_body[1]
        cb3: nn.Linear = self.cross_body[3]
        cc: nn.Linear = self.cross_coef
        co: nn.Linear = self.cls_out

        dev = cb0.weight.device
        h_dim = int(self.hidden)
        h_pad = max(32, triton.next_power_of_2(h_dim)) if HAS_TRITON else h_dim

        w_cb0_pad = torch.zeros((256, h_pad), device=dev, dtype=dtype)
        w_cb0_pad[:203, :h_dim].copy_(cb0.weight.detach().t().to(dtype=dtype))
        b_cb0_pad = torch.zeros((h_pad,), device=dev, dtype=torch.float32)
        b_cb0_pad[:h_dim].copy_(cb0.bias.detach().float())

        ln_cb_w_pad = torch.zeros((h_pad,), device=dev, dtype=torch.float32)
        ln_cb_w_pad[:h_dim].copy_(cb1.weight.detach().float())
        ln_cb_b_pad = torch.zeros((h_pad,), device=dev, dtype=torch.float32)
        ln_cb_b_pad[:h_dim].copy_(cb1.bias.detach().float())

        w_cb3_pad = torch.zeros((h_pad, h_pad), device=dev, dtype=dtype)
        w_cb3_pad[:h_dim, :h_dim].copy_(cb3.weight.detach().t().to(dtype=dtype))
        b_cb3_pad = torch.zeros((h_pad,), device=dev, dtype=torch.float32)
        b_cb3_pad[:h_dim].copy_(cb3.bias.detach().float())

        w_cc_pad = torch.zeros((h_pad, 64), device=dev, dtype=dtype)
        w_cc_pad[:h_dim, :32].copy_(cc.weight.detach().t().to(dtype=dtype))
        b_cc_pad = torch.zeros((64,), device=dev, dtype=torch.float32)
        b_cc_pad[:32].copy_(cc.bias.detach().float())

        w_cc_cls_pad = torch.zeros((h_pad, 64), device=dev, dtype=dtype)
        w_cc_cls_pad[:h_dim, :32].copy_(cc.weight.detach().t().to(dtype=dtype))
        w_cc_cls_pad[:h_dim, 32:33].copy_(co.weight.detach().t().to(dtype=dtype))
        b_cc_cls_pad = torch.zeros((64,), device=dev, dtype=torch.float32)
        b_cc_cls_pad[:32].copy_(cc.bias.detach().float())
        b_cc_cls_pad[32:33].copy_(co.bias.detach().float())

        vals = (
            w_cb0_pad,
            b_cb0_pad,
            ln_cb_w_pad,
            ln_cb_b_pad,
            w_cb3_pad,
            b_cb3_pad,
            w_cc_pad,
            b_cc_pad,
            w_cc_cls_pad,
            b_cc_cls_pad,
        )
        if len(self._typed_cache) >= 4:
            self._typed_cache.clear()
        self._typed_cache[key] = vals
        return vals

    def _get_hyper_f32_weights(self) -> tuple[torch.Tensor, ...]:
        cb0: nn.Linear = self.cross_body[0]
        key = int(cb0.weight.data_ptr())
        cached = self._hyper_w_cache.get(key)
        if cached is not None:
            return cached
        cb1: nn.LayerNorm = self.cross_body[1]
        cb3: nn.Linear = self.cross_body[3]
        cc: nn.Linear = self.cross_coef
        co: nn.Linear = self.cls_out

        dev = cb0.weight.device
        c_hid = int(self.w_sp.shape[0])
        h_dim = int(self.hidden)

        b0_pad = torch.zeros((32,), device=dev, dtype=torch.float32)
        b0_pad[:c_hid].copy_(self.b0_f32[:c_hid])
        w_rms_pad = torch.zeros((32,), device=dev, dtype=torch.float32)
        w_rms_pad[:c_hid].copy_(self.w_rms_f32[:c_hid])
        w_c_pad = torch.zeros((32,), device=dev, dtype=torch.float32)
        w_c_pad[:c_hid].copy_(self.w_c_f32.reshape(-1)[:c_hid])
        ln_w_pad = torch.zeros((32,), device=dev, dtype=torch.float32)
        ln_w_pad[:c_hid].copy_(self.ln_w_f32[:c_hid])
        ln_b_pad = torch.zeros((32,), device=dev, dtype=torch.float32)
        ln_b_pad[:c_hid].copy_(self.ln_b_f32[:c_hid])
        ct_w_pad = torch.zeros((2, 32), device=dev, dtype=torch.float32)
        ct_w_pad[:, :c_hid].copy_(self.w_out_f32.reshape(2, c_hid))
        ct_b_f = self.b_out_f32.reshape(2).contiguous()

        w_cb0_f = torch.zeros((204, 64), device=dev, dtype=torch.float32)
        w_cb0_f[:203, :h_dim].copy_(cb0.weight.detach().float().t())
        b_cb0_f = torch.zeros((64,), device=dev, dtype=torch.float32)
        b_cb0_f[:h_dim].copy_(cb0.bias.detach().float())

        cbln_w_f = torch.zeros((64,), device=dev, dtype=torch.float32)
        cbln_w_f[:h_dim].copy_(cb1.weight.detach().float())
        cbln_b_f = torch.zeros((64,), device=dev, dtype=torch.float32)
        cbln_b_f[:h_dim].copy_(cb1.bias.detach().float())

        w_cb3_f = torch.zeros((64, 64), device=dev, dtype=torch.float32)
        w_cb3_f[:h_dim, :h_dim].copy_(cb3.weight.detach().float().t())
        b_cb3_f = torch.zeros((64,), device=dev, dtype=torch.float32)
        b_cb3_f[:h_dim].copy_(cb3.bias.detach().float())

        w_cc_cls_f = torch.zeros((64, 64), device=dev, dtype=torch.float32)
        w_cc_cls_f[:h_dim, :32].copy_(cc.weight.detach().float().t())
        w_cc_cls_f[:h_dim, 32:33].copy_(co.weight.detach().float().t())
        b_cc_cls_f = torch.zeros((64,), device=dev, dtype=torch.float32)
        b_cc_cls_f[:32].copy_(cc.bias.detach().float())
        b_cc_cls_f[32:33].copy_(co.bias.detach().float())

        gs_f = self.gs_scale.detach().float().contiguous() if self.gs_scale is not None else b_cc_cls_f
        vals = (
            b0_pad, w_rms_pad, w_c_pad, ln_w_pad, ln_b_pad, ct_w_pad, ct_b_f,
            w_cb0_f, b_cb0_f, cbln_w_f, cbln_b_f,
            w_cb3_f, b_cb3_f, w_cc_cls_f, b_cc_cls_f, gs_f,
        )
        self._hyper_w_cache[key] = vals
        return vals

    def forward_v3_inplace(
        self,
        prototypes: torch.Tensor,
        pv_nhwc: torch.Tensor | None,
        fused_pv56: bool,
        out_boxes: torch.Tensor,
        out_logits: torch.Tensor,
        out_coefs: torch.Tensor,
        cls_amax: torch.Tensor,
        amax_views: list[torch.Tensor],
        flat_hws: list[int],
        img_w: int,
        img_h: int,
    ) -> None:
        """Zero-sync Silicon-Zero v3.5 BoxProtoSolver (9 kernel launches vs 146, 64x fewer DRAM cache lines)."""
        b, hw_tot, _ = out_boxes.shape
        c_cls = int(out_logits.shape[-1])
        act_dtype = out_coefs.dtype
        hp, wp = int(prototypes.shape[-2]), int(prototypes.shape[-1])
        dev = out_boxes.device
        c_hid = int(self.w_sp.shape[0])
        h_dim = int(self.hidden)

        ks = [min(self.budgets[l], flat_hws[l]) for l in range(3)]
        k0, k1, k2 = ks
        k_tot = k0 + k1 + k2
        n_tot = b * k_tot

        off0 = 0
        off1 = flat_hws[0]
        off2 = flat_hws[0] + flat_hws[1]

        has_idx0 = k0 < flat_hws[0]
        has_idx1 = k1 < flat_hws[1]
        has_idx2 = k2 < flat_hws[2]
        if max(flat_hws) <= 8192 and (has_idx0 or has_idx1 or has_idx2):
            idx0 = torch.empty((b, k0), device=dev, dtype=torch.int64) if has_idx0 else None
            idx1 = torch.empty((b, k1), device=dev, dtype=torch.int64) if has_idx1 else None
            idx2 = torch.empty((b, k2), device=dev, dtype=torch.int64) if has_idx2 else None
            dummy_i64 = idx0 if idx0 is not None else (idx1 if idx1 is not None else idx2)
            idx0 = idx0 if idx0 is not None else dummy_i64
            idx1 = idx1 if idx1 is not None else dummy_i64
            idx2 = idx2 if idx2 is not None else dummy_i64
            _bit_topk_3lvl_kernel[(b, 3)](
                cls_amax,
                idx0,
                idx1,
                idx2,
                hw_tot,
                off0,
                off1,
                off2,
                N0=flat_hws[0],
                N1=flat_hws[1],
                N2=flat_hws[2],
                K0=k0,
                K1=k1,
                K2=k2,
                HAS_IDX0=has_idx0,
                HAS_IDX1=has_idx1,
                HAS_IDX2=has_idx2,
                IS_FP16=(cls_amax.dtype == torch.float16),
                num_warps=8,
            )
        else:
            idx0 = amax_views[0].topk(k0, dim=1).indices if has_idx0 else out_boxes
            idx1 = amax_views[1].topk(k1, dim=1).indices if has_idx1 else out_boxes
            idx2 = amax_views[2].topk(k2, dim=1).indices if has_idx2 else out_boxes

        if pv_nhwc is None:
            pv_nhwc = prototypes.permute(0, 2, 3, 1).contiguous()
            fused_pv56 = False

        hyper_lib = (
            load_cuda_hyper_tail(dev)
            if (act_dtype in (torch.float16, torch.float32) and c_hid <= 24 and h_dim <= 64)
            else None
        )
        if hyper_lib is not None:
            (
                b0_pad, w_rms_pad, w_c_pad, ln_w_pad, ln_b_pad, ct_w_pad, ct_b_f,
                w_cb0_f, b_cb0_f, cbln_w_f, cbln_b_f,
                w_cb3_f, b_cb3_f, w_cc_cls_f, b_cc_cls_f, gs_f,
            ) = self._get_hyper_f32_weights()
            stream_ptr = torch.cuda.current_stream(dev).cuda_stream
            hyper_lib.sparrow_launch_solver_2pass(
                1 if act_dtype == torch.float16 else 0,
                1 if fused_pv56 else 0,
                pv_nhwc.data_ptr(),
                out_boxes.data_ptr(),
                out_logits.data_ptr(),
                out_coefs.data_ptr(),
                idx0.data_ptr() if has_idx0 else 0,
                idx1.data_ptr() if has_idx1 else 0,
                idx2.data_ptr() if has_idx2 else 0,
                self.w_sp_pad_f32.data_ptr(),
                self.w_spm_pad_f32.data_ptr(),
                b0_pad.data_ptr(),
                w_rms_pad.data_ptr(),
                w_c_pad.data_ptr(),
                ln_w_pad.data_ptr(),
                ln_b_pad.data_ptr(),
                ct_w_pad.data_ptr(),
                ct_b_f.data_ptr(),
                w_cb0_f.data_ptr(),
                b_cb0_f.data_ptr(),
                cbln_w_f.data_ptr(),
                cbln_b_f.data_ptr(),
                w_cb3_f.data_ptr(),
                b_cb3_f.data_ptr(),
                w_cc_cls_f.data_ptr(),
                b_cc_cls_f.data_ptr(),
                gs_f.data_ptr() if self.gs_scale is not None else 0,
                n_tot, hw_tot, off0, off1, off2,
                k0, k1, k2,
                1 if has_idx0 else 0, 1 if has_idx1 else 0, 1 if has_idx2 else 0,
                hp, wp, float(wp) / float(img_w), float(hp) / float(img_h),
                1.0 / float(img_w), 1.0 / float(img_h), float(self.pad_frac),
                int(self.passes), c_hid, h_dim, c_cls,
                float(self.ln_eps), float(self.cb_ln_eps),
                1 if self.gs_scale is not None else 0,
                1 if self.sign_split_dcls else 0,
                stream_ptr,
            )
            return

        cur_coef = torch.empty((n_tot, 32), device=dev, dtype=act_dtype)
        sp_t = torch.empty((n_tot, 49, 32), device=dev, dtype=act_dtype)
        base_chan_t = torch.empty((n_tot, c_hid, 32), device=dev, dtype=act_dtype)
        mu_core = torch.empty((n_tot, 32), device=dev, dtype=torch.float32)
        mu_ring = torch.empty((n_tot, 32), device=dev, dtype=torch.float32)
        rms_p = torch.empty((n_tot, 32), device=dev, dtype=torch.float32)
        geom_lvl = torch.empty((n_tot, 7), device=dev, dtype=torch.float32)

        _solver_gather_sample_stats_v3_kernel[(n_tot,)](
            pv_nhwc,
            out_boxes,
            out_coefs,
            idx0,
            idx1,
            idx2,
            self.w_sp_pad_f32,
            self.b0_f32,
            self.w_rms_f32,
            cur_coef,
            sp_t,
            base_chan_t,
            mu_core,
            mu_ring,
            rms_p,
            geom_lvl,
            hw_tot,
            off0,
            off1,
            off2,
            K0=k0,
            K1=k1,
            K2=k2,
            Hp=hp,
            Wp=wp,
            C_HID=c_hid,
            scale_x=float(wp) / float(img_w),
            scale_y=float(hp) / float(img_h),
            inv_img_w=1.0 / float(img_w),
            inv_img_h=1.0 / float(img_h),
            pad_frac=self.pad_frac,
            HAS_IDX0=has_idx0,
            HAS_IDX1=has_idx1,
            HAS_IDX2=has_idx2,
            FUSED_PV56=fused_pv56,
            num_warps=1,
        )

        (
            w_cb0_pad,
            b_cb0_pad,
            ln_cb_w_pad,
            ln_cb_b_pad,
            w_cb3_pad,
            b_cb3_pad,
            w_cc_pad,
            b_cc_pad,
            w_cc_cls_pad,
            b_cc_cls_pad,
        ) = self._get_typed_weights(act_dtype)
        h_pad = int(w_cb0_pad.shape[1])

        dc_equiv = torch.empty((n_tot, 32), device=dev, dtype=act_dtype)
        g_bleed = torch.empty((n_tot, 32), device=dev, dtype=torch.float32)
        g_fg = torch.empty((n_tot, 32), device=dev, dtype=torch.float32)
        cross_in = torch.empty((n_tot, 203), device=dev, dtype=act_dtype)
        dc_32 = torch.empty((n_tot, 32), device=dev, dtype=act_dtype) if self.passes > 1 else None
        dc_33 = torch.empty((n_tot, 33), device=dev, dtype=act_dtype)
        has_gs = self.gs_scale is not None
        gs_ptr = self.gs_scale if has_gs else cur_coef
        dc_cross = dc_33
        block_m_mlp = 32 if act_dtype == torch.float32 else 64
        grid_mlp = (triton.cdiv(n_tot, block_m_mlp),)

        for p in range(self.passes):
            _solver_fused_pass_front_kernel[(n_tot,)](
                cur_coef,
                sp_t,
                base_chan_t,
                mu_core,
                mu_ring,
                geom_lvl,
                self.w_spm_pad_f32,
                self.w_c_f32,
                self.ln_w_f32,
                self.ln_b_f32,
                self.w_out_f32,
                self.b_out_f32,
                dc_equiv,
                g_bleed,
                g_fg,
                cross_in,
                float(p),
                C_HID=c_hid,
                eps=self.ln_eps,
                num_warps=1,
            )

            is_last = p == self.passes - 1
            if is_last:
                dc_cross = dc_33
                dc_stride = 33
                w_out_p, b_out_p = w_cc_cls_pad, b_cc_cls_pad
            else:
                dc_cross = dc_32
                dc_stride = 32
                w_out_p, b_out_p = w_cc_pad, b_cc_pad

            mlp_kwargs = {"num_stages": 1} if cross_in.dtype == torch.float32 else {}
            _solver_cross_mlp_kernel[grid_mlp](
                cross_in,
                w_cb0_pad,
                b_cb0_pad,
                ln_cb_w_pad,
                ln_cb_b_pad,
                w_cb3_pad,
                b_cb3_pad,
                w_out_p,
                b_out_p,
                dc_cross,
                n_tot,
                self.cb_ln_eps,
                H_DIM=h_dim,
                H_PAD=h_pad,
                OUT_DIM=dc_stride,
                BLOCK_M=block_m_mlp,
                num_warps=4,
                **mlp_kwargs,
            )

            _solver_fused_gs_step_kernel[(n_tot,)](
                cur_coef,
                dc_equiv,
                dc_cross,
                g_bleed,
                g_fg,
                rms_p,
                sp_t,
                gs_ptr,
                pass_idx=p,
                DC_STRIDE=dc_stride,
                HAS_GS=has_gs,
                num_warps=1,
            )

        _solver_commit_scatter_kernel[(n_tot,)](
            cur_coef,
            dc_cross,
            idx0,
            idx1,
            idx2,
            out_logits,
            out_coefs,
            hw_tot,
            off0,
            off1,
            off2,
            K0=k0,
            K1=k1,
            K2=k2,
            C_cls=c_cls,
            DC_STRIDE=33,
            SIGN_SPLIT=self.sign_split_dcls,
            HAS_IDX0=has_idx0,
            HAS_IDX1=has_idx1,
            HAS_IDX2=has_idx2,
            num_warps=1,
        )

    def forward(
        self,
        proto_src: torch.Tensor,
        boxes: list[torch.Tensor],
        cls_logits: list[torch.Tensor],
        coefs: list[torch.Tensor],
        img_w: int,
        img_h: int,
        cls_amaxs: list[torch.Tensor] | None = None,
        proto_nhwc: torch.Tensor | None = None,
        inplace: bool = False,
    ):
        b = boxes[0].shape[0]
        c_dim = self.mask_dim
        act_dtype = coefs[0].dtype
        hp, wp = int(proto_src.shape[-2]), int(proto_src.shape[-1])

        sel_indices, ref_boxes, cur_coefs, ks_list = [], [], [], []
        for l in range(3):
            hw = int(boxes[l].shape[1])
            kl = min(self.budgets[l], hw)
            ks_list.append(kl)
            if kl < hw:
                amax_l = cls_amaxs[l] if cls_amaxs is not None else cls_logits[l].amax(dim=-1)
                idx = amax_l.topk(kl, dim=1).indices
                sel_indices.append(idx)
                rb = boxes[l].gather(1, idx.unsqueeze(-1).expand(-1, -1, 4)).float()
                cc = coefs[l].gather(1, idx.unsqueeze(-1).expand(-1, -1, c_dim))
            else:
                sel_indices.append(None)
                rb = boxes[l].float()
                cc = coefs[l]
            ref_boxes.append(rb)
            cur_coefs.append(cc)

        k0, k1, k2 = ks_list
        ks = (k0, k1, k2)
        k_tot = k0 + k1 + k2
        n_tot = b * k_tot
        ref_box = torch.cat(ref_boxes, dim=1).contiguous()
        cur_coef = torch.cat(cur_coefs, dim=1)

        if ks == self.default_ks:
            stride_vec, lvl_oh_base = self.stride_vec0.float(), self.lvl_oh0.float()
        else:
            stride_vec = torch.cat([self.strides_3[l : l + 1].float().expand(ks[l]) for l in range(3)], dim=0)[None, :]
            lvl_oh_base = torch.cat([self.eye3[l : l + 1].float().expand(ks[l], 3) for l in range(3)], dim=0)[None, :, :]

        x1, y1, x2, y2 = ref_box.unbind(-1)
        bw = (x2 - x1).clamp(min=2.0)
        bh = (y2 - y1).clamp(min=2.0)

        use_triton = HAS_TRITON and proto_src.is_cuda and c_dim == 32 and self.w_sp.shape[0] == 24

        if use_triton:
            if proto_nhwc is None:
                proto_nhwc = proto_src.permute(0, 2, 3, 1).contiguous()
            sp_nf = torch.empty((n_tot, 32, 49), device=proto_src.device, dtype=torch.float32)
            sp_nh = torch.empty((n_tot, 32, 49), device=proto_src.device, dtype=act_dtype)
            mu_core = torch.empty((n_tot, 32), device=proto_src.device, dtype=torch.float32)
            mu_ring = torch.empty((n_tot, 32), device=proto_src.device, dtype=torch.float32)
            rms_p = torch.empty((n_tot, 32), device=proto_src.device, dtype=torch.float32)
            _solver_sample_stats_kernel[(n_tot,)](
                proto_nhwc,
                ref_box.view(n_tot, 4),
                sp_nf,
                sp_nh,
                mu_core,
                mu_ring,
                rms_p,
                K_tot=k_tot,
                Hp=hp,
                Wp=wp,
                scale_x=float(wp) / float(img_w),
                scale_y=float(hp) / float(img_h),
                pad_frac=self.pad_frac,
                num_warps=1,
            )
        else:
            p_f32 = proto_src.float()
            gx = x1[..., None] + self.grid_u.float()[None, None, :] * bw[..., None]
            gy = y1[..., None] + self.grid_v.float()[None, None, :] * bh[..., None]
            grid = torch.stack((gx * (2.0 / img_w) - 1.0, gy * (2.0 / img_h) - 1.0), dim=-1)
            sp = F.grid_sample(p_f32, grid, mode="bilinear", padding_mode="border", align_corners=False)
            sp_n = sp.permute(0, 2, 1, 3).contiguous().view(n_tot, c_dim, 49)
            sp_nf = sp_n.float()
            sp_nh = sp_n.to(dtype=act_dtype)
            mu_both = torch.matmul(sp_nf, self.core_ring_w.float())
            mu_core, mu_ring = mu_both[:, :, 0], mu_both[:, :, 1]
            rms_p = sp_nf.square().mean(dim=-1).add(1e-6).sqrt()

        base_chan = (F.linear(sp_nh, self.w_sp, self.b_0) + rms_p.to(dtype=act_dtype).unsqueeze(-1) * self.w_rms).contiguous()

        geom_meta = torch.stack(((bw / stride_vec).log(), (bh / stride_vec).log(), bw / img_w, bh / img_h), dim=-1).view(n_tot, 4)
        lvl_oh = lvl_oh_base.expand(b, -1, -1).reshape(n_tot, 3)

        cross_h = None
        for p in range(self.passes):
            c_cur = cur_coef.view(n_tot, c_dim).float().contiguous()
            z_cur = torch.bmm(c_cur.unsqueeze(1), sp_nf).squeeze(1)
            m_cur = z_cur.sigmoid().contiguous()

            m_rc = m_cur.unsqueeze(-1) * self.ring_core_w.float()
            g_both = torch.bmm(sp_nf, m_rc)
            m_means = m_rc.sum(dim=1)
            m_ring_mean, m_core_mean = m_means[:, 0:1], m_means[:, 1:2]
            g_bleed = g_both[:, :, 0]
            g_fg = g_both[:, :, 1] / m_core_mean.clamp(min=1e-4)

            if use_triton:
                sp_m_h = sp_nh * m_cur.to(dtype=act_dtype).unsqueeze(1)
                lin_spm = F.linear(sp_m_h, self.w_spm).contiguous()
                r_tot = n_tot * 32
                dc_equiv = torch.empty((n_tot, 32), device=proto_src.device, dtype=act_dtype)
                ctx_c = torch.empty((n_tot, 32), device=proto_src.device, dtype=torch.float32)
                _solver_chan_tail_kernel[((r_tot + 3) // 4,)](
                    base_chan,
                    lin_spm,
                    c_cur,
                    self.w_c_f32,
                    self.ln_w_f32,
                    self.ln_b_f32,
                    self.w_out_f32,
                    self.b_out_f32,
                    dc_equiv,
                    ctx_c,
                    r_tot,
                    eps=self.ln_eps,
                    num_warps=1,
                )
            else:
                sp_m_h = sp_nh * m_cur.to(dtype=act_dtype).unsqueeze(1)
                h_chan = torch.addcmul(
                    base_chan + F.linear(sp_m_h, self.w_spm),
                    c_cur.to(dtype=act_dtype).unsqueeze(-1),
                    self.w_c,
                )
                chan_out = self.chan_tail(h_chan)
                dc_equiv = chan_out[:, :, 0]
                ctx_c = chan_out[:, :, 1].float()

            m_ring_max = (m_cur * self.ring_mask.float()[None, :]).amax(dim=-1, keepdim=True)
            p_flag = torch.full_like(m_core_mean, float(p))

            cross_in = torch.cat(
                (c_cur, mu_core, mu_ring, g_bleed, g_fg, ctx_c, geom_meta, lvl_oh, m_core_mean, m_ring_mean, m_ring_max, p_flag),
                dim=-1,
            ).to(dtype=act_dtype)
            cross_h = self.cross_body(cross_in)
            dc_total = dc_equiv + self.cross_coef(cross_h)

            if self.gs_scale is not None:
                fg_norm_sq = g_fg.square().sum(dim=-1, keepdim=True).add(1e-5)
                proj_coef = (g_bleed * g_fg).sum(dim=-1, keepdim=True) / fg_norm_sq
                d_perp = g_bleed - proj_coef * g_fg
                d_norm = d_perp.norm(dim=-1, keepdim=True)
                d_hat = d_perp / d_norm.add(1e-6)
                ring_proj_sq = torch.bmm(d_hat.unsqueeze(1), sp_nf).squeeze(1).square()
                ring_curv = 0.25 * (ring_proj_sq * self.ring_w.float()[None, :]).sum(dim=-1, keepdim=True)
                lm_damp = 0.0625 * rms_p.square().mean(dim=-1, keepdim=True) + 1e-5
                delta_mm = (d_norm / (ring_curv + lm_damp)) * d_hat
                dc_total = dc_total - (self.gs_scale[p].float() * delta_mm).to(dtype=dc_total.dtype)

            cur_coef = cur_coef + dc_total.view(b, k_tot, c_dim).to(dtype=cur_coef.dtype)

        d_cls_all = self.cls_out(cross_h).view(b, k_tot, 1).to(dtype=cls_logits[0].dtype)
        d_cls_slices = (d_cls_all[:, :k0], d_cls_all[:, k0 : k0 + k1], d_cls_all[:, k0 + k1 :])
        coef_slices = (cur_coef[:, :k0], cur_coef[:, k0 : k0 + k1], cur_coef[:, k0 + k1 :])

        out_logits, out_coefs = [], []
        for l, (dc, cf, idx) in enumerate(zip(d_cls_slices, coef_slices, sel_indices)):
            if idx is not None:
                idx_cls = idx.unsqueeze(-1).expand(-1, -1, cls_logits[l].shape[-1])
                cls_sub = cls_logits[l].gather(1, idx_cls)
                cls_new = _apply_dcls(cls_sub, dc, self.sign_split_dcls)
                idx_cf = idx.unsqueeze(-1).expand(-1, -1, c_dim)
                if inplace:
                    cls_logits[l].scatter_(1, idx_cls, cls_new)
                    coefs[l].scatter_(1, idx_cf, cf)
                    c_out, cf_out = cls_logits[l], coefs[l]
                else:
                    c_out = cls_logits[l].scatter(1, idx_cls, cls_new)
                    cf_out = coefs[l].scatter(1, idx_cf, cf)
            else:
                cls_new = _apply_dcls(cls_logits[l], dc, self.sign_split_dcls)
                if inplace:
                    cls_logits[l].copy_(cls_new)
                    coefs[l].copy_(cf)
                    c_out, cf_out = cls_logits[l], coefs[l]
                else:
                    c_out = cls_new
                    cf_out = cf
            out_logits.append(c_out)
            out_coefs.append(cf_out)
        return out_logits, out_coefs


class FastDeployedNextHead(nn.Module):
    """Zero-retraining GPU/CPU fused replacement for DeployedNextHead.

    1. Un-groups `dual_towers[l][4]` (`groups=2 -> groups=1` block-diagonal 1x1 conv) for
       contiguous cuDNN Tensor-Core execution (~1.89x faster).
    2. Fuses `cls_readout`, `geo_readout`, and `coef_cc + coef_cg` into one single contiguous
       `tower_readout` 1x1 conv, while folding static `(xa, ya)` coordinates into a precomputed
       spatial bias `[1, c_coef, H, W]`.
    3. Replaces the 69-kernel Pass-1 (`dfl_0 -> softmax -> box_0 -> geom_map -> u_coef -> silu`)
       and 43-kernel Pass-2 (`dfl/cls/coef -> transpose -> softmax/tanh -> cat`) chains with
       two register-fused Triton kernels writing directly into pre-allocated `[B, 8400, ...]`
       buffers while propagating L1-compact `cls_amax` in registers.
    """

    def __init__(self, src_head: nn.Module):
        super().__init__()
        self.num_classes = src_head.num_classes
        self.reg_max = src_head.reg_max
        self.mask_dim = src_head.mask_dim
        self.scale_max = src_head.scale_max
        self.fp16_grid = True
        self.c_hid = src_head.c_hid
        self.c_coef = src_head.c_coef
        self.default_hws = src_head.default_hws
        self._build_grid = src_head._build_grid
        self._encode_box_geom = src_head._encode_box_geom

        self.register_buffer("dfl_proj", src_head.dfl_proj.clone(), persistent=False)
        self.box_scale = nn.Parameter(src_head.box_scale.detach().clone(), requires_grad=False)

        with torch.no_grad():
            bs_clamped = torch.stack(
                [src_head.box_scale[l].detach().clamp(min=0.2, max=src_head.scale_max[l]).reshape(4) for l in range(3)]
            ).float().contiguous()
            strides_t = torch.tensor([8.0, 16.0, 32.0], device=bs_clamped.device, dtype=torch.float32)[:, None]
            scale_x_stride = (bs_clamped * strides_t).contiguous()
        self.register_buffer("box_scale_clamped", bs_clamped, persistent=False)
        self.register_buffer("box_scale_out", bs_clamped.unsqueeze(1).to(dtype=src_head.box_scale.dtype).contiguous(), persistent=False)
        self.register_buffer("scale_x_stride", scale_x_stride, persistent=False)

        for l in range(3):
            self.register_buffer(f"center_{l}", getattr(src_head, f"center_{l}").clone(), persistent=False)
            self.register_buffer(f"xa_{l}", getattr(src_head, f"xa_{l}").clone(), persistent=False)
            self.register_buffer(f"ya_{l}", getattr(src_head, f"ya_{l}").clone(), persistent=False)

        c_hid = self.c_hid
        c_coef = self.c_coef
        c_cls = self.num_classes
        c_dfl = 4 * self.reg_max
        has_vernier = src_head.vernier is not None
        geo_extra = 12 if has_vernier else 0

        self.dual_towers = nn.ModuleList()
        self.tower_readout = nn.ModuleList()
        self.coef_proto_bn = copy.deepcopy(src_head.coef_proto_bn)
        self.coef_spatial = copy.deepcopy(src_head.coef_spatial)
        self.coef_readout = copy.deepcopy(src_head.coef_readout)
        self.coef_neg_out = copy.deepcopy(src_head.coef_neg_out) if src_head.coef_neg_out is not None else None

        with torch.no_grad():
            for l in range(3):
                dt = copy.deepcopy(src_head.dual_towers[l])
                self.dual_towers.append(dt)

                clr = src_head.cls_readout[l]
                ger = src_head.geo_readout[l]
                c_ro = c_coef + c_cls + c_dfl + geo_extra
                tro = nn.Conv2d(2 * c_hid, c_ro, 1, bias=True).to(
                    device=clr.weight.device, dtype=clr.weight.dtype
                )
                tro.weight.data.zero_()
                tro.bias.data.zero_()
                # 0 : c_coef -> coef_cc + coef_cg
                tro.weight.data[:c_coef, :c_hid].copy_(clr.weight.data[:c_coef])
                tro.weight.data[:c_coef, c_hid:].copy_(ger.weight.data[:c_coef])
                tro.bias.data[:c_coef].copy_(clr.bias.data[:c_coef] + ger.bias.data[:c_coef])
                # c_coef : c_coef + c_cls -> cls_0
                tro.weight.data[c_coef : c_coef + c_cls, :c_hid].copy_(clr.weight.data[c_coef:])
                tro.bias.data[c_coef : c_coef + c_cls].copy_(clr.bias.data[c_coef:])
                # c_coef + c_cls : c_ro -> dfl_0 (+ optional geo_red)
                tro.weight.data[c_coef + c_cls :, c_hid:].copy_(ger.weight.data[c_coef:])
                tro.bias.data[c_coef + c_cls :].copy_(ger.bias.data[c_coef:])
                self.tower_readout.append(tro)

                cm = src_head.coef_geom_bn[l]
                w_cm_xy = cm.weight.data[:, :2, :, :].float().contiguous()
                w_cm8 = cm.weight.data[:, 2:, 0, 0].float().contiguous()
                w_cm8_nhwc = w_cm8.t().contiguous()
                h0, w0 = self.default_hws[l]
                xa0 = getattr(src_head, f"xa_{l}")
                ya0 = getattr(src_head, f"ya_{l}")
                xy0 = torch.cat((xa0, ya0), dim=-1).transpose(1, 2).reshape(1, 2, h0, w0)
                xy_bias0 = F.conv2d(xy0.double(), w_cm_xy.double()).float().reshape(c_coef, h0 * w0).contiguous()
                xy_bias0_nhwc = xy_bias0.t().contiguous()
                self.register_buffer(f"xy_bias0_{l}", xy_bias0, persistent=False)
                self.register_buffer(f"xy_bias0_nhwc_{l}", xy_bias0_nhwc, persistent=False)
                self.register_buffer(f"w_cm8_{l}", w_cm8, persistent=False)
                self.register_buffer(f"w_cm8_nhwc_{l}", w_cm8_nhwc, persistent=False)
                self.register_buffer(f"w_cm_xy_{l}", w_cm_xy, persistent=False)

                cs_l = self.coef_spatial[l]
                cr_l = self.coef_readout[l]
                if (
                    isinstance(cs_l, nn.Sequential)
                    and len(cs_l) == 2
                    and isinstance(cs_l[1], nn.Conv2d)
                    and cs_l[1].bias is not None
                    and isinstance(cr_l, nn.Conv2d)
                    and cr_l.bias is not None
                ):
                    b_cs = cs_l[1].bias.detach().double()
                    w_cr = cr_l.weight.detach().double().reshape(cr_l.out_channels, cr_l.in_channels)
                    b_cr_new = (cr_l.bias.detach().double() + (w_cr @ b_cs)).to(dtype=cr_l.bias.dtype)
                    cr_l.bias.data.copy_(b_cr_new)
                    cs_l[1].bias = None

                if (
                    self.coef_neg_out is not None
                    and isinstance(self.coef_neg_out[l], nn.Conv2d)
                    and self.coef_neg_out[l].bias is not None
                    and isinstance(cr_l, nn.Conv2d)
                    and cr_l.bias is not None
                ):
                    b_neg = self.coef_neg_out[l].bias.detach().double()
                    cr_l.bias.data[: self.mask_dim].copy_(
                        (cr_l.bias.data[: self.mask_dim].double() + b_neg).to(dtype=cr_l.bias.dtype)
                    )
                    self.coef_neg_out[l].bias = None

        self.vernier = (
            src_head.vernier
            if isinstance(src_head.vernier, FastVernierAlign) or src_head.vernier is None
            else FastVernierAlign(src_head.vernier)
        )
        self.proto_solver = (
            src_head.proto_solver
            if isinstance(src_head.proto_solver, FastProtoSolver) or src_head.proto_solver is None
            else FastProtoSolver(src_head.proto_solver)
        )
        for p in self.parameters():
            p.requires_grad_(False)

    def _apply(self, fn):
        super()._apply(fn)
        for name in (
            "dfl_proj",
            "box_scale_clamped",
            "scale_x_stride",
            "w_cm8_0",
            "w_cm8_1",
            "w_cm8_2",
            "w_cm8_nhwc_0",
            "w_cm8_nhwc_1",
            "w_cm8_nhwc_2",
            "xy_bias0_nhwc_0",
            "xy_bias0_nhwc_1",
            "xy_bias0_nhwc_2",
        ):
            buf = getattr(self, name, None)
            if buf is not None and buf.dtype != torch.float32:
                setattr(self, name, buf.float())
        return self

    def _get_xy_bias_2d(self, level: int, h: int, w: int, stride: int, device: torch.device) -> torch.Tensor:
        if (h, w) == self.default_hws[level]:
            return getattr(self, f"xy_bias0_{level}")
        _, xa_b, ya_b = self._build_grid(h, w, stride, device)
        xy = torch.cat((xa_b, ya_b), dim=-1).transpose(1, 2).reshape(1, 2, h, w)
        w_xy = getattr(self, f"w_cm_xy_{level}")
        return F.conv2d(xy.to(dtype=w_xy.dtype), w_xy).reshape(self.c_coef, h * w).contiguous()

    def _get_xy_bias_nhwc(self, level: int, h: int, w: int, stride: int, device: torch.device) -> torch.Tensor:
        if (h, w) == self.default_hws[level]:
            return getattr(self, f"xy_bias0_nhwc_{level}")
        return self._get_xy_bias_2d(level, h, w, stride, device).float().t().contiguous()

    def forward(self, features, prototypes: torch.Tensor, shared_towers=None, pv56: torch.Tensor | None = None):
        c_coef = self.c_coef
        c_cls = self.num_classes
        c_dfl = 4 * self.reg_max
        mask_dim = self.mask_dim

        b = int(features[0].shape[0])
        hws = [(int(f.shape[-2]), int(f.shape[-1])) for f in features]
        flat_hws = [h * w for h, w in hws]
        hw_tot = sum(flat_hws)
        img_h = hws[0][0] * 8
        img_w = hws[0][1] * 8
        inv_w = 1.0 / float(img_w)
        inv_h = 1.0 / float(img_h)

        use_triton = HAS_TRITON and prototypes.is_cuda and self.reg_max == 16 and mask_dim == 32
        pooled_proto = prototypes
        has_neg = self.coef_neg_out is not None

        if use_triton:
            geo_reds = []
            out_boxes = None
            out_logits = None
            out_coefs = None
            cls_amax = None
            boxes_views, logits_views, coefs_views, amax_views = [], [], [], []
            anch_off = 0

            for level, (feature, stride, (h, w), hw) in enumerate(zip(features, (8, 16, 32), hws, flat_hws)):
                cg = self.dual_towers[level](feature)
                act_dtype = cg.dtype
                if out_boxes is None:
                    dev = cg.device
                    out_boxes = torch.empty((b, hw_tot, 4), device=dev, dtype=torch.float32)
                    out_logits = torch.empty((b, hw_tot, c_cls), device=dev, dtype=act_dtype)
                    out_coefs = torch.empty((b, hw_tot, mask_dim), device=dev, dtype=act_dtype)
                    cls_amax = torch.empty((b, hw_tot), device=dev, dtype=act_dtype)

                ro = self.tower_readout[level](cg)
                if self.vernier is not None:
                    geo_reds.append(ro[:, c_coef + c_cls + c_dfl :])

                if level == 0 and pv56 is not None and pv56.is_contiguous(memory_format=torch.channels_last):
                    pooled_proto = _run_avgpool2x2_nhwc(pv56, mask_dim, pv56.shape[1])
                elif pooled_proto.is_contiguous(memory_format=torch.channels_last):
                    pooled_proto = _run_avgpool2x2_nhwc(pooled_proto, mask_dim, mask_dim)
                else:
                    pooled_proto = F.avg_pool2d(pooled_proto, 2, 2)
                cp = self.coef_proto_bn[level](pooled_proto)
                coef_hid = torch.empty_like(cp)
                coef_neg_in = torch.empty_like(cp) if has_neg else coef_hid

                is_nhwc = ro.is_contiguous(memory_format=torch.channels_last) and cp.is_contiguous(memory_format=torch.channels_last)
                if is_nhwc:
                    xy_b_nhwc = self._get_xy_bias_nhwc(level, h, w, stride, cg.device)
                    w_cm8_nhwc = getattr(self, f"w_cm8_nhwc_{level}")
                    bhw = 64 if b * hw >= 16384 else 16
                    _dense_pass1_nhwc_kernel[(b, triton.cdiv(hw, bhw))](
                        ro.permute(0, 2, 3, 1),
                        cp.permute(0, 2, 3, 1),
                        xy_b_nhwc,
                        w_cm8_nhwc,
                        self.scale_x_stride[level],
                        coef_hid.permute(0, 2, 3, 1),
                        coef_neg_in.permute(0, 2, 3, 1),
                        w,
                        hw,
                        float(stride),
                        inv_w,
                        inv_h,
                        RO_STRIDE=int(ro.shape[1]),
                        C_coef=c_coef,
                        C_dfl_off=c_coef + c_cls,
                        HAS_NEG=has_neg,
                        BLOCK_HW=bhw,
                        num_warps=4,
                    )
                else:
                    xy_bias = self._get_xy_bias_2d(level, h, w, stride, cg.device)
                    w_cm8 = getattr(self, f"w_cm8_{level}")
                    grid_l = (b, triton.cdiv(hw, 32))
                    _dense_pass1_ucoef_kernel[grid_l](
                        ro,
                        cp,
                        xy_bias,
                        w_cm8,
                        self.scale_x_stride[level],
                        coef_hid,
                        coef_neg_in,
                        ro.stride(0),
                        ro.stride(1),
                        ro.stride(2),
                        ro.stride(3),
                        cp.stride(0),
                        cp.stride(1),
                        cp.stride(2),
                        cp.stride(3),
                        coef_hid.stride(0),
                        coef_hid.stride(1),
                        coef_hid.stride(2),
                        coef_hid.stride(3),
                        h,
                        w,
                        hw,
                        float(stride),
                        inv_w,
                        inv_h,
                        C_coef=c_coef,
                        C_dfl_off=c_coef + c_cls,
                        HAS_NEG=has_neg,
                        num_warps=4,
                    )

                cs_l = self.coef_spatial[level]
                if (
                    coef_hid.is_contiguous(memory_format=torch.channels_last)
                    and isinstance(cs_l, nn.Sequential)
                    and len(cs_l) == 2
                    and isinstance(cs_l[1], nn.Conv2d)
                    and cs_l[1].bias is None
                ):
                    l0_cs = cs_l[0]
                    hid_2d = coef_hid.permute(0, 2, 3, 1).reshape(b * hw, c_coef)
                    if isinstance(l0_cs, (FastDepthwiseConvSilu, FastRepDWConv)):
                        cs_h_2d = l0_cs.forward_nhwc_2d(hid_2d, b, h, w)
                    else:
                        cs_h_2d = l0_cs(coef_hid).permute(0, 2, 3, 1).reshape(b * hw, c_coef)
                    coef_hid = _run_pw_epilogue(cs_h_2d, cs_l[1], has_silu=False, res_2d=hid_2d).view(b, h, w, c_coef).permute(0, 3, 1, 2)
                else:
                    coef_hid = coef_hid + cs_l(coef_hid)
                cr_conv = self.coef_readout[level]
                neg_conv = self.coef_neg_out[level] if has_neg else None
                out_dtype_cr = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled() else coef_hid.dtype
                if (
                    is_nhwc
                    and has_neg
                    and isinstance(cr_conv, nn.Conv2d)
                    and isinstance(neg_conv, nn.Conv2d)
                    and neg_conv.bias is None
                    and coef_hid.is_contiguous(memory_format=torch.channels_last)
                    and coef_neg_in.is_contiguous(memory_format=torch.channels_last)
                    and out_dtype_cr in (torch.float16, torch.bfloat16)
                ):
                    m_cr = b * hw
                    n_cr = int(cr_conv.out_channels)
                    hid_2d_cr = coef_hid.permute(0, 2, 3, 1).reshape(m_cr, c_coef)
                    neg_2d_cr = coef_neg_in.permute(0, 2, 3, 1).reshape(m_cr, c_coef)
                    if hid_2d_cr.dtype != out_dtype_cr:
                        hid_2d_cr = hid_2d_cr.to(dtype=out_dtype_cr)
                    if neg_2d_cr.dtype != out_dtype_cr:
                        neg_2d_cr = neg_2d_cr.to(dtype=out_dtype_cr)
                    w_cr_kn, b_cr_f32 = _get_pw_weights(cr_conv, out_dtype_cr)
                    neg_cache = neg_conv.__dict__.get("_neg64_cache")
                    if neg_cache is None:
                        neg_cache = {}
                        neg_conv.__dict__["_neg64_cache"] = neg_cache
                    nk = (neg_conv.weight.data_ptr(), out_dtype_cr)
                    w_neg64 = neg_cache.get(nk)
                    if w_neg64 is None:
                        w_neg64 = torch.zeros((c_coef, 64), device=neg_conv.weight.device, dtype=out_dtype_cr)
                        w_neg64[:, :32].copy_(neg_conv.weight.detach().to(dtype=out_dtype_cr).view(32, c_coef).t())
                        neg_cache[nk] = w_neg64
                    cr_2d = torch.empty((m_cr, n_cr), device=coef_hid.device, dtype=out_dtype_cr)
                    bm_cr = 32 if m_cr <= 1600 else (128 if m_cr >= 16384 else 64)
                    _coef_readout_fused_neg_kernel[(triton.cdiv(m_cr, bm_cr) * triton.cdiv(n_cr, 64),)](
                        hid_2d_cr,
                        neg_2d_cr,
                        w_cr_kn,
                        w_neg64,
                        b_cr_f32,
                        cr_2d,
                        m_cr,
                        C_IN=c_coef,
                        N_OUT=n_cr,
                        HAS_BIAS=cr_conv.bias is not None,
                        BLOCK_M=bm_cr,
                        BLOCK_K=32,
                        num_warps=4,
                        num_stages=3 if m_cr >= 16384 else 2,
                    )
                    cr_out = cr_2d.view(b, h, w, n_cr).permute(0, 3, 1, 2)
                    fused_neg_done = True
                else:
                    cr_out = cr_conv(coef_hid)
                    fused_neg_done = False

                if is_nhwc and cr_out.is_contiguous(memory_format=torch.channels_last):
                    if has_neg and not fused_neg_done:
                        if neg_conv.bias is None and coef_neg_in.is_contiguous(memory_format=torch.channels_last):
                            w_neg = neg_conv.weight
                            if w_neg.dtype != cr_out.dtype:
                                w_neg = w_neg.to(dtype=cr_out.dtype)
                            neg_in_2d = coef_neg_in.permute(0, 2, 3, 1).reshape(b * hw, c_coef)
                            if neg_in_2d.dtype != cr_out.dtype:
                                neg_in_2d = neg_in_2d.to(dtype=cr_out.dtype)
                            cr_out.permute(0, 2, 3, 1).reshape(b * hw, int(cr_out.shape[1]))[:, :32].addmm_(
                                neg_in_2d,
                                w_neg.view(32, c_coef).t(),
                            )
                        else:
                            cr_out[:, :32].add_(neg_conv(coef_neg_in))
                    bhw = 64 if b * hw >= 16384 else 16
                    _dense_pass2_nhwc_kernel[(b, triton.cdiv(hw, bhw))](
                        ro.permute(0, 2, 3, 1),
                        cr_out.permute(0, 2, 3, 1),
                        self.box_scale_clamped[level],
                        out_boxes,
                        out_logits,
                        out_coefs,
                        cls_amax,
                        w,
                        hw,
                        hw_tot,
                        anch_off,
                        float(stride),
                        RO_STRIDE=int(ro.shape[1]),
                        CR_STRIDE=int(cr_out.shape[1]),
                        C_coef=c_coef,
                        C_cls=c_cls,
                        BLOCK_HW=bhw,
                        num_warps=4,
                    )
                else:
                    coef_neg = self.coef_neg_out[level](coef_neg_in) if has_neg else cr_dummy_or_none(coef_hid)
                    neg_t = coef_neg if has_neg else cr_out
                    grid_l = (b, triton.cdiv(hw, 32))
                    _dense_pass2_decode_kernel[grid_l](
                        ro,
                        cr_out,
                        neg_t,
                        self.box_scale_clamped[level],
                        out_boxes,
                        out_logits,
                        out_coefs,
                        cls_amax,
                        ro.stride(0),
                        ro.stride(1),
                        ro.stride(2),
                        ro.stride(3),
                        cr_out.stride(0),
                        cr_out.stride(1),
                        cr_out.stride(2),
                        cr_out.stride(3),
                        neg_t.stride(0),
                        neg_t.stride(1),
                        neg_t.stride(2),
                        neg_t.stride(3),
                        h,
                        w,
                        hw,
                        hw_tot,
                        anch_off,
                        float(stride),
                        C_coef=c_coef,
                        C_cls=c_cls,
                        HAS_NEG=has_neg,
                        num_warps=4,
                    )

                sl = slice(anch_off, anch_off + hw)
                boxes_views.append(out_boxes[:, sl, :])
                logits_views.append(out_logits[:, sl, :])
                coefs_views.append(out_coefs[:, sl, :])
                amax_views.append(cls_amax[:, sl])
                anch_off += hw

            pv_nhwc = None
            fused_pv56 = pv56 is not None
            has_solver_v3 = (
                self.proto_solver is not None
                and int(self.proto_solver.w_sp.shape[0]) <= 32
                and int(self.proto_solver.hidden) <= 256
            )
            if self.vernier is not None:
                pv_nhwc = self.vernier.forward_v3_inplace(
                    geo_reds,
                    prototypes,
                    pv56,
                    out_boxes,
                    out_logits,
                    out_coefs,
                    cls_amax,
                    amax_views,
                    hws,
                    flat_hws,
                    img_w,
                    img_h,
                    update_amax=self.proto_solver is not None,
                )
            if self.proto_solver is not None:
                if has_solver_v3:
                    if pv_nhwc is None and pv56 is not None:
                        pv_nhwc = pv56.permute(0, 2, 3, 1).contiguous()
                    self.proto_solver.forward_v3_inplace(
                        prototypes,
                        pv_nhwc,
                        fused_pv56,
                        out_boxes,
                        out_logits,
                        out_coefs,
                        cls_amax,
                        amax_views,
                        flat_hws,
                        img_w,
                        img_h,
                    )
                else:
                    if pv_nhwc is None or fused_pv56:
                        proto_nhwc_32 = prototypes.permute(0, 2, 3, 1).contiguous()
                    else:
                        proto_nhwc_32 = pv_nhwc
                    self.proto_solver(
                        prototypes,
                        boxes_views,
                        logits_views,
                        coefs_views,
                        img_w,
                        img_h,
                        cls_amaxs=amax_views,
                        proto_nhwc=proto_nhwc_32,
                        inplace=True,
                    )

            return {
                "logits": out_logits,
                "boxes": out_boxes,
                "coefficients": out_coefs,
                "box_scale": self.box_scale_out,
            }, []

        # Pure-PyTorch CPU / non-Triton fallback using identical fused weights
        logits, boxes, coefficients, geo_reds = [], [], [], []
        for level, (feature, stride, (h, w), hw) in enumerate(zip(features, (8, 16, 32), hws, flat_hws)):
            cg = self.dual_towers[level](feature)
            ro = self.tower_readout[level](cg)
            coef_base = ro[:, :c_coef]
            cls_0 = ro[:, c_coef : c_coef + c_cls]
            dfl_0 = ro[:, c_coef + c_cls : c_coef + c_cls + c_dfl]
            if self.vernier is not None:
                geo_reds.append(ro[:, c_coef + c_cls + c_dfl :])

            scale = self.box_scale_clamped[level]
            dfl_0_prob = dfl_0.flatten(2).transpose(1, 2).float().reshape(b, hw, 4, self.reg_max).softmax(dim=-1)
            dist_0 = torch.matmul(dfl_0_prob, self.dfl_proj) * (scale * stride)
            center = (
                getattr(self, f"center_{level}")
                if (h, w) == self.default_hws[level]
                else self._build_grid(h, w, stride, feature.device)[0]
            )
            box_0 = torch.cat((center[None] - dist_0[..., :2], center[None] + dist_0[..., 2:]), dim=-1)
            xc = (box_0[..., 0:1] + box_0[..., 2:3]) * inv_w - 1.0
            yc = (box_0[..., 1:2] + box_0[..., 3:4]) * inv_h - 1.0
            bw = ((box_0[..., 2:3] - box_0[..., 0:1]) * inv_w).clamp(min=1e-3, max=2.0)
            bh = ((box_0[..., 3:4] - box_0[..., 1:2]) * inv_h).clamp(min=1e-3, max=2.0)
            geom8 = torch.cat(
                (xc, yc, bw, bh, xc.square() - (1.0 / 3.0), yc.square() - (1.0 / 3.0), xc * yc, (bw * bh).sqrt()),
                dim=-1,
            ).transpose(1, 2).reshape(b, 8, h, w).to(dtype=cg.dtype)

            pooled_proto = F.avg_pool2d(pooled_proto, 2, 2)
            xy_bias = self._get_xy_bias_2d(level, h, w, stride, cg.device).view(1, c_coef, h, w).to(dtype=cg.dtype)
            w_cm8 = getattr(self, f"w_cm8_{level}").view(c_coef, 8, 1, 1).to(dtype=cg.dtype)
            u_coef = coef_base + self.coef_proto_bn[level](pooled_proto) + xy_bias + F.conv2d(geom8, w_cm8)

            if has_neg:
                coef_hid = F.silu(u_coef)
                coef_neg = self.coef_neg_out[level](F.silu(u_coef.neg()))
                coef_hid = coef_hid + self.coef_spatial[level](coef_hid)
            else:
                coef_neg = None
                coef_hid = F.silu(u_coef, inplace=True)
                coef_hid = coef_hid + self.coef_spatial[level](coef_hid)

            cr_out = self.coef_readout[level](coef_hid)
            coef_nchw = cr_out[:, :mask_dim]
            if coef_neg is not None:
                coef_nchw = coef_nchw + coef_neg
            cls_nchw = cls_0 + cr_out[:, mask_dim : mask_dim + c_cls]
            dfl_nchw = dfl_0 + cr_out[:, mask_dim + c_cls : mask_dim + c_cls + c_dfl]
            ref_nchw = cr_out[:, mask_dim + c_cls + c_dfl :]

            coef = coef_nchw.flatten(2).transpose(1, 2)
            cls_logit = cls_nchw.flatten(2).transpose(1, 2)
            dfl_prob = dfl_nchw.flatten(2).transpose(1, 2).float().reshape(b, hw, 4, self.reg_max).softmax(dim=-1)
            dist = torch.matmul(dfl_prob, self.dfl_proj) * scale
            fine_offset = torch.tanh(ref_nchw.flatten(2).transpose(1, 2).float())
            distance = (dist + fine_offset) * stride
            box = torch.cat((center[None] - distance[..., :2], center[None] + distance[..., 2:]), dim=-1)

            boxes.append(box)
            logits.append(cls_logit)
            coefficients.append(coef)

        proto_src = prototypes.float()
        if self.vernier is not None:
            boxes, logits, coefficients = self.vernier(
                geo_reds, proto_src, boxes, logits, coefficients, img_w, img_h
            )
        if self.proto_solver is not None:
            logits, coefficients = self.proto_solver(
                proto_src, boxes, logits, coefficients, img_w, img_h
            )
        return {
            "logits": torch.cat(logits, dim=1),
            "boxes": torch.cat(boxes, dim=1),
            "coefficients": torch.cat(coefficients, dim=1),
            "box_scale": self.box_scale_out,
        }, []


class FastDeployedContext(nn.Module):
    """Algebraically folded & Triton register-fused replacement for DeployedContext.

    1. Folds GroupNorm(1, C) affine `(gamma, beta)` into `query` and `key_value` in float64
       (commuting across `AvgPool2d` when `padding=0`), making normalization S_N-symmetric
       across `(C, H, W)` so NHWC `channels_last` layout is preserved with zero transposes
       and zero float32 autocast promotions.
    2. Fuses `query` + `key_value` into a single `qkv` 1x1 conv when `kv_stride == 1`.
    3. On CUDA, fuses `x + cpe(x)` + `GroupNorm(1, C)` into `_cpe_add_gn1_stats_kernel` +
       `_gn1_apply_kernel`, and fuses NHWC/NCHW head unpacking + 2D-RoPE rotation into a
       single `_qkv_2d_rope_pack_kernel` launch (~10 launches vs 49 per context block!).
    """

    def __init__(self, src: DeployedContext):
        super().__init__()
        self.dimension = src.dimension
        self.heads = src.heads
        self.head_dim = src.head_dim
        self.kv_stride = src.kv_stride
        self.default_hw = src.default_hw
        self.cpe = copy.deepcopy(src.cpe)
        self.pool = copy.deepcopy(src.pool)
        self.project = copy.deepcopy(src.project)
        self.ffn = copy.deepcopy(src.ffn)

        # Exact highway bias gauge: fold project.bias forward into ffn[0].bias and ffn[2].bias in float64
        # so project runs as a single bias-free BLAS beta=1 addmm_ kernel on the residual highway!
        ffn0_conv = self.ffn[0][0] if isinstance(self.ffn[0], nn.Sequential) else self.ffn[0]
        ffn2_conv = self.ffn[2][0] if isinstance(self.ffn[2], nn.Sequential) else self.ffn[2]
        if (
            isinstance(self.project, nn.Conv2d)
            and self.project.bias is not None
            and isinstance(ffn0_conv, nn.Conv2d)
            and isinstance(ffn2_conv, nn.Conv2d)
        ):
            c_ch = self.project.out_channels
            b_proj = self.project.bias.detach().double()
            w_ffn0 = ffn0_conv.weight.detach().double().reshape(ffn0_conv.out_channels, c_ch)
            b_ffn0 = (
                ffn0_conv.bias.detach().double()
                if ffn0_conv.bias is not None
                else torch.zeros(ffn0_conv.out_channels, dtype=torch.float64, device=b_proj.device)
            )
            b_ffn0_new = (b_ffn0 + (w_ffn0 @ b_proj)).to(dtype=ffn0_conv.weight.dtype)
            if ffn0_conv.bias is None:
                ffn0_conv.bias = nn.Parameter(b_ffn0_new, requires_grad=False)
            else:
                ffn0_conv.bias.data.copy_(b_ffn0_new)

            b_ffn2 = (
                ffn2_conv.bias.detach().double()
                if ffn2_conv.bias is not None
                else torch.zeros(c_ch, dtype=torch.float64, device=b_proj.device)
            )
            b_ffn2_new = (b_ffn2 + b_proj).to(dtype=ffn2_conv.weight.dtype)
            if ffn2_conv.bias is None:
                ffn2_conv.bias = nn.Parameter(b_ffn2_new, requires_grad=False)
            else:
                ffn2_conv.bias.data.copy_(b_ffn2_new)
            self.project.bias = None

        gn: nn.GroupNorm = src.norm
        self.num_channels = int(gn.num_channels)
        self.gn_eps = float(gn.eps)
        gamma = gn.weight.detach().double()
        beta = gn.bias.detach().double()

        def _fold_gn(conv: nn.Conv2d) -> nn.Conv2d:
            out = copy.deepcopy(conv)
            w64 = conv.weight.detach().double()
            b64 = (
                conv.bias.detach().double()
                if conv.bias is not None
                else torch.zeros(w64.shape[0], dtype=torch.float64, device=w64.device)
            )
            w_new = w64 * gamma[None, :, None, None]
            b_new = b64 + (w64[:, :, 0, 0] @ beta)
            out.weight.data.copy_(w_new.to(dtype=conv.weight.dtype))
            if out.bias is None:
                out.bias = nn.Parameter(b_new.to(dtype=conv.weight.dtype), requires_grad=False)
            else:
                out.bias.data.copy_(b_new.to(dtype=conv.bias.dtype))
            return out

        q_folded = _fold_gn(src.query)
        kv_folded = _fold_gn(src.key_value)
        self.has_sep_kv = self.kv_stride > 1
        if self.has_sep_kv:
            self.query = q_folded
            self.key_value = kv_folded
            self.qkv = None
        else:
            qkv = nn.Conv2d(self.num_channels, 3 * self.dimension, 1, bias=True).to(
                device=q_folded.weight.device, dtype=q_folded.weight.dtype
            )
            qkv.weight.data[: self.dimension].copy_(q_folded.weight.data)
            qkv.weight.data[self.dimension :].copy_(kv_folded.weight.data)
            qkv.bias.data[: self.dimension].copy_(q_folded.bias.data)
            qkv.bias.data[self.dimension :].copy_(kv_folded.bias.data)
            self.qkv = qkv
            self.query = None
            self.key_value = None

        self.register_buffer("inv_freq", src.inv_freq.clone(), persistent=False)
        self.register_buffer("sin_q0", src.sin_q0.clone(), persistent=False)
        self.register_buffer("cos_q0", src.cos_q0.clone(), persistent=False)
        self.register_buffer("sin_k0", src.sin_k0.clone(), persistent=False)
        self.register_buffer("cos_k0", src.cos_k0.clone(), persistent=False)

        d_half = self.head_dim // 2
        self.register_buffer("sin_q0_half", src.sin_q0[0, 0, :, :d_half].float().contiguous(), persistent=False)
        self.register_buffer("cos_q0_half", src.cos_q0[0, 0, :, :d_half].float().contiguous(), persistent=False)
        self.register_buffer("sin_k0_half", src.sin_k0[0, 0, :, :d_half].float().contiguous(), persistent=False)
        self.register_buffer("cos_k0_half", src.cos_k0[0, 0, :, :d_half].float().contiguous(), persistent=False)

        for p in self.parameters():
            p.requires_grad_(False)

    def _apply(self, fn):
        super()._apply(fn)
        for name in ("sin_q0_half", "cos_q0_half", "sin_k0_half", "cos_k0_half"):
            buf = getattr(self, name, None)
            if buf is not None and buf.dtype != torch.float32:
                setattr(self, name, buf.float())
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h_t, w_t = x.shape
        h, w = int(h_t), int(w_t)
        d_half = self.head_dim // 2

        use_triton = (
            HAS_TRITON
            and x.is_cuda
            and not torch.onnx.is_in_onnx_export()
            and (h, w) == self.default_hw
            and d_half in (4, 8, 16, 32, 64)
        )
        if use_triton:
            is_cl = x.is_contiguous(memory_format=torch.channels_last)
            if not (is_cl or x.is_contiguous()):
                x = x.contiguous()
            cpe_out = self.cpe(x)
            if is_cl and not cpe_out.is_contiguous(memory_format=torch.channels_last):
                cpe_out = cpe_out.contiguous(memory_format=torch.channels_last)
            elif not is_cl and not cpe_out.is_contiguous():
                cpe_out = cpe_out.contiguous()

            n_elem = int(c) * h * w
            n_blks = 32
            chunk = 512
            y = torch.empty_like(cpe_out)
            z = torch.empty_like(cpe_out)
            stats = torch.empty((b, 2 * n_blks), device=x.device, dtype=torch.float32)

            _cpe_add_gn1_stats_kernel[(b, n_blks)](
                x,
                cpe_out,
                y,
                stats,
                n_elem,
                CHUNK=chunk,
                N_BLKS=n_blks,
                num_warps=4,
            )
            _gn1_apply_kernel[(b, n_blks)](
                y,
                stats,
                z,
                n_elem,
                1.0 / float(n_elem),
                self.gn_eps,
                CHUNK=chunk,
                N_BLKS=n_blks,
                num_warps=4,
            )

            hw = h * w
            if self.has_sep_kv:
                q_raw = self.query(z)
                pooled = self.pool(z)
                hk, wk = int(pooled.shape[-2]), int(pooled.shape[-1])
                kv_raw = self.key_value(pooled)
            else:
                q_raw = self.qkv(z)
                kv_raw = q_raw
                hk, wk = h, w
            hkwk = hk * wk

            q_out = torch.empty((b, self.heads, hw, self.head_dim), device=x.device, dtype=q_raw.dtype)
            k_out = torch.empty((b, self.heads, hkwk, self.head_dim), device=x.device, dtype=q_raw.dtype)
            v_out = torch.empty((b, self.heads, hkwk, self.head_dim), device=x.device, dtype=q_raw.dtype)

            _qkv_2d_rope_pack_kernel[(b * self.heads, triton.cdiv(hw, 32))](
                q_raw,
                kv_raw,
                self.sin_q0_half,
                self.cos_q0_half,
                self.sin_k0_half,
                self.cos_k0_half,
                q_out,
                k_out,
                v_out,
                q_raw.stride(0),
                q_raw.stride(1),
                q_raw.stride(2),
                q_raw.stride(3),
                kv_raw.stride(0),
                kv_raw.stride(1),
                kv_raw.stride(2),
                kv_raw.stride(3),
                w,
                hw,
                wk,
                hkwk,
                H_HEADS=self.heads,
                D_HALF=d_half,
                HAS_SEP_KV=self.has_sep_kv,
                num_warps=2,
            )

            val = F.scaled_dot_product_attention(q_out, k_out, v_out)
            if is_cl and self.project.bias is None:
                val_flat = val.transpose(1, 2).reshape(b * hw, self.dimension)
                y_2d = y.permute(0, 2, 3, 1).reshape(b * hw, int(c))
                if y_2d.dtype != val_flat.dtype:
                    y_2d = y_2d.to(dtype=val_flat.dtype)
                w_pr = self.project.weight
                if w_pr.dtype != y_2d.dtype:
                    w_pr = w_pr.to(dtype=y_2d.dtype)
                y_2d.addmm_(val_flat, w_pr.view(int(c), self.dimension).t())
                ffn0_c = self.ffn[0][0] if isinstance(self.ffn[0], nn.Sequential) else self.ffn[0]
                ffn2_c = self.ffn[2][0] if isinstance(self.ffn[2], nn.Sequential) else self.ffn[2]
                c_int = int(c)
                h_f0 = _run_pw_epilogue(y_2d, ffn0_c, has_silu=True)
                l1_ffn = self.ffn[1]
                if isinstance(l1_ffn, (FastDepthwiseConvSilu, FastRepDWConv)):
                    h_dw_2d = l1_ffn.forward_nhwc_2d(h_f0, b, h, w)
                else:
                    h_dw_2d = l1_ffn(h_f0.view(b, h, w, c_int).permute(0, 3, 1, 2)).permute(0, 2, 3, 1).reshape(b * hw, c_int)
                out_2d = _run_pw_epilogue(h_dw_2d, ffn2_c, has_silu=False, res_2d=y_2d)
                return out_2d.view(b, h, w, c_int).permute(0, 3, 1, 2)

            # val.transpose(1, 2).reshape(b, h, w, dim).permute(0, 3, 1, 2) is naturally channels_last!
            val_2d = val.transpose(1, 2).reshape(b, h, w, self.dimension).permute(0, 3, 1, 2)
            if not is_cl:
                val_2d = val_2d.contiguous()
            y = y + self.project(val_2d)
            y = y + self.ffn(y)
            return y

        # Exact PyTorch / CPU / ONNX / dynamic-resolution path
        x = x + self.cpe(x)
        xf = x.float()
        mean = xf.mean(dim=(1, 2, 3), keepdim=True)
        rstd = torch.rsqrt((xf - mean).square().mean(dim=(1, 2, 3), keepdim=True) + self.gn_eps)
        z = ((xf - mean) * rstd).to(dtype=x.dtype)

        if self.has_sep_kv:
            q = self.query(z).permute(0, 2, 3, 1).reshape(b, h * w, self.heads, self.head_dim).transpose(1, 2)
            pooled = self.pool(z)
            hk, wk = int(pooled.shape[-2]), int(pooled.shape[-1])
            kv = self.key_value(pooled).permute(0, 2, 3, 1).reshape(b, hk * wk, 2, self.heads, self.head_dim)
            k, v = kv.unbind(2)
            k, v = k.transpose(1, 2), v.transpose(1, 2)
        else:
            hk, wk = h, w
            qkv = self.qkv(z).permute(0, 2, 3, 1).reshape(b, h * w, 3, self.heads, self.head_dim)
            q, k, v = qkv.unbind(2)
            q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)

        if (h, w) == self.default_hw:
            sin_q = self.sin_q0.to(dtype=q.dtype)
            cos_q = self.cos_q0.to(dtype=q.dtype)
            sin_k = self.sin_k0.to(dtype=k.dtype)
            cos_k = self.cos_k0.to(dtype=k.dtype)
        else:
            sq, cq = DeployedContext._build_rope(h, w, self.inv_freq)
            sk, ck = DeployedContext._build_rope(hk, wk, self.inv_freq)
            sin_q, cos_q = sq.to(dtype=q.dtype), cq.to(dtype=q.dtype)
            sin_k, cos_k = sk.to(dtype=k.dtype), ck.to(dtype=k.dtype)

        q = DeployedContext._rope(q, sin_q, cos_q)
        k = DeployedContext._rope(k, sin_k, cos_k)
        if torch.onnx.is_in_onnx_export():
            attn = (torch.matmul(q, k.transpose(-2, -1)) * (self.head_dim ** -0.5)).softmax(dim=-1)
            value = torch.matmul(attn, v)
        else:
            value = F.scaled_dot_product_attention(q, k, v)
        value = value.transpose(1, 2).reshape(b, h, w, self.dimension).permute(0, 3, 1, 2)
        x = x + self.project(value)
        x = x + self.ffn(x)
        return x


class FastProtoGenerator(nn.Module):
    """Algebraically fused 56-channel (32 proto + 24 vis_proto) prototype generator.

    Composes `vernier.vis_preproj (32 -> 24)` into `refine[4] (H -> 32)` and `coord_basis0`
    in float64 so one single `refine_56 (H -> 56)` 1x1 conv emits both `prototypes` and
    `vis_protos` simultaneously! In `channels_last` (`NHWC`), `pv56.permute(0, 2, 3, 1)`
    is ALREADY contiguous in memory (`0` transpose copy kernels, `1` cache line per sample!).
    """

    def __init__(self, src: DeployedProtoGenerator, vernier_mod: nn.Module | None = None):
        super().__init__()
        self.detail = copy.deepcopy(src.detail)
        self.p3_ctx = copy.deepcopy(src.p3_ctx)
        self.p4_ctx = copy.deepcopy(src.p4_ctx)
        self.p5_ctx = copy.deepcopy(src.p5_ctx) if src.p5_ctx is not None else None
        self.default_hw = src.default_hw

        refine_children = list(src.refine.children())
        self.refine_pre = copy.deepcopy(nn.Sequential(*refine_children[:-1]))
        r4: nn.Conv2d = refine_children[-1]
        in_ch = int(r4.in_channels)
        mask_dim = int(r4.out_channels)
        self.mask_dim = mask_dim
        self.has_vis = vernier_mod is not None and hasattr(vernier_mod, "w_pr") and mask_dim == 32

        if self.has_vis:
            w_vp = vernier_mod.w_pr.detach().permute(0, 2, 1).reshape(24, 32, 1, 1).contiguous()
            b_vp = vernier_mod.b_pr.detach().reshape(24).contiguous()
            w_vis, b_vis = _compose_1x1(w_vp, b_vp, r4)

            ref_out = nn.Conv2d(in_ch, 56, 1, bias=True).to(device=r4.weight.device, dtype=r4.weight.dtype)
            ref_out.weight.data[:32].copy_(r4.weight.data)
            ref_out.weight.data[32:].copy_(w_vis)
            ref_out.bias.data[:32].copy_(r4.bias.data)
            ref_out.bias.data[32:].copy_(b_vis)
            self.refine_out = ref_out

            w_cp = src.coord_proj.weight.detach()
            w_cp_vis = (
                (w_vp.double().reshape(24, 32) @ w_cp.double().reshape(32, 6))
                .reshape(24, 6, 1, 1)
                .to(dtype=w_cp.dtype)
            )
            cp_out = nn.Conv2d(6, 56, 1, bias=False).to(device=w_cp.device, dtype=w_cp.dtype)
            cp_out.weight.data[:32].copy_(w_cp)
            cp_out.weight.data[32:].copy_(w_cp_vis)
            self.coord_proj_out = cp_out

            with torch.no_grad():
                cb32 = src.coord_basis0.detach()
                cb_vis = F.conv2d(cb32.double(), w_vp.double()).to(dtype=cb32.dtype)
                cb56 = torch.cat((cb32, cb_vis), dim=1).contiguous()
            self.register_buffer("coord_bias_out", cb56, persistent=False)
        else:
            self.refine_out = copy.deepcopy(r4)
            self.coord_proj_out = copy.deepcopy(src.coord_proj)
            self.register_buffer("coord_bias_out", src.coord_basis0.clone(), persistent=False)

        self._cb_cache: dict[tuple[int, torch.dtype, bool], torch.Tensor] = {}
        self._res_split_cache: dict[tuple[int, torch.dtype], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}

        # Algebraically detect trailing ProtoResBlock (x + pw(dw(x))) before linear refine_out!
        pre_kids = list(self.refine_pre.children())
        if len(pre_kids) >= 2 and isinstance(pre_kids[-1], ProtoResBlock):
            res_blk: ProtoResBlock = pre_kids[-1]
            res_pw = res_blk.pw[0] if isinstance(res_blk.pw, nn.Sequential) else res_blk.pw
            if isinstance(res_pw, nn.Conv2d) and isinstance(self.refine_out, nn.Conv2d):
                self.refine_trunk = nn.Sequential(*pre_kids[:-1])
                self.res_dw = res_blk.dw
                self.res_pw = res_pw
            else:
                self.refine_trunk = None
                self.res_dw = None
                self.res_pw = None
        else:
            self.refine_trunk = None
            self.res_dw = None
            self.res_pw = None

        for p in self.parameters():
            p.requires_grad_(False)

    def _get_res_split_weights(self, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        key = (self.refine_out.weight.data_ptr(), dtype)
        cached = self._res_split_cache.get(key)
        if cached is not None:
            return cached
        out_ch = self.refine_out.out_channels
        in_ch = self.refine_out.in_channels
        w_u64 = self.refine_out.weight.detach().double().reshape(out_ch, in_ch)
        b_u64 = (
            self.refine_out.bias.detach().double()
            if self.refine_out.bias is not None
            else torch.zeros(out_ch, dtype=torch.float64, device=w_u64.device)
        )
        w_pw64 = self.res_pw.weight.detach().double().reshape(in_ch, in_ch)
        b_pw64 = (
            self.res_pw.bias.detach().double()
            if self.res_pw.bias is not None
            else torch.zeros(in_ch, dtype=torch.float64, device=w_u64.device)
        )
        w_d64 = w_u64 @ w_pw64
        b_tot = (b_u64 + (w_u64 @ b_pw64)).float().contiguous()
        wu_kn = w_u64.t().to(dtype=dtype).contiguous()
        wd_kn = w_d64.t().to(dtype=dtype).contiguous()
        if len(self._res_split_cache) >= 4:
            self._res_split_cache.clear()
        vals = (wu_kn, wd_kn, b_tot)
        self._res_split_cache[key] = vals
        return vals

    def _get_coord_bias(self, dtype: torch.dtype, is_cl: bool) -> torch.Tensor:
        key = (self.coord_bias_out.data_ptr(), dtype, is_cl)
        cached = self._cb_cache.get(key)
        if cached is not None:
            return cached
        cb = self.coord_bias_out if self.coord_bias_out.dtype == dtype else self.coord_bias_out.to(dtype=dtype)
        cb = cb.contiguous(memory_format=torch.channels_last) if is_cl else cb.contiguous()
        if len(self._cb_cache) >= 4:
            self._cb_cache.clear()
        self._cb_cache[key] = cb
        return cb

    def forward_pv(self, c2: torch.Tensor, features) -> torch.Tensor:
        p3, p4, p5 = features
        b = int(c2.shape[0])
        h, w = int(c2.shape[-2]), int(c2.shape[-1])
        use_fast = HAS_TRITON and c2.is_cuda and not torch.onnx.is_in_onnx_export()
        if self.p5_ctx is not None:
            p5_f = self.p5_ctx(p5)
            p4_c = self.p4_ctx[0] if isinstance(self.p4_ctx, (nn.Sequential, FastPointwiseSilu)) else None
            if (
                use_fast
                and p4_c is not None
                and p4.is_contiguous(memory_format=torch.channels_last)
                and p5_f.is_contiguous(memory_format=torch.channels_last)
            ):
                p4_feat = _run_pw_up2x_add(p4, p4_c, p5_f, pre_silu=True)
            else:
                p4_feat = self.p4_ctx(p4)
                p4_feat = (
                    _run_upsample2x_add_nhwc(p4_feat, p5_f)
                    if use_fast and p4_feat.is_contiguous(memory_format=torch.channels_last) and p5_f.is_contiguous(memory_format=torch.channels_last)
                    else p4_feat + F.interpolate(p5_f, size=p4.shape[-2:], mode="nearest")
                )
        else:
            p4_feat = self.p4_ctx(p4)

        p3_c = self.p3_ctx[0] if isinstance(self.p3_ctx, (nn.Sequential, FastPointwiseSilu)) else None
        if (
            use_fast
            and p3_c is not None
            and p3.is_contiguous(memory_format=torch.channels_last)
            and p4_feat.is_contiguous(memory_format=torch.channels_last)
        ):
            ctx_80 = _run_pw_up2x_add(p3, p3_c, p4_feat, pre_silu=True)
        else:
            p3_f = self.p3_ctx(p3)
            ctx_80 = (
                _run_upsample2x_add_nhwc(p3_f, p4_feat)
                if use_fast and p3_f.is_contiguous(memory_format=torch.channels_last) and p4_feat.is_contiguous(memory_format=torch.channels_last)
                else p3_f + F.interpolate(p4_feat, size=p3.shape[-2:], mode="nearest")
            )

        det_c = self.detail[0] if isinstance(self.detail, (nn.Sequential, FastPointwiseSilu)) else None
        if (
            use_fast
            and det_c is not None
            and c2.is_contiguous(memory_format=torch.channels_last)
            and ctx_80.is_contiguous(memory_format=torch.channels_last)
        ):
            fused = _run_pw_up2x_add(c2, det_c, ctx_80, pre_silu=True)
        else:
            det = self.detail(c2)
            fused = (
                _run_upsample2x_add_nhwc(det, ctx_80)
                if use_fast and det.is_contiguous(memory_format=torch.channels_last) and ctx_80.is_contiguous(memory_format=torch.channels_last)
                else det + F.interpolate(ctx_80, size=(h, w), mode="nearest")
            )

        if (
            use_fast
            and self.refine_trunk is not None
            and (h, w) == self.default_hw
            and fused.is_contiguous(memory_format=torch.channels_last)
            and isinstance(self.refine_out, nn.Conv2d)
        ):
            u_4d = self.refine_trunk(fused)
            if u_4d.is_contiguous(memory_format=torch.channels_last) and u_4d.dtype in (torch.float16, torch.bfloat16):
                out_ch = self.refine_out.out_channels
                in_ch = self.refine_out.in_channels
                m_px = b * h * w
                u_2d = u_4d.permute(0, 2, 3, 1).reshape(m_px, in_ch)
                if isinstance(self.res_dw, (FastDepthwiseConvSilu, FastRepDWConv)):
                    d_2d = self.res_dw.forward_nhwc_2d(u_2d, b, h, w)
                else:
                    d_2d = self.res_dw(u_4d).permute(0, 2, 3, 1).reshape(m_px, in_ch)
                wu_kn, wd_kn, b_tot = self._get_res_split_weights(u_2d.dtype)
                cb_2d = self._get_coord_bias(u_2d.dtype, True).permute(0, 2, 3, 1).reshape(h * w, out_ch)
                pv_2d = torch.empty((m_px, out_ch), device=u_2d.device, dtype=u_2d.dtype)
                bm = 128 if m_px >= 16384 else 64
                bn = 64
                bk = 32
                _split_pw_coord_epilogue_kernel[(triton.cdiv(m_px, bm) * triton.cdiv(out_ch, bn),)](
                    u_2d,
                    d_2d,
                    wu_kn,
                    wd_kn,
                    b_tot,
                    cb_2d,
                    pv_2d,
                    m_px,
                    HW=h * w,
                    C_IN=in_ch,
                    N_OUT=out_ch,
                    BLOCK_M=bm,
                    BLOCK_N=bn,
                    BLOCK_K=bk,
                    num_warps=4,
                )
                return pv_2d.view(b, h, w, out_ch).permute(0, 3, 1, 2)

        pre = self.refine_pre(fused)
        if (
            use_fast
            and (h, w) == self.default_hw
            and pre.is_contiguous(memory_format=torch.channels_last)
            and isinstance(self.refine_out, nn.Conv2d)
        ):
            out_ch = self.refine_out.out_channels
            in_ch = self.refine_out.in_channels
            cb_2d = self._get_coord_bias(pre.dtype, True).permute(0, 2, 3, 1).reshape(h * w, out_ch)
            pv_2d = _run_pw_epilogue(
                pre.permute(0, 2, 3, 1).reshape(b * h * w, in_ch),
                self.refine_out,
                has_silu=False,
                res_2d=cb_2d,
                res_mod_hw=h * w,
            )
            return pv_2d.view(b, h, w, out_ch).permute(0, 3, 1, 2)

        pv = self.refine_out(pre)
        if (h, w) == self.default_hw:
            if torch.onnx.is_in_onnx_export():
                return pv + self.coord_bias_out.to(dtype=pv.dtype)
            is_cl = pv.is_contiguous(memory_format=torch.channels_last)
            cb = self._get_coord_bias(pv.dtype, is_cl)
            return pv.add_(cb)
        coords = DeployedProtoGenerator._build_coords(h, w, pv.device, self.coord_proj_out.weight.dtype)
        return pv + self.coord_proj_out(coords).to(dtype=pv.dtype)

    def forward_both(self, c2: torch.Tensor, features) -> tuple[torch.Tensor, torch.Tensor | None]:
        pv = self.forward_pv(c2, features)
        if self.has_vis:
            return pv[:, :32], pv[:, 32:]
        return pv, None

    def forward(self, c2: torch.Tensor, features) -> torch.Tensor:
        pv = self.forward_pv(c2, features)
        return pv[:, : self.mask_dim] if self.has_vis else pv


class FastFusedStem(nn.Module):
    """2-kernel zero-normed-copy NHWC Stem replacement (fuses input normalization + 3x3s2 + SiLU + TC 3x3s2 + SiLU)."""

    def __init__(self, src_stem: nn.Sequential, inv_std: torch.Tensor | None, neg_mean_std: torch.Tensor | None):
        super().__init__()
        self.stem0 = copy.deepcopy(src_stem[0])
        self.stem1 = copy.deepcopy(src_stem[1])
        self.has_norm = inv_std is not None and neg_mean_std is not None
        if self.has_norm:
            self.register_buffer("inv_std_1d", inv_std.detach().float().reshape(3).contiguous(), persistent=False)
            self.register_buffer("neg_mean_1d", neg_mean_std.detach().float().reshape(3).contiguous(), persistent=False)
        self._s0_cache: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        self._s1_cache: dict[tuple[int, torch.dtype], tuple[torch.Tensor, torch.Tensor]] = {}
        for p in self.parameters():
            p.requires_grad_(False)

    def _apply(self, fn):
        super()._apply(fn)
        for name in ("inv_std_1d", "neg_mean_1d"):
            buf = getattr(self, name, None)
            if buf is not None and buf.dtype != torch.float32:
                setattr(self, name, buf.float())
        return self

    def _get_s0_weights(self, c0: nn.Conv2d) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        key = int(c0.weight.data_ptr())
        cached = self._s0_cache.get(key)
        if cached is not None:
            return cached
        dev = c0.weight.device
        cout = c0.out_channels
        cpad = max(16, triton.next_power_of_2(cout))
        w64 = c0.weight.detach().double().permute(1, 2, 3, 0).reshape(3, 9, cout)  # [3, 9, cout]
        b64 = (
            c0.bias.detach().double()
            if c0.bias is not None
            else torch.zeros(cout, dtype=torch.float64, device=dev)
        )
        invs64 = self.inv_std_1d.double().view(3, 1, 1)
        nm64 = self.neg_mean_1d.double().view(3, 1, 1)
        w_eff64 = (w64 * invs64).reshape(27, cout)
        b_int64 = b64 + (w64 * nm64).sum(dim=(0, 1))

        w_eff = torch.zeros((27, cpad), device=dev, dtype=torch.float32)
        w_eff[:, :cout].copy_(w_eff64.float())
        b_int = torch.zeros((cpad,), device=dev, dtype=torch.float32)
        b_int[:cout].copy_(b_int64.float())
        b_raw = torch.zeros((cpad,), device=dev, dtype=torch.float32)
        b_raw[:cout].copy_(b64.float())
        vals = (w_eff, b_int, b_raw)
        self._s0_cache[key] = vals
        return vals

    def _get_s1_weights(self, c1: nn.Conv2d, out_dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        key = (int(c1.weight.data_ptr()), out_dtype)
        cached = self._s1_cache.get(key)
        if cached is not None:
            return cached
        dev = c1.weight.device
        cin, cout = c1.in_channels, c1.out_channels
        kpad = max(16, triton.next_power_of_2(cin))
        cpad = max(16, triton.next_power_of_2(cout))
        w_src = c1.weight.detach().to(dtype=out_dtype).permute(2, 3, 1, 0).reshape(9, cin, cout)
        w_pad = torch.zeros((9, kpad, cpad), device=dev, dtype=out_dtype)
        w_pad[:, :cin, :cout].copy_(w_src)
        b_f32 = torch.zeros((cpad,), device=dev, dtype=torch.float32)
        if c1.bias is not None:
            b_f32[:cout].copy_(c1.bias.detach().float())
        if len(self._s1_cache) >= 4:
            self._s1_cache.clear()
        vals = (w_pad, b_f32)
        self._s1_cache[key] = vals
        return vals

    def forward_from_raw_images(self, images: torch.Tensor) -> torch.Tensor:
        c0 = self.stem0[0] if isinstance(self.stem0, nn.Sequential) else self.stem0
        c1 = self.stem1[0] if isinstance(self.stem1, nn.Sequential) else self.stem1
        out_dtype = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled() else images.dtype
        if (
            HAS_TRITON
            and self.has_norm
            and images.is_cuda
            and not torch.onnx.is_in_onnx_export()
            and images.is_contiguous(memory_format=torch.channels_last)
            and isinstance(c0, nn.Conv2d)
            and isinstance(c1, nn.Conv2d)
            and c0.in_channels == 3
            and c0.out_channels <= 32
            and c1.out_channels <= 64
            and out_dtype in (torch.float16, torch.bfloat16)
        ):
            b, _, h_in, w_in = images.shape
            h0, w0 = h_in // 2, w_in // 2
            h1, w1 = h0 // 2, w0 // 2
            s_ch = c0.out_channels
            out_ch = c1.out_channels
            s_pad = max(16, triton.next_power_of_2(s_ch))
            o_pad = max(16, triton.next_power_of_2(out_ch))

            w_eff, b_int, b_raw = self._get_s0_weights(c0)
            y0_nhwc = torch.empty((b, h0, w0, s_ch), device=images.device, dtype=out_dtype)
            bw = 64 if b * h0 >= 1024 else 32
            _stem0_norm_3x3s2_nhwc_kernel[(triton.cdiv(w0, bw), b * h0)](
                images.permute(0, 2, 3, 1),
                w_eff,
                b_int,
                b_raw,
                self.inv_std_1d,
                self.neg_mean_1d,
                y0_nhwc,
                h_in,
                w_in,
                h0,
                w0,
                C_OUT=s_ch,
                C_PAD=s_pad,
                BLOCK_W=bw,
                num_warps=2,
            )

            w1_pad, b1_f32 = self._get_s1_weights(c1, out_dtype)
            b_hw1 = b * h1 * w1
            y1_2d = torch.empty((b_hw1, out_ch), device=images.device, dtype=out_dtype)
            bm = 128 if b_hw1 >= 16384 else 64
            _stem1_tc_3x3s2_nhwc_kernel[(triton.cdiv(b_hw1, bm),)](
                y0_nhwc,
                w1_pad,
                b1_f32,
                y1_2d,
                b_hw1,
                h0,
                w0,
                h1,
                w1,
                C_IN=s_ch,
                C_IN_PAD=s_pad,
                C_OUT=out_ch,
                C_OUT_PAD=o_pad,
                HAS_BIAS=c1.bias is not None,
                BLOCK_M=bm,
                num_warps=4,
                num_stages=3 if b_hw1 >= 65536 else 2,
            )
            return y1_2d.view(b, h1, w1, out_ch).permute(0, 3, 1, 2)

        normed = torch.addcmul(
            self.neg_mean_1d.view(1, 3, 1, 1).to(images.dtype),
            images,
            self.inv_std_1d.view(1, 3, 1, 1).to(images.dtype),
        )
        return self.stem1(self.stem0(normed))

    def forward(self, normed: torch.Tensor) -> torch.Tensor:
        return self.stem1(self.stem0(normed))


class FastDeployedSparrowNext(SparrowNext):
    """Eval-only SparrowNext subclass routing fused stem + 56-ch prototypes directly into FastDeployedNextHead."""

    def forward(self, images: torch.Tensor):
        bb = self.backbone
        if (
            not self.training
            and isinstance(getattr(bb, "stem", None), FastFusedStem)
            and bb.stem.has_norm
            and images.is_cuda
            and not torch.onnx.is_in_onnx_export()
            and images.is_contiguous(memory_format=torch.channels_last)
        ):
            x = bb.stem.forward_from_raw_images(images)
            maps = []
            for level, stage in enumerate(bb.stages):
                if level:
                    x = bb.down[level - 1](x)
                x = stage(x)
                if level >= 2:
                    x = bb.context[level - 2](x)
                maps.append(x)
        else:
            inv_std = getattr(self, "_deploy_inv_std", None)
            if inv_std is not None:
                cache = getattr(self, "_norm_cache", None)
                if cache is None:
                    cache = {}
                    self.__dict__["_norm_cache"] = cache
                key = (inv_std.data_ptr(), images.dtype)
                pair = cache.get(key)
                if pair is None:
                    nms = self._deploy_neg_mean_std
                    pair = (
                        nms if nms.dtype == images.dtype else nms.to(dtype=images.dtype),
                        inv_std if inv_std.dtype == images.dtype else inv_std.to(dtype=images.dtype),
                    )
                    if len(cache) >= 4:
                        cache.clear()
                    cache[key] = pair
                normed = torch.addcmul(pair[0], images, pair[1])
            else:
                normed = (images - self.mean.to(dtype=images.dtype)) / self.std.to(dtype=images.dtype)
            maps = bb(normed)

        features = self.fusion(maps)
        if (
            not self.training
            and isinstance(self.proto_gen, FastProtoGenerator)
            and self.proto_gen.has_vis
            and isinstance(self.head, FastDeployedNextHead)
        ):
            pv56 = self.proto_gen.forward_pv(maps[0], features)
            prototypes = pv56[:, :32]
            one, _ = self.head(features, prototypes, pv56=pv56)
            return {"one": one, "prototypes": prototypes}
        return super().forward(images)


def cr_dummy_or_none(t: torch.Tensor):
    return None


def _get_dw_weights(conv: nn.Conv2d, out_dtype: torch.dtype):
    cache = conv.__dict__.get("_dw_cache")
    if cache is None:
        cache = {}
        conv.__dict__["_dw_cache"] = cache
    b_ptr = conv.bias.data_ptr() if conv.bias is not None else 0
    key = (conv.weight.data_ptr(), b_ptr, out_dtype)
    pair = cache.get(key)
    if pair is None:
        c = conv.in_channels
        k = conv.kernel_size[0]
        w_kc = conv.weight.detach().to(dtype=out_dtype).permute(2, 3, 0, 1).reshape(k * k, c).contiguous()
        b_f32 = conv.bias.detach().float().contiguous() if conv.bias is not None else w_kc
        if len(cache) >= 4:
            cache.clear()
        pair = (w_kc, b_f32)
        cache[key] = pair
    return pair


def _prefer_triton_dw(conv: nn.Conv2d, b: int, h_in: int, w_in: int) -> bool:
    return conv.kernel_size[0] in (3, 5)


def _run_dwconv_nhwc(
    x_nhwc: torch.Tensor,
    b: int,
    h_in: int,
    w_in: int,
    c_stride: int,
    conv: nn.Conv2d,
    has_silu: bool,
) -> torch.Tensor:
    k = conv.kernel_size[0]
    st = conv.stride[0]
    c = conv.out_channels
    h_out = (h_in - 1) // st + 1
    w_out = (w_in - 1) // st + 1
    out_dtype = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled() else x_nhwc.dtype
    w_kc, b_f32 = _get_dw_weights(conv, out_dtype)
    y_2d = torch.empty((b * h_out * w_out, c), device=x_nhwc.device, dtype=out_dtype)
    bc_cap = 64 if (k == 5 or b * h_out <= 40) else 128
    bc = min(bc_cap, max(16, triton.next_power_of_2(c)))
    bw = 32 if (b >= 8 and w_out >= 80) else (8 if w_out <= 40 else 16)
    n_warps = 2 if bw * bc <= 512 else 4
    grid = (triton.cdiv(c, bc), triton.cdiv(w_out, bw), b * h_out)
    _dwconv_nhwc_kernel[grid](
        x_nhwc,
        w_kc,
        b_f32,
        y_2d,
        h_in,
        w_in,
        h_out,
        w_out,
        C=c,
        C_STRIDE=c_stride,
        K=k,
        STRIDE=st,
        HAS_BIAS=conv.bias is not None,
        HAS_SILU=has_silu,
        BLOCK_W=bw,
        BLOCK_C=bc,
        num_warps=n_warps,
    )
    return y_2d


def _get_pw_weights(conv: nn.Conv2d, out_dtype: torch.dtype):
    cache = conv.__dict__.get("_pw_cache")
    if cache is None:
        cache = {}
        conv.__dict__["_pw_cache"] = cache
    b_ptr = conv.bias.data_ptr() if conv.bias is not None else 0
    key = (conv.weight.data_ptr(), b_ptr, out_dtype)
    pair = cache.get(key)
    if pair is None:
        n_out, k_in = conv.out_channels, conv.in_channels
        w_kn = conv.weight.detach().to(dtype=out_dtype).view(n_out, k_in).t().contiguous()
        b_f32 = conv.bias.detach().float().contiguous() if conv.bias is not None else w_kn
        if len(cache) >= 4:
            cache.clear()
        pair = (w_kn, b_f32)
        cache[key] = pair
    return pair


def _run_pw_epilogue(
    x_2d: torch.Tensor,
    conv: nn.Conv2d,
    has_silu: bool,
    res_2d: torch.Tensor | None = None,
    res_mod_hw: int = 0,
) -> torch.Tensor:
    m = x_2d.shape[0]
    k_in = conv.in_channels
    n_out = conv.out_channels
    out_dtype = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled() else x_2d.dtype
    if (
        HAS_TRITON
        and x_2d.is_cuda
        and not torch.onnx.is_in_onnx_export()
        and out_dtype in (torch.float16, torch.bfloat16)
        and k_in >= 16
        and n_out >= 16
        and x_2d.stride(1) == 1
    ):
        x_in = x_2d if x_2d.dtype == out_dtype else x_2d.to(dtype=out_dtype)
        w_kn, b_f32 = _get_pw_weights(conv, out_dtype)
        has_res = res_2d is not None
        if has_res:
            res_in = res_2d if res_2d.dtype == out_dtype else res_2d.to(dtype=out_dtype)
            if not res_in.is_contiguous():
                res_in = res_in.contiguous()
        else:
            res_in = x_in
        y_2d = torch.empty((m, n_out), device=x_2d.device, dtype=out_dtype)
        bm = 32 if m <= 1600 else (128 if m >= 16384 else 64)
        bn = 32 if n_out <= 32 else (128 if (n_out > 192 or (m >= 65536 and n_out >= 112)) else 64)
        bk = 32 if k_in <= 64 else 64
        n_warps = 2 if bm * bn <= 1024 else (8 if bm * bn >= 16384 else 4)
        n_stages = 4 if m >= 65536 else (3 if m >= 16384 else 2)
        grid = (triton.cdiv(m, bm) * triton.cdiv(n_out, bn),)
        _pw_gemm_epilogue_kernel[grid](
            x_in,
            w_kn,
            b_f32,
            res_in,
            y_2d,
            m,
            K_IN=k_in,
            N_OUT=n_out,
            X_STRIDE=int(x_in.stride(0)),
            HAS_BIAS=conv.bias is not None,
            HAS_SILU=has_silu,
            HAS_RES=has_res,
            RES_MOD_HW=res_mod_hw,
            BLOCK_M=bm,
            BLOCK_N=bn,
            BLOCK_K=bk,
            EVEN_M=(m % bm == 0) and (res_mod_hw == 0 or res_mod_hw % bm == 0),
            EVEN_N=(n_out % bn == 0),
            EVEN_K=(k_in % bk == 0),
            num_warps=n_warps,
            num_stages=n_stages,
        )
        return y_2d

    out = F.linear(x_2d, conv.weight.view(n_out, k_in), conv.bias)
    if res_2d is not None:
        if res_mod_hw > 0:
            out = out + res_2d.view(1, res_mod_hw, n_out).expand(m // res_mod_hw, res_mod_hw, n_out).reshape(m, n_out)
        else:
            out = out + res_2d
    if has_silu:
        out = F.silu(out, inplace=True)
    return out


def _run_pw_up2x_add(x_hi: torch.Tensor, conv: nn.Conv2d, lo: torch.Tensor, pre_silu: bool = True) -> torch.Tensor:
    b, k_in, h_hi, w_hi = x_hi.shape
    n_out = conv.out_channels
    m = b * h_hi * w_hi
    out_dtype = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled() else x_hi.dtype
    x_2d = x_hi.permute(0, 2, 3, 1).reshape(m, k_in)
    if x_2d.dtype != out_dtype:
        x_2d = x_2d.to(dtype=out_dtype)
    lo_in = lo if lo.dtype == out_dtype else lo.to(dtype=out_dtype)
    w_kn, b_f32 = _get_pw_weights(conv, out_dtype)
    y_2d = torch.empty((m, n_out), device=x_hi.device, dtype=out_dtype)
    bm = 32 if m <= 1600 else (128 if m >= 16384 else 64)
    bn = 32 if n_out <= 32 else (64 if n_out <= 192 else 128)
    bk = 32 if k_in <= 64 else 64
    n_warps = 2 if bm * bn <= 1024 else 4
    _pw_upsample2x_add_epilogue_kernel[(triton.cdiv(m, bm) * triton.cdiv(n_out, bn),)](
        x_2d,
        w_kn,
        b_f32,
        lo_in.permute(0, 2, 3, 1),
        y_2d,
        m,
        h_hi,
        w_hi,
        K_IN=k_in,
        N_OUT=n_out,
        HAS_BIAS=conv.bias is not None,
        PRE_SILU=pre_silu,
        BLOCK_M=bm,
        BLOCK_N=bn,
        BLOCK_K=bk,
        num_warps=n_warps,
    )
    return y_2d.view(b, h_hi, w_hi, n_out).permute(0, 3, 1, 2)


def _run_upsample2x_add_nhwc(hi: torch.Tensor, lo: torch.Tensor) -> torch.Tensor:
    b, c, h_hi, w_hi = hi.shape
    out = torch.empty_like(hi, memory_format=torch.channels_last)
    bc = min(128, max(16, triton.next_power_of_2(c)))
    bw = 16
    n_warps = 2 if bw * bc <= 512 else 4
    grid = (triton.cdiv(c, bc), triton.cdiv(w_hi, bw), b * h_hi)
    _upsample2x_add_nhwc_kernel[grid](
        hi.permute(0, 2, 3, 1),
        lo.permute(0, 2, 3, 1),
        out.permute(0, 2, 3, 1),
        h_hi,
        w_hi,
        C=c,
        BLOCK_W=bw,
        BLOCK_C=bc,
        num_warps=n_warps,
    )
    return out


def _run_add3_nhwc(a: torch.Tensor, b_t: torch.Tensor, c_t: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(a, memory_format=torch.channels_last)
    n_elem = a.numel()
    _add3_nhwc_kernel[(triton.cdiv(n_elem, 512),)](
        a.permute(0, 2, 3, 1),
        b_t.permute(0, 2, 3, 1),
        c_t.permute(0, 2, 3, 1),
        out.permute(0, 2, 3, 1),
        n_elem,
        BLOCK=512,
        num_warps=4,
    )
    return out


def _run_avgpool2x2_nhwc(x: torch.Tensor, c_out: int, c_stride: int) -> torch.Tensor:
    b, _, h_in, w_in = x.shape
    h_out = h_in // 2
    w_out = w_in // 2
    out = torch.empty((b, c_out, h_out, w_out), device=x.device, dtype=x.dtype, memory_format=torch.channels_last)
    bc = min(64, max(16, triton.next_power_of_2(c_out)))
    bw = 8 if w_out <= 40 else 16
    n_warps = 2 if bw * bc <= 512 else 4
    grid = (triton.cdiv(c_out, bc), triton.cdiv(w_out, bw), b * h_out)
    _avgpool2x2_nhwc_kernel[grid](
        x.permute(0, 2, 3, 1),
        out.permute(0, 2, 3, 1),
        h_out,
        w_out,
        C=c_out,
        C_STRIDE=c_stride,
        BLOCK_W=bw,
        BLOCK_C=bc,
        num_warps=n_warps,
    )
    return out


class FastDepthwiseConv2d(nn.Conv2d):
    """Single-kernel NHWC Triton 3x3 / 5x5 depthwise Conv2d + Bias epilogue."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if (
            HAS_TRITON
            and x.is_cuda
            and not torch.onnx.is_in_onnx_export()
            and x.is_contiguous(memory_format=torch.channels_last)
            and _prefer_triton_dw(self, x.shape[0], x.shape[2], x.shape[3])
        ):
            b, c, h, w = x.shape
            st = self.stride[0]
            h_out = (h - 1) // st + 1
            w_out = (w - 1) // st + 1
            y_2d = _run_dwconv_nhwc(x.permute(0, 2, 3, 1), b, h, w, c, self, False)
            return y_2d.view(b, h_out, w_out, c).permute(0, 3, 1, 2)
        return F.conv2d(x, self.weight, self.bias, self.stride, self.padding, self.dilation, self.groups)


class FastDepthwiseConvSilu(nn.Sequential):
    """Single-kernel NHWC Triton 3x3 / 5x5 depthwise Conv2d + Bias + SiLU."""

    def forward_nhwc_2d(self, x_2d: torch.Tensor, b: int, h: int, w: int, c_stride: int | None = None) -> torch.Tensor:
        conv: nn.Conv2d = self[0]
        if HAS_TRITON and _prefer_triton_dw(conv, b, h, w):
            return _run_dwconv_nhwc(x_2d, b, h, w, conv.in_channels if c_stride is None else c_stride, conv, True)
        c = conv.in_channels
        st = conv.stride[0]
        h_out = (h - 1) // st + 1
        w_out = (w - 1) // st + 1
        x_4d = x_2d.view(b, h, w, c).permute(0, 3, 1, 2)
        return F.silu(conv(x_4d), inplace=True).permute(0, 2, 3, 1).reshape(b * h_out * w_out, c)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        conv: nn.Conv2d = self[0]
        if (
            HAS_TRITON
            and x.is_cuda
            and not torch.onnx.is_in_onnx_export()
            and x.is_contiguous(memory_format=torch.channels_last)
            and _prefer_triton_dw(conv, x.shape[0], x.shape[2], x.shape[3])
        ):
            b, c, h, w = x.shape
            st = conv.stride[0]
            h_out = (h - 1) // st + 1
            w_out = (w - 1) // st + 1
            y_2d = _run_dwconv_nhwc(x.permute(0, 2, 3, 1), b, h, w, c, conv, True)
            return y_2d.view(b, h_out, w_out, c).permute(0, 3, 1, 2)
        return super().forward(x)


class FastRepDWConv(RepDWConv):
    """Single-kernel NHWC Triton 3x3 / 5x5 depthwise + Bias + SiLU replacement for fused RepDWConv."""

    def forward_nhwc_2d(self, x_2d: torch.Tensor, b: int, h: int, w: int, c_stride: int | None = None) -> torch.Tensor:
        conv: nn.Conv2d = self.reparam
        has_silu = isinstance(self.activation, nn.SiLU)
        if HAS_TRITON and _prefer_triton_dw(conv, b, h, w):
            return _run_dwconv_nhwc(x_2d, b, h, w, conv.in_channels if c_stride is None else c_stride, conv, has_silu)
        c = conv.in_channels
        st = conv.stride[0]
        h_out = (h - 1) // st + 1
        w_out = (w - 1) // st + 1
        out_4d = self.activation(conv(x_2d.view(b, h, w, c).permute(0, 3, 1, 2)))
        return out_4d.permute(0, 2, 3, 1).reshape(b * h_out * w_out, c)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        conv = self.reparam
        if (
            HAS_TRITON
            and conv is not None
            and x.is_cuda
            and not torch.onnx.is_in_onnx_export()
            and x.is_contiguous(memory_format=torch.channels_last)
            and _prefer_triton_dw(conv, x.shape[0], x.shape[2], x.shape[3])
        ):
            b, c, h, w = x.shape
            st = conv.stride[0]
            h_out = (h - 1) // st + 1
            w_out = (w - 1) // st + 1
            has_silu = isinstance(self.activation, nn.SiLU)
            y_2d = _run_dwconv_nhwc(x.permute(0, 2, 3, 1), b, h, w, c, conv, has_silu)
            return y_2d.view(b, h_out, w_out, c).permute(0, 3, 1, 2)
        return super().forward(x)


class FastPointwiseConv2d(nn.Conv2d):
    """Zero-copy NHWC Tensor-Core / cuBLASLt route for 1x1 Conv2d (fuses bias epilogue & avoids cuDNN NHWC padding)."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.is_cuda and not torch.onnx.is_in_onnx_export() and x.is_contiguous(memory_format=torch.channels_last):
            b, cin, h, w = x.shape
            cout = self.out_channels
            m = b * h * w
            if HAS_TRITON and m >= 4096 and cin >= 16 and cout >= 16:
                y_2d = _run_pw_epilogue(x.permute(0, 2, 3, 1).reshape(m, cin), self, has_silu=False)
                return y_2d.view(b, h, w, cout).permute(0, 3, 1, 2)
            return (
                F.linear(x.permute(0, 2, 3, 1).reshape(m, cin), self.weight.view(cout, cin), self.bias)
                .view(b, h, w, cout)
                .permute(0, 3, 1, 2)
            )
        return F.conv2d(x, self.weight, self.bias, self.stride, self.padding, self.dilation, self.groups)


class FastGrouped2PointwiseSilu(nn.Sequential):
    """Single-kernel NHWC 2-group block-diagonal Tensor-Core 1x1 GEMM + Bias + SiLU (-50% MACs & weights!)."""

    def _get_g2_weights(self, conv: nn.Conv2d, out_dtype: torch.dtype):
        cache = conv.__dict__.get("_pw_cache")
        if cache is None:
            cache = {}
            conv.__dict__["_pw_cache"] = cache
        b_ptr = conv.bias.data_ptr() if conv.bias is not None else 0
        key = (conv.weight.data_ptr(), b_ptr, out_dtype, "g2")
        pair = cache.get(key)
        if pair is None:
            c_half = conv.out_channels // 2
            w_g2 = conv.weight.detach().to(dtype=out_dtype).view(2, c_half, c_half).transpose(1, 2).contiguous()
            b_f32 = conv.bias.detach().float().view(2, c_half).contiguous() if conv.bias is not None else w_g2
            if len(cache) >= 4:
                cache.clear()
            pair = (w_g2, b_f32)
            cache[key] = pair
        return pair

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        conv: nn.Conv2d = self[0]
        out_dtype = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled() else x.dtype
        if (
            HAS_TRITON
            and x.is_cuda
            and not torch.onnx.is_in_onnx_export()
            and x.is_contiguous(memory_format=torch.channels_last)
            and out_dtype in (torch.float16, torch.bfloat16)
            and conv.groups == 2
            and conv.in_channels == conv.out_channels
            and (conv.in_channels // 2) >= 16
        ):
            b, c_tot, h, w = x.shape
            c_half = c_tot // 2
            m = b * h * w
            x_2d = x.permute(0, 2, 3, 1).reshape(m, c_tot)
            if x_2d.dtype != out_dtype:
                x_2d = x_2d.to(dtype=out_dtype)
            w_g2, b_f32 = self._get_g2_weights(conv, out_dtype)
            y_2d = torch.empty((m, c_tot), device=x.device, dtype=out_dtype)
            bm = 32 if m <= 1600 else (128 if m >= 16384 else 64)
            bn = 32 if c_half <= 32 else (128 if (m >= 65536 and c_half >= 96) else 64)
            bk = 32
            n_warps = 2 if bm * bn <= 1024 else (8 if bm * bn >= 16384 else 4)
            grid = (triton.cdiv(m, bm) * triton.cdiv(c_half, bn), 2)
            _grouped2_pw_gemm_silu_kernel[grid](
                x_2d,
                w_g2,
                b_f32,
                y_2d,
                m,
                C_HALF=c_half,
                HAS_BIAS=conv.bias is not None,
                BLOCK_M=bm,
                BLOCK_N=bn,
                BLOCK_K=bk,
                num_warps=n_warps,
                num_stages=3 if m >= 16384 else 2,
            )
            return y_2d.view(b, h, w, c_tot).permute(0, 3, 1, 2)
        return super().forward(x)


class FastPointwiseSilu(nn.Sequential):
    """Single-kernel NHWC Tensor-Core 1x1 GEMM + Bias + SiLU epilogue."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if (
            HAS_TRITON
            and x.is_cuda
            and not torch.onnx.is_in_onnx_export()
            and x.is_contiguous(memory_format=torch.channels_last)
        ):
            b, cin, h, w = x.shape
            conv: nn.Conv2d = self[0]
            cout = conv.out_channels
            y_2d = _run_pw_epilogue(x.permute(0, 2, 3, 1).reshape(b * h * w, cin), conv, has_silu=True)
            return y_2d.view(b, h, w, cout).permute(0, 3, 1, 2)
        return super().forward(x)


class FastRepStage(nn.Module):
    """3-kernel-per-block Tensor-Core + NHWC-DW stage fusion for RepInvertedSpatial stages."""

    def __init__(self, stage_seq: nn.Sequential):
        super().__init__()
        blocks = [copy.deepcopy(b) for b in stage_seq]
        can_fold = len(blocks) >= 2 and all(
            isinstance(b, RepInvertedSpatial)
            and isinstance(b.layers[0], nn.Sequential)
            and isinstance(b.layers[0][0], nn.Conv2d)
            and isinstance(b.layers[2], nn.Conv2d)
            and b.layers[2].bias is not None
            for b in blocks
        )
        if can_fold:
            with torch.no_grad():
                b2_list = [b.layers[2].bias.detach().double() for b in blocks]
                delta_total = sum(b2_list)
                blocks[0].layers[2].bias.data.copy_(delta_total.to(dtype=blocks[0].layers[2].bias.dtype))
                for i in range(1, len(blocks)):
                    r_i = sum(b2_list[i:])
                    c0: nn.Conv2d = blocks[i].layers[0][0]
                    w0_64 = c0.weight.detach().double().reshape(c0.out_channels, c0.in_channels)
                    b0_64 = (
                        c0.bias.detach().double()
                        if c0.bias is not None
                        else torch.zeros(c0.out_channels, dtype=torch.float64, device=w0_64.device)
                    )
                    b0_new = (b0_64 - (w0_64 @ r_i)).to(dtype=c0.weight.dtype)
                    if c0.bias is None:
                        c0.bias = nn.Parameter(b0_new, requires_grad=False)
                    else:
                        c0.bias.data.copy_(b0_new)
                    blocks[i].layers[2].bias = None
        self.blocks = nn.ModuleList(blocks)
        for p in self.parameters():
            p.requires_grad_(False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.is_cuda and not torch.onnx.is_in_onnx_export() and x.is_contiguous(memory_format=torch.channels_last):
            b, c, h, w = x.shape
            n_px = b * h * w
            u_2d = x.permute(0, 2, 3, 1).reshape(n_px, c)
            for blk in self.blocks:
                c0_i: nn.Conv2d = blk.layers[0][0]
                hid_i = c0_i.out_channels
                hi_0 = _run_pw_epilogue(u_2d, c0_i, has_silu=True)
                l1_i = blk.layers[1]
                if isinstance(l1_i, (FastDepthwiseConvSilu, FastRepDWConv)):
                    hi_1_2d = l1_i.forward_nhwc_2d(hi_0, b, h, w)
                else:
                    hi_1_2d = l1_i(hi_0.view(b, h, w, hid_i).permute(0, 3, 1, 2)).permute(0, 2, 3, 1).reshape(n_px, hid_i)
                c2_i: nn.Conv2d = blk.layers[2]
                u_2d = _run_pw_epilogue(hi_1_2d, c2_i, has_silu=False, res_2d=u_2d)
            return u_2d.view(b, h, w, c).permute(0, 3, 1, 2)

        for blk in self.blocks:
            x = blk(x)
        return x


class FastPreActPartialRepBlock(nn.Module):
    """3-kernel zero-cat, zero-slice-copy Tensor-Core replacement for PreActPartialRepBlock."""

    def __init__(self, src: PreActPartialRepBlock):
        super().__init__()
        self.partial = src.partial
        self.spatial = copy.deepcopy(src.spatial)
        self.mix = copy.deepcopy(src.mix)
        self._tc_cache: dict[tuple[int, int, torch.dtype], tuple] = {}
        for p in self.parameters():
            p.requires_grad_(False)

    def _get_tc_weights(self, sp_conv: nn.Conv2d, m0_conv: nn.Conv2d, out_dtype: torch.dtype):
        key = (sp_conv.weight.data_ptr(), m0_conv.weight.data_ptr(), out_dtype)
        cached = self._tc_cache.get(key)
        if cached is not None:
            return cached
        p = self.partial
        hid, c = m0_conv.out_channels, m0_conv.in_channels
        w3x3 = sp_conv.weight.detach().to(dtype=out_dtype).permute(2, 3, 1, 0).reshape(9, p, p).contiguous()
        b3x3 = sp_conv.bias.detach().float().contiguous() if sp_conv.bias is not None else w3x3
        w0 = m0_conv.weight.detach().to(dtype=out_dtype).view(hid, c)
        wa = w0[:, :p].t().contiguous()
        wb = w0[:, p:].t().contiguous()
        b0 = m0_conv.bias.detach().float().contiguous() if m0_conv.bias is not None else wa
        if len(self._tc_cache) >= 4:
            self._tc_cache.clear()
        cached = (w3x3, b3x3, wa, wb, b0)
        self._tc_cache[key] = cached
        return cached

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.is_cuda and not torch.onnx.is_in_onnx_export() and x.is_contiguous(memory_format=torch.channels_last):
            m0_conv = self.mix[0][0] if isinstance(self.mix[0], nn.Sequential) else self.mix[0]
            m1_conv = self.mix[1][0] if isinstance(self.mix[1], nn.Sequential) else self.mix[1]
            if isinstance(m0_conv, nn.Conv2d) and isinstance(m1_conv, nn.Conv2d):
                b, c, h, w = x.shape
                p = self.partial
                n_px = b * h * w
                hid = m0_conv.out_channels
                out_dtype = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled() else x.dtype
                x_2d = x.permute(0, 2, 3, 1).reshape(n_px, c)
                sp_reparam = self.spatial.reparam if isinstance(self.spatial, RepSpatial) else None
                if (
                    HAS_TRITON
                    and sp_reparam is not None
                    and p == 64
                    and (c - p) >= 16
                    and out_dtype in (torch.float16, torch.bfloat16)
                ):
                    x_in = x_2d if x_2d.dtype == out_dtype else x_2d.to(dtype=out_dtype)
                    w3x3, b3x3, wa, wb, b0 = self._get_tc_weights(sp_reparam, m0_conv, out_dtype)
                    s_a_2d = torch.empty((n_px, 64), device=x.device, dtype=out_dtype)
                    bm3 = 32 if n_px <= 1600 else (128 if n_px >= 16384 else 64)
                    _conv3x3_dense64_strided_silu_kernel[(triton.cdiv(n_px, bm3),)](
                        x_in,
                        w3x3,
                        b3x3,
                        s_a_2d,
                        n_px,
                        h,
                        w,
                        HAS_BIAS=sp_reparam.bias is not None,
                        HAS_SILU=isinstance(self.spatial.activation, nn.SiLU),
                        C_STRIDE=c,
                        BLOCK_M=bm3,
                        num_warps=4,
                        num_stages=3 if n_px >= 16384 else 2,
                    )
                    u_2d = torch.empty((n_px, hid), device=x.device, dtype=out_dtype)
                    bm0 = 32 if n_px <= 1600 else (128 if n_px >= 16384 else 64)
                    bn0 = 128 if (hid > 192 or (n_px >= 65536 and hid >= 128)) else 64
                    _split_pw_gemm_silu_kernel[(triton.cdiv(n_px, bm0) * triton.cdiv(hid, bn0),)](
                        s_a_2d,
                        x_in,
                        wa,
                        wb,
                        b0,
                        u_2d,
                        n_px,
                        P=64,
                        KB=c - 64,
                        C_TOT=c,
                        N_OUT=hid,
                        HAS_BIAS=m0_conv.bias is not None,
                        BLOCK_M=bm0,
                        BLOCK_N=bn0,
                        BLOCK_K=32,
                        num_warps=8 if bm0 * bn0 >= 16384 else 4,
                        num_stages=3 if n_px >= 16384 else 2,
                    )
                    out_2d = _run_pw_epilogue(u_2d, m1_conv, has_silu=False, res_2d=x_in)
                    return out_2d.view(b, h, w, c).permute(0, 3, 1, 2)

                w0_2d = m0_conv.weight.view(hid, c)
                u_2d = F.linear(x_2d[:, p:], w0_2d[:, p:], m0_conv.bias)
                if HAS_TRITON and isinstance(self.spatial, (FastDepthwiseConvSilu, FastRepDWConv)):
                    s_a_2d = self.spatial.forward_nhwc_2d(x_2d, b, h, w, c_stride=c)
                else:
                    s_a = self.spatial(x[:, :p].contiguous(memory_format=torch.channels_last))
                    s_a_2d = s_a.permute(0, 2, 3, 1).reshape(n_px, p)
                if s_a_2d.dtype != u_2d.dtype:
                    s_a_2d = s_a_2d.to(dtype=u_2d.dtype)
                w0_a = w0_2d[:, :p]
                if w0_a.dtype != u_2d.dtype:
                    w0_a = w0_a.to(dtype=u_2d.dtype)
                u_2d.addmm_(s_a_2d, w0_a.t())
                F.silu(u_2d, inplace=True)
                out_2d = _run_pw_epilogue(u_2d, m1_conv, has_silu=False, res_2d=x_2d)
                return out_2d.view(b, h, w, c).permute(0, 3, 1, 2)

        a, b_part = x.split([self.partial, x.shape[1] - self.partial], dim=1)
        return x + self.mix(torch.cat((self.spatial(a), b_part), dim=1))


class FastNextBiFPN(NextBiFPN):
    """Fused NHWC BiFPN eliminating PixelUnshuffle, Cat, Interpolate+Add, and 3-way Add kernels."""

    def __init__(self, src: NextBiFPN):
        nn.Module.__init__(self)
        self.c2_reduce = copy.deepcopy(src.c2_reduce)
        self.p3_in = copy.deepcopy(src.p3_in)
        self.p4_in = copy.deepcopy(src.p4_in)
        self.p5_in = copy.deepcopy(src.p5_in)
        self.top = copy.deepcopy(src.top)
        self.down = copy.deepcopy(src.down)
        self.bottom = copy.deepcopy(src.bottom)
        self._p3_cache: dict[tuple[int, torch.dtype], tuple] = {}
        for p in self.parameters():
            p.requires_grad_(False)

    def _get_p3_in_weights(self, p3_conv: nn.Conv2d, c3_ch: int, c2r_ch: int, out_dtype: torch.dtype):
        key = (p3_conv.weight.data_ptr(), c3_ch, c2r_ch, out_dtype)
        cached = self._p3_cache.get(key)
        if cached is not None:
            return cached
        n_out = p3_conv.out_channels
        c3_pad = ((c3_ch + 31) // 32) * 32
        c2_pair = 2 * c2r_ch
        c2p_pad = ((c2_pair + 31) // 32) * 32
        dev = p3_conv.weight.device

        w = p3_conv.weight.detach().to(dtype=out_dtype).view(n_out, c3_ch + 4 * c2r_ch)
        wc3 = torch.zeros((c3_pad, n_out), device=dev, dtype=out_dtype)
        wc3[:c3_ch].copy_(w[:, :c3_ch].t())

        wc2_4d = w[:, c3_ch:].view(n_out, c2r_ch, 2, 2)
        wc2t = torch.zeros((c2p_pad, n_out), device=dev, dtype=out_dtype)
        wc2b = torch.zeros((c2p_pad, n_out), device=dev, dtype=out_dtype)
        wc2t[:c2_pair].copy_(wc2_4d[:, :, 0, :].permute(2, 1, 0).reshape(c2_pair, n_out))
        wc2b[:c2_pair].copy_(wc2_4d[:, :, 1, :].permute(2, 1, 0).reshape(c2_pair, n_out))

        b_f32 = p3_conv.bias.detach().float().contiguous() if p3_conv.bias is not None else wc3
        if len(self._p3_cache) >= 4:
            self._p3_cache.clear()
        cached = (wc3, wc2t, wc2b, b_f32, c3_pad, c2p_pad)
        self._p3_cache[key] = cached
        return cached

    def forward(self, maps):
        c2, c3, c4, c5 = maps
        if (
            HAS_TRITON
            and c2.is_cuda
            and not torch.onnx.is_in_onnx_export()
            and c2.is_contiguous(memory_format=torch.channels_last)
            and c3.is_contiguous(memory_format=torch.channels_last)
        ):
            out_dtype = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled() else c3.dtype
            p3_conv = self.p3_in[0] if isinstance(self.p3_in, nn.Sequential) else self.p3_in
            c2r = self.c2_reduce(c2)
            b, c3_ch, h3, w3 = c3.shape
            c2r_ch = int(c2r.shape[1])
            n_out = int(p3_conv.out_channels) if isinstance(p3_conv, nn.Conv2d) else 0
            if (
                out_dtype in (torch.float16, torch.bfloat16)
                and isinstance(p3_conv, nn.Conv2d)
                and p3_conv.in_channels == c3_ch + 4 * c2r_ch
                and n_out in (64, 128)
                and c2r.is_contiguous(memory_format=torch.channels_last)
            ):
                b_hw = b * h3 * w3
                c3_in = c3 if c3.dtype == out_dtype else c3.to(dtype=out_dtype)
                c2r_in = c2r if c2r.dtype == out_dtype else c2r.to(dtype=out_dtype)
                wc3, wc2t, wc2b, b_f32, c3_pad, c2p_pad = self._get_p3_in_weights(p3_conv, c3_ch, c2r_ch, out_dtype)
                p3_0_2d = torch.empty((b_hw, n_out), device=c3.device, dtype=out_dtype)
                bm = 32 if b_hw <= 1600 else (128 if b_hw >= 16384 else 64)
                _c2_unshuffle_p3_in_general_silu_kernel[(triton.cdiv(b_hw, bm),)](
                    c3_in.permute(0, 2, 3, 1),
                    c2r_in.permute(0, 2, 3, 1),
                    wc3,
                    wc2t,
                    wc2b,
                    b_f32,
                    p3_0_2d,
                    b_hw,
                    h3,
                    w3,
                    C3_CH=c3_ch,
                    C3_PAD=c3_pad,
                    C2R_CH=c2r_ch,
                    C2P_PAD=c2p_pad,
                    N_OUT=n_out,
                    HAS_BIAS=p3_conv.bias is not None,
                    BLOCK_M=bm,
                    num_warps=4,
                )
                p3_0 = p3_0_2d.view(b, h3, w3, n_out).permute(0, 3, 1, 2)
            else:
                p3_0 = self.p3_in(torch.cat((c3, F.pixel_unshuffle(c2r, 2)), dim=1))

            p4_0 = self.p4_in(c4)
            p5_0 = self.p5_in(c5)
            p5 = self.top[2](p5_0)
            p4 = self.top[1](
                _run_upsample2x_add_nhwc(p4_0, p5)
                if p4_0.is_contiguous(memory_format=torch.channels_last) and p5.is_contiguous(memory_format=torch.channels_last)
                else p4_0 + F.interpolate(p5, size=p4_0.shape[-2:], mode="nearest")
            )
            p3 = self.top[0](
                _run_upsample2x_add_nhwc(p3_0, p4)
                if p3_0.is_contiguous(memory_format=torch.channels_last) and p4.is_contiguous(memory_format=torch.channels_last)
                else p3_0 + F.interpolate(p4, size=p3_0.shape[-2:], mode="nearest")
            )
            d0 = self.down[0](p3)
            p4_out = self.bottom[0](
                _run_add3_nhwc(p4, p4_0, d0)
                if p4.is_contiguous(memory_format=torch.channels_last)
                and p4_0.is_contiguous(memory_format=torch.channels_last)
                and d0.is_contiguous(memory_format=torch.channels_last)
                else p4 + p4_0 + d0
            )
            d1 = self.down[1](p4_out)
            p5_out = self.bottom[1](
                _run_add3_nhwc(p5, p5_0, d1)
                if p5.is_contiguous(memory_format=torch.channels_last)
                and p5_0.is_contiguous(memory_format=torch.channels_last)
                and d1.is_contiguous(memory_format=torch.channels_last)
                else p5 + p5_0 + d1
            )
            return p3, p4_out, p5_out

        return super().forward(maps)


def _is_eligible_dwconv(m: nn.Module) -> bool:
    return (
        type(m) is nn.Conv2d
        and (
            (m.kernel_size == (3, 3) and m.padding == (1, 1))
            or (m.kernel_size == (5, 5) and m.padding == (2, 2))
        )
        and m.dilation == (1, 1)
        and m.stride in ((1, 1), (2, 2))
        and m.padding_mode == "zeros"
        and m.groups == m.in_channels == m.out_channels
        and m.in_channels >= 8
    )


def _is_eligible_pwconv(m: nn.Module) -> bool:
    return (
        type(m) is nn.Conv2d
        and m.kernel_size == (1, 1)
        and m.stride == (1, 1)
        and m.padding == (0, 0)
        and m.groups == 1
    )


def _is_eligible_g2_pwconv(m: nn.Module) -> bool:
    return (
        type(m) is nn.Conv2d
        and m.kernel_size == (1, 1)
        and m.stride == (1, 1)
        and m.padding == (0, 0)
        and m.groups == 2
        and m.in_channels == m.out_channels
        and (m.in_channels // 2) >= 16
    )


def _compact_conv_silu_sequentials(module: nn.Module) -> None:
    """Group adjacent `(Conv2d, SiLU)` pairs inside multi-layer `nn.Sequential`s (e.g. `dual_towers`, `refine_pre`)."""
    for name, child in list(module.named_children()):
        _compact_conv_silu_sequentials(child)
        if type(child) is nn.Sequential and len(child) > 2:
            items = list(child.children())
            new_items = []
            changed = False
            i = 0
            while i < len(items):
                if i + 1 < len(items) and type(items[i + 1]) is nn.SiLU:
                    if _is_eligible_dwconv(items[i]):
                        new_items.append(FastDepthwiseConvSilu(items[i], items[i + 1]))
                        changed = True
                        i += 2
                        continue
                    if _is_eligible_pwconv(items[i]):
                        new_items.append(FastPointwiseSilu(items[i], items[i + 1]))
                        changed = True
                        i += 2
                        continue
                    if _is_eligible_g2_pwconv(items[i]):
                        new_items.append(FastGrouped2PointwiseSilu(items[i], items[i + 1]))
                        changed = True
                        i += 2
                        continue
                new_items.append(items[i])
                i += 1
            if changed:
                setattr(module, name, nn.Sequential(*new_items))


def _upgrade_depthwise_convs(module: nn.Module) -> None:
    fused_conv_ids = set()
    for m in module.modules():
        if isinstance(m, FastDepthwiseConvSilu):
            fused_conv_ids.add(id(m[0]))
        elif type(m) is nn.Sequential and len(m) == 2 and _is_eligible_dwconv(m[0]) and type(m[1]) is nn.SiLU:
            m.__class__ = FastDepthwiseConvSilu
            fused_conv_ids.add(id(m[0]))
        elif (
            type(m) is RepDWConv
            and m.reparam is not None
            and _is_eligible_dwconv(m.reparam)
            and isinstance(m.activation, (nn.SiLU, nn.Identity))
        ):
            m.__class__ = FastRepDWConv
            fused_conv_ids.add(id(m.reparam))
    for m in module.modules():
        if id(m) not in fused_conv_ids and _is_eligible_dwconv(m):
            m.__class__ = FastDepthwiseConv2d


def _upgrade_pointwise_convs(module: nn.Module) -> None:
    fused_pw_ids = set()
    for m in module.modules():
        if isinstance(m, FastPointwiseSilu):
            fused_pw_ids.add(id(m[0]))
        elif type(m) is nn.Sequential and len(m) == 2 and _is_eligible_pwconv(m[0]) and type(m[1]) is nn.SiLU:
            m.__class__ = FastPointwiseSilu
            fused_pw_ids.add(id(m[0]))
    for m in module.modules():
        if id(m) not in fused_pw_ids and _is_eligible_pwconv(m):
            m.__class__ = FastPointwiseConv2d


def upgrade_deployed_next(deployed_model: nn.Module, fuse_dense_head: bool = True) -> nn.Module:
    """Hot-swap Silicon-Zero v5.0 HyperEngine modules across stem, backbone, neck, proto_gen, dense head, and refiners."""
    try:
        orig_p = next(deployed_model.parameters())
        orig_dev, orig_dtype = orig_p.device, orig_p.dtype
    except StopIteration:
        orig_dev, orig_dtype = torch.device("cpu"), torch.float32
    fold_on_cpu = orig_dev.type == "mps"
    if fold_on_cpu:
        deployed_model = deployed_model.to(device="cpu", dtype=torch.float32)

    if hasattr(deployed_model, "backbone"):
        if (
            fuse_dense_head
            and hasattr(deployed_model.backbone, "stem")
            and isinstance(deployed_model.backbone.stem, nn.Sequential)
            and len(deployed_model.backbone.stem) == 2
            and not isinstance(deployed_model.backbone.stem, FastFusedStem)
        ):
            deployed_model.backbone.stem = FastFusedStem(
                deployed_model.backbone.stem,
                getattr(deployed_model, "_deploy_inv_std", None),
                getattr(deployed_model, "_deploy_neg_mean_std", None),
            )
        if hasattr(deployed_model.backbone, "context"):
            for idx, ctx in enumerate(deployed_model.backbone.context):
                if isinstance(ctx, DeployedContext):
                    deployed_model.backbone.context[idx] = FastDeployedContext(ctx)
        if fuse_dense_head and hasattr(deployed_model.backbone, "stages"):
            for idx, stg in enumerate(deployed_model.backbone.stages):
                if isinstance(stg, nn.Sequential) and len(stg) >= 1 and isinstance(stg[0], RepInvertedSpatial):
                    deployed_model.backbone.stages[idx] = FastRepStage(stg)

    if fuse_dense_head and hasattr(deployed_model, "fusion"):
        if type(deployed_model.fusion) is NextBiFPN:
            deployed_model.fusion = FastNextBiFPN(deployed_model.fusion)
        for attr in ("top", "bottom"):
            ml = getattr(deployed_model.fusion, attr, None)
            if isinstance(ml, nn.ModuleList):
                for idx, blk in enumerate(ml):
                    if isinstance(blk, PreActPartialRepBlock):
                        ml[idx] = FastPreActPartialRepBlock(blk)

    head = deployed_model.head
    is_m32 = int(getattr(head, "mask_dim", 32)) == 32
    v_mod = getattr(head, "vernier", None)
    if is_m32 and v_mod is not None and not isinstance(v_mod, FastVernierAlign) and tuple(v_mod.w_pr.shape) == (3, 32, 8):
        head.vernier = FastVernierAlign(v_mod)
    if is_m32 and getattr(head, "proto_solver", None) is not None and not isinstance(head.proto_solver, FastProtoSolver):
        head.proto_solver = FastProtoSolver(head.proto_solver)
    if HAS_TRITON:
        head.fp16_grid = True
    if (
        fuse_dense_head
        and is_m32
        and not isinstance(head, FastDeployedNextHead)
        and getattr(head, "box_align", None) is None
        and (getattr(head, "post_coef_geom", None) is None or getattr(head, "proto_solver", None) is None)
        and head.reg_max == 16
    ):
        deployed_model.head = FastDeployedNextHead(head)

    if is_m32 and hasattr(deployed_model, "proto_gen") and isinstance(deployed_model.proto_gen, DeployedProtoGenerator):
        deployed_model.proto_gen = FastProtoGenerator(deployed_model.proto_gen, getattr(deployed_model.head, "vernier", None))

    if fuse_dense_head:
        _compact_conv_silu_sequentials(deployed_model)
        _upgrade_depthwise_convs(deployed_model)
        _upgrade_pointwise_convs(deployed_model)

    if type(deployed_model) is SparrowNext:
        deployed_model.__class__ = FastDeployedSparrowNext
    if fold_on_cpu:
        deployed_model = deployed_model.to(device=orig_dev, dtype=orig_dtype)
    return deployed_model


class CUDAGraphRunner:
    """Zero-Python-overhead static CUDA Graph runner with L2 Persisting SRAM weight pinning."""

    def __init__(
        self,
        model: nn.Module,
        batch_size: int = 1,
        img_size: int | tuple[int, int] = 640,
        fp16: bool = True,
        channels_last: bool = False,
        native_fp16: bool = True,
        pin_l2: bool = True,
    ):
        self.channels_last = bool(channels_last)
        self.batch_size = batch_size
        if isinstance(img_size, (tuple, list)):
            self.img_h, self.img_w = int(img_size[0]), int(img_size[1])
        else:
            self.img_h = self.img_w = int(img_size)
        self.img_size = (self.img_h, self.img_w) if self.img_h != self.img_w else self.img_h
        self.fp16 = fp16

        work_model = copy.deepcopy(model).eval()
        try:
            self.dev = next(work_model.parameters()).device
        except StopIteration:
            self.dev = torch.device("cuda:0")
        if self.dev.type != "cuda":
            self.dev = torch.device("cuda:0")
            work_model = work_model.to(self.dev)
        if self.channels_last:
            work_model = work_model.to(memory_format=torch.channels_last)

        use_native_half = False
        if fp16 and native_fp16:
            try:
                half_model = copy.deepcopy(work_model).half().eval()
                if self.channels_last:
                    half_model = half_model.to(memory_format=torch.channels_last)
                test_in = torch.zeros((batch_size, 3, self.img_h, self.img_w), device=self.dev, dtype=torch.float16)
                if self.channels_last:
                    test_in = test_in.contiguous(memory_format=torch.channels_last)
                with torch.inference_mode():
                    _ = half_model(test_in)
                work_model = half_model
                use_native_half = True
            except Exception:
                use_native_half = False

        self.model = work_model
        self.native_fp16 = use_native_half
        in_dtype = torch.float16 if use_native_half else torch.float32
        self.static_in = torch.zeros((batch_size, 3, self.img_h, self.img_w), device=self.dev, dtype=in_dtype)
        if self.channels_last:
            self.static_in = self.static_in.contiguous(memory_format=torch.channels_last)

        s = torch.cuda.Stream(device=self.dev)
        s.wait_stream(torch.cuda.current_stream(self.dev))
        with torch.cuda.stream(s), torch.inference_mode():
            for _ in range(3):
                if fp16 and not use_native_half:
                    with torch.autocast("cuda", dtype=torch.float16):
                        _ = self.model(self.static_in)
                else:
                    _ = self.model(self.static_in)
        torch.cuda.current_stream(self.dev).wait_stream(s)

        # Coalesce all model parameters, buffers, and populated kernel caches into 1 L2-pinned SRAM slab!
        self._weight_slab = None
        self.pinned_l2_bytes = 0
        if pin_l2 and getattr(torch.version, "hip", None) is None:
            dev_idx = self.dev.index if self.dev.index is not None else 0
            self._weight_slab, self.pinned_l2_bytes = pack_and_pin_model_weights_in_l2(
                self.model, stream=torch.cuda.current_stream(self.dev), dev_idx=dev_idx
            )
            s.wait_stream(torch.cuda.current_stream(self.dev))
            with torch.cuda.stream(s), torch.inference_mode():
                if fp16 and not use_native_half:
                    with torch.autocast("cuda", dtype=torch.float16):
                        _ = self.model(self.static_in)
                else:
                    _ = self.model(self.static_in)
            torch.cuda.current_stream(self.dev).wait_stream(s)

        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.device(self.dev), torch.inference_mode(), torch.cuda.graph(self.graph):
            if fp16 and not use_native_half:
                with torch.autocast("cuda", dtype=torch.float16):
                    self.static_out = self.model(self.static_in)
            else:
                self.static_out = self.model(self.static_in)

    def __call__(self, images: torch.Tensor):
        if images.data_ptr() != self.static_in.data_ptr():
            self.static_in.copy_(images, non_blocking=images.is_cuda or images.is_pinned())
        self.graph.replay()
        return self.static_out


class HyperTTARunner(nn.Module):
    """Zero-loss CUDA-Graphed Bijective Dense-Grid TTA Runner (`2view_640` & `4view_640_768`).

    - `2view_640`: Captures `[images, flip(images)] -> B=2 HyperEngine -> sparrow_launch_tta2_merge`
      into ONE single CUDAGraph replay (~0.9 ms on RTX 4090 for 35.74% Mask AP / 41.07% Box AP!).
    - `4view_640_768`: Captures `B=2 @ 640` + `B=2 @ 768` CUDAGraphs with exact bijective alignment
      (36.29% Mask AP / 41.37% Box AP in ~2.1 ms on RTX 4090!).
    """

    def __init__(
        self,
        fast_model_640: nn.Module,
        mode: str = "2view_640",
        fast_model_768: nn.Module | None = None,
        batch_size: int = 1,
        box_conf_pow: float = 1.5,
    ):
        super().__init__()
        if mode not in ("2view_640", "4view_640_768"):
            raise ValueError(f"Unsupported HyperTTARunner mode: {mode}")
        self.mode = mode
        self.batch_size = int(batch_size)
        self.box_conf_pow = float(box_conf_pow)
        self.config = copy.deepcopy(fast_model_640.config)
        n_views = 2 if mode == "2view_640" else 4
        self.config.mask_dim = int(fast_model_640.config.mask_dim) * n_views

        dev = torch.device("cuda")
        self.m640 = copy.deepcopy(fast_model_640).to(device=dev, memory_format=torch.channels_last).half().eval()
        self.m768 = (
            copy.deepcopy(fast_model_768).to(device=dev, memory_format=torch.channels_last).half().eval()
            if (mode == "4view_640_768" and fast_model_768 is not None)
            else None
        )
        self._hyper_lib = load_cuda_hyper_tail(dev)

        b = self.batch_size
        self.static_in = torch.zeros((b, 3, 640, 640), device=dev, dtype=torch.float16).contiguous(
            memory_format=torch.channels_last
        )
        self._slab640 = None
        self._slab768 = None

        if mode == "2view_640":
            def _step_2view():
                x2 = torch.cat((self.static_in, self.static_in.flip(-1)), dim=0).contiguous(
                    memory_format=torch.channels_last
                )
                out2 = self.m640(x2)
                l2 = out2["one"]["logits"]
                b2 = out2["one"]["boxes"]
                c2 = out2["one"]["coefficients"]
                p2 = out2["prototypes"]
                p_cat = torch.cat((p2[:b], p2[b:].flip(-1)), dim=1)
                if self._hyper_lib is not None:
                    out_l = torch.empty((b, 8400, l2.shape[-1]), device=dev, dtype=torch.float32)
                    out_b = torch.empty((b, 8400, 4), device=dev, dtype=torch.float32)
                    out_c = torch.empty((b, 8400, 64), device=dev, dtype=torch.float32)
                    self._hyper_lib.sparrow_launch_tta2_merge(
                        1 if l2.dtype == torch.float16 else 0,
                        l2.data_ptr(), b2.data_ptr(), c2.data_ptr(),
                        out_l.data_ptr(), out_b.data_ptr(), out_c.data_ptr(),
                        b, 8400, int(l2.shape[-1]),
                        80, 80, 40, 40, 20, 20,
                        640.0, 0.5, 0.5, self.box_conf_pow,
                        torch.cuda.current_stream(dev).cuda_stream,
                    )
                    return {"one": {"logits": out_l, "boxes": out_b, "coefficients": out_c}, "prototypes": p_cat}
                return self._merge_views_fallback(l2, b2, c2, p2, 640, 0.5)

            self._run_fn = _step_2view
        else:
            if self.m768 is None:
                raise ValueError("4view_640_768 requires fast_model_768 deployed at default_size=768")

            self._s768 = torch.cuda.Stream(device=dev)

            def _step_4view():
                main_s = torch.cuda.current_stream(dev)
                self._s768.wait_stream(main_s)
                x640_2 = torch.cat((self.static_in, self.static_in.flip(-1)), dim=0).contiguous(
                    memory_format=torch.channels_last
                )
                with torch.cuda.stream(self._s768):
                    in768 = F.interpolate(self.static_in, size=(768, 768), mode="bilinear", align_corners=False)
                    x768_2 = torch.cat((in768, in768.flip(-1)), dim=0).contiguous(memory_format=torch.channels_last)
                    o768 = self.m768(x768_2)
                o640 = self.m640(x640_2)
                main_s.wait_stream(self._s768)
                return self._merge_4view(o640, o768)

            self._run_fn = _step_4view

        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s), torch.inference_mode():
            for _ in range(3):
                _ = self._run_fn()
        torch.cuda.current_stream().wait_stream(s)

        self._slab640, _ = pack_and_pin_model_weights_in_l2(self.m640, stream=torch.cuda.current_stream())
        if self.m768 is not None:
            self._slab768, _ = pack_and_pin_model_weights_in_l2(self.m768, stream=torch.cuda.current_stream())

        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s), torch.inference_mode():
            _ = self._run_fn()
        torch.cuda.current_stream().wait_stream(s)

        self.graph = torch.cuda.CUDAGraph()
        with torch.inference_mode(), torch.cuda.graph(self.graph):
            self.static_out = self._run_fn()

    def _align_pair(self, out_2b: dict, scale_sz: int, wt: float):
        b = self.batch_size
        lf = out_2b["one"]["logits"].float()
        bf = out_2b["one"]["boxes"].float()
        cf = out_2b["one"]["coefficients"].float()
        pf = out_2b["prototypes"]
        n_cls = lf.shape[-1]
        r = 640.0 / float(scale_sz)

        pbc_parts = []
        off = 0
        for s in (8, 16, 32):
            hs = scale_sz // s
            h0 = 640 // s
            ns = hs * hs
            l0 = lf[:b, off : off + ns].reshape(b, hs, hs, n_cls)
            l1 = lf[b:, off : off + ns].reshape(b, hs, hs, n_cls).flip(2)
            p_pair_s = torch.cat((l0, l1), dim=0).sigmoid()

            b0 = bf[:b, off : off + ns].reshape(b, hs, hs, 4)
            b1 = bf[b:, off : off + ns].reshape(b, hs, hs, 4).flip(2)
            if scale_sz != 640:
                b0 = b0 * r
                b1 = b1 * r
            b1 = torch.stack((640.0 - b1[..., 2], b1[..., 1], 640.0 - b1[..., 0], b1[..., 3]), dim=-1)
            b_pair_s = torch.cat((b0, b1), dim=0)

            c0 = cf[:b, off : off + ns].reshape(b, hs, hs, 32)
            c1 = cf[b:, off : off + ns].reshape(b, hs, hs, 32).flip(2)
            c_pair_s = torch.cat((c0, c1), dim=0)

            pbc = torch.cat((p_pair_s, b_pair_s, c_pair_s), dim=-1)
            if hs != h0:
                pbc = F.interpolate(
                    pbc.permute(0, 3, 1, 2), size=(h0, h0), mode="bilinear", align_corners=False
                ).permute(0, 2, 3, 1)
            pbc_parts.append(pbc.reshape(2, b, h0 * h0, n_cls + 36))
            off += ns

        pbc_all = torch.cat(pbc_parts, dim=2)
        pr_2 = pbc_all[..., :n_cls]
        bx_2 = pbc_all[..., n_cls : n_cls + 4]
        cf_2 = pbc_all[..., n_cls + 4 :]

        prob_sum = wt * (pr_2[0] + pr_2[1])
        cw = wt * (pr_2.amax(dim=-1, keepdim=True).clamp(min=1e-5).pow(self.box_conf_pow) + 1e-4)
        b_num = (cw * bx_2).sum(dim=0)
        b_den = cw.sum(dim=0)
        coefs_out = [wt * cf_2[0], wt * cf_2[1]]

        p0 = pf[:b]
        p1 = pf[b:].flip(-1)
        p_pair = torch.cat((p0, p1), dim=1)
        if p_pair.shape[-2] != 160:
            p_pair = F.interpolate(p_pair.float(), size=(160, 160), mode="bilinear", align_corners=False).to(dtype=pf.dtype)
        return prob_sum, b_num, b_den, coefs_out, p_pair

    def _merge_views_fallback(self, l2, b2, c2, p2, sz: int, wt: float):
        prob_sum, b_num, b_den, coefs_out, p_pair = self._align_pair(
            {"one": {"logits": l2, "boxes": b2, "coefficients": c2}, "prototypes": p2}, sz, wt
        )
        logits_ens = torch.logit(prob_sum.clamp(1e-6, 1.0 - 1e-6))
        return {
            "one": {"logits": logits_ens, "boxes": b_num / b_den, "coefficients": torch.cat(coefs_out, dim=-1)},
            "prototypes": p_pair,
        }

    def _merge_4view(self, o640: dict, o768: dict):
        pr6, bn6, bd6, cf6, pt6 = self._align_pair(o640, 640, 0.30)
        pr7, bn7, bd7, cf7, pt7 = self._align_pair(o768, 768, 0.20)
        prob_tot = (pr6 + pr7).clamp(1e-6, 1.0 - 1e-6)
        return {
            "one": {
                "logits": torch.logit(prob_tot),
                "boxes": (bn6 + bn7) / (bd6 + bd7),
                "coefficients": torch.cat(cf6 + cf7, dim=-1),
            },
            "prototypes": torch.cat((pt6, pt7.to(dtype=pt6.dtype)), dim=1),
        }

    def forward(self, images: torch.Tensor):
        self.static_in.copy_(images)
        self.graph.replay()
        return self.static_out


class ExportableFieldTrunk(nn.Module):
    """100% GridSample-free, Scatter-free, TopK-free static CNN/Attention trunk for Edge/ONNX/XNNPACK/INT8.

    Emits channel-first spatial fields AND pre-projected `vis_protos` (operator commutativity)
    without transposing 672,000 background logits or running final DFL softmax/tanh on dead cells.
    """

    def __init__(self, deployed_model: nn.Module):
        super().__init__()
        self.register_buffer("inv_std", deployed_model._deploy_inv_std.clone(), persistent=False)
        self.register_buffer("neg_mean_std", deployed_model._deploy_neg_mean_std.clone(), persistent=False)
        backbone = copy.deepcopy(deployed_model.backbone)
        if hasattr(backbone, "context"):
            for idx, ctx in enumerate(backbone.context):
                if isinstance(ctx, DeployedContext):
                    backbone.context[idx] = FastDeployedContext(ctx)
        self.backbone = backbone
        self.fusion = deployed_model.fusion
        head = deployed_model.head
        if not isinstance(head, FastDeployedNextHead) and getattr(head, "box_align", None) is None and getattr(head, "post_coef_geom", None) is None:
            head = FastDeployedNextHead(head)
        proto_gen = deployed_model.proto_gen
        if isinstance(proto_gen, DeployedProtoGenerator):
            proto_gen = FastProtoGenerator(proto_gen, head.vernier)
        self.proto_gen = proto_gen
        self.c_hid = head.c_hid
        self.c_coef = head.c_coef
        self.num_classes = head.num_classes
        self.reg_max = head.reg_max
        self.mask_dim = head.mask_dim
        self.scale_max = head.scale_max
        self.default_hws = head.default_hws
        self.register_buffer("dfl_proj", head.dfl_proj.clone(), persistent=False)
        self.box_scale = nn.Parameter(head.box_scale.detach().clone(), requires_grad=False)
        for l in range(3):
            self.register_buffer(f"center_{l}", getattr(head, f"center_{l}").clone(), persistent=False)
            self.register_buffer(f"xy_bias0_{l}", getattr(head, f"xy_bias0_{l}").clone(), persistent=False)
            self.register_buffer(f"w_cm8_{l}", getattr(head, f"w_cm8_{l}").view(head.c_coef, 8, 1, 1).clone(), persistent=False)
        self.dual_towers = head.dual_towers
        self.tower_readout = head.tower_readout
        self.coef_proto_bn = head.coef_proto_bn
        self.coef_spatial = head.coef_spatial
        self.coef_readout = head.coef_readout
        self.coef_neg_out = head.coef_neg_out

        # Fallback only if proto_gen was not upgraded to FastProtoGenerator
        if isinstance(self.proto_gen, FastProtoGenerator) and self.proto_gen.has_vis:
            self.vis_preproj = None
        else:
            v = head.vernier
            w_conv = v.w_pr.detach().permute(0, 2, 1).reshape(24, 32, 1, 1).contiguous()
            b_conv = v.b_pr.detach().reshape(24).contiguous()
            self.vis_preproj = nn.Conv2d(32, 24, 1, bias=True).to(device=w_conv.device, dtype=w_conv.dtype)
            self.vis_preproj.weight.data.copy_(w_conv)
            self.vis_preproj.bias.data.copy_(b_conv)
            for p in self.vis_preproj.parameters():
                p.requires_grad_(False)

    def forward(self, images: torch.Tensor):
        normed = torch.addcmul(self.neg_mean_std.to(images.dtype), images, self.inv_std.to(images.dtype))
        maps = self.backbone(normed)
        feats = self.fusion(maps)
        if isinstance(self.proto_gen, FastProtoGenerator) and self.proto_gen.has_vis:
            protos, vis_protos = self.proto_gen.forward_both(maps[0], feats)
        else:
            protos = self.proto_gen(maps[0], feats)
            vis_protos = self.vis_preproj(protos)

        c_coef, c_cls, c_dfl = self.c_coef, self.num_classes, 4 * self.reg_max
        img_h = int(feats[0].shape[-2]) * 8
        img_w = int(feats[0].shape[-1]) * 8
        pooled_proto = protos

        cls_max_list = []
        cls_list = []
        dfl_list = []
        ref_list = []
        coef_list = []
        geo_reds = []

        for l, (feat, stride) in enumerate(zip(feats, (8, 16, 32))):
            b = feat.shape[0]
            h, w = int(feat.shape[-2]), int(feat.shape[-1])
            hw = h * w
            cg = self.dual_towers[l](feat)
            ro = self.tower_readout[l](cg)

            coef_base = ro[:, :c_coef]
            cls_0 = ro[:, c_coef : c_coef + c_cls]
            dfl_0 = ro[:, c_coef + c_cls : c_coef + c_cls + c_dfl]
            geo_reds.append(ro[:, c_coef + c_cls + c_dfl :])

            scale = self.box_scale[l].clamp(min=0.2, max=self.scale_max[l])
            dfl_0_prob = dfl_0.reshape(b, 4, self.reg_max, hw).softmax(dim=2)
            dist_0 = (dfl_0_prob * self.dfl_proj.view(1, 1, self.reg_max, 1)).sum(dim=2) * (scale * stride).view(1, 4, 1)
            center_t = getattr(self, f"center_{l}").t().unsqueeze(0)
            x1_0 = center_t[:, 0:1] - dist_0[:, 0:1]
            y1_0 = center_t[:, 1:2] - dist_0[:, 1:2]
            x2_0 = center_t[:, 0:1] + dist_0[:, 2:3]
            y2_0 = center_t[:, 1:2] + dist_0[:, 3:4]

            inv_w, inv_h = 1.0 / img_w, 1.0 / img_h
            xc = (x1_0 + x2_0) * inv_w - 1.0
            yc = (y1_0 + y2_0) * inv_h - 1.0
            bw = ((x2_0 - x1_0) * inv_w).clamp(min=1e-3, max=2.0)
            bh = ((y2_0 - y1_0) * inv_h).clamp(min=1e-3, max=2.0)
            geom8 = torch.cat(
                (xc, yc, bw, bh, xc.square() - (1.0 / 3.0), yc.square() - (1.0 / 3.0), xc * yc, (bw * bh).sqrt()),
                dim=1,
            ).reshape(b, 8, h, w).to(dtype=cg.dtype)

            pooled_proto = F.avg_pool2d(pooled_proto, 2, 2)
            xy_bias = getattr(self, f"xy_bias0_{l}").view(1, c_coef, h, w).to(dtype=cg.dtype)
            w_cm8 = getattr(self, f"w_cm8_{l}").to(dtype=cg.dtype)
            u_coef = coef_base + self.coef_proto_bn[l](pooled_proto) + xy_bias + F.conv2d(geom8, w_cm8)
            if self.coef_neg_out is not None:
                coef_hid = F.silu(u_coef)
                coef_neg = self.coef_neg_out[l](F.silu(u_coef.neg()))
                coef_hid = coef_hid + self.coef_spatial[l](coef_hid)
            else:
                coef_neg = None
                coef_hid = F.silu(u_coef, inplace=True)
                coef_hid = coef_hid + self.coef_spatial[l](coef_hid)
            cr_out = self.coef_readout[l](coef_hid)

            coef_nchw = cr_out[:, : self.mask_dim]
            if coef_neg is not None:
                coef_nchw = coef_nchw + coef_neg
            coef_flat = coef_nchw.flatten(2)
            cls_flat = (cls_0 + cr_out[:, self.mask_dim : self.mask_dim + c_cls]).flatten(2)
            dfl_flat = (dfl_0 + cr_out[:, self.mask_dim + c_cls : self.mask_dim + c_cls + c_dfl]).flatten(2)
            ref_flat = cr_out[:, self.mask_dim + c_cls + c_dfl :].flatten(2)

            cls_max_list.append(cls_flat.amax(dim=1))
            cls_list.append(cls_flat)
            dfl_list.append(dfl_flat)
            ref_list.append(ref_flat)
            coef_list.append(coef_flat)

        return (
            protos,
            vis_protos,
            torch.cat(cls_max_list, dim=1),  # [B, 8400], 33 KB L1-resident salience map!
            torch.cat(cls_list, dim=2),      # [B, 80, 8400]
            torch.cat(dfl_list, dim=2),      # [B, 64, 8400]
            torch.cat(ref_list, dim=2),      # [B, 4, 8400]
            torch.cat(coef_list, dim=2),     # [B, 32, 8400]
            geo_reds[0],
            geo_reds[1],
            geo_reds[2],
        )


class FovealWavefrontRunner:
    """Edge / CPU / Raspberry Pi Coalesce-Then-Solve runtime using Direct NHWC Gather.

    Can drive either `ExportableFieldTrunk` in PyTorch OR an exported ONNX Runtime
    session (FP32 or INT8), then runs lazy sparse box decoding, mode coalescing
    (`C -> R`), direct-gather Vernier + BoxProtoSolver on ONLY the `M` coalesced
    physical objects, and tight-ROI mask reconstruction.
    """

    def __init__(
        self,
        deployed_model: nn.Module,
        ort_session=None,
        certified_margin: float | None = None,
        solver_margin: float = 1.20,
    ):
        self.ort_session = ort_session
        self.trunk = ExportableFieldTrunk(deployed_model).eval() if ort_session is None else None
        head = deployed_model.head
        self.v = head.vernier
        self.s = head.proto_solver
        self.nms_iou = float(getattr(deployed_model.config, "nms_iou", 0.6))
        self.certified_margin = certified_margin
        self.solver_margin = float(solver_margin)
        self._floor_cache: dict[tuple[float, float, float], tuple[float, float]] = {}

        # Precompute static 8400-anchor tables on CPU
        centers, strides, scales, levels = [], [], [], []
        for l, s_val in enumerate((8.0, 16.0, 32.0)):
            c = getattr(head, f"center_{l}").cpu()  # [HW, 2]
            sc = head.box_scale[l].detach().cpu().clamp(min=0.2, max=head.scale_max[l]).reshape(1, 4)
            centers.append(c)
            strides.append(torch.full((c.shape[0], 1), s_val))
            scales.append(sc.expand(c.shape[0], 4))
            levels.append(torch.full((c.shape[0],), l, dtype=torch.long))
        self.centers = torch.cat(centers, dim=0)   # [8400, 2]
        self.strides = torch.cat(strides, dim=0)   # [8400, 1]
        self.scales = torch.cat(scales, dim=0)     # [8400, 4]
        self.levels = torch.cat(levels, dim=0)     # [8400]
        self.dfl_proj = head.dfl_proj.cpu()        # [16]

        # Pre-cache CPU refiner weights so zero allocations or deepcopies happen per frame!
        v, s = self.v, self.s
        self.v_cpu = {
            k: getattr(v, k).detach().cpu().float()
            for k in ("w_e0", "b_e0", "w_e2", "b_e2", "w_b0", "b_b0", "w_b2", "b_b2", "w_vd", "b_vd", "w_ao", "b_ao", "tau", "nu", "dfl_grid")
        }
        self.v_strides3 = v.strides_3.view(3).cpu().float()
        self.s_gu = s.grid_u.cpu().float()
        self.s_gv = s.grid_v.cpu().float()
        self.s_crw = s.core_ring_w.cpu().float()
        self.s_rcw = s.ring_core_w.cpu().float()
        self.s_rw = s.ring_w.cpu().float()
        self.s_rmask = s.ring_mask.cpu().float()
        self.s_gs = s.gs_scale.detach().cpu().float() if s.gs_scale is not None else None
        self.s_w_sp = s.w_sp.detach().cpu().float()
        self.s_b_0 = s.b_0.detach().cpu().float()
        self.s_w_rms = s.w_rms.detach().cpu().float()
        self.s_w_spm = s.w_spm.detach().cpu().float()
        self.s_w_c = s.w_c.detach().cpu().float()
        self.s_eye3 = s.eye3.cpu().float()
        self.chan_tail_cpu = copy.deepcopy(s.chan_tail).cpu().float().eval()
        self.cross_body_cpu = copy.deepcopy(s.cross_body).cpu().float().eval()
        self.cross_coef_cpu = copy.deepcopy(s.cross_coef).cpu().float().eval()
        self.cls_out_cpu = copy.deepcopy(s.cls_out).cpu().float().eval()

    @torch.inference_mode()
    def __call__(
        self,
        images_np_or_t,
        confidence: float = 0.25,
        max_modes: int = 64,
        pre_cand_cap: int = 300,
        decode_masks: bool = True,
        transform=(1.0, 1.0, 0.0, 0.0),
        original_size=(640, 640),
    ):
        if self.ort_session is not None:
            x_np = images_np_or_t if isinstance(images_np_or_t, np.ndarray) else images_np_or_t.numpy()
            outs = self.ort_session.run(None, {"images": x_np})
            protos, vis_protos, cls_max, cls_all, dfl_all, ref_all, coef_all, gr0, gr1, gr2 = [
                torch.from_numpy(a) for a in outs
            ]
        else:
            x_t = images_np_or_t if isinstance(images_np_or_t, torch.Tensor) else torch.from_numpy(images_np_or_t)
            protos, vis_protos, cls_max, cls_all, dfl_all, ref_all, coef_all, gr0, gr1, gr2 = self.trunk(x_t)

        # Intermediate logits can be much lower than the final score on
        # custom checkpoints. Only apply caller-supplied pruning bounds.
        if self.certified_margin is None:
            l_floor, solver_floor = -math.inf, -math.inf
        elif (f_key := (round(float(confidence), 6), self.certified_margin, self.solver_margin)) in self._floor_cache:
            l_floor, solver_floor = self._floor_cache[f_key]
        else:
            t_logit = math.log(max(confidence, 1e-4) / (1.0 - min(confidence, 1.0 - 1e-4)))
            half_m = max(0.5 * self.certified_margin, 1.10) if self.certified_margin > 0.0 else 0.0
            l_floor = _invert_dcls_floor(
                t_logit,
                (half_m, half_m),
                (bool(self.v.sign_split_dcls), bool(self.s.sign_split_dcls)),
            )
            solver_floor = _invert_dcls_floor(t_logit, (self.solver_margin,), (bool(self.s.sign_split_dcls),))
            if len(self._floor_cache) >= 8:
                self._floor_cache.clear()
            self._floor_cache[f_key] = (l_floor, solver_floor)
        cm0 = cls_max[0]
        active = torch.nonzero(cm0 >= l_floor, as_tuple=False).squeeze(-1)
        if active.numel() == 0:
            return np.zeros((0, 6), dtype=np.float32), []
        if active.numel() > pre_cand_cap:
            top_sub = cm0[active].topk(pre_cand_cap).indices
            active = active[top_sub]

        # 2. Lazy Sparse Decoding: softmax(16) + tanh ONLY on the `active` cells!
        n_act = active.numel()
        dfl_sub = dfl_all[0, :, active].T.reshape(n_act, 4, 16).softmax(dim=-1)
        dist = torch.matmul(dfl_sub, self.dfl_proj) * self.scales[active]
        fine = torch.tanh(ref_all[0, :, active].T)
        distance = (dist + fine) * self.strides[active]
        ctr = self.centers[active]
        boxes_act = torch.cat((ctr - distance[:, :2], ctr + distance[:, 2:]), dim=-1)
        coefs_act = coef_all[0, :, active].T.contiguous()
        cls_act = cls_all[0, :, active].T  # [n_act, 80]

        k_cls = 2 if confidence < 0.1 and cls_act.shape[-1] > 1 else 1
        if k_cls == 1:
            s_l, lbl = cls_act.max(dim=-1)
            scores_act = s_l.sigmoid()
            b_pool, c_pool, lvl_pool = boxes_act, coefs_act, self.levels[active]
        else:
            t2_l, t2_c = cls_act.topk(2, dim=-1)
            scores_act = t2_l.reshape(-1).sigmoid()
            lbl = t2_c.reshape(-1)
            b_pool = boxes_act.unsqueeze(1).expand(-1, 2, -1).reshape(-1, 4)
            c_pool = coefs_act.unsqueeze(1).expand(-1, 2, -1).reshape(-1, 32)
            lvl_pool = self.levels[active].unsqueeze(1).expand(-1, 2).reshape(-1)

        # 3. Wavefront Mode Coalescing (`C -> R`): collapse duplicate grid cells into M physical object modes!
        from .selection import nms_vote_torch

        ch, vb, vc = nms_vote_torch(b_pool, scores_act, lbl.float(), c_pool, self.nms_iou, max_modes, 0.65, 4.0)
        m = vb.shape[0]
        if m == 0:
            return np.zeros((0, 6), dtype=np.float32), []
        m_scores0 = scores_act[ch]
        m_logits0 = torch.logit(m_scores0.clamp(1e-6, 1.0 - 1e-6))
        m_lbl = lbl[ch]
        m_lvl = lvl_pool[ch]

        # 4. Direct-NCHW-Gather Vernier + BoxProtoSolver on ONLY the `M` physical objects (zero full-map permute/cat)!
        cur_box, cur_logit, cur_coef = self._refine_modes_direct_cpu(
            protos, vis_protos, (gr0, gr1, gr2), vb, m_logits0, vc, m_lvl, solver_floor
        )
        final_scores = cur_logit.sigmoid()
        keep = final_scores >= confidence
        if not keep.any():
            return np.zeros((0, 6), dtype=np.float32), []

        cur_box, final_scores, m_lbl, cur_coef = cur_box[keep], final_scores[keep], m_lbl[keep], cur_coef[keep]
        if cur_box.shape[0] > 1:
            ch_f, cur_box, cur_coef = nms_vote_torch(cur_box, final_scores, m_lbl.float(), cur_coef, self.nms_iou, 100, None, 4.0)
            final_scores, m_lbl = final_scores[ch_f], m_lbl[ch_f]

        dets = torch.cat((cur_box, final_scores.unsqueeze(-1), m_lbl.float().unsqueeze(-1)), dim=-1).numpy()
        masks = []
        if decode_masks and len(dets) > 0:
            from .cpu_masks import decode_roi_masks

            masks = decode_roi_masks(
                cur_coef.numpy(), protos[0].numpy(), dets[:, :4], transform, original_size, 640
            )
        return dets, masks

    def _refine_modes_direct_cpu(
        self, protos_nchw, vis_nchw, gr_nchws, cur_box, m_logits, sel_coef, m_levels, solver_floor: float = -1e9
    ):
        m = cur_box.shape[0]
        v, s, vc = self.v, self.s, self.v_cpu
        w_e0, b_e0 = vc["w_e0"][m_levels], vc["b_e0"][m_levels]
        w_e2, b_e2 = vc["w_e2"][m_levels], vc["b_e2"][m_levels]
        w_b0, b_b0 = vc["w_b0"][m_levels], vc["b_b0"][m_levels]
        w_b2, b_b2 = vc["w_b2"][m_levels], vc["b_b2"][m_levels]
        w_vd, b_vd = vc["w_vd"][m_levels], vc["b_vd"][m_levels]
        w_ao, b_ao = vc["w_ao"][m_levels], vc["b_ao"][m_levels]
        tau, nu, dfl_grid = vc["tau"], vc["nu"], vc["dfl_grid"]
        strides_m = self.v_strides3[m_levels]

        lvl_vis_idx = (m_levels[:, None, None] * 8 + torch.arange(8)[None, None, :]).expand(m, 60, 8)

        h_vec = None
        for p in range(v.passes):
            x1, y1, x2, y2 = cur_box.unbind(-1)
            bw = (x2 - x1).clamp(min=2.0)
            bh = (y2 - y1).clamp(min=2.0)
            ps = 0.5 ** p
            sx = (0.045 * bw).clamp(min=2.5, max=9.0) * ps
            sy = (0.045 * bh).clamp(min=2.5, max=9.0) * ps
            step_ltrb = torch.stack((sx, sy, sx, sy), dim=-1)

            tx = x1[:, None, None] + tau[None, :, None] * bw[:, None, None]
            ty = y1[:, None, None] + tau[None, :, None] * bh[:, None, None]
            nx_l = (x1[:, None, None] - nu[None, None, :] * sx[:, None, None]).expand(-1, 3, -1)
            ny_l = ty.expand(-1, -1, 5)
            nx_t = tx.expand(-1, -1, 5)
            ny_t = (y1[:, None, None] - nu[None, None, :] * sy[:, None, None]).expand(-1, 3, -1)
            nx_r = (x2[:, None, None] + nu[None, None, :] * sx[:, None, None]).expand(-1, 3, -1)
            ny_b = (y2[:, None, None] + nu[None, None, :] * sy[:, None, None]).expand(-1, 3, -1)

            px = torch.stack((nx_l, nx_t, nx_r, nx_t), dim=1).reshape(m, 60)
            py = torch.stack((ny_l, ny_t, ny_l, ny_b), dim=1).reshape(m, 60)

            sp_m, vis_all = bilinear_gather_pair_nchw_1(protos_nchw, vis_nchw, px, py, 0.25, 0.25)
            p_vis = vis_all.gather(2, lvl_vis_idx)

            m_logit = torch.bmm(sp_m, sel_coef.unsqueeze(-1))
            m_act = torch.cat((m_logit.sigmoid(), torch.tanh(0.25 * m_logit)), dim=-1)
            e_tap = torch.cat((m_act, p_vis), dim=-1).view(m, 4, 3, 5, 10)
            e_feat = torch.cat((e_tap.amax(dim=2), e_tap.mean(dim=2)), dim=-1).view(m, 4, 100)
            e_h = F.silu(torch.baddbmm(b_e0, e_feat, w_e0), inplace=True)
            e_enc = F.silu(torch.baddbmm(b_e2, e_h, w_e2), inplace=True).view(m, 1, 96)

            xc, yc = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
            gx5 = torch.stack((xc, x1, xc, x2, xc), dim=-1)
            gy5 = torch.stack((yc, yc, y1, yc, y2), dim=-1)
            g_all = torch.empty((m, 60), dtype=torch.float32)
            for l, g_scale in enumerate((0.125, 0.0625, 0.03125)):
                ml = m_levels == l
                if ml.any():
                    gs_l = bilinear_gather_nchw_1(gr_nchws[l], gx5[ml], gy5[ml], g_scale, g_scale)
                    g_all[ml] = gs_l.reshape(-1, 60)

            meta = torch.stack(((bw / strides_m).log(), (bh / strides_m).log(), torch.full_like(bw, float(p))), dim=-1).unsqueeze(1)
            joint_in = torch.cat((e_enc, g_all.unsqueeze(1), meta), dim=-1)
            bh0 = F.silu(torch.baddbmm(b_b0, joint_in, w_b0), inplace=True)
            h_vec = F.silu(torch.baddbmm(b_b2, bh0, w_b2), inplace=True)
            vdfl = torch.baddbmm(b_vd, h_vec, w_vd).view(m, 4, v.bins)
            expected_nu = torch.matmul(vdfl.softmax(dim=-1), dfl_grid)
            delta_px = expected_nu * step_ltrb
            cur_box = torch.cat((cur_box[:, :2] - delta_px[:, :2], cur_box[:, 2:] + delta_px[:, 2:]), dim=-1)

        aux_all = torch.baddbmm(b_ao, h_vec, w_ao).squeeze(1)
        cur_logit = _apply_dcls(m_logits, aux_all[:, 0], v.sign_split_dcls)
        cur_coef = sel_coef + aux_all[:, 1:]

        # Stage-2 Post-Vernier Exact Reachability Gate: skip 7x7 BoxProtoSolver on modes unreachable to `confidence`
        keep_s = cur_logit >= solver_floor
        if not bool(keep_s.all()):
            if not bool(keep_s.any()):
                return cur_box, cur_logit, cur_coef
            sub_idx = torch.nonzero(keep_s, as_tuple=False).squeeze(-1)
            s_box = cur_box[sub_idx]
            s_logit = cur_logit[sub_idx]
            s_coef = cur_coef[sub_idx]
            s_levels = m_levels[sub_idx]
            s_strides = strides_m[sub_idx]
        else:
            sub_idx = None
            s_box, s_logit, s_coef, s_levels, s_strides = cur_box, cur_logit, cur_coef, m_levels, strides_m

        x1, y1, x2, y2 = s_box.unbind(-1)
        bw = (x2 - x1).clamp(min=2.0)
        bh = (y2 - y1).clamp(min=2.0)
        gx49 = x1[:, None] + self.s_gu[None, :] * bw[:, None]
        gy49 = y1[:, None] + self.s_gv[None, :] * bh[:, None]
        sp49 = bilinear_gather_nchw_1(protos_nchw, gx49, gy49, 0.25, 0.25)
        sp_nf = sp49.transpose(1, 2).contiguous()

        mu_both = torch.matmul(sp_nf, self.s_crw)
        mu_core, mu_ring = mu_both[:, :, 0], mu_both[:, :, 1]
        rms_p = sp_nf.square().mean(dim=-1).add(1e-6).sqrt()
        base_chan = F.linear(sp_nf, self.s_w_sp, self.s_b_0) + rms_p.unsqueeze(-1) * self.s_w_rms
        geom_meta = torch.stack(((bw / s_strides).log(), (bh / s_strides).log(), bw / 640.0, bh / 640.0), dim=-1)
        lvl_oh = self.s_eye3[s_levels]

        cross_h = None
        for p in range(s.passes):
            c_cur = s_coef
            z_cur = torch.bmm(c_cur.unsqueeze(1), sp_nf).squeeze(1)
            m_cur = z_cur.sigmoid()
            m_rc = m_cur.unsqueeze(-1) * self.s_rcw
            g_both = torch.bmm(sp_nf, m_rc)
            m_means = m_rc.sum(dim=1)
            m_ring_mean, m_core_mean = m_means[:, 0:1], m_means[:, 1:2]
            g_bleed = g_both[:, :, 0]
            g_fg = g_both[:, :, 1] / m_core_mean.clamp(min=1e-4)
            h_chan = torch.addcmul(base_chan + F.linear(sp_nf * m_cur.unsqueeze(1), self.s_w_spm), c_cur.unsqueeze(-1), self.s_w_c)
            chan_out = self.chan_tail_cpu(h_chan)
            dc_equiv = chan_out[:, :, 0]
            ctx_c = chan_out[:, :, 1]
            m_ring_max = (m_cur * self.s_rmask[None, :]).amax(dim=-1, keepdim=True)
            p_flag = torch.full_like(m_core_mean, float(p))
            cross_in = torch.cat(
                (c_cur, mu_core, mu_ring, g_bleed, g_fg, ctx_c, geom_meta, lvl_oh, m_core_mean, m_ring_mean, m_ring_max, p_flag),
                dim=-1,
            )
            cross_h = self.cross_body_cpu(cross_in)
            dc_tot = dc_equiv + self.cross_coef_cpu(cross_h)
            if self.s_gs is not None:
                fg_norm_sq = g_fg.square().sum(dim=-1, keepdim=True).add(1e-5)
                proj_coef = (g_bleed * g_fg).sum(dim=-1, keepdim=True) / fg_norm_sq
                d_perp = g_bleed - proj_coef * g_fg
                d_norm = d_perp.norm(dim=-1, keepdim=True)
                d_hat = d_perp / d_norm.add(1e-6)
                ring_proj_sq = torch.bmm(d_hat.unsqueeze(1), sp_nf).squeeze(1).square()
                ring_curv = 0.25 * (ring_proj_sq * self.s_rw[None, :]).sum(dim=-1, keepdim=True)
                lm_damp = 0.0625 * rms_p.square().mean(dim=-1, keepdim=True) + 1e-5
                delta_mm = (d_norm / (ring_curv + lm_damp)) * d_hat
                dc_tot = dc_tot - self.s_gs[p] * delta_mm
            s_coef = s_coef + dc_tot

        d_cls_s = self.cls_out_cpu(cross_h).squeeze(-1)
        s_logit = _apply_dcls(s_logit, d_cls_s, s.sign_split_dcls)
        if sub_idx is not None:
            cur_logit = cur_logit.clone()
            cur_coef = cur_coef.clone()
            cur_logit[sub_idx] = s_logit
            cur_coef[sub_idx] = s_coef
            return cur_box, cur_logit, cur_coef
        return cur_box, s_logit, s_coef

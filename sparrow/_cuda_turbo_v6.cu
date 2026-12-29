// Bare-Metal CUDA C++17 Silicon-Turbo v6.1 Kernels for Sparrow-HyperEngine.
// License: Apache-2.0.
// Every kernel is designed for 1-wave SM saturation at B=1:
//   1. sparrow_dwconv2d_smem_nhwc : 2D 8x8 Halo-Cached SMEM Depthwise Conv (1 __syncthreads(), register weights!)
//   2. sparrow_3lvl_*             : Horizontal Multi-Level (P3+P4+P5 = 8,400 anchors) Batched Head Kernels
//                                   (collapses 36 sequential head launches -> 10 full-GPU-wave launches!)
//   3. sparrow_vernier_8w_2pass   : 1-Box/CTA, 8-Warp (256 threads), __half2-Weight 2-Pass Sub-Pixel Vernier
//   4. sparrow_solver_8w_2pass    : 1-Box/CTA, 8-Warp (256 threads), __half2-Weight 2-Pass Gauss-Newton Solver
//   5. sparrow_topk256_nms_kernel + sparrow_decode_masks_tc_kernel : Sub-12us Zero-Sync E2E NMS + TC Mask Decode

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <math.h>
#include <stdint.h>

using namespace nvcuda;

namespace {

__device__ __forceinline__ float fast_sig(float x) {
    return __fdividef(1.0f, 1.0f + __expf(-x));
}

__device__ __forceinline__ float fast_silu(float x) {
    return __fdividef(x, 1.0f + __expf(-x));
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, mask);
    }
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, mask));
    }
    return v;
}

// ============================================================================
// 1. 2D 8x8 / 4x8 HALO-CACHED SMEM DEPTHWISE CONV (1 __syncthreads(), REGISTER WEIGHTS, 0 BANK CONFLICTS!)
// ============================================================================
template <int K_DW, int STRIDE, int TILE_H, int TILE_W, bool HAS_SILU>
__global__ void __launch_bounds__(128, 6)
sparrow_dwconv2d_smem_nhwc_kernel(
    const __half* __restrict__ x_ptr,     // [B, H_in, W_in, C_stride] NHWC
    const float2* __restrict__ w_f2,      // [K_DW * K_DW, C_pad / 2] float2
    const float2* __restrict__ b_f2,      // [C_pad / 2] float2
    __half*       __restrict__ y_ptr,     // [B, H_out, W_out, C] NHWC
    int B, int H_in, int W_in, int H_out, int W_out, int C, int C_stride, int C_pad_h2
) {
    constexpr int PAD = K_DW / 2;
    constexpr int IH = (TILE_H - 1) * STRIDE + K_DW;
    constexpr int IW = (TILE_W - 1) * STRIDE + K_DW;
    constexpr int IN_PIX = IH * IW;
    // STRIDE=1 -> 32 halves (16 banks: ow=0->0..15, ow=1->16..31); STRIDE=2 -> 48 halves (24 banks: +2px=+48=16 mod 32)
    constexpr int SMEM_C = (STRIDE == 1) ? 32 : 48;

    __shared__ alignas(16) __half s_in[IN_PIX][SMEM_C];

    const int tid = threadIdx.x;
    const int tiles_w = (W_out + TILE_W - 1) / TILE_W;
    const int tiles_h = (H_out + TILE_H - 1) / TILE_H;
    const int tiles_hw = tiles_h * tiles_w;

    const int bhw = blockIdx.x;
    const int b_idx = bhw / tiles_hw;
    const int hw_t = bhw - b_idx * tiles_hw;
    const int ty = hw_t / tiles_w;
    const int tx = hw_t - ty * tiles_w;

    const int c_blk = blockIdx.y * 32;
    const int oh0 = ty * TILE_H;
    const int ow0 = tx * TILE_W;
    const int ih0 = oh0 * STRIDE - PAD;
    const int iw0 = ow0 * STRIDE - PAD;

    const __half* xb = x_ptr + (int64_t)b_idx * H_in * W_in * C_stride + c_blk;
    const bool aligned8 = ((C_stride & 7) == 0);

    // 1. Cooperative 128-bit Halo Load into Bank-Conflict-Free Shared Memory
    for (int idx = tid; idx < IN_PIX * 4; idx += 128) {
        const int pix = idx >> 2;
        const int c_loc = (idx & 3) * 8;
        const int rh = pix / IW;
        const int cw = pix - rh * IW;
        const int iy = ih0 + rh;
        const int ix = iw0 + cw;
        uint4 v4 = make_uint4(0, 0, 0, 0);
        if (iy >= 0 && iy < H_in && ix >= 0 && ix < W_in && (c_blk + c_loc) < C) {
            const __half* src = xb + ((int64_t)iy * W_in + ix) * C_stride + c_loc;
            if (aligned8 && (c_blk + c_loc + 8 <= C)) {
                v4 = *reinterpret_cast<const uint4*>(src);
            } else {
                __half* dh = reinterpret_cast<__half*>(&v4);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    dh[j] = (c_blk + c_loc + j < C) ? src[j] : __float2half(0.0f);
                }
            }
        }
        *reinterpret_cast<uint4*>(&s_in[pix][c_loc]) = v4;
    }
    __syncthreads();  // <-- ONLY __syncthreads() IN THE ENTIRE KERNEL!

    const int ow_loc = tid >> 4;
    const int c2_idx = tid & 15;
    const int c_abs = c_blk + c2_idx * 2;
    if (ow_loc >= TILE_W || (ow0 + ow_loc) >= W_out || c_abs >= C) return;

    const int c_h2_abs = (c_blk >> 1) + c2_idx;
    const float2 b_reg = __ldg(&b_f2[c_h2_abs]);
    float2 w_reg[K_DW * K_DW];
    #pragma unroll
    for (int k = 0; k < K_DW * K_DW; ++k) {
        w_reg[k] = __ldg(&w_f2[k * C_pad_h2 + c_h2_abs]);
    }

    const int ow_abs = ow0 + ow_loc;
    const int s0 = ow_loc * STRIDE;
    __half* y_col = y_ptr + ((int64_t)b_idx * H_out * W_out + ow_abs) * C + c_abs;

    #pragma unroll
    for (int oh_loc = 0; oh_loc < TILE_H; ++oh_loc) {
        const int oh_abs = oh0 + oh_loc;
        if (oh_abs < H_out) {
            float a0 = 0.0f;
            float a1 = 0.0f;
            const int r0 = oh_loc * STRIDE;
            #pragma unroll
            for (int r = 0; r < K_DW; ++r) {
                const int row_base = (r0 + r) * IW + s0;
                #pragma unroll
                for (int s = 0; s < K_DW; ++s) {
                    const float2 xf = __half22float2(*reinterpret_cast<const __half2*>(&s_in[row_base + s][c2_idx * 2]));
                    const float2 wf = w_reg[r * K_DW + s];
                    a0 += xf.x * wf.x;
                    a1 += xf.y * wf.y;
                }
            }
            a0 += b_reg.x;
            a1 += b_reg.y;
            if (HAS_SILU) {
                a0 = fast_silu(a0);
                a1 = fast_silu(a1);
            }
            if (c_abs + 1 < C) {
                *reinterpret_cast<__half2*>(y_col + (int64_t)oh_abs * W_out * C) = __floats2half2_rn(a0, a1);
            } else {
                y_col[(int64_t)oh_abs * W_out * C] = __float2half_rn(a0);
            }
        }
    }
}

// ============================================================================
// 2. HORIZONTAL 3-LEVEL MULTI-SCALE HEAD KERNELS (P3 80x80 + P4 40x40 + P5 20x20)
// ============================================================================
template <int K_DW, bool HAS_SILU>
__global__ void __launch_bounds__(128, 6)
sparrow_3lvl_dwconv2d_smem_kernel(
    const __half* __restrict__ x0, const __half* __restrict__ x1, const __half* __restrict__ x2,
    const float2* __restrict__ w0, const float2* __restrict__ b0,
    const float2* __restrict__ w1, const float2* __restrict__ b1,
    const float2* __restrict__ w2, const float2* __restrict__ b2,
    __half* __restrict__ y0, __half* __restrict__ y1, __half* __restrict__ y2,
    int H0, int W0, int H1, int W1, int H2, int W2,
    int t0_cnt, int t1_cnt, int tot_t, int C, int C_pad_h2
) {
    constexpr int PAD = K_DW / 2;
    constexpr int IH = 7 + K_DW;
    constexpr int IW = 7 + K_DW;
    __shared__ alignas(16) __half s_in[IH * IW][32];

    const int tid = threadIdx.x;
    const int bhw = blockIdx.x;
    const int b_idx = bhw / tot_t;
    const int rem_t = bhw - b_idx * tot_t;

    int H, W, ty, tx, tile_h;
    const __half* x_ptr;
    const float2* w_f2;
    const float2* b_f2;
    __half* y_ptr;

    if (rem_t < t0_cnt) {
        H = H0; W = W0; tile_h = 8;
        const int tw = (W0 + 7) >> 3;
        ty = rem_t / tw; tx = rem_t - ty * tw;
        x_ptr = x0; w_f2 = w0; b_f2 = b0; y_ptr = y0;
    } else if (rem_t < t0_cnt + t1_cnt) {
        const int loc = rem_t - t0_cnt;
        H = H1; W = W1; tile_h = 8;
        const int tw = (W1 + 7) >> 3;
        ty = loc / tw; tx = loc - ty * tw;
        x_ptr = x1; w_f2 = w1; b_f2 = b1; y_ptr = y1;
    } else {
        const int loc = rem_t - (t0_cnt + t1_cnt);
        H = H2; W = W2; tile_h = 4;
        const int tw = (W2 + 7) >> 3;
        ty = loc / tw; tx = loc - ty * tw;
        x_ptr = x2; w_f2 = w2; b_f2 = b2; y_ptr = y2;
    }

    const int ih_len = (tile_h - 1) + K_DW;
    const int in_pix = ih_len * IW;
    const int c_blk = blockIdx.y * 32;
    const int oh0 = ty * tile_h;
    const int ow0 = tx * 8;
    const int ih0 = oh0 - PAD;
    const int iw0 = ow0 - PAD;

    const __half* xb = x_ptr + (int64_t)b_idx * H * W * C + c_blk;
    const bool aligned8 = ((C & 7) == 0);

    for (int idx = tid; idx < in_pix * 4; idx += 128) {
        const int pix = idx >> 2;
        const int c_loc = (idx & 3) * 8;
        const int rh = pix / IW;
        const int cw = pix - rh * IW;
        const int iy = ih0 + rh;
        const int ix = iw0 + cw;
        uint4 v4 = make_uint4(0, 0, 0, 0);
        if (iy >= 0 && iy < H && ix >= 0 && ix < W && (c_blk + c_loc) < C) {
            const __half* src = xb + ((int64_t)iy * W + ix) * C + c_loc;
            if (aligned8 && (c_blk + c_loc + 8 <= C)) {
                v4 = *reinterpret_cast<const uint4*>(src);
            } else {
                __half* dh = reinterpret_cast<__half*>(&v4);
                #pragma unroll
                for (int j = 0; j < 8; ++j) dh[j] = (c_blk + c_loc + j < C) ? src[j] : __float2half(0.0f);
            }
        }
        *reinterpret_cast<uint4*>(&s_in[pix][c_loc]) = v4;
    }
    __syncthreads();

    const int ow_loc = tid >> 4;
    const int c2_idx = tid & 15;
    const int c_abs = c_blk + c2_idx * 2;
    if ((ow0 + ow_loc) >= W || c_abs >= C) return;

    const int c_h2_abs = (c_blk >> 1) + c2_idx;
    const float2 b_reg = __ldg(&b_f2[c_h2_abs]);
    float2 w_reg[K_DW * K_DW];
    #pragma unroll
    for (int k = 0; k < K_DW * K_DW; ++k) w_reg[k] = __ldg(&w_f2[k * C_pad_h2 + c_h2_abs]);

    const int ow_abs = ow0 + ow_loc;
    __half* y_col = y_ptr + ((int64_t)b_idx * H * W + ow_abs) * C + c_abs;

    for (int oh_loc = 0; oh_loc < tile_h; ++oh_loc) {
        const int oh_abs = oh0 + oh_loc;
        if (oh_abs < H) {
            float a0 = 0.0f, a1 = 0.0f;
            #pragma unroll
            for (int r = 0; r < K_DW; ++r) {
                const int row_base = (oh_loc + r) * IW + ow_loc;
                #pragma unroll
                for (int s = 0; s < K_DW; ++s) {
                    const float2 xf = __half22float2(*reinterpret_cast<const __half2*>(&s_in[row_base + s][c2_idx * 2]));
                    const float2 wf = w_reg[r * K_DW + s];
                    a0 += xf.x * wf.x;
                    a1 += xf.y * wf.y;
                }
            }
            a0 += b_reg.x;
            a1 += b_reg.y;
            if (HAS_SILU) { a0 = fast_silu(a0); a1 = fast_silu(a1); }
            if (c_abs + 1 < C) {
                *reinterpret_cast<__half2*>(y_col + (int64_t)oh_abs * W * C) = __floats2half2_rn(a0, a1);
            } else {
                y_col[(int64_t)oh_abs * W * C] = __float2half_rn(a0);
            }
        }
    }
}

// Fused Load-Balanced 3-Level AvgPool(2x2, 4x4, 8x8) + 1x1 CoefProtoBN [32 -> c_coef]!
// P3: M_TILE=32 (16 loads/thr), P4: M_TILE=16 (32 loads/thr), P5: M_TILE=4 (32 loads/thr, 2 thr/px)!
__global__ void __launch_bounds__(128, 6)
sparrow_3lvl_avgpool_cp_tc_kernel(
    const __half* __restrict__ pv56_ptr,   // [B, 160, 160, pv_stride] NHWC
    const __half* __restrict__ w0_h, const float* __restrict__ b0_f,  // [32, N_pad], [N_pad]
    const __half* __restrict__ w1_h, const float* __restrict__ b1_f,
    const __half* __restrict__ w2_h, const float* __restrict__ b2_f,
    __half* __restrict__ cp0, __half* __restrict__ cp1, __half* __restrict__ cp2,
    int Hp, int Wp, int pv_stride, int H0, int W0, int H1, int W1, int H2, int W2,
    int m0_tiles, int m1_tiles, int tot_m_tiles, int c_coef, int N_pad
) {
    __shared__ __half s_pool[32][40];
    __shared__ float  s_out[32][68];
    __shared__ float2 s_p5_part[2][4][16];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int bm_tile = blockIdx.x;
    const int b_idx = bm_tile / tot_m_tiles;
    const int rem_m = bm_tile - b_idx * tot_m_tiles;
    const int n0 = blockIdx.y * 64;

    int H, W, pool_k, m_start, m_tile;
    const __half* w_h;
    const float* b_f;
    __half* y_ptr;

    if (rem_m < m0_tiles) {
        H = H0; W = W0; pool_k = 2; m_tile = 32; m_start = rem_m * 32;
        w_h = w0_h; b_f = b0_f; y_ptr = cp0;
    } else if (rem_m < m0_tiles + m1_tiles) {
        H = H1; W = W1; pool_k = 4; m_tile = 16; m_start = (rem_m - m0_tiles) * 16;
        w_h = w1_h; b_f = b1_f; y_ptr = cp1;
    } else {
        H = H2; W = W2; pool_k = 8; m_tile = 4; m_start = (rem_m - m0_tiles - m1_tiles) * 4;
        w_h = w2_h; b_f = b2_f; y_ptr = cp2;
    }

    const int HW = H * W;
    const __half* pvb = pv56_ptr + (int64_t)b_idx * Hp * Wp * pv_stride;
    const int grp = tid >> 4;        // 0..7
    const int c2_idx = tid & 15;     // 0..15
    const int c2 = c2_idx * 2;

    if (pool_k == 2) {
        for (int step = 0; step < 4; ++step) {
            const int mr = step * 8 + grp;
            const int pix = m_start + mr;
            __half2 h2_out = __floats2half2_rn(0.0f, 0.0f);
            if (pix < HW) {
                const int oh = pix / W, ow = pix - oh * W;
                const int py0 = oh * 2, px0 = ow * 2;
                float s0 = 0.0f, s1 = 0.0f;
                #pragma unroll
                for (int r = 0; r < 2; ++r) {
                    const __half* prow = pvb + ((int64_t)(py0 + r) * Wp + px0) * pv_stride + c2;
                    #pragma unroll
                    for (int s = 0; s < 2; ++s) {
                        const float2 vf = __half22float2(*reinterpret_cast<const __half2*>(prow + s * pv_stride));
                        s0 += vf.x; s1 += vf.y;
                    }
                }
                h2_out = __floats2half2_rn(s0 * 0.25f, s1 * 0.25f);
            }
            *reinterpret_cast<__half2*>(&s_pool[mr][c2]) = h2_out;
        }
    } else if (pool_k == 4) {
        for (int step = 0; step < 2; ++step) {
            const int mr = step * 8 + grp;
            const int pix = m_start + mr;
            __half2 h2_out = __floats2half2_rn(0.0f, 0.0f);
            if (pix < HW) {
                const int oh = pix / W, ow = pix - oh * W;
                const int py0 = oh * 4, px0 = ow * 4;
                float s0 = 0.0f, s1 = 0.0f;
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const __half* prow = pvb + ((int64_t)(py0 + r) * Wp + px0) * pv_stride + c2;
                    #pragma unroll
                    for (int s = 0; s < 4; ++s) {
                        const float2 vf = __half22float2(*reinterpret_cast<const __half2*>(prow + s * pv_stride));
                        s0 += vf.x; s1 += vf.y;
                    }
                }
                h2_out = __floats2half2_rn(s0 * 0.0625f, s1 * 0.0625f);
            }
            *reinterpret_cast<__half2*>(&s_pool[mr][c2]) = h2_out;
        }
    } else {
        const int mr = grp >> 1;      // 0..3
        const int half_r = grp & 1;   // 0 (rows 0..3) or 1 (rows 4..7)
        const int pix = m_start + mr;
        float s0 = 0.0f, s1 = 0.0f;
        if (pix < HW) {
            const int oh = pix / W, ow = pix - oh * W;
            const int py0 = oh * 8 + half_r * 4, px0 = ow * 8;
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const __half* prow = pvb + ((int64_t)(py0 + r) * Wp + px0) * pv_stride + c2;
                #pragma unroll
                for (int s = 0; s < 8; ++s) {
                    const float2 vf = __half22float2(*reinterpret_cast<const __half2*>(prow + s * pv_stride));
                    s0 += vf.x; s1 += vf.y;
                }
            }
        }
        s_p5_part[half_r][mr][c2_idx] = make_float2(s0, s1);
        __syncthreads();
        if (grp < 4) {
            const float2 p0 = s_p5_part[0][grp][c2_idx];
            const float2 p1 = s_p5_part[1][grp][c2_idx];
            *reinterpret_cast<__half2*>(&s_pool[grp][c2]) =
                __floats2half2_rn((p0.x + p1.x) * 0.015625f, (p0.y + p1.y) * 0.015625f);
        }
        for (int r_pad = 4 + grp; r_pad < 16; r_pad += 8) {
            *reinterpret_cast<__half2*>(&s_pool[r_pad][c2]) = __floats2half2_rn(0.0f, 0.0f);
        }
    }
    __syncthreads();

    const int wm = (warp_id >> 1) * 16;
    const int wn = (warp_id & 1) * 32;
    if (wm < m_tile) {
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc0, acc1;
        wmma::fill_fragment(acc0, 0.0f);
        wmma::fill_fragment(acc1, 0.0f);
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> af;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> bf0, bf1;
            wmma::load_matrix_sync(af, &s_pool[wm][ks * 16], 40);
            wmma::load_matrix_sync(bf0, w_h + (ks * 16) * N_pad + n0 + wn, N_pad);
            wmma::load_matrix_sync(bf1, w_h + (ks * 16) * N_pad + n0 + wn + 16, N_pad);
            wmma::mma_sync(acc0, af, bf0, acc0);
            wmma::mma_sync(acc1, af, bf1, acc1);
        }
        wmma::store_matrix_sync(&s_out[wm][wn], acc0, 68, wmma::mem_row_major);
        wmma::store_matrix_sync(&s_out[wm][wn + 16], acc1, 68, wmma::mem_row_major);
    }
    __syncthreads();

    __half* yb = y_ptr + (int64_t)b_idx * HW * c_coef;
    for (int idx = tid; idx < m_tile * 64; idx += 128) {
        const int mr = idx >> 6;
        const int nc = idx & 63;
        const int pix = m_start + mr;
        const int col = n0 + nc;
        if (pix < HW && col < c_coef) {
            yb[pix * c_coef + col] = __float2half_rn(s_out[mr][nc] + b_f[col]);
        }
    }
}

// ============================================================================
// 3. 1-BOX/CTA, 8-WARP (256 THREADS), __half2-WEIGHT 2-PASS VERNIER REFINER
// ============================================================================
__global__ void __launch_bounds__(256, 4) sparrow_vernier_8w_2pass_kernel(
    const __half*  __restrict__ pv_ptr,       // [B, Hp, Wp, 56] NHWC
    const __half*  __restrict__ g0_ptr, int64_t g0_sb, int64_t g0_sc, int64_t g0_sh, int64_t g0_sw, int H0, int W0,
    const __half*  __restrict__ g1_ptr, int64_t g1_sb, int64_t g1_sc, int64_t g1_sh, int64_t g1_sw, int H1, int W1,
    const __half*  __restrict__ g2_ptr, int64_t g2_sb, int64_t g2_sc, int64_t g2_sh, int64_t g2_sw, int H2, int W2,
    const int64_t* __restrict__ idx0_ptr,
    const int64_t* __restrict__ idx1_ptr,
    const int64_t* __restrict__ idx2_ptr,
    float*   __restrict__ out_boxes,
    __half*  __restrict__ out_logits,
    __half*  __restrict__ out_coefs,
    __half*  __restrict__ cls_amax,
    const __half2* __restrict__ we0_h2,       // [3, 100, 32] __half2 (64 cols)
    const float*   __restrict__ be0_f,        // [3, 64]
    const __half*  __restrict__ we2_h,        // [3, 64, 32]
    const float*   __restrict__ be2_f,        // [3, 32]
    const __half2* __restrict__ wb0_h2,       // [3, 160, 32] __half2 (64 cols)
    const float*   __restrict__ bb0_f,        // [3, 64]
    const __half2* __restrict__ wb2_h2,       // [3, 64, 32] __half2
    const float*   __restrict__ bb2_f,        // [3, 64]
    const __half2* __restrict__ wvd_h2,       // [3, 64, 32] __half2
    const float*   __restrict__ bvd_f,        // [3, 64]
    const __half2* __restrict__ wao_h2,       // [3, 64, 32] __half2
    const float*   __restrict__ bao_f,        // [3, 64]
    const float*   __restrict__ dfl_grid,
    int HW_tot, int off0, int off1, int off2,
    int K0, int K1, int K2,
    int has_idx0, int has_idx1, int has_idx2,
    int Hp, int Wp, float scale_x, float scale_y,
    int passes, int bins, int H_e, int H_b, int C_cls,
    int sign_split, int update_amax
) {
    const int n = blockIdx.x;
    const int K_tot = K0 + K1 + K2;
    const int b_idx = n / K_tot;
    const int k_in_b = n - b_idx * K_tot;

    int l, k;
    if (k_in_b < K0) {
        l = 0; k = k_in_b;
    } else if (k_in_b < K0 + K1) {
        l = 1; k = k_in_b - K0;
    } else {
        l = 2; k = k_in_b - (K0 + K1);
    }
    const int kl = (l == 0) ? K0 : (l == 1 ? K1 : K2);
    const int off_l = (l == 0) ? off0 : (l == 1 ? off1 : off2);
    const int has_idx = (l == 0) ? has_idx0 : (l == 1 ? has_idx1 : has_idx2);
    const int64_t* idx_p = (l == 0) ? idx0_ptr : (l == 1 ? idx1_ptr : idx2_ptr);

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;   // 0..7
    const int lane = tid & 31;

    __shared__ float s_box[4];
    __shared__ float s_coef[32];
    __shared__ float s_efeat[4][104];
    __shared__ float s_eh_sub[4][2][64];
    __shared__ float s_eh[4][64];
    __shared__ float s_joint[160];
    __shared__ float s_red[8][64];
    __shared__ float s_bh[64];
    __shared__ float s_vd[64];
    __shared__ int   s_anch;

    if (tid == 0) {
        const int anch_loc = has_idx ? (int)idx_p[(int64_t)b_idx * kl + k] : k;
        s_anch = off_l + anch_loc;
        s_joint[159] = 0.0f;
    }
    __syncthreads();

    const int64_t dst_row = (int64_t)b_idx * HW_tot + s_anch;
    if (tid < 4) s_box[tid] = out_boxes[dst_row * 4 + tid];
    if (tid < 32) s_coef[tid] = __half2float(out_coefs[dst_row * 32 + tid]);
    __syncthreads();

    const __half* p_batch = pv_ptr + (int64_t)b_idx * Hp * Wp * 56;
    const __half* v_batch = p_batch + 32 + l * 8;
    const __half* g_p = (l == 0) ? g0_ptr : (l == 1 ? g1_ptr : g2_ptr);
    const int64_t g_sb = (l == 0) ? g0_sb : (l == 1 ? g1_sb : g2_sb);
    const int64_t g_sc = (l == 0) ? g0_sc : (l == 1 ? g1_sc : g2_sc);
    const int64_t g_sh = (l == 0) ? g0_sh : (l == 1 ? g1_sh : g2_sh);
    const int64_t g_sw = (l == 0) ? g0_sw : (l == 1 ? g1_sw : g2_sw);
    const int Hl = (l == 0) ? H0 : (l == 1 ? H1 : H2);
    const int Wl = (l == 0) ? W0 : (l == 1 ? W1 : W2);
    const float stride_f = (l == 0) ? 8.0f : (l == 1 ? 16.0f : 32.0f);
    const float inv_s = 1.0f / stride_f;

    const __half2* we0_l = we0_h2 + l * (100 * 32);
    const float*   be0_l = be0_f + l * 64;
    const __half*  we2_l = we2_h + l * (64 * 32);
    const float*   be2_l = be2_f + l * 32;
    const __half2* wb0_l = wb0_h2 + l * (160 * 32);
    const float*   bb0_l = bb0_f + l * 64;
    const __half2* wb2_l = wb2_h2 + l * (64 * 32);
    const float*   bb2_l = bb2_f + l * 64;
    const __half2* wvd_l = wvd_h2 + l * (64 * 32);
    const float*   bvd_l = bvd_f + l * 64;
    const __half2* wao_l = wao_h2 + l * (64 * 32);
    const float*   bao_l = bao_f + l * 64;

    const float coef_lane = s_coef[lane];
    const int vd_tot = 4 * bins;
    const int e = warp_id >> 1;      // 0..3 (2 warps cooperate on each edge!)
    const int sub = warp_id & 1;     // 0 handles n_i=0,1,2; 1 handles n_i=3,4!
    const int ni_start = sub ? 3 : 0;
    const int ni_end   = sub ? 5 : 3;

    for (int p = 0; p < passes; ++p) {
        const float x1 = s_box[0], y1 = s_box[1], x2 = s_box[2], y2 = s_box[3];
        const float bw = fmaxf(x2 - x1, 2.0f);
        const float bh = fmaxf(y2 - y1, 2.0f);
        const float pass_scale = (p == 0) ? 1.0f : ldexpf(1.0f, -p);
        const float sx = fminf(fmaxf(0.045f * bw, 2.5f), 9.0f) * pass_scale;
        const float sy = fminf(fmaxf(0.045f * bh, 2.5f), 9.0f) * pass_scale;

        // 1. 8-warp split tap gather with 3-tap register prefetch!
        for (int n_i = ni_start; n_i < ni_end; ++n_i) {
            const float nu_val = (float)(n_i - 2);
            float sp_t[3], vis_t[3];
            #pragma unroll
            for (int t_i = 0; t_i < 3; ++t_i) {
                const float tau_val = 0.25f * (float)(t_i + 1);
                float px, py;
                if (e == 0)      { px = x1 - nu_val * sx; py = y1 + tau_val * bh; }
                else if (e == 1) { px = x1 + tau_val * bw; py = y1 - nu_val * sy; }
                else if (e == 2) { px = x2 + nu_val * sx; py = y1 + tau_val * bh; }
                else             { px = x1 + tau_val * bw; py = y2 + nu_val * sy; }

                const float u = fminf(fmaxf(px * scale_x - 0.5f, 0.0f), (float)(Wp - 1));
                const float v = fminf(fmaxf(py * scale_y - 0.5f, 0.0f), (float)(Hp - 1));
                const int ix0 = (int)floorf(u);
                const int iy0 = (int)floorf(v);
                const int ix1 = min(ix0 + 1, Wp - 1);
                const int iy1 = min(iy0 + 1, Hp - 1);
                const float wx = u - (float)ix0;
                const float wy = v - (float)iy0;
                const float w00 = (1.0f - wx) * (1.0f - wy);
                const float w01 = wx * (1.0f - wy);
                const float w10 = (1.0f - wx) * wy;
                const float w11 = wx * wy;
                const int i00 = (iy0 * Wp + ix0) * 56;
                const int i01 = (iy0 * Wp + ix1) * 56;
                const int i10 = (iy1 * Wp + ix0) * 56;
                const int i11 = (iy1 * Wp + ix1) * 56;

                sp_t[t_i] =
                    w00 * __half2float(p_batch[i00 + lane]) +
                    w01 * __half2float(p_batch[i01 + lane]) +
                    w10 * __half2float(p_batch[i10 + lane]) +
                    w11 * __half2float(p_batch[i11 + lane]);

                if (lane >= 2 && lane < 10) {
                    const int vc = lane - 2;
                    vis_t[t_i] =
                        w00 * __half2float(v_batch[i00 + vc]) +
                        w01 * __half2float(v_batch[i01 + vc]) +
                        w10 * __half2float(v_batch[i10 + vc]) +
                        w11 * __half2float(v_batch[i11 + vc]);
                } else {
                    vis_t[t_i] = 0.0f;
                }
            }

            float max_val = -1.0e30f, sum_val = 0.0f;
            #pragma unroll
            for (int t_i = 0; t_i < 3; ++t_i) {
                const float m_logit = warp_sum(sp_t[t_i] * coef_lane);
                float tap_d = vis_t[t_i];
                if (lane == 0) tap_d = fast_sig(m_logit);
                else if (lane == 1) tap_d = 2.0f * fast_sig(0.5f * m_logit) - 1.0f;
                if (lane < 10) {
                    max_val = fmaxf(max_val, tap_d);
                    sum_val += tap_d;
                }
            }
            if (lane < 10) {
                s_efeat[e][n_i * 20 + lane] = max_val;
                s_efeat[e][n_i * 20 + 10 + lane] = sum_val * (1.0f / 3.0f);
            }
        }

        // Simultaneously sample 60 geo_red taps on threads 192..251 (idle lanes of warps 6..7)!
        if (tid >= 192 && tid < 252) {
            const int gi = tid - 192;
            const int tap = gi / 12;
            const int gc = gi - tap * 12;
            const float xc = 0.5f * (x1 + x2), yc = 0.5f * (y1 + y2);
            float px, py;
            if (tap == 0)      { px = xc; py = yc; }
            else if (tap == 1) { px = x1; py = yc; }
            else if (tap == 2) { px = xc; py = y1; }
            else if (tap == 3) { px = x2; py = yc; }
            else               { px = xc; py = y2; }

            const float u = fminf(fmaxf(px * inv_s - 0.5f, 0.0f), (float)(Wl - 1));
            const float v = fminf(fmaxf(py * inv_s - 0.5f, 0.0f), (float)(Hl - 1));
            const int ix0 = (int)floorf(u), iy0 = (int)floorf(v);
            const int ix1 = min(ix0 + 1, Wl - 1), iy1 = min(iy0 + 1, Hl - 1);
            const float wx = u - (float)ix0, wy = v - (float)iy0;
            const int64_t g_base = (int64_t)b_idx * g_sb + (int64_t)gc * g_sc;
            s_joint[96 + gi] =
                (1.0f - wx) * (1.0f - wy) * __half2float(g_p[g_base + iy0 * g_sh + ix0 * g_sw]) +
                wx * (1.0f - wy)          * __half2float(g_p[g_base + iy0 * g_sh + ix1 * g_sw]) +
                (1.0f - wx) * wy          * __half2float(g_p[g_base + iy1 * g_sh + ix0 * g_sw]) +
                wx * wy                   * __half2float(g_p[g_base + iy1 * g_sh + ix1 * g_sw]);
        }
        if (tid == 252) {
            s_joint[156] = logf(bw * inv_s);
            s_joint[157] = logf(bh * inv_s);
            s_joint[158] = (float)p;
        }
        __syncthreads();

        // 2. 8-warp split __half2 edge_mlp (each warp handles 50 rows x 64 cols via __half2!)
        {
            const int c_s = sub ? 50 : 0;
            const int c_e = sub ? 100 : 50;
            float a0 = 0.0f, a1 = 0.0f;
            #pragma unroll 5
            for (int c = c_s; c < c_e; ++c) {
                const float xv = s_efeat[e][c];
                const float2 wf = __half22float2(we0_l[c * 32 + lane]);
                a0 += xv * wf.x;
                a1 += xv * wf.y;
            }
            s_eh_sub[e][sub][lane * 2 + 0] = a0;
            s_eh_sub[e][sub][lane * 2 + 1] = a1;
        }
        __syncthreads();

        if (sub == 0) {
            const int c0 = lane * 2;
            const int c1 = c0 + 1;
            s_eh[e][c0] = (c0 < H_e) ? fast_silu(be0_l[c0] + s_eh_sub[e][0][c0] + s_eh_sub[e][1][c0]) : 0.0f;
            s_eh[e][c1] = (c1 < H_e) ? fast_silu(be0_l[c1] + s_eh_sub[e][0][c1] + s_eh_sub[e][1][c1]) : 0.0f;
            __syncwarp();
            if (lane < 24) {
                float acc_e2 = be2_l[lane];
                for (int h = 0; h < H_e; ++h) {
                    acc_e2 += s_eh[e][h] * __half2float(we2_l[h * 32 + lane]);
                }
                s_joint[e * 24 + lane] = fast_silu(acc_e2);
            }
        }
        __syncthreads();

        // 3. 8-warp cooperative __half2 box_mlp (20 rows/warp for 159 -> H_b!)
        {
            const int c_s = warp_id * 20;
            const int c_e = min(c_s + 20, 159);
            float b0 = 0.0f, b1 = 0.0f;
            for (int c = c_s; c < c_e; ++c) {
                const float jv = s_joint[c];
                const float2 wf = __half22float2(wb0_l[c * 32 + lane]);
                b0 += jv * wf.x;
                b1 += jv * wf.y;
            }
            s_red[warp_id][lane * 2 + 0] = b0;
            s_red[warp_id][lane * 2 + 1] = b1;
        }
        __syncthreads();

        if (tid < 64) {
            float sum = bb0_l[tid] + s_red[0][tid] + s_red[1][tid] + s_red[2][tid] + s_red[3][tid]
                                   + s_red[4][tid] + s_red[5][tid] + s_red[6][tid] + s_red[7][tid];
            s_bh[tid] = (tid < H_b) ? fast_silu(sum) : 0.0f;
        }
        __syncthreads();

        {
            const int h_chunk = (H_b + 7) >> 3;
            const int h_s = warp_id * h_chunk;
            const int h_e = min(h_s + h_chunk, H_b);
            float b0 = 0.0f, b1 = 0.0f;
            for (int h = h_s; h < h_e; ++h) {
                const float hv = s_bh[h];
                const float2 wf = __half22float2(wb2_l[h * 32 + lane]);
                b0 += hv * wf.x;
                b1 += hv * wf.y;
            }
            s_red[warp_id][lane * 2 + 0] = b0;
            s_red[warp_id][lane * 2 + 1] = b1;
        }
        __syncthreads();

        if (tid < 64) {
            float sum = bb2_l[tid] + s_red[0][tid] + s_red[1][tid] + s_red[2][tid] + s_red[3][tid]
                                   + s_red[4][tid] + s_red[5][tid] + s_red[6][tid] + s_red[7][tid];
            s_bh[tid] = (tid < H_b) ? fast_silu(sum) : 0.0f;
        }
        __syncthreads();

        {
            const int h_chunk = (H_b + 7) >> 3;
            const int h_s = warp_id * h_chunk;
            const int h_e = min(h_s + h_chunk, H_b);
            float v0 = 0.0f, v1 = 0.0f;
            for (int h = h_s; h < h_e; ++h) {
                const float hv = s_bh[h];
                const float2 wf = __half22float2(wvd_l[h * 32 + lane]);
                v0 += hv * wf.x;
                v1 += hv * wf.y;
            }
            s_red[warp_id][lane * 2 + 0] = v0;
            s_red[warp_id][lane * 2 + 1] = v1;
        }
        __syncthreads();

        if (tid < vd_tot) {
            s_vd[tid] = bvd_l[tid] + s_red[0][tid] + s_red[1][tid] + s_red[2][tid] + s_red[3][tid]
                                   + s_red[4][tid] + s_red[5][tid] + s_red[6][tid] + s_red[7][tid];
        }
        __syncthreads();

        if (tid < 4) {
            const float* vrow = s_vd + tid * bins;
            float vmax = -1.0e30f;
            for (int b_i = 0; b_i < bins; ++b_i) vmax = fmaxf(vmax, vrow[b_i]);
            float esum = 0.0f, enum_acc = 0.0f;
            for (int b_i = 0; b_i < bins; ++b_i) {
                const float ex = expf(vrow[b_i] - vmax);
                esum += ex;
                enum_acc += ex * dfl_grid[b_i];
            }
            const float step_s = ((tid & 1) ? sy : sx) * ((tid < 2) ? -1.0f : 1.0f);
            s_box[tid] += (enum_acc / esum) * step_s;
        }
        __syncthreads();
    }

    // Final aux_out: H_b -> 33
    {
        const int h_chunk = (H_b + 7) >> 3;
        const int h_s = warp_id * h_chunk;
        const int h_e = min(h_s + h_chunk, H_b);
        float a0 = 0.0f, a1 = 0.0f;
        for (int h = h_s; h < h_e; ++h) {
            const float hv = s_bh[h];
            const float2 wf = __half22float2(wao_l[h * 32 + lane]);
            a0 += hv * wf.x;
            a1 += hv * wf.y;
        }
        s_red[warp_id][lane * 2 + 0] = a0;
        s_red[warp_id][lane * 2 + 1] = a1;
    }
    __syncthreads();

    if (tid < 4) out_boxes[dst_row * 4 + tid] = s_box[tid];
    if (tid < 33) {
        s_vd[tid] = bao_l[tid] + s_red[0][tid] + s_red[1][tid] + s_red[2][tid] + s_red[3][tid]
                               + s_red[4][tid] + s_red[5][tid] + s_red[6][tid] + s_red[7][tid];
    }
    __syncthreads();

    if (tid < 32) {
        out_coefs[dst_row * 32 + tid] = __float2half_rn(coef_lane + s_vd[1 + tid]);
    }
    const float dcls = s_vd[0];
    const float d_pos = fmaxf(dcls, 0.0f);
    const float d_neg = -fmaxf(-dcls, 0.0f);
    __half* cls_row = out_logits + dst_row * C_cls;
    float local_max = -1.0e30f;
    for (int c = tid; c < C_cls; c += 256) {
        const float c_old = __half2float(cls_row[c]);
        const float c_new = sign_split ? (c_old + d_neg + fast_sig(2.0f * (c_old + 2.2f)) * d_pos) : (c_old + dcls);
        const __half ch = __float2half_rn(c_new);
        cls_row[c] = ch;
        local_max = fmaxf(local_max, __half2float(ch));
    }
    if (update_amax) {
        const float wmax = warp_max(local_max);
        if (lane == 0) s_red[0][warp_id] = wmax;
        __syncthreads();
        if (tid < 8) {
            float m8 = s_red[0][tid];
            #pragma unroll
            for (int mask = 4; mask > 0; mask >>= 1) m8 = fmaxf(m8, __shfl_xor_sync(0xffu, m8, mask));
            if (tid == 0) cls_amax[dst_row] = __float2half_rn(m8);
        }
    }
}

// ============================================================================
// 4. 1-BOX/CTA, 8-WARP (256 THREADS), __half2-WEIGHT 2-PASS GAUSS-NEWTON SOLVER
// ============================================================================
__global__ void __launch_bounds__(256, 4) sparrow_solver_8w_2pass_kernel(
    const __half*  __restrict__ pv_ptr,
    const float*   __restrict__ out_boxes,
    __half*        __restrict__ out_logits,
    __half*        __restrict__ out_coefs,
    __half*        __restrict__ cls_amax,
    const int64_t* __restrict__ idx0_ptr,
    const int64_t* __restrict__ idx1_ptr,
    const int64_t* __restrict__ idx2_ptr,
    const float*   __restrict__ w_sp_t,
    const float*   __restrict__ w_spm_t,
    const float*   __restrict__ b0_ptr,
    const float*   __restrict__ w_rms_ptr,
    const float*   __restrict__ w_c_ptr,
    const float*   __restrict__ ln_w_ptr,
    const float*   __restrict__ ln_b_ptr,
    const float*   __restrict__ ct_w_ptr,
    const float*   __restrict__ ct_b_ptr,
    const __half2* __restrict__ w_cb0_h2,     // [204, 32] __half2
    const float*   __restrict__ b_cb0_f,
    const float*   __restrict__ cbln_w,
    const float*   __restrict__ cbln_b,
    const __half2* __restrict__ w_cb3_h2,     // [64, 32] __half2
    const float*   __restrict__ b_cb3_f,
    const __half2* __restrict__ w_cc_cls_h2,  // [64, 32] __half2 (0..31=cross_coef, 32=cls_out)
    const float*   __restrict__ b_cc_cls_f,
    const float*   __restrict__ gs_scale_ptr,
    int HW_tot, int off0, int off1, int off2,
    int K0, int K1, int K2, int has_idx0, int has_idx1, int has_idx2,
    int Hp, int Wp, float scale_x, float scale_y,
    float inv_img_w, float inv_img_h, float pad_frac,
    int passes, int C_hid, int H_x, int C_cls,
    float ln_eps, float cbln_eps, int has_gs, int sign_split
) {
    const int n = blockIdx.x;
    const int K_tot = K0 + K1 + K2;
    const int b_idx = n / K_tot;
    const int k_in_b = n - b_idx * K_tot;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;  // 0..7
    const int lane = tid & 31;

    __shared__ float s_sp[49][33];
    __shared__ float s_base[24][33];
    __shared__ float s_hchan[24][33];
    __shared__ float s_coef[32];
    __shared__ float s_rms[32];
    __shared__ float s_g_bleed[32];
    __shared__ float s_g_fg[32];
    __shared__ float s_dc_eq[32];
    __shared__ float s_m[49];
    __shared__ float s_cross[208];
    __shared__ float s_red[8][64];
    __shared__ float s_mstat[3][8];
    __shared__ float s_ch[64];
    __shared__ float s_dc_cross[36];
    __shared__ float s_box_meta[5];
    __shared__ float s_rms_mean_sq;
    __shared__ int   s_anch;

    if (tid == 0) {
        int anch, l;
        if (k_in_b < K0) {
            anch = off0 + (has_idx0 ? (int)idx0_ptr[(int64_t)b_idx * K0 + k_in_b] : k_in_b);
            l = 0;
        } else if (k_in_b < K0 + K1) {
            const int klc = k_in_b - K0;
            anch = off1 + (has_idx1 ? (int)idx1_ptr[(int64_t)b_idx * K1 + klc] : klc);
            l = 1;
        } else {
            const int klc = k_in_b - (K0 + K1);
            anch = off2 + (has_idx2 ? (int)idx2_ptr[(int64_t)b_idx * K2 + klc] : klc);
            l = 2;
        }
        s_anch = anch;
        const int64_t src_row = (int64_t)b_idx * HW_tot + anch;
        const float x1 = out_boxes[src_row * 4 + 0];
        const float y1 = out_boxes[src_row * 4 + 1];
        const float bw = fmaxf(out_boxes[src_row * 4 + 2] - x1, 2.0f);
        const float bh = fmaxf(out_boxes[src_row * 4 + 3] - y1, 2.0f);
        const float st_f = (l == 0) ? 8.0f : (l == 1 ? 16.0f : 32.0f);
        s_box_meta[0] = x1; s_box_meta[1] = y1; s_box_meta[2] = bw; s_box_meta[3] = bh; s_box_meta[4] = st_f;
        s_cross[192] = logf(bw / st_f);
        s_cross[193] = logf(bh / st_f);
        s_cross[194] = bw * inv_img_w;
        s_cross[195] = bh * inv_img_h;
        s_cross[196] = (l == 0) ? 1.0f : 0.0f;
        s_cross[197] = (l == 1) ? 1.0f : 0.0f;
        s_cross[198] = (l == 2) ? 1.0f : 0.0f;
        s_cross[203] = 0.0f;
    }
    __syncthreads();

    const int64_t dst_row = (int64_t)b_idx * HW_tot + s_anch;
    if (tid < 32) s_coef[tid] = __half2float(out_coefs[dst_row * 32 + tid]);

    // 1. 8-Warp Parallel 7x7 Gather (only 6-7 taps per warp instead of 13!)
    const __half* p_batch = pv_ptr + (int64_t)b_idx * Hp * Wp * 56;
    const float x1 = s_box_meta[0], y1 = s_box_meta[1], bw = s_box_meta[2], bh = s_box_meta[3];
    const float step_uv = (1.0f + 2.0f * pad_frac) * (1.0f / 6.0f);

    float w_mu_core = 0.0f, w_mu_ring = 0.0f, w_sum_sq = 0.0f;
    for (int t = warp_id; t < 49; t += 8) {
        const int row = t / 7;
        const int col = t - row * 7;
        const float px = x1 + (-pad_frac + (float)col * step_uv) * bw;
        const float py = y1 + (-pad_frac + (float)row * step_uv) * bh;
        const float u = fminf(fmaxf(px * scale_x - 0.5f, 0.0f), (float)(Wp - 1));
        const float v = fminf(fmaxf(py * scale_y - 0.5f, 0.0f), (float)(Hp - 1));
        const int ix0 = (int)floorf(u), iy0 = (int)floorf(v);
        const int ix1 = min(ix0 + 1, Wp - 1), iy1 = min(iy0 + 1, Hp - 1);
        const float wx = u - (float)ix0, wy = v - (float)iy0;

        const float sp_val =
            (1.0f - wx) * (1.0f - wy) * __half2float(__ldg(&p_batch[(iy0 * Wp + ix0) * 56 + lane])) +
            wx * (1.0f - wy)          * __half2float(__ldg(&p_batch[(iy0 * Wp + ix1) * 56 + lane])) +
            (1.0f - wx) * wy          * __half2float(__ldg(&p_batch[(iy1 * Wp + ix0) * 56 + lane])) +
            wx * wy                   * __half2float(__ldg(&p_batch[(iy1 * Wp + ix1) * 56 + lane]));

        s_sp[t][lane] = sp_val;
        w_sum_sq += sp_val * sp_val;
        if (row == 0 || row == 6 || col == 0 || col == 6) w_mu_ring += sp_val * (1.0f / 24.0f);
        else w_mu_core += sp_val * (1.0f / 25.0f);
    }

    s_red[warp_id][lane] = w_mu_core;
    s_red[warp_id][lane + 32] = w_mu_ring;
    __syncthreads();
    if (tid < 32) {
        s_cross[32 + tid] = s_red[0][tid] + s_red[1][tid] + s_red[2][tid] + s_red[3][tid]
                          + s_red[4][tid] + s_red[5][tid] + s_red[6][tid] + s_red[7][tid];
        s_cross[64 + tid] = s_red[0][tid+32] + s_red[1][tid+32] + s_red[2][tid+32] + s_red[3][tid+32]
                          + s_red[4][tid+32] + s_red[5][tid+32] + s_red[6][tid+32] + s_red[7][tid+32];
    }
    __syncthreads();

    s_red[warp_id][lane] = w_sum_sq;
    __syncthreads();
    if (tid < 32) {
        const float sq = s_red[0][tid] + s_red[1][tid] + s_red[2][tid] + s_red[3][tid]
                       + s_red[4][tid] + s_red[5][tid] + s_red[6][tid] + s_red[7][tid];
        const float rv = sqrtf(sq * (1.0f / 49.0f) + 1.0e-6f);
        s_rms[tid] = rv;
        const float msq = warp_sum(rv * rv) * (1.0f / 32.0f);
        if (tid == 0) s_rms_mean_sq = msq;
    }
    __syncthreads();

    // 2. 8 warps split C_hid <= 24 (only 3 rows per warp!)
    const int hc_chunk = (C_hid + 7) >> 3;
    const int hc_s = warp_id * hc_chunk;
    const int hc_e = min(hc_s + hc_chunk, C_hid);
    {
        float bc0 = 0.0f, bc1 = 0.0f, bc2 = 0.0f;
        #pragma unroll
        for (int t = 0; t < 49; ++t) {
            const float sv = s_sp[t][lane];
            const float* wsp_row = w_sp_t + t * 32;
            if (hc_s + 0 < hc_e) bc0 += wsp_row[hc_s + 0] * sv;
            if (hc_s + 1 < hc_e) bc1 += wsp_row[hc_s + 1] * sv;
            if (hc_s + 2 < hc_e) bc2 += wsp_row[hc_s + 2] * sv;
        }
        const float rv = s_rms[lane];
        if (hc_s + 0 < hc_e) s_base[hc_s + 0][lane] = bc0 + b0_ptr[hc_s + 0] + rv * w_rms_ptr[hc_s + 0];
        if (hc_s + 1 < hc_e) s_base[hc_s + 1][lane] = bc1 + b0_ptr[hc_s + 1] + rv * w_rms_ptr[hc_s + 1];
        if (hc_s + 2 < hc_e) s_base[hc_s + 2][lane] = bc2 + b0_ptr[hc_s + 2] + rv * w_rms_ptr[hc_s + 2];
    }
    __syncthreads();

    for (int p = 0; p < passes; ++p) {
        const float c_lane = s_coef[lane];
        if (tid < 32) s_cross[tid] = c_lane;

        float w_gb = 0.0f, w_gfg = 0.0f, w_rmean = 0.0f, w_cmean = 0.0f, w_rmax = -1.0e30f;
        for (int t = warp_id; t < 49; t += 8) {
            const float sv = s_sp[t][lane];
            const float m_t = fast_sig(warp_sum(sv * c_lane));
            if (lane == 0) s_m[t] = m_t;
            const int row = t / 7, col = t - row * 7;
            if (row == 0 || row == 6 || col == 0 || col == 6) {
                const float mw = m_t * (1.0f / 24.0f);
                w_gb += sv * mw; w_rmean += mw; w_rmax = fmaxf(w_rmax, m_t);
            } else {
                const float mw = m_t * (1.0f / 25.0f);
                w_gfg += sv * mw; w_cmean += mw;
            }
        }
        s_red[warp_id][lane] = w_gb;
        s_red[warp_id][lane + 32] = w_gfg;
        if (lane == 0) {
            s_mstat[0][warp_id] = w_rmean;
            s_mstat[1][warp_id] = w_cmean;
            s_mstat[2][warp_id] = w_rmax;
        }
        __syncthreads();

        float rm = 0.0f, cm = 0.0f, rmx = -1.0e30f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            rm += s_mstat[0][w]; cm += s_mstat[1][w]; rmx = fmaxf(rmx, s_mstat[2][w]);
        }
        if (tid == 0) {
            s_cross[199] = cm; s_cross[200] = rm; s_cross[201] = rmx; s_cross[202] = (float)p;
        }
        if (tid < 32) {
            const float gb = s_red[0][tid] + s_red[1][tid] + s_red[2][tid] + s_red[3][tid]
                           + s_red[4][tid] + s_red[5][tid] + s_red[6][tid] + s_red[7][tid];
            const float gfg = (s_red[0][tid+32] + s_red[1][tid+32] + s_red[2][tid+32] + s_red[3][tid+32]
                             + s_red[4][tid+32] + s_red[5][tid+32] + s_red[6][tid+32] + s_red[7][tid+32]) / fmaxf(cm, 1.0e-4f);
            s_g_bleed[tid] = gb; s_g_fg[tid] = gfg;
            s_cross[96 + tid] = gb; s_cross[128 + tid] = gfg;
        }

        // 8 warps compute hchan (3 rows/warp!)
        {
            float hc0 = 0.0f, hc1 = 0.0f, hc2 = 0.0f;
            #pragma unroll
            for (int t = 0; t < 49; ++t) {
                const float sm = s_sp[t][lane] * s_m[t];
                const float* wspm_row = w_spm_t + t * 32;
                if (hc_s + 0 < hc_e) hc0 += wspm_row[hc_s + 0] * sm;
                if (hc_s + 1 < hc_e) hc1 += wspm_row[hc_s + 1] * sm;
                if (hc_s + 2 < hc_e) hc2 += wspm_row[hc_s + 2] * sm;
            }
            if (hc_s + 0 < hc_e) s_hchan[hc_s + 0][lane] = s_base[hc_s + 0][lane] + hc0 + c_lane * w_c_ptr[hc_s + 0];
            if (hc_s + 1 < hc_e) s_hchan[hc_s + 1][lane] = s_base[hc_s + 1][lane] + hc1 + c_lane * w_c_ptr[hc_s + 1];
            if (hc_s + 2 < hc_e) s_hchan[hc_s + 2][lane] = s_base[hc_s + 2][lane] + hc2 + c_lane * w_c_ptr[hc_s + 2];
        }
        __syncthreads();

        if (tid < 32) {
            float mean = 0.0f;
            for (int h = 0; h < C_hid; ++h) mean += s_hchan[h][tid];
            mean /= (float)C_hid;
            float var = 0.0f;
            for (int h = 0; h < C_hid; ++h) { const float d = s_hchan[h][tid] - mean; var += d * d; }
            const float rstd = rsqrtf(var / (float)C_hid + ln_eps);
            float dc_e = ct_b_ptr[0], ctx_v = ct_b_ptr[1];
            for (int h = 0; h < C_hid; ++h) {
                const float act = fast_silu(((s_hchan[h][tid] - mean) * rstd) * ln_w_ptr[h] + ln_b_ptr[h]);
                dc_e += act * ct_w_ptr[h];
                ctx_v += act * ct_w_ptr[32 + h];
            }
            s_dc_eq[tid] = dc_e;
            s_cross[160 + tid] = ctx_v;
        }
        __syncthreads();

        // 8-warp cooperative __half2 cross_body[0]: 203 -> H_x (only 26 rows per warp!)
        {
            const int i_s = warp_id * 26;
            const int i_e = min(i_s + 26, 203);
            float cb0 = 0.0f, cb1 = 0.0f;
            for (int i = i_s; i < i_e; ++i) {
                const float xv = s_cross[i];
                const float2 wf = __half22float2(w_cb0_h2[i * 32 + lane]);
                cb0 += xv * wf.x;
                cb1 += xv * wf.y;
            }
            s_red[warp_id][lane * 2 + 0] = cb0;
            s_red[warp_id][lane * 2 + 1] = cb1;
        }
        __syncthreads();

        if (tid < 32) {
            const float v0 = (tid < H_x) ? (b_cb0_f[tid] + s_red[0][tid] + s_red[1][tid] + s_red[2][tid] + s_red[3][tid] + s_red[4][tid] + s_red[5][tid] + s_red[6][tid] + s_red[7][tid]) : 0.0f;
            const float v1 = (tid + 32 < H_x) ? (b_cb0_f[tid+32] + s_red[0][tid+32] + s_red[1][tid+32] + s_red[2][tid+32] + s_red[3][tid+32] + s_red[4][tid+32] + s_red[5][tid+32] + s_red[6][tid+32] + s_red[7][tid+32]) : 0.0f;
            const float mx = warp_sum(v0 + v1) / (float)H_x;
            const float d0 = (tid < H_x) ? (v0 - mx) : 0.0f;
            const float d1 = (tid + 32 < H_x) ? (v1 - mx) : 0.0f;
            const float rx = rsqrtf(warp_sum(d0 * d0 + d1 * d1) / (float)H_x + cbln_eps);
            s_ch[tid] = (tid < H_x) ? fast_silu(d0 * rx * cbln_w[tid] + cbln_b[tid]) : 0.0f;
            s_ch[tid + 32] = (tid + 32 < H_x) ? fast_silu(d1 * rx * cbln_w[tid + 32] + cbln_b[tid + 32]) : 0.0f;
        }
        __syncthreads();

        // 8 warps: cross_body[3] (8 rows/warp!)
        {
            const int h_chunk = (H_x + 7) >> 3;
            const int h_s = warp_id * h_chunk;
            const int h_e = min(h_s + h_chunk, H_x);
            float cb0 = 0.0f, cb1 = 0.0f;
            for (int h = h_s; h < h_e; ++h) {
                const float hv = s_ch[h];
                const float2 wf = __half22float2(w_cb3_h2[h * 32 + lane]);
                cb0 += hv * wf.x;
                cb1 += hv * wf.y;
            }
            s_red[warp_id][lane * 2 + 0] = cb0;
            s_red[warp_id][lane * 2 + 1] = cb1;
        }
        __syncthreads();

        if (tid < 64) {
            const float sum = b_cb3_f[tid] + s_red[0][tid] + s_red[1][tid] + s_red[2][tid] + s_red[3][tid]
                                           + s_red[4][tid] + s_red[5][tid] + s_red[6][tid] + s_red[7][tid];
            s_ch[tid] = (tid < H_x) ? fast_silu(sum) : 0.0f;
        }
        __syncthreads();

        // 8 warps: cross_coef + cls_out (8 rows/warp!)
        {
            const int h_chunk = (H_x + 7) >> 3;
            const int h_s = warp_id * h_chunk;
            const int h_e = min(h_s + h_chunk, H_x);
            float cc0 = 0.0f, cc1 = 0.0f;
            for (int h = h_s; h < h_e; ++h) {
                const float hv = s_ch[h];
                const float2 wf = __half22float2(w_cc_cls_h2[h * 32 + lane]);
                cc0 += hv * wf.x;
                cc1 += hv * wf.y;
            }
            s_red[warp_id][lane * 2 + 0] = cc0;
            s_red[warp_id][lane * 2 + 1] = cc1;
        }
        __syncthreads();

        if (tid < 33) {
            s_dc_cross[tid] = b_cc_cls_f[tid] + s_red[0][tid] + s_red[1][tid] + s_red[2][tid] + s_red[3][tid]
                                              + s_red[4][tid] + s_red[5][tid] + s_red[6][tid] + s_red[7][tid];
        }
        __syncthreads();

        // Gauss-Newton curvature parallelized across all 8 warps (3 ring taps/warp!)
        float w_rcurv = 0.0f;
        float d_hat_l = 0.0f, d_norm_v = 0.0f;
        if (has_gs) {
            const float gb = s_g_bleed[lane];
            const float gfg = s_g_fg[lane];
            const float proj_c = warp_sum(gb * gfg) / (warp_sum(gfg * gfg) + 1.0e-5f);
            const float dp = gb - proj_c * gfg;
            d_norm_v = sqrtf(warp_sum(dp * dp));
            d_hat_l = dp / (d_norm_v + 1.0e-6f);
            for (int t = warp_id; t < 49; t += 8) {
                const int row = t / 7, col = t - row * 7;
                if (row == 0 || row == 6 || col == 0 || col == 6) {
                    const float rp = warp_sum(d_hat_l * s_sp[t][lane]);
                    w_rcurv += 0.25f * (rp * rp) * (1.0f / 24.0f);
                }
            }
            if (lane == 0) s_red[0][warp_id] = w_rcurv;
            __syncthreads();
        }

        if (tid < 32) {
            float dc = s_dc_eq[tid] + s_dc_cross[tid];
            if (has_gs) {
                const float rcurv = s_red[0][0] + s_red[0][1] + s_red[0][2] + s_red[0][3]
                                  + s_red[0][4] + s_red[0][5] + s_red[0][6] + s_red[0][7];
                const float lm_damp = 0.0625f * s_rms_mean_sq + 1.0e-5f;
                dc -= gs_scale_ptr[p] * (d_norm_v / (rcurv + lm_damp)) * d_hat_l;
            }
            s_coef[tid] = c_lane + dc;
        }
        __syncthreads();
    }

    if (tid < 32) out_coefs[dst_row * 32 + tid] = __float2half_rn(s_coef[tid]);
    const float dcls = s_dc_cross[32];
    const float d_pos = fmaxf(dcls, 0.0f);
    const float d_neg = -fmaxf(-dcls, 0.0f);
    __half* cls_row = out_logits + dst_row * C_cls;
    float local_max = -1.0e30f;
    for (int c = tid; c < C_cls; c += 256) {
        const float c_old = __half2float(cls_row[c]);
        const float c_new = sign_split ? (c_old + d_neg + fast_sig(2.0f * (c_old + 2.2f)) * d_pos) : (c_old + dcls);
        const __half ch = __float2half_rn(c_new);
        cls_row[c] = ch;
        local_max = fmaxf(local_max, __half2float(ch));
    }
    if (cls_amax != nullptr) {
        const float wmax = warp_max(local_max);
        if (lane == 0) s_red[0][warp_id] = wmax;
        __syncthreads();
        if (tid < 8) {
            float m8 = s_red[0][tid];
            #pragma unroll
            for (int mask = 4; mask > 0; mask >>= 1) m8 = fmaxf(m8, __shfl_xor_sync(0xffu, m8, mask));
            if (tid == 0) cls_amax[dst_row] = __float2half_rn(m8);
        }
    }
}

// ============================================================================
// 5. SINGLE-CTA FUSED 8-WARP VERNIER + SOLVER KERNEL (HOT L1 + ZERO RE-TOPK!)
// ============================================================================
__global__ void __launch_bounds__(256, 2) sparrow_vernier_solver_8w_fused_kernel(
    const __half*  __restrict__ pv_ptr,
    const __half*  __restrict__ g0_ptr, int64_t g0_sb, int64_t g0_sc, int64_t g0_sh, int64_t g0_sw, int H0, int W0,
    const __half*  __restrict__ g1_ptr, int64_t g1_sb, int64_t g1_sc, int64_t g1_sh, int64_t g1_sw, int H1, int W1,
    const __half*  __restrict__ g2_ptr, int64_t g2_sb, int64_t g2_sc, int64_t g2_sh, int64_t g2_sw, int H2, int W2,
    const int64_t* __restrict__ idx0_ptr,
    const int64_t* __restrict__ idx1_ptr,
    const int64_t* __restrict__ idx2_ptr,
    const int32_t* __restrict__ idx_packed,
    float*   __restrict__ out_boxes,
    __half*  __restrict__ out_logits,
    __half*  __restrict__ out_coefs,
    __half*  __restrict__ cls_amax,
    // Vernier weights
    const __half2* __restrict__ we0_h2,
    const float*   __restrict__ be0_f,
    const __half*  __restrict__ we2_h,
    const float*   __restrict__ be2_f,
    const __half2* __restrict__ wb0_h2,
    const float*   __restrict__ bb0_f,
    const __half2* __restrict__ wb2_h2,
    const float*   __restrict__ bb2_f,
    const __half2* __restrict__ wvd_h2,
    const float*   __restrict__ bvd_f,
    const __half2* __restrict__ wao_h2,
    const float*   __restrict__ bao_f,
    const float*   __restrict__ dfl_grid,
    // Solver weights
    const float*   __restrict__ w_sp_t,
    const float*   __restrict__ w_spm_t,
    const float*   __restrict__ b0_ptr,
    const float*   __restrict__ w_rms_ptr,
    const float*   __restrict__ w_c_ptr,
    const float*   __restrict__ ln_w_ptr,
    const float*   __restrict__ ln_b_ptr,
    const float*   __restrict__ ct_w_ptr,
    const float*   __restrict__ ct_b_ptr,
    const __half2* __restrict__ w_cb0_h2,
    const float*   __restrict__ b_cb0_f,
    const float*   __restrict__ cbln_w,
    const float*   __restrict__ cbln_b,
    const __half2* __restrict__ w_cb3_h2,
    const float*   __restrict__ b_cb3_f,
    const __half2* __restrict__ w_cc_cls_h2,
    const float*   __restrict__ b_cc_cls_f,
    const float*   __restrict__ gs_scale_ptr,
    // Scalars
    int HW_tot, int off0, int off1, int off2,
    int K0, int K1, int K2, int has_idx0, int has_idx1, int has_idx2,
    int Hp, int Wp, float scale_x, float scale_y,
    float inv_img_w, float inv_img_h, float pad_frac,
    int v_passes, int v_bins, int H_e, int H_b, int v_sign_split,
    int s_passes, int C_hid, int H_x, float ln_eps, float cbln_eps, int has_gs, int s_sign_split,
    int C_cls, float bg_demote
) {
    const int n = blockIdx.x;
    const int K_tot = K0 + K1 + K2;
    const int b_idx = n / K_tot;
    const int k_in_b = n - b_idx * K_tot;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    __shared__ int   s_anch;
    __shared__ float s_box[4];
    __shared__ float s_coef[32];
    __shared__ float s_red[8][64];
    __shared__ float s_mstat[3][8];
    __shared__ float s_dcls_v;

    int l = 0;
    if (idx_packed != nullptr) {
        const int32_t* b_list = idx_packed + (int64_t)b_idx * (K_tot + 1);
        const int act_cnt = b_list[0];
        const int anch = b_list[1 + k_in_b];
        const int64_t drow = (int64_t)b_idx * HW_tot + anch;
        if (k_in_b >= act_cnt) {
            if (bg_demote > 0.0f) {
                if (out_logits != nullptr) {
                    __half* cls_row = out_logits + drow * C_cls;
                    float lmax = -1.0e30f;
                    for (int c = tid; c < C_cls; c += 256) {
                        const __half ch = __float2half_rn(__half2float(cls_row[c]) - bg_demote);
                        cls_row[c] = ch;
                        lmax = fmaxf(lmax, __half2float(ch));
                    }
                    if (cls_amax != nullptr) {
                        const float wm = warp_max(lmax);
                        if (lane == 0) s_red[0][warp_id] = wm;
                        __syncthreads();
                        if (tid < 8) {
                            float m8 = s_red[0][tid];
                            #pragma unroll
                            for (int mask = 4; mask > 0; mask >>= 1) m8 = fmaxf(m8, __shfl_xor_sync(0xffu, m8, mask));
                            if (tid == 0) cls_amax[drow] = __float2half_rn(m8);
                        }
                    }
                } else if (cls_amax != nullptr && tid == 0) {
                    cls_amax[drow] = __float2half_rn(__half2float(cls_amax[drow]) - bg_demote);
                }
            }
            return;
        }
        l = (anch < off1) ? 0 : (anch < off2 ? 1 : 2);
        if (tid == 0) s_anch = anch;
    } else {
        int k;
        if (k_in_b < K0) {
            l = 0; k = k_in_b;
        } else if (k_in_b < K0 + K1) {
            l = 1; k = k_in_b - K0;
        } else {
            l = 2; k = k_in_b - (K0 + K1);
        }
        const int kl = (l == 0) ? K0 : (l == 1 ? K1 : K2);
        const int off_l = (l == 0) ? off0 : (l == 1 ? off1 : off2);
        const int has_idx = (l == 0) ? has_idx0 : (l == 1 ? has_idx1 : has_idx2);
        const int64_t* idx_p = (l == 0) ? idx0_ptr : (l == 1 ? idx1_ptr : idx2_ptr);
        if (tid == 0) {
            const int anch_loc = has_idx ? (int)idx_p[(int64_t)b_idx * kl + k] : k;
            s_anch = off_l + anch_loc;
        }
    }

    union FusedSmem {
        struct {
            float efeat[4][104];
            float eh_sub[4][2][64];
            float eh[4][64];
            float joint[160];
            float bh[64];
            float vd[64];
        } v;
        struct {
            float sp[49][33];
            float base[24][33];
            float hchan[24][33];
            float rms[32];
            float g_bleed[32];
            float g_fg[32];
            float dc_eq[32];
            float m[49];
            float cross[208];
            float ch[64];
            float dc_cross[36];
            float rms_mean_sq;
        } s;
    };
    __shared__ FusedSmem sm;

    if (tid == 0) sm.v.joint[159] = 0.0f;
    __syncthreads();

    const int64_t dst_row = (int64_t)b_idx * HW_tot + s_anch;
    if (tid < 4) s_box[tid] = out_boxes[dst_row * 4 + tid];
    if (tid < 32) s_coef[tid] = __half2float(out_coefs[dst_row * 32 + tid]);
    __syncthreads();

    const __half* p_batch = pv_ptr + (int64_t)b_idx * Hp * Wp * 56;
    const float stride_f = (l == 0) ? 8.0f : (l == 1 ? 16.0f : 32.0f);

    // -------------------- STAGE A: 2-PASS VERNIER --------------------
    {
        const __half* v_batch = p_batch + 32 + l * 8;
        const __half* g_p = (l == 0) ? g0_ptr : (l == 1 ? g1_ptr : g2_ptr);
        const int64_t g_sb = (l == 0) ? g0_sb : (l == 1 ? g1_sb : g2_sb);
        const int64_t g_sc = (l == 0) ? g0_sc : (l == 1 ? g1_sc : g2_sc);
        const int64_t g_sh = (l == 0) ? g0_sh : (l == 1 ? g1_sh : g2_sh);
        const int64_t g_sw = (l == 0) ? g0_sw : (l == 1 ? g1_sw : g2_sw);
        const int Hl = (l == 0) ? H0 : (l == 1 ? H1 : H2);
        const int Wl = (l == 0) ? W0 : (l == 1 ? W1 : W2);
        const float inv_s = 1.0f / stride_f;

        const __half2* we0_l = we0_h2 + l * (100 * 32);
        const float*   be0_l = be0_f + l * 64;
        const __half*  we2_l = we2_h + l * (64 * 32);
        const float*   be2_l = be2_f + l * 32;
        const __half2* wb0_l = wb0_h2 + l * (160 * 32);
        const float*   bb0_l = bb0_f + l * 64;
        const __half2* wb2_l = wb2_h2 + l * (64 * 32);
        const float*   bb2_l = bb2_f + l * 64;
        const __half2* wvd_l = wvd_h2 + l * (64 * 32);
        const float*   bvd_l = bvd_f + l * 64;
        const __half2* wao_l = wao_h2 + l * (64 * 32);
        const float*   bao_l = bao_f + l * 64;

        const float coef_lane = s_coef[lane];
        const int vd_tot = 4 * v_bins;
        const int e = warp_id >> 1;
        const int sub = warp_id & 1;
        const int ni_start = sub ? 3 : 0;
        const int ni_end   = sub ? 5 : 3;

        for (int p = 0; p < v_passes; ++p) {
            const float x1 = s_box[0], y1 = s_box[1], x2 = s_box[2], y2 = s_box[3];
            const float bw = fmaxf(x2 - x1, 2.0f);
            const float bh = fmaxf(y2 - y1, 2.0f);
            const float pass_scale = (p == 0) ? 1.0f : ldexpf(1.0f, -p);
            const float sx = fminf(fmaxf(0.045f * bw, 2.5f), 9.0f) * pass_scale;
            const float sy = fminf(fmaxf(0.045f * bh, 2.5f), 9.0f) * pass_scale;

            for (int n_i = ni_start; n_i < ni_end; ++n_i) {
                const float nu_val = (float)(n_i - 2);
                float sp_t[3], vis_t[3];
                #pragma unroll
                for (int t_i = 0; t_i < 3; ++t_i) {
                    const float tau_val = 0.25f * (float)(t_i + 1);
                    float px, py;
                    if (e == 0)      { px = x1 - nu_val * sx; py = y1 + tau_val * bh; }
                    else if (e == 1) { px = x1 + tau_val * bw; py = y1 - nu_val * sy; }
                    else if (e == 2) { px = x2 + nu_val * sx; py = y1 + tau_val * bh; }
                    else             { px = x1 + tau_val * bw; py = y2 + nu_val * sy; }

                    const float u = fminf(fmaxf(px * scale_x - 0.5f, 0.0f), (float)(Wp - 1));
                    const float v = fminf(fmaxf(py * scale_y - 0.5f, 0.0f), (float)(Hp - 1));
                    const int ix0 = (int)floorf(u), iy0 = (int)floorf(v);
                    const int ix1 = min(ix0 + 1, Wp - 1), iy1 = min(iy0 + 1, Hp - 1);
                    const float wx = u - (float)ix0, wy = v - (float)iy0;
                    const float w00 = (1.0f - wx) * (1.0f - wy);
                    const float w01 = wx * (1.0f - wy);
                    const float w10 = (1.0f - wx) * wy;
                    const float w11 = wx * wy;
                    const int i00 = (iy0 * Wp + ix0) * 56;
                    const int i01 = (iy0 * Wp + ix1) * 56;
                    const int i10 = (iy1 * Wp + ix0) * 56;
                    const int i11 = (iy1 * Wp + ix1) * 56;

                    sp_t[t_i] =
                        w00 * __half2float(p_batch[i00 + lane]) +
                        w01 * __half2float(p_batch[i01 + lane]) +
                        w10 * __half2float(p_batch[i10 + lane]) +
                        w11 * __half2float(p_batch[i11 + lane]);

                    if (lane >= 2 && lane < 10) {
                        const int vc = lane - 2;
                        vis_t[t_i] =
                            w00 * __half2float(v_batch[i00 + vc]) +
                            w01 * __half2float(v_batch[i01 + vc]) +
                            w10 * __half2float(v_batch[i10 + vc]) +
                            w11 * __half2float(v_batch[i11 + vc]);
                    } else {
                        vis_t[t_i] = 0.0f;
                    }
                }

                float max_val = -1.0e30f, sum_val = 0.0f;
                #pragma unroll
                for (int t_i = 0; t_i < 3; ++t_i) {
                    const float m_logit = warp_sum(sp_t[t_i] * coef_lane);
                    float tap_d = vis_t[t_i];
                    if (lane == 0) tap_d = fast_sig(m_logit);
                    else if (lane == 1) tap_d = 2.0f * fast_sig(0.5f * m_logit) - 1.0f;
                    if (lane < 10) {
                        max_val = fmaxf(max_val, tap_d);
                        sum_val += tap_d;
                    }
                }
                if (lane < 10) {
                    sm.v.efeat[e][n_i * 20 + lane] = max_val;
                    sm.v.efeat[e][n_i * 20 + 10 + lane] = sum_val * (1.0f / 3.0f);
                }
            }

            if (tid >= 192 && tid < 252) {
                const int gi = tid - 192;
                const int tap = gi / 12;
                const int gc = gi - tap * 12;
                const float xc = 0.5f * (x1 + x2), yc = 0.5f * (y1 + y2);
                float px, py;
                if (tap == 0)      { px = xc; py = yc; }
                else if (tap == 1) { px = x1; py = yc; }
                else if (tap == 2) { px = xc; py = y1; }
                else if (tap == 3) { px = x2; py = yc; }
                else               { px = xc; py = y2; }

                const float u = fminf(fmaxf(px * inv_s - 0.5f, 0.0f), (float)(Wl - 1));
                const float v = fminf(fmaxf(py * inv_s - 0.5f, 0.0f), (float)(Hl - 1));
                const int ix0 = (int)floorf(u), iy0 = (int)floorf(v);
                const int ix1 = min(ix0 + 1, Wl - 1), iy1 = min(iy0 + 1, Hl - 1);
                const float wx = u - (float)ix0, wy = v - (float)iy0;
                const int64_t g_base = (int64_t)b_idx * g_sb + (int64_t)gc * g_sc;
                sm.v.joint[96 + gi] =
                    (1.0f - wx) * (1.0f - wy) * __half2float(g_p[g_base + iy0 * g_sh + ix0 * g_sw]) +
                    wx * (1.0f - wy)          * __half2float(g_p[g_base + iy0 * g_sh + ix1 * g_sw]) +
                    (1.0f - wx) * wy          * __half2float(g_p[g_base + iy1 * g_sh + ix0 * g_sw]) +
                    wx * wy                   * __half2float(g_p[g_base + iy1 * g_sh + ix1 * g_sw]);
            }
            if (tid == 252) {
                sm.v.joint[156] = logf(bw * inv_s);
                sm.v.joint[157] = logf(bh * inv_s);
                sm.v.joint[158] = (float)p;
            }
            __syncthreads();

            {
                const int c_s = sub ? 50 : 0;
                const int c_e = sub ? 100 : 50;
                float a0 = 0.0f, a1 = 0.0f;
                #pragma unroll 5
                for (int c = c_s; c < c_e; ++c) {
                    const float xv = sm.v.efeat[e][c];
                    const float2 wf = __half22float2(we0_l[c * 32 + lane]);
                    a0 += xv * wf.x;
                    a1 += xv * wf.y;
                }
                sm.v.eh_sub[e][sub][lane * 2 + 0] = a0;
                sm.v.eh_sub[e][sub][lane * 2 + 1] = a1;
            }
            __syncthreads();

            if (sub == 0) {
                const int c0 = lane * 2, c1 = c0 + 1;
                sm.v.eh[e][c0] = (c0 < H_e) ? fast_silu(be0_l[c0] + sm.v.eh_sub[e][0][c0] + sm.v.eh_sub[e][1][c0]) : 0.0f;
                sm.v.eh[e][c1] = (c1 < H_e) ? fast_silu(be0_l[c1] + sm.v.eh_sub[e][0][c1] + sm.v.eh_sub[e][1][c1]) : 0.0f;
                __syncwarp();
                if (lane < 24) {
                    float acc_e2 = be2_l[lane];
                    for (int h = 0; h < H_e; ++h) acc_e2 += sm.v.eh[e][h] * __half2float(we2_l[h * 32 + lane]);
                    sm.v.joint[e * 24 + lane] = fast_silu(acc_e2);
                }
            }
            __syncthreads();

            {
                const int c_s = warp_id * 20;
                const int c_e = min(c_s + 20, 159);
                float b0 = 0.0f, b1 = 0.0f;
                for (int c = c_s; c < c_e; ++c) {
                    const float jv = sm.v.joint[c];
                    const float2 wf = __half22float2(wb0_l[c * 32 + lane]);
                    b0 += jv * wf.x;
                    b1 += jv * wf.y;
                }
                s_red[warp_id][lane * 2 + 0] = b0;
                s_red[warp_id][lane * 2 + 1] = b1;
            }
            __syncthreads();

            if (tid < 64) {
                const float sum = bb0_l[tid] + s_red[0][tid] + s_red[1][tid] + s_red[2][tid] + s_red[3][tid]
                                             + s_red[4][tid] + s_red[5][tid] + s_red[6][tid] + s_red[7][tid];
                sm.v.bh[tid] = (tid < H_b) ? fast_silu(sum) : 0.0f;
            }
            __syncthreads();

            {
                const int h_chunk = (H_b + 7) >> 3;
                const int h_s = warp_id * h_chunk;
                const int h_e = min(h_s + h_chunk, H_b);
                float b0 = 0.0f, b1 = 0.0f;
                for (int h = h_s; h < h_e; ++h) {
                    const float hv = sm.v.bh[h];
                    const float2 wf = __half22float2(wb2_l[h * 32 + lane]);
                    b0 += hv * wf.x;
                    b1 += hv * wf.y;
                }
                s_red[warp_id][lane * 2 + 0] = b0;
                s_red[warp_id][lane * 2 + 1] = b1;
            }
            __syncthreads();

            if (tid < 64) {
                const float sum = bb2_l[tid] + s_red[0][tid] + s_red[1][tid] + s_red[2][tid] + s_red[3][tid]
                                             + s_red[4][tid] + s_red[5][tid] + s_red[6][tid] + s_red[7][tid];
                sm.v.bh[tid] = (tid < H_b) ? fast_silu(sum) : 0.0f;
            }
            __syncthreads();

            {
                const int h_chunk = (H_b + 7) >> 3;
                const int h_s = warp_id * h_chunk;
                const int h_e = min(h_s + h_chunk, H_b);
                float v0 = 0.0f, v1 = 0.0f;
                for (int h = h_s; h < h_e; ++h) {
                    const float hv = sm.v.bh[h];
                    const float2 wf = __half22float2(wvd_l[h * 32 + lane]);
                    v0 += hv * wf.x;
                    v1 += hv * wf.y;
                }
                s_red[warp_id][lane * 2 + 0] = v0;
                s_red[warp_id][lane * 2 + 1] = v1;
            }
            __syncthreads();

            if (tid < vd_tot) {
                sm.v.vd[tid] = bvd_l[tid] + s_red[0][tid] + s_red[1][tid] + s_red[2][tid] + s_red[3][tid]
                                          + s_red[4][tid] + s_red[5][tid] + s_red[6][tid] + s_red[7][tid];
            }
            __syncthreads();

            if (tid < 4) {
                const float* vrow = sm.v.vd + tid * v_bins;
                float vmax = -1.0e30f;
                for (int b_i = 0; b_i < v_bins; ++b_i) vmax = fmaxf(vmax, vrow[b_i]);
                float esum = 0.0f, enum_acc = 0.0f;
                for (int b_i = 0; b_i < v_bins; ++b_i) {
                    const float ex = expf(vrow[b_i] - vmax);
                    esum += ex;
                    enum_acc += ex * dfl_grid[b_i];
                }
                const float step_s = ((tid & 1) ? sy : sx) * ((tid < 2) ? -1.0f : 1.0f);
                s_box[tid] += (enum_acc / esum) * step_s;
            }
            __syncthreads();
        }

        {
            const int h_chunk = (H_b + 7) >> 3;
            const int h_s = warp_id * h_chunk;
            const int h_e = min(h_s + h_chunk, H_b);
            float a0 = 0.0f, a1 = 0.0f;
            for (int h = h_s; h < h_e; ++h) {
                const float hv = sm.v.bh[h];
                const float2 wf = __half22float2(wao_l[h * 32 + lane]);
                a0 += hv * wf.x;
                a1 += hv * wf.y;
            }
            s_red[warp_id][lane * 2 + 0] = a0;
            s_red[warp_id][lane * 2 + 1] = a1;
        }
        __syncthreads();

        if (tid < 4) out_boxes[dst_row * 4 + tid] = s_box[tid];
        if (tid < 33) {
            sm.v.vd[tid] = bao_l[tid] + s_red[0][tid] + s_red[1][tid] + s_red[2][tid] + s_red[3][tid]
                                      + s_red[4][tid] + s_red[5][tid] + s_red[6][tid] + s_red[7][tid];
        }
        __syncthreads();

        if (tid < 32) {
            s_coef[tid] = __half2float(__float2half_rn(coef_lane + sm.v.vd[1 + tid]));
        }
        if (tid == 0) s_dcls_v = sm.v.vd[0];
        __syncthreads();
    }

    // -------------------- STAGE B: 2-PASS SOLVER (PV56 HOT IN SM L1!) --------------------
    const float x1 = s_box[0], y1 = s_box[1];
    const float bw = fmaxf(s_box[2] - x1, 2.0f);
    const float bh = fmaxf(s_box[3] - y1, 2.0f);
    if (tid == 0) {
        sm.s.cross[192] = logf(bw / stride_f);
        sm.s.cross[193] = logf(bh / stride_f);
        sm.s.cross[194] = bw * inv_img_w;
        sm.s.cross[195] = bh * inv_img_h;
        sm.s.cross[196] = (l == 0) ? 1.0f : 0.0f;
        sm.s.cross[197] = (l == 1) ? 1.0f : 0.0f;
        sm.s.cross[198] = (l == 2) ? 1.0f : 0.0f;
        sm.s.cross[203] = 0.0f;
    }

    const float step_uv = (1.0f + 2.0f * pad_frac) * (1.0f / 6.0f);
    float w_mu_core = 0.0f, w_mu_ring = 0.0f, w_sum_sq = 0.0f;
    for (int t = warp_id; t < 49; t += 8) {
        const int row = t / 7, col = t - row * 7;
        const float px = x1 + (-pad_frac + (float)col * step_uv) * bw;
        const float py = y1 + (-pad_frac + (float)row * step_uv) * bh;
        const float u = fminf(fmaxf(px * scale_x - 0.5f, 0.0f), (float)(Wp - 1));
        const float v = fminf(fmaxf(py * scale_y - 0.5f, 0.0f), (float)(Hp - 1));
        const int ix0 = (int)floorf(u), iy0 = (int)floorf(v);
        const int ix1 = min(ix0 + 1, Wp - 1), iy1 = min(iy0 + 1, Hp - 1);
        const float wx = u - (float)ix0, wy = v - (float)iy0;

        const float sp_val =
            (1.0f - wx) * (1.0f - wy) * __half2float(__ldg(&p_batch[(iy0 * Wp + ix0) * 56 + lane])) +
            wx * (1.0f - wy)          * __half2float(__ldg(&p_batch[(iy0 * Wp + ix1) * 56 + lane])) +
            (1.0f - wx) * wy          * __half2float(__ldg(&p_batch[(iy1 * Wp + ix0) * 56 + lane])) +
            wx * wy                   * __half2float(__ldg(&p_batch[(iy1 * Wp + ix1) * 56 + lane]));

        sm.s.sp[t][lane] = sp_val;
        w_sum_sq += sp_val * sp_val;
        if (row == 0 || row == 6 || col == 0 || col == 6) w_mu_ring += sp_val * (1.0f / 24.0f);
        else w_mu_core += sp_val * (1.0f / 25.0f);
    }

    s_red[warp_id][lane] = w_mu_core;
    s_red[warp_id][lane + 32] = w_mu_ring;
    __syncthreads();
    if (tid < 32) {
        sm.s.cross[32 + tid] = s_red[0][tid] + s_red[1][tid] + s_red[2][tid] + s_red[3][tid]
                             + s_red[4][tid] + s_red[5][tid] + s_red[6][tid] + s_red[7][tid];
        sm.s.cross[64 + tid] = s_red[0][tid+32] + s_red[1][tid+32] + s_red[2][tid+32] + s_red[3][tid+32]
                             + s_red[4][tid+32] + s_red[5][tid+32] + s_red[6][tid+32] + s_red[7][tid+32];
    }
    __syncthreads();

    s_red[warp_id][lane] = w_sum_sq;
    __syncthreads();
    if (tid < 32) {
        const float sq = s_red[0][tid] + s_red[1][tid] + s_red[2][tid] + s_red[3][tid]
                       + s_red[4][tid] + s_red[5][tid] + s_red[6][tid] + s_red[7][tid];
        const float rv = sqrtf(sq * (1.0f / 49.0f) + 1.0e-6f);
        sm.s.rms[tid] = rv;
        const float msq = warp_sum(rv * rv) * (1.0f / 32.0f);
        if (tid == 0) sm.s.rms_mean_sq = msq;
    }
    __syncthreads();

    const int hc_chunk = (C_hid + 7) >> 3;
    const int hc_s = warp_id * hc_chunk;
    const int hc_e = min(hc_s + hc_chunk, C_hid);
    float bc0 = 0.0f, bc1 = 0.0f, bc2 = 0.0f;
    {
        #pragma unroll 7
        for (int t = 0; t < 49; ++t) {
            const float sv = sm.s.sp[t][lane];
            const float* wsp_row = w_sp_t + t * 32;
            if (hc_s + 0 < hc_e) bc0 += wsp_row[hc_s + 0] * sv;
            if (hc_s + 1 < hc_e) bc1 += wsp_row[hc_s + 1] * sv;
            if (hc_s + 2 < hc_e) bc2 += wsp_row[hc_s + 2] * sv;
        }
        const float rv = sm.s.rms[lane];
        if (hc_s + 0 < hc_e) bc0 += b0_ptr[hc_s + 0] + rv * w_rms_ptr[hc_s + 0];
        if (hc_s + 1 < hc_e) bc1 += b0_ptr[hc_s + 1] + rv * w_rms_ptr[hc_s + 1];
        if (hc_s + 2 < hc_e) bc2 += b0_ptr[hc_s + 2] + rv * w_rms_ptr[hc_s + 2];
    }

    for (int p = 0; p < s_passes; ++p) {
        const float c_lane = s_coef[lane];
        if (tid < 32) sm.s.cross[tid] = c_lane;

        float w_gb = 0.0f, w_gfg = 0.0f, w_rmean = 0.0f, w_cmean = 0.0f, w_rmax = -1.0e30f;
        for (int t = warp_id; t < 49; t += 8) {
            const float sv = sm.s.sp[t][lane];
            const float m_t = fast_sig(warp_sum(sv * c_lane));
            if (lane == 0) sm.s.m[t] = m_t;
            const int row = t / 7, col = t - row * 7;
            if (row == 0 || row == 6 || col == 0 || col == 6) {
                const float mw = m_t * (1.0f / 24.0f);
                w_gb += sv * mw; w_rmean += mw; w_rmax = fmaxf(w_rmax, m_t);
            } else {
                const float mw = m_t * (1.0f / 25.0f);
                w_gfg += sv * mw; w_cmean += mw;
            }
        }
        s_red[warp_id][lane] = w_gb;
        s_red[warp_id][lane + 32] = w_gfg;
        if (lane == 0) {
            s_mstat[0][warp_id] = w_rmean;
            s_mstat[1][warp_id] = w_cmean;
            s_mstat[2][warp_id] = w_rmax;
        }
        __syncthreads();

        float rm = 0.0f, cm = 0.0f, rmx = -1.0e30f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            rm += s_mstat[0][w]; cm += s_mstat[1][w]; rmx = fmaxf(rmx, s_mstat[2][w]);
        }
        if (tid == 0) {
            sm.s.cross[199] = cm; sm.s.cross[200] = rm; sm.s.cross[201] = rmx; sm.s.cross[202] = (float)p;
        }
        if (tid < 32) {
            const float gb = s_red[0][tid] + s_red[1][tid] + s_red[2][tid] + s_red[3][tid]
                           + s_red[4][tid] + s_red[5][tid] + s_red[6][tid] + s_red[7][tid];
            const float gfg = (s_red[0][tid+32] + s_red[1][tid+32] + s_red[2][tid+32] + s_red[3][tid+32]
                             + s_red[4][tid+32] + s_red[5][tid+32] + s_red[6][tid+32] + s_red[7][tid+32]) / fmaxf(cm, 1.0e-4f);
            sm.s.g_bleed[tid] = gb; sm.s.g_fg[tid] = gfg;
            sm.s.cross[96 + tid] = gb; sm.s.cross[128 + tid] = gfg;
        }

        {
            float hc0 = 0.0f, hc1 = 0.0f, hc2 = 0.0f;
            #pragma unroll 7
            for (int t = 0; t < 49; ++t) {
                const float smv = sm.s.sp[t][lane] * sm.s.m[t];
                const float* wspm_row = w_spm_t + t * 32;
                if (hc_s + 0 < hc_e) hc0 += wspm_row[hc_s + 0] * smv;
                if (hc_s + 1 < hc_e) hc1 += wspm_row[hc_s + 1] * smv;
                if (hc_s + 2 < hc_e) hc2 += wspm_row[hc_s + 2] * smv;
            }
            if (hc_s + 0 < hc_e) sm.s.hchan[hc_s + 0][lane] = bc0 + hc0 + c_lane * w_c_ptr[hc_s + 0];
            if (hc_s + 1 < hc_e) sm.s.hchan[hc_s + 1][lane] = bc1 + hc1 + c_lane * w_c_ptr[hc_s + 1];
            if (hc_s + 2 < hc_e) sm.s.hchan[hc_s + 2][lane] = bc2 + hc2 + c_lane * w_c_ptr[hc_s + 2];
        }
        __syncthreads();

        if (tid < 32) {
            float mean = 0.0f;
            for (int h = 0; h < C_hid; ++h) mean += sm.s.hchan[h][tid];
            mean /= (float)C_hid;
            float var = 0.0f;
            for (int h = 0; h < C_hid; ++h) { const float d = sm.s.hchan[h][tid] - mean; var += d * d; }
            const float rstd = rsqrtf(var / (float)C_hid + ln_eps);
            float dc_e = ct_b_ptr[0], ctx_v = ct_b_ptr[1];
            for (int h = 0; h < C_hid; ++h) {
                const float act = fast_silu(((sm.s.hchan[h][tid] - mean) * rstd) * ln_w_ptr[h] + ln_b_ptr[h]);
                dc_e += act * ct_w_ptr[h];
                ctx_v += act * ct_w_ptr[32 + h];
            }
            sm.s.dc_eq[tid] = dc_e;
            sm.s.cross[160 + tid] = ctx_v;
        }
        __syncthreads();

        {
            const int i_s = warp_id * 26;
            const int i_e = min(i_s + 26, 203);
            float cb0 = 0.0f, cb1 = 0.0f;
            for (int i = i_s; i < i_e; ++i) {
                const float xv = sm.s.cross[i];
                const float2 wf = __half22float2(w_cb0_h2[i * 32 + lane]);
                cb0 += xv * wf.x;
                cb1 += xv * wf.y;
            }
            s_red[warp_id][lane * 2 + 0] = cb0;
            s_red[warp_id][lane * 2 + 1] = cb1;
        }
        __syncthreads();

        if (tid < 32) {
            const float v0 = (tid < H_x) ? (b_cb0_f[tid] + s_red[0][tid] + s_red[1][tid] + s_red[2][tid] + s_red[3][tid] + s_red[4][tid] + s_red[5][tid] + s_red[6][tid] + s_red[7][tid]) : 0.0f;
            const float v1 = (tid + 32 < H_x) ? (b_cb0_f[tid+32] + s_red[0][tid+32] + s_red[1][tid+32] + s_red[2][tid+32] + s_red[3][tid+32] + s_red[4][tid+32] + s_red[5][tid+32] + s_red[6][tid+32] + s_red[7][tid+32]) : 0.0f;
            const float mx = warp_sum(v0 + v1) / (float)H_x;
            const float d0 = (tid < H_x) ? (v0 - mx) : 0.0f;
            const float d1 = (tid + 32 < H_x) ? (v1 - mx) : 0.0f;
            const float rx = rsqrtf(warp_sum(d0 * d0 + d1 * d1) / (float)H_x + cbln_eps);
            sm.s.ch[tid] = (tid < H_x) ? fast_silu(d0 * rx * cbln_w[tid] + cbln_b[tid]) : 0.0f;
            sm.s.ch[tid + 32] = (tid + 32 < H_x) ? fast_silu(d1 * rx * cbln_w[tid + 32] + cbln_b[tid + 32]) : 0.0f;
        }
        __syncthreads();

        {
            const int h_chunk = (H_x + 7) >> 3;
            const int h_s = warp_id * h_chunk;
            const int h_e = min(h_s + h_chunk, H_x);
            float cb0 = 0.0f, cb1 = 0.0f;
            for (int h = h_s; h < h_e; ++h) {
                const float hv = sm.s.ch[h];
                const float2 wf = __half22float2(w_cb3_h2[h * 32 + lane]);
                cb0 += hv * wf.x;
                cb1 += hv * wf.y;
            }
            s_red[warp_id][lane * 2 + 0] = cb0;
            s_red[warp_id][lane * 2 + 1] = cb1;
        }
        __syncthreads();

        if (tid < 64) {
            const float sum = b_cb3_f[tid] + s_red[0][tid] + s_red[1][tid] + s_red[2][tid] + s_red[3][tid]
                                           + s_red[4][tid] + s_red[5][tid] + s_red[6][tid] + s_red[7][tid];
            sm.s.ch[tid] = (tid < H_x) ? fast_silu(sum) : 0.0f;
        }
        __syncthreads();

        {
            const int h_chunk = (H_x + 7) >> 3;
            const int h_s = warp_id * h_chunk;
            const int h_e = min(h_s + h_chunk, H_x);
            float cc0 = 0.0f, cc1 = 0.0f;
            for (int h = h_s; h < h_e; ++h) {
                const float hv = sm.s.ch[h];
                const float2 wf = __half22float2(w_cc_cls_h2[h * 32 + lane]);
                cc0 += hv * wf.x;
                cc1 += hv * wf.y;
            }
            s_red[warp_id][lane * 2 + 0] = cc0;
            s_red[warp_id][lane * 2 + 1] = cc1;
        }
        __syncthreads();

        if (tid < 33) {
            sm.s.dc_cross[tid] = b_cc_cls_f[tid] + s_red[0][tid] + s_red[1][tid] + s_red[2][tid] + s_red[3][tid]
                                                 + s_red[4][tid] + s_red[5][tid] + s_red[6][tid] + s_red[7][tid];
        }
        __syncthreads();

        float w_rcurv = 0.0f;
        float d_hat_l = 0.0f, d_norm_v = 0.0f;
        if (has_gs) {
            const float gb = sm.s.g_bleed[lane];
            const float gfg = sm.s.g_fg[lane];
            const float proj_c = warp_sum(gb * gfg) / (warp_sum(gfg * gfg) + 1.0e-5f);
            const float dp = gb - proj_c * gfg;
            d_norm_v = sqrtf(warp_sum(dp * dp));
            d_hat_l = dp / (d_norm_v + 1.0e-6f);
            for (int t = warp_id; t < 49; t += 8) {
                const int row = t / 7, col = t - row * 7;
                if (row == 0 || row == 6 || col == 0 || col == 6) {
                    const float rp = warp_sum(d_hat_l * sm.s.sp[t][lane]);
                    w_rcurv += 0.25f * (rp * rp) * (1.0f / 24.0f);
                }
            }
            if (lane == 0) s_red[0][warp_id] = w_rcurv;
            __syncthreads();
        }

        if (tid < 32) {
            float dc = sm.s.dc_eq[tid] + sm.s.dc_cross[tid];
            if (has_gs) {
                const float rcurv = s_red[0][0] + s_red[0][1] + s_red[0][2] + s_red[0][3]
                                  + s_red[0][4] + s_red[0][5] + s_red[0][6] + s_red[0][7];
                const float lm_damp = 0.0625f * sm.s.rms_mean_sq + 1.0e-5f;
                dc -= gs_scale_ptr[p] * (d_norm_v / (rcurv + lm_damp)) * d_hat_l;
            }
            s_coef[tid] = c_lane + dc;
        }
        __syncthreads();
    }

    if (tid < 32) out_coefs[dst_row * 32 + tid] = __float2half_rn(s_coef[tid]);
    const float dv = s_dcls_v;
    const float dv_pos = fmaxf(dv, 0.0f), dv_neg = -fmaxf(-dv, 0.0f);
    const float ds = sm.s.dc_cross[32];
    const float ds_pos = fmaxf(ds, 0.0f), ds_neg = -fmaxf(-ds, 0.0f);
    if (out_logits != nullptr) {
        __half* cls_row = out_logits + dst_row * C_cls;
        float local_max = -1.0e30f;
        for (int c = tid; c < C_cls; c += 256) {
            const float c0 = __half2float(cls_row[c]);
            const float c1_f = v_sign_split ? (c0 + dv_neg + fast_sig(2.0f * (c0 + 2.2f)) * dv_pos) : (c0 + dv);
            const float c1 = __half2float(__float2half_rn(c1_f));
            const float c2_f = s_sign_split ? (c1 + ds_neg + fast_sig(2.0f * (c1 + 2.2f)) * ds_pos) : (c1 + ds);
            const __half c2_h = __float2half_rn(c2_f);
            cls_row[c] = c2_h;
            local_max = fmaxf(local_max, __half2float(c2_h));
        }
        if (cls_amax != nullptr) {
            const float wmax = warp_max(local_max);
            if (lane == 0) s_red[0][warp_id] = wmax;
            __syncthreads();
            if (tid < 8) {
                float m8 = s_red[0][tid];
                #pragma unroll
                for (int mask = 4; mask > 0; mask >>= 1) m8 = fmaxf(m8, __shfl_xor_sync(0xffu, m8, mask));
                if (tid == 0) cls_amax[dst_row] = __float2half_rn(m8);
            }
        }
    } else if (cls_amax != nullptr && tid == 0) {
        // Strict Monotonicity Theorem (g'_d(c) >= 1 > 0): max_c g_ds(g_dv(L_c)) == g_ds(g_dv(max_c L_c))!
        const float c0 = __half2float(cls_amax[dst_row]);
        const float c1_f = v_sign_split ? (c0 + dv_neg + fast_sig(2.0f * (c0 + 2.2f)) * dv_pos) : (c0 + dv);
        const float c1 = __half2float(__float2half_rn(c1_f));
        const float c2_f = s_sign_split ? (c1 + ds_neg + fast_sig(2.0f * (c1 + 2.2f)) * ds_pos) : (c1 + ds);
        cls_amax[dst_row] = __float2half_rn(c2_f);
    }
}

// ============================================================================
// 6. 128-BIT COALESCED 4-WAY MULTI-SCALE PROTO SUM KERNEL (160x160 + 80x80 + 40x40 + 20x20)
// ============================================================================
__global__ void __launch_bounds__(256, 4) sparrow_proto_4way_sum_u4_kernel(
    const __half* __restrict__ det_f,   // [B, H, W, C] NHWC (post-SiLU)
    const __half* __restrict__ p3_f,    // [B, H/2, W/2, C] NHWC (post-SiLU)
    const __half* __restrict__ p4_f,    // [B, H/4, W/4, C] NHWC (post-SiLU)
    const __half* __restrict__ p5_f,    // [B, H/8, W/8, C] NHWC (optional, may be nullptr)
    __half*       __restrict__ out_u,   // [B, H, W, C] NHWC
    int H, int W, int C, int tot_u4
) {
    const int idx = blockIdx.x * 256 + threadIdx.x;
    if (idx >= tot_u4) return;

    const int vec_per_px = C >> 3;
    const int pix_tot = idx / vec_per_px;
    const int c_off = (idx - pix_tot * vec_per_px) << 3;
    const int HW = H * W;
    const int b_idx = pix_tot / HW;
    const int rem = pix_tot - b_idx * HW;
    const int y = rem / W;
    const int x = rem - y * W;

    const int W1 = W >> 1, H1 = H >> 1;
    const int W2 = W >> 2, H2 = H >> 2;
    const int W3 = W >> 3, H3 = H >> 3;

    const uint4 v0 = *reinterpret_cast<const uint4*>(det_f + (int64_t)pix_tot * C + c_off);
    const uint4 v1 = *reinterpret_cast<const uint4*>(p3_f + (((int64_t)b_idx * H1 + (y >> 1)) * W1 + (x >> 1)) * C + c_off);
    const uint4 v2 = *reinterpret_cast<const uint4*>(p4_f + (((int64_t)b_idx * H2 + (y >> 2)) * W2 + (x >> 2)) * C + c_off);
    const uint4 v3 = (p5_f != nullptr)
        ? *reinterpret_cast<const uint4*>(p5_f + (((int64_t)b_idx * H3 + (y >> 3)) * W3 + (x >> 3)) * C + c_off)
        : make_uint4(0, 0, 0, 0);

    const __half2* h0 = reinterpret_cast<const __half2*>(&v0);
    const __half2* h1 = reinterpret_cast<const __half2*>(&v1);
    const __half2* h2 = reinterpret_cast<const __half2*>(&v2);
    const __half2* h3 = reinterpret_cast<const __half2*>(&v3);

    uint4 out4;
    __half2* ho = reinterpret_cast<__half2*>(&out4);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 f0 = __half22float2(h0[j]);
        const float2 f1 = __half22float2(h1[j]);
        const float2 f2 = __half22float2(h2[j]);
        float2 p4_s = f2;
        if (p5_f != nullptr) {
            const float2 f3 = __half22float2(h3[j]);
            p4_s = __half22float2(__floats2half2_rn(f2.x + f3.x, f2.y + f3.y));
        }
        const float2 c3_s = __half22float2(__floats2half2_rn(f1.x + p4_s.x, f1.y + p4_s.y));
        ho[j] = __floats2half2_rn(f0.x + c3_s.x, f0.y + c3_s.y);
    }
    *reinterpret_cast<uint4*>(out_u + (int64_t)pix_tot * C + c_off) = out4;
}

__global__ void __launch_bounds__(256, 4) sparrow_proto_4way_sum_h2_kernel(
    const __half* __restrict__ det_f,
    const __half* __restrict__ p3_f,
    const __half* __restrict__ p4_f,
    const __half* __restrict__ p5_f,
    __half*       __restrict__ out_u,
    int H, int W, int C, int tot_h2
) {
    const int idx = blockIdx.x * 256 + threadIdx.x;
    if (idx >= tot_h2) return;
    const int h2_per_px = C >> 1;
    const int pix_tot = idx / h2_per_px;
    const int c_off = (idx - pix_tot * h2_per_px) << 1;
    const int HW = H * W;
    const int b_idx = pix_tot / HW;
    const int rem = pix_tot - b_idx * HW;
    const int y = rem / W, x = rem - y * W;
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(det_f + (int64_t)pix_tot * C + c_off));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(p3_f + (((int64_t)b_idx * (H >> 1) + (y >> 1)) * (W >> 1) + (x >> 1)) * C + c_off));
    const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(p4_f + (((int64_t)b_idx * (H >> 2) + (y >> 2)) * (W >> 2) + (x >> 2)) * C + c_off));
    float2 p4_s = f2;
    if (p5_f != nullptr) {
        const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(p5_f + (((int64_t)b_idx * (H >> 3) + (y >> 3)) * (W >> 3) + (x >> 3)) * C + c_off));
        p4_s = __half22float2(__floats2half2_rn(f2.x + f3.x, f2.y + f3.y));
    }
    const float2 c3_s = __half22float2(__floats2half2_rn(f1.x + p4_s.x, f1.y + p4_s.y));
    *reinterpret_cast<__half2*>(out_u + (int64_t)pix_tot * C + c_off) =
        __floats2half2_rn(f0.x + c3_s.x, f0.y + c3_s.y);
}

// ============================================================================
// 7. PARALLEL-BITMASK TOP-128 NMS (< 3us) + 1-WAVE SMEM TC MASK DECODE (~4us)
// ============================================================================
__device__ __forceinline__ uint16_t fp16_to_monotone_u16_turbo(__half h) {
    const uint16_t u = *reinterpret_cast<const uint16_t*>(&h);
    if ((u & 0x7fffu) > 0x7c00u) return 0u;
    return (u & 0x8000u) ? (uint16_t)(~u) : (uint16_t)(u ^ 0x8000u);
}

// Keep the lowest anchor indices when the cutoff splits a group of equal
// FP16 scores, as in _bit_topk_3lvl_kernel. Each of 256 threads holds two
// consecutive anchors. A negative budget accepts the whole tie without a scan.
// All threads enter together. The histogram is free to reuse at this point.
__device__ __forceinline__ void take_cutoff_ties(
    bool& first, bool& second, int& remaining, int* warp_counts
) {
    if (remaining < 0) return;
    if (remaining == 0) {
        first = second = false;
        return;
    }
    if (!__syncthreads_or(first || second)) return;

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const uint32_t m0 = __ballot_sync(0xffffffffu, first);
    const uint32_t m1 = __ballot_sync(0xffffffffu, second);
    if (lane == 0) warp_counts[warp] = __popc(m0) + __popc(m1);
    __syncthreads();

    const uint32_t lower = (1u << lane) - 1u;
    int rank = __popc(m0 & lower) + __popc(m1 & lower);
    int total = 0;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        const int count = warp_counts[w];
        if (w < warp) rank += count;
        total += count;
    }
    second = second && (rank + int(first) < remaining);
    first = first && (rank < remaining);
    remaining = max(0, remaining - total);
    // The next nonempty iteration synchronizes before rewriting warp_counts.
}

__global__ void __launch_bounds__(256, 1) sparrow_fast_nms128_kernel(
    const __half*  __restrict__ cls_amax,    // [B, 8400]
    const uint8_t* __restrict__ cls_argmax,  // [B, 8400] (optional L1-hot argmax!)
    const float*   __restrict__ out_boxes,   // [B, 8400, 4]
    const __half*  __restrict__ out_logits,  // [B, 8400, C_cls] (may be nullptr if cls_argmax != nullptr!)
    const __half*  __restrict__ out_coefs,   // [B, 8400, 32]
    float*         __restrict__ det_out,     // [B, 32, 6] (x1, y1, x2, y2, score, label)
    __half*        __restrict__ coef_sel,    // [B, 32, 32]
    int HW_tot, int C_cls, float logit_thr, float iou_thr
) {
    const int b_idx = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    __shared__ int      s_hist[256];
    __shared__ int      s_tot_cnt;
    __shared__ uint32_t s_hi_target;
    __shared__ int      s_rem_k;
    __shared__ uint16_t s_thresh_key;
    __shared__ int      s_gt_cnt;
    __shared__ int      s_need_eq;
    __shared__ float    s_cand_val[384];
    __shared__ int      s_cand_idx[384];
    __shared__ float    s_top_val[384];
    __shared__ int      s_top_idx[384];
    __shared__ int      s_top_lbl[384];
    __shared__ float    s_top_box[384][4];
    __shared__ unsigned long long s_sup[384][6];
    __shared__ int      s_out_idx[32];
    __shared__ int      s_out_cnt;

    const __half* amax_b = cls_amax + (int64_t)b_idx * HW_tot;
    const uint16_t min_key = fp16_to_monotone_u16_turbo(__float2half_rn(logit_thr));

    s_hist[tid] = 0;
    if (tid == 0) {
        s_tot_cnt = 0;
        s_gt_cnt = 0;
        s_out_cnt = 0;
    }
    __syncthreads();

    // 1. Single-pass vectorized __half2 scan: collects directly when <= 384 foreground anchors!
    const int hw_h2 = HW_tot >> 1;
    const __half2* amax_h2 = reinterpret_cast<const __half2*>(amax_b);
    for (int i2 = tid; i2 < hw_h2; i2 += 256) {
        const __half2 h2 = amax_h2[i2];
        const __half h_lo = __low2half(h2);
        const __half h_hi = __high2half(h2);
        const uint16_t k0 = fp16_to_monotone_u16_turbo(h_lo);
        const uint16_t k1 = fp16_to_monotone_u16_turbo(h_hi);
        if (k0 >= min_key) {
            const int pos = atomicAdd(&s_tot_cnt, 1);
            if (pos < 384) {
                s_cand_val[pos] = __half2float(h_lo);
                s_cand_idx[pos] = i2 * 2;
            }
            atomicAdd(&s_hist[k0 >> 8], 1);
        }
        if (k1 >= min_key) {
            const int pos = atomicAdd(&s_tot_cnt, 1);
            if (pos < 384) {
                s_cand_val[pos] = __half2float(h_hi);
                s_cand_idx[pos] = i2 * 2 + 1;
            }
            atomicAdd(&s_hist[k1 >> 8], 1);
        }
    }
    __syncthreads();

    int n_top = s_tot_cnt;
    if (n_top > 384) {
        if (tid == 0) {
            int acc = 0;
            uint32_t hi_t = 0u;
            for (int b = 255; b >= 0; --b) {
                const int c = s_hist[b];
                if (acc + c >= 384) { hi_t = (uint32_t)b; break; }
                acc += c;
            }
            s_hi_target = hi_t;
            s_rem_k = 384 - acc;
        }
        __syncthreads();

        const uint32_t hi_t = s_hi_target;
        s_hist[tid] = 0;
        __syncthreads();
        for (int i = tid; i < HW_tot; i += 256) {
            const uint16_t key = fp16_to_monotone_u16_turbo(amax_b[i]);
            if (key >= min_key && (uint32_t)(key >> 8) == hi_t) {
                atomicAdd(&s_hist[key & 0xffu], 1);
            }
        }
        __syncthreads();

        if (tid == 0) {
            int acc = 0;
            const int need = s_rem_k;
            uint32_t lo_t = 0u;
            for (int b = 255; b >= 0; --b) {
                const int c = s_hist[b];
                if (acc + c >= need) {
                    lo_t = (uint32_t)b;
                    s_need_eq = acc + c == need ? -1 : need - acc;
                    break;
                }
                acc += c;
            }
            s_thresh_key = (uint16_t)((hi_t << 8) | lo_t);
        }
        __syncthreads();

        const uint16_t t_key = s_thresh_key;
        int remaining = s_need_eq;
        for (int base = 0; base < HW_tot; base += 512) {
            const int i = base + 2 * tid;
            const uint16_t k0 = i < HW_tot ? fp16_to_monotone_u16_turbo(amax_b[i]) : 0u;
            const uint16_t k1 = i + 1 < HW_tot ? fp16_to_monotone_u16_turbo(amax_b[i + 1]) : 0u;
            bool eq0 = i < HW_tot && k0 == t_key;
            bool eq1 = i + 1 < HW_tot && k1 == t_key;
            take_cutoff_ties(eq0, eq1, remaining, s_hist);
            if (k0 > t_key || eq0) {
                const int pos = atomicAdd(&s_gt_cnt, 1);
                s_cand_val[pos] = __half2float(amax_b[i]);
                s_cand_idx[pos] = i;
            }
            if (k1 > t_key || eq1) {
                const int pos = atomicAdd(&s_gt_cnt, 1);
                s_cand_val[pos] = __half2float(amax_b[i + 1]);
                s_cand_idx[pos] = i + 1;
            }
        }
        __syncthreads();
        n_top = 384;
    }

    // 2. Parallel descending rank sort of n_top <= 384
    for (int r = tid; r < 384; r += 256) {
        #pragma unroll
        for (int w = 0; w < 6; ++w) s_sup[r][w] = 0ull;
    }
    for (int idx = tid; idx < n_top; idx += 256) {
        const float my_v = s_cand_val[idx];
        const int my_anch = s_cand_idx[idx];
        int rank = 0;
        for (int j = 0; j < n_top; ++j) {
            const float jv = s_cand_val[j];
            const int j_anch = s_cand_idx[j];
            if (jv > my_v || (jv == my_v && j_anch < my_anch)) ++rank;
        }
        s_top_val[rank] = my_v;
        s_top_idx[rank] = my_anch;
        if (cls_argmax != nullptr) {
            s_top_lbl[rank] = (int)cls_argmax[(int64_t)b_idx * HW_tot + my_anch];
        }
        const float* bp = out_boxes + ((int64_t)b_idx * HW_tot + my_anch) * 4;
        s_top_box[rank][0] = bp[0];
        s_top_box[rank][1] = bp[1];
        s_top_box[rank][2] = bp[2];
        s_top_box[rank][3] = bp[3];
    }
    __syncthreads();

    // 3. Only scan out_logits if cls_argmax was not pre-recorded (skipped 100% in v6.4!)
    if (cls_argmax == nullptr && out_logits != nullptr) {
        const bool cls_even = ((C_cls & 1) == 0);
        const int cls_h2 = C_cls >> 1;
        for (int r = warp_id; r < n_top; r += 8) {
            const int anch = s_top_idx[r];
            const __half* cls_row = out_logits + ((int64_t)b_idx * HW_tot + anch) * C_cls;
            float best_v = -1.0e30f;
            int best_c = 0;
            if (cls_even) {
                const __half2* row_h2 = reinterpret_cast<const __half2*>(cls_row);
                for (int c2 = lane; c2 < cls_h2; c2 += 32) {
                    const float2 fv = __half22float2(row_h2[c2]);
                    if (fv.x > best_v) { best_v = fv.x; best_c = c2 * 2; }
                    if (fv.y > best_v) { best_v = fv.y; best_c = c2 * 2 + 1; }
                }
            } else {
                for (int c = lane; c < C_cls; c += 32) {
                    const float cv = __half2float(cls_row[c]);
                    if (cv > best_v) { best_v = cv; best_c = c; }
                }
            }
            #pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, best_v, mask);
                const int oc = __shfl_xor_sync(0xffffffffu, best_c, mask);
                if (ov > best_v || (ov == best_v && oc < best_c)) {
                    best_v = ov;
                    best_c = oc;
                }
            }
            if (lane == 0) {
                s_top_val[r] = best_v;
                s_top_lbl[r] = best_c;
            }
        }
        __syncthreads();
    }

    // 4. All 256 threads compute pairwise class-aware IoUs in parallel (0 divisions!)
    if (n_top > 1) {
        const int n_even = (n_top + 1) & ~1;
        const int tot_slots = (n_even >> 1) * n_even;
        for (int slot = tid; slot < tot_slots; slot += 256) {
            int i = slot / n_even;
            int j = slot - i * n_even;
            if (j <= i) {
                i = n_even - 1 - i;
                j = n_even - 1 - j;
            }
            if (i < j && j < n_top && s_top_lbl[i] == s_top_lbl[j]) {
                const float ix1 = s_top_box[i][0], iy1 = s_top_box[i][1];
                const float ix2 = s_top_box[i][2], iy2 = s_top_box[i][3];
                const float jx1 = s_top_box[j][0], jy1 = s_top_box[j][1];
                const float jx2 = s_top_box[j][2], jy2 = s_top_box[j][3];
                const float inter = fmaxf(fminf(ix2, jx2) - fmaxf(ix1, jx1), 0.0f)
                                  * fmaxf(fminf(iy2, jy2) - fmaxf(iy1, jy1), 0.0f);
                if (inter > 0.0f) {
                    const float area_i = fmaxf(ix2 - ix1, 0.0f) * fmaxf(iy2 - iy1, 0.0f);
                    const float area_j = fmaxf(jx2 - jx1, 0.0f) * fmaxf(jy2 - jy1, 0.0f);
                    if (inter > iou_thr * (area_i + area_j - inter + 1.0e-6f)) {
                        atomicOr(&s_sup[i][j >> 6], 1ull << (j & 63));
                    }
                }
            }
        }
    }
    __syncthreads();

    // 5. Exact sequential greedy NMS in register bitwise-OR instructions (~0.08us!)
    if (tid == 0) {
        unsigned long long dead[6] = {0ull, 0ull, 0ull, 0ull, 0ull, 0ull};
        int out_k = 0;
        for (int i = 0; i < n_top && out_k < 32; ++i) {
            if ((dead[i >> 6] >> (i & 63)) & 1ull) continue;
            s_out_idx[out_k++] = i;
            #pragma unroll
            for (int w = 0; w < 6; ++w) dead[w] |= s_sup[i][w];
        }
        s_out_cnt = out_k;
    }
    __syncthreads();

    const int n_kept = s_out_cnt;
    for (int k = warp_id; k < 32; k += 8) {
        float* d_row = det_out + ((int64_t)b_idx * 32 + k) * 6;
        __half* c_row = coef_sel + ((int64_t)b_idx * 32 + k) * 32;
        if (k < n_kept) {
            const int r = s_out_idx[k];
            const int anch = s_top_idx[r];
            if (lane < 4) d_row[lane] = s_top_box[r][lane];
            if (lane == 4) d_row[4] = fast_sig(s_top_val[r]);
            if (lane == 5) d_row[5] = (float)s_top_lbl[r];
            c_row[lane] = out_coefs[((int64_t)b_idx * HW_tot + anch) * 32 + lane];
        } else {
            if (lane < 6) d_row[lane] = 0.0f;
            c_row[lane] = __float2half(0.0f);
        }
    }
}

// High-Occupancy (6 CTAs/SM) SMEM Tensor-Core Mask Decode: 400 CTAs x 64 pixels/CTA, uint64 stores!
__global__ void __launch_bounds__(128, 6) sparrow_decode_masks_tc128_kernel(
    const __half* __restrict__ coef_sel,    // [B, 32, 32]
    const __half* __restrict__ pv_ptr,      // [B, 25600, pv_stride] NHWC
    const float*  __restrict__ det_out,     // [B, 32, 6]
    uint8_t*      __restrict__ masks_out,   // [B, 32, 25600]
    int pv_stride,
    float logit_mask_thr
) {
    const int px_tile = blockIdx.x;  // 0..399 (64 pixels/CTA!)
    const int b_idx = blockIdx.y;
    const int tid = threadIdx.x;     // 0..127
    const int warp_id = tid >> 5;    // 0..3

    __shared__ __half s_cf[32][40];
    __shared__ __half s_pv[64][40];
    __shared__ float  s_out[32][68];
    __shared__ int    s_n_kept;

    if (tid < 32) {
        const bool valid = det_out[((int64_t)b_idx * 32 + tid) * 6 + 4] > 0.0f;
        const uint32_t mask = __ballot_sync(0xffffffffu, valid);
        if (tid == 0) s_n_kept = __popc(mask);
    }

    {
        const int r = tid >> 2;
        const int c8 = (tid & 3) << 3;
        *reinterpret_cast<uint4*>(&s_cf[r][c8]) =
            *reinterpret_cast<const uint4*>(coef_sel + ((int64_t)b_idx * 32 + r) * 32 + c8);
    }
    __syncthreads();

    const int n_kept = s_n_kept;
    if (n_kept == 0) {
        for (int idx = tid; idx < 32 * 8; idx += 128) {
            const int m = idx >> 3;
            const int p8 = (idx & 7) << 3;
            *reinterpret_cast<uint64_t*>(masks_out + ((int64_t)b_idx * 32 + m) * 25600 + px_tile * 64 + p8) = 0ull;
        }
        return;
    }

    const __half* p_base = pv_ptr + ((int64_t)b_idx * 25600 + px_tile * 64) * pv_stride;
    #pragma unroll
    for (int step = 0; step < 2; ++step) {
        const int u_idx = step * 128 + tid;
        const int px = u_idx >> 2;
        const int c8 = (u_idx & 3) << 3;
        *reinterpret_cast<uint4*>(&s_pv[px][c8]) =
            *reinterpret_cast<const uint4*>(p_base + px * pv_stride + c8);
    }
    __syncthreads();

    const int wm = (warp_id >> 1) * 16;
    const int pn = (warp_id & 1) * 32;
    if (wm < n_kept) {
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc0, acc1;
        wmma::fill_fragment(acc0, 0.0f);
        wmma::fill_fragment(acc1, 0.0f);
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> af;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> bf0, bf1;
            wmma::load_matrix_sync(af, &s_cf[wm][ks * 16], 40);
            wmma::load_matrix_sync(bf0, &s_pv[pn][ks * 16], 40);
            wmma::load_matrix_sync(bf1, &s_pv[pn + 16][ks * 16], 40);
            wmma::mma_sync(acc0, af, bf0, acc0);
            wmma::mma_sync(acc1, af, bf1, acc1);
        }
        wmma::store_matrix_sync(&s_out[wm][pn], acc0, 68, wmma::mem_row_major);
        wmma::store_matrix_sync(&s_out[wm][pn + 16], acc1, 68, wmma::mem_row_major);
    }
    __syncthreads();

    for (int idx = tid; idx < 32 * 8; idx += 128) {
        const int m = idx >> 3;
        const int p8 = (idx & 7) << 3;
        uint64_t packed = 0ull;
        if (m < n_kept) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint64_t bit = (s_out[m][p8 + j] > logit_mask_thr) ? 1ull : 0ull;
                packed |= (bit << (j * 8));
            }
        }
        *reinterpret_cast<uint64_t*>(masks_out + ((int64_t)b_idx * 32 + m) * 25600 + px_tile * 64 + p8) = packed;
    }
}

// ============================================================================
// 8. SMEM-CACHED + PARALLEL-WARP-SCAN 3-LVL TOP-K COMPACTOR
//    + ZERO-SPILL 4-WARP/BOX VERNIER+SOLVER
// ============================================================================
__device__ __forceinline__ int warp_atomic_alloc(int* s_cnt, bool pred) {
    const uint32_t m = __ballot_sync(0xffffffffu, pred);
    if (m == 0u) return -1;
    const int lane = threadIdx.x & 31;
    const int leader = __ffs(m) - 1;
    int base = 0;
    if (lane == leader) {
        base = atomicAdd(s_cnt, __popc(m));
    }
    base = __shfl_sync(0xffffffffu, base, leader);
    return pred ? (base + __popc(m & ((1u << lane) - 1u))) : -1;
}

__device__ __forceinline__ void warp0_find_desc_thresh256(
    const int s_hist[4][256], int target_k, uint32_t* out_bin, int* out_rem
) {
    const int lane = threadIdx.x;  // called with threadIdx.x < 32
    int loc[8];
    int lsum = 0;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int b = 255 - (lane * 8 + j);
        const int c = s_hist[0][b] + s_hist[1][b] + s_hist[2][b] + s_hist[3][b];
        loc[j] = c;
        lsum += c;
    }
    int pref = lsum;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int n = __shfl_up_sync(0xffffffffu, pref, off);
        if (lane >= off) pref += n;
    }
    const int prev = pref - lsum;
    if (prev < target_k && pref >= target_k) {
        int acc = prev;
        uint32_t chosen = 0u;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (acc + loc[j] >= target_k) {
                chosen = (uint32_t)(255 - (lane * 8 + j));
                break;
            }
            acc += loc[j];
        }
        *out_bin = chosen;
        if (out_rem != nullptr) *out_rem = target_k - acc;
    }
}

__global__ void __launch_bounds__(256, 4) sparrow_topk_compact_3lvl_i32_kernel(
    const __half* __restrict__ cls_amax,   // [B, HW_tot]
    int32_t*      __restrict__ out_idx,    // [B, K_tot + 1]: [0]=act_cnt, [1..act_cnt]=active, [act_cnt+1..K_tot]=demoted
    int HW_tot, int N0, int N1, int N2,
    int K0, int K1, int K2, float min_logit_gate
) {
    const int b_idx = blockIdx.x;
    const int tid = threadIdx.x;
    const int h_bank = tid >> 6;  // 0..3 (2 warps per histogram bank -> 4x less atomic contention)
    const int K_tot = K0 + K1 + K2;

    __shared__ alignas(4) uint16_t s_keys[6400];
    __shared__ int      s_hist[4][256];
    __shared__ int      s_act_cnt;
    __shared__ int      s_dem_cnt;
    __shared__ uint32_t s_hi_t;
    __shared__ int      s_rem_k;
    __shared__ uint32_t s_lo_t;
    __shared__ int      s_need_eq;

    const uint16_t gate_key = (min_logit_gate > -50.0f)
        ? fp16_to_monotone_u16_turbo(__float2half_rn(min_logit_gate))
        : 0u;

    int32_t* dst = out_idx + (int64_t)b_idx * (K_tot + 1);
    if (tid == 0) {
        s_act_cnt = 0;
        s_dem_cnt = 0;
    }
    __syncthreads();

    const int Ns[3]   = {N0, N1, N2};
    const int Ks[3]   = {K0, K1, K2};
    const int Offs[3] = {0,  N0, N0 + N1};

    for (int lvl = 0; lvl < 3; ++lvl) {
        const int N = Ns[lvl];
        const int K = Ks[lvl];
        const int in_off = Offs[lvl];
        if (K <= 0) continue;

        const __half* amax = cls_amax + (int64_t)b_idx * HW_tot + in_off;
        const int n_h2 = N >> 1;
        const __half2* amax_h2 = reinterpret_cast<const __half2*>(amax);
        uint32_t* s_keys_u32 = reinterpret_cast<uint32_t*>(s_keys);

        if (K >= N) {
            for (int i2_base = 0; i2_base < n_h2; i2_base += 256) {
                const int i2 = i2_base + tid;
                const bool valid = (i2 < n_h2);
                uint16_t k0 = 0u, k1 = 0u;
                if (valid) {
                    const __half2 h2 = __ldg(&amax_h2[i2]);
                    k0 = fp16_to_monotone_u16_turbo(__low2half(h2));
                    k1 = fp16_to_monotone_u16_turbo(__high2half(h2));
                }
                const int a0 = warp_atomic_alloc(&s_act_cnt, valid && (k0 >= gate_key));
                if (a0 >= 0) dst[1 + a0] = in_off + i2 * 2;
                const int d0 = warp_atomic_alloc(&s_dem_cnt, valid && (k0 < gate_key));
                if (d0 >= 0) dst[K_tot - d0] = in_off + i2 * 2;

                const int a1 = warp_atomic_alloc(&s_act_cnt, valid && (k1 >= gate_key));
                if (a1 >= 0) dst[1 + a1] = in_off + i2 * 2 + 1;
                const int d1 = warp_atomic_alloc(&s_dem_cnt, valid && (k1 < gate_key));
                if (d1 >= 0) dst[K_tot - d1] = in_off + i2 * 2 + 1;
            }
            __syncthreads();
            continue;
        }

        #pragma unroll
        for (int b = 0; b < 4; ++b) s_hist[b][tid] = 0;
        __syncthreads();

        const bool use_smem_keys = (N <= 6400);
        if (use_smem_keys) {
            for (int i2 = tid; i2 < n_h2; i2 += 256) {
                const __half2 h2 = __ldg(&amax_h2[i2]);
                const uint16_t k0 = fp16_to_monotone_u16_turbo(__low2half(h2));
                const uint16_t k1 = fp16_to_monotone_u16_turbo(__high2half(h2));
                s_keys_u32[i2] = (uint32_t)k0 | ((uint32_t)k1 << 16);
                atomicAdd(&s_hist[h_bank][k0 >> 8], 1);
                atomicAdd(&s_hist[h_bank][k1 >> 8], 1);
            }
        } else {
            for (int i2 = tid; i2 < n_h2; i2 += 256) {
                const __half2 h2 = __ldg(&amax_h2[i2]);
                const uint16_t k0 = fp16_to_monotone_u16_turbo(__low2half(h2));
                const uint16_t k1 = fp16_to_monotone_u16_turbo(__high2half(h2));
                atomicAdd(&s_hist[h_bank][k0 >> 8], 1);
                atomicAdd(&s_hist[h_bank][k1 >> 8], 1);
            }
        }
        __syncthreads();

        if (tid < 32) {
            warp0_find_desc_thresh256(s_hist, K, &s_hi_t, &s_rem_k);
        }
        __syncthreads();

        const uint32_t hi_t = s_hi_t;
        #pragma unroll
        for (int b = 0; b < 4; ++b) s_hist[b][tid] = 0;
        __syncthreads();

        if (use_smem_keys) {
            for (int i2 = tid; i2 < n_h2; i2 += 256) {
                const uint32_t kp = s_keys_u32[i2];
                const uint16_t k0 = (uint16_t)(kp & 0xffffu);
                const uint16_t k1 = (uint16_t)(kp >> 16);
                if ((uint32_t)(k0 >> 8) == hi_t) atomicAdd(&s_hist[h_bank][k0 & 0xffu], 1);
                if ((uint32_t)(k1 >> 8) == hi_t) atomicAdd(&s_hist[h_bank][k1 & 0xffu], 1);
            }
        } else {
            for (int i2 = tid; i2 < n_h2; i2 += 256) {
                const __half2 h2 = __ldg(&amax_h2[i2]);
                const uint16_t k0 = fp16_to_monotone_u16_turbo(__low2half(h2));
                const uint16_t k1 = fp16_to_monotone_u16_turbo(__high2half(h2));
                if ((uint32_t)(k0 >> 8) == hi_t) atomicAdd(&s_hist[h_bank][k0 & 0xffu], 1);
                if ((uint32_t)(k1 >> 8) == hi_t) atomicAdd(&s_hist[h_bank][k1 & 0xffu], 1);
            }
        }
        __syncthreads();

        if (tid < 32) {
            warp0_find_desc_thresh256(s_hist, s_rem_k, &s_lo_t, &s_need_eq);
        }
        __syncthreads();

        const int eq_count = s_hist[0][s_lo_t] + s_hist[1][s_lo_t] + s_hist[2][s_lo_t] + s_hist[3][s_lo_t];
        int remaining = s_need_eq == eq_count ? -1 : s_need_eq;
        const uint16_t t_key = (uint16_t)((hi_t << 8) | s_lo_t);
        for (int i2_base = 0; i2_base < n_h2; i2_base += 256) {
            const int i2 = i2_base + tid;
            const bool valid = (i2 < n_h2);
            uint16_t k0 = 0u, k1 = 0u;
            if (valid) {
                if (use_smem_keys) {
                    const uint32_t kp = s_keys_u32[i2];
                    k0 = (uint16_t)(kp & 0xffffu);
                    k1 = (uint16_t)(kp >> 16);
                } else {
                    const __half2 h2 = __ldg(&amax_h2[i2]);
                    k0 = fp16_to_monotone_u16_turbo(__low2half(h2));
                    k1 = fp16_to_monotone_u16_turbo(__high2half(h2));
                }
            }
            bool eq0 = valid && (k0 == t_key);
            bool eq1 = valid && (k1 == t_key);
            take_cutoff_ties(eq0, eq1, remaining, s_hist[0]);
            const bool take0 = (k0 > t_key) || eq0;
            const bool take1 = (k1 > t_key) || eq1;
            // Atomic allocation only determines the work queue order. It no
            // longer determines which anchors receive refinement.
            const int a0 = warp_atomic_alloc(&s_act_cnt, take0 && (k0 >= gate_key));
            if (a0 >= 0) dst[1 + a0] = in_off + i2 * 2;
            const int d0 = warp_atomic_alloc(&s_dem_cnt, take0 && (k0 < gate_key));
            if (d0 >= 0) dst[K_tot - d0] = in_off + i2 * 2;
            const int a1 = warp_atomic_alloc(&s_act_cnt, take1 && (k1 >= gate_key));
            if (a1 >= 0) dst[1 + a1] = in_off + i2 * 2 + 1;
            const int d1 = warp_atomic_alloc(&s_dem_cnt, take1 && (k1 < gate_key));
            if (d1 >= 0) dst[K_tot - d1] = in_off + i2 * 2 + 1;
        }
        __syncthreads();
    }

    if (tid == 0) dst[0] = s_act_cnt;
}

__global__ void __launch_bounds__(128, 6) sparrow_vernier_solver_4w_fused_kernel(
    const __half*  __restrict__ pv_ptr,
    const __half*  __restrict__ g0_ptr, int64_t g0_sb, int64_t g0_sc, int64_t g0_sh, int64_t g0_sw, int H0, int W0,
    const __half*  __restrict__ g1_ptr, int64_t g1_sb, int64_t g1_sc, int64_t g1_sh, int64_t g1_sw, int H1, int W1,
    const __half*  __restrict__ g2_ptr, int64_t g2_sb, int64_t g2_sc, int64_t g2_sh, int64_t g2_sw, int H2, int W2,
    const int32_t* __restrict__ idx_packed,  // [B, K_tot + 1] int32
    float*   __restrict__ out_boxes,
    __half*  __restrict__ out_logits,
    __half*  __restrict__ out_coefs,
    __half*  __restrict__ cls_amax,
    // Vernier weights
    const __half2* __restrict__ we0_h2,
    const float*   __restrict__ be0_f,
    const __half*  __restrict__ we2_h,
    const float*   __restrict__ be2_f,
    const __half2* __restrict__ wb0_h2,
    const float*   __restrict__ bb0_f,
    const __half2* __restrict__ wb2_h2,
    const float*   __restrict__ bb2_f,
    const __half2* __restrict__ wvd_h2,
    const float*   __restrict__ bvd_f,
    const __half2* __restrict__ wao_h2,
    const float*   __restrict__ bao_f,
    const float*   __restrict__ dfl_grid,
    // Solver weights
    const float*   __restrict__ w_sp_t,
    const float*   __restrict__ w_spm_t,
    const float*   __restrict__ b0_ptr,
    const float*   __restrict__ w_rms_ptr,
    const float*   __restrict__ w_c_ptr,
    const float*   __restrict__ ln_w_ptr,
    const float*   __restrict__ ln_b_ptr,
    const float*   __restrict__ ct_w_ptr,
    const float*   __restrict__ ct_b_ptr,
    const __half2* __restrict__ w_cb0_h2,
    const float*   __restrict__ b_cb0_f,
    const float*   __restrict__ cbln_w,
    const float*   __restrict__ cbln_b,
    const __half2* __restrict__ w_cb3_h2,
    const float*   __restrict__ b_cb3_f,
    const __half2* __restrict__ w_cc_cls_h2,
    const float*   __restrict__ b_cc_cls_f,
    const float*   __restrict__ gs_scale_ptr,
    // Scalars
    int HW_tot, int off1, int off2, int K_tot,
    int Hp, int Wp, float scale_x, float scale_y,
    float inv_img_w, float inv_img_h, float pad_frac,
    int v_passes, int v_bins, int H_e, int H_b, int v_sign_split,
    int s_passes, int C_hid, int H_x, float ln_eps, float cbln_eps, int has_gs, int s_sign_split,
    int C_cls, float bg_demote
) {
    const int n = blockIdx.x;
    const int b_idx = n / K_tot;
    const int k_in_b = n - b_idx * K_tot;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;   // 0..3
    const int lane = tid & 31;
    constexpr uint32_t MASK = 0xffffffffu;

    __shared__ float s_box[4];
    __shared__ float s_coef[32];
    __shared__ float s_red[4][96];
    __shared__ float s_mstat[3][4];
    __shared__ float s_dcls_v;

    const int32_t* b_list = idx_packed + (int64_t)b_idx * (K_tot + 1);
    const int act_cnt = b_list[0];
    const int anch = b_list[1 + k_in_b];
    const int64_t dst_row = (int64_t)b_idx * HW_tot + anch;

    // Fast 0.04us background queue-demotion path for tail anchors < min_logit_gate!
    if (k_in_b >= act_cnt) {
        if (bg_demote > 0.0f) {
            if (out_logits != nullptr) {
                __half* cls_row = out_logits + dst_row * C_cls;
                float lmax = -1.0e30f;
                for (int c = tid; c < C_cls; c += 128) {
                    const __half ch = __float2half_rn(__half2float(cls_row[c]) - bg_demote);
                    cls_row[c] = ch;
                    lmax = fmaxf(lmax, __half2float(ch));
                }
                if (cls_amax != nullptr) {
                    const float wm = warp_max(lmax);
                    if (lane == 0) s_red[0][warp_id] = wm;
                    __syncthreads();
                    if (tid == 0) {
                        const float m4 = fmaxf(fmaxf(s_red[0][0], s_red[0][1]), fmaxf(s_red[0][2], s_red[0][3]));
                        cls_amax[dst_row] = __float2half_rn(m4);
                    }
                }
            } else if (cls_amax != nullptr && tid == 0) {
                cls_amax[dst_row] = __float2half_rn(__half2float(cls_amax[dst_row]) - bg_demote);
            }
        }
        return;
    }

    const int l = (anch < off1) ? 0 : (anch < off2 ? 1 : 2);

    union FusedSmem4W {
        struct {
            float efeat[4][100];
            float joint[160];
            float bh[64];
            float vd[64];
        } v;
        struct {
            float sp[49][32];
            float hchan[24][33];
            float rms[32];
            float g_bleed[32];
            float g_fg[32];
            float dc_eq[32];
            float m[49];
            float cross[208];
            float ch[64];
            float dc_cross[36];
            float rms_mean_sq;
        } s;
    };
    __shared__ FusedSmem4W sm;

    if (tid == 0) sm.v.joint[159] = 0.0f;
    if (tid < 4) s_box[tid] = out_boxes[dst_row * 4 + tid];
    if (tid < 32) s_coef[tid] = __half2float(out_coefs[dst_row * 32 + tid]);
    __syncthreads();

    const __half* p_batch = pv_ptr + (int64_t)b_idx * Hp * Wp * 56;
    const float stride_f = (l == 0) ? 8.0f : (l == 1 ? 16.0f : 32.0f);

    // -------------------- STAGE A: 4-WARP (1 WARP/EDGE) 2-PASS VERNIER --------------------
    {
        const __half* v_batch = p_batch + 32 + l * 8;
        const __half* g_p = (l == 0) ? g0_ptr : (l == 1 ? g1_ptr : g2_ptr);
        const int64_t g_sb = (l == 0) ? g0_sb : (l == 1 ? g1_sb : g2_sb);
        const int64_t g_sc = (l == 0) ? g0_sc : (l == 1 ? g1_sc : g2_sc);
        const int64_t g_sh = (l == 0) ? g0_sh : (l == 1 ? g1_sh : g2_sh);
        const int64_t g_sw = (l == 0) ? g0_sw : (l == 1 ? g1_sw : g2_sw);
        const int Hl = (l == 0) ? H0 : (l == 1 ? H1 : H2);
        const int Wl = (l == 0) ? W0 : (l == 1 ? W1 : W2);
        const float inv_s = 1.0f / stride_f;

        const __half2* we0_l = we0_h2 + l * (100 * 32);
        const float*   be0_l = be0_f + l * 64;
        const __half*  we2_l = we2_h + l * (64 * 32);
        const float*   be2_l = be2_f + l * 32;
        const __half2* wb0_l = wb0_h2 + l * (160 * 32);
        const float*   bb0_l = bb0_f + l * 64;
        const __half2* wb2_l = wb2_h2 + l * (64 * 32);
        const float*   bb2_l = bb2_f + l * 64;
        const __half2* wvd_l = wvd_h2 + l * (64 * 32);
        const float*   bvd_l = bvd_f + l * 64;
        const __half2* wao_l = wao_h2 + l * (64 * 32);
        const float*   bao_l = bao_f + l * 64;

        const float coef_lane = s_coef[lane];
        const int vd_tot = 4 * v_bins;
        const int e = warp_id;  // 0..3 -> 1 dedicated warp per box edge!
        const int he_pairs = (H_e + 1) >> 1;
        const int hb_chunk = (H_b + 3) >> 2;
        const int hb_s = warp_id * hb_chunk;
        const int hb_e = min(hb_s + hb_chunk, H_b);

        for (int p = 0; p < v_passes; ++p) {
            const float x1 = s_box[0], y1 = s_box[1], x2 = s_box[2], y2 = s_box[3];
            const float bw = fmaxf(x2 - x1, 2.0f);
            const float bh = fmaxf(y2 - y1, 2.0f);
            const float pass_scale = (p == 0) ? 1.0f : ldexpf(1.0f, -p);
            const float sx = fminf(fmaxf(0.045f * bw, 2.5f), 9.0f) * pass_scale;
            const float sy = fminf(fmaxf(0.045f * bh, 2.5f), 9.0f) * pass_scale;

            for (int n_i = 0; n_i < 5; ++n_i) {
                const float nu_val = (float)(n_i - 2);
                float sp_t[3], vis_t[3];
                #pragma unroll
                for (int t_i = 0; t_i < 3; ++t_i) {
                    const float tau_val = 0.25f * (float)(t_i + 1);
                    float px, py;
                    if (e == 0)      { px = x1 - nu_val * sx; py = y1 + tau_val * bh; }
                    else if (e == 1) { px = x1 + tau_val * bw; py = y1 - nu_val * sy; }
                    else if (e == 2) { px = x2 + nu_val * sx; py = y1 + tau_val * bh; }
                    else             { px = x1 + tau_val * bw; py = y2 + nu_val * sy; }

                    const float u = fminf(fmaxf(px * scale_x - 0.5f, 0.0f), (float)(Wp - 1));
                    const float v = fminf(fmaxf(py * scale_y - 0.5f, 0.0f), (float)(Hp - 1));
                    const int ix0 = (int)floorf(u), iy0 = (int)floorf(v);
                    const int ix1 = min(ix0 + 1, Wp - 1), iy1 = min(iy0 + 1, Hp - 1);
                    const float wx = u - (float)ix0, wy = v - (float)iy0;
                    const float w00 = (1.0f - wx) * (1.0f - wy);
                    const float w01 = wx * (1.0f - wy);
                    const float w10 = (1.0f - wx) * wy;
                    const float w11 = wx * wy;
                    const int i00 = (iy0 * Wp + ix0) * 56;
                    const int i01 = (iy0 * Wp + ix1) * 56;
                    const int i10 = (iy1 * Wp + ix0) * 56;
                    const int i11 = (iy1 * Wp + ix1) * 56;

                    sp_t[t_i] =
                        w00 * __half2float(__ldg(&p_batch[i00 + lane])) +
                        w01 * __half2float(__ldg(&p_batch[i01 + lane])) +
                        w10 * __half2float(__ldg(&p_batch[i10 + lane])) +
                        w11 * __half2float(__ldg(&p_batch[i11 + lane]));

                    if (lane >= 2 && lane < 10) {
                        const int vc = lane - 2;
                        vis_t[t_i] =
                            w00 * __half2float(__ldg(&v_batch[i00 + vc])) +
                            w01 * __half2float(__ldg(&v_batch[i01 + vc])) +
                            w10 * __half2float(__ldg(&v_batch[i10 + vc])) +
                            w11 * __half2float(__ldg(&v_batch[i11 + vc]));
                    } else {
                        vis_t[t_i] = 0.0f;
                    }
                }

                float max_val = -1.0e30f, sum_val = 0.0f;
                #pragma unroll
                for (int t_i = 0; t_i < 3; ++t_i) {
                    const float m_logit = warp_sum(sp_t[t_i] * coef_lane);
                    float tap_d = vis_t[t_i];
                    if (lane == 0) tap_d = fast_sig(m_logit);
                    else if (lane == 1) tap_d = 2.0f * fast_sig(0.5f * m_logit) - 1.0f;
                    if (lane < 10) {
                        max_val = fmaxf(max_val, tap_d);
                        sum_val += tap_d;
                    }
                }
                if (lane < 10) {
                    sm.v.efeat[e][n_i * 20 + lane] = max_val;
                    sm.v.efeat[e][n_i * 20 + 10 + lane] = sum_val * (1.0f / 3.0f);
                }
            }
            __syncwarp();

            // Zero-barrier single-warp Edge MLP (we0 + we2) directly into joint[e*24 .. e*24+23]!
            {
                float a0 = __ldg(&be0_l[2 * lane]), a1 = __ldg(&be0_l[2 * lane + 1]);
                for (int c = 0; c < 100; ++c) {
                    const float xv = sm.v.efeat[e][c];
                    const float2 wf = __half22float2(__ldg(&we0_l[c * 32 + lane]));
                    a0 += xv * wf.x;
                    a1 += xv * wf.y;
                }
                const float eh0 = (2 * lane < H_e) ? fast_silu(a0) : 0.0f;
                const float eh1 = (2 * lane + 1 < H_e) ? fast_silu(a1) : 0.0f;
                float acc_e2 = (lane < 24) ? __ldg(&be2_l[lane]) : 0.0f;
                for (int hp = 0; hp < he_pairs; ++hp) {
                    const float h0 = __shfl_sync(MASK, eh0, hp);
                    const float h1 = __shfl_sync(MASK, eh1, hp);
                    if (lane < 24) {
                        acc_e2 += h0 * __half2float(__ldg(&we2_l[(2 * hp) * 32 + lane]));
                        if (2 * hp + 1 < H_e) acc_e2 += h1 * __half2float(__ldg(&we2_l[(2 * hp + 1) * 32 + lane]));
                    }
                }
                if (lane < 24) sm.v.joint[e * 24 + lane] = fast_silu(acc_e2);
            }

            if (tid < 60) {
                const int tap = tid / 12;
                const int gc = tid - tap * 12;
                const float xc = 0.5f * (x1 + x2), yc = 0.5f * (y1 + y2);
                float px, py;
                if (tap == 0)      { px = xc; py = yc; }
                else if (tap == 1) { px = x1; py = yc; }
                else if (tap == 2) { px = xc; py = y1; }
                else if (tap == 3) { px = x2; py = yc; }
                else               { px = xc; py = y2; }

                const float u = fminf(fmaxf(px * inv_s - 0.5f, 0.0f), (float)(Wl - 1));
                const float v = fminf(fmaxf(py * inv_s - 0.5f, 0.0f), (float)(Hl - 1));
                const int ix0 = (int)floorf(u), iy0 = (int)floorf(v);
                const int ix1 = min(ix0 + 1, Wl - 1), iy1 = min(iy0 + 1, Hl - 1);
                const float wx = u - (float)ix0, wy = v - (float)iy0;
                const int64_t g_base = (int64_t)b_idx * g_sb + (int64_t)gc * g_sc;
                sm.v.joint[96 + tid] =
                    (1.0f - wx) * (1.0f - wy) * __half2float(__ldg(&g_p[g_base + iy0 * g_sh + ix0 * g_sw])) +
                    wx * (1.0f - wy)          * __half2float(__ldg(&g_p[g_base + iy0 * g_sh + ix1 * g_sw])) +
                    (1.0f - wx) * wy          * __half2float(__ldg(&g_p[g_base + iy1 * g_sh + ix0 * g_sw])) +
                    wx * wy                   * __half2float(__ldg(&g_p[g_base + iy1 * g_sh + ix1 * g_sw]));
            } else if (tid == 60) {
                sm.v.joint[156] = logf(bw * inv_s);
                sm.v.joint[157] = logf(bh * inv_s);
                sm.v.joint[158] = (float)p;
            }
            __syncthreads();

            {
                const int c_s = warp_id * 40;
                const int c_e = min(c_s + 40, 159);
                float b0 = 0.0f, b1 = 0.0f;
                for (int c = c_s; c < c_e; ++c) {
                    const float jv = sm.v.joint[c];
                    const float2 wf = __half22float2(__ldg(&wb0_l[c * 32 + lane]));
                    b0 += jv * wf.x;
                    b1 += jv * wf.y;
                }
                s_red[warp_id][lane * 2 + 0] = b0;
                s_red[warp_id][lane * 2 + 1] = b1;
            }
            __syncthreads();

            if (tid < 64) {
                const float sum = __ldg(&bb0_l[tid]) + s_red[0][tid] + s_red[1][tid] + s_red[2][tid] + s_red[3][tid];
                sm.v.bh[tid] = (tid < H_b) ? fast_silu(sum) : 0.0f;
            }
            __syncthreads();

            {
                float b0 = 0.0f, b1 = 0.0f;
                for (int h = hb_s; h < hb_e; ++h) {
                    const float hv = sm.v.bh[h];
                    const float2 wf = __half22float2(__ldg(&wb2_l[h * 32 + lane]));
                    b0 += hv * wf.x;
                    b1 += hv * wf.y;
                }
                s_red[warp_id][lane * 2 + 0] = b0;
                s_red[warp_id][lane * 2 + 1] = b1;
            }
            __syncthreads();

            if (tid < 64) {
                const float sum = __ldg(&bb2_l[tid]) + s_red[0][tid] + s_red[1][tid] + s_red[2][tid] + s_red[3][tid];
                sm.v.bh[tid] = (tid < H_b) ? fast_silu(sum) : 0.0f;
            }
            __syncthreads();

            {
                float v0 = 0.0f, v1 = 0.0f;
                for (int h = hb_s; h < hb_e; ++h) {
                    const float hv = sm.v.bh[h];
                    const float2 wf = __half22float2(__ldg(&wvd_l[h * 32 + lane]));
                    v0 += hv * wf.x;
                    v1 += hv * wf.y;
                }
                s_red[warp_id][lane * 2 + 0] = v0;
                s_red[warp_id][lane * 2 + 1] = v1;
            }
            __syncthreads();

            if (tid < vd_tot) {
                sm.v.vd[tid] = __ldg(&bvd_l[tid]) + s_red[0][tid] + s_red[1][tid] + s_red[2][tid] + s_red[3][tid];
            }
            __syncthreads();

            if (tid < 4) {
                const float* vrow = sm.v.vd + tid * v_bins;
                float vmax = -1.0e30f;
                for (int b_i = 0; b_i < v_bins; ++b_i) vmax = fmaxf(vmax, vrow[b_i]);
                float esum = 0.0f, enum_acc = 0.0f;
                for (int b_i = 0; b_i < v_bins; ++b_i) {
                    const float ex = __expf(vrow[b_i] - vmax);
                    esum += ex;
                    enum_acc += ex * __ldg(&dfl_grid[b_i]);
                }
                const float step_s = ((tid & 1) ? sy : sx) * ((tid < 2) ? -1.0f : 1.0f);
                s_box[tid] += __fdividef(enum_acc, esum) * step_s;
            }
            __syncthreads();
        }

        {
            float a0 = 0.0f, a1 = 0.0f;
            for (int h = hb_s; h < hb_e; ++h) {
                const float hv = sm.v.bh[h];
                const float2 wf = __half22float2(__ldg(&wao_l[h * 32 + lane]));
                a0 += hv * wf.x;
                a1 += hv * wf.y;
            }
            s_red[warp_id][lane * 2 + 0] = a0;
            s_red[warp_id][lane * 2 + 1] = a1;
        }
        __syncthreads();

        if (tid < 4) out_boxes[dst_row * 4 + tid] = s_box[tid];
        if (tid < 33) {
            sm.v.vd[tid] = __ldg(&bao_l[tid]) + s_red[0][tid] + s_red[1][tid] + s_red[2][tid] + s_red[3][tid];
        }
        __syncthreads();

        if (tid < 32) s_coef[tid] = __half2float(__float2half_rn(coef_lane + sm.v.vd[1 + tid]));
        if (tid == 0) s_dcls_v = sm.v.vd[0];
        __syncthreads();
    }

    // -------------------- STAGE B: 4-WARP (0-SPILL, 6-ROW/WARP) 2-PASS SOLVER --------------------
    const float x1 = s_box[0], y1 = s_box[1];
    const float bw = fmaxf(s_box[2] - x1, 2.0f);
    const float bh = fmaxf(s_box[3] - y1, 2.0f);
    if (tid == 0) {
        sm.s.cross[192] = logf(bw / stride_f);
        sm.s.cross[193] = logf(bh / stride_f);
        sm.s.cross[194] = bw * inv_img_w;
        sm.s.cross[195] = bh * inv_img_h;
        sm.s.cross[196] = (l == 0) ? 1.0f : 0.0f;
        sm.s.cross[197] = (l == 1) ? 1.0f : 0.0f;
        sm.s.cross[198] = (l == 2) ? 1.0f : 0.0f;
        sm.s.cross[203] = 0.0f;
    }

    const float step_uv = (1.0f + 2.0f * pad_frac) * (1.0f / 6.0f);
    float w_mu_core = 0.0f, w_mu_ring = 0.0f, w_sum_sq = 0.0f;
    for (int t = warp_id; t < 49; t += 4) {
        const int row = t / 7, col = t - row * 7;
        const float px = x1 + (-pad_frac + (float)col * step_uv) * bw;
        const float py = y1 + (-pad_frac + (float)row * step_uv) * bh;
        const float u = fminf(fmaxf(px * scale_x - 0.5f, 0.0f), (float)(Wp - 1));
        const float v = fminf(fmaxf(py * scale_y - 0.5f, 0.0f), (float)(Hp - 1));
        const int ix0 = (int)floorf(u), iy0 = (int)floorf(v);
        const int ix1 = min(ix0 + 1, Wp - 1), iy1 = min(iy0 + 1, Hp - 1);
        const float wx = u - (float)ix0, wy = v - (float)iy0;

        const float sp_val =
            (1.0f - wx) * (1.0f - wy) * __half2float(__ldg(&p_batch[(iy0 * Wp + ix0) * 56 + lane])) +
            wx * (1.0f - wy)          * __half2float(__ldg(&p_batch[(iy0 * Wp + ix1) * 56 + lane])) +
            (1.0f - wx) * wy          * __half2float(__ldg(&p_batch[(iy1 * Wp + ix0) * 56 + lane])) +
            wx * wy                   * __half2float(__ldg(&p_batch[(iy1 * Wp + ix1) * 56 + lane]));

        sm.s.sp[t][lane] = sp_val;
        w_sum_sq += sp_val * sp_val;
        if (row == 0 || row == 6 || col == 0 || col == 6) w_mu_ring += sp_val * (1.0f / 24.0f);
        else w_mu_core += sp_val * (1.0f / 25.0f);
    }

    s_red[warp_id][lane] = w_mu_core;
    s_red[warp_id][32 + lane] = w_mu_ring;
    s_red[warp_id][64 + lane] = w_sum_sq;
    __syncthreads();
    if (warp_id == 0) {
        sm.s.cross[32 + lane] = s_red[0][lane] + s_red[1][lane] + s_red[2][lane] + s_red[3][lane];
    } else if (warp_id == 1) {
        sm.s.cross[64 + lane] = s_red[0][32 + lane] + s_red[1][32 + lane] + s_red[2][32 + lane] + s_red[3][32 + lane];
    } else if (warp_id == 2) {
        const float sq = s_red[0][64 + lane] + s_red[1][64 + lane] + s_red[2][64 + lane] + s_red[3][64 + lane];
        const float rv = sqrtf(sq * (1.0f / 49.0f) + 1.0e-6f);
        sm.s.rms[lane] = rv;
        const float msq = warp_sum(rv * rv) * (1.0f / 32.0f);
        if (lane == 0) sm.s.rms_mean_sq = msq;
    }
    __syncthreads();

    // Keep base_chan in 6 pure scalar registers per warp (0 SMEM, 0 stack frame, 0 spills!)
    const int hc_s = warp_id * 6;
    const int hc_e = min(hc_s + 6, C_hid);
    float bc0 = 0.0f, bc1 = 0.0f, bc2 = 0.0f, bc3 = 0.0f, bc4 = 0.0f, bc5 = 0.0f;
    if (C_hid == 24) {
        #pragma unroll 7
        for (int t = 0; t < 49; ++t) {
            const float sv = sm.s.sp[t][lane];
            const float2* wsp2 = reinterpret_cast<const float2*>(w_sp_t + t * 32 + hc_s);
            const float2 w01 = __ldg(&wsp2[0]);
            const float2 w23 = __ldg(&wsp2[1]);
            const float2 w45 = __ldg(&wsp2[2]);
            bc0 += w01.x * sv; bc1 += w01.y * sv;
            bc2 += w23.x * sv; bc3 += w23.y * sv;
            bc4 += w45.x * sv; bc5 += w45.y * sv;
        }
        const float rv = sm.s.rms[lane];
        bc0 += __ldg(&b0_ptr[hc_s + 0]) + rv * __ldg(&w_rms_ptr[hc_s + 0]);
        bc1 += __ldg(&b0_ptr[hc_s + 1]) + rv * __ldg(&w_rms_ptr[hc_s + 1]);
        bc2 += __ldg(&b0_ptr[hc_s + 2]) + rv * __ldg(&w_rms_ptr[hc_s + 2]);
        bc3 += __ldg(&b0_ptr[hc_s + 3]) + rv * __ldg(&w_rms_ptr[hc_s + 3]);
        bc4 += __ldg(&b0_ptr[hc_s + 4]) + rv * __ldg(&w_rms_ptr[hc_s + 4]);
        bc5 += __ldg(&b0_ptr[hc_s + 5]) + rv * __ldg(&w_rms_ptr[hc_s + 5]);
    } else {
        #pragma unroll 7
        for (int t = 0; t < 49; ++t) {
            const float sv = sm.s.sp[t][lane];
            const float* wsp_row = w_sp_t + t * 32;
            if (hc_s + 0 < hc_e) bc0 += wsp_row[hc_s + 0] * sv;
            if (hc_s + 1 < hc_e) bc1 += wsp_row[hc_s + 1] * sv;
            if (hc_s + 2 < hc_e) bc2 += wsp_row[hc_s + 2] * sv;
            if (hc_s + 3 < hc_e) bc3 += wsp_row[hc_s + 3] * sv;
            if (hc_s + 4 < hc_e) bc4 += wsp_row[hc_s + 4] * sv;
            if (hc_s + 5 < hc_e) bc5 += wsp_row[hc_s + 5] * sv;
        }
        const float rv = sm.s.rms[lane];
        if (hc_s + 0 < hc_e) bc0 += b0_ptr[hc_s + 0] + rv * w_rms_ptr[hc_s + 0];
        if (hc_s + 1 < hc_e) bc1 += b0_ptr[hc_s + 1] + rv * w_rms_ptr[hc_s + 1];
        if (hc_s + 2 < hc_e) bc2 += b0_ptr[hc_s + 2] + rv * w_rms_ptr[hc_s + 2];
        if (hc_s + 3 < hc_e) bc3 += b0_ptr[hc_s + 3] + rv * w_rms_ptr[hc_s + 3];
        if (hc_s + 4 < hc_e) bc4 += b0_ptr[hc_s + 4] + rv * w_rms_ptr[hc_s + 4];
        if (hc_s + 5 < hc_e) bc5 += b0_ptr[hc_s + 5] + rv * w_rms_ptr[hc_s + 5];
    }

    const int hx_chunk = (H_x + 3) >> 2;
    const int hx_s = warp_id * hx_chunk;
    const int hx_e = min(hx_s + hx_chunk, H_x);
    const int hx_len = max(0, hx_e - hx_s);

    for (int p = 0; p < s_passes; ++p) {
        const float c_lane = s_coef[lane];
        if (tid < 32) sm.s.cross[tid] = c_lane;

        float w_gb = 0.0f, w_gfg = 0.0f, w_rmean = 0.0f, w_cmean = 0.0f, w_rmax = -1.0e30f;
        for (int t = warp_id; t < 49; t += 4) {
            const float sv = sm.s.sp[t][lane];
            const float m_t = fast_sig(warp_sum(sv * c_lane));
            if (lane == 0) sm.s.m[t] = m_t;
            const int row = t / 7, col = t - row * 7;
            if (row == 0 || row == 6 || col == 0 || col == 6) {
                const float mw = m_t * (1.0f / 24.0f);
                w_gb += sv * mw; w_rmean += mw; w_rmax = fmaxf(w_rmax, m_t);
            } else {
                const float mw = m_t * (1.0f / 25.0f);
                w_gfg += sv * mw; w_cmean += mw;
            }
        }
        s_red[warp_id][lane] = w_gb;
        s_red[warp_id][32 + lane] = w_gfg;
        if (lane == 0) {
            s_mstat[0][warp_id] = w_rmean;
            s_mstat[1][warp_id] = w_cmean;
            s_mstat[2][warp_id] = w_rmax;
        }
        __syncthreads();

        const float rm = s_mstat[0][0] + s_mstat[0][1] + s_mstat[0][2] + s_mstat[0][3];
        const float cm = s_mstat[1][0] + s_mstat[1][1] + s_mstat[1][2] + s_mstat[1][3];
        const float rmx = fmaxf(fmaxf(s_mstat[2][0], s_mstat[2][1]), fmaxf(s_mstat[2][2], s_mstat[2][3]));
        if (tid == 0) {
            sm.s.cross[199] = cm; sm.s.cross[200] = rm; sm.s.cross[201] = rmx; sm.s.cross[202] = (float)p;
        }
        if (tid < 32) {
            const float gb = s_red[0][tid] + s_red[1][tid] + s_red[2][tid] + s_red[3][tid];
            const float gfg = (s_red[0][32 + tid] + s_red[1][32 + tid] + s_red[2][32 + tid] + s_red[3][32 + tid]) / fmaxf(cm, 1.0e-4f);
            sm.s.g_bleed[tid] = gb; sm.s.g_fg[tid] = gfg;
            sm.s.cross[96 + tid] = gb; sm.s.cross[128 + tid] = gfg;
        }

        if (C_hid == 24) {
            float hc0 = 0.0f, hc1 = 0.0f, hc2 = 0.0f, hc3 = 0.0f, hc4 = 0.0f, hc5 = 0.0f;
            #pragma unroll 7
            for (int t = 0; t < 49; ++t) {
                const float smv = sm.s.sp[t][lane] * sm.s.m[t];
                const float2* wspm2 = reinterpret_cast<const float2*>(w_spm_t + t * 32 + hc_s);
                const float2 w01 = __ldg(&wspm2[0]);
                const float2 w23 = __ldg(&wspm2[1]);
                const float2 w45 = __ldg(&wspm2[2]);
                hc0 += w01.x * smv; hc1 += w01.y * smv;
                hc2 += w23.x * smv; hc3 += w23.y * smv;
                hc4 += w45.x * smv; hc5 += w45.y * smv;
            }
            sm.s.hchan[hc_s + 0][lane] = bc0 + hc0 + c_lane * __ldg(&w_c_ptr[hc_s + 0]);
            sm.s.hchan[hc_s + 1][lane] = bc1 + hc1 + c_lane * __ldg(&w_c_ptr[hc_s + 1]);
            sm.s.hchan[hc_s + 2][lane] = bc2 + hc2 + c_lane * __ldg(&w_c_ptr[hc_s + 2]);
            sm.s.hchan[hc_s + 3][lane] = bc3 + hc3 + c_lane * __ldg(&w_c_ptr[hc_s + 3]);
            sm.s.hchan[hc_s + 4][lane] = bc4 + hc4 + c_lane * __ldg(&w_c_ptr[hc_s + 4]);
            sm.s.hchan[hc_s + 5][lane] = bc5 + hc5 + c_lane * __ldg(&w_c_ptr[hc_s + 5]);
        } else {
            float hc0 = 0.0f, hc1 = 0.0f, hc2 = 0.0f, hc3 = 0.0f, hc4 = 0.0f, hc5 = 0.0f;
            #pragma unroll 7
            for (int t = 0; t < 49; ++t) {
                const float smv = sm.s.sp[t][lane] * sm.s.m[t];
                const float* wspm_row = w_spm_t + t * 32;
                if (hc_s + 0 < hc_e) hc0 += wspm_row[hc_s + 0] * smv;
                if (hc_s + 1 < hc_e) hc1 += wspm_row[hc_s + 1] * smv;
                if (hc_s + 2 < hc_e) hc2 += wspm_row[hc_s + 2] * smv;
                if (hc_s + 3 < hc_e) hc3 += wspm_row[hc_s + 3] * smv;
                if (hc_s + 4 < hc_e) hc4 += wspm_row[hc_s + 4] * smv;
                if (hc_s + 5 < hc_e) hc5 += wspm_row[hc_s + 5] * smv;
            }
            if (hc_s + 0 < hc_e) sm.s.hchan[hc_s + 0][lane] = bc0 + hc0 + c_lane * w_c_ptr[hc_s + 0];
            if (hc_s + 1 < hc_e) sm.s.hchan[hc_s + 1][lane] = bc1 + hc1 + c_lane * w_c_ptr[hc_s + 1];
            if (hc_s + 2 < hc_e) sm.s.hchan[hc_s + 2][lane] = bc2 + hc2 + c_lane * w_c_ptr[hc_s + 2];
            if (hc_s + 3 < hc_e) sm.s.hchan[hc_s + 3][lane] = bc3 + hc3 + c_lane * w_c_ptr[hc_s + 3];
            if (hc_s + 4 < hc_e) sm.s.hchan[hc_s + 4][lane] = bc4 + hc4 + c_lane * w_c_ptr[hc_s + 4];
            if (hc_s + 5 < hc_e) sm.s.hchan[hc_s + 5][lane] = bc5 + hc5 + c_lane * w_c_ptr[hc_s + 5];
        }
        __syncthreads();

        if (tid < 32) {
            float mean = 0.0f;
            for (int h = 0; h < C_hid; ++h) mean += sm.s.hchan[h][tid];
            mean /= (float)C_hid;
            float var = 0.0f;
            for (int h = 0; h < C_hid; ++h) { const float d = sm.s.hchan[h][tid] - mean; var += d * d; }
            const float rstd = rsqrtf(var / (float)C_hid + ln_eps);
            float dc_e = __ldg(&ct_b_ptr[0]), ctx_v = __ldg(&ct_b_ptr[1]);
            for (int h = 0; h < C_hid; ++h) {
                const float act = fast_silu(((sm.s.hchan[h][tid] - mean) * rstd) * __ldg(&ln_w_ptr[h]) + __ldg(&ln_b_ptr[h]));
                dc_e += act * __ldg(&ct_w_ptr[h]);
                ctx_v += act * __ldg(&ct_w_ptr[32 + h]);
            }
            sm.s.dc_eq[tid] = dc_e;
            sm.s.cross[160 + tid] = ctx_v;
        }
        __syncthreads();

        {
            const int i_s = warp_id * 51;
            const int i_e = min(i_s + 51, 203);
            float cb0 = 0.0f, cb1 = 0.0f;
            for (int i = i_s; i < i_e; ++i) {
                const float xv = sm.s.cross[i];
                const float2 wf = __half22float2(__ldg(&w_cb0_h2[i * 32 + lane]));
                cb0 += xv * wf.x;
                cb1 += xv * wf.y;
            }
            s_red[warp_id][lane * 2 + 0] = cb0;
            s_red[warp_id][lane * 2 + 1] = cb1;
        }
        __syncthreads();

        if (tid < 32) {
            const float v0 = (tid < H_x) ? (__ldg(&b_cb0_f[tid]) + s_red[0][tid] + s_red[1][tid] + s_red[2][tid] + s_red[3][tid]) : 0.0f;
            const float v1 = (tid + 32 < H_x) ? (__ldg(&b_cb0_f[tid + 32]) + s_red[0][tid + 32] + s_red[1][tid + 32] + s_red[2][tid + 32] + s_red[3][tid + 32]) : 0.0f;
            const float mx = warp_sum(v0 + v1) / (float)H_x;
            const float d0 = (tid < H_x) ? (v0 - mx) : 0.0f;
            const float d1 = (tid + 32 < H_x) ? (v1 - mx) : 0.0f;
            const float rx = rsqrtf(warp_sum(d0 * d0 + d1 * d1) / (float)H_x + cbln_eps);
            sm.s.ch[tid] = (tid < H_x) ? fast_silu(d0 * rx * __ldg(&cbln_w[tid]) + __ldg(&cbln_b[tid])) : 0.0f;
            sm.s.ch[tid + 32] = (tid + 32 < H_x) ? fast_silu(d1 * rx * __ldg(&cbln_w[tid + 32]) + __ldg(&cbln_b[tid + 32])) : 0.0f;
        }
        __syncthreads();

        {
            float cb0 = 0.0f, cb1 = 0.0f;
            for (int h = hx_s; h < hx_e; ++h) {
                const float hv = sm.s.ch[h];
                const float2 wf = __half22float2(__ldg(&w_cb3_h2[h * 32 + lane]));
                cb0 += hv * wf.x;
                cb1 += hv * wf.y;
            }
            s_red[warp_id][lane * 2 + 0] = cb0;
            s_red[warp_id][lane * 2 + 1] = cb1;
        }
        __syncthreads();

        if (tid < 64) {
            const float sum = __ldg(&b_cb3_f[tid]) + s_red[0][tid] + s_red[1][tid] + s_red[2][tid] + s_red[3][tid];
            sm.s.ch[tid] = (tid < H_x) ? fast_silu(sum) : 0.0f;
        }
        __syncthreads();

        {
            float cc0 = 0.0f, cc1 = 0.0f;
            for (int h = hx_s; h < hx_e; ++h) {
                const float hv = sm.s.ch[h];
                const float2 wf = __half22float2(__ldg(&w_cc_cls_h2[h * 32 + lane]));
                cc0 += hv * wf.x;
                cc1 += hv * wf.y;
            }
            s_red[warp_id][lane * 2 + 0] = cc0;
            s_red[warp_id][lane * 2 + 1] = cc1;
        }
        __syncthreads();

        if (tid < 33) {
            sm.s.dc_cross[tid] = __ldg(&b_cc_cls_f[tid]) + s_red[0][tid] + s_red[1][tid] + s_red[2][tid] + s_red[3][tid];
        }
        __syncthreads();

        float w_rcurv = 0.0f;
        float d_hat_l = 0.0f, d_norm_v = 0.0f;
        if (has_gs) {
            const float gb = sm.s.g_bleed[lane];
            const float gfg = sm.s.g_fg[lane];
            const float proj_c = __fdividef(warp_sum(gb * gfg), warp_sum(gfg * gfg) + 1.0e-5f);
            const float dp = gb - proj_c * gfg;
            d_norm_v = sqrtf(warp_sum(dp * dp));
            d_hat_l = __fdividef(dp, d_norm_v + 1.0e-6f);
            for (int t = warp_id; t < 49; t += 4) {
                const int row = t / 7, col = t - row * 7;
                if (row == 0 || row == 6 || col == 0 || col == 6) {
                    const float rp = warp_sum(d_hat_l * sm.s.sp[t][lane]);
                    w_rcurv += 0.25f * (rp * rp) * (1.0f / 24.0f);
                }
            }
            if (lane == 0) s_red[0][warp_id] = w_rcurv;
            __syncthreads();
        }

        if (tid < 32) {
            float dc = sm.s.dc_eq[tid] + sm.s.dc_cross[tid];
            if (has_gs) {
                const float rcurv = s_red[0][0] + s_red[0][1] + s_red[0][2] + s_red[0][3];
                const float lm_damp = 0.0625f * sm.s.rms_mean_sq + 1.0e-5f;
                dc -= __ldg(&gs_scale_ptr[p]) * __fdividef(d_norm_v, rcurv + lm_damp) * d_hat_l;
            }
            s_coef[tid] = c_lane + dc;
        }
        __syncthreads();
    }

    if (tid < 32) out_coefs[dst_row * 32 + tid] = __float2half_rn(s_coef[tid]);
    const float dv = s_dcls_v;
    const float dv_pos = fmaxf(dv, 0.0f), dv_neg = -fmaxf(-dv, 0.0f);
    const float ds = sm.s.dc_cross[32];
    const float ds_pos = fmaxf(ds, 0.0f), ds_neg = -fmaxf(-ds, 0.0f);
    if (out_logits != nullptr) {
        __half* cls_row = out_logits + dst_row * C_cls;
        float local_max = -1.0e30f;
        for (int c = tid; c < C_cls; c += 128) {
            const float c0 = __half2float(cls_row[c]);
            const float c1_f = v_sign_split ? (c0 + dv_neg + fast_sig(2.0f * (c0 + 2.2f)) * dv_pos) : (c0 + dv);
            const float c1 = __half2float(__float2half_rn(c1_f));
            const float c2_f = s_sign_split ? (c1 + ds_neg + fast_sig(2.0f * (c1 + 2.2f)) * ds_pos) : (c1 + ds);
            const __half c2_h = __float2half_rn(c2_f);
            cls_row[c] = c2_h;
            local_max = fmaxf(local_max, __half2float(c2_h));
        }
        if (cls_amax != nullptr) {
            const float wmax = warp_max(local_max);
            if (lane == 0) s_red[0][warp_id] = wmax;
            __syncthreads();
            if (tid < 4) {
                float m4 = s_red[0][tid];
                m4 = fmaxf(m4, __shfl_xor_sync(0xfu, m4, 2));
                m4 = fmaxf(m4, __shfl_xor_sync(0xfu, m4, 1));
                if (tid == 0) cls_amax[dst_row] = __float2half_rn(m4);
            }
        }
    } else if (cls_amax != nullptr && tid == 0) {
        const float c0 = __half2float(cls_amax[dst_row]);
        const float c1_f = v_sign_split ? (c0 + dv_neg + fast_sig(2.0f * (c0 + 2.2f)) * dv_pos) : (c0 + dv);
        const float c1 = __half2float(__float2half_rn(c1_f));
        const float c2_f = s_sign_split ? (c1 + ds_neg + fast_sig(2.0f * (c1 + 2.2f)) * ds_pos) : (c1 + ds);
        cls_amax[dst_row] = __float2half_rn(c2_f);
    }
}

} // namespace

extern "C" {

void sparrow_launch_dwconv2d_smem(
    int k_dw, int stride, int has_silu,
    const void* x_ptr, const void* w_f2, const void* b_f2, void* y_ptr,
    int B, int H_in, int W_in, int H_out, int W_out, int C, int C_stride, int C_pad_h2,
    void* stream_ptr
) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const int c_tiles = (C + 31) >> 5;

    #define DISPATCH_DW(KD, ST, TH, TW, SILU) do { \
        const int tw = (W_out + (TW) - 1) / (TW); \
        const int th = (H_out + (TH) - 1) / (TH); \
        dim3 grid(B * th * tw, c_tiles); \
        sparrow_dwconv2d_smem_nhwc_kernel<KD, ST, TH, TW, SILU><<<grid, 128, 0, stream>>>( \
            reinterpret_cast<const __half*>(x_ptr), \
            reinterpret_cast<const float2*>(w_f2), \
            reinterpret_cast<const float2*>(b_f2), \
            reinterpret_cast<__half*>(y_ptr), \
            B, H_in, W_in, H_out, W_out, C, C_stride, C_pad_h2 \
        ); \
    } while (0)

    const bool small_hw = (B == 1 && H_out * W_out <= 400);
    if (k_dw == 3 && stride == 1) {
        if (small_hw) { if (has_silu) DISPATCH_DW(3,1,4,8,true); else DISPATCH_DW(3,1,4,8,false); }
        else          { if (has_silu) DISPATCH_DW(3,1,8,8,true); else DISPATCH_DW(3,1,8,8,false); }
    } else if (k_dw == 3 && stride == 2) {
        if (small_hw) { if (has_silu) DISPATCH_DW(3,2,4,8,true); else DISPATCH_DW(3,2,4,8,false); }
        else          { if (has_silu) DISPATCH_DW(3,2,8,8,true); else DISPATCH_DW(3,2,8,8,false); }
    } else if (k_dw == 5 && stride == 1) {
        if (small_hw) { if (has_silu) DISPATCH_DW(5,1,4,8,true); else DISPATCH_DW(5,1,4,8,false); }
        else          { if (has_silu) DISPATCH_DW(5,1,8,8,true); else DISPATCH_DW(5,1,8,8,false); }
    } else {
        if (small_hw) { if (has_silu) DISPATCH_DW(5,2,4,8,true); else DISPATCH_DW(5,2,4,8,false); }
        else          { if (has_silu) DISPATCH_DW(5,2,8,8,true); else DISPATCH_DW(5,2,8,8,false); }
    }
    #undef DISPATCH_DW
}

void sparrow_launch_3lvl_dwconv2d_smem(
    int k_dw, int has_silu,
    const void* x0, const void* x1, const void* x2,
    const void* w0, const void* b0,
    const void* w1, const void* b1,
    const void* w2, const void* b2,
    void* y0, void* y1, void* y2,
    int B, int H0, int W0, int H1, int W1, int H2, int W2,
    int C, int C_pad_h2, void* stream_ptr
) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const int t0 = ((H0 + 7) >> 3) * ((W0 + 7) >> 3);
    const int t1 = ((H1 + 7) >> 3) * ((W1 + 7) >> 3);
    const int t2 = ((H2 + 3) >> 2) * ((W2 + 7) >> 3);
    const int tot = t0 + t1 + t2;
    dim3 grid(B * tot, (C + 31) >> 5);
    if (k_dw == 3) {
        if (has_silu)
            sparrow_3lvl_dwconv2d_smem_kernel<3, true><<<grid, 128, 0, stream>>>(
                (const __half*)x0, (const __half*)x1, (const __half*)x2,
                (const float2*)w0, (const float2*)b0, (const float2*)w1, (const float2*)b1, (const float2*)w2, (const float2*)b2,
                (__half*)y0, (__half*)y1, (__half*)y2, H0, W0, H1, W1, H2, W2, t0, t1, tot, C, C_pad_h2);
        else
            sparrow_3lvl_dwconv2d_smem_kernel<3, false><<<grid, 128, 0, stream>>>(
                (const __half*)x0, (const __half*)x1, (const __half*)x2,
                (const float2*)w0, (const float2*)b0, (const float2*)w1, (const float2*)b1, (const float2*)w2, (const float2*)b2,
                (__half*)y0, (__half*)y1, (__half*)y2, H0, W0, H1, W1, H2, W2, t0, t1, tot, C, C_pad_h2);
    } else {
        if (has_silu)
            sparrow_3lvl_dwconv2d_smem_kernel<5, true><<<grid, 128, 0, stream>>>(
                (const __half*)x0, (const __half*)x1, (const __half*)x2,
                (const float2*)w0, (const float2*)b0, (const float2*)w1, (const float2*)b1, (const float2*)w2, (const float2*)b2,
                (__half*)y0, (__half*)y1, (__half*)y2, H0, W0, H1, W1, H2, W2, t0, t1, tot, C, C_pad_h2);
        else
            sparrow_3lvl_dwconv2d_smem_kernel<5, false><<<grid, 128, 0, stream>>>(
                (const __half*)x0, (const __half*)x1, (const __half*)x2,
                (const float2*)w0, (const float2*)b0, (const float2*)w1, (const float2*)b1, (const float2*)w2, (const float2*)b2,
                (__half*)y0, (__half*)y1, (__half*)y2, H0, W0, H1, W1, H2, W2, t0, t1, tot, C, C_pad_h2);
    }
}

void sparrow_launch_3lvl_avgpool_cp_tc(
    const void* pv56_ptr,
    const void* w0_h, const void* b0_f,
    const void* w1_h, const void* b1_f,
    const void* w2_h, const void* b2_f,
    void* cp0, void* cp1, void* cp2,
    int B, int Hp, int Wp, int pv_stride,
    int H0, int W0, int H1, int W1, int H2, int W2,
    int c_coef, int N_pad, void* stream_ptr
) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const int m0 = (H0 * W0 + 31) >> 5;
    const int m1 = (H1 * W1 + 15) >> 4;
    const int m2 = (H2 * W2 + 3) >> 2;
    const int tot = m0 + m1 + m2;
    dim3 grid(B * tot, N_pad / 64);
    sparrow_3lvl_avgpool_cp_tc_kernel<<<grid, 128, 0, stream>>>(
        (const __half*)pv56_ptr,
        (const __half*)w0_h, (const float*)b0_f,
        (const __half*)w1_h, (const float*)b1_f,
        (const __half*)w2_h, (const float*)b2_f,
        (__half*)cp0, (__half*)cp1, (__half*)cp2,
        Hp, Wp, pv_stride, H0, W0, H1, W1, H2, W2,
        m0, m1, tot, c_coef, N_pad
    );
}

void sparrow_launch_vernier_8w(
    const void* pv_ptr,
    const void* g0_ptr, int64_t g0_sb, int64_t g0_sc, int64_t g0_sh, int64_t g0_sw, int H0, int W0,
    const void* g1_ptr, int64_t g1_sb, int64_t g1_sc, int64_t g1_sh, int64_t g1_sw, int H1, int W1,
    const void* g2_ptr, int64_t g2_sb, int64_t g2_sc, int64_t g2_sh, int64_t g2_sw, int H2, int W2,
    const void* idx0_ptr, const void* idx1_ptr, const void* idx2_ptr,
    void* out_boxes, void* out_logits, void* out_coefs, void* cls_amax,
    const void* we0_h2, const void* be0_f, const void* we2_h, const void* be2_f,
    const void* wb0_h2, const void* bb0_f, const void* wb2_h2, const void* bb2_f,
    const void* wvd_h2, const void* bvd_f, const void* wao_h2, const void* bao_f,
    const void* dfl_grid,
    int B, int HW_tot, int off0, int off1, int off2,
    int K0, int K1, int K2, int has_idx0, int has_idx1, int has_idx2,
    int Hp, int Wp, float scale_x, float scale_y,
    int passes, int bins, int H_e, int H_b, int C_cls,
    int sign_split, int update_amax, void* stream_ptr
) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const int k_tot = K0 + K1 + K2;
    if (k_tot <= 0) return;
    sparrow_vernier_8w_2pass_kernel<<<B * k_tot, 256, 0, stream>>>(
        (const __half*)pv_ptr,
        (const __half*)g0_ptr, g0_sb, g0_sc, g0_sh, g0_sw, H0, W0,
        (const __half*)g1_ptr, g1_sb, g1_sc, g1_sh, g1_sw, H1, W1,
        (const __half*)g2_ptr, g2_sb, g2_sc, g2_sh, g2_sw, H2, W2,
        (const int64_t*)idx0_ptr, (const int64_t*)idx1_ptr, (const int64_t*)idx2_ptr,
        (float*)out_boxes, (__half*)out_logits, (__half*)out_coefs, (__half*)cls_amax,
        (const __half2*)we0_h2, (const float*)be0_f, (const __half*)we2_h, (const float*)be2_f,
        (const __half2*)wb0_h2, (const float*)bb0_f, (const __half2*)wb2_h2, (const float*)bb2_f,
        (const __half2*)wvd_h2, (const float*)bvd_f, (const __half2*)wao_h2, (const float*)bao_f,
        (const float*)dfl_grid,
        HW_tot, off0, off1, off2, K0, K1, K2, has_idx0, has_idx1, has_idx2,
        Hp, Wp, scale_x, scale_y, passes, bins, H_e, H_b, C_cls, sign_split, update_amax
    );
}

void sparrow_launch_solver_8w(
    const void* pv_ptr, const void* out_boxes, void* out_logits, void* out_coefs, void* cls_amax,
    const void* idx0_ptr, const void* idx1_ptr, const void* idx2_ptr,
    const void* w_sp_t, const void* w_spm_t, const void* b0_ptr, const void* w_rms_ptr, const void* w_c_ptr,
    const void* ln_w_ptr, const void* ln_b_ptr, const void* ct_w_ptr, const void* ct_b_ptr,
    const void* w_cb0_h2, const void* b_cb0_f, const void* cbln_w, const void* cbln_b,
    const void* w_cb3_h2, const void* b_cb3_f, const void* w_cc_cls_h2, const void* b_cc_cls_f,
    const void* gs_scale_ptr,
    int B, int HW_tot, int off0, int off1, int off2,
    int K0, int K1, int K2, int has_idx0, int has_idx1, int has_idx2,
    int Hp, int Wp, float scale_x, float scale_y,
    float inv_img_w, float inv_img_h, float pad_frac,
    int passes, int C_hid, int H_x, int C_cls,
    float ln_eps, float cbln_eps, int has_gs, int sign_split, void* stream_ptr
) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const int k_tot = K0 + K1 + K2;
    if (k_tot <= 0) return;
    sparrow_solver_8w_2pass_kernel<<<B * k_tot, 256, 0, stream>>>(
        (const __half*)pv_ptr, (const float*)out_boxes, (__half*)out_logits, (__half*)out_coefs, (__half*)cls_amax,
        (const int64_t*)idx0_ptr, (const int64_t*)idx1_ptr, (const int64_t*)idx2_ptr,
        (const float*)w_sp_t, (const float*)w_spm_t, (const float*)b0_ptr, (const float*)w_rms_ptr, (const float*)w_c_ptr,
        (const float*)ln_w_ptr, (const float*)ln_b_ptr, (const float*)ct_w_ptr, (const float*)ct_b_ptr,
        (const __half2*)w_cb0_h2, (const float*)b_cb0_f, (const float*)cbln_w, (const float*)cbln_b,
        (const __half2*)w_cb3_h2, (const float*)b_cb3_f, (const __half2*)w_cc_cls_h2, (const float*)b_cc_cls_f,
        (const float*)gs_scale_ptr,
        HW_tot, off0, off1, off2, K0, K1, K2, has_idx0, has_idx1, has_idx2,
        Hp, Wp, scale_x, scale_y, inv_img_w, inv_img_h, pad_frac,
        passes, C_hid, H_x, C_cls, ln_eps, cbln_eps, has_gs, sign_split
    );
}

void sparrow_launch_vernier_solver_8w_fused(
    const void* pv_ptr,
    const void* g0_ptr, int64_t g0_sb, int64_t g0_sc, int64_t g0_sh, int64_t g0_sw, int H0, int W0,
    const void* g1_ptr, int64_t g1_sb, int64_t g1_sc, int64_t g1_sh, int64_t g1_sw, int H1, int W1,
    const void* g2_ptr, int64_t g2_sb, int64_t g2_sc, int64_t g2_sh, int64_t g2_sw, int H2, int W2,
    const void* idx0_ptr, const void* idx1_ptr, const void* idx2_ptr,
    void* out_boxes, void* out_logits, void* out_coefs, void* cls_amax,
    const void* we0_h2, const void* be0_f, const void* we2_h, const void* be2_f,
    const void* wb0_h2, const void* bb0_f, const void* wb2_h2, const void* bb2_f,
    const void* wvd_h2, const void* bvd_f, const void* wao_h2, const void* bao_f,
    const void* dfl_grid,
    const void* w_sp_t, const void* w_spm_t, const void* b0_ptr, const void* w_rms_ptr, const void* w_c_ptr,
    const void* ln_w_ptr, const void* ln_b_ptr, const void* ct_w_ptr, const void* ct_b_ptr,
    const void* w_cb0_h2, const void* b_cb0_f, const void* cbln_w, const void* cbln_b,
    const void* w_cb3_h2, const void* b_cb3_f, const void* w_cc_cls_h2, const void* b_cc_cls_f,
    const void* gs_scale_ptr,
    int B, int HW_tot, int off0, int off1, int off2,
    int K0, int K1, int K2, int has_idx0, int has_idx1, int has_idx2,
    int Hp, int Wp, float scale_x, float scale_y,
    float inv_img_w, float inv_img_h, float pad_frac,
    int v_passes, int v_bins, int H_e, int H_b, int v_sign_split,
    int s_passes, int C_hid, int H_x, float ln_eps, float cbln_eps, int has_gs, int s_sign_split,
    int C_cls, void* stream_ptr
) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const int k_tot = K0 + K1 + K2;
    if (k_tot <= 0) return;
    sparrow_vernier_solver_8w_fused_kernel<<<B * k_tot, 256, 0, stream>>>(
        (const __half*)pv_ptr,
        (const __half*)g0_ptr, g0_sb, g0_sc, g0_sh, g0_sw, H0, W0,
        (const __half*)g1_ptr, g1_sb, g1_sc, g1_sh, g1_sw, H1, W1,
        (const __half*)g2_ptr, g2_sb, g2_sc, g2_sh, g2_sw, H2, W2,
        (const int64_t*)idx0_ptr, (const int64_t*)idx1_ptr, (const int64_t*)idx2_ptr, nullptr,
        (float*)out_boxes, (__half*)out_logits, (__half*)out_coefs, (__half*)cls_amax,
        (const __half2*)we0_h2, (const float*)be0_f, (const __half*)we2_h, (const float*)be2_f,
        (const __half2*)wb0_h2, (const float*)bb0_f, (const __half2*)wb2_h2, (const float*)bb2_f,
        (const __half2*)wvd_h2, (const float*)bvd_f, (const __half2*)wao_h2, (const float*)bao_f,
        (const float*)dfl_grid,
        (const float*)w_sp_t, (const float*)w_spm_t, (const float*)b0_ptr, (const float*)w_rms_ptr, (const float*)w_c_ptr,
        (const float*)ln_w_ptr, (const float*)ln_b_ptr, (const float*)ct_w_ptr, (const float*)ct_b_ptr,
        (const __half2*)w_cb0_h2, (const float*)b_cb0_f, (const float*)cbln_w, (const float*)cbln_b,
        (const __half2*)w_cb3_h2, (const float*)b_cb3_f, (const __half2*)w_cc_cls_h2, (const float*)b_cc_cls_f,
        (const float*)gs_scale_ptr,
        HW_tot, off0, off1, off2, K0, K1, K2, has_idx0, has_idx1, has_idx2,
        Hp, Wp, scale_x, scale_y, inv_img_w, inv_img_h, pad_frac,
        v_passes, v_bins, H_e, H_b, v_sign_split,
        s_passes, C_hid, H_x, ln_eps, cbln_eps, has_gs, s_sign_split,
        C_cls, 0.0f
    );
}

void sparrow_launch_proto_4way_sum(
    const void* det_f, const void* p3_f, const void* p4_f, const void* p5_f, void* out_u,
    int B, int H, int W, int C, void* stream_ptr
) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    if ((C & 7) == 0) {
        const int tot_u4 = B * H * W * (C >> 3);
        sparrow_proto_4way_sum_u4_kernel<<<(tot_u4 + 255) >> 8, 256, 0, stream>>>(
            (const __half*)det_f, (const __half*)p3_f, (const __half*)p4_f, (const __half*)p5_f,
            (__half*)out_u, H, W, C, tot_u4
        );
    } else {
        const int tot_h2 = B * H * W * (C >> 1);
        sparrow_proto_4way_sum_h2_kernel<<<(tot_h2 + 255) >> 8, 256, 0, stream>>>(
            (const __half*)det_f, (const __half*)p3_f, (const __half*)p4_f, (const __half*)p5_f,
            (__half*)out_u, H, W, C, tot_h2
        );
    }
}

void sparrow_launch_fast_e2e_nms_masks(
    const void* cls_amax, const void* cls_argmax, const void* out_boxes, const void* out_logits, const void* out_coefs,
    const void* pv_ptr, void* det_out, void* coef_sel, void* masks_out,
    int B, int HW_tot, int C_cls, int pv_stride, float logit_thr, float iou_thr, float logit_mask_thr,
    void* stream_ptr
) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    sparrow_fast_nms128_kernel<<<B, 256, 0, stream>>>(
        (const __half*)cls_amax, (const uint8_t*)cls_argmax,
        (const float*)out_boxes, (const __half*)out_logits, (const __half*)out_coefs,
        (float*)det_out, (__half*)coef_sel, HW_tot, C_cls, logit_thr, iou_thr
    );
    dim3 mgrid(400, B);
    sparrow_decode_masks_tc128_kernel<<<mgrid, 128, 0, stream>>>(
        (const __half*)coef_sel, (const __half*)pv_ptr, (const float*)det_out,
        (uint8_t*)masks_out, pv_stride, logit_mask_thr
    );
}

void sparrow_launch_topk_vernier_solver_1w_fused(
    const void* pv_ptr,
    const void* g0_ptr, int64_t g0_sb, int64_t g0_sc, int64_t g0_sh, int64_t g0_sw, int H0, int W0,
    const void* g1_ptr, int64_t g1_sb, int64_t g1_sc, int64_t g1_sh, int64_t g1_sw, int H1, int W1,
    const void* g2_ptr, int64_t g2_sb, int64_t g2_sc, int64_t g2_sh, int64_t g2_sw, int H2, int W2,
    void* idx_packed_i32,
    void* out_boxes, void* out_logits, void* out_coefs, void* cls_amax,
    const void* we0_h2, const void* be0_f, const void* we2_h, const void* be2_f,
    const void* wb0_h2, const void* bb0_f, const void* wb2_h2, const void* bb2_f,
    const void* wvd_h2, const void* bvd_f, const void* wao_h2, const void* bao_f,
    const void* dfl_grid,
    const void* w_sp_t, const void* w_spm_t, const void* b0_ptr, const void* w_rms_ptr, const void* w_c_ptr,
    const void* ln_w_ptr, const void* ln_b_ptr, const void* ct_w_ptr, const void* ct_b_ptr,
    const void* w_cb0_h2, const void* b_cb0_f, const void* cbln_w, const void* cbln_b,
    const void* w_cb3_h2, const void* b_cb3_f, const void* w_cc_cls_h2, const void* b_cc_cls_f,
    const void* gs_scale_ptr,
    int B, int HW_tot, int N0, int N1, int N2,
    int K0, int K1, int K2,
    int Hp, int Wp, float scale_x, float scale_y,
    float inv_img_w, float inv_img_h, float pad_frac,
    int v_passes, int v_bins, int H_e, int H_b, int v_sign_split,
    int s_passes, int C_hid, int H_x, float ln_eps, float cbln_eps, int has_gs, int s_sign_split,
    int C_cls, float min_logit_gate, float bg_demote, int warps_mode, void* stream_ptr
) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const int k_tot = K0 + K1 + K2;
    if (k_tot <= 0) return;

    sparrow_topk_compact_3lvl_i32_kernel<<<B, 256, 0, stream>>>(
        (const __half*)cls_amax, (int32_t*)idx_packed_i32,
        HW_tot, N0, N1, N2, K0, K1, K2, min_logit_gate
    );

    const int tot_boxes = B * k_tot;
    const bool use_8w = (warps_mode == 8) || (warps_mode == 0 && B == 1 && k_tot <= 384);
    if (use_8w) {
        sparrow_vernier_solver_8w_fused_kernel<<<tot_boxes, 256, 0, stream>>>(
            (const __half*)pv_ptr,
            (const __half*)g0_ptr, g0_sb, g0_sc, g0_sh, g0_sw, H0, W0,
            (const __half*)g1_ptr, g1_sb, g1_sc, g1_sh, g1_sw, H1, W1,
            (const __half*)g2_ptr, g2_sb, g2_sc, g2_sh, g2_sw, H2, W2,
            nullptr, nullptr, nullptr, (const int32_t*)idx_packed_i32,
            (float*)out_boxes, (__half*)out_logits, (__half*)out_coefs, (__half*)cls_amax,
            (const __half2*)we0_h2, (const float*)be0_f, (const __half*)we2_h, (const float*)be2_f,
            (const __half2*)wb0_h2, (const float*)bb0_f, (const __half2*)wb2_h2, (const float*)bb2_f,
            (const __half2*)wvd_h2, (const float*)bvd_f, (const __half2*)wao_h2, (const float*)bao_f,
            (const float*)dfl_grid,
            (const float*)w_sp_t, (const float*)w_spm_t, (const float*)b0_ptr, (const float*)w_rms_ptr, (const float*)w_c_ptr,
            (const float*)ln_w_ptr, (const float*)ln_b_ptr, (const float*)ct_w_ptr, (const float*)ct_b_ptr,
            (const __half2*)w_cb0_h2, (const float*)b_cb0_f, (const float*)cbln_w, (const float*)cbln_b,
            (const __half2*)w_cb3_h2, (const float*)b_cb3_f, (const __half2*)w_cc_cls_h2, (const float*)b_cc_cls_f,
            (const float*)gs_scale_ptr,
            HW_tot, 0, N0, N0 + N1, K0, K1, K2, 0, 0, 0,
            Hp, Wp, scale_x, scale_y, inv_img_w, inv_img_h, pad_frac,
            v_passes, v_bins, H_e, H_b, v_sign_split,
            s_passes, C_hid, H_x, ln_eps, cbln_eps, has_gs, s_sign_split,
            C_cls, bg_demote
        );
    } else {
        sparrow_vernier_solver_4w_fused_kernel<<<tot_boxes, 128, 0, stream>>>(
            (const __half*)pv_ptr,
            (const __half*)g0_ptr, g0_sb, g0_sc, g0_sh, g0_sw, H0, W0,
            (const __half*)g1_ptr, g1_sb, g1_sc, g1_sh, g1_sw, H1, W1,
            (const __half*)g2_ptr, g2_sb, g2_sc, g2_sh, g2_sw, H2, W2,
            (const int32_t*)idx_packed_i32,
            (float*)out_boxes, (__half*)out_logits, (__half*)out_coefs, (__half*)cls_amax,
            (const __half2*)we0_h2, (const float*)be0_f, (const __half*)we2_h, (const float*)be2_f,
            (const __half2*)wb0_h2, (const float*)bb0_f, (const __half2*)wb2_h2, (const float*)bb2_f,
            (const __half2*)wvd_h2, (const float*)bvd_f, (const __half2*)wao_h2, (const float*)bao_f,
            (const float*)dfl_grid,
            (const float*)w_sp_t, (const float*)w_spm_t, (const float*)b0_ptr, (const float*)w_rms_ptr, (const float*)w_c_ptr,
            (const float*)ln_w_ptr, (const float*)ln_b_ptr, (const float*)ct_w_ptr, (const float*)ct_b_ptr,
            (const __half2*)w_cb0_h2, (const float*)b_cb0_f, (const float*)cbln_w, (const float*)cbln_b,
            (const __half2*)w_cb3_h2, (const float*)b_cb3_f, (const __half2*)w_cc_cls_h2, (const float*)b_cc_cls_f,
            (const float*)gs_scale_ptr,
            HW_tot, N0, N0 + N1, k_tot,
            Hp, Wp, scale_x, scale_y, inv_img_w, inv_img_h, pad_frac,
            v_passes, v_bins, H_e, H_b, v_sign_split,
            s_passes, C_hid, H_x, ln_eps, cbln_eps, has_gs, s_sign_split,
            C_cls, bg_demote
        );
    }
}

} // extern "C"

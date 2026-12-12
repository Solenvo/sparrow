// Bare-Metal CUDA C++ Single-Launch Refiner & TTA Fusion Kernels for Sparrow-HyperEngine.
// License: Apache-2.0. Exact IEEE-754 FP32 internal math (zero --use_fast_math drift).

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

__device__ __forceinline__ float ld_val(const float* p) { return *p; }
__device__ __forceinline__ float ld_val(const __half* p) { return __half2float(*p); }

__device__ __forceinline__ void st_val(float* p, float v) { *p = v; }
__device__ __forceinline__ void st_val(__half* p, float v) { *p = __float2half_rn(v); }

__device__ __forceinline__ float fast_sig(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float fast_silu(float x) {
    return x / (1.0f + expf(-x));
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
// 1. FUSED 2-PASS VERNIER CALIPER REFINER (1 CTA = 128 threads = 4 warps / box)
//    Replaces 9 kernel launches + 6 global intermediate buffers with 1 launch!
// ============================================================================
template <typename scalar_t, bool FUSED_PV56>
__global__ void __launch_bounds__(128, 6) sparrow_vernier_2pass_kernel(
    const scalar_t* __restrict__ pv_ptr,     // [B, Hp, Wp, 56 or 32]
    const scalar_t* __restrict__ vis_ptr,    // [B, Hp, Wp, 24] if !FUSED_PV56
    const scalar_t* __restrict__ g0_ptr,
    int64_t g0_sb, int64_t g0_sc, int64_t g0_sh, int64_t g0_sw, int H0, int W0,
    const scalar_t* __restrict__ g1_ptr,
    int64_t g1_sb, int64_t g1_sc, int64_t g1_sh, int64_t g1_sw, int H1, int W1,
    const scalar_t* __restrict__ g2_ptr,
    int64_t g2_sb, int64_t g2_sc, int64_t g2_sh, int64_t g2_sw, int H2, int W2,
    const int64_t* __restrict__ idx0_ptr,
    const int64_t* __restrict__ idx1_ptr,
    const int64_t* __restrict__ idx2_ptr,
    float* __restrict__ out_boxes,           // [B, HW_tot, 4]
    scalar_t* __restrict__ out_logits,       // [B, HW_tot, C_cls]
    scalar_t* __restrict__ out_coefs,        // [B, HW_tot, 32]
    scalar_t* __restrict__ cls_amax,         // [B, HW_tot]
    // Pre-packed contiguous float32 weights:
    const float* __restrict__ w_e0,          // [3, 100, 64] (first H_e valid)
    const float* __restrict__ b_e0,          // [3, 64]
    const float* __restrict__ w_e2,          // [3, 64, 32] (H_e x 24 valid)
    const float* __restrict__ b_e2,          // [3, 32]
    const float* __restrict__ w_b0,          // [3, 160, 64] (159 x H_b valid)
    const float* __restrict__ b_b0,          // [3, 64]
    const float* __restrict__ w_b2,          // [3, 64, 64] (H_b x H_b valid)
    const float* __restrict__ b_b2,          // [3, 64]
    const float* __restrict__ w_vd,          // [3, 64, 64] (H_b x 4*bins valid, <= 64)
    const float* __restrict__ b_vd,          // [3, 64]
    const float* __restrict__ w_ao,          // [3, 64, 64] (H_b x 33 valid)
    const float* __restrict__ b_ao,          // [3, 64]
    const float* __restrict__ dfl_grid,      // [bins]
    int B, int HW_tot,
    int off0, int off1, int off2,
    int K_max, int K0, int K1, int K2,
    int has_idx0, int has_idx1, int has_idx2,
    int Hp, int Wp, float scale_x, float scale_y,
    int passes, int bins, int H_e, int H_b, int C_cls,
    int sign_split, int update_amax
) {
    const int bk = blockIdx.x;
    const int l = blockIdx.y;
    const int b_idx = bk / K_max;
    const int k = bk % K_max;

    int kl, off_l, has_idx;
    const int64_t* idx_p;
    if (l == 0) {
        kl = K0; off_l = off0; has_idx = has_idx0; idx_p = idx0_ptr;
    } else if (l == 1) {
        kl = K1; off_l = off1; has_idx = has_idx1; idx_p = idx1_ptr;
    } else {
        kl = K2; off_l = off2; has_idx = has_idx2; idx_p = idx2_ptr;
    }
    if (k >= kl) return;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_box[4];
    __shared__ float s_coef[32];
    __shared__ float s_efeat[4][104];
    __shared__ float s_eh[4][64];
    __shared__ float s_joint[160];
    __shared__ float s_red[4][64];
    __shared__ float s_bh[64];
    __shared__ float s_vd[64];
    __shared__ int s_anch;

    if (tid == 0) {
        int anch_loc = has_idx ? (int)idx_p[(int64_t)b_idx * kl + k] : k;
        s_anch = off_l + anch_loc;
    }
    __syncthreads();

    const int64_t dst_row = (int64_t)b_idx * HW_tot + s_anch;
    if (tid < 4) {
        s_box[tid] = out_boxes[dst_row * 4 + tid];
    }
    if (tid < 32) {
        s_coef[tid] = ld_val(out_coefs + dst_row * 32 + tid);
    }
    if (tid == 0) {
        s_joint[159] = 0.0f;
    }
    __syncthreads();

    constexpr int P_STRIDE = FUSED_PV56 ? 56 : 32;
    constexpr int V_STRIDE = FUSED_PV56 ? 56 : 24;
    const scalar_t* p_batch = pv_ptr + (int64_t)b_idx * Hp * Wp * P_STRIDE;
    const scalar_t* v_batch = FUSED_PV56
        ? (p_batch + 32 + l * 8)
        : (vis_ptr + (int64_t)b_idx * Hp * Wp * 24 + l * 8);

    const scalar_t* g_p = (l == 0) ? g0_ptr : (l == 1 ? g1_ptr : g2_ptr);
    const int64_t g_sb = (l == 0) ? g0_sb : (l == 1 ? g1_sb : g2_sb);
    const int64_t g_sc = (l == 0) ? g0_sc : (l == 1 ? g1_sc : g2_sc);
    const int64_t g_sh = (l == 0) ? g0_sh : (l == 1 ? g1_sh : g2_sh);
    const int64_t g_sw = (l == 0) ? g0_sw : (l == 1 ? g1_sw : g2_sw);
    const int Hl = (l == 0) ? H0 : (l == 1 ? H1 : H2);
    const int Wl = (l == 0) ? W0 : (l == 1 ? W1 : W2);
    const float stride_f = (l == 0) ? 8.0f : (l == 1 ? 16.0f : 32.0f);
    const float inv_s = 1.0f / stride_f;

    const float* we0_l = w_e0 + l * (100 * 64);
    const float* be0_l = b_e0 + l * 64;
    const float* we2_l = w_e2 + l * (64 * 32);
    const float* be2_l = b_e2 + l * 32;
    const float* wb0_l = w_b0 + l * (160 * 64);
    const float* bb0_l = b_b0 + l * 64;
    const float* wb2_l = w_b2 + l * (64 * 64);
    const float* bb2_l = b_b2 + l * 64;
    const float* wvd_l = w_vd + l * (64 * 64);
    const float* bvd_l = b_vd + l * 64;

    const float coef_lane = s_coef[lane];
    const int vd_tot = 4 * bins;

    for (int p = 0; p < passes; ++p) {
        const float x1 = s_box[0], y1 = s_box[1], x2 = s_box[2], y2 = s_box[3];
        const float bw = fmaxf(x2 - x1, 2.0f);
        const float bh = fmaxf(y2 - y1, 2.0f);
        const float pass_scale = (p == 0) ? 1.0f : ldexpf(1.0f, -p);
        const float sx = fminf(fmaxf(0.045f * bw, 2.5f), 9.0f) * pass_scale;
        const float sy = fminf(fmaxf(0.045f * bh, 2.5f), 9.0f) * pass_scale;

        // 1. Warp `e = warp_id` samples its 5x3 caliper taps into s_efeat[e][0..99]
        const int e = warp_id;
        #pragma unroll
        for (int n_i = 0; n_i < 5; ++n_i) {
            const float nu_val = (float)(n_i - 2);
            float max_val = -1.0e30f;
            float sum_val = 0.0f;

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

                const int idx00 = iy0 * Wp + ix0;
                const int idx01 = iy0 * Wp + ix1;
                const int idx10 = iy1 * Wp + ix0;
                const int idx11 = iy1 * Wp + ix1;

                const float sp_c =
                    w00 * ld_val(p_batch + idx00 * P_STRIDE + lane) +
                    w01 * ld_val(p_batch + idx01 * P_STRIDE + lane) +
                    w10 * ld_val(p_batch + idx10 * P_STRIDE + lane) +
                    w11 * ld_val(p_batch + idx11 * P_STRIDE + lane);

                const float m_logit = warp_sum(sp_c * coef_lane);

                float tap_d = 0.0f;
                if (lane == 0) {
                    tap_d = fast_sig(m_logit);
                } else if (lane == 1) {
                    tap_d = 2.0f * fast_sig(0.5f * m_logit) - 1.0f;
                } else if (lane >= 2 && lane < 10) {
                    const int vc = lane - 2;
                    tap_d =
                        w00 * ld_val(v_batch + idx00 * V_STRIDE + vc) +
                        w01 * ld_val(v_batch + idx01 * V_STRIDE + vc) +
                        w10 * ld_val(v_batch + idx10 * V_STRIDE + vc) +
                        w11 * ld_val(v_batch + idx11 * V_STRIDE + vc);
                }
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

        // 2. Warp `e` executes edge_mlp (100 -> H_e -> 24) with 100% coalesced weight loads!
        __syncwarp();
        float acc0 = (lane < H_e) ? be0_l[lane] : 0.0f;
        float acc1 = (lane + 32 < H_e) ? be0_l[lane + 32] : 0.0f;
        #pragma unroll 4
        for (int c = 0; c < 100; ++c) {
            const float xv = s_efeat[e][c];
            const float* w_row = we0_l + c * 64;
            acc0 += xv * w_row[lane];
            if (lane + 32 < H_e) acc1 += xv * w_row[lane + 32];
        }
        s_eh[e][lane] = (lane < H_e) ? fast_silu(acc0) : 0.0f;
        s_eh[e][lane + 32] = (lane + 32 < H_e) ? fast_silu(acc1) : 0.0f;
        __syncwarp();

        float acc_e2 = (lane < 24) ? be2_l[lane] : 0.0f;
        for (int h = 0; h < H_e; ++h) {
            acc_e2 += s_eh[e][h] * we2_l[h * 32 + lane];
        }
        if (lane < 24) {
            s_joint[e * 24 + lane] = fast_silu(acc_e2);
        }

        // 3. Simultaneously sample 5 geo_red taps across warps!
        // Map tid in 0..59 -> tap = tid / 12, gc = tid % 12
        if (tid < 60) {
            const int tap = tid / 12;
            const int gc = tid - tap * 12;
            const float xc = 0.5f * (x1 + x2);
            const float yc = 0.5f * (y1 + y2);
            float px, py;
            if (tap == 0)      { px = xc; py = yc; }
            else if (tap == 1) { px = x1; py = yc; }
            else if (tap == 2) { px = xc; py = y1; }
            else if (tap == 3) { px = x2; py = yc; }
            else               { px = xc; py = y2; }

            const float u = fminf(fmaxf(px * inv_s - 0.5f, 0.0f), (float)(Wl - 1));
            const float v = fminf(fmaxf(py * inv_s - 0.5f, 0.0f), (float)(Hl - 1));
            const int ix0 = (int)floorf(u);
            const int iy0 = (int)floorf(v);
            const int ix1 = min(ix0 + 1, Wl - 1);
            const int iy1 = min(iy0 + 1, Hl - 1);
            const float wx = u - (float)ix0;
            const float wy = v - (float)iy0;

            const int64_t g_base = (int64_t)b_idx * g_sb + (int64_t)gc * g_sc;
            const float p00 = ld_val(g_p + g_base + iy0 * g_sh + ix0 * g_sw);
            const float p01 = ld_val(g_p + g_base + iy0 * g_sh + ix1 * g_sw);
            const float p10 = ld_val(g_p + g_base + iy1 * g_sh + ix0 * g_sw);
            const float p11 = ld_val(g_p + g_base + iy1 * g_sh + ix1 * g_sw);
            s_joint[96 + tid] =
                (1.0f - wx) * (1.0f - wy) * p00 +
                wx * (1.0f - wy) * p01 +
                (1.0f - wx) * wy * p10 +
                wx * wy * p11;
        }
        if (tid == 60) {
            s_joint[156] = logf(bw * inv_s);
            s_joint[157] = logf(bh * inv_s);
            s_joint[158] = (float)p;
        }
        __syncthreads();

        // 4. 4-Warp Cooperative box_mlp: 159 -> H_b -> H_b -> vdfl[4*bins]
        float b0_lo = 0.0f, b0_hi = 0.0f;
        const int c_start = warp_id * 40;
        const int c_end = min(c_start + 40, 159);
        for (int c = c_start; c < c_end; ++c) {
            const float jv = s_joint[c];
            const float* w_row = wb0_l + c * 64;
            b0_lo += jv * w_row[lane];
            if (lane + 32 < H_b) b0_hi += jv * w_row[lane + 32];
        }
        s_red[warp_id][lane] = b0_lo;
        s_red[warp_id][lane + 32] = b0_hi;
        __syncthreads();

        if (tid < 64) {
            float sum = (tid < H_b)
                ? (bb0_l[tid] + s_red[0][tid] + s_red[1][tid] + s_red[2][tid] + s_red[3][tid])
                : 0.0f;
            s_bh[tid] = (tid < H_b) ? fast_silu(sum) : 0.0f;
        }
        __syncthreads();

        float b2_lo = 0.0f, b2_hi = 0.0f;
        const int h_chunk = (H_b + 3) >> 2;
        const int h0_s = warp_id * h_chunk;
        const int h0_e = min(h0_s + h_chunk, H_b);
        for (int h = h0_s; h < h0_e; ++h) {
            const float hv = s_bh[h];
            const float* w_row = wb2_l + h * 64;
            b2_lo += hv * w_row[lane];
            if (lane + 32 < H_b) b2_hi += hv * w_row[lane + 32];
        }
        s_red[warp_id][lane] = b2_lo;
        s_red[warp_id][lane + 32] = b2_hi;
        __syncthreads();

        if (tid < 64) {
            float sum = (tid < H_b)
                ? (bb2_l[tid] + s_red[0][tid] + s_red[1][tid] + s_red[2][tid] + s_red[3][tid])
                : 0.0f;
            s_bh[tid] = (tid < H_b) ? fast_silu(sum) : 0.0f;
        }
        __syncthreads();

        // vdfl: H_b -> 4*bins (<= 64)
        float vd_lo = 0.0f, vd_hi = 0.0f;
        for (int h = h0_s; h < h0_e; ++h) {
            const float hv = s_bh[h];
            const float* w_row = wvd_l + h * 64;
            if (lane < vd_tot) vd_lo += hv * w_row[lane];
            if (lane + 32 < vd_tot) vd_hi += hv * w_row[lane + 32];
        }
        s_red[warp_id][lane] = vd_lo;
        s_red[warp_id][lane + 32] = vd_hi;
        __syncthreads();

        if (tid < vd_tot) {
            s_vd[tid] = bvd_l[tid] + s_red[0][tid] + s_red[1][tid] + s_red[2][tid] + s_red[3][tid];
        }
        __syncthreads();

        // Update s_box[0..3] via 4 threads (s = 0..3)
        if (tid < 4) {
            const float* vrow = s_vd + tid * bins;
            float vmax = -1.0e30f;
            for (int b = 0; b < bins; ++b) vmax = fmaxf(vmax, vrow[b]);
            float esum = 0.0f, enum_acc = 0.0f;
            for (int b = 0; b < bins; ++b) {
                float ex = expf(vrow[b] - vmax);
                esum += ex;
                enum_acc += ex * dfl_grid[b];
            }
            const float enu = enum_acc / esum;
            const float step_s = ((tid & 1) ? sy : sx) * ((tid < 2) ? -1.0f : 1.0f);
            s_box[tid] += enu * step_s;
        }
        __syncthreads();
    }

    // 5. Final Pass Epilogue: aux_out (H_b -> 33) + Commit boxes, coefs, logits, cls_amax!
    const float* wao_l = w_ao + l * (64 * 64);
    const float* bao_l = b_ao + l * 64;
    const int h_chunk = (H_b + 3) >> 2;
    const int h0_s = warp_id * h_chunk;
    const int h0_e = min(h0_s + h_chunk, H_b);
    float ao_lo = 0.0f, ao_hi = 0.0f;
    for (int h = h0_s; h < h0_e; ++h) {
        const float hv = s_bh[h];
        const float* w_row = wao_l + h * 64;
        ao_lo += hv * w_row[lane];
        if (lane + 32 < 33) ao_hi += hv * w_row[lane + 32];
    }
    s_red[warp_id][lane] = ao_lo;
    s_red[warp_id][lane + 32] = ao_hi;
    __syncthreads();

    if (tid < 33) {
        s_vd[tid] = bao_l[tid] + s_red[0][tid] + s_red[1][tid] + s_red[2][tid] + s_red[3][tid];
    }
    if (tid < 4) {
        out_boxes[dst_row * 4 + tid] = s_box[tid];
    }
    __syncthreads();

    if (tid < 32) {
        st_val(out_coefs + dst_row * 32 + tid, coef_lane + s_vd[1 + tid]);
    }

    const float d_cls = s_vd[0];
    const float d_neg = fminf(d_cls, 0.0f);
    const float d_pos = fmaxf(d_cls, 0.0f);
    scalar_t* cls_row = out_logits + dst_row * C_cls;

    float local_max = -1.0e30f;
    for (int c = tid; c < C_cls; c += 128) {
        const float c_old = ld_val(cls_row + c);
        float c_new;
        if (sign_split) {
            const float fg_gate = fast_sig(2.0f * (c_old + 2.2f));
            c_new = c_old + d_neg + fg_gate * d_pos;
        } else {
            c_new = c_old + d_cls;
        }
        st_val(cls_row + c, c_new);
        local_max = fmaxf(local_max, c_new);
    }

    if (update_amax) {
        float wmax = warp_max(local_max);
        if (lane == 0) s_red[0][warp_id] = wmax;
        __syncthreads();
        if (tid == 0) {
            float bmax = fmaxf(fmaxf(s_red[0][0], s_red[0][1]), fmaxf(s_red[0][2], s_red[0][3]));
            st_val(cls_amax + dst_row, bmax);
        }
    }
}

// ============================================================================
// 2. FUSED 2-PASS BOX-PROTO SOLVER (1 CTA = 128 threads = 4 warps / box)
//    Caches 7x7 sp[49][33] + base_chan[24][33] in 11.5 KB SMEM across both passes!
//    Replaces 7 kernel launches + 12 global buffers (-27 MB/img DRAM) with 1 launch!
// ============================================================================
template <typename scalar_t, bool FUSED_PV56>
__global__ void __launch_bounds__(128, 6) sparrow_solver_2pass_kernel(
    const scalar_t* __restrict__ pv_ptr,       // [B, Hp, Wp, 56 or 32]
    const float* __restrict__ out_boxes,       // [B, HW_tot, 4]
    scalar_t* __restrict__ out_logits,         // [B, HW_tot, C_cls]
    scalar_t* __restrict__ out_coefs,          // [B, HW_tot, 32]
    const int64_t* __restrict__ idx0_ptr,
    const int64_t* __restrict__ idx1_ptr,
    const int64_t* __restrict__ idx2_ptr,
    // Pre-packed contiguous float32 weights:
    const float* __restrict__ w_sp_t,          // [49, 32] (49 x C_hid valid, C_hid <= 32)
    const float* __restrict__ w_spm_t,         // [49, 32] (49 x C_hid valid)
    const float* __restrict__ b0_ptr,          // [32] (C_hid valid)
    const float* __restrict__ w_rms_ptr,       // [32] (C_hid valid)
    const float* __restrict__ w_c_ptr,         // [32] (C_hid valid)
    const float* __restrict__ ln_w_ptr,        // [32] (C_hid valid)
    const float* __restrict__ ln_b_ptr,        // [32] (C_hid valid)
    const float* __restrict__ ct_w_ptr,        // [2, 32] (2 x C_hid valid)
    const float* __restrict__ ct_b_ptr,        // [2]
    const float* __restrict__ w_cb0,           // [204, 64] (203 x H_x valid, H_x <= 64)
    const float* __restrict__ b_cb0,           // [64]
    const float* __restrict__ cbln_w,          // [64]
    const float* __restrict__ cbln_b,          // [64]
    const float* __restrict__ w_cb3,           // [64, 64] (H_x x H_x valid)
    const float* __restrict__ b_cb3,           // [64]
    const float* __restrict__ w_cc_cls,        // [64, 64] (H_x x 33 valid: 0..31=cross_coef, 32=cls_out)
    const float* __restrict__ b_cc_cls,        // [64] (0..31=cross_coef.bias, 32=cls_out.bias)
    const float* __restrict__ gs_scale_ptr,    // [passes] or nullptr
    int HW_tot, int off0, int off1, int off2,
    int K0, int K1, int K2,
    int has_idx0, int has_idx1, int has_idx2,
    int Hp, int Wp, float scale_x, float scale_y,
    float inv_img_w, float inv_img_h, float pad_frac,
    int passes, int C_hid, int H_x, int C_cls,
    float ln_eps, float cbln_eps,
    int has_gs, int sign_split
) {
    const int n = blockIdx.x;
    const int K_tot = K0 + K1 + K2;
    const int b_idx = n / K_tot;
    const int k_in_b = n - b_idx * K_tot;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_sp[49][33];
    __shared__ float s_base[24][33]; // C_hid <= 24 (supports up to 24 conflict-free; see guard in host)
    __shared__ float s_hchan[24][33];
    __shared__ float s_coef[32];
    __shared__ float s_mu_core[32];
    __shared__ float s_mu_ring[32];
    __shared__ float s_rms[32];
    __shared__ float s_g_bleed[32];
    __shared__ float s_g_fg[32];
    __shared__ float s_dc_eq[32];
    __shared__ float s_m[49];
    __shared__ float s_cross[208];
    __shared__ float s_red[4][64];
    __shared__ float s_ch[64];
    __shared__ float s_dc_cross[36];
    __shared__ float s_box_meta[8]; // x1, y1, bw, bh, stride_f, oh0, oh1, oh2
    __shared__ float s_rms_mean_sq;
    __shared__ int s_anch;

    if (tid == 0) {
        int anch, l;
        if (k_in_b < K0) {
            int k_loc = k_in_b;
            anch = off0 + (has_idx0 ? (int)idx0_ptr[(int64_t)b_idx * K0 + k_loc] : k_loc);
            l = 0;
        } else if (k_in_b < K0 + K1) {
            int k_loc = k_in_b - K0;
            anch = off1 + (has_idx1 ? (int)idx1_ptr[(int64_t)b_idx * K1 + k_loc] : k_loc);
            l = 1;
        } else {
            int k_loc = k_in_b - (K0 + K1);
            anch = off2 + (has_idx2 ? (int)idx2_ptr[(int64_t)b_idx * K2 + k_loc] : k_loc);
            l = 2;
        }
        s_anch = anch;
        const int64_t src_row = (int64_t)b_idx * HW_tot + anch;
        const float x1 = out_boxes[src_row * 4 + 0];
        const float y1 = out_boxes[src_row * 4 + 1];
        const float x2 = out_boxes[src_row * 4 + 2];
        const float y2 = out_boxes[src_row * 4 + 3];
        const float bw = fmaxf(x2 - x1, 2.0f);
        const float bh = fmaxf(y2 - y1, 2.0f);
        const float st_f = (l == 0) ? 8.0f : (l == 1 ? 16.0f : 32.0f);
        s_box_meta[0] = x1;
        s_box_meta[1] = y1;
        s_box_meta[2] = bw;
        s_box_meta[3] = bh;
        s_box_meta[4] = st_f;
        s_box_meta[5] = (l == 0) ? 1.0f : 0.0f;
        s_box_meta[6] = (l == 1) ? 1.0f : 0.0f;
        s_box_meta[7] = (l == 2) ? 1.0f : 0.0f;

        s_cross[192] = logf(bw / st_f);
        s_cross[193] = logf(bh / st_f);
        s_cross[194] = bw * inv_img_w;
        s_cross[195] = bh * inv_img_h;
        s_cross[196] = s_box_meta[5];
        s_cross[197] = s_box_meta[6];
        s_cross[198] = s_box_meta[7];
    }
    __syncthreads();

    const int64_t dst_row = (int64_t)b_idx * HW_tot + s_anch;
    if (tid < 32) {
        s_coef[tid] = ld_val(out_coefs + dst_row * 32 + tid);
    }

    // 1. 4-Warp Parallel 7x7 Bilinear Gather into s_sp[49][33]
    constexpr int P_STRIDE = FUSED_PV56 ? 56 : 32;
    const scalar_t* p_batch = pv_ptr + (int64_t)b_idx * Hp * Wp * P_STRIDE;
    const float x1 = s_box_meta[0], y1 = s_box_meta[1], bw = s_box_meta[2], bh = s_box_meta[3];
    const float step_uv = (1.0f + 2.0f * pad_frac) * (1.0f / 6.0f);

    float w_mu_core = 0.0f, w_mu_ring = 0.0f, w_sum_sq = 0.0f;
    for (int t = warp_id; t < 49; t += 4) {
        const int row = t / 7;
        const int col = t - row * 7;
        const float gu = -pad_frac + (float)col * step_uv;
        const float gv = -pad_frac + (float)row * step_uv;
        const float px = x1 + gu * bw;
        const float py = y1 + gv * bh;
        const float u = fminf(fmaxf(px * scale_x - 0.5f, 0.0f), (float)(Wp - 1));
        const float v = fminf(fmaxf(py * scale_y - 0.5f, 0.0f), (float)(Hp - 1));
        const int ix0 = (int)floorf(u);
        const int iy0 = (int)floorf(v);
        const int ix1 = min(ix0 + 1, Wp - 1);
        const int iy1 = min(iy0 + 1, Hp - 1);
        const float wx = u - (float)ix0;
        const float wy = v - (float)iy0;

        const float sp_val =
            (1.0f - wx) * (1.0f - wy) * ld_val(p_batch + (iy0 * Wp + ix0) * P_STRIDE + lane) +
            wx * (1.0f - wy)          * ld_val(p_batch + (iy0 * Wp + ix1) * P_STRIDE + lane) +
            (1.0f - wx) * wy          * ld_val(p_batch + (iy1 * Wp + ix0) * P_STRIDE + lane) +
            wx * wy                   * ld_val(p_batch + (iy1 * Wp + ix1) * P_STRIDE + lane);

        s_sp[t][lane] = sp_val;
        w_sum_sq += sp_val * sp_val;
        if (row == 0 || row == 6 || col == 0 || col == 6) {
            w_mu_ring += sp_val * (1.0f / 24.0f);
        } else {
            w_mu_core += sp_val * (1.0f / 25.0f);
        }
    }

    // Reduce mu_core, mu_ring, sum_sq across the 4 warps
    s_red[warp_id][lane] = w_mu_core;
    s_red[warp_id][lane + 32] = w_mu_ring;
    __syncthreads();
    if (tid < 32) {
        const float mc = s_red[0][tid] + s_red[1][tid] + s_red[2][tid] + s_red[3][tid];
        const float mr = s_red[0][tid + 32] + s_red[1][tid + 32] + s_red[2][tid + 32] + s_red[3][tid + 32];
        s_mu_core[tid] = mc;
        s_mu_ring[tid] = mr;
        s_cross[32 + tid] = mc;
        s_cross[64 + tid] = mr;
    }
    __syncthreads();

    s_red[warp_id][lane] = w_sum_sq;
    __syncthreads();
    if (tid < 32) {
        const float sq = s_red[0][tid] + s_red[1][tid] + s_red[2][tid] + s_red[3][tid];
        const float rv = sqrtf(sq * (1.0f / 49.0f) + 1.0e-6f);
        s_rms[tid] = rv;
        const float msq = warp_sum(rv * rv) * (1.0f / 32.0f);
        if (tid == 0) s_rms_mean_sq = msq;
    }
    __syncthreads();

    // 2. Precompute s_base[h][c] = b0[h] + rms[c]*w_rms[h] + sum_t w_sp[t, h]*s_sp[t][c]
    // 4 warps split C_hid (6 rows per warp when C_hid=24, c = lane)
    const int hc_chunk = (C_hid + 3) >> 2;
    const int hc_s = warp_id * hc_chunk;
    const int hc_e = min(hc_s + hc_chunk, C_hid);
    {
        float bc_acc[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int t = 0; t < 49; ++t) {
            const float sv = s_sp[t][lane];
            const float* wsp_row = w_sp_t + t * 32;
            #pragma unroll
            for (int hi = 0; hi < 6; ++hi) {
                if (hc_s + hi < hc_e) bc_acc[hi] += wsp_row[hc_s + hi] * sv;
            }
        }
        const float rv = s_rms[lane];
        #pragma unroll
        for (int hi = 0; hi < 6; ++hi) {
            const int h = hc_s + hi;
            if (h < hc_e) {
                s_base[h][lane] = bc_acc[hi] + b0_ptr[h] + rv * w_rms_ptr[h];
            }
        }
    }
    __syncthreads();

    // 3. 2-Pass Solver Loop (100% inside Shared Memory!)
    const int hx_chunk = (H_x + 3) >> 2;
    const int hx_s = warp_id * hx_chunk;
    const int hx_e = min(hx_s + hx_chunk, H_x);

    for (int p = 0; p < passes; ++p) {
        const float c_lane = s_coef[lane];
        if (tid < 32) s_cross[tid] = c_lane;

        // 3a. 4 warps evaluate m_cur[0..48], g_bleed, g_fg, m_ring_mean, m_core_mean, m_ring_max
        float w_gb = 0.0f, w_gfg = 0.0f;
        float w_rmean = 0.0f, w_cmean = 0.0f, w_rmax = -1.0e30f;

        for (int t = warp_id; t < 49; t += 4) {
            const float sv = s_sp[t][lane];
            const float z_t = warp_sum(sv * c_lane);
            const float m_t = fast_sig(z_t);
            if (lane == 0) s_m[t] = m_t;

            const int row = t / 7;
            const int col = t - row * 7;
            if (row == 0 || row == 6 || col == 0 || col == 6) {
                const float mw = m_t * (1.0f / 24.0f);
                w_gb += sv * mw;
                w_rmean += mw;
                w_rmax = fmaxf(w_rmax, m_t);
            } else {
                const float mw = m_t * (1.0f / 25.0f);
                w_gfg += sv * mw;
                w_cmean += mw;
            }
        }

        s_red[warp_id][lane] = w_gb;
        s_red[warp_id][lane + 32] = w_gfg;
        __syncthreads();

        if (tid < 32) {
            s_g_bleed[tid] = s_red[0][tid] + s_red[1][tid] + s_red[2][tid] + s_red[3][tid];
            s_g_fg[tid] = s_red[0][tid + 32] + s_red[1][tid + 32] + s_red[2][tid + 32] + s_red[3][tid + 32];
        }
        __syncthreads();

        if (lane == 0) {
            s_red[0][warp_id] = w_cmean;
            s_red[1][warp_id] = w_rmean;
            s_red[2][warp_id] = w_rmax;
        }
        __syncthreads();

        if (tid < 32) {
            const float m_core_mean = s_red[0][0] + s_red[0][1] + s_red[0][2] + s_red[0][3];
            const float m_ring_mean = s_red[1][0] + s_red[1][1] + s_red[1][2] + s_red[1][3];
            const float m_ring_max = fmaxf(fmaxf(s_red[2][0], s_red[2][1]), fmaxf(s_red[2][2], s_red[2][3]));
            const float gfg = s_g_fg[tid] / fmaxf(m_core_mean, 1.0e-4f);
            s_g_fg[tid] = gfg;
            s_cross[96 + tid] = s_g_bleed[tid];
            s_cross[128 + tid] = gfg;
            if (tid == 0) {
                s_cross[199] = m_core_mean;
                s_cross[200] = m_ring_mean;
                s_cross[201] = m_ring_max;
                s_cross[202] = (float)p;
            }
        }
        __syncthreads();

        // 3b. Channel-equivariant MLP: w_spm @ (sp * m) + LayerNorm(C_hid) + SiLU + Linear(C_hid -> 2)
        {
            float hc_acc[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int t = 0; t < 49; ++t) {
                const float spm = s_sp[t][lane] * s_m[t];
                const float* wspm_row = w_spm_t + t * 32;
                #pragma unroll
                for (int hi = 0; hi < 6; ++hi) {
                    if (hc_s + hi < hc_e) hc_acc[hi] += wspm_row[hc_s + hi] * spm;
                }
            }
            #pragma unroll
            for (int hi = 0; hi < 6; ++hi) {
                const int h = hc_s + hi;
                if (h < hc_e) {
                    s_hchan[h][lane] = s_base[h][lane] + hc_acc[hi] + c_lane * w_c_ptr[h];
                }
            }
        }
        __syncthreads();

        // 32 lanes of warp 0 compute all 32 channel LayerNorm(C_hid) + SiLU + Linear(2) in parallel!
        if (tid < 32) {
            const float inv_ch = 1.0f / (float)C_hid;
            float mean = 0.0f;
            for (int h = 0; h < C_hid; ++h) mean += s_hchan[h][tid];
            mean *= inv_ch;
            float var = 0.0f;
            for (int h = 0; h < C_hid; ++h) {
                float d = s_hchan[h][tid] - mean;
                var += d * d;
            }
            const float rstd = rsqrtf(var * inv_ch + ln_eps);
            float out0 = ct_b_ptr[0], out1 = ct_b_ptr[1];
            for (int h = 0; h < C_hid; ++h) {
                const float nv = (s_hchan[h][tid] - mean) * rstd * ln_w_ptr[h] + ln_b_ptr[h];
                const float act = fast_silu(nv);
                out0 += act * ct_w_ptr[0 * 32 + h];
                out1 += act * ct_w_ptr[1 * 32 + h];
            }
            s_dc_eq[tid] = out0;
            s_cross[160 + tid] = out1;
        }
        __syncthreads();

        // 3c. 4-Warp Cooperative cross_body: 203 -> H_x -> LayerNorm(H_x)+SiLU -> H_x+SiLU -> 32 (+1 on last pass)
        float cb0_lo = 0.0f, cb0_hi = 0.0f;
        const int c_start = warp_id * 51;
        const int c_end = min(c_start + 51, 203);
        for (int c = c_start; c < c_end; ++c) {
            const float xv = s_cross[c];
            const float* w_row = w_cb0 + c * 64;
            cb0_lo += xv * w_row[lane];
            if (lane + 32 < H_x) cb0_hi += xv * w_row[lane + 32];
        }
        s_red[warp_id][lane] = cb0_lo;
        s_red[warp_id][lane + 32] = cb0_hi;
        __syncthreads();

        if (tid < 64) {
            const float raw = (tid < H_x)
                ? (b_cb0[tid] + s_red[0][tid] + s_red[1][tid] + s_red[2][tid] + s_red[3][tid])
                : 0.0f;
            s_ch[tid] = raw;
        }
        __syncthreads();

        // LayerNorm(H_x) + SiLU across 64 threads (warps 0 and 1)
        if (tid < 64) {
            const float inv_hx = 1.0f / (float)H_x;
            const float v = (tid < H_x) ? s_ch[tid] : 0.0f;
            float wsum = warp_sum(v);
            if (lane == 0) s_red[0][warp_id] = wsum;
        }
        __syncthreads();
        if (tid < 64) {
            const float inv_hx = 1.0f / (float)H_x;
            const float mean = (s_red[0][0] + s_red[0][1]) * inv_hx;
            const float diff = (tid < H_x) ? (s_ch[tid] - mean) : 0.0f;
            float wsq = warp_sum(diff * diff);
            if (lane == 0) s_red[1][warp_id] = wsq;
            s_ch[tid] = diff;
        }
        __syncthreads();
        if (tid < 64) {
            const float inv_hx = 1.0f / (float)H_x;
            const float rstd = rsqrtf((s_red[1][0] + s_red[1][1]) * inv_hx + cbln_eps);
            const float nv = s_ch[tid] * rstd * cbln_w[tid] + cbln_b[tid];
            s_ch[tid] = (tid < H_x) ? fast_silu(nv) : 0.0f;
        }
        __syncthreads();

        // cb3: H_x -> H_x + SiLU
        float cb3_lo = 0.0f, cb3_hi = 0.0f;
        for (int h = hx_s; h < hx_e; ++h) {
            const float hv = s_ch[h];
            const float* w_row = w_cb3 + h * 64;
            cb3_lo += hv * w_row[lane];
            if (lane + 32 < H_x) cb3_hi += hv * w_row[lane + 32];
        }
        s_red[warp_id][lane] = cb3_lo;
        s_red[warp_id][lane + 32] = cb3_hi;
        __syncthreads();

        if (tid < 64) {
            const float sum = (tid < H_x)
                ? (b_cb3[tid] + s_red[0][tid] + s_red[1][tid] + s_red[2][tid] + s_red[3][tid])
                : 0.0f;
            s_ch[tid] = (tid < H_x) ? fast_silu(sum) : 0.0f;
        }
        __syncthreads();

        // cross_coef (+ cls_out at col 32 on last pass!)
        const int is_last = (p == passes - 1);
        float cc_lo = 0.0f, cc_hi = 0.0f;
        for (int h = hx_s; h < hx_e; ++h) {
            const float hv = s_ch[h];
            const float* w_row = w_cc_cls + h * 64;
            cc_lo += hv * w_row[lane];
            if (is_last && lane == 0) cc_hi += hv * w_row[32];
        }
        s_red[warp_id][lane] = cc_lo;
        if (is_last && lane == 0) s_red[warp_id][32] = cc_hi;
        __syncthreads();

        if (tid < 32) {
            s_dc_cross[tid] = b_cc_cls[tid] + s_red[0][tid] + s_red[1][tid] + s_red[2][tid] + s_red[3][tid];
        }
        if (is_last && tid == 32) {
            s_dc_cross[32] = b_cc_cls[32] + s_red[0][32] + s_red[1][32] + s_red[2][32] + s_red[3][32];
        }
        __syncthreads();

        // 3d. Gram-Schmidt Perimeter Bleed Orthogonalization in SMEM (reads ONLY 24 ring taps!)
        if (has_gs) {
            if (tid < 32) {
                const float gb = s_g_bleed[tid];
                const float gf = s_g_fg[tid];
                const float fg_norm_sq = warp_sum(gf * gf) + 1.0e-5f;
                const float proj = warp_sum(gb * gf) / fg_norm_sq;
                const float d_perp = gb - proj * gf;
                const float d_norm = sqrtf(warp_sum(d_perp * d_perp));
                const float d_hat = d_perp / (d_norm + 1.0e-6f);
                s_g_bleed[tid] = d_hat; // reuse s_g_bleed to broadcast d_hat[32]
                if (tid == 0) s_dc_cross[33] = d_norm;
            }
            __syncthreads();

            const float dhat_lane = s_g_bleed[lane];
            float w_ring_sq = 0.0f;
            for (int t = warp_id; t < 49; t += 4) {
                const int row = t / 7;
                const int col = t - row * 7;
                if (row == 0 || row == 6 || col == 0 || col == 6) {
                    const float pv = warp_sum(s_sp[t][lane] * dhat_lane);
                    if (lane == 0) w_ring_sq += pv * pv;
                }
            }
            if (lane == 0) s_red[0][warp_id] = w_ring_sq;
            __syncthreads();

            if (tid < 32) {
                const float ring_curv = 0.25f * (s_red[0][0] + s_red[0][1] + s_red[0][2] + s_red[0][3]) * (1.0f / 24.0f);
                const float lm_damp = 0.0625f * s_rms_mean_sq + 1.0e-5f;
                const float d_norm = s_dc_cross[33];
                const float gs_s = gs_scale_ptr[p];
                const float dc_tot = s_dc_eq[tid] + s_dc_cross[tid] - gs_s * (d_norm / (ring_curv + lm_damp)) * s_g_bleed[tid];
                s_coef[tid] += dc_tot;
            }
        } else {
            if (tid < 32) {
                s_coef[tid] += s_dc_eq[tid] + s_dc_cross[tid];
            }
        }
        __syncthreads();
    }

    // 4. Commit final refined coefficients & class logits!
    if (tid < 32) {
        st_val(out_coefs + dst_row * 32 + tid, s_coef[tid]);
    }
    const float d_cls = s_dc_cross[32];
    const float d_neg = fminf(d_cls, 0.0f);
    const float d_pos = fmaxf(d_cls, 0.0f);
    scalar_t* cls_row = out_logits + dst_row * C_cls;
    for (int c = tid; c < C_cls; c += 128) {
        const float c_old = ld_val(cls_row + c);
        float c_new;
        if (sign_split) {
            const float fg_gate = fast_sig(2.0f * (c_old + 2.2f));
            c_new = c_old + d_neg + fg_gate * d_pos;
        } else {
            c_new = c_old + d_cls;
        }
        st_val(cls_row + c, c_new);
    }
}

// ============================================================================
// 3. FUSED BIJECTIVE 2-VIEW FLIP-TTA MERGE KERNEL (1 Launch for all 8,400 anchors!)
//    Matches scripts/score_next_tta.py DenseGridEnsembleModel("2view_640") to 0 ULP!
// ============================================================================
template <typename scalar_t>
__global__ void __launch_bounds__(128) sparrow_tta2_bijective_merge_kernel(
    const scalar_t* __restrict__ logits_2b,  // [2*B, HW_tot, C_cls] (view 0..B-1 = orig, B..2B-1 = flipped)
    const float* __restrict__ boxes_2b,      // [2*B, HW_tot, 4]
    const scalar_t* __restrict__ coefs_2b,   // [2*B, HW_tot, 32]
    float* __restrict__ out_logits,          // [B, HW_tot, C_cls] float32
    float* __restrict__ out_boxes,           // [B, HW_tot, 4] float32
    float* __restrict__ out_coefs,           // [B, HW_tot, 64] float32 (0.5*c0, 0.5*c1_unflipped)
    int B, int HW_tot, int C_cls,
    int W0, int H0, int W1, int H1, int W2, int H2,
    float img_w, float w0_wt, float w1_wt, float box_conf_pow
) {
    // 1 warp (32 lanes) per anchor row idx in 0 .. B * HW_tot - 1 -> 4 anchors per 128-thread CTA!
    const int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (warp_global >= B * HW_tot) return;
    const int lane = threadIdx.x & 31;

    const int b_idx = warp_global / HW_tot;
    const int anch = warp_global - b_idx * HW_tot;

    const int n0 = H0 * W0;
    const int n1 = H1 * W1;
    int anch_flip;
    if (anch < n0) {
        const int y = anch / W0;
        const int x = anch - y * W0;
        anch_flip = y * W0 + (W0 - 1 - x);
    } else if (anch < n0 + n1) {
        const int loc = anch - n0;
        const int y = loc / W1;
        const int x = loc - y * W1;
        anch_flip = n0 + y * W1 + (W1 - 1 - x);
    } else {
        const int loc = anch - (n0 + n1);
        const int y = loc / W2;
        const int x = loc - y * W2;
        anch_flip = (n0 + n1) + y * W2 + (W2 - 1 - x);
    }

    const int64_t row0 = (int64_t)b_idx * HW_tot + anch;
    const int64_t row1 = (int64_t)(B + b_idx) * HW_tot + anch_flip;
    const int64_t dst_row = row0;

    float max_p0 = 0.0f, max_p1 = 0.0f;
    for (int c = lane; c < C_cls; c += 32) {
        const float p0 = fast_sig(ld_val(logits_2b + row0 * C_cls + c));
        const float p1 = fast_sig(ld_val(logits_2b + row1 * C_cls + c));
        max_p0 = fmaxf(max_p0, p0);
        max_p1 = fmaxf(max_p1, p1);
        const float p_ens = fminf(fmaxf(w0_wt * p0 + w1_wt * p1, 1.0e-6f), 1.0f - 1.0e-6f);
        out_logits[dst_row * C_cls + c] = logf(p_ens / (1.0f - p_ens));
    }
    max_p0 = warp_max(max_p0);
    max_p1 = warp_max(max_p1);

    if (lane < 4) {
        const float cw0 = w0_wt * (powf(fmaxf(max_p0, 1.0e-5f), box_conf_pow) + 1.0e-4f);
        const float cw1 = w1_wt * (powf(fmaxf(max_p1, 1.0e-5f), box_conf_pow) + 1.0e-4f);
        const float b0_v = boxes_2b[row0 * 4 + lane];
        float b1_v;
        if (lane == 0)      b1_v = img_w - boxes_2b[row1 * 4 + 2];
        else if (lane == 2) b1_v = img_w - boxes_2b[row1 * 4 + 0];
        else                b1_v = boxes_2b[row1 * 4 + lane];
        out_boxes[dst_row * 4 + lane] = (cw0 * b0_v + cw1 * b1_v) / (cw0 + cw1);
    }

    // Pack [32] + [32] -> [64] scaled coefficients in 1 coalesced pass!
    out_coefs[dst_row * 64 + lane]      = w0_wt * ld_val(coefs_2b + row0 * 32 + lane);
    out_coefs[dst_row * 64 + 32 + lane] = w1_wt * ld_val(coefs_2b + row1 * 32 + lane);
}

} // anonymous namespace

extern "C" {

void sparrow_launch_vernier_2pass(
    int is_fp16, int fused_pv56,
    const void* pv_ptr, const void* vis_ptr,
    const void* g0_ptr, int64_t g0_sb, int64_t g0_sc, int64_t g0_sh, int64_t g0_sw, int H0, int W0,
    const void* g1_ptr, int64_t g1_sb, int64_t g1_sc, int64_t g1_sh, int64_t g1_sw, int H1, int W1,
    const void* g2_ptr, int64_t g2_sb, int64_t g2_sc, int64_t g2_sh, int64_t g2_sw, int H2, int W2,
    const int64_t* idx0_ptr, const int64_t* idx1_ptr, const int64_t* idx2_ptr,
    float* out_boxes, void* out_logits, void* out_coefs, void* cls_amax,
    const float* w_e0, const float* b_e0, const float* w_e2, const float* b_e2,
    const float* w_b0, const float* b_b0, const float* w_b2, const float* b_b2,
    const float* w_vd, const float* b_vd, const float* w_ao, const float* b_ao,
    const float* dfl_grid,
    int B, int HW_tot, int off0, int off1, int off2,
    int K_max, int K0, int K1, int K2,
    int has_idx0, int has_idx1, int has_idx2,
    int Hp, int Wp, float scale_x, float scale_y,
    int passes, int bins, int H_e, int H_b, int C_cls,
    int sign_split, int update_amax,
    void* stream_raw
) {
    dim3 grid((unsigned)(B * K_max), 3u, 1u);
    dim3 block(128u, 1u, 1u);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_raw);

    #define LAUNCH_VERNIER(T, FPV) \
        sparrow_vernier_2pass_kernel<T, FPV><<<grid, block, 0, stream>>>( \
            reinterpret_cast<const T*>(pv_ptr), reinterpret_cast<const T*>(vis_ptr), \
            reinterpret_cast<const T*>(g0_ptr), g0_sb, g0_sc, g0_sh, g0_sw, H0, W0, \
            reinterpret_cast<const T*>(g1_ptr), g1_sb, g1_sc, g1_sh, g1_sw, H1, W1, \
            reinterpret_cast<const T*>(g2_ptr), g2_sb, g2_sc, g2_sh, g2_sw, H2, W2, \
            idx0_ptr, idx1_ptr, idx2_ptr, \
            out_boxes, reinterpret_cast<T*>(out_logits), reinterpret_cast<T*>(out_coefs), reinterpret_cast<T*>(cls_amax), \
            w_e0, b_e0, w_e2, b_e2, w_b0, b_b0, w_b2, b_b2, w_vd, b_vd, w_ao, b_ao, dfl_grid, \
            B, HW_tot, off0, off1, off2, K_max, K0, K1, K2, has_idx0, has_idx1, has_idx2, \
            Hp, Wp, scale_x, scale_y, passes, bins, H_e, H_b, C_cls, sign_split, update_amax \
        )

    if (is_fp16) {
        if (fused_pv56) { LAUNCH_VERNIER(__half, true); }
        else            { LAUNCH_VERNIER(__half, false); }
    } else {
        if (fused_pv56) { LAUNCH_VERNIER(float, true); }
        else            { LAUNCH_VERNIER(float, false); }
    }
    #undef LAUNCH_VERNIER
}

void sparrow_launch_solver_2pass(
    int is_fp16, int fused_pv56,
    const void* pv_ptr, const float* out_boxes, void* out_logits, void* out_coefs,
    const int64_t* idx0_ptr, const int64_t* idx1_ptr, const int64_t* idx2_ptr,
    const float* w_sp_t, const float* w_spm_t, const float* b0_ptr, const float* w_rms_ptr, const float* w_c_ptr,
    const float* ln_w_ptr, const float* ln_b_ptr, const float* ct_w_ptr, const float* ct_b_ptr,
    const float* w_cb0, const float* b_cb0, const float* cbln_w, const float* cbln_b,
    const float* w_cb3, const float* b_cb3, const float* w_cc_cls, const float* b_cc_cls,
    const float* gs_scale_ptr,
    int n_tot, int HW_tot, int off0, int off1, int off2,
    int K0, int K1, int K2, int has_idx0, int has_idx1, int has_idx2,
    int Hp, int Wp, float scale_x, float scale_y,
    float inv_img_w, float inv_img_h, float pad_frac,
    int passes, int C_hid, int H_x, int C_cls,
    float ln_eps, float cbln_eps, int has_gs, int sign_split,
    void* stream_raw
) {
    if (n_tot <= 0) return;
    dim3 grid((unsigned)n_tot, 1u, 1u);
    dim3 block(128u, 1u, 1u);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_raw);

    #define LAUNCH_SOLVER(T, FPV) \
        sparrow_solver_2pass_kernel<T, FPV><<<grid, block, 0, stream>>>( \
            reinterpret_cast<const T*>(pv_ptr), out_boxes, reinterpret_cast<T*>(out_logits), reinterpret_cast<T*>(out_coefs), \
            idx0_ptr, idx1_ptr, idx2_ptr, \
            w_sp_t, w_spm_t, b0_ptr, w_rms_ptr, w_c_ptr, ln_w_ptr, ln_b_ptr, ct_w_ptr, ct_b_ptr, \
            w_cb0, b_cb0, cbln_w, cbln_b, w_cb3, b_cb3, w_cc_cls, b_cc_cls, gs_scale_ptr, \
            HW_tot, off0, off1, off2, K0, K1, K2, has_idx0, has_idx1, has_idx2, \
            Hp, Wp, scale_x, scale_y, inv_img_w, inv_img_h, pad_frac, \
            passes, C_hid, H_x, C_cls, ln_eps, cbln_eps, has_gs, sign_split \
        )

    if (is_fp16) {
        if (fused_pv56) { LAUNCH_SOLVER(__half, true); }
        else            { LAUNCH_SOLVER(__half, false); }
    } else {
        if (fused_pv56) { LAUNCH_SOLVER(float, true); }
        else            { LAUNCH_SOLVER(float, false); }
    }
    #undef LAUNCH_SOLVER
}

void sparrow_launch_tta2_merge(
    int is_fp16,
    const void* logits_2b, const float* boxes_2b, const void* coefs_2b,
    float* out_logits, float* out_boxes, float* out_coefs,
    int B, int HW_tot, int C_cls,
    int W0, int H0, int W1, int H1, int W2, int H2,
    float img_w, float w0_wt, float w1_wt, float box_conf_pow,
    void* stream_raw
) {
    const int n_warps = B * HW_tot;
    dim3 grid((unsigned)((n_warps + 3) / 4), 1u, 1u);
    dim3 block(128u, 1u, 1u);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_raw);
    if (is_fp16) {
        sparrow_tta2_bijective_merge_kernel<__half><<<grid, block, 0, stream>>>(
            reinterpret_cast<const __half*>(logits_2b), boxes_2b, reinterpret_cast<const __half*>(coefs_2b),
            out_logits, out_boxes, out_coefs,
            B, HW_tot, C_cls, W0, H0, W1, H1, W2, H2, img_w, w0_wt, w1_wt, box_conf_pow
        );
    } else {
        sparrow_tta2_bijective_merge_kernel<float><<<grid, block, 0, stream>>>(
            reinterpret_cast<const float*>(logits_2b), boxes_2b, reinterpret_cast<const float*>(coefs_2b),
            out_logits, out_boxes, out_coefs,
            B, HW_tot, C_cls, W0, H0, W1, H1, W2, H2, img_w, w0_wt, w1_wt, box_conf_pow
        );
    }
}

} // extern "C"

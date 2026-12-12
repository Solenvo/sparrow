// Self-contained NHWC AVX-VNNI + F16C/AVX2-FMA + ARM64 NEON + P-Core Lock-Free SpinPool CPU Engine for Sparrow-Next (S1 & S2).
// License: Apache-2.0. Zero external library dependencies (standard C++17 + x86_64 AVX2/F16C/VNNI or aarch64 NEON + pthreads/std::thread).

#if defined(_MSC_VER) && !defined(__restrict__)
#define __restrict__ __restrict
#endif

#if defined(__x86_64__) || defined(_M_X64) || defined(__amd64__)
#include <immintrin.h>

#if !defined(__AVXVNNI__) && !defined(__AVX512VNNI__)
// Exact zero-saturation AVX2 u8*i8 -> i32 dot-product fallback for CPUs without AVX-VNNI (Zen 2/3, Skylake, etc.).
static inline __m256i sparrow_dpbusd_epi32(__m256i acc, __m256i u8_a, __m256i i8_b) {
    const __m256i mask_lo = _mm256_set1_epi16(0x00FF);
    const __m256i a_even = _mm256_and_si256(u8_a, mask_lo);
    const __m256i a_odd  = _mm256_srli_epi16(u8_a, 8);
    const __m256i b_even = _mm256_srai_epi16(_mm256_slli_epi16(i8_b, 8), 8);
    const __m256i b_odd  = _mm256_srai_epi16(i8_b, 8);
    const __m256i sum32  = _mm256_add_epi32(_mm256_madd_epi16(a_even, b_even), _mm256_madd_epi16(a_odd, b_odd));
    return _mm256_add_epi32(acc, sum32);
}
#ifdef _mm256_dpbusd_epi32
#undef _mm256_dpbusd_epi32
#endif
#define _mm256_dpbusd_epi32 sparrow_dpbusd_epi32
#endif
#if defined(__AVX512F__) && defined(__AVX512BW__) && !defined(__AVX512VNNI__)
static inline __m512i sparrow_dpbusd_epi32_avx512(__m512i acc, __m512i u8_a, __m512i i8_b) {
    const __m512i mask_lo = _mm512_set1_epi16(0x00FF);
    const __m512i a_even = _mm512_and_si512(u8_a, mask_lo);
    const __m512i a_odd  = _mm512_srli_epi16(u8_a, 8);
    const __m512i b_even = _mm512_srai_epi16(_mm512_slli_epi16(i8_b, 8), 8);
    const __m512i b_odd  = _mm512_srai_epi16(i8_b, 8);
    const __m512i sum32  = _mm512_add_epi32(_mm512_madd_epi16(a_even, b_even), _mm512_madd_epi16(a_odd, b_odd));
    return _mm512_add_epi32(acc, sum32);
}
#ifdef _mm512_dpbusd_epi32
#undef _mm512_dpbusd_epi32
#endif
#define _mm512_dpbusd_epi32 sparrow_dpbusd_epi32_avx512
#endif
#elif defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#if defined(_MSC_VER)
#include <intrin.h>
#endif
#endif

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <numeric>
#include <thread>
#include <vector>

#if defined(__aarch64__) || defined(_M_ARM64)
#ifndef _MM_FROUND_TO_NEAREST_INT
#define _MM_FROUND_TO_NEAREST_INT 0
#define _MM_FROUND_NO_EXC 0
#endif

struct __m256 { float32x4_t lo, hi; };
struct __m256i { int32x4_t lo, hi; };
using __m128 = float32x4_t;
using __m128i = uint16x8_t;

static inline void _mm_pause() {
#if defined(_MSC_VER)
    __yield();
#else
    asm volatile("yield" ::: "memory");
#endif
}
static inline __m128 _mm_loadu_ps(const float* p) { return vld1q_f32(p); }
static inline void _mm_storeu_ps(float* p, __m128 v) { vst1q_f32(p, v); }
static inline __m128 _mm_mul_ps(__m128 a, __m128 b) { return vmulq_f32(a, b); }
static inline __m128 _mm_fmadd_ps(__m128 a, __m128 b, __m128 c) { return vfmaq_f32(c, a, b); }
static inline __m128 _mm256_castps256_ps128(__m256 a) { return a.lo; }

static inline __m128i _mm_loadu_si128(const __m128i* p) { return vld1q_u16(reinterpret_cast<const uint16_t*>(p)); }
static inline __m256 _mm256_loadu_ps(const float* p) { return {vld1q_f32(p), vld1q_f32(p + 4)}; }
static inline __m256 _mm256_load_ps(const float* p) { return {vld1q_f32(p), vld1q_f32(p + 4)}; }
static inline void _mm256_storeu_ps(float* p, __m256 v) { vst1q_f32(p, v.lo); vst1q_f32(p + 4, v.hi); }
static inline void _mm256_store_ps(float* p, __m256 v) { vst1q_f32(p, v.lo); vst1q_f32(p + 4, v.hi); }
static inline __m256 _mm256_set1_ps(float a) { float32x4_t v = vdupq_n_f32(a); return {v, v}; }
static inline __m256 _mm256_broadcast_ss(const float* p) { float32x4_t v = vld1q_dup_f32(p); return {v, v}; }
static inline __m256 _mm256_setzero_ps() { float32x4_t v = vdupq_n_f32(0.0f); return {v, v}; }
static inline __m256 _mm256_setr_ps(float a0, float a1, float a2, float a3, float a4, float a5, float a6, float a7) {
    alignas(16) float lo[4] = {a0, a1, a2, a3};
    alignas(16) float hi[4] = {a4, a5, a6, a7};
    return {vld1q_f32(lo), vld1q_f32(hi)};
}
static inline __m256 _mm256_add_ps(__m256 a, __m256 b) { return {vaddq_f32(a.lo, b.lo), vaddq_f32(a.hi, b.hi)}; }
static inline __m256 _mm256_sub_ps(__m256 a, __m256 b) { return {vsubq_f32(a.lo, b.lo), vsubq_f32(a.hi, b.hi)}; }
static inline __m256 _mm256_mul_ps(__m256 a, __m256 b) { return {vmulq_f32(a.lo, b.lo), vmulq_f32(a.hi, b.hi)}; }
static inline __m256 _mm256_max_ps(__m256 a, __m256 b) { return {vmaxq_f32(a.lo, b.lo), vmaxq_f32(a.hi, b.hi)}; }
static inline __m256 _mm256_min_ps(__m256 a, __m256 b) { return {vminq_f32(a.lo, b.lo), vminq_f32(a.hi, b.hi)}; }
static inline __m256 _mm256_fmadd_ps(__m256 a, __m256 b, __m256 c) { return {vfmaq_f32(c.lo, a.lo, b.lo), vfmaq_f32(c.hi, a.hi, b.hi)}; }
static inline __m256 _mm256_fnmadd_ps(__m256 a, __m256 b, __m256 c) { return {vfmsq_f32(c.lo, a.lo, b.lo), vfmsq_f32(c.hi, a.hi, b.hi)}; }
static inline __m256 _mm256_rcp_ps(__m256 x) {
    float32x4_t e0 = vrecpeq_f32(x.lo);
    e0 = vmulq_f32(vrecpsq_f32(x.lo, e0), e0);
    e0 = vmulq_f32(vrecpsq_f32(x.lo, e0), e0);
    float32x4_t e1 = vrecpeq_f32(x.hi);
    e1 = vmulq_f32(vrecpsq_f32(x.hi, e1), e1);
    e1 = vmulq_f32(vrecpsq_f32(x.hi, e1), e1);
    return {e0, e1};
}
static inline __m256 _mm256_round_ps(__m256 x, int) { return {vrndnq_f32(x.lo), vrndnq_f32(x.hi)}; }
static inline __m256i _mm256_cvtps_epi32(__m256 x) { return {vcvtnq_s32_f32(x.lo), vcvtnq_s32_f32(x.hi)}; }
static inline __m256i _mm256_set1_epi32(int32_t a) { int32x4_t v = vdupq_n_s32(a); return {v, v}; }
static inline __m256i _mm256_add_epi32(__m256i a, __m256i b) { return {vaddq_s32(a.lo, b.lo), vaddq_s32(a.hi, b.hi)}; }
static inline __m256i _mm256_slli_epi32(__m256i a, int imm) {
    int32x4_t sh = vdupq_n_s32(imm);
    return {vshlq_s32(a.lo, sh), vshlq_s32(a.hi, sh)};
}
static inline __m256 _mm256_castsi256_ps(__m256i a) { return {vreinterpretq_f32_s32(a.lo), vreinterpretq_f32_s32(a.hi)}; }
static inline float32x4_t cvt_f16x4_to_f32x4_sw(uint16x4_t h4) {
    uint32x4_t w = vmovl_u16(h4);
    uint32x4_t sign = vshlq_n_u32(vandq_u32(w, vdupq_n_u32(0x8000u)), 16);
    uint32x4_t exp  = vandq_u32(vshrq_n_u32(w, 10), vdupq_n_u32(0x1Fu));
    uint32x4_t mant = vshlq_n_u32(vandq_u32(w, vdupq_n_u32(0x03FFu)), 13);

    uint32x4_t magic_u = vdupq_n_u32(0x38800000u);
    float32x4_t magic_f = vreinterpretq_f32_u32(magic_u);
    uint32x4_t sub_bits = vreinterpretq_u32_f32(vsubq_f32(vreinterpretq_f32_u32(vorrq_u32(magic_u, mant)), magic_f));
    uint32x4_t norm_bits = vorrq_u32(vshlq_n_u32(vaddq_u32(exp, vdupq_n_u32(112u)), 23), mant);
    uint32x4_t inf_bits  = vorrq_u32(vdupq_n_u32(0x7F800000u), mant);

    uint32x4_t is_zero = vceqq_u32(exp, vdupq_n_u32(0u));
    uint32x4_t is_inf  = vceqq_u32(exp, vdupq_n_u32(31u));
    uint32x4_t mag = vbslq_u32(is_zero, sub_bits, vbslq_u32(is_inf, inf_bits, norm_bits));
    return vreinterpretq_f32_u32(vorrq_u32(sign, mag));
}

#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC) || defined(__ARM_FP16_FORMAT_IEEE)
static inline __m256 _mm256_cvtph_ps(__m128i h) {
    float16x8_t hf = vreinterpretq_f16_u16(h);
    return {vcvt_f32_f16(vget_low_f16(hf)), vcvt_f32_f16(vget_high_f16(hf))};
}
#else
static inline __m256 _mm256_cvtph_ps(__m128i h) {
    return {cvt_f16x4_to_f32x4_sw(vget_low_u16(h)), cvt_f16x4_to_f32x4_sw(vget_high_u16(h))};
}
#endif

template <int L>
static inline int32x4_t sparrow_vdotq_laneq_s32(int32x4_t acc, int8x16_t w, int8x16_t x) {
#if defined(__ARM_FEATURE_DOTPROD)
    return vdotq_laneq_s32(acc, w, x, L);
#else
    int8x16_t xr = vreinterpretq_s8_s32(vdupq_laneq_s32(vreinterpretq_s32_s8(x), L));
    int16x8_t p_lo = vmull_s8(vget_low_s8(w), vget_low_s8(xr));
    int16x8_t p_hi = vmull_s8(vget_high_s8(w), vget_high_s8(xr));
    return vaddq_s32(acc, vpaddq_s32(vpaddlq_s16(p_lo), vpaddlq_s16(p_hi)));
#endif
}
#endif

#ifdef __linux__
#include <pthread.h>
#include <sched.h>
#include <unistd.h>
#endif

namespace {

// Keep common channel counts on the stack. Wider layers need one full
// receptive field per pixel in the tile, including the border path.
template <typename T, size_t N>
struct ConvPatch {
    alignas(64) T local[N];
    std::vector<T> wide;
    T* data(size_t count) {
        if (count <= N) return local;
        wide.resize(count);
        return wide.data();
    }
};

#ifdef __linux__
static const std::vector<int>& get_pcore_cpu_order() {
    static std::vector<int> order = []() {
        int ncpu = (int)sysconf(_SC_NPROCESSORS_ONLN);
        if (ncpu <= 0) ncpu = 1;
        struct CpuInfo {
            int cpu;
            int core_leader;
            int is_primary;
            long max_freq;
        };
        std::vector<CpuInfo> infos;
        infos.reserve(ncpu);
        for (int c = 0; c < ncpu; ++c) {
            int leader = c;
            char path[256], buf[128];
            std::snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/topology/thread_siblings_list", c);
            if (FILE* f = std::fopen(path, "r")) {
                if (std::fgets(buf, sizeof(buf), f)) {
                    int first = -1;
                    if (std::sscanf(buf, "%d", &first) == 1 && first >= 0) leader = first;
                }
                std::fclose(f);
            } else {
                // Standard x86 SMT fallback (e.g. i9-13900K in WSL2 where 0..15 are P-core HT pairs, 16..31 E-cores)
                if (ncpu >= 24 && c < 16) leader = c & ~1;
            }
            long freq = 0;
            std::snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/cpufreq/cpuinfo_max_freq", c);
            if (FILE* f = std::fopen(path, "r")) {
                if (std::fgets(buf, sizeof(buf), f)) std::sscanf(buf, "%ld", &freq);
                std::fclose(f);
            } else if (ncpu >= 24) {
                freq = (c < 16) ? 5500000L : 4300000L;
            }
            infos.push_back({c, leader, (c == leader) ? 1 : 0, freq});
        }
        std::stable_sort(infos.begin(), infos.end(), [](const CpuInfo& a, const CpuInfo& b) {
            if (a.is_primary != b.is_primary) return a.is_primary > b.is_primary;
            if (a.max_freq != b.max_freq) return a.max_freq > b.max_freq;
            return a.cpu < b.cpu;
        });
        std::vector<int> res;
        res.reserve(ncpu);
        for (const auto& inf : infos) res.push_back(inf.cpu);
        return res;
    }();
    return order;
}

static void pin_thread_to_slot(pthread_t th, int slot) {
    const auto& order = get_pcore_cpu_order();
    if (order.empty()) return;
    int target_cpu = order[slot % (int)order.size()];
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    CPU_SET(target_cpu, &cpuset);
    pthread_setaffinity_np(th, sizeof(cpu_set_t), &cpuset);
}
#endif

struct alignas(64) SpinBarrier {
    int n_threads = 1;
    int max_spins = 4096;
    alignas(64) std::atomic<int> arrived{0};
    alignas(64) std::atomic<int> generation{0};

    void init(int n, int max_sp = 4096) {
        n_threads = n;
        max_spins = max_sp;
        arrived.store(0, std::memory_order_relaxed);
        generation.store(0, std::memory_order_relaxed);
    }

    inline void wait() {
        if (n_threads <= 1) return;
        int gen = generation.load(std::memory_order_acquire);
        if (arrived.fetch_add(1, std::memory_order_acq_rel) == n_threads - 1) {
            arrived.store(0, std::memory_order_relaxed);
            generation.store(gen + 1, std::memory_order_release);
        } else {
            int spins = 0;
            while (generation.load(std::memory_order_acquire) == gen) {
                if (++spins <= max_spins) {
                    _mm_pause();
                } else {
                    std::this_thread::yield();
                }
            }
        }
    }
};

class WorkerTeam {
public:
    ~WorkerTeam() { shutdown(); }

    void close() {
        std::lock_guard<std::mutex> call_lk(call_mtx_);
        shutdown();
    }

    template <typename Fn>
    void run(int nth, Fn& fn) {
        if (nth <= 1) {
            fn(0, 1);
            return;
        }
        std::lock_guard<std::mutex> call_lk(call_mtx_);
#ifdef __linux__
        cpu_set_t saved_mask;
        CPU_ZERO(&saved_mask);
        const bool have_saved = (pthread_getaffinity_np(pthread_self(), sizeof(cpu_set_t), &saved_mask) == 0);
        ensure_workers(nth - 1);
        pin_thread_to_slot(pthread_self(), 0);
#else
        ensure_workers(nth - 1);
#endif
        active_nth_.store(nth, std::memory_order_relaxed);
        fn_ptr_.store(&invoke_thunk<Fn>, std::memory_order_relaxed);
        fn_ctx_.store(&fn, std::memory_order_relaxed);
        done_workers_.store(0, std::memory_order_relaxed);
        job_epoch_.fetch_add(1, std::memory_order_seq_cst);

        if (sleeping_workers_.load(std::memory_order_seq_cst) > 0) {
            std::lock_guard<std::mutex> lk(mtx_);
            cv_.notify_all();
        }

        fn(0, nth);
        int spins = 0;
        while (done_workers_.load(std::memory_order_acquire) < nth - 1) {
            if (++spins <= 4096) {
                _mm_pause();
            } else {
                std::this_thread::yield();
            }
        }
#ifdef __linux__
        if (have_saved) {
            pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &saved_mask);
        }
#endif
    }

private:
    template <typename Fn>
    static void invoke_thunk(void* ctx, int tid, int nth) {
        (*static_cast<Fn*>(ctx))(tid, nth);
    }

    void ensure_workers(int n_workers) {
        if ((int)workers_.size() >= n_workers) return;
        shutdown();
        stop_.store(false, std::memory_order_relaxed);
        job_epoch_.store(0, std::memory_order_relaxed);
        sleeping_workers_.store(0, std::memory_order_relaxed);
        workers_.reserve(n_workers);
        for (int w = 0; w < n_workers; ++w) {
            const int tid = w + 1;
            workers_.emplace_back([this, tid]() {
#ifdef __linux__
                pin_thread_to_slot(pthread_self(), tid);
#endif
                uint64_t seen_epoch = 0;
                for (;;) {
                    uint64_t cur = job_epoch_.load(std::memory_order_acquire);
                    if (cur == seen_epoch) {
                        int spins = 0;
                        while ((cur = job_epoch_.load(std::memory_order_acquire)) == seen_epoch &&
                               !stop_.load(std::memory_order_relaxed)) {
                            if (++spins <= 2048) {
                                _mm_pause();
                            } else {
                                std::unique_lock<std::mutex> lk(mtx_);
                                sleeping_workers_.fetch_add(1, std::memory_order_seq_cst);
                                cv_.wait(lk, [&] {
                                    return stop_.load(std::memory_order_relaxed) ||
                                           job_epoch_.load(std::memory_order_seq_cst) != seen_epoch;
                                });
                                sleeping_workers_.fetch_sub(1, std::memory_order_seq_cst);
                                cur = job_epoch_.load(std::memory_order_acquire);
                                break;
                            }
                        }
                    }
                    if (stop_.load(std::memory_order_relaxed)) return;
                    seen_epoch = cur;
                    int nth = active_nth_.load(std::memory_order_relaxed);
                    if (tid < nth) {
                        auto fp = fn_ptr_.load(std::memory_order_relaxed);
                        void* fctx = fn_ctx_.load(std::memory_order_relaxed);
                        fp(fctx, tid, nth);
                        done_workers_.fetch_add(1, std::memory_order_release);
                    }
                }
            });
        }
    }

    void shutdown() {
        if (workers_.empty()) return;
        {
            std::lock_guard<std::mutex> lk(mtx_);
            stop_.store(true, std::memory_order_release);
        }
        cv_.notify_all();
        for (auto& t : workers_) {
            if (t.joinable()) t.join();
        }
        workers_.clear();
    }

    std::mutex call_mtx_;
    std::mutex mtx_;
    std::condition_variable cv_;
    std::vector<std::thread> workers_;
    alignas(64) std::atomic<bool> stop_{false};
    alignas(64) std::atomic<uint64_t> job_epoch_{0};
    alignas(64) std::atomic<int> sleeping_workers_{0};
    std::atomic<int> active_nth_{1};
    std::atomic<void (*)(void*, int, int)> fn_ptr_{nullptr};
    std::atomic<void*> fn_ctx_{nullptr};
    alignas(64) std::atomic<int> done_workers_{0};
};

static WorkerTeam g_worker_team;

static inline void split_range(int total, int tid, int nth, int& i0, int& i1) {
    i0 = (int)(((int64_t)total * tid) / nth);
    i1 = (int)(((int64_t)total * (tid + 1)) / nth);
}

enum OpKind : int32_t {
    OP_STEM0 = 0,
    OP_PW_VNNI = 1,
    OP_CONV3X3_VNNI = 2,
    OP_CONV2X2_S2_VNNI = 3,
    OP_DW_I16 = 4,
    OP_GN_POOL = 5,
    OP_ROPE_ATTN = 6,
    OP_ADD_UP2X = 7,
    OP_STEM0_F32 = 8,
    OP_PW_F16C = 9,
    OP_CONV3X3_F16C = 10,
    OP_CONV2X2_S2_F16C = 11,
    OP_DW_F32 = 12,
    OP_GN_POOL_F32 = 13,
    OP_ROPE_ATTN_F32 = 14,
    OP_ADD_UP2X_F32 = 15,
    OP_DWPW_F16C = 16,
    OP_PW_DYN_I8 = 17,
    OP_CONV3X3_DYN_I8 = 18,
    OP_CONV2X2_S2_DYN_I8 = 19,
    OP_DWPW_DYN_I8 = 20,
};

enum OutMode : int32_t {
    OUT_U8 = 0,
    OUT_F32 = 1,
    OUT_CLS0_F32 = 2,
    OUT_F32_ADD_MAP = 3,
    OUT_CPE_F32 = 4,
    OUT_U8_PER_CH = 5,
};

struct OpDesc {
    int32_t kind;
    int32_t H, W;
    int32_t C_in, C_out;
    int32_t K_sz, stride;
    int32_t x_stride;
    int32_t x_ch_off;
    int32_t y_stride;
    int32_t src_off;
    int32_t dst_off;
    int32_t res1_off;
    int32_t res2_off;
    int32_t up2x_off;
    int32_t aux_dst_off;
    int32_t aux2_dst_off;
    int32_t w_off;
    int32_t sc_off;
    int32_t bi_off;
    int32_t extra_w_off;
    int32_t out_mode;
    int32_t has_silu;
    int32_t x_zp;
    float x_scale;
    float out_inv_scale;
    float out_zp;
    float r1_scale;
    float r2_scale;
    float up_scale;
    float aux_inv_scale;
    float aux_zp;
    int32_t dw_w_off;
    int32_t dw_bi_off;
    int32_t dw_save_off;
    int32_t dw_has_silu;
    int32_t split_dst2_off;
    int32_t split_nb;
    int32_t x2_stride;
};

struct TailDesc {
    int32_t protos_off;       // float32 [160, 160, 32]
    int32_t cls0_max_off;     // float32 [8400]
    int32_t ct_off[3];        // uint8 [HW_l, 96]
    int32_t gt_off[3];        // uint8 [HW_l, 96]
    int32_t cls0_off[3];      // float32 [HW_l, 80]
    int32_t gr_off[3];        // float32 [H_l, W_l, 16] (first 12 valid)
    int32_t tail_scratch_off;

    float ct_scale[3];
    int32_t ct_zp[3];
    float gt_scale[3];
    int32_t gt_zp[3];

    int32_t w_dfl0_off[3];    // [64, 96] float32
    int32_t b_dfl0_off[3];    // [64] float32
    int32_t w_cbc_off[3];     // [64, 96] float32
    int32_t b_cbc_off[3];     // [64] float32
    int32_t w_cbg_off[3];     // [64, 96] float32
    int32_t w_cpb_off[3];     // [64, 32] float32
    int32_t xy_bias_off[3];   // [HW_l, 64] float32
    int32_t w_cm8_off[3];     // [64, 8] float32
    int32_t cs_dw_w_off[3];   // [9, 64] float32
    int32_t cs_dw_b_off[3];   // [64] float32
    int32_t cs_pw_w_off[3];   // [64, 64] float32
    int32_t cs_pw_b_off[3];   // [64] float32
    int32_t cr_w_off[3];      // [180, 64] float32
    int32_t cr_b_off[3];      // [180] float32
    int32_t cneg_w_off[3];    // [32, 64] float32 or -1
    int32_t cneg_b_off[3];    // [32] float32 or -1
    int32_t center_off[3];    // [HW_l, 2] float32
    float box_scale[12];      // [3, 4] float32

    int32_t v_passes;
    int32_t v_bins;
    int32_t v_sign_split;
    int32_t v_h_edge;
    int32_t v_h_box;
    int32_t v_tau_off;        // [3] float32
    int32_t v_nu_off;         // [5] float32
    int32_t v_grid_off;       // [v_bins] float32
    int32_t v_w_pr_off[3];    // [8, 32] float32
    int32_t v_b_pr_off[3];    // [8] float32
    int32_t v_w_e0_off[3];    // [v_h_edge, 100] float32
    int32_t v_b_e0_off[3];    // [v_h_edge] float32
    int32_t v_w_e2_off[3];    // [24, v_h_edge] float32
    int32_t v_b_e2_off[3];    // [24] float32
    int32_t v_w_b0_off[3];    // [v_h_box, 159] float32
    int32_t v_b_b0_off[3];    // [v_h_box] float32
    int32_t v_w_b2_off[3];    // [v_h_box, v_h_box] float32
    int32_t v_b_b2_off[3];    // [v_h_box] float32
    int32_t v_w_vd_off[3];    // [4 * v_bins, v_h_box] float32
    int32_t v_b_vd_off[3];    // [4 * v_bins] float32
    int32_t v_w_ao_off[3];    // [33, v_h_box] float32
    int32_t v_b_ao_off[3];    // [33] float32

    int32_t s_passes;
    int32_t s_sign_split;
    int32_t s_has_gs;
    int32_t s_c_hid;
    int32_t s_x_hid;
    int32_t s_gu_off;         // [49] float32
    int32_t s_gv_off;         // [49] float32
    int32_t s_gs_off;         // [s_passes] float32
    int32_t s_w_sp_off;       // [s_c_hid, 49] float32
    int32_t s_w_spm_off;      // [s_c_hid, 49] float32
    int32_t s_w_c_off;        // [s_c_hid] float32
    int32_t s_w_rms_off;      // [s_c_hid] float32
    int32_t s_b0_off;         // [s_c_hid] float32
    int32_t s_ln_w_off;       // [s_c_hid] float32
    int32_t s_ln_b_off;       // [s_c_hid] float32
    float s_ln_eps;
    int32_t s_ct_w_off;       // [2, s_c_hid] float32
    int32_t s_ct_b_off;       // [2] float32
    int32_t s_cb0_w_off;      // [s_x_hid, 203] float32
    int32_t s_cb0_b_off;      // [s_x_hid] float32
    int32_t s_cbln_w_off;     // [s_x_hid] float32
    int32_t s_cbln_b_off;     // [s_x_hid] float32
    float s_cbln_eps;
    int32_t s_cb3_w_off;      // [s_x_hid, s_x_hid] float32
    int32_t s_cb3_b_off;      // [s_x_hid] float32
    int32_t s_cc_w_off;       // [32, s_x_hid] float32
    int32_t s_cc_b_off;       // [32] float32
    int32_t s_cls_w_off;      // [s_x_hid] float32
    int32_t s_cls_b_off;      // [1] float32

    int32_t has_dual_silu_coef;
    float nms_iou;
    int32_t c_hid;
    int32_t c_coef;
    int32_t is_float_engine;
    int32_t num_classes;
    int32_t cls0_stride;
    int32_t in_h;
    int32_t in_w;
};

static inline float hsum256_ps(__m256 v) {
#if defined(__aarch64__) || defined(_M_ARM64)
    return vaddvq_f32(vaddq_f32(v.lo, v.hi));
#else
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    lo = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(lo);
    __m128 sums = _mm_add_ps(lo, shuf);
    shuf = _mm_movehl_ps(shuf, sums);
    sums = _mm_add_ss(sums, shuf);
    return _mm_cvtss_f32(sums);
#endif
}

static inline float hmax256_ps(__m256 v) {
#if defined(__aarch64__) || defined(_M_ARM64)
    return vmaxvq_f32(vmaxq_f32(v.lo, v.hi));
#else
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    lo = _mm_max_ps(lo, hi);
    lo = _mm_max_ps(lo, _mm_shuffle_ps(lo, lo, 0x4E));
    lo = _mm_max_ps(lo, _mm_shuffle_ps(lo, lo, 0xB1));
    return _mm_cvtss_f32(lo);
#endif
}

static inline __m256 fast_exp_avx2(__m256 x) {
    x = _mm256_max_ps(_mm256_set1_ps(-80.0f), _mm256_min_ps(_mm256_set1_ps(80.0f), x));
    const __m256 log2e = _mm256_set1_ps(1.4426950408889634f);
    const __m256 ln2_hi = _mm256_set1_ps(0.693145751953125f);
    const __m256 ln2_lo = _mm256_set1_ps(1.428606765330187e-6f);
    __m256 z = _mm256_round_ps(_mm256_mul_ps(x, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(z, ln2_hi, x);
    r = _mm256_fnmadd_ps(z, ln2_lo, r);
    __m256 p = _mm256_set1_ps(0.008333333f);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.041666667f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.16666667f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.5f));
    p = _mm256_fmadd_ps(p, _mm256_mul_ps(r, r), _mm256_add_ps(r, _mm256_set1_ps(1.0f)));
    __m256i zi = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(z), _mm256_set1_epi32(127)), 23);
    return _mm256_mul_ps(p, _mm256_castsi256_ps(zi));
}

static inline __m256 fast_silu_nr_avx2(__m256 x) {
    __m256 denom = _mm256_add_ps(_mm256_set1_ps(1.0f), fast_exp_avx2(_mm256_sub_ps(_mm256_setzero_ps(), x)));
    __m256 rcp = _mm256_rcp_ps(denom);
    rcp = _mm256_mul_ps(rcp, _mm256_fnmadd_ps(denom, rcp, _mm256_set1_ps(2.0f)));
    return _mm256_mul_ps(x, rcp);
}

#if defined(__AVX512F__)
static inline __m512 fast_exp_avx512(__m512 x) {
    x = _mm512_max_ps(_mm512_set1_ps(-80.0f), _mm512_min_ps(_mm512_set1_ps(80.0f), x));
    const __m512 log2e = _mm512_set1_ps(1.4426950408889634f);
    const __m512 ln2_hi = _mm512_set1_ps(0.693145751953125f);
    const __m512 ln2_lo = _mm512_set1_ps(1.428606765330187e-6f);
    __m512 z = _mm512_roundscale_ps(_mm512_mul_ps(x, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512 r = _mm512_fnmadd_ps(z, ln2_hi, x);
    r = _mm512_fnmadd_ps(z, ln2_lo, r);
    __m512 p = _mm512_set1_ps(0.008333333f);
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(0.041666667f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(0.16666667f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(0.5f));
    p = _mm512_fmadd_ps(p, _mm512_mul_ps(r, r), _mm512_add_ps(r, _mm512_set1_ps(1.0f)));
    __m512i zi = _mm512_slli_epi32(_mm512_add_epi32(_mm512_cvtps_epi32(z), _mm512_set1_epi32(127)), 23);
    return _mm512_mul_ps(p, _mm512_castsi512_ps(zi));
}

static inline __m512 fast_silu_nr_avx512(__m512 x) {
    __m512 denom = _mm512_add_ps(_mm512_set1_ps(1.0f), fast_exp_avx512(_mm512_sub_ps(_mm512_setzero_ps(), x)));
    __m512 rcp = _mm512_rcp14_ps(denom);
    rcp = _mm512_mul_ps(rcp, _mm512_fnmadd_ps(denom, rcp, _mm512_set1_ps(2.0f)));
    return _mm512_mul_ps(x, rcp);
}
#endif

#if defined(__aarch64__) || defined(_M_ARM64)
static inline float32x4_t fast_exp_neon4(float32x4_t x) {
    x = vmaxq_f32(vdupq_n_f32(-80.0f), vminq_f32(vdupq_n_f32(80.0f), x));
    const float32x4_t log2e = vdupq_n_f32(1.4426950408889634f);
    const float32x4_t ln2_hi = vdupq_n_f32(0.693145751953125f);
    const float32x4_t ln2_lo = vdupq_n_f32(1.428606765330187e-6f);
    float32x4_t z = vrndnq_f32(vmulq_f32(x, log2e));
    float32x4_t r = vfmsq_f32(x, z, ln2_hi);
    r = vfmsq_f32(r, z, ln2_lo);
    float32x4_t p = vdupq_n_f32(0.008333333f);
    p = vfmaq_f32(vdupq_n_f32(0.041666667f), p, r);
    p = vfmaq_f32(vdupq_n_f32(0.16666667f), p, r);
    p = vfmaq_f32(vdupq_n_f32(0.5f), p, r);
    p = vfmaq_f32(vaddq_f32(r, vdupq_n_f32(1.0f)), p, vmulq_f32(r, r));
    int32x4_t zi = vshlq_n_s32(vaddq_s32(vcvtnq_s32_f32(z), vdupq_n_s32(127)), 23);
    return vmulq_f32(p, vreinterpretq_f32_s32(zi));
}

static inline float32x4_t fast_silu_nr_neon4(float32x4_t x) {
    float32x4_t denom = vaddq_f32(vdupq_n_f32(1.0f), fast_exp_neon4(vnegq_f32(x)));
    float32x4_t rcp = vrecpeq_f32(denom);
    rcp = vmulq_f32(vrecpsq_f32(denom, rcp), rcp);
    rcp = vmulq_f32(vrecpsq_f32(denom, rcp), rcp);
    return vmulq_f32(x, rcp);
}
#endif

static inline float silu_scalar(float x) {
    float nx = x < -80.0f ? 80.0f : (x > 80.0f ? -80.0f : -x);
    return x / (1.0f + std::exp(nx));
}

static inline float sigmoid_scalar(float x) {
    float nx = x < -80.0f ? 80.0f : (x > 80.0f ? -80.0f : -x);
    return 1.0f / (1.0f + std::exp(nx));
}

static inline float apply_dcls_scalar(float cls_old, float d_cls, bool sign_split) {
    if (!sign_split) return cls_old + d_cls;
    float d_neg = d_cls < 0.0f ? d_cls : 0.0f;
    float d_pos = d_cls > 0.0f ? d_cls : 0.0f;
    float fg_gate = sigmoid_scalar(2.0f * (cls_old + 2.2f));
    return cls_old + d_neg + fg_gate * d_pos;
}

#if defined(__x86_64__) || defined(_M_X64) || defined(__amd64__)
static inline __m128i quant_pack16_u8_2s(__m256 y0, __m256 y1, __m256 inv_s0, __m256 inv_s1, __m256 zp) {
    __m256i q0 = _mm256_cvtps_epi32(_mm256_fmadd_ps(y0, inv_s0, zp));
    __m256i q1 = _mm256_cvtps_epi32(_mm256_fmadd_ps(y1, inv_s1, zp));
    __m256i p16 = _mm256_permute4x64_epi64(_mm256_packs_epi32(q0, q1), 0xD8);
    __m256i p8 = _mm256_packus_epi16(p16, p16);
    return _mm_unpacklo_epi64(_mm256_castsi256_si128(p8), _mm256_extracti128_si256(p8, 1));
}

static inline __m128i quant_pack16_u8(__m256 y0, __m256 y1, __m256 inv_s, __m256 zp) {
    return quant_pack16_u8_2s(y0, y1, inv_s, inv_s, zp);
}

static inline uint8_t quant_scalar_u8(float y, float inv_s, float zp) {
    int32_t q = (int32_t)std::nearbyintf(y * inv_s + zp);
    return (uint8_t)(q < 0 ? 0 : (q > 255 ? 255 : q));
}

static inline void load_u8_16_to_f32(const uint8_t* p, __m256& v0, __m256& v1) {
    __m128i b = _mm_loadu_si128((const __m128i*)p);
    v0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(b));
    v1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(b, 8)));
}

// 1. Stem[0]: NCHW float32 OR HWC uint8 [in_h, in_w, 3] -> NHWC uint8 [H_out, W_out, 32] (24 valid + 8 zero-point padded)
static void exec_stem0_omp(
    const OpDesc& op, const uint8_t* blob, uint8_t* arena,
    const float* img_nchw, const uint8_t* img_hwc_u8, int32_t img_is_bgr,
    int tid, int nth, SpinBarrier& bar
) {
    const float* meta = reinterpret_cast<const float*>(blob + op.extra_w_off); // inv_std[3], neg_mean[3]
    const float* W = reinterpret_cast<const float*>(blob + op.w_off);          // [27, 24]
    const float* B = reinterpret_cast<const float*>(blob + op.bi_off);         // [24]
    uint8_t* Y = arena + op.dst_off;

    const bool use_u8 = (img_hwc_u8 != nullptr);
    const float u8_scale = use_u8 ? (1.0f / 255.0f) : 1.0f;
    const float inv_s[3] = {meta[0] * u8_scale, meta[1] * u8_scale, meta[2] * u8_scale};
    const float neg_m[3] = {meta[3], meta[4], meta[5]};
    const int H_out = op.H, W_out = op.W;
    const int H_in = H_out * 2, W_in = W_out * 2, HW_in = H_in * W_in;
    const float* ch0 = img_nchw;
    const float* ch1 = img_nchw ? (img_nchw + HW_in) : nullptr;
    const float* ch2 = img_nchw ? (img_nchw + 2 * HW_in) : nullptr;
    const uint8_t zp_byte = quant_scalar_u8(0.0f, op.out_inv_scale, op.out_zp);
    const __m256 v_inv_out = _mm256_set1_ps(op.out_inv_scale);
    const __m256 v_zp_out = _mm256_set1_ps(op.out_zp);

    // Pre-fold inv_std (& 1/255) & neg_mean into stack-resident W_eff[27, 24] and B_int[24] (2.6 KB in L1!)
    alignas(32) float W_eff[27 * 24];
    alignas(32) float B_int[24];
    for (int oc = 0; oc < 24; ++oc) B_int[oc] = B[oc];
    for (int ic = 0; ic < 3; ++ic) {
        for (int t = 0; t < 9; ++t) {
            const float* ws = W + (ic * 9 + t) * 24;
            float* wd = W_eff + (ic * 9 + t) * 24;
            for (int oc = 0; oc < 24; ++oc) {
                wd[oc] = ws[oc] * inv_s[ic];
                B_int[oc] += ws[oc] * neg_m[ic];
            }
        }
    }
    const __m256 bi0 = _mm256_load_ps(B_int + 0);
    const __m256 bi1 = _mm256_load_ps(B_int + 8);
    const __m256 bi2 = _mm256_load_ps(B_int + 16);
    const int c0 = img_is_bgr ? 2 : 0, c1 = 1, c2 = img_is_bgr ? 0 : 2;

    int oy0, oy1;
    split_range(H_out, tid, nth, oy0, oy1);
    for (int oy = oy0; oy < oy1; ++oy) {
        const int iy0 = oy * 2 - 1;
        const bool y_in = (oy > 0 && oy < H_out - 1);
        for (int ox = 0; ox < W_out; ++ox) {
            const int ix0 = ox * 2 - 1;
            __m256 acc0, acc1, acc2;
            if (y_in && ox > 0 && ox < W_out - 1) {
                acc0 = bi0; acc1 = bi1; acc2 = bi2;
                for (int ky = 0; ky < 3; ++ky) {
                    if (use_u8) {
                        const uint8_t* row_u8 = img_hwc_u8 + ((iy0 + ky) * W_in + ix0) * 3;
                        for (int kx = 0; kx < 3; ++kx) {
                            const uint8_t* px = row_u8 + kx * 3;
                            const float* w0 = W_eff + (0 * 9 + ky * 3 + kx) * 24;
                            const float* w1 = W_eff + (1 * 9 + ky * 3 + kx) * 24;
                            const float* w2 = W_eff + (2 * 9 + ky * 3 + kx) * 24;
                            __m256 vp0 = _mm256_set1_ps((float)px[c0]);
                            __m256 vp1 = _mm256_set1_ps((float)px[c1]);
                            __m256 vp2 = _mm256_set1_ps((float)px[c2]);
                            acc0 = _mm256_fmadd_ps(vp0, _mm256_load_ps(w0 + 0), acc0);
                            acc1 = _mm256_fmadd_ps(vp0, _mm256_load_ps(w0 + 8), acc1);
                            acc2 = _mm256_fmadd_ps(vp0, _mm256_load_ps(w0 + 16), acc2);
                            acc0 = _mm256_fmadd_ps(vp1, _mm256_load_ps(w1 + 0), acc0);
                            acc1 = _mm256_fmadd_ps(vp1, _mm256_load_ps(w1 + 8), acc1);
                            acc2 = _mm256_fmadd_ps(vp1, _mm256_load_ps(w1 + 16), acc2);
                            acc0 = _mm256_fmadd_ps(vp2, _mm256_load_ps(w2 + 0), acc0);
                            acc1 = _mm256_fmadd_ps(vp2, _mm256_load_ps(w2 + 8), acc1);
                            acc2 = _mm256_fmadd_ps(vp2, _mm256_load_ps(w2 + 16), acc2);
                        }
                    } else {
                        int base_px = (iy0 + ky) * W_in + ix0;
                        const float* r0 = ch0 + base_px;
                        const float* r1 = ch1 + base_px;
                        const float* r2 = ch2 + base_px;
                        for (int kx = 0; kx < 3; ++kx) {
                            const float* w0 = W_eff + (0 * 9 + ky * 3 + kx) * 24;
                            const float* w1 = W_eff + (1 * 9 + ky * 3 + kx) * 24;
                            const float* w2 = W_eff + (2 * 9 + ky * 3 + kx) * 24;
                            __m256 vp0 = _mm256_set1_ps(r0[kx]);
                            __m256 vp1 = _mm256_set1_ps(r1[kx]);
                            __m256 vp2 = _mm256_set1_ps(r2[kx]);
                            acc0 = _mm256_fmadd_ps(vp0, _mm256_load_ps(w0 + 0), acc0);
                            acc1 = _mm256_fmadd_ps(vp0, _mm256_load_ps(w0 + 8), acc1);
                            acc2 = _mm256_fmadd_ps(vp0, _mm256_load_ps(w0 + 16), acc2);
                            acc0 = _mm256_fmadd_ps(vp1, _mm256_load_ps(w1 + 0), acc0);
                            acc1 = _mm256_fmadd_ps(vp1, _mm256_load_ps(w1 + 8), acc1);
                            acc2 = _mm256_fmadd_ps(vp1, _mm256_load_ps(w1 + 16), acc2);
                            acc0 = _mm256_fmadd_ps(vp2, _mm256_load_ps(w2 + 0), acc0);
                            acc1 = _mm256_fmadd_ps(vp2, _mm256_load_ps(w2 + 8), acc1);
                            acc2 = _mm256_fmadd_ps(vp2, _mm256_load_ps(w2 + 16), acc2);
                        }
                    }
                }
            } else {
                acc0 = _mm256_loadu_ps(B + 0);
                acc1 = _mm256_loadu_ps(B + 8);
                acc2 = _mm256_loadu_ps(B + 16);
                for (int ky = 0; ky < 3; ++ky) {
                    int iy = iy0 + ky;
                    if ((unsigned)iy >= (unsigned)H_in) continue;
                    int row_off = iy * W_in;
                    for (int kx = 0; kx < 3; ++kx) {
                        int ix = ix0 + kx;
                        if ((unsigned)ix >= (unsigned)W_in) continue;
                        int px_i = row_off + ix;
                        float p0, p1, p2;
                        if (use_u8) {
                            const uint8_t* px = img_hwc_u8 + px_i * 3;
                            p0 = (float)px[c0] * inv_s[0] + neg_m[0];
                            p1 = (float)px[c1] * inv_s[1] + neg_m[1];
                            p2 = (float)px[c2] * inv_s[2] + neg_m[2];
                        } else {
                            p0 = ch0[px_i] * inv_s[0] + neg_m[0];
                            p1 = ch1[px_i] * inv_s[1] + neg_m[1];
                            p2 = ch2[px_i] * inv_s[2] + neg_m[2];
                        }
                        const float* w0 = W + (0 * 9 + ky * 3 + kx) * 24;
                        const float* w1 = W + (1 * 9 + ky * 3 + kx) * 24;
                        const float* w2 = W + (2 * 9 + ky * 3 + kx) * 24;
                        __m256 vp0 = _mm256_set1_ps(p0), vp1 = _mm256_set1_ps(p1), vp2 = _mm256_set1_ps(p2);
                        acc0 = _mm256_fmadd_ps(vp0, _mm256_loadu_ps(w0 + 0), acc0);
                        acc1 = _mm256_fmadd_ps(vp0, _mm256_loadu_ps(w0 + 8), acc1);
                        acc2 = _mm256_fmadd_ps(vp0, _mm256_loadu_ps(w0 + 16), acc2);
                        acc0 = _mm256_fmadd_ps(vp1, _mm256_loadu_ps(w1 + 0), acc0);
                        acc1 = _mm256_fmadd_ps(vp1, _mm256_loadu_ps(w1 + 8), acc1);
                        acc2 = _mm256_fmadd_ps(vp1, _mm256_loadu_ps(w1 + 16), acc2);
                        acc0 = _mm256_fmadd_ps(vp2, _mm256_loadu_ps(w2 + 0), acc0);
                        acc1 = _mm256_fmadd_ps(vp2, _mm256_loadu_ps(w2 + 8), acc1);
                        acc2 = _mm256_fmadd_ps(vp2, _mm256_loadu_ps(w2 + 16), acc2);
                    }
                }
            }
            acc0 = fast_silu_nr_avx2(acc0);
            acc1 = fast_silu_nr_avx2(acc1);
            acc2 = fast_silu_nr_avx2(acc2);
            uint8_t* dst = Y + (oy * W_out + ox) * 32;
            _mm_storeu_si128((__m128i*)(dst + 0), quant_pack16_u8(acc0, acc1, v_inv_out, v_zp_out));
            __m128i hi16 = quant_pack16_u8(acc2, _mm256_setzero_ps(), v_inv_out, v_zp_out);
            _mm_storel_epi64((__m128i*)(dst + 16), hi16);
            std::memset(dst + 24, zp_byte, 8);
        }
    }
    bar.wait();
}

// Helper epilogue for 16 output channels of row m in VNNI convs
static inline void finish_vnni_row16(
    int m, int nb, int W_out, int N_out, int y_stride,
    __m256i acc0, __m256i acc1,
    __m256 sc0, __m256 sc1, __m256 bi0, __m256 bi1,
    const OpDesc& op, const uint8_t* arena, const uint8_t* blob, uint8_t* Y,
    __m256& row_max_vec
) {
    __m256 f0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc0), sc0, bi0);
    __m256 f1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc1), sc1, bi1);
    const int c = nb * 16;

    if (op.has_silu == 2) {
        f0 = fast_silu_nr_avx2(f0);
        f1 = fast_silu_nr_avx2(f1);
    }
    if (op.res1_off >= 0 && op.out_mode != OUT_F32_ADD_MAP) {
        __m256 r0, r1;
        load_u8_16_to_f32(arena + op.res1_off + m * N_out + c, r0, r1);
        __m256 rs = _mm256_set1_ps(op.r1_scale);
        f0 = _mm256_fmadd_ps(r0, rs, f0);
        f1 = _mm256_fmadd_ps(r1, rs, f1);
    }
    if (op.has_silu == 3) {
        f0 = fast_silu_nr_avx2(f0);
        f1 = fast_silu_nr_avx2(f1);
    }
    if (op.res2_off >= 0) {
        __m256 r0, r1;
        load_u8_16_to_f32(arena + op.res2_off + m * N_out + c, r0, r1);
        __m256 rs = _mm256_set1_ps(op.r2_scale);
        f0 = _mm256_fmadd_ps(r0, rs, f0);
        f1 = _mm256_fmadd_ps(r1, rs, f1);
    }
    if (op.up2x_off >= 0) {
        int y = m / W_out, x = m - y * W_out;
        int m_lo = (y >> 1) * (W_out >> 1) + (x >> 1);
        __m256 u0, u1;
        load_u8_16_to_f32(arena + op.up2x_off + m_lo * N_out + c, u0, u1);
        __m256 us = _mm256_set1_ps(op.up_scale);
        f0 = _mm256_fmadd_ps(u0, us, f0);
        f1 = _mm256_fmadd_ps(u1, us, f1);
    }
    if (op.has_silu == 1) {
        f0 = fast_silu_nr_avx2(f0);
        f1 = fast_silu_nr_avx2(f1);
    }

    if (op.out_mode == OUT_U8) {
        __m256 ivs = _mm256_set1_ps(op.out_inv_scale);
        __m256 ozp = _mm256_set1_ps(op.out_zp);
        _mm_storeu_si128((__m128i*)(Y + m * y_stride + c), quant_pack16_u8(f0, f1, ivs, ozp));
    } else if (op.out_mode == OUT_U8_PER_CH) {
        // Per-channel [inv_scale (N), ozp_per_ch (N)] stored at extra_w_off!
        const float* ivs_p = reinterpret_cast<const float*>(blob + op.extra_w_off) + c;
        const float* ozp_p = ivs_p + N_out;
        __m256i q0 = _mm256_cvtps_epi32(_mm256_fmadd_ps(f0, _mm256_loadu_ps(ivs_p), _mm256_loadu_ps(ozp_p)));
        __m256i q1 = _mm256_cvtps_epi32(_mm256_fmadd_ps(f1, _mm256_loadu_ps(ivs_p + 8), _mm256_loadu_ps(ozp_p + 8)));
        __m256i p16 = _mm256_permute4x64_epi64(_mm256_packs_epi32(q0, q1), 0xD8);
        __m256i p8 = _mm256_packus_epi16(p16, p16);
        __m128i u8_16 = _mm_unpacklo_epi64(_mm256_castsi256_si128(p8), _mm256_extracti128_si256(p8, 1));
        _mm_storeu_si128((__m128i*)(Y + m * y_stride + c), u8_16);
    } else if (op.out_mode == OUT_F32) {
        float* yf = reinterpret_cast<float*>(Y) + m * y_stride + c;
        _mm256_storeu_ps(yf + 0, f0);
        _mm256_storeu_ps(yf + 8, f1);
    } else if (op.out_mode == OUT_F32_ADD_MAP) {
        if (op.res1_off >= 0) {
            const float* pf = reinterpret_cast<const float*>(arena + op.res1_off) + m * N_out + c;
            f0 = _mm256_add_ps(f0, _mm256_loadu_ps(pf + 0));
            f1 = _mm256_add_ps(f1, _mm256_loadu_ps(pf + 8));
        }
        const float* bmap = reinterpret_cast<const float*>(blob + op.extra_w_off) + m * N_out + c;
        float* yf = reinterpret_cast<float*>(Y) + m * y_stride + c;
        _mm256_storeu_ps(yf + 0, _mm256_add_ps(f0, _mm256_loadu_ps(bmap + 0)));
        _mm256_storeu_ps(yf + 8, _mm256_add_ps(f1, _mm256_loadu_ps(bmap + 8)));
    } else if (op.out_mode == OUT_CLS0_F32) {
        float* yf = reinterpret_cast<float*>(Y) + m * y_stride + c;
        _mm256_storeu_ps(yf + 0, f0);
        _mm256_storeu_ps(yf + 8, f1);
        row_max_vec = _mm256_max_ps(row_max_vec, _mm256_max_ps(f0, f1));
    }
}

// Core VNNI GEMM tile for up to 6 rows [m0 .. m0 + m_cnt - 1]
static inline void run_vnni_rows(
    int m0, int m_cnt,
    const uint8_t* r0, const uint8_t* r1, const uint8_t* r2,
    const uint8_t* r3, const uint8_t* r4, const uint8_t* r5,
    int K, const OpDesc& op, const uint8_t* blob, uint8_t* arena, uint8_t* Y
) {
    const int N = op.C_out;
    const int n_blocks = N / 16;
    const int k4 = K / 4;
    const int8_t* W_packed = reinterpret_cast<const int8_t*>(blob + op.w_off);
    const float* scale = reinterpret_cast<const float*>(blob + op.sc_off);
    const float* bias = reinterpret_cast<const float*>(blob + op.bi_off);

    __m256 rmax[6];
    if (op.out_mode == OUT_CLS0_F32) {
        for (int i = 0; i < 6; ++i) rmax[i] = _mm256_set1_ps(-1.0e30f);
    }

    if (m_cnt == 6) {
        for (int nb = 0; nb < n_blocks; ++nb) {
            __m256i a00 = _mm256_setzero_si256(), a01 = _mm256_setzero_si256();
            __m256i a10 = _mm256_setzero_si256(), a11 = _mm256_setzero_si256();
            __m256i a20 = _mm256_setzero_si256(), a21 = _mm256_setzero_si256();
            __m256i a30 = _mm256_setzero_si256(), a31 = _mm256_setzero_si256();
            __m256i a40 = _mm256_setzero_si256(), a41 = _mm256_setzero_si256();
            __m256i a50 = _mm256_setzero_si256(), a51 = _mm256_setzero_si256();
            const int8_t* wp = W_packed + nb * k4 * 64;
            for (int k = 0; k < k4; ++k) {
                __m256i w0 = _mm256_loadu_si256((const __m256i*)(wp + k * 64));
                __m256i w1 = _mm256_loadu_si256((const __m256i*)(wp + k * 64 + 32));
                int32_t x_dw;
                std::memcpy(&x_dw, r0 + k * 4, 4); __m256i v0 = _mm256_set1_epi32(x_dw);
                a00 = _mm256_dpbusd_epi32(a00, v0, w0); a01 = _mm256_dpbusd_epi32(a01, v0, w1);
                std::memcpy(&x_dw, r1 + k * 4, 4); __m256i v1 = _mm256_set1_epi32(x_dw);
                a10 = _mm256_dpbusd_epi32(a10, v1, w0); a11 = _mm256_dpbusd_epi32(a11, v1, w1);
                std::memcpy(&x_dw, r2 + k * 4, 4); __m256i v2 = _mm256_set1_epi32(x_dw);
                a20 = _mm256_dpbusd_epi32(a20, v2, w0); a21 = _mm256_dpbusd_epi32(a21, v2, w1);
                std::memcpy(&x_dw, r3 + k * 4, 4); __m256i v3 = _mm256_set1_epi32(x_dw);
                a30 = _mm256_dpbusd_epi32(a30, v3, w0); a31 = _mm256_dpbusd_epi32(a31, v3, w1);
                std::memcpy(&x_dw, r4 + k * 4, 4); __m256i v4 = _mm256_set1_epi32(x_dw);
                a40 = _mm256_dpbusd_epi32(a40, v4, w0); a41 = _mm256_dpbusd_epi32(a41, v4, w1);
                std::memcpy(&x_dw, r5 + k * 4, 4); __m256i v5 = _mm256_set1_epi32(x_dw);
                a50 = _mm256_dpbusd_epi32(a50, v5, w0); a51 = _mm256_dpbusd_epi32(a51, v5, w1);
            }
            __m256 sc0 = _mm256_loadu_ps(scale + nb * 16), sc1 = _mm256_loadu_ps(scale + nb * 16 + 8);
            __m256 bi0 = _mm256_loadu_ps(bias + nb * 16),  bi1 = _mm256_loadu_ps(bias + nb * 16 + 8);
            finish_vnni_row16(m0 + 0, nb, op.W, N, op.y_stride, a00, a01, sc0, sc1, bi0, bi1, op, arena, blob, Y, rmax[0]);
            finish_vnni_row16(m0 + 1, nb, op.W, N, op.y_stride, a10, a11, sc0, sc1, bi0, bi1, op, arena, blob, Y, rmax[1]);
            finish_vnni_row16(m0 + 2, nb, op.W, N, op.y_stride, a20, a21, sc0, sc1, bi0, bi1, op, arena, blob, Y, rmax[2]);
            finish_vnni_row16(m0 + 3, nb, op.W, N, op.y_stride, a30, a31, sc0, sc1, bi0, bi1, op, arena, blob, Y, rmax[3]);
            finish_vnni_row16(m0 + 4, nb, op.W, N, op.y_stride, a40, a41, sc0, sc1, bi0, bi1, op, arena, blob, Y, rmax[4]);
            finish_vnni_row16(m0 + 5, nb, op.W, N, op.y_stride, a50, a51, sc0, sc1, bi0, bi1, op, arena, blob, Y, rmax[5]);
        }
    } else {
        const uint8_t* rows[6] = {r0, r1, r2, r3, r4, r5};
        for (int i = 0; i < m_cnt; ++i) {
            for (int nb = 0; nb < n_blocks; ++nb) {
                __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256();
                const int8_t* wp = W_packed + nb * k4 * 64;
                for (int k = 0; k < k4; ++k) {
                    __m256i w0 = _mm256_loadu_si256((const __m256i*)(wp + k * 64));
                    __m256i w1 = _mm256_loadu_si256((const __m256i*)(wp + k * 64 + 32));
                    int32_t x_dw;
                    std::memcpy(&x_dw, rows[i] + k * 4, 4);
                    __m256i vx = _mm256_set1_epi32(x_dw);
                    a0 = _mm256_dpbusd_epi32(a0, vx, w0);
                    a1 = _mm256_dpbusd_epi32(a1, vx, w1);
                }
                __m256 sc0 = _mm256_loadu_ps(scale + nb * 16), sc1 = _mm256_loadu_ps(scale + nb * 16 + 8);
                __m256 bi0 = _mm256_loadu_ps(bias + nb * 16),  bi1 = _mm256_loadu_ps(bias + nb * 16 + 8);
                finish_vnni_row16(m0 + i, nb, op.W, N, op.y_stride, a0, a1, sc0, sc1, bi0, bi1, op, arena, blob, Y, rmax[i]);
            }
        }
    }

    if (op.out_mode == OUT_CLS0_F32) {
        float* cmax_out = reinterpret_cast<float*>(arena + op.aux_dst_off);
        for (int i = 0; i < m_cnt; ++i) {
            cmax_out[m0 + i] = hmax256_ps(rmax[i]);
        }
    }
}

// 2. 1x1 Pointwise VNNI Conv (supports in-place strided split + residuals + upsample2x + SiLU + u8/f32/cls0)
static void exec_pw_vnni_omp(
    const OpDesc& op, const uint8_t* blob, uint8_t* arena,
    int tid, int nth, SpinBarrier& bar
) {
    const int M = op.H * op.W;
    const int K = op.C_in;
    const int xs = op.x_stride;
    const uint8_t* X = arena + op.src_off + op.x_ch_off;
    uint8_t* Y = arena + op.dst_off;

    int t0, t1;
    split_range((M + 5) / 6, tid, nth, t0, t1);
    for (int t = t0; t < t1; ++t) {
        int m0 = t * 6;
        int rem = std::min(6, M - m0);
        const uint8_t* r0 = X + (m0 + 0) * xs;
        const uint8_t* r1 = rem > 1 ? X + (m0 + 1) * xs : r0;
        const uint8_t* r2 = rem > 2 ? X + (m0 + 2) * xs : r0;
        const uint8_t* r3 = rem > 3 ? X + (m0 + 3) * xs : r0;
        const uint8_t* r4 = rem > 4 ? X + (m0 + 4) * xs : r0;
        const uint8_t* r5 = rem > 5 ? X + (m0 + 5) * xs : r0;
        run_vnni_rows(m0, rem, r0, r1, r2, r3, r4, r5, K, op, blob, arena, Y);
    }
    bar.wait();
}

// 3. 3x3 Dense VNNI Conv (stem[1] s=2 and PartialRepBlock.spatial s=1)
static void exec_conv3x3_vnni_omp(
    const OpDesc& op, const uint8_t* blob, uint8_t* arena,
    int tid, int nth, SpinBarrier& bar
) {
    const int H_out = op.H, W_out = op.W, M = H_out * W_out;
    const int st = op.stride;
    const int H_in = H_out * st, W_in = W_out * st;
    const int C_in = op.C_in;
    const int K_tot = 9 * C_in;
    const int xs = op.x_stride;
    const uint8_t* X = arena + op.src_off + op.x_ch_off;
    uint8_t* Y = arena + op.dst_off;
    const uint8_t zp_u8 = (uint8_t)op.x_zp;

    ConvPatch<uint8_t, 6 * 9 * 64> scratch;
    uint8_t* patch = scratch.data(6u * K_tot);

    int t0, t1;
    split_range((M + 5) / 6, tid, nth, t0, t1);
    for (int t = t0; t < t1; ++t) {
        int m0 = t * 6;
        int rem = std::min(6, M - m0);
        for (int i = 0; i < rem; ++i) {
            int m = m0 + i;
            int oy = m / W_out, ox = m - oy * W_out;
            int iy0 = oy * st - 1, ix0 = ox * st - 1;
            uint8_t* dst_p = patch + i * K_tot;
            for (int ky = 0; ky < 3; ++ky) {
                int iy = iy0 + ky;
                for (int kx = 0; kx < 3; ++kx) {
                    int ix = ix0 + kx;
                    uint8_t* tap_p = dst_p + (ky * 3 + kx) * C_in;
                    if ((unsigned)iy < (unsigned)H_in && (unsigned)ix < (unsigned)W_in) {
                        std::memcpy(tap_p, X + (iy * W_in + ix) * xs, C_in);
                    } else {
                        std::memset(tap_p, zp_u8, C_in);
                    }
                }
            }
        }
        run_vnni_rows(
            m0, rem,
            patch + 0 * K_tot, patch + 1 * K_tot, patch + 2 * K_tot,
            patch + 3 * K_tot, patch + 4 * K_tot, patch + 5 * K_tot,
            K_tot, op, blob, arena, Y
        );
    }
    bar.wait();
}

// 4. 2x2 Stride-2 VNNI Conv (p3_from_c2: [160, 160, C_in] -> [80, 80, 128] + res1 + SiLU; supports S1 C_in=16 & S2 C_in=24/xs=32)
static void exec_conv2x2_s2_vnni_omp(
    const OpDesc& op, const uint8_t* blob, uint8_t* arena,
    int tid, int nth, SpinBarrier& bar
) {
    const int H_out = op.H, W_out = op.W, M = H_out * W_out;
    const int W_in = W_out * 2;
    const int C_in = op.C_in;
    const int xs = op.x_stride;
    const int K_tot = 4 * C_in;
    const uint8_t* X = arena + op.src_off;
    uint8_t* Y = arena + op.dst_off;

    ConvPatch<uint8_t, 6 * 128> scratch;
    uint8_t* patch = scratch.data(6u * K_tot);

    int t0, t1;
    split_range((M + 5) / 6, tid, nth, t0, t1);
    for (int t = t0; t < t1; ++t) {
        int m0 = t * 6;
        int rem = std::min(6, M - m0);
        for (int i = 0; i < rem; ++i) {
            int m = m0 + i;
            int oy = m / W_out, ox = m - oy * W_out;
            const uint8_t* row0 = X + ((oy * 2 + 0) * W_in + ox * 2) * xs;
            const uint8_t* row1 = X + ((oy * 2 + 1) * W_in + ox * 2) * xs;
            uint8_t* dst_p = patch + i * K_tot;
            if (xs == C_in) {
                std::memcpy(dst_p + 0, row0, 2 * C_in);
                std::memcpy(dst_p + 2 * C_in, row1, 2 * C_in);
            } else {
                std::memcpy(dst_p + 0 * C_in, row0, C_in);
                std::memcpy(dst_p + 1 * C_in, row0 + xs, C_in);
                std::memcpy(dst_p + 2 * C_in, row1, C_in);
                std::memcpy(dst_p + 3 * C_in, row1 + xs, C_in);
            }
        }
        run_vnni_rows(
            m0, rem,
            patch + 0 * K_tot, patch + 1 * K_tot, patch + 2 * K_tot,
            patch + 3 * K_tot, patch + 4 * K_tot, patch + 5 * K_tot,
            K_tot, op, blob, arena, Y
        );
    }
    bar.wait();
}

// 5. 15-bit int16 Depthwise 3x3 / 5x5 Conv (zero weight quantization loss, 4-pixel x-unrolled interior!)
static void exec_dw_i16_omp(
    const OpDesc& op, const uint8_t* blob, uint8_t* arena,
    int tid, int nth, SpinBarrier& bar
) {
    const int H_out = op.H, W_out = op.W, C = op.C_out;
    const int K = op.K_sz, st = op.stride, pad = K / 2;
    const int H_in = H_out * st, W_in = W_out * st;
    const int n_taps = K * K;            // 9 or 25
    const int n_pairs = (n_taps + 1) / 2; // 5 or 13
    const int stride_y = W_in * C;

    const uint8_t* X = arena + op.src_off;
    uint8_t* Y = arena + op.dst_off;
    const int16_t* W_pairs = reinterpret_cast<const int16_t*>(blob + op.w_off); // [n_pairs, C * 2]
    const float* scale = reinterpret_cast<const float*>(blob + op.sc_off);
    const float* bias = reinterpret_cast<const float*>(blob + op.bi_off);
    const float* ivs_arr = (op.out_mode == OUT_U8_PER_CH) ? reinterpret_cast<const float*>(blob + op.extra_w_off) : nullptr;

    const __m128i zp128 = _mm_set1_epi8((char)(uint8_t)op.x_zp);
    const __m256 v_inv_out = _mm256_set1_ps(op.out_inv_scale);
    const __m256 v_zp_out = _mm256_set1_ps(op.out_zp);
    const __m256 v_xscale = _mm256_set1_ps(op.x_scale);

    int oy0, oy1;
    split_range(H_out, tid, nth, oy0, oy1);
    for (int oy = oy0; oy < oy1; ++oy) {
        const int iy0 = oy * st - pad;
        const bool y_interior = (iy0 >= 0) && (iy0 + K - 1 < H_in);

        if (y_interior && st == 1) {
            // Fast 4-pixel-unrolled channel-outer interior loop for stride=1!
            int ox = 0;
            for (; ox < pad; ++ox) {
                uint8_t* dst = Y + (oy * W_out + ox) * (op.out_mode == OUT_CPE_F32 ? C * 4 : C);
                for (int c = 0; c < C; c += 16) {
                    __m256i acc0 = _mm256_setzero_si256(), acc1 = _mm256_setzero_si256();
                    for (int p = 0; p < n_pairs; ++p) {
                        int t0 = 2 * p, t1 = 2 * p + 1;
                        int ix0_t = ox - pad + (t0 % K);
                        __m128i b0 = ((unsigned)ix0_t < (unsigned)W_in)
                            ? _mm_loadu_si128((const __m128i*)(X + (iy0 + t0 / K) * stride_y + ix0_t * C + c)) : zp128;
                        __m128i b1 = zp128;
                        if (t1 < n_taps) {
                            int ix1_t = ox - pad + (t1 % K);
                            if ((unsigned)ix1_t < (unsigned)W_in)
                                b1 = _mm_loadu_si128((const __m128i*)(X + (iy0 + t1 / K) * stride_y + ix1_t * C + c));
                        }
                        __m256i xa = _mm256_cvtepu8_epi16(b0), xb = _mm256_cvtepu8_epi16(b1);
                        const __m256i* wptr = (const __m256i*)(W_pairs + p * C * 2 + c * 2);
                        acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(_mm256_unpacklo_epi16(xa, xb), _mm256_loadu_si256(wptr)));
                        acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(_mm256_unpackhi_epi16(xa, xb), _mm256_loadu_si256(wptr + 1)));
                    }
                    __m256i lo8 = _mm256_permute2x128_si256(acc0, acc1, 0x20);
                    __m256i hi8 = _mm256_permute2x128_si256(acc0, acc1, 0x31);
                    __m256 f0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(lo8), _mm256_loadu_ps(scale + c), _mm256_loadu_ps(bias + c));
                    __m256 f1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(hi8), _mm256_loadu_ps(scale + c + 8), _mm256_loadu_ps(bias + c + 8));
                    if (op.out_mode == OUT_CPE_F32) {
                        __m256 r0, r1;
                        load_u8_16_to_f32(X + (oy * W_in + ox) * C + c, r0, r1);
                        float* yf = reinterpret_cast<float*>(dst) + c;
                        _mm256_storeu_ps(yf + 0, _mm256_fmadd_ps(r0, v_xscale, f0));
                        _mm256_storeu_ps(yf + 8, _mm256_fmadd_ps(r1, v_xscale, f1));
                    } else {
                        if (op.has_silu) { f0 = fast_silu_nr_avx2(f0); f1 = fast_silu_nr_avx2(f1); }
                        __m256 iv0 = ivs_arr ? _mm256_loadu_ps(ivs_arr + c) : v_inv_out;
                        __m256 iv1 = ivs_arr ? _mm256_loadu_ps(ivs_arr + c + 8) : v_inv_out;
                        _mm_storeu_si128((__m128i*)(dst + c), quant_pack16_u8_2s(f0, f1, iv0, iv1, v_zp_out));
                    }
                }
            }

            // Interior 4-pixel unrolled! Weights stay hot in L1/registers across 4 pixels!
            const int ox_end4 = W_out - pad - 3;
            for (; ox < ox_end4; ox += 4) {
                const uint8_t* base = X + iy0 * stride_y + (ox - pad) * C;
                for (int c = 0; c < C; c += 16) {
                    __m256i a00 = _mm256_setzero_si256(), a01 = _mm256_setzero_si256();
                    __m256i a10 = _mm256_setzero_si256(), a11 = _mm256_setzero_si256();
                    __m256i a20 = _mm256_setzero_si256(), a21 = _mm256_setzero_si256();
                    __m256i a30 = _mm256_setzero_si256(), a31 = _mm256_setzero_si256();

                    for (int p = 0; p < n_pairs; ++p) {
                        int t0 = 2 * p, t1 = 2 * p + 1;
                        const uint8_t* p0 = base + (t0 / K) * stride_y + (t0 % K) * C + c;
                        const uint8_t* p1 = (t1 < n_taps) ? (base + (t1 / K) * stride_y + (t1 % K) * C + c) : p0;
                        const __m256i* wptr = (const __m256i*)(W_pairs + p * C * 2 + c * 2);
                        __m256i w_lo = _mm256_loadu_si256(wptr);
                        __m256i w_hi = _mm256_loadu_si256(wptr + 1);

                        #define DW_STEP(pix, acc_lo, acc_hi) { \
                            __m256i xa = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(p0 + pix * C))); \
                            __m256i xb = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(p1 + pix * C))); \
                            acc_lo = _mm256_add_epi32(acc_lo, _mm256_madd_epi16(_mm256_unpacklo_epi16(xa, xb), w_lo)); \
                            acc_hi = _mm256_add_epi32(acc_hi, _mm256_madd_epi16(_mm256_unpackhi_epi16(xa, xb), w_hi)); \
                        }
                        DW_STEP(0, a00, a01);
                        DW_STEP(1, a10, a11);
                        DW_STEP(2, a20, a21);
                        DW_STEP(3, a30, a31);
                        #undef DW_STEP
                    }

                    __m256 sc0 = _mm256_loadu_ps(scale + c), sc1 = _mm256_loadu_ps(scale + c + 8);
                    __m256 bi0 = _mm256_loadu_ps(bias + c),  bi1 = _mm256_loadu_ps(bias + c + 8);
                    __m256 iv0 = ivs_arr ? _mm256_loadu_ps(ivs_arr + c) : v_inv_out;
                    __m256 iv1 = ivs_arr ? _mm256_loadu_ps(ivs_arr + c + 8) : v_inv_out;

                    #define DW_EPILOGUE(pix, acc_lo, acc_hi) { \
                        __m256i lo8 = _mm256_permute2x128_si256(acc_lo, acc_hi, 0x20); \
                        __m256i hi8 = _mm256_permute2x128_si256(acc_lo, acc_hi, 0x31); \
                        __m256 f0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(lo8), sc0, bi0); \
                        __m256 f1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(hi8), sc1, bi1); \
                        if (op.out_mode == OUT_CPE_F32) { \
                            __m256 r0, r1; \
                            load_u8_16_to_f32(X + (oy * W_in + ox + pix) * C + c, r0, r1); \
                            float* yf = reinterpret_cast<float*>(Y) + (oy * W_out + ox + pix) * C + c; \
                            _mm256_storeu_ps(yf + 0, _mm256_fmadd_ps(r0, v_xscale, f0)); \
                            _mm256_storeu_ps(yf + 8, _mm256_fmadd_ps(r1, v_xscale, f1)); \
                        } else { \
                            if (op.has_silu) { f0 = fast_silu_nr_avx2(f0); f1 = fast_silu_nr_avx2(f1); } \
                            _mm_storeu_si128((__m128i*)(Y + (oy * W_out + ox + pix) * C + c), quant_pack16_u8_2s(f0, f1, iv0, iv1, v_zp_out)); \
                        } \
                    }
                    DW_EPILOGUE(0, a00, a01);
                    DW_EPILOGUE(1, a10, a11);
                    DW_EPILOGUE(2, a20, a21);
                    DW_EPILOGUE(3, a30, a31);
                    #undef DW_EPILOGUE
                }
            }

            // Right border / remainder
            for (; ox < W_out; ++ox) {
                uint8_t* dst = Y + (oy * W_out + ox) * (op.out_mode == OUT_CPE_F32 ? C * 4 : C);
                for (int c = 0; c < C; c += 16) {
                    __m256i acc0 = _mm256_setzero_si256(), acc1 = _mm256_setzero_si256();
                    for (int p = 0; p < n_pairs; ++p) {
                        int t0 = 2 * p, t1 = 2 * p + 1;
                        int ix0_t = ox - pad + (t0 % K);
                        __m128i b0 = ((unsigned)ix0_t < (unsigned)W_in)
                            ? _mm_loadu_si128((const __m128i*)(X + (iy0 + t0 / K) * stride_y + ix0_t * C + c)) : zp128;
                        __m128i b1 = zp128;
                        if (t1 < n_taps) {
                            int ix1_t = ox - pad + (t1 % K);
                            if ((unsigned)ix1_t < (unsigned)W_in)
                                b1 = _mm_loadu_si128((const __m128i*)(X + (iy0 + t1 / K) * stride_y + ix1_t * C + c));
                        }
                        __m256i xa = _mm256_cvtepu8_epi16(b0), xb = _mm256_cvtepu8_epi16(b1);
                        const __m256i* wptr = (const __m256i*)(W_pairs + p * C * 2 + c * 2);
                        acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(_mm256_unpacklo_epi16(xa, xb), _mm256_loadu_si256(wptr)));
                        acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(_mm256_unpackhi_epi16(xa, xb), _mm256_loadu_si256(wptr + 1)));
                    }
                    __m256i lo8 = _mm256_permute2x128_si256(acc0, acc1, 0x20);
                    __m256i hi8 = _mm256_permute2x128_si256(acc0, acc1, 0x31);
                    __m256 f0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(lo8), _mm256_loadu_ps(scale + c), _mm256_loadu_ps(bias + c));
                    __m256 f1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(hi8), _mm256_loadu_ps(scale + c + 8), _mm256_loadu_ps(bias + c + 8));
                    if (op.out_mode == OUT_CPE_F32) {
                        __m256 r0, r1;
                        load_u8_16_to_f32(X + (oy * W_in + ox) * C + c, r0, r1);
                        float* yf = reinterpret_cast<float*>(dst) + c;
                        _mm256_storeu_ps(yf + 0, _mm256_fmadd_ps(r0, v_xscale, f0));
                        _mm256_storeu_ps(yf + 8, _mm256_fmadd_ps(r1, v_xscale, f1));
                    } else {
                        if (op.has_silu) { f0 = fast_silu_nr_avx2(f0); f1 = fast_silu_nr_avx2(f1); }
                        __m256 iv0 = ivs_arr ? _mm256_loadu_ps(ivs_arr + c) : v_inv_out;
                        __m256 iv1 = ivs_arr ? _mm256_loadu_ps(ivs_arr + c + 8) : v_inv_out;
                        _mm_storeu_si128((__m128i*)(dst + c), quant_pack16_u8_2s(f0, f1, iv0, iv1, v_zp_out));
                    }
                }
            }
        } else {
            // Top/bottom border rows or stride=2
            for (int ox = 0; ox < W_out; ++ox) {
                const int ix0 = ox * st - pad;
                uint8_t* dst = Y + (oy * W_out + ox) * (op.out_mode == OUT_CPE_F32 ? C * 4 : C);
                for (int c = 0; c < C; c += 16) {
                    __m256i acc0 = _mm256_setzero_si256(), acc1 = _mm256_setzero_si256();
                    for (int p = 0; p < n_pairs; ++p) {
                        int t0 = 2 * p, t1 = 2 * p + 1;
                        int iy0_t = iy0 + t0 / K, ix0_t = ix0 + t0 % K;
                        __m128i b0 = ((unsigned)iy0_t < (unsigned)H_in && (unsigned)ix0_t < (unsigned)W_in)
                            ? _mm_loadu_si128((const __m128i*)(X + iy0_t * stride_y + ix0_t * C + c)) : zp128;
                        __m128i b1 = zp128;
                        if (t1 < n_taps) {
                            int iy1_t = iy0 + t1 / K, ix1_t = ix0 + t1 % K;
                            if ((unsigned)iy1_t < (unsigned)H_in && (unsigned)ix1_t < (unsigned)W_in)
                                b1 = _mm_loadu_si128((const __m128i*)(X + iy1_t * stride_y + ix1_t * C + c));
                        }
                        __m256i xa = _mm256_cvtepu8_epi16(b0), xb = _mm256_cvtepu8_epi16(b1);
                        const __m256i* wptr = (const __m256i*)(W_pairs + p * C * 2 + c * 2);
                        acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(_mm256_unpacklo_epi16(xa, xb), _mm256_loadu_si256(wptr)));
                        acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(_mm256_unpackhi_epi16(xa, xb), _mm256_loadu_si256(wptr + 1)));
                    }
                    __m256i lo8 = _mm256_permute2x128_si256(acc0, acc1, 0x20);
                    __m256i hi8 = _mm256_permute2x128_si256(acc0, acc1, 0x31);
                    __m256 f0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(lo8), _mm256_loadu_ps(scale + c), _mm256_loadu_ps(bias + c));
                    __m256 f1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(hi8), _mm256_loadu_ps(scale + c + 8), _mm256_loadu_ps(bias + c + 8));
                    if (op.out_mode == OUT_CPE_F32) {
                        __m256 r0, r1;
                        load_u8_16_to_f32(X + (oy * W_in + ox) * C + c, r0, r1);
                        float* yf = reinterpret_cast<float*>(dst) + c;
                        _mm256_storeu_ps(yf + 0, _mm256_fmadd_ps(r0, v_xscale, f0));
                        _mm256_storeu_ps(yf + 8, _mm256_fmadd_ps(r1, v_xscale, f1));
                    } else {
                        if (op.has_silu) { f0 = fast_silu_nr_avx2(f0); f1 = fast_silu_nr_avx2(f1); }
                        __m256 iv0 = ivs_arr ? _mm256_loadu_ps(ivs_arr + c) : v_inv_out;
                        __m256 iv1 = ivs_arr ? _mm256_loadu_ps(ivs_arr + c + 8) : v_inv_out;
                        _mm_storeu_si128((__m128i*)(dst + c), quant_pack16_u8_2s(f0, f1, iv0, iv1, v_zp_out));
                    }
                }
            }
        }
    }
    bar.wait();
}

// 6. GroupNorm(1) + Affine + Quantize(z_u8, x_cpe_u8) + AvgPool(kv_stride -> z_pool_u8)
static void exec_gn_pool_omp(
    const OpDesc& op, const uint8_t* blob, uint8_t* arena,
    double* shared_sum, double* shared_sq, int tid, int n_threads, SpinBarrier& bar
) {
    const int H = op.H, W = op.W, C = op.C_in;
    const int N_elem = H * W * C;
    const int kv_s = op.stride;
    const float* X = reinterpret_cast<const float*>(arena + op.src_off);
    uint8_t* Z_u8 = arena + op.dst_off;
    uint8_t* Z_pool_u8 = arena + op.aux_dst_off;
    uint8_t* X_cpe_u8 = arena + op.aux2_dst_off;

    const float* norm_w = reinterpret_cast<const float*>(blob + op.w_off);
    const float* norm_b = reinterpret_cast<const float*>(blob + op.bi_off);

    double lsum = 0.0, lsq = 0.0;
    int v0_idx, v1_idx;
    split_range(N_elem / 8, tid, n_threads, v0_idx, v1_idx);
    for (int vi = v0_idx; vi < v1_idx; ++vi) {
        __m256 v = _mm256_loadu_ps(X + vi * 8);
        lsum += (double)hsum256_ps(v);
        lsq += (double)hsum256_ps(_mm256_mul_ps(v, v));
    }
    shared_sum[tid] = lsum;
    shared_sq[tid] = lsq;
    bar.wait();

    double tsum = 0.0, tsq = 0.0;
    for (int t = 0; t < n_threads; ++t) { tsum += shared_sum[t]; tsq += shared_sq[t]; }
    double mean_d = tsum / (double)N_elem;
    double var_d = std::max(0.0, tsq / (double)N_elem - mean_d * mean_d);
    float mean_f = (float)mean_d;
    float rstd_f = (float)(1.0 / std::sqrt(var_d + (double)op.x_scale)); // gn_eps stored in x_scale!

    const __m256 v_mean = _mm256_set1_ps(mean_f);
    const __m256 v_rstd = _mm256_set1_ps(rstd_f);
    const __m256 v_z_inv = _mm256_set1_ps(op.out_inv_scale);
    const __m256 v_z_zp = _mm256_set1_ps(op.out_zp);
    const __m256 v_x_inv = _mm256_set1_ps(op.aux_inv_scale);
    const __m256 v_x_zp = _mm256_set1_ps(op.aux_zp);

    // Overwrite X in-place with normalized z_f32 AFTER quantizing X -> X_cpe_u8!
    float* Z_f32 = reinterpret_cast<float*>(arena + op.src_off);
    const int HW = H * W;
    int m0_idx, m1_idx;
    split_range(HW, tid, n_threads, m0_idx, m1_idx);
    for (int m = m0_idx; m < m1_idx; ++m) {
        float* row = Z_f32 + m * C;
        uint8_t* zu = Z_u8 + m * C;
        uint8_t* xu = X_cpe_u8 + m * C;
        for (int c = 0; c < C; c += 16) {
            __m256 x0 = _mm256_loadu_ps(row + c);
            __m256 x1 = _mm256_loadu_ps(row + c + 8);
            _mm_storeu_si128((__m128i*)(xu + c), quant_pack16_u8(x0, x1, v_x_inv, v_x_zp));

            __m256 n0 = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_sub_ps(x0, v_mean), v_rstd), _mm256_loadu_ps(norm_w + c), _mm256_loadu_ps(norm_b + c));
            __m256 n1 = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_sub_ps(x1, v_mean), v_rstd), _mm256_loadu_ps(norm_w + c + 8), _mm256_loadu_ps(norm_b + c + 8));
            _mm256_storeu_ps(row + c, n0);
            _mm256_storeu_ps(row + c + 8, n1);
            _mm_storeu_si128((__m128i*)(zu + c), quant_pack16_u8(n0, n1, v_z_inv, v_z_zp));
        }
    }
    bar.wait();

    if (kv_s > 1) {
        const int Hk = H / kv_s, Wk = W / kv_s;
        const __m256 v_inv_area = _mm256_set1_ps(1.0f / (float)(kv_s * kv_s));
        const __m256 v_p_inv = _mm256_set1_ps(op.r1_scale); // pool_inv_scale in r1_scale, pool_zp in r2_scale!
        const __m256 v_p_zp = _mm256_set1_ps(op.r2_scale);
        int ky0, ky1;
        split_range(Hk, tid, n_threads, ky0, ky1);
        for (int ky = ky0; ky < ky1; ++ky) {
            for (int kx = 0; kx < Wk; ++kx) {
                uint8_t* pu = Z_pool_u8 + (ky * Wk + kx) * C;
                for (int c = 0; c < C; c += 16) {
                    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
                    for (int dy = 0; dy < kv_s; ++dy) {
                        const float* r_ptr = Z_f32 + ((ky * kv_s + dy) * W + kx * kv_s) * C + c;
                        for (int dx = 0; dx < kv_s; ++dx) {
                            s0 = _mm256_add_ps(s0, _mm256_loadu_ps(r_ptr + dx * C));
                            s1 = _mm256_add_ps(s1, _mm256_loadu_ps(r_ptr + dx * C + 8));
                        }
                    }
                    s0 = _mm256_mul_ps(s0, v_inv_area);
                    s1 = _mm256_mul_ps(s1, v_inv_area);
                    _mm_storeu_si128((__m128i*)(pu + c), quant_pack16_u8(s0, s1, v_p_inv, v_p_zp));
                }
            }
        }
        bar.wait();
    }
}

// 7. 4-Head 2D-RoPE + SDPA (1 head per thread! Head dim = 32, heads = 4)
static void exec_rope_attn_omp(
    const OpDesc& op, const uint8_t* blob, uint8_t* arena,
    int tid, int nth, SpinBarrier& bar
) {
    const int HW = op.H * op.W;
    const int HkWk = op.K_sz; // e.g. 100
    const int D = 128;        // 4 heads * 32
    const float* Q_in = reinterpret_cast<const float*>(arena + op.src_off);      // [HW, 128]
    const float* K_in = reinterpret_cast<const float*>(arena + op.res1_off);     // [HkWk, 128]
    const float* V_in = reinterpret_cast<const float*>(arena + op.res2_off);     // [HkWk, 128]
    uint8_t* Val_u8 = arena + op.dst_off;                                        // [HW, 128]

    // Pre-scaled RoPE tables at extra_w_off: cos_q [HW, 32], sin_q_s [HW, 32], cos_k [HkWk, 32], sin_k_s [HkWk, 32]
    const float* cos_q = reinterpret_cast<const float*>(blob + op.extra_w_off);
    const float* sin_q = cos_q + HW * 32;
    const float* cos_k = sin_q + HW * 32;
    const float* sin_k = cos_k + HkWk * 32;

    const __m256 v_inv_s = _mm256_set1_ps(op.out_inv_scale);
    const __m256 v_zp = _mm256_set1_ps(op.out_zp);

    int q0_idx, q1_idx;
    split_range(4 * HW, tid, nth, q0_idx, q1_idx);
    int cur_h = -1;
    alignas(64) float kh_stack[512 * 32];
    alignas(64) float vh_stack[512 * 32];
    alignas(64) float scores_stack[512];
    // The dynamic key/value buffers need unaligned SIMD accesses.
    std::vector<float> kh_dyn, vh_dyn, scores_dyn;
    float* kh_buf = kh_stack;
    float* vh_buf = vh_stack;
    float* scores = scores_stack;
    if (HkWk > 512) {
        kh_dyn.resize((size_t)HkWk * 32);
        vh_dyn.resize((size_t)HkWk * 32);
        scores_dyn.resize((size_t)HkWk);
        kh_buf = kh_dyn.data();
        vh_buf = vh_dyn.data();
        scores = scores_dyn.data();
    }

    for (int qi = q0_idx; qi < q1_idx; ++qi) {
        int h = qi / HW;
        int i = qi - h * HW;
        if (h != cur_h) {
            cur_h = h;
            for (int j = 0; j < HkWk; ++j) {
                const float* kp = K_in + j * D + h * 32;
                const float* ck = cos_k + j * 32;
                const float* sk = sin_k + j * 32;
                __m256 k0 = _mm256_loadu_ps(kp + 0),  k1 = _mm256_loadu_ps(kp + 8);
                __m256 k2 = _mm256_loadu_ps(kp + 16), k3 = _mm256_loadu_ps(kp + 24);
                _mm256_storeu_ps(kh_buf + j * 32 + 0,  _mm256_fmadd_ps(k0, _mm256_loadu_ps(ck + 0),  _mm256_mul_ps(k2, _mm256_loadu_ps(sk + 0))));
                _mm256_storeu_ps(kh_buf + j * 32 + 8,  _mm256_fmadd_ps(k1, _mm256_loadu_ps(ck + 8),  _mm256_mul_ps(k3, _mm256_loadu_ps(sk + 8))));
                _mm256_storeu_ps(kh_buf + j * 32 + 16, _mm256_fmadd_ps(k2, _mm256_loadu_ps(ck + 16), _mm256_mul_ps(k0, _mm256_loadu_ps(sk + 16))));
                _mm256_storeu_ps(kh_buf + j * 32 + 24, _mm256_fmadd_ps(k3, _mm256_loadu_ps(ck + 24), _mm256_mul_ps(k1, _mm256_loadu_ps(sk + 24))));

                const float* vp = V_in + j * D + h * 32;
                _mm256_storeu_ps(vh_buf + j * 32 + 0,  _mm256_loadu_ps(vp + 0));
                _mm256_storeu_ps(vh_buf + j * 32 + 8,  _mm256_loadu_ps(vp + 8));
                _mm256_storeu_ps(vh_buf + j * 32 + 16, _mm256_loadu_ps(vp + 16));
                _mm256_storeu_ps(vh_buf + j * 32 + 24, _mm256_loadu_ps(vp + 24));
            }
        }
        {
            const float* qp = Q_in + i * D + h * 32;
            const float* cq = cos_q + i * 32;
            const float* sq = sin_q + i * 32;
            __m256 q0 = _mm256_loadu_ps(qp + 0),  q1 = _mm256_loadu_ps(qp + 8);
            __m256 q2 = _mm256_loadu_ps(qp + 16), q3 = _mm256_loadu_ps(qp + 24);
            __m256 rq0 = _mm256_fmadd_ps(q0, _mm256_loadu_ps(cq + 0),  _mm256_mul_ps(q2, _mm256_loadu_ps(sq + 0)));
            __m256 rq1 = _mm256_fmadd_ps(q1, _mm256_loadu_ps(cq + 8),  _mm256_mul_ps(q3, _mm256_loadu_ps(sq + 8)));
            __m256 rq2 = _mm256_fmadd_ps(q2, _mm256_loadu_ps(cq + 16), _mm256_mul_ps(q0, _mm256_loadu_ps(sq + 16)));
            __m256 rq3 = _mm256_fmadd_ps(q3, _mm256_loadu_ps(cq + 24), _mm256_mul_ps(q1, _mm256_loadu_ps(sq + 24)));

            float smax = -1.0e30f;
            for (int j = 0; j < HkWk; ++j) {
                const float* kj = kh_buf + j * 32;
                __m256 dp = _mm256_mul_ps(rq0, _mm256_loadu_ps(kj + 0));
                dp = _mm256_fmadd_ps(rq1, _mm256_loadu_ps(kj + 8), dp);
                dp = _mm256_fmadd_ps(rq2, _mm256_loadu_ps(kj + 16), dp);
                dp = _mm256_fmadd_ps(rq3, _mm256_loadu_ps(kj + 24), dp);
                float sc = hsum256_ps(dp);
                scores[j] = sc;
                if (sc > smax) smax = sc;
            }

            float ssum = 0.0f;
            int j = 0;
            __m256 vsmax = _mm256_set1_ps(smax);
            for (; j + 7 < HkWk; j += 8) {
                __m256 ex = fast_exp_avx2(_mm256_sub_ps(_mm256_loadu_ps(scores + j), vsmax));
                _mm256_storeu_ps(scores + j, ex);
                ssum += hsum256_ps(ex);
            }
            for (; j < HkWk; ++j) {
                float ex = std::exp(scores[j] - smax);
                scores[j] = ex;
                ssum += ex;
            }
            float inv_sum = 1.0f / ssum;

            __m256 o0 = _mm256_setzero_ps(), o1 = _mm256_setzero_ps();
            __m256 o2 = _mm256_setzero_ps(), o3 = _mm256_setzero_ps();
            for (int jj = 0; jj < HkWk; ++jj) {
                __m256 w = _mm256_set1_ps(scores[jj] * inv_sum);
                const float* vj = vh_buf + jj * 32;
                o0 = _mm256_fmadd_ps(w, _mm256_loadu_ps(vj + 0), o0);
                o1 = _mm256_fmadd_ps(w, _mm256_loadu_ps(vj + 8), o1);
                o2 = _mm256_fmadd_ps(w, _mm256_loadu_ps(vj + 16), o2);
                o3 = _mm256_fmadd_ps(w, _mm256_loadu_ps(vj + 24), o3);
            }
            uint8_t* dst = Val_u8 + i * D + h * 32;
            _mm_storeu_si128((__m128i*)(dst + 0),  quant_pack16_u8(o0, o1, v_inv_s, v_zp));
            _mm_storeu_si128((__m128i*)(dst + 16), quant_pack16_u8(o2, o3, v_inv_s, v_zp));
        }
    }
    bar.wait();
}

// 8. Fused NHWC uint8 Add + Nearest-2x Upsample: Y = quant(A + up2x(B))
static void exec_add_up2x_omp(
    const OpDesc& op, uint8_t* arena,
    int tid, int nth, SpinBarrier& bar
) {
    const int H = op.H, W = op.W, C = op.C_out;
    const int W_lo = W >> 1;
    const uint8_t* A = arena + op.src_off;
    const uint8_t* B = arena + op.up2x_off;
    uint8_t* Y = arena + op.dst_off;
    const __m256 sa = _mm256_set1_ps(op.x_scale);
    const __m256 sb = _mm256_set1_ps(op.up_scale);
    const __m256 ivs = _mm256_set1_ps(op.out_inv_scale);
    const __m256 ozp = _mm256_set1_ps(op.out_zp); // pre-shifted by -(a_zp*a_s + b_zp*b_s)*out_inv_scale!

    int y0, y1;
    split_range(H, tid, nth, y0, y1);
    for (int y = y0; y < y1; ++y) {
        const uint8_t* brow_base = B + (y >> 1) * W_lo * C;
        for (int x = 0; x < W; ++x) {
            const uint8_t* ap = A + (y * W + x) * C;
            const uint8_t* bp = brow_base + (x >> 1) * C;
            uint8_t* yp = Y + (y * W + x) * C;
            for (int c = 0; c < C; c += 16) {
                __m256 a0, a1, b0, b1;
                load_u8_16_to_f32(ap + c, a0, a1);
                load_u8_16_to_f32(bp + c, b0, b1);
                __m256 f0 = _mm256_fmadd_ps(a0, sa, _mm256_mul_ps(b0, sb));
                __m256 f1 = _mm256_fmadd_ps(a1, sa, _mm256_mul_ps(b1, sb));
                _mm_storeu_si128((__m128i*)(yp + c), quant_pack16_u8(f0, f1, ivs, ozp));
            }
        }
    }
    bar.wait();
}
#endif // x86_64 INT8/VNNI kernels

// ============================================================================
// PART 1B: EXACT-FLOAT (0.000% LOSS) F16C + AVX2 6x16 FMA TRUNK KERNELS
// ============================================================================

static void exec_stem0_f32_omp(
    const OpDesc& op, const uint8_t* blob, uint8_t* arena,
    const float* img_nchw, const uint8_t* img_hwc_u8, int32_t img_is_bgr,
    int tid, int nth, SpinBarrier& bar
) {
    const int C_out = op.C_out; // 16 (Nano), 24 (S1/S2), 32 (L2), up to 64 (multiple of 8)
    const float* meta = reinterpret_cast<const float*>(blob + op.extra_w_off);
    const float* W = reinterpret_cast<const float*>(blob + op.w_off);  // [27, C_out]
    const float* B = reinterpret_cast<const float*>(blob + op.bi_off); // [C_out]
    float* Y = reinterpret_cast<float*>(arena + op.dst_off);           // [H_out, W_out, C_out]

    const bool use_u8 = (img_hwc_u8 != nullptr);
    const float u8_scale = use_u8 ? (1.0f / 255.0f) : 1.0f;
    const float inv_s[3] = {meta[0] * u8_scale, meta[1] * u8_scale, meta[2] * u8_scale};
    const float neg_m[3] = {meta[3], meta[4], meta[5]};
    const int H_out = op.H, W_out = op.W;
    const int H_in = H_out * 2, W_in = W_out * 2, HW_in = H_in * W_in;
    const float* ch0 = img_nchw;
    const float* ch1 = img_nchw ? (img_nchw + HW_in) : nullptr;
    const float* ch2 = img_nchw ? (img_nchw + 2 * HW_in) : nullptr;

    alignas(32) float W_eff[27 * 64];
    alignas(32) float B_int[64];
    for (int oc = 0; oc < C_out; ++oc) B_int[oc] = B[oc];
    for (int ic = 0; ic < 3; ++ic) {
        for (int t = 0; t < 9; ++t) {
            const float* ws = W + (ic * 9 + t) * C_out;
            float* wd = W_eff + (ic * 9 + t) * C_out;
            for (int oc = 0; oc < C_out; ++oc) {
                wd[oc] = ws[oc] * inv_s[ic];
                B_int[oc] += ws[oc] * neg_m[ic];
            }
        }
    }
    const int n_vec = C_out >> 3;
    const int c0 = img_is_bgr ? 2 : 0, c1 = 1, c2 = img_is_bgr ? 0 : 2;

    int oy0, oy1;
    split_range(H_out, tid, nth, oy0, oy1);
    for (int oy = oy0; oy < oy1; ++oy) {
        const int iy0 = oy * 2 - 1;
        const bool y_in = (oy > 0 && oy < H_out - 1);
        for (int ox = 0; ox < W_out; ++ox) {
            const int ix0 = ox * 2 - 1;
            __m256 acc[8];
            if (y_in && ox > 0 && ox < W_out - 1) {
                if (C_out == 24) {
                    __m256 a0 = _mm256_load_ps(B_int + 0), a1 = _mm256_load_ps(B_int + 8), a2 = _mm256_load_ps(B_int + 16);
                    for (int ky = 0; ky < 3; ++ky) {
                        if (use_u8) {
                            const uint8_t* row_u8 = img_hwc_u8 + ((iy0 + ky) * W_in + ix0) * 3;
                            for (int kx = 0; kx < 3; ++kx) {
                                const uint8_t* px = row_u8 + kx * 3;
                                const float* w0 = W_eff + (0 * 9 + ky * 3 + kx) * 24;
                                const float* w1 = W_eff + (1 * 9 + ky * 3 + kx) * 24;
                                const float* w2 = W_eff + (2 * 9 + ky * 3 + kx) * 24;
                                __m256 vp0 = _mm256_set1_ps((float)px[c0]), vp1 = _mm256_set1_ps((float)px[c1]), vp2 = _mm256_set1_ps((float)px[c2]);
                                a0 = _mm256_fmadd_ps(vp0, _mm256_load_ps(w0 + 0), a0);  a1 = _mm256_fmadd_ps(vp0, _mm256_load_ps(w0 + 8), a1);  a2 = _mm256_fmadd_ps(vp0, _mm256_load_ps(w0 + 16), a2);
                                a0 = _mm256_fmadd_ps(vp1, _mm256_load_ps(w1 + 0), a0);  a1 = _mm256_fmadd_ps(vp1, _mm256_load_ps(w1 + 8), a1);  a2 = _mm256_fmadd_ps(vp1, _mm256_load_ps(w1 + 16), a2);
                                a0 = _mm256_fmadd_ps(vp2, _mm256_load_ps(w2 + 0), a0);  a1 = _mm256_fmadd_ps(vp2, _mm256_load_ps(w2 + 8), a1);  a2 = _mm256_fmadd_ps(vp2, _mm256_load_ps(w2 + 16), a2);
                            }
                        } else {
                            int base_px = (iy0 + ky) * W_in + ix0;
                            const float *r0 = ch0 + base_px, *r1 = ch1 + base_px, *r2 = ch2 + base_px;
                            for (int kx = 0; kx < 3; ++kx) {
                                const float* w0 = W_eff + (0 * 9 + ky * 3 + kx) * 24;
                                const float* w1 = W_eff + (1 * 9 + ky * 3 + kx) * 24;
                                const float* w2 = W_eff + (2 * 9 + ky * 3 + kx) * 24;
                                __m256 vp0 = _mm256_set1_ps(r0[kx]), vp1 = _mm256_set1_ps(r1[kx]), vp2 = _mm256_set1_ps(r2[kx]);
                                a0 = _mm256_fmadd_ps(vp0, _mm256_load_ps(w0 + 0), a0);  a1 = _mm256_fmadd_ps(vp0, _mm256_load_ps(w0 + 8), a1);  a2 = _mm256_fmadd_ps(vp0, _mm256_load_ps(w0 + 16), a2);
                                a0 = _mm256_fmadd_ps(vp1, _mm256_load_ps(w1 + 0), a0);  a1 = _mm256_fmadd_ps(vp1, _mm256_load_ps(w1 + 8), a1);  a2 = _mm256_fmadd_ps(vp1, _mm256_load_ps(w1 + 16), a2);
                                a0 = _mm256_fmadd_ps(vp2, _mm256_load_ps(w2 + 0), a0);  a1 = _mm256_fmadd_ps(vp2, _mm256_load_ps(w2 + 8), a1);  a2 = _mm256_fmadd_ps(vp2, _mm256_load_ps(w2 + 16), a2);
                            }
                        }
                    }
                    acc[0] = a0; acc[1] = a1; acc[2] = a2;
                } else if (C_out == 32) {
                    __m256 a0 = _mm256_load_ps(B_int + 0), a1 = _mm256_load_ps(B_int + 8), a2 = _mm256_load_ps(B_int + 16), a3 = _mm256_load_ps(B_int + 24);
                    for (int ky = 0; ky < 3; ++ky) {
                        if (use_u8) {
                            const uint8_t* row_u8 = img_hwc_u8 + ((iy0 + ky) * W_in + ix0) * 3;
                            for (int kx = 0; kx < 3; ++kx) {
                                const uint8_t* px = row_u8 + kx * 3;
                                const float* w0 = W_eff + (0 * 9 + ky * 3 + kx) * 32;
                                const float* w1 = W_eff + (1 * 9 + ky * 3 + kx) * 32;
                                const float* w2 = W_eff + (2 * 9 + ky * 3 + kx) * 32;
                                __m256 vp0 = _mm256_set1_ps((float)px[c0]), vp1 = _mm256_set1_ps((float)px[c1]), vp2 = _mm256_set1_ps((float)px[c2]);
                                a0 = _mm256_fmadd_ps(vp0, _mm256_load_ps(w0 + 0), a0);  a1 = _mm256_fmadd_ps(vp0, _mm256_load_ps(w0 + 8), a1);
                                a2 = _mm256_fmadd_ps(vp0, _mm256_load_ps(w0 + 16), a2); a3 = _mm256_fmadd_ps(vp0, _mm256_load_ps(w0 + 24), a3);
                                a0 = _mm256_fmadd_ps(vp1, _mm256_load_ps(w1 + 0), a0);  a1 = _mm256_fmadd_ps(vp1, _mm256_load_ps(w1 + 8), a1);
                                a2 = _mm256_fmadd_ps(vp1, _mm256_load_ps(w1 + 16), a2); a3 = _mm256_fmadd_ps(vp1, _mm256_load_ps(w1 + 24), a3);
                                a0 = _mm256_fmadd_ps(vp2, _mm256_load_ps(w2 + 0), a0);  a1 = _mm256_fmadd_ps(vp2, _mm256_load_ps(w2 + 8), a1);
                                a2 = _mm256_fmadd_ps(vp2, _mm256_load_ps(w2 + 16), a2); a3 = _mm256_fmadd_ps(vp2, _mm256_load_ps(w2 + 24), a3);
                            }
                        } else {
                            int base_px = (iy0 + ky) * W_in + ix0;
                            const float *r0 = ch0 + base_px, *r1 = ch1 + base_px, *r2 = ch2 + base_px;
                            for (int kx = 0; kx < 3; ++kx) {
                                const float* w0 = W_eff + (0 * 9 + ky * 3 + kx) * 32;
                                const float* w1 = W_eff + (1 * 9 + ky * 3 + kx) * 32;
                                const float* w2 = W_eff + (2 * 9 + ky * 3 + kx) * 32;
                                __m256 vp0 = _mm256_set1_ps(r0[kx]), vp1 = _mm256_set1_ps(r1[kx]), vp2 = _mm256_set1_ps(r2[kx]);
                                a0 = _mm256_fmadd_ps(vp0, _mm256_load_ps(w0 + 0), a0);  a1 = _mm256_fmadd_ps(vp0, _mm256_load_ps(w0 + 8), a1);
                                a2 = _mm256_fmadd_ps(vp0, _mm256_load_ps(w0 + 16), a2); a3 = _mm256_fmadd_ps(vp0, _mm256_load_ps(w0 + 24), a3);
                                a0 = _mm256_fmadd_ps(vp1, _mm256_load_ps(w1 + 0), a0);  a1 = _mm256_fmadd_ps(vp1, _mm256_load_ps(w1 + 8), a1);
                                a2 = _mm256_fmadd_ps(vp1, _mm256_load_ps(w1 + 16), a2); a3 = _mm256_fmadd_ps(vp1, _mm256_load_ps(w1 + 24), a3);
                                a0 = _mm256_fmadd_ps(vp2, _mm256_load_ps(w2 + 0), a0);  a1 = _mm256_fmadd_ps(vp2, _mm256_load_ps(w2 + 8), a1);
                                a2 = _mm256_fmadd_ps(vp2, _mm256_load_ps(w2 + 16), a2); a3 = _mm256_fmadd_ps(vp2, _mm256_load_ps(w2 + 24), a3);
                            }
                        }
                    }
                    acc[0] = a0; acc[1] = a1; acc[2] = a2; acc[3] = a3;
                } else {
                    for (int v = 0; v < n_vec; ++v) acc[v] = _mm256_load_ps(B_int + v * 8);
                    for (int ky = 0; ky < 3; ++ky) {
                        for (int kx = 0; kx < 3; ++kx) {
                            float p0_f, p1_f, p2_f;
                            if (use_u8) {
                                const uint8_t* px = img_hwc_u8 + ((iy0 + ky) * W_in + ix0 + kx) * 3;
                                p0_f = (float)px[c0]; p1_f = (float)px[c1]; p2_f = (float)px[c2];
                            } else {
                                int px_i = (iy0 + ky) * W_in + ix0 + kx;
                                p0_f = ch0[px_i]; p1_f = ch1[px_i]; p2_f = ch2[px_i];
                            }
                            const float* w0 = W_eff + (0 * 9 + ky * 3 + kx) * C_out;
                            const float* w1 = W_eff + (1 * 9 + ky * 3 + kx) * C_out;
                            const float* w2 = W_eff + (2 * 9 + ky * 3 + kx) * C_out;
                            __m256 vp0 = _mm256_set1_ps(p0_f), vp1 = _mm256_set1_ps(p1_f), vp2 = _mm256_set1_ps(p2_f);
                            for (int v = 0; v < n_vec; ++v) {
                                acc[v] = _mm256_fmadd_ps(vp0, _mm256_loadu_ps(w0 + v * 8), acc[v]);
                                acc[v] = _mm256_fmadd_ps(vp1, _mm256_loadu_ps(w1 + v * 8), acc[v]);
                                acc[v] = _mm256_fmadd_ps(vp2, _mm256_loadu_ps(w2 + v * 8), acc[v]);
                            }
                        }
                    }
                }
            } else {
                for (int v = 0; v < n_vec; ++v) acc[v] = _mm256_loadu_ps(B + v * 8);
                for (int ky = 0; ky < 3; ++ky) {
                    int iy = iy0 + ky;
                    if ((unsigned)iy >= (unsigned)H_in) continue;
                    int row_off = iy * W_in;
                    for (int kx = 0; kx < 3; ++kx) {
                        int ix = ix0 + kx;
                        if ((unsigned)ix >= (unsigned)W_in) continue;
                        int px_i = row_off + ix;
                        float p0, p1, p2;
                        if (use_u8) {
                            const uint8_t* px = img_hwc_u8 + px_i * 3;
                            p0 = (float)px[c0] * inv_s[0] + neg_m[0];
                            p1 = (float)px[c1] * inv_s[1] + neg_m[1];
                            p2 = (float)px[c2] * inv_s[2] + neg_m[2];
                        } else {
                            p0 = ch0[px_i] * inv_s[0] + neg_m[0];
                            p1 = ch1[px_i] * inv_s[1] + neg_m[1];
                            p2 = ch2[px_i] * inv_s[2] + neg_m[2];
                        }
                        const float* w0 = W + (0 * 9 + ky * 3 + kx) * C_out;
                        const float* w1 = W + (1 * 9 + ky * 3 + kx) * C_out;
                        const float* w2 = W + (2 * 9 + ky * 3 + kx) * C_out;
                        __m256 vp0 = _mm256_set1_ps(p0), vp1 = _mm256_set1_ps(p1), vp2 = _mm256_set1_ps(p2);
                        for (int v = 0; v < n_vec; ++v) {
                            acc[v] = _mm256_fmadd_ps(vp0, _mm256_loadu_ps(w0 + v * 8), acc[v]);
                            acc[v] = _mm256_fmadd_ps(vp1, _mm256_loadu_ps(w1 + v * 8), acc[v]);
                            acc[v] = _mm256_fmadd_ps(vp2, _mm256_loadu_ps(w2 + v * 8), acc[v]);
                        }
                    }
                }
            }
            float* dst = Y + (oy * W_out + ox) * C_out;
            for (int v = 0; v < n_vec; ++v) {
                _mm256_storeu_ps(dst + v * 8, fast_silu_nr_avx2(acc[v]));
            }
        }
    }
    bar.wait();
}

static inline void unpack_f16_to_f32_block(const uint16_t* src, float* dst, int n) {
    int i = 0;
#if defined(__AVX512F__)
    for (; i + 16 <= n; i += 16) {
        _mm512_storeu_ps(dst + i, _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i))));
    }
#elif defined(__aarch64__) || defined(_M_ARM64)
#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC) || defined(__ARM_FP16_FORMAT_IEEE)
    for (; i + 8 <= n; i += 8) {
        float16x8_t h = vreinterpretq_f16_u16(vld1q_u16(src + i));
        vst1q_f32(dst + i + 0, vcvt_f32_f16(vget_low_f16(h)));
        vst1q_f32(dst + i + 4, vcvt_f32_f16(vget_high_f16(h)));
    }
#else
    for (; i + 8 <= n; i += 8) {
        uint16x8_t h = vld1q_u16(src + i);
        vst1q_f32(dst + i + 0, cvt_f16x4_to_f32x4_sw(vget_low_u16(h)));
        vst1q_f32(dst + i + 4, cvt_f16x4_to_f32x4_sw(vget_high_u16(h)));
    }
#endif
#else
    for (; i + 8 <= n; i += 8) {
        _mm256_storeu_ps(dst + i, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i))));
    }
#endif
    for (; i < n; ++i) {
        uint16_t h = src[i];
        uint32_t s = (uint32_t)(h & 0x8000u) << 16;
        uint32_t e = (uint32_t)((h >> 10) & 0x1Fu);
        uint32_t m = (uint32_t)(h & 0x03FFu);
        uint32_t b;
        if (e == 0) {
            if (m == 0) b = s;
            else {
                uint32_t bits = 0x38800000u | (m << 13);
                float sub;
                std::memcpy(&sub, &bits, sizeof(sub));
                float mag = 0.0f;
                uint32_t m38 = 0x38800000u;
                std::memcpy(&mag, &m38, sizeof(mag));
                sub -= mag;
                std::memcpy(&b, &sub, sizeof(b));
                b |= s;
            }
        } else if (e == 31) {
            b = s | 0x7F800000u | (m << 13);
        } else {
            b = s | ((e + 112u) << 23) | (m << 13);
        }
        std::memcpy(dst + i, &b, sizeof(float));
    }
}

#if defined(__AVX512F__)
static inline __m512 load_f16c_16_avx512(const uint16_t* p) {
    return _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p)));
}

static inline void finish_fp32_row16_avx512(
    int m, int nb, int W_out, int N_out, int y_stride,
    __m512 f0,
    const OpDesc& op, uint8_t* arena, const uint8_t* blob, float* Y,
    float& rmax
) {
    const int c = nb * 16;
    if (op.has_silu == 2) f0 = fast_silu_nr_avx512(f0);
    if (op.res1_off >= 0) {
        f0 = _mm512_add_ps(f0, _mm512_loadu_ps(reinterpret_cast<const float*>(arena + op.res1_off) + m * N_out + c));
    }
    if (op.has_silu == 3) f0 = fast_silu_nr_avx512(f0);
    if (op.res2_off >= 0) {
        f0 = _mm512_add_ps(f0, _mm512_loadu_ps(reinterpret_cast<const float*>(arena + op.res2_off) + m * N_out + c));
    }
    if (op.up2x_off >= 0) {
        int y = m / W_out, x = m - y * W_out;
        int m_lo = (y >> 1) * (W_out >> 1) + (x >> 1);
        f0 = _mm512_add_ps(f0, _mm512_loadu_ps(reinterpret_cast<const float*>(arena + op.up2x_off) + m_lo * N_out + c));
    }
    if (op.has_silu == 1) f0 = fast_silu_nr_avx512(f0);
    float* yf = (op.split_dst2_off >= 0 && nb >= op.split_nb)
        ? (reinterpret_cast<float*>(arena + op.split_dst2_off) + m * (N_out - op.split_nb * 16) + (nb - op.split_nb) * 16)
        : (Y + m * y_stride + c);
    if (op.out_mode == OUT_F32_ADD_MAP) {
        const float* bmap = reinterpret_cast<const float*>(blob + op.extra_w_off) + m * N_out + c;
        _mm512_storeu_ps(yf, _mm512_add_ps(f0, _mm512_loadu_ps(bmap)));
    } else {
        _mm512_storeu_ps(yf, f0);
        if (op.out_mode == OUT_CLS0_F32) rmax = std::max(rmax, _mm512_reduce_max_ps(f0));
    }
}
#elif defined(__aarch64__) || defined(_M_ARM64)
static inline void load_f16c_16_neon(
    const uint16_t* p,
    float32x4_t& w0, float32x4_t& w1, float32x4_t& w2, float32x4_t& w3
) {
#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC) || defined(__ARM_FP16_FORMAT_IEEE)
    float16x8_t h0 = vreinterpretq_f16_u16(vld1q_u16(p + 0));
    float16x8_t h1 = vreinterpretq_f16_u16(vld1q_u16(p + 8));
    w0 = vcvt_f32_f16(vget_low_f16(h0));   w1 = vcvt_f32_f16(vget_high_f16(h0));
    w2 = vcvt_f32_f16(vget_low_f16(h1));   w3 = vcvt_f32_f16(vget_high_f16(h1));
#else
    __m256 lo = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 0)));
    __m256 hi = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 8)));
    w0 = lo.lo; w1 = lo.hi; w2 = hi.lo; w3 = hi.hi;
#endif
}

static inline void finish_fp32_row16_neon(
    int m, int nb, int W_out, int N_out, int y_stride,
    float32x4_t f0, float32x4_t f1, float32x4_t f2, float32x4_t f3,
    const OpDesc& op, uint8_t* arena, const uint8_t* blob, float* Y,
    float& rmax
) {
    const int c = nb * 16;
    if (op.has_silu == 2) {
        f0 = fast_silu_nr_neon4(f0); f1 = fast_silu_nr_neon4(f1);
        f2 = fast_silu_nr_neon4(f2); f3 = fast_silu_nr_neon4(f3);
    }
    if (op.res1_off >= 0) {
        const float* rp = reinterpret_cast<const float*>(arena + op.res1_off) + m * N_out + c;
        f0 = vaddq_f32(f0, vld1q_f32(rp + 0));  f1 = vaddq_f32(f1, vld1q_f32(rp + 4));
        f2 = vaddq_f32(f2, vld1q_f32(rp + 8));  f3 = vaddq_f32(f3, vld1q_f32(rp + 12));
    }
    if (op.has_silu == 3) {
        f0 = fast_silu_nr_neon4(f0); f1 = fast_silu_nr_neon4(f1);
        f2 = fast_silu_nr_neon4(f2); f3 = fast_silu_nr_neon4(f3);
    }
    if (op.res2_off >= 0) {
        const float* rp = reinterpret_cast<const float*>(arena + op.res2_off) + m * N_out + c;
        f0 = vaddq_f32(f0, vld1q_f32(rp + 0));  f1 = vaddq_f32(f1, vld1q_f32(rp + 4));
        f2 = vaddq_f32(f2, vld1q_f32(rp + 8));  f3 = vaddq_f32(f3, vld1q_f32(rp + 12));
    }
    if (op.up2x_off >= 0) {
        int y = m / W_out, x = m - y * W_out;
        int m_lo = (y >> 1) * (W_out >> 1) + (x >> 1);
        const float* up = reinterpret_cast<const float*>(arena + op.up2x_off) + m_lo * N_out + c;
        f0 = vaddq_f32(f0, vld1q_f32(up + 0));  f1 = vaddq_f32(f1, vld1q_f32(up + 4));
        f2 = vaddq_f32(f2, vld1q_f32(up + 8));  f3 = vaddq_f32(f3, vld1q_f32(up + 12));
    }
    if (op.has_silu == 1) {
        f0 = fast_silu_nr_neon4(f0); f1 = fast_silu_nr_neon4(f1);
        f2 = fast_silu_nr_neon4(f2); f3 = fast_silu_nr_neon4(f3);
    }
    float* yf = (op.split_dst2_off >= 0 && nb >= op.split_nb)
        ? (reinterpret_cast<float*>(arena + op.split_dst2_off) + m * (N_out - op.split_nb * 16) + (nb - op.split_nb) * 16)
        : (Y + m * y_stride + c);
    if (op.out_mode == OUT_F32_ADD_MAP) {
        const float* bmap = reinterpret_cast<const float*>(blob + op.extra_w_off) + m * N_out + c;
        vst1q_f32(yf + 0,  vaddq_f32(f0, vld1q_f32(bmap + 0)));
        vst1q_f32(yf + 4,  vaddq_f32(f1, vld1q_f32(bmap + 4)));
        vst1q_f32(yf + 8,  vaddq_f32(f2, vld1q_f32(bmap + 8)));
        vst1q_f32(yf + 12, vaddq_f32(f3, vld1q_f32(bmap + 12)));
    } else {
        vst1q_f32(yf + 0, f0);  vst1q_f32(yf + 4, f1);
        vst1q_f32(yf + 8, f2);  vst1q_f32(yf + 12, f3);
        if (op.out_mode == OUT_CLS0_F32) {
            float32x4_t mx = vmaxq_f32(vmaxq_f32(f0, f1), vmaxq_f32(f2, f3));
            rmax = std::max(rmax, vmaxvq_f32(mx));
        }
    }
}
#else
static inline void load_f16c_16_avx2(const uint16_t* p, __m256& w0, __m256& w1) {
    const __m128i* pk = reinterpret_cast<const __m128i*>(p);
    w0 = _mm256_cvtph_ps(_mm_loadu_si128(pk + 0));
    w1 = _mm256_cvtph_ps(_mm_loadu_si128(pk + 1));
}

static inline void finish_fp32_row16_avx2(
    int m, int nb, int W_out, int N_out, int y_stride,
    __m256 f0, __m256 f1,
    const OpDesc& op, uint8_t* arena, const uint8_t* blob, float* Y,
    float& rmax
) {
    const int c = nb * 16;
    if (op.has_silu == 2) {
        f0 = fast_silu_nr_avx2(f0);
        f1 = fast_silu_nr_avx2(f1);
    }
    if (op.res1_off >= 0) {
        const float* rp = reinterpret_cast<const float*>(arena + op.res1_off) + m * N_out + c;
        f0 = _mm256_add_ps(f0, _mm256_loadu_ps(rp + 0));
        f1 = _mm256_add_ps(f1, _mm256_loadu_ps(rp + 8));
    }
    if (op.has_silu == 3) {
        f0 = fast_silu_nr_avx2(f0);
        f1 = fast_silu_nr_avx2(f1);
    }
    if (op.res2_off >= 0) {
        const float* rp = reinterpret_cast<const float*>(arena + op.res2_off) + m * N_out + c;
        f0 = _mm256_add_ps(f0, _mm256_loadu_ps(rp + 0));
        f1 = _mm256_add_ps(f1, _mm256_loadu_ps(rp + 8));
    }
    if (op.up2x_off >= 0) {
        int y = m / W_out, x = m - y * W_out;
        int m_lo = (y >> 1) * (W_out >> 1) + (x >> 1);
        const float* up = reinterpret_cast<const float*>(arena + op.up2x_off) + m_lo * N_out + c;
        f0 = _mm256_add_ps(f0, _mm256_loadu_ps(up + 0));
        f1 = _mm256_add_ps(f1, _mm256_loadu_ps(up + 8));
    }
    if (op.has_silu == 1) {
        f0 = fast_silu_nr_avx2(f0);
        f1 = fast_silu_nr_avx2(f1);
    }
    float* yf = (op.split_dst2_off >= 0 && nb >= op.split_nb)
        ? (reinterpret_cast<float*>(arena + op.split_dst2_off) + m * (N_out - op.split_nb * 16) + (nb - op.split_nb) * 16)
        : (Y + m * y_stride + c);
    if (op.out_mode == OUT_F32_ADD_MAP) {
        const float* bmap = reinterpret_cast<const float*>(blob + op.extra_w_off) + m * N_out + c;
        _mm256_storeu_ps(yf + 0, _mm256_add_ps(f0, _mm256_loadu_ps(bmap + 0)));
        _mm256_storeu_ps(yf + 8, _mm256_add_ps(f1, _mm256_loadu_ps(bmap + 8)));
    } else {
        _mm256_storeu_ps(yf + 0, f0);
        _mm256_storeu_ps(yf + 8, f1);
        if (op.out_mode == OUT_CLS0_F32) {
            rmax = std::max(rmax, hmax256_ps(_mm256_max_ps(f0, f1)));
        }
    }
}
#endif

static inline void run_pw_f32_strip(
    const float* X1_strip, int xs1, int K1,
    const float* X2_strip, int xs2, int K2,
    const uint16_t* W_f16, const float* bias,
    const OpDesc& op, uint8_t* arena, const uint8_t* blob, float* Y,
    int m_start, int s_len, float* strip_rmax
) {
    const int K_tot = K1 + K2;
    const int N = op.C_out;
    const int n_blocks = N / 16;

    alignas(64) float w_l1_stack[2 * 640 * 16];
    static thread_local std::vector<float> tl_w_l1;
    float* w_l1 = w_l1_stack;
#if defined(__AVX512F__)
    const size_t need_w = (size_t)2 * (size_t)K_tot * 16;
#else
    const size_t need_w = (size_t)K_tot * 16;
#endif
    if (need_w > sizeof(w_l1_stack) / sizeof(float)) {
        if (tl_w_l1.size() < need_w) tl_w_l1.resize(need_w);
        w_l1 = tl_w_l1.data();
    }

#if defined(__AVX512F__)
    float* w0_l1 = w_l1;
    float* w1_l1 = w_l1 + (size_t)K_tot * 16;
    int nb = 0;
    for (; nb + 1 < n_blocks; nb += 2) {
        const __m512 bi0 = bias ? _mm512_loadu_ps(bias + nb * 16 + 0)  : _mm512_setzero_ps();
        const __m512 bi1 = bias ? _mm512_loadu_ps(bias + nb * 16 + 16) : _mm512_setzero_ps();
        unpack_f16_to_f32_block(W_f16 + (size_t)nb * K_tot * 16, w0_l1, K_tot * 16);
        unpack_f16_to_f32_block(W_f16 + (size_t)(nb + 1) * K_tot * 16, w1_l1, K_tot * 16);
        int r = 0;
        for (; r + 11 < s_len; r += 12) {
            __m512 a00 = bi0, a01 = bi1, a10 = bi0, a11 = bi1, a20 = bi0, a21 = bi1, a30 = bi0, a31 = bi1;
            __m512 a40 = bi0, a41 = bi1, a50 = bi0, a51 = bi1, a60 = bi0, a61 = bi1, a70 = bi0, a71 = bi1;
            __m512 a80 = bi0, a81 = bi1, a90 = bi0, a91 = bi1, aa0 = bi0, aa1 = bi1, ab0 = bi0, ab1 = bi1;
            const float* r0 = X1_strip + (r + 0)  * xs1; const float* r1 = X1_strip + (r + 1)  * xs1;
            const float* r2 = X1_strip + (r + 2)  * xs1; const float* r3 = X1_strip + (r + 3)  * xs1;
            const float* r4 = X1_strip + (r + 4)  * xs1; const float* r5 = X1_strip + (r + 5)  * xs1;
            const float* r6 = X1_strip + (r + 6)  * xs1; const float* r7 = X1_strip + (r + 7)  * xs1;
            const float* r8 = X1_strip + (r + 8)  * xs1; const float* r9 = X1_strip + (r + 9)  * xs1;
            const float* ra = X1_strip + (r + 10) * xs1; const float* rb = X1_strip + (r + 11) * xs1;
            #define AVX512_PW_STEP_12x32(KOFF, KP) { \
                __m512 w0 = _mm512_loadu_ps(w0_l1 + (size_t)(KOFF) * 16); \
                __m512 w1 = _mm512_loadu_ps(w1_l1 + (size_t)(KOFF) * 16); \
                __m512 v0 = _mm512_set1_ps(r0[KP]); a00 = _mm512_fmadd_ps(v0, w0, a00); a01 = _mm512_fmadd_ps(v0, w1, a01); \
                __m512 v1 = _mm512_set1_ps(r1[KP]); a10 = _mm512_fmadd_ps(v1, w0, a10); a11 = _mm512_fmadd_ps(v1, w1, a11); \
                __m512 v2 = _mm512_set1_ps(r2[KP]); a20 = _mm512_fmadd_ps(v2, w0, a20); a21 = _mm512_fmadd_ps(v2, w1, a21); \
                __m512 v3 = _mm512_set1_ps(r3[KP]); a30 = _mm512_fmadd_ps(v3, w0, a30); a31 = _mm512_fmadd_ps(v3, w1, a31); \
                __m512 v4 = _mm512_set1_ps(r4[KP]); a40 = _mm512_fmadd_ps(v4, w0, a40); a41 = _mm512_fmadd_ps(v4, w1, a41); \
                __m512 v5 = _mm512_set1_ps(r5[KP]); a50 = _mm512_fmadd_ps(v5, w0, a50); a51 = _mm512_fmadd_ps(v5, w1, a51); \
                __m512 v6 = _mm512_set1_ps(r6[KP]); a60 = _mm512_fmadd_ps(v6, w0, a60); a61 = _mm512_fmadd_ps(v6, w1, a61); \
                __m512 v7 = _mm512_set1_ps(r7[KP]); a70 = _mm512_fmadd_ps(v7, w0, a70); a71 = _mm512_fmadd_ps(v7, w1, a71); \
                __m512 v8 = _mm512_set1_ps(r8[KP]); a80 = _mm512_fmadd_ps(v8, w0, a80); a81 = _mm512_fmadd_ps(v8, w1, a81); \
                __m512 v9 = _mm512_set1_ps(r9[KP]); a90 = _mm512_fmadd_ps(v9, w0, a90); a91 = _mm512_fmadd_ps(v9, w1, a91); \
                __m512 va = _mm512_set1_ps(ra[KP]); aa0 = _mm512_fmadd_ps(va, w0, aa0); aa1 = _mm512_fmadd_ps(va, w1, aa1); \
                __m512 vb = _mm512_set1_ps(rb[KP]); ab0 = _mm512_fmadd_ps(vb, w0, ab0); ab1 = _mm512_fmadd_ps(vb, w1, ab1); \
            }
            int k = 0;
            for (; k + 3 < K1; k += 4) {
                AVX512_PW_STEP_12x32(k + 0, k + 0); AVX512_PW_STEP_12x32(k + 1, k + 1);
                AVX512_PW_STEP_12x32(k + 2, k + 2); AVX512_PW_STEP_12x32(k + 3, k + 3);
            }
            for (; k < K1; ++k) AVX512_PW_STEP_12x32(k, k);
            if (X2_strip) {
                r0 = X2_strip + (r + 0)  * xs2; r1 = X2_strip + (r + 1)  * xs2;
                r2 = X2_strip + (r + 2)  * xs2; r3 = X2_strip + (r + 3)  * xs2;
                r4 = X2_strip + (r + 4)  * xs2; r5 = X2_strip + (r + 5)  * xs2;
                r6 = X2_strip + (r + 6)  * xs2; r7 = X2_strip + (r + 7)  * xs2;
                r8 = X2_strip + (r + 8)  * xs2; r9 = X2_strip + (r + 9)  * xs2;
                ra = X2_strip + (r + 10) * xs2; rb = X2_strip + (r + 11) * xs2;
                int k2 = 0;
                for (; k2 + 3 < K2; k2 += 4) {
                    AVX512_PW_STEP_12x32(K1 + k2 + 0, k2 + 0); AVX512_PW_STEP_12x32(K1 + k2 + 1, k2 + 1);
                    AVX512_PW_STEP_12x32(K1 + k2 + 2, k2 + 2); AVX512_PW_STEP_12x32(K1 + k2 + 3, k2 + 3);
                }
                for (; k2 < K2; ++k2) AVX512_PW_STEP_12x32(K1 + k2, k2);
            }
            #undef AVX512_PW_STEP_12x32
            float* rm = strip_rmax + r;
            int mb = m_start + r;
            finish_fp32_row16_avx512(mb + 0,  nb,     op.W, N, op.y_stride, a00, op, arena, blob, Y, rm[0]);
            finish_fp32_row16_avx512(mb + 0,  nb + 1, op.W, N, op.y_stride, a01, op, arena, blob, Y, rm[0]);
            finish_fp32_row16_avx512(mb + 1,  nb,     op.W, N, op.y_stride, a10, op, arena, blob, Y, rm[1]);
            finish_fp32_row16_avx512(mb + 1,  nb + 1, op.W, N, op.y_stride, a11, op, arena, blob, Y, rm[1]);
            finish_fp32_row16_avx512(mb + 2,  nb,     op.W, N, op.y_stride, a20, op, arena, blob, Y, rm[2]);
            finish_fp32_row16_avx512(mb + 2,  nb + 1, op.W, N, op.y_stride, a21, op, arena, blob, Y, rm[2]);
            finish_fp32_row16_avx512(mb + 3,  nb,     op.W, N, op.y_stride, a30, op, arena, blob, Y, rm[3]);
            finish_fp32_row16_avx512(mb + 3,  nb + 1, op.W, N, op.y_stride, a31, op, arena, blob, Y, rm[3]);
            finish_fp32_row16_avx512(mb + 4,  nb,     op.W, N, op.y_stride, a40, op, arena, blob, Y, rm[4]);
            finish_fp32_row16_avx512(mb + 4,  nb + 1, op.W, N, op.y_stride, a41, op, arena, blob, Y, rm[4]);
            finish_fp32_row16_avx512(mb + 5,  nb,     op.W, N, op.y_stride, a50, op, arena, blob, Y, rm[5]);
            finish_fp32_row16_avx512(mb + 5,  nb + 1, op.W, N, op.y_stride, a51, op, arena, blob, Y, rm[5]);
            finish_fp32_row16_avx512(mb + 6,  nb,     op.W, N, op.y_stride, a60, op, arena, blob, Y, rm[6]);
            finish_fp32_row16_avx512(mb + 6,  nb + 1, op.W, N, op.y_stride, a61, op, arena, blob, Y, rm[6]);
            finish_fp32_row16_avx512(mb + 7,  nb,     op.W, N, op.y_stride, a70, op, arena, blob, Y, rm[7]);
            finish_fp32_row16_avx512(mb + 7,  nb + 1, op.W, N, op.y_stride, a71, op, arena, blob, Y, rm[7]);
            finish_fp32_row16_avx512(mb + 8,  nb,     op.W, N, op.y_stride, a80, op, arena, blob, Y, rm[8]);
            finish_fp32_row16_avx512(mb + 8,  nb + 1, op.W, N, op.y_stride, a81, op, arena, blob, Y, rm[8]);
            finish_fp32_row16_avx512(mb + 9,  nb,     op.W, N, op.y_stride, a90, op, arena, blob, Y, rm[9]);
            finish_fp32_row16_avx512(mb + 9,  nb + 1, op.W, N, op.y_stride, a91, op, arena, blob, Y, rm[9]);
            finish_fp32_row16_avx512(mb + 10, nb,     op.W, N, op.y_stride, aa0, op, arena, blob, Y, rm[10]);
            finish_fp32_row16_avx512(mb + 10, nb + 1, op.W, N, op.y_stride, aa1, op, arena, blob, Y, rm[10]);
            finish_fp32_row16_avx512(mb + 11, nb,     op.W, N, op.y_stride, ab0, op, arena, blob, Y, rm[11]);
            finish_fp32_row16_avx512(mb + 11, nb + 1, op.W, N, op.y_stride, ab1, op, arena, blob, Y, rm[11]);
        }
        for (; r < s_len; ++r) {
            __m512 a0 = bi0, a1 = bi1;
            const float* rx = X1_strip + r * xs1;
            for (int k = 0; k < K1; ++k) {
                __m512 vx = _mm512_set1_ps(rx[k]);
                a0 = _mm512_fmadd_ps(vx, _mm512_loadu_ps(w0_l1 + (size_t)k * 16), a0);
                a1 = _mm512_fmadd_ps(vx, _mm512_loadu_ps(w1_l1 + (size_t)k * 16), a1);
            }
            if (X2_strip) {
                const float* rx2 = X2_strip + r * xs2;
                for (int k = 0; k < K2; ++k) {
                    __m512 vx = _mm512_set1_ps(rx2[k]);
                    a0 = _mm512_fmadd_ps(vx, _mm512_loadu_ps(w0_l1 + (size_t)(K1 + k) * 16), a0);
                    a1 = _mm512_fmadd_ps(vx, _mm512_loadu_ps(w1_l1 + (size_t)(K1 + k) * 16), a1);
                }
            }
            finish_fp32_row16_avx512(m_start + r, nb,     op.W, N, op.y_stride, a0, op, arena, blob, Y, strip_rmax[r]);
            finish_fp32_row16_avx512(m_start + r, nb + 1, op.W, N, op.y_stride, a1, op, arena, blob, Y, strip_rmax[r]);
        }
    }
    if (nb < n_blocks) {
        const __m512 bi0 = bias ? _mm512_loadu_ps(bias + nb * 16) : _mm512_setzero_ps();
        unpack_f16_to_f32_block(W_f16 + (size_t)nb * K_tot * 16, w0_l1, K_tot * 16);
        int r = 0;
        for (; r + 11 < s_len; r += 12) {
            __m512 a0 = bi0, a1 = bi0, a2 = bi0, a3 = bi0, a4 = bi0, a5 = bi0;
            __m512 a6 = bi0, a7 = bi0, a8 = bi0, a9 = bi0, aa = bi0, ab = bi0;
            const float* r0 = X1_strip + (r + 0)  * xs1; const float* r1 = X1_strip + (r + 1)  * xs1;
            const float* r2 = X1_strip + (r + 2)  * xs1; const float* r3 = X1_strip + (r + 3)  * xs1;
            const float* r4 = X1_strip + (r + 4)  * xs1; const float* r5 = X1_strip + (r + 5)  * xs1;
            const float* r6 = X1_strip + (r + 6)  * xs1; const float* r7 = X1_strip + (r + 7)  * xs1;
            const float* r8 = X1_strip + (r + 8)  * xs1; const float* r9 = X1_strip + (r + 9)  * xs1;
            const float* ra = X1_strip + (r + 10) * xs1; const float* rb = X1_strip + (r + 11) * xs1;
            #define AVX512_PW_STEP_12x16(KOFF, KP) { \
                __m512 w0 = _mm512_loadu_ps(w0_l1 + (size_t)(KOFF) * 16); \
                a0 = _mm512_fmadd_ps(_mm512_set1_ps(r0[KP]), w0, a0); a1 = _mm512_fmadd_ps(_mm512_set1_ps(r1[KP]), w0, a1); \
                a2 = _mm512_fmadd_ps(_mm512_set1_ps(r2[KP]), w0, a2); a3 = _mm512_fmadd_ps(_mm512_set1_ps(r3[KP]), w0, a3); \
                a4 = _mm512_fmadd_ps(_mm512_set1_ps(r4[KP]), w0, a4); a5 = _mm512_fmadd_ps(_mm512_set1_ps(r5[KP]), w0, a5); \
                a6 = _mm512_fmadd_ps(_mm512_set1_ps(r6[KP]), w0, a6); a7 = _mm512_fmadd_ps(_mm512_set1_ps(r7[KP]), w0, a7); \
                a8 = _mm512_fmadd_ps(_mm512_set1_ps(r8[KP]), w0, a8); a9 = _mm512_fmadd_ps(_mm512_set1_ps(r9[KP]), w0, a9); \
                aa = _mm512_fmadd_ps(_mm512_set1_ps(ra[KP]), w0, aa); ab = _mm512_fmadd_ps(_mm512_set1_ps(rb[KP]), w0, ab); \
            }
            int k = 0;
            for (; k + 3 < K1; k += 4) {
                AVX512_PW_STEP_12x16(k + 0, k + 0); AVX512_PW_STEP_12x16(k + 1, k + 1);
                AVX512_PW_STEP_12x16(k + 2, k + 2); AVX512_PW_STEP_12x16(k + 3, k + 3);
            }
            for (; k < K1; ++k) AVX512_PW_STEP_12x16(k, k);
            if (X2_strip) {
                r0 = X2_strip + (r + 0)  * xs2; r1 = X2_strip + (r + 1)  * xs2;
                r2 = X2_strip + (r + 2)  * xs2; r3 = X2_strip + (r + 3)  * xs2;
                r4 = X2_strip + (r + 4)  * xs2; r5 = X2_strip + (r + 5)  * xs2;
                r6 = X2_strip + (r + 6)  * xs2; r7 = X2_strip + (r + 7)  * xs2;
                r8 = X2_strip + (r + 8)  * xs2; r9 = X2_strip + (r + 9)  * xs2;
                ra = X2_strip + (r + 10) * xs2; rb = X2_strip + (r + 11) * xs2;
                int k2 = 0;
                for (; k2 + 3 < K2; k2 += 4) {
                    AVX512_PW_STEP_12x16(K1 + k2 + 0, k2 + 0); AVX512_PW_STEP_12x16(K1 + k2 + 1, k2 + 1);
                    AVX512_PW_STEP_12x16(K1 + k2 + 2, k2 + 2); AVX512_PW_STEP_12x16(K1 + k2 + 3, k2 + 3);
                }
                for (; k2 < K2; ++k2) AVX512_PW_STEP_12x16(K1 + k2, k2);
            }
            #undef AVX512_PW_STEP_12x16
            float* rm = strip_rmax + r;
            int mb = m_start + r;
            finish_fp32_row16_avx512(mb + 0,  nb, op.W, N, op.y_stride, a0, op, arena, blob, Y, rm[0]);
            finish_fp32_row16_avx512(mb + 1,  nb, op.W, N, op.y_stride, a1, op, arena, blob, Y, rm[1]);
            finish_fp32_row16_avx512(mb + 2,  nb, op.W, N, op.y_stride, a2, op, arena, blob, Y, rm[2]);
            finish_fp32_row16_avx512(mb + 3,  nb, op.W, N, op.y_stride, a3, op, arena, blob, Y, rm[3]);
            finish_fp32_row16_avx512(mb + 4,  nb, op.W, N, op.y_stride, a4, op, arena, blob, Y, rm[4]);
            finish_fp32_row16_avx512(mb + 5,  nb, op.W, N, op.y_stride, a5, op, arena, blob, Y, rm[5]);
            finish_fp32_row16_avx512(mb + 6,  nb, op.W, N, op.y_stride, a6, op, arena, blob, Y, rm[6]);
            finish_fp32_row16_avx512(mb + 7,  nb, op.W, N, op.y_stride, a7, op, arena, blob, Y, rm[7]);
            finish_fp32_row16_avx512(mb + 8,  nb, op.W, N, op.y_stride, a8, op, arena, blob, Y, rm[8]);
            finish_fp32_row16_avx512(mb + 9,  nb, op.W, N, op.y_stride, a9, op, arena, blob, Y, rm[9]);
            finish_fp32_row16_avx512(mb + 10, nb, op.W, N, op.y_stride, aa, op, arena, blob, Y, rm[10]);
            finish_fp32_row16_avx512(mb + 11, nb, op.W, N, op.y_stride, ab, op, arena, blob, Y, rm[11]);
        }
        for (; r < s_len; ++r) {
            __m512 a0 = bi0;
            const float* rx = X1_strip + r * xs1;
            for (int k = 0; k < K1; ++k) a0 = _mm512_fmadd_ps(_mm512_set1_ps(rx[k]), _mm512_loadu_ps(w0_l1 + (size_t)k * 16), a0);
            if (X2_strip) {
                const float* rx2 = X2_strip + r * xs2;
                for (int k = 0; k < K2; ++k) a0 = _mm512_fmadd_ps(_mm512_set1_ps(rx2[k]), _mm512_loadu_ps(w0_l1 + (size_t)(K1 + k) * 16), a0);
            }
            finish_fp32_row16_avx512(m_start + r, nb, op.W, N, op.y_stride, a0, op, arena, blob, Y, strip_rmax[r]);
        }
    }
#elif defined(__aarch64__) || defined(_M_ARM64)
    for (int nb = 0; nb < n_blocks; ++nb) {
        const float32x4_t bi0 = bias ? vld1q_f32(bias + nb * 16 + 0)  : vdupq_n_f32(0.0f);
        const float32x4_t bi1 = bias ? vld1q_f32(bias + nb * 16 + 4)  : vdupq_n_f32(0.0f);
        const float32x4_t bi2 = bias ? vld1q_f32(bias + nb * 16 + 8)  : vdupq_n_f32(0.0f);
        const float32x4_t bi3 = bias ? vld1q_f32(bias + nb * 16 + 12) : vdupq_n_f32(0.0f);
        unpack_f16_to_f32_block(W_f16 + (size_t)nb * K_tot * 16, w_l1, K_tot * 16);
        int r = 0;
        for (; r + 3 < s_len; r += 4) {
            float32x4_t a00 = bi0, a01 = bi1, a02 = bi2, a03 = bi3;
            float32x4_t a10 = bi0, a11 = bi1, a12 = bi2, a13 = bi3;
            float32x4_t a20 = bi0, a21 = bi1, a22 = bi2, a23 = bi3;
            float32x4_t a30 = bi0, a31 = bi1, a32 = bi2, a33 = bi3;
            const float* r0 = X1_strip + (r + 0) * xs1; const float* r1 = X1_strip + (r + 1) * xs1;
            const float* r2 = X1_strip + (r + 2) * xs1; const float* r3 = X1_strip + (r + 3) * xs1;
            #define NEON_K_LANE_L1(KOFF, L) { \
                const float* wl = w_l1 + (size_t)(KOFF) * 16; \
                float32x4_t w0 = vld1q_f32(wl + 0), w1 = vld1q_f32(wl + 4), w2 = vld1q_f32(wl + 8), w3 = vld1q_f32(wl + 12); \
                a00 = vfmaq_laneq_f32(a00, w0, xv0, L); a01 = vfmaq_laneq_f32(a01, w1, xv0, L); \
                a02 = vfmaq_laneq_f32(a02, w2, xv0, L); a03 = vfmaq_laneq_f32(a03, w3, xv0, L); \
                a10 = vfmaq_laneq_f32(a10, w0, xv1, L); a11 = vfmaq_laneq_f32(a11, w1, xv1, L); \
                a12 = vfmaq_laneq_f32(a12, w2, xv1, L); a13 = vfmaq_laneq_f32(a13, w3, xv1, L); \
                a20 = vfmaq_laneq_f32(a20, w0, xv2, L); a21 = vfmaq_laneq_f32(a21, w1, xv2, L); \
                a22 = vfmaq_laneq_f32(a22, w2, xv2, L); a23 = vfmaq_laneq_f32(a23, w3, xv2, L); \
                a30 = vfmaq_laneq_f32(a30, w0, xv3, L); a31 = vfmaq_laneq_f32(a31, w1, xv3, L); \
                a32 = vfmaq_laneq_f32(a32, w2, xv3, L); a33 = vfmaq_laneq_f32(a33, w3, xv3, L); \
            }
            int k = 0;
            for (; k + 3 < K1; k += 4) {
                float32x4_t xv0 = vld1q_f32(r0 + k), xv1 = vld1q_f32(r1 + k);
                float32x4_t xv2 = vld1q_f32(r2 + k), xv3 = vld1q_f32(r3 + k);
                NEON_K_LANE_L1(k + 0, 0); NEON_K_LANE_L1(k + 1, 1); NEON_K_LANE_L1(k + 2, 2); NEON_K_LANE_L1(k + 3, 3);
            }
            for (; k < K1; ++k) {
                const float* wl = w_l1 + (size_t)k * 16;
                float32x4_t w0 = vld1q_f32(wl + 0), w1 = vld1q_f32(wl + 4), w2 = vld1q_f32(wl + 8), w3 = vld1q_f32(wl + 12);
                float32x4_t xv0 = vdupq_n_f32(r0[k]), xv1 = vdupq_n_f32(r1[k]), xv2 = vdupq_n_f32(r2[k]), xv3 = vdupq_n_f32(r3[k]);
                a00 = vfmaq_f32(a00, w0, xv0); a01 = vfmaq_f32(a01, w1, xv0); a02 = vfmaq_f32(a02, w2, xv0); a03 = vfmaq_f32(a03, w3, xv0);
                a10 = vfmaq_f32(a10, w0, xv1); a11 = vfmaq_f32(a11, w1, xv1); a12 = vfmaq_f32(a12, w2, xv1); a13 = vfmaq_f32(a13, w3, xv1);
                a20 = vfmaq_f32(a20, w0, xv2); a21 = vfmaq_f32(a21, w1, xv2); a22 = vfmaq_f32(a22, w2, xv2); a23 = vfmaq_f32(a23, w3, xv2);
                a30 = vfmaq_f32(a30, w0, xv3); a31 = vfmaq_f32(a31, w1, xv3); a32 = vfmaq_f32(a32, w2, xv3); a33 = vfmaq_f32(a33, w3, xv3);
            }
            if (X2_strip) {
                r0 = X2_strip + (r + 0) * xs2; r1 = X2_strip + (r + 1) * xs2;
                r2 = X2_strip + (r + 2) * xs2; r3 = X2_strip + (r + 3) * xs2;
                int k2 = 0;
                for (; k2 + 3 < K2; k2 += 4) {
                    float32x4_t xv0 = vld1q_f32(r0 + k2), xv1 = vld1q_f32(r1 + k2);
                    float32x4_t xv2 = vld1q_f32(r2 + k2), xv3 = vld1q_f32(r3 + k2);
                    NEON_K_LANE_L1(K1 + k2 + 0, 0); NEON_K_LANE_L1(K1 + k2 + 1, 1);
                    NEON_K_LANE_L1(K1 + k2 + 2, 2); NEON_K_LANE_L1(K1 + k2 + 3, 3);
                }
                for (; k2 < K2; ++k2) {
                    const float* wl = w_l1 + (size_t)(K1 + k2) * 16;
                    float32x4_t w0 = vld1q_f32(wl + 0), w1 = vld1q_f32(wl + 4), w2 = vld1q_f32(wl + 8), w3 = vld1q_f32(wl + 12);
                    float32x4_t xv0 = vdupq_n_f32(r0[k2]), xv1 = vdupq_n_f32(r1[k2]), xv2 = vdupq_n_f32(r2[k2]), xv3 = vdupq_n_f32(r3[k2]);
                    a00 = vfmaq_f32(a00, w0, xv0); a01 = vfmaq_f32(a01, w1, xv0); a02 = vfmaq_f32(a02, w2, xv0); a03 = vfmaq_f32(a03, w3, xv0);
                    a10 = vfmaq_f32(a10, w0, xv1); a11 = vfmaq_f32(a11, w1, xv1); a12 = vfmaq_f32(a12, w2, xv1); a13 = vfmaq_f32(a13, w3, xv1);
                    a20 = vfmaq_f32(a20, w0, xv2); a21 = vfmaq_f32(a21, w1, xv2); a22 = vfmaq_f32(a22, w2, xv2); a23 = vfmaq_f32(a23, w3, xv2);
                    a30 = vfmaq_f32(a30, w0, xv3); a31 = vfmaq_f32(a31, w1, xv3); a32 = vfmaq_f32(a32, w2, xv3); a33 = vfmaq_f32(a33, w3, xv3);
                }
            }
            #undef NEON_K_LANE_L1
            int mb = m_start + r;
            finish_fp32_row16_neon(mb + 0, nb, op.W, N, op.y_stride, a00, a01, a02, a03, op, arena, blob, Y, strip_rmax[r + 0]);
            finish_fp32_row16_neon(mb + 1, nb, op.W, N, op.y_stride, a10, a11, a12, a13, op, arena, blob, Y, strip_rmax[r + 1]);
            finish_fp32_row16_neon(mb + 2, nb, op.W, N, op.y_stride, a20, a21, a22, a23, op, arena, blob, Y, strip_rmax[r + 2]);
            finish_fp32_row16_neon(mb + 3, nb, op.W, N, op.y_stride, a30, a31, a32, a33, op, arena, blob, Y, strip_rmax[r + 3]);
        }
        for (; r < s_len; ++r) {
            float32x4_t a0 = bi0, a1 = bi1, a2 = bi2, a3 = bi3;
            const float* rx = X1_strip + r * xs1;
            #define NEON_K1_LANE_L1(KOFF, L) { \
                const float* wl = w_l1 + (size_t)(KOFF) * 16; \
                float32x4_t w0 = vld1q_f32(wl + 0), w1 = vld1q_f32(wl + 4), w2 = vld1q_f32(wl + 8), w3 = vld1q_f32(wl + 12); \
                a0 = vfmaq_laneq_f32(a0, w0, xv, L); a1 = vfmaq_laneq_f32(a1, w1, xv, L); \
                a2 = vfmaq_laneq_f32(a2, w2, xv, L); a3 = vfmaq_laneq_f32(a3, w3, xv, L); \
            }
            int k = 0;
            for (; k + 3 < K1; k += 4) {
                float32x4_t xv = vld1q_f32(rx + k);
                NEON_K1_LANE_L1(k + 0, 0); NEON_K1_LANE_L1(k + 1, 1); NEON_K1_LANE_L1(k + 2, 2); NEON_K1_LANE_L1(k + 3, 3);
            }
            for (; k < K1; ++k) {
                const float* wl = w_l1 + (size_t)k * 16;
                float32x4_t w0 = vld1q_f32(wl + 0), w1 = vld1q_f32(wl + 4), w2 = vld1q_f32(wl + 8), w3 = vld1q_f32(wl + 12);
                float32x4_t xv = vdupq_n_f32(rx[k]);
                a0 = vfmaq_f32(a0, w0, xv); a1 = vfmaq_f32(a1, w1, xv);
                a2 = vfmaq_f32(a2, w2, xv); a3 = vfmaq_f32(a3, w3, xv);
            }
            if (X2_strip) {
                const float* rx2 = X2_strip + r * xs2;
                int k2 = 0;
                for (; k2 + 3 < K2; k2 += 4) {
                    float32x4_t xv = vld1q_f32(rx2 + k2);
                    NEON_K1_LANE_L1(K1 + k2 + 0, 0); NEON_K1_LANE_L1(K1 + k2 + 1, 1);
                    NEON_K1_LANE_L1(K1 + k2 + 2, 2); NEON_K1_LANE_L1(K1 + k2 + 3, 3);
                }
                for (; k2 < K2; ++k2) {
                    const float* wl = w_l1 + (size_t)(K1 + k2) * 16;
                    float32x4_t w0 = vld1q_f32(wl + 0), w1 = vld1q_f32(wl + 4), w2 = vld1q_f32(wl + 8), w3 = vld1q_f32(wl + 12);
                    float32x4_t xv = vdupq_n_f32(rx2[k2]);
                    a0 = vfmaq_f32(a0, w0, xv); a1 = vfmaq_f32(a1, w1, xv);
                    a2 = vfmaq_f32(a2, w2, xv); a3 = vfmaq_f32(a3, w3, xv);
                }
            }
            #undef NEON_K1_LANE_L1
            finish_fp32_row16_neon(m_start + r, nb, op.W, N, op.y_stride, a0, a1, a2, a3, op, arena, blob, Y, strip_rmax[r]);
        }
    }
#else
    for (int nb = 0; nb < n_blocks; ++nb) {
        const __m256 bi0 = bias ? _mm256_loadu_ps(bias + nb * 16 + 0) : _mm256_setzero_ps();
        const __m256 bi1 = bias ? _mm256_loadu_ps(bias + nb * 16 + 8) : _mm256_setzero_ps();
        unpack_f16_to_f32_block(W_f16 + (size_t)nb * K_tot * 16, w_l1, K_tot * 16);
        int r = 0;
        for (; r + 5 < s_len; r += 6) {
            __m256 a00 = bi0, a01 = bi1, a10 = bi0, a11 = bi1, a20 = bi0, a21 = bi1;
            __m256 a30 = bi0, a31 = bi1, a40 = bi0, a41 = bi1, a50 = bi0, a51 = bi1;
            const float* r0 = X1_strip + (r + 0) * xs1; const float* r1 = X1_strip + (r + 1) * xs1;
            const float* r2 = X1_strip + (r + 2) * xs1; const float* r3 = X1_strip + (r + 3) * xs1;
            const float* r4 = X1_strip + (r + 4) * xs1; const float* r5 = X1_strip + (r + 5) * xs1;
            #define AVX2_PW_STEP_6x16_L1(KOFF, KP) { \
                const float* wl = w_l1 + (size_t)(KOFF) * 16; \
                __m256 w0 = _mm256_loadu_ps(wl + 0), w1 = _mm256_loadu_ps(wl + 8); \
                __m256 v0 = _mm256_broadcast_ss(r0 + KP); a00 = _mm256_fmadd_ps(v0, w0, a00); a01 = _mm256_fmadd_ps(v0, w1, a01); \
                __m256 v1 = _mm256_broadcast_ss(r1 + KP); a10 = _mm256_fmadd_ps(v1, w0, a10); a11 = _mm256_fmadd_ps(v1, w1, a11); \
                __m256 v2 = _mm256_broadcast_ss(r2 + KP); a20 = _mm256_fmadd_ps(v2, w0, a20); a21 = _mm256_fmadd_ps(v2, w1, a21); \
                __m256 v3 = _mm256_broadcast_ss(r3 + KP); a30 = _mm256_fmadd_ps(v3, w0, a30); a31 = _mm256_fmadd_ps(v3, w1, a31); \
                __m256 v4 = _mm256_broadcast_ss(r4 + KP); a40 = _mm256_fmadd_ps(v4, w0, a40); a41 = _mm256_fmadd_ps(v4, w1, a41); \
                __m256 v5 = _mm256_broadcast_ss(r5 + KP); a50 = _mm256_fmadd_ps(v5, w0, a50); a51 = _mm256_fmadd_ps(v5, w1, a51); \
            }
            int k = 0;
            for (; k + 3 < K1; k += 4) {
                AVX2_PW_STEP_6x16_L1(k + 0, k + 0); AVX2_PW_STEP_6x16_L1(k + 1, k + 1);
                AVX2_PW_STEP_6x16_L1(k + 2, k + 2); AVX2_PW_STEP_6x16_L1(k + 3, k + 3);
            }
            for (; k < K1; ++k) AVX2_PW_STEP_6x16_L1(k, k);
            if (X2_strip) {
                r0 = X2_strip + (r + 0) * xs2; r1 = X2_strip + (r + 1) * xs2; r2 = X2_strip + (r + 2) * xs2;
                r3 = X2_strip + (r + 3) * xs2; r4 = X2_strip + (r + 4) * xs2; r5 = X2_strip + (r + 5) * xs2;
                int k2 = 0;
                for (; k2 + 3 < K2; k2 += 4) {
                    AVX2_PW_STEP_6x16_L1(K1 + k2 + 0, k2 + 0); AVX2_PW_STEP_6x16_L1(K1 + k2 + 1, k2 + 1);
                    AVX2_PW_STEP_6x16_L1(K1 + k2 + 2, k2 + 2); AVX2_PW_STEP_6x16_L1(K1 + k2 + 3, k2 + 3);
                }
                for (; k2 < K2; ++k2) AVX2_PW_STEP_6x16_L1(K1 + k2, k2);
            }
            #undef AVX2_PW_STEP_6x16_L1
            float* rm = strip_rmax + r;
            int mb = m_start + r;
            finish_fp32_row16_avx2(mb + 0, nb, op.W, N, op.y_stride, a00, a01, op, arena, blob, Y, rm[0]);
            finish_fp32_row16_avx2(mb + 1, nb, op.W, N, op.y_stride, a10, a11, op, arena, blob, Y, rm[1]);
            finish_fp32_row16_avx2(mb + 2, nb, op.W, N, op.y_stride, a20, a21, op, arena, blob, Y, rm[2]);
            finish_fp32_row16_avx2(mb + 3, nb, op.W, N, op.y_stride, a30, a31, op, arena, blob, Y, rm[3]);
            finish_fp32_row16_avx2(mb + 4, nb, op.W, N, op.y_stride, a40, a41, op, arena, blob, Y, rm[4]);
            finish_fp32_row16_avx2(mb + 5, nb, op.W, N, op.y_stride, a50, a51, op, arena, blob, Y, rm[5]);
        }
        for (; r < s_len; ++r) {
            __m256 a0 = bi0, a1 = bi1;
            const float* rx = X1_strip + r * xs1;
            for (int k = 0; k < K1; ++k) {
                const float* wl = w_l1 + (size_t)k * 16;
                __m256 vx = _mm256_broadcast_ss(rx + k);
                a0 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(wl + 0), a0);
                a1 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(wl + 8), a1);
            }
            if (X2_strip) {
                const float* rx2 = X2_strip + r * xs2;
                for (int k = 0; k < K2; ++k) {
                    const float* wl = w_l1 + (size_t)(K1 + k) * 16;
                    __m256 vx = _mm256_broadcast_ss(rx2 + k);
                    a0 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(wl + 0), a0);
                    a1 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(wl + 8), a1);
                }
            }
            finish_fp32_row16_avx2(m_start + r, nb, op.W, N, op.y_stride, a0, a1, op, arena, blob, Y, strip_rmax[r]);
        }
    }
#endif
}

static void exec_pw_f16c_omp(
    const OpDesc& op, const uint8_t* blob, uint8_t* arena,
    int tid, int nth, SpinBarrier& bar
) {
    const int M = op.H * op.W;
    const int K1 = op.C_in;
    const int K2 = (op.aux2_dst_off >= 0 && op.x_zp > 0) ? op.x_zp : 0;
    const int K_tot = K1 + K2;
    const int xs1 = op.x_stride;
    const int xs2 = (op.x2_stride > 0) ? op.x2_stride : K2;
    const float* X1 = reinterpret_cast<const float*>(arena + op.src_off) + op.x_ch_off;
    const float* X2 = (K2 > 0) ? reinterpret_cast<const float*>(arena + op.aux2_dst_off) : nullptr;
    const uint16_t* W_f16 = reinterpret_cast<const uint16_t*>(blob + op.w_off);
    const float* bias = (op.bi_off >= 0) ? reinterpret_cast<const float*>(blob + op.bi_off) : nullptr;
    float* Y = reinterpret_cast<float*>(arena + op.dst_off);
    float* cmax_out = (op.out_mode == OUT_CLS0_F32) ? reinterpret_cast<float*>(arena + op.aux_dst_off) : nullptr;

    int g0, g1;
    split_range((M + 11) / 12, tid, nth, g0, g1);
    const int m_beg = g0 * 12;
    const int m_end = std::min(M, g1 * 12);
    const int Mc = (K_tot <= 256) ? 192 : 120;

    float strip_rmax[192];
    for (int ms = m_beg; ms < m_end; ms += Mc) {
        const int m_lim = std::min(m_end, ms + Mc);
        const int s_len = m_lim - ms;
        if (cmax_out) {
            for (int i = 0; i < s_len; ++i) strip_rmax[i] = -1.0e30f;
        }
        run_pw_f32_strip(
            X1 + (size_t)ms * xs1, xs1, K1,
            X2 ? (X2 + (size_t)ms * xs2) : nullptr, xs2, K2,
            W_f16, bias, op, arena, blob, Y, ms, s_len, strip_rmax
        );
        if (cmax_out) {
            std::memcpy(cmax_out + ms, strip_rmax, (size_t)s_len * sizeof(float));
        }
    }
    bar.wait();
}

static inline void conv_one_pixel_f16c(
    int m, const float* x_vec, int K_tot,
    const OpDesc& op, const uint16_t* W_f16, const float* bias,
    uint8_t* arena, const uint8_t* blob, float* Y
) {
    const int N = op.C_out, n_blocks = N / 16;
    float dummy_max = 0.0f;
#if defined(__AVX512F__)
    for (int nb = 0; nb < n_blocks; ++nb) {
        __m512 a0 = bias ? _mm512_loadu_ps(bias + nb * 16) : _mm512_setzero_ps();
        const uint16_t* wp = W_f16 + (size_t)nb * K_tot * 16;
        for (int k = 0; k < K_tot; ++k) a0 = _mm512_fmadd_ps(_mm512_set1_ps(x_vec[k]), load_f16c_16_avx512(wp + (size_t)k * 16), a0);
        finish_fp32_row16_avx512(m, nb, op.W, N, op.y_stride, a0, op, arena, blob, Y, dummy_max);
    }
#elif defined(__aarch64__) || defined(_M_ARM64)
    for (int nb = 0; nb < n_blocks; ++nb) {
        float32x4_t a0 = bias ? vld1q_f32(bias + nb * 16 + 0)  : vdupq_n_f32(0.0f);
        float32x4_t a1 = bias ? vld1q_f32(bias + nb * 16 + 4)  : vdupq_n_f32(0.0f);
        float32x4_t a2 = bias ? vld1q_f32(bias + nb * 16 + 8)  : vdupq_n_f32(0.0f);
        float32x4_t a3 = bias ? vld1q_f32(bias + nb * 16 + 12) : vdupq_n_f32(0.0f);
        const uint16_t* wp = W_f16 + (size_t)nb * K_tot * 16;
        int k = 0;
        for (; k + 3 < K_tot; k += 4) {
            float32x4_t xv = vld1q_f32(x_vec + k);
            #define NEON_1P(KOFF, L) { float32x4_t w0, w1, w2, w3; load_f16c_16_neon(wp + (size_t)(KOFF) * 16, w0, w1, w2, w3); \
                a0 = vfmaq_laneq_f32(a0, w0, xv, L); a1 = vfmaq_laneq_f32(a1, w1, xv, L); \
                a2 = vfmaq_laneq_f32(a2, w2, xv, L); a3 = vfmaq_laneq_f32(a3, w3, xv, L); }
            NEON_1P(k + 0, 0); NEON_1P(k + 1, 1); NEON_1P(k + 2, 2); NEON_1P(k + 3, 3);
            #undef NEON_1P
        }
        for (; k < K_tot; ++k) {
            float32x4_t w0, w1, w2, w3; load_f16c_16_neon(wp + (size_t)k * 16, w0, w1, w2, w3);
            float32x4_t xv = vdupq_n_f32(x_vec[k]);
            a0 = vfmaq_f32(a0, w0, xv); a1 = vfmaq_f32(a1, w1, xv);
            a2 = vfmaq_f32(a2, w2, xv); a3 = vfmaq_f32(a3, w3, xv);
        }
        finish_fp32_row16_neon(m, nb, op.W, N, op.y_stride, a0, a1, a2, a3, op, arena, blob, Y, dummy_max);
    }
#else
    for (int nb = 0; nb < n_blocks; ++nb) {
        __m256 a0 = bias ? _mm256_loadu_ps(bias + nb * 16 + 0) : _mm256_setzero_ps();
        __m256 a1 = bias ? _mm256_loadu_ps(bias + nb * 16 + 8) : _mm256_setzero_ps();
        const uint16_t* wp = W_f16 + (size_t)nb * K_tot * 16;
        for (int k = 0; k < K_tot; ++k) {
            __m256 w0, w1; load_f16c_16_avx2(wp + (size_t)k * 16, w0, w1);
            __m256 vx = _mm256_broadcast_ss(x_vec + k);
            a0 = _mm256_fmadd_ps(vx, w0, a0);
            a1 = _mm256_fmadd_ps(vx, w1, a1);
        }
        finish_fp32_row16_avx2(m, nb, op.W, N, op.y_stride, a0, a1, op, arena, blob, Y, dummy_max);
    }
#endif
}

static void exec_conv3x3_f16c_omp(
    const OpDesc& op, const uint8_t* blob, uint8_t* arena,
    int tid, int nth, SpinBarrier& bar
) {
    const int H_out = op.H, W_out = op.W;
    const int st = op.stride;
    const int H_in = H_out * st, W_in = W_out * st;
    const int C_in = op.C_in, N = op.C_out, n_blocks = N / 16;
    const int K_tot = 9 * C_in;
    const int xs = op.x_stride, st_xs = st * xs;
    const float* X = reinterpret_cast<const float*>(arena + op.src_off) + op.x_ch_off;
    const uint16_t* W_f16 = reinterpret_cast<const uint16_t*>(blob + op.w_off);
    const float* bias = (op.bi_off >= 0) ? reinterpret_cast<const float*>(blob + op.bi_off) : nullptr;
    float* Y = reinterpret_cast<float*>(arena + op.dst_off);
    const int ox_last_in = (W_in - 2) / st;

#if defined(__AVX512F__) || (!defined(__aarch64__) && !defined(_M_ARM64))
    static constexpr int C3_TW = 6;
#else
    static constexpr int C3_TW = 4;
#endif
    const int ox_tile_lim = ox_last_in + 1;
    const int ox_interior_end = (ox_tile_lim > 1) ? (1 + ((ox_tile_lim - 1) / C3_TW) * C3_TW) : 1;

    alignas(64) float w_l1_stack[2 * 640 * 16];
    static thread_local std::vector<float> tl_w_l1;
    float* w_l1 = w_l1_stack;
#if defined(__AVX512F__)
    const size_t need_w = (size_t)2 * (size_t)K_tot * 16;
#else
    const size_t need_w = (size_t)K_tot * 16;
#endif
    if (need_w > sizeof(w_l1_stack) / sizeof(float)) {
        if (tl_w_l1.size() < need_w) tl_w_l1.resize(need_w);
        w_l1 = tl_w_l1.data();
    }

    int oy0, oy1;
    split_range(H_out, tid, nth, oy0, oy1);
    float dummy_max = 0.0f;

    if (ox_interior_end > 1) {
#if defined(__AVX512F__)
        float* w0_l1 = w_l1;
        float* w1_l1 = w_l1 + (size_t)K_tot * 16;
        int nb = 0;
        for (; nb + 1 < n_blocks; nb += 2) {
            const __m512 bi0 = bias ? _mm512_loadu_ps(bias + nb * 16 + 0)  : _mm512_setzero_ps();
            const __m512 bi1 = bias ? _mm512_loadu_ps(bias + nb * 16 + 16) : _mm512_setzero_ps();
            unpack_f16_to_f32_block(W_f16 + (size_t)nb * K_tot * 16, w0_l1, K_tot * 16);
            unpack_f16_to_f32_block(W_f16 + (size_t)(nb + 1) * K_tot * 16, w1_l1, K_tot * 16);
            for (int oy = oy0; oy < oy1; ++oy) {
                if (!(oy * st >= 1 && oy * st + 1 < H_in)) continue;
                const int iy0 = oy * st - 1;
                for (int tx = 1; tx < ox_interior_end; tx += 6) {
                    __m512 a00 = bi0, a01 = bi1, a10 = bi0, a11 = bi1, a20 = bi0, a21 = bi1;
                    __m512 a30 = bi0, a31 = bi1, a40 = bi0, a41 = bi1, a50 = bi0, a51 = bi1;
                    const int ix0 = tx * st - 1;
                    for (int ky = 0; ky < 3; ++ky) {
                        for (int kx = 0; kx < 3; ++kx) {
                            const float* p0 = X + ((iy0 + ky) * W_in + ix0 + kx) * xs;
                            const float* wt0 = w0_l1 + (size_t)(ky * 3 + kx) * C_in * 16;
                            const float* wt1 = w1_l1 + (size_t)(ky * 3 + kx) * C_in * 16;
                            for (int c = 0; c < C_in; ++c) {
                                __m512 w0 = _mm512_loadu_ps(wt0 + c * 16), w1 = _mm512_loadu_ps(wt1 + c * 16);
                                __m512 v0 = _mm512_set1_ps(p0[0 * st_xs + c]); a00 = _mm512_fmadd_ps(v0, w0, a00); a01 = _mm512_fmadd_ps(v0, w1, a01);
                                __m512 v1 = _mm512_set1_ps(p0[1 * st_xs + c]); a10 = _mm512_fmadd_ps(v1, w0, a10); a11 = _mm512_fmadd_ps(v1, w1, a11);
                                __m512 v2 = _mm512_set1_ps(p0[2 * st_xs + c]); a20 = _mm512_fmadd_ps(v2, w0, a20); a21 = _mm512_fmadd_ps(v2, w1, a21);
                                __m512 v3 = _mm512_set1_ps(p0[3 * st_xs + c]); a30 = _mm512_fmadd_ps(v3, w0, a30); a31 = _mm512_fmadd_ps(v3, w1, a31);
                                __m512 v4 = _mm512_set1_ps(p0[4 * st_xs + c]); a40 = _mm512_fmadd_ps(v4, w0, a40); a41 = _mm512_fmadd_ps(v4, w1, a41);
                                __m512 v5 = _mm512_set1_ps(p0[5 * st_xs + c]); a50 = _mm512_fmadd_ps(v5, w0, a50); a51 = _mm512_fmadd_ps(v5, w1, a51);
                            }
                        }
                    }
                    int mb = oy * W_out + tx;
                    finish_fp32_row16_avx512(mb + 0, nb, W_out, N, op.y_stride, a00, op, arena, blob, Y, dummy_max);
                    finish_fp32_row16_avx512(mb + 0, nb + 1, W_out, N, op.y_stride, a01, op, arena, blob, Y, dummy_max);
                    finish_fp32_row16_avx512(mb + 1, nb, W_out, N, op.y_stride, a10, op, arena, blob, Y, dummy_max);
                    finish_fp32_row16_avx512(mb + 1, nb + 1, W_out, N, op.y_stride, a11, op, arena, blob, Y, dummy_max);
                    finish_fp32_row16_avx512(mb + 2, nb, W_out, N, op.y_stride, a20, op, arena, blob, Y, dummy_max);
                    finish_fp32_row16_avx512(mb + 2, nb + 1, W_out, N, op.y_stride, a21, op, arena, blob, Y, dummy_max);
                    finish_fp32_row16_avx512(mb + 3, nb, W_out, N, op.y_stride, a30, op, arena, blob, Y, dummy_max);
                    finish_fp32_row16_avx512(mb + 3, nb + 1, W_out, N, op.y_stride, a31, op, arena, blob, Y, dummy_max);
                    finish_fp32_row16_avx512(mb + 4, nb, W_out, N, op.y_stride, a40, op, arena, blob, Y, dummy_max);
                    finish_fp32_row16_avx512(mb + 4, nb + 1, W_out, N, op.y_stride, a41, op, arena, blob, Y, dummy_max);
                    finish_fp32_row16_avx512(mb + 5, nb, W_out, N, op.y_stride, a50, op, arena, blob, Y, dummy_max);
                    finish_fp32_row16_avx512(mb + 5, nb + 1, W_out, N, op.y_stride, a51, op, arena, blob, Y, dummy_max);
                }
            }
        }
        for (; nb < n_blocks; ++nb) {
            const __m512 bi0 = bias ? _mm512_loadu_ps(bias + nb * 16) : _mm512_setzero_ps();
            unpack_f16_to_f32_block(W_f16 + (size_t)nb * K_tot * 16, w0_l1, K_tot * 16);
            for (int oy = oy0; oy < oy1; ++oy) {
                if (!(oy * st >= 1 && oy * st + 1 < H_in)) continue;
                const int iy0 = oy * st - 1;
                for (int tx = 1; tx < ox_interior_end; tx += 6) {
                    __m512 a0 = bi0, a1 = bi0, a2 = bi0, a3 = bi0, a4 = bi0, a5 = bi0;
                    const int ix0 = tx * st - 1;
                    for (int ky = 0; ky < 3; ++ky) {
                        for (int kx = 0; kx < 3; ++kx) {
                            const float* p0 = X + ((iy0 + ky) * W_in + ix0 + kx) * xs;
                            const float* wt0 = w0_l1 + (size_t)(ky * 3 + kx) * C_in * 16;
                            for (int c = 0; c < C_in; ++c) {
                                __m512 w0 = _mm512_loadu_ps(wt0 + c * 16);
                                a0 = _mm512_fmadd_ps(_mm512_set1_ps(p0[0 * st_xs + c]), w0, a0);
                                a1 = _mm512_fmadd_ps(_mm512_set1_ps(p0[1 * st_xs + c]), w0, a1);
                                a2 = _mm512_fmadd_ps(_mm512_set1_ps(p0[2 * st_xs + c]), w0, a2);
                                a3 = _mm512_fmadd_ps(_mm512_set1_ps(p0[3 * st_xs + c]), w0, a3);
                                a4 = _mm512_fmadd_ps(_mm512_set1_ps(p0[4 * st_xs + c]), w0, a4);
                                a5 = _mm512_fmadd_ps(_mm512_set1_ps(p0[5 * st_xs + c]), w0, a5);
                            }
                        }
                    }
                    int mb = oy * W_out + tx;
                    finish_fp32_row16_avx512(mb + 0, nb, W_out, N, op.y_stride, a0, op, arena, blob, Y, dummy_max);
                    finish_fp32_row16_avx512(mb + 1, nb, W_out, N, op.y_stride, a1, op, arena, blob, Y, dummy_max);
                    finish_fp32_row16_avx512(mb + 2, nb, W_out, N, op.y_stride, a2, op, arena, blob, Y, dummy_max);
                    finish_fp32_row16_avx512(mb + 3, nb, W_out, N, op.y_stride, a3, op, arena, blob, Y, dummy_max);
                    finish_fp32_row16_avx512(mb + 4, nb, W_out, N, op.y_stride, a4, op, arena, blob, Y, dummy_max);
                    finish_fp32_row16_avx512(mb + 5, nb, W_out, N, op.y_stride, a5, op, arena, blob, Y, dummy_max);
                }
            }
        }
#elif defined(__aarch64__) || defined(_M_ARM64)
        for (int nb = 0; nb < n_blocks; ++nb) {
            const float32x4_t bi0 = bias ? vld1q_f32(bias + nb * 16 + 0)  : vdupq_n_f32(0.0f);
            const float32x4_t bi1 = bias ? vld1q_f32(bias + nb * 16 + 4)  : vdupq_n_f32(0.0f);
            const float32x4_t bi2 = bias ? vld1q_f32(bias + nb * 16 + 8)  : vdupq_n_f32(0.0f);
            const float32x4_t bi3 = bias ? vld1q_f32(bias + nb * 16 + 12) : vdupq_n_f32(0.0f);
            unpack_f16_to_f32_block(W_f16 + (size_t)nb * K_tot * 16, w_l1, K_tot * 16);
            for (int oy = oy0; oy < oy1; ++oy) {
                if (!(oy * st >= 1 && oy * st + 1 < H_in)) continue;
                const int iy0 = oy * st - 1;
                for (int tx = 1; tx < ox_interior_end; tx += 4) {
                    float32x4_t a00 = bi0, a01 = bi1, a02 = bi2, a03 = bi3;
                    float32x4_t a10 = bi0, a11 = bi1, a12 = bi2, a13 = bi3;
                    float32x4_t a20 = bi0, a21 = bi1, a22 = bi2, a23 = bi3;
                    float32x4_t a30 = bi0, a31 = bi1, a32 = bi2, a33 = bi3;
                    const int ix0 = tx * st - 1;
                    for (int ky = 0; ky < 3; ++ky) {
                        for (int kx = 0; kx < 3; ++kx) {
                            const float* p0 = X + ((iy0 + ky) * W_in + ix0 + kx) * xs;
                            const float* r0 = p0 + 0 * st_xs; const float* r1 = p0 + 1 * st_xs;
                            const float* r2 = p0 + 2 * st_xs; const float* r3 = p0 + 3 * st_xs;
                            const float* wt = w_l1 + (size_t)(ky * 3 + kx) * C_in * 16;
                            int c = 0;
                            for (; c + 3 < C_in; c += 4) {
                                float32x4_t xv0 = vld1q_f32(r0 + c), xv1 = vld1q_f32(r1 + c);
                                float32x4_t xv2 = vld1q_f32(r2 + c), xv3 = vld1q_f32(r3 + c);
                                #define NEON_3x3_L1(CSUB, L) { \
                                    const float* wl = wt + (c + (CSUB)) * 16; \
                                    float32x4_t w0 = vld1q_f32(wl + 0), w1 = vld1q_f32(wl + 4), w2 = vld1q_f32(wl + 8), w3 = vld1q_f32(wl + 12); \
                                    a00 = vfmaq_laneq_f32(a00, w0, xv0, L); a01 = vfmaq_laneq_f32(a01, w1, xv0, L); \
                                    a02 = vfmaq_laneq_f32(a02, w2, xv0, L); a03 = vfmaq_laneq_f32(a03, w3, xv0, L); \
                                    a10 = vfmaq_laneq_f32(a10, w0, xv1, L); a11 = vfmaq_laneq_f32(a11, w1, xv1, L); \
                                    a12 = vfmaq_laneq_f32(a12, w2, xv1, L); a13 = vfmaq_laneq_f32(a13, w3, xv1, L); \
                                    a20 = vfmaq_laneq_f32(a20, w0, xv2, L); a21 = vfmaq_laneq_f32(a21, w1, xv2, L); \
                                    a22 = vfmaq_laneq_f32(a22, w2, xv2, L); a23 = vfmaq_laneq_f32(a23, w3, xv2, L); \
                                    a30 = vfmaq_laneq_f32(a30, w0, xv3, L); a31 = vfmaq_laneq_f32(a31, w1, xv3, L); \
                                    a32 = vfmaq_laneq_f32(a32, w2, xv3, L); a33 = vfmaq_laneq_f32(a33, w3, xv3, L); }
                                NEON_3x3_L1(0, 0); NEON_3x3_L1(1, 1); NEON_3x3_L1(2, 2); NEON_3x3_L1(3, 3);
                                #undef NEON_3x3_L1
                            }
                            for (; c < C_in; ++c) {
                                const float* wl = wt + c * 16;
                                float32x4_t w0 = vld1q_f32(wl + 0), w1 = vld1q_f32(wl + 4), w2 = vld1q_f32(wl + 8), w3 = vld1q_f32(wl + 12);
                                float32x4_t xv0 = vdupq_n_f32(r0[c]), xv1 = vdupq_n_f32(r1[c]), xv2 = vdupq_n_f32(r2[c]), xv3 = vdupq_n_f32(r3[c]);
                                a00 = vfmaq_f32(a00, w0, xv0); a01 = vfmaq_f32(a01, w1, xv0); a02 = vfmaq_f32(a02, w2, xv0); a03 = vfmaq_f32(a03, w3, xv0);
                                a10 = vfmaq_f32(a10, w0, xv1); a11 = vfmaq_f32(a11, w1, xv1); a12 = vfmaq_f32(a12, w2, xv1); a13 = vfmaq_f32(a13, w3, xv1);
                                a20 = vfmaq_f32(a20, w0, xv2); a21 = vfmaq_f32(a21, w1, xv2); a22 = vfmaq_f32(a22, w2, xv2); a23 = vfmaq_f32(a23, w3, xv2);
                                a30 = vfmaq_f32(a30, w0, xv3); a31 = vfmaq_f32(a31, w1, xv3); a32 = vfmaq_f32(a32, w2, xv3); a33 = vfmaq_f32(a33, w3, xv3);
                            }
                        }
                    }
                    int mb = oy * W_out + tx;
                    finish_fp32_row16_neon(mb + 0, nb, W_out, N, op.y_stride, a00, a01, a02, a03, op, arena, blob, Y, dummy_max);
                    finish_fp32_row16_neon(mb + 1, nb, W_out, N, op.y_stride, a10, a11, a12, a13, op, arena, blob, Y, dummy_max);
                    finish_fp32_row16_neon(mb + 2, nb, W_out, N, op.y_stride, a20, a21, a22, a23, op, arena, blob, Y, dummy_max);
                    finish_fp32_row16_neon(mb + 3, nb, W_out, N, op.y_stride, a30, a31, a32, a33, op, arena, blob, Y, dummy_max);
                }
            }
        }
#else
        for (int nb = 0; nb < n_blocks; ++nb) {
            const __m256 bi0 = bias ? _mm256_loadu_ps(bias + nb * 16 + 0) : _mm256_setzero_ps();
            const __m256 bi1 = bias ? _mm256_loadu_ps(bias + nb * 16 + 8) : _mm256_setzero_ps();
            unpack_f16_to_f32_block(W_f16 + (size_t)nb * K_tot * 16, w_l1, K_tot * 16);
            for (int oy = oy0; oy < oy1; ++oy) {
                if (!(oy * st >= 1 && oy * st + 1 < H_in)) continue;
                const int iy0 = oy * st - 1;
                for (int tx = 1; tx < ox_interior_end; tx += 6) {
                    __m256 a00 = bi0, a01 = bi1, a10 = bi0, a11 = bi1, a20 = bi0, a21 = bi1;
                    __m256 a30 = bi0, a31 = bi1, a40 = bi0, a41 = bi1, a50 = bi0, a51 = bi1;
                    const int ix0 = tx * st - 1;
                    for (int ky = 0; ky < 3; ++ky) {
                        for (int kx = 0; kx < 3; ++kx) {
                            const float* p0 = X + ((iy0 + ky) * W_in + ix0 + kx) * xs;
                            const float* wt = w_l1 + (size_t)(ky * 3 + kx) * C_in * 16;
                            for (int c = 0; c < C_in; ++c) {
                                const float* wl = wt + c * 16;
                                __m256 w0 = _mm256_loadu_ps(wl + 0), w1 = _mm256_loadu_ps(wl + 8);
                                __m256 v0 = _mm256_broadcast_ss(p0 + 0 * st_xs + c); a00 = _mm256_fmadd_ps(v0, w0, a00); a01 = _mm256_fmadd_ps(v0, w1, a01);
                                __m256 v1 = _mm256_broadcast_ss(p0 + 1 * st_xs + c); a10 = _mm256_fmadd_ps(v1, w0, a10); a11 = _mm256_fmadd_ps(v1, w1, a11);
                                __m256 v2 = _mm256_broadcast_ss(p0 + 2 * st_xs + c); a20 = _mm256_fmadd_ps(v2, w0, a20); a21 = _mm256_fmadd_ps(v2, w1, a21);
                                __m256 v3 = _mm256_broadcast_ss(p0 + 3 * st_xs + c); a30 = _mm256_fmadd_ps(v3, w0, a30); a31 = _mm256_fmadd_ps(v3, w1, a31);
                                __m256 v4 = _mm256_broadcast_ss(p0 + 4 * st_xs + c); a40 = _mm256_fmadd_ps(v4, w0, a40); a41 = _mm256_fmadd_ps(v4, w1, a41);
                                __m256 v5 = _mm256_broadcast_ss(p0 + 5 * st_xs + c); a50 = _mm256_fmadd_ps(v5, w0, a50); a51 = _mm256_fmadd_ps(v5, w1, a51);
                            }
                        }
                    }
                    int mb = oy * W_out + tx;
                    finish_fp32_row16_avx2(mb + 0, nb, W_out, N, op.y_stride, a00, a01, op, arena, blob, Y, dummy_max);
                    finish_fp32_row16_avx2(mb + 1, nb, W_out, N, op.y_stride, a10, a11, op, arena, blob, Y, dummy_max);
                    finish_fp32_row16_avx2(mb + 2, nb, W_out, N, op.y_stride, a20, a21, op, arena, blob, Y, dummy_max);
                    finish_fp32_row16_avx2(mb + 3, nb, W_out, N, op.y_stride, a30, a31, op, arena, blob, Y, dummy_max);
                    finish_fp32_row16_avx2(mb + 4, nb, W_out, N, op.y_stride, a40, a41, op, arena, blob, Y, dummy_max);
                    finish_fp32_row16_avx2(mb + 5, nb, W_out, N, op.y_stride, a50, a51, op, arena, blob, Y, dummy_max);
                }
            }
        }
#endif
    }

    ConvPatch<float, 9 * 64> scratch;
    float* patch1 = scratch.data(K_tot);
    auto run_border_px = [&](int oy, int ox) {
        const int iy0 = oy * st - 1, ix0 = ox * st - 1;
        for (int ky = 0; ky < 3; ++ky) {
            int iy = iy0 + ky;
            for (int kx = 0; kx < 3; ++kx) {
                int ix = ix0 + kx;
                float* dst = patch1 + (ky * 3 + kx) * C_in;
                if ((unsigned)iy < (unsigned)H_in && (unsigned)ix < (unsigned)W_in) {
                    std::memcpy(dst, X + (iy * W_in + ix) * xs, (size_t)C_in * sizeof(float));
                } else {
                    std::memset(dst, 0, (size_t)C_in * sizeof(float));
                }
            }
        }
        conv_one_pixel_f16c(oy * W_out + ox, patch1, K_tot, op, W_f16, bias, arena, blob, Y);
    };

    for (int oy = oy0; oy < oy1; ++oy) {
        const bool y_interior = (oy * st >= 1) && (oy * st + 1 < H_in);
        if (!y_interior || ox_interior_end <= 1) {
            for (int ox = 0; ox < W_out; ++ox) run_border_px(oy, ox);
        } else {
            run_border_px(oy, 0);
            for (int ox = ox_interior_end; ox < W_out; ++ox) run_border_px(oy, ox);
        }
    }
    bar.wait();
}

static void exec_conv2x2_s2_f16c_omp(
    const OpDesc& op, const uint8_t* blob, uint8_t* arena,
    int tid, int nth, SpinBarrier& bar
) {
    const int H_out = op.H, W_out = op.W;
    const int W_in = W_out * 2;
    const int C_in = op.C_in, N = op.C_out, n_blocks = N / 16;
    const int K_tot = 4 * C_in;
    const int xs = op.x_stride;
    const float* X = reinterpret_cast<const float*>(arena + op.src_off);
    const uint16_t* W_f16 = reinterpret_cast<const uint16_t*>(blob + op.w_off);
    const float* bias = (op.bi_off >= 0) ? reinterpret_cast<const float*>(blob + op.bi_off) : nullptr;
    float* Y = reinterpret_cast<float*>(arena + op.dst_off);
    float dummy_max = 0.0f;

#if defined(__AVX512F__) || (!defined(__aarch64__) && !defined(_M_ARM64))
    static constexpr int C2_TW = 6;
#else
    static constexpr int C2_TW = 4;
#endif
    const int ox_interior_end = (W_out / C2_TW) * C2_TW;

    alignas(64) float w_l1_stack[2 * 256 * 16];
    static thread_local std::vector<float> tl_w_l1;
    float* w_l1 = w_l1_stack;
#if defined(__AVX512F__)
    const size_t need_w = (size_t)2 * (size_t)K_tot * 16;
#else
    const size_t need_w = (size_t)K_tot * 16;
#endif
    if (need_w > sizeof(w_l1_stack) / sizeof(float)) {
        if (tl_w_l1.size() < need_w) tl_w_l1.resize(need_w);
        w_l1 = tl_w_l1.data();
    }

    int oy0, oy1;
    split_range(H_out, tid, nth, oy0, oy1);

    if (ox_interior_end > 0) {
#if defined(__AVX512F__)
        float* w0_l1 = w_l1;
        float* w1_l1 = w_l1 + (size_t)K_tot * 16;
        int nb = 0;
        for (; nb + 1 < n_blocks; nb += 2) {
            const __m512 bi0 = bias ? _mm512_loadu_ps(bias + nb * 16 + 0)  : _mm512_setzero_ps();
            const __m512 bi1 = bias ? _mm512_loadu_ps(bias + nb * 16 + 16) : _mm512_setzero_ps();
            unpack_f16_to_f32_block(W_f16 + (size_t)nb * K_tot * 16, w0_l1, K_tot * 16);
            unpack_f16_to_f32_block(W_f16 + (size_t)(nb + 1) * K_tot * 16, w1_l1, K_tot * 16);
            for (int oy = oy0; oy < oy1; ++oy) {
                for (int tx = 0; tx < ox_interior_end; tx += 6) {
                    __m512 a00 = bi0, a01 = bi1, a10 = bi0, a11 = bi1, a20 = bi0, a21 = bi1;
                    __m512 a30 = bi0, a31 = bi1, a40 = bi0, a41 = bi1, a50 = bi0, a51 = bi1;
                    const float* r_top = X + ((oy * 2 + 0) * W_in + tx * 2) * xs;
                    const float* r_bot = X + ((oy * 2 + 1) * W_in + tx * 2) * xs;
                    const float* taps[4] = {r_top, r_top + xs, r_bot, r_bot + xs};
                    for (int t = 0; t < 4; ++t) {
                        const float* p0 = taps[t];
                        const float* wt0 = w0_l1 + (size_t)t * C_in * 16;
                        const float* wt1 = w1_l1 + (size_t)t * C_in * 16;
                        for (int c = 0; c < C_in; ++c) {
                            __m512 w0 = _mm512_loadu_ps(wt0 + c * 16), w1 = _mm512_loadu_ps(wt1 + c * 16);
                            __m512 v0 = _mm512_set1_ps(p0[0 * xs + c]); a00 = _mm512_fmadd_ps(v0, w0, a00); a01 = _mm512_fmadd_ps(v0, w1, a01);
                            __m512 v1 = _mm512_set1_ps(p0[2 * xs + c]); a10 = _mm512_fmadd_ps(v1, w0, a10); a11 = _mm512_fmadd_ps(v1, w1, a11);
                            __m512 v2 = _mm512_set1_ps(p0[4 * xs + c]); a20 = _mm512_fmadd_ps(v2, w0, a20); a21 = _mm512_fmadd_ps(v2, w1, a21);
                            __m512 v3 = _mm512_set1_ps(p0[6 * xs + c]); a30 = _mm512_fmadd_ps(v3, w0, a30); a31 = _mm512_fmadd_ps(v3, w1, a31);
                            __m512 v4 = _mm512_set1_ps(p0[8 * xs + c]); a40 = _mm512_fmadd_ps(v4, w0, a40); a41 = _mm512_fmadd_ps(v4, w1, a41);
                            __m512 v5 = _mm512_set1_ps(p0[10 * xs + c]); a50 = _mm512_fmadd_ps(v5, w0, a50); a51 = _mm512_fmadd_ps(v5, w1, a51);
                        }
                    }
                    int mb = oy * W_out + tx;
                    finish_fp32_row16_avx512(mb + 0, nb, W_out, N, op.y_stride, a00, op, arena, blob, Y, dummy_max);
                    finish_fp32_row16_avx512(mb + 0, nb + 1, W_out, N, op.y_stride, a01, op, arena, blob, Y, dummy_max);
                    finish_fp32_row16_avx512(mb + 1, nb, W_out, N, op.y_stride, a10, op, arena, blob, Y, dummy_max);
                    finish_fp32_row16_avx512(mb + 1, nb + 1, W_out, N, op.y_stride, a11, op, arena, blob, Y, dummy_max);
                    finish_fp32_row16_avx512(mb + 2, nb, W_out, N, op.y_stride, a20, op, arena, blob, Y, dummy_max);
                    finish_fp32_row16_avx512(mb + 2, nb + 1, W_out, N, op.y_stride, a21, op, arena, blob, Y, dummy_max);
                    finish_fp32_row16_avx512(mb + 3, nb, W_out, N, op.y_stride, a30, op, arena, blob, Y, dummy_max);
                    finish_fp32_row16_avx512(mb + 3, nb + 1, W_out, N, op.y_stride, a31, op, arena, blob, Y, dummy_max);
                    finish_fp32_row16_avx512(mb + 4, nb, W_out, N, op.y_stride, a40, op, arena, blob, Y, dummy_max);
                    finish_fp32_row16_avx512(mb + 4, nb + 1, W_out, N, op.y_stride, a41, op, arena, blob, Y, dummy_max);
                    finish_fp32_row16_avx512(mb + 5, nb, W_out, N, op.y_stride, a50, op, arena, blob, Y, dummy_max);
                    finish_fp32_row16_avx512(mb + 5, nb + 1, W_out, N, op.y_stride, a51, op, arena, blob, Y, dummy_max);
                }
            }
        }
        for (; nb < n_blocks; ++nb) {
            const __m512 bi0 = bias ? _mm512_loadu_ps(bias + nb * 16) : _mm512_setzero_ps();
            unpack_f16_to_f32_block(W_f16 + (size_t)nb * K_tot * 16, w0_l1, K_tot * 16);
            for (int oy = oy0; oy < oy1; ++oy) {
                for (int tx = 0; tx < ox_interior_end; tx += 6) {
                    __m512 a0 = bi0, a1 = bi0, a2 = bi0, a3 = bi0, a4 = bi0, a5 = bi0;
                    const float* r_top = X + ((oy * 2 + 0) * W_in + tx * 2) * xs;
                    const float* r_bot = X + ((oy * 2 + 1) * W_in + tx * 2) * xs;
                    const float* taps[4] = {r_top, r_top + xs, r_bot, r_bot + xs};
                    for (int t = 0; t < 4; ++t) {
                        const float* p0 = taps[t];
                        const float* wt0 = w0_l1 + (size_t)t * C_in * 16;
                        for (int c = 0; c < C_in; ++c) {
                            __m512 w0 = _mm512_loadu_ps(wt0 + c * 16);
                            a0 = _mm512_fmadd_ps(_mm512_set1_ps(p0[0 * xs + c]), w0, a0);
                            a1 = _mm512_fmadd_ps(_mm512_set1_ps(p0[2 * xs + c]), w0, a1);
                            a2 = _mm512_fmadd_ps(_mm512_set1_ps(p0[4 * xs + c]), w0, a2);
                            a3 = _mm512_fmadd_ps(_mm512_set1_ps(p0[6 * xs + c]), w0, a3);
                            a4 = _mm512_fmadd_ps(_mm512_set1_ps(p0[8 * xs + c]), w0, a4);
                            a5 = _mm512_fmadd_ps(_mm512_set1_ps(p0[10 * xs + c]), w0, a5);
                        }
                    }
                    int mb = oy * W_out + tx;
                    finish_fp32_row16_avx512(mb + 0, nb, W_out, N, op.y_stride, a0, op, arena, blob, Y, dummy_max);
                    finish_fp32_row16_avx512(mb + 1, nb, W_out, N, op.y_stride, a1, op, arena, blob, Y, dummy_max);
                    finish_fp32_row16_avx512(mb + 2, nb, W_out, N, op.y_stride, a2, op, arena, blob, Y, dummy_max);
                    finish_fp32_row16_avx512(mb + 3, nb, W_out, N, op.y_stride, a3, op, arena, blob, Y, dummy_max);
                    finish_fp32_row16_avx512(mb + 4, nb, W_out, N, op.y_stride, a4, op, arena, blob, Y, dummy_max);
                    finish_fp32_row16_avx512(mb + 5, nb, W_out, N, op.y_stride, a5, op, arena, blob, Y, dummy_max);
                }
            }
        }
#elif defined(__aarch64__) || defined(_M_ARM64)
        for (int nb = 0; nb < n_blocks; ++nb) {
            const float32x4_t bi0 = bias ? vld1q_f32(bias + nb * 16 + 0)  : vdupq_n_f32(0.0f);
            const float32x4_t bi1 = bias ? vld1q_f32(bias + nb * 16 + 4)  : vdupq_n_f32(0.0f);
            const float32x4_t bi2 = bias ? vld1q_f32(bias + nb * 16 + 8)  : vdupq_n_f32(0.0f);
            const float32x4_t bi3 = bias ? vld1q_f32(bias + nb * 16 + 12) : vdupq_n_f32(0.0f);
            unpack_f16_to_f32_block(W_f16 + (size_t)nb * K_tot * 16, w_l1, K_tot * 16);
            for (int oy = oy0; oy < oy1; ++oy) {
                for (int tx = 0; tx < ox_interior_end; tx += 4) {
                    float32x4_t a00 = bi0, a01 = bi1, a02 = bi2, a03 = bi3;
                    float32x4_t a10 = bi0, a11 = bi1, a12 = bi2, a13 = bi3;
                    float32x4_t a20 = bi0, a21 = bi1, a22 = bi2, a23 = bi3;
                    float32x4_t a30 = bi0, a31 = bi1, a32 = bi2, a33 = bi3;
                    const float* r_top = X + ((oy * 2 + 0) * W_in + tx * 2) * xs;
                    const float* r_bot = X + ((oy * 2 + 1) * W_in + tx * 2) * xs;
                    const float* taps[4] = {r_top, r_top + xs, r_bot, r_bot + xs};
                    for (int t = 0; t < 4; ++t) {
                        const float* p0 = taps[t];
                        const float* r0 = p0 + 0 * xs; const float* r1 = p0 + 2 * xs;
                        const float* r2 = p0 + 4 * xs; const float* r3 = p0 + 6 * xs;
                        const float* wt = w_l1 + (size_t)t * C_in * 16;
                        int c = 0;
                        for (; c + 3 < C_in; c += 4) {
                            float32x4_t xv0 = vld1q_f32(r0 + c), xv1 = vld1q_f32(r1 + c);
                            float32x4_t xv2 = vld1q_f32(r2 + c), xv3 = vld1q_f32(r3 + c);
                            #define NEON_2x2_L1(CSUB, L) { \
                                const float* wl = wt + (c + (CSUB)) * 16; \
                                float32x4_t w0 = vld1q_f32(wl + 0), w1 = vld1q_f32(wl + 4), w2 = vld1q_f32(wl + 8), w3 = vld1q_f32(wl + 12); \
                                a00 = vfmaq_laneq_f32(a00, w0, xv0, L); a01 = vfmaq_laneq_f32(a01, w1, xv0, L); \
                                a02 = vfmaq_laneq_f32(a02, w2, xv0, L); a03 = vfmaq_laneq_f32(a03, w3, xv0, L); \
                                a10 = vfmaq_laneq_f32(a10, w0, xv1, L); a11 = vfmaq_laneq_f32(a11, w1, xv1, L); \
                                a12 = vfmaq_laneq_f32(a12, w2, xv1, L); a13 = vfmaq_laneq_f32(a13, w3, xv1, L); \
                                a20 = vfmaq_laneq_f32(a20, w0, xv2, L); a21 = vfmaq_laneq_f32(a21, w1, xv2, L); \
                                a22 = vfmaq_laneq_f32(a22, w2, xv2, L); a23 = vfmaq_laneq_f32(a23, w3, xv2, L); \
                                a30 = vfmaq_laneq_f32(a30, w0, xv3, L); a31 = vfmaq_laneq_f32(a31, w1, xv3, L); \
                                a32 = vfmaq_laneq_f32(a32, w2, xv3, L); a33 = vfmaq_laneq_f32(a33, w3, xv3, L); }
                            NEON_2x2_L1(0, 0); NEON_2x2_L1(1, 1); NEON_2x2_L1(2, 2); NEON_2x2_L1(3, 3);
                            #undef NEON_2x2_L1
                        }
                        for (; c < C_in; ++c) {
                            const float* wl = wt + c * 16;
                            float32x4_t w0 = vld1q_f32(wl + 0), w1 = vld1q_f32(wl + 4), w2 = vld1q_f32(wl + 8), w3 = vld1q_f32(wl + 12);
                            float32x4_t xv0 = vdupq_n_f32(r0[c]), xv1 = vdupq_n_f32(r1[c]), xv2 = vdupq_n_f32(r2[c]), xv3 = vdupq_n_f32(r3[c]);
                            a00 = vfmaq_f32(a00, w0, xv0); a01 = vfmaq_f32(a01, w1, xv0); a02 = vfmaq_f32(a02, w2, xv0); a03 = vfmaq_f32(a03, w3, xv0);
                            a10 = vfmaq_f32(a10, w0, xv1); a11 = vfmaq_f32(a11, w1, xv1); a12 = vfmaq_f32(a12, w2, xv1); a13 = vfmaq_f32(a13, w3, xv1);
                            a20 = vfmaq_f32(a20, w0, xv2); a21 = vfmaq_f32(a21, w1, xv2); a22 = vfmaq_f32(a22, w2, xv2); a23 = vfmaq_f32(a23, w3, xv2);
                            a30 = vfmaq_f32(a30, w0, xv3); a31 = vfmaq_f32(a31, w1, xv3); a32 = vfmaq_f32(a32, w2, xv3); a33 = vfmaq_f32(a33, w3, xv3);
                        }
                    }
                    int mb = oy * W_out + tx;
                    finish_fp32_row16_neon(mb + 0, nb, W_out, N, op.y_stride, a00, a01, a02, a03, op, arena, blob, Y, dummy_max);
                    finish_fp32_row16_neon(mb + 1, nb, W_out, N, op.y_stride, a10, a11, a12, a13, op, arena, blob, Y, dummy_max);
                    finish_fp32_row16_neon(mb + 2, nb, W_out, N, op.y_stride, a20, a21, a22, a23, op, arena, blob, Y, dummy_max);
                    finish_fp32_row16_neon(mb + 3, nb, W_out, N, op.y_stride, a30, a31, a32, a33, op, arena, blob, Y, dummy_max);
                }
            }
        }
#else
        for (int nb = 0; nb < n_blocks; ++nb) {
            const __m256 bi0 = bias ? _mm256_loadu_ps(bias + nb * 16 + 0) : _mm256_setzero_ps();
            const __m256 bi1 = bias ? _mm256_loadu_ps(bias + nb * 16 + 8) : _mm256_setzero_ps();
            unpack_f16_to_f32_block(W_f16 + (size_t)nb * K_tot * 16, w_l1, K_tot * 16);
            for (int oy = oy0; oy < oy1; ++oy) {
                for (int tx = 0; tx < ox_interior_end; tx += 6) {
                    __m256 a00 = bi0, a01 = bi1, a10 = bi0, a11 = bi1, a20 = bi0, a21 = bi1;
                    __m256 a30 = bi0, a31 = bi1, a40 = bi0, a41 = bi1, a50 = bi0, a51 = bi1;
                    const float* r_top = X + ((oy * 2 + 0) * W_in + tx * 2) * xs;
                    const float* r_bot = X + ((oy * 2 + 1) * W_in + tx * 2) * xs;
                    const float* taps[4] = {r_top, r_top + xs, r_bot, r_bot + xs};
                    for (int t = 0; t < 4; ++t) {
                        const float* p0 = taps[t];
                        const float* wt = w_l1 + (size_t)t * C_in * 16;
                        for (int c = 0; c < C_in; ++c) {
                            const float* wl = wt + c * 16;
                            __m256 w0 = _mm256_loadu_ps(wl + 0), w1 = _mm256_loadu_ps(wl + 8);
                            __m256 v0 = _mm256_broadcast_ss(p0 + 0 * xs + c); a00 = _mm256_fmadd_ps(v0, w0, a00); a01 = _mm256_fmadd_ps(v0, w1, a01);
                            __m256 v1 = _mm256_broadcast_ss(p0 + 2 * xs + c); a10 = _mm256_fmadd_ps(v1, w0, a10); a11 = _mm256_fmadd_ps(v1, w1, a11);
                            __m256 v2 = _mm256_broadcast_ss(p0 + 4 * xs + c); a20 = _mm256_fmadd_ps(v2, w0, a20); a21 = _mm256_fmadd_ps(v2, w1, a21);
                            __m256 v3 = _mm256_broadcast_ss(p0 + 6 * xs + c); a30 = _mm256_fmadd_ps(v3, w0, a30); a31 = _mm256_fmadd_ps(v3, w1, a31);
                            __m256 v4 = _mm256_broadcast_ss(p0 + 8 * xs + c); a40 = _mm256_fmadd_ps(v4, w0, a40); a41 = _mm256_fmadd_ps(v4, w1, a41);
                            __m256 v5 = _mm256_broadcast_ss(p0 + 10 * xs + c); a50 = _mm256_fmadd_ps(v5, w0, a50); a51 = _mm256_fmadd_ps(v5, w1, a51);
                        }
                    }
                    int mb = oy * W_out + tx;
                    finish_fp32_row16_avx2(mb + 0, nb, W_out, N, op.y_stride, a00, a01, op, arena, blob, Y, dummy_max);
                    finish_fp32_row16_avx2(mb + 1, nb, W_out, N, op.y_stride, a10, a11, op, arena, blob, Y, dummy_max);
                    finish_fp32_row16_avx2(mb + 2, nb, W_out, N, op.y_stride, a20, a21, op, arena, blob, Y, dummy_max);
                    finish_fp32_row16_avx2(mb + 3, nb, W_out, N, op.y_stride, a30, a31, op, arena, blob, Y, dummy_max);
                    finish_fp32_row16_avx2(mb + 4, nb, W_out, N, op.y_stride, a40, a41, op, arena, blob, Y, dummy_max);
                    finish_fp32_row16_avx2(mb + 5, nb, W_out, N, op.y_stride, a50, a51, op, arena, blob, Y, dummy_max);
                }
            }
        }
#endif
    }

    ConvPatch<float, 4 * 64> scratch;
    float* patch1 = scratch.data(K_tot);
    for (int oy = oy0; oy < oy1; ++oy) {
        for (int ox = ox_interior_end; ox < W_out; ++ox) {
            const float* r0 = X + ((oy * 2 + 0) * W_in + ox * 2) * xs;
            const float* r1 = X + ((oy * 2 + 1) * W_in + ox * 2) * xs;
            std::memcpy(patch1 + 0 * C_in, r0,      (size_t)C_in * sizeof(float));
            std::memcpy(patch1 + 1 * C_in, r0 + xs, (size_t)C_in * sizeof(float));
            std::memcpy(patch1 + 2 * C_in, r1,      (size_t)C_in * sizeof(float));
            std::memcpy(patch1 + 3 * C_in, r1 + xs, (size_t)C_in * sizeof(float));
            conv_one_pixel_f16c(oy * W_out + ox, patch1, K_tot, op, W_f16, bias, arena, blob, Y);
        }
    }
    bar.wait();
}

#if defined(__AVX512F__)
using DwVec = __m512;
static constexpr int DW_VW = 16;
static inline DwVec dw_load(const float* p) { return _mm512_loadu_ps(p); }
static inline void dw_store(float* p, DwVec v) { _mm512_storeu_ps(p, v); }
static inline DwVec dw_zero() { return _mm512_setzero_ps(); }
static inline DwVec dw_add(DwVec a, DwVec b) { return _mm512_add_ps(a, b); }
static inline DwVec dw_fma(DwVec x, DwVec w, DwVec acc) { return _mm512_fmadd_ps(x, w, acc); }
static inline DwVec dw_silu(DwVec v) { return fast_silu_nr_avx512(v); }
#elif defined(__aarch64__) || defined(_M_ARM64)
using DwVec = float32x4_t;
static constexpr int DW_VW = 4;
static inline DwVec dw_load(const float* p) { return vld1q_f32(p); }
static inline void dw_store(float* p, DwVec v) { vst1q_f32(p, v); }
static inline DwVec dw_zero() { return vdupq_n_f32(0.0f); }
static inline DwVec dw_add(DwVec a, DwVec b) { return vaddq_f32(a, b); }
static inline DwVec dw_fma(DwVec x, DwVec w, DwVec acc) { return vfmaq_f32(acc, x, w); }
static inline DwVec dw_silu(DwVec v) { return fast_silu_nr_neon4(v); }
#else
using DwVec = __m256;
static constexpr int DW_VW = 8;
static inline DwVec dw_load(const float* p) { return _mm256_loadu_ps(p); }
static inline void dw_store(float* p, DwVec v) { _mm256_storeu_ps(p, v); }
static inline DwVec dw_zero() { return _mm256_setzero_ps(); }
static inline DwVec dw_add(DwVec a, DwVec b) { return _mm256_add_ps(a, b); }
static inline DwVec dw_fma(DwVec x, DwVec w, DwVec acc) { return _mm256_fmadd_ps(x, w, acc); }
static inline DwVec dw_silu(DwVec v) { return fast_silu_nr_avx2(v); }
#endif

static inline float dw_silu_scalar(float v) {
    float e = std::exp(-v);
    return v / (1.0f + e);
}

static inline void dw_finish_vec(
    float* dst, DwVec acc, const float* x_cpe, bool has_cpe, bool has_silu
) {
    if (has_cpe) {
        acc = dw_add(acc, dw_load(x_cpe));
    } else if (has_silu) {
        acc = dw_silu(acc);
    }
    dw_store(dst, acc);
}

static inline void dw_border_pixel(
    const float* X, float* dst_row, const float* W_taps, const float* bias,
    int iy0, int oy, int ox, int H_in, int W_in, int C,
    int K, int st, int pad, bool has_cpe, bool has_silu
) {
    const int stride_y = W_in * C;
    const int ix0 = ox * st - pad;
    float* dst = dst_row + ox * C;
    const float* xc_base = X + (oy * W_in + ox) * C;

    int c = 0;
    for (; c + DW_VW <= C; c += DW_VW) {
        DwVec acc = bias ? dw_load(bias + c) : dw_zero();
        for (int ky = 0; ky < K; ++ky) {
            const int iy_t = iy0 + ky;
            if ((unsigned)iy_t >= (unsigned)H_in) continue;
            const float* xrow = X + iy_t * stride_y + c;
            const float* wrow = W_taps + ky * K * C + c;
            for (int kx = 0; kx < K; ++kx) {
                const int ix_t = ix0 + kx;
                if ((unsigned)ix_t < (unsigned)W_in) {
                    acc = dw_fma(dw_load(xrow + ix_t * C), dw_load(wrow + kx * C), acc);
                }
            }
        }
        dw_finish_vec(dst + c, acc, xc_base + c, has_cpe, has_silu);
    }
    for (; c < C; ++c) {
        float acc = bias ? bias[c] : 0.0f;
        for (int ky = 0; ky < K; ++ky) {
            const int iy_t = iy0 + ky;
            if ((unsigned)iy_t >= (unsigned)H_in) continue;
            const float* xrow = X + iy_t * stride_y + c;
            const float* wrow = W_taps + ky * K * C + c;
            for (int kx = 0; kx < K; ++kx) {
                const int ix_t = ix0 + kx;
                if ((unsigned)ix_t < (unsigned)W_in) {
                    acc += xrow[ix_t * C] * wrow[kx * C];
                }
            }
        }
        if (has_cpe) acc += xc_base[c];
        else if (has_silu) acc = dw_silu_scalar(acc);
        dst[c] = acc;
    }
}

template <int K, int ST>
static inline void dw_row_f32_tpl(
    const float* X, float* dst_row, const float* W_taps, const float* bias,
    int oy, int H_in, int W_in, int W_out, int C,
    bool has_cpe, bool has_silu
) {
    constexpr int PAD = K / 2;
    const int stride_y = W_in * C;
    const int iy0 = oy * ST - PAD;
    const bool y_interior = (iy0 >= 0) && (iy0 + K - 1 < H_in);
    if (!y_interior) {
        for (int ox = 0; ox < W_out; ++ox) {
            dw_border_pixel(X, dst_row, W_taps, bias, iy0, oy, ox, H_in, W_in, C, K, ST, PAD, has_cpe, has_silu);
        }
        return;
    }

    int ox_int0 = 0;
    while (ox_int0 < W_out && ox_int0 * ST - PAD < 0) ++ox_int0;
    int ox_int1 = W_out;
    while (ox_int1 > ox_int0 && (ox_int1 - 1) * ST - PAD + K - 1 >= W_in) --ox_int1;

    static constexpr int OX_TILE = 32;

    for (int ox = 0; ox < ox_int0; ++ox) {
        dw_border_pixel(X, dst_row, W_taps, bias, iy0, oy, ox, H_in, W_in, C, K, ST, PAD, has_cpe, has_silu);
    }

    const float* x_ybase = X + iy0 * stride_y;
    const float* x_cbase = X + oy * stride_y;

    for (int ox_blk = ox_int0; ox_blk < ox_int1; ox_blk += OX_TILE) {
        const int blk_end = (ox_blk + OX_TILE < ox_int1) ? (ox_blk + OX_TILE) : ox_int1;
        int c = 0;
        for (; c + DW_VW <= C; c += DW_VW) {
            const DwVec bv = bias ? dw_load(bias + c) : dw_zero();
            const float* xc_col = x_cbase + c;
            const float* xr_base = x_ybase + c;
            const float* w_col = W_taps + c;
            float* y_col = dst_row + c;
            int ox = ox_blk;

            if constexpr (K == 3 && ST == 1) {
#if defined(__AVX512F__) || defined(__aarch64__) || defined(_M_ARM64)
                const DwVec w00 = dw_load(w_col + 0 * C), w01 = dw_load(w_col + 1 * C), w02 = dw_load(w_col + 2 * C);
                const DwVec w10 = dw_load(w_col + 3 * C), w11 = dw_load(w_col + 4 * C), w12 = dw_load(w_col + 5 * C);
                const DwVec w20 = dw_load(w_col + 6 * C), w21 = dw_load(w_col + 7 * C), w22 = dw_load(w_col + 8 * C);
#endif
                for (; ox + 3 < blk_end; ox += 4) {
                    DwVec a0 = bv, a1 = bv, a2 = bv, a3 = bv;
                    const int ix0 = ox - 1;
#if defined(__AVX512F__) || defined(__aarch64__) || defined(_M_ARM64)
                    {
                        const float* r0 = xr_base + 0 * stride_y + ix0 * C;
                        DwVec x0 = dw_load(r0 + 0 * C), x1 = dw_load(r0 + 1 * C), x2 = dw_load(r0 + 2 * C);
                        a0 = dw_fma(x0, w00, a0); a0 = dw_fma(x1, w01, a0); a0 = dw_fma(x2, w02, a0);
                        x0 = dw_load(r0 + 3 * C);
                        a1 = dw_fma(x1, w00, a1); a1 = dw_fma(x2, w01, a1); a1 = dw_fma(x0, w02, a1);
                        x1 = dw_load(r0 + 4 * C);
                        a2 = dw_fma(x2, w00, a2); a2 = dw_fma(x0, w01, a2); a2 = dw_fma(x1, w02, a2);
                        x2 = dw_load(r0 + 5 * C);
                        a3 = dw_fma(x0, w00, a3); a3 = dw_fma(x1, w01, a3); a3 = dw_fma(x2, w02, a3);
                    }
                    {
                        const float* r1 = xr_base + 1 * stride_y + ix0 * C;
                        DwVec x0 = dw_load(r1 + 0 * C), x1 = dw_load(r1 + 1 * C), x2 = dw_load(r1 + 2 * C);
                        a0 = dw_fma(x0, w10, a0); a0 = dw_fma(x1, w11, a0); a0 = dw_fma(x2, w12, a0);
                        x0 = dw_load(r1 + 3 * C);
                        a1 = dw_fma(x1, w10, a1); a1 = dw_fma(x2, w11, a1); a1 = dw_fma(x0, w12, a1);
                        x1 = dw_load(r1 + 4 * C);
                        a2 = dw_fma(x2, w10, a2); a2 = dw_fma(x0, w11, a2); a2 = dw_fma(x1, w12, a2);
                        x2 = dw_load(r1 + 5 * C);
                        a3 = dw_fma(x0, w10, a3); a3 = dw_fma(x1, w11, a3); a3 = dw_fma(x2, w12, a3);
                    }
                    {
                        const float* r2 = xr_base + 2 * stride_y + ix0 * C;
                        DwVec x0 = dw_load(r2 + 0 * C), x1 = dw_load(r2 + 1 * C), x2 = dw_load(r2 + 2 * C);
                        a0 = dw_fma(x0, w20, a0); a0 = dw_fma(x1, w21, a0); a0 = dw_fma(x2, w22, a0);
                        x0 = dw_load(r2 + 3 * C);
                        a1 = dw_fma(x1, w20, a1); a1 = dw_fma(x2, w21, a1); a1 = dw_fma(x0, w22, a1);
                        x1 = dw_load(r2 + 4 * C);
                        a2 = dw_fma(x2, w20, a2); a2 = dw_fma(x0, w21, a2); a2 = dw_fma(x1, w22, a2);
                        x2 = dw_load(r2 + 5 * C);
                        a3 = dw_fma(x0, w20, a3); a3 = dw_fma(x1, w21, a3); a3 = dw_fma(x2, w22, a3);
                    }
#else
                    for (int ky = 0; ky < 3; ++ky) {
                        const DwVec wk0 = dw_load(w_col + (ky * 3 + 0) * C);
                        const DwVec wk1 = dw_load(w_col + (ky * 3 + 1) * C);
                        const DwVec wk2 = dw_load(w_col + (ky * 3 + 2) * C);
                        const float* rk = xr_base + ky * stride_y + ix0 * C;
                        DwVec x0 = dw_load(rk + 0 * C), x1 = dw_load(rk + 1 * C), x2 = dw_load(rk + 2 * C);
                        a0 = dw_fma(x0, wk0, a0); a0 = dw_fma(x1, wk1, a0); a0 = dw_fma(x2, wk2, a0);
                        x0 = dw_load(rk + 3 * C);
                        a1 = dw_fma(x1, wk0, a1); a1 = dw_fma(x2, wk1, a1); a1 = dw_fma(x0, wk2, a1);
                        x1 = dw_load(rk + 4 * C);
                        a2 = dw_fma(x2, wk0, a2); a2 = dw_fma(x0, wk1, a2); a2 = dw_fma(x1, wk2, a2);
                        x2 = dw_load(rk + 5 * C);
                        a3 = dw_fma(x0, wk0, a3); a3 = dw_fma(x1, wk1, a3); a3 = dw_fma(x2, wk2, a3);
                    }
#endif
                    dw_finish_vec(y_col + (ox + 0) * C, a0, xc_col + (ox + 0) * C, has_cpe, has_silu);
                    dw_finish_vec(y_col + (ox + 1) * C, a1, xc_col + (ox + 1) * C, has_cpe, has_silu);
                    dw_finish_vec(y_col + (ox + 2) * C, a2, xc_col + (ox + 2) * C, has_cpe, has_silu);
                    dw_finish_vec(y_col + (ox + 3) * C, a3, xc_col + (ox + 3) * C, has_cpe, has_silu);
                }
            } else if constexpr (K == 5 && ST == 1) {
                for (; ox + 3 < blk_end; ox += 4) {
                    DwVec a0 = bv, a1 = bv, a2 = bv, a3 = bv;
                    const int ix0 = ox - 2;
                    for (int ky = 0; ky < 5; ++ky) {
                        const float* wk = w_col + ky * 5 * C;
                        const DwVec w0 = dw_load(wk + 0 * C), w1 = dw_load(wk + 1 * C);
                        const DwVec w2 = dw_load(wk + 2 * C), w3 = dw_load(wk + 3 * C);
                        const DwVec w4 = dw_load(wk + 4 * C);
                        const float* rk = xr_base + ky * stride_y + ix0 * C;
                        DwVec x0 = dw_load(rk + 0 * C), x1 = dw_load(rk + 1 * C);
                        DwVec x2 = dw_load(rk + 2 * C), x3 = dw_load(rk + 3 * C);
                        a0 = dw_fma(x0, w0, a0); a1 = dw_fma(x1, w0, a1);
                        a2 = dw_fma(x2, w0, a2); a3 = dw_fma(x3, w0, a3);
                        x0 = dw_load(rk + 4 * C);
                        a0 = dw_fma(x1, w1, a0); a1 = dw_fma(x2, w1, a1);
                        a2 = dw_fma(x3, w1, a2); a3 = dw_fma(x0, w1, a3);
                        x1 = dw_load(rk + 5 * C);
                        a0 = dw_fma(x2, w2, a0); a1 = dw_fma(x3, w2, a1);
                        a2 = dw_fma(x0, w2, a2); a3 = dw_fma(x1, w2, a3);
                        x2 = dw_load(rk + 6 * C);
                        a0 = dw_fma(x3, w3, a0); a1 = dw_fma(x0, w3, a1);
                        a2 = dw_fma(x1, w3, a2); a3 = dw_fma(x2, w3, a3);
                        x3 = dw_load(rk + 7 * C);
                        a0 = dw_fma(x0, w4, a0); a1 = dw_fma(x1, w4, a1);
                        a2 = dw_fma(x2, w4, a2); a3 = dw_fma(x3, w4, a3);
                    }
                    dw_finish_vec(y_col + (ox + 0) * C, a0, xc_col + (ox + 0) * C, has_cpe, has_silu);
                    dw_finish_vec(y_col + (ox + 1) * C, a1, xc_col + (ox + 1) * C, has_cpe, has_silu);
                    dw_finish_vec(y_col + (ox + 2) * C, a2, xc_col + (ox + 2) * C, has_cpe, has_silu);
                    dw_finish_vec(y_col + (ox + 3) * C, a3, xc_col + (ox + 3) * C, has_cpe, has_silu);
                }
            } else if constexpr (K == 3 && ST == 2) {
                for (; ox + 1 < blk_end; ox += 2) {
                    DwVec a0 = bv, a1 = bv;
                    const int ix0 = ox * 2 - 1;
                    for (int ky = 0; ky < 3; ++ky) {
                        const float* wk = w_col + ky * 3 * C;
                        const DwVec w0 = dw_load(wk + 0 * C), w1 = dw_load(wk + 1 * C), w2 = dw_load(wk + 2 * C);
                        const float* rk = xr_base + ky * stride_y + ix0 * C;
                        DwVec x0 = dw_load(rk + 0 * C), x1 = dw_load(rk + 1 * C);
                        DwVec x2 = dw_load(rk + 2 * C), x3 = dw_load(rk + 3 * C), x4 = dw_load(rk + 4 * C);
                        a0 = dw_fma(x0, w0, a0); a1 = dw_fma(x2, w0, a1);
                        a0 = dw_fma(x1, w1, a0); a1 = dw_fma(x3, w1, a1);
                        a0 = dw_fma(x2, w2, a0); a1 = dw_fma(x4, w2, a1);
                    }
                    dw_finish_vec(y_col + (ox + 0) * C, a0, xc_col + (ox + 0) * C, has_cpe, has_silu);
                    dw_finish_vec(y_col + (ox + 1) * C, a1, xc_col + (ox + 1) * C, has_cpe, has_silu);
                }
            } else if constexpr (K == 5 && ST == 2) {
                for (; ox + 1 < blk_end; ox += 2) {
                    DwVec a0 = bv, a1 = bv;
                    const int ix0 = ox * 2 - 2;
                    for (int ky = 0; ky < 5; ++ky) {
                        const float* wk = w_col + ky * 5 * C;
                        const DwVec w0 = dw_load(wk + 0 * C), w1 = dw_load(wk + 1 * C);
                        const DwVec w2 = dw_load(wk + 2 * C), w3 = dw_load(wk + 3 * C);
                        const DwVec w4 = dw_load(wk + 4 * C);
                        const float* rk = xr_base + ky * stride_y + ix0 * C;
                        DwVec x0 = dw_load(rk + 0 * C), x1 = dw_load(rk + 1 * C), x2 = dw_load(rk + 2 * C);
                        DwVec x3 = dw_load(rk + 3 * C), x4 = dw_load(rk + 4 * C);
                        DwVec x5 = dw_load(rk + 5 * C), x6 = dw_load(rk + 6 * C);
                        a0 = dw_fma(x0, w0, a0); a1 = dw_fma(x2, w0, a1);
                        a0 = dw_fma(x1, w1, a0); a1 = dw_fma(x3, w1, a1);
                        a0 = dw_fma(x2, w2, a0); a1 = dw_fma(x4, w2, a1);
                        a0 = dw_fma(x3, w3, a0); a1 = dw_fma(x5, w3, a1);
                        a0 = dw_fma(x4, w4, a0); a1 = dw_fma(x6, w4, a1);
                    }
                    dw_finish_vec(y_col + (ox + 0) * C, a0, xc_col + (ox + 0) * C, has_cpe, has_silu);
                    dw_finish_vec(y_col + (ox + 1) * C, a1, xc_col + (ox + 1) * C, has_cpe, has_silu);
                }
            }

            for (; ox < blk_end; ++ox) {
                DwVec a0 = bv;
                const int ix0 = ox * ST - PAD;
                for (int ky = 0; ky < K; ++ky) {
                    const float* rk = xr_base + ky * stride_y + ix0 * C;
                    const float* wk = w_col + ky * K * C;
                    for (int kx = 0; kx < K; ++kx) {
                        a0 = dw_fma(dw_load(rk + kx * C), dw_load(wk + kx * C), a0);
                    }
                }
                dw_finish_vec(y_col + ox * C, a0, xc_col + ox * C, has_cpe, has_silu);
            }
        }
        for (; c < C; ++c) {
            for (int ox = ox_blk; ox < blk_end; ++ox) {
                float a0 = bias ? bias[c] : 0.0f;
                const int ix0 = ox * ST - PAD;
                const float* xr_c = x_ybase + c;
                const float* w_c = W_taps + c;
                for (int ky = 0; ky < K; ++ky) {
                    const float* rk = xr_c + ky * stride_y + ix0 * C;
                    const float* wk = w_c + ky * K * C;
                    for (int kx = 0; kx < K; ++kx) {
                        a0 += rk[kx * C] * wk[kx * C];
                    }
                }
                if (has_cpe) a0 += x_cbase[ox * C + c];
                else if (has_silu) a0 = dw_silu_scalar(a0);
                dst_row[ox * C + c] = a0;
            }
        }
    }

    for (int ox = ox_int1; ox < W_out; ++ox) {
        dw_border_pixel(X, dst_row, W_taps, bias, iy0, oy, ox, H_in, W_in, C, K, ST, PAD, has_cpe, has_silu);
    }
}

static inline void compute_dw_row_f32(
    const float* X, float* dst_row, const float* W_taps, const float* bias,
    int oy, int H_in, int W_in, int W_out, int C,
    int K, int st, bool has_cpe, bool has_silu
) {
    if (K == 3 && st == 1) {
        dw_row_f32_tpl<3, 1>(X, dst_row, W_taps, bias, oy, H_in, W_in, W_out, C, has_cpe, has_silu);
    } else if (K == 3 && st == 2) {
        dw_row_f32_tpl<3, 2>(X, dst_row, W_taps, bias, oy, H_in, W_in, W_out, C, has_cpe, has_silu);
    } else if (K == 5 && st == 1) {
        dw_row_f32_tpl<5, 1>(X, dst_row, W_taps, bias, oy, H_in, W_in, W_out, C, has_cpe, has_silu);
    } else if (K == 5 && st == 2) {
        dw_row_f32_tpl<5, 2>(X, dst_row, W_taps, bias, oy, H_in, W_in, W_out, C, has_cpe, has_silu);
    } else {
        const int pad = K / 2;
        const int iy0 = oy * st - pad;
        for (int ox = 0; ox < W_out; ++ox) {
            dw_border_pixel(X, dst_row, W_taps, bias, iy0, oy, ox, H_in, W_in, C, K, st, pad, has_cpe, has_silu);
        }
    }
}

static void exec_dw_f32_omp(
    const OpDesc& op, const uint8_t* blob, uint8_t* arena,
    int tid, int nth, SpinBarrier& bar
) {
    const int H_out = op.H, W_out = op.W, C = op.C_out;
    const int K = op.K_sz, st = op.stride;
    const int H_in = H_out * st, W_in = W_out * st;
    const bool has_cpe = (op.out_mode == OUT_CPE_F32);
    const bool has_silu = (op.has_silu != 0);

    const float* X = reinterpret_cast<const float*>(arena + op.src_off);
    float* Y = reinterpret_cast<float*>(arena + op.dst_off);
    const float* W_taps = reinterpret_cast<const float*>(blob + op.w_off); // [n_taps, C]
    const float* bias = (op.bi_off >= 0) ? reinterpret_cast<const float*>(blob + op.bi_off) : nullptr;

    int oy0, oy1;
    split_range(H_out, tid, nth, oy0, oy1);
    for (int oy = oy0; oy < oy1; ++oy) {
        compute_dw_row_f32(X, Y + (size_t)oy * W_out * C, W_taps, bias, oy, H_in, W_in, W_out, C, K, st, has_cpe, has_silu);
    }
    bar.wait();
}

static void exec_dwpw_f16c_omp(
    const OpDesc& op, const uint8_t* blob, uint8_t* arena,
    int tid, int nth, SpinBarrier& bar
) {
    const int H_out = op.H, W_out = op.W;
    const int C_mid = op.C_in;
    const int K = op.K_sz, st = op.stride;
    const int H_in = H_out * st, W_in = W_out * st;
    const bool dw_silu = (op.dw_has_silu != 0);

    const float* X = reinterpret_cast<const float*>(arena + op.src_off) + op.x_ch_off;
    const float* W_dw = reinterpret_cast<const float*>(blob + op.dw_w_off);
    const float* bi_dw = (op.dw_bi_off >= 0) ? reinterpret_cast<const float*>(blob + op.dw_bi_off) : nullptr;
    float* dw_save = (op.dw_save_off >= 0) ? reinterpret_cast<float*>(arena + op.dw_save_off) : nullptr;

    const int K2 = (op.aux2_dst_off >= 0 && op.x_zp > 0) ? op.x_zp : 0;
    const int K_tot = C_mid + K2;
    const int xs2 = (op.x2_stride > 0) ? op.x2_stride : K2;
    const float* X2 = (K2 > 0) ? reinterpret_cast<const float*>(arena + op.aux2_dst_off) : nullptr;
    const uint16_t* W_pw = reinterpret_cast<const uint16_t*>(blob + op.w_off);
    const float* bi_pw = (op.bi_off >= 0) ? reinterpret_cast<const float*>(blob + op.bi_off) : nullptr;
    float* Y = reinterpret_cast<float*>(arena + op.dst_off);
    float* cmax_out = (op.out_mode == OUT_CLS0_F32) ? reinterpret_cast<float*>(arena + op.aux_dst_off) : nullptr;

    int oy0, oy1;
    split_range(H_out, tid, nth, oy0, oy1);
    const int my_rows = oy1 - oy0;
    if (my_rows > 0) {
        const int Mc_pix = (K_tot <= 256) ? 192 : 120;
        int batch_rows = std::max(1, std::min(my_rows, Mc_pix / std::max(1, W_out)));
        if (!dw_save) {
            batch_rows = std::min(batch_rows, std::max(1, 65536 / std::max(1, W_out * C_mid)));
        }

        static thread_local std::vector<float> tl_dw_buf;
        static thread_local std::vector<float> tl_rmax;
        if (!dw_save) {
            const size_t need_dw = (size_t)batch_rows * (size_t)W_out * (size_t)C_mid;
            if (tl_dw_buf.size() < need_dw) tl_dw_buf.resize(need_dw);
        }
        alignas(64) float rmax_stack[512];

        for (int oy = oy0; oy < oy1; oy += batch_rows) {
            const int cur_rows = std::min(batch_rows, oy1 - oy);
            const int m_start = oy * W_out;
            const int s_len = cur_rows * W_out;
            float* dw_strip = dw_save ? (dw_save + (size_t)m_start * C_mid) : tl_dw_buf.data();

            for (int r = 0; r < cur_rows; ++r) {
                compute_dw_row_f32(
                    X, dw_strip + (size_t)r * W_out * C_mid,
                    W_dw, bi_dw, oy + r, H_in, W_in, W_out, C_mid, K, st, false, dw_silu
                );
            }

            float* rmax_ptr = rmax_stack;
            if (s_len > (int)(sizeof(rmax_stack) / sizeof(float))) {
                if ((int)tl_rmax.size() < s_len) tl_rmax.resize((size_t)s_len);
                rmax_ptr = tl_rmax.data();
            }
            if (cmax_out) {
                for (int i = 0; i < s_len; ++i) rmax_ptr[i] = -1.0e30f;
            }
            run_pw_f32_strip(
                dw_strip, C_mid, C_mid,
                X2 ? (X2 + (size_t)m_start * xs2) : nullptr, xs2, K2,
                W_pw, bi_pw, op, arena, blob, Y, m_start, s_len, rmax_ptr
            );
            if (cmax_out) {
                std::memcpy(cmax_out + m_start, rmax_ptr, (size_t)s_len * sizeof(float));
            }
        }
    }
    bar.wait();
}

static void exec_gn_pool_f32_omp(
    const OpDesc& op, uint8_t* arena,
    double* shared_sum, double* shared_sq, int tid, int n_threads, SpinBarrier& bar
) {
    const int H = op.H, W = op.W, C = op.C_in;
    const int N_elem = H * W * C;
    const int kv_s = op.stride;
    const float* X = reinterpret_cast<const float*>(arena + op.src_off); // x_cpe_f32 preserved intact!
    float* Z = reinterpret_cast<float*>(arena + op.dst_off);
    float* Z_pool = (op.aux_dst_off >= 0) ? reinterpret_cast<float*>(arena + op.aux_dst_off) : nullptr;

    double lsum = 0.0, lsq = 0.0;
    int v0_idx, v1_idx;
    split_range(N_elem / 8, tid, n_threads, v0_idx, v1_idx);
    for (int vi = v0_idx; vi < v1_idx; ++vi) {
        __m256 v = _mm256_loadu_ps(X + vi * 8);
        lsum += (double)hsum256_ps(v);
        lsq += (double)hsum256_ps(_mm256_mul_ps(v, v));
    }
    shared_sum[tid] = lsum;
    shared_sq[tid] = lsq;
    bar.wait();

    double tsum = 0.0, tsq = 0.0;
    for (int t = 0; t < n_threads; ++t) { tsum += shared_sum[t]; tsq += shared_sq[t]; }
    double mean_d = tsum / (double)N_elem;
    double var_d = std::max(0.0, tsq / (double)N_elem - mean_d * mean_d);
    const __m256 v_mean = _mm256_set1_ps((float)mean_d);
    const __m256 v_rstd = _mm256_set1_ps((float)(1.0 / std::sqrt(var_d + (double)op.x_scale)));

    for (int vi = v0_idx; vi < v1_idx; ++vi) {
        __m256 x = _mm256_loadu_ps(X + vi * 8);
        _mm256_storeu_ps(Z + vi * 8, _mm256_mul_ps(_mm256_sub_ps(x, v_mean), v_rstd));
    }
    bar.wait();

    if (kv_s > 1 && Z_pool != nullptr) {
        const int Hk = (H + kv_s - 1) / kv_s, Wk = (W + kv_s - 1) / kv_s;
        int ky0, ky1;
        split_range(Hk, tid, n_threads, ky0, ky1);
        for (int ky = ky0; ky < ky1; ++ky) {
            const int dy_lim = std::min(kv_s, H - ky * kv_s);
            for (int kx = 0; kx < Wk; ++kx) {
                const int dx_lim = std::min(kv_s, W - kx * kv_s);
                const __m256 v_inv_area = _mm256_set1_ps(1.0f / (float)(dy_lim * dx_lim));
                float* pf = Z_pool + (ky * Wk + kx) * C;
                for (int c = 0; c < C; c += 16) {
                    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
                    for (int dy = 0; dy < dy_lim; ++dy) {
                        const float* r_ptr = Z + ((ky * kv_s + dy) * W + kx * kv_s) * C + c;
                        for (int dx = 0; dx < dx_lim; ++dx) {
                            s0 = _mm256_add_ps(s0, _mm256_loadu_ps(r_ptr + dx * C + 0));
                            s1 = _mm256_add_ps(s1, _mm256_loadu_ps(r_ptr + dx * C + 8));
                        }
                    }
                    _mm256_storeu_ps(pf + c + 0, _mm256_mul_ps(s0, v_inv_area));
                    _mm256_storeu_ps(pf + c + 8, _mm256_mul_ps(s1, v_inv_area));
                }
            }
        }
        bar.wait();
    }
}

static inline void rope_softmax_and_val(
    float* scores, int HkWk, const float* vh_buf, float* dst
) {
    float smax = -1.0e30f;
    int j = 0;
#if defined(__AVX512F__)
    __m512 vsmax_v = _mm512_set1_ps(smax);
    for (; j + 15 < HkWk; j += 16) vsmax_v = _mm512_max_ps(vsmax_v, _mm512_loadu_ps(scores + j));
    smax = _mm512_reduce_max_ps(vsmax_v);
    for (; j < HkWk; ++j) if (scores[j] > smax) smax = scores[j];

    float ssum = 0.0f;
    j = 0;
    const __m512 vsmax = _mm512_set1_ps(smax);
    __m512 vsum = _mm512_setzero_ps();
    for (; j + 15 < HkWk; j += 16) {
        __m512 ex = fast_exp_avx512(_mm512_sub_ps(_mm512_loadu_ps(scores + j), vsmax));
        _mm512_storeu_ps(scores + j, ex);
        vsum = _mm512_add_ps(vsum, ex);
    }
    ssum += _mm512_reduce_add_ps(vsum);
    for (; j < HkWk; ++j) {
        float ex = std::exp(scores[j] - smax);
        scores[j] = ex;
        ssum += ex;
    }
    const float inv_sum = 1.0f / ssum;
    __m512 o0 = _mm512_setzero_ps(), o1 = _mm512_setzero_ps();
    for (int jj = 0; jj < HkWk; ++jj) {
        __m512 w = _mm512_set1_ps(scores[jj] * inv_sum);
        const float* vj = vh_buf + jj * 32;
        o0 = _mm512_fmadd_ps(w, _mm512_loadu_ps(vj + 0), o0);
        o1 = _mm512_fmadd_ps(w, _mm512_loadu_ps(vj + 16), o1);
    }
    _mm512_storeu_ps(dst + 0,  o0);
    _mm512_storeu_ps(dst + 16, o1);
#elif defined(__aarch64__) || defined(_M_ARM64)
    float32x4_t vsmax_v = vdupq_n_f32(smax);
    for (; j + 3 < HkWk; j += 4) vsmax_v = vmaxq_f32(vsmax_v, vld1q_f32(scores + j));
    smax = vmaxvq_f32(vsmax_v);
    for (; j < HkWk; ++j) if (scores[j] > smax) smax = scores[j];

    float ssum = 0.0f;
    j = 0;
    const float32x4_t vsmax = vdupq_n_f32(smax);
    float32x4_t vsum = vdupq_n_f32(0.0f);
    for (; j + 3 < HkWk; j += 4) {
        float32x4_t ex = fast_exp_neon4(vsubq_f32(vld1q_f32(scores + j), vsmax));
        vst1q_f32(scores + j, ex);
        vsum = vaddq_f32(vsum, ex);
    }
    ssum += vaddvq_f32(vsum);
    for (; j < HkWk; ++j) {
        float ex = std::exp(scores[j] - smax);
        scores[j] = ex;
        ssum += ex;
    }
    const float inv_sum = 1.0f / ssum;
    float32x4_t o0 = vdupq_n_f32(0.0f), o1 = vdupq_n_f32(0.0f), o2 = vdupq_n_f32(0.0f), o3 = vdupq_n_f32(0.0f);
    float32x4_t o4 = vdupq_n_f32(0.0f), o5 = vdupq_n_f32(0.0f), o6 = vdupq_n_f32(0.0f), o7 = vdupq_n_f32(0.0f);
    for (int jj = 0; jj < HkWk; ++jj) {
        float32x4_t w = vdupq_n_f32(scores[jj] * inv_sum);
        const float* vj = vh_buf + jj * 32;
        o0 = vfmaq_f32(o0, w, vld1q_f32(vj + 0));   o1 = vfmaq_f32(o1, w, vld1q_f32(vj + 4));
        o2 = vfmaq_f32(o2, w, vld1q_f32(vj + 8));   o3 = vfmaq_f32(o3, w, vld1q_f32(vj + 12));
        o4 = vfmaq_f32(o4, w, vld1q_f32(vj + 16));  o5 = vfmaq_f32(o5, w, vld1q_f32(vj + 20));
        o6 = vfmaq_f32(o6, w, vld1q_f32(vj + 24));  o7 = vfmaq_f32(o7, w, vld1q_f32(vj + 28));
    }
    vst1q_f32(dst + 0,  o0); vst1q_f32(dst + 4,  o1); vst1q_f32(dst + 8,  o2); vst1q_f32(dst + 12, o3);
    vst1q_f32(dst + 16, o4); vst1q_f32(dst + 20, o5); vst1q_f32(dst + 24, o6); vst1q_f32(dst + 28, o7);
#else
    __m256 vsmax_v = _mm256_set1_ps(smax);
    for (; j + 7 < HkWk; j += 8) vsmax_v = _mm256_max_ps(vsmax_v, _mm256_loadu_ps(scores + j));
    smax = hmax256_ps(vsmax_v);
    for (; j < HkWk; ++j) if (scores[j] > smax) smax = scores[j];

    float ssum = 0.0f;
    j = 0;
    const __m256 vsmax = _mm256_set1_ps(smax);
    __m256 vsum = _mm256_setzero_ps();
    for (; j + 7 < HkWk; j += 8) {
        __m256 ex = fast_exp_avx2(_mm256_sub_ps(_mm256_loadu_ps(scores + j), vsmax));
        _mm256_storeu_ps(scores + j, ex);
        vsum = _mm256_add_ps(vsum, ex);
    }
    ssum += hsum256_ps(vsum);
    for (; j < HkWk; ++j) {
        float ex = std::exp(scores[j] - smax);
        scores[j] = ex;
        ssum += ex;
    }
    const float inv_sum = 1.0f / ssum;
    __m256 o0 = _mm256_setzero_ps(), o1 = _mm256_setzero_ps();
    __m256 o2 = _mm256_setzero_ps(), o3 = _mm256_setzero_ps();
    for (int jj = 0; jj < HkWk; ++jj) {
        __m256 w = _mm256_set1_ps(scores[jj] * inv_sum);
        const float* vj = vh_buf + jj * 32;
        o0 = _mm256_fmadd_ps(w, _mm256_loadu_ps(vj + 0), o0);
        o1 = _mm256_fmadd_ps(w, _mm256_loadu_ps(vj + 8), o1);
        o2 = _mm256_fmadd_ps(w, _mm256_loadu_ps(vj + 16), o2);
        o3 = _mm256_fmadd_ps(w, _mm256_loadu_ps(vj + 24), o3);
    }
    _mm256_storeu_ps(dst + 0,  o0);
    _mm256_storeu_ps(dst + 8,  o1);
    _mm256_storeu_ps(dst + 16, o2);
    _mm256_storeu_ps(dst + 24, o3);
#endif
}

static inline void rope_rotate_q32(
    const float* qp, const float* cq, const float* sq, float* rq
) {
    __m256 q0 = _mm256_loadu_ps(qp + 0),  q1 = _mm256_loadu_ps(qp + 8);
    __m256 q2 = _mm256_loadu_ps(qp + 16), q3 = _mm256_loadu_ps(qp + 24);
    _mm256_storeu_ps(rq + 0,  _mm256_fmadd_ps(q0, _mm256_loadu_ps(cq + 0),  _mm256_mul_ps(q2, _mm256_loadu_ps(sq + 0))));
    _mm256_storeu_ps(rq + 8,  _mm256_fmadd_ps(q1, _mm256_loadu_ps(cq + 8),  _mm256_mul_ps(q3, _mm256_loadu_ps(sq + 8))));
    _mm256_storeu_ps(rq + 16, _mm256_fmadd_ps(q2, _mm256_loadu_ps(cq + 16), _mm256_mul_ps(q0, _mm256_loadu_ps(sq + 16))));
    _mm256_storeu_ps(rq + 24, _mm256_fmadd_ps(q3, _mm256_loadu_ps(cq + 24), _mm256_mul_ps(q1, _mm256_loadu_ps(sq + 24))));
}

static void exec_rope_attn_f32_omp(
    const OpDesc& op, const uint8_t* blob, uint8_t* arena,
    int tid, int nth, SpinBarrier& bar
) {
    const int HW = op.H * op.W;
    const int HkWk = op.K_sz;
    const int D = op.C_in;
    const int n_heads = D >> 5;
    const float* Q_in = reinterpret_cast<const float*>(arena + op.src_off);
    const float* K_in = reinterpret_cast<const float*>(arena + op.res1_off);
    const float* V_in = reinterpret_cast<const float*>(arena + op.res2_off);
    float* Val_f32 = reinterpret_cast<float*>(arena + op.dst_off);

    const float* cos_q = reinterpret_cast<const float*>(blob + op.extra_w_off);
    const float* sin_q = cos_q + HW * 32;
    const float* cos_k = sin_q + HW * 32;
    const float* sin_k = cos_k + HkWk * 32;

#if defined(__AVX512F__)
    static constexpr int ROPE_VK = 16;
#elif defined(__aarch64__) || defined(_M_ARM64)
    static constexpr int ROPE_VK = 4;
#else
    static constexpr int ROPE_VK = 8;
#endif
    const int n_kblk = (HkWk + ROPE_VK - 1) / ROPE_VK;
    const int HkWk_pad = n_kblk * ROPE_VK;

    int q0_idx, q1_idx;
    split_range(n_heads * HW, tid, nth, q0_idx, q1_idx);
    int cur_h = -1;
    alignas(64) float kh_pack_stack[528 * 32];
    alignas(64) float vh_stack[512 * 32];
    alignas(64) float scores0_stack[528];
    alignas(64) float scores1_stack[528];
    // std::vector<float> need not have the stack buffers' 32/64-byte alignment.
    std::vector<float> kh_dyn, vh_dyn, scores0_dyn, scores1_dyn;
    float* kh_pack = kh_pack_stack;
    float* vh_buf = vh_stack;
    float* scores0 = scores0_stack;
    float* scores1 = scores1_stack;
    if (HkWk_pad > 528 || HkWk > 512) {
        kh_dyn.resize((size_t)HkWk_pad * 32);
        vh_dyn.resize((size_t)HkWk * 32);
        scores0_dyn.resize((size_t)HkWk_pad);
        scores1_dyn.resize((size_t)HkWk_pad);
        kh_pack = kh_dyn.data();
        vh_buf = vh_dyn.data();
        scores0 = scores0_dyn.data();
        scores1 = scores1_dyn.data();
    }

    int qi = q0_idx;
    while (qi < q1_idx) {
        const int h = qi / HW;
        const int i = qi - h * HW;
        if (h != cur_h) {
            cur_h = h;
            if (HkWk_pad > HkWk) {
                std::memset(kh_pack + (size_t)(n_kblk - 1) * 32 * ROPE_VK, 0, (size_t)(32 * ROPE_VK) * sizeof(float));
            }
            alignas(64) float rot_k[32];
            for (int j = 0; j < HkWk; ++j) {
                const float* kp = K_in + j * D + h * 32;
                const float* ck = cos_k + j * 32;
                const float* sk = sin_k + j * 32;
                __m256 k0 = _mm256_loadu_ps(kp + 0),  k1 = _mm256_loadu_ps(kp + 8);
                __m256 k2 = _mm256_loadu_ps(kp + 16), k3 = _mm256_loadu_ps(kp + 24);
                _mm256_storeu_ps(rot_k + 0,  _mm256_fmadd_ps(k0, _mm256_loadu_ps(ck + 0),  _mm256_mul_ps(k2, _mm256_loadu_ps(sk + 0))));
                _mm256_storeu_ps(rot_k + 8,  _mm256_fmadd_ps(k1, _mm256_loadu_ps(ck + 8),  _mm256_mul_ps(k3, _mm256_loadu_ps(sk + 8))));
                _mm256_storeu_ps(rot_k + 16, _mm256_fmadd_ps(k2, _mm256_loadu_ps(ck + 16), _mm256_mul_ps(k0, _mm256_loadu_ps(sk + 16))));
                _mm256_storeu_ps(rot_k + 24, _mm256_fmadd_ps(k3, _mm256_loadu_ps(ck + 24), _mm256_mul_ps(k1, _mm256_loadu_ps(sk + 24))));
                float* kd = kh_pack + (size_t)(j / ROPE_VK) * 32 * ROPE_VK + (j % ROPE_VK);
                for (int d = 0; d < 32; ++d) kd[d * ROPE_VK] = rot_k[d];

                const float* vp = V_in + j * D + h * 32;
                _mm256_storeu_ps(vh_buf + j * 32 + 0,  _mm256_loadu_ps(vp + 0));
                _mm256_storeu_ps(vh_buf + j * 32 + 8,  _mm256_loadu_ps(vp + 8));
                _mm256_storeu_ps(vh_buf + j * 32 + 16, _mm256_loadu_ps(vp + 16));
                _mm256_storeu_ps(vh_buf + j * 32 + 24, _mm256_loadu_ps(vp + 24));
            }
        }

        const bool has_pair = (qi + 1 < q1_idx) && ((qi + 1) / HW == h);
        alignas(64) float rq0[32], rq1[32];
        rope_rotate_q32(Q_in + i * D + h * 32, cos_q + i * 32, sin_q + i * 32, rq0);

        if (has_pair) {
            const int i1 = i + 1;
            rope_rotate_q32(Q_in + i1 * D + h * 32, cos_q + i1 * 32, sin_q + i1 * 32, rq1);
            for (int jb = 0; jb < n_kblk; ++jb) {
                const float* kp = kh_pack + (size_t)jb * 32 * ROPE_VK;
#if defined(__AVX512F__)
                __m512 s0 = _mm512_setzero_ps(), s1 = _mm512_setzero_ps();
                for (int d = 0; d < 32; ++d) {
                    __m512 kv = _mm512_loadu_ps(kp + d * 16);
                    s0 = _mm512_fmadd_ps(_mm512_set1_ps(rq0[d]), kv, s0);
                    s1 = _mm512_fmadd_ps(_mm512_set1_ps(rq1[d]), kv, s1);
                }
                _mm512_storeu_ps(scores0 + jb * 16, s0);
                _mm512_storeu_ps(scores1 + jb * 16, s1);
#elif defined(__aarch64__) || defined(_M_ARM64)
                float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
                for (int d = 0; d < 32; d += 4) {
                    float32x4_t qv0 = vld1q_f32(rq0 + d), qv1 = vld1q_f32(rq1 + d);
                    #define ROPE_NEON2(L) { \
                        float32x4_t kv = vld1q_f32(kp + (d + (L)) * 4); \
                        s0 = vfmaq_laneq_f32(s0, kv, qv0, L); \
                        s1 = vfmaq_laneq_f32(s1, kv, qv1, L); }
                    ROPE_NEON2(0); ROPE_NEON2(1); ROPE_NEON2(2); ROPE_NEON2(3);
                    #undef ROPE_NEON2
                }
                vst1q_f32(scores0 + jb * 4, s0);
                vst1q_f32(scores1 + jb * 4, s1);
#else
                __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
                for (int d = 0; d < 32; ++d) {
                    __m256 kv = _mm256_loadu_ps(kp + d * 8);
                    s0 = _mm256_fmadd_ps(_mm256_broadcast_ss(rq0 + d), kv, s0);
                    s1 = _mm256_fmadd_ps(_mm256_broadcast_ss(rq1 + d), kv, s1);
                }
                _mm256_storeu_ps(scores0 + jb * 8, s0);
                _mm256_storeu_ps(scores1 + jb * 8, s1);
#endif
            }
            rope_softmax_and_val(scores0, HkWk, vh_buf, Val_f32 + i * D + h * 32);
            rope_softmax_and_val(scores1, HkWk, vh_buf, Val_f32 + i1 * D + h * 32);
            qi += 2;
        } else {
            for (int jb = 0; jb < n_kblk; ++jb) {
                const float* kp = kh_pack + (size_t)jb * 32 * ROPE_VK;
#if defined(__AVX512F__)
                __m512 s0 = _mm512_setzero_ps();
                for (int d = 0; d < 32; ++d) {
                    s0 = _mm512_fmadd_ps(_mm512_set1_ps(rq0[d]), _mm512_loadu_ps(kp + d * 16), s0);
                }
                _mm512_storeu_ps(scores0 + jb * 16, s0);
#elif defined(__aarch64__) || defined(_M_ARM64)
                float32x4_t s0 = vdupq_n_f32(0.0f);
                for (int d = 0; d < 32; d += 4) {
                    float32x4_t qv0 = vld1q_f32(rq0 + d);
                    #define ROPE_NEON1(L) s0 = vfmaq_laneq_f32(s0, vld1q_f32(kp + (d + (L)) * 4), qv0, L);
                    ROPE_NEON1(0); ROPE_NEON1(1); ROPE_NEON1(2); ROPE_NEON1(3);
                    #undef ROPE_NEON1
                }
                vst1q_f32(scores0 + jb * 4, s0);
#else
                __m256 s0 = _mm256_setzero_ps();
                for (int d = 0; d < 32; ++d) {
                    s0 = _mm256_fmadd_ps(_mm256_broadcast_ss(rq0 + d), _mm256_loadu_ps(kp + d * 8), s0);
                }
                _mm256_storeu_ps(scores0 + jb * 8, s0);
#endif
            }
            rope_softmax_and_val(scores0, HkWk, vh_buf, Val_f32 + i * D + h * 32);
            qi += 1;
        }
    }
    bar.wait();
}

static void exec_add_up2x_f32_omp(
    const OpDesc& op, uint8_t* arena,
    int tid, int nth, SpinBarrier& bar
) {
    const int H = op.H, W = op.W, C = op.C_out;
    const int W_lo = W >> 1;
    const float* A = reinterpret_cast<const float*>(arena + op.src_off);
    const float* B = reinterpret_cast<const float*>(arena + op.up2x_off);
    float* Y = reinterpret_cast<float*>(arena + op.dst_off);

    int y0, y1;
    split_range(H, tid, nth, y0, y1);
    for (int y = y0; y < y1; ++y) {
        const float* brow_base = B + (y >> 1) * W_lo * C;
        const float* arow = A + y * W * C;
        float* yrow = Y + y * W * C;
        int x = 0;
        for (; x + 1 < W; x += 2) {
            const float* ap0 = arow + x * C;
            const float* ap1 = ap0 + C;
            const float* bp = brow_base + (x >> 1) * C;
            float* yp0 = yrow + x * C;
            float* yp1 = yp0 + C;
            int c = 0;
#if defined(__AVX512F__)
            for (; c + 16 <= C; c += 16) {
                __m512 b0 = _mm512_loadu_ps(bp + c);
                _mm512_storeu_ps(yp0 + c, _mm512_add_ps(_mm512_loadu_ps(ap0 + c), b0));
                _mm512_storeu_ps(yp1 + c, _mm512_add_ps(_mm512_loadu_ps(ap1 + c), b0));
            }
            for (; c + 8 <= C; c += 8) {
                __m256 b0 = _mm256_loadu_ps(bp + c);
                _mm256_storeu_ps(yp0 + c, _mm256_add_ps(_mm256_loadu_ps(ap0 + c), b0));
                _mm256_storeu_ps(yp1 + c, _mm256_add_ps(_mm256_loadu_ps(ap1 + c), b0));
            }
#elif defined(__aarch64__) || defined(_M_ARM64)
            for (; c + 8 <= C; c += 8) {
                float32x4_t b0 = vld1q_f32(bp + c + 0);
                float32x4_t b1 = vld1q_f32(bp + c + 4);
                vst1q_f32(yp0 + c + 0, vaddq_f32(vld1q_f32(ap0 + c + 0), b0));
                vst1q_f32(yp0 + c + 4, vaddq_f32(vld1q_f32(ap0 + c + 4), b1));
                vst1q_f32(yp1 + c + 0, vaddq_f32(vld1q_f32(ap1 + c + 0), b0));
                vst1q_f32(yp1 + c + 4, vaddq_f32(vld1q_f32(ap1 + c + 4), b1));
            }
            for (; c + 4 <= C; c += 4) {
                float32x4_t b0 = vld1q_f32(bp + c);
                vst1q_f32(yp0 + c, vaddq_f32(vld1q_f32(ap0 + c), b0));
                vst1q_f32(yp1 + c, vaddq_f32(vld1q_f32(ap1 + c), b0));
            }
#else
            for (; c + 16 <= C; c += 16) {
                __m256 b0 = _mm256_loadu_ps(bp + c + 0);
                __m256 b1 = _mm256_loadu_ps(bp + c + 8);
                _mm256_storeu_ps(yp0 + c + 0, _mm256_add_ps(_mm256_loadu_ps(ap0 + c + 0), b0));
                _mm256_storeu_ps(yp0 + c + 8, _mm256_add_ps(_mm256_loadu_ps(ap0 + c + 8), b1));
                _mm256_storeu_ps(yp1 + c + 0, _mm256_add_ps(_mm256_loadu_ps(ap1 + c + 0), b0));
                _mm256_storeu_ps(yp1 + c + 8, _mm256_add_ps(_mm256_loadu_ps(ap1 + c + 8), b1));
            }
            for (; c + 8 <= C; c += 8) {
                __m256 b0 = _mm256_loadu_ps(bp + c);
                _mm256_storeu_ps(yp0 + c, _mm256_add_ps(_mm256_loadu_ps(ap0 + c), b0));
                _mm256_storeu_ps(yp1 + c, _mm256_add_ps(_mm256_loadu_ps(ap1 + c), b0));
            }
#endif
            for (; c < C; ++c) {
                const float bv = bp[c];
                yp0[c] = ap0[c] + bv;
                yp1[c] = ap1[c] + bv;
            }
        }
        for (; x < W; ++x) {
            const float* ap = arow + x * C;
            const float* bp = brow_base + (x >> 1) * C;
            float* yp = yrow + x * C;
            for (int c = 0; c < C; ++c) {
                yp[c] = ap[c] + bp[c];
            }
        }
    }
    bar.wait();
}

// ============================================================================
// PART 1C: CROSS-ARCH DYNAMIC W8A8 INT8 (0 CALIBRATION, BIT-EXACT ZP) KERNELS
// ============================================================================

#if defined(__x86_64__) || defined(_M_X64) || defined(__amd64__)
using DynQ_t = uint8_t;
static constexpr uint8_t DYN_Q_PAD = 128;
#else
using DynQ_t = int8_t;
static constexpr int8_t DYN_Q_PAD = 0;
#endif

static inline float dyn_absmax_f32(const float* p, int K) {
    int k = 0;
#if defined(__AVX512F__) && defined(__AVX512BW__)
    const __m512i amask = _mm512_set1_epi32(0x7FFFFFFF);
    __m512 am = _mm512_setzero_ps();
    for (; k + 15 < K; k += 16) {
        __m512 v = _mm512_loadu_ps(p + k);
        am = _mm512_max_ps(am, _mm512_castsi512_ps(_mm512_and_epi32(_mm512_castps_si512(v), amask)));
    }
    float vmax = _mm512_reduce_max_ps(am);
#elif defined(__aarch64__) || defined(_M_ARM64)
    float32x4_t am0 = vdupq_n_f32(0.0f), am1 = vdupq_n_f32(0.0f);
    for (; k + 7 < K; k += 8) {
        am0 = vmaxq_f32(am0, vabsq_f32(vld1q_f32(p + k + 0)));
        am1 = vmaxq_f32(am1, vabsq_f32(vld1q_f32(p + k + 4)));
    }
    for (; k + 3 < K; k += 4) am0 = vmaxq_f32(am0, vabsq_f32(vld1q_f32(p + k)));
    float vmax = vmaxvq_f32(vmaxq_f32(am0, am1));
#else
    const __m256 amask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    __m256 am = _mm256_setzero_ps();
    for (; k + 7 < K; k += 8) {
        am = _mm256_max_ps(am, _mm256_and_ps(_mm256_loadu_ps(p + k), amask));
    }
    float vmax = hmax256_ps(am);
#endif
    for (; k < K; ++k) vmax = std::max(vmax, std::fabs(p[k]));
    return vmax;
}

static inline void dyn_quantize_f32(const float* p, int K, float inv_x, DynQ_t* dst) {
    int k = 0;
#if defined(__AVX512F__) && defined(__AVX512BW__)
    const __m512 vi = _mm512_set1_ps(inv_x);
    const __m512i v128 = _mm512_set1_epi32(128);
    const __m512i vz = _mm512_setzero_si512();
    const __m512i v255 = _mm512_set1_epi32(255);
    for (; k + 15 < K; k += 16) {
        __m512i q = _mm512_add_epi32(_mm512_cvtps_epi32(_mm512_mul_ps(_mm512_loadu_ps(p + k), vi)), v128);
        q = _mm512_max_epi32(vz, _mm512_min_epi32(v255, q));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + k), _mm512_cvtusepi32_epi8(q));
    }
    for (; k < K; ++k) {
        int32_t q = (int32_t)std::nearbyintf(p[k] * inv_x) + 128;
        dst[k] = (uint8_t)(q < 0 ? 0 : (q > 255 ? 255 : q));
    }
#elif defined(__aarch64__) || defined(_M_ARM64)
    const float32x4_t vi = vdupq_n_f32(inv_x);
    for (; k + 15 < K; k += 16) {
        int32x4_t q0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(p + k + 0),  vi));
        int32x4_t q1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(p + k + 4),  vi));
        int32x4_t q2 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(p + k + 8),  vi));
        int32x4_t q3 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(p + k + 12), vi));
        int16x8_t h0 = vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1));
        int16x8_t h1 = vcombine_s16(vqmovn_s32(q2), vqmovn_s32(q3));
        vst1q_s8(dst + k, vcombine_s8(vqmovn_s16(h0), vqmovn_s16(h1)));
    }
    for (; k < K; ++k) {
        int32_t q = (int32_t)std::nearbyintf(p[k] * inv_x);
        dst[k] = (int8_t)(q < -127 ? -127 : (q > 127 ? 127 : q));
    }
#else
    const __m256 vi = _mm256_set1_ps(inv_x);
    const __m256i v128 = _mm256_set1_epi32(128);
    for (; k + 15 < K; k += 16) {
        __m256i i0 = _mm256_add_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(p + k + 0), vi)), v128);
        __m256i i1 = _mm256_add_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(p + k + 8), vi)), v128);
        __m256i p16 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i0, i1), 0xD8);
        __m128i p8 = _mm_packus_epi16(_mm256_castsi256_si128(p16), _mm256_extracti128_si256(p16, 1));
        _mm_storeu_si128((__m128i*)(dst + k), p8);
    }
    for (; k < K; ++k) {
        int32_t q = (int32_t)std::nearbyintf(p[k] * inv_x) + 128;
        dst[k] = (uint8_t)(q < 0 ? 0 : (q > 255 ? 255 : q));
    }
#endif
}

static inline void quantize_rows_dyn_i8(
    const float* X1, int xs1, int K1,
    const float* X2, int xs2, int K2,
    int s_len, int k_pad,
    DynQ_t* q_buf, float* row_sc
) {
    const int K_tot = K1 + K2;
    for (int r = 0; r < s_len; ++r) {
        const float* p1 = X1 + (size_t)r * xs1;
        const float* p2 = X2 ? (X2 + (size_t)r * xs2) : nullptr;
        float vmax = dyn_absmax_f32(p1, K1);
        if (p2) vmax = std::max(vmax, dyn_absmax_f32(p2, K2));
        const bool nz = (vmax > 1.0e-10f);
        row_sc[r] = nz ? (vmax * (1.0f / 127.0f)) : 1.0f;
        const float inv_x = nz ? (127.0f / vmax) : 0.0f;
        DynQ_t* q_dst = q_buf + (size_t)r * k_pad;
        dyn_quantize_f32(p1, K1, inv_x, q_dst);
        if (p2) dyn_quantize_f32(p2, K2, inv_x, q_dst + K1);
        for (int k = K_tot; k < k_pad; ++k) q_dst[k] = DYN_Q_PAD;
    }
}

static inline void run_dyn_i8_strip(
    const DynQ_t* q_buf, int k_pad, const float* row_sc,
    const OpDesc& op, uint8_t* arena, const uint8_t* blob, float* Y,
    int m_start, int s_len, float* strip_rmax
) {
    const int N = op.C_out;
    const int n_blocks = N / 16;
    const int k4 = k_pad / 4;
    const int8_t* W_packed = reinterpret_cast<const int8_t*>(blob + op.w_off);
    const float* w_sc = reinterpret_cast<const float*>(blob + op.sc_off);
    const int32_t* w_zp = reinterpret_cast<const int32_t*>(w_sc + N);
    const float* bias = (op.bi_off >= 0) ? reinterpret_cast<const float*>(blob + op.bi_off) : nullptr;

#if defined(__AVX512F__) && defined(__AVX512BW__)
    int nb = 0;
    for (; nb + 1 < n_blocks; nb += 2) {
        const __m512 wsc0 = _mm512_loadu_ps(w_sc + nb * 16 + 0);
        const __m512 wsc1 = _mm512_loadu_ps(w_sc + nb * 16 + 16);
        const __m512i wzp0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(w_zp + nb * 16 + 0));
        const __m512i wzp1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(w_zp + nb * 16 + 16));
        const __m512 bi0 = bias ? _mm512_loadu_ps(bias + nb * 16 + 0)  : _mm512_setzero_ps();
        const __m512 bi1 = bias ? _mm512_loadu_ps(bias + nb * 16 + 16) : _mm512_setzero_ps();
        const int8_t* wp0 = W_packed + (size_t)nb * k4 * 64;
        const int8_t* wp1 = W_packed + (size_t)(nb + 1) * k4 * 64;
        int r = 0;
        for (; r + 11 < s_len; r += 12) {
            __m512i a00 = _mm512_setzero_si512(), a01 = _mm512_setzero_si512();
            __m512i a10 = _mm512_setzero_si512(), a11 = _mm512_setzero_si512();
            __m512i a20 = _mm512_setzero_si512(), a21 = _mm512_setzero_si512();
            __m512i a30 = _mm512_setzero_si512(), a31 = _mm512_setzero_si512();
            __m512i a40 = _mm512_setzero_si512(), a41 = _mm512_setzero_si512();
            __m512i a50 = _mm512_setzero_si512(), a51 = _mm512_setzero_si512();
            __m512i a60 = _mm512_setzero_si512(), a61 = _mm512_setzero_si512();
            __m512i a70 = _mm512_setzero_si512(), a71 = _mm512_setzero_si512();
            __m512i a80 = _mm512_setzero_si512(), a81 = _mm512_setzero_si512();
            __m512i a90 = _mm512_setzero_si512(), a91 = _mm512_setzero_si512();
            __m512i aa0 = _mm512_setzero_si512(), aa1 = _mm512_setzero_si512();
            __m512i ab0 = _mm512_setzero_si512(), ab1 = _mm512_setzero_si512();
            const uint8_t* r0 = q_buf + (size_t)(r + 0)  * k_pad; const uint8_t* r1 = q_buf + (size_t)(r + 1)  * k_pad;
            const uint8_t* r2 = q_buf + (size_t)(r + 2)  * k_pad; const uint8_t* r3 = q_buf + (size_t)(r + 3)  * k_pad;
            const uint8_t* r4 = q_buf + (size_t)(r + 4)  * k_pad; const uint8_t* r5 = q_buf + (size_t)(r + 5)  * k_pad;
            const uint8_t* r6 = q_buf + (size_t)(r + 6)  * k_pad; const uint8_t* r7 = q_buf + (size_t)(r + 7)  * k_pad;
            const uint8_t* r8 = q_buf + (size_t)(r + 8)  * k_pad; const uint8_t* r9 = q_buf + (size_t)(r + 9)  * k_pad;
            const uint8_t* ra = q_buf + (size_t)(r + 10) * k_pad; const uint8_t* rb = q_buf + (size_t)(r + 11) * k_pad;
            for (int k = 0; k < k4; ++k) {
                const __m512i w0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(wp0 + (size_t)k * 64));
                const __m512i w1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(wp1 + (size_t)k * 64));
                int32_t x_dw; __m512i vx;
                #define DYN512_ROW(RP, A0, A1) { \
                    std::memcpy(&x_dw, (RP) + k * 4, 4); vx = _mm512_set1_epi32(x_dw); \
                    A0 = _mm512_dpbusd_epi32(A0, vx, w0); A1 = _mm512_dpbusd_epi32(A1, vx, w1); }
                DYN512_ROW(r0, a00, a01); DYN512_ROW(r1, a10, a11);
                DYN512_ROW(r2, a20, a21); DYN512_ROW(r3, a30, a31);
                DYN512_ROW(r4, a40, a41); DYN512_ROW(r5, a50, a51);
                DYN512_ROW(r6, a60, a61); DYN512_ROW(r7, a70, a71);
                DYN512_ROW(r8, a80, a81); DYN512_ROW(r9, a90, a91);
                DYN512_ROW(ra, aa0, aa1); DYN512_ROW(rb, ab0, ab1);
                #undef DYN512_ROW
            }
            float* rm = strip_rmax + r;
            const int mb = m_start + r;
            #define DYN512_FIN(IDX, A0, A1) { \
                const __m512 vrs = _mm512_set1_ps(row_sc[r + (IDX)]); \
                __m512 f0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_add_epi32(A0, wzp0)), _mm512_mul_ps(vrs, wsc0), bi0); \
                __m512 f1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_add_epi32(A1, wzp1)), _mm512_mul_ps(vrs, wsc1), bi1); \
                finish_fp32_row16_avx512(mb + (IDX), nb,     op.W, N, op.y_stride, f0, op, arena, blob, Y, rm[IDX]); \
                finish_fp32_row16_avx512(mb + (IDX), nb + 1, op.W, N, op.y_stride, f1, op, arena, blob, Y, rm[IDX]); }
            DYN512_FIN(0,  a00, a01); DYN512_FIN(1,  a10, a11);
            DYN512_FIN(2,  a20, a21); DYN512_FIN(3,  a30, a31);
            DYN512_FIN(4,  a40, a41); DYN512_FIN(5,  a50, a51);
            DYN512_FIN(6,  a60, a61); DYN512_FIN(7,  a70, a71);
            DYN512_FIN(8,  a80, a81); DYN512_FIN(9,  a90, a91);
            DYN512_FIN(10, aa0, aa1); DYN512_FIN(11, ab0, ab1);
            #undef DYN512_FIN
        }
        for (; r < s_len; ++r) {
            __m512i a0 = _mm512_setzero_si512(), a1 = _mm512_setzero_si512();
            const uint8_t* rx = q_buf + (size_t)r * k_pad;
            for (int k = 0; k < k4; ++k) {
                int32_t x_dw; std::memcpy(&x_dw, rx + k * 4, 4);
                __m512i vx = _mm512_set1_epi32(x_dw);
                a0 = _mm512_dpbusd_epi32(a0, vx, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(wp0 + (size_t)k * 64)));
                a1 = _mm512_dpbusd_epi32(a1, vx, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(wp1 + (size_t)k * 64)));
            }
            const __m512 vrs = _mm512_set1_ps(row_sc[r]);
            __m512 f0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_add_epi32(a0, wzp0)), _mm512_mul_ps(vrs, wsc0), bi0);
            __m512 f1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_add_epi32(a1, wzp1)), _mm512_mul_ps(vrs, wsc1), bi1);
            finish_fp32_row16_avx512(m_start + r, nb,     op.W, N, op.y_stride, f0, op, arena, blob, Y, strip_rmax[r]);
            finish_fp32_row16_avx512(m_start + r, nb + 1, op.W, N, op.y_stride, f1, op, arena, blob, Y, strip_rmax[r]);
        }
    }
    if (nb < n_blocks) {
        const __m512 wsc0 = _mm512_loadu_ps(w_sc + nb * 16);
        const __m512i wzp0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(w_zp + nb * 16));
        const __m512 bi0 = bias ? _mm512_loadu_ps(bias + nb * 16) : _mm512_setzero_ps();
        const int8_t* wp0 = W_packed + (size_t)nb * k4 * 64;
        for (int r = 0; r < s_len; ++r) {
            __m512i a0 = _mm512_setzero_si512();
            const uint8_t* rx = q_buf + (size_t)r * k_pad;
            for (int k = 0; k < k4; ++k) {
                int32_t x_dw; std::memcpy(&x_dw, rx + k * 4, 4);
                a0 = _mm512_dpbusd_epi32(a0, _mm512_set1_epi32(x_dw), _mm512_loadu_si512(reinterpret_cast<const __m512i*>(wp0 + (size_t)k * 64)));
            }
            const __m512 vrs = _mm512_set1_ps(row_sc[r]);
            __m512 f0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_add_epi32(a0, wzp0)), _mm512_mul_ps(vrs, wsc0), bi0);
            finish_fp32_row16_avx512(m_start + r, nb, op.W, N, op.y_stride, f0, op, arena, blob, Y, strip_rmax[r]);
        }
    }
#elif defined(__aarch64__) || defined(_M_ARM64)
    for (int nb = 0; nb < n_blocks; ++nb) {
        const float32x4_t wsc0 = vld1q_f32(w_sc + nb * 16 + 0),  wsc1 = vld1q_f32(w_sc + nb * 16 + 4);
        const float32x4_t wsc2 = vld1q_f32(w_sc + nb * 16 + 8),  wsc3 = vld1q_f32(w_sc + nb * 16 + 12);
        const float32x4_t bi0 = bias ? vld1q_f32(bias + nb * 16 + 0)  : vdupq_n_f32(0.0f);
        const float32x4_t bi1 = bias ? vld1q_f32(bias + nb * 16 + 4)  : vdupq_n_f32(0.0f);
        const float32x4_t bi2 = bias ? vld1q_f32(bias + nb * 16 + 8)  : vdupq_n_f32(0.0f);
        const float32x4_t bi3 = bias ? vld1q_f32(bias + nb * 16 + 12) : vdupq_n_f32(0.0f);
        const int8_t* wp = W_packed + (size_t)nb * k4 * 64;
        int r = 0;
        for (; r + 3 < s_len; r += 4) {
            int32x4_t a00 = vdupq_n_s32(0), a01 = vdupq_n_s32(0), a02 = vdupq_n_s32(0), a03 = vdupq_n_s32(0);
            int32x4_t a10 = vdupq_n_s32(0), a11 = vdupq_n_s32(0), a12 = vdupq_n_s32(0), a13 = vdupq_n_s32(0);
            int32x4_t a20 = vdupq_n_s32(0), a21 = vdupq_n_s32(0), a22 = vdupq_n_s32(0), a23 = vdupq_n_s32(0);
            int32x4_t a30 = vdupq_n_s32(0), a31 = vdupq_n_s32(0), a32 = vdupq_n_s32(0), a33 = vdupq_n_s32(0);
            const int8_t* r0 = q_buf + (size_t)(r + 0) * k_pad;
            const int8_t* r1 = q_buf + (size_t)(r + 1) * k_pad;
            const int8_t* r2 = q_buf + (size_t)(r + 2) * k_pad;
            const int8_t* r3 = q_buf + (size_t)(r + 3) * k_pad;
            int k = 0;
            for (; k + 3 < k4; k += 4) {
                const int8x16_t xv0 = vld1q_s8(r0 + k * 4);
                const int8x16_t xv1 = vld1q_s8(r1 + k * 4);
                const int8x16_t xv2 = vld1q_s8(r2 + k * 4);
                const int8x16_t xv3 = vld1q_s8(r3 + k * 4);
                #define NEON_DYN_STEP(KL) { \
                    const int8_t* wpk = wp + (size_t)(k + (KL)) * 64; \
                    int8x16_t w0 = vld1q_s8(wpk + 0), w1 = vld1q_s8(wpk + 16), w2 = vld1q_s8(wpk + 32), w3 = vld1q_s8(wpk + 48); \
                    a00 = sparrow_vdotq_laneq_s32<KL>(a00, w0, xv0); a01 = sparrow_vdotq_laneq_s32<KL>(a01, w1, xv0); \
                    a02 = sparrow_vdotq_laneq_s32<KL>(a02, w2, xv0); a03 = sparrow_vdotq_laneq_s32<KL>(a03, w3, xv0); \
                    a10 = sparrow_vdotq_laneq_s32<KL>(a10, w0, xv1); a11 = sparrow_vdotq_laneq_s32<KL>(a11, w1, xv1); \
                    a12 = sparrow_vdotq_laneq_s32<KL>(a12, w2, xv1); a13 = sparrow_vdotq_laneq_s32<KL>(a13, w3, xv1); \
                    a20 = sparrow_vdotq_laneq_s32<KL>(a20, w0, xv2); a21 = sparrow_vdotq_laneq_s32<KL>(a21, w1, xv2); \
                    a22 = sparrow_vdotq_laneq_s32<KL>(a22, w2, xv2); a23 = sparrow_vdotq_laneq_s32<KL>(a23, w3, xv2); \
                    a30 = sparrow_vdotq_laneq_s32<KL>(a30, w0, xv3); a31 = sparrow_vdotq_laneq_s32<KL>(a31, w1, xv3); \
                    a32 = sparrow_vdotq_laneq_s32<KL>(a32, w2, xv3); a33 = sparrow_vdotq_laneq_s32<KL>(a33, w3, xv3); }
                NEON_DYN_STEP(0); NEON_DYN_STEP(1); NEON_DYN_STEP(2); NEON_DYN_STEP(3);
                #undef NEON_DYN_STEP
            }
            for (; k < k4; ++k) {
                const int8_t* wpk = wp + (size_t)k * 64;
                int8x16_t w0 = vld1q_s8(wpk + 0), w1 = vld1q_s8(wpk + 16), w2 = vld1q_s8(wpk + 32), w3 = vld1q_s8(wpk + 48);
                int32_t d0, d1, d2, d3;
                std::memcpy(&d0, r0 + k * 4, 4); std::memcpy(&d1, r1 + k * 4, 4);
                std::memcpy(&d2, r2 + k * 4, 4); std::memcpy(&d3, r3 + k * 4, 4);
                int8x16_t xv0 = vreinterpretq_s8_s32(vdupq_n_s32(d0)), xv1 = vreinterpretq_s8_s32(vdupq_n_s32(d1));
                int8x16_t xv2 = vreinterpretq_s8_s32(vdupq_n_s32(d2)), xv3 = vreinterpretq_s8_s32(vdupq_n_s32(d3));
                a00 = sparrow_vdotq_laneq_s32<0>(a00, w0, xv0); a01 = sparrow_vdotq_laneq_s32<0>(a01, w1, xv0);
                a02 = sparrow_vdotq_laneq_s32<0>(a02, w2, xv0); a03 = sparrow_vdotq_laneq_s32<0>(a03, w3, xv0);
                a10 = sparrow_vdotq_laneq_s32<0>(a10, w0, xv1); a11 = sparrow_vdotq_laneq_s32<0>(a11, w1, xv1);
                a12 = sparrow_vdotq_laneq_s32<0>(a12, w2, xv1); a13 = sparrow_vdotq_laneq_s32<0>(a13, w3, xv1);
                a20 = sparrow_vdotq_laneq_s32<0>(a20, w0, xv2); a21 = sparrow_vdotq_laneq_s32<0>(a21, w1, xv2);
                a22 = sparrow_vdotq_laneq_s32<0>(a22, w2, xv2); a23 = sparrow_vdotq_laneq_s32<0>(a23, w3, xv2);
                a30 = sparrow_vdotq_laneq_s32<0>(a30, w0, xv3); a31 = sparrow_vdotq_laneq_s32<0>(a31, w1, xv3);
                a32 = sparrow_vdotq_laneq_s32<0>(a32, w2, xv3); a33 = sparrow_vdotq_laneq_s32<0>(a33, w3, xv3);
            }
            #define NEON_DYN_FIN(IDX, A0, A1, A2, A3) { \
                const float32x4_t vrs = vdupq_n_f32(row_sc[r + (IDX)]); \
                float32x4_t f0 = vfmaq_f32(bi0, vcvtq_f32_s32(A0), vmulq_f32(wsc0, vrs)); \
                float32x4_t f1 = vfmaq_f32(bi1, vcvtq_f32_s32(A1), vmulq_f32(wsc1, vrs)); \
                float32x4_t f2 = vfmaq_f32(bi2, vcvtq_f32_s32(A2), vmulq_f32(wsc2, vrs)); \
                float32x4_t f3 = vfmaq_f32(bi3, vcvtq_f32_s32(A3), vmulq_f32(wsc3, vrs)); \
                finish_fp32_row16_neon(m_start + r + (IDX), nb, op.W, N, op.y_stride, f0, f1, f2, f3, op, arena, blob, Y, strip_rmax[r + (IDX)]); }
            NEON_DYN_FIN(0, a00, a01, a02, a03);
            NEON_DYN_FIN(1, a10, a11, a12, a13);
            NEON_DYN_FIN(2, a20, a21, a22, a23);
            NEON_DYN_FIN(3, a30, a31, a32, a33);
            #undef NEON_DYN_FIN
        }
        for (; r < s_len; ++r) {
            int32x4_t a0 = vdupq_n_s32(0), a1 = vdupq_n_s32(0), a2 = vdupq_n_s32(0), a3 = vdupq_n_s32(0);
            const int8_t* rx = q_buf + (size_t)r * k_pad;
            int k = 0;
            for (; k + 3 < k4; k += 4) {
                const int8x16_t xv = vld1q_s8(rx + k * 4);
                #define NEON_DYN1(KL) { \
                    const int8_t* wpk = wp + (size_t)(k + (KL)) * 64; \
                    a0 = sparrow_vdotq_laneq_s32<KL>(a0, vld1q_s8(wpk + 0),  xv); \
                    a1 = sparrow_vdotq_laneq_s32<KL>(a1, vld1q_s8(wpk + 16), xv); \
                    a2 = sparrow_vdotq_laneq_s32<KL>(a2, vld1q_s8(wpk + 32), xv); \
                    a3 = sparrow_vdotq_laneq_s32<KL>(a3, vld1q_s8(wpk + 48), xv); }
                NEON_DYN1(0); NEON_DYN1(1); NEON_DYN1(2); NEON_DYN1(3);
                #undef NEON_DYN1
            }
            for (; k < k4; ++k) {
                const int8_t* wpk = wp + (size_t)k * 64;
                int32_t d; std::memcpy(&d, rx + k * 4, 4);
                int8x16_t xv = vreinterpretq_s8_s32(vdupq_n_s32(d));
                a0 = sparrow_vdotq_laneq_s32<0>(a0, vld1q_s8(wpk + 0),  xv);
                a1 = sparrow_vdotq_laneq_s32<0>(a1, vld1q_s8(wpk + 16), xv);
                a2 = sparrow_vdotq_laneq_s32<0>(a2, vld1q_s8(wpk + 32), xv);
                a3 = sparrow_vdotq_laneq_s32<0>(a3, vld1q_s8(wpk + 48), xv);
            }
            const float32x4_t vrs = vdupq_n_f32(row_sc[r]);
            float32x4_t f0 = vfmaq_f32(bi0, vcvtq_f32_s32(a0), vmulq_f32(wsc0, vrs));
            float32x4_t f1 = vfmaq_f32(bi1, vcvtq_f32_s32(a1), vmulq_f32(wsc1, vrs));
            float32x4_t f2 = vfmaq_f32(bi2, vcvtq_f32_s32(a2), vmulq_f32(wsc2, vrs));
            float32x4_t f3 = vfmaq_f32(bi3, vcvtq_f32_s32(a3), vmulq_f32(wsc3, vrs));
            finish_fp32_row16_neon(m_start + r, nb, op.W, N, op.y_stride, f0, f1, f2, f3, op, arena, blob, Y, strip_rmax[r]);
        }
    }
#else
    for (int nb = 0; nb < n_blocks; ++nb) {
        const __m256 wsc0 = _mm256_loadu_ps(w_sc + nb * 16 + 0);
        const __m256 wsc1 = _mm256_loadu_ps(w_sc + nb * 16 + 8);
        const __m256i wzp0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w_zp + nb * 16 + 0));
        const __m256i wzp1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w_zp + nb * 16 + 8));
        const __m256 bi0 = bias ? _mm256_loadu_ps(bias + nb * 16 + 0) : _mm256_setzero_ps();
        const __m256 bi1 = bias ? _mm256_loadu_ps(bias + nb * 16 + 8) : _mm256_setzero_ps();
        const int8_t* wp = W_packed + (size_t)nb * k4 * 64;
        int r = 0;
        for (; r + 5 < s_len; r += 6) {
            __m256i a00 = _mm256_setzero_si256(), a01 = _mm256_setzero_si256();
            __m256i a10 = _mm256_setzero_si256(), a11 = _mm256_setzero_si256();
            __m256i a20 = _mm256_setzero_si256(), a21 = _mm256_setzero_si256();
            __m256i a30 = _mm256_setzero_si256(), a31 = _mm256_setzero_si256();
            __m256i a40 = _mm256_setzero_si256(), a41 = _mm256_setzero_si256();
            __m256i a50 = _mm256_setzero_si256(), a51 = _mm256_setzero_si256();
            const uint8_t* r0 = q_buf + (size_t)(r + 0) * k_pad; const uint8_t* r1 = q_buf + (size_t)(r + 1) * k_pad;
            const uint8_t* r2 = q_buf + (size_t)(r + 2) * k_pad; const uint8_t* r3 = q_buf + (size_t)(r + 3) * k_pad;
            const uint8_t* r4 = q_buf + (size_t)(r + 4) * k_pad; const uint8_t* r5 = q_buf + (size_t)(r + 5) * k_pad;
            for (int k = 0; k < k4; ++k) {
                const __m256i w0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wp + (size_t)k * 64));
                const __m256i w1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wp + (size_t)k * 64 + 32));
                int32_t x_dw; __m256i vx;
                #define DYN2_ROW(RP, A0, A1) { \
                    std::memcpy(&x_dw, (RP) + k * 4, 4); vx = _mm256_set1_epi32(x_dw); \
                    A0 = _mm256_dpbusd_epi32(A0, vx, w0); A1 = _mm256_dpbusd_epi32(A1, vx, w1); }
                DYN2_ROW(r0, a00, a01); DYN2_ROW(r1, a10, a11);
                DYN2_ROW(r2, a20, a21); DYN2_ROW(r3, a30, a31);
                DYN2_ROW(r4, a40, a41); DYN2_ROW(r5, a50, a51);
                #undef DYN2_ROW
            }
            float* rm = strip_rmax + r;
            const int mb = m_start + r;
            #define DYN2_FIN(IDX, A0, A1) { \
                const __m256 vrs = _mm256_set1_ps(row_sc[r + (IDX)]); \
                __m256 f0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_add_epi32(A0, wzp0)), _mm256_mul_ps(vrs, wsc0), bi0); \
                __m256 f1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_add_epi32(A1, wzp1)), _mm256_mul_ps(vrs, wsc1), bi1); \
                finish_fp32_row16_avx2(mb + (IDX), nb, op.W, N, op.y_stride, f0, f1, op, arena, blob, Y, rm[IDX]); }
            DYN2_FIN(0, a00, a01); DYN2_FIN(1, a10, a11);
            DYN2_FIN(2, a20, a21); DYN2_FIN(3, a30, a31);
            DYN2_FIN(4, a40, a41); DYN2_FIN(5, a50, a51);
            #undef DYN2_FIN
        }
        for (; r < s_len; ++r) {
            __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256();
            const uint8_t* rx = q_buf + (size_t)r * k_pad;
            for (int k = 0; k < k4; ++k) {
                int32_t x_dw; std::memcpy(&x_dw, rx + k * 4, 4);
                __m256i vx = _mm256_set1_epi32(x_dw);
                a0 = _mm256_dpbusd_epi32(a0, vx, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wp + (size_t)k * 64)));
                a1 = _mm256_dpbusd_epi32(a1, vx, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wp + (size_t)k * 64 + 32)));
            }
            const __m256 vrs = _mm256_set1_ps(row_sc[r]);
            __m256 f0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_add_epi32(a0, wzp0)), _mm256_mul_ps(vrs, wsc0), bi0);
            __m256 f1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_add_epi32(a1, wzp1)), _mm256_mul_ps(vrs, wsc1), bi1);
            finish_fp32_row16_avx2(m_start + r, nb, op.W, N, op.y_stride, f0, f1, op, arena, blob, Y, strip_rmax[r]);
        }
    }
#endif
}

static void exec_pw_dyn_i8_omp(
    const OpDesc& op, const uint8_t* blob, uint8_t* arena,
    int tid, int nth, SpinBarrier& bar
) {
    const int M = op.H * op.W;
    const int K1 = op.C_in;
    const int K2 = (op.aux2_dst_off >= 0 && op.x_zp > 0) ? op.x_zp : 0;
    const int K_tot = K1 + K2;
    const int k_pad = ((K_tot + 3) / 4) * 4;
    const int xs1 = op.x_stride;
    const int xs2 = (op.x2_stride > 0) ? op.x2_stride : K2;
    const float* X1 = reinterpret_cast<const float*>(arena + op.src_off) + op.x_ch_off;
    const float* X2 = (K2 > 0) ? reinterpret_cast<const float*>(arena + op.aux2_dst_off) : nullptr;
    float* Y = reinterpret_cast<float*>(arena + op.dst_off);
    float* cmax_out = (op.out_mode == OUT_CLS0_F32) ? reinterpret_cast<float*>(arena + op.aux_dst_off) : nullptr;

    int g0, g1;
    split_range((M + 11) / 12, tid, nth, g0, g1);
    const int m_beg = g0 * 12;
    const int m_end = std::min(M, g1 * 12);
    const int Mc = (k_pad <= 256) ? 192 : 120;

    static thread_local std::vector<DynQ_t> tl_q;
    const size_t need_q = (size_t)Mc * (size_t)k_pad;
    if (tl_q.size() < need_q) tl_q.resize(need_q);
    alignas(64) float row_sc[192];
    alignas(64) float strip_rmax[192];

    for (int ms = m_beg; ms < m_end; ms += Mc) {
        const int s_len = std::min(m_end, ms + Mc) - ms;
        quantize_rows_dyn_i8(
            X1 + (size_t)ms * xs1, xs1, K1,
            X2 ? (X2 + (size_t)ms * xs2) : nullptr, xs2, K2,
            s_len, k_pad, tl_q.data(), row_sc
        );
        if (cmax_out) {
            for (int i = 0; i < s_len; ++i) strip_rmax[i] = -1.0e30f;
        }
        run_dyn_i8_strip(tl_q.data(), k_pad, row_sc, op, arena, blob, Y, ms, s_len, strip_rmax);
        if (cmax_out) {
            std::memcpy(cmax_out + ms, strip_rmax, (size_t)s_len * sizeof(float));
        }
    }
    bar.wait();
}

static void exec_dwpw_dyn_i8_omp(
    const OpDesc& op, const uint8_t* blob, uint8_t* arena,
    int tid, int nth, SpinBarrier& bar
) {
    const int H_out = op.H, W_out = op.W;
    const int C_mid = op.C_in;
    const int K = op.K_sz, st = op.stride;
    const int H_in = H_out * st, W_in = W_out * st;
    const bool dw_silu = (op.dw_has_silu != 0);

    const float* X = reinterpret_cast<const float*>(arena + op.src_off) + op.x_ch_off;
    const float* W_dw = reinterpret_cast<const float*>(blob + op.dw_w_off);
    const float* bi_dw = (op.dw_bi_off >= 0) ? reinterpret_cast<const float*>(blob + op.dw_bi_off) : nullptr;
    float* dw_save = (op.dw_save_off >= 0) ? reinterpret_cast<float*>(arena + op.dw_save_off) : nullptr;

    const int K2 = (op.aux2_dst_off >= 0 && op.x_zp > 0) ? op.x_zp : 0;
    const int K_tot = C_mid + K2;
    const int k_pad = ((K_tot + 3) / 4) * 4;
    const int xs2 = (op.x2_stride > 0) ? op.x2_stride : K2;
    const float* X2 = (K2 > 0) ? reinterpret_cast<const float*>(arena + op.aux2_dst_off) : nullptr;
    float* Y = reinterpret_cast<float*>(arena + op.dst_off);
    float* cmax_out = (op.out_mode == OUT_CLS0_F32) ? reinterpret_cast<float*>(arena + op.aux_dst_off) : nullptr;

    int oy0, oy1;
    split_range(H_out, tid, nth, oy0, oy1);
    const int my_rows = oy1 - oy0;
    if (my_rows > 0) {
        const int Mc_pix = (k_pad <= 256) ? 192 : 120;
        int batch_rows = std::max(1, std::min(my_rows, Mc_pix / std::max(1, W_out)));
        if (!dw_save) {
            batch_rows = std::min(batch_rows, std::max(1, 65536 / std::max(1, W_out * C_mid)));
        }

        static thread_local std::vector<float> tl_dw_buf;
        static thread_local std::vector<DynQ_t> tl_q;
        static thread_local std::vector<float> tl_rsc;
        static thread_local std::vector<float> tl_rmax;
        if (!dw_save) {
            const size_t need_dw = (size_t)batch_rows * (size_t)W_out * (size_t)C_mid;
            if (tl_dw_buf.size() < need_dw) tl_dw_buf.resize(need_dw);
        }
        const size_t need_q = (size_t)batch_rows * (size_t)W_out * (size_t)k_pad;
        if (tl_q.size() < need_q) tl_q.resize(need_q);
        alignas(64) float rsc_stack[512];
        alignas(64) float rmax_stack[512];

        for (int oy = oy0; oy < oy1; oy += batch_rows) {
            const int cur_rows = std::min(batch_rows, oy1 - oy);
            const int m_start = oy * W_out;
            const int s_len = cur_rows * W_out;
            float* dw_strip = dw_save ? (dw_save + (size_t)m_start * C_mid) : tl_dw_buf.data();

            for (int r = 0; r < cur_rows; ++r) {
                compute_dw_row_f32(
                    X, dw_strip + (size_t)r * W_out * C_mid,
                    W_dw, bi_dw, oy + r, H_in, W_in, W_out, C_mid, K, st, false, dw_silu
                );
            }
            float* rsc_ptr = rsc_stack;
            float* rmax_ptr = rmax_stack;
            if (s_len > 512) {
                if ((int)tl_rsc.size() < s_len) tl_rsc.resize((size_t)s_len);
                if ((int)tl_rmax.size() < s_len) tl_rmax.resize((size_t)s_len);
                rsc_ptr = tl_rsc.data();
                rmax_ptr = tl_rmax.data();
            }
            quantize_rows_dyn_i8(
                dw_strip, C_mid, C_mid,
                X2 ? (X2 + (size_t)m_start * xs2) : nullptr, xs2, K2,
                s_len, k_pad, tl_q.data(), rsc_ptr
            );
            if (cmax_out) {
                for (int i = 0; i < s_len; ++i) rmax_ptr[i] = -1.0e30f;
            }
            run_dyn_i8_strip(tl_q.data(), k_pad, rsc_ptr, op, arena, blob, Y, m_start, s_len, rmax_ptr);
            if (cmax_out) {
                std::memcpy(cmax_out + m_start, rmax_ptr, (size_t)s_len * sizeof(float));
            }
        }
    }
    bar.wait();
}

static void exec_conv3x3_dyn_i8_omp(
    const OpDesc& op, const uint8_t* blob, uint8_t* arena,
    int tid, int nth, SpinBarrier& bar
) {
    const int H_out = op.H, W_out = op.W;
    const int st = op.stride;
    const int H_in = H_out * st, W_in = W_out * st;
    const int C_in = op.C_in;
    const int K_tot = 9 * C_in;
    const int k_pad = ((K_tot + 3) / 4) * 4;
    const int xs = op.x_stride;
    const float* X = reinterpret_cast<const float*>(arena + op.src_off) + op.x_ch_off;
    float* Y = reinterpret_cast<float*>(arena + op.dst_off);

    int oy0, oy1;
    split_range(H_out, tid, nth, oy0, oy1);
    const int my_rows = oy1 - oy0;
    if (my_rows > 0) {
        const int strip_w = std::min(W_out, 128);
        static thread_local std::vector<DynQ_t> tl_q;
        static thread_local std::vector<float> tl_patch;
        const size_t need_q = (size_t)strip_w * (size_t)k_pad;
        if (tl_q.size() < need_q) tl_q.resize(need_q);
        if ((int)tl_patch.size() < K_tot) tl_patch.resize((size_t)K_tot);
        alignas(64) float row_sc[128];
        alignas(64) float dummy_rmax[128];

        for (int oy = oy0; oy < oy1; ++oy) {
            const int iy0 = oy * st - 1;
            const bool y_in = (iy0 >= 0 && iy0 + 2 < H_in);
            for (int ox_s = 0; ox_s < W_out; ox_s += strip_w) {
                const int s_len = std::min(strip_w, W_out - ox_s);
                for (int r = 0; r < s_len; ++r) {
                    const int ox = ox_s + r;
                    const int ix0 = ox * st - 1;
                    DynQ_t* q_dst = tl_q.data() + (size_t)r * k_pad;
                    if (y_in && ix0 >= 0 && ix0 + 2 < W_in) {
                        const float* pt[9];
                        float vmax = 0.0f;
                        int ti = 0;
                        for (int ky = 0; ky < 3; ++ky) {
                            const float* xr = X + (size_t)(iy0 + ky) * W_in * xs + (size_t)ix0 * xs;
                            for (int kx = 0; kx < 3; ++kx) {
                                pt[ti] = xr + (size_t)kx * xs;
                                vmax = std::max(vmax, dyn_absmax_f32(pt[ti], C_in));
                                ++ti;
                            }
                        }
                        const bool nz = (vmax > 1.0e-10f);
                        row_sc[r] = nz ? (vmax * (1.0f / 127.0f)) : 1.0f;
                        const float inv_x = nz ? (127.0f / vmax) : 0.0f;
                        for (int t = 0; t < 9; ++t) {
                            dyn_quantize_f32(pt[t], C_in, inv_x, q_dst + (size_t)t * C_in);
                        }
                    } else {
                        std::memset(tl_patch.data(), 0, (size_t)K_tot * sizeof(float));
                        for (int ky = 0; ky < 3; ++ky) {
                            const int iy_t = iy0 + ky;
                            if ((unsigned)iy_t >= (unsigned)H_in) continue;
                            for (int kx = 0; kx < 3; ++kx) {
                                const int ix_t = ix0 + kx;
                                if ((unsigned)ix_t < (unsigned)W_in) {
                                    std::memcpy(
                                        tl_patch.data() + (size_t)(ky * 3 + kx) * C_in,
                                        X + ((size_t)iy_t * W_in + ix_t) * xs,
                                        (size_t)C_in * sizeof(float)
                                    );
                                }
                            }
                        }
                        const float vmax = dyn_absmax_f32(tl_patch.data(), K_tot);
                        const bool nz = (vmax > 1.0e-10f);
                        row_sc[r] = nz ? (vmax * (1.0f / 127.0f)) : 1.0f;
                        const float inv_x = nz ? (127.0f / vmax) : 0.0f;
                        dyn_quantize_f32(tl_patch.data(), K_tot, inv_x, q_dst);
                    }
                    for (int k = K_tot; k < k_pad; ++k) q_dst[k] = DYN_Q_PAD;
                }
                run_dyn_i8_strip(tl_q.data(), k_pad, row_sc, op, arena, blob, Y, oy * W_out + ox_s, s_len, dummy_rmax);
            }
        }
    }
    bar.wait();
}

static void exec_conv2x2_s2_dyn_i8_omp(
    const OpDesc& op, const uint8_t* blob, uint8_t* arena,
    int tid, int nth, SpinBarrier& bar
) {
    const int H_out = op.H, W_out = op.W;
    const int H_in = H_out * 2, W_in = W_out * 2;
    (void)H_in;
    const int C_in = op.C_in;
    const int K_tot = 4 * C_in;
    const int k_pad = ((K_tot + 3) / 4) * 4;
    const int xs = op.x_stride;
    const float* X = reinterpret_cast<const float*>(arena + op.src_off) + op.x_ch_off;
    float* Y = reinterpret_cast<float*>(arena + op.dst_off);

    int oy0, oy1;
    split_range(H_out, tid, nth, oy0, oy1);
    const int my_rows = oy1 - oy0;
    if (my_rows > 0) {
        const int strip_w = std::min(W_out, 128);
        static thread_local std::vector<DynQ_t> tl_q;
        const size_t need_q = (size_t)strip_w * (size_t)k_pad;
        if (tl_q.size() < need_q) tl_q.resize(need_q);
        alignas(64) float row_sc[128];
        alignas(64) float dummy_rmax[128];

        for (int oy = oy0; oy < oy1; ++oy) {
            const float* r_top = X + (size_t)(oy * 2 + 0) * W_in * xs;
            const float* r_bot = X + (size_t)(oy * 2 + 1) * W_in * xs;
            for (int ox_s = 0; ox_s < W_out; ox_s += strip_w) {
                const int s_len = std::min(strip_w, W_out - ox_s);
                for (int r = 0; r < s_len; ++r) {
                    const int ix = (ox_s + r) * 2;
                    const float* pt[4] = {
                        r_top + (size_t)ix * xs, r_top + (size_t)(ix + 1) * xs,
                        r_bot + (size_t)ix * xs, r_bot + (size_t)(ix + 1) * xs,
                    };
                    float vmax = 0.0f;
                    for (int t = 0; t < 4; ++t) vmax = std::max(vmax, dyn_absmax_f32(pt[t], C_in));
                    const bool nz = (vmax > 1.0e-10f);
                    row_sc[r] = nz ? (vmax * (1.0f / 127.0f)) : 1.0f;
                    const float inv_x = nz ? (127.0f / vmax) : 0.0f;
                    DynQ_t* q_dst = tl_q.data() + (size_t)r * k_pad;
                    for (int t = 0; t < 4; ++t) {
                        dyn_quantize_f32(pt[t], C_in, inv_x, q_dst + (size_t)t * C_in);
                    }
                    for (int k = K_tot; k < k_pad; ++k) q_dst[k] = DYN_Q_PAD;
                }
                run_dyn_i8_strip(tl_q.data(), k_pad, row_sc, op, arena, blob, Y, oy * W_out + ox_s, s_len, dummy_rmax);
            }
        }
    }
    bar.wait();
}

// ============================================================================
// PART 2: SPARSE STENCIL HEAD + NMS_VOTE + PER-MODE VERNIER/SOLVER + ROI MASKS
// ============================================================================

static inline void dequant_u8_chid_to_f32(const uint8_t* src, float scale, int32_t zp, float* dst, int c_hid) {
#if defined(__x86_64__) || defined(_M_X64) || defined(__amd64__)
    __m256 vs = _mm256_set1_ps(scale);
    __m256 vbias = _mm256_set1_ps(-scale * (float)zp);
    for (int c = 0; c < c_hid; c += 16) {
        __m256 v0, v1;
        load_u8_16_to_f32(src + c, v0, v1);
        _mm256_storeu_ps(dst + c + 0, _mm256_fmadd_ps(v0, vs, vbias));
        _mm256_storeu_ps(dst + c + 8, _mm256_fmadd_ps(v1, vs, vbias));
    }
#else
    for (int c = 0; c < c_hid; ++c) dst[c] = ((float)src[c] - (float)zp) * scale;
#endif
}

static inline void gemv_f32_avx2(
    const float* __restrict__ W, const float* __restrict__ B,
    const float* __restrict__ x, float* __restrict__ y,
    int out_dim, int in_dim, bool has_silu
) {
    const int in8 = in_dim & ~7;
    int o = 0;
    for (; o + 3 < out_dim; o += 4) {
        const float* wr0 = W + (o + 0) * in_dim;
        const float* wr1 = W + (o + 1) * in_dim;
        const float* wr2 = W + (o + 2) * in_dim;
        const float* wr3 = W + (o + 3) * in_dim;
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        for (int k = 0; k < in8; k += 8) {
            __m256 vx = _mm256_loadu_ps(x + k);
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(wr0 + k), vx, a0);
            a1 = _mm256_fmadd_ps(_mm256_loadu_ps(wr1 + k), vx, a1);
            a2 = _mm256_fmadd_ps(_mm256_loadu_ps(wr2 + k), vx, a2);
            a3 = _mm256_fmadd_ps(_mm256_loadu_ps(wr3 + k), vx, a3);
        }
        float s0 = hsum256_ps(a0), s1 = hsum256_ps(a1), s2 = hsum256_ps(a2), s3 = hsum256_ps(a3);
        for (int k = in8; k < in_dim; ++k) {
            float xk = x[k];
            s0 += wr0[k] * xk; s1 += wr1[k] * xk; s2 += wr2[k] * xk; s3 += wr3[k] * xk;
        }
        if (B) { s0 += B[o + 0]; s1 += B[o + 1]; s2 += B[o + 2]; s3 += B[o + 3]; }
        if (has_silu) {
            y[o + 0] = silu_scalar(s0); y[o + 1] = silu_scalar(s1);
            y[o + 2] = silu_scalar(s2); y[o + 3] = silu_scalar(s3);
        } else {
            y[o + 0] = s0; y[o + 1] = s1; y[o + 2] = s2; y[o + 3] = s3;
        }
    }
    for (; o < out_dim; ++o) {
        const float* wr = W + o * in_dim;
        __m256 acc = _mm256_setzero_ps();
        for (int k = 0; k < in8; k += 8) {
            acc = _mm256_fmadd_ps(_mm256_loadu_ps(wr + k), _mm256_loadu_ps(x + k), acc);
        }
        float sum = hsum256_ps(acc);
        for (int k = in8; k < in_dim; ++k) sum += wr[k] * x[k];
        if (B) sum += B[o];
        y[o] = has_silu ? silu_scalar(sum) : sum;
    }
}

static inline void gemv_add_f32_avx2(
    const float* __restrict__ W, const float* __restrict__ B,
    const float* __restrict__ x, float* __restrict__ y,
    int out_dim, int in_dim
) {
    const int in8 = in_dim & ~7;
    int o = 0;
    for (; o + 3 < out_dim; o += 4) {
        const float* wr0 = W + (o + 0) * in_dim;
        const float* wr1 = W + (o + 1) * in_dim;
        const float* wr2 = W + (o + 2) * in_dim;
        const float* wr3 = W + (o + 3) * in_dim;
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        for (int k = 0; k < in8; k += 8) {
            __m256 vx = _mm256_loadu_ps(x + k);
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(wr0 + k), vx, a0);
            a1 = _mm256_fmadd_ps(_mm256_loadu_ps(wr1 + k), vx, a1);
            a2 = _mm256_fmadd_ps(_mm256_loadu_ps(wr2 + k), vx, a2);
            a3 = _mm256_fmadd_ps(_mm256_loadu_ps(wr3 + k), vx, a3);
        }
        float s0 = hsum256_ps(a0), s1 = hsum256_ps(a1), s2 = hsum256_ps(a2), s3 = hsum256_ps(a3);
        for (int k = in8; k < in_dim; ++k) {
            float xk = x[k];
            s0 += wr0[k] * xk; s1 += wr1[k] * xk; s2 += wr2[k] * xk; s3 += wr3[k] * xk;
        }
        if (B) { s0 += B[o + 0]; s1 += B[o + 1]; s2 += B[o + 2]; s3 += B[o + 3]; }
        y[o + 0] += s0; y[o + 1] += s1; y[o + 2] += s2; y[o + 3] += s3;
    }
    for (; o < out_dim; ++o) {
        const float* wr = W + o * in_dim;
        __m256 acc = _mm256_setzero_ps();
        for (int k = 0; k < in8; k += 8) {
            acc = _mm256_fmadd_ps(_mm256_loadu_ps(wr + k), _mm256_loadu_ps(x + k), acc);
        }
        float sum = hsum256_ps(acc);
        for (int k = in8; k < in_dim; ++k) sum += wr[k] * x[k];
        if (B) sum += B[o];
        y[o] += sum;
    }
}

static inline void softmax16_dot_proj(const float* dfl64, float out_dist[4]) {
    for (int j = 0; j < 4; ++j) {
        const float* row = dfl64 + j * 16;
        __m256 v0 = _mm256_loadu_ps(row + 0);
        __m256 v1 = _mm256_loadu_ps(row + 8);
        float rmax = hmax256_ps(_mm256_max_ps(v0, v1));
        __m256 vmax = _mm256_set1_ps(rmax);
        __m256 e0 = fast_exp_avx2(_mm256_sub_ps(v0, vmax));
        __m256 e1 = fast_exp_avx2(_mm256_sub_ps(v1, vmax));
        float esum = hsum256_ps(_mm256_add_ps(e0, e1));
        const __m256 idx0 = _mm256_setr_ps(0.f, 1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f);
        const __m256 idx1 = _mm256_setr_ps(8.f, 9.f, 10.f, 11.f, 12.f, 13.f, 14.f, 15.f);
        float num = hsum256_ps(_mm256_add_ps(_mm256_mul_ps(e0, idx0), _mm256_mul_ps(e1, idx1)));
        out_dist[j] = num / esum;
    }
}

static inline void bilinear_proto32_nhwc(
    const float* __restrict__ protos, int ph, int pw, float px, float py, float* __restrict__ dst32
) {
    float u = std::min((float)(pw - 1), std::max(0.0f, px * 0.25f - 0.5f));
    float v = std::min((float)(ph - 1), std::max(0.0f, py * 0.25f - 0.5f));
    int x0 = (int)std::floor(u), y0 = (int)std::floor(v);
    int x1 = std::min(x0 + 1, pw - 1), y1 = std::min(y0 + 1, ph - 1);
    float wx = u - (float)x0, wy = v - (float)y0;
    __m256 w00 = _mm256_set1_ps((1.0f - wx) * (1.0f - wy));
    __m256 w01 = _mm256_set1_ps(wx * (1.0f - wy));
    __m256 w10 = _mm256_set1_ps((1.0f - wx) * wy);
    __m256 w11 = _mm256_set1_ps(wx * wy);

    const float* p00 = protos + (y0 * pw + x0) * 32;
    const float* p01 = protos + (y0 * pw + x1) * 32;
    const float* p10 = protos + (y1 * pw + x0) * 32;
    const float* p11 = protos + (y1 * pw + x1) * 32;
    for (int c = 0; c < 32; c += 8) {
        __m256 s = _mm256_mul_ps(w00, _mm256_loadu_ps(p00 + c));
        s = _mm256_fmadd_ps(w01, _mm256_loadu_ps(p01 + c), s);
        s = _mm256_fmadd_ps(w10, _mm256_loadu_ps(p10 + c), s);
        s = _mm256_fmadd_ps(w11, _mm256_loadu_ps(p11 + c), s);
        _mm256_storeu_ps(dst32 + c, s);
    }
}

static inline void bilinear_gr12_nhwc(
    const float* __restrict__ gr16, int H, int W, float scale, float px, float py, float* __restrict__ dst12
) {
    float u = std::min((float)(W - 1), std::max(0.0f, px * scale - 0.5f));
    float v = std::min((float)(H - 1), std::max(0.0f, py * scale - 0.5f));
    int x0 = (int)std::floor(u), y0 = (int)std::floor(v);
    int x1 = std::min(x0 + 1, W - 1), y1 = std::min(y0 + 1, H - 1);
    float wx = u - (float)x0, wy = v - (float)y0;
    __m256 w00 = _mm256_set1_ps((1.0f - wx) * (1.0f - wy));
    __m256 w01 = _mm256_set1_ps(wx * (1.0f - wy));
    __m256 w10 = _mm256_set1_ps((1.0f - wx) * wy);
    __m256 w11 = _mm256_set1_ps(wx * wy);

    const float* p00 = gr16 + (y0 * W + x0) * 16;
    const float* p01 = gr16 + (y0 * W + x1) * 16;
    const float* p10 = gr16 + (y1 * W + x0) * 16;
    const float* p11 = gr16 + (y1 * W + x1) * 16;

    __m256 s0 = _mm256_mul_ps(w00, _mm256_loadu_ps(p00 + 0));
    s0 = _mm256_fmadd_ps(w01, _mm256_loadu_ps(p01 + 0), s0);
    s0 = _mm256_fmadd_ps(w10, _mm256_loadu_ps(p10 + 0), s0);
    s0 = _mm256_fmadd_ps(w11, _mm256_loadu_ps(p11 + 0), s0);
    _mm256_storeu_ps(dst12 + 0, s0);

    __m128 h0 = _mm_mul_ps(_mm256_castps256_ps128(w00), _mm_loadu_ps(p00 + 8));
    h0 = _mm_fmadd_ps(_mm256_castps256_ps128(w01), _mm_loadu_ps(p01 + 8), h0);
    h0 = _mm_fmadd_ps(_mm256_castps256_ps128(w10), _mm_loadu_ps(p10 + 8), h0);
    h0 = _mm_fmadd_ps(_mm256_castps256_ps128(w11), _mm_loadu_ps(p11 + 8), h0);
    _mm_storeu_ps(dst12 + 8, h0);
}

static inline void layernorm_silu_1d(float* x, const float* w, const float* b, int D, float eps) {
    float sum = 0.0f;
    for (int i = 0; i < D; ++i) sum += x[i];
    float mean = sum / (float)D;
    float vsq = 0.0f;
    for (int i = 0; i < D; ++i) { float d = x[i] - mean; vsq += d * d; }
    float rstd = 1.0f / std::sqrt(vsq / (float)D + eps);
    for (int i = 0; i < D; ++i) {
        float nv = (x[i] - mean) * rstd * w[i] + b[i];
        x[i] = silu_scalar(nv);
    }
}

struct CandItem {
    float box[4];
    float score;
    float logit;
    int32_t cls;
    int32_t lvl;
    float coef[32];
};

static inline float box_iou_f64(const double a[4], const double b[4], double area_a, double area_b) {
    double ix0 = std::max(a[0], b[0]), iy0 = std::max(a[1], b[1]);
    double ix1 = std::min(a[2], b[2]), iy1 = std::min(a[3], b[3]);
    double iw = std::max(0.0, ix1 - ix0), ih = std::max(0.0, iy1 - iy0);
    double inter = iw * ih;
    return (float)(inter / std::max(area_a + area_b - inter, 1.0e-9));
}

// Exact C++ match of sparrow/selection.py nms_vote
static int run_nms_vote(
    const CandItem* pool, int n_pool,
    float iou_thresh, int max_det, float vote_iou, float vote_power,
    CandItem* out_modes
) {
    if (n_pool <= 0) return 0;
    if (n_pool > 2048) n_pool = 2048;
    if (max_det > 256) max_det = 256;
    static thread_local std::vector<int> tl_order;
    static thread_local std::vector<double> tl_b64;
    static thread_local std::vector<double> tl_area;
    if ((int)tl_order.size() < n_pool) {
        tl_order.resize((size_t)n_pool);
        tl_b64.resize((size_t)n_pool * 4);
        tl_area.resize((size_t)n_pool);
    }
    int* order = tl_order.data();
    double (*b64)[4] = reinterpret_cast<double (*)[4]>(tl_b64.data());
    double* area = tl_area.data();
    for (int i = 0; i < n_pool; ++i) order[i] = i;
    std::stable_sort(order, order + n_pool, [&](int a, int b) {
        return pool[a].score > pool[b].score;
    });

    for (int i = 0; i < n_pool; ++i) {
        for (int j = 0; j < 4; ++j) b64[i][j] = (double)pool[i].box[j];
        area[i] = std::max(0.0, b64[i][2] - b64[i][0]) * std::max(0.0, b64[i][3] - b64[i][1]);
    }

    int kept[256];
    bool suppressed[2048] = {false};
    int n_kept = 0;
    for (int oi = 0; oi < n_pool && n_kept < max_det; ++oi) {
        int i = order[oi];
        if (suppressed[i]) continue;
        kept[n_kept++] = i;
        for (int oj = oi + 1; oj < n_pool; ++oj) {
            int j = order[oj];
            if (suppressed[j] || pool[j].cls != pool[i].cls) continue;
            if (box_iou_f64(b64[i], b64[j], area[i], area[j]) > iou_thresh) {
                suppressed[j] = true;
            }
        }
    }

    for (int k = 0; k < n_kept; ++k) {
        int ki = kept[k];
        out_modes[k] = pool[ki];
        if (vote_iou > 0.0f) {
            double w_sum = 0.0;
            double vb[4] = {0.0, 0.0, 0.0, 0.0};
            double vc[32] = {0.0};
            for (int j = 0; j < n_pool; ++j) {
                if (pool[j].cls != pool[ki].cls) continue;
                if (box_iou_f64(b64[ki], b64[j], area[ki], area[j]) >= vote_iou) {
                    double w = std::pow((double)pool[j].score, (double)vote_power);
                    w_sum += w;
                    for (int d = 0; d < 4; ++d) vb[d] += w * b64[j][d];
                    for (int c = 0; c < 32; ++c) vc[c] += w * (double)pool[j].coef[c];
                }
            }
            if (w_sum > 0.0) {
                double inv_w = 1.0 / w_sum;
                for (int d = 0; d < 4; ++d) out_modes[k].box[d] = (float)(vb[d] * inv_w);
                for (int c = 0; c < 32; ++c) out_modes[k].coef[c] = (float)(vc[c] * inv_w);
            }
        }
    }
    return n_kept;
}

// Per-object-mode fused 2-Pass Vernier + Stage-2 Gate + 2-Pass BoxProtoSolver (100% L1-resident, zero barriers!)
static void refine_single_mode_f32(
    CandItem& mode,
    const TailDesc& td,
    const uint8_t* blob,
    const float* protos,
    const float* gr_ptrs[3],
    float solver_floor,
    int in_h,
    int in_w,
    bool run_solver
) {
    const int l = mode.lvl;
    const int ph = in_h >> 2, pw = in_w >> 2;
    const int H_l = in_h >> (l + 3);
    const int W_l = in_w >> (l + 3);
    const float g_scale = (l == 0) ? 0.125f : (l == 1 ? 0.0625f : 0.03125f);
    const float stride_f = (l == 0) ? 8.0f : (l == 1 ? 16.0f : 32.0f);

    const float* tau = reinterpret_cast<const float*>(blob + td.v_tau_off);   // [3]
    const float* nu = reinterpret_cast<const float*>(blob + td.v_nu_off);     // [5]
    const float* dfl_grid = reinterpret_cast<const float*>(blob + td.v_grid_off); // [bins]
    const float* w_pr = reinterpret_cast<const float*>(blob + td.v_w_pr_off[l]);  // [8, 32]
    const float* b_pr = reinterpret_cast<const float*>(blob + td.v_b_pr_off[l]);  // [8]
    const float* w_e0 = reinterpret_cast<const float*>(blob + td.v_w_e0_off[l]);  // [He, 100]
    const float* b_e0 = reinterpret_cast<const float*>(blob + td.v_b_e0_off[l]);
    const float* w_e2 = reinterpret_cast<const float*>(blob + td.v_w_e2_off[l]);  // [24, He]
    const float* b_e2 = reinterpret_cast<const float*>(blob + td.v_b_e2_off[l]);
    const float* w_b0 = reinterpret_cast<const float*>(blob + td.v_w_b0_off[l]);  // [Hb, 159]
    const float* b_b0 = reinterpret_cast<const float*>(blob + td.v_b_b0_off[l]);
    const float* w_b2 = reinterpret_cast<const float*>(blob + td.v_w_b2_off[l]);  // [Hb, Hb]
    const float* b_b2 = reinterpret_cast<const float*>(blob + td.v_b_b2_off[l]);
    const float* w_vd = reinterpret_cast<const float*>(blob + td.v_w_vd_off[l]);  // [4*bins, Hb]
    const float* b_vd = reinterpret_cast<const float*>(blob + td.v_b_vd_off[l]);
    const float* w_ao = reinterpret_cast<const float*>(blob + td.v_w_ao_off[l]);  // [33, Hb]
    const float* b_ao = reinterpret_cast<const float*>(blob + td.v_b_ao_off[l]);

    const int He = td.v_h_edge;
    const int Hb = td.v_h_box;
    const int bins = td.v_bins;

    alignas(32) float h_vec[256];
    alignas(32) float bh0[256];
    alignas(32) float eh[256];
    alignas(32) float sp32[32];
    alignas(32) float vdfl[256];

    __m256 vc0 = _mm256_loadu_ps(mode.coef + 0);
    __m256 vc1 = _mm256_loadu_ps(mode.coef + 8);
    __m256 vc2 = _mm256_loadu_ps(mode.coef + 16);
    __m256 vc3 = _mm256_loadu_ps(mode.coef + 24);

    for (int p = 0; p < td.v_passes; ++p) {
        float x1 = mode.box[0], y1 = mode.box[1], x2 = mode.box[2], y2 = mode.box[3];
        float bw = std::max(2.0f, x2 - x1);
        float bh = std::max(2.0f, y2 - y1);
        float ps = (p == 0) ? 1.0f : std::pow(0.5f, (float)p);
        float sx = std::min(9.0f, std::max(2.5f, 0.045f * bw)) * ps;
        float sy = std::min(9.0f, std::max(2.5f, 0.045f * bh)) * ps;
        float step_ltrb[4] = {sx, sy, sx, sy};

        float joint_in[160]; // 96 + 60 + 3 = 159
        // 4 edges: 0=left, 1=top, 2=right, 3=bottom
        for (int edge = 0; edge < 4; ++edge) {
            float e_max[50], e_sum[50];
            for (int i = 0; i < 50; ++i) { e_max[i] = -1.0e30f; e_sum[i] = 0.0f; }

            for (int ti = 0; ti < 3; ++ti) {
                float tx = x1 + tau[ti] * bw;
                float ty = y1 + tau[ti] * bh;
                for (int ni = 0; ni < 5; ++ni) {
                    float px, py;
                    if (edge == 0)      { px = x1 - nu[ni] * sx; py = ty; }
                    else if (edge == 1) { px = tx;               py = y1 - nu[ni] * sy; }
                    else if (edge == 2) { px = x2 + nu[ni] * sx; py = ty; }
                    else                { px = tx;               py = y2 + nu[ni] * sy; }

                    bilinear_proto32_nhwc(protos, ph, pw, px, py, sp32);
                    __m256 dp = _mm256_mul_ps(vc0, _mm256_load_ps(sp32 + 0));
                    dp = _mm256_fmadd_ps(vc1, _mm256_load_ps(sp32 + 8), dp);
                    dp = _mm256_fmadd_ps(vc2, _mm256_load_ps(sp32 + 16), dp);
                    dp = _mm256_fmadd_ps(vc3, _mm256_load_ps(sp32 + 24), dp);
                    float m_logit = hsum256_ps(dp);

                    float tap10[10];
                    tap10[0] = sigmoid_scalar(m_logit);
                    tap10[1] = std::tanh(0.25f * m_logit);
                    for (int r = 0; r < 8; ++r) {
                        const float* wr = w_pr + r * 32;
                        __m256 pr = _mm256_mul_ps(_mm256_loadu_ps(wr + 0), _mm256_load_ps(sp32 + 0));
                        pr = _mm256_fmadd_ps(_mm256_loadu_ps(wr + 8), _mm256_load_ps(sp32 + 8), pr);
                        pr = _mm256_fmadd_ps(_mm256_loadu_ps(wr + 16), _mm256_load_ps(sp32 + 16), pr);
                        pr = _mm256_fmadd_ps(_mm256_loadu_ps(wr + 24), _mm256_load_ps(sp32 + 24), pr);
                        tap10[2 + r] = hsum256_ps(pr) + b_pr[r];
                    }
                    int base10 = ni * 10;
                    for (int d = 0; d < 10; ++d) {
                        float v = tap10[d];
                        if (v > e_max[base10 + d]) e_max[base10 + d] = v;
                        e_sum[base10 + d] += v;
                    }
                }
            }

            float e_feat[100];
            for (int ni = 0; ni < 5; ++ni) {
                for (int d = 0; d < 10; ++d) {
                    e_feat[ni * 20 + d] = e_max[ni * 10 + d];
                    e_feat[ni * 20 + 10 + d] = e_sum[ni * 10 + d] * (1.0f / 3.0f);
                }
            }
            gemv_f32_avx2(w_e0, b_e0, e_feat, eh, He, 100, true);
            gemv_f32_avx2(w_e2, b_e2, eh, joint_in + edge * 24, 24, He, true);
        }

        // 5 geo_red taps: [center, left, top, right, bottom] -> note DeployedVernierAlign interleaves channel-major vs point-major!
        // WAIT: Check exact layout of `gs_l.reshape(-1, 60)` in `_refine_modes_direct_cpu`!
        // `bilinear_gather_nchw_1(gr_nchws[l], gx5[ml], gy5[ml])` returns `[M_l, 5, 12]` -> `.reshape(-1, 60)` is `[pt0(12), pt1(12), pt2(12), pt3(12), pt4(12)]`!
        float xc = 0.5f * (x1 + x2), yc = 0.5f * (y1 + y2);
        float gx5[5] = {xc, x1, xc, x2, xc};
        float gy5[5] = {yc, yc, y1, yc, y2};
        for (int pt = 0; pt < 5; ++pt) {
            bilinear_gr12_nhwc(gr_ptrs[l], H_l, W_l, g_scale, gx5[pt], gy5[pt], joint_in + 96 + pt * 12);
        }
        joint_in[156] = std::log(bw / stride_f);
        joint_in[157] = std::log(bh / stride_f);
        joint_in[158] = (float)p;

        gemv_f32_avx2(w_b0, b_b0, joint_in, bh0, Hb, 159, true);
        gemv_f32_avx2(w_b2, b_b2, bh0, h_vec, Hb, Hb, true);
        gemv_f32_avx2(w_vd, b_vd, h_vec, vdfl, 4 * bins, Hb, false);

        float delta_px[4];
        for (int s = 0; s < 4; ++s) {
            const float* vrow = vdfl + s * bins;
            float vmax = -1.0e30f;
            for (int b = 0; b < bins; ++b) if (vrow[b] > vmax) vmax = vrow[b];
            float esum = 0.0f, enum_acc = 0.0f;
            for (int b = 0; b < bins; ++b) {
                float ex = std::exp(vrow[b] - vmax);
                esum += ex;
                enum_acc += ex * dfl_grid[b];
            }
            delta_px[s] = (enum_acc / esum) * step_ltrb[s];
        }
        mode.box[0] -= delta_px[0];
        mode.box[1] -= delta_px[1];
        mode.box[2] += delta_px[2];
        mode.box[3] += delta_px[3];
    }

    float aux[33];
    gemv_f32_avx2(w_ao, b_ao, h_vec, aux, 33, Hb, false);
    mode.logit = apply_dcls_scalar(mode.logit, aux[0], td.v_sign_split != 0);
    for (int c = 0; c < 32; ++c) mode.coef[c] += aux[1 + c];

    // Stage-2 Post-Vernier Certified Reachability Gate!
    if (!run_solver || td.s_passes <= 0 || mode.logit < solver_floor) {
        mode.score = sigmoid_scalar(mode.logit);
        return;
    }

    // 2-Pass BoxProtoSolver (7x7 taps, channel MLP + cross MLP + optional Gram-Schmidt bleed projection)
    const float* gu = reinterpret_cast<const float*>(blob + td.s_gu_off);
    const float* gv = reinterpret_cast<const float*>(blob + td.s_gv_off);
    const float* w_sp = reinterpret_cast<const float*>(blob + td.s_w_sp_off);   // [Hc, 49]
    const float* w_spm = reinterpret_cast<const float*>(blob + td.s_w_spm_off); // [Hc, 49]
    const float* w_c = reinterpret_cast<const float*>(blob + td.s_w_c_off);     // [Hc]
    const float* w_rms = reinterpret_cast<const float*>(blob + td.s_w_rms_off); // [Hc]
    const float* b0_s = reinterpret_cast<const float*>(blob + td.s_b0_off);     // [Hc]
    const float* ln_w = reinterpret_cast<const float*>(blob + td.s_ln_w_off);   // [Hc]
    const float* ln_b = reinterpret_cast<const float*>(blob + td.s_ln_b_off);   // [Hc]
    const float* ct_w = reinterpret_cast<const float*>(blob + td.s_ct_w_off);   // [2, Hc]
    const float* ct_b = reinterpret_cast<const float*>(blob + td.s_ct_b_off);   // [2]
    const float* cb0_w = reinterpret_cast<const float*>(blob + td.s_cb0_w_off); // [Hx, 203]
    const float* cb0_b = reinterpret_cast<const float*>(blob + td.s_cb0_b_off);
    const float* cbln_w = reinterpret_cast<const float*>(blob + td.s_cbln_w_off);
    const float* cbln_b = reinterpret_cast<const float*>(blob + td.s_cbln_b_off);
    const float* cb3_w = reinterpret_cast<const float*>(blob + td.s_cb3_w_off);
    const float* cb3_b = reinterpret_cast<const float*>(blob + td.s_cb3_b_off);
    const float* cc_w = reinterpret_cast<const float*>(blob + td.s_cc_w_off);   // [32, Hx]
    const float* cc_b = reinterpret_cast<const float*>(blob + td.s_cc_b_off);
    const float* cls_w = reinterpret_cast<const float*>(blob + td.s_cls_w_off); // [Hx]
    const float* cls_b = reinterpret_cast<const float*>(blob + td.s_cls_b_off); // [1]
    const float* gs_scales = td.s_has_gs ? reinterpret_cast<const float*>(blob + td.s_gs_off) : nullptr;

    const int Hc = td.s_c_hid; // 24
    const int Hx = td.s_x_hid; // 64

    float x1 = mode.box[0], y1 = mode.box[1], x2 = mode.box[2], y2 = mode.box[3];
    float bw = std::max(2.0f, x2 - x1);
    float bh = std::max(2.0f, y2 - y1);

    alignas(32) float sp49[49][32];
    alignas(32) float mu_core[32] = {0.0f};
    alignas(32) float mu_ring[32] = {0.0f};
    alignas(32) float sum_sq[32] = {0.0f};
    alignas(32) float rms_p[32];
    // base_chan[c][h] for c=0..31, h=0..Hc-1
    alignas(32) float base_chan[32][64];
    for (int c = 0; c < 32; ++c)
        for (int h = 0; h < Hc; ++h)
            base_chan[c][h] = b0_s[h];

    for (int t = 0; t < 49; ++t) {
        bilinear_proto32_nhwc(protos, ph, pw, x1 + gu[t] * bw, y1 + gv[t] * bh, sp49[t]);
        int row = t / 7, col = t % 7;
        bool is_ring = (row == 0 || row == 6 || col == 0 || col == 6);
        __m256 w_cr = _mm256_set1_ps(is_ring ? (1.0f / 24.0f) : (1.0f / 25.0f));
        float* dst_mu = is_ring ? mu_ring : mu_core;
        for (int c = 0; c < 32; c += 8) {
            __m256 v = _mm256_load_ps(sp49[t] + c);
            _mm256_store_ps(dst_mu + c, _mm256_fmadd_ps(v, w_cr, _mm256_load_ps(dst_mu + c)));
            _mm256_store_ps(sum_sq + c, _mm256_fmadd_ps(v, v, _mm256_load_ps(sum_sq + c)));
        }
        // Accumulate W_sp[:, t] outer sp49[t] into base_chan[c][h]
        for (int h = 0; h < Hc; ++h) {
            float wt = w_sp[h * 49 + t];
            for (int c = 0; c < 32; ++c) base_chan[c][h] += wt * sp49[t][c];
        }
    }

    float rms_mean_sq = 0.0f;
    for (int c = 0; c < 32; ++c) {
        float ms = sum_sq[c] * (1.0f / 49.0f);
        rms_p[c] = std::sqrt(ms + 1.0e-6f);
        rms_mean_sq += rms_p[c] * rms_p[c];
        for (int h = 0; h < Hc; ++h) base_chan[c][h] += rms_p[c] * w_rms[h];
    }
    rms_mean_sq *= (1.0f / 32.0f);

    alignas(32) float cross_h[256];
    alignas(32) float cross_tmp[256];

    for (int p = 0; p < td.s_passes; ++p) {
        __m256 c0 = _mm256_loadu_ps(mode.coef + 0),  c1 = _mm256_loadu_ps(mode.coef + 8);
        __m256 c2 = _mm256_loadu_ps(mode.coef + 16), c3 = _mm256_loadu_ps(mode.coef + 24);

        alignas(32) float g_bleed[32] = {0.0f};
        alignas(32) float g_fg[32] = {0.0f};
        float m_ring_mean = 0.0f, m_core_mean = 0.0f, m_ring_max = -1.0e30f;
        alignas(32) float h_chan[32][64];
        for (int c = 0; c < 32; ++c) {
            float cv = mode.coef[c];
            for (int h = 0; h < Hc; ++h) h_chan[c][h] = base_chan[c][h] + cv * w_c[h];
        }

        for (int t = 0; t < 49; ++t) {
            __m256 dp = _mm256_mul_ps(c0, _mm256_load_ps(sp49[t] + 0));
            dp = _mm256_fmadd_ps(c1, _mm256_load_ps(sp49[t] + 8), dp);
            dp = _mm256_fmadd_ps(c2, _mm256_load_ps(sp49[t] + 16), dp);
            dp = _mm256_fmadd_ps(c3, _mm256_load_ps(sp49[t] + 24), dp);
            float m_cur = sigmoid_scalar(hsum256_ps(dp));

            int row = t / 7, col = t % 7;
            bool is_ring = (row == 0 || row == 6 || col == 0 || col == 6);
            if (is_ring) {
                float mw = m_cur * (1.0f / 24.0f);
                m_ring_mean += mw;
                if (m_cur > m_ring_max) m_ring_max = m_cur;
                __m256 vmw = _mm256_set1_ps(mw);
                for (int c = 0; c < 32; c += 8)
                    _mm256_store_ps(g_bleed + c, _mm256_fmadd_ps(_mm256_load_ps(sp49[t] + c), vmw, _mm256_load_ps(g_bleed + c)));
            } else {
                float mw = m_cur * (1.0f / 25.0f);
                m_core_mean += mw;
                __m256 vmw = _mm256_set1_ps(mw);
                for (int c = 0; c < 32; c += 8)
                    _mm256_store_ps(g_fg + c, _mm256_fmadd_ps(_mm256_load_ps(sp49[t] + c), vmw, _mm256_load_ps(g_fg + c)));
            }
            for (int h = 0; h < Hc; ++h) {
                float wt = w_spm[h * 49 + t] * m_cur;
                for (int c = 0; c < 32; ++c) h_chan[c][h] += wt * sp49[t][c];
            }
        }

        float inv_core = 1.0f / std::max(m_core_mean, 1.0e-4f);
        for (int c = 0; c < 32; ++c) g_fg[c] *= inv_core;

        float dc_equiv[32], ctx_c[32];
        for (int c = 0; c < 32; ++c) {
            layernorm_silu_1d(h_chan[c], ln_w, ln_b, Hc, td.s_ln_eps);
            float o0 = ct_b[0], o1 = ct_b[1];
            for (int h = 0; h < Hc; ++h) {
                o0 += ct_w[0 * Hc + h] * h_chan[c][h];
                o1 += ct_w[1 * Hc + h] * h_chan[c][h];
            }
            dc_equiv[c] = o0;
            ctx_c[c] = o1;
        }

        float cross_in[203];
        std::memcpy(cross_in + 0,   mode.coef, 32 * sizeof(float));
        std::memcpy(cross_in + 32,  mu_core,   32 * sizeof(float));
        std::memcpy(cross_in + 64,  mu_ring,   32 * sizeof(float));
        std::memcpy(cross_in + 96,  g_bleed,   32 * sizeof(float));
        std::memcpy(cross_in + 128, g_fg,      32 * sizeof(float));
        std::memcpy(cross_in + 160, ctx_c,     32 * sizeof(float));
        cross_in[192] = std::log(bw / stride_f);
        cross_in[193] = std::log(bh / stride_f);
        cross_in[194] = bw * (1.0f / (float)in_w);
        cross_in[195] = bh * (1.0f / (float)in_h);
        cross_in[196] = (l == 0) ? 1.0f : 0.0f;
        cross_in[197] = (l == 1) ? 1.0f : 0.0f;
        cross_in[198] = (l == 2) ? 1.0f : 0.0f;
        cross_in[199] = m_core_mean;
        cross_in[200] = m_ring_mean;
        cross_in[201] = m_ring_max;
        cross_in[202] = (float)p;

        gemv_f32_avx2(cb0_w, cb0_b, cross_in, cross_tmp, Hx, 203, false);
        layernorm_silu_1d(cross_tmp, cbln_w, cbln_b, Hx, td.s_cbln_eps);
        gemv_f32_avx2(cb3_w, cb3_b, cross_tmp, cross_h, Hx, Hx, true);

        float dc_tot[32];
        gemv_f32_avx2(cc_w, cc_b, cross_h, dc_tot, 32, Hx, false);
        for (int c = 0; c < 32; ++c) dc_tot[c] += dc_equiv[c];

        if (gs_scales != nullptr) {
            float fg_sq = 1.0e-5f, bg_dot = 0.0f;
            for (int c = 0; c < 32; ++c) {
                fg_sq += g_fg[c] * g_fg[c];
                bg_dot += g_bleed[c] * g_fg[c];
            }
            float proj = bg_dot / fg_sq;
            float d_perp[32], d_sq = 0.0f;
            for (int c = 0; c < 32; ++c) {
                d_perp[c] = g_bleed[c] - proj * g_fg[c];
                d_sq += d_perp[c] * d_perp[c];
            }
            float d_norm = std::sqrt(d_sq);
            float inv_dn = 1.0f / (d_norm + 1.0e-6f);
            alignas(32) float d_hat[32];
            for (int c = 0; c < 32; ++c) d_hat[c] = d_perp[c] * inv_dn;

            __m256 dh0 = _mm256_load_ps(d_hat + 0),  dh1 = _mm256_load_ps(d_hat + 8);
            __m256 dh2 = _mm256_load_ps(d_hat + 16), dh3 = _mm256_load_ps(d_hat + 24);
            float ring_sq_sum = 0.0f;
            for (int t = 0; t < 49; ++t) {
                int row = t / 7, col = t % 7;
                if (row == 0 || row == 6 || col == 0 || col == 6) {
                    __m256 dp = _mm256_mul_ps(dh0, _mm256_load_ps(sp49[t] + 0));
                    dp = _mm256_fmadd_ps(dh1, _mm256_load_ps(sp49[t] + 8), dp);
                    dp = _mm256_fmadd_ps(dh2, _mm256_load_ps(sp49[t] + 16), dp);
                    dp = _mm256_fmadd_ps(dh3, _mm256_load_ps(sp49[t] + 24), dp);
                    float pv = hsum256_ps(dp);
                    ring_sq_sum += pv * pv;
                }
            }
            float ring_curv = 0.25f * ring_sq_sum * (1.0f / 24.0f);
            float lm_damp = 0.0625f * rms_mean_sq + 1.0e-5f;
            float scale_mm = gs_scales[p] * (d_norm / (ring_curv + lm_damp));
            for (int c = 0; c < 32; ++c) dc_tot[c] -= scale_mm * d_hat[c];
        }

        for (int c = 0; c < 32; ++c) mode.coef[c] += dc_tot[c];
    }

    float d_cls_s = cls_b[0];
    for (int h = 0; h < Hx; ++h) d_cls_s += cls_w[h] * cross_h[h];
    mode.logit = apply_dcls_scalar(mode.logit, d_cls_s, td.s_sign_split != 0);
    mode.score = sigmoid_scalar(mode.logit);
}

// Separable bilinear sample matching sparrow/cpu_masks.py `_sample`
static void sample_separable_2d(
    const float* __restrict__ img, int H, int W,
    const float* __restrict__ xs, int nx,
    const float* __restrict__ ys, int ny,
    float* __restrict__ horiz_buf, // [H * nx]
    float* __restrict__ out        // [ny * nx]
) {
    for (int j = 0; j < H; ++j) {
        const float* row = img + j * W;
        float* hrow = horiz_buf + j * nx;
        for (int i = 0; i < nx; ++i) {
            float xv = xs[i];
            int x0 = (int)std::floor(xv);
            float wx = xv - (float)x0;
            int x1 = x0 + 1;
            float l = ((unsigned)x0 < (unsigned)W) ? row[std::min(W - 1, std::max(0, x0))] : 0.0f;
            float r = ((unsigned)x1 < (unsigned)W) ? row[std::min(W - 1, std::max(0, x1))] : 0.0f;
            hrow[i] = l * (1.0f - wx) + r * wx;
        }
    }
    for (int j = 0; j < ny; ++j) {
        float yv = ys[j];
        int y0 = (int)std::floor(yv);
        float wy = yv - (float)y0;
        int y1 = y0 + 1;
        const float* r0 = ((unsigned)y0 < (unsigned)H) ? (horiz_buf + std::min(H - 1, std::max(0, y0)) * nx) : nullptr;
        const float* r1 = ((unsigned)y1 < (unsigned)H) ? (horiz_buf + std::min(H - 1, std::max(0, y1)) * nx) : nullptr;
        float* drow = out + j * nx;
        float wy0 = 1.0f - wy;
        for (int i = 0; i < nx; ++i) {
            float u0 = r0 ? r0[i] : 0.0f;
            float u1 = r1 ? r1[i] : 0.0f;
            drow[i] = u0 * wy0 + u1 * wy;
        }
    }
}

// Decode single tight-ROI mask directly from NHWC protos [ph, pw, 32]
static void decode_one_roi_mask(
    const float coef[32], const float box[4],
    const float* __restrict__ protos_nhwc,
    int in_h, int in_w,
    float sx, float sy, int left, int top, int orig_w, int orig_h,
    int32_t out_xywh[4], uint8_t* out_mask, std::vector<float>& ws
) {
    const int scaled_w = (int)std::lround((double)orig_w * (double)sx);
    const int scaled_h = (int)std::lround((double)orig_h * (double)sy);
    const int pw = in_w >> 2, ph = in_h >> 2;
    const float pw_max = (float)(pw - 1), ph_max = (float)(ph - 1);
    const float bx0 = box[0], by0 = box[1], bx1 = box[2], by1 = box[3];

    int u0 = std::max(left, (int)std::ceil(bx0 - 0.5f));
    int u1 = std::min(left + scaled_w, (int)std::ceil(bx1 - 0.5f));
    int v0 = std::max(top, (int)std::ceil(by0 - 0.5f));
    int v1 = std::min(top + scaled_h, (int)std::ceil(by1 - 0.5f));
    if (u1 <= u0 || v1 <= v0) {
        out_xywh[0] = 0; out_xywh[1] = 0; out_xywh[2] = 0; out_xywh[3] = 0;
        return;
    }

    __m256 vc0 = _mm256_loadu_ps(coef + 0),  vc1 = _mm256_loadu_ps(coef + 8);
    __m256 vc2 = _mm256_loadu_ps(coef + 16), vc3 = _mm256_loadu_ps(coef + 24);

    if (scaled_w == orig_w && scaled_h == orig_h) {
        int rw = u1 - u0, rh = v1 - v0;
        out_xywh[0] = u0 - left; out_xywh[1] = v0 - top; out_xywh[2] = rh; out_xywh[3] = rw;

        float px0_f = std::min(pw_max, std::max(0.0f, ((float)u0 + 0.5f) * 0.25f - 0.5f));
        float px1_f = std::min(pw_max, std::max(0.0f, ((float)(u1 - 1) + 0.5f) * 0.25f - 0.5f));
        float py0_f = std::min(ph_max, std::max(0.0f, ((float)v0 + 0.5f) * 0.25f - 0.5f));
        float py1_f = std::min(ph_max, std::max(0.0f, ((float)(v1 - 1) + 0.5f) * 0.25f - 0.5f));
        int x0 = std::max(0, (int)std::floor(px0_f)), x1 = std::min(pw, (int)std::floor(px1_f) + 2);
        int y0 = std::max(0, (int)std::floor(py0_f)), y1 = std::min(ph, (int)std::floor(py1_f) + 2);
        int sw = x1 - x0, sh = y1 - y0;

        size_t need = (size_t)(sh * sw + rw + rh + sh * rw);
        if (ws.size() < need) ws.resize(need);
        float* logits = ws.data();
        float* xs = logits + sh * sw;
        float* ys = xs + rw;
        float* hbuf = ys + rh;

        for (int py = y0; py < y1; ++py) {
            float* lrow = logits + (py - y0) * sw;
            const float* prow = protos_nhwc + (py * pw + x0) * 32;
            for (int px = 0; px < sw; ++px) {
                const float* p = prow + px * 32;
                __m256 dp = _mm256_mul_ps(vc0, _mm256_loadu_ps(p + 0));
                dp = _mm256_fmadd_ps(vc1, _mm256_loadu_ps(p + 8), dp);
                dp = _mm256_fmadd_ps(vc2, _mm256_loadu_ps(p + 16), dp);
                dp = _mm256_fmadd_ps(vc3, _mm256_loadu_ps(p + 24), dp);
                lrow[px] = hsum256_ps(dp);
            }
        }
        for (int i = 0; i < rw; ++i)
            xs[i] = std::min(pw_max, std::max(0.0f, ((float)(u0 + i) + 0.5f) * 0.25f - 0.5f)) - (float)x0;
        for (int j = 0; j < rh; ++j)
            ys[j] = std::min(ph_max, std::max(0.0f, ((float)(v0 + j) + 0.5f) * 0.25f - 0.5f)) - (float)y0;

        // Direct fused threshold > 0.0f on vertical pass!
        for (int j = 0; j < sh; ++j) {
            const float* row = logits + j * sw;
            float* hrow = hbuf + j * rw;
            for (int i = 0; i < rw; ++i) {
                float xv = xs[i];
                int ix0 = (int)std::floor(xv);
                float wx = xv - (float)ix0;
                int ix1 = ix0 + 1;
                float l = ((unsigned)ix0 < (unsigned)sw) ? row[ix0] : 0.0f;
                float r = ((unsigned)ix1 < (unsigned)sw) ? row[ix1] : 0.0f;
                hrow[i] = l * (1.0f - wx) + r * wx;
            }
        }
        for (int j = 0; j < rh; ++j) {
            float yv = ys[j];
            int iy0 = (int)std::floor(yv);
            float wy = yv - (float)iy0;
            int iy1 = iy0 + 1;
            const float* r0 = ((unsigned)iy0 < (unsigned)sh) ? (hbuf + iy0 * rw) : nullptr;
            const float* r1 = ((unsigned)iy1 < (unsigned)sh) ? (hbuf + iy1 * rw) : nullptr;
            uint8_t* drow = out_mask + j * rw;
            float wy0 = 1.0f - wy;
            for (int i = 0; i < rw; ++i) {
                float val = (r0 ? r0[i] : 0.0f) * wy0 + (r1 ? r1[i] : 0.0f) * wy;
                drow[i] = (val > 0.0f) ? 1 : 0;
            }
        }
        return;
    }

    // General letterbox / resize path matching decode_roi_masks lines 95-129
    int ox0 = (u0 <= left) ? 0 : std::max(0, (int)std::floor((((float)(u0 - left - 1) + 0.5f) * ((float)orig_w / (float)scaled_w) - 0.5f)));
    int ox1 = (u1 >= left + scaled_w) ? orig_w : std::min(orig_w, (int)std::ceil((((float)(u1 - left) + 0.5f) * ((float)orig_w / (float)scaled_w) - 0.5f)) + 1);
    int oy0 = (v0 <= top) ? 0 : std::max(0, (int)std::floor((((float)(v0 - top - 1) + 0.5f) * ((float)orig_h / (float)scaled_h) - 0.5f)));
    int oy1 = (v1 >= top + scaled_h) ? orig_h : std::min(orig_h, (int)std::ceil((((float)(v1 - top) + 0.5f) * ((float)orig_h / (float)scaled_h) - 0.5f)) + 1);
    if (ox1 <= ox0 || oy1 <= oy0) {
        out_xywh[0] = 0; out_xywh[1] = 0; out_xywh[2] = 0; out_xywh[3] = 0;
        return;
    }
    int ow = ox1 - ox0, oh = oy1 - oy0;
    out_xywh[0] = ox0; out_xywh[1] = oy0; out_xywh[2] = oh; out_xywh[3] = ow;

    float sx0 = std::min((float)(scaled_w - 1), std::max(0.0f, ((float)ox0 + 0.5f) * ((float)scaled_w / (float)orig_w) - 0.5f));
    float sx1 = std::min((float)(scaled_w - 1), std::max(0.0f, ((float)(ox0 + ow - 1) + 0.5f) * ((float)scaled_w / (float)orig_w) - 0.5f));
    float sy0 = std::min((float)(scaled_h - 1), std::max(0.0f, ((float)oy0 + 0.5f) * ((float)scaled_h / (float)orig_h) - 0.5f));
    float sy1 = std::min((float)(scaled_h - 1), std::max(0.0f, ((float)(oy0 + oh - 1) + 0.5f) * ((float)scaled_h / (float)orig_h) - 0.5f));

    int ax = left + (int)std::floor(sx0);
    int bx = left + std::min(scaled_w, (int)std::floor(sx1) + 2);
    int ay = top + (int)std::floor(sy0);
    int by = top + std::min(scaled_h, (int)std::floor(sy1) + 2);
    int uw = bx - ax, vh = by - ay;

    float px0_est = std::min(pw_max, std::max(0.0f, ((float)ax + 0.5f) * 0.25f - 0.5f));
    float px1_est = std::min(pw_max, std::max(0.0f, ((float)(ax + uw - 1) + 0.5f) * 0.25f - 0.5f));
    float py0_est = std::min(ph_max, std::max(0.0f, ((float)ay + 0.5f) * 0.25f - 0.5f));
    float py1_est = std::min(ph_max, std::max(0.0f, ((float)(ay + vh - 1) + 0.5f) * 0.25f - 0.5f));
    int x0 = std::max(0, (int)std::floor(px0_est)), x1 = std::min(pw, (int)std::floor(px1_est) + 2);
    int y0 = std::max(0, (int)std::floor(py0_est)), y1 = std::min(ph, (int)std::floor(py1_est) + 2);
    int sw = x1 - x0, sh = y1 - y0;

    size_t hbuf_need = (size_t)std::max(sh * uw, vh * ow);
    size_t total_need = (size_t)(ow + oh + uw + vh + sh * sw + vh * uw) + hbuf_need + (size_t)(oh * ow);
    if (ws.size() < total_need) ws.resize(total_need);

    float* sx_c = ws.data();
    float* sy_c = sx_c + ow;
    float* px_abs = sy_c + oh;
    float* py_abs = px_abs + uw;
    float* logits = py_abs + vh;
    float* inter = logits + sh * sw;
    float* hbuf = inter + vh * uw;
    float* out_f = hbuf + hbuf_need;

    for (int i = 0; i < ow; ++i)
        sx_c[i] = std::min((float)(scaled_w - 1), std::max(0.0f, ((float)(ox0 + i) + 0.5f) * ((float)scaled_w / (float)orig_w) - 0.5f));
    for (int j = 0; j < oh; ++j)
        sy_c[j] = std::min((float)(scaled_h - 1), std::max(0.0f, ((float)(oy0 + j) + 0.5f) * ((float)scaled_h / (float)orig_h) - 0.5f));

    for (int i = 0; i < uw; ++i) px_abs[i] = std::min(pw_max, std::max(0.0f, ((float)(ax + i) + 0.5f) * 0.25f - 0.5f));
    for (int j = 0; j < vh; ++j) py_abs[j] = std::min(ph_max, std::max(0.0f, ((float)(ay + j) + 0.5f) * 0.25f - 0.5f));

    for (int py = y0; py < y1; ++py) {
        float* lrow = logits + (py - y0) * sw;
        const float* prow = protos_nhwc + (py * pw + x0) * 32;
        for (int px = 0; px < sw; ++px) {
            const float* p = prow + px * 32;
            __m256 dp = _mm256_mul_ps(vc0, _mm256_loadu_ps(p + 0));
            dp = _mm256_fmadd_ps(vc1, _mm256_loadu_ps(p + 8), dp);
            dp = _mm256_fmadd_ps(vc2, _mm256_loadu_ps(p + 16), dp);
            dp = _mm256_fmadd_ps(vc3, _mm256_loadu_ps(p + 24), dp);
            lrow[px] = hsum256_ps(dp);
        }
    }
    for (int i = 0; i < uw; ++i) px_abs[i] -= (float)x0;
    for (int j = 0; j < vh; ++j) py_abs[j] -= (float)y0;
    sample_separable_2d(logits, sh, sw, px_abs, uw, py_abs, vh, hbuf, inter);

    for (int j = 0; j < vh; ++j) {
        float vy = (float)(ay + j) + 0.5f;
        bool iy_ok = (vy >= by0) && (vy < by1);
        float* irow = inter + j * uw;
        if (!iy_ok) {
            std::memset(irow, 0, uw * sizeof(float));
        } else {
            for (int i = 0; i < uw; ++i) {
                float ux = (float)(ax + i) + 0.5f;
                irow[i] = ((ux >= bx0) && (ux < bx1)) ? sigmoid_scalar(irow[i]) : 0.0f;
            }
        }
    }
    for (int i = 0; i < ow; ++i) sx_c[i] = (sx_c[i] + (float)left) - (float)ax;
    for (int j = 0; j < oh; ++j) sy_c[j] = (sy_c[j] + (float)top) - (float)ay;
    sample_separable_2d(inter, vh, uw, sx_c, ow, sy_c, oh, hbuf, out_f);
    for (int k = 0; k < oh * ow; ++k) out_mask[k] = (out_f[k] > 0.5f) ? 1 : 0;
}

} // anonymous namespace

// ============================================================================
// EXPORTED C ENTRY POINT: SINGLE-CALL END-TO-END CPU INT8 ENGINE
// ============================================================================
#if defined(_WIN32)
#define SPARROW_API extern "C" __declspec(dllexport)
#else
#define SPARROW_API extern "C" __attribute__((visibility("default")))
#endif

SPARROW_API void sparrow_cpu_stop_workers() {
    g_worker_team.close();
}

SPARROW_API int32_t sparrow_cpu_int8_infer(
    const OpDesc* ops,
    int32_t n_ops,
    const TailDesc* td_ptr,
    const uint8_t* blob,
    uint8_t* arena,
    const float* img_nchw,
    int32_t n_threads,
    float confidence,
    float l_floor,
    float solver_floor,
    float cls0_floor,
    int32_t max_modes,
    int32_t pre_cand_cap,
    int32_t decode_masks,
    float sx, float sy, int32_t left, int32_t top,
    int32_t orig_w, int32_t orig_h,
    float* out_dets,          // [100, 6] float32: x1, y1, x2, y2, score, cls
    int32_t* out_roi_xywh,    // [100, 4] int32: rx, ry, rh, rw
    int32_t* out_mask_offs,   // [101] int32: byte offsets into out_mask_buf
    uint8_t* out_mask_buf,    // pre-allocated mask output buffer
    int32_t mask_buf_cap,
    const uint8_t* img_hwc_u8,
    int32_t img_is_bgr
) {
    const TailDesc& td = *td_ptr;
    const int eff_threads = std::max(1, std::min((int)n_threads, 64));
    double gn_sum[64] = {0.0};
    double gn_sq[64] = {0.0};

    const int in_h = (td.in_h > 0) ? td.in_h : 640;
    const int in_w = (td.in_w > 0) ? td.in_w : 640;
    const int pw = in_w >> 2;
    const float inv_w = 1.0f / (float)in_w;
    const float inv_h = 1.0f / (float)in_h;

    const int H_LVL[3] = {in_h >> 3, in_h >> 4, in_h >> 5};
    const int W_LVL[3] = {in_w >> 3, in_w >> 4, in_w >> 5};
    const int A0 = H_LVL[0] * W_LVL[0];
    const int A1 = H_LVL[1] * W_LVL[1];
    const int A2 = H_LVL[2] * W_LVL[2];
    const int OFF_LVL[3] = {0, A0, A0 + A1};
    const int N_ANCH = A0 + A1 + A2;
    const int N_ANCH_EVEN = (N_ANCH + 1) & ~1;
    static constexpr float STRIDE_LVL[3] = {8.0f, 16.0f, 32.0f};
    int32_t n_cand = 0;

    const int C_hid = (td.c_hid > 0) ? td.c_hid : 96;
    const int C_coef = (td.c_coef > 0) ? td.c_coef : 64;
    const int N_cls = (td.num_classes > 0) ? td.num_classes : 80;
    const int cls0_stride = (td.cls0_stride > 0) ? td.cls0_stride : ((N_cls + 15) & ~15);
    const int cr_rows = 100 + N_cls;
    const bool is_f32_trunk = (td.is_float_engine != 0);

    // Carve scratch inside arena at tail_scratch_off (supports any stride-32 shape + up to 1024 pre-NMS candidates):
    uint8_t* sc_base = arena + td.tail_scratch_off;
    int32_t* cand_indices = reinterpret_cast<int32_t*>(sc_base);
    int16_t* stencil_map = reinterpret_cast<int16_t*>(cand_indices + N_ANCH);
    int16_t* cand_map = stencil_map + N_ANCH_EVEN;
    int32_t* stencil_cells = reinterpret_cast<int32_t*>(cand_map + N_ANCH_EVEN);
    float* silu_u_buf = reinterpret_cast<float*>(stencil_cells + 9216);
    float* silu_negu_buf = silu_u_buf + 9216 * C_coef;
    float* dfl0_cand_buf = silu_negu_buf + 1024 * C_coef;

    int32_t n_stencil = 0;
    static thread_local std::vector<CandItem> tl_raw_pool;
    static thread_local std::vector<CandItem> tl_compact_pool;
    if (tl_raw_pool.size() < 2048) tl_raw_pool.resize(2048);
    if (tl_compact_pool.size() < 2048) tl_compact_pool.resize(2048);
    CandItem* raw_pool = tl_raw_pool.data();
    CandItem* compact_pool = tl_compact_pool.data();
    int32_t pool_valid[1024] = {0};
    CandItem modes[256];
    CandItem final_dets[256];
    int32_t n_modes = 0;
    int32_t n_final = 0;

    const float* protos_nhwc = reinterpret_cast<const float*>(arena + td.protos_off);
    const float* gr_ptrs[3] = {
        reinterpret_cast<const float*>(arena + td.gr_off[0]),
        reinterpret_cast<const float*>(arena + td.gr_off[1]),
        reinterpret_cast<const float*>(arena + td.gr_off[2]),
    };

    // ONE SINGLE PERSISTENT SPIN-BARRIER TEAM FOR TRUNK + STENCIL + VERNIER + SOLVER!
    const unsigned hw_conc = std::thread::hardware_concurrency();
    const int spin_lim = (hw_conc > 0 && hw_conc < (unsigned)(eff_threads + 2)) ? 512 : 4096;
    SpinBarrier bar;
    bar.init(eff_threads, spin_lim);
    alignas(64) std::atomic<int> mode_cursor{0};
    alignas(64) std::atomic<int> mask_cursor{0};

    auto frame_job = [&](int tid, int nth) {
        // 1. Execute Trunk Instruction Tape
        for (int32_t i = 0; i < n_ops; ++i) {
            const OpDesc& op = ops[i];
            switch (op.kind) {
#if defined(__x86_64__) || defined(_M_X64) || defined(__amd64__)
                case OP_STEM0:            exec_stem0_omp(op, blob, arena, img_nchw, img_hwc_u8, img_is_bgr, tid, nth, bar); break;
                case OP_PW_VNNI:          exec_pw_vnni_omp(op, blob, arena, tid, nth, bar); break;
                case OP_CONV3X3_VNNI:     exec_conv3x3_vnni_omp(op, blob, arena, tid, nth, bar); break;
                case OP_CONV2X2_S2_VNNI:  exec_conv2x2_s2_vnni_omp(op, blob, arena, tid, nth, bar); break;
                case OP_DW_I16:           exec_dw_i16_omp(op, blob, arena, tid, nth, bar); break;
                case OP_GN_POOL:          exec_gn_pool_omp(op, blob, arena, gn_sum, gn_sq, tid, nth, bar); break;
                case OP_ROPE_ATTN:        exec_rope_attn_omp(op, blob, arena, tid, nth, bar); break;
                case OP_ADD_UP2X:         exec_add_up2x_omp(op, arena, tid, nth, bar); break;
#endif
                case OP_STEM0_F32:        exec_stem0_f32_omp(op, blob, arena, img_nchw, img_hwc_u8, img_is_bgr, tid, nth, bar); break;
                case OP_PW_F16C:          exec_pw_f16c_omp(op, blob, arena, tid, nth, bar); break;
                case OP_CONV3X3_F16C:     exec_conv3x3_f16c_omp(op, blob, arena, tid, nth, bar); break;
                case OP_CONV2X2_S2_F16C:  exec_conv2x2_s2_f16c_omp(op, blob, arena, tid, nth, bar); break;
                case OP_DW_F32:           exec_dw_f32_omp(op, blob, arena, tid, nth, bar); break;
                case OP_GN_POOL_F32:      exec_gn_pool_f32_omp(op, arena, gn_sum, gn_sq, tid, nth, bar); break;
                case OP_ROPE_ATTN_F32:    exec_rope_attn_f32_omp(op, blob, arena, tid, nth, bar); break;
                case OP_ADD_UP2X_F32:     exec_add_up2x_f32_omp(op, arena, tid, nth, bar); break;
                case OP_DWPW_F16C:        exec_dwpw_f16c_omp(op, blob, arena, tid, nth, bar); break;
                case OP_PW_DYN_I8:        exec_pw_dyn_i8_omp(op, blob, arena, tid, nth, bar); break;
                case OP_CONV3X3_DYN_I8:   exec_conv3x3_dyn_i8_omp(op, blob, arena, tid, nth, bar); break;
                case OP_CONV2X2_S2_DYN_I8: exec_conv2x2_s2_dyn_i8_omp(op, blob, arena, tid, nth, bar); break;
                case OP_DWPW_DYN_I8:      exec_dwpw_dyn_i8_omp(op, blob, arena, tid, nth, bar); break;
            }
        }

        // 2. Single-thread <15 us certified cls0_max scan + 3x3 stencil construction
        if (tid == 0) {
            const float* cmax = reinterpret_cast<const float*>(arena + td.cls0_max_off);
            const int eff_cap = std::min((int)pre_cand_cap, 1024);
            int cnt = 0;
            for (int a = 0; a < N_ANCH; ++a) {
                if (cmax[a] >= cls0_floor) cand_indices[cnt++] = a;
            }
            if (cnt > eff_cap) {
                std::nth_element(cand_indices, cand_indices + eff_cap, cand_indices + cnt, [&](int a, int b) {
                    return cmax[a] > cmax[b];
                });
                cnt = eff_cap;
                std::sort(cand_indices, cand_indices + cnt);
            }
            n_cand = cnt;
            if (n_cand == 0) {
                out_mask_offs[0] = 0;
            }

            if (n_cand > 0) {
                std::memset(stencil_map, -1, (size_t)N_ANCH * sizeof(int16_t));
                std::memset(cand_map, -1, (size_t)N_ANCH * sizeof(int16_t));
                int st_cnt = 0;
                for (int ci = 0; ci < n_cand; ++ci) {
                    int a = cand_indices[ci];
                    cand_map[a] = (int16_t)ci;
                    int l = (a < OFF_LVL[1]) ? 0 : (a < OFF_LVL[2] ? 1 : 2);
                    int loc = a - OFF_LVL[l];
                    int H = H_LVL[l], W = W_LVL[l];
                    int y = loc / W, x = loc - y * W;
                    for (int dy = -1; dy <= 1; ++dy) {
                        int ny = y + dy;
                        if ((unsigned)ny >= (unsigned)H) continue;
                        for (int dx = -1; dx <= 1; ++dx) {
                            int nx = x + dx;
                            if ((unsigned)nx >= (unsigned)W) continue;
                            int ga = OFF_LVL[l] + ny * W + nx;
                            if (stencil_map[ga] < 0) {
                                stencil_map[ga] = (int16_t)st_cnt;
                                stencil_cells[st_cnt++] = ga;
                            }
                        }
                    }
                }
                n_stencil = st_cnt;
            }
        }
        bar.wait();

        if (n_cand > 0) {
            // 3. Parallel Sparse Stencil u_coef evaluation
            int si0, si1;
            split_range(n_stencil, tid, nth, si0, si1);
            for (int si = si0; si < si1; ++si) {
                int ga = stencil_cells[si];
                int l = (ga < OFF_LVL[1]) ? 0 : (ga < OFF_LVL[2] ? 1 : 2);
                int loc = ga - OFF_LVL[l];
                int W = W_LVL[l];
                int y = loc / W, x = loc - y * W;

                alignas(32) float ct_buf[256], gt_buf[256], dfl0[64], u_coef[256], pp32[32];
                const float* ct_f = nullptr;
                const float* gt_f = nullptr;
                if (is_f32_trunk) {
                    ct_f = reinterpret_cast<const float*>(arena + td.ct_off[l]) + loc * C_hid;
                    gt_f = reinterpret_cast<const float*>(arena + td.gt_off[l]) + loc * C_hid;
                } else {
                    dequant_u8_chid_to_f32(arena + td.ct_off[l] + loc * C_hid, td.ct_scale[l], td.ct_zp[l], ct_buf, C_hid);
                    dequant_u8_chid_to_f32(arena + td.gt_off[l] + loc * C_hid, td.gt_scale[l], td.gt_zp[l], gt_buf, C_hid);
                    ct_f = ct_buf;
                    gt_f = gt_buf;
                }

                // dfl0(gt_f)
                gemv_f32_avx2(
                    reinterpret_cast<const float*>(blob + td.w_dfl0_off[l]),
                    reinterpret_cast<const float*>(blob + td.b_dfl0_off[l]),
                    gt_f, dfl0, 64, C_hid, false
                );
                int16_t ci_slot = cand_map[ga];
                if (ci_slot >= 0) {
                    std::memcpy(dfl0_cand_buf + ci_slot * 64, dfl0, 64 * sizeof(float));
                }

                float dist0[4];
                softmax16_dot_proj(dfl0, dist0);
                float st_f = STRIDE_LVL[l];
                const float* ctr = reinterpret_cast<const float*>(blob + td.center_off[l]) + loc * 2;
                float d0 = dist0[0] * td.box_scale[l * 4 + 0] * st_f;
                float d1 = dist0[1] * td.box_scale[l * 4 + 1] * st_f;
                float d2 = dist0[2] * td.box_scale[l * 4 + 2] * st_f;
                float d3 = dist0[3] * td.box_scale[l * 4 + 3] * st_f;
                float x1_0 = ctr[0] - d0, y1_0 = ctr[1] - d1;
                float x2_0 = ctr[0] + d2, y2_0 = ctr[1] + d3;

                float xc = (x1_0 + x2_0) * inv_w - 1.0f;
                float yc = (y1_0 + y2_0) * inv_h - 1.0f;
                float bw = std::min(2.0f, std::max(1.0e-3f, (x2_0 - x1_0) * inv_w));
                float bh = std::min(2.0f, std::max(1.0e-3f, (y2_0 - y1_0) * inv_h));
                float geom8[8] = {
                    xc, yc, bw, bh,
                    xc * xc - (1.0f / 3.0f),
                    yc * yc - (1.0f / 3.0f),
                    xc * yc,
                    std::sqrt(bw * bh)
                };

                // Exact associative avg_pool2d on NHWC protos [ph, pw, 32]
                int ps = 2 << l; // 2, 4, 8
                __m256 ps0 = _mm256_setzero_ps(), ps1 = _mm256_setzero_ps();
                __m256 ps2 = _mm256_setzero_ps(), ps3 = _mm256_setzero_ps();
                for (int py = y * ps; py < (y + 1) * ps; ++py) {
                    const float* prow = protos_nhwc + (py * pw + x * ps) * 32;
                    for (int px = 0; px < ps; ++px) {
                        const float* p = prow + px * 32;
                        ps0 = _mm256_add_ps(ps0, _mm256_loadu_ps(p + 0));
                        ps1 = _mm256_add_ps(ps1, _mm256_loadu_ps(p + 8));
                        ps2 = _mm256_add_ps(ps2, _mm256_loadu_ps(p + 16));
                        ps3 = _mm256_add_ps(ps3, _mm256_loadu_ps(p + 24));
                    }
                }
                __m256 inv_area = _mm256_set1_ps(1.0f / (float)(ps * ps));
                _mm256_store_ps(pp32 + 0,  _mm256_mul_ps(ps0, inv_area));
                _mm256_store_ps(pp32 + 8,  _mm256_mul_ps(ps1, inv_area));
                _mm256_store_ps(pp32 + 16, _mm256_mul_ps(ps2, inv_area));
                _mm256_store_ps(pp32 + 24, _mm256_mul_ps(ps3, inv_area));

                // u_coef = cbase_cls(ct) + cbase_geo(gt) + coef_proto_bn(pp32) + xy_bias0 + w_cm8(geom8)
                gemv_f32_avx2(
                    reinterpret_cast<const float*>(blob + td.w_cbc_off[l]),
                    reinterpret_cast<const float*>(blob + td.b_cbc_off[l]),
                    ct_f, u_coef, C_coef, C_hid, false
                );
                gemv_add_f32_avx2(reinterpret_cast<const float*>(blob + td.w_cbg_off[l]), nullptr, gt_f, u_coef, C_coef, C_hid);
                gemv_add_f32_avx2(reinterpret_cast<const float*>(blob + td.w_cpb_off[l]), nullptr, pp32, u_coef, C_coef, 32);
                gemv_add_f32_avx2(reinterpret_cast<const float*>(blob + td.w_cm8_off[l]), nullptr, geom8, u_coef, C_coef, 8);

                const float* xyb = reinterpret_cast<const float*>(blob + td.xy_bias_off[l]) + loc * C_coef;
                float* dst_su = silu_u_buf + si * C_coef;
                for (int c = 0; c < C_coef; c += 8) {
                    __m256 u = _mm256_add_ps(_mm256_load_ps(u_coef + c), _mm256_loadu_ps(xyb + c));
                    __m256 su = fast_silu_nr_avx2(u);
                    _mm256_storeu_ps(dst_su + c, su);
                    if (td.has_dual_silu_coef && ci_slot >= 0) {
                        // Exact identity: SiLU(-u) == SiLU(u) - u!
                        _mm256_storeu_ps(silu_negu_buf + ci_slot * C_coef + c, _mm256_sub_ps(su, u));
                    }
                }
            }
            bar.wait();

            // 4. Parallel Candidate coef_spatial + coef_readout + Stage-1 fg_gate + Sparse Box Decode
            const int k_cls = (confidence < 0.1f && N_cls > 1) ? 2 : 1;
            std::vector<float> cr_heap;
            if (cr_rows > 612) cr_heap.resize((size_t)cr_rows);
            int ci0, ci1;
            split_range(n_cand, tid, nth, ci0, ci1);
            for (int ci = ci0; ci < ci1; ++ci) {
                int ga = cand_indices[ci];
                int l = (ga < OFF_LVL[1]) ? 0 : (ga < OFF_LVL[2] ? 1 : 2);
                int loc = ga - OFF_LVL[l];
                int H = H_LVL[l], W = W_LVL[l];
                int y = loc / W, x = loc - y * W;

                const float* dw_w = reinterpret_cast<const float*>(blob + td.cs_dw_w_off[l]); // [9, C_coef]
                const float* dw_b = reinterpret_cast<const float*>(blob + td.cs_dw_b_off[l]); // [C_coef]
                alignas(32) float dw_out[256];
                for (int c = 0; c < C_coef; c += 8) _mm256_store_ps(dw_out + c, _mm256_loadu_ps(dw_b + c));

                for (int dy = -1; dy <= 1; ++dy) {
                    int ny = y + dy;
                    if ((unsigned)ny >= (unsigned)H) continue;
                    for (int dx = -1; dx <= 1; ++dx) {
                        int nx = x + dx;
                        if ((unsigned)nx >= (unsigned)W) continue;
                        int st_idx = stencil_map[OFF_LVL[l] + ny * W + nx];
                        const float* su = silu_u_buf + st_idx * C_coef;
                        const float* wt = dw_w + ((dy + 1) * 3 + (dx + 1)) * C_coef;
                        for (int c = 0; c < C_coef; c += 8) {
                            _mm256_store_ps(dw_out + c, _mm256_fmadd_ps(_mm256_loadu_ps(su + c), _mm256_loadu_ps(wt + c), _mm256_load_ps(dw_out + c)));
                        }
                    }
                }
                for (int c = 0; c < C_coef; c += 8) _mm256_store_ps(dw_out + c, fast_silu_nr_avx2(_mm256_load_ps(dw_out + c)));

                alignas(32) float coef_hid[256];
                gemv_f32_avx2(
                    reinterpret_cast<const float*>(blob + td.cs_pw_w_off[l]),
                    reinterpret_cast<const float*>(blob + td.cs_pw_b_off[l]),
                    dw_out, coef_hid, C_coef, C_coef, false
                );
                const float* center_su = silu_u_buf + stencil_map[ga] * C_coef;
                for (int c = 0; c < C_coef; c += 8) {
                    _mm256_store_ps(coef_hid + c, _mm256_add_ps(_mm256_load_ps(coef_hid + c), _mm256_loadu_ps(center_su + c)));
                }

                alignas(32) float cr_stack[612];
                float* cr_out = (cr_rows <= 612) ? cr_stack : cr_heap.data();
                gemv_f32_avx2(
                    reinterpret_cast<const float*>(blob + td.cr_w_off[l]),
                    reinterpret_cast<const float*>(blob + td.cr_b_off[l]),
                    coef_hid, cr_out, cr_rows, C_coef, false
                );

                // Check exact Stage-1 fg_gate on cls_aligned = cls0 + cr_out[32..32+N_cls-1]
                const float* cls0_row = reinterpret_cast<const float*>(arena + td.cls0_off[l]) + loc * cls0_stride;
                float best1 = -1.0e30f, best2 = -1.0e30f;
                int cls1 = 0, cls2 = 0;
                for (int c = 0; c < N_cls; ++c) {
                    float cl = cls0_row[c] + cr_out[32 + c];
                    if (cl > best1) { best2 = best1; cls2 = cls1; best1 = cl; cls1 = c; }
                    else if (cl > best2) { best2 = cl; cls2 = c; }
                }
                if (best1 < l_floor) {
                    pool_valid[ci] = 0;
                    continue;
                }

                // Decode aligned box ONLY for candidates surviving exact Stage-1 fg_gate!
                alignas(32) float dfl_al[64];
                const float* dfl0_s = dfl0_cand_buf + ci * 64;
                const float* cr_dfl = cr_out + 32 + N_cls;
                for (int c = 0; c < 64; c += 8) {
                    _mm256_store_ps(dfl_al + c, _mm256_add_ps(_mm256_loadu_ps(dfl0_s + c), _mm256_loadu_ps(cr_dfl + c)));
                }
                float dist[4];
                softmax16_dot_proj(dfl_al, dist);
                float st_f = STRIDE_LVL[l];
                const float* ctr = reinterpret_cast<const float*>(blob + td.center_off[l]) + loc * 2;
                const int fine_off = 96 + N_cls;
                float f0 = std::tanh(cr_out[fine_off + 0]), f1 = std::tanh(cr_out[fine_off + 1]);
                float f2 = std::tanh(cr_out[fine_off + 2]), f3 = std::tanh(cr_out[fine_off + 3]);
                float bx0 = ctr[0] - (dist[0] * td.box_scale[l * 4 + 0] + f0) * st_f;
                float by0 = ctr[1] - (dist[1] * td.box_scale[l * 4 + 1] + f1) * st_f;
                float bx1 = ctr[0] + (dist[2] * td.box_scale[l * 4 + 2] + f2) * st_f;
                float by1 = ctr[1] + (dist[3] * td.box_scale[l * 4 + 3] + f3) * st_f;

                float coef_al[32];
                std::memcpy(coef_al, cr_out, 32 * sizeof(float));
                if (td.has_dual_silu_coef && td.cneg_w_off[l] >= 0) {
                    gemv_add_f32_avx2(
                        reinterpret_cast<const float*>(blob + td.cneg_w_off[l]),
                        reinterpret_cast<const float*>(blob + td.cneg_b_off[l]),
                        silu_negu_buf + ci * C_coef, coef_al, 32, C_coef
                    );
                }

                CandItem& item0 = raw_pool[ci * k_cls];
                item0.box[0] = bx0; item0.box[1] = by0; item0.box[2] = bx1; item0.box[3] = by1;
                item0.logit = best1;
                item0.score = sigmoid_scalar(best1);
                item0.cls = cls1;
                item0.lvl = l;
                std::memcpy(item0.coef, coef_al, 32 * sizeof(float));

                if (k_cls == 2) {
                    CandItem& item1 = raw_pool[ci * 2 + 1];
                    item1 = item0;
                    item1.logit = best2;
                    item1.score = sigmoid_scalar(best2);
                    item1.cls = cls2;
                }
                pool_valid[ci] = k_cls;
            }
            bar.wait();

            // 5. Prune only near-duplicate grid cells (>0.85 IoU) without premature pre-Vernier box voting
            if (tid == 0) {
                int np = 0;
                for (int ci = 0; ci < n_cand; ++ci) {
                    int cnt_i = pool_valid[ci];
                    for (int r = 0; r < cnt_i; ++r) {
                        compact_pool[np++] = raw_pool[ci * k_cls + r];
                    }
                }
                const int eff_modes = std::max(1, std::min((int)max_modes, 256));
                const float mode_iou = std::min(0.98f, std::max(0.85f, td.nms_iou));
                n_modes = run_nms_vote(compact_pool, np, mode_iou, eff_modes, -1.0f, 4.0f, modes);
                // Re-derive m_logits0 from m_scores0 matching FovealWavefrontRunner line 5449
                for (int m = 0; m < n_modes; ++m) {
                    float sc = std::min(1.0f - 1.0e-6f, std::max(1.0e-6f, modes[m].score));
                    modes[m].logit = std::log(sc / (1.0f - sc));
                }
                mode_cursor.store(0, std::memory_order_relaxed);
            }
            bar.wait();

            // 6. Parallel Per-Mode Fused 2-Pass Vernier + Stage-2 Gate + Optional 2-Pass BoxProtoSolver!
            if (n_modes > 0) {
                for (;;) {
                    int m = mode_cursor.fetch_add(1, std::memory_order_relaxed);
                    if (m >= n_modes) break;
                    refine_single_mode_f32(modes[m], td, blob, protos_nhwc, gr_ptrs, solver_floor, in_h, in_w, (decode_masks != 0));
                }
                bar.wait();
            }

            // 7. Final confidence filter + post-Vernier nms_vote (or raw refined hypotheses when decode_masks == 2)
            if (tid == 0) {
                CandItem kept_modes[256];
                int nk = 0;
                for (int m = 0; m < n_modes; ++m) {
                    if (modes[m].score >= confidence) kept_modes[nk++] = modes[m];
                }
                if (decode_masks == 2) {
                    n_final = nk;
                    for (int i = 0; i < nk; ++i) {
                        out_dets[i * 38 + 0] = kept_modes[i].box[0];
                        out_dets[i * 38 + 1] = kept_modes[i].box[1];
                        out_dets[i * 38 + 2] = kept_modes[i].box[2];
                        out_dets[i * 38 + 3] = kept_modes[i].box[3];
                        out_dets[i * 38 + 4] = kept_modes[i].score;
                        out_dets[i * 38 + 5] = (float)kept_modes[i].cls;
                        std::memcpy(out_dets + i * 38 + 6, kept_modes[i].coef, 32 * sizeof(float));
                    }
                    out_mask_offs[0] = 0;
                } else {
                    if (nk == 1) {
                        final_dets[0] = kept_modes[0];
                        n_final = 1;
                    } else if (nk > 1) {
                        n_final = run_nms_vote(kept_modes, nk, td.nms_iou, 100, 0.65f, 4.0f, final_dets);
                    } else {
                        n_final = 0;
                    }

                    int32_t cur_byte = 0;
                    for (int i = 0; i < n_final; ++i) {
                        out_dets[i * 6 + 0] = final_dets[i].box[0];
                        out_dets[i * 6 + 1] = final_dets[i].box[1];
                        out_dets[i * 6 + 2] = final_dets[i].box[2];
                        out_dets[i * 6 + 3] = final_dets[i].box[3];
                        out_dets[i * 6 + 4] = final_dets[i].score;
                        out_dets[i * 6 + 5] = (float)final_dets[i].cls;
                        out_mask_offs[i] = cur_byte;
                        if (decode_masks == 1) {
                            const int scaled_w = (int)std::lround((double)orig_w * (double)sx);
                            const int scaled_h = (int)std::lround((double)orig_h * (double)sy);
                            int u0 = std::max(left, (int)std::ceil(final_dets[i].box[0] - 0.5f));
                            int u1 = std::min(left + scaled_w, (int)std::ceil(final_dets[i].box[2] - 0.5f));
                            int v0 = std::max(top, (int)std::ceil(final_dets[i].box[1] - 0.5f));
                            int v1 = std::min(top + scaled_h, (int)std::ceil(final_dets[i].box[3] - 0.5f));
                            int rh = 0, rw = 0;
                            if (u1 > u0 && v1 > v0) {
                                if (scaled_w == orig_w && scaled_h == orig_h) {
                                    rw = u1 - u0; rh = v1 - v0;
                                } else {
                                    int ox0 = (u0 <= left) ? 0 : std::max(0, (int)std::floor((((float)(u0 - left - 1) + 0.5f) * ((float)orig_w / (float)scaled_w) - 0.5f)));
                                    int ox1 = (u1 >= left + scaled_w) ? orig_w : std::min(orig_w, (int)std::ceil((((float)(u1 - left) + 0.5f) * ((float)orig_w / (float)scaled_w) - 0.5f)) + 1);
                                    int oy0 = (v0 <= top) ? 0 : std::max(0, (int)std::floor((((float)(v0 - top - 1) + 0.5f) * ((float)orig_h / (float)scaled_h) - 0.5f)));
                                    int oy1 = (v1 >= top + scaled_h) ? orig_h : std::min(orig_h, (int)std::ceil((((float)(v1 - top) + 0.5f) * ((float)orig_h / (float)scaled_h) - 0.5f)) + 1);
                                    if (ox1 > ox0 && oy1 > oy0) { rw = ox1 - ox0; rh = oy1 - oy0; }
                                }
                            }
                            cur_byte += rh * rw;
                        }
                    }
                    out_mask_offs[n_final] = cur_byte;
                }
                mask_cursor.store(0, std::memory_order_relaxed);
            }
            bar.wait();

            // 8. Parallel Tight-ROI Mask Decoding across surviving detections!
            if (decode_masks == 1 && n_final > 0 && out_mask_offs[n_final] <= mask_buf_cap) {
                std::vector<float> mask_ws;
                for (;;) {
                    int i = mask_cursor.fetch_add(1, std::memory_order_relaxed);
                    if (i >= n_final) break;
                    decode_one_roi_mask(
                        final_dets[i].coef, final_dets[i].box, protos_nhwc, in_h, in_w,
                        sx, sy, left, top, orig_w, orig_h,
                        out_roi_xywh + i * 4,
                        out_mask_buf + out_mask_offs[i],
                        mask_ws
                    );
                }
                bar.wait();
            }
        }
    };

    g_worker_team.run(eff_threads, frame_job);

    return n_final;
}

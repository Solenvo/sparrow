#include <android/bitmap.h>
#include <jni.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#include "tensorflow/lite/builtin_ops.h"
#include "tensorflow/lite/core/c/common.h"
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#define METHOD() extern "C" JNIEXPORT
#define API(fn) Java_com_solenvo_sparrow_LiteSession_##fn

// A read-only second delegate. Detect a driver which was created successfully
// but left the convolutions or even the entire graph on the CPU.
struct Inspect {
    TfLiteDelegate delegate{};
    int executed = -1, regions = 0, conv = 0, mm = 0, constants = 0;
    Inspect() {
        delegate.data_ = this;
        delegate.Prepare = [](TfLiteContext* ctx, TfLiteDelegate* d) -> TfLiteStatus {
            auto* p = static_cast<Inspect*>(d->data_);
            TfLiteIntArray* plan = nullptr;
            if (ctx->GetExecutionPlan(ctx, &plan) != kTfLiteOk) return kTfLiteError;
            p->executed = plan->size;
            p->regions = p->conv = p->mm = p->constants = 0;
            for (int j = 0; j < plan->size; ++j) {
                TfLiteNode* n = nullptr;
                TfLiteRegistration* r = nullptr;
                if (ctx->GetNodeAndRegistration(ctx, plan->data[j], &n, &r) != kTfLiteOk || !r)
                    return kTfLiteError;
                int k = r->builtin_code;
                p->regions += k == kTfLiteBuiltinDelegate;
                p->conv += k == kTfLiteBuiltinConv2d || k == kTfLiteBuiltinDepthwiseConv2d;
                p->mm += k == kTfLiteBuiltinBatchMatmul;
                p->constants += k == kTfLiteBuiltinDequantize;
            }
            return kTfLiteOk;
        };
    }
};
METHOD() jlong JNICALL API(newInspector)(JNIEnv*, jclass) {
    return reinterpret_cast<jlong>(new Inspect);
}
METHOD() jintArray JNICALL API(readInspector)(JNIEnv* env, jclass, jlong ptr) {
    auto* p = reinterpret_cast<Inspect*>(ptr);
    auto a = env->NewIntArray(5);
    int fields[] = {p->executed, p->regions, p->conv, p->mm, p->constants};
    if (a) env->SetIntArrayRegion(a, 0, 5, fields);
    return a;
}
METHOD() void JNICALL API(closeInspector)(JNIEnv*, jclass, jlong ptr) {
    delete reinterpret_cast<Inspect*>(ptr);
}
static float* direct(JNIEnv* e, jobject x, int64_t n) {
    if (!x || n <= 0 || e->GetDirectBufferCapacity(x) < n * 4) return nullptr;
    return static_cast<float*>(e->GetDirectBufferAddress(x));
}
static void fail(JNIEnv* e) {
    if (!e->ExceptionCheck())
        e->ThrowNew(e->FindClass("java/lang/IllegalArgumentException"),
                    "Incompatible Sparrow buffers");
}
// The canvas does rotation, filtering and letterboxing. Consume its pixels directly,
// avoiding getPixels(), a second float[] and any CHW transpose. Match /255f rounding.
METHOD() void JNICALL API(pixels)(JNIEnv* e, jclass, jobject bitmap, jobject rgb) {
    AndroidBitmapInfo info{};
    if (AndroidBitmap_getInfo(e, bitmap, &info) || info.format != ANDROID_BITMAP_FORMAT_RGBA_8888 ||
        info.width > 4096 || info.height > 4096)
        return fail(e);
    auto* out = direct(e, rgb, 3 * info.width * info.height);
    void* raw = nullptr;
    if (!out || AndroidBitmap_lockPixels(e, bitmap, &raw)) return fail(e);
    for (uint32_t y = 0; y < info.height; ++y) {
        auto* src = static_cast<uint8_t*>(raw) + y * info.stride;
        uint32_t i = 0;
#if defined(__aarch64__)
        const float32x4_t divisor = vdupq_n_f32(255.0f);
        for (; i + 8 <= info.width; i += 8) {
            uint8x8x4_t a = vld4_u8(src + 4 * i);
            float32x4x3_t lo, hi;
            for (int c = 0; c < 3; c++) {
                auto p = vmovl_u8(a.val[c]);
                lo.val[c] = vdivq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(p))), divisor);
                hi.val[c] = vdivq_f32(vcvtq_f32_u32(vmovl_high_u16(p)), divisor);
            }
            vst3q_f32(out, lo);
            vst3q_f32(out + 12, hi);
            out += 24;
        }
#endif
        for (; i < info.width; ++i)
            for (unsigned c = 0; c < 3; ++c) *out++ = float(src[4 * i + c]) / 255.0f;
    }
    AndroidBitmap_unlockPixels(e, bitmap);
}
struct Record {
    int idx, cls;
    float score;
};
struct Box {
    float x, y, r, b, score, cls, idx;

    bool overlaps(const Box& other, float cutoff) const {
        if (other.cls != cls) return false;
        float w = std::min(r, other.r) - std::max(x, other.x);
        float h = std::min(b, other.b) - std::max(y, other.y);
        if (w <= 0 || h <= 0) return false;
        float u = (r - x) * (b - y) + (other.r - other.x) * (other.b - other.y) - w * h;
        return w * h > cutoff * u;
    }
};
static_assert(sizeof(Box) == 7 * sizeof(float));

// Average only the 32 coefficients. The dense decoder in core uses the same vote.
static void poolMask(const Box& best, const std::vector<Box>& candidates,
                     const float* coeff, float* mixed) {
    std::copy_n(coeff + int(best.idx) * 32, 32, mixed);
    if (best.score == 0) return;
    float total = 1.f;
    for (const auto& c : candidates) {
        if (c.idx == best.idx || !best.overlaps(c, .70f)) continue;
        float ratio = c.score / best.score;
        float weight = ratio * ratio;
        const auto* src = coeff + int(c.idx) * 32;
        for (int k = 0; k < 32; ++k) mixed[k] += weight * src[k];
        total += weight;
    }
    for (int k = 0; k < 32; ++k) mixed[k] /= total;
}

METHOD()
jint JNICALL API(selectInstances)(JNIEnv* e, jclass, jobject coords, jobject scores, jint count,
                                  jint classes, jint left, jint top, jfloat sx, jfloat sy,
                                  jint iw, jint ih, jfloat threshold, jfloatArray result,
                                  jobject coeff, jobject pooled) {
    if (count <= 0 || count > 100000 || classes <= 0 || classes > 1024 ||
        e->GetArrayLength(result) < 700) {
        fail(e);
        return 0;
    }
    auto* boxes = direct(e, coords, count * 4);
    auto* s = direct(e, scores, count * classes);
    auto* weights = coeff ? direct(e, coeff, count * 32) : nullptr;
    auto* mixed = pooled ? direct(e, pooled, 100 * 32) : nullptr;
    if (!boxes || !s || ((coeff || pooled) && (!weights || !mixed))) {
        fail(e);
        return 0;
    }
    std::vector<Record> hits;
    hits.reserve(128);
    for (int i = 0; i < count; ++i, s += classes) {
#if defined(__aarch64__)
        if (classes == 80) {
            float32x4_t m0 = vdupq_n_f32(-1.f), m1 = m0, m2 = m0, m3 = m0;
            for (int j = 0; j < 80; j += 16) {
                m0 = vmaxq_f32(m0, vld1q_f32(s + j));
                m1 = vmaxq_f32(m1, vld1q_f32(s + j + 4));
                m2 = vmaxq_f32(m2, vld1q_f32(s + j + 8));
                m3 = vmaxq_f32(m3, vld1q_f32(s + j + 12));
            }
            if (vmaxvq_f32(vmaxq_f32(vmaxq_f32(m0, m1), vmaxq_f32(m2, m3))) < threshold) continue;
        }
#endif
        int cls = 0;
        float best = -1;
        for (int j = 0; j < classes; ++j)
            if (s[j] > best && s[j] <= 1) {
                best = s[j];
                cls = j;
            }
        if (best >= threshold) hits.push_back({i, cls, best});
    }
    const size_t limit = std::min<size_t>(640, hits.size());
    std::partial_sort(hits.begin(), hits.begin() + limit, hits.end(), [](Record a, Record b) {
        return a.score != b.score ? a.score > b.score : a.idx < b.idx;
    });
    Box kept[100];
    std::vector<Box> candidates;
    if (mixed) candidates.reserve(limit);
    int n = 0;
    for (size_t i = 0; i < limit; ++i) {
        auto c = hits[i];
        auto* d = boxes + 4 * c.idx;
        if (!std::isfinite(d[0]) || !std::isfinite(d[1]) || !std::isfinite(d[2]) ||
            !std::isfinite(d[3]))
            continue;
        Box a{std::max(0.f, (d[0] - left) / sx),
              std::max(0.f, (d[1] - top) / sy),
              std::min(float(iw), (d[2] - left) / sx),
              std::min(float(ih), (d[3] - top) / sy),
              c.score,
              float(c.cls),
              float(c.idx)};
        if (a.x >= a.r || a.y >= a.b) continue;
        if (mixed) candidates.push_back(a);
        if (n == 100) continue;
        bool skip = false;
        for (int j = 0; j < n; ++j) {
            if (a.overlaps(kept[j], .65f)) {
                skip = true;
                break;
            }
        }
        if (!skip) kept[n++] = a;
        if (n == 100 && !mixed) break;
    }
    if (mixed) {
        for (int j = 0; j < n; ++j) poolMask(kept[j], candidates, weights, mixed + j * 32);
    }
    if (n) e->SetFloatArrayRegion(result, 0, 7 * n, reinterpret_cast<float*>(kept));
    return n;
}
METHOD()
jfloatArray JNICALL API(mask)(JNIEnv* e, jclass, jobject coeff, jobject proto, jint anchor,
                              jint width, jint height, jint l, jint t, jint r, jint b) {
    if (anchor < 0 || anchor >= 100000 || width > 1024 || height > 1024 || l < 0 || t < 0 ||
        r > width || b > height || l >= r || t >= b) {
        fail(e);
        return nullptr;
    }
    auto* weights = direct(e, coeff, (anchor + 1) * 32);
    auto* grid = direct(e, proto, width * height * 32);
    if (!weights || !grid) {
        fail(e);
        return nullptr;
    }
    weights += anchor * 32;
    int len = (b - t) * (r - l);
    auto output = e->NewFloatArray(len);
    if (!output) return nullptr;
    auto* out = e->GetFloatArrayElements(output, nullptr);
    if (!out) return nullptr;
    int j = 0;
    for (int y = t; y < b; ++y) {
        auto* p = grid + (y * width + l) * 32;
        for (int x = l; x < r; ++x, p += 32) {
#if defined(__aarch64__)
            auto a = vdupq_n_f32(0.f), b0 = a, c = a, d = a;
            for (int k = 0; k < 32; k += 16) {
                a = vfmaq_f32(a, vld1q_f32(p + k), vld1q_f32(weights + k));
                b0 = vfmaq_f32(b0, vld1q_f32(p + k + 4), vld1q_f32(weights + k + 4));
                c = vfmaq_f32(c, vld1q_f32(p + k + 8), vld1q_f32(weights + k + 8));
                d = vfmaq_f32(d, vld1q_f32(p + k + 12), vld1q_f32(weights + k + 12));
            }
            float z = vaddvq_f32(vaddq_f32(vaddq_f32(a, b0), vaddq_f32(c, d)));
#else
            float z = 0.f;
            for (int k = 0; k < 32; ++k) z += weights[k] * p[k];
#endif
            out[j++] = 1.f / (1.f + std::exp(-z));
        }
    }
    e->ReleaseFloatArrayElements(output, out, 0);
    return output;
}

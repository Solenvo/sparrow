// Decode the packaged model into a preallocated direct buffer. All fields are bounded.
// The caller checks SHA-256 against the baked-in model identity before using LiteRT.
#include <zlib.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace {
uint32_t read32(const uint8_t* b) {
    return (uint32_t(b[0]) << 24) | (uint32_t(b[1]) << 16) | (uint32_t(b[2]) << 8) | b[3];
}
template <class Word>
void reconstruct(const uint8_t* from, uint8_t* to, size_t words, unsigned channels,
                 unsigned degree) {
    const size_t stride = words / channels;
    for (size_t c = 0; c < channels; ++c) {
        uint32_t carry[3] = {};
        for (size_t y = 0; y < stride; ++y) {
            size_t i = c * stride + y;
            uint32_t value = from[i] | (uint32_t(from[i + words]) << 8);
            if constexpr (sizeof(Word) == 4)
                value |= (uint32_t(from[i + words * 2]) << 16) |
                         (uint32_t(from[i + words * 3]) << 24);
            for (unsigned k = 0; k < degree; ++k) value = carry[k] += value;
            Word piece = static_cast<Word>(value);
            memcpy(to + (y * channels + c) * sizeof(Word), &piece, sizeof(piece));
        }
    }
}
struct Inflater {
    z_stream stream{};
    bool done = false;
    ~Inflater() {
        if (stream.state) inflateEnd(&stream);
    }
    bool take(uint8_t* out, unsigned n) {
        if (done || !n) return false;
        stream.next_out = out;
        stream.avail_out = n;
        int ret = inflate(&stream, Z_NO_FLUSH);
        done = ret == Z_STREAM_END;
        return (ret == Z_OK || done) && stream.avail_out == 0;
    }
};
}  // namespace
static bool unpackAsset(const uint8_t* src, size_t len, uint8_t* out, size_t cap) {
    if (!src || !out || len < 44 || len > (32u << 20) || cap == 0 || cap > (32u << 20) ||
        memcmp(src, "SP01", 4))
        return false;
    Inflater z;
    z.stream.next_in = const_cast<uint8_t*>(src + 36);
    z.stream.avail_in = len - 36;
    if (inflateInit(&z.stream) != Z_OK) return false;
    uint8_t head[8];
    if (!z.take(head, 8) || read32(head) != cap) return false;
    uint32_t count = read32(head + 4);
    if (!count || count > 8192) return false;
    std::vector<uint8_t> specs(count * 8), tmp;
    if (!z.take(specs.data(), count * 8)) return false;
    size_t off = 0;
    for (uint32_t i = 0; i < count; ++i) {
        const auto* t = specs.data() + 8 * i;
        uint32_t size = read32(t), width = t[4], channels = (t[5] << 8) | t[6], degree = t[7];
        if (!size || size > cap - off || !channels || degree > 3 ||
            (width != 1 && width != 2 && width != 4) || size % (width * channels) != 0)
            return false;
        if (width == 1) {
            if (channels != 1 || degree || !z.take(out + off, size)) return false;
        } else {
            if (size > (4u << 20)) return false;
            if (tmp.size() < size) tmp.resize(size);
            if (!z.take(tmp.data(), size)) return false;
            if (width == 2)
                reconstruct<uint16_t>(tmp.data(), out + off, size / 2, channels, degree);
            else
                reconstruct<uint32_t>(tmp.data(), out + off, size / 4, channels, degree);
        }
        off += size;
    }
    if (!z.done) {
        uint8_t extra;
        z.stream.next_out = &extra;
        z.stream.avail_out = 1;
        if (inflate(&z.stream, Z_FINISH) != Z_STREAM_END || z.stream.avail_out != 1) return false;
    }
    return off == cap && z.stream.avail_in == 0;
}
#ifdef __ANDROID__
#include <jni.h>
extern "C" JNIEXPORT jboolean JNICALL Java_com_solenvo_sparrow_LiteSession_unpack(JNIEnv* env,
                                                                                  jclass,
                                                                                  jobject input,
                                                                                  jobject output) {
    auto* a = static_cast<const uint8_t*>(env->GetDirectBufferAddress(input));
    auto* b = static_cast<uint8_t*>(env->GetDirectBufferAddress(output));
    return unpackAsset(a, env->GetDirectBufferCapacity(input), b,
                       env->GetDirectBufferCapacity(output));
}
#endif

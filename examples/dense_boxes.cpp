// C++17 and ONNX Runtime. Read an 8-bit RGB PPM, run a fixed dense Sparrow model,
// then print class index, score and xyxy in original pixels. See DEPLOYMENT.md.
#include <onnxruntime_cxx_api.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

struct Box {
    int id;
    float score, x1, y1, x2, y2;
    float area() const { return (x2 - x1) * (y2 - y1); }
    bool suppresses(const Box& b) const {
        if (id != b.id) return false;
        const float overlap = std::max(0.f, std::min(x2, b.x2) - std::max(x1, b.x1)) *
                              std::max(0.f, std::min(y2, b.y2) - std::max(y1, b.y1));
        return overlap > .65f * (area() + b.area() - overlap);
    }
};

int main(int argc, char** argv) try {
    if (argc != 3) throw std::runtime_error("usage: dense_boxes model.onnx photo.ppm");
    std::ifstream file(argv[2], std::ios::binary);
    std::string magic;
    int w, h, maximum;
    if (!(file >> magic >> w >> h >> maximum) || magic != "P6" || maximum != 255 || w < 1 || h < 1 ||
        w > 16384 || h > 16384 || file.get() != '\n')
        throw std::runtime_error("expected P6 RGB, 8 bit, no comments, LF header");
    std::vector<unsigned char> rgb(size_t(w) * h * 3);
    if (!file.read(reinterpret_cast<char*>(rgb.data()), rgb.size()))
        throw std::runtime_error("incomplete RGB image");

    // In a camera app, reuse the session and buffers for subsequent frames.
    Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "sparrow");
    Ort::SessionOptions options;
    options.SetIntraOpNumThreads(2);
    Ort::Session model(env, argv[1], options);
    const auto shape = model.GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
    if (shape.size() != 4 || shape[0] != 1 || shape[1] != 3 || shape[2] < 1 || shape[3] < 1 ||
        shape[2] > 4096 || shape[3] > 4096)
        throw std::runtime_error("use a static NCHW export");
    const int H = int(shape[2]), W = int(shape[3]);
    const double ratio = std::min(double(W) / w, double(H) / h);
    const int nw = std::max(1, int(std::nearbyint(w * ratio))),
              nh = std::max(1, int(std::nearbyint(h * ratio)));
    const int l = (W - nw) / 2, t = (H - nh) / 2;
    const float sx = float(nw) / w, sy = float(nh) / h;
    std::vector<float> input(3 * W * H, 114.f / 255);
    for (int j = 0; j < nh; ++j) {
        const float y = std::clamp((j + .5f) / sy - .5f, 0.f, float(h - 1));
        const int a = int(y), b = std::min(h - 1, a + 1);
        for (int i = 0; i < nw; ++i) {
            const float x = std::clamp((i + .5f) / sx - .5f, 0.f, float(w - 1));
            const int u = int(x), v = std::min(w - 1, u + 1);
            for (int c = 0; c < 3; ++c) {
                auto row = [&](int r) {
                    const auto* p = &rgb[3 * r * w + c];
                    return p[3 * u] + (x - u) * (p[3 * v] - p[3 * u]);
                };
                input[(c * H + t + j) * W + l + i] = (row(a) + (y - a) * (row(b) - row(a))) / 255.f;
            }
        }
    }
    const auto mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    auto x = Ort::Value::CreateTensor<float>(mem, input.data(), input.size(), shape.data(), shape.size());
    const char* names[] = {"images", "boxes", "scores"};
    auto output = model.Run(Ort::RunOptions{nullptr}, names, &x, 1, names + 1, 2);
    auto boxes = output[0].GetTensorTypeAndShapeInfo(), scores = output[1].GetTensorTypeAndShapeInfo();
    auto dims = scores.GetShape();
    if (dims.size() != 3 || dims[0] != 1 || dims[2] < 1 ||
        boxes.GetShape() != std::vector<int64_t>{1, dims[1], 4} ||
        scores.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
        boxes.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT)
        throw std::runtime_error("expected FP32 dense outputs");
    std::vector<Box> candidates, kept;
    for (int64_t i = 0; i < dims[1]; ++i) {
        const float* p = output[1].GetTensorData<float>() + i * dims[2];
        const float* winner = std::max_element(p, p + dims[2]);
        if (!(*winner >= .45f && *winner <= 1.f)) continue;
        const float* q = output[0].GetTensorData<float>() + 4 * i;
        if (!std::all_of(q, q + 4, [](float a) { return std::isfinite(a); })) continue;
        Box hit{int(winner - p),
                *winner,
                std::max(0.f, (q[0] - l) / sx),
                std::max(0.f, (q[1] - t) / sy),
                std::min(float(w), (q[2] - l) / sx),
                std::min(float(h), (q[3] - t) / sy)};
        if (hit.x2 > hit.x1 && hit.y2 > hit.y1) candidates.push_back(hit);
    }
    std::stable_sort(candidates.begin(), candidates.end(), [](Box a, Box b) { return a.score > b.score; });
    for (auto hit : candidates) {
        if (std::any_of(kept.begin(), kept.end(), [&](Box a) { return a.suppresses(hit); })) continue;
        kept.push_back(hit);
        std::cout << hit.id << ' ' << hit.score << ' ' << hit.x1 << ' ' << hit.y1 << ' ' << hit.x2 << ' '
                  << hit.y2 << '\n';
        if (kept.size() == 100) break;
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}

"""Pinned browser runtime and equivalent graphs for Sparrow Offline and the web SDK."""

import hashlib
from pathlib import Path

import onnx

from sparrow._web import prepare_web_model

# Browser distribution of onnxruntime-web@1.22.0, MIT.
RUNTIME = {
    "ort.webgpu.min.js": "4dec2f5e74de2ec0f496d39ef55ec23762e8c6ca58cb958e691c9f2350a7b1c8",
    "ort-wasm-simd-threaded.jsep.mjs": "1cbcba8f2c769c1eecbab66a1b1e55ef11704515bf4306373e3db3c37cf6dcd8",
    "ort-wasm-simd-threaded.jsep.wasm": "b45970d0632383a057c27ca5b660b216f8e00c17cf8db9f6207b5e4abc839368",
}


def load_runtime(ort_dist: Path) -> dict[str, bytes]:
    runtime = {}
    for filename, digest in RUNTIME.items():
        data = (ort_dist / filename).read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"{filename} does not match onnxruntime-web 1.22.0")
        runtime[filename] = data
    return runtime


def compatible_model(raw):
    model = onnx.load_model_from_string(raw)
    original = list(model.graph.initializer)
    prepare_web_model(model)
    graph = model.graph
    # The first unchanged run of tensors holds the dense network weights.
    block_start = raw.index(graph.initializer[0].SerializeToString())
    last_tensor = None
    for tensor, source in zip(graph.initializer, original):
        if tensor.name != source.name:
            break
        last_tensor = tensor
    if last_tensor is None:
        raise ValueError("No shared initializer block")
    last_bytes = last_tensor.SerializeToString()
    block_end = raw.rindex(last_bytes) + len(last_bytes)
    return model.SerializeToString(), block_start, block_end

"""Pinned browser runtime and equivalent graphs for Sparrow Offline and the web SDK."""

import hashlib
from pathlib import Path

import onnx
from onnx import helper, TensorProto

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
    graph = model.graph
    shape = {s.name: [d.dim_value for d in s.type.tensor_type.shape.dim] for s in graph.value_info}
    weights = {s.name: s for s in graph.initializer}
    nodes = []
    axes = "offline_last_axis"
    columns = {}
    for node in graph.node:
        attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
        if node.op_type == "AveragePool" and attrs.get("ceil_mode"):
            size = shape[node.input[0]][2:]
            # Only change the rounding if the last window fits exactly.
            if (
                len(size) != 2
                or not all(size)
                or any(attrs.get("pads", []))
                or attrs.get("auto_pad", b"NOTSET") != b"NOTSET"
                or any((s - k) % t for s, k, t in zip(size, attrs["kernel_shape"], attrs["strides"]))
            ):
                raise ValueError(f"{node.name} has partial pooling windows")
            next(a for a in node.attribute if a.name == "ceil_mode").i = 0
        if node.op_type == "Concat" and len(node.input) > 7:
            # One binding per input and one for the output. Respect the limit of eight.
            parts = []
            for start in range(0, len(node.input), 6):
                tag = node.name + "_part_" + str(start)
                nodes.append(
                    helper.make_node(
                        "Concat", node.input[start : start + 6], [tag], name=tag, axis=attrs["axis"]
                    )
                )
                parts.append(tag)
            del node.input[:]
            node.input.extend(parts)
        if node.op_type == "MatMul" and node.input[1] in weights and len(weights[node.input[1]].dims) == 1:
            # Expand a constant vector to a [K,1] column, then drop the extra dimension.
            name = node.input[1]
            if not columns:
                graph.initializer.append(helper.make_tensor(axes, TensorProto.INT64, [1], [-1]))
            if name not in columns:
                col = graph.initializer.add()
                col.CopyFrom(weights[name])
                col.dims.append(1)
                col.name = name + "_column"
                columns[name] = col.name
            node.input[1] = columns[name]
            out = node.output[0]
            node.output[0] = out + "_unsqueezed"
            nodes.append(node)
            nodes.append(
                helper.make_node("Squeeze", [node.output[0], axes], [out], name=node.name + "_squeeze")
            )
            continue
        nodes.append(node)
    del graph.node[:]
    graph.node.extend(nodes)
    used = {name for node in nodes for name in node.input}
    # The first unchanged run of tensors holds the dense network weights.
    block_start = raw.index(graph.initializer[0].SerializeToString())
    last_tensor = None
    for tensor in graph.initializer:
        if tensor.name not in weights or (tensor.name in columns and tensor.name not in used):
            break
        last_tensor = tensor
    if last_tensor is None:
        raise ValueError("No shared initializer block")
    last_bytes = last_tensor.SerializeToString()
    block_end = raw.rindex(last_bytes) + len(last_bytes)
    for name in columns:
        if name not in used:
            graph.initializer.remove(weights[name])
    onnx.checker.check_model(model)
    return model.SerializeToString(), block_start, block_end

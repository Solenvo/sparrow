"""Equivalent ONNX operations supported by the browser runtime. Shared with Sparrow Offline."""

import onnx
from onnx import TensorProto, helper


def prepare_web_model(model: onnx.ModelProto) -> None:
    """Adapt a fixed-size Sparrow graph in place, keeping its weights and metadata."""
    graph = model.graph
    shape = {s.name: [d.dim_value for d in s.type.tensor_type.shape.dim] for s in graph.value_info}
    if any(n.op_type == "AveragePool" and n.input[0] not in shape for n in graph.node):
        inferred = onnx.shape_inference.infer_shapes(model)
        shape.update({v.name: [d.dim_value for d in v.type.tensor_type.shape.dim] for v in inferred.graph.value_info})
    weights = {s.name: s for s in graph.initializer}
    nodes = []
    axes = "offline_last_axis"
    columns = {}
    for node in graph.node:
        attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
        if node.op_type == "AveragePool" and attrs.get("ceil_mode"):
            size = shape.get(node.input[0], [])[2:]
            # WebGPU needs floor rounding. Complete a partial last window with
            # right/bottom padding excluded from the divisor (e.g. 288 x 512).
            kernel = attrs["kernel_shape"]
            if (
                len(size) != 2
                or not all(size)
                or any(attrs.get("pads", []))
                or attrs.get("auto_pad", b"NOTSET") != b"NOTSET"
                or attrs.get("strides") != kernel
                or any(d != 1 for d in attrs.get("dilations", []))
            ):
                raise ValueError(f"Unsupported pooling geometry for web export at {node.name}")
            extra = [(-s) % k for s, k in zip(size, kernel)]
            if any(extra):
                if attrs.get("count_include_pad", 0):
                    raise ValueError(f"Cannot safely pad pooling windows at {node.name}")
                pads = next((a for a in node.attribute if a.name == "pads"), None)
                if pads is None:
                    node.attribute.append(helper.make_attribute("pads", [0, 0, *extra]))
                else:
                    pads.ints[:] = [0, 0, *extra]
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
    for name in columns:
        if name not in used:
            graph.initializer.remove(weights[name])
    onnx.checker.check_model(model)

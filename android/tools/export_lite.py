"""Generate the bundled FP32 Android graph from the fixed Sparrow416 ONNX export."""

import shutil
import io
import hashlib
import struct
import json
import zlib
from pathlib import Path
import flatbuffers
import numpy as np
import onnx
from ai_edge_litert import schema_py_generated as fb


class Plan:
    def __init__(self):
        self.model = model = fb.ModelT()
        self.g = g = fb.SubGraphT()
        g.name = "Sparrow"
        g.tensors, g.operators = [], []
        model.version, model.description = 3, "Sparrow dense, NHWC"
        model.subgraphs, model.buffers, model.operatorCodes = [g], [fb.BufferT()], []
        self.codes, self.literals = {}, {}

    def shape(self, idx):
        return tuple(self.g.tensors[idx].shape)

    def tensor(self, dims, kind=fb.TensorType.FLOAT32, data=None):
        idx = len(self.g.tensors)
        t = fb.TensorT()
        t.name, t.shape, t.type, t.hasRank = f"t{idx}", list(dims), kind, True
        if data is not None:
            b = fb.BufferT()
            b.data = np.frombuffer(data, np.uint8)
            t.buffer = len(self.model.buffers)
            self.model.buffers.append(b)
        self.g.tensors.append(t)
        return idx

    def emit(self, name, ins, dims, opts=None, version=1, **kw):
        code = getattr(fb.BuiltinOperator, name)
        key = code, version
        if key not in self.codes:
            c = fb.OperatorCodeT()
            c.builtinCode, c.deprecatedBuiltinCode, c.version = code, min(127, code), version
            self.codes[key] = len(self.model.operatorCodes)
            self.model.operatorCodes.append(c)
        o = fb.OperatorT()
        o.opcodeIndex, o.inputs, o.outputs = self.codes[key], ins, [self.tensor(dims)]
        if opts:
            cls = opts + "Options"
            o.builtinOptionsType = getattr(fb.BuiltinOptions, cls)
            o.builtinOptions = getattr(fb, cls + "T")()
            for k, v in kw.items():
                assert hasattr(o.builtinOptions, k), (cls, k)
                setattr(o.builtinOptions, k, v)
        else:
            assert not kw
        self.g.operators.append(o)
        return o.outputs[0]

    def const(self, val):
        a = np.asarray(val)
        if a.dtype.kind in "iu":
            a, kind = a.astype("<i4"), fb.TensorType.INT32
        else:
            a, kind = a.astype("<f4"), fb.TensorType.FLOAT32
        assert np.isfinite(a).all()
        key = kind, a.shape, a.tobytes()
        if key not in self.literals:
            idx = self.tensor(a.shape, kind, key[-1])
            self.literals[key] = idx
        return self.literals[key]

    def reshape(self, x, dims):
        if self.shape(x) == tuple(dims):
            return x
        assert np.prod(self.shape(x)) == np.prod(dims)
        return self.op("RESHAPE", [x, self.const(dims)], dims, "Reshape", newShape=list(dims))

    def slice(self, x, axis, start, length):
        size = list(self.shape(x))
        base = [0] * len(size)
        size[axis], base[axis] = length, start
        return self.op("SLICE", [x, self.const(base), self.const(size)], size, "Slice")

    def pad(self, x, t, b, l, r):
        n, h, w, c = self.shape(x)
        pads = [[0, 0], [t, b], [l, r], [0, 0]]
        return self.op("PAD", [x, self.const(pads)], (n, h + t + b, w + l + r, c), "Pad")

    def conv(self, x, k, b, a, out):
        sy, sx = a["strides"]
        top, left, bottom, right = a["pads"]
        assert a["dilations"] == [1, 1] and sy == sx and top == bottom == left == right
        groups = a["group"]
        nc, ic, kh, kw = k.shape
        assert kh == kw and kh in (1, 2, 3, 5) and top == (kh - 1) // 2
        if b is None:
            b = np.zeros(nc, np.float32)
        dw = groups > 1 and ic == 1
        if groups == 4 and ic == 16 and nc == 4:
            # One NHWC matrix multiply for the four independent DFL moments.
            k = (k[:, None] * np.eye(4, dtype=np.float32)[:, :, None, None, None]).reshape(4, 64, 1, 1)
        elif dw:
            assert nc == groups
        else:
            assert groups == 1
        pad = fb.Padding.SAME
        if sx == 2 and top:
            # ONNX uses symmetric stride-two padding. LiteRT SAME rounds down at the origin.
            x = self.pad(x, top, top - 1, left, left - 1)
            pad = fb.Padding.VALID
        w = k.transpose((1, 2, 3, 0) if dw else (0, 2, 3, 1))
        args = [x, self.const(w), self.const(b)]
        opts = dict(padding=pad, strideH=sy, strideW=sx)
        if dw:
            return self.op("DEPTHWISE_CONV_2D", args, out, "DepthwiseConv2D", depthMultiplier=1, **opts)
        return self.op("CONV_2D", args, out, "Conv2D", **opts)

    def pool(self, x, a, out):
        k = a["kernel_shape"][0]
        assert a["kernel_shape"] == a["strides"] == [k, k] and not any(a["pads"])
        for axis in (1, 2):
            d = list(self.shape(x))
            rem = d[axis] % k
            if rem:
                assert rem * 2 == k
                # Copy the last partial group. Average over duplicated cells equals the partial average.
                last = self.slice(x, axis, d[axis] - rem, rem)
                d[axis] += rem
                x = self.op("CONCATENATION", [x, last], d, "Concatenation", axis=axis)
        return self.op(
            "AVERAGE_POOL_2D",
            [x],
            out,
            "Pool2D",
            padding=fb.Padding.VALID,
            strideW=k,
            strideH=k,
            filterWidth=k,
            filterHeight=k,
        )

    def op(self, name, ins, dims, opts=None, version=1, **kw):
        raw = self.emit
        if name == "MEAN" and tuple(dims) == (1, 1, 1, 1):
            # Average channels first. Avoid a 108,160-entry summation at 416.
            _, h, w, c = self.shape(ins[0])
            z = raw("MEAN", [ins[0], self.const([3])], (1, h, w, 1), "Reducer", keepDims=True)
            return raw("MEAN", [z, self.const([1, 2])], dims, "Reducer", keepDims=True)
        if name == "BATCH_MATMUL":
            # Use explicit aligned rows in both matmuls. Key/value count is 49 for 416.
            a, b = ins
            n, h, _, r = self.shape(a)
            if r == 32 and dims[3] % 4:
                gap = (-dims[3]) % 4
                padded = list(dims)
                padded[3] += gap
                z = raw("PAD", [b, self.const([[0, 0], [0, 0], [0, 0], [0, gap]])], (n, h, r, padded[3]), "Pad")
                return raw(name, [a, z], padded, opts, version, **kw)
            if r != self.shape(b)[2]:
                d = list(self.shape(b))
                delta = r - d[2]
                assert 0 < delta < 4
                d[2] = r
                b = raw("PAD", [b, self.const([[0, 0], [0, 0], [0, delta], [0, 0]])], d, "Pad")
            return raw(name, [a, b], dims, opts, version, **kw)
        if name == "MUL" and len(dims) == 4 and tuple(dims[:2]) == (1, 4) and dims[3] == 49:
            assert self.shape(ins[0])[-1] == 52
            y = raw(name, ins, self.shape(ins[0]), opts, version, **kw)
            mask = np.zeros((1, 1, 1, 52), np.float32)
            mask[..., 49:] = -10000.0
            return raw("ADD", [y, self.const(mask)], self.shape(y), "Add")
        return raw(name, ins, dims, opts, version, **kw)

    def convert(self, source):
        m = onnx.shape_inference.infer_shapes(onnx.load(str(source)))
        nodes = m.graph.node
        init = {a.name: onnx.numpy_helper.to_array(a) for a in m.graph.initializer}
        shape = {
            v.name: tuple(t.dim_value for t in v.type.tensor_type.shape.dim)
            for v in [*m.graph.input, *m.graph.value_info, *m.graph.output]
        }

        def image(d):
            return d[0], d[2], d[3], d[1]

        name = m.graph.input[0].name
        x = self.tensor(image(shape[name]))
        self.g.tensors[x].name = "images"
        self.g.inputs = [x]
        ix = {name: x}
        # Only the RoPE attention subgraph has native logical NHWC or NHLD layout.
        pending = set()
        for i, n in enumerate(nodes):
            op, k = n.op_type, n.output[0]
            args = list(n.input)
            a = {p.name: onnx.helper.get_attribute_value(p) for p in n.attribute}
            d = shape[k]
            assert min(d) > 0, (n.name, d)
            x = ix.get(args[0])
            native = any(t in pending for t in args)
            if op == "Conv":
                out = image(d)
                y = self.conv(x, init[args[1]], init[args[2]] if len(args) > 2 else None, a, out)
            elif op == "AveragePool":
                y = self.pool(x, a, image(d))
            elif op == "Resize":
                assert (
                    a["mode"] == b"nearest"
                    and a["coordinate_transformation_mode"] == b"asymmetric"
                    and a["nearest_mode"] == b"floor"
                )
                y = self.op("RESIZE_NEAREST_NEIGHBOR", [x, self.const(d[2:])], image(d), "ResizeNearestNeighbor")
            elif op == "Transpose":
                perm = a["perm"]
                if perm == [0, 2, 3, 1]:
                    y, native = x, True
                elif perm == [0, 3, 1, 2]:
                    y, native = x, False
                elif perm == [0, 2, 1]:
                    y = x
                else:
                    assert native and perm in ([0, 2, 1, 3], [0, 1, 3, 2])
                    y = self.op("TRANSPOSE", [x, self.const(perm)], d, "Transpose")
            elif op == "Reshape":
                if native:
                    # Split KV along its innermost axis. No rank-five tensor in the graph.
                    y = x if len(d) == 5 else self.reshape(x, d)
                elif len(d) == 3:
                    y = self.reshape(x, d if d[2] == 1 else (1, d[2], d[1]))
                elif d[1:3] == (4, 16):
                    y = self.reshape(x, (1, d[3], 4, 16))
                else:
                    assert d[1] == 64
                    y = self.reshape(x, image(d))
            elif op == "Split":
                assert native and a["axis"] == 2 and len(n.output) == 2
                for j, u in enumerate(n.output):
                    ix[u] = self.slice(x, 3, 128 * j, 128)
                    pending.add(u)
                continue
            elif op == "Squeeze":
                assert native and len(d) == 4
                y = self.reshape(x, d)
            elif op == "Slice":
                start, end, axis, step = [int(init[p].item()) for p in args[1:]]
                assert step == 1 and axis == (3 if native else 1)
                y = self.slice(x, 3, start, d[axis])
            elif op == "Concat":
                y = self.op(
                    "CONCATENATION",
                    [ix[t] for t in args],
                    d if native or len(d) == 3 else image(d),
                    "Concatenation",
                    axis=(a["axis"] % len(d) if native or len(d) == 3 else 3),
                )
            elif op == "ReduceMean":
                assert a["axes"] == [1, 2, 3]
                y = self.op("MEAN", [x, self.const([1, 2, 3])], d, "Reducer", keepDims=True)
            elif op == "Softmax":
                assert a["axis"] == (-1 if native else 2)
                y = self.op("SOFTMAX", [x], self.shape(x), "Softmax", beta=1.0)
            elif op == "MatMul":
                assert native
                y = self.op("BATCH_MATMUL", [ix[t] for t in args], d, "BatchMatMul")
            elif op == "Clip":
                y = self.op("MAXIMUM", [x, self.const(init[args[1]])], self.shape(x), "MaximumMinimum")
                y = self.op("MINIMUM", [y, self.const(init[args[2]])], self.shape(x), "MaximumMinimum")
            elif op in ("Add", "Mul", "Div", "Sub"):

                def ref(t):
                    if t in ix:
                        return ix[t]
                    v = init[t]
                    if not native and v.ndim == 4:
                        v = v.transpose(0, 2, 3, 1)
                    return self.const(v)

                y = self.op(op.upper(), [ref(t) for t in args], d if native else image(d), op)
            elif op in ("Sigmoid", "Neg", "Tanh", "Sqrt"):
                y = self.op(
                    "LOGISTIC" if op == "Sigmoid" else op.upper(),
                    [x],
                    self.shape(x),
                    "Neg" if op == "Neg" else None,
                )
            else:
                raise NotImplementedError((n.name, op))
            if native:
                pending.add(k)
            ix[k] = y
        self.g.outputs = []
        for v in m.graph.output:
            idx = ix[v.name]
            self.g.tensors[idx].name = v.name
            self.g.outputs.append(idx)
        builder = flatbuffers.Builder(1 << 22)
        builder.Finish(self.model.Pack(builder), file_identifier=b"TFL3")
        return builder.Output()


def ranges(model):
    m = fb.Model.GetRootAsModel(model, 0)
    g = m.Subgraphs(0)
    slots = {}
    for i in range(g.TensorsLength()):
        t = g.Tensors(i)
        if not t.Buffer() or t.Type() not in (fb.TensorType.FLOAT32, fb.TensorType.FLOAT16):
            continue
        size = 4 if t.Type() == fb.TensorType.FLOAT32 else 2
        b = m.Buffers(t.Buffer())
        if b.DataLength() < 1024:
            continue
        a = b.DataAsNumpy()
        start = int(a.ctypes.data) - int(np.frombuffer(model, np.uint8).ctypes.data)
        dims = tuple(t.ShapeAsNumpy())
        assert a.size == np.prod(dims) * size and model[start : start + a.size] == a.tobytes()
        slots[start] = (a.size, size, int(dims[-1]) if dims else 1)
    prev = 0
    for start, (length, size, c) in sorted(slots.items()):
        assert start >= prev
        if start > prev:
            yield prev, start - prev, 1, 1
        yield start, length, size, c
        prev = start + length
    if prev < len(model):
        yield prev, len(model) - prev, 1, 1


def pack(model):
    # Reorder floating point words to byte planes. Choose delta coding by compressed cost.
    info = []
    payload = []
    for start, length, sz, c in ranges(model):
        data = model[start : start + length]
        if sz == 1:
            info.append((length, 1, 1, 0))
            payload.append(data)
            continue

        def layouts():
            yield len(zlib.compress(data, 2)), data, 1, 1, 0
            x = np.frombuffer(data, dtype="<u" + str(sz))
            for ch in sorted({1, c}):
                cur = x.reshape(-1, ch).T.copy()
                for degree in range(4 if ch == c and cur.shape[1] >= 32 else 1):
                    if degree:
                        cur[:, 1:] = cur[:, 1:] - cur[:, :-1]
                    out = cur.reshape(-1).view("u1").reshape(-1, sz).T.copy().tobytes()
                    yield len(zlib.compress(out, 2)), out, sz, ch, degree

        _, buf, sz, c, deriv = min(layouts(), key=lambda z: z[0])
        info.append((length, sz, c, deriv))
        payload.append(buf)
    meta = struct.pack(">II", len(model), len(info)) + b"".join(struct.pack(">IBHB", *t) for t in info)
    return b"SP01" + hashlib.sha256(model).digest() + zlib.compress(meta + b"".join(payload), 7)


def unpack(blob):
    assert blob[:4] == b"SP01"
    f = io.BytesIO(zlib.decompress(blob[36:]))
    size, n = struct.unpack(">II", f.read(8))
    spec = [struct.unpack(">IBHB", f.read(8)) for _ in range(n)]
    model = bytearray()
    for length, sz, c, order in spec:
        data = f.read(length)
        if sz == 1:
            model.extend(data)
            continue
        cur = np.frombuffer(data, np.uint8).reshape(sz, -1).T.copy().view("<u" + str(sz)).reshape(c, -1)
        for i in range(order):
            np.cumsum(cur, axis=1, out=cur)
        model.extend(cur.T.copy().tobytes())
    assert len(model) == size and f.read(1) == b"" and hashlib.sha256(model).digest() == blob[4:36]
    return bytes(model)


def main():
    root = Path(__file__).resolve().parents[1]
    src = root / "app/src/main/assets/Sparrow416.onnx"
    dest = root / "accelerated/src/main/assets/sparrow"
    model = Plan().convert(src)
    # Pin the graph and its output layout. Updating it also requires qualifying the mobile kernels.
    if hashlib.sha256(model).hexdigest() != "701814ad68bc7218b3aeb60010abd2d1337389e951ce4539fecb416a63d9e888":
        raise ValueError("This build requires the reference Sparrow416 model and pinned conversion dependencies")
    packed = pack(model)
    if unpack(packed) != model:
        raise ValueError("Model did not survive lossless compression")
    metadata = {x.key: x.value for x in onnx.load(src).metadata_props}
    names = json.loads(metadata["class_names"])
    if not isinstance(names, list) or len(names) != 80:
        raise ValueError("Expected 80 model classes")
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "Sparrow416.sp").write_bytes(packed)
    (dest / "classes.json").write_text(json.dumps(names), encoding="utf-8")
    for name in ("avenue", "nook", "sparrow", "skate"):
        path = root.parent / "docs/media" / f"scene_{name}_raw.jpg"
        shutil.copyfile(path, dest / ("skate.jpg" if name == "skate" else path.name))
    print(f"Verified {len(model):,} bytes of FP32 model data in a {len(packed):,}-byte asset")


if __name__ == "__main__":
    main()

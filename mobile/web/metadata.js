// ONNX Runtime Web exposes tensor shapes but not ModelProto.metadata_props.
// Skip the graph and weights. Only decode the small string map (field 14).
function modelSettings(bytes) {
  const invalid = new Error("Expected a Sparrow web model with labels. Export your checkpoint with --format web.");
  function fields(buffer, visit) {
    let pos = 0;
    function integer() {
      let n = 0;
      for (let shift = 0; shift < 35 && pos < buffer.length; shift += 7) {
        const byte = buffer[pos++];
        n += (byte & 127) * 2 ** shift;
        if (byte < 128 && n <= 0xffffffff) return n;
      }
      throw invalid;
    }
    while (pos < buffer.length) {
      const tag = integer();
      if (tag < 8) throw invalid;
      switch (tag & 7) {
        case 0: {
          // A scalar value can occupy up to ten bytes.
          const end = Math.min(buffer.length, pos + 10);
          while (pos < end && buffer[pos] >= 128) pos++;
          if (pos === end) throw invalid;
          pos++;
          break;
        }
        case 1: pos += 8; break;
        case 2: {
          const size = integer();
          if (size > buffer.length - pos) throw invalid;
          visit(tag >>> 3, buffer.subarray(pos, pos + size));
          pos += size;
          break;
        }
        case 5: pos += 4; break;
        default: throw invalid;
      }
      if (pos > buffer.length) throw invalid;
    }
  }

  const text = new TextDecoder("utf-8", {fatal: true});
  const meta = new Map();
  let names;
  try {
    fields(bytes, (number, entry) => {
      if (number !== 14) return;
      let key, value;
      fields(entry, (field, data) => {
        if (field === 1) key = text.decode(data);
        if (field === 2) value = text.decode(data);
      });
      if (!key || meta.has(key)) throw invalid;
      meta.set(key, value);
    });
    names = JSON.parse(meta.get("class_names"));
  } catch {
    throw invalid;
  }
  const task = meta.get("task");
  const confidence = Number(meta.get("predict_conf") ?? 0.25);
  if (!["detect", "segment"].includes(task) ||
      meta.get("export_variant") !== "peak3x3-asymmetric" ||
      !Array.isArray(names) || !names.length || names.length !== Number(meta.get("num_classes")) ||
      names.some(name => typeof name !== "string" || !name.trim()) ||
      !(confidence >= 0 && confidence <= 1)) throw invalid;
  return {task, names, confidence};
}

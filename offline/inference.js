// A fresh worker owns one session. Switching devices releases the previous
// session and its shader cache. No model or image requests leave the file.
let engine = null,
  boot = null,
  backend = "wasm",
  device = null,
  gpuError = "",
  software = false;
async function unpack(bytes) {
  const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"));
  return new Uint8Array(await new Response(stream).arrayBuffer());
}
async function initialize(params) {
  backend = params.backend;
  if (backend === "webgpu") {
    const adapter = await self.navigator.gpu?.requestAdapter({ powerPreference: "high-performance" });
    if (!adapter) throw Error("WebGPU is unavailable.");
    software = !!(adapter.info?.isFallbackAdapter || adapter.isFallbackAdapter);
    ort.env.webgpu.adapter = adapter;
  }
  ort.env.logLevel = "error";
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.proxy = false;
  const [wasm, raw] = await Promise.all([unpack(params.wasm), unpack(params.graph)]);
  let model = raw;
  if (backend === "webgpu") {
    const meta = await unpack(params.overlay);
    const [start, end, split] = params.layout;
    model = new Uint8Array(meta.length + end - start);
    model.set(meta.subarray(0, split));
    model.set(raw.subarray(start, end), split);
    model.set(meta.subarray(split), split + end - start);
    const digest = new Uint8Array(await crypto.subtle.digest("SHA-256", model));
    if (Array.from(digest, (x) => x.toString(16).padStart(2, "0")).join("") !== params.digest) {
      throw Error("The WebGPU model is incomplete.");
    }
  }
  const mjs = URL.createObjectURL(new Blob([params.module], { type: "text/javascript" }));
  const binary = URL.createObjectURL(new Blob([wasm], { type: "application/wasm" }));
  try {
    ort.env.wasm.wasmPaths = { mjs, wasm: binary };
    engine = await ort.InferenceSession.create(model, {
      executionProviders: [backend],
      graphOptimizationLevel: "all",
      logSeverityLevel: 3,
    });
    if (backend === "webgpu") {
      device = ort.env.webgpu.device;
      if (!device) throw Error("No WebGPU device.");
      device.lost.then(() => self.postMessage({ kind: "error", message: "WebGPU device disconnected." }));
      device.addEventListener("uncapturederror", (e) => {
        gpuError = e.error.message || "WebGPU validation failed.";
        self.postMessage({ kind: "error", message: gpuError });
      });
    }
  } finally {
    URL.revokeObjectURL(mjs);
    URL.revokeObjectURL(binary);
  }
}
self.onmessage = async (e) => {
  const msg = e.data;
  try {
    if (msg.kind === "load") {
      boot = initialize(msg);
      await boot;
      self.postMessage({ kind: "loaded" });
      return;
    }
    await boot;
    const tensor = new ort.Tensor("float32", msg.inputArr, [1, 3, 640, 640]);
    let out;
    try {
      const start = performance.now();
      out = await engine.run({ [engine.inputNames[0]]: tensor });
      const ms = performance.now() - start;
      const outputs = ["detections", "coefficients", "prototypes"].map(
        (k, i) => (out[k] || out[engine.outputNames[i]]).data,
      );
      if (device && (gpuError || outputs.some((a) => !a.every(Number.isFinite))))
        throw Error(gpuError || "Invalid GPU output.");
      let threshold = 0.34;
      let objects = decodeSparrowOnnx(...outputs, msg.geom, threshold);
      if (!objects.length) {
        threshold = 0.22;
        objects = decodeSparrowOnnx(...outputs, msg.geom, threshold);
      }
      self.postMessage(
        { kind: "result", objects, ms, threshold, seq: msg.seq, backend, software },
        objects.map((o) => o.roiProb.buffer),
      );
    } finally {
      tensor.dispose();
      if (out) Object.values(out).forEach((o) => o.dispose());
    }
  } catch (err) {
    self.postMessage({ kind: "error", message: String(err.message || err) });
  }
};

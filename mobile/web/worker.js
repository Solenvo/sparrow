// The packager loads ONNX Runtime and the decoder before this code.
let session;
let backend = "wasm";
let gpuFailed = false;

function failGPU(message) {
  if (gpuFailed) return;
  gpuFailed = true;
  self.postMessage({error: message, backend: "webgpu"});
}

async function start(requested) {
  if (requested !== "wasm" && webGPUEnabled && self.navigator.gpu) {
    backend = "webgpu";
    const adapter = await self.navigator.gpu.requestAdapter();
    const software = adapter?.info?.isFallbackAdapter || adapter?.isFallbackAdapter;
    if (adapter && !(software && requested === "auto")) {
      ort.env.webgpu.adapter = adapter;
    } else {
      backend = "wasm";
    }
  }
  if (requested === "webgpu" && backend !== "webgpu") {
    throw new Error("WebGPU is unavailable. Use HTTPS or localhost and check browser support.");
  }

  ort.env.wasm.wasmPaths = new URL("./ort/", self.location.href).href;
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.proxy = false;
  ort.env.logLevel = "error";
  const engine = await ort.InferenceSession.create("./sparrow_web.onnx", {
    executionProviders: [backend],
    logSeverityLevel: 3,
  });
  if (backend === "webgpu") {
    const device = ort.env.webgpu.device;
    if (!device) throw new Error("Could not initialize WebGPU.");
    device.lost.then(() => failGPU("WebGPU device disconnected."));
    device.addEventListener("uncapturederror", event => failGPU(event.error.message || "WebGPU error."));
  }
  return engine;
}

function allFinite(values) {
  for (let i = 0; i < values.length; i++) {
    if (!Number.isFinite(values[i])) return false;
  }
  return true;
}

self.onmessage = async ({data}) => {
  let input, output;
  try {
    session ??= await start(data.backend);
    input = new ort.Tensor("float32", data.inputArr, [1, 3, 640, 640]);
    output = await session.run({[session.inputNames[0]]: input});
    if (gpuFailed) return;
    const tensors = ["detections", "coefficients", "prototypes"].map(
      (key, i) => (output[key] ?? output[session.outputNames[i]]).data
    );
    if (backend === "webgpu" && !tensors.every(allFinite)) {
      throw new Error("Invalid WebGPU output.");
    }
    const objects = decodeSparrowOnnx(...tensors, data.geom, data.confidence);
    self.postMessage({objects, backend}, objects.map(o => o.roiProb.buffer));
  } catch (error) {
    if (!gpuFailed) self.postMessage({error: String(error.message || error), backend});
  } finally {
    input?.dispose();
    if (output) Object.values(output).forEach(t => t.dispose());
  }
};

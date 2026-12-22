// The packager loads ONNX Runtime and the decoder before this code.
let session;
let backend = "wasm";
let gpuFailed = false;
let settings = {task: "segment"};

function failGPU(message) {
  if (gpuFailed) return;
  gpuFailed = true;
  self.postMessage({error: message, backend: "webgpu", task: settings.task});
}

async function start(requested, url) {
  let source = "./sparrow_web.onnx";
  if (url) {
    const response = await fetch(url);
    if (!response.ok) throw new Error("Could not load Sparrow model (HTTP " + response.status + ").");
    source = new Uint8Array(await response.arrayBuffer());
    settings = modelSettings(source);
  }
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
  const engine = await ort.InferenceSession.create(source, {
    executionProviders: [backend],
    logSeverityLevel: 3,
  });
  if (backend === "webgpu") {
    const device = ort.env.webgpu.device;
    if (!device) throw new Error("Could not initialize WebGPU.");
    device.lost.then(() => failGPU("WebGPU device disconnected."));
    device.addEventListener("uncapturederror", event => failGPU(event.error.message || "WebGPU error."));
  }
  if (url) validateModel(engine);
  return engine;
}

function validateModel(engine) {
  const [input] = engine.inputMetadata;
  const [batch, channels, height, width] = input.shape;
  if (engine.inputNames.length !== 1 || input.type !== "float32" || input.shape.length !== 4 ||
      batch !== 1 || channels !== 3 ||
      ![height, width].every(n => Number.isInteger(n) && n > 0 && n % 32 === 0)) {
    throw new Error("Expected a fixed-size FP32 Sparrow model. Export it with --format web.");
  }
  const outputs = settings.task === "detect" ? ["detections"] : ["detections", "coefficients", "prototypes"];
  if (outputs.length !== engine.outputNames.length || outputs.some(key => !engine.outputNames.includes(key))) {
    throw new Error("The Sparrow model outputs do not match its task.");
  }
  settings.width = width;
  settings.height = height;
}

function tensorData(tensor, ...shape) {
  if (tensor?.type !== "float32" || tensor.dims.length !== shape.length ||
      shape.some((n, i) => n !== tensor.dims[i])) {
    throw new Error("Unexpected Sparrow output shape. Export the model with --format web.");
  }
  return tensor.data;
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
    session ??= await start(data.backend, data.modelURL);
    const {inputArr, geom} = data.modelURL ? prepareCustom(data, settings.width, settings.height) : data;
    const {inputW = 640, inputH = 640} = geom;
    input = new ort.Tensor("float32", inputArr, [1, 3, inputH, inputW]);
    output = await session.run({[session.inputNames[0]]: input});
    if (gpuFailed) return;
    const rows = output.detections.dims[1];
    const boxes = tensorData(output.detections, 1, rows, 6);
    let coefficients, prototypes;
    if (settings.task === "segment") {
      const channels = output.coefficients.dims[2];
      if (!channels) throw new Error("Missing mask coefficients.");
      coefficients = tensorData(output.coefficients, 1, rows, channels);
      prototypes = tensorData(output.prototypes, 1, channels, inputH / 4, inputW / 4);
    }
    if (backend === "webgpu" && (!allFinite(boxes) ||
        (coefficients && (!allFinite(coefficients) || !allFinite(prototypes))))) {
      throw new Error("Invalid WebGPU output.");
    }
    const threshold = data.confidence ?? settings.confidence;
    const objects = decodeSparrowOnnx(boxes, coefficients, prototypes, geom, threshold, settings.names);
    self.postMessage({objects, backend, task: settings.task, confidence: threshold},
                     coefficients ? objects.map(o => o.roiProb.buffer) : []);
  } catch (error) {
    if (!gpuFailed) self.postMessage({error: String(error.message || error), backend, task: settings.task});
  } finally {
    input?.dispose();
    if (output) Object.values(output).forEach(t => t.dispose());
  }
};

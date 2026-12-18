importScripts("./ort/ort.wasm.min.js", "./decoder.js");

ort.env.wasm.wasmPaths = new URL("./ort/", self.location.href).href;
ort.env.wasm.numThreads = 1;
ort.env.wasm.proxy = false;
ort.env.logLevel = "error";
let session;

self.onmessage = async ({data}) => {
  let input, output;
  try {
    session ??= await ort.InferenceSession.create("./sparrow_web.onnx", {executionProviders: ["wasm"]});
    input = new ort.Tensor("float32", data.inputArr, [1, 3, 640, 640]);
    output = await session.run({[session.inputNames[0]]: input});
    const tensors = ["detections", "coefficients", "prototypes"].map(
      (key, i) => (output[key] ?? output[session.outputNames[i]]).data
    );
    const objects = decodeSparrowOnnx(...tensors, data.geom, data.confidence);
    self.postMessage({objects}, objects.map(o => o.roiProb.buffer));
  } catch (error) {
    self.postMessage({error: String(error.message || error)});
  } finally {
    input?.dispose();
    if (output) Object.values(output).forEach(t => t.dispose());
  }
};

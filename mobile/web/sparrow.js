import {prepare} from "./preprocess.js";

function snapshot(source, width, height, limit, readback) {
  const scale = Math.min(1, limit / Math.max(width, height));
  const canvas = document.createElement("canvas");
  canvas.width = Math.max(1, Math.round(width * scale));
  canvas.height = Math.max(1, Math.round(height * scale));
  canvas.getContext("2d", {willReadFrequently: readback}).drawImage(source, 0, 0, canvas.width, canvas.height);
  return canvas;
}

/** Keep the worker alive across photos, then call close(). */
export class Sparrow {
  #worker;
  #pending;
  #workerURL;
  #modelURL;
  #backend;
  #closed = false;

  constructor({workerURL = new URL("./worker.js", import.meta.url), modelURL, backend = "auto"} = {}) {
    if (!["auto", "webgpu", "wasm"].includes(backend)) {
      throw new RangeError('Choose "auto", "webgpu" or "wasm" for backend.');
    }
    if (modelURL !== undefined) {
      if (!(modelURL instanceof URL) && (typeof modelURL !== "string" || !modelURL.trim())) {
        throw new TypeError("Provide the URL of a Sparrow web model.");
      }
      const url = new URL(modelURL, document.baseURI);
      if (!["http:", "https:", "blob:"].includes(url.protocol)) {
        throw new TypeError("Use HTTP, HTTPS or a blob URL for the model.");
      }
      this.#modelURL = url.href;
    }
    this.#workerURL = workerURL;
    this.#backend = backend;
  }

  detect(source, {confidence} = {}) {
    if (this.#closed) return Promise.reject(new Error("Sparrow has been closed."));
    if (this.#pending) return Promise.reject(new Error("A frame is already in progress."));
    return new Promise((resolve, reject) => {
      const w = source.videoWidth ?? source.naturalWidth ?? source.width;
      const h = source.videoHeight ?? source.naturalHeight ?? source.height;
      if (!(w > 0 && h > 0)) throw new Error("Wait for the image or video to load first.");
      if (confidence !== undefined && (!Number.isFinite(confidence) || confidence < 0 || confidence > 1)) {
        throw new RangeError("Confidence must be in [0, 1].");
      }
      // Capture once, including for GPU retries. For custom models the worker
      // should filter the source pixels, not a browser-resized display image.
      const frame = snapshot(source, w, h, this.#modelURL ? 4096 : 1280, !!this.#modelURL);
      const image = Math.max(frame.width, frame.height) > 1280 ? snapshot(frame, w, h, 1280, false) : frame;
      this.#pending = {image, frame, confidence, resolve, reject};
      this.#run();
    });
  }

  #run() {
    try {
      const {image, confidence} = this.#pending;
      if (!this.#worker) {
        const worker = new Worker(this.#workerURL);
        this.#worker = worker;
        worker.onmessage = ({data}) => {
          if (this.#worker !== worker) return;
          if (this.#modelURL && !data.task) {
            this.#stop("Update your Sparrow worker with sparrow-assets to load custom models.");
            return;
          }
          if (data.error) {
            this.#fail(data.error, data.backend === "webgpu");
            return;
          }
          // Workers shipped in 1.2.1 only support WebAssembly.
          if (!data.backend && this.#backend === "webgpu") {
            this.#stop("Update your Sparrow worker and model files with sparrow-assets.");
            return;
          }
          const pending = this.#pending;
          this.#pending = null;
          pending.resolve({
            image: pending.image, objects: data.objects, task: data.task ?? "segment", backend: data.backend ?? "wasm",
            confidence: data.confidence ?? pending.confidence ?? (this.#modelURL ? undefined : 0.45),
          });
        };
        worker.onerror = event => {
          event.preventDefault();
          if (this.#worker === worker) this.#fail("Could not run Sparrow. Check the worker and runtime files.", true);
        };
        worker.onmessageerror = () => {
          if (this.#worker === worker) this.#stop("Unreadable result from the worker.");
        };
      }
      const backend = this.#backend;
      if (this.#modelURL) {
        const {frame} = this.#pending;
        const {width: workW, height: workH} = frame;
        const rgba = frame.getContext("2d").getImageData(0, 0, workW, workH).data;
        this.#worker.postMessage({
          modelURL: this.#modelURL, rgba, workW, workH, snapshotW: image.width, snapshotH: image.height,
          confidence, backend,
        }, [rgba.buffer]);
      } else {
        const {inputArr, geom} = prepare(image);
        this.#worker.postMessage({inputArr, geom, confidence: confidence ?? 0.45, backend}, [inputArr.buffer]);
      }
    } catch (error) {
      this.#stop(error.message || String(error));
    }
  }

  #fail(message, retry) {
    if (!retry || this.#backend !== "auto") {
      this.#stop(message);
      return;
    }
    // Discard the failed GPU session. Retry the original snapshot once, even
    // if the caller's video or canvas has since advanced to another frame.
    this.#worker.terminate();
    this.#worker = null;
    this.#backend = "wasm";
    if (this.#pending) this.#run();
  }

  #stop(reason) {
    this.#worker?.terminate();
    this.#worker = null;
    this.#pending?.reject(new Error(reason));
    this.#pending = null;
  }

  close() {
    this.#closed = true;
    this.#stop("Sparrow has been closed.");
  }
}

/** Return a transparent canvas for one object. Keep the original result for the soft probabilities. */
export function cutout(image, object) {
  const {ix1, iy1, roiW, roiH, roiProb} = object;
  if (!roiProb) throw new TypeError("Cutouts require an instance segmentation model.");
  const canvas = document.createElement("canvas");
  canvas.width = roiW;
  canvas.height = roiH;
  const ctx = canvas.getContext("2d");
  ctx.drawImage(image, -ix1, -iy1);
  const pixels = ctx.getImageData(0, 0, roiW, roiH);
  for (let i = 0; i < roiProb.length; i++) {
    const t = Math.max(0, Math.min(1, (roiProb[i] - 0.32) / 0.36));
    pixels.data[i * 4 + 3] *= t * t * (3 - 2 * t);
  }
  ctx.putImageData(pixels, 0, 0);
  return canvas;
}

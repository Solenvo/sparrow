import {prepare} from "./preprocess.js";

/** Keep the worker alive across photos, then call close(). */
export class Sparrow {
  #worker;
  #pending;
  #workerURL;
  #backend;

  constructor({workerURL = new URL("./worker.js", import.meta.url), backend = "auto"} = {}) {
    if (!["auto", "webgpu", "wasm"].includes(backend)) {
      throw new RangeError('Choose "auto", "webgpu" or "wasm" for backend.');
    }
    this.#workerURL = workerURL;
    this.#backend = backend;
  }
  #closed = false;

  detect(source, {confidence = 0.45} = {}) {
    if (this.#closed) return Promise.reject(new Error("Sparrow has been closed."));
    if (this.#pending) return Promise.reject(new Error("A frame is already in progress."));
    return new Promise((resolve, reject) => {
      const w = source.videoWidth ?? source.naturalWidth ?? source.width;
      const h = source.videoHeight ?? source.naturalHeight ?? source.height;
      if (!(w > 0 && h > 0)) throw new Error("Wait for the image or video to load first.");
      if (!Number.isFinite(confidence) || confidence < 0 || confidence > 1) {
        throw new RangeError("Confidence must be in [0, 1].");
      }
      // Snapshot the frame so boxes, masks and cutouts refer to the same pixels.
      const image = document.createElement("canvas");
      const scale = Math.min(1, 1280 / Math.max(w, h));
      image.width = Math.max(1, Math.round(w * scale));
      image.height = Math.max(1, Math.round(h * scale));
      image.getContext("2d").drawImage(source, 0, 0, image.width, image.height);
      this.#pending = {image, confidence, resolve, reject};
      this.#run();
    });
  }

  #run() {
    try {
      const {image, confidence} = this.#pending;
      const {inputArr, geom} = prepare(image);
      if (!this.#worker) {
        const worker = new Worker(this.#workerURL);
        this.#worker = worker;
        worker.onmessage = ({data}) => {
          if (this.#worker !== worker) return;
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
          pending.resolve({image: pending.image, objects: data.objects, backend: data.backend ?? "wasm"});
        };
        worker.onerror = event => {
          event.preventDefault();
          if (this.#worker === worker) this.#fail("Could not run Sparrow. Check the worker and runtime files.", true);
        };
        worker.onmessageerror = () => {
          if (this.#worker === worker) this.#stop("Unreadable result from the worker.");
        };
      }
      this.#worker.postMessage({inputArr, geom, confidence, backend: this.#backend}, [inputArr.buffer]);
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

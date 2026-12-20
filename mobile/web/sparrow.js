import {prepare} from "./preprocess.js";

/** One CPU worker per client. Keep it alive across photos, then call close(). */
export class Sparrow {
  #worker;
  #pending;
  #workerURL;

  constructor({workerURL = new URL("./worker.js", import.meta.url)} = {}) {
    this.#workerURL = workerURL;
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
      const {inputArr, geom} = prepare(image);
      if (!this.#worker) {
        this.#worker = new Worker(this.#workerURL);
        this.#worker.onmessage = ({data}) => {
          const pending = this.#pending;
          this.#pending = null;
          if (!pending) return;
          if (data.error) pending.reject(new Error(data.error));
          else pending.resolve({image: pending.image, objects: data.objects});
        };
        this.#worker.onerror = () => this.#stop("Could not run Sparrow. Check the worker and runtime files.");
        this.#worker.onmessageerror = () => this.#stop("Unreadable result from the worker.");
      }
      this.#worker.postMessage({inputArr, geom, confidence}, [inputArr.buffer]);
      this.#pending = {image, resolve, reject};
    });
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

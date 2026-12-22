/** All coordinates refer to the returned snapshot, in pixels. */
export interface Box {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  score: number;
  cls: number;
  name: string;
  color: [number, number, number];
}

export interface Detection extends Box {
  /** Integer origin and dimensions of the probability crop. */
  ix1: number;
  iy1: number;
  roiW: number;
  roiH: number;
  /** Row-major mask probabilities, one per crop pixel. */
  roiProb: Float32Array;
}

export type Backend = "webgpu" | "wasm";

export interface BoxPrediction {
  task: "detect";
  image: HTMLCanvasElement;
  objects: Box[];
  /** The backend that returned this prediction. */
  backend: Backend;
  /** Confidence cutoff applied by the worker. Older workers may omit it. */
  confidence?: number;
}

export interface Prediction {
  task?: "segment";
  image: HTMLCanvasElement;
  objects: Detection[];
  backend: Backend;
  confidence?: number;
}

export interface SegmentPrediction extends Prediction { task: "segment"; }

export class Sparrow<Model extends URL | string | undefined = undefined> {
  constructor(options?: {
    /** Supply a self-hosted worker URL when a bundler moves or rewrites modules. */
    workerURL?: URL | string;
    /** A fixed-size ONNX file exported by Sparrow with format="web". Defaults to the included model. */
    modelURL?: Model;
    /** Auto uses hardware WebGPU when available and retries on the CPU if it fails. */
    backend?: "auto" | Backend;
  });
  /** One inference at a time. Await completion before sending another frame. */
  detect(
    source: HTMLImageElement | HTMLVideoElement | HTMLCanvasElement | ImageBitmap | OffscreenCanvas,
    options?: {confidence?: number},
  ): Promise<Model extends undefined ? SegmentPrediction : BoxPrediction | SegmentPrediction>;
  close(): void;
}

export function cutout(image: HTMLCanvasElement, object: Detection): HTMLCanvasElement;

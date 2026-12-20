/** All coordinates refer to the returned snapshot, in pixels. */
export interface Detection {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  score: number;
  cls: number;
  name: string;
  color: [number, number, number];
  /** Integer origin and dimensions of the probability crop. */
  ix1: number;
  iy1: number;
  roiW: number;
  roiH: number;
  /** Row-major mask probabilities, one per crop pixel. */
  roiProb: Float32Array;
}

export interface Prediction {
  image: HTMLCanvasElement;
  objects: Detection[];
}

export class Sparrow {
  /** Supply a self-hosted worker URL when a bundler moves or rewrites modules. */
  constructor(options?: {workerURL?: URL | string});
  /** One inference at a time. Await completion before sending another frame. */
  detect(
    source: HTMLImageElement | HTMLVideoElement | HTMLCanvasElement | ImageBitmap | OffscreenCanvas,
    options?: {confidence?: number},
  ): Promise<Prediction>;
  close(): void;
}

export function cutout(image: HTMLCanvasElement, object: Detection): HTMLCanvasElement;

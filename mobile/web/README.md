# Sparrow in the browser

[Try a photo](https://sparrow.solenvo.com/examples/web/) or add Sparrow to your app. Sparrow detects objects and cuts them out in a Web Worker. Photos stay in the browser. The package includes the model, WebGPU support and a WebAssembly fallback.

## Use TypeScript or a bundler

Install [`@solenvo/sparrow`](https://www.npmjs.com/package/@solenvo/sparrow) from your app directory. The second command copies the worker, model and runtime into your static folder and requires Node.js 18 or later.

```sh
npm install @solenvo/sparrow
npx sparrow-assets public/sparrow
```

Save a photo as `public/photo.jpg`. This example assumes your app serves `public/` at its root. Run the following in a browser module to add a transparent cutout of each detected object to the page.

```ts
import { Sparrow, cutout } from "@solenvo/sparrow";

const model = new Sparrow({ workerURL: "/sparrow/worker.js" });
const photo = new Image();
photo.src = "/photo.jpg";

try {
  await photo.decode();
  const { image, objects, backend } = await model.detect(photo);
  console.log(backend, objects.length);
  for (const object of objects) {
    document.body.append(cutout(image, object));
  }
} finally {
  model.close();
}
```

If you serve your assets under a different path, adjust both URLs. The copy command leaves existing files intact. When upgrading, use a fresh directory if the files have changed and update `workerURL` to match.

## Use your own model

Export the checkpoint you trained in Python or Colab. Pick the input size you used for evaluation. This example uses the 192 × 192 raccoon detector. To set the default confidence on export, follow the [validation walkthrough](../../CUSTOM_DATA.md#save-the-cutoff-and-check-the-export).

```sh
python -m pip install -U 'sparrow-vision[export]'
sparrow export --model path/to/last.pt --format web --imgsz 192 --output raccoon.onnx
```

Save `raccoon.onnx` in your app’s `public/models/` folder. The file includes the labels, input size and confidence threshold. If your app only uses your own models, you can skip copying the bundled COCO weights.

```sh
npm install @solenvo/sparrow
npx sparrow-assets public/sparrow --runtime-only
```

With a photo at `public/photo.jpg`, this module prints the label, confidence and box for each object. If you export a segmentation checkpoint, the same code also displays cutouts.

```ts
import { Sparrow, cutout } from "@solenvo/sparrow";

const model = new Sparrow({
  workerURL: "/sparrow/worker.js",
  modelURL: "/models/raccoon.onnx",
});
const photo = new Image();
photo.src = "/photo.jpg";

try {
  await photo.decode();
  const result = await model.detect(photo);
  for (const box of result.objects) {
    console.log(box.name, box.score, box.x1, box.y1, box.x2, box.y2);
  }
  if (result.task === "segment") {
    for (const object of result.objects) {
      document.body.append(cutout(result.image, object));
    }
  }
} finally {
  model.close();
}
```

The browser fetches the model on the first call to `detect()`. Relative model URLs resolve against the page. Serve the model from your own site or enable CORS on the model host. For a detection checkpoint, `result.task` is `"detect"` and objects have boxes only. Use `--format web` for both tasks. It keeps the refined predictions and prepares a fixed-size FP32 graph for WebGPU and WebAssembly.

## Review a batch of photos

[Try the photo review](https://sparrow.solenvo.com/examples/web/inspect.html) or open `inspect.html` in the [web starter](https://github.com/Solenvo/sparrow/releases/latest/download/Sparrow-Web.zip) from a local server. To build it from the repository root, run these commands.

```sh
python mobile/build.py --out build/photo-review
python -m http.server 8080 --bind 127.0.0.1 --directory build/photo-review/web
```

Open [the review page](http://127.0.0.1:8080/inspect.html). Try the sample or choose the `.onnx` file from a web export. Leave confidence blank to use the model’s default. Select **Add photos** and include a few backgrounds where you expect no detections.

Look through **No detections** for misses. Click a photo to enlarge it. Flag images worth labeling, then use **Save results** to download JSON with file names, flags, confidence, errors and boxes in original image pixels. The page shows boxes for both detection and segmentation models. You can compare masks with annotations in the [validation review](https://github.com/Solenvo/sparrow/blob/main/CUSTOM_DATA.md#inspect-mistakes).

Photos and the selected model stay in your browser. The page never writes to the original files. Clear the batch to change the model or cutoff. The standalone build above uses WebAssembly. For WebGPU, see the [build options](https://github.com/Solenvo/sparrow/blob/main/mobile/README.md#build-the-local-archives).

## Choose a backend

By default, Sparrow tries hardware WebGPU on HTTPS or localhost. If it’s unavailable, Sparrow uses the CPU. If the GPU fails during a prediction, Sparrow retries the same frame once on the CPU and stays there for the rest of the session.

Each prediction reports `backend` as `"webgpu"` or `"wasm"`. To use the CPU from the start, pass `backend: "wasm"` alongside `workerURL`. For a GPU-only test, pass `backend: "webgpu"`. In that mode, `detect()` rejects if WebGPU fails. The first GPU prediction can take longer while the browser compiles shaders.

## Run the standalone example

Extract [Sparrow-Web.zip](https://github.com/Solenvo/sparrow/releases/latest/download/Sparrow-Web.zip) and run the command below inside the folder. You can also [build the example from source](https://github.com/Solenvo/sparrow/blob/main/mobile/README.md#build-the-local-archives).

```sh
python -m http.server 8080 --bind 127.0.0.1
```

Open [the example](http://127.0.0.1:8080/), choose a photo or try the skater and skateboard, then select **Save PNG** to download a cutout.

## Integrate a photo or video frame

For plain HTML without a bundler, copy the extracted contents of `Sparrow-Web.zip` into a folder named `sparrow` beside your page. This example imports `sparrow.js` directly from that folder.

```html
<img id="photo" src="./sparrow/skate.jpg" alt="Skater" width="320">
<script type="module">
  import { Sparrow, cutout } from "./sparrow/sparrow.js";

  const model = new Sparrow();
  const photo = document.querySelector("#photo");
  try {
    await photo.decode();
    const { image, objects } = await model.detect(photo);
    for (const object of objects) {
      console.log(object.name, object.score, object.x1, object.y1, object.x2, object.y2);
      document.body.append(cutout(image, object));
    }
  } finally {
    model.close();
  }
</script>
```

## Working with images and video

For either setup, use a browser with Web Workers and WebAssembly SIMD. Serve `.mjs` as JavaScript and `.wasm` as `application/wasm`. Use a same-origin image or one with CORS enabled.

Pass a loaded image, canvas, image bitmap or video element to `detect()`. For video, reuse the client between frames and wait for one result before asking for the next. Call `model.close()` when you finish to stop the worker and reject any pending request.

The returned `image` is a snapshot limited to 1,280 pixels on the longest side. Custom models read up to 4,096 pixels on the longest side before resizing the frame to the model’s input size. For live video, a smaller frame reduces memory use and transfer time.

Predictions include up to 60 objects per frame. Boxes use the snapshot’s top-left pixel coordinates. For the original photo, multiply x by `photo.naturalWidth / image.width` and y by `photo.naturalHeight / image.height`.

For segmentation, each object has a row-major probability map `roiProb` with `roiW × roiH` entries, starting at `ix1, iy1`. The bundled model uses a confidence threshold of 0.45. Custom models use their exported threshold. Pass `{confidence: 0.3}` as the second argument to override either.

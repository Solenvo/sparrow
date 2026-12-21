# Sparrow in the browser

[Try a photo](https://sparrow.solenvo.com/examples/web/) or add Sparrow to your app. Photos stay in the browser. Detection uses WebAssembly SIMD on a single CPU thread in a Web Worker.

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
  const { image, objects } = await model.detect(photo);
  for (const object of objects) {
    document.body.append(cutout(image, object));
  }
} finally {
  model.close();
}
```

If you serve your assets under a different path, adjust both URLs. The copy command leaves existing files intact. When upgrading, use a fresh directory if the files have changed and update `workerURL` to match.

## Run the standalone example

Extract [Sparrow-Web.zip](https://github.com/Solenvo/sparrow/releases/download/v1.2.1/Sparrow-Web.zip) and run the command below inside the folder. From a source checkout, run `python mobile/build.py` first and serve `build/mobile/web`.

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

For either setup, serve `.mjs` as JavaScript and `.wasm` as `application/wasm`. Use a same-origin image or one with CORS enabled.

Pass a loaded image, canvas, image bitmap or video element to `detect()`. For video, reuse the client between frames and wait for one result before asking for the next. Call `model.close()` when you finish to stop the worker and reject any pending request.

The returned `image` is the snapshot analyzed, limited to 1,280 pixels on the longest side. Boxes use its top-left pixel coordinates. For the original photo, multiply x by `photo.naturalWidth / image.width` and y by `photo.naturalHeight / image.height`. Each object has a row-major probability map `roiProb` with `roiW × roiH` entries, starting at `ix1, iy1`. The default confidence threshold is 0.45. Pass `{confidence: 0.3}` as the second argument to lower it.

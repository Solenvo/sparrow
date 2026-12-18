# Sparrow in a mobile browser

Extract [Sparrow-Web.zip](https://github.com/Solenvo/sparrow/releases/download/v1.1.0/Sparrow-Web.zip) and run the command below inside the folder. From a source checkout, run `python mobile/build.py` first and serve `build/mobile/web`. The worker loads the model and ONNX Runtime from the same directory on the first request.

```sh
python -m http.server 8080 --bind 127.0.0.1
```

Open [the example](http://127.0.0.1:8080/) in a browser with WebAssembly SIMD and Web Workers. Choose a picture or try the skater and skateboard. The file picker and Save PNG link use the browser's normal controls.

## Integrate a photo or video frame

Copy the directory into your static assets as `sparrow`. Serve `.mjs` as JavaScript and `.wasm` as `application/wasm`. Use a same-origin image or one with CORS enabled.

```html
<img id="photo" src="./sparrow/skate.jpg" alt="Skater" width="320">
<script type="module">
  import {Sparrow, cutout} from "./sparrow/sparrow.js";
  const model = new Sparrow();
  const photo = document.querySelector("#photo");
  await photo.decode();
  const {image, objects} = await model.detect(photo);
  for (const object of objects) {
    console.log(object.name, object.score, object.x1, object.y1, object.x2, object.y2);
    document.body.append(cutout(image, object));
  }
  model.close();
</script>
```

Pass a loaded image, canvas, image bitmap or video element. Reuse the client between frames. Wait for one result before asking for the next. Calling `close()` stops the worker and rejects any pending request. This example uses a single WebAssembly thread on the CPU.

The returned `image` is the snapshot analyzed, limited to 1,280 pixels on the longest side. Boxes use its top-left pixel coordinates. For the original photo, multiply x by `photo.naturalWidth / image.width` and y by `photo.naturalHeight / image.height`. Each object has a row-major probability map `roiProb` with `roiW × roiH` entries, starting at `ix1, iy1`. The default confidence threshold is 0.45. Pass `{confidence: 0.3}` as the second argument to lower it.

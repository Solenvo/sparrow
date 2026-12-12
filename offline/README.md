# Sparrow Offline

Turn a photo into transparent cutouts or a poster with the 2.72M Sparrow model. The two example photos, runtime, model and licenses fit in one HTML file.

1. [Build Sparrow Offline](#build-from-source) or download **Sparrow-Offline.zip** from [GitHub Releases](https://github.com/Solenvo/sparrow/releases) once available.
2. Extract the HTML file and open it in a recent desktop browser. You can disconnect before opening it.
3. Choose **Film frame** to run the model on the bird from the launch film, or **Skatepark** to select the skater and skateboard separately. Click again to cycle through overlapping subjects.
4. Open, paste or drop your own photo. Save the selected PNG, or use **Export options → Save all cutouts** for a ZIP of separate transparent images.

Sparrow starts on **CPU** using WebAssembly. Choose **GPU** to rerun the current photo with WebGPU. The first run can take longer while the browser compiles shaders. Some operations still run on CPU. When the graphics device is unavailable or lost, Sparrow automatically retries on CPU. You can switch back to CPU during GPU startup.

The timer covers the model call on a 640 × 640 input. The working photo is limited to 1,280 pixels on the longest side. Results cover 80 COCO classes. Small differences in pixel values, masks and crop bounds are possible between browsers and devices.

### Developer export

**Export options → For developers** saves predictions for one image. Use this to test an importer or inspect a difficult example. The ZIP contains the full working photo, a COCO JSON file with boxes, scores, category IDs and binary masks, and a Sparrow dataset YAML. Masks use a threshold of 0.47. The transparent PNGs use a soft edge. Review any predicted annotations before training and keep evaluation labels independent.

### Build from source

Run these commands from the repository root. Building requires Python, ONNX and the pinned ONNX Runtime Web distribution. The builder checks the runtime files against SHA-256 digests. The generated app does not fetch models, scripts or images.

```bash
python -m pip install onnx==1.21.0
mkdir -p build/runtime
(cd build/runtime && npm pack onnxruntime-web@1.22.0 --ignore-scripts --silent && tar -xzf onnxruntime-web-1.22.0.tgz package/dist)
python offline/build.py --ort-dist build/runtime/package/dist
(cd build/offline && sha256sum --check Sparrow-Offline.sha256)
```

For an offline build, point `--ort-dist` at an existing installation of `onnxruntime-web@1.22.0/dist`. The app uses the original web graph on CPU. For WebGPU, [compat.py](compat.py) splits large concatenations, rewrites vector products as column products and removes redundant pooling rounding when every window fits exactly. Both graphs share the trained weights.

### Verify the release

The optional verifier extracts the ZIP into a temporary directory, opens the file with networking disabled and checks real predictions, PNGs, every exported mask and the empty-result case. The WebGPU check requires a WebGPU adapter and deliberately disconnects the app's own device to test recovery. Inspect `software_adapter` in the report before drawing conclusions about GPU hardware.

```bash
python -m pip install ".[coco]" playwright
python -m playwright install chromium
python offline/verify.py build/offline/Sparrow-Offline.html --photo demo/examples/street_scene.jpg
python offline/verify.py build/offline/Sparrow-Offline.html --device fallback
python offline/verify.py build/offline/Sparrow-Offline.html --device webgpu --headed
```

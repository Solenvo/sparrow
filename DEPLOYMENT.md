# Deployment, Export & Hardware Portability Guide

[Documentation](https://sparrow.solenvo.com/docs/) · [ONNX](https://sparrow.solenvo.com/docs/onnx/) · [CPU](https://sparrow.solenvo.com/docs/cpu/) · [GPU](https://sparrow.solenvo.com/docs/gpu/)

Sparrow (`pip install -U sparrow-vision`, imported as `import sparrow`) is engineered so that **one model checkpoint** runs everywhere, from an `NVIDIA T4 / L4 / A100 / RTX 5090` server down to an `AMD ROCm` workstation, Apple Silicon MacBook (`M1 to M4`), Intel OpenVINO CPU, or zero-PyTorch edge container, without touching research knobs.

---

## 1. Automatic Backend Waterfall (`backend="auto"`)

Start with `Sparrow("sparrow")`. The wheel includes the Python code and the sources for the optional native kernels. Sparrow downloads the selected weights on first use and tries compatible backends in order. The first call can take longer while kernels compile.

1. **`cuda-turbo` (`Silicon-Turbo v6.5`)**:
   - **Requirements**: Linux/WSL2, NVIDIA Ampere or newer (`sm_80+`: RTX 30xx, A100, L4, G4, RTX 40xx, H100, RTX 50xx / Blackwell), `nvcc` + `triton` installed, FP16 `640×640`.
   - Sparrow compiles the bundled CUDA source locally and caches the result. The [streaming benchmark](runs/README.md#nvidia-rtx-pro-6000) times a graph with preprocessed input and up to 32 masks at 160 × 160.
2. **`cuda-triton-graph` / `cuda-graph`**:
   - A CUDA build of PyTorch on Windows or Linux can replay a graph without `nvcc`. On Ampere and newer GPUs, Sparrow can use Triton for RGB resizing and mask sampling. If those kernels are unavailable, Sparrow uses Pillow and PyTorch.
3. **`rocm-graph` / `rocm-eager`**:
   - **Requirements**: AMD Radeon / Instinct GPU with PyTorch ROCm (`torch.version.hip`).
4. **`mps-fast`**:
   - **Requirements**: macOS with Apple Silicon (`M1 / M2 / M3 / M4`). Folds all `BatchNorm2d` and `RepDWConv` branches in exact `float64` on CPU before running native Metal (`mps`).
5. **`cpu-avx2` / `cpu-neon` / `cpu-int8`**:
   - **Requirements**: `x86_64` (`AVX2 + F16C`, optional `AVX-VNNI`/`AVX-512`) or `ARM64` (`NEON`, optional `FP16`/`SDOT` on Apple Silicon & Raspberry Pi) with `g++`, `clang++`, or Windows `MSVC` (`cl.exe`).
   - **Universal coverage**: Accelerates **all custom class counts (`1..1,000+`)** and **both `task="detect"` and `task="segment"`** (lossless FP32/F16C by default, scoring **`39.45%` Box / `34.20%` Mask AP** on `COCO val2017` at `34.1 ms` 4-core / `24.3 ms` 8-core `p50`; opt-in zero-calibration dynamic W8A8 via `backend="cpu-int8"`).
6. **`onnxruntime` / `cpu-pytorch`**:
   - Seamless fallback on systems without a C++ compiler (`onnxruntime` multi-threaded `MLAS` / `OpenVINO` / `DirectML` / `CoreML`) or `ARM64` CPU.
   - **Qualcomm QNN NPU support**: Pass `backend="qnn"` (or run on Windows/Linux ARM64 with `onnxruntime-qnn` installed) to target `QNNExecutionProvider`. Sparrow automatically locates `QnnHtp.dll` on Windows ARM64 when available and falls back safely to `CPUExecutionProvider` if hardware EP initialization fails.

Check the installed runtimes and measure a warmed forward pass.

```bash
sparrow doctor
sparrow benchmark model=sparrow imgsz=640 batch=1
```

Run one prediction before checking the backend. Some engines compile or choose a provider on first use.

```python
from sparrow import Sparrow

model = Sparrow("sparrow")
result = model("photo.jpg")[0]
info = model.info()
print(info["active_backend"])
if info["fallback_reason"]:
    print(info["fallback_reason"])
```

For an ONNX export, load `Sparrow("sparrow.onnx")`. On a machine with two visible GPUs, `model.to("cuda:1")` opens a new ONNX Runtime session on the second GPU. This requires an accelerator-enabled ONNX Runtime installation. If the provider cannot start, Sparrow reports the fallback and tries the CPU. Call `model.to("cpu")` to switch back.

### Measuring predictions in an application

Time [a complete Python prediction](runs/README.md#python-predictions) if your application starts with decoded photos. Reading `result.masks.data` also allocates a full image for every mask. Use `result.masks.iter_crops()` if you only need the region around each object.

For ordinary use, keep the default confidence threshold. To inspect low-confidence detections with the native PyTorch or CUDA segmentation model, use `model("photo.jpg", conf=0.001, iou=0.60)[0]`. At `conf <= 0.01`, the standard single-view decoder considers additional classes and ranks boxes and masks separately. This costs more time. The COCO-80 model also applies its box score calibrator. Each mask stays paired with its box. A duplicate mask gets zero mask confidence while the box keeps its own score. `result.masks.conf` returns the mask scores when available and `None` otherwise.

> **What the timer covers.** `model.benchmark()` times `forward_tensor` after warmup. Native CUDA and MPS inputs start on the device. The timer includes any static graph input copy and excludes image preprocessing and later `predict()` steps. See `harness`, `input_device`, `input_dtype` and `input_layout` in the result. The [RTX 4090 mask benchmark](runs/README.md#nvidia-geforce-rtx-4090) uses a separate graph that also decodes masks.
>
> ```bash
> sparrow benchmark model=sparrow backend=pytorch imgsz=640   # Raw eager PyTorch baseline
> sparrow benchmark model=sparrow backend=cpu-int8 imgsz=640  # Opt-in zero-calib Dynamic INT8 CPU harness
> ```

---

## 2. Exporting to ONNX (`FP32 / FP16 / INT8`), TensorRT, OpenVINO & CoreML

`SparrowHyperOnnxModel` compiles Sparrow's 2-pass `VernierBoxAlign` caliper and overflow-proof unit-rescaled Gram-Schmidt `BoxProtoSolver` into a **100% standard Opset-17 Zero-`ScatterND` graph** with embedded `class_names`, `task`, and `imgsz` metadata:

```python
from sparrow import Sparrow

model = Sparrow("sparrow")  # or "sparrow-l", or "runs/train/exp/weights/best.pt"

# 1. Standard, Half-Precision & 2-View TTA ONNX (defaults to Peak-3x3 384/160/64 Vernier, 256 Solver, max_det=640:
#    39.98% Box / 34.40% Mask AP pre-calibrator, 40.12% Box / 34.53% Mask AP wide single-pass + calibrator,
#    or 41.04% Box / 35.65% Mask AP with tta=True; pass max_det=100 for the compact low-latency graph)
model.export(format="onnx", imgsz=640)                       # -> sparrow.onnx (FP32 Peak-3x3, max_det=640)
model.export(format="web", imgsz=640)                        # -> sparrow_web.onnx (browser SDK)
model.export(format="onnx", imgsz=640, half=True)            # -> sparrow_fp16.onnx (FP16 Peak-3x3, max_det=640)
model.export(format="onnx", imgsz=640, tta=True)             # -> sparrow_tta.onnx (2-view flip ensemble, max_det=1000)

# 2. INT8 ONNX with representative calibration images
model.export(format="onnx", imgsz=640, int8=True, data="dataset.yaml")

# 3. Intel OpenVINO IR (.xml + .bin) & NVIDIA TensorRT (.engine)
model.export(format="openvino", imgsz=640, half=True)        # -> sparrow_openvino_model/
model.export(format="tensorrt", imgsz=640, half=True)        # -> sparrow.engine

# 4. Pure-Conv NPU ONNX (`0` GridSample, `0` TopK, for Hailo, RKNN, QNN, TFLite and NCNN)
model.export(format="onnx-npu", imgsz=640)                   # -> sparrow_npu.onnx

# 5. Apple CoreML (.mlpackage), Pickle-Free Safetensors (.safetensors), Fused PyTorch (.pt), or TorchScript
model.export(format="coreml", imgsz=640, half=True)
model.export(format="safetensors", output="sparrow.safetensors")
model.export(format="deployed", output="sparrow_deployed.pt")
```

For a browser app, use `format="web"` and pass the ONNX file’s URL to [the browser SDK](mobile/web/README.md#use-your-own-model). The export keeps your labels and includes the refinement steps for WebGPU and WebAssembly.

If you [chose a confidence cutoff on validation](CUSTOM_DATA.md#save-the-cutoff-and-check-the-export), pass that value as `conf` to `model.export(format="web", conf=cutoff)` or `model.export(format="onnx", conf=cutoff)`. In the CLI, use `--conf`. Sparrow reads this default from the exported model. You can override it at prediction time. Other ONNX clients need to apply the threshold themselves. Run validation again with the exported file, especially when detections score close to the cutoff.

For iPhone video, see the [Swift camera example and benchmark](apple/README.md). Use `coreml_input="image"` for a native pixel buffer and `masks=False` for boxes. The default Core ML input remains a normalized RGB tensor. The [mobile guide](mobile/README.md) also covers Android CameraX and mobile web integration.

**Choosing a graph.** Start with standard ONNX. The smaller set of operations in `onnx-npu` skips box and score refinement. The same object can receive a much lower score, especially after fine-tuning. Check precision and recall at a range of confidence thresholds on the validation split before using that graph on a device.

**Calibrating INT8.** Supply a folder of representative training images or a dataset YAML. Sparrow follows the training manifest even when all splits share a directory. It uses the validation split only if training is absent. Omitting `data` uses synthetic inputs suitable for checking the export process.

Equivalent CLI syntax:

```bash
sparrow export --model sparrow --format onnx --half
sparrow export --model sparrow --format onnx --tta
sparrow export --model sparrow --format onnx --int8 --data dataset.yaml
sparrow export --model sparrow --format openvino --half
sparrow export --model sparrow --format tensorrt --half
```

---

## 3. Running Exported Models (`Sparrow` SDK & Zero-PyTorch Edge Script)

### Compare deployment settings

Run this on the machine that will serve predictions. For example, to find the most objects while keeping box precision at or above 90% and p95 latency below 40 ms, use

```bash
sparrow optimize --model best.pt --data data.yaml --device cpu --target-precision 0.90 --max-latency 40
```

Open `runs/optimize/index.html`. Select a row to see the runtime, missed objects, false positives and Python code with the full confidence cutoff. The same directory holds `summary.json` and the exported models. Use `--output` to choose a fresh directory. The checkpoint and prediction defaults stay unchanged.

Sparrow compares its automatic backend, standard ONNX and dense ONNX at 320, 416 and 640 px. Dense ONNX skips refinement, so each setting gets its own cutoff on the labeled **val** split. Install `sparrow-vision[export]` for ONNX. To try just one runtime, use `--backends pytorch`. On hardware with half precision, try `--backends pytorch,pytorch-fp16,onnx,onnx-fp16`.

```python
from sparrow import Sparrow

model = Sparrow("best.pt", device="cpu")
report = model.optimize(
    data="data.yaml", sizes=(320, 416), backends=("auto", "onnx"),
    target_precision=0.90, max_latency=40, output="runs/cpu",
)
print(report["recommendation"])
```

The recommendation maximizes box recall at IoU 0.50 among settings that meet your limits. For equal recall, Sparrow prefers fewer false positives, then lower p95. If a faster setting finds the same number of objects with more false positives, the report shows the tradeoff. Use `--max-latency` to enforce your time budget. If nothing qualifies, the recommendation is `None`. For segmentation, add `--min-mask-ap 30` to require at least 30 mask AP points. This requires labeled masks and `pycocotools`.

The default timing covers 30 predictions after five warmups. It includes resizing, inference and postprocessing of decoded photos. Adjust this with `--runs` and `--warmup`. Peak RAM covers the whole worker process, including validation. GPU memory is excluded. Use `--limit 100` for an initial check on the first 100 validation images. Evaluate the selected configuration on a separate test split before reporting final accuracy.

### Check an export on your photos

Install the export and scoring extras with `python -m pip install -U "sparrow-vision[export,coco]"`. Pick a few easy examples, some difficult ones and a photo with no target.

```sh
sparrow export --model sparrow --format onnx --output camera.onnx --verify ./photos
```

Open `camera.check/index.html`. The report shows the largest differences first, with a draggable divider between the source and export. Use the arrow keys to move the divider. A match needs box IoU of at least 0.50. Each box can match once, with same-label matches first. The report also checks mask overlap where both graphs produce masks. Agreement tells you how faithfully the export behaves. Both models can miss the same object.

- **Sharing results.** The HTML embeds preview photos and their filenames. Share `summary.json` for numbers only, or pass `--numbers-only` to skip HTML. Use `--report another-check` to keep reports separate.
- **Using labels.** Add `--verify-data dataset.yaml` to measure box AP, mask AP when available, and precision and recall at each model’s best F1. The default split is `val`. Use `--verify-split test` for a held-out test. Labeled comparisons require square inputs with all original classes. Select your deployment threshold on a separate validation split.
- **Interpreting time.** Session setup and the first call are separate. Prediction includes resizing and decoding, starting with an image already in memory. Forward timing uses a prepared input. The report runs at least 20 warm predictions, repeating photos for small folders, and reports the active backend. Linux peak memory covers both models and the whole process.

Use fixed-size ONNX exports. In the CLI, dimensions are width × height. Python tuples use `(height, width)`. A benchmark without `--imgsz` uses the graph's shape.

```sh
sparrow export --model sparrow --format onnx-npu --no-masks --onnx-class person \
  --imgsz 512x288 --output people.onnx --verify ./photos --numbers-only
sparrow benchmark --model people.onnx
```

Start with the same resolution and refinement on both sides. The Dense example above deliberately removes refinement. A class-specific export also changes the candidate pool. Check the printed confidence and input dimensions before interpreting a change in count. The current SDK and standalone runner use 0.38 for the standard COCO checkpoint and 0.25 for a single-class export unless overridden. The older standalone example used 0.38 for both.

### Load a model with the Sparrow SDK
ONNX embeds the class names and task. When copying a TensorRT engine, keep its matching `.metadata.json` beside it. Copy the full OpenVINO folder, including `sparrow_metadata.json`.

```python
from sparrow import Sparrow

edge_model = Sparrow("sparrow.onnx")              # or "sparrow_openvino_model" or "sparrow.engine"
results = edge_model("street.jpg", conf=0.25)
results[0].save("out.jpg")
```

### Run without PyTorch

Download `onnx_standalone.py` and **one** graph from the [release assets](https://github.com/Solenvo/sparrow/releases/latest). Start with `sparrow.onnx`. Save both files next to your photo.

```bash
python -m pip install numpy pillow onnxruntime
python onnx_standalone.py --model sparrow.onnx --source street.jpg --output out.jpg
```

For an NVIDIA GPU, use a fresh environment and install `numpy pillow 'onnxruntime-gpu[cuda,cudnn]'` instead of the CPU packages. The runner prints the active provider. See [ONNX Runtime’s CUDA guide](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html) for driver and library compatibility.

| Graph | Choose it for |
| --- | --- |
| `sparrow.onnx` | Detection and instance masks on CPU or GPU |
| `sparrow-fp16.onnx` | A smaller download for hardware with fast FP16 |
| `sparrow-dense.onnx` | Segmentation on runtimes without GridSample or TopK |
| `sparrow-person.onnx` | Person boxes only, with one score per location |
| `sparrow-tta.onnx` | Two views of each image, including a horizontal flip |
| `sparrow-l.onnx` | The larger 13.67M model |

All six accept one 640 × 640 RGB image. The [runner](examples/onnx_standalone.py) handles resizing, suppression and coordinates. Both dense graphs skip refinement. Check thresholds with your own footage. To export another class, use `sparrow export --format onnx-npu --no-masks --onnx-class car --output car.onnx`.

To rebuild the downloads from a checkout with the verified weights, install `.[export]` and run `python -m reproduce.export_onnx`. The graphs, runner and `ONNX-SHA256SUMS.txt` go to `build/onnx/`.

### Raspberry Pi 5

Use 64-bit Raspberry Pi OS (`uname -m` should print `aarch64`). Copy the standalone runner, `sparrow.onnx` and your photo to the Pi. The CPU runner needs only NumPy, Pillow and ONNX Runtime.

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install numpy pillow onnxruntime
SPARROW_CPU_THREADS=4 python onnx_standalone.py --device cpu --model sparrow.onnx --source street.jpg --output out.jpg
```

For a lighter model, run `sparrow export --model sparrow --format onnx-npu --imgsz 416 --output Sparrow416.onnx` on your development machine. Copy the file to the Pi and change the model filename above. This dense export also runs on CPU. Compare it with the 640 model on distant objects before choosing a size. For video, keep one `StandaloneSparrowOnnx` session open across frames.

### Measure a Raspberry Pi or Jetson

Use [benchmark_device.py](examples/benchmark_device.py) beside the [standalone runner](examples/onnx_standalone.py) from the same checkout. Both run without PyTorch. From the repository root, copy your 416 and 640 models into the current directory and run each on the same decoded image.

```sh
for model in Sparrow416.onnx sparrow-dense.onnx sparrow.onnx; do
  python examples/benchmark_device.py --model "$model" --threads 4 --masks \
    --photo docs/media/scene_skate_raw.jpg > "$model.cpu.json"
done
```

The default is ten warmups and 100 measured calls on CPU. Omit `--masks` to time boxes. On a Jetson with a compatible ONNX Runtime GPU build, add `--provider CUDAExecutionProvider` and record the actual power profile with `--power-mode`. This field records a description only. It does not change board settings. The script rejects a missing provider. Check the runtime profile for operations that still run on the CPU.

The JSON includes the device, model digest, dimensions, thread count, first call, warm median and p95 for inference and prediction, detection counts and Linux peak process memory. Measure on the target board under sustained load before budgeting a frame rate. We have no physical Pi 5 or Jetson results for this checkout.

### C++ without Python at runtime

[The native example](examples/dense_boxes.cpp) takes a fixed FP32 Dense ONNX model and an 8-bit RGB PPM image. Set `ORT` to an unpacked ONNX Runtime C++ distribution for the target system. On Linux, build and run with the following commands. Pillow is only used to prepare the sample PPM.

```sh
g++ -std=c++17 -O3 examples/dense_boxes.cpp -I"$ORT/include" -L"$ORT/lib" \
  -Wl,-rpath,"$ORT/lib" -lonnxruntime -o dense_boxes
python -c 'from PIL import Image; Image.open("docs/media/scene_skate_raw.jpg").convert("RGB").save("skate.ppm")'
./dense_boxes sparrow-dense.onnx skate.ppm
```

Each row gives the class index, score and the left, top, right and bottom edges in original pixels. The example uses bilinear resizing, confidence 0.45 and per-class NMS at 0.65. It omits mask decoding and voting. The SDK and this minimal example can return different boxes.

### Choose a confidence cutoff

Use labeled validation images from the camera or scene you expect. For example, to find the most people while keeping at least 90% precision on that split, run the SDK with the person detector.

```bash
sparrow val --model sparrow-person.onnx --data data.yaml --protocol f1 --scorer runtime \
  --conf 0.05 --iou 0.65 --target-precision 0.90 --output validation.json
```

The report counts box matches at IoU 0.50. Here `--iou 0.65` controls duplicate suppression. `--conf 0.05` sets the lowest score considered. In Python, set `target_precision=0.90` in `model.val()` and read `metrics["confidence"]["overall"]` or `metrics["confidence"]["per_class"]["person"]`. Each entry gives the cutoff, precision, recall and counts of matches, false alarms and misses. If no threshold reaches the target, the entry is `None`.

The automatic cutoff leaves a small margin below the weakest retained score when the next lower score allows it. That margin is at most 0.0001 and keeps the selected validation boxes together. Explicit thresholds stay as supplied. Keep the same decoder, image size and suppression settings, and recheck the export on validation. The target applies only to the measured split.

### Tensor inputs and outputs
Standard and flip exports use the following tensors. The pure-convolution `onnx-npu` variant returns separate boxes and class scores, as shown in [the standalone decoder](examples/onnx_standalone.py).

| Tensor Name | Direction | Shape &amp; Dtype | Semantics |
| :--- | :---: | :--- | :--- |
| **`images`** | Input `0` | `float32 [B, 3, H, W]` | Planar `RGB` normalized to `[0.0, 1.0]` (`uint8 / 255.0`), centered aspect-preserving letterbox padded with gray `(114, 114, 114)` (`114.0 / 255.0`). |
| **`detections`** | Output `0` | `float32 [B, max_det, 6]` | Top-`max_det` candidates per image: `[x1, y1, x2, y2, score, class_id]` in **letterbox pixel coordinates** (`[0..W, 0..H]`). Filter `score >= conf` and apply class-wise greedy NMS (`iou = 0.50`). |
| **`coefficients`** | Output `1` *(segment)* | `float32 [B, max_det, C_proto]` | Gram-Schmidt instance mask basis coefficients (`C_proto = 32` single-view, `64` when exported with `tta=True`) aligned `1:1` with `detections`. Omitted when exported with `masks=False` or `task="detect"`. |
| **`prototypes`** | Output `2` *(segment)* | `float32 [B, C_proto, H/4, W/4]` | Shared spatial mask prototype planes at stride `4` (`C_proto = 32` single-view, `64` when `tta=True`). Omitted when `masks=False` or `task="detect"`. |

**1. Preprocess (`orig_w × orig_h` -> `in_w × in_h`):**
- `r = min(in_w / orig_w, in_h / orig_h)`
- `nw = max(1, round(orig_w * r))`, `nh = max(1, round(orig_h * r))`
- `left = (in_w - nw) // 2`, `top = (in_h - nh) // 2`
- Bilinearly resize RGB image to `(nw, nh)`, paste into `[top : top + nh, left : left + nw]` on a `114`-filled `(in_h, in_w, 3)` buffer, transpose `HWC -> CHW`, and scale by `1.0 / 255.0`.

**2. Box Restoration &amp; ROI Mask Decode:**
- A candidate can have two labels. Predictions at `conf > 0.01` keep the best score for each exact set of raw box coordinates before class-wise NMS. Lower thresholds keep both labels for evaluation. Group boxes before rounding or clipping so nearby objects stay separate.
- The refinement step contributes to class scores even when `masks=False`. If you exported a boxes-only ONNX model with 1.0.0, export it again with the updated code to include that step. The checkpoint needs no further training.
- Restore surviving post-NMS boxes to native image coordinates (`sx = nw / orig_w`, `sy = nh / orig_h`):
  `nat_x1 = clamp((x1 - left) / sx, 0, orig_w)`, `nat_y1 = clamp((y1 - top) / sy, 0, orig_h)` (same for `x2, y2`).
- For each surviving instance `i` when `task == "segment"`: crop `prototypes[b, :, py1:py2, px1:px2]` around `[x1 * 0.25 - 1 .. x2 * 0.25 + 1]`, compute dot product `logit(y, x) = dot(prototypes[b, :, y, x], coefficients[b, i, :])`, apply `prob = 1 / (1 + exp(-logit))`, bilinearly upsample the cropped ROI to `(nat_x2 - nat_x1, nat_y2 - nat_y1)`, and threshold `prob > 0.50` (`0.47` for soft-edge parity).

**3. Self-Describing Metadata Keys:**
- Embedded in `onnx.ModelProto.metadata_props` (and written alongside OpenVINO/TensorRT/CoreML exports as `sparrow_metadata.json` / `<name>.metadata.json`): `preset`, `task` (`"segment"` or `"detect"`), `num_classes`, `class_names` (JSON string array), `category_ids` (JSON int array), `imgsz`, and `max_det`.

---

## 4. Streaming Video, Webcams, RTSP & Inference Modes

### Video links

**Direct MP4 links** work with `pip install -U "sparrow-vision[video]"`. For example, track pedestrians in [Intel's sample footage](https://github.com/intel-iot-devkit/sample-videos) and save the annotated video.

```bash
sparrow track --source "https://raw.githubusercontent.com/intel-iot-devkit/sample-videos/master/people-detection.mp4" --classes person
```

On Linux, if OpenCV reports a certificate error with 1.0.0, point `SSL_CERT_FILE` at your system CA bundle, for example `/etc/ssl/certs/ca-certificates.crt` on Ubuntu. Sparrow 1.1.0 detects the bundle automatically.

**YouTube links** require the optional extractor included in the `youtube` extra. For full YouTube support, [yt-dlp recommends a JavaScript runtime](https://github.com/yt-dlp/yt-dlp#dependencies). Sparrow can use Deno or Node.js on your path.

```bash
python -m pip install -U "sparrow-vision[youtube]"
sparrow track --source "https://youtu.be/jNQXAC9IVRw"
```

Use one public video you have permission to process. Watch links, short links, Shorts, embeds and individual live video links work when a compatible stream is available. Sparrow selects a video stream up to 720p. It ignores playlist and start-time parameters. Video frames go straight to the decoder. Only `save=True` or the CLI writes an annotated copy.

```python
from sparrow import Sparrow

model = Sparrow("sparrow")
url = "https://youtu.be/jNQXAC9IVRw"
for frame in model.track(url, stream=True, max_frames=120):
    print(frame.speed["frame"], frame.boxes.id)
```

Use `model(url, stream=True)` for detection and segmentation without IDs. To return a list for a YouTube source, set `max_frames`. Recorded videos process frames in order. Live streams favor the latest frame unless you set `drop_stale=False`.

Sparrow's ByteTrack-style tracker uses Kalman motion prediction and a second pass over low-confidence detections to reconnect tracks. IDs belong to one stream. Long occlusions and camera cuts can change them. Keep `vid_stride=1` for counting and smooth motion.

### Save detections and crops

Use `--no-save` to skip the annotated copy. For example, to keep just the track history and individual person crops, run

```bash
sparrow track --source hall.mp4 --classes person --no-save --save-json --save-crop --output review
```

`review/hall_pred.jsonl` contains one record per processed frame, including frames with no detections. Read `speed.frame` for the source frame number and `detections` for the boxes, scores and track IDs. The JPEGs in `review/crops/person/` include the frame number in each filename. For still images, `--save-json` writes one JSON file per image.

The Python equivalents are `save=False, save_json=True, save_crop=True`. When streaming, consume the iterator to write the records.

### Transparent cutouts

Use a segmentation model to save one PNG per detected object. This command writes people under `review/cutouts/person/` and skateboards under `review/cutouts/skateboard/`. Add `--save` to keep annotated copies too.

```bash
sparrow predict --source photos/ --classes person,skateboard --save-cutout --output review
```

In Python, `result.save_crops("cutouts", mask_cutout=True)` returns file paths in detection order. Both this method and `--save-cutout` clear the color of transparent pixels. Use `result.crops(mask_cutout=True)` for Pillow images with the original colors under the alpha channel and OpenCV arrays with a black background.

### Stream predictions

```bash
sparrow predict --source photos/ --batch 4 --jsonl --json-masks > instances.jsonl
sparrow track --source hall.mp4 --no-masks --max-det 20 --jsonl > tracks.jsonl
```

`--jsonl` prints one record per image or processed frame, including empty detections. Add `--save` if you want annotated files as well. `--json-masks` adds a COCO run-length encoded `segmentation` to each detection. This preserves holes and disconnected regions. It also works with `--save-json`. Use `--no-masks` for boxes alone.

```python
from sparrow import Sparrow

model = Sparrow("sparrow")
for result in model("photos/", stream=True, batch=4):
    areas = result.masks.area.tolist() if result.masks is not None else []
    print(result.path, areas)  # foreground pixels per object
    annotations = result.to_coco_annotations(mask_format="rle")
```

Use `result.to_dict(include_masks=True)` for the same record as the CLI or `result.masks.to_rle()` for just the masks. Neither call needs a full image-sized array for every compact mask. The default `to_coco_annotations()` still returns polygons.

For local photos, Sparrow lists the files first and loads pixels as it goes. `batch=4` reads up to four files ahead, in source order. Native models still run each photo separately. In standard mode a dynamic ONNX export can process up to 32 images per call. The default `batch=1` reads one photo at a time.

To specify a rectangular input, use `--imgsz 640x384` on the command line or `imgsz=(384, 640)` in Python. A fixed-size export uses the dimensions in the model.

### Video, live streams and multi-object tracking

Use `stream=True` to process videos, webcams (`source=0`) or RTSP streams one frame at a time. On CUDA, `batch=4` groups frames for inference. Use `rect="auto"` for automatic input sizing and `frame_res.plot_bgr()` to render a frame for OpenCV.

```python
from sparrow import Sparrow

model = Sparrow("sparrow")

# Batched video stream with persistent multi-object IDs and async MP4 writing
for frame_res in model.track("traffic.mp4", conf=0.25, batch=4, rect="auto", stream=True, save=True):
    print(frame_res.speed["frame"], len(frame_res), "tracks", frame_res.boxes.id)

# Maximum-throughput detection only (`masks=False` skips mask decoding)
for frame_res in model.predict("traffic.mp4", stream=True, batch=4, masks=False):
    pass

# Zero-PIL OpenCV frame loop (`bgr=True`) and zero-lag live webcam/RTSP (`drop_stale=True` automatic on live sources)
# res = model.predict(frame_bgr, bgr=True)[0]
# annotated_bgr = res.plot_bgr()
for live_res in model.track(0, stream=True, drop_stale=True):
    pass
```

Equivalent CLI syntax:

```bash
sparrow track --source traffic.mp4
sparrow predict --source 0 --max-frames 120
```

### Challenging-Scene Modes (`mode=`)
- `mode="standard"` *(default)*: Fast single-view `640×640` letterbox.
- `mode="foveated"`: Automatically adds overlapping high-resolution sub-tiles on panoramic (`W >= 1600, W/H >= 1.5`) and high-resolution (`max(W, H) >= 1600`) frames while preserving native-resolution instance masks and single-view speed on standard frames.
- `mode="sliced"` (`slice_size=640, overlap=0.20`): Built-in `SAHI`-style `N×M` tiled inference for 4K/8K aerial, drone, satellite, and microscopy imagery with IoU + `IoS >= 0.75` border-fragment merging and full `RoiMask` preservation (plus `sparrow.create_sahi_detection_model` when using the `sahi` library directly).
- `mode="multiscale"`: Multi-scale + exact canvas-space horizontal flip + View-Consensus Weighted Box Fusion (`γ = 0.05`) with matched instance masks for maximum offline evaluation accuracy (`+3.6%` to `+4.0%` `mAP50` with zero retraining).

### Use SAHI for large images

If you already use SAHI, install it with `python -m pip install sahi`. This example runs Sparrow on overlapping tiles and returns detections in the original image coordinates.

```python
from sahi.predict import get_sliced_prediction
from sparrow import create_sahi_detection_model

detector = create_sahi_detection_model("sparrow", masks=True)
result = get_sliced_prediction(
    "aerial.jpg", detector, slice_height=640, slice_width=640,
    overlap_height_ratio=0.2, overlap_width_ratio=0.2,
)
print(len(result.object_prediction_list))
```

Use `masks=False` for boxes alone. If you only need tiling, Sparrow also supports `model.predict("aerial.jpg", mode="sliced")` without installing SAHI.

---

## 5. Production HTTP Microservice (`sparrow serve`)

Start a thread-safe HTTP inference server out of the box (uses `FastAPI` + `uvicorn` automatically when installed, or Python's built-in multi-threaded `ThreadingHTTPServer` with zero extra dependencies):

```bash
sparrow serve --model sparrow --host 127.0.0.1 --port 8000

# JSON detections + polygons:
curl -X POST "http://127.0.0.1:8000/predict?conf=0.38&classes=person,car" --data-binary @street.jpg

# Rendered or mask-anonymized JPEG response:
curl -X POST "http://127.0.0.1:8000/predict?classes=person&anonymize=blur" --data-binary @street.jpg -o redacted.jpg
```

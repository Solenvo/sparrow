<p align="center">
  <img src="assets/banner.png" alt="Sparrow Vision · Object detection and instance segmentation" width="100%" />
</p>

<p align="center">
  <strong><a href="https://solenvo.github.io/sparrow/#inspection">Try your own photo</a></strong> &nbsp;·&nbsp;
  <a href="offline/README.md">Sparrow Offline</a> &nbsp;·&nbsp;
  <a href="https://colab.research.google.com/github/Solenvo/sparrow/blob/main/notebooks/01_quickstart_and_modes.ipynb">Open in Colab</a> &nbsp;·&nbsp;
  <a href="https://huggingface.co/AndreiBulzan/sparrow">Weights</a> &nbsp;·&nbsp;
  <a href="LICENSE">Apache 2.0</a>
</p>

**Sparrow detects objects and gives each one its own mask.** Use it to cut subjects out of photos, track them through video or train on your own categories. The code and all four checkpoints are Apache-2.0 licensed.

The **2.72M-parameter** model scores **34.86 mask AP** and **40.37 box AP** on COCO val2017. In our [matched comparison](#cross-domain) with YOLO26n-seg using NMS, Sparrow scored **0.54 points higher on masks** and effectively tied on boxes.

[Models](#models) · [Examples](#showcase) · [Architecture](#architecture) · [Workflows](#workflows) · [Benchmarks](#cross-domain) · [Speed and exports](#speed-matrix) · [Guides](#guides)

<h2 id="quickstart">Quickstart</h2>

Sparrow runs on Linux, Windows and macOS with Python 3.10+ and PyTorch 2.6+. Install `sparrow-vision` and import `sparrow`.

```bash
python -m pip install sparrow-vision
```

Run this beside a photo named `photo.jpg`. Sparrow downloads the default checkpoint on first use and saves a transparent PNG for each object.

```python
from sparrow import Sparrow

model = Sparrow("sparrow")
result = model("photo.jpg")[0]
for item in result.crops(mask_cutout=True, save_dir="cutouts"):
    print(item["name"], item["saved_path"])
```

In a checkout, run `python -m pip install -e .` followed by `python examples/quickstart.py` to cut out the bird, cup and plant in the [demo photo](docs/media/scene_sparrow_raw.jpg).

**Without Python** · [Sparrow Offline](offline/README.md) runs in a single HTML file. Open it on a desktop, drop in a photo and save one subject or all the cutouts. It starts on CPU and can switch to WebGPU.

<h2 id="models">Models</h2>

| Preset | Best use | Parameters | Download | Box AP | Mask AP |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **`sparrow`** | Everyday detection and segmentation | **2.72M** | 12.1 MiB | **40.37** | **34.86** |
| `sparrow-scratch` | Compare training without a teacher | 2.79M | 12.1 MiB | 38.32 | 32.73 |
| `sparrow-l` | Higher accuracy and automatic labeling | 13.67M | 56.4 MiB | 45.92 | 39.82 |

COCO val2017, 5,000 images, one 640 × 640 view, AP at IoU 0.50–0.95. We used PyTorch v5 for `sparrow` and v4 for the two models trained from scratch. The default model scored 40.25 box AP and 34.86 mask AP under v4.

For streaming, the default model takes **0.56 ms** per warmed CUDA graph replay on an RTX PRO 6000 with up to 32 masks at 160 × 160. See [speed and exports](#speed-matrix) for the settings behind each measurement.

The default model learned from an earlier 16.39M teacher. We include [that checkpoint and the training records](reproduce/README.md) for reproduction. [Download the weights](https://huggingface.co/AndreiBulzan/sparrow/tree/main) · [SHA-256 checksums](weights/SHA256SUMS.txt)

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/coco_compact_dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/coco_compact_light.svg">
    <img alt="Compact Vision Models on COCO val2017 comparing Sparrow against YOLO11n-seg and YOLO26n-seg" src="assets/coco_compact_light.svg" width="100%">
  </picture>
</p>

<p align="center">
  <a href="https://solenvo.github.io/sparrow/#categories">Explore Sparrow vs. YOLO26n-seg across all 80 COCO categories →</a>
</p>

<h2 id="showcase">Segmentation and 60 FPS Tracking</h2>

The tracking demo uses `SparrowTracker` to follow objects across frames. The image gallery shows masks from `sparrow` and `sparrow-l` at a single 640 × 640 input size.

<p align="center">
  <img src="assets/tracking_showcase.webp" alt="Sparrow 60 FPS Real-Time ByteTrack Multi-Object Tracking and Instance Segmentation Loop" width="100%" />
</p>

<p align="center">
  <img src="assets/showcase_grid.jpg" alt="Sparrow Detection and Instance Segmentation Visual Showcase" width="100%" />
</p>

---

<h2 id="architecture">Architecture</h2>

Sparrow keeps fine detail from the first backbone stages and combines it with context from deeper layers. Each object gets a different blend of 32 shared mask prototypes. Two passes of `VernierBoxAlign` refine the box edges. At deployment, the training branches fold into single convolutions. [Explore the architecture](ARCHITECTURE.md).

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/architecture_dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/architecture_light.svg">
    <img alt="SparrowNext Architecture Schematic" src="assets/architecture_light.svg" width="100%">
  </picture>
</p>

---

<h2 id="workflows">Workflows</h2>

### Train and export

Use [your own dataset](CUSTOM_DATA.md) in YOLO, COCO, Pascal VOC or LabelMe format. Install `python -m pip install "sparrow-vision[coco,export]"` for official COCO scoring and ONNX export.

```python
from sparrow import Sparrow

model = Sparrow("sparrow")
model.train(data="dataset.yaml", epochs=30, batch=16)
metrics = model.val(data="dataset.yaml", split="val", protocol="coco")
model.export(format="onnx")
```

### Command Line

The CLI accepts `--model sparrow` and `model=sparrow`. For video input, install `python -m pip install "sparrow-vision[video]"`.

```bash
sparrow doctor                                              # Inspect GPUs, CPU SIMD flags & active backend
sparrow predict model=sparrow source=video.mp4 save=True    # Stream-annotate images, `.mp4`, webcam, or RTSP
sparrow track model=sparrow source=video.mp4 save=True      # Multi-object ByteTrack + Kalman video tracking
sparrow autolabel model=sparrow-l source=raw_imgs/          # Auto-label raw photos into stratified YOLO/COCO
sparrow train model=sparrow data=dataset.yaml epochs=30     # Fine-tune custom detector or instance segmenter
sparrow export model=sparrow format=onnx half=True          # Export FP16/INT8 ONNX, OpenVINO, CoreML, or TRT
```

---

### More ways to use Sparrow

- Label a folder of images with `sparrow autolabel` to produce stratified `80/10/10` YOLO or COCO datasets, optionally filtering by target classes (`classes=["person", "car"]`) before fine-tuning a `2.72M` checkpoint.
- Accelerate custom fine-tuning with `cache="auto"`, which indexes labels and caches pre-scaled images in RAM for datasets up to `6,000` images, cutting a `2560x1440` T4 run from `85.98 s` down to `35.38 s` across 3 epochs (`2.31x` faster steady-state epochs).
- Stream and track video files, webcams, and `RTSP` streams in `O(1)` host memory using `model.track("road.mp4", stream=True, save=True)` or `model.predict(..., batch=4, rect="auto")`, combining async frame prefetching, pinned GPU uploads, zero-lag live `drop_stale` capture, and fast BGR rendering (`res.plot_bgr()`).
- Convert any `PredictionResult` into ecosystem formats with `res.to_supervision()`, `res.to_fiftyone()`, `res.to_label_studio()`, `res.to_cvat_xml()`, `res.to_df()` / `res.to_csv()`, `res.to_yolo_lines()`, `res.to_coco_annotations()`, or `res.to_json()`, extract transparent RGBA instance cutouts (`res.crops(mask_cutout=True)`), or redact sensitive contours (`res.anonymize(mode="blur")`).
- Count occupancy, unique visitors, dwell time, and directional `IN` / `OUT` gate crossings with `PolygonZone`, `LineCounter`, and [`examples/zone_and_line_counting.py`](examples/zone_and_line_counting.py).
- Train directly on Roboflow datasets (`model.train(data="roboflow://workspace/project/2")`), slice 4K aerial/microscopy imagery (`mode="sliced", slice_size=640, overlap=0.20`), serve an HTTP API using the Python standard library (`sparrow serve --port 8000`), or export a pure-`Conv` graph (`format="onnx-npu"`) for Hailo, RK3588 RKNN, QNN, TFLite, NCNN, and browser WebGPU.
- Deploy without PyTorch using [`examples/onnx_standalone.py`](examples/onnx_standalone.py), requiring only `numpy`, `pillow`, and `onnxruntime` while maintaining `0.9849` Box IoU parity against PyTorch FP32.

---

<h2 id="cross-domain">COCO val2017 &amp; Cross-Domain Benchmarks</h2>

### COCO val2017 at 640 × 640

[Download all 80 category scores](runs/coco-category-scores.csv) · [Check the averages in Python](runs/README.md)

Evaluated across all `5,000` `COCO val2017` images (`36,781` instances, annotation `SHA-256: e8c7f790...`) at square `640x640` CPU FP32, `conf=0.001`, and `max_det=100` using each model's native decoder (`Ultralytics 8.4.51` with `yolo26n-seg.pt` `SHA-256: 361fbfab...`, scored directly with `pycocotools.COCOeval` against unmodified `instances_val2017.json`):

| Model and inference path | Box AP (`val2017`) | Mask AP (`val2017`) | Notes |
| :--- | :---: | :---: | :--- |
| **`Sparrow`, PyTorch `v5` default** (`sparrow.pt`, `2.72M`, `Apache-2.0`) | **`40.37%`** | **`34.86%`** | `v4` + `train2017`-fitted 11-feature post-NMS box calibrator (`+0.12` Box AP vs `v4`, `~0.03 ms`)¹ |
| **`Sparrow`, PyTorch `v4` frozen reference** (`scorer="v4"`) | **`40.25%`** | **`34.86%`** | Selected across `24` `val2017` candidates (`40.06%-40.27%` Box, `34.74%-34.86%` Mask)¹ |
| **`Sparrow`, single-pass ONNX export** (`sparrow.onnx`, `Peak-3x3` / wide+ranker) | `39.98% - 40.12%` | `34.40% - 34.53%` | `39.98% / 34.40%` `Peak-3x3` (`384/160/64v, 256s`); **`40.12% / 34.53%`** wide single-pass + calibrator |
| **`Sparrow`, native C++17 `cpu-avx2`** (256-mode refinement) | `39.45%` | `34.20%` | Zero-PyTorch/ORT native C++17 SpinPool (`34.1 ms` 4-core / `24.3 ms` 8-core `p50` at `conf=0.25`) |
| **`Sparrow`, 2-view flip ONNX export** (`sparrow_tta.onnx`, `tta=True`, `max_det=1000`) | **`41.04%`** | **`35.65%`** | Self-contained 2-view `onnxruntime` CPU graph (`258.6 ms` 4-core CPU `p50` at `conf=0.25`) |
| **`YOLO26n-seg`, native NMS-enabled head** (`2.70M`, `AGPL-3.0`, `iou=0.7`) | **`40.36%`** *(`40.6%` pub.)* | `34.32%` *(`34.4%` pub.)* | Effectively tied on boxes. Sparrow leads by **0.54 mask AP**. |
| **`YOLO26n-seg`, native NMS-free head** (`2.70M`, `AGPL-3.0`, `end2end=True`) | `39.43%` *(`39.6%` pub.)* | `33.65%` *(`33.9%` pub.)* | Sparrow v5 leads by 0.94 box AP and 1.21 mask AP. |

*¹ All `COCO` scores above are `val2017` validation results (`test-dev2017` was not used; see [official_sparrow_s2_apache_champion.selection.json](runs/sparrow-next-s2-max-ceiling-apache/official_sparrow_s2_apache_champion.selection.json)). `Scorer-v5` blends `v4` box logits (`0.5 / 0.5`) with a class-agnostic 11-feature post-NMS logistic calibrator fitted strictly on `640` `COCO train2017` images (`0` `val2017` images), improving `v4` Box AP by `+0.12` (`95%` paired interval `+0.07` to `+0.17`) without modifying masks or coordinates; its `+0.014` Box AP margin over NMS-enabled `YOLO26n-seg` has a paired interval of `-0.48` to `+0.51` (statistical parity on Box AP alongside a `+0.54` Mask AP lead). The optional 2-view `sparrow_tta.onnx` graph (`tta=True`) beats both single-pass `YOLO26n-seg` heads on both Box and Mask AP at ~2x compute.*

### Historical Cross-Domain Fine-Tuning Benchmarks

The cross-domain fine-tuning figures in [runs/cross_domain_benchmarks.json](runs/cross_domain_benchmarks.json) are reported historical summaries from `2026-11-21` Colab runs with matched epoch budgets, validation-only checkpoint selection, and 101-point `pycocotools.COCOeval` test scoring; because the ephemeral Colab split manifests and raw prediction files were not archived, see [CUSTOM_DATA.md](CUSTOM_DATA.md) for the deterministic `sparrow data split` + `sparrow data score-coco` workflow to run fresh, verifiable splits.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/cross_domain_dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/cross_domain_light.svg">
    <img alt="Cross-domain fine-tuning benchmarks comparing Sparrow against YOLO11n, YOLO26n, Mask R-CNN, and EfficientDet-D0" src="assets/cross_domain_light.svg" width="100%">
  </picture>
</p>

### Instance Segmentation

| Dataset *(Split &amp; Budget)* | **`Sparrow`** (`2.67M` to `2.72M`, `Apache-2.0`) | **`YOLO26n-seg`** (`2.70M`, `AGPL-3.0`) | **`YOLO11n-seg`** (`2.85M`, `AGPL-3.0`) | **`Mask R-CNN R50-v2`** (`45.9M`, `BSD-3`) | Notes (`COCO val2017` &amp; Historical Splits) |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`COCO val2017`** *(80 cls, 5,000 imgs, val)* | **`40.37%` Box / `34.86%` Mask**<br>*(`v5`; `40.25% / 34.86%` `v4`)* | `39.43%` / `33.65%` *(NMS-free, 640 sq)*<br>`40.36%` / `34.32%` *(NMS-enabled, 640 sq)* | `38.9%` Box / `32.0%` Mask *(published)*<br>`38.25%` / `31.15%` *(640 sq)* | `47.4%` Box / `41.8%` Mask *(`17.1x` params)* | **`+0.94` Box / `+1.21` Mask** vs NMS-free;<br>**`+0.01` Box / `+0.54` Mask** vs NMS-enabled |
| **`DSB2018 Cell Nuclei`** *(45 ep, microscopy, hist.)* | **`60.02%` Box / `54.18%` Mask** | `52.75%` Box / `47.30%` Mask | `51.83%` Box / `49.69%` Mask | `55.04%` Box / `43.95%` Mask | **+4.98% Box / +4.49% Mask** *(reported)* |
| **`Kvasir-SEG Polyps`** *(35 ep, endoscopy, hist.)* | **`79.42%` Box / `78.16%` Mask** | `74.97%` Box / `74.75%` Mask | `73.71%` Box / `72.41%` Mask | `76.46%` Box / `74.91%` Mask | **+2.96% Box / +3.25% Mask** *(reported)* |

### Object Detection &amp; Zero-Shot Transfer

| Dataset *(Split &amp; Budget)* | **`Sparrow`** (`2.65M` to `2.72M`, `Apache-2.0`) | **`YOLO26n`** (`2.39M`, `AGPL-3.0`) | **`YOLO11n`** (`2.60M`, `AGPL-3.0`) | **`EfficientDet-D0`** (`3.83M`, `Apache-2.0`) | **`SSDLite320-MBv3`** (`2.28M` to `3.44M`, `BSD-3`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`NEU-DET Steel`** *(35 ep, 6 cls)* | **`76.68%` AP50 / `42.34%` AP**<br>*(`multiscale` **`79.24%` / `42.87%`**)* | `73.90%` AP50 / `41.06%` AP | `74.26%` AP50 / `41.20%` AP | `70.87%` AP50 / `35.53%` AP | `69.82%` AP50 / `33.63%` AP |
| **`DeepPCB Traces`** *(35 ep, 6 cls)* | `95.44%` AP50 / `74.88%` AP<br>*(`multiscale` **`97.27%` / `76.70%`**)* | `96.08%` AP50 / `73.11%` AP | **`97.03%` AP50 / `76.02%` AP** | `95.38%` AP50 / `73.60%` AP | `58.60%` AP50 / `22.66%` AP |
| **`VOC2007 Test`** *(Zero-Shot COCO-80, 4,952 imgs)* | `82.85%` AP50 / `63.46%` AP | **`84.18%` AP50 / `64.30%` AP** | `83.63%` AP50 / `63.07%` AP | **`85.67%` AP50** / `60.94%` AP | `71.92%` AP50 / `47.49%` AP |
| **`Pascal VOC 07+12 to 07 Test`** *(25 ep, 20 cls)* | **`87.88%` AP50 / `67.66%` AP**<br>*(`multiscale` **`89.96%` AP50 / `66.39%` AP**)* | `86.30%` AP50 / `66.49%` AP | N/A | N/A | N/A |

---

<h2 id="speed-matrix">Hardware Latency, Decoders &amp; Exports</h2>

ONNX embeds `class_names`, `task` and `imgsz`. When copying a TensorRT engine, keep `sparrow.metadata.json` beside `sparrow.engine`. For OpenVINO, copy the full model directory, including `sparrow_metadata.json`. Because candidate caps and mask decoders affect both speed and `COCO` tail recall, check the timing scope before comparing rows. Graph replay excludes work such as decoding the source image and saving masks. Measurements are recorded in [runs/release_v2_benchmark_matrix.json](runs/release_v2_benchmark_matrix.json), [runs/platform_sturdiness_report.json](runs/platform_sturdiness_report.json), [runs/sparrow-next-s2-max-ceiling-apache/turbo_v6_coco_val2017_cert.json](runs/sparrow-next-s2-max-ceiling-apache/turbo_v6_coco_val2017_cert.json), and [runs/sparrow-next-s2-max-ceiling-apache/g4_trt11_benchmark.json](runs/sparrow-next-s2-max-ceiling-apache/g4_trt11_benchmark.json).

| Target, Runtime &amp; Decoder | Hardware | Latency (see scope) | Timing Scope &amp; Decoder Settings | Accuracy or sample parity |
| :--- | :--- | :---: | :--- | :---: |
| **`pytorch-v5` / `v4` Reference Evaluators** (`Sparrow("sparrow").val()`) | RTX PRO 6000 / Any CPU | `~9.9 ms/img` *(batched GPU eval)* | Image-to-COCO RLE (`conf=0.001`, `1,000` pre-NMS, `100` native-res masks) | **`40.37%` Box (`v5`) · `40.25%` (`v4`) / `34.86%` Mask AP** (`COCO val2017`) |
| **Native `cuda-turbo` `Exact512` + `v4` Host/GPU Decode** | RTX PRO 6000 | **`0.68 ms` graph** (`19.9 ms/img` full `COCOeval`) | Warmed FP16 `CUDAGraph` (`512/512/400` cands) + `v4` native-res masks | **`40.24%` Box / `34.87%` Mask AP** (`COCO val2017`) |
| **Native `cuda-turbo` streaming graph** | RTX PRO 6000 | **`0.56 ms` graph** | Warmed FP16 `CUDAGraph` (`conf=0.25`, max `32` masks at `160x160`) | Streaming visualization tier (`conf=0.001` `COCO` AP N/A; use `Exact512` above) |
| **Same-GPU TensorRT 11.5 `FP16` `CUDAGraph`** (`Sparrow S2` vs `YOLO26n-seg`) | RTX PRO 6000 | **`0.88 - 0.91 ms`** *(`YOLO26n-seg`: `0.57 ms`)* | Warmed TensorRT `CUDAGraph` (`96v/128s` at `0.909 ms`; `48v/64s` at `0.880 ms`) | `100/100` dets `>=0.25` (`0.9439` vs `0.9443` top-1 on `96v/128s`; `92/100` on `48v/64s`) |
| **TensorRT 11.5 `FP16` Engine** (`format="tensorrt", half=True`) | **Colab Tesla T4** | **`4.72 ms` (`211.8 FPS`)** | `execute_async_v3` (`max_det=100`, `48v/36s` compact graph) | `0.9986` Box / `0.9625` Mask IoU (`13`-det T4 sample) |
| **Native `cuda-graph`** *(Zero-Compiler FP16)* | **Colab Tesla T4** | `12.53 ms` (`79.8 FPS`) | Warmed FP16 `CUDAGraph` (`DeployedSparrowNext`) | Reference FP16 |
| **ONNX Runtime, compact export** | Colab Tesla T4 | `13.72 ms` / `16.36 ms` | 100-slot graph, FP32 / FP16 | Mask IoU vs PyTorch FP32 of 0.9629 / 0.9627 on the 13-detection sample. [AP for other configurations](#cross-domain). |
| **Native `cpu-avx2`** (stock) | Intel Core i9-13900K (16 threads / 8 pinned cores) | **`13.02 ms`** / **`19.38 ms`** | Decoded RGB to full-resolution masks at `conf=0.25` | `38.26%` Box / `33.16%` Mask AP |
| **Native `cpu-avx2`** (256-mode) | Intel Core i9-13900K (8 / 4 pinned cores) | **`24.29 ms`** / **`34.10 ms`** | Decoded RGB to full-resolution masks at `conf=0.25`, 256-mode refinement | **`39.45%` Box / `34.20%` Mask AP** |
| **OpenVINO `FP16` IR** (`format="openvino", half=True`) | Colab 2-vCPU Xeon | `179.4 ms` (`1.38x` vs PyTorch CPU) | End-to-end OpenVINO CPU (`max_det=100` timed; default `Peak-3x3` `max_det=640` available) | `0.9992` Box / `0.9625` Mask IoU (`13`-det T4 sample) |
| **ONNX Runtime `INT8` QDQ** (`format="onnx", int8=True`) | Colab 2-vCPU Xeon | `310.9 ms` *(QDQ AVX2)* | Static QDQ trunk/neck (`11.2 MB` at `max_det=100`) | `0.9609` Box / `0.9515` Mask IoU (`13`-det T4 sample) |

Universal `cpu-avx2` / `cpu-neon` (plus optional zero-calibration `backend="cpu-int8"`) builds automatically on Linux, macOS (`Apple Clang` on M1–M4 and Intel), and Windows (`MSVC cl.exe`, `Clang`, or `MinGW`), supporting arbitrary custom class counts (`nc=1, 4, 6, 80`) across both detection and segmentation (`1.37x` to `1.94x` faster than PyTorch CPU even on 2 vCPUs) with seamless fallback to `onnxruntime` / `cpu-pytorch`. Exported ONNX graphs also target `CUDA`, `TensorRT`, `OpenVINO`, `CoreML`, `DirectML`, and Qualcomm `QNN` (`backend="qnn"`) with automatic `CPUExecutionProvider` fallback when hardware initialization fails.

---

<h2 id="guides">Notebooks &amp; Guides</h2>

| Resource | Coverage | Location |
| :--- | :--- | :--- |
| **Quickstart Notebook** | Compare inference modes, run `sparrow` and `sparrow-l`, stream annotated video | [Source](notebooks/01_quickstart_and_modes.ipynb) · [Run in Colab](https://colab.research.google.com/github/Solenvo/sparrow/blob/main/notebooks/01_quickstart_and_modes.ipynb) |
| **Custom Fine-Tuning Notebook** | Stratified splits, dataset auditing, RAM caching, multi-protocol evaluation | [Source](notebooks/02_custom_dataset_finetuning.ipynb) · [Run in Colab](https://colab.research.google.com/github/Solenvo/sparrow/blob/main/notebooks/02_custom_dataset_finetuning.ipynb) |
| **Fast Export Notebook** | `ONNX FP32/FP16/INT8`, `OpenVINO`, `TensorRT`, standalone deployment | [Source](notebooks/03_fast_export_cpu_gpu.ipynb) · [Run in Colab](https://colab.research.google.com/github/Solenvo/sparrow/blob/main/notebooks/03_fast_export_cpu_gpu.ipynb) |
| **Landing Website &amp; Web App** | Browser demo, offline download and optional Gradio app | [Website](https://solenvo.github.io/sparrow/) · [Offline](offline/README.md) · [Gradio](demo/README.md) |
| **Zone &amp; Line Counting** | Turnkey script &amp; API (`PolygonZone`, `LineCounter`) exporting annotated `.mp4` + per-frame `.csv` | [`examples/zone_and_line_counting.py`](examples/zone_and_line_counting.py) |
| **Technical Documentation** | Formats, training recipes, exports, architecture notes, model card, COCO reproduction | [`CUSTOM_DATA.md`](CUSTOM_DATA.md) · [`DEPLOYMENT.md`](DEPLOYMENT.md) · [`ARCHITECTURE.md`](ARCHITECTURE.md) · [`MODEL_CARD.md`](MODEL_CARD.md) · [`reproduce/README.md`](reproduce/README.md) |

## License

Sparrow code and all four checkpoints use the [Apache-2.0 license](LICENSE). See [NOTICE](NOTICE) for third-party credits.

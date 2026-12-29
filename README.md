<p align="center">
  <a href="https://sparrow.solenvo.com/">
    <img src="assets/banner.png" alt="Sparrow · Object detection and instance segmentation · Visit the website" width="100%" />
  </a>
</p>

<p align="center">
  <strong><a href="https://sparrow.solenvo.com/">Website</a></strong> ·
  <strong><a href="https://sparrow.solenvo.com/#inspection">Try&nbsp;a&nbsp;photo&nbsp;→</a></strong> ·
  <strong><a href="https://sparrow.solenvo.com/docs/">Docs</a></strong> ·
  <a href="#guides">Notebooks</a> ·
  <a href="MODEL_CARD.md">Model card</a>
</p>

<p align="center">
  <a href="https://colab.research.google.com/github/Solenvo/sparrow/blob/main/notebooks/01_quickstart_and_modes.ipynb"><img alt="Open in Colab" src="https://colab.research.google.com/assets/colab-badge.svg"></a>
  <a href="https://pypi.org/project/sparrow-vision/"><img alt="PyPI version" src="https://img.shields.io/pypi/v/sparrow-vision?label=PyPI&amp;color=326B92"></a>
  <a href="https://www.npmjs.com/package/@solenvo/sparrow"><img alt="@solenvo/sparrow on npm" src="https://img.shields.io/npm/v/@solenvo/sparrow.svg?label=npm&amp;logo=npm&amp;logoColor=white&amp;color=CB3837"></a>
  <a href="https://huggingface.co/Solenvo/sparrow"><img alt="Weights on Hugging Face" src="https://img.shields.io/badge/Hugging%20Face-weights-C48D2D?logo=huggingface&amp;logoColor=FFD21E"></a>
  <a href="https://www.kaggle.com/models/solenvo/sparrow"><img alt="Sparrow models on Kaggle" src="https://img.shields.io/badge/Kaggle-16658B?logo=kaggle&amp;logoColor=white"></a>
  <a href="https://github.com/Solenvo/sparrow/releases/latest/download/Sparrow-Offline.zip"><img alt="Download Sparrow Offline" src="https://img.shields.io/badge/Offline-download-21746A?logo=files&amp;logoColor=white"></a>
  <a href="https://github.com/Solenvo/sparrow/actions/workflows/ci.yml"><img alt="CI status" src="https://github.com/Solenvo/sparrow/actions/workflows/ci.yml/badge.svg?branch=main"></a>
  <a href="LICENSE"><img alt="Apache 2.0 license" src="https://img.shields.io/badge/License-Apache%202.0-53647A"></a>
</p>

**Sparrow is a 2.72M-parameter model for object detection and instance segmentation.** It recognizes 80 categories, gives each object its own mask and tracks it through video. Code and weights use the [Apache 2.0 license](LICENSE).

With the reference PyTorch evaluator, Sparrow scores **34.86 mask AP** and **40.37 box AP** on [COCO val2017](#cross-domain). Against YOLO26n-seg with NMS, that’s a **0.54-point lead on masks** and a virtual tie on boxes.

[Quickstart](#quickstart) · [Tracking](#showcase) · [Models](#models) · [Training](#workflows) · [Architecture](#architecture) · [Benchmarks](#cross-domain) · [Speed](#speed-matrix) · [Guides](#guides) · [What’s new](https://sparrow.solenvo.com/docs/whats-new/)

## Quickstart

### Python

Try the cutout example on [Kaggle](https://www.kaggle.com/code/andreibulzan/cut-out-individual-objects-with-sparrow) or [Colab](https://colab.research.google.com/github/Solenvo/sparrow/blob/main/notebooks/01_quickstart_and_modes.ipynb). To run it locally, install Sparrow with Python 3.10 or later on Linux, Windows or macOS.

```bash
python -m pip install -U sparrow-vision
```

Save each object in `photo.jpg` as a transparent PNG. Sparrow downloads and verifies the weights on first use.

```bash
sparrow predict --source photo.jpg --save-cutout --output review
```

Look in `review/cutouts/` for a folder per class. In Python you can also get the saved paths directly.

```python
from sparrow import Sparrow

model = Sparrow("sparrow")
result = model("photo.jpg")[0]
paths = result.save_crops("cutouts", mask_cutout=True)
```

### JavaScript and TypeScript

[`@solenvo/sparrow`](https://www.npmjs.com/package/@solenvo/sparrow) runs locally in the browser. It uses WebGPU when available and falls back to WebAssembly on the CPU. Run these commands in your app directory with Node.js 18 or later.

```sh
npm install @solenvo/sparrow
npx sparrow-assets public/sparrow
```

[Cut out objects in your app](mobile/web/README.md#use-typescript-or-a-bundler) · [Try a photo](https://sparrow.solenvo.com/examples/web/) · [Download Sparrow Offline](offline/README.md)

### Android and iOS

[Choose a starter](mobile/README.md) or go straight to [Android and CameraX](android/README.md) or [Swift and Core ML](apple/README.md).

<h2 id="showcase">Tracking and counting</h2>

Five seconds in, the pedestrians labeled **11** and **17** cross the orange line in opposite directions. Sparrow registers the two crossings **one frame apart** (40 ms).

<p align="center">
  <a href="assets/tracking_showcase.mp4">
    <picture>
      <source media="(prefers-reduced-motion: reduce)" srcset="assets/tracking_poster.jpg">
      <img src="assets/tracking_showcase.webp" alt="Sparrow tracks pedestrians across a concourse. Person 11 crosses down and person 17 crosses up, one frame apart. Their IDs appear almost directly opposite each other on the timeline." width="100%" />
    </picture>
  </a>
</p>

The blue graph shows how many people are in the zone. The orange timeline marks each crossing with a track ID. **Four exits** appear above the line and **two entries** below.

[Move the counting line in Colab](https://colab.research.google.com/github/Solenvo/sparrow/blob/main/notebooks/04_video_tracking.ipynb) · [Watch all three demos](https://sparrow.solenvo.com/#film) · [Plaza at 60 fps](docs/media/plaza_tracking_60fps.mp4) · [Highway traffic](docs/media/highway_multiscale.mp4)

Install video support with `pip install -U "sparrow-vision[video]"`. Give Sparrow a file, a direct MP4 link or a webcam index. It saves the annotated video in `runs/predict/`.

```bash
sparrow track --source hall.mp4
```

For a webcam, use `--source 0`. The [video guide](DEPLOYMENT.md#video-links) covers direct links, RTSP and YouTube setup.

<details>
<summary>Track the first YouTube video, <em>Me at the zoo</em></summary>

Install the [YouTube extra](DEPLOYMENT.md#video-links) and try the 19-second clip.

```bash
pip install -U "sparrow-vision[youtube]"
sparrow track --source "https://youtu.be/jNQXAC9IVRw"
```

In Python, use `model(url, stream=True)` for detections and masks. Use `model.track` to follow the same objects between frames.

```python
from sparrow import Sparrow

model = Sparrow("sparrow")
url = "https://youtu.be/jNQXAC9IVRw"
for frame in model.track(url, stream=True):
    print(frame.speed["frame"], frame.boxes.id)
```

</details>

<details>
<summary>Count people and crossings in Python</summary>

Reuse `model` from the quickstart. The coordinates below match the 1280 × 720 concourse camera. Adjust them for your own footage.

```python
from sparrow import (
    LineCounter, PolygonZone,
)

zone = PolygonZone([
    (190, 170), (1070, 170),
    (1165, 620), (115, 620),
])
gate = LineCounter(
    (130, 392), (1150, 392)
)

for frame in model.track(
    "hall.mp4", stream=True,
    classes=["person"],
    imgsz=800, conf=0.35,
):
    zone.trigger(frame)
    gate.trigger(frame)
    print(zone.current_count)

print("In", gate.in_count)
print("Out", gate.out_count)
```

Sparrow uses the bottom center of each box to locate a person on the floor. The [counting script](examples/zone_and_line_counting.py) also saves annotated video and a CSV of crossings by track ID.

</details>

## Models

Start with **sparrow** for real-time use. Choose **sparrow-l** for higher accuracy or **sparrow-scratch** for a compact model trained without a teacher. Click a preset to download its weights.

| Preset | Training | Params <sup>(M)</sup> | File <sup>(MiB)</sup> | Mask AP | Box AP |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **[sparrow](https://github.com/Solenvo/sparrow/releases/latest/download/sparrow.pt)** | Distilled | 2.72 | 12.1 | 34.86 | 40.37 |
| [sparrow-l](https://github.com/Solenvo/sparrow/releases/latest/download/sparrow-l.pt) | From scratch | 13.67 | 56.4 | **39.82** | **45.92** |
| [sparrow-scratch](https://github.com/Solenvo/sparrow/releases/latest/download/sparrow-scratch.pt) | From scratch | 2.79 | 12.1 | 32.73 | 38.32 |

COCO val2017 at 640 × 640. We used PyTorch v5 for `sparrow` and v4 for the other two. See [accuracy in the Python package](runs/README.md#python-predictions) for the same weights on CUDA. The [training recipe](reproduce/README.md) includes the original 16.39M teacher.

<p align="center">
  <img src="assets/showcase_grid.jpg" alt="Sparrow and Sparrow-L segment highway traffic, pedestrians, a skateboarder and a bird in flight." width="100%" />
</p>

[Choose an ONNX file](DEPLOYMENT.md#run-without-pytorch) · [What’s new in 1.4.0](.github/releases/v1.4.0.md) · [All release files](https://github.com/Solenvo/sparrow/releases/latest) · [Checkpoint checksums](weights/SHA256SUMS.txt)

<details>
<summary>Load a model from Hugging Face</summary>

The [COCO model](https://huggingface.co/Solenvo/sparrow) returns boxes and masks. The [road damage model](https://huggingface.co/Solenvo/sparrow-rdd2022) detects four types of cracks and potholes with boxes.

```python
from sparrow import Sparrow

model = Sparrow.from_pretrained("Solenvo/sparrow")
roads = Sparrow.from_pretrained("Solenvo/sparrow-rdd2022")
```

For a repository with multiple checkpoints, pass `filename="sparrow-l.pt"` to select a file.

</details>

<h2 id="workflows">Train Sparrow</h2>

[Train on your own images](https://sparrow.solenvo.com/docs/training/) · [Try it in Colab](https://colab.research.google.com/github/Solenvo/sparrow/blob/main/notebooks/02_custom_dataset_finetuning.ipynb) · [Reproduce the COCO models](reproduce/README.md)

**Try a first run.** Run [`sparrow learn`](CUSTOM_DATA.md#try-a-first-run) after installing Sparrow. Click **Start training** to teach Sparrow with 25 labeled raccoon photos. Compare its boxes on ten other photos after each round, try a photo of your own and save the best model. You can also draw boxes on your photos or open a small YOLO dataset. Training runs on your computer.

**Already have labels?** [Import boxes from PreAnnotate, Roboflow or CVAT](CUSTOM_DATA.md#bring-your-own-labels), or use a [YOLO, COCO, Pascal VOC or LabelMe dataset](CUSTOM_DATA.md#1-supported-dataset-formats). Check the data first, then start a run. For COCO scoring and ONNX export, install the `coco` and `export` extras.

```sh
sparrow train --data dataset.yaml --dry-run --audit deep
sparrow train --data dataset.yaml --epochs 30 --output runs/parts
```

Use `--jsonl` for progress in scripts. [See the CLI examples](CUSTOM_DATA.md#train-from-the-terminal) for resume, private datasets and validation.

```python
from sparrow import Sparrow

model = Sparrow("sparrow")
data = "dataset.yaml"
run = model.train(data=data, epochs=30)
print(run["report"])
metrics = model.val(data=data, protocol="coco")
model.export(format="onnx")
```

Open `results.html` in the run directory to follow training. Sparrow reloads the best checkpoint when training finishes. Use `task="detect"` for boxes alone or `Sparrow("sparrow", pretrained=False)` to start from random weights.

**Which objects did it miss?** The [prediction review](CUSTOM_DATA.md#inspect-mistakes) lets you move the confidence cutoff, compare labels and predictions, and see how many extra boxes each change brings. It runs offline. You can also save a list of mistakes for your annotation tool or [follow the 25-photo raccoon example](reproduce/field.md#review-a-detector-trained-on-25-photos).

[Checkpoints and resume instructions](CUSTOM_DATA.md#training-progress-and-checkpoints) · [Export an ONNX bundle in Colab](https://colab.research.google.com/github/Solenvo/sparrow/blob/main/notebooks/03_fast_export_cpu_gpu.ipynb)

**How we trained the release.** The [160-epoch Sparrow recipe](reproduce/README.md#train-sparrow) uses the original 16.39M teacher. [Sparrow-Scratch and Sparrow-L](reproduce/README.md#train-from-scratch) start from random weights and use only human COCO labels.

### Common tasks

| Task | Command | Result |
| :--- | :--- | :--- |
| Check hardware | `sparrow doctor` | Available backends |
| [Process a folder](DEPLOYMENT.md#stream-predictions) | `sparrow predict --source photos/ --batch 4 --jsonl > photos.jsonl` | One JSON record per photo |
| Label photos | `sparrow autolabel --source photos/` | YOLO labels to review |
| [Review a dataset](CUSTOM_DATA.md#review-labels-and-photos) | `sparrow data audit --data data.yaml --deep --output review.html` | Labeled photos and potential split overlap |
| [Choose a confidence cutoff](DEPLOYMENT.md#choose-a-confidence-cutoff) | `sparrow val --data data.yaml --target-precision 0.90` | Recall and false positives |
| Scan in tiles | `sparrow predict --source map.jpg --mode sliced` | Merged predictions |
| Measure speed | `sparrow benchmark --runs 100` | Latency and throughput |
| [Compare deployment settings](DEPLOYMENT.md#compare-deployment-settings) | `sparrow optimize --model best.pt --data data.yaml --device cpu` | Recall, latency and a recommended configuration |
| Serve locally | `sparrow serve --port 8000` | HTTP API on localhost |

<details>
<summary>Python examples for video, redaction and annotation formats</summary>

Reuse `model` and `result` from the quickstart. The video example also needs the `video` extra.

```python
frames = model.track(
    "hall.mp4", stream=True
)
for frame in frames:
    print(frame.boxes.id)

blurred = result.anonymize()
rows = result.to_csv()
labels = result.to_yolo_lines()
```

[Prediction results](sparrow/results.py) also support COCO, CVAT, Label Studio, Supervision and FiftyOne. With FiftyOne installed, `result.to_fiftyone()` returns detections with their masks and tracking IDs when available. If a mask extends beyond its box, Sparrow expands the exported box to fit it.

</details>

## Architecture

For a 640 × 640 image, Sparrow builds **32 shared mask prototypes** at 160 × 160. Each object gets its own blend of those prototypes. To refine each box, Sparrow samples the same maps along all four edges, then repeats the process at half the spacing.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/architecture_dark.svg">
    <img src="assets/architecture_light.svg" alt="Sparrow’s backbone, feature pyramid, box refinement and mask head" width="100%" />
  </picture>
</p>

[Full-size diagram](assets/architecture_light.svg) · [Interactive architecture](https://sparrow.solenvo.com/docs/architecture/) · [Model code](sparrow/next_model.py) · [Zoom in on a mask edge](https://sparrow.solenvo.com/#precision)

<h2 id="cross-domain">Benchmarks</h2>

### COCO val2017

We compared Sparrow (2.72M parameters) with both heads of YOLO26n-seg (2.70M) on all 5,000 images. Each model saw one 640 × 640 view on CPU in FP32.

| Model | Decoder | Task | AP<sub>50–95</sub> | AP<sub>50</sub> | AP<sub>75</sub> | AP<sub>85</sub> | AP<sub>90</sub> |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **Sparrow** | PyTorch v5 | Mask | **34.86** | 53.08 | 37.22 | 23.25 | 13.37 |
| YOLO26n-seg | With NMS | Mask | 34.32 | 53.59 | 36.50 | 21.57 | 11.79 |
| YOLO26n-seg | NMS-free | Mask | 33.65 | 52.56 | 35.78 | 21.23 | 11.50 |
| **Sparrow** | PyTorch v5 | Box | 40.37 | 56.09 | 43.39 | 31.35 | 21.96 |
| YOLO26n-seg | With NMS | Box | 40.36 | 56.36 | 43.54 | 30.79 | 20.85 |
| YOLO26n-seg | NMS-free | Box | 39.43 | 55.08 | 42.56 | 30.52 | 20.56 |

AP<sub>50–95</sub> averages precision over ten overlap thresholds. At 50% overlap, YOLO26n-seg with NMS leads on masks by 0.51 points. At [85% overlap](runs/README.md#coco-val2017), where the outline needs to fit more closely, **Sparrow leads by 1.68 points**.

<p align="center">
  <a href="https://sparrow.solenvo.com/#categories">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="assets/coco_compact_dark.svg">
      <img alt="Mask and box AP for six configurations under 3M parameters, including Sparrow ONNX and YOLO11n-seg" src="assets/coco_compact_light.svg" width="100%">
    </picture>
  </a>
</p>

Sparrow scored higher on mask AP in **52 of 80 categories** against YOLO26n-seg with NMS. [Explore the categories](https://sparrow.solenvo.com/#categories) · [Verify in Colab](https://colab.research.google.com/github/Solenvo/sparrow/blob/main/notebooks/05_explore_coco.ipynb) · [Download CSV](https://raw.githubusercontent.com/Solenvo/sparrow/v1.4.0/runs/coco-category-scores.csv)

We used val2017 to [select the checkpoint from 24 candidates](runs/sparrow-next-s2-max-ceiling-apache/official_sparrow_s2_apache_champion.selection.json).

<details>
<summary>Sparrow accuracy by runtime, including ONNX and native CPU</summary>

| Runtime | Decoder | Views | Mask AP | Box AP |
| :--- | :--- | ---: | ---: | ---: |
| PyTorch | v5 default | 1 | 34.86 | 40.37 |
| PyTorch | v4 reference | 1 | 34.86 | 40.25 |
| CUDA FP16 | Triton graph · 1.2.1 | 1 | 34.85 | 40.35 |
| ONNX | Refined 640 · 1.1.0 download | 1 | 34.53 | 40.11 |
| ONNX | Dense 640 · 1.1.0 download | 1 | 27.82 | 33.67 |
| ONNX | Dense 640 · 1.2.0 | 1 | 28.62 | 33.86 |
| ONNX | Peak-3×3 before calibration | 1 | 34.40 | 39.98 |
| ONNX | Wide, calibrated | 1 | 34.53 | 40.12 |
| CPU AVX2 | 256 modes | 1 | 34.20 | 39.45 |
| ONNX | Horizontal flip | 2 | 35.65 | 41.04 |

**Which 640 model?** Both take the same input size. For cutouts, use `sparrow.onnx`. Dense skips learned box and mask refinement so it can run on devices without GridSample or TopK. [See the 416 and 640 results and how to rebuild the Dense models](MODEL_CARD.md#dense-and-refined-exports).

The two-view export processes each image and its horizontal flip. See the [model card](MODEL_CARD.md) for decoder settings and the v5 calibration method.

</details>

### Other datasets

We matched training budgets on each dataset. The zero-shot test used COCO weights directly. [See the November 2026 Colab results](runs/cross_domain_benchmarks.json).

| Dataset | Domain | Epochs | Metric | Sparrow | YOLO26n | Δ AP |
| :--- | :--- | ---: | :--- | ---: | ---: | ---: |
| DSB 2018 | Cell nuclei | 45 | Mask AP | **54.18** | 47.30 | +6.88 |
| Kvasir-SEG | Polyps | 35 | Mask AP | **78.16** | 74.75 | +3.41 |
| NEU-DET | Steel defects | 35 | Box AP | **42.34** | 41.06 | +1.28 |
| DeepPCB | Circuit boards | 35 | Box AP | **74.88** | 73.11 | +1.77 |
| VOC 2007 | Everyday objects | 0 | Box AP | 63.46 | **64.30** | −0.84 |
| VOC 2007 | Everyday objects | 25 | Box AP | **67.66** | 66.49 | +1.17 |

Mask rows use YOLO26n-seg. Box rows use YOLO26n. Positive differences favor Sparrow.

[Training budgets and all baselines](runs/README.md#other-datasets) · [Run a fresh comparison](CUSTOM_DATA.md)

For examples you can inspect, [compare eight raccoon detectors on the same two photos](https://sparrow.solenvo.com/docs/field/#predictions) or [compare road crack detections with the annotations](https://sparrow.solenvo.com/docs/field/#road).

<details>
<summary>Compare with YOLO11, Mask R-CNN and EfficientDet</summary>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/cross_domain_dark.svg">
    <img alt="Historical mask and box AP on microscopy, endoscopy, steel and circuit board datasets" src="assets/cross_domain_light.svg" width="100%">
  </picture>
</p>

</details>

<h2 id="speed-matrix">Inference speed</h2>

### CPU · Intel Core i9-13900K

We timed each image from decoded RGB pixels to full-resolution masks. The table shows median latency at confidence 0.25 and COCO AP at 0.001. The 256-mode decoder refines more candidates.

| Sparrow AVX2 | CPU allocation | Median <sup>(ms)</sup> | p95 <sup>(ms)</sup> | Mask AP | Box AP |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Default | 16 threads | **13.02** | n/a | 33.16 | 38.26 |
| Default | 8 pinned cores | 19.38 | 28.54 | 33.16 | 38.26 |
| 256 modes | 8 pinned cores | 24.29 | 39.55 | **34.20** | **39.45** |
| 256 modes | 4 pinned cores | 34.10 | 44.30 | 34.20 | 39.45 |

### GPU · NVIDIA GeForce RTX 4090

**From a photo to a Python result.** On 64 COCO photos, a warmed `model(image)` call took **2.71 ms** at the median with version 1.2.1, down from 4.69 ms in 1.2.0. Reading the full-size mask arrays as well took 2.86 ms in total. Both wheels used the same weights, decoded RGB inputs and FP16 Triton graph. [Timing method, p95 and runtime accuracy](runs/README.md#python-predictions)

**CUDA graph timing.** Both models start with the same 640 × 640 image on the GPU and return detections and up to 32 binary masks at 160 × 160. In a separate full-resolution evaluation, Stream64 scored 34.35 mask AP and Exact512 scored 34.86. The graph timer excludes image preparation and transfer of the results to the CPU.

| Model | FP16 graph, batch 1 | p10 <sup>(ms)</sup> | Median <sup>(ms)</sup> | p90 <sup>(ms)</sup> |
| :--- | :--- | ---: | ---: | ---: |
| **Sparrow** | Stream64 | 0.536 | **0.550** | 0.634 |
| Sparrow | 256 modes | 0.558 | 0.584 | 0.658 |
| Sparrow | Exact512 | 0.582 | 0.645 | 0.726 |
| YOLO26n-seg | NMS-free, 32-result head | 1.226 | 1.236 | 1.243 |
| YOLO26n-seg | NMS-free, default head | 1.260 | 1.271 | 1.276 |

[1,024 timings per graph and separate full-resolution COCO scores](runs/README.md#nvidia-geforce-rtx-4090)

### GPU · NVIDIA RTX PRO 6000

We measured median FP16 graph replay time after warmup. The streaming graph returns up to 32 masks at 160 × 160. The headline COCO scores use the PyTorch decoder.

| Model | Runtime | Decoder | Median <sup>(ms)</sup> |
| :--- | :--- | :--- | ---: |
| Sparrow | CUDA | Streaming | 0.563 |
| Sparrow | TensorRT 11.5 | 48 / 64 | 0.880 |
| Sparrow | TensorRT 11.5 | 96 / 128 | 0.909 |
| YOLO26n-seg | TensorRT 11.5 | NMS-free | 0.569 |

For Sparrow on TensorRT, the first number limits box refinement candidates and the second limits mask refinement candidates.

[Timing details and export results](runs/README.md#runtime-measurements) · [Deployment guide](DEPLOYMENT.md) · [iPhone camera benchmark](apple/README.md#live-camera-on-iphone-16-pro)

### Live camera on phones

Both apps analyzed 30 frames per second with no reported drops in these runs. At 30 fps a frame arrives every 33.3 ms. The times below cover camera buffer arrival to decoded boxes.

| Device | Task | Duration | Frames analyzed | Median | p95 |
| :--- | :--- | ---: | ---: | ---: | ---: |
| [OnePlus 15](https://sparrow.solenvo.com/docs/mobile/#camera) | 80 classes · GPU · 416 × 416 | 5 min | 9,003 | 25.68 ms | 28.65 ms |
| [iPhone 16 Pro](apple/README.md#live-camera-on-iphone-16-pro) | People · Refined Wide · 512 × 288 | 53.1 s | 1,594 | 18.54 ms | 19.82 ms |

These 1.1 measurements used different models and scenes. They exclude capture, drawing, masks and encoding. [Android intervals](https://sparrow.solenvo.com/docs/mobile/oneplus-15.csv) · [iPhone photo and video tests](https://sparrow.solenvo.com/docs/iphone/) · [Mobile libraries](mobile/README.md)

<h2 id="guides">Notebooks and guides</h2>

From this checkout, [check an export on your photos](DEPLOYMENT.md#check-an-export-on-your-photos), [train a new class with 10 to 100 labels](reproduce/field.md) or [measure counting errors on a public video](reproduce/field.md#counting-people-in-a-public-video).

The [Kaggle notebook](https://www.kaggle.com/code/andreibulzan/cut-out-individual-objects-with-sparrow) includes the weights and two sample photos. Choose **Run All** to save the bird, skater and skateboard as separate transparent PNGs. The notebook runs on CPU with internet access disabled.

For the examples below, choose **Open in Colab**, then **Runtime → Run all**. Each includes sample data and works on CPU. A GPU helps with fine-tuning.

| Notebook | Google&nbsp;Colab | Try it | Download |
| :--- | :---: | :--- | :--- |
| [Photo cutouts](notebooks/01_quickstart_and_modes.ipynb) | [![Open in Colab · Photo cutouts](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Solenvo/sparrow/blob/main/notebooks/01_quickstart_and_modes.ipynb) | Pick a subject and backdrop | PNGs and labels |
| [Video tracking](notebooks/04_video_tracking.ipynb) | [![Open in Colab · Video tracking](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Solenvo/sparrow/blob/main/notebooks/04_video_tracking.ipynb) | Move the counting line | Replay and CSV |
| [Fine-tuning](notebooks/02_custom_dataset_finetuning.ipynb) | [![Open in Colab · Fine-tuning](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Solenvo/sparrow/blob/main/notebooks/02_custom_dataset_finetuning.ipynb) | Train on shapes or your data | Weights and log |
| [ONNX export](notebooks/03_fast_export_cpu_gpu.ipynb) | [![Open in Colab · ONNX export](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Solenvo/sparrow/blob/main/notebooks/03_fast_export_cpu_gpu.ipynb) | Compare masks and latency | Graph and runner |
| [COCO explorer](notebooks/05_explore_coco.ipynb) | [![Open in Colab · COCO explorer](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Solenvo/sparrow/blob/main/notebooks/05_explore_coco.ipynb) | Change the class or IoU | Scores by class |

[Quickstart script](examples/quickstart.py) · [Custom data](CUSTOM_DATA.md) · [Architecture](ARCHITECTURE.md) · [Deployment](DEPLOYMENT.md) · [Training recipes](reproduce/README.md) · [Gradio app](demo/README.md)

## License

Sparrow code and all four checkpoints use [Apache 2.0](LICENSE). See [NOTICE](NOTICE) for third-party credits.

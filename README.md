<p align="center">
  <a href="https://sparrow.solenvo.com/">
    <img src="assets/banner.png" alt="Sparrow · Object detection and instance segmentation · Visit the website" width="100%" />
  </a>
</p>

<p align="center">
  <strong><a href="https://sparrow.solenvo.com/">Website</a></strong> ·
  <strong><a href="https://sparrow.solenvo.com/#inspection">Try&nbsp;a&nbsp;photo&nbsp;→</a></strong> ·
  <a href="#guides">Notebooks</a> ·
  <a href="MODEL_CARD.md">Model card</a>
</p>

**Sparrow is a 2.72M-parameter model for object detection and instance segmentation.** It recognizes 80 categories, gives each object its own mask and tracks it through video. Code and weights use the [Apache 2.0 license](LICENSE).

Sparrow scores **34.86 mask AP** and **40.37 box AP** on [COCO val2017](#cross-domain). Against YOLO26n-seg with NMS, that’s a **0.54-point lead on masks** and a virtual tie on boxes.

[Quickstart](#quickstart) · [Tracking](#showcase) · [Models](#models) · [Training](#workflows) · [Architecture](#architecture) · [Benchmarks](#cross-domain) · [Speed](#speed-matrix) · [Guides](#guides)

## Quickstart

**Sparrow 1.0** · [PyPI](https://pypi.org/project/sparrow-vision/) · [Weights on Hugging Face](https://huggingface.co/Solenvo/sparrow) · [Release files](https://github.com/Solenvo/sparrow/releases/tag/v1.0.0)

Use Python 3.10 or later on Linux, Windows or macOS.

```bash
pip install sparrow-vision
```

Save each object in `photo.jpg` as a transparent PNG. Sparrow downloads and verifies the weights on first use.

```python
from sparrow import Sparrow

model = Sparrow("sparrow")
result = model("photo.jpg")[0]
cutouts = result.crops(
    mask_cutout=True,
    save_dir="cutouts",
)
```

The [browser demo](https://sparrow.solenvo.com/#inspection) and [Sparrow Offline](offline/README.md) process photos on your device without Python.

<h2 id="showcase">Tracking and counting</h2>

Five seconds in, the pedestrians labeled **11** and **17** cross the orange line in opposite directions. Sparrow registers the two crossings **one frame apart** (40 ms).

<p align="center">
  <a href="assets/tracking_showcase.mp4">
    <picture>
      <source media="(prefers-reduced-motion: reduce)" srcset="assets/tracking_poster.jpg">
      <img src="assets/tracking_showcase.webp" alt="Sparrow tracks people across a busy concourse. A red marker shows person 11 heading down and a purple marker shows person 17 heading up." width="100%" />
    </picture>
  </a>
</p>

The blue graph shows how many people are inside the zone. The counters record **two crossings in** and **four out**, with a colored ID for each person.

[Watch all three demos](https://sparrow.solenvo.com/#film) · [Plaza at 60 fps](docs/media/plaza_tracking_60fps.mp4) · [Highway traffic](docs/media/highway_multiscale.mp4)

Install video support with `pip install "sparrow-vision[video]"`. Give Sparrow a file, a direct MP4 link or a webcam index. It saves the annotated video in `runs/predict/`.

```bash
sparrow track --source hall.mp4
```

For a webcam, use `--source 0`. The [video guide](DEPLOYMENT.md#video-links) covers direct links, RTSP and the optional YouTube support in the GitHub version.

<details>
<summary>Track the first YouTube video, <em>Me at the zoo</em></summary>

YouTube links need the [GitHub version with the youtube extra](DEPLOYMENT.md#video-links). After installing it, try the 19-second clip.

```bash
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

| Preset and params | File size | Mask AP | Box AP |
| :--- | ---: | ---: | ---: |
| **sparrow** · 2.72M<br>Everyday use | 12.1 MiB | 34.86 | 40.37 |
| **sparrow-l** · 13.67M<br>Higher accuracy | 56.4 MiB | **39.82** | **45.92** |
| **sparrow-scratch** · 2.79M<br>Trained without a teacher | 12.1 MiB | 32.73 | 38.32 |

Scores are average precision (AP) on COCO val2017 at 640 × 640. We used PyTorch v5 for `sparrow` and v4 for the other two. We trained `sparrow` with a [16.39M teacher](reproduce/README.md).

<p align="center">
  <img src="assets/showcase_grid.jpg" alt="Sparrow and Sparrow-L segment highway traffic, pedestrians, a skateboarder and a bird in flight." width="100%" />
</p>

[Model card](MODEL_CARD.md) · [Training recipes](reproduce/README.md) · [SHA-256 checksums](weights/SHA256SUMS.txt)

<h2 id="workflows">Train and export</h2>

Use a [YOLO, COCO, Pascal VOC or LabelMe dataset](CUSTOM_DATA.md). For COCO scoring and ONNX export, run `pip install "sparrow-vision[coco,export]"`.

```python
from sparrow import Sparrow

model = Sparrow("sparrow")
data = "dataset.yaml"
model.train(
    data=data, epochs=30
)
metrics = model.val(
    data=data, protocol="coco"
)
model.export(format="onnx")
```

Training reloads the best checkpoint automatically. For box-only labels, pass `task="detect"` to `train()`.

### Common tasks

| Task | Command |
| :--- | :--- |
| Check your setup | `sparrow doctor` |
| Label a folder | `sparrow autolabel --source photos/` |
| Scan a large image in tiles | `sparrow predict --source aerial.jpg --mode sliced` |
| Start a local HTTP server | `sparrow serve --port 8000` |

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

[Prediction results](sparrow/results.py) also support COCO, CVAT, Label Studio, Supervision and FiftyOne. For deployment without PyTorch, use the [standalone ONNX example](examples/onnx_standalone.py).

</details>

## Architecture

For a 640 × 640 image, Sparrow builds **32 shared mask prototypes** at 160 × 160. Each object gets its own blend of those prototypes. To refine each box, Sparrow samples the same maps along all four edges, then repeats the process at half the spacing.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/architecture_dark.svg">
    <img src="assets/architecture_light.svg" alt="Sparrow’s backbone, feature pyramid, box refinement and mask head" width="100%" />
  </picture>
</p>

[Full-size diagram](assets/architecture_light.svg) · [Architecture guide](ARCHITECTURE.md) · [Model code](sparrow/next_model.py) · [Zoom in on a mask edge](https://sparrow.solenvo.com/#precision)

<h2 id="cross-domain">Benchmarks</h2>

### COCO val2017

We evaluated all 5,000 images with one 640 × 640 view on CPU in FP32. Each score averages precision across IoU thresholds from 0.50 to 0.95.

| Model and decoder | Mask AP | Box AP |
| :--- | ---: | ---: |
| **Sparrow** · PyTorch v5<br>2.72M parameters · Apache-2.0 | **34.86** | 40.37 |
| **YOLO26n-seg** · with NMS<br>2.70M parameters · AGPL-3.0 | 34.32 | 40.36 |
| **YOLO26n-seg** · NMS-free<br>2.70M parameters · AGPL-3.0 | 33.65 | 39.43 |

Sparrow scored higher on masks in **52 of 80 categories** against YOLO26n-seg with NMS. At [0.85 mask IoU](runs/README.md#coco-val2017), where the predicted mask needs a closer fit, the lead grows to **1.68 AP**.

<p align="center">
  <a href="https://sparrow.solenvo.com/#categories">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="assets/coco_compact_dark.svg">
      <img alt="Mask and box AP for six configurations under 3M parameters, including Sparrow ONNX and YOLO11n-seg" src="assets/coco_compact_light.svg" width="100%">
    </picture>
  </a>
</p>

[Explore all 80 categories →](https://sparrow.solenvo.com/#categories) · [Download CSV](runs/coco-category-scores.csv) · [Verify the scores](runs/README.md#check-the-averages)

We used val2017 to [select the checkpoint from 24 candidates](runs/sparrow-next-s2-max-ceiling-apache/official_sparrow_s2_apache_champion.selection.json).

<details>
<summary>Sparrow accuracy by runtime, including ONNX and native CPU</summary>

| Sparrow inference path | Mask AP | Box AP |
| :--- | ---: | ---: |
| PyTorch · v4 reference | 34.86 | 40.25 |
| ONNX · default Peak-3×3 | 34.40 | 39.98 |
| ONNX · wide, calibrated | 34.53 | 40.12 |
| CPU AVX2 · 256 modes | 34.20 | 39.45 |
| ONNX · two views | 35.65 | 41.04 |

The two-view export processes each image and its horizontal flip. See the [model card](MODEL_CARD.md) for decoder settings and the v5 calibration method.

</details>

### Other datasets

We matched training budgets on each dataset. The zero-shot test used COCO weights directly. These [November 2026 Colab results](runs/cross_domain_benchmarks.json) are historical. The original split files and predictions are unavailable.

| Mask AP · dataset and training | Sparrow | YOLO26n-seg |
| :--- | ---: | ---: |
| **Cell nuclei** · DSB 2018 · 45 epochs | **54.18** | 47.30 |
| **Polyps** · Kvasir-SEG · 35 epochs | **78.16** | 74.75 |

| Box AP · dataset and training | Sparrow | YOLO26n |
| :--- | ---: | ---: |
| **Steel defects** · NEU-DET · 35 epochs | **42.34** | 41.06 |
| **PCB defects** · Deep&shy;PCB · 35 epochs | **74.88** | 73.11 |
| **VOC 2007** · zero-shot | 63.46 | **64.30** |
| **VOC 2007** · fine-tuned · 25 epochs | **67.66** | 66.49 |

[Training budgets and all baselines](runs/README.md#other-datasets) · [Run a fresh comparison](CUSTOM_DATA.md)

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

| AVX2 | Time (ms) | Mask AP | Box AP |
| :--- | ---: | ---: | ---: |
| 16 threads | **13.02** | 33.16 | 38.26 |
| 8 pinned cores | 19.38 | 33.16 | 38.26 |
| 8 pinned cores · 256 modes | 24.29 | **34.20** | **39.45** |
| 4 pinned cores · 256 modes | 34.10 | 34.20 | 39.45 |

### GPU · NVIDIA GeForce RTX 4090

**Sparrow Stream64 took 0.550 ms per image, 2.25× as fast as YOLO26n-seg with a 32-result head.** Both CUDA graphs start with the same 640 × 640 image on the GPU and return detections and up to 32 binary masks at 160 × 160.

| Model · FP16, batch one | Median (ms) | 90th percentile (ms) |
| :--- | ---: | ---: |
| Sparrow · Stream64 | **0.550** | **0.634** |
| Sparrow · 256 modes | 0.584 | 0.658 |
| Sparrow · Exact512 | 0.645 | 0.726 |
| YOLO26n-seg · NMS-free, head capped at 32 | 1.236 | 1.243 |
| YOLO26n-seg · NMS-free, default head, first 32 decoded | 1.271 | 1.276 |

[1,024 timings per graph and separate full-resolution COCO scores](runs/README.md#nvidia-geforce-rtx-4090)

### GPU · NVIDIA RTX PRO 6000

We measured median FP16 graph replay time after warmup. The streaming graph returns up to 32 masks at 160 × 160. The headline COCO scores use the PyTorch decoder.

| Model | GPU graph | Time (ms) |
| :--- | :--- | ---: |
| Sparrow | CUDA streaming | 0.56 |
| Sparrow | TensorRT 11.5 · 48 / 64 | 0.88 |
| Sparrow | TensorRT 11.5 · 96 / 128 | 0.91 |
| YOLO26n-seg | TensorRT 11.5 · NMS-free | 0.57 |

For Sparrow on TensorRT, the first number limits box refinement candidates and the second limits mask refinement candidates.

[Timing details and export results](runs/README.md#runtime-measurements) · [Deployment guide](DEPLOYMENT.md)

<h2 id="guides">Notebooks and guides</h2>

| Notebook | What it covers |
| :--- | :--- |
| [Photos and streaming video](notebooks/01_quickstart_and_modes.ipynb) | Predict masks, process video and export annotations |
| [Fine-tuning on your data](notebooks/02_custom_dataset_finetuning.ipynb) | Prepare a dataset and train a model |
| [ONNX, OpenVINO and TensorRT](notebooks/03_fast_export_cpu_gpu.ipynb) | Export a model for CPU or GPU inference |

[Quickstart script](examples/quickstart.py) · [Custom data](CUSTOM_DATA.md) · [Architecture](ARCHITECTURE.md) · [Deployment](DEPLOYMENT.md) · [Training recipes](reproduce/README.md) · [Gradio app](demo/README.md)

## License

Sparrow code and all four checkpoints use [Apache 2.0](LICENSE). See [NOTICE](NOTICE) for third-party credits.

<p align="center">
  <a href="https://solenvo.github.io/sparrow/">
    <img src="assets/banner.png" alt="Sparrow · Object detection and instance segmentation · Visit the website" width="100%" />
  </a>
</p>

<p align="center">
  <strong><a href="https://solenvo.github.io/sparrow/">Website</a></strong> ·
  <strong><a href="https://solenvo.github.io/sparrow/#inspection">Try&nbsp;a&nbsp;photo&nbsp;→</a></strong> ·
  <a href="https://colab.research.google.com/github/Solenvo/sparrow/blob/main/notebooks/01_quickstart_and_modes.ipynb">Colab</a> ·
  <a href="https://huggingface.co/AndreiBulzan/sparrow">Weights</a>
</p>

**Sparrow is a 2.72M-parameter model for object detection and instance segmentation.** It recognizes 80 categories, gives each object its own mask and tracks it through video. Code and weights use the [Apache 2.0 license](LICENSE).

Sparrow scores **34.86 mask AP** and **40.37 box AP** on [COCO val2017](#cross-domain). Against YOLO26n-seg with NMS, that’s a **0.54-point lead on masks** and a virtual tie on boxes.

[Quickstart](#quickstart) · [Tracking](#showcase) · [Models](#models) · [Training](#workflows) · [Benchmarks](#cross-domain) · [Speed](#speed-matrix) · [Guides](#guides)

## Quickstart

Install Sparrow with Python 3.10 or later on Linux, Windows or macOS.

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

The [browser demo](https://solenvo.github.io/sparrow/#inspection) and [Sparrow Offline](offline/README.md) process photos on your device without Python.

<h2 id="showcase">Tracking and counting</h2>

Sparrow sees the same vehicle in dozens of frames. A stable ID lets it count each crossing once. Watch **car 04** cross the orange line, then **truck 01** cross the blue line.

<p align="center">
  <a href="assets/tracking_showcase.mp4">
    <picture>
      <source media="(prefers-reduced-motion: reduce)" srcset="docs/media/highway_poster.jpg">
      <img src="assets/tracking_showcase.webp" alt="Car 04 raises the outbound count to one. Truck 01 raises the inbound count to two." width="100%" />
    </picture>
  </a>
</p>

[Full clip at normal speed](docs/media/highway_multiscale.mp4) · [Pedestrians at 60 fps](docs/media/plaza_tracking_60fps.mp4) · [Counting example](examples/zone_and_line_counting.py)

Install video support with `pip install "sparrow-vision[video]"`. This command saves a copy of `road.mp4` with masks and track IDs in `runs/predict/`.

```bash
sparrow track --source road.mp4
```

For a webcam, use `--source 0`. The [video guide](DEPLOYMENT.md#4-streaming-video-webcams-rtsp--inference-modes) covers streaming and RTSP.

## Models

Start with `sparrow`. Choose `sparrow-l` for higher accuracy or `sparrow-scratch` to compare training without a teacher.

| Preset · parameters | Mask AP | Box AP |
| :--- | ---: | ---: |
| **sparrow** · 2.72M | 34.86 | 40.37 |
| sparrow-l · 13.67M | 39.82 | 45.92 |
| sparrow-scratch · 2.79M | 32.73 | 38.32 |

COCO val2017, one 640 × 640 view. We used PyTorch v5 for `sparrow` and v4 for the other two. We also release the [16.39M teacher](reproduce/README.md) used to train `sparrow`.

<p align="center">
  <img src="assets/showcase_grid.jpg" alt="Sparrow and Sparrow-L segment highway traffic, pedestrians, a skateboarder and a bird in flight." width="100%" />
</p>

[Model card](MODEL_CARD.md) · [Download all four checkpoints](https://huggingface.co/AndreiBulzan/sparrow/tree/main) · [SHA-256 checksums](weights/SHA256SUMS.txt)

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
    "road.mp4", stream=True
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

Sparrow combines fine edges from early layers with context from deeper layers. Each object gets its own blend of 32 shared mask prototypes. Two refinement steps adjust the box edges. For inference, the training branches fold into single convolutions.

<details>
<summary>View the architecture diagram</summary>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/architecture_dark.svg">
    <img src="assets/architecture_light.svg" alt="Sparrow’s backbone, feature pyramid, box refinement and mask head" width="100%" />
  </picture>
</p>

[Architecture guide](ARCHITECTURE.md)

</details>

<h2 id="cross-domain">Benchmarks</h2>

### COCO val2017

We evaluated all 5,000 images with one 640 × 640 view on CPU in FP32. Average precision (AP) covers IoU thresholds from 0.50 to 0.95.

| Model | Mask AP | Box AP |
| :--- | ---: | ---: |
| **Sparrow · PyTorch v5** | **34.86** | 40.37 |
| YOLO26n-seg · with NMS | 34.32 | 40.36 |
| YOLO26n-seg · NMS-free | 33.65 | 39.43 |

Sparrow scored higher on masks in **52 of 80 categories** against YOLO26n-seg with NMS. We used val2017 to [select the checkpoint from 24 candidates](runs/sparrow-next-s2-max-ceiling-apache/official_sparrow_s2_apache_champion.selection.json).

<p align="center">
  <a href="https://solenvo.github.io/sparrow/#categories">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="assets/coco_compact_dark.svg">
      <img alt="Mask and box AP for six configurations under 3M parameters, including Sparrow ONNX and YOLO11n-seg" src="assets/coco_compact_light.svg" width="100%">
    </picture>
  </a>
</p>

[Explore all 80 categories →](https://solenvo.github.io/sparrow/#categories) · [Download CSV](runs/coco-category-scores.csv) · [Verify the scores](runs/README.md#check-the-averages)

<details>
<summary>Sparrow accuracy by runtime, including ONNX and native CPU</summary>

| Inference path | Mask AP | Box AP |
| :--- | ---: | ---: |
| PyTorch v4 | 34.86 | 40.25 |
| ONNX · default Peak-3×3 | 34.40 | 39.98 |
| ONNX · wide, calibrated | 34.53 | 40.12 |
| CPU AVX2 · 256 modes | 34.20 | 39.45 |
| ONNX · two views | 35.65 | 41.04 |

The two-view export processes each image and its horizontal flip. See the [model card](MODEL_CARD.md) for decoder settings and the v5 calibration method.

</details>

### Other datasets

These [November 2026 Colab results](runs/cross_domain_benchmarks.json) are historical. The original split files and predictions are unavailable.

| Mask AP | Sparrow | YOLO26n-seg |
| :--- | ---: | ---: |
| DSB 2018 nuclei | **54.18** | 47.30 |
| Kvasir-SEG | **78.16** | 74.75 |

| Box AP | Sparrow | YOLO26n |
| :--- | ---: | ---: |
| Steel defects | **42.34** | 41.06 |
| PCB defects | **74.88** | 73.11 |
| VOC 2007 · zero-shot | 63.46 | **64.30** |
| VOC 2007 · fine-tuned | **67.66** | 66.49 |

The defect tests use [NEU-DET and DeepPCB](runs/README.md#detection). [All baselines](runs/README.md#other-datasets) · [Run a fresh comparison](CUSTOM_DATA.md)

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

Single-image latency on the **Core i9-13900K** includes everything from decoded RGB pixels to full-resolution masks. On the **RTX PRO 6000**, we timed a warmed GPU graph replay.

| Device | Mode | Median (ms) |
| :--- | :--- | ---: |
| CPU | AVX2 · 16 threads | 13.02 |
| CPU | AVX2 · 8 cores | 19.38 |
| CPU | AVX2 · 8 cores, 256 modes | 24.29 |
| GPU | CUDA streaming | 0.56 |
| GPU | TensorRT 11.5 FP16 | 0.88&#8288;–&#8288;0.91 |

CUDA streaming returns up to 32 masks at 160 × 160. We measured the headline AP separately with PyTorch. For comparison, YOLO26n-seg took 0.57 ms on the same GPU with TensorRT.

[Timing details and export results](runs/README.md#runtime-measurements) · [Deployment guide](DEPLOYMENT.md)

<h2 id="guides">Notebooks and guides</h2>

| Notebook | Run |
| :--- | :--- |
| [Photos, video and tracking](notebooks/01_quickstart_and_modes.ipynb) | [Open in Colab](https://colab.research.google.com/github/Solenvo/sparrow/blob/main/notebooks/01_quickstart_and_modes.ipynb) |
| [Fine-tuning on your data](notebooks/02_custom_dataset_finetuning.ipynb) | [Open in Colab](https://colab.research.google.com/github/Solenvo/sparrow/blob/main/notebooks/02_custom_dataset_finetuning.ipynb) |
| [ONNX, OpenVINO and TensorRT](notebooks/03_fast_export_cpu_gpu.ipynb) | [Open in Colab](https://colab.research.google.com/github/Solenvo/sparrow/blob/main/notebooks/03_fast_export_cpu_gpu.ipynb) |

[Quickstart script](examples/quickstart.py) · [Custom data](CUSTOM_DATA.md) · [Architecture](ARCHITECTURE.md) · [Deployment](DEPLOYMENT.md) · [Training recipes](reproduce/README.md) · [Gradio app](demo/README.md)

## License

Sparrow code and all four checkpoints use [Apache 2.0](LICENSE). See [NOTICE](NOTICE) for third-party credits.

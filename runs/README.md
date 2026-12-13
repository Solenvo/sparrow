# Sparrow benchmark records

[COCO val2017](#coco-val2017) · [Runtime measurements](#runtime-measurements) · [Other datasets](#other-datasets) · [Training recipes](../reproduce/README.md)

## COCO val2017

Each model used its native decoder on the same 5,000 images. We used one square 640 × 640 view, CPU FP32, a confidence threshold of 0.001 and up to 100 detections per image. We scored all three sets of predictions with COCOeval. YOLO26n-seg used Ultralytics 8.4.51.

| Model | Mask AP | Box AP |
| :--- | ---: | ---: |
| Sparrow · PyTorch v5 | 34.86 | 40.37 |
| YOLO26n-seg · with NMS | 34.32 | 40.36 |
| YOLO26n-seg · NMS-free | 33.65 | 39.43 |

**Mask overlap matters.** A prediction needs to overlap the annotated mask by at least the specified intersection over union (IoU) to qualify as a match. YOLO26n-seg with NMS leads at 0.50. At 0.85, Sparrow leads by 1.68 points.

| Mask IoU | Sparrow | YOLO26n-seg with NMS |
| :--- | ---: | ---: |
| 0.50 | 53.08 | **53.59** |
| 0.75 | **37.22** | 36.50 |
| 0.85 | **23.25** | 21.57 |
| 0.90 | **13.37** | 11.79 |

**Box AP is effectively tied.** Sparrow leads the NMS-enabled head by about 0.014 points. The paired 95% interval runs from −0.48 to +0.51. We fitted the [v5 calibrator](../MODEL_CARD.md) on 640 train2017 images. It adjusts box scores and leaves masks and box coordinates unchanged.

**Checkpoint selection.** We evaluated [24 candidates](sparrow-next-s2-max-ceiling-apache/official_sparrow_s2_apache_champion.selection.json) on val2017 with v4. They ranged from 34.74 to 34.86 mask AP and 40.06 to 40.27 box AP. These are validation results. We did not use test-dev2017.

### Check the averages

The [CSV](coco-category-scores.csv) contains one row per category, task and model. `segm` refers to masks and `bbox` to boxes. `AP` averages IoU thresholds 0.50 to 0.95 in steps of 0.05. `AP50` through `AP95` give the individual thresholds. Values are in AP points.

Run this from the repository root to verify the six headline values and the number of categories in which Sparrow scores higher on masks.

```python
import csv
from collections import defaultdict
from statistics import mean

scores = defaultdict(dict)
with open("runs/coco-category-scores.csv", newline="") as file:
    for row in csv.DictReader(file):
        key = row["task"], row["model"]
        scores[key][row["coco_id"]] = float(row["AP"])

for key, values in scores.items():
    assert len(values) == 80
    print(*key, f"{mean(values.values()):.2f}")

sparrow = scores["segm", "sparrow_v5"]
yolo = scores["segm", "yolo26n_seg_nms"]
assert sparrow.keys() == yolo.keys()
print("Higher mask AP", sum(sparrow[k] > yolo[k] for k in sparrow), "of 80")
```

[Explore the 80 categories](https://sparrow.solenvo.com/#categories) · [Checkpoint and prediction hashes](../docs/media/coco-categories.js) · [Reproduce the evaluation](../reproduce/README.md)

## Runtime measurements

We timed one image at a time. Lower latency is better. Each section specifies which parts of the pipeline the timer covers.

### Intel Core i9-13900K

Native C++ AVX2, from decoded RGB pixels to full-resolution masks. Timings use confidence 0.25. We measured COCO AP separately at 0.001. The 256-mode decoder refines more candidates before producing the final masks.

| AVX2 | Median (ms) | Mask AP | Box AP |
| :--- | ---: | ---: | ---: |
| 16 threads | 13.02 | 33.16 | 38.26 |
| 8 pinned cores | 19.38 | 33.16 | 38.26 |
| 8 cores · 256 modes | 24.29 | 34.20 | 39.45 |
| 4 cores · 256 modes | 34.10 | 34.20 | 39.45 |

[Platform report](platform_sturdiness_report.json) · [CPU timing table](https://sparrow.solenvo.com/#benchmarks) · [Native inference settings](../DEPLOYMENT.md)

### NVIDIA GeForce RTX 4090

**Speed.** Each CUDA graph starts with a preprocessed FP16 tensor on the GPU. CUDA events cover the input copy, forward pass, detection selection and up to 32 binary masks at 160 × 160. Image preprocessing, host transfers, cropping and resizing are outside the timer.

| Graph · 640 × 640, batch one | p10 (ms) | Median (ms) | p90 (ms) |
| :--- | ---: | ---: | ---: |
| Sparrow · Stream64 | 0.536 | 0.550 | 0.634 |
| Sparrow · 256 modes | 0.558 | 0.584 | 0.658 |
| Sparrow · Exact512 | 0.582 | 0.645 | 0.726 |
| YOLO26n-seg · NMS-free, head capped at 32 | 1.226 | 1.236 | 1.243 |
| YOLO26n-seg · NMS-free, default head, first 32 decoded | 1.260 | 1.271 | 1.276 |

We sampled 64 evenly spaced filenames from sorted COCO val2017, letterboxed each image once and reused the same tensors. Each graph ran four blocks of 100 warmups and 256 timed calls. We reversed the order in the middle two blocks. PyTorch 2.9.0 with CUDA 12.8 ran both models at confidence 0.25.

Sparrow used its fused CUDA decoder with NMS at 0.60. YOLO26n-seg used the fused Ultralytics 8.4.51 NMS-free head and a captured matrix multiply for mask decoding. Both YOLO head sizes produced the same detection and foreground pixel counts on all 64 inputs. Counts differ between models.

**Accuracy.** We ran the same three Sparrow refinement budgets on all 5,000 validation images with the v5 scorer, native-resolution masks, confidence 0.001 and up to 100 detections. This decoder runs separately from the timed graph.

| Sparrow · CUDA FP16 | Candidates per level | Mask AP | Box AP |
| :--- | :--- | ---: | ---: |
| Stream64 | 64 / 64 / 64 | 34.35 | 39.63 |
| 256 modes | 256 / 192 / 128 | 34.76 | 40.20 |
| Exact512 | 512 / 512 / 400 | **34.86** | **40.37** |

[Raw timings, image list, output counts, hashes and COCOeval metrics](rtx4090_cuda_validation.json)

### NVIDIA RTX PRO 6000

These are warmed FP16 graph replays. The streaming graph uses confidence 0.25 and returns up to 32 masks at 160 × 160. The [Exact512 evaluation](sparrow-next-s2-max-ceiling-apache/turbo_v6_coco_val2017_cert.json) used a separate native-resolution v4 decoder and scored 34.87 mask AP and 40.24 box AP.

| Model | Graph | Median (ms) |
| :--- | :--- | ---: |
| Sparrow | CUDA streaming | 0.563 |
| Sparrow | TensorRT · 48 / 64 | 0.880 |
| Sparrow | TensorRT · 96 / 128 | 0.909 |
| YOLO26n-seg | TensorRT · end-to-end head | 0.569 |

The two Sparrow TensorRT 11.5 rows give the candidate limits for box refinement and the mask solver. At a confidence threshold of 0.25, the pure FP16 build with limits of 48 / 64 returned 92 detections on the sample. The 96 / 128 build and the reference each returned 100. These counts do not measure COCO accuracy.

[CUDA timing record](platform_sturdiness_report.json) · [TensorRT build and timing records](sparrow-next-s2-max-ceiling-apache/g4_trt11_benchmark.json)

### Colab exports

The [export matrix](release_v2_benchmark_matrix.json) records timings for compact 100-slot exports. The standard ONNX export now uses 640 slots. The IoU column measures agreement with PyTorch FP32 masks on a sample image. COCO AP measures accuracy against ground truth across a dataset.

| NVIDIA T4 | Median (ms) | Mask IoU |
| :--- | ---: | ---: |
| TensorRT FP16 engine | 4.72 | 0.9625 |
| CUDA graph FP16 | 12.53 | n/a |
| ONNX Runtime FP32 | 13.72 | 0.9629 |
| ONNX Runtime FP16 | 16.36 | 0.9627 |

| Xeon · 2 vCPUs | Median (ms) | Mask IoU |
| :--- | ---: | ---: |
| OpenVINO FP16 | 179.42 | 0.9625 |
| ONNX Runtime FP32 | 206.63 | 0.9629 |
| ONNX Runtime INT8 | 310.93 | 0.9515 |

TensorRT timing covers the engine call. The [standalone ONNX example](../examples/onnx_standalone.py) needs only NumPy, Pillow and ONNX Runtime. Its 13-detection sample had a mean box IoU of 0.9849 against PyTorch FP32.

## Other datasets

These are [historical Colab results](cross_domain_benchmarks.json) from 21 November 2026. Fine-tuning used matched epoch budgets, validation scores for checkpoint selection and COCOeval on each test split. The original split manifests and predictions were not archived. The [custom data guide](../CUSTOM_DATA.md) shows how to create a fresh split and score both models on it.

AP averages IoU thresholds from 0.50 to 0.95. AP50 uses only 0.50. All rows use standard inference unless marked multiscale.

### Segmentation

| DSB2018 nuclei · 45 epochs | Mask AP | Box AP |
| :--- | ---: | ---: |
| Sparrow | **54.18** | **60.02** |
| YOLO26n-seg | 47.30 | 52.75 |
| YOLO11n-seg | 49.69 | 51.83 |
| Mask R-CNN R50 v2 | 43.95 | 55.04 |

| Kvasir-SEG · 35 epochs | Mask AP | Box AP |
| :--- | ---: | ---: |
| Sparrow | **78.16** | **79.42** |
| YOLO26n-seg | 74.75 | 74.97 |
| YOLO11n-seg | 72.41 | 73.71 |
| Mask R-CNN R50 v2 | 74.91 | 76.46 |

### Detection

| NEU-DET steel · 35 epochs | Box AP | AP50 |
| :--- | ---: | ---: |
| Sparrow | 42.34 | 76.68 |
| YOLO26n | 41.06 | 73.90 |
| YOLO11n | 41.20 | 74.26 |
| EfficientDet-D0 | 35.53 | 70.87 |
| SSDLite320 MobileNetV3 | 33.63 | 69.82 |
| Sparrow · multiscale | 42.87 | 79.24 |

| DeepPCB · 35 epochs | Box AP | AP50 |
| :--- | ---: | ---: |
| Sparrow | 74.88 | 95.44 |
| YOLO26n | 73.11 | 96.08 |
| YOLO11n | 76.02 | 97.03 |
| EfficientDet-D0 | 73.60 | 95.38 |
| SSDLite320 MobileNetV3 | 22.66 | 58.60 |
| Sparrow · multiscale | 76.70 | 97.27 |

### Pascal VOC

Both evaluations used the 4,952 images in VOC 2007 test. The zero-shot run used COCO weights directly. Fine-tuning used the 2007 and 2012 trainval sets with 1,000 images held out for validation.

| VOC 2007 · zero-shot | Box AP | AP50 |
| :--- | ---: | ---: |
| Sparrow | 63.46 | 82.85 |
| YOLO26n | 64.30 | 84.18 |
| YOLO11n | 63.07 | 83.63 |
| EfficientDet-D0 | 60.94 | 85.67 |
| SSDLite320 MobileNetV3 | 47.49 | 71.92 |

| VOC 2007 · 25 epochs | Box AP | AP50 |
| :--- | ---: | ---: |
| Sparrow | 67.66 | 87.88 |
| YOLO26n | 66.49 | 86.30 |
| Sparrow · multiscale | 66.39 | 89.96 |

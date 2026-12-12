# Sparrow benchmark records

[View all 80 categories](https://solenvo.github.io/sparrow/#categories) · [Download the scores](coco-category-scores.csv) · [Reproduce the Sparrow evaluation](../reproduce/README.md)

## COCO val2017

These three rows use the same 5,000 images, one square 640 × 640 view, CPU FP32, a confidence threshold of 0.001 and up to 100 detections per image. Each model used its native decoder. We scored the predictions with COCOeval. YOLO26n-seg used Ultralytics 8.4.51.

| Model | Mask AP | Box AP |
| --- | ---: | ---: |
| Sparrow, PyTorch v5 | 34.86 | 40.37 |
| YOLO26n-seg with NMS | 34.32 | 40.36 |
| YOLO26n-seg, NMS-free | 33.65 | 39.43 |

Sparrow scored higher on masks in 52 of 80 categories against the NMS-enabled head. The [checkpoint selection record](sparrow-next-s2-max-ceiling-apache/official_sparrow_s2_apache_champion.selection.json) covers the 24 candidates evaluated on val2017 under v4. The [model card](../MODEL_CARD.md) describes the v5 box score calibration and limitations of the comparison.

The [CSV](coco-category-scores.csv) contains one row per category, task and model. `segm` refers to masks and `bbox` to boxes. `AP` averages IoU thresholds 0.50 to 0.95 in steps of 0.05. `AP50` through `AP95` give the individual thresholds. Values are in AP points. The [interactive chart data](../docs/media/coco-categories.js) includes checkpoint and prediction hashes.

Run this from the repository root to verify the six headline values from the category scores.

```python
import csv
from collections import defaultdict
from statistics import mean

scores = defaultdict(list)
with open("runs/coco-category-scores.csv", newline="") as file:
    for row in csv.DictReader(file):
        scores[row["task"], row["model"]].append(float(row["AP"]))

for key, values in scores.items():
    assert len(values) == 80
    print(*key, f"{mean(values):.2f}")
```

## More measurements

| Record | What it covers |
| --- | --- |
| [CUDA streaming](platform_sturdiness_report.json) | Under `1_silicon_turbo_speed`, the streaming graph with up to 32 masks has a 0.563 ms median. The reference AP rows use a different decoder. |
| [CUDA evaluation](sparrow-next-s2-max-ceiling-apache/turbo_v6_coco_val2017_cert.json) | Accuracy across candidate budgets, including Exact512. |
| [TensorRT](sparrow-next-s2-max-ceiling-apache/g4_trt11_benchmark.json) | Sparrow and YOLO26n-seg graph timings on the same GPU. |
| [Export measurements](release_v2_benchmark_matrix.json) | Latency, hardware, and agreement with PyTorch on sample predictions. Mask IoU against a model output measures agreement. COCO AP uses annotated objects. |
| [Cross-domain results](cross_domain_benchmarks.json) | Historical fine-tuning summaries. The original Colab split files were temporary. See [custom data](../CUSTOM_DATA.md) for a fresh comparison. |

---
license: apache-2.0
library_name: sparrow-vision
pipeline_tag: image-segmentation
tags:
  - object-detection
  - instance-segmentation
  - real-time
  - edge-ai
  - pytorch
  - onnx
  - tensorrt
  - openvino
datasets:
  - coco
---

# Sparrow Vision

[Documentation](https://sparrow.solenvo.com/docs/) · [Choose a checkpoint](https://sparrow.solenvo.com/docs/models/) · [Evaluation](https://sparrow.solenvo.com/docs/validation/)

Sparrow detects objects in 80 COCO categories and produces a separate mask for each instance. The [code](https://github.com/Solenvo/sparrow) and all four checkpoints use the [Apache-2.0 license](LICENSE).

[Browser demo in the README](https://github.com/Solenvo/sparrow#readme) · [Training and evaluation](https://github.com/Solenvo/sparrow/tree/main/reproduce) · [Checksums](weights/SHA256SUMS.txt)

## Quickstart

Install or upgrade with `python -m pip install -U sparrow-vision`. Run the following beside a file named `photo.jpg`. The SDK downloads the requested preset on first use and verifies its SHA-256 checksum.

```python
from sparrow import Sparrow

model = Sparrow("sparrow")
result = model("photo.jpg")[0]
for item in result.crops(mask_cutout=True, save_dir="cutouts"):
    print(item["name"], item["saved_path"])
```

Choose `sparrow-l` for higher accuracy or `sparrow-scratch` to evaluate a compact model trained without distillation. The fourth file, `sparrow-l1-historical.pt`, is the 16.39M-parameter teacher used to train `sparrow.pt`. Its role is documented in [the training records](https://github.com/Solenvo/sparrow/tree/main/reproduce).

---

## Sparrow 1.1.0

The four pretrained checkpoints are unchanged. You can [run a ready-made ONNX graph](https://github.com/Solenvo/sparrow/blob/main/DEPLOYMENT.md#run-without-pytorch), export a single class for ONNX or Core ML cameras, and [choose a confidence cutoff](https://github.com/Solenvo/sparrow/blob/main/DEPLOYMENT.md#choose-a-confidence-cutoff) on labeled data. Tracking now uses checkpoint labels for vehicle matching and can carry established tracks through brief gaps in detections.

## Sparrow 1.0.5

The four pretrained checkpoints are unchanged. You can now [train from several image folders](https://github.com/Solenvo/sparrow/blob/main/CUSTOM_DATA.md) in one YOLO split, including on read-only storage. For phone photos, Sparrow uses the displayed orientation for YOLO labels by default. Set `exif_transpose: false` if you annotated the stored pixels.

ONNX models follow `model.to("cuda:1")` and `model.to("cpu")`. After the first prediction, `model.info()` reports the active backend and the reason for an accelerator fallback.

## Sparrow 1.0.4

You can now load the [road damage detector](https://huggingface.co/Solenvo/sparrow-rdd2022) with `Sparrow.from_pretrained("Solenvo/sparrow-rdd2022")`. When several checkpoints share a repository, use `filename` to choose one. For example, `Sparrow.from_pretrained("Solenvo/sparrow", filename="sparrow-l.pt")` loads Sparrow-L.

The FiftyOne export now keeps mask pixels that extend beyond the predicted box. The fix is in the [Python package](https://pypi.org/project/sparrow-vision/). All four pretrained checkpoints are unchanged.

- **Training.** Open `results.html` in the run folder to inspect the curves. Continue with `resume=True` and the same `output_dir`. [Try fine-tuning in Colab](https://colab.research.google.com/github/Solenvo/sparrow/blob/main/notebooks/02_custom_dataset_finetuning.ipynb).
- **Export.** If you created a boxes-only ONNX graph with 1.0.0, export it again from the same checkpoint to include score refinement. [Export guide](https://github.com/Solenvo/sparrow/blob/main/DEPLOYMENT.md).
- **Video.** Install `python -m pip install -U "sparrow-vision[youtube]"` to [track a public video](https://github.com/Solenvo/sparrow/blob/main/DEPLOYMENT.md#video-links).

## 1. Official Model Lineup (`COCO val2017`)

All headline accuracy metrics below are **single-pass `640x640` square letterbox** validation results on `COCO val2017` (`5,000` images, `80` classes, `instances_val2017.json` `SHA-256: e8c7f7908f1d7278341fae127d0da654f102f11bd7b21d8aeefa635b8c810b6f`) evaluated at native image resolution (`conf=0.001`, `max_det=100`) using official 101-point `pycocotools.COCOeval` via `Sparrow(preset).val(data="data/coco-full/dataset.yaml", protocol="coco")`:

| Preset | Weights File & `SHA-256` (prefix) | Deployed Params | Size | Training Lineage | `Box AP50:95` | `Mask AP50:95` | License |
| :--- | :--- | :---: | :---: | :--- | :---: | :---: | :---: |
| **`sparrow`** *(Default)* | `sparrow.pt` (`81e9e1a4...`) | **`2,717,004` (`2.72M`)** | `12.1 MiB` | `COCO train2017` (`140+20` ep) + `Apache-2.0` `Sparrow-Large` KD | **`40.37%`** *(`v5` default)*<br>**`40.25%`** *(`v4` frozen)* | **`34.86%`** | `Apache-2.0` |
| **`sparrow-l`** *(Large)* | `sparrow-l.pt` (`03d7417c...`) | **`13,674,092` (`13.67M`)** | `56.4 MiB` | **100% Pure Scratch** (`COCO train2017`, `0` teachers) | **`45.92%`** *(`v4`)* | **`39.82%`** | `Apache-2.0` |
| **`sparrow-scratch`** | `sparrow-scratch.pt` (`91774e71...`) | **`2,789,372` (`2.79M`)** | `12.1 MiB` | **100% Pure Scratch** (`COCO train2017`, `0` teachers) | **`38.32%`** *(`v4`)* | **`32.73%`** *(34.34% 4v)* | `Apache-2.0` |

### Inference Path, Decoder & Backend Attribution

On an RTX 4090, Sparrow took **0.550 to 0.645 ms** per image for GPU inference with up to 32 masks at 160 × 160. In a separate COCO val2017 evaluation with full-resolution masks, Stream64 scored **34.35 mask AP / 39.63 box AP** and Exact512 scored **34.86 / 40.37**. [Timing protocol and all three CUDA configurations](https://github.com/Solenvo/sparrow/blob/main/runs/README.md#nvidia-geforce-rtx-4090)

Accuracy is **not** identical across all execution backends because real-time deployment graphs cap pre-NMS candidate budgets and ROI mask resolution for latency:
- **Reference `pytorch-v5` & Frozen `pytorch-v4` Evaluators (`Sparrow(model).val(...)` on CPU & CUDA)**: `Scorer-v4` evaluates `1,000` multi-label candidates pre-NMS with `s^4 * IoU^4` cluster box voting, `s^6` mask-coefficient voting, native-resolution `tau=0.47` mask decoding, and expected-Jaccard `maskness` calibration (`40.24% - 40.25%` Box AP / `34.86%` Mask AP; certified in [`runs/sparrow-next-s2-max-ceiling-apache/turbo_v6_coco_val2017_cert.json`](runs/sparrow-next-s2-max-ceiling-apache/turbo_v6_coco_val2017_cert.json)). Default `Scorer-v5` preserves `v4` intact and blends (`0.5 / 0.5` in logit space) a class-agnostic 11-feature post-NMS box-quality logistic calibrator (`34` float constants, `~0.03 ms` per image, `0` model weight bytes, `0` mask or box-coordinate modification) fitted strictly on `640` `COCO train2017` images (`60,732` proposals, `0` `val2017` images), reaching **`40.37%` Box AP / `34.86%` Mask AP** (`+0.123` Box AP over `v4`, paired `95%` interval `+0.07` to `+0.17`).
- **Real-Time `cuda-turbo` E2E Visualization Path (`0.56 ms` warmed GPU graph on RTX PRO 6000)**: Uses `conf=0.25` and decodes at most `32` masks at `160x160` prototype resolution for high-FPS streaming, rather than `conf=0.001` `100`-detection native-resolution `COCOeval`.
- **Export & CPU Runtime Tiers (`onnxruntime`, `openvino`, `tensorrt`, `cpu-avx2`)**: Default `model.export(format="onnx")` (`Peak-3x3` asymmetric `(384, 160, 64)` Vernier / `256` Solver / `max_det=640` candidates, plus independent box/mask ranking and the `train2017` box calibrator in validation) scores **`39.98%` Box AP / `34.40%` Mask AP** pre-calibrator on full `COCO val2017` CPU FP32 and **`40.12%` Box AP / `34.53%` Mask AP** on the wide single-pass export (`vernier_per_level=(640, 256, 96), solver_top_k=384`) with the `train2017` box calibrator; **`41.04%` Box / `35.65%` Mask AP** when exported as a self-contained 2-view horizontal-flip graph via `model.export(format="onnx", tta=True)`; and **`39.45%` Box / `34.20%` Mask AP** on the native C++17 `cpu-avx2` SpinPool engine (`+1.19` Box / `+1.04` Mask AP over pre-Vernier voting, running at `34.1 ms` 4-core / `24.3 ms` 8-core `p50` at `conf=0.25`). Always benchmark a specific runtime's exact accuracy via `Sparrow(model, backend="<tier>").val(..., scorer="runtime")`.

### Dense and Refined exports

**Refined 640 is the standard ONNX model.** Dense 640 uses the same checkpoint and image resolution. It scores all 8,400 grid locations without the Vernier edge updates and mask coefficient solver. Apps filter those predictions and render any requested masks. The two paths also select candidates differently.

We scored all 5,000 COCO val2017 photos through the same Sparrow 1.1.0 runtime evaluator. Each cell gives box AP followed by mask AP, averaged over IoU 0.50 to 0.95. The small, medium and large columns use COCO area ranges. This test ran on a CPU with ONNX Runtime 1.31.1, OpenCV 4.13 and pycocotools 2.0.11, with one FP32 view, confidence floor 0.001, NMS IoU 0.65 and at most 100 results per photo.

| Export | Overall | Small | Medium | Large | SHA-256 prefix |
| --- | ---: | ---: | ---: | ---: | --- |
| Dense 416 · Android ZIP 1.1.0 | 28.80 / 24.72 | 8.86 / 6.20 | 30.86 / 25.51 | 47.95 / 44.11 | `763ac0c2839a` |
| Dense 416 · corrected | 29.00 / 25.85 | 8.99 / 6.28 | 30.80 / 26.43 | 48.35 / 46.48 | `cf4ee06b0c45` |
| Dense 640 · 1.1.0 | 33.67 / 27.82 | 15.82 / 11.39 | 36.95 / 31.09 | 48.96 / 43.42 | `dd6734429fd7` |
| Dense 640 · corrected | 33.86 / 28.62 | 15.83 / 11.51 | 36.90 / 32.15 | 49.49 / 44.83 | `f3d6e88188e2` |
| Refined 640 · 1.1.0 | 40.11 / 34.53 | 20.94 / 14.28 | 43.33 / 36.11 | 56.67 / 53.39 | `489ed587c9ad` |

A second run of the same Refined 640 file with ONNX Runtime 1.32.0 and OpenCV 5.1.0 gave 40.11 box AP and 34.54 mask AP. The comparison above keeps the runtime versions fixed across all five rows.

The [1.1.0 files](https://github.com/Solenvo/sparrow/releases/tag/v1.1.0) use the original exporter. An extra factor of two in Dense changed the box geometry fed to the prediction head. The corrected rows use fresh exports from this checkout with the same weights. Re-export existing Dense ONNX or Core ML packages to pick up the fix. The phone timings elsewhere refer to the earlier packages.

Export from this checkout. To reproduce the comparison, evaluate the graphs in a separate environment with `sparrow-vision[coco,export]==1.1.0` and the versions above. Run the evaluator outside the checkout so it imports the packaged SDK. Substitute the path to your COCO dataset YAML.

```sh
sparrow export --model sparrow --format onnx-npu --imgsz 640 --output sparrow-dense.onnx
sparrow export --model sparrow --format onnx-npu --imgsz 416 --output Sparrow416.onnx
```

```sh
sparrow val --model sparrow-dense.onnx --data dataset.yaml --device cpu --imgsz 640 \
  --scorer runtime --protocol coco --conf 0.001 --iou 0.65 --max-det 100
```

Use `--imgsz 416` for the 416 export. The versioned Refined result uses the 1.1.0 runtime's separate mask ranking and calibrated box scores. The earlier 39.98 / 34.40 result used the pre-calibration setup. The wide graph has its own candidate budget.

### Baseline & Validation Selection Context
- **Matched `COCO val2017` CPU FP32 Comparison (`640x640`, `conf=0.001`, `max_det=100`)**:

  | Model and inference path | Box AP | Mask AP | Settings & Checksum |
  | :--- | :---: | :---: | :--- |
  | **`Sparrow`, PyTorch `v5` default** | **`40.37%`** | **`34.86%`** | `sparrow val --model sparrow --device cpu --data data/coco-full/dataset.yaml --protocol coco` (`81e9e1a4...`) |
  | **`Sparrow`, PyTorch `v4` frozen reference** | **`40.25%`** | **`34.86%`** | `sparrow val --model sparrow --device cpu --scorer v4 --data data/coco-full/dataset.yaml --protocol coco` |
  | **`Sparrow`, single-pass ONNX export** | `40.11%` | `34.53%` | Refined 640 · 1.1.0 runtime · [Graph comparison](#dense-and-refined-exports) |
  | **`Sparrow`, native C++17 `cpu-avx2`** | `39.45%` | `34.20%` | `sparrow val --model sparrow --device cpu --backend cpu-avx2 --scorer runtime` (`34.1 ms` 4c / `24.3 ms` 8c `p50`) |
  | **`Sparrow`, 2-view flip ONNX export (`tta=True`)** | **`41.04%`** | **`35.65%`** | `sparrow export --model sparrow --format onnx --tta` (`sparrow_tta.onnx`, `258.6 ms` 4-core CPU `p50` at `conf=0.25`) |
  | **`YOLO26n-seg`, native NMS-enabled** | **`40.36%`** *(`40.6%` pub.)* | `34.32%` *(`34.4%` pub.)* | `Ultralytics 8.4.51` (`yolo26n-seg.pt` `361fbfab...`), `imgsz=640, rect=False, conf=0.001, iou=0.7, max_det=100, end2end=False, save_json=True` |
  | **`YOLO26n-seg`, native NMS-free** | `39.43%` *(`39.6%` pub.)* | `33.65%` *(`33.9%` pub.)* | `Ultralytics 8.4.51` (`yolo26n-seg.pt` `361fbfab...`), `imgsz=640, rect=False, conf=0.001, iou=0.7, max_det=100, end2end=True, save_json=True` |

  Sparrow v5 leads the NMS-free head by 0.94 box AP and 1.21 mask AP. Against the NMS-enabled head, it gains 0.54 mask AP and effectively ties on boxes (paired 95% interval for the difference, −0.48 to +0.51). Single-pass ONNX gains 0.08 to 0.21 mask AP over that head. The native CPU path scores 34.20 mask AP, 0.12 points below it. The optional two-view ONNX export uses about twice the inference work.
- **Validation Selection**: All `COCO` numbers are `val2017` results (`test-dev2017` was not used). For `sparrow.pt`, `24` candidate checkpoints (`s1_final` plus Stage-2 EMA, Slow-EMA, and tail-SWA snapshots) were evaluated on `val2017` ([`official_sparrow_s2_apache_champion.selection.json`](runs/sparrow-next-s2-max-ceiling-apache/official_sparrow_s2_apache_champion.selection.json)), spanning `40.06% - 40.27%` Box AP and `34.74% - 34.86%` Mask AP (`40.19% - 40.27%` Box / `34.79% - 34.86%` Mask across the 23 Stage-2 candidates).

---

### Python runtime on NVIDIA GPUs

On the same 5,000 validation images, the 1.2.1 wheel scored 40.35 box AP and 34.85 mask AP using `cuda-triton-graph` in FP16. Use `scorer="runtime"` to measure a deployment. See [runtime accuracy and complete prediction times](runs/README.md#python-predictions) for the other checkpoints and the timing method.

## 2. Architecture Summary

The compact model uses a multiscale backbone, a feature pyramid and two refinement stages. [Inspect three examples from the released checkpoint](https://sparrow.solenvo.com/docs/architecture/).

1. **Backbone.** The 5 × 5 depthwise blocks combine a main kernel with a scaled 3 × 3 kernel. Stride-one blocks also learn an identity scale. Deployment folds batch normalization into the kernel and bias. The three public presets disable the optional strip and dilated branches.
2. **Shared maps.** The compact model packs each 2 × 2 neighborhood of the projected C2 features into channels on the P3 grid. Multi-scale features and coordinate terms produce 32 shared mask maps.
3. **Box refinement.** Two passes of `VernierBoxAlign` estimate continuous shifts for all four edges using the shared maps and geometry features.
4. **Mask refinement.** `BoxProtoSolver` compares a 5 × 5 interior grid with 24 surrounding points and updates each instance’s coefficients.

---

## 3. Provenance, Checksum Verification & Safe Loading

- **Codebase & Weights License**: 100% original implementation and weights under `Apache-2.0` ([LICENSE](LICENSE), [NOTICE](NOTICE)), with zero AGPL-3.0 dependencies or teachers.
- **Safe Checkpoint Loading**: All official `.pt` weights load with PyTorch's restricted `weights_only=True` unpickler on `PyTorch >= 2.6.0` (`GHSA-53q9-r3pm-6pq6` floor enforced at package and runtime levels; `.safetensors` exports require zero pickle) and are `SHA-256` verified on download and local preset resolution (`verify_hash=True`, `allow_unsafe_pickle=False` by default).
- **Complete Distillation Lineage**:
  - `sparrow-l.pt` (`13.67M`) and `sparrow-scratch.pt` (`2.79M`) were trained **100% from random initialization** on unmodified human `COCO train2017` (`118,287` images, `0` external or internal teachers).
  - Shipped `sparrow.pt` (`2.72M`) trained for `140 + 20` epochs on human `COCO train2017`, distilling from our Cycle-5 `16.39M` `Apache-2.0` `Sparrow-Next-Large` teacher published as release asset `sparrow-l1-historical.pt` in [`weights/SHA256SUMS.txt`](weights/SHA256SUMS.txt) (`SHA-256: d258d35b177f94191460052c50243fc5be6b528f0943bebb3fff2bc94629ea8f`, `44.52%` Box / `38.69%` Mask AP, selection record at [`official_sparrow_large_apache_champion.selection.json`](runs/sparrow-next-cycle5-family-apache/official_sparrow_large_apache_champion.selection.json); trained via Net2Net widening from an earlier `Apache-2.0` `Sparrow-Next` small checkpoint across `36` epochs on a first-party `Apache-2.0`-enriched `COCO train2017` manifest plus `8` human-annotation settlement epochs, with intermediate bootstrap artifacts superseded for clean from-scratch training by `sparrow-l.pt`). [`reproduce/reproduce_sparrow_distilled.sh`](reproduce/reproduce_sparrow_distilled.sh) supports both `sparrow-l1-historical` and the standalone pure-scratch `13.67M` `weights/sparrow-l.pt` teacher.

---

## 4. Intended Uses & Limitations

### Intended Uses
- Commercial and open-source object detection and instance segmentation across cloud GPUs, edge workstations, laptops, and multi-core CPUs.
- Custom domain fine-tuning (`task="detect"` and `task="segment"`) on aerial, industrial inspection, medical imaging, robotics, agriculture, and retail datasets.
- Dataset bootstrapping via `Sparrow("sparrow-l").autolabel(...)` followed by compact `sparrow` (`2.72M`) student training.

### Limitations & Recommendations
- **Extreme Wide-Angle / Tiny Horizon Targets**: On ultra-wide `16:9` / `21:9` panoramic scenes (`>= 1600 px` wide) where distant objects occupy `< 8 px`, single-pass `640x640` letterboxing downsamples fine horizon detail. Pass `mode="foveated"` (panoramic tiling) or `mode="multiscale"` (offline evaluation) for higher small-object recall.
- **Scale Trade-Offs Under Multi-Scale TTA**: On datasets dominated by large objects (such as Pascal VOC), `mode="multiscale"` can raise loose `AP50` (`87.88% -> 89.96%`) while slightly softening strict `AP50:95` (`67.66% -> 66.39%`) due to multi-view WBF box averaging; prefer `mode="standard"` when strict high-IoU localization on large targets is primary.
- **Domain Shift**: Pretrained `COCO-80` weights cover 80 everyday object categories; specialized industrial, microscopy, or clinical domains should fine-tune via `model.train(data=..., epochs=30)`.

---

## 5. Citation

```bibtex
@software{sparrow_vision_2026,
  title   = {Sparrow: Fast, Compact Apache-2.0 Object Detection and Instance Segmentation},
  author  = {Sparrow Vision Contributors},
  year    = {2026},
  license = {Apache-2.0},
  url     = {https://github.com/Solenvo/sparrow}
}
```

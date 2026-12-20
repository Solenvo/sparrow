# Training Sparrow on Your Own Data (Bounding Boxes, Instance Masks & Auto-Labeling)

[Documentation](https://sparrow.solenvo.com/docs/) · [Dataset guide](https://sparrow.solenvo.com/docs/datasets/) · [Fine-tuning](https://sparrow.solenvo.com/docs/training/)

The [training notebook](https://colab.research.google.com/github/Solenvo/sparrow/blob/main/notebooks/02_custom_dataset_finetuning.ipynb) includes a small example dataset. To retrain the released models on COCO, follow the [full training recipes](reproduce/README.md).

Sparrow natively trains **both** bounding-box detectors (`task="detect"`) and pixel-accurate instance segmenters (`task="segment"`), automatically transferring `99.6%` of weights from `sparrow` (`2.72M`), `sparrow-l` (`13.67M`), or `sparrow-scratch` (`2.79M`) to any custom class count (`1` to `1,000+` classes).

---

## 1. Supported dataset formats

Point `data=` directly at any of the following layouts, with no conversion scripts required:

1. **Ultralytics YOLO (`data.yaml` + `labels/*.txt`)**:
   - **Bounding boxes (`task="detect"`)**: `class_id cx cy w h` (normalized `0..1`).
   - **Instance masks (`task="segment"`)**: `class_id x1 y1 x2 y2 x3 y3 ...` (normalized polygon vertices `0..1`).
2. **COCO JSON (Standard or Roboflow Exports)**:
   - Either `annotations/instances_train.json` + `annotations/instances_val.json` or Roboflow's `train/_annotations.coco.json` + `valid/_annotations.coco.json` (boxes only -> `detect`; polygons/RLE present -> `segment`).
3. **LabelMe / AnyLabeling (`images/*.jpg` + `images/*.json`)**:
   - Per-image `.json` files with `"shapes"` (`"shape_type": "polygon"` trains masks + boxes; `"rectangle"` trains boxes).
4. **Pascal VOC (`images/*.jpg` + `annotations/*.xml`)**:
   - `<object><name>...</name><bndbox>...</bndbox></object>`, with optional class whitelist filtering (`classes="D00,D10,D20,D40"`).

### Multiple folders and read-only datasets

A YOLO split can combine directories and text files listing image paths. Paths in a text file are relative to that file. Within a split, Sparrow counts the same path once and keeps distinct photos with the same filename.

```yaml
path: /data/warehouse
train: [north/images, south/images, extras.txt]
val: validation/images
names: [pallet, crate]
```

If the dataset is read-only, Sparrow saves converted annotations in your user cache. On shared machines, set `SPARROW_CACHE_DIR` to a writable folder before training. This setting also controls downloaded weights. The training option `cache=False` turns off image caching in RAM.

### Photos with rotation metadata

For YOLO, draw labels on the photo as displayed. If your annotation tool used the original stored pixels, set `exif_transpose: false` in the YOLO YAML. For COCO, Sparrow follows the dimensions declared in the annotations. A square image or a 180° rotation can be ambiguous, so use stored pixel coordinates in those cases. The splitter saves EXIF-oriented photos as lossless PNGs for YOLO so that other readers see the same pixels as the labels.

---

## 2. Step-by-Step Workflows

### Workflow A: Zero-Shot Auto-Labeling Raw Unlabeled Photos (`sparrow autolabel`)
Only have a folder of raw unlabeled `.jpg`/`.png` images? Use **`sparrow-l`** (`13.67M`, `100% Apache-2.0`) to auto-label boxes and instance polygons into a stratified `train/val/test` dataset, then distill into **`sparrow`** (`2.72M`) for `0.56 ms` edge deployment:

```bash
# Auto-label raw photos into a stratified 80/10/10 YOLO dataset (optionally filtering classes)
sparrow autolabel model=sparrow-l source=raw_photos/ output=my_dataset/ classes=person,car,truck conf=0.35

# Train compact 2.72M `sparrow` immediately on the generated dataset.yaml
sparrow train model=sparrow data=my_dataset/splits/dataset.yaml epochs=30 batch=16
```

### Workflow B: Split & Audit Existing Unsplit Annotations
If your annotations are in a single folder without `train/val/test` splits yet:

```bash
# Creates deterministic 80/10/10 splits preserving rare-class & empty-image priors
# (--format coco is zero-copy JSON; --format yolo or --format both also emits Ultralytics images/ + labels/*.txt)
sparrow data split source=my_raw_dataset/ ratios=80,10,10 seed=2026

# Inspect class counts, empty-frame %, tiny-object <8px %, and panoramic aspect ratios
sparrow data audit data=my_raw_dataset/sparrow_splits/dataset.yaml
```

### Workflow C · Fine-tuning on a custom dataset

The `sparrow` checkpoint already contains knowledge learned from a larger model. Ordinary fine-tuning runs the student alone. To run a teacher alongside it during detection training, set `teacher=sparrow-l`.

With `cache="auto"`, Sparrow caches image data up to a 1.5 GB budget on datasets of up to 6,000 images. Use `cache="ram"` for a larger budget or `cache=False` to read images from disk. With `workers=0`, Sparrow can reuse decoded images within that budget and still applies fresh augmentation each epoch. On CUDA it also prepares the next batch during training. Multiple workers already prefetch batches.

```bash
# Bounding-box detection (Sharp TAL-BCE + DenoiseFunnel + 1x5/5x1 strip RepDW scaffolds)
sparrow train model=sparrow data=dataset.yaml task=detect epochs=30 batch=16

# Optional distillation during detection training
sparrow train model=sparrow teacher=sparrow-l data=dataset.yaml task=detect epochs=30 batch=16

# Instance segmentation (supervises both 160x160 boundary-aware instance masks AND sub-pixel boxes)
sparrow train model=sparrow data=seg_dataset.yaml task=segment epochs=40 batch=16
```

Or in 4 lines of Python:

```python
from sparrow import Sparrow

model = Sparrow("sparrow")                                   # or "sparrow-l" / "sparrow-scratch"
model.train(data="dataset.yaml", epochs=30, batch=16)        # auto-reloads best.pt when done!
metrics = model.val(data="dataset.yaml", split="test", protocol="all")
model.export(format="onnx", half=True)
```

---

## Training progress and checkpoints

The terminal shows throughput, time remaining and loss. Validation adds box AP. For mask AP, install the COCO extra with `pip install -U "sparrow-vision[coco]"`. Use `--val-every 1` for a score after every epoch.

Open **`runs/train/exp/results.html`** in a browser during training. It refreshes automatically. Pick any epoch to see its loss and validation scores together. With no validation split, the second curve shows the learning rate. Everything runs locally. A fresh run keeps the previous directory intact and picks `exp2`, `exp3` and so on.

| File in the run directory | Use it for |
| :--- | :--- |
| `weights/best.pt` | Predict or start a new fine-tune from the best validation epoch. |
| `weights/last.pt` | Use the latest completed epoch. This is the default when there is no validation split. |
| `weights/last_state.pt` | Continue training with the optimizer, live and averaged weights, random state and history. |
| `weights/deployed.pt` | Run inference with the fused model saved at the end of training. |
| `results.csv` · `progress.json` · `summary.json` | Plot epoch metrics, monitor the current step or read the final summary. |

**To continue after Ctrl+C**, use the same dataset and run directory. Sparrow repeats the unfinished epoch. `--epochs` sets the total, so a run stopped after epoch 12 will do 18 more to reach 30.

```bash
sparrow train --data dataset.yaml --output runs/train/exp --resume --epochs 30
```

In Python, pass `resume=True` with the original `output_dir`, or point directly to the saved state.

```python
summary = model.train(data="dataset.yaml", resume="runs/train/exp/weights/last_state.pt", epochs=30)
print(summary["report"])
```

Keep the original `weights` folder together so Sparrow can reload the previous best epoch. If you trained with a teacher, pass the same `teacher` again. Teacher distillation and multiscale training apply to detection only.

For runs started with Sparrow 1.0.0, repeat the original training arguments when resuming. Keep `summary.json` alongside the `weights` directory to recover the best mask scores from a completed run.

---

## 4. Cross-Domain Benchmark Protocol & Baseline Reproduction

All cross-domain results in [`runs/cross_domain_benchmarks.json`](runs/cross_domain_benchmarks.json) use deterministic `sparrow data split --ratios 80,10,10 --seed 2026 --format both` splits (or official benchmark splits on `Pascal VOC`: `VOC2007 trainval + VOC2012 trainval` = `16,551` images with `1,000` held out for validation selection -> `15,551` train / `1,000` val / `4,952` official `VOC2007 test`), matched epoch budgets, validation-only checkpoint selection (`best.pt`), and identical 101-point `pycocotools.COCOeval` test evaluation (`conf=0.001`, native image resolution).

> **Split manifest provenance & YOLO polygon representational limits:**
> - The `2026-11-21` cross-domain benchmark sweeps in [`runs/cross_domain_benchmarks.json`](runs/cross_domain_benchmarks.json) ran inside ephemeral Colab `/content/bench_runs/` sessions whose split manifests and raw prediction files were not archived, so those tables are reported historical runs rather than independently re-scored artifacts.
> - `sparrow data split` requires an empty `--output` directory outside all source image/annotation directories (or a directory previously created by `sparrow data split`, verified via `.sparrow_split_manifest.json` before removing prior split artifacts, including across `--seed` or `--format` changes).
> - `annotations/{train,val,test}.json` (`dataset.yaml`) preserves the original COCO RLE and multi-polygon masks verbatim (`1.000` IoU). Because YOLO `.txt` segmentation labels store a single closed polygon per instance, `dataset_yolo.yaml` connects disconnected mask components and interior holes via zero-width retract bridges (`1.000` IoU under `pycocotools` scanline decoding, whereas `cv2.fillPoly` rasterizers draw a 1-pixel bridge stroke along connecting slits). Always score external `predictions.json` files against the unmodified `annotations/test.json` ground truth using `sparrow data score-coco` below (which maps Ultralytics' `file_name` and `1`-based custom `category_id`s `1..N` to canonical COCO IDs and reports any unmapped records):

```bash
# 1. Deterministic split generation for both Sparrow (dataset.yaml) and Ultralytics (dataset_yolo.yaml)
sparrow data split --source <raw_dataset_dir> --output <split_dir> --ratios 80,10,10 --seed 2026 --format both

# 2. Sparrow fine-tuning & held-out test evaluation (example: Kvasir-SEG, 35 epochs, batch=16)
sparrow train --model sparrow --data <split_dir>/dataset.yaml --epochs 35 --batch 16 --imgsz 640 --seed 42
sparrow val --model runs/train/exp/weights/best.pt --data <split_dir>/dataset.yaml --split test --protocol coco --scorer v4

# 3. Matched Ultralytics baseline training & COCO JSON export (pass dataset_yolo.yaml!)
yolo segment train model=yolo11n-seg.pt data=<split_dir>/dataset_yolo.yaml epochs=35 batch=16 imgsz=640 seed=42
yolo segment train model=yolo26n-seg.pt data=<split_dir>/dataset_yolo.yaml epochs=35 batch=16 imgsz=640 seed=42
yolo segment val model=runs/segment/train/weights/best.pt data=<split_dir>/dataset_yolo.yaml split=test conf=0.001 save_json=True

# 4. Score Ultralytics' exported predictions.json against the original annotations/test.json masks
#    (maps file_name / stem image_ids and Ultralytics' custom 1-based category_ids to COCO IDs)
sparrow data score-coco \
  --gt <split_dir>/annotations/test.json \
  --preds runs/segment/val/predictions.json \
  --pred-yaml <split_dir>/dataset_yolo.yaml \
  --yolo-json \
  --category-indexing 1-based
```

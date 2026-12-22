# Train Sparrow on your own images

[Documentation](https://sparrow.solenvo.com/docs/) · [Dataset guide](https://sparrow.solenvo.com/docs/datasets/) · [Fine-tuning](https://sparrow.solenvo.com/docs/training/)

## Try a first run

Install Sparrow with Python 3.10 or later, then open the training page on your computer.

```sh
python -m pip install -U sparrow-vision
sparrow learn
```

1. Select **Raccoons** and click **Start training**. The first run may download the [raccoon dataset](https://github.com/datitran/raccoon_dataset) and Sparrow weights. The model learns from 25 photos and checks ten other photos after each round. The original test set stays separate.
2. Select a thumbnail and drag the slider. Compare **Before**, **Best** and **Last** on the same photo. **Show labels** reveals the annotated boxes. A prediction counts once if it has the right class, scores at least 25% and overlaps a label at IoU 0.50 or higher.
3. Try a new photo and save `best.pt`. Sparrow selects a round using validation AP across multiple overlap thresholds. A good score on ten photos is only a first check. Use a separate test set for a result you plan to report.

**Your photos** lets you name one class and draw boxes. Use different scenes for training and checking. Mark a photo empty only when the object is absent. On a small set you can repeat training photos with variations.

The page uses 192 px inputs, up to 100 photos and a 64 MB upload limit. Photos and training stay local. Save the model and dataset before starting over or stopping the server. The downloaded ZIP contains resized JPEG copies and box labels. For a larger run, extract it and use the command below or open the [training notebook](notebooks/02_custom_dataset_finetuning.ipynb) and set `dataset_yaml` to the extracted `data.yaml` path. In Colab, upload only data you want to share with that runtime.

### Bring your own labels

Already labeled your photos? In `sparrow learn`, select **YOLO dataset → Choose a ZIP**. Keep the ZIP intact. For a first box dataset, use any of these exports.

| Where you labeled | What to export |
|---|---|
| [PreAnnotate](https://www.preannotate.com/app), our browser editor | Draw or correct boxes and mark the photos reviewed. Choose **Export → Train with Sparrow**. This creates a new training and validation split. Check that related scenes stay together. |
| [Roboflow](https://docs.roboflow.com/datasets/versions/dataset-versions/exporting-data) | Create a dataset version with training and validation images. Choose **Export**, select [YOLOv8 PyTorch TXT](https://roboflow.com/formats/yolov8-pytorch-txt) for object detection and download the ZIP. Keep the `valid` folder as it is. |
| [CVAT](https://docs.cvat.ai/docs/dataset_management/formats/format-yolo-ultralytics/) | Give your project separate `train` and `val` subsets. Export the project as **Ultralytics YOLO Detection** with images included. Keep `images/train` and `labels/train` as they are. |

Include one `data.yaml` with class names and a matching `.txt` file for each image. An empty file means you checked the photo and found no objects. The page reads the split folders in either order, accepts `val`, `valid` or `validation` and leaves `test` out. Use the [terminal](#train-from-the-terminal) for masks, larger datasets or custom split lists.

### Label more photos with your model

1. After training, choose **Label more photos with this model**. Try 12 more raccoon photos or choose a fresh batch of your own. Sparrow uses the best round locally and downloads `sparrow-review.zip` with resized photos and editable suggestions. Keep the training session open.
2. In [PreAnnotate](https://www.preannotate.com/app), choose **Import**, select the ZIP, then **Check files → Confirm import**. Review the boxes and draw anything Sparrow missed. Check photos without suggestions too. Choose **Mark reviewed** on each finished photo.
3. Choose **Export → Project backup**. This keeps your review decisions. In the original Sparrow session, choose **Open project backup** and check the counts. Only reviewed photos from this session can join the training set. The original check photos stay separate.
4. Save the original model and dataset. Choose **Use expanded dataset** and then **Start training** to train again from the same starting weights. The page shows the previous best result beside the new scores on the same check photos. Compare both the objects found and the extra boxes.

Opening the editor sends it no photos or model weights. You choose the files to import. Keep the ZIPs private if they contain personal photos.

## Train from the terminal

Run these commands from the dataset folder. A dry run checks the splits, task and settings without loading initial weights or creating a run folder. The importer may cache converted annotations. The deep check also compares photos between splits.

```sh
sparrow train --data data.yaml --dry-run --audit deep
sparrow train --data data.yaml --output runs/parts --epochs 30 --imgsz 640 --batch 16
```

For automation, add `--jsonl` to the training command. Standard output contains a `start` record with the device, image counts and output path, an `epoch` record after each saved round, then a `complete` record with the best checkpoint and manifest. A dry run emits one `plan` record. Keep the process exit code when piping output. Use `--previews 0` to omit photos from the label report or `--audit off` to skip that report.

Interrupt with Ctrl+C and run `sparrow train --data data.yaml --resume runs/parts/weights/last_state.pt` to continue from the last completed epoch. To start a new run from the weights instead, pass `--model runs/parts/weights/best.pt`.

Use `--task detect` for boxes or `--task segment` when every object has a mask. For COCO evaluation and export, run `python -m pip install -U "sparrow-vision[coco,video,export]"`. To reproduce the released COCO models, see the [full training recipes](reproduce/README.md).

Keep related images together. For a camera trap, split by camera or location. For inspection, keep photos of the same part in one split. If the camera often sees no objects, include checked empty images too. Train on one set, choose your checkpoint and confidence on validation, and save a separate test set for the final measurement.

[Check the labels](#review-labels-and-photos) · [Inspect mistakes](#inspect-mistakes) · [Resume a run](#training-progress-and-checkpoints) · [Reproduce a 25-photo example](reproduce/field.md#review-a-detector-trained-on-25-photos)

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

### Workflow A · Start with unlabeled photos

For objects the pretrained model recognizes, use `sparrow-l` to draft annotations. The released weights know 80 COCO classes. For a new category, such as a surface defect, label a first batch by hand. Correct missing objects and wrong labels before training. Use independently checked labels for validation and test.

```bash
# Auto-label raw photos into a stratified 80/10/10 YOLO dataset (optionally filtering classes)
sparrow autolabel model=sparrow-l source=raw_photos/ output=my_dataset/ classes=person,car,truck conf=0.35

# After checking the annotations and the split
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

### Review labels and photos

Before spending time on a run, check that the boxes line up and that validation photos don’t repeat the training data.

```bash
sparrow data audit --data dataset.yaml --splits train,val --imgsz 640 --deep --output labels.html
```

Open `labels.html` locally. Filter the examples, hide the labels or select a photo to enlarge it. Identical pixels are reported separately from visual matches. A thumbnail comparison can miss crops or flag two different frames of the same scene. Review those pairs before changing a split.

Without `--splits`, the standalone audit checks every listed split. Use that option when checking for leaks across the full dataset before an experiment. Omit `--deep` to skip pixel comparisons. A tiny box has a side shorter than 8 pixels and an area below 144 square pixels after resizing to the chosen input size.

Training starts with a quick review of the training labels. Open **Dataset review** in `results.html` or go directly to `dataset.html` in the run folder. The report includes up to six labeled examples. It lists YOLO boxes clipped during import, rows skipped due to their shape or size, and missing label files. A missing file can mean either a background photo or an unfinished annotation. Sparrow leaves the original files and the split assignments alone.

| What you want | Training option |
|---|---|
| Compare train and validation photos before the first epoch | `--audit deep` |
| Keep photos out of the report | `--previews 0` |
| Skip the startup review | `--audit off` |
| Keep the report and silence the terminal | `--quiet` |

In Python, use `model.train(data="dataset.yaml", audit="deep", previews=4)`. Reports with previews contain copies of the displayed photos. Use `previews=0` for sensitive datasets.

### Workflow C · Fine-tuning on a custom dataset

The `sparrow` checkpoint already contains knowledge learned from a larger model. Ordinary fine-tuning runs the student alone. To run a teacher alongside it during detection training, set `teacher=sparrow-l`.

With `cache="auto"`, Sparrow caches image data up to a 1.5 GB budget on datasets of up to 6,000 images. Use `cache="ram"` for a larger budget or `cache=False` to read images from disk. With `workers=0`, Sparrow can reuse decoded images within that budget and still applies fresh augmentation each epoch. On CUDA it also prepares the next batch during training. Multiple workers already prefetch batches.

```bash
# Bounding boxes
sparrow train model=sparrow data=dataset.yaml task=detect epochs=30 batch=16

# Optional distillation during detection training
sparrow train model=sparrow teacher=sparrow-l data=dataset.yaml task=detect epochs=30 batch=16

# Boxes and instance masks
sparrow train model=sparrow data=seg_dataset.yaml task=segment epochs=40 batch=16
```

In Python, training reloads the best checkpoint. Keep the return value so your reports go into the correct run directory.

```python
from pathlib import Path
from sparrow import Sparrow

data = "dataset.yaml"
model = Sparrow("sparrow")
run = model.train(data=data, epochs=30, batch=16, imgsz=640)
folder = Path(run["report"]).parent
print(folder / "results.html")
```

## Inspect mistakes

Suppose your app can tolerate a few missed objects, but a false alarm makes someone stop work. Ask for the highest recall that reached 90% box precision on validation. Choose a target that reflects your application.

```python
settings = dict(data=data, imgsz=640, scorer="runtime", protocol="coco",
                conf=0.05, iou=0.50, max_det=60)
metrics = model.val(
    **settings, target_precision=0.90,
    review=folder / "review.html", errors=folder / "errors.jsonl",
    output=folder / "validation.json",
)
print(metrics["operating_point"]["per_class"])
```

The same check works from the terminal. Use the actual path printed by training.

```sh
sparrow val --model runs/train/exp/weights/best.pt --data dataset.yaml --scorer runtime --protocol coco --conf 0.05 --iou 0.50 --max-det 60 --target-precision 0.90 --review review.html --errors errors.jsonl --output validation.json
```

Open **review.html** offline. Lower confidence and watch how many objects come back and how many extra boxes appear. Switch between labels, predictions and the original photo. The examples are a sample. Counts cover every evaluated image, including images with no labels. The HTML never updates the model, dataset or saved metrics.

| What you see | What to check next |
|---|---|
| An object appears as you lower confidence | Count the extra boxes across the split before changing the cutoff. |
| A missed object stays missing | Check its label and size at the training resolution. Collect similar examples for training. |
| A convincing detection counts as extra | Check for an incomplete label, wrong class or second box on the same object. |
| An empty scene triggers a detection | Include more checked backgrounds that resemble the scene. |

Boxes match one label of the same class at IoU of at least 0.50, in descending score order. A second box on that label counts as extra. Same-class crowd regions can absorb unmatched detections. Mask AP is separate. The slider uses saved scores down to the evaluation floor (`conf`). Changing the slider leaves AP alone. For a benchmark with the default score floor and decoder, run `model.val(data=data, protocol="coco")` separately.

For automation, `operating_point` includes the cutoff, matched, extra and missed counts (`tp`, `fp`, `fn`), precision, recall and a per-class breakdown. Undefined rates are `None`. `errors.jsonl` contains one row per affected image at the initial cutoff, with file name, classes and `xyxy` boxes in original image pixels. Both file outputs are optional. For a headless job, pass just `review_conf` to get counts at a fixed threshold. Set `previews=0` to keep photos out of HTML. Treat file names and paths in logs as private.

### Save the cutoff and check the export

The settings above match the browser example’s square input, suppression threshold and 60-box limit. Use the exact confidence from validation. The suggested cutoff can be absent, and a precision target on validation carries no guarantee on new photos.

```python
choice = metrics["confidence"]["overall"]
if choice is None:
    raise ValueError("No cutoff met the target. Inspect the validation review before proceeding.")
cutoff = choice["conf"]
path = model.export(format="web", imgsz=640, conf=cutoff, output=folder / "model.onnx")
exported = Sparrow(path, device="cpu")
check = exported.val(**settings, review_conf=cutoff, output=folder / "export.json")
for result in (metrics, check):
    p = result["operating_point"]
    print(p["tp"], "matched,", p["fn"], "missed,", p["fp"], "extra")
```

If the counts change, inspect the exported predictions on validation. Once you have settled on the settings, run the final check **only if you have a separate test split**. The test review keeps confidence fixed.

```python
final = exported.val(**settings, split="test", review_conf=cutoff,
                     review=folder / "test.html", output=folder / "test.json")
```

Try [reviewing new photos in the browser](mobile/web/README.md#review-a-batch-of-photos) or [compare speed and accuracy on the target device](DEPLOYMENT.md#compare-deployment-settings).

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
| `run.json` | Compare settings, versions, device, starting weights and train/validation annotation digests across runs and resumes. |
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

Keep the original `weights` folder together so Sparrow can reload the previous best epoch. If you trained with a teacher, pass the same `teacher` again. Teacher distillation and multiscale training apply to detection only. Sparrow warns when the saved split records differ on resume. The digests cover annotation files. Version the image files separately if you need to reproduce a run.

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

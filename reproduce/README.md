# Train Sparrow on COCO 2017

[Train on your own images](https://sparrow.solenvo.com/docs/training/) · [Verify the release](#verify-the-release) · [Train Sparrow](#train-sparrow) · [Train from scratch](#train-from-scratch) · [Resume a run](#resume-a-run)

For a custom dataset, start with the [fine-tuning notebook](https://colab.research.google.com/github/Solenvo/sparrow/blob/main/notebooks/02_custom_dataset_finetuning.ipynb). The scripts here run the full COCO schedules, including checkpoint selection.

| Model | Starting point | Epochs | Deployed parameters | Box AP | Mask AP |
| :--- | :--- | ---: | ---: | ---: | ---: |
| [Sparrow](#train-sparrow) | Random student, published 16.39M teacher | 140 + 20 | 2,717,004 | 40.37 | 34.86 |
| [Sparrow-Scratch](#sparrow-scratch) | Random, no teacher | 160 + 12 | 2,789,372 | 38.32 | 32.73 |
| [Sparrow-L](#sparrow-l) | Random, no teacher | 76 + 52 + 12 | 13,674,092 | 45.92 | 39.82 |

These are [published validation scores](../runs/README.md) at 640 × 640. We used COCO val2017 for both checkpoint selection and evaluation. The flagship uses scorer v5. The other rows use v4. A new run can select a different checkpoint even with the same seeds.

## Set up the training environment

The full scripts use Bash, Linux x86-64, a CUDA build of PyTorch and Triton. We ran the flagship and Sparrow-L on a single 96 GB RTX PRO 6000 Blackwell. The [flagship run record](../runs/sparrow-next-s2-max-ceiling-apache/stage1_s2_birth_kd128/run.json) includes the software versions, hardware and every recorded training argument.

Use a clean Python environment with [CUDA-enabled PyTorch](https://pytorch.org/get-started/locally/) and a matching CUDA toolkit. From the repository root, install the source checkout so the trainer and SDK use the same code.

```bash
git clone https://github.com/Solenvo/sparrow.git
cd sparrow
python3 -m pip install -e ".[coco,gpu,video]"
python3 -c 'import torch, triton, pycocotools; print(torch.__version__, torch.cuda.get_device_name(0))'
```

For validation alone, a CPU and `python3 -m pip install -e ".[coco]"` are sufficient. Record `git rev-parse HEAD` and `python3 -m pip freeze` alongside your results. If you reduce the batch size to fit a smaller GPU, record that change too. It changes the number of optimizer updates per epoch.

## Prepare COCO 2017

Download the [COCO 2017 train images, validation images and train/val annotations](https://cocodataset.org/#download). Place `train2017.zip`, `val2017.zip` and `annotations_trainval2017.zip` in `data/coco/`. Allow space for both the archives and extracted images, 8 GiB of working space on the cache drive, and the checkpoints.

```bash
python3 reproduce/prepare_coco2017.py \
  --archives data/coco --cache data/coco-cache --output data/coco-full
```

The [preparation script](prepare_coco2017.py) checks ZIP checksums, the 80 categories and disjoint image IDs for 118,287 training and 5,000 validation images. Wait for `phase` to read `ready` in `data/coco-full/preparation.json`. The generated `dataset.yaml` contains absolute paths. Rerun preparation if you move the data.

## Verify the release

The SDK fetches presets on demand. For offline use, download the four checkpoints from [GitHub Releases](https://github.com/Solenvo/sparrow/releases) or [Hugging Face](https://huggingface.co/Solenvo/sparrow), put them in `weights/` and verify the [SHA-256 manifest](../weights/SHA256SUMS.txt) with `(cd weights && sha256sum --check SHA256SUMS.txt)`.

```bash
DATA=data/coco-full/dataset.yaml
sparrow val --model sparrow --data "$DATA" --device cpu --protocol coco --scorer v5
sparrow val --model sparrow --data "$DATA" --device cpu --protocol coco --scorer v4
sparrow val --model sparrow-scratch --data "$DATA" --device cpu --protocol coco --scorer v4
sparrow val --model sparrow-l --data "$DATA" --device cpu --protocol coco --scorer v4
```

The flagship scores **40.25 box / 34.86 mask AP** with v4. The v5 decoder applies a [frozen box-score calibrator](../sparrow/selection.py) fitted on 640 train2017 images. It changes the ranking to **40.37 box AP** and leaves the masks unchanged. Both commands use the same weights.

<details>
<summary>Validate from Python or use a custom DataLoader</summary>

```python
from sparrow import Sparrow

metrics = Sparrow("sparrow", device="cpu").val(
    data="data/coco-full/dataset.yaml", protocol="coco", scorer="v5"
)
print(metrics["mAP50_95"], metrics["mask_mAP50_95"], metrics["backend"])
```

For batched v4 evaluation, the lower-level evaluator returns fractions. Multiply them by 100 for AP points.

```python
import torch
from torch.utils.data import DataLoader
from sparrow.coco_eval import evaluate
from sparrow.data import CocoDataset, collate, load_data_config
from sparrow.next_model import load_next

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model, _ = load_next("sparrow", device=device)
config = load_data_config("data/coco-full/dataset.yaml")
dataset = CocoDataset(**config["val"], size=640)
loader = DataLoader(dataset, batch_size=8, collate_fn=collate)
metrics = evaluate(model.deploy().to(device), loader, device, amp=False, scorer="v4")
print(metrics["AP"] * 100, metrics["mask_AP"] * 100)
```

</details>

## Train Sparrow

Use the [distillation script](reproduce_sparrow_distilled.sh) with the original teacher. Naming it explicitly also works with older releases, which defaulted to a different teacher.

```bash
bash reproduce/reproduce_sparrow_distilled.sh data/coco-full/dataset.yaml sparrow-l1-historical
```

| Stage | Epochs | Input | Batch | Peak LR | Seed | Supervision |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| [1 · Distillation](../runs/sparrow-next-s2-max-ceiling-apache/stage1_s2_birth_kd128/run.json) | 140 | 640 | 64 | 0.0016729 | 20261118 | Single-view teacher, weight 0.60 |
| [2 · Refinement](../runs/sparrow-next-s2-max-ceiling-apache/stage2_s2_fliptta_settle12/run.json) | 20 | 640 | 64 | 0.00011 | 20261119 | Teacher with horizontal flip, weight 0.42 |

1. The student starts from random weights on human COCO train2017 annotations. Stage 1 uses AdamW with three warmup epochs, Mosaic at 0.90 and Copy-Paste at 0.25. Augmentation tapers from epoch 90. The final eight epochs disable both.
2. Stage 2 loads the best stage-one checkpoint, initializes the slow moving average from those weights and restores the distillation adapters from `last_state.pt`. Mosaic starts at 0.15 and turns off for the last 14 epochs. Only the teacher uses two views.
3. [Checkpoint selection](#how-selection-works) uses the [24 recorded candidate names](../runs/sparrow-next-s2-max-ceiling-apache/official_sparrow_s2_apache_champion.selection.json). The original winner was `best`. The new run writes `runs/reproduce_sparrow_distilled/sparrow_distilled_champion.pt`.

Evaluate the checkpoint you just trained by passing its path. Passing the preset name would evaluate the published weights again.

```bash
sparrow val --model runs/reproduce_sparrow_distilled/sparrow_distilled_champion.pt \
  --data data/coco-full/dataset.yaml --device cpu --protocol coco --scorer v4
```

### Where the historical teacher came from

The public starting point for the student is `sparrow-l1-historical.pt` (16,387,686 parameters, [44.52 box / 38.69 mask AP](../runs/sparrow-next-cycle5-family-apache/official_sparrow_large_apache_champion.selection.json)). We widened an earlier Sparrow checkpoint, trained for [36 epochs with first-party pseudo-labels](../runs/sparrow-next-cycle5-family-apache/stage_L1_large_mosaic/run.json), then ran [eight epochs on human labels](../runs/sparrow-next-cycle5-family-apache/stage_L2_large_human_settle/run.json).

The earlier initialization checkpoint and enriched annotation manifest are outside the public release. You can retrain the complete student from the published teacher. Rebuilding that teacher from its earliest inputs requires those two additional artifacts. For a teacher and student you can both train from random initialization, use [Sparrow-L](#sparrow-l) below.

## Train from scratch

Both recipes use only human annotations from COCO train2017.

### Sparrow-Scratch

```bash
bash reproduce/reproduce_sparrow_scratch.sh data/coco-full/dataset.yaml
```

The [compact recipe](reproduce_sparrow_scratch.sh) uses batch 128 at 640 throughout. Stage 1 runs 160 epochs at peak LR 0.0016 with seed 20261116. Stage 2 starts from the best checkpoint and runs 12 epochs at peak LR 0.000095 without Mosaic or Copy-Paste. The output is `runs/reproduce_sparrow_scratch/sparrow_scratch_champion.pt`.

The [original selection](../runs/sparrow-next-clean172-settle/official_sparrow_small_clean160_champion.selection.json) averaged the last two EMA snapshots (`swa_last_2_ema`). We have the selection record and [training summary](../runs/sparrow-next-clean172-settle/RELEASE_PROVENANCE_AND_LESSONS.md) for this model. The script reconstructs the second stage as a separate run with seed 20261117. The release metadata records epoch 172 and seed 20261116. The original optimizer state and full per-stage manifests are unavailable.

### Sparrow-L

```bash
bash reproduce/reproduce_sparrow_l2_hyper.sh data/coco-full/dataset.yaml
```

| Stage | Epochs | Input | Batch | Peak LR | Seed | Training details |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| [1](../runs/sparrow-l2-hyper-apache/stage1_l2_fixres512_b96/run.json) | 76 | 512 | 96 | 0.0018 | 20261122 | Orthogonal initialization, scale bias 1.25, oracle loss off |
| [2](../runs/sparrow-l2-hyper-apache/stage2_l2_horizon640_b64/run.json) | 52 | 640 | 64 | 0.00055 | 20261123 | Oracle coefficient loss 0.25, Mosaic tapers from epoch 18 |
| [3](../runs/sparrow-l2-hyper-apache/stage3_l2_fliptta_settle12/run.json) | 12 | 640 | 64 | 0.000095 | 20261124 | Oracle coefficient loss 0.25, no Mosaic or Copy-Paste |

The [large recipe](reproduce_sparrow_l2_hyper.sh) uses the [31 recorded candidate names](../runs/sparrow-l2-hyper-apache/official_sparrow_l2_apache_champion.selection.json). It writes `runs/reproduce_sparrow_l/official_sparrow_l2_apache_champion.pt`. To distill a new student from that teacher, use a separate output directory. This changes the training lineage.

```bash
bash reproduce/reproduce_sparrow_distilled.sh data/coco-full/dataset.yaml \
  runs/reproduce_sparrow_l/official_sparrow_l2_apache_champion.pt \
  runs/reproduce_sparrow_student_from_l
```

## Resume a run

Rerun the same Bash command with the same output directory. The scripts skip stages with a completed `final.pt` and resume an unfinished stage from `last_state.pt`. Keep the whole directory, including `best.pt` and `snapshots/`. Use a fresh output directory for a new experiment. Pass it as argument three for distillation or argument two for either scratch recipe.

Each stage stores its effective arguments and environment in `run.json`, live status in `progress.json` and epoch metrics in `history.jsonl`. Set `SPARROW_WORKERS` to lower the number of loader processes if needed. If training stops during the first epoch, there is no completed epoch to return to.

## How selection works

The [selector](select_swa_coco.py) evaluates individual checkpoints and weight averages on val2017 at 640 using v4. At this resolution the selection score is mask AP + 0.05 × box AP. For Sparrow and Sparrow-L, `--candidate-plan` reads only the model size and candidate names from the archived report. Every candidate gets a fresh score. Missing or identical snapshots can reduce the count. The new `.selection.json` beside the checkpoint lists the candidates, any omissions and the winner’s pycocotools audit.

For a separate deployment benchmark, use `scorer="runtime"` with the backend you plan to ship. The [validation guide](https://sparrow.solenvo.com/docs/validation/) explains how to interpret the scores.

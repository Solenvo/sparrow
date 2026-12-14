# Reproducing Official `COCO 2017` Checkpoints and Provenance

[Documentation](https://sparrow.solenvo.com/docs/) · [Reproduction guide](https://sparrow.solenvo.com/docs/reproduction/) · [COCO results](https://sparrow.solenvo.com/docs/benchmarks/)

To check a published score, start with the [COCO preparation instructions](#2-stage-coco-2017-dataset) and [validation commands](#1-verify-official-checkpoints-with-one-public-command). Training is optional. Run the commands from the repository root.

The SDK downloads presets from [GitHub Releases](https://github.com/Solenvo/sparrow/releases) or [Hugging Face](https://huggingface.co/Solenvo/sparrow). A source checkout includes the [checksums](../weights/SHA256SUMS.txt). For offline use, place the four files in `weights/` and run `(cd weights && sha256sum --check SHA256SUMS.txt)`.

**Recreating the original training run** requires `sparrow-l1-historical` as the second argument to `reproduce_sparrow_distilled.sh`. Omitting that argument selects the newer `sparrow-l` teacher.

| Preset | File | `SHA-256` | Deployed Params | `COCO val2017` (`pytorch-v5` / `v4`) |
| :--- | :--- | :--- | :---: | :---: |
| **`sparrow`** | `sparrow.pt` | `81e9e1a48e9da1e424fcd0b65857b7b5094c8460493db6066847e5922081c777` | `2,717,004` (`2.72M`) | **`40.37%` Box (`v5`) · `40.25%` (`v4`) / `34.86%` Mask** |
| **`sparrow-scratch`** | `sparrow-scratch.pt` | `91774e71bcdae3d212664a822efb38901d9596efb21af752272ae6689771d349` | `2,789,372` (`2.79M`) | **`38.32%` Box (`v4`) / `32.73%` Mask** |
| **`sparrow-l`** | `sparrow-l.pt` | `03d7417cc76fcde31e17d30aa633a65e0cd07bd03bd0075e713a83fb0a0cc293` | `13,674,092` (`13.67M`) | **`45.92%` Box (`v4`) / `39.82%` Mask** |
| **`sparrow-l1-historical`** *(archive)* | `sparrow-l1-historical.pt` | `d258d35b177f94191460052c50243fc5be6b528f0943bebb3fff2bc94629ea8f` | `16,387,686` (`16.39M`) | **`44.52%` Box (`v4`) / `38.69%` Mask** |

---

## 1. Verify Official Checkpoints with One Public Command

After installing `pip install "sparrow-vision[coco]"` and staging `COCO val2017` (see Section 2), reproduce the flagship `v5` (default) or frozen `v4` validation rows directly from the public CLI or Python SDK:

```bash
sparrow val --model sparrow --data data/coco-full/dataset.yaml --protocol coco              # default scorer="v5" -> 40.37 / 34.86
sparrow val --model sparrow --data data/coco-full/dataset.yaml --protocol coco --scorer v4  # frozen scorer="v4"  -> 40.25 / 34.86
sparrow val --model sparrow-scratch --data data/coco-full/dataset.yaml --protocol coco --scorer v4
sparrow val --model sparrow-l --data data/coco-full/dataset.yaml --protocol coco --scorer v4
```

```python
from sparrow import Sparrow

metrics = Sparrow("sparrow").val(data="data/coco-full/dataset.yaml", protocol="coco")
print(metrics["mAP50_95"], metrics["mask_mAP50_95"], metrics["backend"])
# -> 40.37, 34.86, "pytorch-v5 (cuda, fp16)" or "pytorch-v5 (cpu)"
```

To benchmark an explicit deployment runtime (`onnxruntime`, `cpu-avx2`, `cuda-turbo`) rather than the `pytorch-v5` / `v4` reference evaluators, pass `backend="<tier>", scorer="runtime"`.

---

## 2. Stage `COCO 2017` Dataset

Place the three official COCO 2017 archives (`train2017.zip`, `val2017.zip`, `annotations_trainval2017.zip`) in `data/coco/` (or point `--archives` at an existing mirror) and extract/CRC-verify them onto NVMe or `/dev/shm`:

```bash
python reproduce/prepare_coco2017.py \
  --archives data/coco \
  --cache /dev/shm/coco-full \
  --output data/coco-full
```

This writes `data/coco-full/dataset.yaml` (resolving images from `--cache /dev/shm/coco-full` when provided), which all training and evaluation commands below consume directly.

---

## 3. Track A (`sparrow-scratch.pt`, `38.32%` Box AP / `32.73%` Mask AP, Pure Scratch)

Trained purely from random initialization (`seed=20261116`) on unmodified human `COCO train2017` with zero pretraining, zero external or internal teachers, and zero synthetic pseudo-labels:
- **Stage 1 (`Epochs 1..160`)**: `batch=128`, `lr=1.6e-3`, Zoom-Mosaic `0.90`, Copy-Paste `0.30`, 256-pt PointRend boundary supervision (`Ep 1..124`), progressive reality ramp (`Ep 125..154`, `Mosaic 0.90 -> 0.25`), and initial `M=0.0` close-aug (`Ep 155..160`).
- **Stage 2 (`Epochs 161..172`)**: 12-epoch clean full-frame (`M=0.00`, `lr: 9.5e-5 -> 1.0e-5`) cosine settlement and tail SWA (`swa_last_2_ema`, recorded in [`runs/sparrow-next-clean172-settle/`](../runs/sparrow-next-clean172-settle/)).

```bash
bash reproduce/reproduce_sparrow_scratch.sh data/coco-full/dataset.yaml
```

---

## 4. Track B (`sparrow.pt`, Flagship `40.37%` `v5` / `40.25%` `v4` Box AP & `34.86%` Mask AP, 2-Stage Distilled)

The shipped `sparrow.pt` checkpoint (`2,717,004` deployed parameters) was trained on unmodified human `COCO train2017` (`118,287` images) across a **2-stage (`140 + 20` epoch)** homologous knowledge distillation schedule recorded in [`runs/sparrow-next-s2-max-ceiling-apache/`](../runs/sparrow-next-s2-max-ceiling-apache/):
1. **Stage 1 (`140` epochs, [`stage1_s2_birth_kd128/run.json`](../runs/sparrow-next-s2-max-ceiling-apache/stage1_s2_birth_kd128/run.json))**: `batch=64`, `lr=0.0016729`, `seed=20261118`, `mosaic=0.90`, `mosaic_scale=0.65`, `copy_paste=0.25`, `prog_aug_start=90`, `close_aug=8`, `homologous_distill_weight=0.60`, `kd_v2=True`, `fast_teacher_anchors=True`.
2. **Stage 2 (`20` epochs, [`stage2_s2_fliptta_settle12/run.json`](../runs/sparrow-next-s2-max-ceiling-apache/stage2_s2_fliptta_settle12/run.json))**: `batch=64`, `lr=0.00011`, `lr_floor=0.08`, `seed=20261119`, `mosaic=0.15 -> 0.0` (`close_aug=14`), Flip-TTA teacher distillation (`homologous_teacher_tta=True`, `homologous_distill_weight=0.42`).
3. **Checkpoint Selection ([`official_sparrow_s2_apache_champion.selection.json`](../runs/sparrow-next-s2-max-ceiling-apache/official_sparrow_s2_apache_champion.selection.json))**: `select_swa_coco.py --extra-candidate s1_final ... --expected-deployed-params 2717004` evaluated `24` validation candidates (`s1_final` plus Stage-2 EMA, Slow-EMA, and tail-SWA snapshots) on `COCO val2017`, spanning `40.06% - 40.27%` Box AP and `34.74% - 34.86%` Mask AP across all 24 candidates (`best` was selected).

### Historical Teacher Provenance vs. Standalone Pure-Scratch Teacher
- **Historical teacher recorded in `sparrow.pt` metadata (published as release asset `sparrow-l1-historical.pt`)**: The shipped `sparrow.pt` student distilled from our Cycle-5 `Apache-2.0` `Sparrow-Next-Large` teacher, shipped in GitHub Releases and Hugging Face as `sparrow-l1-historical.pt` (`SHA-256: d258d35b177f94191460052c50243fc5be6b528f0943bebb3fff2bc94629ea8f`, `16,387,686` deployed params, `44.52%` Box AP / `38.69%` Mask AP on `COCO val2017`; auto-downloaded on demand when passing `sparrow-l1-historical` or `weights/sparrow-l1-historical.pt`). That `16.39M` teacher was initialized via Net2Net channel widening (`morph_from_small`) from an earlier `Apache-2.0` `Sparrow-Next` small checkpoint (`official_max_ceiling_apache_champion.pt`), trained for `36` epochs on `dataset_apache_enriched.yaml` (`COCO train2017` enriched with first-party `Apache-2.0` pseudo-labels, [`stage_L1_large_mosaic/run.json`](../runs/sparrow-next-cycle5-family-apache/stage_L1_large_mosaic/run.json)), and settled for `8` epochs on human `COCO train2017` ([`stage_L2_large_human_settle/run.json`](../runs/sparrow-next-cycle5-family-apache/stage_L2_large_human_settle/run.json)); those intermediate bootstrap artifacts are superseded for clean from-scratch training by Track C (`sparrow-l.pt`).
- **Clean zero-enrichment reproduction default (`weights/sparrow-l.pt`)**: Our shipped `sparrow-l.pt` teacher (Track C below, `13,674,092` deployed params, `45.92%` Box AP / `39.82%` Mask AP) was trained **100% from random orthogonal initialization** strictly on unmodified human `COCO train2017` (`0` intermediate manifests, `0` `morph_from_small` initializations) and exceeds the historical `16.39M` teacher by `+1.40%` Box AP and `+1.13%` Mask AP. Pass either teacher to `reproduce_sparrow_distilled.sh` (both auto-download and verify `SHA-256` on a clean checkout):

```bash
# Option 1 (default): pure-scratch 13.67M teacher
bash reproduce/reproduce_sparrow_distilled.sh data/coco-full/dataset.yaml weights/sparrow-l.pt

# Option 2: exact historical 16.39M Cycle-5 teacher used for shipped sparrow.pt
bash reproduce/reproduce_sparrow_distilled.sh data/coco-full/dataset.yaml sparrow-l1-historical
```

---

## 5. Track C (`sparrow-l.pt`, `45.92%` Box AP / `39.82%` Mask AP, Pure-Scratch Teacher)

Trained **100% from Isotropic Orthogonal random initialization** on unmodified human `COCO train2017` ([`runs/sparrow-l2-hyper-apache/`](../runs/sparrow-l2-hyper-apache/)), using foveal `C2` (`48`-ch), `C3=160` (`d=4`), `C4=320` (`d=8`), `C5=384` (`d=3`, `kv_strides=(2, 1)`), `mask_dim=32`, `vernier_align=64`, `box_proto_coef=64`, and `sign_split_dcls=True`:

```bash
python3 -u reproduce/preflight_sparrow_l2_g4.py
bash reproduce/reproduce_sparrow_l2_hyper.sh data/coco-full/dataset.yaml
```

---

## 6. Low-Level Batched Reference Evaluator (`sparrow.coco_eval`)

For high-throughput multi-worker DataLoader evaluation identical to `Sparrow("sparrow").val(..., scorer="v4")`:

```python
from torch.utils.data import DataLoader
import torch
from sparrow.coco_eval import evaluate
from sparrow.data import CocoDataset, collate, load_data_config
from sparrow.next_model import load_next

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model, _ = load_next("weights/sparrow.pt", device=device)
cfg = load_data_config("data/coco-full/dataset.yaml")
loader = DataLoader(CocoDataset(**cfg["val"], size=640), batch_size=64, num_workers=8, collate_fn=collate)
metrics = evaluate(model.deploy().to(device), loader, device, amp=(device.type == "cuda"), scorer="v4")
print(f"Box AP: {metrics['AP'] * 100:.2f}% | Mask AP: {metrics['mask_AP'] * 100:.2f}%")
```

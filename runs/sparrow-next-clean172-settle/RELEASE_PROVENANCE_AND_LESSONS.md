# Sparrow-Scratch training and checkpoint selection

`sparrow-scratch.pt` is the compact baseline trained on COCO train2017 from random initialization, without a teacher or pseudo-labels. It has 2,789,372 deployed parameters. The separate `sparrow.pt` checkpoint uses distillation.

## Training

The [training script](../../reproduce/reproduce_sparrow_scratch.sh) runs 160 epochs followed by 12 epochs with Mosaic and Copy-Paste disabled. Both stages use 640 × 640 inputs and a batch size of 128. The second stage starts from the best first-stage checkpoint.

We selected `swa_last_2_ema`, the average of the last two exponential moving average checkpoints. The [selection record](official_sparrow_small_clean160_champion.selection.json) includes the candidates and a full validation audit. The record retains the original training filename. Use the [release checksums](../../weights/SHA256SUMS.txt) to verify downloaded files.

## Results

The v4 evaluation used all 5,000 COCO val2017 images. We used the same split for checkpoint selection. The single-view row below comes from `val2017_audit.v4` in the selection record.

| Evaluation | Box AP | Mask AP |
| --- | ---: | ---: |
| Single view, 640 × 640 | 38.32 | 32.73 |
| [Two views, with horizontal flip](clean160_score_tta_2view_640.json) | 39.14 | 33.63 |
| [Four views, 640 and 768 with flips](clean160_score_tta_4view_640_768.json) | 39.52 | 34.34 |

The extra views increase inference cost. [Recomputing batch normalization statistics](clean172_precise_bn_audit.json) on 4,096 training images reduced single-view mask AP to 32.66. We kept the original statistics.

## Verify the single-view result

Follow the [COCO preparation instructions](../../reproduce/README.md) and run this command from the repository root.

```bash
sparrow val --model sparrow-scratch --data data/coco-full/dataset.yaml --protocol coco --scorer v4
```

# Sparrow architecture

Sparrow detects objects and predicts an individual mask for each one. The compact model has **2.72 million deployed parameters**. The design below follows the released `sparrow.pt` checkpoint on a 640 × 640 input.

[Explore the three interactive figures](https://sparrow.solenvo.com/docs/architecture/) · [Inspect the model code](sparrow/next_model.py)

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/architecture_dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/architecture_light.svg">
    <img alt="Sparrow’s backbone, feature pyramid, box refinement and instance masks" src="assets/architecture_light.svg" width="100%">
  </picture>
</p>

## Backbone

| Stage | Grid | Stride | Channels | Blocks |
|:--|--:|--:|--:|--:|
| C2 | 160 × 160 | 4 | 32 | 1 |
| C3 | 80 × 80 | 8 | 80 | 2 |
| C4 | 40 × 40 | 16 | 160 | 4 |
| C5 | 20 × 20 | 32 | 192 | 2 |

The deeper stages use pooled attention with two-dimensional rotary position embeddings. At earlier stages the model has more spatial positions available to represent thin boundaries.

In a stride-one 5 × 5 `RepDWConv`, the central weight receives contributions from the 5 × 5 kernel, a scaled 3 × 3 kernel and a scaled identity. A stride-two block omits the identity. Training combines the weights before convolution. Deployment folds batch normalization into one depthwise kernel and bias per channel using FP64 arithmetic. The optional strip and dilated filters are disabled in `sparrow`, `sparrow-scratch` and `sparrow-l`.

[Inspect the learned weights](https://sparrow.solenvo.com/docs/architecture/#depthwise-kernel-fusion)

## Feature pyramid and shared maps

`NextBiFPN` projects C2 from 32 to 24 channels, then moves each 2 × 2 neighborhood into four channel positions. That rearrangement keeps all four samples and yields 96 channels on an 80 × 80 grid. A learned projection mixes these channels with C3.

`NextProtoGenerator` combines C2, P3, P4 and P5 with six coordinate features derived from horizontal position, vertical position, their squares, their product and radius. This produces 32 shared maps at 160 × 160. Each object supplies 32 coefficients. The weighted sum of the maps gives its mask logits.

[Build a mask from the shared maps](https://sparrow.solenvo.com/docs/architecture/#shared-mask-prototypes)

## Box and mask refinement

For each selected candidate, `VernierBoxAlign` samples the maps along all four edges. Three positions per edge and five samples per position give 60 samples per pass. The model also reads geometry features at the center and the midpoint of each side.

A learned distribution over 16 possible changes gives a continuous displacement for each edge. The second pass repeats the measurement with half the step scale. On the example photograph the right edge of the leading bird candidate moves 5.09 input pixels left, then 0.44 pixels left. A fractional displacement describes coordinate resolution. An accuracy measurement also needs ground truth.

Bilinear interpolation commutes with an affine channel projection. This lets a backend choose whether to project the full map or the sampled points. The resulting features feed the edge predictor.

`BoxProtoSolver` places a 7 × 7 grid around the refined box. It uses 25 interior samples and 24 exterior samples to estimate how foreground and background affect the coefficients. The compact checkpoint uses a Gram–Schmidt step to reduce the background component.

[Inspect both refinement passes](https://sparrow.solenvo.com/docs/architecture/#subpixel-box-refinement)

## Training and deployment

Use `task="segment"` when you have instance masks and `task="detect"` for box labels. The [training guide](https://sparrow.solenvo.com/docs/training/) covers data, checkpoint selection and resuming a run. The [ONNX guide](https://sparrow.solenvo.com/docs/onnx/) describes the exported tensors and compares masks across runtimes.

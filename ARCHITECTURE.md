# Sparrow Architecture

Sparrow (`SparrowNext`) is an independent, permissive (`Apache-2.0`) compact vision architecture designed from first principles for high-precision object detection and instance segmentation under tight parameter and latency budgets (`2.72M` deployed parameters for `Sparrow`, `2.79M` for `Sparrow-scratch`).

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/architecture_dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/architecture_light.svg">
    <img alt="SparrowNext Architecture Schematic" src="assets/architecture_light.svg" width="100%">
  </picture>
</p>

---

## Core Architectural Pillars

### 1. Foveal-Rebalanced 2D-RoPE Rep-Hybrid Backbone
- **Channel Allocation (`Sparrow` / `S2`)**: `(32, 80, 160, 192)` across strides `(4, 8, 16, 32)` with depths `(1, 2, 4, 2)`. Compared to conventional pyramids that sink >55% of parameters into coarse `20×20` `C5` channels, Sparrow reallocates capacity into `80×80` `C3` (`+56%`) and `40×40` `C4` (`+56%`) where small and thin objects actually live.
- **Zero-Cost Multi-Branch Strip Scaffolds (`RepDWConv`)**: During training, every `5×5` depthwise block runs parallel `5×5`, `3×3`, `1×5` (horizontal strip), `5×1` (vertical strip), `3×3 dilation=2`, and identity branches. At `deploy()`, all branches fold in IEEE-754 `float64` into **one single `5×5` depthwise convolution** (`0` extra inference parameters or FLOPs).
- **2D Rotary Pooled Context**: Stages 3 and 4 apply lightweight 2D-RoPE pooled global self-attention with residual layer scales absorbed into `1×1` weights at `deploy()`.

### 2. Lossless Stride-4 `C2 -> P3` Detail BiFPN & Coordinate-Aware Prototypes
- Rather than discarding `160×160` (`stride-4`) detail during detection, `NextBiFPN` reduces `C2` (`24` channels) and folds `2×2` spatial neighborhoods directly into `80×80` `P3` (`96` high-frequency channels; algebraically rewritten as a zero-concat `2×2 stride=2` convolution at deployment).
- `NextProtoGenerator` fuses `C2`, `P3`, `P4`, and `P5` with learned 2D Fourier/coordinate bases into a `32`-channel `160×160` prototype field used jointly for instance masks and sub-pixel box-edge alignment.

### 3. Two-Pass Sub-Pixel `VernierBoxAlign` & `BoxProtoSolver`
- **Operator Commutativity**: Because bilinear interpolation $\mathcal{I}_g$ commutes with channel-wise linear projections ($\mathcal{I}_g(P) W + b = \mathcal{I}_g(\text{Conv}_{1\times 1}(P, W, b))$), Sparrow pre-projects the `160×160` prototype map once per image and samples `[left, top, right, bottom]` caliper normal taps across 2 iterative passes (`VernierBoxAlign`) to snap bounding boxes to sub-pixel object boundaries.
- **`BoxProtoSolver`**: Evaluates `7×7` interior core vs. exterior ring statistics with Gram-Schmidt bleed nulling to sharpen mask coefficients and suppress background false positives via sign-split monotone logit refinement (`_apply_dcls`).

### 4. Task-Aware Supervision (`detect` vs `segment`)
- **Instance Segmentation (`task="segment"`)**: Boundary-weighted ROI mask supervision, distributional focal box regression (`CIoU + DFL`), and active 2-pass `DenoiseFunnel`.
- **Bounding-Box Detection (`task="detect"`)**: Automatically un-detaches geometric mask-feature pathways (`post_geom_coef=True`), activates **Exact Sharp `TAL-BCE`** (`w_bg=1.0`, raw-IoU-capped secondary anchors), and supports **GT-Superior-Only Knowledge Distillation** (`teacher="sparrow-l"`), where teacher box supervision fires exclusively on anchors where $\text{IoU}(b_T, b_{\text{GT}}) > \text{IoU}(b_S, b_{\text{GT}}) + 0.02$.

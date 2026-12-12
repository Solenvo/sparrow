"""Sparrow-Next: 2D-RoPE Rep-Hybrid Backbone, Stride-4 Detail BiFPN, and Scale-Decoupled Coordinate-Aware Mask Head."""

import copy
import math
import weakref
from dataclasses import asdict, dataclass
from itertools import pairwise

import torch
from torch import nn
from torch.nn import functional as F

from .blocks import ConvBN, RepSpatial, fuse_model

_FAST_COMPILED: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


@dataclass
class NextConfig:
    backbone: str = "sparrow-next-v1"
    num_classes: int = 80
    channels: tuple = (32, 64, 128, 256)
    depths: tuple = (1, 2, 4, 2)
    neck: int = 128
    head_dim: int = 96
    coef_hidden: int = 64
    mask_dim: int = 32
    proto_hidden: int = 48
    reg_max: int = 16
    attention_dim: int = 128
    attention_heads: int = 4
    kv_strides: tuple = (4, 2)
    mask_type: str = "linear"
    nms_iou: float = 0.6
    semantic_auxiliary: bool = True
    dual_head: bool = True
    # Opt-in Cycle 2 options. Defaults reproduce the original architecture exactly.
    box_align: int = 0                 # > 0: channels re-sampled at each predicted box (second look); 0 = off
    box_align_hidden: int = 48
    box_scale_max: tuple | None = None  # optional (P3, P4, P5) upper bounds for the learned distance scale
    vernier_align: int = 0             # > 0: hidden dim of 2-pass 4px-proto + mask-logit Vernier Edge FDR caliper
    vernier_passes: int = 2            # shared-weight iterative caliper passes (Pass 0 coarse, Pass 1 fine 0.5x step)
    box_proto_coef: int = 0            # > 0: hidden dim of level-shared 2-pass 7x7 box+margin prototype coef solver
    proto_p5: bool = False             # graft zero-init P5 global context + learnable coord_gain into prototypes
    post_geom_coef: bool = False       # update mask coefficients with post-refinement box geometry & un-detach coef_hid
    sign_split_dcls: bool = False      # decouple d_cls into universal (-) suppressor and foreground-gated (+) amplifier
    gs_bleed: bool = False             # homogeneity-(-1) Gram-Schmidt null-space bleed projection in BoxProtoSolver
    dual_silu_coef: bool = False       # exact +/- polarization decomposition (SiLU(u) + zero-init SiLU(-u)) on coef_bn
    detach_aux_proto: bool = False     # detach shared prototypes in discarded solver-less aux_head during training
    const_proto: bool = False          # zero-init orthogonal rotation of last proto channel into pure constant mode (folds at deploy)
    # Opt-in Cycle 5 scaling options for Sparrow-Next-L (defaults preserve Sparrow-Next-S bit-for-bit).
    stem_channels: int = 24            # stride-2 stem intermediate width (24 for S, 48 for L)
    proto_depth: int = 2               # prototype 5x5 refinement depth (2 plain blocks for S; >2 appends residual blocks)
    vernier_proto_dim: int = 8         # reduced visual prototype taps per Vernier point (8 for S, 16 for L)
    vernier_geo_dim: int = 12          # reduced geometric feature channels per Vernier point (12 for S, 24 for L)
    vernier_edge_dim: int = 24         # encoded Vernier edge feature width (24 for S, 32 for L)
    # Opt-in Cycle 5 zero-inference-cost training scaffolds (fold/drop cleanly at deploy() -> 0 extra inference params/FLOPs).
    rep_extra_branches: bool = False   # add zero-gated 1xK, Kx1, and (for K=5) 3x3 dil=2 DW branches, folded in float64
    proto_boundary_aux: bool = False   # training-only 1x1 linear [fg_union, silhouette_edge] probe on prototypes (dropped at deploy)
    c2_out_channels: int = 0           # 0 = default c2 // 2; >0 = custom C2->P3 unshuffle reduction width (e.g. 24 for S2)

    def __post_init__(self):
        if len(self.channels) != 4 or len(self.depths) != 4 or min(self.depths) < 1:
            raise ValueError("Four positive backbone stages are required")
        if self.stem_channels < 8 or self.proto_depth < 2:
            raise ValueError("stem_channels must be >= 8 and proto_depth >= 2")
        if min(self.vernier_proto_dim, self.vernier_geo_dim, self.vernier_edge_dim) < 4:
            raise ValueError("Vernier sub-dimensions must be >= 4")
        if self.box_align < 0 or self.box_align_hidden < 1:
            raise ValueError("box_align must be >= 0 and box_align_hidden positive")
        if self.vernier_align < 0 or not 1 <= self.vernier_passes <= 4:
            raise ValueError("vernier_align must be >= 0 and vernier_passes in [1, 4]")
        if self.box_proto_coef < 0:
            raise ValueError("box_proto_coef must be >= 0")
        if self.box_scale_max is not None:
            self.box_scale_max = tuple(float(v) for v in self.box_scale_max)
            if len(self.box_scale_max) != 3 or min(self.box_scale_max) <= 0.2:
                raise ValueError("box_scale_max needs three values above 0.2 (P3, P4, P5)")
        if min(self.channels) < 16 or self.attention_dim % self.attention_heads:
            raise ValueError("Invalid channel or attention dimensions")
        if (self.attention_dim // self.attention_heads) % 4 != 0:
            raise ValueError("Head dimension must be divisible by 4 for 2D RoPE")


def make_sparrow_large_config(
    num_classes: int = 80,
    *,
    box_scale_max: tuple | None = (4.0, 4.0, 4.0),
    vernier_passes: int = 2,
    proto_p5: bool = True,
    post_geom_coef: bool = True,
    gs_bleed: bool = True,
    dual_silu_coef: bool = True,
    detach_aux_proto: bool = True,
    const_proto: bool = True,
    rep_extra_branches: bool = True,
    proto_boundary_aux: bool = True,
) -> NextConfig:
    """Canonical 100% Apache-2.0 Sparrow-Next-L (Large, Compact Flagship, ~16.6M deployed, 64-aligned Tensor-Core width)."""
    return NextConfig(
        num_classes=num_classes,
        channels=(64, 128, 256, 512),
        depths=(3, 5, 9, 4),
        stem_channels=48,
        neck=256,
        head_dim=192,
        coef_hidden=128,
        mask_dim=64,
        proto_hidden=128,
        proto_depth=4,
        attention_dim=256,
        attention_heads=8,
        box_scale_max=box_scale_max,
        vernier_align=96,
        vernier_passes=vernier_passes,
        vernier_proto_dim=16,
        vernier_geo_dim=24,
        vernier_edge_dim=32,
        box_proto_coef=128,
        proto_p5=proto_p5,
        post_geom_coef=post_geom_coef,
        gs_bleed=gs_bleed,
        dual_silu_coef=dual_silu_coef,
        detach_aux_proto=detach_aux_proto,
        const_proto=const_proto,
        rep_extra_branches=rep_extra_branches,
        proto_boundary_aux=proto_boundary_aux,
    )


def make_sparrow_s2_config(
    num_classes: int = 80,
    *,
    box_scale_max: tuple | None = None,
    vernier_passes: int = 2,
    proto_p5: bool = True,
    post_geom_coef: bool = False,
    gs_bleed: bool = True,
    dual_silu_coef: bool = True,
    detach_aux_proto: bool = True,
    const_proto: bool = True,
    rep_extra_branches: bool = True,
    proto_boundary_aux: bool = True,
) -> NextConfig:
    """Foveal-Rebalanced Sparrow-Next-S2 (2,716,996 deployed params < S1 2.789M & < YOLO26n 2.723M, zero speed penalty).

    Reallocates redundant 20x20 C5 parameters (256->192, still 1.56x L's 123 active dims) into:
      - +56% 80x80 C3 small-object capacity (64->80) & +56% 40x40 C4 medium-object capacity (128->160),
      - +50% C2->P3 lossless 4px detail channels (16->24 -> 96 folded channels into P3),
      - Residual 3-block 32-dim warp-aligned ProtoGenerator + wider 112-ch dual towers & 72-ch coef solver.
    """
    return NextConfig(
        num_classes=num_classes,
        stem_channels=24,
        channels=(32, 80, 160, 192),
        depths=(1, 2, 4, 2),
        neck=128,
        head_dim=112,
        coef_hidden=72,
        mask_dim=32,
        proto_hidden=48,
        proto_depth=3,
        attention_dim=128,
        attention_heads=4,
        box_scale_max=box_scale_max,
        vernier_align=48,
        vernier_passes=vernier_passes,
        box_proto_coef=64,
        proto_p5=proto_p5,
        post_geom_coef=post_geom_coef,
        gs_bleed=gs_bleed,
        dual_silu_coef=dual_silu_coef,
        detach_aux_proto=detach_aux_proto,
        const_proto=const_proto,
        rep_extra_branches=rep_extra_branches,
        proto_boundary_aux=proto_boundary_aux,
        c2_out_channels=24,
    )


def make_sparrow_nano_config(
    num_classes: int = 80,
    *,
    box_scale_max: tuple | None = None,
    vernier_passes: int = 2,
    proto_p5: bool = True,
    post_geom_coef: bool = False,
    sign_split_dcls: bool = True,
    gs_bleed: bool = True,
    dual_silu_coef: bool = True,
    detach_aux_proto: bool = True,
    const_proto: bool = True,
    rep_extra_branches: bool = True,
    proto_boundary_aux: bool = True,
) -> NextConfig:
    """Ultra-Edge Sparrow-Nano (~1.0M deployed params, ~2.5 GFLOPs, 100% C++17 SpinPool & Silicon-Turbo native).

    Designed for micro-SBCs, Raspberry Pi, mobile CPUs, and sub-millisecond high-density streams:
      - 16-aligned foveal stages (16, 48, 96, 128) w/ depths (1, 2, 3, 1) & 16-ch C2->P3 lossless fold,
      - 2-head 64-dim 2D-RoPE global context (`head_dim = 32`), 64-ch BiFPN & DualTowers, 48-ch Coef,
      - 32-dim prototypes + 2-pass Vernier (`32`) & GS-Bleed BoxProtoSolver (`48`).
    """
    return NextConfig(
        num_classes=num_classes,
        stem_channels=16,
        channels=(16, 48, 96, 128),
        depths=(1, 2, 3, 1),
        c2_out_channels=16,
        neck=64,
        head_dim=64,
        coef_hidden=48,
        mask_dim=32,
        proto_hidden=32,
        proto_depth=2,
        attention_dim=64,
        attention_heads=2,
        box_scale_max=box_scale_max,
        vernier_align=32,
        vernier_passes=vernier_passes,
        vernier_proto_dim=8,
        vernier_geo_dim=12,
        vernier_edge_dim=24,
        box_proto_coef=48,
        proto_p5=proto_p5,
        post_geom_coef=post_geom_coef,
        sign_split_dcls=sign_split_dcls,
        gs_bleed=gs_bleed,
        dual_silu_coef=dual_silu_coef,
        detach_aux_proto=detach_aux_proto,
        const_proto=const_proto,
        rep_extra_branches=rep_extra_branches,
        proto_boundary_aux=proto_boundary_aux,
    )


def make_sparrow_l2_config(
    num_classes: int = 80,
    *,
    box_scale_max: tuple | None = None,
    vernier_passes: int = 2,
    proto_p5: bool = True,
    post_geom_coef: bool = False,
    sign_split_dcls: bool = True,
    gs_bleed: bool = True,
    dual_silu_coef: bool = True,
    detach_aux_proto: bool = True,
    const_proto: bool = True,
    rep_extra_branches: bool = True,
    proto_boundary_aux: bool = True,
) -> NextConfig:
    """Foveal-Rebalanced Sparrow-L2 Flagship (13.67M deployed params, 26.08 MiB FP16 L2-resident, 100% Silicon-Turbo v6.5 native).

    Eliminates legacy L1's 6.46M C5 bloat, 3-block 160x160 VRAM hog, and Silicon-Turbo register overflow:
      - Foveal Tensor-Core stages (64, 160, 320, 384) w/ depths (1, 4, 8, 3) & 192-ch lossless C2->P3 fold,
      - High-acuity 2D-RoPE global context w/ kv_strides=(2, 1) (4x finer spatial K/V tokens at +0.0M params),
      - 64-aligned BiFPN (256), Head (192), Coef (128), 3-block 96-ch Residual ProtoGen (D=32),
      - Exact 64-wide Vernier & GS-Bleed BoxProtoSolver warp tiles + sign_split_dcls monotonicity.
    """
    return NextConfig(
        num_classes=num_classes,
        stem_channels=32,
        channels=(64, 160, 320, 384),
        depths=(1, 4, 8, 3),
        c2_out_channels=48,
        neck=256,
        head_dim=192,
        coef_hidden=128,
        mask_dim=32,
        proto_hidden=96,
        proto_depth=3,
        attention_dim=256,
        attention_heads=8,
        kv_strides=(2, 1),
        box_scale_max=box_scale_max,
        vernier_align=64,
        vernier_passes=vernier_passes,
        vernier_proto_dim=8,
        vernier_geo_dim=12,
        vernier_edge_dim=24,
        box_proto_coef=64,
        proto_p5=proto_p5,
        post_geom_coef=post_geom_coef,
        sign_split_dcls=sign_split_dcls,
        gs_bleed=gs_bleed,
        dual_silu_coef=dual_silu_coef,
        detach_aux_proto=detach_aux_proto,
        const_proto=const_proto,
        rep_extra_branches=rep_extra_branches,
        proto_boundary_aux=proto_boundary_aux,
    )


@torch.no_grad()
def init_sparrow_isotropic_ortho_(model: nn.Module) -> dict[str, int]:
    """Initialize dense 1x1 projections & MLPs with exact unit-condition-number orthogonal matrices (zero lazy lock-in).

    Preserves all deliberate zero-initialized residual/caliper gates (`vernier_dfl`, `aux_out`, `cross_coef`,
    `cls_out`, `chan_mlp.3`, `box_align.out`) while waking `p5_ctx[-1]` and `coef_neg_out` symmetrically at Step 0.
    """
    zero_gate_tags = (
        "vernier_dfl",
        "aux_out",
        "cross_coef",
        "cls_out",
        "chan_mlp.3",
        "box_align.out",
    )
    ortho_convs = 0
    ortho_linears = 0
    woken_gates = 0

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if any(tag in name for tag in zero_gate_tags):
            continue
        if ("p5_ctx.1.weight" in name) or ("coef_neg_out." in name and name.endswith(".weight")):
            mat = param.data.view(param.shape[0], -1)
            nn.init.orthogonal_(mat, gain=0.05)
            woken_gates += 1
            continue
        if param.ndim == 4 and param.shape[2] == 1 and param.shape[3] == 1 and param.shape[0] >= 8 and param.shape[1] >= 8:
            # Skip depthwise or tiny projections; handle both standard (groups=1) and dual_tower (groups=2) 1x1 convs
            is_readout = any(
                tag in name
                for tag in ("cls_preds", "box_dfl", "coef_out", "semantic_head", "proto_boundary_head", "project", "layers.2")
            )
            gain = 1.0 if is_readout else math.sqrt(2.0)
            if ".net.2." in name or ".dual_towers." in name and ".2." in name:
                # Grouped=2 pointwise conv [2*Cg, Cg, 1, 1]
                half_out = param.shape[0] // 2
                if half_out == param.shape[1]:
                    nn.init.orthogonal_(param.data[:half_out].view(half_out, -1), gain=gain)
                    nn.init.orthogonal_(param.data[half_out:].view(half_out, -1), gain=gain)
                else:
                    nn.init.orthogonal_(param.data.view(param.shape[0], -1), gain=gain)
            else:
                nn.init.orthogonal_(param.data.view(param.shape[0], -1), gain=gain)
            ortho_convs += 1
        elif param.ndim == 2 and param.shape[0] >= 8 and param.shape[1] >= 8:
            nn.init.orthogonal_(param.data, gain=math.sqrt(2.0))
            ortho_linears += 1

    return {"ortho_convs": ortho_convs, "ortho_linears": ortho_linears, "woken_gates": woken_gates}


class RepDWConv(nn.Module):
    """Kernel-space multi-branch (5x5 + 3x3 [+ 1xK + Kx1 + 3x3_dil2] + Identity) DW conv: 1x activation memory, fuses in float64."""

    def __init__(
        self,
        channels: int,
        kernel: int = 5,
        stride: int = 1,
        activation: bool = True,
        extra_branches: bool = False,
    ):
        super().__init__()
        assert kernel in (3, 5)
        self.channels = channels
        self.kernel = kernel
        self.aux_kernel = 3 if kernel == 5 else 1
        self.stride = stride
        self.extra_branches = bool(extra_branches)

        self.weight_main = nn.Parameter(torch.empty(channels, 1, kernel, kernel))
        self.weight_aux = nn.Parameter(torch.empty(channels, 1, self.aux_kernel, self.aux_kernel))
        self.scale_aux = nn.Parameter(torch.ones(channels, 1, 1, 1))
        if self.extra_branches:
            # Asymmetric init: non-zero orthogonal/normal directional weights + exact 0.0 per-channel gates ->
            # 0.000e+00 warm-start perturbation at Step 0, immediate non-zero <G, W> gate gradient at Step 1!
            self.weight_1xk = nn.Parameter(torch.empty(channels, 1, 1, kernel))
            self.scale_1xk = nn.Parameter(torch.zeros(channels, 1, 1, 1))
            self.weight_kx1 = nn.Parameter(torch.empty(channels, 1, kernel, 1))
            self.scale_kx1 = nn.Parameter(torch.zeros(channels, 1, 1, 1))
            if kernel == 5:
                self.weight_dil = nn.Parameter(torch.empty(channels, 1, 3, 3))
                self.scale_dil = nn.Parameter(torch.zeros(channels, 1, 1, 1))
            else:
                self.weight_dil = None
                self.scale_dil = None
        else:
            self.weight_1xk = None
            self.scale_1xk = None
            self.weight_kx1 = None
            self.scale_kx1 = None
            self.weight_dil = None
            self.scale_dil = None
        self.scale_id = nn.Parameter(torch.full((channels, 1, 1, 1), 0.5)) if stride == 1 else None
        if stride == 1:
            id_k = torch.zeros(1, 1, kernel, kernel)
            id_k[0, 0, kernel // 2, kernel // 2] = 1.0
            self.register_buffer("_id_kernel", id_k, persistent=False)
        else:
            self._id_kernel = None
        self.bn = nn.BatchNorm2d(channels, eps=1e-3, momentum=0.03)
        self.activation = nn.SiLU(inplace=True) if activation else nn.Identity()
        self.reparam = None
        self._reset_parameters()

    def _reset_parameters(self):
        nn.init.kaiming_normal_(self.weight_main, mode="fan_out", nonlinearity="relu")
        nn.init.kaiming_normal_(self.weight_aux, mode="fan_out", nonlinearity="relu")
        if self.weight_1xk is not None:
            nn.init.normal_(self.weight_1xk, mean=0.0, std=0.05)
            nn.init.normal_(self.weight_kx1, mean=0.0, std=0.05)
        if self.weight_dil is not None:
            nn.init.normal_(self.weight_dil, mean=0.0, std=0.05)

    @staticmethod
    def _dilate_3x3_to_5x5(wd: torch.Tensor) -> torch.Tensor:
        z_col = torch.zeros_like(wd)
        w_row = torch.stack((wd, z_col), dim=-1).flatten(-2)[..., :5]
        z_row = torch.zeros_like(w_row)
        return torch.stack((w_row, z_row), dim=-2).flatten(-3, -2)[:, :, :5, :]

    def _effective_weight(self, as_float64: bool = False) -> torch.Tensor:
        pad = (self.kernel - self.aux_kernel) // 2
        if as_float64:
            w = self.weight_main.double() + self.scale_aux.double() * F.pad(
                self.weight_aux.double(), [pad, pad, pad, pad]
            )
            if self.weight_1xk is not None:
                ph = self.kernel // 2
                w = w + F.pad(self.scale_1xk.double() * self.weight_1xk.double(), [0, 0, ph, ph])
                w = w + F.pad(self.scale_kx1.double() * self.weight_kx1.double(), [ph, ph, 0, 0])
            if self.weight_dil is not None:
                w = w + self._dilate_3x3_to_5x5(self.scale_dil.double() * self.weight_dil.double())
            if self.scale_id is not None:
                w = w + self.scale_id.double() * self._id_kernel.double()
            return w

        w = self.weight_main + self.scale_aux * F.pad(self.weight_aux, [pad, pad, pad, pad])
        if self.weight_1xk is not None:
            ph = self.kernel // 2
            w = w + F.pad(self.scale_1xk * self.weight_1xk, [0, 0, ph, ph])
            w = w + F.pad(self.scale_kx1 * self.weight_kx1, [ph, ph, 0, 0])
        if self.weight_dil is not None:
            w = w + self._dilate_3x3_to_5x5(self.scale_dil * self.weight_dil)
        if self.scale_id is not None:
            w = w + self.scale_id * self._id_kernel.to(dtype=w.dtype)
        return w

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.reparam is not None:
            return self.activation(self.reparam(x))
        w = self._effective_weight()
        out = F.conv2d(x, w, bias=None, stride=self.stride, padding=self.kernel // 2, groups=self.channels)
        return self.activation(self.bn(out))

    @torch.no_grad()
    def fuse(self):
        if self.reparam is not None:
            return
        orig_dev = self.weight_main.device
        orig_dt = self.weight_main.dtype
        w_eff64 = self._effective_weight(as_float64=True)
        bn_w = self.bn.weight.double()
        bn_b = self.bn.bias.double()
        bn_rm = self.bn.running_mean.double()
        bn_rv = self.bn.running_var.double()
        scale_bn = bn_w * torch.rsqrt(bn_rv + float(self.bn.eps))
        w_fused = (w_eff64 * scale_bn[:, None, None, None]).to(device=orig_dev, dtype=orig_dt)
        b_fused = (bn_b - bn_rm * scale_bn).to(device=orig_dev, dtype=orig_dt)
        conv = (
            nn.Conv2d(
                self.channels,
                self.channels,
                self.kernel,
                stride=self.stride,
                padding=self.kernel // 2,
                groups=self.channels,
                bias=True,
            )
            .eval()
            .to(device=orig_dev, dtype=orig_dt)
        )
        conv.weight.data.copy_(w_fused)
        conv.bias.data.copy_(b_fused)
        self.reparam = conv
        self._id_kernel = None
        for attr in (
            "weight_main",
            "weight_aux",
            "scale_aux",
            "weight_1xk",
            "scale_1xk",
            "weight_kx1",
            "scale_kx1",
            "weight_dil",
            "scale_dil",
            "scale_id",
            "bn",
        ):
            if hasattr(self, attr):
                delattr(self, attr)

    @torch.no_grad()
    def collapse_extra_branches(self):
        """Losslessly fold 1xK, Kx1, and 3x3_dil2 branches into weight_main in float64 for bilinear-free SWA."""
        if not self.extra_branches or self.reparam is not None:
            return
        w64 = self.weight_main.double()
        if self.weight_1xk is not None:
            ph = self.kernel // 2
            w64 = w64 + F.pad(self.scale_1xk.double() * self.weight_1xk.double(), [0, 0, ph, ph])
            w64 = w64 + F.pad(self.scale_kx1.double() * self.weight_kx1.double(), [ph, ph, 0, 0])
        if self.weight_dil is not None:
            w64 = w64 + self._dilate_3x3_to_5x5(self.scale_dil.double() * self.weight_dil.double())
        self.weight_main.data.copy_(w64.to(dtype=self.weight_main.dtype))
        self.extra_branches = False
        for attr in ("weight_1xk", "scale_1xk", "weight_kx1", "scale_kx1", "weight_dil", "scale_dil"):
            if hasattr(self, attr):
                setattr(self, attr, None)


class RepInvertedSpatial(nn.Module):
    """Inverted residual with multi-branch reparameterizable depthwise spatial mixing."""

    def __init__(self, channels: int, expansion: int = 3, kernel: int = 5, extra_branches: bool = False):
        super().__init__()
        hidden = channels * expansion
        self.layers = nn.Sequential(
            ConvBN(channels, hidden, 1),
            RepDWConv(hidden, kernel=kernel, stride=1, activation=True, extra_branches=extra_branches),
            ConvBN(hidden, channels, 1, activation=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.layers(x)


class PreActPartialRepBlock(nn.Module):
    """Fixes PartialRepBlock's post-residual SiLU bug: keeps the residual highway linear."""

    def __init__(self, channels: int, expansion: int = 2, divisor: int = 2):
        super().__init__()
        self.partial = max(8, channels // divisor)
        self.spatial = RepSpatial(self.partial, groups=1)
        self.mix = nn.Sequential(
            ConvBN(channels, channels * expansion, 1, activation=True),
            ConvBN(channels * expansion, channels, 1, activation=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = x.split([self.partial, x.shape[1] - self.partial], dim=1)
        return x + self.mix(torch.cat((self.spatial(a), b), dim=1))


def _apply_2d_rope(x: torch.Tensor, sin: torch.Tensor, cos: torch.Tensor) -> torch.Tensor:
    """Apply 2D rotary position embeddings to [B, H_heads, N, D_head]."""
    d = x.shape[-1] // 2
    x1, x2 = x[..., :d], x[..., d:]
    rot = torch.cat((-x2, x1), dim=-1)
    return (x * cos) + (rot * sin)


class PositionalPooledContext(nn.Module):
    """2D-RoPE + Depthwise CPE + Pooled Global Attention + ConvFFN."""

    def __init__(
        self,
        channels: int,
        dimension: int = 128,
        heads: int = 4,
        kv_stride: int = 4,
        base: float = 100.0,
        extra_branches: bool = False,
    ):
        super().__init__()
        self.dimension = dimension
        self.heads = heads
        self.head_dim = dimension // heads
        self.kv_stride = kv_stride
        self.cpe = ConvBN(channels, channels, 3, groups=channels, activation=False)
        self.norm = nn.GroupNorm(1, channels)
        self.pool = nn.AvgPool2d(kv_stride, kv_stride, ceil_mode=True) if kv_stride > 1 else nn.Identity()
        self.query = nn.Conv2d(channels, dimension, 1)
        self.key_value = nn.Conv2d(channels, 2 * dimension, 1)
        self.project = nn.Conv2d(dimension, channels, 1)
        self.scale = nn.Parameter(torch.full((1, channels, 1, 1), 0.05))

        self.ffn = nn.Sequential(
            ConvBN(channels, channels, 1, activation=True),
            RepDWConv(channels, kernel=3, stride=1, activation=True, extra_branches=extra_branches),
            ConvBN(channels, channels, 1, activation=False),
        )
        self.ffn_scale = nn.Parameter(torch.full((1, channels, 1, 1), 0.05))

        inv_freq = 1.0 / (base ** (torch.arange(0, self.head_dim, 4, dtype=torch.float32) / (self.head_dim // 2)))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._rope_cache = {}

    def _get_rope(self, h: int, w: int, device: torch.device, dtype: torch.dtype):
        key = (h, w, device, dtype)
        cached = self._rope_cache.get(key)
        if cached is not None:
            return cached
        y = (2.0 * (torch.arange(h, device=device, dtype=torch.float32) + 0.5) / h) - 1.0
        x = (2.0 * (torch.arange(w, device=device, dtype=torch.float32) + 0.5) / w) - 1.0
        gy, gx = torch.meshgrid(y, x, indexing="ij")
        coords = torch.stack((gy, gx), dim=-1).reshape(-1, 2)
        angles = math.pi * coords[:, :, None] * self.inv_freq[None, None, :]
        angles = angles.flatten(1, 2).repeat(1, 2)
        sin = angles.sin().to(dtype=dtype)[None, None, :, :]
        cos = angles.cos().to(dtype=dtype)[None, None, :, :]
        if not torch.jit.is_tracing() and len(self._rope_cache) < 128:
            self._rope_cache[key] = (sin, cos)
        return sin, cos

    def forward(self, x: torch.Tensor, rope_pair: tuple | None = None) -> torch.Tensor:
        b, c, h, w = x.shape
        x = x + self.cpe(x)
        normalized = self.norm(x)
        q = self.query(normalized).reshape(b, self.heads, self.head_dim, h * w).transpose(-1, -2)
        pooled = self.pool(normalized)
        hk, wk = pooled.shape[-2:]
        k, v = self.key_value(pooled).reshape(b, 2, self.heads, self.head_dim, hk * wk).unbind(1)
        k, v = k.transpose(-1, -2), v.transpose(-1, -2)

        if rope_pair is not None:
            sin_q, cos_q, sin_k, cos_k = rope_pair
            if sin_q.dtype != q.dtype:
                sin_q, cos_q = sin_q.to(dtype=q.dtype), cos_q.to(dtype=q.dtype)
            if sin_k.dtype != k.dtype:
                sin_k, cos_k = sin_k.to(dtype=k.dtype), cos_k.to(dtype=k.dtype)
        else:
            sin_q, cos_q = self._get_rope(h, w, q.device, q.dtype)
            sin_k, cos_k = self._get_rope(hk, wk, k.device, k.dtype)
        q = _apply_2d_rope(q, sin_q, cos_q)
        k = _apply_2d_rope(k, sin_k, cos_k)

        value = F.scaled_dot_product_attention(q, k, v)
        value = value.transpose(-1, -2).reshape(b, self.dimension, h, w)
        proj = self.project(value)
        x = x + self.scale.to(dtype=proj.dtype) * proj
        ffn_out = self.ffn(x)
        x = x + self.ffn_scale.to(dtype=ffn_out.dtype) * ffn_out
        return x


class NextHybridBackbone(nn.Module):
    def __init__(self, config: NextConfig):
        super().__init__()
        channels = config.channels
        stem_ch = int(config.stem_channels)
        eb = bool(config.rep_extra_branches)
        self.stem = nn.Sequential(ConvBN(3, stem_ch, 3, 2), ConvBN(stem_ch, channels[0], 3, 2))
        self.down = nn.ModuleList([
            nn.Sequential(RepDWConv(a, kernel=5, stride=2, activation=True, extra_branches=eb), ConvBN(a, b, 1))
            for a, b in pairwise(channels)
        ])
        self.stages = nn.ModuleList([
            nn.Sequential(*[
                RepInvertedSpatial(
                    c, expansion=2 if i == 0 else 3, kernel=3 if i == 0 else 5, extra_branches=eb
                )
                for _ in range(depth)
            ])
            for i, (c, depth) in enumerate(zip(channels, config.depths))
        ])
        self.context = nn.ModuleList([
            PositionalPooledContext(c, config.attention_dim, config.attention_heads, stride, extra_branches=eb)
            for c, stride in zip(channels[2:], config.kv_strides)
        ])

    def forward(self, x: torch.Tensor, ropes: tuple | None = None):
        x = self.stem(x)
        maps = []
        for level, stage in enumerate(self.stages):
            if level:
                x = self.down[level - 1](x)
            x = stage(x)
            if level >= 2:
                ctx = self.context[level - 2]
                x = ctx(x, rope_pair=ropes[level - 2]) if ropes is not None else ctx(x)
            maps.append(x)
        return maps


class NextBiFPN(nn.Module):
    """Multi-scale pyramid with lossless stride-4 PixelUnshuffle injection into P3."""

    def __init__(
        self,
        channels: int,
        backbone_channels=(32, 64, 128, 256),
        extra_branches: bool = False,
        c2_out_channels: int = 0,
    ):
        super().__init__()
        c2, c3, c4, c5 = backbone_channels
        c2_red = int(c2_out_channels) if int(c2_out_channels) > 0 else (c2 // 2)
        # Lossless 2x2 space-to-depth folding of C2 (160x160 -> 80x80) at stride 8
        self.c2_reduce = ConvBN(c2, c2_red, 1)
        self.p3_in = ConvBN(c3 + c2_red * 4, channels, 1)
        self.p4_in = ConvBN(c4, channels, 1)
        self.p5_in = ConvBN(c5, channels, 1)

        self.top = nn.ModuleList([PreActPartialRepBlock(channels) for _ in range(3)])
        self.down = nn.ModuleList([
            nn.Sequential(
                RepDWConv(channels, kernel=3, stride=2, activation=True, extra_branches=extra_branches),
                ConvBN(channels, channels, 1),
            )
            for _ in range(2)
        ])
        self.bottom = nn.ModuleList([PreActPartialRepBlock(channels) for _ in range(2)])

    def forward(self, maps):
        c2, c3, c4, c5 = maps
        c2_folded = F.pixel_unshuffle(self.c2_reduce(c2), 2)
        p3_0 = self.p3_in(torch.cat((c3, c2_folded), dim=1))
        p4_0 = self.p4_in(c4)
        p5_0 = self.p5_in(c5)

        p5 = self.top[2](p5_0)
        p4 = self.top[1](p4_0 + F.interpolate(p5, size=p4_0.shape[-2:], mode="nearest"))
        p3 = self.top[0](p3_0 + F.interpolate(p4, size=p3_0.shape[-2:], mode="nearest"))

        p4_out = self.bottom[0](p4 + p4_0 + self.down[0](p3))
        p5_out = self.bottom[1](p5 + p5_0 + self.down[1](p4_out))
        return p3, p4_out, p5_out


class ProtoResBlock(nn.Module):
    """Residual RepDW5x5 + 1x1 refinement block for high-frequency prototype trunks."""

    def __init__(self, hidden: int, extra_branches: bool = False):
        super().__init__()
        self.dw = RepDWConv(hidden, kernel=5, stride=1, activation=True, extra_branches=extra_branches)
        self.pw = ConvBN(hidden, hidden, 1, activation=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pw(self.dw(x))


class NextProtoGenerator(nn.Module):
    """Multi-scale (C2 + P3 + P4 [+ P5]) prototype generator with 2nd-order 2D coordinate basis."""

    def __init__(
        self,
        c2_channels: int,
        neck_channels: int,
        hidden: int = 48,
        mask_dim: int = 32,
        use_p5: bool = False,
        const_proto: bool = False,
        proto_depth: int = 2,
        extra_branches: bool = False,
    ):
        super().__init__()
        self.detail = ConvBN(c2_channels, hidden, 1)
        self.p3_ctx = ConvBN(neck_channels, hidden, 1)
        self.p4_ctx = ConvBN(neck_channels, hidden, 1)
        if use_p5:
            self.p5_ctx = nn.Sequential(ConvBN(neck_channels, hidden, 1), nn.Conv2d(hidden, hidden, 1))
            nn.init.zeros_(self.p5_ctx[-1].weight)
            nn.init.zeros_(self.p5_ctx[-1].bias)
            self.coord_gain = nn.Parameter(torch.zeros(1, mask_dim, 1, 1))
        else:
            self.p5_ctx = None
            self.coord_gain = None
        self.const_theta = nn.Parameter(torch.zeros(1)) if const_proto else None
        refine_layers = [
            RepDWConv(hidden, kernel=5, stride=1, activation=True, extra_branches=extra_branches),
            ConvBN(hidden, hidden, 1),
            RepDWConv(hidden, kernel=5, stride=1, activation=True, extra_branches=extra_branches),
            ConvBN(hidden, hidden, 1),
        ]
        for _ in range(max(0, int(proto_depth) - 2)):
            refine_layers.append(ProtoResBlock(hidden, extra_branches=extra_branches))
        refine_layers.append(nn.Conv2d(hidden, mask_dim, 1))
        self.refine = nn.Sequential(*refine_layers)
        # 6-channel 2nd-order polynomial coordinate basis [x, y, x^2-1/3, y^2-1/3, xy, r-0.5]
        self.coord_proj = nn.Conv2d(6, mask_dim, 1, bias=False)
        nn.init.normal_(self.coord_proj.weight, std=0.02)
        self._coord_cache = {}

    def _get_coords(self, h: int, w: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        key = (h, w, device, dtype)
        cached = self._coord_cache.get(key)
        if cached is not None:
            return cached
        y = (2.0 * (torch.arange(h, device=device, dtype=torch.float32) + 0.5) / h) - 1.0
        x = (2.0 * (torch.arange(w, device=device, dtype=torch.float32) + 0.5) / w) - 1.0
        gy, gx = torch.meshgrid(y, x, indexing="ij")
        gx2 = gx.square() - (1.0 / 3.0)
        gy2 = gy.square() - (1.0 / 3.0)
        gxy = gx * gy
        gr = (gx.square() + gy.square() + 1e-6).sqrt() - 0.5
        grid = torch.stack((gx, gy, gx2, gy2, gxy, gr), dim=0).unsqueeze(0).to(dtype=dtype)
        if not torch.jit.is_tracing() and len(self._coord_cache) < 128:
            self._coord_cache[key] = grid
        return grid

    def forward(self, c2: torch.Tensor, features, coords: torch.Tensor | None = None) -> torch.Tensor:
        p3, p4, p5 = features
        h, w = c2.shape[-2:]
        p4_feat = self.p4_ctx(p4)
        if self.p5_ctx is not None:
            p4_feat = p4_feat + F.interpolate(self.p5_ctx(p5), size=p4.shape[-2:], mode="nearest")
        # Fuse P3 and P4 context at 80x80 first before upsampling once to 160x160 (saves 4x upsample memory)
        ctx_80 = self.p3_ctx(p3) + F.interpolate(p4_feat, size=p3.shape[-2:], mode="nearest")
        fused = self.detail(c2) + F.interpolate(ctx_80, size=(h, w), mode="nearest")
        visual_protos = self.refine(fused)
        if coords is None:
            coords = self._get_coords(h, w, visual_protos.device, visual_protos.dtype)
        elif coords.dtype != visual_protos.dtype:
            coords = coords.to(dtype=visual_protos.dtype)
        coord_basis = self.coord_proj(coords)
        if self.coord_gain is not None:
            coord_basis = coord_basis * (1.0 + self.coord_gain.to(dtype=coord_basis.dtype))
        raw = visual_protos + coord_basis
        if self.const_theta is not None:
            theta = self.const_theta.float()
            p_const = torch.cos(theta) * raw[:, -1:].float() + torch.sin(theta)
            return torch.cat((raw[:, :-1], p_const.to(dtype=raw.dtype)), dim=1)
        return raw


class ScaleTower(nn.Module):
    """Per-scale 2-layer RepDW5x5 tower: eliminates 16:1 P3-over-P5 gradient domination at zero extra FLOPs."""

    def __init__(self, in_channels: int, hidden_channels: int, extra_branches: bool = False):
        super().__init__()
        self.net = nn.Sequential(
            ConvBN(in_channels, hidden_channels, 1),
            RepDWConv(hidden_channels, kernel=5, stride=1, activation=True, extra_branches=extra_branches),
            ConvBN(hidden_channels, hidden_channels, 1),
            RepDWConv(hidden_channels, kernel=5, stride=1, activation=True, extra_branches=extra_branches),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class BoxAlign(nn.Module):
    """A second look at each predicted box.

    The first pass predicts a box from one location's features. This module re-samples a
    reduced feature map at nine points of that box (centre, edge midpoints, corners) and
    predicts corrections: four box deltas relative to the box size, one score-logit
    offset shared by all classes, and mask-coefficient deltas. Its last layer starts at
    zero, so grafting it onto trained weights leaves every prediction unchanged.
    """

    def __init__(self, in_channels: int, channels: int, hidden: int, mask_dim: int):
        super().__init__()
        self.reduce = nn.Conv2d(in_channels, channels, 1)
        self.mix = nn.Sequential(nn.Conv2d(9 * channels, hidden, 1), nn.SiLU(inplace=True))
        self.out = nn.Conv2d(hidden, 5 + mask_dim, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, feature: torch.Tensor, box: torch.Tensor, img_w: int, img_h: int) -> torch.Tensor:
        b, _, h, w = feature.shape
        reduced = self.reduce(feature)
        x1, y1, x2, y2 = box.float().unbind(-1)
        xc, yc = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
        px = torch.stack((xc, x1, x2, xc, xc, x1, x2, x1, x2), dim=-1)
        py = torch.stack((yc, yc, yc, y1, y2, y1, y1, y2, y2), dim=-1)
        grid = torch.stack((px * (2.0 / img_w) - 1.0, py * (2.0 / img_h) - 1.0), dim=-1)   # [B, HW, 9, 2]
        # Sample in float32: half-precision coordinates are too coarse for sub-pixel positions.
        sampled = F.grid_sample(reduced.float(), grid, mode="bilinear", padding_mode="border", align_corners=False)
        sampled = sampled.permute(0, 1, 3, 2).reshape(b, -1, h, w).to(dtype=reduced.dtype)
        return self.out(self.mix(sampled))


def _apply_dcls(cls_sub: torch.Tensor, d_cls: torch.Tensor, sign_split: bool) -> torch.Tensor:
    """Apply class-agnostic quality logit residual without lifting background classes when d_cls > 0.

    Uses the exact identity `min(d, 0) + g * max(d, 0) == d + (g - 1) * relu(d)` so CUDA ATen backward
    at zero-initialized `d_cls == 0.0` has exact unit derivative (`1.0`) instead of `clamp` dead-zone `0.0`.
    """
    if not sign_split:
        return cls_sub + d_cls
    fg_gate = torch.sigmoid(2.0 * (cls_sub.detach().float() + 2.2)).to(dtype=cls_sub.dtype)
    return cls_sub + d_cls + (fg_gate - 1.0) * F.relu(d_cls)


def _vernier_build_grids_core(
    ref_box: torch.Tensor,
    stride_vec: torch.Tensor,
    tau: torch.Tensor,
    nu: torch.Tensor,
    inv_w: float,
    inv_h: float,
    pass_idx: float,
    pass_scale: float,
):
    x1, y1, x2, y2 = ref_box.unbind(-1)
    bw = (x2 - x1).clamp(min=2.0)
    bh = (y2 - y1).clamp(min=2.0)
    step_x = (0.045 * bw).clamp(min=2.5, max=9.0) * pass_scale
    step_y = (0.045 * bh).clamp(min=2.5, max=9.0) * pass_scale
    step_ltrb = torch.stack((step_x, step_y, step_x, step_y), dim=-1)

    tx = x1[..., None, None] + tau[None, None, :, None] * bw[..., None, None]
    ty = y1[..., None, None] + tau[None, None, :, None] * bh[..., None, None]
    nx_l = (x1[..., None, None] - nu[None, None, None, :] * step_x[..., None, None]).expand(-1, -1, 3, -1)
    ny_l = ty.expand(-1, -1, -1, 5)
    nx_t = tx.expand(-1, -1, -1, 5)
    ny_t = (y1[..., None, None] - nu[None, None, None, :] * step_y[..., None, None]).expand(-1, -1, 3, -1)
    nx_r = (x2[..., None, None] + nu[None, None, None, :] * step_x[..., None, None]).expand(-1, -1, 3, -1)
    ny_b = (y2[..., None, None] + nu[None, None, None, :] * step_y[..., None, None]).expand(-1, -1, 3, -1)

    px = torch.stack((nx_l, nx_t, nx_r, nx_t), dim=2)
    py = torch.stack((ny_l, ny_t, ny_l, ny_b), dim=2)
    v_grid = torch.stack((px * inv_w - 1.0, py * inv_h - 1.0), dim=-1).reshape(
        ref_box.shape[0], ref_box.shape[1], 60, 2
    )

    xc, yc = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    gx = torch.stack((xc, x1, xc, x2, xc), dim=-1)
    gy = torch.stack((yc, yc, y1, yc, y2), dim=-1)
    g_grid = torch.stack((gx * inv_w - 1.0, gy * inv_h - 1.0), dim=-1)
    meta = torch.stack(((bw / stride_vec).log(), (bh / stride_vec).log(), torch.full_like(bw, pass_idx)), dim=-1)
    return v_grid, g_grid, step_ltrb, meta


def _solver_build_grid_meta_core(
    ref_box: torch.Tensor,
    stride_vec: torch.Tensor,
    grid_u: torch.Tensor,
    grid_v: torch.Tensor,
    inv_w: float,
    inv_h: float,
):
    x1, y1, x2, y2 = ref_box.unbind(-1)
    bw = (x2 - x1).clamp(min=2.0)
    bh = (y2 - y1).clamp(min=2.0)
    gx = x1[..., None] + grid_u[None, None, :] * bw[..., None]
    gy = y1[..., None] + grid_v[None, None, :] * bh[..., None]
    grid = torch.stack((gx * (2.0 * inv_w) - 1.0, gy * (2.0 * inv_h) - 1.0), dim=-1)
    geom_meta = torch.stack(((bw / stride_vec).log(), (bh / stride_vec).log(), bw * inv_w, bh * inv_h), dim=-1)
    return grid, geom_meta


_COMPILED_MODEL_HELPERS: dict = {}


def _get_model_grid_helpers(use_compiled: bool):
    if not use_compiled:
        return _vernier_build_grids_core, _solver_build_grid_meta_core
    if "vernier_grid" not in _COMPILED_MODEL_HELPERS:
        torch._dynamo.config.cache_size_limit = max(64, int(torch._dynamo.config.cache_size_limit))
        _COMPILED_MODEL_HELPERS["vernier_grid"] = torch.compile(_vernier_build_grids_core, dynamic=True)
        _COMPILED_MODEL_HELPERS["solver_grid"] = torch.compile(_solver_build_grid_meta_core, dynamic=True)
    return _COMPILED_MODEL_HELPERS["vernier_grid"], _COMPILED_MODEL_HELPERS["solver_grid"]


class VernierBoxAlign(nn.Module):
    """Two-pass shared-weight High-Res Vernier Edge FDR caliper.

    Samples the stride-4 ``160x160`` mask prototypes + instance-specific mask logits along a
    5-tap outward-normal Vernier ruler ``[-2, -1, 0, +1, +2] * step`` across 3 tangent points
    per edge (pooling both ``max`` for silhouette extrema and ``mean`` for edge support), plus
    5 structural box points from ``geo_feat``. Predicts a 16-bin local sub-pixel distribution
    over ``[-2*step, +2*step]`` (coarse pass -> 0.5x fine pass), plus zero-init score and
    mask-coefficient refinements. Initialised to exact 0.0 residual shift for warm grafting.
    """

    def __init__(
        self,
        in_channels: int,
        proto_dim: int,
        hidden: int = 48,
        passes: int = 2,
        max_anchors: int = 512,
        bins: int = 16,
        sign_split_dcls: bool = False,
        proto_red_dim: int = 8,
        geo_red_dim: int = 12,
        edge_dim: int = 24,
    ):
        super().__init__()
        self.passes = passes
        self.max_anchors = max_anchors
        self.bins = bins
        self.sign_split_dcls = bool(sign_split_dcls)
        self.proto_red_dim = int(proto_red_dim)
        self.geo_red_dim = int(geo_red_dim)
        self.edge_dim = int(edge_dim)
        edge_in = 2 * 5 * (2 + self.proto_red_dim)
        edge_mid = max(32, (4 * self.edge_dim) // 3) if self.edge_dim > 24 else 32
        self.proto_reduce = nn.Linear(proto_dim, self.proto_red_dim)
        self.geo_reduce = nn.Conv2d(in_channels, self.geo_red_dim, 1)
        self.edge_mlp = nn.Sequential(
            nn.Linear(edge_in, edge_mid),
            nn.SiLU(inplace=True),
            nn.Linear(edge_mid, self.edge_dim),
            nn.SiLU(inplace=True),
        )
        self.box_mlp = nn.Sequential(
            nn.Linear(4 * self.edge_dim + 5 * self.geo_red_dim + 3, hidden),
            nn.SiLU(inplace=True),
            nn.Linear(hidden, hidden),
            nn.SiLU(inplace=True),
        )
        self.vernier_dfl = nn.Linear(hidden, 4 * bins)
        self.aux_out = nn.Linear(hidden, 1 + proto_dim)

        self.register_buffer("tau", torch.tensor([0.25, 0.50, 0.75], dtype=torch.float32), persistent=False)
        self.register_buffer("nu", torch.tensor([-2.0, -1.0, 0.0, 1.0, 2.0], dtype=torch.float32), persistent=False)
        dfl_grid = torch.linspace(-2.0, 2.0, bins, dtype=torch.float32)
        self.register_buffer("dfl_grid", dfl_grid, persistent=False)

        nn.init.zeros_(self.vernier_dfl.weight)
        sym_bias = -0.5 * dfl_grid.square()
        self.vernier_dfl.bias.data.copy_(sym_bias.repeat(4))
        nn.init.zeros_(self.aux_out.weight)
        nn.init.zeros_(self.aux_out.bias)

    def _step_mlp(
        self,
        sp: torch.Tensor,
        sel_coef: torch.Tensor,
        g_samp: torch.Tensor,
        meta: torch.Tensor,
        step_ltrb: torch.Tensor,
        cur_box: torch.Tensor,
        work_dtype: torch.dtype,
    ):
        b, _, k, _ = sp.shape
        p_dim = self.proto_red_dim
        e_dim = self.edge_dim
        e_in = 2 * 5 * (2 + p_dim)
        # Zero-copy contraction directly on native [B, C, K, 60] layout (eliminates 1.5 GB/step 4D transpose copy)
        m_logit = (sp * sel_coef.transpose(1, 2).unsqueeze(-1)).sum(dim=1).reshape(b, k, 4, 3, 5, 1)
        w_pr = self.proto_reduce.weight.to(dtype=work_dtype)
        b_pr = self.proto_reduce.bias.to(dtype=work_dtype)
        p_vis = (
            (torch.matmul(w_pr, sp.to(dtype=work_dtype).flatten(2)) + b_pr[None, :, None])
            .float()
            .transpose(1, 2)
            .reshape(b, k, 4, 3, 5, p_dim)
        )
        e_tap = torch.cat((m_logit.sigmoid(), torch.tanh(0.25 * m_logit), p_vis), dim=-1)
        e_feat = torch.cat((e_tap.amax(dim=3), e_tap.mean(dim=3)), dim=-1).reshape(b, k, 4, e_in)
        e_enc = self.edge_mlp(e_feat.to(dtype=work_dtype)).reshape(b, k, 4 * e_dim)
        joint_in = torch.cat((e_enc.float(), g_samp, meta), dim=-1).to(dtype=work_dtype)
        h_vec = self.box_mlp(joint_in)
        vdfl_logits = self.vernier_dfl(h_vec).float().reshape(b, k, 4, self.bins)
        expected_nu = torch.matmul(vdfl_logits.softmax(dim=-1), self.dfl_grid)
        delta_px = expected_nu * step_ltrb
        next_box = torch.cat((cur_box[..., :2] - delta_px[..., :2], cur_box[..., 2:] + delta_px[..., 2:]), dim=-1)
        return next_box, vdfl_logits, h_vec

    def forward(
        self,
        geo_feat: torch.Tensor,
        prototypes: torch.Tensor,
        box: torch.Tensor,
        cls_logit: torch.Tensor,
        coef: torch.Tensor,
        stride: int,
        img_w: int,
        img_h: int,
        proto_vis_map: torch.Tensor | None = None,
        proto_f32: torch.Tensor | None = None,
    ):
        del proto_vis_map  # Exact bilinear commutativity applies proto_reduce after grid_sample
        b, _, h, w = geo_feat.shape
        hw = h * w
        k = min(self.max_anchors, hw)
        if k < hw:
            sel_idx = cls_logit.detach().amax(dim=-1).topk(k, dim=1).indices
            cur_box = box.gather(1, sel_idx.unsqueeze(-1).expand(-1, -1, 4))
            sel_coef = coef.detach().gather(1, sel_idx.unsqueeze(-1).expand(-1, -1, coef.shape[-1])).float()
        else:
            sel_idx = None
            cur_box = box
            sel_coef = coef.detach().float()

        geo_red = self.geo_reduce(geo_feat).float()
        if proto_f32 is None:
            proto_f32 = prototypes.float().contiguous()
        step_mlp_fn = _FAST_COMPILED.get(self, self._step_mlp)
        vdfl_list, ref_list, step_list = [], [], []
        mid_box = None
        h_vec = None

        for p in range(self.passes):
            ref_box = cur_box.detach().float()
            x1, y1, x2, y2 = ref_box.unbind(-1)
            bw = (x2 - x1).clamp(min=2.0)
            bh = (y2 - y1).clamp(min=2.0)
            pass_scale = 0.5 ** p
            step_x = (0.045 * bw).clamp(min=2.5, max=9.0) * pass_scale
            step_y = (0.045 * bh).clamp(min=2.5, max=9.0) * pass_scale
            step_ltrb = torch.stack((step_x, step_y, step_x, step_y), dim=-1)

            tx = x1[..., None, None] + self.tau[None, None, :, None] * bw[..., None, None]
            ty = y1[..., None, None] + self.tau[None, None, :, None] * bh[..., None, None]
            nx_l = (x1[..., None, None] - self.nu[None, None, None, :] * step_x[..., None, None]).expand(-1, -1, 3, -1)
            ny_l = ty.expand(-1, -1, -1, 5)
            nx_t = tx.expand(-1, -1, -1, 5)
            ny_t = (y1[..., None, None] - self.nu[None, None, None, :] * step_y[..., None, None]).expand(-1, -1, 3, -1)
            nx_r = (x2[..., None, None] + self.nu[None, None, None, :] * step_x[..., None, None]).expand(-1, -1, 3, -1)
            ny_r = ny_l
            nx_b = nx_t
            ny_b = (y2[..., None, None] + self.nu[None, None, None, :] * step_y[..., None, None]).expand(-1, -1, 3, -1)

            px = torch.stack((nx_l, nx_t, nx_r, nx_b), dim=2)
            py = torch.stack((ny_l, ny_t, ny_r, ny_b), dim=2)
            v_grid = torch.stack((px * (2.0 / img_w) - 1.0, py * (2.0 / img_h) - 1.0), dim=-1).reshape(b, k, 60, 2)

            sp = F.grid_sample(proto_f32, v_grid, mode="bilinear", padding_mode="border", align_corners=False)

            xc, yc = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
            gx = torch.stack((xc, x1, xc, x2, xc), dim=-1)
            gy = torch.stack((yc, yc, y1, yc, y2), dim=-1)
            g_grid = torch.stack((gx * (2.0 / img_w) - 1.0, gy * (2.0 / img_h) - 1.0), dim=-1)
            g_samp = (
                F.grid_sample(geo_red, g_grid, mode="bilinear", padding_mode="border", align_corners=False)
                .permute(0, 2, 3, 1)
                .reshape(b, k, 5 * self.geo_red_dim)
            )

            meta = torch.stack(((bw / stride).log(), (bh / stride).log(), torch.full_like(bw, float(p))), dim=-1)
            cur_box, vdfl_logits, h_vec = step_mlp_fn(
                sp, sel_coef, g_samp, meta, step_ltrb, cur_box, geo_feat.dtype
            )

            if self.training:
                vdfl_list.append(vdfl_logits)
                ref_list.append(ref_box)
                step_list.append(step_ltrb)
                if p == 0 and self.passes > 1:
                    mid_box = cur_box

        aux = self.aux_out(h_vec)
        d_cls = aux[..., :1].to(dtype=cls_logit.dtype)
        d_coef = aux[..., 1:].to(dtype=coef.dtype)

        if sel_idx is not None:
            box = box.scatter(1, sel_idx.unsqueeze(-1).expand(-1, -1, 4), cur_box)
            idx_cls = sel_idx.unsqueeze(-1).expand(-1, -1, cls_logit.shape[-1])
            cls_sub = cls_logit.gather(1, idx_cls)
            cls_logit = cls_logit.scatter(1, idx_cls, _apply_dcls(cls_sub, d_cls, self.sign_split_dcls))
            idx_coef = sel_idx.unsqueeze(-1).expand(-1, -1, coef.shape[-1])
            coef = coef.scatter(1, idx_coef, coef.gather(1, idx_coef) + d_coef)
            out_idx = sel_idx
        else:
            box = cur_box
            cls_logit = _apply_dcls(cls_logit, d_cls, self.sign_split_dcls)
            coef = coef + d_coef
            out_idx = torch.arange(hw, device=box.device, dtype=torch.long)[None].expand(b, -1)

        train_info = None
        if self.training:
            train_info = {
                "idx": out_idx,
                "dfl": torch.stack(vdfl_list, dim=2),
                "ref": torch.stack(ref_list, dim=2),
                "step": torch.stack(step_list, dim=2),
                "mid_box": mid_box,
            }
        return box, cls_logit, coef, train_info


class BoxProtoSolver(nn.Module):
    """Level-shared 2-pass 7x7 interior + exterior-margin prototype solver for instance mask coefficients.

    Samples the shared 160x160 `prototypes` over `[-pad_frac, 1 + pad_frac]^2` of each predicted box so
    `coef` directly observes both interior foreground prototypes (5x5 = 25 points) and immediate exterior
    background prototypes (24 perimeter/corner points where ground-truth mask is guaranteed zero), closing
    the gap toward the least-squares linear prototype oracle. Zero-initialised output layers preserve exact
    warm-checkpoint predictions at step 0.
    """

    def __init__(
        self,
        mask_dim: int = 32,
        hidden: int = 64,
        passes: int = 2,
        max_anchors: int = 512,
        pad_frac: float = 0.075,
        sign_split_dcls: bool = False,
        gs_bleed: bool = False,
    ):
        super().__init__()
        self.mask_dim = mask_dim
        self.hidden = hidden
        self.passes = passes
        self.max_anchors = max_anchors
        self.sign_split_dcls = bool(sign_split_dcls)
        self.gs_bleed = bool(gs_bleed)
        self.gs_scale = nn.Parameter(torch.zeros(passes)) if self.gs_bleed else None

        u_1d = torch.linspace(-pad_frac, 1.0 + pad_frac, 7, dtype=torch.float32)
        gy, gx = torch.meshgrid(u_1d, u_1d, indexing="ij")
        self.register_buffer("grid_u", gx.flatten(), persistent=False)
        self.register_buffer("grid_v", gy.flatten(), persistent=False)

        idx7 = torch.arange(7)
        ring_2d = (idx7[:, None] == 0) | (idx7[:, None] == 6) | (idx7[None, :] == 0) | (idx7[None, :] == 6)
        ring_f = ring_2d.flatten().float()
        core_f = (~ring_2d).flatten().float()
        ring_w = ring_f / ring_f.sum()
        core_w = core_f / core_f.sum()
        self.register_buffer("ring_w", ring_w, persistent=False)
        self.register_buffer("core_w", core_w, persistent=False)
        self.register_buffer("core_ring_w", torch.stack((core_w, ring_w), dim=-1), persistent=False)
        self.register_buffer("ring_mask", ring_f, persistent=False)
        self.register_buffer("eye3", torch.eye(3, dtype=torch.float32), persistent=False)

        chan_hid = 24
        self.chan_mlp = nn.Sequential(
            nn.Linear(49 * 2 + 2, chan_hid),
            nn.LayerNorm(chan_hid),
            nn.SiLU(inplace=True),
            nn.Linear(chan_hid, 2),
        )
        self.cross_body = nn.Sequential(
            nn.Linear(6 * mask_dim + 11, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(inplace=True),
            nn.Linear(hidden, hidden),
            nn.SiLU(inplace=True),
        )
        self.cross_coef = nn.Linear(hidden, mask_dim)
        self.cls_out = nn.Linear(hidden, 1)

        nn.init.zeros_(self.chan_mlp[-1].weight)
        nn.init.zeros_(self.chan_mlp[-1].bias)
        nn.init.zeros_(self.cross_coef.weight)
        nn.init.zeros_(self.cross_coef.bias)
        nn.init.zeros_(self.cls_out.weight)
        nn.init.zeros_(self.cls_out.bias)

    def _solver_core(
        self,
        sp_bkcp: torch.Tensor,
        cur_coef: torch.Tensor,
        geom_meta: torch.Tensor,
        lvl_vec: torch.Tensor,
    ):
        b, k, c_dim, _ = sp_bkcp.shape
        bk = b * k
        w_dt = cur_coef.dtype
        sp_flat = sp_bkcp.reshape(bk, c_dim, 49)

        mu_cr = torch.matmul(sp_bkcp, self.core_ring_w)
        mu_core = mu_cr[..., 0]
        mu_ring = mu_cr[..., 1]
        rms_p = sp_bkcp.square().mean(dim=-1).add(1e-6).sqrt()
        lvl_oh = lvl_vec[None, None].expand(b, k, 3) if lvl_vec.ndim == 1 else lvl_vec.expand(b, k, 3)

        # Exact block-matrix factorization of chan_mlp[0] (Linear 100 -> 24) avoiding [B, K, 32, 100] cat & broadcasts
        lin0 = self.chan_mlp[0]
        w0 = lin0.weight.to(dtype=w_dt)
        b0 = lin0.bias.to(dtype=w_dt)
        w_sp_t = w0[:, :49].t()
        w_m_t = w0[:, 49:98].t().unsqueeze(0)
        w_c_t = w0[:, 98:99].t()
        w_r_t = w0[:, 99:100].t()
        sp_wdt = sp_flat.to(dtype=w_dt)
        base_h0 = torch.matmul(sp_wdt, w_sp_t) + rms_p.reshape(bk, c_dim, 1).to(dtype=w_dt) * w_r_t + b0

        cross_h = None
        mid_sub = None
        for p in range(self.passes):
            c_cur = cur_coef.float()
            z_cur = torch.bmm(c_cur.reshape(bk, 1, c_dim), sp_flat).reshape(b, k, 49)
            m_cur = z_cur.sigmoid()

            m_ring_w = m_cur * self.ring_w[None, None, :]
            m_core_w = m_cur * self.core_w[None, None, :]
            g_pair = torch.bmm(
                sp_flat,
                torch.stack((m_ring_w, m_core_w), dim=-1).reshape(bk, 49, 2),
            ).reshape(b, k, c_dim, 2)
            g_bleed = g_pair[..., 0]
            m_core_mean = m_core_w.sum(dim=-1, keepdim=True)
            g_fg = g_pair[..., 1] / m_core_mean.clamp(min=1e-4)

            mw_proj = m_cur.reshape(bk, 49, 1).to(dtype=w_dt) * w_m_t
            h0 = base_h0 + torch.bmm(sp_wdt, mw_proj) + c_cur.reshape(bk, c_dim, 1).to(dtype=w_dt) * w_c_t
            chan_out = self.chan_mlp[3](self.chan_mlp[2](self.chan_mlp[1](h0))).reshape(b, k, c_dim, 2)
            dc_equiv = chan_out[..., 0]
            ctx_c = chan_out[..., 1].float()

            m_ring_mean = m_ring_w.sum(dim=-1, keepdim=True)
            m_ring_max = (m_cur * self.ring_mask[None, None, :]).amax(dim=-1, keepdim=True)
            p_flag = torch.full_like(m_core_mean, float(p))

            cross_in = torch.cat(
                (
                    c_cur,
                    mu_core,
                    mu_ring,
                    g_bleed,
                    g_fg,
                    ctx_c,
                    geom_meta,
                    lvl_oh,
                    m_core_mean,
                    m_ring_mean,
                    m_ring_max,
                    p_flag,
                ),
                dim=-1,
            ).clamp(-1e4, 1e4).to(dtype=w_dt)
            cross_h = self.cross_body(cross_in)
            dc_cross = self.cross_coef(cross_h)
            dc_total = dc_equiv + dc_cross
            if self.gs_scale is not None:
                fg_norm_sq = g_fg.square().sum(dim=-1, keepdim=True).clamp(min=1e-4)
                proj_coef = (g_bleed * g_fg).sum(dim=-1, keepdim=True) / fg_norm_sq
                d_perp = g_bleed - proj_coef * g_fg
                d_norm = d_perp.norm(dim=-1, keepdim=True)
                d_hat = d_perp / d_norm.clamp(min=1e-5)
                ring_proj_sq = torch.bmm(d_hat.reshape(bk, 1, c_dim), sp_flat).reshape(b, k, 49).square()
                ring_curv = 0.25 * (ring_proj_sq * self.ring_w[None, None, :]).sum(dim=-1, keepdim=True)
                lm_damp = (0.0625 * rms_p.square().mean(dim=-1, keepdim=True)).clamp(min=1e-4)
                delta_mm = ((d_norm / (ring_curv + lm_damp)) * d_hat).clamp(-1e4, 1e4)
                dc_total = dc_total - (self.gs_scale[p] * delta_mm).to(dtype=dc_total.dtype)
            cur_coef = cur_coef + dc_total.to(dtype=cur_coef.dtype)
            if p == 0 and self.passes > 1:
                mid_sub = cur_coef

        d_cls = self.cls_out(cross_h).to(dtype=w_dt)
        return cur_coef, mid_sub, d_cls

    def forward(
        self,
        prototypes: torch.Tensor,
        box: torch.Tensor,
        cls_logit: torch.Tensor,
        coef: torch.Tensor,
        level: int,
        stride: int,
        img_w: int,
        img_h: int,
        return_mid: bool = False,
        proto_f32_det: torch.Tensor | None = None,
    ):
        b, hw, _ = box.shape
        k = min(self.max_anchors, hw)
        if k < hw:
            sel_idx = cls_logit.detach().amax(dim=-1).topk(k, dim=1).indices
            ref_box = box.detach().gather(1, sel_idx.unsqueeze(-1).expand(-1, -1, 4)).float()
            cur_coef = coef.gather(1, sel_idx.unsqueeze(-1).expand(-1, -1, self.mask_dim))
        else:
            sel_idx = None
            ref_box = box.detach().float()
            cur_coef = coef

        x1, y1, x2, y2 = ref_box.unbind(-1)
        bw = (x2 - x1).clamp(min=2.0)
        bh = (y2 - y1).clamp(min=2.0)

        gx = x1[..., None] + self.grid_u[None, None, :] * bw[..., None]
        gy = y1[..., None] + self.grid_v[None, None, :] * bh[..., None]
        grid = torch.stack((gx * (2.0 / img_w) - 1.0, gy * (2.0 / img_h) - 1.0), dim=-1)

        if proto_f32_det is None:
            proto_f32_det = prototypes.detach().float().contiguous()
        sp = F.grid_sample(proto_f32_det, grid, mode="bilinear", padding_mode="border", align_corners=False)
        sp_bkcp = sp.permute(0, 2, 1, 3).contiguous()
        geom_meta = torch.stack(((bw / stride).log(), (bh / stride).log(), bw / img_w, bh / img_h), dim=-1)
        lvl_vec = self.eye3[level]

        core_fn = _FAST_COMPILED.get(self, self._solver_core)
        cur_coef, mid_sub, d_cls = core_fn(sp_bkcp, cur_coef, geom_meta, lvl_vec)
        d_cls = d_cls.to(dtype=cls_logit.dtype)

        coef_mid = None
        if sel_idx is not None:
            idx_cls = sel_idx.unsqueeze(-1).expand(-1, -1, cls_logit.shape[-1])
            cls_sub = cls_logit.gather(1, idx_cls)
            cls_logit = cls_logit.scatter(1, idx_cls, _apply_dcls(cls_sub, d_cls, self.sign_split_dcls))
            idx_coef = sel_idx.unsqueeze(-1).expand(-1, -1, coef.shape[-1])
            if return_mid and mid_sub is not None:
                coef_mid = coef.scatter(1, idx_coef, mid_sub)
            coef = coef.scatter(1, idx_coef, cur_coef)
        else:
            cls_logit = _apply_dcls(cls_logit, d_cls, self.sign_split_dcls)
            if return_mid and mid_sub is not None:
                coef_mid = mid_sub
            coef = cur_coef
        if return_mid:
            return cls_logit, coef, coef_mid
        return cls_logit, coef

    def forward_multi_level(
        self,
        proto_f32_det: torch.Tensor | None,
        boxes_list: list[torch.Tensor],
        logits_list: list[torch.Tensor],
        coefs_list: list[torch.Tensor],
        img_w: int,
        img_h: int,
        return_mid: bool = False,
        proto_nhwc_det: torch.Tensor | None = None,
    ):
        """Cross-level batched (P3, P4, P5) prototype solver: 3x fewer kernel launches, bit-for-bit identical math."""
        dev = boxes_list[0].device
        sel_indices, ref_boxes, cur_coefs, ks = [], [], [], []
        for l in range(3):
            hw = int(boxes_list[l].shape[1])
            kl = min(self.max_anchors, hw)
            ks.append(kl)
            if kl < hw:
                idx = logits_list[l].detach().amax(dim=-1).topk(kl, dim=1).indices
                sel_indices.append(idx)
                ref_boxes.append(boxes_list[l].detach().gather(1, idx.unsqueeze(-1).expand(-1, -1, 4)).float())
                cur_coefs.append(coefs_list[l].gather(1, idx.unsqueeze(-1).expand(-1, -1, self.mask_dim)))
            else:
                sel_indices.append(None)
                ref_boxes.append(boxes_list[l].detach().float())
                cur_coefs.append(coefs_list[l])

        k0, k1, k2 = ks
        meta_cache = getattr(self, "_ml_meta_cache", None)
        if meta_cache is None:
            meta_cache = {}
            self._ml_meta_cache = meta_cache
        m_key = (k0, k1, k2, dev)
        cached_m = meta_cache.get(m_key)
        if cached_m is None:
            strides_t = torch.tensor((8.0, 16.0, 32.0), device=dev, dtype=torch.float32)
            s_vec = torch.cat([strides_t[l : l + 1].expand(ks[l]) for l in range(3)], dim=0)[None, :]
            oh_vec = torch.cat([self.eye3[l : l + 1].expand(ks[l], 3) for l in range(3)], dim=0)[None, :, :]
            cached_m = (s_vec, oh_vec)
            if not torch.jit.is_tracing() and len(meta_cache) < 64:
                meta_cache[m_key] = cached_m
        stride_vec, lvl_oh_base = cached_m

        ref_box_all = torch.cat(ref_boxes, dim=1)
        cur_coef_all = torch.cat(cur_coefs, dim=1)
        use_comp = self in _FAST_COMPILED and dev.type == "cuda"
        _, solver_grid_fn = _get_model_grid_helpers(use_comp)
        grid_all, geom_meta_all = solver_grid_fn(
            ref_box_all, stride_vec, self.grid_u, self.grid_v, 1.0 / float(img_w), 1.0 / float(img_h)
        )

        if proto_nhwc_det is not None and dev.type == "cuda":
            from .triton_grid_sample import sample_solver_proto_bkcp_nograd

            sp_bkcp = sample_solver_proto_bkcp_nograd(proto_f32_det, grid_all, proto_nhwc_det=proto_nhwc_det)
        else:
            assert proto_f32_det is not None
            sp = F.grid_sample(proto_f32_det, grid_all, mode="bilinear", padding_mode="border", align_corners=False)
            sp_bkcp = sp.permute(0, 2, 1, 3).contiguous()
        core_fn = _FAST_COMPILED.get(self, self._solver_core)
        cur_coef_out, mid_out, d_cls_out = core_fn(sp_bkcp, cur_coef_all, geom_meta_all, lvl_oh_base)
        d_cls_out = d_cls_out.to(dtype=logits_list[0].dtype)

        d_cls_parts = d_cls_out.split(ks, dim=1)
        coef_parts = cur_coef_out.split(ks, dim=1)
        mid_parts = mid_out.split(ks, dim=1) if (return_mid and mid_out is not None) else None

        out_logits, out_coefs, out_mids = [], [], []
        for l in range(3):
            idx = sel_indices[l]
            cls_l = logits_list[l]
            coef_l = coefs_list[l]
            dc_l = d_cls_parts[l]
            cf_l = coef_parts[l]
            if idx is not None:
                idx_cls = idx.unsqueeze(-1).expand(-1, -1, cls_l.shape[-1])
                cls_sub = cls_l.gather(1, idx_cls)
                cls_l = cls_l.scatter(1, idx_cls, _apply_dcls(cls_sub, dc_l, self.sign_split_dcls))
                idx_cf = idx.unsqueeze(-1).expand(-1, -1, coef_l.shape[-1])
                if mid_parts is not None:
                    out_mids.append(coef_l.scatter(1, idx_cf, mid_parts[l]))
                coef_l = coef_l.scatter(1, idx_cf, cf_l)
            else:
                cls_l = _apply_dcls(cls_l, dc_l, self.sign_split_dcls)
                if mid_parts is not None:
                    out_mids.append(mid_parts[l])
                coef_l = cf_l
            out_logits.append(cls_l)
            out_coefs.append(coef_l)
        return out_logits, out_coefs, out_mids


class NextHeadBranch(nn.Module):
    """Scale-decoupled classification, DFL+offset box regression, and coordinate-conditioned mask coefficients."""

    def __init__(
        self,
        config: NextConfig,
        include_towers: bool = True,
        box_align: int = 0,
        vernier_align: int = 0,
        box_proto_coef: int = 0,
    ):
        super().__init__()
        self.num_classes = config.num_classes
        self.reg_max = config.reg_max
        self.mask_dim = config.mask_dim
        self.include_towers = include_towers
        self.post_geom_coef = config.post_geom_coef
        self.enable_denoise_funnel = False
        c_in = config.neck
        c_hid = config.head_dim
        c_coef = config.coef_hidden

        if include_towers:
            eb = bool(config.rep_extra_branches)
            self.cls_towers = nn.ModuleList([ScaleTower(c_in, c_hid, extra_branches=eb) for _ in range(3)])
            self.geo_towers = nn.ModuleList([ScaleTower(c_in, c_hid, extra_branches=eb) for _ in range(3)])
        else:
            self.cls_towers = None
            self.geo_towers = None

        self.cls_preds = nn.ModuleList([nn.Conv2d(c_hid, self.num_classes, 1) for _ in range(3)])
        self.box_dfl = nn.ModuleList([nn.Conv2d(c_hid, 4 * self.reg_max, 1) for _ in range(3)])
        self.box_scale = nn.Parameter(torch.ones(3, 1, 4))

        # Additive bottleneck coefficient fusion (avoids materializing a 234-ch tensor at 80x80)
        self.coef_cls = nn.ModuleList([nn.Conv2d(c_hid, c_coef, 1, bias=False) for _ in range(3)])
        self.coef_geo = nn.ModuleList([nn.Conv2d(c_hid, c_coef, 1, bias=False) for _ in range(3)])
        self.coef_proto = nn.ModuleList([nn.Conv2d(self.mask_dim, c_coef, 1, bias=False) for _ in range(3)])
        self.coef_geom = nn.ModuleList([nn.Conv2d(10, c_coef, 1, bias=False) for _ in range(3)])
        self.coef_bn = nn.ModuleList([nn.BatchNorm2d(c_coef, eps=1e-3, momentum=0.03) for _ in range(3)])
        self.coef_spatial = nn.ModuleList(
            [
                nn.Sequential(
                    ConvBN(c_coef, c_coef, 3, groups=c_coef, activation=True),
                    nn.Conv2d(c_coef, c_coef, 1, bias=True),
                )
                for _ in range(3)
            ]
        )
        self.coef_out = nn.ModuleList([nn.Conv2d(c_coef, self.mask_dim, 1) for _ in range(3)])
        self.cls_align = nn.ModuleList([nn.Conv2d(c_coef, c_hid, 1) for _ in range(3)])
        self.geo_align = nn.ModuleList([nn.Conv2d(c_coef, c_hid, 1) for _ in range(3)])
        self.box_refine = nn.ModuleList([nn.Conv2d(c_coef, 4, 1) for _ in range(3)])
        self.box_align = (
            nn.ModuleList([BoxAlign(c_hid, box_align, config.box_align_hidden, self.mask_dim) for _ in range(3)])
            if box_align > 0 else None
        )
        self.vernier_align = (
            nn.ModuleList(
                [
                    VernierBoxAlign(
                        c_hid,
                        self.mask_dim,
                        hidden=vernier_align,
                        passes=config.vernier_passes,
                        max_anchors=max_k,
                        sign_split_dcls=config.sign_split_dcls,
                        proto_red_dim=config.vernier_proto_dim,
                        geo_red_dim=config.vernier_geo_dim,
                        edge_dim=config.vernier_edge_dim,
                    )
                    for max_k in (512, 512, 512)
                ]
            )
            if vernier_align > 0
            else None
        )
        self.box_proto_solver = (
            BoxProtoSolver(
                self.mask_dim,
                hidden=box_proto_coef,
                passes=2,
                max_anchors=512,
                sign_split_dcls=config.sign_split_dcls,
                gs_bleed=config.gs_bleed,
            )
            if box_proto_coef > 0
            else None
        )
        self.coef_neg_out = (
            nn.ModuleList([nn.Conv2d(c_coef, self.mask_dim, 1) for _ in range(3)])
            if config.dual_silu_coef
            else None
        )
        self.post_coef_geom = (
            nn.ModuleList([nn.Linear(10, self.mask_dim) for _ in range(3)])
            if config.post_geom_coef
            else None
        )
        self.scale_max = config.box_scale_max or (4.0, 4.0, 4.0)

        self.register_buffer("dfl_proj", torch.arange(self.reg_max, dtype=torch.float32), persistent=False)
        self._grid_cache = {}
        self._reset_parameters()

    def _reset_parameters(self):
        prior_bias = math.log(0.01 / 0.99)
        for cls_pred in self.cls_preds:
            nn.init.normal_(cls_pred.weight, std=0.01)
            nn.init.constant_(cls_pred.bias, prior_bias)
        for dfl_pred in self.box_dfl:
            nn.init.zeros_(dfl_pred.weight)
            bias = torch.zeros(4, self.reg_max)
            bias[:, 1] = 1.0
            bias[:, 2] = 2.0
            bias[:, 3] = 1.0
            dfl_pred.bias.data.copy_(bias.flatten())
        for sp in self.coef_spatial:
            nn.init.zeros_(sp[-1].weight)
            nn.init.zeros_(sp[-1].bias)
        for align in self.cls_align:
            nn.init.zeros_(align.weight)
            nn.init.zeros_(align.bias)
        for align in self.geo_align:
            nn.init.zeros_(align.weight)
            nn.init.zeros_(align.bias)
        for ref in self.box_refine:
            nn.init.zeros_(ref.weight)
            nn.init.zeros_(ref.bias)
        if self.coef_neg_out is not None:
            for cno in self.coef_neg_out:
                nn.init.zeros_(cno.weight)
                nn.init.zeros_(cno.bias)
        if self.post_coef_geom is not None:
            for pg in self.post_coef_geom:
                nn.init.zeros_(pg.weight)
                nn.init.zeros_(pg.bias)

    @staticmethod
    def _encode_box_geom(bx: torch.Tensor, xa: torch.Tensor, ya: torch.Tensor, img_w: int, img_h: int) -> torch.Tensor:
        xc = 2.0 * (0.5 * (bx[..., 0:1] + bx[..., 2:3])) / img_w - 1.0
        yc = 2.0 * (0.5 * (bx[..., 1:2] + bx[..., 3:4])) / img_h - 1.0
        bw = ((bx[..., 2:3] - bx[..., 0:1]) / img_w).clamp(min=1e-3, max=2.0)
        bh = ((bx[..., 3:4] - bx[..., 1:2]) / img_h).clamp(min=1e-3, max=2.0)
        xc2 = xc.square() - (1.0 / 3.0)
        yc2 = yc.square() - (1.0 / 3.0)
        xcyc = xc * yc
        area = (bw * bh).sqrt()
        return torch.cat((xa, ya, xc, yc, bw, bh, xc2, yc2, xcyc, area), dim=-1)

    def _get_grid(self, h: int, w: int, stride: int, device: torch.device):
        key = (h, w, stride, device)
        cached = self._grid_cache.get(key)
        if cached is not None:
            return cached
        y, x = torch.meshgrid(
            torch.arange(h, device=device, dtype=torch.float32),
            torch.arange(w, device=device, dtype=torch.float32),
            indexing="ij",
        )
        center = (torch.stack((x, y), dim=-1).reshape(-1, 2) + 0.5) * stride
        strides = torch.full_like(center[:, :1], float(stride))
        img_h, img_w = h * stride, w * stride
        xa = (2.0 * center[:, 0] / img_w - 1.0)[None, :, None]
        ya = (2.0 * center[:, 1] / img_h - 1.0)[None, :, None]
        if not torch.jit.is_tracing() and len(self._grid_cache) < 256:
            self._grid_cache[key] = (center, strides, xa, ya)
        return center, strides, xa, ya

    @staticmethod
    def _run_dual_tower(cls_t: ScaleTower, geo_t: ScaleTower, feature: torch.Tensor):
        if cls_t.net[1].reparam is not None or not isinstance(cls_t.net[0][1], nn.BatchNorm2d):
            return cls_t(feature), geo_t(feature)
        c_hid = cls_t.net[0][0].out_channels
        w0 = torch.cat((cls_t.net[0][0].weight, geo_t.net[0][0].weight), dim=0)
        u0_c, u0_g = F.conv2d(feature, w0, None).split(c_hid, dim=1)
        x0 = torch.cat((cls_t.net[0][2](cls_t.net[0][1](u0_c)), geo_t.net[0][2](geo_t.net[0][1](u0_g))), dim=1)

        w1 = torch.cat((cls_t.net[1]._effective_weight(), geo_t.net[1]._effective_weight()), dim=0)
        u1_c, u1_g = F.conv2d(x0, w1, None, stride=1, padding=2, groups=2 * c_hid).split(c_hid, dim=1)
        x1_c = cls_t.net[1].activation(cls_t.net[1].bn(u1_c))
        x1_g = geo_t.net[1].activation(geo_t.net[1].bn(u1_g))

        u2_c = F.conv2d(x1_c, cls_t.net[2][0].weight, None)
        u2_g = F.conv2d(x1_g, geo_t.net[2][0].weight, None)
        x2 = torch.cat((cls_t.net[2][2](cls_t.net[2][1](u2_c)), geo_t.net[2][2](geo_t.net[2][1](u2_g))), dim=1)

        w3 = torch.cat((cls_t.net[3]._effective_weight(), geo_t.net[3]._effective_weight()), dim=0)
        u3_c, u3_g = F.conv2d(x2, w3, None, stride=1, padding=2, groups=2 * c_hid).split(c_hid, dim=1)
        cls_feat = cls_t.net[3].activation(cls_t.net[3].bn(u3_c))
        geo_feat = geo_t.net[3].activation(geo_t.net[3].bn(u3_g))
        return cls_feat, geo_feat

    def _dense_level(
        self,
        level: int,
        feature: torch.Tensor,
        pooled_proto_in: torch.Tensor,
        center: torch.Tensor,
        xa_base: torch.Tensor,
        ya_base: torch.Tensor,
        shared_pair: tuple[torch.Tensor, torch.Tensor] | None,
    ):
        stride = 8 << level
        if shared_pair is not None:
            cls_feat, geo_feat = shared_pair
        else:
            cls_feat, geo_feat = self._run_dual_tower(self.cls_towers[level], self.geo_towers[level], feature)

        b, _, h, w = feature.shape
        img_h, img_w = h * stride, w * stride
        c_coef = self.coef_out[level].in_channels
        c_dfl = 4 * self.reg_max

        # Horizontally fused cls_feat readout: [coef_cls, cls_preds] in a single 1x1 conv
        w_cls_ro = torch.cat((self.coef_cls[level].weight, self.cls_preds[level].weight), dim=0)
        b_cls_ro = F.pad(self.cls_preds[level].bias, (c_coef, 0))
        coef_cc, cls_0 = F.conv2d(cls_feat, w_cls_ro, b_cls_ro).split((c_coef, self.num_classes), dim=1)

        # Horizontally fused geo_feat readout: [box_dfl, coef_geo(, vernier.geo_reduce)] in a single 1x1 conv
        if self.vernier_align is not None:
            gr = self.vernier_align[level].geo_reduce
            g_red_c = gr.out_channels
            w_geo_ro = torch.cat((self.box_dfl[level].weight, self.coef_geo[level].weight, gr.weight), dim=0)
            b_geo_ro = torch.cat((self.box_dfl[level].bias, self.box_dfl[level].bias.new_zeros(c_coef), gr.bias), dim=0)
            dfl_0, coef_cg, geo_red_raw = F.conv2d(geo_feat, w_geo_ro, b_geo_ro).split((c_dfl, c_coef, g_red_c), dim=1)
        else:
            w_geo_ro = torch.cat((self.box_dfl[level].weight, self.coef_geo[level].weight), dim=0)
            b_geo_ro = F.pad(self.box_dfl[level].bias, (0, c_coef))
            dfl_0, coef_cg = F.conv2d(geo_feat, w_geo_ro, b_geo_ro).split((c_dfl, c_coef), dim=1)
            geo_red_raw = None

        dfl_0_flat = dfl_0.flatten(2).transpose(1, 2)
        scale = self.box_scale[level].clamp(min=0.2, max=self.scale_max[level])
        dfl_0_prob = dfl_0_flat.float().reshape(b, h * w, 4, self.reg_max).softmax(dim=-1)
        dist_0 = torch.matmul(dfl_0_prob, self.dfl_proj) * scale

        distance_0 = dist_0 * stride
        box_0 = torch.cat((center[None] - distance_0[..., :2], center[None] + distance_0[..., 2:]), dim=-1)

        with torch.no_grad():
            xa = xa_base.expand(b, -1, 1)
            ya = ya_base.expand(b, -1, 1)
            geom_0 = self._encode_box_geom(box_0.detach(), xa, ya, img_w, img_h)
            geom_map = geom_0.transpose(1, 2).reshape(b, 10, h, w).to(dtype=cls_feat.dtype)

        pooled_proto = F.avg_pool2d(pooled_proto_in, 2, 2)
        coef_sum = coef_cc + coef_cg + self.coef_proto[level](pooled_proto) + self.coef_geom[level](geom_map)
        if self.coef_neg_out is not None:
            u_coef = self.coef_bn[level](coef_sum)
            coef_hid = F.silu(u_coef)
            coef_neg = self.coef_neg_out[level](F.silu(u_coef.neg()))
            coef_hid = coef_hid + self.coef_spatial[level](coef_hid)
        else:
            coef_neg = None
            coef_hid = F.silu(self.coef_bn[level](coef_sum), inplace=True)
            coef_hid = coef_hid + self.coef_spatial[level](coef_hid)

        w_cls = self.cls_preds[level].weight[:, :, 0, 0].float()
        w_ca = self.cls_align[level].weight[:, :, 0, 0].float()
        b_ca = self.cls_align[level].bias.float()
        w_cls_ca = torch.matmul(w_cls, w_ca)[:, :, None, None]
        b_cls_ca = torch.matmul(w_cls, b_ca)

        w_bd = self.box_dfl[level].weight[:, :, 0, 0].float()
        w_ga = self.geo_align[level].weight[:, :, 0, 0].float()
        b_ga = self.geo_align[level].bias.float()
        w_bd_ga = torch.matmul(w_bd, w_ga)[:, :, None, None]
        b_bd_ga = torch.matmul(w_bd, b_ga)

        # Horizontally fused coef_hid / align_in readout (1 single 1x1 conv instead of 4 separate convs)
        if self.post_geom_coef:
            w_cr = torch.cat(
                (self.coef_out[level].weight.float(), w_cls_ca, w_bd_ga, self.box_refine[level].weight.float()), dim=0
            ).to(dtype=coef_hid.dtype)
            b_cr = torch.cat(
                (self.coef_out[level].bias.float(), b_cls_ca, b_bd_ga, self.box_refine[level].bias.float()), dim=0
            ).to(dtype=coef_hid.dtype)
            coef_raw, cls_al, dfl_al, ref_raw = F.conv2d(coef_hid, w_cr, b_cr).split(
                (self.mask_dim, self.num_classes, c_dfl, 4), dim=1
            )
        else:
            coef_raw = self.coef_out[level](coef_hid)
            align_in = coef_hid.detach()
            w_al = torch.cat((w_cls_ca, w_bd_ga, self.box_refine[level].weight.float()), dim=0).to(dtype=align_in.dtype)
            b_al = torch.cat((b_cls_ca, b_bd_ga, self.box_refine[level].bias.float()), dim=0).to(dtype=align_in.dtype)
            cls_al, dfl_al, ref_raw = F.conv2d(align_in, w_al, b_al).split((self.num_classes, c_dfl, 4), dim=1)

        if coef_neg is not None:
            coef_raw = coef_raw + coef_neg
        coef = coef_raw.flatten(2).transpose(1, 2)
        cls_logit = (cls_0 + cls_al).flatten(2).transpose(1, 2)
        dfl_raw = dfl_0 + dfl_al
        dfl_flat = dfl_raw.flatten(2).transpose(1, 2)

        dfl_prob = dfl_flat.float().reshape(b, h * w, 4, self.reg_max).softmax(dim=-1)
        dist = torch.matmul(dfl_prob, self.dfl_proj) * scale
        fine_offset = torch.tanh(ref_raw.flatten(2).transpose(1, 2).float())
        distance = (dist + fine_offset) * stride
        box = torch.cat((center[None] - distance[..., :2], center[None] + distance[..., 2:]), dim=-1)
        return cls_feat, geo_feat, pooled_proto, cls_logit, dfl_flat, coef, box, geom_0, xa, ya, geo_red_raw

    def _run_vernier_multi_level(
        self,
        geo_reds: list[torch.Tensor],
        proto_f32: torch.Tensor | None,
        boxes: list[torch.Tensor],
        logits: list[torch.Tensor],
        coefs: list[torch.Tensor],
        img_w: int,
        img_h: int,
        work_dtype: torch.dtype,
        proto_nhwc: torch.Tensor | None = None,
    ):
        """Cross-level batched Vernier caliper: 2 proto grid_sample calls/step instead of 6 (0.000% math diff)."""
        b = boxes[0].shape[0]
        dev = boxes[0].device
        va0 = self.vernier_align[0]
        passes = va0.passes

        sel_indices, cur_boxes, sel_coefs, ks, hws = [], [], [], [], []
        geo_red_f32 = [gr.float() for gr in geo_reds]
        for l in range(3):
            va = self.vernier_align[l]
            hw = int(boxes[l].shape[1])
            hws.append(hw)
            kl = min(va.max_anchors, hw)
            ks.append(kl)
            if kl < hw:
                idx = logits[l].detach().amax(dim=-1).topk(kl, dim=1).indices
                sel_indices.append(idx)
                cur_boxes.append(boxes[l].gather(1, idx.unsqueeze(-1).expand(-1, -1, 4)))
                sel_coefs.append(coefs[l].detach().gather(1, idx.unsqueeze(-1).expand(-1, -1, coefs[l].shape[-1])).float())
            else:
                sel_indices.append(None)
                cur_boxes.append(boxes[l])
                sel_coefs.append(coefs[l].detach().float())

        k0, k1, k2 = ks
        k_tot = k0 + k1 + k2
        v_cache = getattr(self, "_vernier_meta_cache", None)
        if v_cache is None:
            v_cache = {}
            self._vernier_meta_cache = v_cache
        v_key = (k0, k1, k2, dev)
        cached_v = v_cache.get(v_key)
        if cached_v is None:
            strides_t = torch.tensor((8.0, 16.0, 32.0), device=dev, dtype=torch.float32)
            s_vec = torch.cat([strides_t[l : l + 1].expand(ks[l]) for l in range(3)], dim=0)[None, :]
            slots_1d = torch.arange(k_tot, device=dev, dtype=torch.int32)[None, :]
            cached_v = (s_vec, slots_1d)
            if not torch.jit.is_tracing() and len(v_cache) < 64:
                v_cache[v_key] = cached_v
        stride_vec, slots_base = cached_v

        use_comp = va0 in _FAST_COMPILED and dev.type == "cuda"
        vernier_grid_fn, _ = _get_model_grid_helpers(use_comp)
        step_mlp_fns = [_FAST_COMPILED.get(self.vernier_align[l], self.vernier_align[l]._step_mlp) for l in range(3)]
        inv_w = 2.0 / float(img_w)
        inv_h = 2.0 / float(img_h)

        vdfl_lists = [[], [], []]
        ref_lists = [[], [], []]
        step_lists = [[], [], []]
        mid_boxes = [None, None, None]
        h_vecs = [None, None, None]

        for p in range(passes):
            ref_boxes = [cb.detach().float() for cb in cur_boxes]
            ref_all = torch.cat(ref_boxes, dim=1)
            v_grid_all, g_grid_all, step_all, meta_all = vernier_grid_fn(
                ref_all, stride_vec, va0.tau, va0.nu, inv_w, inv_h, float(p), 0.5 ** p
            )
            if proto_nhwc is not None and dev.type == "cuda":
                from .triton_grid_sample import sample_vernier_proto_border

                sp_all = sample_vernier_proto_border(proto_f32, v_grid_all, proto_nhwc=proto_nhwc)
            else:
                assert proto_f32 is not None
                sp_all = F.grid_sample(proto_f32, v_grid_all, mode="bilinear", padding_mode="border", align_corners=False)
            sp_parts = sp_all.split(ks, dim=2)
            gg_parts = g_grid_all.split(ks, dim=1)
            st_parts = step_all.split(ks, dim=1)
            mt_parts = meta_all.split(ks, dim=1)

            for l in range(3):
                g_dim_l = self.vernier_align[l].geo_red_dim
                g_samp_l = (
                    F.grid_sample(geo_red_f32[l], gg_parts[l], mode="bilinear", padding_mode="border", align_corners=False)
                    .permute(0, 2, 3, 1)
                    .reshape(b, ks[l], 5 * g_dim_l)
                )
                cur_boxes[l], vdfl_l, h_vecs[l] = step_mlp_fns[l](
                    sp_parts[l], sel_coefs[l], g_samp_l, mt_parts[l], st_parts[l], cur_boxes[l], work_dtype
                )
                if self.training:
                    vdfl_lists[l].append(vdfl_l)
                    ref_lists[l].append(ref_boxes[l])
                    step_lists[l].append(st_parts[l])
                    if p == 0 and passes > 1:
                        mid_boxes[l] = cur_boxes[l]

        out_boxes, out_logits, out_coefs = [], [], []
        v_indices, v_dfls, v_refs, v_steps, v_mids = [], [], [], [], []
        anc_off = 0
        for l in range(3):
            va = self.vernier_align[l]
            aux = va.aux_out(h_vecs[l])
            d_cls = aux[..., :1].to(dtype=logits[l].dtype)
            d_coef = aux[..., 1:].to(dtype=coefs[l].dtype)
            idx = sel_indices[l]
            if idx is not None:
                b_l = boxes[l].scatter(1, idx.unsqueeze(-1).expand(-1, -1, 4), cur_boxes[l])
                idx_cls = idx.unsqueeze(-1).expand(-1, -1, logits[l].shape[-1])
                cls_sub = logits[l].gather(1, idx_cls)
                c_l = logits[l].scatter(1, idx_cls, _apply_dcls(cls_sub, d_cls, va.sign_split_dcls))
                idx_cf = idx.unsqueeze(-1).expand(-1, -1, coefs[l].shape[-1])
                cf_l = coefs[l].scatter(1, idx_cf, coefs[l].gather(1, idx_cf) + d_coef)
                out_idx = idx
            else:
                b_l = cur_boxes[l]
                c_l = _apply_dcls(logits[l], d_cls, va.sign_split_dcls)
                cf_l = coefs[l] + d_coef
                out_idx = torch.arange(hws[l], device=dev, dtype=torch.long)[None].expand(b, -1)
            out_boxes.append(b_l)
            out_logits.append(c_l)
            out_coefs.append(cf_l)
            if self.training:
                v_indices.append(out_idx + anc_off)
                v_dfls.append(torch.stack(vdfl_lists[l], dim=2))
                v_refs.append(torch.stack(ref_lists[l], dim=2))
                v_steps.append(torch.stack(step_lists[l], dim=2))
                if mid_boxes[l] is not None:
                    v_mids.append(mid_boxes[l])
            anc_off += hws[l]

        train_pack = None
        if self.training:
            vernier_slot = torch.full((b, anc_off), -1, device=dev, dtype=torch.int32)
            vernier_slot.scatter_(1, torch.cat(v_indices, dim=1), slots_base.expand(b, -1))
            train_pack = {
                "vernier_slot": vernier_slot,
                "vernier_dfl": torch.cat(v_dfls, dim=1),
                "vernier_ref": torch.cat(v_refs, dim=1),
                "vernier_step": torch.cat(v_steps, dim=1),
            }
            if v_mids:
                train_pack["vernier_mid_boxes"] = torch.cat(v_mids, dim=1)
        return out_boxes, out_logits, out_coefs, train_pack

    @staticmethod
    def _pack_per_image_slots(
        cand_gt_idx: torch.Tensor,
        gt_batch: torch.Tensor,
        syn_weights: torch.Tensor,
        batch_size: int,
        k_slots: int,
    ):
        """Vectorized [G_sub] -> [B, K_slots] packer with 2x multi-realization tiling for sparse images."""
        dev = gt_batch.device
        if cand_gt_idx.numel() > 0:
            cand_gt_idx = cand_gt_idx[syn_weights[cand_gt_idx] > 0.0]
        m = int(cand_gt_idx.numel())
        if m == 0:
            return (
                torch.zeros((batch_size, k_slots), device=dev, dtype=torch.long),
                torch.zeros((batch_size, k_slots), device=dev, dtype=torch.bool),
                torch.zeros((batch_size, k_slots), device=dev, dtype=torch.float32),
            )
        if m > 384:
            top_sel = (syn_weights[cand_gt_idx] + 0.05 * torch.rand(m, device=dev)).topk(384).indices
            cand_gt_idx = cand_gt_idx[top_sel]
        else:
            cand_gt_idx = cand_gt_idx[torch.randperm(m, device=dev)]
        tiled_gt = torch.cat((cand_gt_idx, cand_gt_idx), dim=0)
        b_vec = gt_batch[tiled_gt]
        same_b = b_vec[:, None] == b_vec[None, :]
        rank = torch.tril(same_b, diagonal=-1).sum(dim=1)
        keep = rank < k_slots
        slot_gt = torch.zeros((batch_size, k_slots), device=dev, dtype=torch.long)
        valid = torch.zeros((batch_size, k_slots), device=dev, dtype=torch.bool)
        w_slot = torch.zeros((batch_size, k_slots), device=dev, dtype=torch.float32)
        b_k = b_vec[keep]
        r_k = rank[keep]
        g_k = tiled_gt[keep]
        slot_gt[b_k, r_k] = g_k
        valid[b_k, r_k] = True
        w_slot[b_k, r_k] = syn_weights[g_k]
        return slot_gt, valid, w_slot

    def forward_denoising_queries(
        self,
        gt_boxes: torch.Tensor,
        gt_batch: torch.Tensor,
        matched_anc: torch.Tensor,
        syn_weights: torch.Tensor,
        proto_f32_det: torch.Tensor,
        geo_reds_det: list[torch.Tensor],
        coefs_pre_det: torch.Tensor,
        hws: tuple[int, int, int],
        img_w: int,
        img_h: int,
        work_dtype: torch.dtype,
    ) -> dict:
        """Zero-inference-cost Perturbed-Box Denoising Funnel through shared VernierBoxAlign & BoxProtoSolver."""
        b = int(proto_f32_det.shape[0])
        dev = proto_f32_det.device
        eff_dtype = work_dtype if torch.is_autocast_enabled(dev.type) else torch.float32
        hw0, hw1, _ = hws
        lvl_g = (matched_anc >= hw0).long() + (matched_anc >= (hw0 + hw1)).long()
        inv_w2 = 2.0 / float(img_w)
        inv_h2 = 2.0 / float(img_h)
        out_dn: dict = {}

        if self.vernier_align is not None and len(geo_reds_det) == 3:
            k_vl = 6
            v_packs = []
            for l in range(3):
                idx_l = (lvl_g == l).nonzero(as_tuple=False).squeeze(-1)
                if idx_l.numel() == 0:
                    continue
                slot_gt, valid_bk, w_bk = self._pack_per_image_slots(idx_l, gt_batch, syn_weights, b, k_vl)
                if not bool(valid_bk.any()):
                    continue
                va = self.vernier_align[l]
                stride_l = float(8 << l)
                stride_vec = torch.full((1, k_vl), stride_l, device=dev, dtype=torch.float32)
                gt_bk = gt_boxes[slot_gt].float()
                anc_bk = matched_anc[slot_gt]
                c0_bk = coefs_pre_det.gather(1, anc_bk.unsqueeze(-1).expand(-1, -1, self.mask_dim)).float()

                x1, y1, x2, y2 = gt_bk.unbind(-1)
                bw0 = (x2 - x1).clamp(min=2.0)
                bh0 = (y2 - y1).clamp(min=2.0)
                st0_x = (0.045 * bw0).clamp(min=2.5, max=9.0)
                st0_y = (0.045 * bh0).clamp(min=2.5, max=9.0)
                u_jit = torch.empty_like(gt_bk).uniform_(-1.75, 1.75)
                nx1 = (x1 - u_jit[..., 0] * st0_x).clamp(0.0, float(img_w) - 2.0)
                ny1 = (y1 - u_jit[..., 1] * st0_y).clamp(0.0, float(img_h) - 2.0)
                nx2 = torch.maximum((x2 + u_jit[..., 2] * st0_x).clamp(2.0, float(img_w)), nx1 + 2.0)
                ny2 = torch.maximum((y2 + u_jit[..., 3] * st0_y).clamp(2.0, float(img_h)), ny1 + 2.0)
                cur_b = torch.stack((nx1, ny1, nx2, ny2), dim=-1)

                vdfls, refs, steps = [], [], []
                mid_b = None
                gr_f32 = geo_reds_det[l].float()
                for p in range(va.passes):
                    ref_b = cur_b.detach().float()
                    v_grid, g_grid, st_ltrb, meta = _vernier_build_grids_core(
                        ref_b, stride_vec, va.tau, va.nu, inv_w2, inv_h2, float(p), 0.5 ** p
                    )
                    sp = F.grid_sample(proto_f32_det, v_grid, mode="bilinear", padding_mode="border", align_corners=False)
                    g_samp = (
                        F.grid_sample(gr_f32, g_grid, mode="bilinear", padding_mode="border", align_corners=False)
                        .permute(0, 2, 3, 1)
                        .reshape(b, k_vl, 5 * va.geo_red_dim)
                    )
                    cur_b, vdfl_p, _ = va._step_mlp(sp, c0_bk, g_samp, meta, st_ltrb, cur_b, eff_dtype)
                    vdfls.append(vdfl_p)
                    refs.append(ref_b)
                    steps.append(st_ltrb)
                    if p == 0 and va.passes > 1:
                        mid_b = cur_b
                v_packs.append(
                    {
                        "gt_idx": slot_gt,
                        "valid": valid_bk,
                        "weight": w_bk,
                        "gt_box": gt_bk,
                        "final_box": cur_b,
                        "mid_box": mid_b,
                        "vdfl": torch.stack(vdfls, dim=2),
                        "ref": torch.stack(refs, dim=2),
                        "step": torch.stack(steps, dim=2),
                    }
                )
            if v_packs:
                out_dn["vernier"] = v_packs

        if self.box_proto_solver is not None:
            k_sol = 10
            all_idx = torch.arange(gt_boxes.shape[0], device=dev, dtype=torch.long)
            slot_s, valid_s, w_s = self._pack_per_image_slots(all_idx, gt_batch, syn_weights, b, k_sol)
            if bool(valid_s.any()):
                solver = self.box_proto_solver
                gt_s = gt_boxes[slot_s].float()
                anc_s = matched_anc[slot_s]
                lvl_s = lvl_g[slot_s]
                c0_s = coefs_pre_det.gather(1, anc_s.unsqueeze(-1).expand(-1, -1, self.mask_dim)).to(dtype=eff_dtype)
                x1, y1, x2, y2 = gt_s.unbind(-1)
                bw_s = (x2 - x1).clamp(min=2.0)
                bh_s = (y2 - y1).clamp(min=2.0)
                u_s = torch.empty_like(gt_s).uniform_(-0.06, 0.06)
                sx1 = (x1 + u_s[..., 0] * bw_s).clamp(0.0, float(img_w) - 2.0)
                sy1 = (y1 + u_s[..., 1] * bh_s).clamp(0.0, float(img_h) - 2.0)
                sx2 = torch.maximum((x2 + u_s[..., 2] * bw_s).clamp(2.0, float(img_w)), sx1 + 2.0)
                sy2 = torch.maximum((y2 + u_s[..., 3] * bh_s).clamp(2.0, float(img_h)), sy1 + 2.0)
                ref_s = torch.stack((sx1, sy1, sx2, sy2), dim=-1)
                stride_s = (8 << lvl_s).float()
                lvl_oh = solver.eye3[lvl_s]
                grid_s, geom_s = _solver_build_grid_meta_core(
                    ref_s, stride_s, solver.grid_u, solver.grid_v, 1.0 / float(img_w), 1.0 / float(img_h)
                )
                sp_s = F.grid_sample(proto_f32_det, grid_s, mode="bilinear", padding_mode="border", align_corners=False)
                sp_bkcp = sp_s.permute(0, 2, 1, 3).contiguous()
                coef_dn, mid_dn, _ = solver._solver_core(sp_bkcp, c0_s, geom_s, lvl_oh)
                out_dn["solver"] = {
                    "gt_idx": slot_s,
                    "valid": valid_s,
                    "weight": w_s,
                    "coef": coef_dn.float(),
                    "mid_coef": mid_dn.float() if mid_dn is not None else None,
                }
        return out_dn

    def forward(self, features, prototypes: torch.Tensor, shared_towers=None):
        logits, boxes, raw_dfls, coefficients, points, strides = [], [], [], [], [], []
        geo_reds, geom_zeros, xas, yas = [], [], [], []
        tower_feats = []
        hws_lvl = []

        proto_f32 = None
        proto_f32_det = None
        proto_nhwc = None
        proto_nhwc_det = None
        if self.vernier_align is not None or self.box_proto_solver is not None:
            use_triton_ps = bool(getattr(self, "use_triton_proto_sample", False)) and prototypes.is_cuda
            if use_triton_ps:
                from .triton_grid_sample import HAS_TRITON

                use_triton_ps = HAS_TRITON
            if use_triton_ps:
                proto_nhwc = prototypes.permute(0, 2, 3, 1).float().contiguous()
                proto_nhwc_det = proto_nhwc.detach()
                if self.training and self.enable_denoise_funnel and shared_towers is None:
                    proto_f32_det = prototypes.detach().float().contiguous()
            else:
                proto_f32 = prototypes.float().contiguous()
                proto_f32_det = proto_f32.detach()

        dense_lvl_fns = _FAST_COMPILED.get(self)
        pooled_proto = prototypes
        img_h = int(features[0].shape[-2]) * 8
        img_w = int(features[0].shape[-1]) * 8
        work_dtype = features[0].dtype

        for level, (feature, stride) in enumerate(zip(features, (8, 16, 32))):
            _, _, h, w = feature.shape
            hws_lvl.append(int(h * w))
            center, stride_tensor, xa_base, ya_base = self._get_grid(h, w, stride, feature.device)
            points.append(center)
            strides.append(stride_tensor)

            shared_pair = shared_towers[level] if shared_towers is not None else None
            if dense_lvl_fns is not None:
                cls_feat, geo_feat, pooled_proto, cls_logit, dfl_flat, coef, box, geom_0, xa, ya, geo_red = (
                    dense_lvl_fns[level](feature, pooled_proto, center, xa_base, ya_base, shared_pair)
                )
            else:
                cls_feat, geo_feat, pooled_proto, cls_logit, dfl_flat, coef, box, geom_0, xa, ya, geo_red = (
                    self._dense_level(level, feature, pooled_proto, center, xa_base, ya_base, shared_pair)
                )
            if shared_towers is None:
                tower_feats.append((cls_feat, geo_feat))
            raw_dfls.append(dfl_flat)
            if geo_red is not None:
                geo_reds.append(geo_red)
            if self.post_coef_geom is not None:
                geom_zeros.append(geom_0)
                xas.append(xa)
                yas.append(ya)

            if self.box_align is not None:
                # Positions come from the detached first-pass box; corrections are added to the live predictions.
                delta = self.box_align[level](geo_feat, box.detach(), img_w, img_h).flatten(2).transpose(1, 2).float()
                extent = (box[..., 2:] - box[..., :2]).detach().clamp(min=1.0)
                box = box + delta[..., :4] * torch.cat((extent, extent), dim=-1)
                cls_logit = cls_logit + delta[..., 4:5].to(dtype=cls_logit.dtype)
                coef = coef + delta[..., 5:].to(dtype=coef.dtype)

            logits.append(cls_logit)
            coefficients.append(coef)
            boxes.append(box)

        denoise_fn = None
        if (
            self.training
            and self.enable_denoise_funnel
            and shared_towers is None
            and proto_f32_det is not None
            and (self.vernier_align is not None or self.box_proto_solver is not None)
        ):
            coefs_pre_det = torch.cat([c.detach() for c in coefficients], dim=1)
            geo_reds_det = [gr.detach() for gr in geo_reds]
            hws_tup = (hws_lvl[0], hws_lvl[1], hws_lvl[2])

            def _denoise_call(
                gt_b,
                gt_bi,
                m_anc,
                syn_w,
                _self=self,
                _pf=proto_f32_det,
                _gr=geo_reds_det,
                _cp=coefs_pre_det,
                _hw=hws_tup,
                _iw=img_w,
                _ih=img_h,
                _dt=work_dtype,
            ):
                return _self.forward_denoising_queries(gt_b, gt_bi, m_anc, syn_w, _pf, _gr, _cp, _hw, _iw, _ih, _dt)

            denoise_fn = _denoise_call

        vernier_pack = None
        if self.vernier_align is not None:
            boxes, logits, coefficients, vernier_pack = self._run_vernier_multi_level(
                geo_reds, proto_f32, boxes, logits, coefficients, img_w, img_h, work_dtype, proto_nhwc=proto_nhwc
            )

        if self.post_coef_geom is not None:
            for level in range(3):
                with torch.no_grad():
                    geom_final = self._encode_box_geom(boxes[level].detach(), xas[level], yas[level], img_w, img_h)
                    delta_geom = (geom_final - geom_zeros[level]).to(dtype=coefficients[level].dtype)
                coefficients[level] = coefficients[level] + self.post_coef_geom[level](delta_geom)

        coefficients_mid = None
        if self.box_proto_solver is not None:
            need_mid = self.training and self.box_proto_solver.passes > 1
            logits, coefficients, coefficients_mid = self.box_proto_solver.forward_multi_level(
                proto_f32_det,
                boxes,
                logits,
                coefficients,
                img_w,
                img_h,
                return_mid=need_mid,
                proto_nhwc_det=proto_nhwc_det,
            )

        out = {
            "logits": torch.cat(logits, dim=1),
            "boxes": torch.cat(boxes, dim=1),
            "dfl": torch.cat(raw_dfls, dim=1),
            "coefficients": torch.cat(coefficients, dim=1),
            "points": torch.cat(points, dim=0),
            "strides": torch.cat(strides, dim=0),
            # The effective (clamped) scale, so that the loss normalises distances exactly as the decoder does.
            "box_scale": torch.stack([self.box_scale[l].clamp(min=0.2, max=self.scale_max[l]) for l in range(3)]),
        }
        if coefficients_mid:
            out["coefficients_mid"] = torch.cat(coefficients_mid, dim=1)
        if vernier_pack is not None:
            out.update(vernier_pack)
        if denoise_fn is not None:
            out["_denoise_fn"] = denoise_fn
        return out, tower_feats


class SparrowNext(nn.Module):
    def __init__(self, config: NextConfig | None = None):
        super().__init__()
        self.config = config or NextConfig()
        eb = bool(self.config.rep_extra_branches)
        self.backbone = NextHybridBackbone(self.config)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        self.fusion = NextBiFPN(
            self.config.neck,
            self.config.channels,
            extra_branches=eb,
            c2_out_channels=self.config.c2_out_channels,
        )
        self.proto_gen = NextProtoGenerator(
            self.config.channels[0],
            self.config.neck,
            self.config.proto_hidden,
            self.config.mask_dim,
            use_p5=self.config.proto_p5,
            const_proto=self.config.const_proto,
            proto_depth=self.config.proto_depth,
            extra_branches=eb,
        )
        self.head = NextHeadBranch(
            self.config,
            include_towers=True,
            box_align=self.config.box_align,
            vernier_align=self.config.vernier_align,
            box_proto_coef=self.config.box_proto_coef,
        )
        self.aux_head = NextHeadBranch(self.config, include_towers=False) if self.config.dual_head else None
        self.semantic_head = (
            nn.Conv2d(self.config.neck, self.config.num_classes, 1) if self.config.semantic_auxiliary else None
        )
        if self.semantic_head is not None:
            nn.init.constant_(self.semantic_head.bias, math.log(0.01 / 0.99))
        self.proto_boundary_head = (
            nn.Conv2d(self.config.mask_dim, 2, 1) if self.config.proto_boundary_aux else None
        )
        if self.proto_boundary_head is not None:
            nn.init.normal_(self.proto_boundary_head.weight, std=0.01)
            nn.init.constant_(self.proto_boundary_head.bias, math.log(0.05 / 0.95))

    def set_triton_proto_sample(self, enabled: bool = True):
        """Enable/disable warp-coalesced NHWC Triton bilinear border sampler in training head branches."""
        self.head.use_triton_proto_sample = bool(enabled)
        if self.aux_head is not None:
            self.aux_head.use_triton_proto_sample = bool(enabled)
        return self

    def compile_fast(self, dynamic: bool = False):
        """Compile dense graph-break-free blocks via WeakKeyDictionary (preserving clean state_dict & deepcopy)."""
        bb_fn = torch.compile(self.backbone, dynamic=dynamic)
        fus_fn = torch.compile(self.fusion, dynamic=dynamic)
        pg_fn = torch.compile(self.proto_gen, dynamic=dynamic)
        _FAST_COMPILED[self] = (bb_fn, fus_fn, pg_fn)

        def _compile_branch_levels(branch: NextHeadBranch, compile_dense: bool = True):
            if compile_dense:
                lvl_fns = []
                for lvl in range(3):
                    def _lvl_call(f, pp, c, xab, yab, sp, _b=branch, _l=lvl):
                        return _b._dense_level(_l, f, pp, c, xab, yab, sp)
                    lvl_fns.append(torch.compile(_lvl_call, dynamic=dynamic))
                _FAST_COMPILED[branch] = tuple(lvl_fns)
            if branch.vernier_align is not None:
                for va in branch.vernier_align:
                    _FAST_COMPILED[va] = torch.compile(va._step_mlp, dynamic=dynamic)
            if branch.box_proto_solver is not None:
                _FAST_COMPILED[branch.box_proto_solver] = torch.compile(
                    branch.box_proto_solver._solver_core, dynamic=dynamic
                )

        if isinstance(self.head, NextHeadBranch):
            _compile_branch_levels(self.head, compile_dense=True)
        elif self.head is not None:
            _FAST_COMPILED[self.head] = torch.compile(self.head, dynamic=dynamic)
        if self.aux_head is not None and isinstance(self.aux_head, NextHeadBranch):
            _compile_branch_levels(self.aux_head, compile_dense=True)
        return self

    def _prefetch_spatial_caches(self, h_img: int, w_img: int, dev: torch.device, dt: torch.dtype):
        ropes = None
        if hasattr(self.backbone, "context") and len(self.backbone.context) == 2 and hasattr(self.backbone.context[0], "_get_rope"):
            rp_list = []
            for ctx, st in zip(self.backbone.context, (16, 32)):
                hq, wq = h_img // st, w_img // st
                hk = math.ceil(hq / ctx.kv_stride) if ctx.kv_stride > 1 else hq
                wk = math.ceil(wq / ctx.kv_stride) if ctx.kv_stride > 1 else wq
                sq, cq = ctx._get_rope(hq, wq, dev, dt)
                sk, ck = ctx._get_rope(hk, wk, dev, dt)
                rp_list.append((sq, cq, sk, ck))
            ropes = tuple(rp_list)
        coords = None
        if hasattr(self.proto_gen, "_get_coords"):
            coords = self.proto_gen._get_coords(h_img // 4, w_img // 4, dev, dt)
        return ropes, coords

    def forward(self, images: torch.Tensor):
        inv_std = getattr(self, "_deploy_inv_std", None)
        if inv_std is not None:
            normed = torch.addcmul(
                self._deploy_neg_mean_std.to(dtype=images.dtype),
                images,
                inv_std.to(dtype=images.dtype),
            )
        else:
            normed = (images - self.mean.to(dtype=images.dtype)) / self.std.to(dtype=images.dtype)
        trunk_fns = _FAST_COMPILED.get(self)
        if trunk_fns is not None:
            bb_fn, fus_fn, pg_fn = trunk_fns
            act_dt = torch.get_autocast_dtype(normed.device.type) if torch.is_autocast_enabled() else normed.dtype
            ropes, coords = self._prefetch_spatial_caches(int(normed.shape[-2]), int(normed.shape[-1]), normed.device, act_dt)
            maps = bb_fn(normed, ropes) if ropes is not None else bb_fn(normed)
            features = fus_fn(maps)
            prototypes = pg_fn(maps[0], features, coords) if coords is not None else pg_fn(maps[0], features)
        else:
            maps = self.backbone(normed)
            features = self.fusion(maps)
            prototypes = self.proto_gen(maps[0], features)
        head_fn = None if isinstance(self.head, NextHeadBranch) else _FAST_COMPILED.get(self.head)
        one, tower_feats = head_fn(features, prototypes) if head_fn is not None else self.head(features, prototypes)
        output = {"one": one, "prototypes": prototypes}
        if self.training:
            output["distill_features"] = maps[2:]
            output["neck_features"] = features
            if self.aux_head is not None:
                aux_proto = prototypes.detach() if self.config.detach_aux_proto else prototypes
                many, _ = self.aux_head(features, aux_proto, shared_towers=tower_feats)
                output["many"] = many
            if self.semantic_head is not None:
                output["semantic"] = self.semantic_head(features[0])
            if self.proto_boundary_head is not None:
                output["proto_boundary_map"] = self.proto_boundary_head(prototypes)
                output["proto_boundary_wb"] = (
                    self.proto_boundary_head.weight[:, :, 0, 0],
                    self.proto_boundary_head.bias,
                )
            if getattr(self.proto_gen, "coord_gain", None) is not None:
                h_p, w_p = int(prototypes.shape[-2]), int(prototypes.shape[-1])
                c_grid = self.proto_gen._get_coords(h_p, w_p, prototypes.device, prototypes.dtype)
                cb = self.proto_gen.coord_proj(c_grid) * (1.0 + self.proto_gen.coord_gain.to(dtype=prototypes.dtype))
                output["visual_protos_ac"] = (
                    (prototypes[:, :-1] - cb[:, :-1]) if self.config.const_proto else (prototypes - cb)
                )
        return output

    def config_dict(self):
        return asdict(self.config)

    @torch.no_grad()
    def warm_caches(
        self,
        device: torch.device,
        sizes=range(320, 897, 32),
        dtypes=(torch.float32, torch.bfloat16, torch.float16),
    ):
        """Pre-populate coordinate, RoPE, and anchor-grid caches across training resolutions to prevent Dynamo graph breaks."""
        for sz in sizes:
            for dt in dtypes:
                self.proto_gen._get_coords(sz // 4, sz // 4, device, dt)
                for ctx, st in zip(self.backbone.context, (16, 32)):
                    hq = sz // st
                    hk = math.ceil(hq / ctx.kv_stride) if ctx.kv_stride > 1 else hq
                    ctx._get_rope(hq, hq, device, dt)
                    ctx._get_rope(hk, hk, device, dt)
            for st in (8, 16, 32):
                hl = sz // st
                self.head._get_grid(hl, hl, st, device)
                if self.aux_head is not None:
                    self.aux_head._get_grid(hl, hl, st, device)
        return self

    @torch.no_grad()
    def canonicalize_scaffolds(self):
        """Fold zero-inference-cost training scaffolds in-place into canonical schema before SWA/soup blending."""
        for module in self.modules():
            if isinstance(module, RepDWConv):
                module.collapse_extra_branches()
        self.proto_boundary_head = None
        self.config.rep_extra_branches = False
        self.config.proto_boundary_aux = False
        return self

    def deploy(
        self,
        vernier_anchors: tuple[int, int, int] | None = None,
        solver_anchors: tuple[int, int, int] | None = None,
        fp16_grid: bool = False,
        default_size: int = 640,
    ):
        from .next_deploy import (
            DeployedContext,
            DeployedNextHead,
            DeployedProtoGenerator,
            strip_fused_identities,
        )

        try:
            orig_p = next(self.parameters())
            orig_dev, orig_dtype = orig_p.device, orig_p.dtype
        except StopIteration:
            orig_dev, orig_dtype = torch.device("cpu"), torch.float32
        fold_on_cpu = orig_dev.type == "mps"
        model = copy.deepcopy(self).eval()
        if fold_on_cpu:
            model = model.to(device="cpu", dtype=torch.float32)
        model.semantic_head = None
        model.aux_head = None
        model.proto_boundary_head = None
        model.config.semantic_auxiliary = False
        model.config.dual_head = False
        model.config.proto_boundary_aux = False
        model.config.rep_extra_branches = False
        for module in list(model.modules()):
            if isinstance(module, RepDWConv):
                module.fuse()
        for name in ("backbone", "fusion", "proto_gen", "head"):
            setattr(model, name, fuse_model(getattr(model, name)))

        for idx, (ctx, stride) in enumerate(zip(model.backbone.context, (16, 32))):
            model.backbone.context[idx] = DeployedContext(ctx, default_hw=(default_size // stride, default_size // stride))
        strip_fused_identities(model.backbone)
        strip_fused_identities(model.fusion)
        model.proto_gen = DeployedProtoGenerator(
            strip_fused_identities(model.proto_gen),
            default_hw=(default_size // 4, default_size // 4),
        )
        model.head = DeployedNextHead(
            model.head,
            vernier_anchors=vernier_anchors,
            solver_anchors=solver_anchors,
            fp16_grid=fp16_grid,
            default_size=default_size,
        )
        inv_std = (1.0 / model.std.double()).to(dtype=model.std.dtype)
        neg_mean_std = (-model.mean.double() / model.std.double()).to(dtype=model.mean.dtype)
        model.register_buffer("_deploy_inv_std", inv_std, persistent=False)
        model.register_buffer("_deploy_neg_mean_std", neg_mean_std, persistent=False)
        if fold_on_cpu:
            model = model.to(device=orig_dev, dtype=orig_dtype)
        return model


# Modules that may be absent from an older checkpoint: all are zero-initialised, so adding them preserves the function.
GRAFTABLE = (
    "coef_spatial",
    "cls_align",
    "geo_align",
    "box_refine",
    "box_align",
    "vernier_align",
    "box_proto_solver",
    "gs_scale",
    "coef_neg_out",
    "post_coef_geom",
    "p5_ctx",
    "coord_gain",
    "const_theta",
    "weight_1xk",
    "scale_1xk",
    "weight_kx1",
    "scale_kx1",
    "weight_dil",
    "scale_dil",
    "proto_boundary_head",
)


def is_graft_only(missing, unexpected) -> bool:
    return not unexpected and all(any(name in key for name in GRAFTABLE) for key in missing)


def save_next(path, model: SparrowNext, metadata: dict, training_state=None):
    from .utils import atomic_save

    atomic_save(
        {
            "format": "sparrow-next-v1",
            "config": asdict(model.config),
            "model": model.state_dict(),
            "metadata": metadata,
            **({"training_state": training_state} if training_state is not None else {}),
        },
        path,
    )


def load_next(path, device="cpu", *, allow_unsafe_pickle: bool = False):
    from pathlib import Path
    from .hub import _safe_load_checkpoint, resolve_weights_path

    p = Path(path)
    if not p.is_file():
        resolved = resolve_weights_path(path, auto_download=True, quiet=False, verify_hash=True)
        if resolved is not None:
            p = resolved
    payload = _safe_load_checkpoint(p, map_location="cpu", allow_unsafe_pickle=allow_unsafe_pickle)
    if payload.get("format") != "sparrow-next-v1":
        raise ValueError("Unsupported SparrowNext checkpoint")
    model = SparrowNext(NextConfig(**payload["config"]))
    missing, unexpected = model.load_state_dict(payload["model"], strict=False)
    if not is_graft_only(missing, unexpected):
        raise ValueError(f"Checkpoint mismatch: missing={missing}, unexpected={unexpected}")
    return model.to(device).eval(), payload


@torch.no_grad()
def expand_small_to_large_orthogonal(small_model: SparrowNext, large_model: SparrowNext) -> dict[str, int]:
    """Function-preserving + symmetry-broken orthogonal width/depth morphism (Sparrow-Next-S -> Sparrow-Next-L).

    Embeds S into the anchor submanifold of L while keeping the complementary C_orth channels
    orthogonally initialized with zero cross-talk into C_anchor at Step 0 and near-identity (0.02 BN scale)
    residual gates on newly inserted backbone/prototype depth blocks.
    """
    cs, cl = small_model.config, large_model.config

    # 1. Dampen newly inserted residual depth blocks to 0.02 BN scale (near-identity at step 0, live gradients).
    inserted_blocks = 0
    for s_idx, (d_s, d_l) in enumerate(zip(cs.depths, cl.depths)):
        for b_idx in range(d_s, d_l):
            blk = large_model.backbone.stages[s_idx][b_idx]
            blk.layers[2][1].weight.data.fill_(0.02)
            blk.layers[2][1].bias.data.zero_()
            inserted_blocks += 1
    for mod in large_model.proto_gen.refine:
        if isinstance(mod, ProtoResBlock):
            mod.pw[1].weight.data.fill_(0.02)
            mod.pw[1].bias.data.zero_()
            inserted_blocks += 1

    # 2. Construct exact submanifold index maps for split/rotated dimensions (NextBiFPN partial split & const_proto).
    m_s, m_l = cs.mask_dim, cl.mask_dim
    if cs.const_proto and cl.const_proto and m_l > m_s:
        idx_mask = list(range(m_s - 1)) + [m_l - 1]
    else:
        idx_mask = list(range(m_s))

    n_s, n_l = cs.neck, cl.neck
    if n_l >= n_s and n_s % 2 == 0 and n_l % 2 == 0:
        hs, hl = n_s // 2, n_l // 2
        idx_neck = list(range(hs)) + list(range(hl, hl + (n_s - hs)))
    else:
        idx_neck = list(range(n_s))

    sd_s = small_model.state_dict()
    sd_l = large_model.state_dict()
    last_ref_s = f"proto_gen.refine.{len(small_model.proto_gen.refine) - 1}."
    last_ref_l = f"proto_gen.refine.{len(large_model.proto_gen.refine) - 1}."

    def _copy_2d_submatrix(w_l: torch.Tensor, w_s: torch.Tensor, out_idx: list[int], in_idx: list[int], orth_scale: float):
        w_l.mul_(orth_scale)
        out_t = torch.as_tensor(out_idx, device=w_l.device, dtype=torch.long)
        in_t = torch.as_tensor(in_idx, device=w_l.device, dtype=torch.long)
        # Zero cross-talk from C_orth inputs into C_anchor outputs so step-0 anchor activations are unperturbed
        w_l[out_t] = 0.0
        if w_l.ndim == 4:
            w_l[out_t[:, None], in_t[None, :]] = w_s.to(dtype=w_l.dtype, device=w_l.device)
        else:
            w_l[out_t[:, None], in_t[None, :]] = w_s.to(dtype=w_l.dtype, device=w_l.device)

    def _copy_1d_subvec(v_l: torch.Tensor, v_s: torch.Tensor, idx: list[int], key_name: str):
        idx_t = torch.as_tensor(idx, device=v_l.device, dtype=torch.long)
        if any(tag in key_name for tag in ("cls_preds", "box_dfl", "coef_out", "coef_neg_out", "aux_out", "cross_coef")):
            # Keep fresh C_orth bias neutral (0.0)
            orth_mask = torch.ones(v_l.shape[0], device=v_l.device, dtype=torch.bool)
            orth_mask[idx_t] = False
            v_l[orth_mask] = 0.0
        v_l[idx_t] = v_s.to(dtype=v_l.dtype, device=v_l.device)

    morphed_tensors = 0
    for k_s, t_s in sd_s.items():
        k_l = last_ref_l + k_s[len(last_ref_s) :] if k_s.startswith(last_ref_s) else k_s
        if k_l not in sd_l:
            continue
        t_l = sd_l[k_l]
        if not t_s.is_floating_point():
            if t_l.shape == t_s.shape:
                t_l.copy_(t_s)
            continue
        if t_l.shape == t_s.shape:
            t_l.copy_(t_s.to(dtype=t_l.dtype, device=t_l.device))
            morphed_tensors += 1
            continue

        is_readout = any(
            tag in k_l
            for tag in (
                "cls_preds",
                "box_dfl",
                "coef_out",
                "coef_neg_out",
                "post_coef_geom",
                "semantic_head",
                "proto_boundary_head",
                "vernier_dfl",
                "aux_out",
                "cross_coef",
                "cls_out",
                "project",
            )
        )
        orth_scale = 0.02 if is_readout else 0.25

        # Special structured block-concatenated tensors
        if ".key_value.weight" in k_l:
            att_s, att_l = cs.attention_dim, cl.attention_dim
            out_idx = list(range(att_s)) + list(range(att_l, att_l + att_s))
            _copy_2d_submatrix(t_l, t_s, out_idx, list(range(t_s.shape[1])), orth_scale)
            morphed_tensors += 1
            continue
        if ".key_value.bias" in k_l:
            att_s, att_l = cs.attention_dim, cl.attention_dim
            out_idx = list(range(att_s)) + list(range(att_l, att_l + att_s))
            _copy_1d_subvec(t_l, t_s, out_idx, k_l)
            morphed_tensors += 1
            continue
        if "backbone.context." in k_l and ".norm.weight" in k_l:
            ratio_scale = math.sqrt(float(t_s.shape[0]) / float(t_l.shape[0]))
            t_l[: t_s.shape[0]].copy_((t_s.float() * ratio_scale).to(dtype=t_l.dtype, device=t_l.device))
            morphed_tensors += 1
            continue
        if k_l == "fusion.p3_in.0.weight":
            c3_s, c3_l = cs.channels[1], cl.channels[1]
            c2f_s = (cs.channels[0] // 2) * 4
            in_idx = list(range(c3_s)) + list(range(c3_l, c3_l + c2f_s))
            _copy_2d_submatrix(t_l, t_s, idx_neck, in_idx, orth_scale)
            morphed_tensors += 1
            continue
        if "vernier_align." in k_l and ".edge_mlp.0.weight" in k_l:
            ps, pl = cs.vernier_proto_dim, cl.vernier_proto_dim
            in_idx = [
                pool_i * 5 * (2 + pl) + tap_i * (2 + pl) + ch_i
                for pool_i in range(2)
                for tap_i in range(5)
                for ch_i in range(2 + ps)
            ]
            _copy_2d_submatrix(t_l, t_s, list(range(t_s.shape[0])), in_idx, orth_scale)
            morphed_tensors += 1
            continue
        if "vernier_align." in k_l and ".box_mlp.0.weight" in k_l:
            es, el = cs.vernier_edge_dim, cl.vernier_edge_dim
            gs, gl = cs.vernier_geo_dim, cl.vernier_geo_dim
            in_idx = (
                [ed * el + j for ed in range(4) for j in range(es)]
                + [4 * el + pt * gl + j for pt in range(5) for j in range(gs)]
                + [4 * el + 5 * gl + m for m in range(3)]
            )
            _copy_2d_submatrix(t_l, t_s, list(range(t_s.shape[0])), in_idx, orth_scale)
            morphed_tensors += 1
            continue
        if "vernier_align." in k_l and ".aux_out.weight" in k_l:
            out_idx = [0] + [1 + m for m in idx_mask]
            _copy_2d_submatrix(t_l, t_s, out_idx, list(range(t_s.shape[1])), orth_scale)
            morphed_tensors += 1
            continue
        if "vernier_align." in k_l and ".aux_out.bias" in k_l:
            out_idx = [0] + [1 + m for m in idx_mask]
            _copy_1d_subvec(t_l, t_s, out_idx, k_l)
            morphed_tensors += 1
            continue
        if "box_proto_solver.cross_body.0.weight" in k_l:
            in_idx = [b_i * m_l + m for b_i in range(6) for m in idx_mask] + [6 * m_l + j for j in range(11)]
            _copy_2d_submatrix(t_l, t_s, list(range(t_s.shape[0])), in_idx, orth_scale)
            morphed_tensors += 1
            continue

        # Determine semantic index mappings for standard 1D / depthwise / dense tensors
        def _dim_indices(dim_s: int, dim_l: int, is_out: bool) -> list[int]:
            if dim_s == dim_l:
                return list(range(dim_s))
            if dim_s == m_s and dim_l == m_l and any(
                tag in k_l
                for tag in (
                    "proto_gen.coord",
                    last_ref_l,
                    "coef_proto",
                    "coef_out",
                    "coef_neg_out",
                    "post_coef_geom",
                    "proto_reduce",
                    "cross_coef",
                    "proto_boundary_head",
                )
            ):
                return idx_mask
            if dim_s == n_s and dim_l == n_l and (
                k_l.startswith("fusion.")
                or "p3_ctx" in k_l
                or "p4_ctx" in k_l
                or "p5_ctx.0" in k_l
                or ".towers" in k_l
                or "cls_towers" in k_l
                or "geo_towers" in k_l
                or k_l.startswith("semantic_head.")
            ):
                # Exclude internal 2*neck expansion of PreActPartialRepBlock.mix
                if ".mix.0." in k_l and is_out:
                    return list(range(dim_s))
                if ".mix.1." in k_l and not is_out:
                    return list(range(dim_s))
                return idx_neck
            return list(range(dim_s))

        if t_l.ndim == 1:
            _copy_1d_subvec(t_l, t_s, _dim_indices(t_s.shape[0], t_l.shape[0], True), k_l)
            morphed_tensors += 1
        elif t_l.ndim == 4 and t_s.shape[0] == 1 and t_l.shape[0] == 1:
            # Broadcast channel parameters [1, C, 1, 1] (e.g. coord_gain, context scale / ffn_scale)
            idx_c = _dim_indices(t_s.shape[1], t_l.shape[1], True)
            idx_t = torch.as_tensor(idx_c, device=t_l.device, dtype=torch.long)
            t_l[:, idx_t] = t_s.to(dtype=t_l.dtype, device=t_l.device)
            morphed_tensors += 1
        elif t_l.ndim == 4 and t_s.shape[1] == 1 and t_l.shape[1] == 1:
            # Depthwise conv weight/scale [C, 1, kH, kW]
            idx_c = _dim_indices(t_s.shape[0], t_l.shape[0], True)
            idx_t = torch.as_tensor(idx_c, device=t_l.device, dtype=torch.long)
            t_l[idx_t] = t_s.to(dtype=t_l.dtype, device=t_l.device)
            morphed_tensors += 1
        elif t_l.ndim in (2, 4):
            out_idx = _dim_indices(t_s.shape[0], t_l.shape[0], True)
            in_idx = _dim_indices(t_s.shape[1], t_l.shape[1], False)
            _copy_2d_submatrix(t_l, t_s, out_idx, in_idx, orth_scale)
            morphed_tensors += 1

    return {"morphed_tensors": morphed_tensors, "inserted_residual_blocks": inserted_blocks}

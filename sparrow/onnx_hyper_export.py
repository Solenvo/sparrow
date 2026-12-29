"""Monolithic Zero-ScatterND Forward-Funnel ONNX Model & Exporter for Sparrow-Next (Opset 17).

Eliminates 100% of `ScatterND` / `ScatterElements` ops, 100% of `[B, 8400, 80]` background
logit transposes, `PixelUnshuffle` transposes, `PreActPartialRepBlock` concats, `groups=2`
non-nchwc fallbacks, 50%-zero `tower_readout` weights, and dead-cell `1x1` box/mask readouts:
  1. Strict Monotonicity of `_apply_dcls`: `d/dc [c + d_neg + sigmoid(2*(c+2.2))*d_pos] >= 1 > 0`,
     so per-anchor top-2 class ordering is 100% invariant across both Vernier and BoxProtoSolver.
  2. Exact Lazy `1x1` Readout Split: `coef_readout` splits into dense `cr_cls (c_coef -> 80)` and
     sparse-gathered `cr_bm (c_coef -> 100)` + `coef_neg_out (c_coef -> 32)` on ONLY the `kv`
     surviving candidates per level (100% algebraically identical, -62% readout MACs).
  3. Unshuffle-Free `2x2 s=2` BiFPN + Zero-Concat `PreActPartialRepBlock` + Split `groups=1` Towers.
  4. 32-ch `protos` `GridSample` + Batched `MatMul` `vis_proto` (`0` 56-ch 5D `Transpose`s).
"""

from __future__ import annotations

import copy
import math
import torch
from torch import nn
from torch.nn import functional as F

from .next_deploy import DeployedContext, _apply_dcls
from .next_fast_infer import FastDeployedContext
from .next_model import PreActPartialRepBlock, ProtoResBlock


class _OnnxPreActPartialRepBlock(nn.Module):
    """Concat-free PreActPartialRepBlock: mix[0](cat(spatial(a), b)) == mix0_a(spatial(a)) + mix0_b(b)."""

    def __init__(self, src: PreActPartialRepBlock):
        super().__init__()
        self.partial = int(src.partial)
        self.spatial = copy.deepcopy(src.spatial)
        m0_seq = src.mix[0]
        m0_conv = m0_seq[0] if isinstance(m0_seq, nn.Sequential) else m0_seq
        c_tot = int(m0_conv.in_channels)
        hid = int(m0_conv.out_channels)
        p = self.partial
        self.mix0_a = nn.Conv2d(p, hid, 1, bias=m0_conv.bias is not None)
        self.mix0_a.weight.data.copy_(m0_conv.weight.detach()[:, :p])
        if m0_conv.bias is not None:
            self.mix0_a.bias.data.copy_(m0_conv.bias.detach())
        self.mix0_b = nn.Conv2d(c_tot - p, hid, 1, bias=False)
        self.mix0_b.weight.data.copy_(m0_conv.weight.detach()[:, p:])
        self.act0 = copy.deepcopy(m0_seq[1]) if (isinstance(m0_seq, nn.Sequential) and len(m0_seq) > 1) else nn.SiLU()
        self.mix1 = copy.deepcopy(src.mix[1])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = x[:, : self.partial]
        b = x[:, self.partial :]
        h = self.act0(self.mix0_a(self.spatial(a)) + self.mix0_b(b))
        return x + self.mix1(h)


def _upgrade_onnx_blocks(mod: nn.Module, ctx_hws: dict[int, tuple[int, int]] | None = None) -> nn.Module:
    for name, child in list(mod.named_children()):
        if isinstance(child, DeployedContext):
            if ctx_hws is not None and id(child) in ctx_hws:
                h0, w0 = ctx_hws[id(child)]
                if tuple(child.default_hw) != (h0, w0):
                    hk0 = math.ceil(h0 / child.kv_stride) if child.kv_stride > 1 else h0
                    wk0 = math.ceil(w0 / child.kv_stride) if child.kv_stride > 1 else w0
                    sq, cq = child._build_rope(h0, w0, child.inv_freq)
                    sk, ck = child._build_rope(hk0, wk0, child.inv_freq)
                    child.default_hw = (h0, w0)
                    child.sin_q0 = sq
                    child.cos_q0 = cq
                    child.sin_k0 = sk
                    child.cos_k0 = ck
            ctx = FastDeployedContext(child)
            # PyTorch averages only visible samples in a partial final window.
            # Some ONNX runtimes count implicit ceil-mode padding in the divisor.
            if isinstance(ctx.pool, nn.AvgPool2d) and ctx.pool.ceil_mode and ctx.pool.padding in (0, (0, 0)):
                ctx.pool.count_include_pad = False
            _upgrade_onnx_blocks(ctx, ctx_hws)
            setattr(mod, name, ctx)
        elif isinstance(child, PreActPartialRepBlock):
            setattr(mod, name, _OnnxPreActPartialRepBlock(child))
        else:
            _upgrade_onnx_blocks(child, ctx_hws)
    return mod


class _OnnxProtoGenerator(nn.Module):
    """Exact float64-folded ProtoGenerator for ONNX (folds trailing ProtoResBlock.pw into linear refine[-1])."""

    def __init__(self, src: nn.Module, proto_hw: tuple[int, int] | None = None):
        super().__init__()
        self.p5_ctx = copy.deepcopy(src.p5_ctx)
        self.p4_ctx = copy.deepcopy(src.p4_ctx)
        self.p3_ctx = copy.deepcopy(src.p3_ctx)
        self.detail = copy.deepcopy(src.detail)
        if proto_hw is not None and tuple(src.coord_basis0.shape[-2:]) != tuple(proto_hw) and hasattr(src, "coord_proj"):
            with torch.no_grad():
                coords0 = src._build_coords(
                    proto_hw[0], proto_hw[1], src.coord_proj.weight.device, src.coord_proj.weight.dtype
                )
                basis0 = src.coord_proj(coords0).float().clone()
        else:
            basis0 = src.coord_basis0.float().clone()
        self.register_buffer("coord_basis0", basis0, persistent=False)

        kids = list(src.refine.children())
        if len(kids) >= 6 and isinstance(kids[-2], ProtoResBlock):
            self.pre = copy.deepcopy(nn.Sequential(*kids[:-2]))
            last_blk: ProtoResBlock = kids[-2]
            r_last: nn.Conv2d = kids[-1]
            self.res_dw = copy.deepcopy(last_blk.dw)
            rpw: nn.Conv2d = last_blk.pw

            c_mid = int(r_last.in_channels)
            c_out = int(r_last.out_channels)
            w_u64 = r_last.weight.detach().double().reshape(c_out, c_mid)
            b_u64 = (
                torch.zeros(c_out, dtype=torch.float64)
                if r_last.bias is None
                else r_last.bias.detach().double()
            )
            w_pw64 = rpw.weight.detach().double().reshape(c_mid, c_mid)
            b_pw64 = (
                torch.zeros(c_mid, dtype=torch.float64)
                if rpw.bias is None
                else rpw.bias.detach().double()
            )
            w_comp = (w_u64 @ w_pw64).float().reshape(c_out, c_mid, 1, 1)
            b_comp = (b_u64 + w_u64 @ b_pw64).float()

            self.proj_id = nn.Conv2d(c_mid, c_out, 1, bias=False)
            self.proj_id.weight.data.copy_(r_last.weight.detach().float())
            self.proj_dw = nn.Conv2d(c_mid, c_out, 1, bias=True)
            self.proj_dw.weight.data.copy_(w_comp)
            self.proj_dw.bias.data.copy_(b_comp)
            self.folded_tail = True
        else:
            self.refine = copy.deepcopy(src.refine)
            self.folded_tail = False

    def forward(self, c2: torch.Tensor, features: tuple[torch.Tensor, ...]) -> torch.Tensor:
        p3, p4, p5 = features
        if self.p5_ctx is not None:
            p4_feat = self.p4_ctx(p4) + F.interpolate(self.p5_ctx(p5), scale_factor=2.0, mode="nearest")
        else:
            p4_feat = self.p4_ctx(p4)
        ctx = self.p3_ctx(p3) + F.interpolate(p4_feat, scale_factor=2.0, mode="nearest")
        x = self.detail(c2) + F.interpolate(ctx, scale_factor=2.0, mode="nearest")
        if self.folded_tail:
            u = self.pre(x)
            out = self.proj_id(u) + self.proj_dw(self.res_dw(u))
        else:
            out = self.refine(x)
        return out + self.coord_basis0


class _OnnxNextBiFPN(nn.Module):
    """Unshuffle-free, Zero-Concat `NextBiFPN` (`2x2 stride=2` conv replaces `PixelUnshuffle + Concat`)."""

    def __init__(self, src: nn.Module):
        super().__init__()
        self.c2_reduce = copy.deepcopy(src.c2_reduce)
        self.p4_in = copy.deepcopy(src.p4_in)
        self.p5_in = copy.deepcopy(src.p5_in)
        self.top = _upgrade_onnx_blocks(copy.deepcopy(src.top))
        self.down = copy.deepcopy(src.down)
        self.bottom = _upgrade_onnx_blocks(copy.deepcopy(src.bottom))

        p3_conv: nn.Conv2d = src.p3_in[0] if isinstance(src.p3_in, nn.Sequential) else src.p3_in
        c2r_conv: nn.Conv2d = src.c2_reduce[0] if isinstance(src.c2_reduce, nn.Sequential) else src.c2_reduce
        c2r_ch = int(c2r_conv.out_channels)
        n_out = int(p3_conv.out_channels)
        c3_ch = int(p3_conv.in_channels) - 4 * c2r_ch

        self.p3_c3 = nn.Conv2d(c3_ch, n_out, 1, bias=p3_conv.bias is not None)
        self.p3_c3.weight.data.copy_(p3_conv.weight.data[:, :c3_ch])
        if p3_conv.bias is not None:
            self.p3_c3.bias.data.copy_(p3_conv.bias.data)

        self.p3_c2_2x2 = nn.Conv2d(c2r_ch, n_out, kernel_size=2, stride=2, bias=False)
        self.p3_c2_2x2.weight.data.copy_(p3_conv.weight.data[:, c3_ch:].reshape(n_out, c2r_ch, 2, 2))

    def forward(self, maps):
        c2, c3, c4, c5 = maps
        c2r = self.c2_reduce(c2)
        p3_0 = F.silu(self.p3_c3(c3) + self.p3_c2_2x2(c2r))
        p4_0 = self.p4_in(c4)
        p5_0 = self.p5_in(c5)

        p5 = self.top[2](p5_0)
        p4 = self.top[1](p4_0 + F.interpolate(p5, scale_factor=2.0, mode="nearest"))
        p3 = self.top[0](p3_0 + F.interpolate(p4, scale_factor=2.0, mode="nearest"))

        p4_out = self.bottom[0](p4 + p4_0 + self.down[0](p3))
        p5_out = self.bottom[1](p5 + p5_0 + self.down[1](p4_out))
        return p3, p4_out, p5_out


class SparrowHyperOnnxModel(nn.Module):
    """100% ScatterND-free Opset-17 end-to-end ONNX wrapper for Sparrow-Next S1 & S2.

    Uses an asymmetric pyramid shortlist (`(384, 160, 64)` at `640x640`) with `3x3` local-peak
    selection priority (`peak_priority_penalty=1.25`) so crowded `P3` small/medium instances are
    never starved by redundant neighboring cells of a single high-confidence object.
    """

    def __init__(
        self,
        model: nn.Module,
        size: int | tuple[int, int] = 640,
        max_detections: int = 640,
        vernier_per_level: int | tuple[int, int, int] | list[int] | None = None,
        solver_top_k: int | None = None,
        include_masks: bool = True,
        peak_priority_penalty: float = 1.25,
    ):
        super().__init__()
        self.include_masks = bool(include_masks)
        self.peak_priority_penalty = max(0.0, float(peak_priority_penalty))
        in_h, in_w = (int(size), int(size)) if isinstance(size, int) else (int(size[0]), int(size[1]))
        if not hasattr(model, "_deploy_inv_std"):
            m_work = copy.deepcopy(model).cpu().float().eval()
            if hasattr(m_work, "canonicalize_scaffolds"):
                m_work.canonicalize_scaffolds()
            dep = m_work.deploy(default_size=max(in_h, in_w)).cpu().float().eval()
        else:
            dep = copy.deepcopy(model).cpu().float().eval()

        # Keep deployed reference outside nn.Module._modules so ONNX does not serialize duplicate initializers!
        self.__dict__["model"] = dep
        self.in_h = in_h
        self.in_w = in_w
        self.size = max(in_h, in_w)
        self.max_detections = int(max_detections)
        area_ratio = float(in_h * in_w) / (640.0 * 640.0)
        hw_levels = (
            max(1, (in_h // 8) * (in_w // 8)),
            max(1, (in_h // 16) * (in_w // 16)),
            max(1, (in_h // 32) * (in_w // 32)),
        )
        if isinstance(vernier_per_level, (tuple, list)):
            if len(vernier_per_level) != 3:
                raise ValueError(f"Expected 3 per-level Vernier counts (P3, P4, P5), got {vernier_per_level!r}")
            kv_lvls = tuple(min(hw_levels[i], max(1, int(vernier_per_level[i]))) for i in range(3))
        elif vernier_per_level is not None:
            kv_scalar = max(1, int(vernier_per_level))
            kv_lvls = tuple(min(hw_levels[i], kv_scalar) for i in range(3))
        elif self.max_detections > 100:
            base_3 = (384.0, 160.0, 64.0)
            floors_3 = (32, 16, 8)
            kv_lvls = tuple(
                min(hw_levels[i], max(min(floors_3[i], hw_levels[i]), round(base_3[i] * area_ratio)))
                for i in range(3)
            )
        else:
            base_fast = (128.0, 64.0, 32.0)
            floors_fast = (12, 8, 4)
            kv_lvls = tuple(
                min(hw_levels[i], max(min(floors_fast[i], hw_levels[i]), round(base_fast[i] * area_ratio)))
                for i in range(3)
            )
        self.k_v_levels: tuple[int, int, int] = (int(kv_lvls[0]), int(kv_lvls[1]), int(kv_lvls[2]))
        self.k_v = sum(self.k_v_levels)
        if solver_top_k is not None:
            ks_raw = int(solver_top_k)
        elif self.max_detections > 100:
            ks_raw = max(64, round(256.0 * math.sqrt(area_ratio)))
        else:
            ks_raw = max(16, round(72.0 * math.sqrt(area_ratio)))
        self.k_s = min(self.k_v, max(1, ks_raw))

        self.register_buffer("inv_std", dep._deploy_inv_std.float().clone(), persistent=False)
        self.register_buffer("neg_mean_std", dep._deploy_neg_mean_std.float().clone(), persistent=False)

        bb_copy = copy.deepcopy(dep.backbone)
        ctx_hws = {}
        if hasattr(bb_copy, "context") and len(bb_copy.context) == 2:
            ctx_hws[id(bb_copy.context[0])] = (in_h // 16, in_w // 16)
            ctx_hws[id(bb_copy.context[1])] = (in_h // 32, in_w // 32)
        self.backbone = _upgrade_onnx_blocks(bb_copy, ctx_hws)
        self.fusion = _OnnxNextBiFPN(dep.fusion)
        self.proto_gen = _OnnxProtoGenerator(dep.proto_gen, proto_hw=(in_h // 4, in_w // 4))

        src_head = dep.head
        c_hid = int(src_head.c_hid)
        c_coef = int(src_head.c_coef)
        c_cls = int(src_head.num_classes)
        reg_max = int(src_head.reg_max)
        c_dfl = 4 * reg_max
        mask_dim = int(src_head.mask_dim)

        self.c_hid = c_hid
        self.c_coef = c_coef
        self.num_classes = c_cls
        self.reg_max = reg_max
        self.mask_dim = mask_dim
        nms_iou = float(getattr(getattr(dep, "config", None), "nms_iou", 0.0) or 0.0)
        self.k_cls = min(2, c_cls) if nms_iou > 0.0 else 1

        self.register_buffer("dfl_proj", src_head.dfl_proj.float().clone(), persistent=False)
        bs_clamped = torch.stack(
            [src_head.box_scale[lvl].detach().clamp(min=0.2, max=src_head.scale_max[lvl]).reshape(4) for lvl in range(3)]
        ).float()
        self.register_buffer("box_scale_clamped", bs_clamped, persistent=False)

        # Split dual_towers[l] directly into two disjoint groups=1 streams (zero channel Slices/Reorder!)
        self.dt_cls = nn.ModuleList()
        self.dt_geo = nn.ModuleList()
        self.cls_readout = copy.deepcopy(src_head.cls_readout)
        self.geo_readout = copy.deepcopy(src_head.geo_readout)
        self.coef_proto_bn = copy.deepcopy(src_head.coef_proto_bn)
        self.coef_spatial = copy.deepcopy(src_head.coef_spatial)

        # Split coef_readout into dense `cr_cls (c_coef -> 80)` and lazy sparse `cr_bm (c_coef -> 100)`!
        self.cr_cls = nn.ModuleList()
        has_neg = src_head.coef_neg_out is not None
        self.has_neg = has_neg

        for lvl in range(3):
            dt = src_head.dual_towers[lvl]
            t0_c: nn.Conv2d = dt[0]  # [2*c_hid, 128, 1, 1]
            t1_c: nn.Conv2d = dt[2]  # groups=2*c_hid: [2*c_hid, 1, 5, 5]
            t2_c: nn.Conv2d = dt[4]  # groups=2: [2*c_hid, c_hid, 1, 1]
            t3_c: nn.Conv2d = dt[6]  # groups=2*c_hid: [2*c_hid, 1, 5, 5]
            c_in_dt = int(t0_c.in_channels)

            pw0_c = nn.Conv2d(c_in_dt, c_hid, 1, bias=(t0_c.bias is not None))
            pw0_c.weight.data.copy_(t0_c.weight.data[:c_hid])
            if t0_c.bias is not None:
                pw0_c.bias.data.copy_(t0_c.bias.data[:c_hid])
            dw1_c = nn.Conv2d(c_hid, c_hid, int(t1_c.kernel_size[0]), padding=int(t1_c.padding[0]), groups=c_hid, bias=(t1_c.bias is not None))
            dw1_c.weight.data.copy_(t1_c.weight.data[:c_hid])
            if t1_c.bias is not None:
                dw1_c.bias.data.copy_(t1_c.bias.data[:c_hid])
            pw_c = nn.Conv2d(c_hid, c_hid, 1, bias=(t2_c.bias is not None))
            pw_c.weight.data.copy_(t2_c.weight.data[:c_hid])
            if t2_c.bias is not None:
                pw_c.bias.data.copy_(t2_c.bias.data[:c_hid])
            dw_c = nn.Conv2d(c_hid, c_hid, 5, padding=2, groups=c_hid, bias=(t3_c.bias is not None))
            dw_c.weight.data.copy_(t3_c.weight.data[:c_hid])
            if t3_c.bias is not None:
                dw_c.bias.data.copy_(t3_c.bias.data[:c_hid])
            self.dt_cls.append(nn.Sequential(pw0_c, nn.SiLU(), dw1_c, nn.SiLU(), pw_c, nn.SiLU(), dw_c, nn.SiLU()))

            pw0_g = nn.Conv2d(c_in_dt, c_hid, 1, bias=(t0_c.bias is not None))
            pw0_g.weight.data.copy_(t0_c.weight.data[c_hid:])
            if t0_c.bias is not None:
                pw0_g.bias.data.copy_(t0_c.bias.data[c_hid:])
            dw1_g = nn.Conv2d(c_hid, c_hid, int(t1_c.kernel_size[0]), padding=int(t1_c.padding[0]), groups=c_hid, bias=(t1_c.bias is not None))
            dw1_g.weight.data.copy_(t1_c.weight.data[c_hid:])
            if t1_c.bias is not None:
                dw1_g.bias.data.copy_(t1_c.bias.data[c_hid:])
            pw_g = nn.Conv2d(c_hid, c_hid, 1, bias=(t2_c.bias is not None))
            pw_g.weight.data.copy_(t2_c.weight.data[c_hid:])
            if t2_c.bias is not None:
                pw_g.bias.data.copy_(t2_c.bias.data[c_hid:])
            dw_g = nn.Conv2d(c_hid, c_hid, 5, padding=2, groups=c_hid, bias=(t3_c.bias is not None))
            dw_g.weight.data.copy_(t3_c.weight.data[c_hid:])
            if t3_c.bias is not None:
                dw_g.bias.data.copy_(t3_c.bias.data[c_hid:])
            self.dt_geo.append(nn.Sequential(pw0_g, nn.SiLU(), dw1_g, nn.SiLU(), pw_g, nn.SiLU(), dw_g, nn.SiLU()))

            # Precompute xy_bias0 & w_cm8 from coef_geom_bn[lvl]
            cm: nn.Conv2d = src_head.coef_geom_bn[lvl]
            w_cm_xy = cm.weight.data[:, :2, :, :].double()
            w_cm8 = cm.weight.data[:, 2:, :, :].float().contiguous()
            stride_l = 8 * (2 ** lvl)
            h_l = self.in_h // stride_l
            w_l = self.in_w // stride_l
            xa_buf = getattr(src_head, f"xa_{lvl}")
            if int(xa_buf.shape[1]) == h_l * w_l and self.in_h == self.in_w:
                xa0 = xa_buf.double()
                ya0 = getattr(src_head, f"ya_{lvl}").double()
                center_l = getattr(src_head, f"center_{lvl}").float().clone()
            else:
                yy, xx = torch.meshgrid(
                    torch.arange(h_l, dtype=torch.float64),
                    torch.arange(w_l, dtype=torch.float64),
                    indexing="ij",
                )
                center_d = (torch.stack((xx, yy), dim=-1).reshape(-1, 2) + 0.5) * float(stride_l)
                xa0 = (2.0 * center_d[:, 0] / float(self.in_w) - 1.0)[None, :, None]
                ya0 = (2.0 * center_d[:, 1] / float(self.in_h) - 1.0)[None, :, None]
                center_l = center_d.float()
            xy0 = torch.cat((xa0, ya0), dim=-1).transpose(1, 2).reshape(1, 2, h_l, w_l)
            xy_b = F.conv2d(xy0, w_cm_xy).float()
            if cm.bias is not None:
                xy_b = xy_b + cm.bias.detach().float().view(1, c_coef, 1, 1)
            self.register_buffer(f"xy_bias0_{lvl}", xy_b.contiguous(), persistent=False)
            self.register_buffer(f"w_cm8_{lvl}", w_cm8, persistent=False)
            self.register_buffer(f"center_{lvl}", center_l, persistent=False)

            cr_full: nn.Conv2d = src_head.coef_readout[lvl]
            w_cr = cr_full.weight.detach().float().view(mask_dim + c_cls + c_dfl + 4, c_coef)
            b_cr = cr_full.bias.detach().float()

            c_cls_conv = nn.Conv2d(c_coef, c_cls, 1, bias=True)
            c_cls_conv.weight.data.copy_(w_cr[mask_dim : mask_dim + c_cls].view(c_cls, c_coef, 1, 1))
            c_cls_conv.bias.data.copy_(b_cr[mask_dim : mask_dim + c_cls])
            self.cr_cls.append(c_cls_conv)

            w_bm = torch.cat((w_cr[:mask_dim], w_cr[mask_dim + c_cls :]), dim=0).t().contiguous()  # [c_coef, 100]
            b_bm = torch.cat((b_cr[:mask_dim], b_cr[mask_dim + c_cls :]), dim=0).clone()
            if has_neg:
                neg_c: nn.Conv2d = src_head.coef_neg_out[lvl]
                if neg_c.bias is not None:
                    b_bm[:mask_dim] = b_bm[:mask_dim] + neg_c.bias.detach().float()
                self.register_buffer(
                    f"w_neg_{lvl}", neg_c.weight.detach().float().view(mask_dim, c_coef).t().contiguous(), persistent=False
                )
            self.register_buffer(f"w_cr_bm_{lvl}", w_bm, persistent=False)
            self.register_buffer(f"b_cr_bm_{lvl}", b_bm.reshape(-1).contiguous(), persistent=False)

        # Vernier parameters
        v = src_head.vernier
        self.has_vernier = v is not None
        if self.has_vernier:
            self.v_passes = int(v.passes)
            self.v_bins = int(v.bins)
            self.v_sign_split = bool(v.sign_split_dcls)
            self.register_buffer("v_tau", v.tau.float().clone(), persistent=False)
            self.register_buffer("v_nu", v.nu.float().clone(), persistent=False)
            self.register_buffer("v_dfl_grid", v.dfl_grid.float().clone(), persistent=False)
            self.register_buffer("v_strides_3", v.strides_3.float().view(3, 1, 1).clone(), persistent=False)
            for wn in (
                "w_pr", "b_pr",
                "w_e0", "b_e0", "w_e2", "b_e2",
                "w_b0", "b_b0", "w_b2", "b_b2",
                "w_vd", "b_vd", "w_ao", "b_ao",
            ):
                self.register_buffer(f"v_{wn}", getattr(v, wn).detach().float().contiguous(), persistent=False)
            self.register_buffer("v_w_pr_t", v.w_pr.detach().float().transpose(1, 2).contiguous(), persistent=False)  # [3, 8, 32]
            self.register_buffer("v_b_pr_t", v.b_pr.detach().float().transpose(1, 2).unsqueeze(1).contiguous(), persistent=False)  # [3, 1, 8, 1]

        # Optional post_coef_geom parameters (used in detection / large presets)
        self.has_post_geom = src_head.post_coef_geom is not None
        if self.has_post_geom:
            pg_mods = list(src_head.post_coef_geom)
            pg_w8 = torch.stack([m.weight.detach().float()[:, 2:].t().contiguous() for m in pg_mods], dim=0)  # [3, 8, mask_dim]
            self.register_buffer("pg_w8", pg_w8, persistent=False)
            if pg_mods[0].bias is not None:
                pg_b = torch.stack([m.bias.detach().float().unsqueeze(0) for m in pg_mods], dim=0)  # [3, 1, mask_dim]
            else:
                pg_b = torch.zeros((3, 1, mask_dim), dtype=torch.float32)
            self.register_buffer("pg_b", pg_b.contiguous(), persistent=False)

        # BoxProtoSolver parameters
        s = src_head.proto_solver
        # The solver also adjusts class logits. Only omit mask *outputs* for
        # detection exports, otherwise fine-tuned boxes can lose most of their score.
        self.has_solver = s is not None
        if self.has_solver:
            self.s_passes = int(s.passes)
            self.s_sign_split = bool(s.sign_split_dcls)
            self.s_has_gs = s.gs_scale is not None
            self.register_buffer("s_grid_u", s.grid_u.float().clone(), persistent=False)
            self.register_buffer("s_grid_v", s.grid_v.float().clone(), persistent=False)
            self.register_buffer("s_core_ring_w", s.core_ring_w.float().clone(), persistent=False)
            self.register_buffer("s_ring_core_w", s.ring_core_w.float().clone(), persistent=False)
            self.register_buffer("s_ring_w", s.ring_w.float().clone(), persistent=False)
            self.register_buffer("s_ring_mask", s.ring_mask.float().clone(), persistent=False)
            if self.s_has_gs:
                self.register_buffer("s_gs_scale", s.gs_scale.detach().float().clone(), persistent=False)
            for spn in ("w_sp", "w_spm", "w_c", "w_rms", "b_0"):
                self.register_buffer(f"s_{spn}", getattr(s, spn).detach().float().contiguous(), persistent=False)
            self.s_chan_tail = copy.deepcopy(s.chan_tail).float().eval()
            self.s_cross_body = copy.deepcopy(s.cross_body).float().eval()
            self.s_cross_coef = copy.deepcopy(s.cross_coef).float().eval()
            self.s_cls_out = copy.deepcopy(s.cls_out).float().eval()

            s_vec = torch.cat(
                [torch.full((n_l,), st_f, dtype=torch.float32) for n_l, st_f in zip(self.k_v_levels, (8.0, 16.0, 32.0))],
                dim=0,
            ).unsqueeze(0)
            eye3 = torch.eye(3, dtype=torch.float32)
            lvl_oh = torch.cat(
                [eye3[lvl : lvl + 1].expand(n_l, 3) for lvl, n_l in enumerate(self.k_v_levels)], dim=0
            ).unsqueeze(0)
            self.register_buffer("s_stride_vec_all", s_vec, persistent=False)
            self.register_buffer("s_lvl_oh_all", lvl_oh, persistent=False)

        for p in self.parameters():
            p.requires_grad_(False)

    def to_trt_fp16(self) -> "SparrowHyperOnnxModel":
        """Convert heavy dense trunk, BiFPN, ProtoGen, and DualTowers (>95% of MACs) to FP16 while keeping TopK/GridSample/Refiners in FP32."""
        self.inv_std = self.inv_std.half()
        self.neg_mean_std = self.neg_mean_std.half()
        for mod in (
            self.backbone,
            self.fusion,
            self.proto_gen,
            self.dt_cls,
            self.dt_geo,
            self.cls_readout,
            self.geo_readout,
        ):
            mod.half()
        return self

    def forward(self, images: torch.Tensor):
        b = images.shape[0]
        img_h = self.in_h
        img_w = self.in_w
        inv_w = 1.0 / float(img_w)
        inv_h = 1.0 / float(img_h)
        inv_w2 = 2.0 / float(img_w)
        inv_h2 = 2.0 / float(img_h)

        normed = images.to(self.inv_std.dtype) * self.inv_std + self.neg_mean_std
        maps = self.backbone(normed)
        feats = self.fusion(maps)
        protos = self.proto_gen(maps[0], feats).float()  # [B, 32, in_h//4, in_w//4]

        c_coef, c_dfl = self.c_coef, 4 * self.reg_max
        k_cls = self.k_cls
        pen = self.peak_priority_penalty
        pooled_proto = protos

        box_lvls = []
        coef_lvls = []
        cls_v_lvls = []
        cls_i_lvls = []
        geo_reds = []
        geom8_0_lvls = []
        peak_lvls = []

        for lvl, (feat, stride) in enumerate(zip(feats, (8, 16, 32))):
            kv = self.k_v_levels[lvl]
            h = img_h // stride
            w = img_w // stride
            hw = h * w

            ct = self.dt_cls[lvl](feat)
            gt = self.dt_geo[lvl](feat)
            clr_out = self.cls_readout[lvl](ct).float()
            ger_out = self.geo_readout[lvl](gt).float()

            coef_base = clr_out[:, :c_coef] + ger_out[:, :c_coef]
            cls_0 = clr_out[:, c_coef:]
            dfl_0 = ger_out[:, c_coef : c_coef + c_dfl]
            if self.has_vernier:
                geo_reds.append(ger_out[:, c_coef + c_dfl :])

            scale = self.box_scale_clamped[lvl]
            dfl_0_prob = dfl_0.reshape(-1, 4, 16, hw).transpose(2, 3).softmax(dim=-1)
            dist_0 = (
                torch.matmul(dfl_0_prob, self.dfl_proj.view(16, 1))
                .reshape(-1, 4, hw)
                * (scale * float(stride)).view(1, 4, 1)
            )
            center_t = getattr(self, f"center_{lvl}").t().unsqueeze(0)
            x1_0 = center_t[:, 0:1] - dist_0[:, 0:1]
            y1_0 = center_t[:, 1:2] - dist_0[:, 1:2]
            x2_0 = center_t[:, 0:1] + dist_0[:, 2:3]
            y2_0 = center_t[:, 1:2] + dist_0[:, 3:4]

            xc = (x1_0 + x2_0) * inv_w - 1.0
            yc = (y1_0 + y2_0) * inv_h - 1.0
            bw = ((x2_0 - x1_0) * inv_w).clamp(min=1e-3, max=2.0)
            bh = ((y2_0 - y1_0) * inv_h).clamp(min=1e-3, max=2.0)
            geom8 = torch.cat(
                (xc, yc, bw, bh, xc.square() - (1.0 / 3.0), yc.square() - (1.0 / 3.0), xc * yc, (bw * bh).sqrt()),
                dim=1,
            ).reshape(-1, 8, h, w)

            pooled_proto = F.avg_pool2d(pooled_proto, 2, 2)
            xy_bias = getattr(self, f"xy_bias0_{lvl}")
            w_cm8 = getattr(self, f"w_cm8_{lvl}")
            u_coef = coef_base + self.coef_proto_bn[lvl](pooled_proto) + xy_bias + F.conv2d(geom8, w_cm8)

            coef_hid0 = F.silu(u_coef)
            coef_hid = coef_hid0 + self.coef_spatial[lvl](coef_hid0)

            # 100% exact class logits with 3x3 local-peak selection priority -> sparse TopK(k=2) on ONLY kv cells!
            cls_flat = (cls_0 + self.cr_cls[lvl](coef_hid)).reshape(-1, self.num_classes, hw)  # [B, C, HW]
            cls_max = cls_flat.amax(dim=1)  # [B, HW]
            if pen > 0.0:
                cm_2d = cls_max.reshape(-1, 1, h, w)
                pk_flat = (cm_2d >= F.max_pool2d(cm_2d, kernel_size=3, stride=1, padding=1)).reshape(-1, hw).to(cls_max.dtype)
                _, idx_l = torch.topk(cls_max - pen * (1.0 - pk_flat), k=kv, dim=1)  # [B, kv]
                peak_lvls.append(pk_flat.gather(1, idx_l))
            else:
                _, idx_l = torch.topk(cls_max, k=kv, dim=1)  # [B, kv]

            # Gather ONLY `kv` surviving candidates and evaluate 1x1 box/mask/top-2 readouts sparsely!
            hid_k = coef_hid.reshape(-1, c_coef, hw).gather(2, idx_l[:, None, :].expand(-1, c_coef, -1)).transpose(1, 2)
            bm_k = torch.matmul(hid_k, getattr(self, f"w_cr_bm_{lvl}")) + getattr(self, f"b_cr_bm_{lvl}")  # [B, kv, 100]
            coef_k = bm_k[:, :, : self.mask_dim]
            if self.has_neg:
                uneg_flat = (coef_hid0 - u_coef).reshape(-1, c_coef, hw)
                uneg_k = uneg_flat.gather(2, idx_l[:, None, :].expand(-1, c_coef, -1)).transpose(1, 2)
                coef_k = coef_k + torch.matmul(uneg_k, getattr(self, f"w_neg_{lvl}"))

            dfl0_k = dfl_0.reshape(-1, c_dfl, hw).gather(2, idx_l[:, None, :].expand(-1, c_dfl, -1)).transpose(1, 2)
            dfl_k = dfl0_k + bm_k[:, :, self.mask_dim : self.mask_dim + c_dfl]
            ref_k = bm_k[:, :, self.mask_dim + c_dfl :]

            cls_k = cls_flat.gather(2, idx_l[:, None, :].expand(-1, self.num_classes, -1)).transpose(1, 2)  # [B, kv, 80]
            cv_k, ci_k = torch.topk(cls_k, k=k_cls, dim=-1)
            ctr_k = getattr(self, f"center_{lvl}").unsqueeze(0).expand(b, -1, -1).gather(1, idx_l[:, :, None].expand(-1, -1, 2))

            dfl_prob = dfl_k.reshape(-1, kv, 4, self.reg_max).softmax(dim=-1)
            # Core ML's matmul needs an explicit column vector on the right.
            dist = torch.matmul(dfl_prob, self.dfl_proj[:, None]).squeeze(-1) * scale.view(1, 1, 4)
            fine = torch.tanh(ref_k)
            distance = (dist + fine) * float(stride)
            box_k = torch.cat((ctr_k - distance[..., :2], ctr_k + distance[..., 2:]), dim=-1)

            box_lvls.append(box_k)
            coef_lvls.append(coef_k)
            cls_v_lvls.append(cv_k)
            cls_i_lvls.append(ci_k)
            if self.has_post_geom:
                g8_flat = geom8.reshape(-1, 8, hw)
                g8_k = g8_flat.gather(2, idx_l[:, None, :].expand(-1, 8, -1)).transpose(1, 2)  # [B, kv, 8]
                geom8_0_lvls.append(g8_k)

        # 2. Asymmetric Per-Level 2-Pass Vernier Refiner with Fused Single `protos` GridSample (ZERO ScatterND!)
        n_v_tot = self.k_v
        cls_i_all = torch.cat(cls_i_lvls, dim=1)  # [B, n_v_tot, k_cls]
        peak_all = torch.cat(peak_lvls, dim=1) if pen > 0.0 else None

        if self.has_vernier:
            cur_boxes = list(box_lvls)
            h_vecs: list[torch.Tensor] = []
            tau_b = self.v_tau[None, None, :, None]
            nu_b = self.v_nu[None, None, None, :]
            for p in range(self.v_passes):
                ps = float(0.5 ** p)
                v_grids = []
                steps_ltrb = []
                bws_bhs = []
                xys = []
                for lvl in range(3):
                    kv_l = self.k_v_levels[lvl]
                    x1, y1, x2, y2 = cur_boxes[lvl].unbind(-1)
                    bw = (x2 - x1).clamp(min=2.0)
                    bh = (y2 - y1).clamp(min=2.0)
                    sx = (0.045 * bw).clamp(min=2.5, max=9.0) * ps
                    sy = (0.045 * bh).clamp(min=2.5, max=9.0) * ps
                    steps_ltrb.append(torch.stack((sx, sy, sx, sy), dim=-1))
                    bws_bhs.append((bw, bh))
                    xys.append((x1, y1, x2, y2))

                    tx = (x1[..., None, None] + tau_b * bw[..., None, None]).expand(-1, -1, -1, 5)
                    ty = (y1[..., None, None] + tau_b * bh[..., None, None]).expand(-1, -1, -1, 5)
                    nx_l = (x1[..., None, None] - nu_b * sx[..., None, None]).expand(-1, -1, 3, -1)
                    nx_r = (x2[..., None, None] + nu_b * sx[..., None, None]).expand(-1, -1, 3, -1)
                    ny_t = (y1[..., None, None] - nu_b * sy[..., None, None]).expand(-1, -1, 3, -1)
                    ny_b = (y2[..., None, None] + nu_b * sy[..., None, None]).expand(-1, -1, 3, -1)
                    px = torch.stack((nx_l, tx, nx_r, tx), dim=2) * inv_w2 - 1.0
                    py = torch.stack((ty, ny_t, ty, ny_b), dim=2) * inv_h2 - 1.0
                    # Preserve side/tangent/normal order without a rank-six intermediate.
                    v_grids.append(torch.stack((px.reshape(b, kv_l, 60), py.reshape(b, kv_l, 60)), dim=-1))

                v_grid_cat = torch.cat(v_grids, dim=1)  # [B, n_v_tot, 60, 2]
                sp_samp = F.grid_sample(protos, v_grid_cat, mode="bilinear", padding_mode="border", align_corners=False)

                next_h_vecs = []
                off_v = 0
                for lvl in range(3):
                    kv_l = self.k_v_levels[lvl]
                    stride_f = float(8 << lvl)
                    sp_l = sp_samp[:, :, off_v : off_v + kv_l, :]
                    off_v += kv_l
                    p_vis_l = F.conv2d(
                        sp_l,
                        self.v_w_pr_t[lvl].reshape(8, self.mask_dim, 1, 1),
                        self.v_b_pr[lvl].reshape(8),
                    )
                    coef_l_cf = coef_lvls[lvl].transpose(1, 2).unsqueeze(-1)
                    m_logit_l = (sp_l * coef_l_cf).sum(dim=1, keepdim=True)
                    e_tap_l = torch.cat(
                        (m_logit_l.sigmoid(), torch.tanh(0.25 * m_logit_l), p_vis_l), dim=1
                    ).reshape(b, 10, kv_l * 4, 3, 5)
                    em20_l = (
                        torch.cat((e_tap_l.amax(dim=3), e_tap_l.mean(dim=3)), dim=1)
                        .permute(0, 2, 3, 1)
                        .reshape(-1, 100)
                    )
                    e_h_l = F.silu(torch.addmm(self.v_b_e0[lvl].reshape(-1), em20_l, self.v_w_e0[lvl]))
                    e_enc_l = F.silu(torch.addmm(self.v_b_e2[lvl].reshape(-1), e_h_l, self.v_w_e2[lvl])).reshape(-1, 96)

                    x1, y1, x2, y2 = xys[lvl]
                    xc, yc = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
                    gx = torch.stack((xc, x1, xc, x2, xc), dim=-1) * inv_w2 - 1.0
                    gy = torch.stack((yc, yc, y1, yc, y2), dim=-1) * inv_h2 - 1.0
                    g_l = F.grid_sample(
                        geo_reds[lvl],
                        torch.stack((gx, gy), dim=-1),
                        mode="bilinear",
                        padding_mode="border",
                        align_corners=False,
                    )
                    geom_l = g_l.permute(0, 2, 3, 1).reshape(-1, 60)

                    bw, bh = bws_bhs[lvl]
                    meta_l = torch.stack(
                        ((bw / stride_f).log(), (bh / stride_f).log(), torch.full_like(bw, float(p))), dim=-1
                    ).reshape(-1, 3)
                    joint_l = torch.cat((e_enc_l, geom_l, meta_l), dim=-1)
                    bh0_l = F.silu(torch.addmm(self.v_b_b0[lvl].reshape(-1), joint_l, self.v_w_b0[lvl]))
                    h_vec_l = F.silu(torch.addmm(self.v_b_b2[lvl].reshape(-1), bh0_l, self.v_w_b2[lvl]))
                    next_h_vecs.append(h_vec_l)

                    vdfl_l = torch.addmm(self.v_b_vd[lvl].reshape(-1), h_vec_l, self.v_w_vd[lvl]).reshape(
                        -1, kv_l, 4, self.v_bins
                    )
                    offset = torch.matmul(vdfl_l.softmax(dim=-1), self.v_dfl_grid[:, None]).squeeze(-1)
                    delta_px_l = offset * steps_ltrb[lvl]
                    cur_boxes[lvl] = torch.cat(
                        (cur_boxes[lvl][..., :2] - delta_px_l[..., :2], cur_boxes[lvl][..., 2:] + delta_px_l[..., 2:]),
                        dim=-1,
                    )
                h_vecs = next_h_vecs

            coef_outs = []
            cls_v_outs = []
            for lvl in range(3):
                kv_l = self.k_v_levels[lvl]
                aux_l = torch.addmm(self.v_b_ao[lvl].reshape(-1), h_vecs[lvl], self.v_w_ao[lvl]).reshape(
                    -1, kv_l, 1 + self.mask_dim
                )
                coef_l = coef_lvls[lvl] + aux_l[..., 1:]
                if self.has_post_geom:
                    gx1, gy1, gx2, gy2 = cur_boxes[lvl].unbind(-1)
                    gxc = (gx1 + gx2) * inv_w - 1.0
                    gyc = (gy1 + gy2) * inv_h - 1.0
                    gbw = ((gx2 - gx1) * inv_w).clamp(min=1e-3, max=2.0)
                    gbh = ((gy2 - gy1) * inv_h).clamp(min=1e-3, max=2.0)
                    g8_fin = torch.stack(
                        (gxc, gyc, gbw, gbh, gxc.square() - (1.0 / 3.0), gyc.square() - (1.0 / 3.0), gxc * gyc, (gbw * gbh).sqrt()),
                        dim=-1,
                    )
                    dg8 = (g8_fin - geom8_0_lvls[lvl]).reshape(-1, 8).to(self.pg_w8.dtype)
                    coef_l = coef_l + torch.addmm(self.pg_b[lvl].reshape(-1), dg8, self.pg_w8[lvl]).reshape(
                        -1, kv_l, self.mask_dim
                    )
                coef_outs.append(coef_l)
                cls_v_outs.append(_apply_dcls(cls_v_lvls[lvl], aux_l[..., :1], self.v_sign_split))

            box_all = torch.cat(cur_boxes, dim=1)
            coef_all = torch.cat(coef_outs, dim=1)
            cls_v_all = torch.cat(cls_v_outs, dim=1)
        else:
            coef_outs = []
            for lvl in range(3):
                kv_l = self.k_v_levels[lvl]
                coef_l = coef_lvls[lvl]
                if self.has_post_geom:
                    gx1, gy1, gx2, gy2 = box_lvls[lvl].unbind(-1)
                    gxc = (gx1 + gx2) * inv_w - 1.0
                    gyc = (gy1 + gy2) * inv_h - 1.0
                    gbw = ((gx2 - gx1) * inv_w).clamp(min=1e-3, max=2.0)
                    gbh = ((gy2 - gy1) * inv_h).clamp(min=1e-3, max=2.0)
                    g8_fin = torch.stack(
                        (gxc, gyc, gbw, gbh, gxc.square() - (1.0 / 3.0), gyc.square() - (1.0 / 3.0), gxc * gyc, (gbw * gbh).sqrt()),
                        dim=-1,
                    )
                    dg8 = (g8_fin - geom8_0_lvls[lvl]).reshape(-1, 8).to(self.pg_w8.dtype)
                    coef_l = coef_l + torch.addmm(self.pg_b[lvl].reshape(-1), dg8, self.pg_w8[lvl]).reshape(
                        -1, kv_l, self.mask_dim
                    )
                coef_outs.append(coef_l)
            box_all = torch.cat(box_lvls, dim=1)
            coef_all = torch.cat(coef_outs, dim=1)
            cls_v_all = torch.cat(cls_v_lvls, dim=1)

        # 3. Global Funnel Narrowing (n_v_tot -> ks) + Dense 2-Pass BoxProtoSolver (ZERO ScatterND!)
        ks = min(self.k_s, n_v_tot)
        if self.has_solver:
            if ks < n_v_tot:
                rank_logits = cls_v_all[:, :, 0] - pen * (1.0 - peak_all) if peak_all is not None else cls_v_all[:, :, 0]
                _, order_idx = torch.topk(rank_logits, k=n_v_tot, dim=1)
                s_idx = order_idx[:, :ks]
                r_idx = order_idx[:, ks:]
                box_s = box_all.gather(1, s_idx[:, :, None].expand(-1, -1, 4))
                coef_s = coef_all.gather(1, s_idx[:, :, None].expand(-1, -1, self.mask_dim))
                cls_v_s = cls_v_all.gather(1, s_idx[:, :, None].expand(-1, -1, k_cls))
                cls_i_s = cls_i_all.gather(1, s_idx[:, :, None].expand(-1, -1, k_cls))
                stride_vec = self.s_stride_vec_all.expand(b, -1).gather(1, s_idx)
                lvl_oh = self.s_lvl_oh_all.expand(b, -1, -1).gather(1, s_idx[:, :, None].expand(-1, -1, 3))
            else:
                box_s, coef_s, cls_v_s, cls_i_s = box_all, coef_all, cls_v_all, cls_i_all
                stride_vec = self.s_stride_vec_all.expand(b, -1)
                lvl_oh = self.s_lvl_oh_all.expand(b, -1, -1)

            dt_s = self.s_w_sp.dtype
            box_s = box_s.to(dt_s)
            coef_s = coef_s.to(dt_s)
            cls_v_s = cls_v_s.to(dt_s)
            stride_vec = stride_vec.to(dt_s)
            lvl_oh = lvl_oh.to(dt_s)

            x1, y1, x2, y2 = box_s.unbind(-1)
            bw = (x2 - x1).clamp(min=2.0)
            bh = (y2 - y1).clamp(min=2.0)
            gx = x1[..., None] + self.s_grid_u[None, None, :] * bw[..., None]
            gy = y1[..., None] + self.s_grid_v[None, None, :] * bh[..., None]
            s_grid = torch.stack((gx * inv_w2 - 1.0, gy * inv_h2 - 1.0), dim=-1).to(protos.dtype)

            sp = F.grid_sample(protos, s_grid, mode="bilinear", padding_mode="border", align_corners=False)
            sp_nf = sp.permute(0, 2, 1, 3).contiguous().reshape(-1, self.mask_dim, 49).to(dt_s)

            mu_both = torch.matmul(sp_nf, self.s_core_ring_w)
            mu_core, mu_ring = mu_both[:, :, 0], mu_both[:, :, 1]
            rms_p = sp_nf.square().mean(dim=-1).clamp(min=1e-4).sqrt()
            base_chan = F.linear(sp_nf, self.s_w_sp, self.s_b_0) + rms_p.unsqueeze(-1) * self.s_w_rms
            geom_meta = torch.stack(
                ((bw / stride_vec).log(), (bh / stride_vec).log(), bw * inv_w, bh * inv_h), dim=-1
            ).reshape(-1, 4)
            lvl_oh_flat = lvl_oh.reshape(-1, 3)

            cur_c = coef_s.reshape(-1, self.mask_dim)
            cross_h = None
            for p in range(self.s_passes):
                z_cur = torch.bmm(cur_c.unsqueeze(1), sp_nf).squeeze(1)
                m_cur = z_cur.sigmoid()
                m_rc = m_cur.unsqueeze(-1) * self.s_ring_core_w
                g_both = torch.bmm(sp_nf, m_rc)
                m_means = m_rc.sum(dim=1)
                m_ring_mean, m_core_mean = m_means[:, 0:1], m_means[:, 1:2]
                g_bleed = g_both[:, :, 0]
                g_fg = (g_both[:, :, 1] / m_core_mean.clamp(min=1e-3)).clamp(min=-512.0, max=512.0)

                h_chan = (
                    base_chan
                    + F.linear(sp_nf * m_cur.unsqueeze(1), self.s_w_spm)
                    + cur_c.unsqueeze(-1) * self.s_w_c
                )
                chan_out = self.s_chan_tail(h_chan)
                dc_equiv = chan_out[:, :, 0]
                ctx_c = chan_out[:, :, 1]
                m_ring_max = (m_cur * self.s_ring_mask[None, :]).amax(dim=-1, keepdim=True)
                p_flag = torch.full_like(m_core_mean, float(p))

                cross_in = torch.cat(
                    (cur_c, mu_core, mu_ring, g_bleed, g_fg, ctx_c, geom_meta, lvl_oh_flat, m_core_mean, m_ring_mean, m_ring_max, p_flag),
                    dim=-1,
                )
                cross_h = self.s_cross_body(cross_in)
                dc_total = dc_equiv + self.s_cross_coef(cross_h)

                if self.s_has_gs:
                    # Max-rescaled Gram-Schmidt keeps all squared norms in [1e-4, 32.0] (100% immune to TensorRT FP16 overflow/underflow)
                    fg_scale = g_fg.abs().amax(dim=-1, keepdim=True).clamp(min=1e-3)
                    g_fg_u = g_fg / fg_scale
                    fg_u_sq = g_fg_u.square().sum(dim=-1, keepdim=True).clamp(min=1e-3)
                    proj_u = (g_bleed * g_fg_u).sum(dim=-1, keepdim=True) / fg_u_sq
                    d_perp = g_bleed - proj_u * g_fg_u
                    dp_scale = d_perp.abs().amax(dim=-1, keepdim=True).clamp(min=1e-3)
                    dp_u = d_perp / dp_scale
                    dp_u_norm = dp_u.square().sum(dim=-1, keepdim=True).clamp(min=1e-4).sqrt()
                    d_hat = dp_u / dp_u_norm
                    d_norm = dp_scale * dp_u_norm
                    ring_proj_sq = torch.bmm(d_hat.unsqueeze(1), sp_nf).squeeze(1).square()
                    ring_curv = 0.25 * (ring_proj_sq * self.s_ring_w[None, :]).sum(dim=-1, keepdim=True)
                    lm_damp = (0.0625 * rms_p.square().mean(dim=-1, keepdim=True)).clamp(min=1e-4)
                    delta_mm = (d_norm / (ring_curv + lm_damp)) * d_hat
                    dc_total = dc_total - self.s_gs_scale[p] * delta_mm

                cur_c = cur_c + dc_total

            d_cls_s = self.s_cls_out(cross_h).reshape(-1, ks, 1)
            coef_s_out = cur_c.reshape(-1, ks, self.mask_dim)
            cls_v_s_out = _apply_dcls(cls_v_s, d_cls_s, self.s_sign_split)
            if ks < n_v_tot:
                box_r = box_all.gather(1, r_idx[:, :, None].expand(-1, -1, 4)).to(box_s.dtype)
                coef_r = coef_all.gather(1, r_idx[:, :, None].expand(-1, -1, self.mask_dim)).to(coef_s_out.dtype)
                cls_v_r = cls_v_all.gather(1, r_idx[:, :, None].expand(-1, -1, k_cls)).to(cls_v_s_out.dtype)
                cls_i_r = cls_i_all.gather(1, r_idx[:, :, None].expand(-1, -1, k_cls))
                box_final_pool = torch.cat((box_s, box_r), dim=1)
                coef_final_pool = torch.cat((coef_s_out, coef_r), dim=1)
                cls_v_final_pool = torch.cat((cls_v_s_out, cls_v_r), dim=1)
                cls_i_final_pool = torch.cat((cls_i_s, cls_i_r), dim=1)
            else:
                box_final_pool = box_s
                coef_final_pool = coef_s_out
                cls_v_final_pool = cls_v_s_out
                cls_i_final_pool = cls_i_s
        else:
            box_final_pool, coef_final_pool, cls_v_final_pool, cls_i_final_pool = (
                box_all, coef_all, cls_v_all, cls_i_all
            )

        # 4. Final TopK(max_detections) Selection (matches InferenceModel output contract 1:1!)
        n_pool = n_v_tot
        k_out = min(self.max_detections, n_pool * k_cls)
        if k_cls == 1:
            sel_logits, out_idx = torch.topk(cls_v_final_pool.squeeze(-1), k=k_out, dim=1)
            labels = cls_i_final_pool.squeeze(-1).gather(1, out_idx)
        else:
            flat_logits = cls_v_final_pool.reshape(-1, n_pool * k_cls)
            flat_labels = cls_i_final_pool.reshape(-1, n_pool * k_cls)
            sel_logits, flat_idx = torch.topk(flat_logits, k=k_out, dim=1)
            out_idx = torch.div(flat_idx, k_cls, rounding_mode="floor").long()
            labels = flat_labels.gather(1, flat_idx)

        scores = sel_logits.sigmoid()
        boxes_out = box_final_pool.gather(1, out_idx[:, :, None].expand(-1, -1, 4))
        detections = torch.cat((boxes_out.float(), scores.float().unsqueeze(-1), labels.float().unsqueeze(-1)), dim=-1)
        if not self.include_masks:
            return detections
        coefs_out = coef_final_pool.gather(1, out_idx[:, :, None].expand(-1, -1, self.mask_dim))
        return detections, coefs_out.float(), protos.float()


def _output_rows(module: nn.Conv2d, rows: list[int] | slice) -> nn.Conv2d:
    """Select independent outputs of a 1x1 projection without introducing a runtime gather."""
    if module.groups != 1 or module.kernel_size != (1, 1):
        raise ValueError("Class selection requires independent 1x1 head projections.")
    result = copy.deepcopy(module)
    result.weight = nn.Parameter(module.weight.detach()[rows].clone(), requires_grad=False)
    if module.bias is not None:
        result.bias = nn.Parameter(module.bias.detach()[rows].clone(), requires_grad=False)
    result.out_channels = result.weight.shape[0]
    return result


def _select_dense_class(meta: dict, class_name: str) -> int:
    """Keep the original category ID while remapping the selected output to channel zero."""
    names = meta["class_names"]
    if names.count(class_name) != 1:
        raise ValueError(f"Expected a unique checkpoint class named {class_name!r}. Check model.names.")
    index = names.index(class_name)
    meta.update(num_classes=1, class_names=[class_name], category_ids=[meta["category_ids"][index]])
    return index


class SparrowNpuOnnxModel(nn.Module):
    """100% `GridSample`-free, `TopK`-free, `Gather`-free Pure-Conv ONNX graph for Edge NPUs & WebGPU.

    Targets fixed-function NPU compilers (`Hailo-8/8L`, `Rockchip RKNN`, `Qualcomm QNN`, `TFLite`,
    `NCNN`) and `onnxruntime-web` (`WebGPU` / `WASM`) where `GridSample` or `TopK` are unsupported
    or trigger host CPU graph splits.

    Outputs:
      - `boxes`:        `float32 [B, N_anch, 4]` (`[x1, y1, x2, y2]` in letterbox pixels)
      - `scores`:       `float32 [B, N_anch, num_classes]` (calibrated class probabilities in `[0, 1]`)
      - `coefficients`: `float32 [B, N_anch, 32]` (when `include_masks=True`)
      - `prototypes`:   `float32 [B, 32, H/4, W/4]` (when `include_masks=True`)
    """

    def __init__(
        self,
        model: nn.Module,
        size: int | tuple[int, int] = 640,
        include_masks: bool = True,
    ) -> None:
        super().__init__()
        base = SparrowHyperOnnxModel(model, size=size, max_detections=100, include_masks=include_masks)
        self.include_masks = bool(include_masks)
        self.in_h = base.in_h
        self.in_w = base.in_w
        self.c_coef = base.c_coef
        self.num_classes = base.num_classes
        self.reg_max = base.reg_max
        self.mask_dim = base.mask_dim
        self.has_neg = base.has_neg

        self.register_buffer("inv_std", base.inv_std.clone(), persistent=False)
        self.register_buffer("neg_mean_std", base.neg_mean_std.clone(), persistent=False)
        self.register_buffer("box_scale_clamped", base.box_scale_clamped.clone(), persistent=False)

        # Express DFL bin expectation as a 4-group 1x1 Conv2d [4, 16, 1, 1] for pure-Conv NPU execution
        dfl_conv = nn.Conv2d(4 * self.reg_max, 4, 1, groups=4, bias=False)
        proj_w = base.dfl_proj.view(1, self.reg_max, 1, 1).repeat(4, 1, 1, 1)
        dfl_conv.weight.data.copy_(proj_w)
        self.dfl_conv = dfl_conv

        self.backbone = base.backbone
        self.fusion = base.fusion
        self.proto_gen = base.proto_gen
        self.dt_cls = base.dt_cls
        self.dt_geo = base.dt_geo
        self.cls_readout = base.cls_readout
        self.geo_readout = base.geo_readout
        self.coef_proto_bn = base.coef_proto_bn
        self.coef_spatial = base.coef_spatial
        self.cr_cls = base.cr_cls

        self.cr_bm_conv = nn.ModuleList()
        self.neg_conv = nn.ModuleList()
        src_head = base.__dict__["model"].head
        c_dfl = 4 * self.reg_max
        for lvl in range(3):
            self.register_buffer(f"xy_bias0_{lvl}", getattr(base, f"xy_bias0_{lvl}").clone(), persistent=False)
            self.register_buffer(f"w_cm8_{lvl}", getattr(base, f"w_cm8_{lvl}").clone(), persistent=False)
            ctr_hw = getattr(base, f"center_{lvl}").t().reshape(1, 2, self.in_h // (8 << lvl), self.in_w // (8 << lvl))
            self.register_buffer(f"center_map_{lvl}", ctr_hw.contiguous(), persistent=False)

            cr_full: nn.Conv2d = src_head.coef_readout[lvl]
            bm_out = self.mask_dim + c_dfl + 4
            conv_bm = nn.Conv2d(self.c_coef, bm_out, 1, bias=True)
            idx_bm = list(range(0, self.mask_dim)) + list(range(self.mask_dim + self.num_classes, self.mask_dim + self.num_classes + c_dfl + 4))
            conv_bm.weight.data.copy_(cr_full.weight.detach().float()[idx_bm])
            conv_bm.bias.data.copy_(cr_full.bias.detach().float()[idx_bm])
            self.cr_bm_conv.append(conv_bm)

            if self.has_neg and src_head.coef_neg_out is not None:
                self.neg_conv.append(copy.deepcopy(src_head.coef_neg_out[lvl]))

    def select_detection_outputs(self, class_index: int | None) -> None:
        """Prune unused projection rows before export, keeping the runtime's native box decoder."""
        if self.include_masks:
            raise ValueError("Class selection requires a detection-only graph.")
        for i in range(len(self.cls_readout)):
            if class_index is not None:
                rows = [*range(self.c_coef), self.c_coef + class_index]
                self.cls_readout[i] = _output_rows(self.cls_readout[i], rows)
                self.cr_cls[i] = _output_rows(self.cr_cls[i], [class_index])
            # The dense path never consumes Vernier features or per-instance mask
            # coefficients. Shared prototypes still contribute to the box scores.
            self.geo_readout[i] = _output_rows(self.geo_readout[i], slice(0, self.c_coef + 4 * self.reg_max))
            self.cr_bm_conv[i] = _output_rows(self.cr_bm_conv[i], slice(self.mask_dim, None))
        self.mask_dim = 0
        if class_index is not None:
            self.num_classes = 1

    def to_trt_fp16(self) -> "SparrowNpuOnnxModel":
        return self.half()

    def _dfl_distance(self, logits: torch.Tensor, h: int, w: int, *, fp32: bool) -> torch.Tensor:
        probabilities = logits.reshape(-1, 4, self.reg_max, h * w).softmax(dim=2).reshape(-1, 4 * self.reg_max, h, w)
        if fp32:
            # Keep the second expectation in FP32 without changing the shared
            # convolution used for the next level's FP16 input.
            return F.conv2d(probabilities, self.dfl_conv.weight.float(), groups=4)
        return self.dfl_conv(probabilities)

    def forward(self, images: torch.Tensor):
        w_dt = self.inv_std.dtype
        x_in = images.to(w_dt) if images.dtype != w_dt else images
        x = x_in * self.inv_std + self.neg_mean_std
        maps = self.backbone(x)
        features = self.fusion(maps)
        protos = self.proto_gen(maps[0], features)

        c_coef = self.c_coef
        c_dfl = 4 * self.reg_max
        # Match NextHeadBranch._encode_box_geom. x1 + x2 is already twice
        # the center. Width and height are fractions of the input dimensions.
        inv_w = 1.0 / float(self.in_w)
        inv_h = 1.0 / float(self.in_h)
        pooled_proto = protos

        boxes_all = []
        scores_all = []
        coefs_all = []

        for lvl in range(3):
            feat = features[lvl]
            stride = 8 << lvl
            ct = self.dt_cls[lvl](feat)
            gt = self.dt_geo[lvl](feat)
            clr_out = self.cls_readout[lvl](ct)
            ger_out = self.geo_readout[lvl](gt)

            coef_base = clr_out[:, :c_coef] + ger_out[:, :c_coef]
            cls_0 = clr_out[:, c_coef:]
            dfl_0 = ger_out[:, c_coef : c_coef + c_dfl]

            h_l, w_l = int(feat.shape[-2]), int(feat.shape[-1])
            scale = self.box_scale_clamped[lvl].to(feat.dtype).view(1, 4, 1, 1)
            dist_0 = self._dfl_distance(dfl_0, h_l, w_l, fp32=False) * (scale * float(stride))
            ctr_map = getattr(self, f"center_map_{lvl}").to(feat.dtype)
            x1_0 = ctr_map[:, 0:1] - dist_0[:, 0:1]
            y1_0 = ctr_map[:, 1:2] - dist_0[:, 1:2]
            x2_0 = ctr_map[:, 0:1] + dist_0[:, 2:3]
            y2_0 = ctr_map[:, 1:2] + dist_0[:, 3:4]

            xc = (x1_0 + x2_0) * inv_w - 1.0
            yc = (y1_0 + y2_0) * inv_h - 1.0
            bw = ((x2_0 - x1_0) * inv_w).clamp(min=1e-3, max=2.0)
            bh = ((y2_0 - y1_0) * inv_h).clamp(min=1e-3, max=2.0)
            geom8 = torch.cat(
                (xc, yc, bw, bh, xc * xc - (1.0 / 3.0), yc * yc - (1.0 / 3.0), xc * yc, (bw * bh).sqrt()),
                dim=1,
            )

            pooled_proto = F.avg_pool2d(pooled_proto, 2, 2)
            xy_bias = getattr(self, f"xy_bias0_{lvl}").to(feat.dtype)
            w_cm8 = getattr(self, f"w_cm8_{lvl}").to(feat.dtype)
            u_coef = coef_base + self.coef_proto_bn[lvl](pooled_proto) + xy_bias + F.conv2d(geom8, w_cm8)
            coef_hid0 = F.silu(u_coef)
            coef_hid = coef_hid0 + self.coef_spatial[lvl](coef_hid0)

            cls_prob = (cls_0 + self.cr_cls[lvl](coef_hid)).float().sigmoid()  # [B, C, H, W]
            bm = self.cr_bm_conv[lvl](coef_hid)  # [B, 32 + 64 + 4, H, W]
            dfl_tot = (dfl_0 + bm[:, self.mask_dim : self.mask_dim + c_dfl]).float()
            dist = self._dfl_distance(dfl_tot, h_l, w_l, fp32=True)
            dist = dist * self.box_scale_clamped[lvl].float().view(1, 4, 1, 1)
            fine = torch.tanh(bm[:, self.mask_dim + c_dfl :].float())
            d_px = (dist + fine) * float(stride)
            ctr_f = getattr(self, f"center_map_{lvl}").float()
            box_lvl = torch.cat((ctr_f - d_px[:, :2], ctr_f + d_px[:, 2:]), dim=1)  # [B, 4, H, W]

            boxes_all.append(box_lvl.flatten(2).transpose(1, 2))
            scores_all.append(cls_prob.flatten(2).transpose(1, 2))
            if self.include_masks:
                coef_m = bm[:, : self.mask_dim]
                if self.has_neg and len(self.neg_conv) > lvl:
                    coef_m = coef_m + self.neg_conv[lvl](coef_hid0 - u_coef)
                coefs_all.append(coef_m.float().flatten(2).transpose(1, 2))

        boxes_cat = torch.cat(boxes_all, dim=1)
        scores_cat = torch.cat(scores_all, dim=1)
        if not self.include_masks:
            return boxes_cat, scores_cat
        return boxes_cat, scores_cat, torch.cat(coefs_all, dim=1), protos.float()


def _mirror_columns(x: torch.Tensor, axis: int, width: int) -> torch.Tensor:
    """Export a constant Gather on the fixed spatial axis, including for dynamic batch."""
    # Several ONNX converters map Slice to Python tensor slicing, which rejects step -1.
    columns = torch.arange(width - 1, -1, -1, dtype=torch.long, device=x.device)
    return torch.index_select(x, axis, columns)


class SparrowFlipOnnxModel(nn.Module):
    """Self-contained 2-view horizontal-flip ensemble ONNX graph (`tta=True`, Opset 17).

    Evaluates the input image and its horizontal mirror through the ONNX-optimized trunk, aligns
    all pyramid anchor locations `[P3, P4, P5]` in grid coordinates, fuses class probabilities,
    confidence-weighted boxes (`p^1.5`), and concatenated dual-view prototype bases (`2 * mask_dim`),
    and emits the exact same `(detections, coefficients, prototypes)` contract consumed by
    `OnnxInferenceBackend`, `OpenVinoInferenceBackend`, `TensorRtEngineBackend`, and `onnx_standalone.py`.
    """

    def __init__(
        self,
        model: nn.Module,
        size: int | tuple[int, int] = 640,
        max_detections: int = 1000,
        include_masks: bool = True,
        box_conf_pow: float = 1.5,
    ) -> None:
        super().__init__()
        self.include_masks = bool(include_masks)
        self.box_conf_pow = float(box_conf_pow)
        in_h, in_w = (int(size), int(size)) if isinstance(size, int) else (int(size[0]), int(size[1]))
        if not hasattr(model, "_deploy_inv_std"):
            m_work = copy.deepcopy(model).cpu().float().eval()
            if hasattr(m_work, "canonicalize_scaffolds"):
                m_work.canonicalize_scaffolds()
            dep = m_work.deploy(default_size=max(in_h, in_w)).cpu().float().eval()
        else:
            dep = copy.deepcopy(model).cpu().float().eval()

        self.in_h = in_h
        self.in_w = in_w
        self.max_detections = int(max_detections)
        self.num_classes = int(dep.head.num_classes)
        self.mask_dim = int(dep.head.mask_dim)
        nms_iou = float(getattr(getattr(dep, "config", None), "nms_iou", 0.0) or 0.0)
        self.k_cls = min(2, self.num_classes) if nms_iou > 0.0 else 1

        self.register_buffer("inv_std", dep._deploy_inv_std.float().clone(), persistent=False)
        self.register_buffer("neg_mean_std", dep._deploy_neg_mean_std.float().clone(), persistent=False)

        bb_copy = copy.deepcopy(dep.backbone)
        ctx_hws = {}
        if hasattr(bb_copy, "context") and len(bb_copy.context) == 2:
            ctx_hws[id(bb_copy.context[0])] = (in_h // 16, in_w // 16)
            ctx_hws[id(bb_copy.context[1])] = (in_h // 32, in_w // 32)
        self.backbone = _upgrade_onnx_blocks(bb_copy, ctx_hws)
        self.fusion = _OnnxNextBiFPN(dep.fusion)
        self.proto_gen = _OnnxProtoGenerator(dep.proto_gen, proto_hw=(in_h // 4, in_w // 4))
        self.head = copy.deepcopy(dep.head).float().eval()

        for p in self.parameters():
            p.requires_grad_(False)

    def to_trt_fp16(self) -> "SparrowFlipOnnxModel":
        """Convert dense trunk, BiFPN, and ProtoGen to FP16 while keeping head & view alignment in FP32."""
        self.inv_std = self.inv_std.half()
        self.neg_mean_std = self.neg_mean_std.half()
        for mod in (self.backbone, self.fusion, self.proto_gen):
            mod.half()
        return self

    def forward(self, images: torch.Tensor):
        b = images.shape[0]
        pair = torch.cat((images, _mirror_columns(images, 3, self.in_w)), dim=0)
        w_dt = self.inv_std.dtype
        normed = pair.to(w_dt) * self.inv_std + self.neg_mean_std
        maps = self.backbone(normed)
        feats_raw = self.fusion(maps)
        protos = self.proto_gen(maps[0], feats_raw).float()
        feats = tuple(f.float() for f in feats_raw)
        head_out, _ = self.head(feats, protos)

        lf = head_out["logits"].float()
        bf = head_out["boxes"].float()
        cf = head_out["coefficients"].float()
        n_cls = self.num_classes
        m_dim = self.mask_dim
        in_w_f = float(self.in_w)

        prob_parts = []
        box_parts = []
        coef_parts = []
        off = 0
        for s in (8, 16, 32):
            h_s = self.in_h // s
            w_s = self.in_w // s
            n_s = h_s * w_s

            p0 = lf[:b, off : off + n_s].reshape(-1, h_s, w_s, n_cls).sigmoid()
            p1 = _mirror_columns(lf[b:, off : off + n_s].reshape(-1, h_s, w_s, n_cls), 2, w_s).sigmoid()
            prob_parts.append((0.5 * (p0 + p1)).reshape(-1, n_s, n_cls))

            b0 = bf[:b, off : off + n_s].reshape(-1, h_s, w_s, 4)
            b1_f = _mirror_columns(bf[b:, off : off + n_s].reshape(-1, h_s, w_s, 4), 2, w_s)
            b1 = torch.stack((in_w_f - b1_f[..., 2], b1_f[..., 1], in_w_f - b1_f[..., 0], b1_f[..., 3]), dim=-1)
            w0 = 0.5 * (p0.amax(dim=-1, keepdim=True).clamp(min=1e-5).pow(self.box_conf_pow) + 1e-4)
            w1 = 0.5 * (p1.amax(dim=-1, keepdim=True).clamp(min=1e-5).pow(self.box_conf_pow) + 1e-4)
            box_parts.append(((w0 * b0 + w1 * b1) / (w0 + w1)).reshape(-1, n_s, 4))

            if self.include_masks:
                c0 = (0.5 * cf[:b, off : off + n_s]).reshape(-1, n_s, m_dim)
                flipped = cf[b:, off : off + n_s].reshape(-1, h_s, w_s, m_dim)
                c1 = (0.5 * _mirror_columns(flipped, 2, w_s)).reshape(-1, n_s, m_dim)
                coef_parts.append(torch.cat((c0, c1), dim=-1))
            off += n_s

        prob_all = torch.cat(prob_parts, dim=1)
        box_all = torch.cat(box_parts, dim=1)
        n_anch = off
        k_cls = self.k_cls
        k_out = min(self.max_detections, n_anch * k_cls)

        if k_cls == 1:
            flat_probs, flat_labels = prob_all.max(dim=-1)
            scores, out_idx = torch.topk(flat_probs, k=k_out, dim=1)
            labels = flat_labels.gather(1, out_idx)
        else:
            top_probs, top_labels = torch.topk(prob_all, k=k_cls, dim=-1)
            flat_probs = top_probs.reshape(-1, n_anch * k_cls)
            flat_labels = top_labels.reshape(-1, n_anch * k_cls)
            scores, flat_idx = torch.topk(flat_probs, k=k_out, dim=1)
            out_idx = torch.div(flat_idx, k_cls, rounding_mode="floor").long()
            labels = flat_labels.gather(1, flat_idx)

        boxes_out = box_all.gather(1, out_idx[:, :, None].expand(-1, -1, 4))
        detections = torch.cat((boxes_out.float(), scores.float().unsqueeze(-1), labels.float().unsqueeze(-1)), dim=-1)
        if not self.include_masks:
            return detections

        coef_all = torch.cat(coef_parts, dim=1)
        coefs_out = coef_all.gather(1, out_idx[:, :, None].expand(-1, -1, 2 * m_dim))
        proto_pair = torch.cat((protos[:b], _mirror_columns(protos[b:], 3, self.in_w // 4)), dim=1)
        return detections, coefs_out.float(), proto_pair.float()

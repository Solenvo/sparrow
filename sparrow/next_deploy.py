"""Exact algebraic and systems-level evaluation graph fusion for SparrowNext.deploy().

Eliminates host-device synchronizations, collapses linear 1x1 readouts via matrix
associativity, folds affine normalizations/scales in IEEE-754 float64, batches
cross-pyramid refinement across levels, and removes multi-hundred-MB broadcast
temporaries without changing mathematical predictions.
"""

import copy
import math

import torch
from torch import nn
from torch.nn import functional as F

from .blocks import ConvBN


def _fuse_bn_weights(weight: torch.Tensor, bn: nn.BatchNorm2d):
    """Fold BatchNorm2d into a bias-free Conv2d weight using float64 intermediates."""
    w64 = weight.double()
    rm = bn.running_mean.double()
    rv = bn.running_var.double()
    bw = bn.weight.double()
    bb = bn.bias.double()
    scale = bw / torch.sqrt(rv + bn.eps)
    w_fused = (w64 * scale[:, None, None, None]).to(dtype=weight.dtype)
    b_fused = (bb - rm * scale).to(dtype=weight.dtype)
    return w_fused, b_fused


def _compose_1x1(conv2_w: torch.Tensor, conv2_b: torch.Tensor | None, conv1: nn.Conv2d):
    """Exact 1x1 convolution composition conv2(conv1(x)) computed in float64."""
    o2, i2, _, _ = conv2_w.shape
    o1, i1, _, _ = conv1.weight.shape
    if i2 != o1:
        raise ValueError(f"Incompatible 1x1 composition shapes: {conv2_w.shape} vs {conv1.weight.shape}")
    w2 = conv2_w.double().reshape(o2, o1)
    w1 = conv1.weight.double().reshape(o1, i1)
    w_comp = (w2 @ w1).reshape(o2, i1, 1, 1).to(dtype=conv1.weight.dtype)
    b1 = (
        conv1.bias.double()
        if conv1.bias is not None
        else torch.zeros(o1, dtype=torch.float64, device=w1.device)
    )
    b_comp = w2 @ b1
    if conv2_b is not None:
        b_comp = b_comp + conv2_b.double()
    return w_comp, b_comp.to(dtype=conv1.weight.dtype)


def _apply_dcls(cls_sub: torch.Tensor, d_cls: torch.Tensor, sign_split: bool) -> torch.Tensor:
    if not sign_split:
        return cls_sub + d_cls
    d_neg = d_cls.clamp(max=0.0)
    d_pos = d_cls.clamp(min=0.0)
    fg_gate = torch.sigmoid(2.0 * (cls_sub.float() + 2.2)).to(dtype=cls_sub.dtype)
    return cls_sub + d_neg + fg_gate * d_pos


def strip_fused_identities(module: nn.Module) -> nn.Module:
    """Compact fused ConvBN(Conv2d, Identity, Act) sequentials to eliminate Python call frames."""
    for name, child in list(module.named_children()):
        if isinstance(child, ConvBN) and isinstance(child[1], nn.Identity):
            if isinstance(child[2], nn.Identity):
                setattr(module, name, child[0])
            else:
                setattr(module, name, nn.Sequential(child[0], child[2]))
        else:
            strip_fused_identities(child)
    return module


class DeployedContext(nn.Module):
    """Eval-only 2D-RoPE pooled attention with absorbed residual scales and static 640 buffers."""

    def __init__(self, src: nn.Module, default_hw: tuple[int, int]):
        super().__init__()
        self.dimension = src.dimension
        self.heads = src.heads
        self.head_dim = src.head_dim
        self.kv_stride = src.kv_stride
        self.cpe = src.cpe
        self.norm = src.norm
        self.pool = src.pool
        self.query = src.query
        self.key_value = src.key_value

        proj = copy.deepcopy(src.project)
        sc = src.scale.detach().double().view(-1)
        proj.weight.data.copy_((proj.weight.double() * sc[:, None, None, None]).to(proj.weight.dtype))
        if proj.bias is not None:
            proj.bias.data.copy_((proj.bias.double() * sc).to(proj.bias.dtype))
        self.project = proj

        ffn = copy.deepcopy(src.ffn)
        last = ffn[-1]
        last_conv = last[0] if isinstance(last, nn.Sequential) else last
        fsc = src.ffn_scale.detach().double().view(-1)
        last_conv.weight.data.copy_((last_conv.weight.double() * fsc[:, None, None, None]).to(last_conv.weight.dtype))
        if last_conv.bias is not None:
            last_conv.bias.data.copy_((last_conv.bias.double() * fsc).to(last_conv.bias.dtype))
        self.ffn = ffn

        self.register_buffer("inv_freq", src.inv_freq.clone(), persistent=False)
        h0, w0 = default_hw
        hk0 = math.ceil(h0 / self.kv_stride) if self.kv_stride > 1 else h0
        wk0 = math.ceil(w0 / self.kv_stride) if self.kv_stride > 1 else w0
        self.default_hw = (h0, w0)
        sq, cq = self._build_rope(h0, w0, src.inv_freq)
        sk, ck = self._build_rope(hk0, wk0, src.inv_freq)
        self.register_buffer("sin_q0", sq, persistent=False)
        self.register_buffer("cos_q0", cq, persistent=False)
        self.register_buffer("sin_k0", sk, persistent=False)
        self.register_buffer("cos_k0", ck, persistent=False)

    @staticmethod
    def _build_rope(h: int, w: int, inv_freq: torch.Tensor):
        dev = inv_freq.device
        y = (2.0 * (torch.arange(h, device=dev, dtype=torch.float32) + 0.5) / h) - 1.0
        x = (2.0 * (torch.arange(w, device=dev, dtype=torch.float32) + 0.5) / w) - 1.0
        gy, gx = torch.meshgrid(y, x, indexing="ij")
        coords = torch.stack((gy, gx), dim=-1).reshape(-1, 2)
        angles = (math.pi * coords[:, :, None] * inv_freq[None, None, :]).flatten(1, 2).repeat(1, 2)
        return angles.sin()[None, None, :, :], angles.cos()[None, None, :, :]

    @staticmethod
    def _rope(x: torch.Tensor, sin: torch.Tensor, cos: torch.Tensor) -> torch.Tensor:
        d = x.shape[-1] // 2
        return (x * cos) + (torch.cat((-x[..., d:], x[..., :d]), dim=-1) * sin)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, _, h_t, w_t = x.shape
        h, w = int(h_t), int(w_t)
        x = x + self.cpe(x)
        normalized = self.norm(x)
        q = self.query(normalized).permute(0, 2, 3, 1).reshape(b, h * w, self.heads, self.head_dim).transpose(1, 2)
        pooled = self.pool(normalized)
        hk, wk = int(pooled.shape[-2]), int(pooled.shape[-1])
        kv = self.key_value(pooled).permute(0, 2, 3, 1).reshape(b, hk * wk, 2, self.heads, self.head_dim)
        k, v = kv.unbind(2)
        k, v = k.transpose(1, 2), v.transpose(1, 2)

        if (h, w) == self.default_hw:
            sin_q = self.sin_q0.to(dtype=q.dtype)
            cos_q = self.cos_q0.to(dtype=q.dtype)
            sin_k = self.sin_k0.to(dtype=k.dtype)
            cos_k = self.cos_k0.to(dtype=k.dtype)
        else:
            sq, cq = self._build_rope(h, w, self.inv_freq)
            sk, ck = self._build_rope(hk, wk, self.inv_freq)
            sin_q, cos_q = sq.to(dtype=q.dtype), cq.to(dtype=q.dtype)
            sin_k, cos_k = sk.to(dtype=k.dtype), ck.to(dtype=k.dtype)

        q = self._rope(q, sin_q, cos_q)
        k = self._rope(k, sin_k, cos_k)
        value = F.scaled_dot_product_attention(q, k, v)
        value = value.transpose(1, 2).reshape(b, h, w, self.dimension).permute(0, 3, 1, 2)
        x = x + self.project(value)
        x = x + self.ffn(x)
        return x


class DeployedProtoGenerator(nn.Module):
    """Eval-only NextProtoGenerator with precomputed static coordinate basis."""

    def __init__(self, src: nn.Module, default_hw: tuple[int, int] = (160, 160)):
        super().__init__()
        self.detail = src.detail
        self.p3_ctx = src.p3_ctx
        self.p4_ctx = src.p4_ctx
        self.p5_ctx = src.p5_ctx
        has_const_theta = getattr(src, "const_theta", None) is not None
        self.refine = copy.deepcopy(src.refine) if has_const_theta else src.refine

        # Fold optional (1 + coord_gain) and optional const_theta rotation directly into weights/bias in float64
        coord_proj = copy.deepcopy(src.coord_proj)
        if src.coord_gain is not None:
            gain = (1.0 + src.coord_gain.detach().double()).view(-1, 1, 1, 1)
            coord_proj.weight.data.copy_((coord_proj.weight.double() * gain).to(coord_proj.weight.dtype))
        if has_const_theta:
            theta = src.const_theta.detach().double().view(())
            cos_t = torch.cos(theta)
            sin_t = torch.sin(theta)
            last_conv = self.refine[-1]
            last_conv.weight.data[-1].copy_((last_conv.weight.double()[-1] * cos_t).to(last_conv.weight.dtype))
            if last_conv.bias is None:
                last_conv.bias = nn.Parameter(
                    torch.zeros(last_conv.out_channels, dtype=last_conv.weight.dtype, device=last_conv.weight.device)
                )
            last_conv.bias.data[-1] = (last_conv.bias.double()[-1] * cos_t + sin_t).to(last_conv.bias.dtype)
            coord_proj.weight.data[-1].copy_((coord_proj.weight.double()[-1] * cos_t).to(coord_proj.weight.dtype))
        self.coord_proj = coord_proj

        self.default_hw = default_hw
        with torch.no_grad():
            coords0 = self._build_coords(default_hw[0], default_hw[1], coord_proj.weight.device, coord_proj.weight.dtype)
            basis0 = self.coord_proj(coords0)
        self.register_buffer("coord_basis0", basis0, persistent=False)

    @staticmethod
    def _build_coords(h: int, w: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        y = (2.0 * (torch.arange(h, device=device, dtype=torch.float32) + 0.5) / h) - 1.0
        x = (2.0 * (torch.arange(w, device=device, dtype=torch.float32) + 0.5) / w) - 1.0
        gy, gx = torch.meshgrid(y, x, indexing="ij")
        gx2 = gx.square() - (1.0 / 3.0)
        gy2 = gy.square() - (1.0 / 3.0)
        gxy = gx * gy
        gr = (gx.square() + gy.square() + 1e-6).sqrt() - 0.5
        return torch.stack((gx, gy, gx2, gy2, gxy, gr), dim=0).unsqueeze(0).to(dtype=dtype)

    def forward(self, c2: torch.Tensor, features) -> torch.Tensor:
        p3, p4, p5 = features
        h, w = int(c2.shape[-2]), int(c2.shape[-1])
        p4_feat = self.p4_ctx(p4)
        if self.p5_ctx is not None:
            p4_feat = p4_feat + F.interpolate(self.p5_ctx(p5), size=p4.shape[-2:], mode="nearest")
        ctx_80 = self.p3_ctx(p3) + F.interpolate(p4_feat, size=p3.shape[-2:], mode="nearest")
        fused = self.detail(c2) + F.interpolate(ctx_80, size=(h, w), mode="nearest")
        visual_protos = self.refine(fused)
        if (h, w) == self.default_hw:
            return visual_protos + self.coord_basis0.to(dtype=visual_protos.dtype)
        coords = self._build_coords(h, w, visual_protos.device, visual_protos.dtype)
        return visual_protos + self.coord_proj(coords)


class DeployedVernierAlign(nn.Module):
    """Cross-level batched 2-pass VernierBoxAlign using 3-group baddbmm and zero broadcast temporaries."""

    def __init__(self, vernier_list: nn.ModuleList, budgets: tuple[int, int, int]):
        super().__init__()
        v0 = vernier_list[0]
        self.passes = v0.passes
        self.bins = v0.bins
        self.sign_split_dcls = v0.sign_split_dcls
        self.proto_red_dim = v0.proto_reduce.out_features
        self.geo_red_dim = v0.geo_reduce.out_channels
        self.edge_dim = v0.edge_mlp[2].out_features
        self.budgets = tuple(int(k) for k in budgets)

        self.register_buffer("tau", v0.tau.clone(), persistent=False)
        self.register_buffer("nu", v0.nu.clone(), persistent=False)
        self.register_buffer("dfl_grid", v0.dfl_grid.clone(), persistent=False)
        self.register_buffer(
            "strides_3",
            torch.tensor([8.0, 16.0, 32.0], dtype=torch.float32, device=v0.tau.device).view(3, 1, 1),
            persistent=False,
        )

        # Stack per-level Linear weights into [3, in_dim, out_dim] & [3, 1, out_dim] for single-kernel baddbmm
        def _stack_lin(getter):
            mods = [getter(v) for v in vernier_list]
            w = torch.stack([m.weight.detach().t().contiguous() for m in mods], dim=0)
            b = torch.stack([m.bias.detach().unsqueeze(0).contiguous() for m in mods], dim=0)
            return nn.Parameter(w, requires_grad=False), nn.Parameter(b, requires_grad=False)

        self.w_pr, self.b_pr = _stack_lin(lambda v: v.proto_reduce)
        self.w_e0, self.b_e0 = _stack_lin(lambda v: v.edge_mlp[0])
        self.w_e2, self.b_e2 = _stack_lin(lambda v: v.edge_mlp[2])
        self.w_b0, self.b_b0 = _stack_lin(lambda v: v.box_mlp[0])
        self.w_b2, self.b_b2 = _stack_lin(lambda v: v.box_mlp[2])
        self.w_vd, self.b_vd = _stack_lin(lambda v: v.vernier_dfl)
        self.w_ao, self.b_ao = _stack_lin(lambda v: v.aux_out)

    @staticmethod
    def _baddbmm(bias: torch.Tensor, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        return torch.baddbmm(bias.to(dtype=x.dtype), x, weight.to(dtype=x.dtype))

    def forward(
        self,
        geo_reds: list[torch.Tensor],
        proto_src: torch.Tensor,
        boxes: list[torch.Tensor],
        cls_logits: list[torch.Tensor],
        coefs: list[torch.Tensor],
        img_w: int,
        img_h: int,
    ):
        b = boxes[0].shape[0]
        c_dim = coefs[0].shape[-1]
        act_dtype = geo_reds[0].dtype
        samp_dtype = proto_src.dtype

        ks = [min(self.budgets[l], int(boxes[l].shape[1])) for l in range(3)]
        k_max = max(ks)

        sel_indices = []
        box_list = []
        coef_list = []
        for l in range(3):
            hw = int(boxes[l].shape[1])
            kl = ks[l]
            if kl < hw:
                idx = cls_logits[l].amax(dim=-1).topk(kl, dim=1).indices
                sel_indices.append(idx)
                cb = boxes[l].gather(1, idx.unsqueeze(-1).expand(-1, -1, 4))
                sc = coefs[l].gather(1, idx.unsqueeze(-1).expand(-1, -1, c_dim)).float()
            else:
                sel_indices.append(None)
                cb = boxes[l]
                sc = coefs[l].float()
            if kl < k_max:
                pad = k_max - kl
                cb = torch.cat((cb, cb[:, :1].expand(-1, pad, -1)), dim=1)
                sc = torch.cat((sc, sc[:, :1].expand(-1, pad, -1)), dim=1)
            box_list.append(cb)
            coef_list.append(sc)

        cur_box = torch.stack(box_list, dim=0)    # [3, B, K_max, 4]
        sel_coef = torch.stack(coef_list, dim=0)  # [3, B, K_max, C]
        inv_w = 2.0 / img_w
        inv_h = 2.0 / img_h
        bk = b * k_max
        n_all = 3 * bk
        h_vec = None

        for p in range(self.passes):
            ref_box = cur_box.float()
            x1, y1, x2, y2 = ref_box.unbind(-1)
            bw = (x2 - x1).clamp(min=2.0)
            bh = (y2 - y1).clamp(min=2.0)
            pass_scale = 0.5 ** p
            sx = (0.045 * bw).clamp(min=2.5, max=9.0) * pass_scale
            sy = (0.045 * bh).clamp(min=2.5, max=9.0) * pass_scale
            step_ltrb = torch.stack((sx, sy, sx, sy), dim=-1)

            tx = x1[..., None, None] + self.tau[None, None, None, :, None] * bw[..., None, None]
            ty = y1[..., None, None] + self.tau[None, None, None, :, None] * bh[..., None, None]
            nx_l = (x1[..., None, None] - self.nu[None, None, None, None, :] * sx[..., None, None]).expand(
                -1, -1, -1, 3, -1
            )
            ny_l = ty.expand(-1, -1, -1, -1, 5)
            nx_t = tx.expand(-1, -1, -1, -1, 5)
            ny_t = (y1[..., None, None] - self.nu[None, None, None, None, :] * sy[..., None, None]).expand(
                -1, -1, -1, 3, -1
            )
            nx_r = (x2[..., None, None] + self.nu[None, None, None, None, :] * sx[..., None, None]).expand(
                -1, -1, -1, 3, -1
            )
            ny_b = (y2[..., None, None] + self.nu[None, None, None, None, :] * sy[..., None, None]).expand(
                -1, -1, -1, 3, -1
            )

            px = torch.stack((nx_l, nx_t, nx_r, nx_t), dim=3)
            py = torch.stack((ny_l, ny_t, ny_l, ny_b), dim=3)
            v_grid = (
                torch.stack((px * inv_w - 1.0, py * inv_h - 1.0), dim=-1)
                .reshape(3, b, k_max, 60, 2)
                .transpose(0, 1)
                .reshape(b, 3 * k_max, 60, 2)
                .to(dtype=samp_dtype)
            )

            sp = F.grid_sample(proto_src, v_grid, mode="bilinear", padding_mode="border", align_corners=False)
            sp_3 = sp.reshape(b, c_dim, 3, k_max, 60).permute(2, 0, 3, 4, 1).contiguous()  # [3, B, K_max, 60, C]

            m_logit = torch.bmm(sp_3.float().view(n_all, 60, c_dim), sel_coef.view(n_all, c_dim, 1)).view(
                3, bk, 60, 1
            )
            p_dim = self.proto_red_dim
            g_dim = self.geo_red_dim
            e_dim = self.edge_dim
            p_vis = self._baddbmm(self.b_pr, sp_3.to(dtype=act_dtype).view(3, bk * 60, c_dim), self.w_pr).view(
                3, bk, 60, p_dim
            )
            m_act = torch.cat((m_logit.sigmoid(), torch.tanh(0.25 * m_logit)), dim=-1).to(dtype=act_dtype)
            e_tap = torch.cat((m_act, p_vis), dim=-1).view(3, bk, 4, 3, 5, 2 + p_dim)
            e_feat = torch.cat((e_tap.amax(dim=3), e_tap.mean(dim=3)), dim=-1).view(3, bk * 4, 2 * 5 * (2 + p_dim))

            e_h = F.silu(self._baddbmm(self.b_e0, e_feat, self.w_e0), inplace=True)
            e_enc = F.silu(self._baddbmm(self.b_e2, e_h, self.w_e2), inplace=True).view(3, bk, 4 * e_dim)

            xc, yc = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
            gx = torch.stack((xc, x1, xc, x2, xc), dim=-1) * inv_w - 1.0
            gy = torch.stack((yc, yc, y1, yc, y2), dim=-1) * inv_h - 1.0
            g_grid = torch.stack((gx, gy), dim=-1).to(dtype=act_dtype)  # [3, B, K_max, 5, 2]

            gs = [
                F.grid_sample(geo_reds[l], g_grid[l], mode="bilinear", padding_mode="border", align_corners=False)
                for l in range(3)
            ]
            g_all = torch.stack(gs, dim=0).permute(0, 1, 3, 4, 2).reshape(3, bk, 5 * g_dim)

            meta = (
                torch.stack(((bw / self.strides_3).log(), (bh / self.strides_3).log(), torch.full_like(bw, float(p))), dim=-1)
                .view(3, bk, 3)
                .to(dtype=act_dtype)
            )
            joint_in = torch.cat((e_enc, g_all, meta), dim=-1)
            bh0 = F.silu(self._baddbmm(self.b_b0, joint_in, self.w_b0), inplace=True)
            h_vec = F.silu(self._baddbmm(self.b_b2, bh0, self.w_b2), inplace=True)

            vdfl = self._baddbmm(self.b_vd, h_vec, self.w_vd).float().view(3, b, k_max, 4, self.bins)
            expected_nu = torch.matmul(vdfl.softmax(dim=-1), self.dfl_grid)
            delta_px = expected_nu * step_ltrb
            cur_box = torch.cat((cur_box[..., :2] - delta_px[..., :2], cur_box[..., 2:] + delta_px[..., 2:]), dim=-1)

        aux_all = self._baddbmm(self.b_ao, h_vec, self.w_ao).view(3, b, k_max, 1 + c_dim)
        out_boxes, out_logits, out_coefs = [], [], []
        for l in range(3):
            kl = ks[l]
            cb_l = cur_box[l, :, :kl].to(dtype=boxes[l].dtype)
            aux_l = aux_all[l, :, :kl]
            d_cls = aux_l[..., :1].to(dtype=cls_logits[l].dtype)
            d_coef = aux_l[..., 1:].to(dtype=coefs[l].dtype)
            idx = sel_indices[l]
            if idx is not None:
                b_out = boxes[l].scatter(1, idx.unsqueeze(-1).expand(-1, -1, 4), cb_l)
                idx_cls = idx.unsqueeze(-1).expand(-1, -1, cls_logits[l].shape[-1])
                cls_sub = cls_logits[l].gather(1, idx_cls)
                c_out = cls_logits[l].scatter(1, idx_cls, _apply_dcls(cls_sub, d_cls, self.sign_split_dcls))
                idx_cf = idx.unsqueeze(-1).expand(-1, -1, c_dim)
                cf_out = coefs[l].scatter(1, idx_cf, coefs[l].gather(1, idx_cf) + d_coef)
            else:
                b_out = cb_l
                c_out = _apply_dcls(cls_logits[l], d_cls, self.sign_split_dcls)
                cf_out = coefs[l] + d_coef
            out_boxes.append(b_out)
            out_logits.append(c_out)
            out_coefs.append(cf_out)
        return out_boxes, out_logits, out_coefs


class DeployedProtoSolver(nn.Module):
    """Single-call cross-level BoxProtoSolver with block-matrix chan_mlp, batched bmm, and 0 host syncs."""

    def __init__(self, src: nn.Module, budgets: tuple[int, int, int], default_hws: tuple[int, int, int] = (6400, 1600, 400)):
        super().__init__()
        self.mask_dim = src.mask_dim
        self.hidden = src.hidden
        self.passes = src.passes
        self.budgets = tuple(int(k) for k in budgets)
        self.sign_split_dcls = src.sign_split_dcls
        self.gs_scale = copy.deepcopy(src.gs_scale) if src.gs_scale is not None else None

        dev = src.grid_u.device
        self.register_buffer("grid_u", src.grid_u.clone(), persistent=False)
        self.register_buffer("grid_v", src.grid_v.clone(), persistent=False)
        self.register_buffer("core_ring_w", torch.stack((src.core_w, src.ring_w), dim=-1).contiguous(), persistent=False)
        self.register_buffer("ring_core_w", torch.stack((src.ring_w, src.core_w), dim=-1).contiguous(), persistent=False)
        self.register_buffer("ring_w", src.ring_w.clone(), persistent=False)
        self.register_buffer("ring_mask", src.ring_mask.clone(), persistent=False)
        self.register_buffer("eye3", torch.eye(3, dtype=torch.float32, device=dev), persistent=False)
        self.register_buffer("strides_3", torch.tensor([8.0, 16.0, 32.0], dtype=torch.float32, device=dev), persistent=False)

        self.default_ks = tuple(min(self.budgets[l], default_hws[l]) for l in range(3))
        s0, oh0 = self._build_meta(self.default_ks, self.strides_3, self.eye3)
        self.register_buffer("stride_vec0", s0, persistent=False)
        self.register_buffer("lvl_oh0", oh0, persistent=False)

        lin0 = src.chan_mlp[0]
        self.w_sp = nn.Parameter(lin0.weight.detach()[:, :49].contiguous(), requires_grad=False)
        self.w_spm = nn.Parameter(lin0.weight.detach()[:, 49:98].contiguous(), requires_grad=False)
        self.w_c = nn.Parameter(lin0.weight.detach()[:, 98].contiguous(), requires_grad=False)
        self.w_rms = nn.Parameter(lin0.weight.detach()[:, 99].contiguous(), requires_grad=False)
        self.b_0 = nn.Parameter(lin0.bias.detach().contiguous(), requires_grad=False)

        self.chan_tail = nn.Sequential(
            copy.deepcopy(src.chan_mlp[1]),
            copy.deepcopy(src.chan_mlp[2]),
            copy.deepcopy(src.chan_mlp[3]),
        )
        self.cross_body = copy.deepcopy(src.cross_body)
        self.cross_coef = copy.deepcopy(src.cross_coef)
        self.cls_out = copy.deepcopy(src.cls_out)

    @staticmethod
    def _build_meta(ks: tuple[int, int, int], strides_3: torch.Tensor, eye3: torch.Tensor):
        s = torch.cat([strides_3[l : l + 1].expand(ks[l]) for l in range(3)], dim=0)[None, :]
        oh = torch.cat([eye3[l : l + 1].expand(ks[l], 3) for l in range(3)], dim=0)[None, :, :]
        return s, oh

    def forward(
        self,
        proto_src: torch.Tensor,
        boxes: list[torch.Tensor],
        cls_logits: list[torch.Tensor],
        coefs: list[torch.Tensor],
        img_w: int,
        img_h: int,
    ):
        b = boxes[0].shape[0]
        c_dim = self.mask_dim
        act_dtype = coefs[0].dtype
        samp_dtype = proto_src.dtype

        sel_indices, ref_boxes, cur_coefs, ks_list = [], [], [], []
        for l in range(3):
            hw = int(boxes[l].shape[1])
            kl = min(self.budgets[l], hw)
            ks_list.append(kl)
            if kl < hw:
                idx = cls_logits[l].amax(dim=-1).topk(kl, dim=1).indices
                sel_indices.append(idx)
                rb = boxes[l].gather(1, idx.unsqueeze(-1).expand(-1, -1, 4)).float()
                cc = coefs[l].gather(1, idx.unsqueeze(-1).expand(-1, -1, c_dim))
            else:
                sel_indices.append(None)
                rb = boxes[l].float()
                cc = coefs[l]
            ref_boxes.append(rb)
            cur_coefs.append(cc)

        k0, k1, k2 = ks_list
        ks = (k0, k1, k2)
        k_tot = k0 + k1 + k2
        n_tot = b * k_tot
        ref_box = torch.cat(ref_boxes, dim=1)
        cur_coef = torch.cat(cur_coefs, dim=1)

        if ks == self.default_ks:
            stride_vec, lvl_oh_base = self.stride_vec0, self.lvl_oh0
        else:
            stride_vec, lvl_oh_base = self._build_meta(ks, self.strides_3, self.eye3)

        x1, y1, x2, y2 = ref_box.unbind(-1)
        bw = (x2 - x1).clamp(min=2.0)
        bh = (y2 - y1).clamp(min=2.0)

        gx = x1[..., None] + self.grid_u[None, None, :] * bw[..., None]
        gy = y1[..., None] + self.grid_v[None, None, :] * bh[..., None]
        grid = torch.stack((gx * (2.0 / img_w) - 1.0, gy * (2.0 / img_h) - 1.0), dim=-1).to(dtype=samp_dtype)

        sp = F.grid_sample(proto_src, grid, mode="bilinear", padding_mode="border", align_corners=False)
        sp_n = sp.permute(0, 2, 1, 3).contiguous().view(n_tot, c_dim, 49)
        sp_nf = sp_n.float()
        sp_nh = sp_n.to(dtype=act_dtype)

        mu_both = torch.matmul(sp_nf, self.core_ring_w)  # [N, C, 2]
        mu_core = mu_both[:, :, 0]
        mu_ring = mu_both[:, :, 1]
        rms_p = sp_nf.square().mean(dim=-1).add(1e-6).sqrt()
        base_chan = F.linear(sp_nh, self.w_sp, self.b_0) + rms_p.to(dtype=act_dtype).unsqueeze(-1) * self.w_rms

        geom_meta = torch.stack(((bw / stride_vec).log(), (bh / stride_vec).log(), bw / img_w, bh / img_h), dim=-1).view(
            n_tot, 4
        )
        lvl_oh = lvl_oh_base.expand(b, -1, -1).reshape(n_tot, 3)

        cross_h = None
        for p in range(self.passes):
            c_cur = cur_coef.view(n_tot, c_dim).float()
            z_cur = torch.bmm(c_cur.unsqueeze(1), sp_nf).squeeze(1)
            m_cur = z_cur.sigmoid()

            m_rc = m_cur.unsqueeze(-1) * self.ring_core_w  # [N, 49, 2]
            g_both = torch.bmm(sp_nf, m_rc)                # [N, C, 2]
            m_means = m_rc.sum(dim=1)                      # [N, 2]
            m_ring_mean = m_means[:, 0:1]
            m_core_mean = m_means[:, 1:2]
            g_bleed = g_both[:, :, 0]
            g_fg = g_both[:, :, 1] / m_core_mean.clamp(min=1e-4)

            sp_m_h = sp_nh * m_cur.to(dtype=act_dtype).unsqueeze(1)
            h_chan = torch.addcmul(
                base_chan + F.linear(sp_m_h, self.w_spm),
                c_cur.to(dtype=act_dtype).unsqueeze(-1),
                self.w_c,
            )
            chan_out = self.chan_tail(h_chan)  # [N, C, 2]
            dc_equiv = chan_out[:, :, 0]
            ctx_c = chan_out[:, :, 1].float()

            m_ring_max = (m_cur * self.ring_mask[None, :]).amax(dim=-1, keepdim=True)
            p_flag = torch.full_like(m_core_mean, float(p))

            cross_in = torch.cat(
                (c_cur, mu_core, mu_ring, g_bleed, g_fg, ctx_c, geom_meta, lvl_oh, m_core_mean, m_ring_mean, m_ring_max, p_flag),
                dim=-1,
            ).to(dtype=act_dtype)
            cross_h = self.cross_body(cross_in)
            dc_total = dc_equiv + self.cross_coef(cross_h)

            if self.gs_scale is not None:
                fg_norm_sq = g_fg.square().sum(dim=-1, keepdim=True).add(1e-5)
                proj_coef = (g_bleed * g_fg).sum(dim=-1, keepdim=True) / fg_norm_sq
                d_perp = g_bleed - proj_coef * g_fg
                d_norm = d_perp.norm(dim=-1, keepdim=True)
                d_hat = d_perp / d_norm.add(1e-6)
                ring_proj_sq = torch.bmm(d_hat.unsqueeze(1), sp_nf).squeeze(1).square()
                ring_curv = 0.25 * (ring_proj_sq * self.ring_w[None, :]).sum(dim=-1, keepdim=True)
                lm_damp = 0.0625 * rms_p.square().mean(dim=-1, keepdim=True) + 1e-5
                delta_mm = (d_norm / (ring_curv + lm_damp)) * d_hat
                dc_total = dc_total - (self.gs_scale[p] * delta_mm).to(dtype=dc_total.dtype)

            cur_coef = cur_coef + dc_total.view(b, k_tot, c_dim).to(dtype=cur_coef.dtype)

        d_cls_all = self.cls_out(cross_h).view(b, k_tot, 1).to(dtype=cls_logits[0].dtype)
        d_cls_slices = (d_cls_all[:, :k0], d_cls_all[:, k0 : k0 + k1], d_cls_all[:, k0 + k1 :])
        coef_slices = (cur_coef[:, :k0], cur_coef[:, k0 : k0 + k1], cur_coef[:, k0 + k1 :])

        out_logits, out_coefs = [], []
        for l, (dc, cf, idx) in enumerate(zip(d_cls_slices, coef_slices, sel_indices)):
            if idx is not None:
                idx_cls = idx.unsqueeze(-1).expand(-1, -1, cls_logits[l].shape[-1])
                cls_sub = cls_logits[l].gather(1, idx_cls)
                c_out = cls_logits[l].scatter(1, idx_cls, _apply_dcls(cls_sub, dc, self.sign_split_dcls))
                idx_cf = idx.unsqueeze(-1).expand(-1, -1, c_dim)
                cf_out = coefs[l].scatter(1, idx_cf, cf)
            else:
                c_out = _apply_dcls(cls_logits[l], dc, self.sign_split_dcls)
                cf_out = cf
            out_logits.append(c_out)
            out_coefs.append(cf_out)
        return out_logits, out_coefs


class DeployedNextHead(nn.Module):
    """Algebraically fused NextHeadBranch with zero-waste tower readouts and matrix-associative alignments."""

    def __init__(
        self,
        head: nn.Module,
        vernier_anchors: tuple[int, int, int] | None = None,
        solver_anchors: tuple[int, int, int] | None = None,
        fp16_grid: bool = False,
        default_size: int = 640,
    ):
        super().__init__()
        self.num_classes = head.num_classes
        self.reg_max = head.reg_max
        self.mask_dim = head.mask_dim
        self.scale_max = head.scale_max
        self.fp16_grid = bool(fp16_grid)

        dev = head.dfl_proj.device
        self.register_buffer("dfl_proj", head.dfl_proj.clone(), persistent=False)
        self.box_scale = nn.Parameter(head.box_scale.detach().clone(), requires_grad=False)

        c_in = head.cls_towers[0].net[0][0].in_channels
        c_hid = head.cls_towers[0].net[0][0].out_channels
        c_coef = head.coef_out[0].in_channels
        self.c_hid = c_hid
        self.c_coef = c_coef

        self.default_hws = tuple((default_size // s, default_size // s) for s in (8, 16, 32))
        for l, (stride, (h0, w0)) in enumerate(zip((8, 16, 32), self.default_hws)):
            center, xa, ya = self._build_grid(h0, w0, stride, dev)
            self.register_buffer(f"center_{l}", center, persistent=False)
            self.register_buffer(f"xa_{l}", xa, persistent=False)
            self.register_buffer(f"ya_{l}", ya, persistent=False)

        has_vernier = head.vernier_align is not None
        self.dual_towers = nn.ModuleList()
        self.cls_readout = nn.ModuleList()
        self.geo_readout = nn.ModuleList()
        self.coef_proto_bn = nn.ModuleList()
        self.coef_geom_bn = nn.ModuleList()
        self.coef_spatial = strip_fused_identities(copy.deepcopy(head.coef_spatial))
        self.coef_readout = nn.ModuleList()

        self.coef_neg_out = copy.deepcopy(head.coef_neg_out) if head.coef_neg_out is not None else None
        self.post_coef_geom = copy.deepcopy(head.post_coef_geom) if head.post_coef_geom is not None else None
        self.box_align = strip_fused_identities(copy.deepcopy(head.box_align)) if head.box_align is not None else None

        for l in range(3):
            ct = head.cls_towers[l].net
            gt = head.geo_towers[l].net
            c0 = ct[0] if isinstance(ct[0], nn.Conv2d) else ct[0][0]
            g0 = gt[0] if isinstance(gt[0], nn.Conv2d) else gt[0][0]
            c1, g1 = ct[1].reparam, gt[1].reparam
            c2 = ct[2] if isinstance(ct[2], nn.Conv2d) else ct[2][0]
            g2 = gt[2] if isinstance(gt[2], nn.Conv2d) else gt[2][0]
            c3, g3 = ct[3].reparam, gt[3].reparam

            t0 = nn.Conv2d(c_in, 2 * c_hid, 1, bias=True).to(device=dev, dtype=c0.weight.dtype)
            t0.weight.data.copy_(torch.cat((c0.weight.data, g0.weight.data), dim=0))
            t0.bias.data.copy_(torch.cat((c0.bias.data, g0.bias.data), dim=0))

            t1 = nn.Conv2d(2 * c_hid, 2 * c_hid, 5, padding=2, groups=2 * c_hid, bias=True).to(
                device=dev, dtype=c1.weight.dtype
            )
            t1.weight.data.copy_(torch.cat((c1.weight.data, g1.weight.data), dim=0))
            t1.bias.data.copy_(torch.cat((c1.bias.data, g1.bias.data), dim=0))

            t2 = nn.Conv2d(2 * c_hid, 2 * c_hid, 1, groups=2, bias=True).to(device=dev, dtype=c2.weight.dtype)
            t2.weight.data.copy_(torch.cat((c2.weight.data, g2.weight.data), dim=0))
            t2.bias.data.copy_(torch.cat((c2.bias.data, g2.bias.data), dim=0))

            t3 = nn.Conv2d(2 * c_hid, 2 * c_hid, 5, padding=2, groups=2 * c_hid, bias=True).to(
                device=dev, dtype=c3.weight.dtype
            )
            t3.weight.data.copy_(torch.cat((c3.weight.data, g3.weight.data), dim=0))
            t3.bias.data.copy_(torch.cat((c3.bias.data, g3.bias.data), dim=0))

            self.dual_towers.append(
                nn.Sequential(
                    t0, nn.SiLU(inplace=True),
                    t1, nn.SiLU(inplace=True),
                    t2, nn.SiLU(inplace=True),
                    t3, nn.SiLU(inplace=True),
                )
            )

            bn = head.coef_bn[l]
            w_cc, b_bn = _fuse_bn_weights(head.coef_cls[l].weight.data, bn)
            w_cg, _ = _fuse_bn_weights(head.coef_geo[l].weight.data, bn)
            w_cp, _ = _fuse_bn_weights(head.coef_proto[l].weight.data, bn)
            w_cm, _ = _fuse_bn_weights(head.coef_geom[l].weight.data, bn)

            w_co, b_co = head.coef_out[l].weight.data, head.coef_out[l].bias.data
            w_cd, b_cd = _compose_1x1(head.cls_preds[l].weight.data, head.cls_preds[l].bias.data, head.cls_align[l])
            w_dd, b_dd = _compose_1x1(head.box_dfl[l].weight.data, None, head.geo_align[l])
            w_br, b_br = head.box_refine[l].weight.data, head.box_refine[l].bias.data

            # Zero-waste cls_readout: [coef_cls_bn (with b_bn), cls_0 (bias moved into b_cd)]
            clr = nn.Conv2d(c_hid, c_coef + self.num_classes, 1, bias=True).to(device=dev, dtype=w_cc.dtype)
            clr.weight.data.copy_(torch.cat((w_cc, head.cls_preds[l].weight.data), dim=0))
            clr.bias.data.zero_()
            clr.bias.data[:c_coef].copy_(b_bn)
            self.cls_readout.append(clr)
            self.register_buffer(f"cls0_bias_{l}", head.cls_preds[l].bias.detach().clone(), persistent=False)

            # Zero-waste geo_readout: [coef_geo_bn (bias=0), dfl_0 (with box_dfl.bias), optional vernier.geo_reduce]
            geo_extra = head.vernier_align[l].geo_reduce.out_channels if has_vernier else 0
            ger = nn.Conv2d(c_hid, c_coef + 4 * self.reg_max + geo_extra, 1, bias=True).to(
                device=dev, dtype=w_cg.dtype
            )
            ger.bias.data.zero_()
            ger.bias.data[c_coef : c_coef + 4 * self.reg_max].copy_(head.box_dfl[l].bias.data)
            if has_vernier:
                gr = head.vernier_align[l].geo_reduce
                ger.weight.data.copy_(torch.cat((w_cg, head.box_dfl[l].weight.data, gr.weight.data), dim=0))
                ger.bias.data[c_coef + 4 * self.reg_max :].copy_(gr.bias.data)
            else:
                ger.weight.data.copy_(torch.cat((w_cg, head.box_dfl[l].weight.data), dim=0))
            self.geo_readout.append(ger)

            cp_conv = nn.Conv2d(self.mask_dim, c_coef, 1, bias=False).to(device=dev, dtype=w_cp.dtype)
            cp_conv.weight.data.copy_(w_cp)
            self.coef_proto_bn.append(cp_conv)

            cm_conv = nn.Conv2d(10, c_coef, 1, bias=False).to(device=dev, dtype=w_cm.dtype)
            cm_conv.weight.data.copy_(w_cm)
            self.coef_geom_bn.append(cm_conv)

            cr = nn.Conv2d(c_coef, self.mask_dim + self.num_classes + 4 * self.reg_max + 4, 1, bias=True).to(
                device=dev, dtype=w_co.dtype
            )
            cr.weight.data.copy_(torch.cat((w_co, w_cd, w_dd, w_br), dim=0))
            cr.bias.data.copy_(torch.cat((b_co, b_cd, b_dd, b_br), dim=0))
            self.coef_readout.append(cr)

        if has_vernier:
            v_bud = (
                tuple(vernier_anchors)
                if vernier_anchors is not None
                else tuple(v.max_anchors for v in head.vernier_align)
            )
            self.vernier = DeployedVernierAlign(head.vernier_align, budgets=v_bud)
        else:
            self.vernier = None

        if head.box_proto_solver is not None:
            s_bud = (
                tuple(solver_anchors)
                if solver_anchors is not None
                else (head.box_proto_solver.max_anchors,) * 3
            )
            default_flat_hws = tuple(h * w for h, w in self.default_hws)
            self.proto_solver = DeployedProtoSolver(
                head.box_proto_solver, budgets=s_bud, default_hws=default_flat_hws
            )
        else:
            self.proto_solver = None

    @staticmethod
    def _build_grid(h: int, w: int, stride: int, device: torch.device):
        y, x = torch.meshgrid(
            torch.arange(h, device=device, dtype=torch.float32),
            torch.arange(w, device=device, dtype=torch.float32),
            indexing="ij",
        )
        center = (torch.stack((x, y), dim=-1).reshape(-1, 2) + 0.5) * stride
        img_h, img_w = h * stride, w * stride
        xa = (2.0 * center[:, 0] / img_w - 1.0)[None, :, None]
        ya = (2.0 * center[:, 1] / img_h - 1.0)[None, :, None]
        return center, xa, ya

    @staticmethod
    def _encode_box_geom(bx: torch.Tensor, xa: torch.Tensor, ya: torch.Tensor, img_w: int, img_h: int) -> torch.Tensor:
        inv_w, inv_h = 1.0 / img_w, 1.0 / img_h
        xc = (bx[..., 0:1] + bx[..., 2:3]) * inv_w - 1.0
        yc = (bx[..., 1:2] + bx[..., 3:4]) * inv_h - 1.0
        bw = ((bx[..., 2:3] - bx[..., 0:1]) * inv_w).clamp(min=1e-3, max=2.0)
        bh = ((bx[..., 3:4] - bx[..., 1:2]) * inv_h).clamp(min=1e-3, max=2.0)
        xc2 = xc.square() - (1.0 / 3.0)
        yc2 = yc.square() - (1.0 / 3.0)
        xcyc = xc * yc
        area = (bw * bh).sqrt()
        return torch.cat((xa, ya, xc, yc, bw, bh, xc2, yc2, xcyc, area), dim=-1)

    def forward(self, features, prototypes: torch.Tensor, shared_towers=None):
        logits, boxes, raw_dfls, coefficients = [], [], [], []
        geo_reds, geom_zeros, xa_list, ya_list = [], [], [], []
        c_hid = self.c_hid
        c_coef = self.c_coef
        c_cls = self.num_classes
        c_dfl = 4 * self.reg_max

        img_h = int(features[0].shape[-2]) * 8
        img_w = int(features[0].shape[-1]) * 8
        pooled_proto = prototypes

        for level, (feature, stride) in enumerate(zip(features, (8, 16, 32))):
            b = feature.shape[0]
            h, w = int(feature.shape[-2]), int(feature.shape[-1])
            hw = h * w
            cg = self.dual_towers[level](feature)
            cls_feat = cg[:, :c_hid]
            geo_feat = cg[:, c_hid:]

            cls_ro = self.cls_readout[level](cls_feat)
            geo_ro = self.geo_readout[level](geo_feat)

            coef_cc = cls_ro[:, :c_coef]
            cls_0 = cls_ro[:, c_coef:]
            coef_cg = geo_ro[:, :c_coef]
            dfl_0 = geo_ro[:, c_coef : c_coef + c_dfl]
            if self.vernier is not None:
                geo_reds.append(geo_ro[:, c_coef + c_dfl :])

            dfl_0_flat = dfl_0.flatten(2).transpose(1, 2)
            scale = self.box_scale[level].clamp(min=0.2, max=self.scale_max[level])
            dfl_0_prob = dfl_0_flat.float().reshape(b, hw, 4, self.reg_max).softmax(dim=-1)
            dist_0 = torch.matmul(dfl_0_prob, self.dfl_proj) * (scale * stride)

            if (h, w) == self.default_hws[level]:
                center = getattr(self, f"center_{level}")
                xa_base = getattr(self, f"xa_{level}")
                ya_base = getattr(self, f"ya_{level}")
            else:
                center, xa_base, ya_base = self._build_grid(h, w, stride, feature.device)

            box_0 = torch.cat((center[None] - dist_0[..., :2], center[None] + dist_0[..., 2:]), dim=-1)
            xa = xa_base.expand(b, -1, 1)
            ya = ya_base.expand(b, -1, 1)
            geom_0 = self._encode_box_geom(box_0, xa, ya, img_w, img_h)
            geom_map = geom_0.transpose(1, 2).reshape(b, 10, h, w).to(dtype=cg.dtype)

            # Cascaded 2x2 avg_pool2d (160 -> 80 -> 40 -> 20): exact associativity, 4x-16x less memory read
            pooled_proto = F.avg_pool2d(pooled_proto, 2, 2)
            u_coef = coef_cc + coef_cg + self.coef_proto_bn[level](pooled_proto) + self.coef_geom_bn[level](geom_map)

            if self.coef_neg_out is not None:
                coef_hid = F.silu(u_coef)
                coef_neg = self.coef_neg_out[level](F.silu(u_coef.neg()))
                coef_hid = coef_hid + self.coef_spatial[level](coef_hid)
            else:
                coef_neg = None
                coef_hid = F.silu(u_coef, inplace=True)
                coef_hid = coef_hid + self.coef_spatial[level](coef_hid)

            cr_out = self.coef_readout[level](coef_hid)
            coef_nchw = cr_out[:, : self.mask_dim]
            if coef_neg is not None:
                coef_nchw = coef_nchw + coef_neg
            cls_nchw = cls_0 + cr_out[:, self.mask_dim : self.mask_dim + c_cls]
            dfl_nchw = dfl_0 + cr_out[:, self.mask_dim + c_cls : self.mask_dim + c_cls + c_dfl]
            ref_nchw = cr_out[:, self.mask_dim + c_cls + c_dfl :]

            coef = coef_nchw.flatten(2).transpose(1, 2)
            cls_logit = cls_nchw.flatten(2).transpose(1, 2)
            dfl_flat = dfl_nchw.flatten(2).transpose(1, 2)
            raw_dfls.append(dfl_flat)

            dfl_prob = dfl_flat.float().reshape(b, hw, 4, self.reg_max).softmax(dim=-1)
            dist = torch.matmul(dfl_prob, self.dfl_proj) * scale
            fine_offset = torch.tanh(ref_nchw.flatten(2).transpose(1, 2).float())
            distance = (dist + fine_offset) * stride
            box = torch.cat((center[None] - distance[..., :2], center[None] + distance[..., 2:]), dim=-1)

            if self.box_align is not None:
                delta = self.box_align[level](geo_feat, box, img_w, img_h).flatten(2).transpose(1, 2).float()
                extent = (box[..., 2:] - box[..., :2]).clamp(min=1.0)
                box = box + delta[..., :4] * torch.cat((extent, extent), dim=-1)
                cls_logit = cls_logit + delta[..., 4:5].to(dtype=cls_logit.dtype)
                coef = coef + delta[..., 5:].to(dtype=coef.dtype)

            if self.post_coef_geom is not None:
                geom_zeros.append(geom_0)
                xa_list.append(xa)
                ya_list.append(ya)

            boxes.append(box)
            logits.append(cls_logit)
            coefficients.append(coef)

        proto_src = prototypes if self.fp16_grid else prototypes.float()
        if self.vernier is not None:
            boxes, logits, coefficients = self.vernier(
                geo_reds, proto_src, boxes, logits, coefficients, img_w, img_h
            )
        if self.post_coef_geom is not None:
            for l in range(3):
                geom_final = self._encode_box_geom(boxes[l], xa_list[l], ya_list[l], img_w, img_h)
                delta_geom = (geom_final - geom_zeros[l]).to(dtype=coefficients[l].dtype)
                coefficients[l] = coefficients[l] + self.post_coef_geom[l](delta_geom)
        if self.proto_solver is not None:
            logits, coefficients = self.proto_solver(
                proto_src, boxes, logits, coefficients, img_w, img_h
            )

        out = {
            "logits": torch.cat(logits, dim=1),
            "boxes": torch.cat(boxes, dim=1),
            "dfl": torch.cat(raw_dfls, dim=1),
            "coefficients": torch.cat(coefficients, dim=1),
            "box_scale": torch.stack([self.box_scale[l].clamp(min=0.2, max=self.scale_max[l]) for l in range(3)]),
        }
        return out, []

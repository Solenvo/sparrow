"""Pure-PyTorch Apache-2.0 Feature & Relational Affinity Distillation Losses for Sparrow."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

_COMPILED_COSINE_LOSS_FN = None
_COMPILED_AFFINITY_LOSS_FN = None


def _unit_cosine_loss_core(
    predicted: torch.Tensor,
    wanted: torch.Tensor,
    weight: torch.Tensor | None = None,
) -> torch.Tensor:
    pf = predicted.float()
    wf = wanted.float()
    dot = (pf * wf).sum(dim=1)
    p_norm = pf.square().sum(dim=1).sqrt().clamp(min=1e-6)
    w_norm = wf.square().sum(dim=1).sqrt().clamp(min=1e-6)
    cos_loss = 1.0 - dot / (p_norm * w_norm)
    if weight is None:
        return cos_loss.mean()
    w2d = weight[:, 0] if weight.ndim == 4 else weight
    return (cos_loss * w2d).sum() / w2d.sum().clamp(min=1.0)


def fused_unit_cosine_loss(
    predicted: torch.Tensor,
    wanted: torch.Tensor,
    weight: torch.Tensor | None = None,
    use_compiled: bool = True,
) -> torch.Tensor:
    global _COMPILED_COSINE_LOSS_FN
    if use_compiled and predicted.is_cuda and getattr(torch.version, "hip", None) is None:
        try:
            if _COMPILED_COSINE_LOSS_FN is None:
                torch._dynamo.config.cache_size_limit = max(64, int(torch._dynamo.config.cache_size_limit))
                _COMPILED_COSINE_LOSS_FN = torch.compile(_unit_cosine_loss_core, dynamic=True)
            return _COMPILED_COSINE_LOSS_FN(predicted, wanted, weight)
        except Exception:
            pass
    return _unit_cosine_loss_core(predicted, wanted, weight)


def _spatial_affinity_loss_core(
    student_f: torch.Tensor,
    teacher_f: torch.Tensor,
    weight: torch.Tensor | None = None,
    max_queries: int = 256,
) -> torch.Tensor:
    """Adapter-free foreground-prioritized Gram/cosine relational distillation across full teacher rank."""
    b_sz, c_s, h, w = student_f.shape
    c_t = teacher_f.shape[1]
    n_tok = h * w
    if n_tok == 0 or b_sz == 0:
        return student_f.sum() * 0.0
    m_ref = min(int(max_queries), n_tok)
    with torch.no_grad():
        if weight is None:
            w_flat = student_f.new_ones((b_sz, n_tok), dtype=torch.float32)
        else:
            w2d = weight[:, 0] if weight.ndim == 4 else weight
            w_flat = w2d.float().reshape(b_sz, n_tok)
        grid_tie = ((torch.arange(n_tok, device=student_f.device, dtype=torch.float32) * 0.61803398875) % 1.0) * 0.05
        ref_idx = (w_flat + grid_tie.unsqueeze(0)).topk(m_ref, dim=1).indices
        tf = teacher_f.detach().float().reshape(b_sz, c_t, n_tok)
        tf = tf * tf.square().sum(dim=1, keepdim=True).clamp(min=1e-12).rsqrt()
        t_ref = tf.gather(2, ref_idx.unsqueeze(1).expand(b_sz, c_t, m_ref)).transpose(1, 2)
        aff_t = torch.bmm(t_ref, tf)
        w_ref = w_flat.gather(1, ref_idx)
        pair_w = (w_ref.unsqueeze(2) * w_flat.unsqueeze(1)).clamp(min=0.0).sqrt()
        pair_den = pair_w.sum().clamp(min=1.0)

    sf = student_f.float().reshape(b_sz, c_s, n_tok)
    sf = sf * sf.square().sum(dim=1, keepdim=True).clamp(min=1e-12).rsqrt()
    s_ref = sf.gather(2, ref_idx.unsqueeze(1).expand(b_sz, c_s, m_ref)).transpose(1, 2)
    aff_s = torch.bmm(s_ref, sf)
    diff_loss = F.smooth_l1_loss(aff_s, aff_t, beta=0.08, reduction="none")
    return 4.0 * (diff_loss * pair_w).sum() / pair_den


def fused_spatial_affinity_loss(
    student_f: torch.Tensor,
    teacher_f: torch.Tensor,
    weight: torch.Tensor | None = None,
    use_compiled: bool = True,
) -> torch.Tensor:
    global _COMPILED_AFFINITY_LOSS_FN
    if use_compiled and student_f.is_cuda and getattr(torch.version, "hip", None) is None:
        try:
            if _COMPILED_AFFINITY_LOSS_FN is None:
                torch._dynamo.config.cache_size_limit = max(64, int(torch._dynamo.config.cache_size_limit))
                _COMPILED_AFFINITY_LOSS_FN = torch.compile(_spatial_affinity_loss_core, dynamic=True)
            return _COMPILED_AFFINITY_LOSS_FN(student_f, teacher_f, weight)
        except Exception:
            pass
    return _spatial_affinity_loss_core(student_f, teacher_f, weight)


class SpatialFeatureLoss(nn.Module):
    """Foreground-weighted cosine feature matching with optional split-subspace & relational affinity."""

    def __init__(
        self,
        student_channels=(128, 256),
        teacher_channels: int = 192,
        subspace_frac: float = 1.0,
        stage_weights: tuple[float, ...] | None = None,
        affinity_weight: float = 0.0,
    ):
        super().__init__()
        self.affinity_weight = float(max(0.0, min(1.0, affinity_weight)))
        frac = float(subspace_frac)
        in_dims = []
        for c in student_channels:
            if 0.0 < frac < 1.0 and teacher_channels > c:
                in_dims.append(min(c, max(16, int(round(c * frac / 8.0)) * 8)))
            else:
                in_dims.append(c)
        if stage_weights is None:
            self.stage_weights = tuple(1.0 for _ in in_dims)
        else:
            if len(stage_weights) != len(in_dims):
                raise ValueError(f"Expected {len(in_dims)} stage_weights, got {len(stage_weights)}")
            self.stage_weights = tuple(float(w) for w in stage_weights)
        self.projections = nn.ModuleList(
            [
                nn.Conv2d(in_c, teacher_channels, 1, bias=False) if sw > 0.0 else nn.Identity()
                for in_c, sw in zip(in_dims, self.stage_weights)
            ]
        )
        self.in_dims = tuple(in_dims)

    def forward(
        self,
        student_features,
        teacher_features,
        targets,
        *,
        prepared=None,
        student_grad_scale: float = 1.0,
        use_compiled: bool = True,
    ):
        t_det = teacher_features.detach()
        if prepared is not None and getattr(prepared, "foreground", None) is not None:
            foreground = prepared.foreground
        else:
            foreground = []
            mask_groups = (
                [target["masks"].to(t_det.device).float() for target in targets]
                if prepared is None
                else prepared.masks.split(prepared.packed.counts)
            )
            for masks in mask_groups:
                foreground.append(masks.amax(0) if len(masks) else masks.new_zeros(masks.shape[-2:]))
            foreground = torch.stack(foreground)[:, None]
        losses = []
        w_sum = 0.0
        alpha = float(max(0.0, min(1.0, student_grad_scale)))
        use_bf16_tc = t_det.is_cuda and any(f.dtype == torch.bfloat16 for f in student_features)
        for sw, in_c, projection, feature in zip(self.stage_weights, self.in_dims, self.projections, student_features):
            if sw <= 0.0:
                continue
            if t_det.shape[-2:] != feature.shape[-2:]:
                wanted = F.adaptive_avg_pool2d(t_det.float(), feature.shape[-2:])
                if use_bf16_tc:
                    wanted = wanted.to(dtype=torch.bfloat16, memory_format=torch.channels_last)
            else:
                wanted = t_det.to(dtype=torch.bfloat16) if use_bf16_tc else t_det.float()
            s_sub = feature[:, :in_c]
            if use_bf16_tc:
                s_in = s_sub.to(dtype=torch.bfloat16)
                if alpha < 1.0:
                    s_in = s_in.detach() + alpha * (s_in - s_in.detach())
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    predicted = projection(s_in)
            else:
                s_in = s_sub.float()
                if alpha < 1.0:
                    s_in = s_in.detach() + alpha * (s_in - s_in.detach())
                predicted = projection(s_in)
            fg_resized = (
                foreground
                if foreground.shape[-2:] == feature.shape[-2:]
                else F.interpolate(foreground, size=feature.shape[-2:], mode="area")
            )
            weight = 1.0 + 3.0 * fg_resized
            cos_l = fused_unit_cosine_loss(predicted, wanted, weight, use_compiled=use_compiled)
            if self.affinity_weight > 0.0:
                aff_l = fused_spatial_affinity_loss(s_sub, wanted, weight, use_compiled=use_compiled)
                stage_l = (1.0 - self.affinity_weight) * cos_l + self.affinity_weight * aff_l
            else:
                stage_l = cos_l
            losses.append(sw * stage_l)
            w_sum += sw
        if not losses:
            return student_features[0].sum() * 0.0
        return (losses[0] if len(losses) == 1 else torch.stack(losses).sum()) / max(w_sum, 1e-6)

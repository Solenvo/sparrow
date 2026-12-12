"""Training-only redistribution of mask loss across matched objects."""

import torch


def validate_mask_balance(strength):
    if isinstance(strength, bool) or not isinstance(strength, (int, float)) or not 0 <= strength <= 1:
        raise ValueError("Mask balance strength must be a finite number in [0, 1]")


@torch.no_grad()
def balanced_mask_weights(quality, matched, targets, strength):
    """Gently balance per-object weight, preserving total mask-loss weight.

    Each object's alignment mass receives a capped correction toward the mean
    mass of matched objects. A blend of 0.5 bounds the final per-positive weight
    ratio between 0.5 and 2 after global renormalization. Zero-weight/unmatched
    objects receive no invented assignments. Box/class targets are untouched.
    """
    validate_mask_balance(strength)
    if strength == 0 or not len(quality):
        return quality
    quality = quality.detach()
    mass = quality.new_zeros(targets).scatter_add_(0, matched, quality)
    mean = mass.sum() / (mass > 0).sum().clamp(min=1)
    tiny = torch.finfo(quality.dtype).tiny
    correction = (mean / mass.clamp(min=tiny)).clamp(.5, 2.)
    weights = quality * (1 + strength * (correction[matched] - 1))
    return weights * (quality.sum() / weights.sum().clamp(min=tiny))

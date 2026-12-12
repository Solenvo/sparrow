"""PyTorch Hub entrypoints for Sparrow (`torch.hub.load('Solenvo/sparrow', 'sparrow')`).

Usage:
    >>> import torch
    >>> model = torch.hub.load("Solenvo/sparrow", "sparrow")
    >>> results = model("street.jpg")
"""

from __future__ import annotations

from typing import Any

dependencies = ["torch", "torchvision", "numpy", "PIL", "yaml"]


def sparrow(pretrained: bool = True, device: str = "auto", **kwargs: Any):
    """Flagship Sparrow (`2.72M` params, `40.37%` `v5` / `40.25%` `v4` Box AP & `34.86%` Mask AP on COCO val2017)."""
    from sparrow import Sparrow

    return Sparrow("sparrow", pretrained=pretrained, device=device, **kwargs)


def sparrow_l(pretrained: bool = True, device: str = "auto", **kwargs: Any):
    """High-Accuracy Pure-Scratch Sparrow-L (`13.67M` params, `45.92%` Box AP / `39.82%` Mask AP)."""
    from sparrow import Sparrow

    return Sparrow("sparrow-l", pretrained=pretrained, device=device, **kwargs)


def sparrow_scratch(pretrained: bool = True, device: str = "auto", **kwargs: Any):
    """Pure-Scratch Teacher-Free Sparrow (`2.79M` params, `38.32%` Box AP / `32.73%` Mask AP)."""
    from sparrow import Sparrow

    return Sparrow("sparrow-scratch", pretrained=pretrained, device=device, **kwargs)


def sparrow_nano(pretrained: bool = False, device: str = "auto", **kwargs: Any):
    """Ultra-Edge Sparrow-Nano (`0.87M` params, `133+` CPU FPS / `156+` CPU INT8 FPS)."""
    from sparrow import Sparrow

    return Sparrow("sparrow-nano", pretrained=pretrained, device=device, **kwargs)

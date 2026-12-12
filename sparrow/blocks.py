"""Small convolutional building blocks and exact evaluation-time branch folding."""

import copy

import torch
from torch import nn
from torch.nn import functional as F


class ConvBN(nn.Sequential):
    def __init__(self, cin, cout, kernel=1, stride=1, groups=1, activation=True):
        super().__init__(
            nn.Conv2d(cin, cout, kernel, stride, kernel // 2, groups=groups, bias=False),
            nn.BatchNorm2d(cout, eps=1e-3, momentum=0.03),
            nn.SiLU(inplace=True) if activation else nn.Identity(),
        )

    @torch.no_grad()
    def fuse(self):
        if isinstance(self[1], nn.BatchNorm2d):
            self[0] = torch.nn.utils.fusion.fuse_conv_bn_eval(self[0], self[1])
            self[1] = nn.Identity()


class ScaleConvBN(nn.Module):
    """Shared training convolution with separate normalization for each pyramid scale.

    Folding creates one convolution per scale, with no inference-time normalization.
    """

    def __init__(self, channels, scales=3):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 1, bias=False)
        self.norms = nn.ModuleList([nn.BatchNorm2d(channels, eps=1e-3, momentum=0.03) for _ in range(scales)])
        self.activation = nn.SiLU(inplace=True)
        self.reparam = None

    def forward(self, x, scale):
        if self.reparam is not None:
            return self.activation(self.reparam[scale](x))
        return self.activation(self.norms[scale](self.conv(x)))

    @torch.no_grad()
    def fuse(self):
        if self.reparam is None:
            self.reparam = nn.ModuleList(
                [torch.nn.utils.fusion.fuse_conv_bn_eval(self.conv, norm) for norm in self.norms]
            )
            del self.conv, self.norms


class RepSpatial(nn.Module):
    """3x3 + 1x1 + identity BN in training; a single 3x3 in deployment."""

    def __init__(self, channels, groups=1):
        super().__init__()
        self.conv3 = ConvBN(channels, channels, 3, groups=groups, activation=False)
        self.conv1 = ConvBN(channels, channels, 1, groups=groups, activation=False)
        self.identity = nn.BatchNorm2d(channels, eps=1e-3, momentum=0.03)
        self.activation = nn.SiLU(inplace=True)
        self.reparam = None

    def forward(self, x):
        if self.reparam is not None:
            return self.activation(self.reparam(x))
        return self.activation(self.conv3(x) + self.conv1(x) + self.identity(x))

    @torch.no_grad()
    def fuse(self):
        if self.reparam is not None:
            return
        c3 = torch.nn.utils.fusion.fuse_conv_bn_eval(self.conv3[0], self.conv3[1])
        c1 = torch.nn.utils.fusion.fuse_conv_bn_eval(self.conv1[0], self.conv1[1])
        bn = self.identity
        identity = torch.zeros_like(c3.weight)
        idx = torch.arange(c3.out_channels, device=identity.device)
        identity[idx, idx % (c3.in_channels // c3.groups), 1, 1] = 1
        scale = bn.weight / (bn.running_var + bn.eps).sqrt()
        c3.weight.add_(F.pad(c1.weight, [1, 1, 1, 1]) + identity * scale[:, None, None, None])
        c3.bias.add_(c1.bias + bn.bias - bn.running_mean * scale)
        self.reparam = c3
        del self.conv3, self.conv1, self.identity


class PartialRepBlock(nn.Module):
    """Spatial mixing on a channel subset, followed by dense channel mixing.

    The partial-convolution idea follows FasterNet; branch folding follows RepVGG /
    MobileOne. The model's combination is an experiment, not a novelty claim.
    """

    def __init__(self, channels, expansion=2, divisor=2):
        super().__init__()
        self.partial = max(8, channels // divisor)
        self.spatial = RepSpatial(self.partial)
        self.mix = nn.Sequential(
            ConvBN(channels, channels * expansion),
            ConvBN(channels * expansion, channels, activation=False),
        )
        self.activation = nn.SiLU(inplace=True)

    def forward(self, x):
        a, b = x.split([self.partial, x.shape[1] - self.partial], dim=1)
        return self.activation(x + self.mix(torch.cat((self.spatial(a), b), dim=1)))


def fuse_model(model):
    """Return an independent eval-only model; training weights remain untouched."""
    result = copy.deepcopy(model).eval()
    for module in list(result.modules()):
        if isinstance(module, (RepSpatial, ScaleConvBN)):
            module.fuse()
    for module in list(result.modules()):
        if isinstance(module, ConvBN):
            module.fuse()
        elif isinstance(module, nn.Sequential):
            for index in range(len(module) - 1):
                if isinstance(module[index], nn.Conv2d) and isinstance(module[index + 1], nn.BatchNorm2d):
                    module[index] = torch.nn.utils.fusion.fuse_conv_bn_eval(module[index], module[index + 1])
                    module[index + 1] = nn.Identity()
    return result

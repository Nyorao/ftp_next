"""Plain 2D U-Net backbone (the network of the Mean Teacher baseline)."""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def _group_count(channels: int) -> int:
    # At least two channels per group also permits batch size 1 at a 1 x 1
    # bottleneck, unlike GroupNorm with one channel per group.
    for groups in range(min(8, channels // 2), 0, -1):
        if channels % groups == 0:
            return groups
    return 1


class _ConvBlock(nn.Sequential):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        groups = _group_count(out_channels)
        super().__init__(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.GroupNorm(groups, out_channels),
            nn.LeakyReLU(negative_slope=0.01, inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.GroupNorm(groups, out_channels),
            nn.LeakyReLU(negative_slope=0.01, inplace=True),
        )


class _UpBlock(nn.Module):
    def __init__(self, in_channels: int, skip_channels: int) -> None:
        super().__init__()
        self.project = nn.Conv2d(in_channels, skip_channels, 3, padding=1, bias=False)
        self.fuse = _ConvBlock(2 * skip_channels, skip_channels)

    def forward(self, features: Tensor, skip: Tensor) -> Tensor:
        features = F.interpolate(features, size=skip.shape[-2:], mode="nearest")
        features = self.project(features)
        return self.fuse(torch.cat((skip, features), dim=1))


class UNet(nn.Module):
    """Single-channel, four-downsampling U-Net with no pretrained components."""

    def __init__(self, num_classes: int, base_channels: int, max_channels: int) -> None:
        super().__init__()
        if num_classes < 2:
            raise ValueError("num_classes must include background and at least one foreground class")
        if base_channels < 2 or max_channels < 2:
            raise ValueError("base_channels and max_channels must be at least 2")
        self.num_classes = num_classes
        self.widths = tuple(min(base_channels * 2**level, max_channels) for level in range(5))
        self.encoders = nn.ModuleList(
            _ConvBlock(1 if level == 0 else self.widths[level - 1], channels)
            for level, channels in enumerate(self.widths)
        )
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.decoders = nn.ModuleList(
            _UpBlock(self.widths[level], self.widths[level - 1])
            for level in range(4, 0, -1)
        )
        self.head = nn.Conv2d(self.widths[0], num_classes, kernel_size=1)
        self.apply(self._initialize)

    @staticmethod
    def _initialize(module: nn.Module) -> None:
        if isinstance(module, nn.Conv2d):
            nn.init.kaiming_normal_(
                module.weight, a=0.01, mode="fan_out", nonlinearity="leaky_relu"
            )
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def encode(self, images: Tensor) -> list[Tensor]:
        """Encoder features from stride 1 to stride 16."""
        if images.ndim != 4 or images.shape[1] != 1:
            raise ValueError("UNet inputs must have shape (N, 1, H, W)")
        if min(images.shape[-2:]) < 16:
            raise ValueError("UNet inputs require H and W >= 16 for four downsampling stages")
        skips = []
        features = images
        for level, encoder in enumerate(self.encoders):
            if level:
                features = self.pool(features)
            features = encoder(features)
            skips.append(features)
        return skips

    def decode(self, skips: list[Tensor]) -> list[Tensor]:
        """Decoder features from stride 8 to stride 1."""
        outputs = [skips[-1]]
        for decoder, skip in zip(self.decoders, reversed(skips[:-1])):
            outputs.append(decoder(outputs[-1], skip))
        return outputs[1:]

    def forward(self, images: Tensor) -> Tensor:
        """Class logits [N, num_classes, H, W]."""
        return self.head(self.decode(self.encode(images))[-1])

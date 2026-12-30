"""High-resolution outlet on the last decoder features (proposal of 2026-12-30, off by default).

The network grid (224) stays as it is. The outlet reads the centre slice at twice that grid,
goes down to the network grid once, meets the last decoder features there, comes back up and
returns one correction per tissue (background, vertebra, canal, disc):

    log P_fine(class) = log up(P)(class) + correction(tissue of the class)     inside the edge band

so the odds between tissues can change while the odds between levels of one tissue cannot:
numbering stays the main network's. The last layer starts at zero, so an untrained outlet returns
the interpolated main prediction. Only pixels within BAND fine pixels of a tissue change of the
main prediction can be corrected.

Pixel positions. Labels are resized with torch ``nearest`` (floor), so grid pixel i describes
native position i * n / size. Fine pixel 2i therefore describes the place of coarse pixel i and
fine pixel 2i + 1 the point half way to i + 1. ``upsample2`` follows that rule, which is also the
rule of offset_linear (levelkey/evaluation/upsample.py). It uses slicing only: the backward pass of
F.interpolate(bilinear) has no deterministic CUDA kernel in torch 2.0.
"""
import torch
from torch import nn
from torch.nn import functional as F

from levelkey.models.unet import UNet, _ConvBlock

SCALE = 2
BAND = 3                      # fine pixels, about 2 mm at 0.6 mm per pixel
INIT_OFFSET = 730003
TISSUE_SIZES = (1, 9, 1, 9)   # background 0, vertebrae 1-9, canal 10, discs 11-19


def _double(value, dim):
    following = torch.cat((value.narrow(dim, 1, value.shape[dim] - 1),
                           value.narrow(dim, value.shape[dim] - 1, 1)), dim)
    return torch.stack((value, (value + following) / 2), dim + 1).flatten(dim, dim + 1)


def upsample2(value):
    """(N, C, H, W) -> (N, C, 2H, 2W), linear between the floor-sampled positions."""
    return _double(_double(value, 2), 3)


def repeat2(value):
    """Nearest version of upsample2 for masks and tissue maps, on the last two axes."""
    *front, height, width = value.shape
    value = value[..., :, None, :, None].expand(*front, height, SCALE, width, SCALE)
    return value.reshape(*front, height * SCALE, width * SCALE)


def edge_band(probabilities, radius=BAND):
    """(N, 1, H, W) 0/1: a pixel whose window holds more than one predicted tissue."""
    with torch.no_grad():
        tissue = torch.stack([part.sum(1) for part in probabilities.split(TISSUE_SIZES, 1)], 1)
        tissue = tissue.argmax(1, keepdim=True).float()
        size = 2 * radius + 1
        high = F.max_pool2d(tissue, size, stride=1, padding=radius)
        low = -F.max_pool2d(-tissue, size, stride=1, padding=radius)
        return (high != low).float()


class DetailOutlet(nn.Module):
    def __init__(self, features, channels=16):
        super().__init__()
        self.stem = _ConvBlock(1, channels)
        self.merge = _ConvBlock(channels + features, 2 * channels)
        self.fuse = _ConvBlock(3 * channels, channels)
        self.head = nn.Conv2d(channels, len(TISSUE_SIZES), 1)
        self.apply(UNet._initialize)
        nn.init.zeros_(self.head.weight)

    def forward(self, image, features, logits):
        """Fine image [N,1,2H,2W], decoder features [N,C,H,W], class logits [N,20,H,W] -> [N,20,2H,2W] logits."""
        if image.shape != (len(logits), 1, *(SCALE * n for n in logits.shape[-2:])):
            raise ValueError("The detail image must have twice the network grid")
        fine = self.stem(image)
        merged = self.merge(torch.cat((F.max_pool2d(fine, SCALE), features), 1))
        correction = self.head(self.fuse(torch.cat((fine, upsample2(merged)), 1)))
        base = upsample2(logits.float().softmax(1))
        correction = correction * edge_band(base)
        per_class = torch.cat([part.expand(-1, size, -1, -1) for part, size in
                               zip(correction.split(1, 1), TISSUE_SIZES)], 1)
        return base.clamp_min(1e-6).log() + per_class

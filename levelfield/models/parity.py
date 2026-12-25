"""Parity decoder: tissue at full resolution, level at stride 8.

Along the spine vertebrae and discs alternate, so two structures of the same tissue never
touch: the place where the vertebra level changes lies inside a disc and vice versa. A map
of "which level, if this were a vertebra" may therefore be blurred across the disc without
any harm, because the tissue map decides which of the two level maps is read. The level
branch uses that: it works at stride 8, where one cell sees most of the slice, and is
linearly enlarged, while borders are left to the full-resolution tissue head.

The output is log p(class) = log p(tissue) + log p(level | tissue) over the usual 20 classes.
Because the two factors have separate logits, a loss on the tissue alone has exactly zero
gradient on the level branch (see training/losses.py).
"""
import torch
from torch import nn

from levelfield.anatomy import CHAIN_LENGTH, compose
from levelfield.models.unet import UNet, _ConvBlock


def linear_matrix(n_in, n_out, device=None):
    """[n_out, n_in] linear interpolation (align_corners=False). A matmul has a deterministic
    CUDA backward in PyTorch 2.0; F.interpolate(mode="bilinear") does not."""
    centre = ((torch.arange(n_out, dtype=torch.float64) + 0.5) * n_in / n_out - 0.5).clamp(0, n_in - 1)
    low = centre.floor().long().clamp_max(n_in - 1)
    high = (low + 1).clamp_max(n_in - 1)
    rows = torch.arange(n_out)
    matrix = torch.zeros(n_out, n_in, dtype=torch.float64)
    matrix[rows, low] += 1 - (centre - low)
    matrix[rows, high] += centre - low
    return matrix.float().to(device)


class ParityUNet(UNet):
    def __init__(self, num_classes, base_channels, max_channels):
        super().__init__(num_classes, base_channels, max_channels)
        # The shared U-Net is initialized first and identically to the baseline.
        width, hidden = self.widths[3], max(4, self.widths[3] // 2)
        self.head = nn.Conv2d(self.widths[0], 4, kernel_size=1)
        self.chain = nn.Sequential(_ConvBlock(width, hidden), nn.Conv2d(hidden, CHAIN_LENGTH, kernel_size=1))
        self.head.apply(self._initialize)
        self.chain.apply(self._initialize)

    def forward(self, images):
        """Class log-probabilities [N, 20, H, W]."""
        features = self.decode(self.encode(images))
        tissue = self.head(features[-1]).float().log_softmax(1)
        chain = self.chain(features[0]).float()
        rows = linear_matrix(chain.shape[-2], tissue.shape[-2], chain.device)
        columns = linear_matrix(chain.shape[-1], tissue.shape[-1], chain.device)
        return compose(tissue, rows @ chain @ columns.T)

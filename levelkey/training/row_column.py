"""Train-only row/column supervision of the E3 residuals on labelled targets.

The E3 feature is the centre slice plus two residuals. The reference branches
read their keys by SI position, so they mostly say what a height contains. The
triplet CRF also carries how the AP columns of one height differ. With Y the
class area fractions of an E3 cell and "row" the cells of one unaugmented SI
bin, the squared error of a prediction P splits exactly:

    sum_j |Y_j - P_j|^2 = n |mean Y - mean P|^2 + sum_j |(Y_j - mean Y) - (P_j - mean P)|^2

Two linear heads, h_p on the reference residuals and h_c on the CRF residual,
give P in one of two ways:

    split   P_j = mean_row(h_p) + h_c,j - mean_row(h_c)   each branch owns one term
    joint   P_j = h_p,j + h_c,j                           control: same heads, no division

Both arms minimise mean_j |Y_j - P_j|^2. The heads are neither part of the
segmentation model nor of its EMA; inference is unchanged.
"""
import torch
from torch import nn
from torch.nn import functional as F

MODES = ("split", "joint")


def row_membership(si, valid):
    """SI map and validity [B, 1, AP, SI] -> [B, cells, rows], zero for cells outside the slice."""
    rows = si.shape[-1]
    index = (si.flatten(1) * rows).floor().long().clamp(0, rows - 1)
    return F.one_hot(index, rows).to(si.dtype) * (valid.flatten(1) > .999)[..., None]


def row_mean(values, member):
    """[B, cells, C] -> the mean of each cell's own row, in the same shape (zero outside)."""
    total = member.transpose(1, 2) @ values
    return member @ (total / member.sum(1)[..., None].clamp_min(1))


class RowColumnSupervision:
    """Keep the two heads outside the segmentation state dict and EMA."""

    def __init__(self, cfg, device):
        self.mode, self.weight, self.classes = cfg.row_column_mode, cfg.row_column_weight, cfg.num_classes
        channels = min(cfg.base_channels * 8, cfg.max_channels)       # E3
        with torch.random.fork_rng(devices=[]):
            self.heads = nn.ModuleDict(dict(position=nn.Linear(channels, self.classes),
                                            context=nn.Linear(channels, self.classes, bias=False)))
        self.heads.to(device)

    def loss(self, tap, labels, labeled):
        """`tap` holds the student's E3 residuals of the whole batch (ReferenceContextUNet.residual_tap)."""
        flat = lambda x: x[labeled].float().flatten(2).transpose(1, 2)
        position, context = flat(tap["position"]), flat(tap["context"])
        member = row_membership(tap["si"][labeled].float(), tap["valid"][labeled])
        inside = member.sum(-1, keepdim=True)
        cells = inside.sum().clamp_min(1)
        size = labels.shape[-1] // tap["si"].shape[-1]
        onehot = F.one_hot(labels[labeled].long(), self.classes).permute(0, 3, 1, 2).float()
        target = F.avg_pool2d(onehot, size).flatten(2).transpose(1, 2)
        from_position, from_context = self.heads["position"](position), self.heads["context"](context)
        if self.mode == "split":
            from_position = row_mean(from_position, member)
            from_context = from_context - row_mean(from_context, member)
        error = (target - from_position - from_context) * inside
        loss = error.square().sum() / cells
        with torch.no_grad():
            square = lambda x: float((x * inside).square().sum() / cells)
            def constant(x):                                            # without the mean of the slice
                x = x - (x * inside).sum(1, keepdim=True) / inside.sum(1, keepdim=True).clamp_min(1)
                return square(row_mean(x, member)) / max(square(x), 1e-12)
            target_row, error_row = row_mean(target, member), row_mean(error, member)
            stats = dict(row_error=square(error_row), column_error=square(error - error_row),
                         row_total=square(target_row), column_total=square(target - target_row),
                         # Is there a division of labour at all? Share of the variance that is constant along rows.
                         position_row_share=constant(position), context_row_share=constant(context))
        return loss, stats

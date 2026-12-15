"""F1 tissue anchor: drop pseudo-label pixels whose tissue the frozen A disputes.

The EMA teacher's hard pseudo label of an unlabeled pixel is used only where
its tissue (background / vertebra / canal / disc) equals the tissue of the
frozen A on the same slice (argmax of A's probabilities summed per tissue).
Level numbers are never compared: the anchor cannot renumber anything, it only
removes pixels from the pseudo-label loss. A pixel without A support (affine
padding) and every labeled sample are neutral.

The frozen A is the reference source of the JOINT-pos / KV-pos / NB-pos arm,
read from its probability cache for the target slice itself and warped with the
target's own affine (same per-sample random stream, a separate call), so the
wrapped sample is unchanged bit for bit.
"""
import torch
from torch.utils.data import Dataset

# 0 background, 1-9 vertebrae, 10 canal, 11-19 discs (levelkey/evaluation/volumes.py).
FAMILY = (0,) + (1,) * 9 + (2,) + (3,) * 9
TISSUES = ("background", "vertebra", "canal", "disc")
MIN_SUPPORT = 0.5      # fraction of the bilinear footprint inside the source slice


def tissue_probabilities(probabilities):
    """(..., 20, H, W) class probabilities -> (..., 4, H, W) tissue probabilities."""
    family = torch.tensor(FAMILY, device=probabilities.device)
    groups = family[:, None] == torch.arange(len(TISSUES), device=probabilities.device)
    return torch.einsum("...chw,ct->...thw", probabilities, groups.to(probabilities.dtype))


class TissueAnchorDataset(Dataset):
    """Adds `anchor_tissue` (int8, H x W; -1 = neutral) to every sample."""

    def __init__(self, inner, cache, *, disc_alignment=False):
        self.inner, self.cache = inner, cache
        self.disc_alignment = disc_alignment
        self.slices = getattr(inner, "base", inner)

    def __len__(self):
        return len(self.inner)

    def __getattr__(self, name):
        if name in ("inner", "slices", "cache"):
            raise AttributeError(name)
        return getattr(self.inner, name)

    def set_epoch(self, epoch):
        self.inner.set_epoch(epoch)

    def __getitem__(self, index):
        sample = self.inner[index]
        shape = tuple(self.slices.image_size)
        if sample["is_labeled"]:
            sample["anchor_tissue"] = torch.full(shape, -1, dtype=torch.int8)
            if self.disc_alignment:
                sample["anchor_disc"] = torch.zeros(5, *shape, dtype=torch.bool)
            return sample
        probs = self.cache.read(self.slices.names[index])
        fields = [tissue_probabilities(probs), torch.ones(1, *shape)]
        if self.disc_alignment:
            fields.append(probs[11:16])
        auxiliary = torch.cat(fields)
        if self.slices.augment:
            _, _, auxiliary = self.slices._geometry(torch.zeros(1, *shape), None, index, auxiliary, "bilinear")
        # argmax is invariant to the positive support factor, so no division.
        anchor = auxiliary[:4].argmax(0).to(torch.int8)
        anchor[auxiliary[4] <= MIN_SUPPORT] = -1
        sample["anchor_tissue"] = anchor
        if self.disc_alignment:
            # Keep only fully supported pixels for the separate level-specific loss.
            sample["anchor_disc"] = (auxiliary[5:] >= 0.80) & (auxiliary[4] >= 1 - 1e-5)
        return sample


def anchor_keep(target, anchor_tissue, cfg):
    """Keep mask (N, H, W) bool for teacher probabilities `target` (N, 20, H, W).

    Metrics use all target pixels as denominator, as masked_pseudo_loss does;
    `anchor_excluded_selected_*` count only pixels the confidence gate would
    have used (the pixels the anchor actually removes from the loss).
    """
    if target.ndim != 4 or anchor_tissue.shape != (target.shape[0], *target.shape[2:]):
        raise ValueError("Anchor tissue must be (N, H, W) matching the pseudo-label target")
    certainty, label = target.max(1)
    family = torch.tensor(FAMILY, device=label.device)
    teacher = family[label]
    anchor = anchor_tissue.long()
    known = anchor >= 0
    excluded = known & (teacher != anchor)
    foreground = label != 0
    gate = torch.where(foreground, certainty >= cfg.confidence, certainty >= cfg.background_confidence)
    flood = excluded & foreground & (anchor == 0)
    erase = excluded & ~foreground
    total = label.numel()
    counts = torch.stack((known.sum(), excluded.sum(), (excluded & gate).sum(), flood.sum(),
                          (flood & gate).sum(), erase.sum(), (erase & gate).sum())).tolist()
    membership = label[..., None] == torch.arange(target.shape[1], device=label.device)
    per_class = (membership & (excluded & gate)[..., None]).sum((0, 1, 2)).tolist()
    metrics = dict(anchor_known_fraction=counts[0] / total,
                   anchor_excluded_fraction=counts[1] / total,
                   anchor_excluded_selected_fraction=counts[2] / total,
                   # teacher foreground where A says background (the late-collapse direction)
                   anchor_foreground_on_a_background_fraction=counts[3] / total,
                   anchor_foreground_on_a_background_selected_fraction=counts[4] / total,
                   # teacher background where A says some foreground tissue
                   anchor_background_on_a_foreground_fraction=counts[5] / total,
                   anchor_background_on_a_foreground_selected_fraction=counts[6] / total,
                   anchor_excluded_selected_pixels_per_class=per_class)
    return ~excluded, metrics


def route_keep(keep, donor, mask):
    """Send the keep mask through the CutMix routing used for the target."""
    if keep.shape != (mask.shape[0], *mask.shape[2:]) or len(donor) != len(keep):
        raise ValueError("Keep mask, CutMix donors and CutMix mask must agree")
    return torch.where(mask[:, 0] > 0, keep[donor], keep)

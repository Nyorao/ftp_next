"""The centre slice and its label at twice the network grid, for the detail outlet.

Resized from the native PNG, not from the 224 image, then moved by the same per-sample affine
(same random stream, a separate call), so the wrapped sample is unchanged bit for bit. Unlabeled
samples never open a label file and carry -100.
"""
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset

from levelkey.data.dataset import _read_transposed
from levelkey.models.detail import SCALE


class DetailDataset(Dataset):
    def __init__(self, inner):
        self.inner = inner
        while hasattr(inner, "inner") or hasattr(inner, "base"):
            inner = inner.inner if hasattr(inner, "inner") else inner.base
        self.slices = inner

    def __len__(self):
        return len(self.inner)

    def __getattr__(self, name):
        if name in ("inner", "slices"):
            raise AttributeError(name)
        return getattr(self.inner, name)

    def set_epoch(self, epoch):
        self.inner.set_epoch(epoch)

    def __getitem__(self, index):
        sample = self.inner[index]
        name, base = self.slices.names[index], self.slices
        size = tuple(SCALE * n for n in base.image_size)
        image = _read_transposed(base.root / "image" / name, torch.float32)[None, None]
        image = F.interpolate(image, size=size, mode="bilinear", align_corners=False)[0]
        label = None
        if sample["is_labeled"]:
            label = _read_transposed(base.root / "label" / name, torch.long)
            label = F.interpolate(label[None, None].float(), size=size, mode="nearest")[0, 0].long()
        if base.augment:
            image, label = base._geometry(image, label, index)
        sample["detail_image"] = (image - image.mean()) / image.std(unbiased=False).clamp_min(1e-6)
        sample["detail_label"] = torch.full(size, -100, dtype=torch.long) if label is None else label
        return sample

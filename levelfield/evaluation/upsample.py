"""Network grid -> PNG/native grid: the one resize used by validation, scoring and inference.

``offset_linear`` (the project protocol since 2026-12-11, "V7"):
softmax on the network grid, separable linear interpolation to the PNG grid, argmax -- the
nnU-Net v2 convention (probabilities resampled with order 1, then argmax) -- with one constant
offset per axis that undoes the mean shift of the training labels' torch ``nearest`` (floor)
downsampling. ``nearest`` (argmax, then torch nearest) is the protocol of runs trained before
that date; their ``valid_step_*.json`` carry no ``upsample`` key.

Every caller goes through :func:`slice_labels` on one slice at a time, so training
validation, scripts/score.py and the deployment predictor run the same arithmetic.
"""
import numpy as np
import torch
from torch.nn import functional as F

from levelfield.anatomy import CANAL, CANAL_CLASS, DISC, VERTEBRA, tissue_mass

UPSAMPLE_METHODS = ("offset_linear", "nearest")
DEFAULT_UPSAMPLE = "offset_linear"
LEGACY_UPSAMPLE = "nearest"   # validation logs without an "upsample" key


def floor_index(n_in, n_out):
    """torch.nn.functional.interpolate(mode='nearest') source indices (float32, as torch)."""
    scale = np.float32(n_in) / np.float32(n_out)
    return np.minimum(np.floor(np.arange(n_out, dtype=np.float32) * scale).astype(np.int64), n_in - 1)


def offset_linear_matrix(n_native, n_small):
    """(n_native, n_small) linear interpolation with one constant offset (the project's "V7").

    Small pixel j was sampled at floor(j * s), s = n_native / n_small, i.e. on average at
    j * s - delta with delta = mean(j * s - floor(j * s)). Native pixel i therefore reads small
    coordinate (i + delta) / s, clipped to [0, n_small - 1]."""
    scale = n_native / n_small
    j = np.arange(n_small)
    delta = float(np.mean(j * scale - floor_index(n_native, n_small)))
    c = np.clip((np.arange(n_native) + delta) / scale, 0.0, n_small - 1.0)
    j0 = np.minimum(np.floor(c).astype(np.int64), n_small - 1)
    j1 = np.minimum(j0 + 1, n_small - 1)
    t = c - j0
    w = np.zeros((n_native, n_small))
    np.add.at(w, (np.arange(n_native), j0), 1.0 - t)
    np.add.at(w, (np.arange(n_native), j1), t)
    return w


class OffsetLinear:
    """Probabilities [C, h, w] on the network grid (transposed layout) -> labels at ``shape``."""
    def __init__(self):
        self.cache = {}

    def matrix(self, n_native, n_small, device):
        key = (n_native, n_small, str(device))
        if key not in self.cache:
            self.cache[key] = torch.as_tensor(offset_linear_matrix(n_native, n_small),
                                              dtype=torch.float32, device=device)
        return self.cache[key]

    def interpolate(self, probabilities, shape):
        """Class maps [C, *shape] before the argmax."""
        rows = self.matrix(shape[0], probabilities.shape[-2], probabilities.device)
        cols = self.matrix(shape[1], probabilities.shape[-1], probabilities.device)
        return torch.einsum("ij,cjk,lk->cil", rows, probabilities.float(), cols)

    def labels(self, small, shape):
        """Ceiling path: one-hot labels on the network grid, float64 argmax (ties -> lower class),
        exactly as the project's "V7"."""
        rows = offset_linear_matrix(shape[0], small.shape[0])
        cols = offset_linear_matrix(shape[1], small.shape[1])
        best = np.full(shape, -1.0)
        out = np.zeros(shape, dtype=np.uint8)
        for c in np.unique(small):
            up = rows @ (small == c).astype(np.float64) @ cols.T
            better = up > best
            best[better] = up[better]
            out[better] = c
        return out


def check_method(upsample):
    if upsample not in UPSAMPLE_METHODS:
        raise ValueError(f"upsample must be one of {UPSAMPLE_METHODS}, got {upsample!r}")
    return upsample


def decide(probabilities, tissue_first):
    """Class map [H,W] of [20,H,W] probabilities.

    Flat networks: argmax over the 20 classes. Networks with separate tissue and level factors
    (tissue_first): the most likely tissue, then the most likely level of that tissue, so that
    nothing that only changes levels can move a tissue border."""
    if not tissue_first:
        return probabilities.argmax(0)
    tissue = tissue_mass(probabilities[None])[0].argmax(0)
    vertebra, disc = probabilities[1:10].argmax(0) + 1, probabilities[11:20].argmax(0) + 11
    labels = torch.where(tissue == VERTEBRA, vertebra, torch.where(tissue == DISC, disc, torch.zeros_like(disc)))
    return torch.where(tissue == CANAL, torch.full_like(labels, CANAL_CLASS), labels)


def slice_labels(probabilities, shape, upsample, linear, tissue_first=False):
    """One slice: class probabilities [20, h, w] on the network grid -> uint8 labels [shape].

    ``linear`` is an OffsetLinear (matrix cache) owned by the caller."""
    if check_method(upsample) == "nearest":
        labels = decide(probabilities, tissue_first).float()[None, None]
        labels = F.interpolate(labels, size=tuple(shape), mode="nearest")[0, 0]
    else:
        labels = decide(linear.interpolate(probabilities, tuple(shape)), tissue_first)
    return labels.cpu().numpy().astype(np.uint8)


def recorded_upsample(validation, network):
    """The resize a training ``valid_step_<step>.json`` (or evaluate_volumes result) used."""
    return validation[network].get("upsample", LEGACY_UPSAMPLE)

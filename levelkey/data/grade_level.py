"""Train-only soft level targets from a sealed grade cache (scripts/build_grade_cache.py).

A cache proposes, for some pixels of an unlabeled slice, one neighbouring level ``alt`` beside the level
``base`` that the whole-case vote and the snapshot teacher gave them, with a weight ``alpha`` <= 0.5. In the
training step a proposal counts only where the CURRENT EMA teacher still says ``base`` and the frozen A
confirms the tissue; the target is then (1 - alpha) on base and alpha on alt, both of one tissue. A rejected
pixel stays rejected, and nothing here reaches the confidence gate or the teacher. The cache holds no
judgement (hidden labels, true shifts, alarm limits), and evaluation and inference never open it.
"""
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from levelkey.data.dataset import _case_id
from levelkey.data.tissue_anchor import FAMILY
from levelkey.utils import file_hash

VERSION = 1
# Training arm -> the table it reads. tissue-only takes positions and weights of S, not its direction.
SOURCE = {"S": "S", "T": "T", "G": "G", "S-shuffle": "S-shuffle", "T-shuffle": "T-shuffle", "tissue-only": "S"}
_FAMILY = np.asarray(FAMILY)


def check_maps(name, base, alt, alpha, shape):
    """Refuse anything but neighbouring levels of one tissue with a weight in (0, 0.5], zero elsewhere."""
    if (base.shape != shape or alt.shape != shape or alpha.shape != shape or base.dtype != np.uint8
            or alt.dtype != np.uint8 or alpha.dtype != np.float32 or not np.isfinite(alpha).all()):
        raise ValueError(f"Invalid grade map shape, type or value: {name}")
    used = alpha != 0
    a, b, weight = base[used].astype(int), alt[used].astype(int), alpha[used]
    if (base[~used].any() or alt[~used].any() or (weight < 0).any() or (weight > .5).any()
            or (a > 19).any() or (b > 19).any() or (abs(a - b) != 1).any()
            or (_FAMILY[a] != _FAMILY[b]).any() or not np.isin(_FAMILY[a], (1, 3)).all()):
        raise ValueError(f"Invalid grade proposal: {name}")


class GradeCache:
    """One representation of one seed. ``slices`` lists every unlabeled file; null = registered, no proposal."""

    def __init__(self, root, manifest_sha256, *, arm, seed, image_size, unlabeled_files, start_step,
                 reference_teacher_sha256, geometry_manifest_sha256):
        self.root, path = Path(root), Path(root) / "manifest.json"
        if file_hash(path) != manifest_sha256:
            raise ValueError("Grade cache manifest differs from the pinned hash")
        m = self.manifest = json.loads(path.read_text())
        expected = dict(version=VERSION, complete=True, representation=SOURCE[arm], seed=seed,
                        image_size=[image_size, image_size], axes="AP,SI", unlabeled_files=list(unlabeled_files),
                        reference_teacher_sha256=reference_teacher_sha256,
                        geometry_manifest_sha256=geometry_manifest_sha256)
        wrong = [key for key, value in expected.items() if m.get(key) != value]
        if wrong or list(m.get("slices", ())) != list(unlabeled_files):
            raise ValueError(f"Grade cache belongs to another protocol: {wrong or ['slices']}")
        if m["snapshot"]["step"] > start_step:
            raise ValueError("The grade table was made after the step at which training would start to use it")
        self.checked = set()

    def read(self, name):
        """[base, alt, alpha] as float32 (3, AP, SI), or None where the slice has no proposal."""
        digest = self.manifest["slices"][name]
        if digest is None:
            return None
        path = self.root / "maps" / f"{name}.npz"
        if name not in self.checked and file_hash(path) != digest:
            raise ValueError(f"Grade map changed: {name}")
        with np.load(path, allow_pickle=False) as saved:
            base, alt, alpha = (saved[key] for key in ("base", "alt", "alpha"))
        if name not in self.checked:
            check_maps(name, base, alt, alpha, tuple(self.manifest["image_size"]))
            self.checked.add(name)
        return torch.from_numpy(np.stack([value.astype(np.float32) for value in (base, alt, alpha)]))


class GradeLevelDataset(Dataset):
    """Adds grade_base, grade_alt (uint8) and grade_alpha (float32), H x W, moved by the target's own affine.

    Nearest, zero padded, and a separate call on the same per-sample random stream, so the wrapped sample is
    unchanged bit for bit. Labeled samples and slices without a proposal are neutral (all zero)."""

    def __init__(self, inner, cache):
        self.inner, self.cache = inner, cache
        while hasattr(inner, "inner") or hasattr(inner, "base"):
            inner = inner.inner if hasattr(inner, "inner") else inner.base
        self.slices = inner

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
        maps = None if sample["is_labeled"] else self.cache.read(self.slices.names[index])
        if maps is None:
            maps = torch.zeros(3, *shape)
        elif self.slices.augment:
            _, _, maps = self.slices._geometry(torch.zeros(1, *shape), None, index, maps, "nearest")
        sample.update(grade_base=maps[0].to(torch.uint8), grade_alt=maps[1].to(torch.uint8), grade_alpha=maps[2])
        return sample


def usable_proposals(target, base, alt, alpha, anchor_tissue):
    """(alt, alpha) with alpha = 0 wherever a proposal must not act, and why; before CutMix, no gradient."""
    label = target.max(1)[1]
    tissue = torch.tensor(FAMILY, device=label.device)[label]
    proposed = alpha > 0
    anchored = anchor_tissue.long() == tissue            # -1 (padding of A) never equals a tissue
    same = label == base.long()
    use = proposed & same & anchored
    counts = torch.stack((proposed.sum(), (proposed & (label == alt.long())).sum(),
                          (proposed & ~same & (label != alt.long())).sum(), (proposed & same & ~anchored).sum(),
                          use.sum())).tolist()
    stats = dict(zip(("proposed", "teacher_already_alt", "teacher_elsewhere", "not_anchored", "usable"), counts))
    return alt.long(), torch.where(use, alpha, torch.zeros_like(alpha)), stats


def route_proposal(values, donor, mask):
    """The CutMix routing of the target, for (N, H, W) fields: a mixed-in region keeps its donor's values."""
    return torch.where(mask[:, 0] > 0, values[donor], values)


def activity(target, alt, alpha, keep, donor, mask, cfg, names):
    """What the soft target does after CutMix; pixels that pass the unchanged gate only. For logging."""
    certainty, label = target.max(1)
    foreground = label != 0
    gate = torch.where(foreground, certainty >= cfg.confidence, certainty >= cfg.background_confidence)
    if keep is not None:
        gate = gate & keep
    weight = gate * torch.where(foreground, 1.0, cfg.background_weight)
    active = gate & (alpha > 0)
    mixed = mask[:, 0] > 0
    up = active & (alt > label)
    own, given = (active & ~mixed).sum((1, 2)), (active & mixed).sum((1, 2))
    share = (weight * alpha).sum() / weight.sum().clamp_min(1)
    values = torch.stack((active.sum(), up.sum(), (active & mixed).sum(), ((alpha > 0) & ~gate).sum())).tolist()
    pixels = {}
    for i, (kept, moved, source) in enumerate(zip(own.tolist(), given.tolist(), donor.tolist())):
        for name, count in ((names[i], kept), (names[source], moved)):
            if count:
                pixels[_case_id(name)] = pixels.get(_case_id(name), 0) + count
    return dict(active=values[0], active_up=values[1], active_down=values[0] - values[1], active_from_donor=values[2],
                rejected_by_gate=values[3], alpha_weight_share=float(share), active_pixels_per_case=pixels)

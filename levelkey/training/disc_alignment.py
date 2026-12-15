"""Training-only regression to fixed grade prototypes on student centre-slice E1."""
import torch
from torch import nn
from torch.nn import functional as F

from levelkey.data.dataset import _case_id
from levelkey.utils import file_hash, read_json


def alignment_weight(step):
    # step is the number of updates already completed.
    return 0.05 * max(0., min(1., (step + 1 - 1800) / 1200))


def load_targets(cfg, split):
    if file_hash(cfg.disc_targets) != cfg.disc_targets_sha256:
        raise ValueError("Disc targets changed since study preparation")
    data = read_json(cfg.disc_targets)
    if data["version"] != 1 or not split["case_disjoint_labeled_unlabeled"]:
        raise ValueError("Disc supervision requires a whole-case train split")
    for key in ("labeled_cases", "unlabeled_cases"):
        if data[key] != sorted(split[key]):
            raise ValueError(f"Disc target split mismatch: {key}")
    grades = data["shuffled" if cfg.disc_alignment == "O-shuffle" else "grades"]
    if set(grades) != set(split["labeled_cases"] + split["unlabeled_cases"]) or any(
            len(row) != 5 or any(type(g) is not int or not 0 <= g <= 5 for g in row)
            for row in grades.values()):
        raise ValueError("Invalid train-only disc grades (0 denotes a missing grade)")
    key = "O" if cfg.disc_alignment == "O-shuffle" else cfg.disc_alignment
    prototypes = torch.tensor(data["prototypes"][key], dtype=torch.float32)
    if prototypes.shape != (5, 5) or not torch.isfinite(prototypes).all():
        raise ValueError("Invalid disc prototypes")
    return grades, prototypes


def disc_regions(batch, teacher, mixed, grades):
    """Identical eligibility for the frozen replay and the online loss.

    The two-stream sampler puts labeled images first. A probability >= .80 for
    a particular class also implies that class is the unique argmax.
    """
    cases = [_case_id(n) for n in batch["file_name"]]
    device = teacher.device
    n = len(cases) - len(teacher)
    grade = torch.tensor([grades[c] for c in cases], device=device)
    gt = batch["label"][:n].to(device)
    labeled = gt[:, None] == torch.arange(11, 16, device=device)[None, :, None, None]
    unlabeled = (teacher[:, 11:16] >= .80) & batch["anchor_disc"][n:].to(device)
    if mixed:
        unlabeled.zero_()
    regions = torch.cat((labeled, unlabeled))
    valid = (regions.sum((2, 3)) >= 64) & (grade > 0)
    # Only copy the 5 slots per image for logging. Avoid CUDA masked indexing.
    observed = (grade * valid).tolist()
    stats = {"mixed": mixed}
    for name, group in (("labeled", slice(0, n)), ("unlabeled", slice(n, None))):
        values = [v for row in observed[group] for v in row if v]
        stats[name] = dict(cases=[c for c, row in zip(cases[group], observed[group]) if any(row)],
                           discs=len(values), grades=[values.count(i) for i in range(1, 6)])
    return regions.float(), grade, valid, stats


class DiscAlignment:
    """Keep the extra head outside the segmentation state dict and EMA."""

    def __init__(self, cfg, split, device):
        self.grades, prototypes = load_targets(cfg, split)
        self.prototypes = prototypes.to(device)
        self.empty_steps = 0
        with torch.random.fork_rng(devices=[]):
            self.head = nn.Linear(min(cfg.base_channels * 2, cfg.max_channels), 5)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        self.head.to(device)

    def loss(self, e1, batch, teacher, mixed, step):
        regions, grades, valid, stats = disc_regions(batch, teacher, mixed, self.grades)
        if step >= 3000:
            self.empty_steps = 0 if stats["unlabeled"]["discs"] else self.empty_steps + 1
            if self.empty_steps >= 430:
                raise RuntimeError("No eligible unlabeled discs in 430 steps; check alignment inputs")
        weights = F.avg_pool2d(regions, 2).flatten(2)
        pooled = torch.bmm(weights, e1.flatten(2).transpose(1, 2))
        predicted = self.head(pooled / weights.sum(-1, keepdim=True).clamp_min(1))
        targets = self.prototypes[(grades - 1).clamp_min(0)]
        error = (predicted - targets).square().sum(-1)
        per_slice = (error * valid).sum(1) / valid.sum(1).clamp_min(1)
        return per_slice.sum() / valid.any(1).sum().clamp_min(1), stats

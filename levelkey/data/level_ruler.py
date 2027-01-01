"""Per-volume level ruler and ruler-rectified pseudo labels (B1).

A ruler is the ordered list of vertebra/disc levels of one volume with their SI
row intervals, parsed from frozen-A predictions: either A's anchor slice (the
reference slice, largest predicted canal) or a row-wise majority over all of
the volume's slices. During Mean Teacher training the EMA teacher's
probabilities on an unlabeled slice are rectified before CutMix:

    q(level) = P(tissue) * softmax_level(log p(level | tissue) + log r(level | row, tissue))

on the anterior column only, inside the ruler's SI span of that tissue; every
other pixel keeps p exactly. Tissue probabilities never change, so the ruler can
only renumber. r is a Gaussian in the row distance to each ruler interval,
normalised over the levels of the tissue; a level absent from the ruler has
r = 0 inside the span. sigma is the only strength knob: a power lambda on r
would only rescale sigma (sigma / sqrt(lambda)), because the normaliser of r is
the same for every level of a pixel and cancels in the softmax.

SPIDER labels whole vertebrae, posterior arch included: the spinous process of
level k lies behind the canal at the SI rows of level k-1. SI rows identify the
level only in the anterior column (bodies and discs), so rulers are fitted on,
and applied to, the canal side that holds the discs.

Layout: rulers are fitted on label maps in PNG layout (rows = SI, cols = AP);
training tensors are (AP, SI), so a ruler row is a tensor's last index.
"""
import json
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
import torch
from torch.utils.data import Dataset

from levelkey.data.dataset import _case_id

CANAL = 10
VERTEBRA = tuple(range(1, 10))
DISC = tuple(range(11, 20))
TISSUES = (("vertebra", VERTEBRA), ("disc", DISC))
EIGHT = np.ones((3, 3), dtype=bool)  # 8-connectivity for 2D components
# Sizes are for the 224 grid; `scale` = image_size / 224 rescales them.
RULER_MIN_PIXELS = 20                # smaller anchor components are ignored
RULER_GAP_PENALTY = 0.5              # x mean component size, per skipped level
LOG_FLOOR = -1.0e4                   # log r of a level the ruler excludes
RULERS = ("none", "anchor", "volume")


def min_pixels(scale=1.0):
    return max(1, int(round(RULER_MIN_PIXELS * scale ** 2)))


def fill_nearest(values, present):
    """Replace entries without support by the nearest supported entry (index distance)."""
    index = np.nonzero(present)[0]
    if not len(index):
        return values, False
    positions = np.arange(len(values))
    if len(index) > 1:
        k = np.clip(np.searchsorted(index, positions), 1, len(index) - 1)
        left, right = index[k - 1], index[k]
        k = np.where(np.abs(positions - left) <= np.abs(right - positions), left, right)
    else:
        k = np.full_like(positions, index[0])
    return values[k], True


def anterior_mask(labels):
    """Anterior-column mask from the canal line; labels (rows=SI, cols=AP) or a stack.

    Per SI row the median canal column (rows without canal take the nearest row's,
    then a 9-row running median); the side of that line holding the discs (the
    vertebrae if no disc is predicted) is anterior. None without canal.
    """
    stack = labels[None] if labels.ndim == 2 else labels
    rows_n, cols_n = stack.shape[1:]
    canal = stack == CANAL
    count = canal.sum((0, 2))
    if not count.any():
        return None
    cols = np.arange(cols_n)
    _, canal_rows, canal_cols = np.nonzero(canal)
    centre = np.zeros(rows_n)
    for row in np.nonzero(count)[0]:
        centre[row] = np.median(canal_cols[canal_rows == row])
    centre, _ = fill_nearest(centre, count > 0)
    centre = ndi.median_filter(centre, size=9, mode="nearest")
    offset = cols[None, :] - centre[:, None]                     # (rows, cols)
    for classes in (DISC, VERTEBRA):
        _, r, c = np.nonzero(np.isin(stack, classes))
        if len(r):
            side = np.sign(np.median(offset[r, c]))
            if side != 0:
                return offset * side > 0
    return None


def _groups(labels, classes, anterior, min_px):
    """Anterior components of one tissue, sorted along SI; fragments that share
    >= 50% of the shorter SI extent are merged (one body split in two)."""
    mask = np.isin(labels, classes)
    if anterior is not None:
        mask &= anterior
    lab, _ = ndi.label(mask, structure=EIGHT)
    comps = []
    for k, box in enumerate(ndi.find_objects(lab), 1):
        if box is None:
            continue
        inside = lab[box] == k
        size = int(inside.sum())
        if size < min_px:
            continue
        rows = np.nonzero(inside)[0] + box[0].start
        comps.append(dict(size=size, lo=int(rows.min()), hi=int(rows.max()), centroid=float(rows.mean()),
                          hist=np.bincount(labels[box][inside], minlength=20)))
    comps.sort(key=lambda c: c["centroid"])
    groups = []
    for comp in comps:
        if groups:
            g = groups[-1]
            overlap = min(g["hi"], comp["hi"]) - max(g["lo"], comp["lo"]) + 1
            if overlap >= 0.5 * min(g["hi"] - g["lo"] + 1, comp["hi"] - comp["lo"] + 1):
                total = g["size"] + comp["size"]
                g.update(centroid=(g["centroid"] * g["size"] + comp["centroid"] * comp["size"]) / total,
                         size=total, lo=min(g["lo"], comp["lo"]), hi=max(g["hi"], comp["hi"]),
                         hist=g["hist"] + comp["hist"])
                continue
        groups.append(dict(comp))
    return groups


def _fit_tissue(comps, classes, order_sign):
    """Monotone DP: components sorted along SI get increasing positions in `order`."""
    order = list(classes) if order_sign > 0 else list(classes)[::-1]
    m, size = len(comps), len(order)
    if m == 0:
        return 0.0, []
    unit = RULER_GAP_PENALTY * float(np.mean([c["size"] for c in comps]))
    gain = np.array([[c["hist"][cls] for cls in order] for c in comps], dtype=np.float64)
    best = np.full((m, size), -np.inf)
    back = np.zeros((m, size), dtype=np.int64)
    best[0] = gain[0]
    for j in range(1, m):
        for level in range(1, size):
            previous = best[j - 1, :level] - unit * (level - np.arange(level) - 1)
            k = int(np.argmax(previous))
            best[j, level] = gain[j, level] + previous[k]
            back[j, level] = k
    level = int(np.argmax(best[-1]))
    total = float(best[-1, level])
    positions = [level]
    for j in range(m - 1, 0, -1):
        level = int(back[j, level])
        positions.append(level)
    positions.reverse()
    return total, [order[p] for p in positions]


def fit_ruler(labels, scale=1.0):
    """Ordered level ruler from one slice's labels (PNG layout, rows = SI).

    Per tissue, anterior-column groups (>= min_pixels) sorted along SI get
    distinct, monotone level numbers maximising agreement with their own pixels
    minus a penalty per skipped level; one SI direction for both tissues.
    Returns ruler {entries [{tissue, cls, lo, hi, centroid, size}], anterior mask}
    and label-free fit diagnostics (share of anterior pixels whose class the fit
    changed, skipped levels, groups beyond 9 dropped, canal found).
    """
    anterior = anterior_mask(labels)
    fitted = {}
    for tissue, classes in TISSUES:
        comps = _groups(labels, classes, anterior, min_pixels(scale))
        dropped = 0
        if len(comps) > len(classes):
            keep = sorted(sorted(comps, key=lambda c: -c["size"])[:len(classes)], key=lambda c: c["centroid"])
            dropped, comps = len(comps) - len(keep), keep
        fitted[tissue] = (comps, dropped)
    best = None
    for sign in (1, -1):
        total, assignment = 0.0, {}
        for tissue, classes in TISSUES:
            score_, levels = _fit_tissue(fitted[tissue][0], classes, sign)
            total += score_
            assignment[tissue] = levels
        if best is None or total > best[0]:
            best = (total, sign, assignment)
    _, sign, assignment = best
    entries, changed, pixels, skips = [], 0, 0, 0
    for tissue, classes in TISSUES:
        comps, _ = fitted[tissue]
        levels = assignment[tissue]
        for comp, cls in zip(comps, levels):
            entries.append(dict(tissue=tissue, cls=int(cls), lo=comp["lo"], hi=comp["hi"],
                                centroid=comp["centroid"], size=comp["size"]))
            changed += comp["size"] - int(comp["hist"][cls])
            pixels += comp["size"]
        positions = sorted(classes.index(c) for c in levels)
        skips += sum(b - a - 1 for a, b in zip(positions, positions[1:]))
    diagnostics = dict(direction=sign, changed_fraction=changed / pixels if pixels else None,
                       skipped_levels=skips, dropped_components=sum(f[1] for f in fitted.values()),
                       components={t: len(fitted[t][0]) for t, _ in TISSUES}, canal_found=anterior is not None)
    return dict(entries=entries, anterior=anterior), diagnostics


def consensus_ruler(labels_rows_si):
    """No-anchor ruler: per SI row, the majority level of each tissue over the
    anterior-column pixels of all slices (canal line from the whole volume)."""
    stack = np.stack(labels_rows_si)                     # (n, rows, cols)
    anterior = anterior_mask(stack)
    front = stack if anterior is None else np.where(anterior[None], stack, 0)
    entries = []
    for tissue, classes in TISSUES:
        counts = np.stack([(front == c).sum((0, 2)) for c in classes])   # (levels, rows)
        present = counts.sum(0) > 0
        majority = np.array(classes)[counts.argmax(0)]
        row = 0
        while row < len(present):
            if not present[row]:
                row += 1
                continue
            end = row
            while end + 1 < len(present) and present[end + 1] and majority[end + 1] == majority[row]:
                end += 1
            entries.append(dict(tissue=tissue, cls=int(majority[row]), lo=row, hi=end,
                                centroid=(row + end) / 2, size=int(counts[:, row:end + 1].sum())))
            row = end + 1
    return dict(entries=entries, anterior=anterior)


def ruler_log_weights(entries, n_rows, sigma):
    """log r(level | row, tissue) as a (20, rows) table; 0 (neutral) outside each tissue's span.

    Per entry exp(-d^2 / 2 sigma^2), d = rows outside its interval (max over the
    entries of one class), normalised over the levels of the tissue. Rows above
    or below the outermost interval of a tissue are not covered, so a level the
    ruler cannot see (a vertebra cut by the field of view) is never excluded
    there. Background, canal and absent tissues stay 0.
    """
    out = np.zeros((20, n_rows))
    rows = np.arange(n_rows)
    for tissue, classes in TISSUES:
        own = [e for e in entries if e["tissue"] == tissue]
        if not own:
            continue
        score = np.full((len(classes), n_rows), -np.inf)
        for e in own:
            d = np.maximum(0, np.maximum(e["lo"] - rows, rows - e["hi"])).astype(np.float64)
            k = classes.index(e["cls"])
            score[k] = np.maximum(score[k], -d ** 2 / (2 * sigma ** 2))
        top = score.max(0)
        log_total = top + np.log(np.exp(score - top).sum(0))
        span = (rows >= min(e["lo"] for e in own)) & (rows <= max(e["hi"] for e in own))
        out[list(classes)] = np.where(span, np.maximum(score - log_total, LOG_FLOOR), 0.0)
    return out


def rectify_probabilities(probabilities, log_weights, active):
    """B1: renumber within each tissue on `active` pixels; tissue mass and all other pixels unchanged.

    probabilities (B, 20, ...), log_weights broadcastable to it, active (B, 1, ...) bool.
    """
    rectified = probabilities.clone()
    for _, classes in TISSUES:
        index = list(classes)
        part = probabilities[:, index]
        mass = part.sum(1, keepdim=True)
        mixed = torch.softmax(part.clamp_min(1e-30).log() + log_weights[:, index], 1) * mass
        rectified[:, index] = torch.where(active, mixed, part)
    return rectified


def rectify_batch(probabilities, batch, select, cfg):
    """Rectify EMA-teacher probabilities of the samples `select` picks (device bool mask)."""
    device = probabilities.device
    fields = {key: batch["ruler_" + key].to(device)[select]
              for key in ("log_weights", "si", "front", "valid", "use")}
    table = fields["log_weights"]                                     # (B, 20, S)
    rows = fields["si"].round().long().clamp(0, table.shape[-1] - 1)  # (B, 1, AP, SI)
    count = len(rows)
    log_weights = table.gather(2, rows.view(count, 1, -1).expand(-1, table.shape[1], -1))
    log_weights = log_weights.view(count, table.shape[1], *rows.shape[-2:])
    active = (fields["use"].view(count, 1, 1, 1).bool() & (fields["front"] > 0.5)
              & (fields["valid"] > 0.5))
    rectified = rectify_probabilities(probabilities, log_weights, active)
    # Pixels the ruler can act on: anterior, inside the target and inside a tissue span.
    covered = active & (log_weights != 0).any(1, keepdim=True)
    before, after = probabilities.argmax(1, keepdim=True), rectified.argmax(1, keepdim=True)
    numbered = covered & (((before >= 1) & (before <= 9)) | (before >= 11))
    changed = numbered & (before != after)
    metrics = dict(ruler_samples=int(fields["use"].sum()),
                   ruler_covered_fraction=float(covered.float().mean()),
                   ruler_changed_fraction=float(changed.sum()) / max(1, int(numbered.sum())))
    return rectified, metrics


def build_rulers(cache, cases, mode, image_size, sigma):
    """One ruler per case from the frozen-A cache: (rulers, JSON-native audit).

    cases: case -> names whose samples may be unlabeled. A case without canal or
    without any vertebra/disc group gets no ruler (its pseudo labels are unchanged).
    """
    scale = image_size / 224
    rulers, audit = {}, {}
    for case in sorted(cases):
        names = cache.groups[case]
        if mode == "anchor":
            anchor = cache.selected[case]
            labels = cache.read(names[anchor]).argmax(0).numpy().T          # rows = SI
            ruler, fit = fit_ruler(labels, scale)
            record = dict(anchor=int(anchor), anchor_name=names[anchor], fit=fit)
        elif mode == "volume":
            ruler = consensus_ruler([cache.read(name).argmax(0).numpy().T for name in names])
            record = dict(fit=dict(canal_found=ruler["anterior"] is not None))
        else:
            raise ValueError(f"Unknown pseudo_ruler {mode!r}")
        usable = ruler["anterior"] is not None and bool(ruler["entries"])
        record.update(used=usable, entries=[[e["tissue"], e["cls"], e["lo"], e["hi"]] for e in ruler["entries"]])
        audit[case] = json.loads(json.dumps(record, default=lambda o: o.item() if isinstance(o, np.generic) else o))
        if usable:
            table = ruler_log_weights(ruler["entries"], ruler["anterior"].shape[0], sigma * scale)
            rulers[case] = dict(log_weights=torch.from_numpy(table.astype(np.float32)),
                                front=torch.from_numpy(ruler["anterior"].T.astype(np.float32)))
    return rulers, audit


class RulerTrainingDataset(Dataset):
    """Adds each unlabeled sample's case ruler in the sample's own geometry.

    The SI row index map and the anterior mask go through the target's affine
    (same per-sample random stream, a separate call), so ruler rows follow the
    augmented image; padding has zero validity. Labeled samples and cases
    without a ruler carry neutral fields with use = False. The wrapped sample
    (target, references) is unchanged bit for bit.
    """

    def __init__(self, inner, rulers):
        self.inner, self.rulers = inner, rulers
        self.slices = getattr(inner, "base", inner)

    def __len__(self):
        return len(self.inner)

    def __getattr__(self, name):
        if name in ("inner", "slices", "rulers"):
            raise AttributeError(name)
        return getattr(self.inner, name)

    def set_epoch(self, epoch):
        self.inner.set_epoch(epoch)

    def __getitem__(self, index):
        sample = self.inner[index]
        shape = tuple(self.slices.image_size)
        ruler = None if sample["is_labeled"] else self.rulers.get(_case_id(self.slices.names[index]))
        if ruler is None:
            sample.update(ruler_log_weights=torch.zeros(20, shape[1]), ruler_si=torch.zeros(1, *shape),
                          ruler_front=torch.zeros(1, *shape), ruler_valid=torch.zeros(1, *shape),
                          ruler_use=False)
            return sample
        rows = torch.arange(shape[1], dtype=torch.float32).expand(1, *shape)
        auxiliary = torch.cat([rows, ruler["front"][None], torch.ones(1, *shape)])
        if self.slices.augment:
            _, _, auxiliary = self.slices._geometry(torch.zeros(1, *shape), None, index, auxiliary, "bilinear")
        valid = auxiliary[2:3]
        support = valid.clamp_min(1e-8)
        sample.update(ruler_log_weights=ruler["log_weights"], ruler_si=auxiliary[0:1] / support,
                      ruler_front=auxiliary[1:2] / support, ruler_valid=valid, ruler_use=True)
        return sample


def attach_rulers(dataset, cfg, split):
    """Wrap a training dataset with B1 rulers; returns (dataset, manifest entry)."""
    from levelkey.data.reference_cache import ReferencePredictionCache
    from levelkey.data.provenance import check_teacher
    slices = getattr(dataset, "base", dataset)
    teacher_hash = check_teacher(cfg, split, ruler=True)["teacher_sha256"]
    reference = split.get("reference_conditioning")
    if reference and teacher_hash != reference["teacher_sha256"]:
        raise ValueError("B1 and the reference arm must use the same frozen A")
    cache = ReferencePredictionCache(Path(cfg.pseudo_ruler_cache) / "train", slices, teacher_hash)
    if reference and cache.manifest_hash != reference["cache_manifest_sha256"]:
        raise ValueError("B1 and the reference arm must use the same training cache")
    labeled = set(split["labeled_files"])
    cases = {_case_id(name) for name in slices.names if name not in labeled}
    rulers, audit = build_rulers(cache, cases, cfg.pseudo_ruler, cfg.image_size, cfg.pseudo_ruler_sigma)
    manifest = dict(ruler=cfg.pseudo_ruler, teacher_sha256=teacher_hash, cache_manifest_sha256=cache.manifest_hash,
                    sigma_rows_at_224=cfg.pseudo_ruler_sigma,
                    min_pixels_at_224=RULER_MIN_PIXELS, gap_penalty=RULER_GAP_PENALTY,
                    cases_with_unlabeled_slices=len(cases), cases_with_ruler=len(rulers),
                    applied_to="EMA-teacher probabilities of unlabeled samples, before CutMix",
                    region="anterior column inside each tissue's ruler span", cases=audit)
    return RulerTrainingDataset(dataset, rulers), manifest

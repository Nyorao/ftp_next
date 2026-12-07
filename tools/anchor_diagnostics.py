"""Zero-training diagnostics of the LevelKey case reference ("anchor") slice, Z0-Z5.

The anchor is the slice whose frozen-A prediction has the largest canal area
(levelkey/data/reference_cache.py:select_reference). Nothing here trains or
changes a checkpoint; valid split only (test is never opened). Valid labels are
read as ground truth for scoring and, in Z0/Z3/Z4, as explicitly labelled
upper bounds that no deployable rule may use.

  z0  geometry bound, labels only: a perfect anchor transfers its level numbers to
      the other slices by (T1) the same SI row, (T1s8) the stride-8 row band,
      (T2) the nearest same-tissue pixel in the plane, (T3) the projection on the
      vertebral centreline. Is the row profile the module reads a bottleneck?
  z1  anchor audit, frozen-A cache + labels: A's anchor vs the GT max-canal slice,
      A's quality on its anchor, and label-free warning signs of a bad anchor.
  z2  anchor sweep and ensembles (inference): every candidate slice as the anchor,
      the GT-selected and middle slice, and softmax averages over the top-3/top-5
      canal slices and over all candidates.
  z3  anchor-label interventions (inference): GT labels at A's anchor, GT slice +
      GT labels, A labels shifted by one level, level identity erased (tissue kept)
      or reversed, uniform labels, another case's anchor; how far does the model
      follow a shifted anchor, and does it use level identity at all?
  z4  level-ruler post-processing (A from the cache, JOINT by inference): parse the
      anchor prediction into an ordered ruler (dynamic programming) and renumber
      every predicted vertebra/disc component; GT-anchor ruler = upper bound,
      whole-volume consensus ruler = no-anchor control. Also the soft (B1)
      pseudo-label precheck: confident-pixel accuracy before/after the ruler.
  z5  errors by distance from the anchor (A and JOINT): are level errors in the
      lateral slices?
  all z0..z5 with one shared baseline inference, one combined report.md.

Usage (reference-conditioned checkpoints; their configs locate the data, the
frozen-A cache of the same seed and the geometry manifest):
  python tools/anchor_diagnostics.py all \
    --run JOINT:42=outputs/reference_joint_20261127/training/seed42/JOINT-pos/last.pt \
    --run JOINT:43=outputs/reference_joint_20261127/training/seed43/JOINT-pos/last.pt \
    --run JOINT:44=outputs/reference_joint_20261127/training/seed44/JOINT-pos/last.pt \
    --output-dir outputs/anchor_diagnostics_20261207
z0 and z1 need no GPU (python tools/anchor_diagnostics.py z0 --run ... --output-dir ...).
Send back <output-dir>/report.md.

Not covered: FOV stress inputs (canvas shift / top crop), the 68 labelled
training cases, and any trained module (B1/B2). Predictions are scored exactly as
levelkey/evaluation/volumes.py (argmax at 224, nearest up, native 3D); the
baseline is checked against evaluate_volumes unless --no-verify.
"""
from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import SimpleITK as sitk
import torch
from PIL import Image
from scipy import ndimage as ndi
from torch.nn import functional as F

from levelkey.config import ExperimentConfig
from levelkey.data.dataset import _read_transposed
from levelkey.data.reference_cache import select_reference
from levelkey.data.volume import aggregate_cases, reconstruct, volume_metrics
from levelkey.evaluation.numbering import distance_bin, numbering_metrics
from levelkey.evaluation.volumes import anatomical_diagnostics, evaluate_volumes, prepare_validation
from levelkey.models.reference import si_coordinates
from levelkey.training.engine import load_model
from levelkey.utils import resolve_device, seed_everything, write_json

CANAL = 10
VERTEBRA = tuple(range(1, 10))
DISC = tuple(range(11, 20))
TISSUES = (("vertebra", VERTEBRA), ("disc", DISC))
CATASTROPHIC_PERCENT = 5.0          # conditional wrong-level, as in the reference studies
BINS = ("0_5mm", "5_15mm", "over15mm")
EIGHT = np.ones((3, 3), dtype=bool)  # 8-connectivity for 2D components
# Sizes below are for the 224 grid of the shipped configs; `scale` = image_size / 224
# rescales them (only the CPU fixtures use another size).
RULER_MIN_PIXELS = 20               # smaller anchor components are ignored
RULER_GAP_PENALTY = 0.5             # x mean component size, per skipped level
RECTIFY_MARGIN = 8                  # rows beyond the ruler that still count as covered
RECTIFY_COVERAGE = 0.5              # component share inside the ruler needed to renumber
SOFT_SIGMAS = (4.0, 8.0, 16.0)      # rows; B1 precheck
SOFT_LAMBDA = 1.0


def min_pixels(scale=1.0):
    return max(1, int(round(RULER_MIN_PIXELS * scale ** 2)))


# --------------------------------------------------------------------------- setup

def parse_run(text):
    try:
        key, path = text.split("=", 1)
        arm, seed = key.split(":", 1)
    except ValueError:
        raise argparse.ArgumentTypeError(f"--run must be ARM:SEED=PATH, got {text!r}")
    if not arm or not seed or not path:
        raise argparse.ArgumentTypeError(f"--run must be ARM:SEED=PATH, got {text!r}")
    return arm, seed, Path(path)


class CaseData:
    """Ground truth of one valid case, read once and shared by every run."""

    def __init__(self, dataset, record):
        self.case, self.names = record["case"], list(record["slice_names"])
        self.n, self.record = len(self.names), record
        size = tuple(dataset.image_size)
        self.png, self.gt224 = [], []
        for name in self.names:
            with Image.open(dataset.root / "label" / name) as image:
                self.png.append(np.asarray(image).astype(np.int64))   # PNG layout: rows = SI
            label = _read_transposed(dataset.root / "label" / name, torch.long)
            # Same legacy-nearest resize as training labels (levelkey/data/dataset.py).
            self.gt224.append(F.interpolate(label[None, None].float(), size=size, mode="nearest")[0, 0]
                              .long().numpy())                          # tensor layout (AP, SI)
        self.shape_wh = [(p.shape[1], p.shape[0]) for p in self.png]     # == PIL image.size
        spacing_zyx = tuple(reversed(record["geometry"]["spacing_xyz_mm"]))
        axis = record["slice_axis"]
        self.spacing_zyx = spacing_zyx
        self.slice_mm = float(spacing_zyx[axis])
        self.inplane_mm = tuple(float(s) for a, s in enumerate(spacing_zyx) if a != axis)  # PNG (rows, cols)
        self.target = sitk.GetArrayFromImage(sitk.ReadImage(record["reference"]))
        stats = [dict(canal_area=int((g == CANAL).sum()), foreground_area=int((g != 0).sum()))
                 for g in self.gt224]
        self.r_gt = select_reference(stats)          # same rule as deployment, on GT at 224
        self.middle = (self.n - 1) // 2
        self.gt_canal = [s["canal_area"] for s in stats]


class Run:
    def __init__(self, arm, seed, path, device, need_model, cases=None):
        self.arm, self.seed, self.path, self.device = arm, seed, Path(path), device
        if need_model:
            self.model, self.cfg, payload = load_model(path, device)
            self.model.eval()
        else:
            payload = torch.load(path, map_location="cpu", weights_only=True)
            self.cfg = ExperimentConfig.from_dict(payload["config"]).validate()
            self.model = None
        self.step = payload.get("step")
        self.scale = self.cfg.image_size / 224
        if self.cfg.reference_condition == "none" or self.cfg.slice_context == "none":
            raise ValueError(f"{path}: needs a reference-conditioned context checkpoint (KV-pos/NB-pos/JOINT-pos)")
        seed_everything(self.cfg)
        self.network = self.cfg.primary_network
        self.dataset, self.records = prepare_validation(self.cfg, split="valid")
        self.cache = self.dataset.reference_cache
        self.indices = {name: i for i, name in enumerate(self.dataset.names)}
        if cases is None:
            cases = {}
        for record in self.records:
            if record["case"] not in cases:
                cases[record["case"]] = CaseData(self.dataset, record)
        self.cases = cases
        self._baseline = {}

    @property
    def label(self):
        return f"{self.arm}:{self.seed}"

    @property
    def backbone(self):
        return {"teacher1": self.model.teachers[0], "student1": self.model.students[0]}[self.network]

    def anchor(self, case):
        return self.cache.selected[case]

    def a_probs(self, case, index):
        return self.cache.read(self.cases[case].names[index])          # (20, AP, SI) float32, sums to 1

    def a_labels(self, case):
        return [self.a_probs(case, i).argmax(0).numpy() for i in range(self.cases[case].n)]

    def canal_order(self, case):
        """Slice indices by frozen-A canal area, largest first (ties toward the middle)."""
        cd = self.cases[case]
        areas = [self.cache.manifest["slices"][name]["canal_area"] for name in cd.names]
        return sorted(range(cd.n), key=lambda i: (-areas[i], abs(i - cd.middle), i))

    def image(self, case, index):
        return self.dataset.read_image(self.indices[self.cases[case].names[index]])

    def logits(self, case, anchor, case_image=None, case_probability=None):
        cd = self.cases[case]
        return reference_logits(
            self.backbone, cd.n, lambda i: self.image(case, i), lambda i: self.a_probs(case, i),
            self.device, reference_index=anchor, case_image=case_image, case_probability=case_probability)

    def baseline(self, case):
        """Deployed inference (A's anchor, A's probabilities): 224 labels + native slices."""
        if case not in self._baseline:
            logits = self.logits(case, self.anchor(case))
            self._baseline[case] = predictions(logits, self.cases[case])
        return self._baseline[case]


# ----------------------------------------------------------------------- inference

@torch.inference_mode()
def reference_logits(backbone, count, read_image, read_probability, device, *, reference_index,
                     case_image=None, case_probability=None):
    """levelkey.inference.reference.iter_reference_logits, all slices at once, with an
    optional replacement of the case-reference bank only.

    case_image / case_probability replace the inputs of the case bank. The target
    triplets and the i+-1 neighbour bank always keep the case's own slices and
    frozen-A probabilities. Without replacements the logits are those of
    iter_reference_logits (the baseline is checked against evaluate_volumes).
    """
    if backbone.training or count < 1 or not 0 <= reference_index < count:
        raise ValueError("Eval mode, a nonempty case and a valid reference index are required")
    use_case, use_neighbors = backbone.uses_case_reference, backbone.uses_neighbor_reference
    micro = backbone.inference_microbatch
    cache, neighbor_cache, neighbors_until = {}, {}, 0

    def encode_neighbors(stop):
        nonlocal neighbors_until
        while neighbors_until < stop:
            indices = list(range(neighbors_until, min(count, neighbors_until + micro)))
            images = torch.stack([read_image(i) for i in indices]).to(device)
            probabilities = torch.stack([read_probability(i) for i in indices]).to(device)
            values = backbone.encode_neighbor_values(images, probabilities)
            for j, index in enumerate(indices):
                neighbor_cache[index] = [v[j] for v in values]
            neighbors_until += len(indices)

    def encode(indices):
        images = torch.stack([read_image(i) for i in indices]).to(device)
        values = backbone.encode(images)
        for j, index in enumerate(indices):
            cache[index] = [v[j] for v in values]

    bank = None
    if use_case:
        image = (read_image(reference_index) if case_image is None else case_image)[None].to(device)
        probability = (read_probability(reference_index) if case_probability is None
                       else case_probability)[None].to(device).float()
        si = si_coordinates(1, image.shape[-2:], device)
        valid = torch.ones_like(si)
        if case_image is None:
            encode([reference_index])
            encoded = [v[None] for v in cache[reference_index]]
        else:
            # Keys only; the model multiplies the reference key content by zero.
            encoded = backbone.encode(image)
        bank = backbone.prepare_reference(image, probability, si, valid, encoded)
    outputs = []
    encoded_until = 0
    for start in range(0, count, micro):
        end = min(count, start + micro)
        while encoded_until < min(count, end + 1):
            stop = min(count, encoded_until + micro)
            missing = [i for i in range(encoded_until, stop) if i not in cache]
            if missing:
                encode(missing)
            encoded_until = stop
        triplets = []
        for level in range(5):
            if level < 2:
                centers = torch.stack([cache[i][level] for i in range(start, end)])
                value = centers[:, None].expand(-1, 3, -1, -1, -1)
            else:
                value = torch.stack([torch.stack([cache[min(count - 1, max(0, i + d))][level]
                                                  for d in (-1, 0, 1)]) for i in range(start, end)])
            triplets.append(backbone._pad(value))
        shape = triplets[0].shape[-2:]
        coords = si_coordinates(micro, shape, device)
        valid = torch.ones_like(coords)
        valid[end - start:] = 0
        local_bank = (None if bank is None else
                      backbone.select_bank(bank, torch.zeros(micro, device=device, dtype=torch.long)))
        neighbor_bank = None
        if use_neighbors:
            encode_neighbors(min(count, end + 1))
            template = neighbor_cache[start]
            values = [value.new_zeros((micro, 2, *value.shape)) for value in template]
            support = valid.new_zeros((micro, 2, *shape))
            for row, i in enumerate(range(start, end)):
                for slot, j in enumerate((i - 1, i + 1)):
                    if 0 <= j < count:
                        for level, value in enumerate(neighbor_cache[j]):
                            values[level][row, slot] = value
                        support[row, slot] = 1
            neighbor_bank = backbone.neighbor_bank(values, coords, support)
        features = backbone.decode_reference(triplets, local_bank, coords, valid, neighbor_bank=neighbor_bank)
        logits = backbone.project(features)[:end - start]
        if not torch.isfinite(logits).all():
            raise FloatingPointError("Nonfinite reference inference")
        outputs.append(logits)
        cache = {i: v for i, v in cache.items() if i >= end - 1 or (bank is not None and i == reference_index)}
        neighbor_cache = {i: v for i, v in neighbor_cache.items() if i >= end - 1}
    return torch.cat(outputs)


def to_native(labels224, shape_wh, device):
    """Exactly the evaluation step: nearest resize of 224 labels, transpose to PNG layout."""
    value = torch.as_tensor(labels224, device=device).float()[None, None]
    return F.interpolate(value, size=shape_wh, mode="nearest")[0, 0].cpu().numpy().astype(np.uint8).T.copy()


def predictions(logits_or_probs, cd):
    """[n,20,224,224] -> (224 labels (n, AP, SI) uint8 numpy, native PNG-layout slices)."""
    labels = logits_or_probs.argmax(1)
    native = [to_native(labels[i], cd.shape_wh[i], labels.device) for i in range(cd.n)]
    return labels.cpu().numpy().astype(np.uint8), native


def labels_to_native(labels224, cd, device="cpu"):
    return [to_native(labels224[i], cd.shape_wh[i], device) for i in range(cd.n)]


def one_hot(labels224):
    return F.one_hot(torch.as_tensor(labels224).long(), 20).permute(2, 0, 1).float()


def shift_levels(probabilities, step):
    """Move every vertebra/disc probability `step` levels up (clamped at the ends)."""
    out = probabilities.clone()
    for classes in (VERTEBRA, DISC):
        index = list(classes)
        block = probabilities[index]
        moved = torch.zeros_like(block)
        for k in range(len(index)):
            moved[min(len(index) - 1, max(0, k + step))] += block[k]
        out[index] = moved
    return out


def shift_labels(labels, step):
    out = labels.copy()
    for classes in (VERTEBRA, DISC):
        lo, hi = classes[0], classes[-1]
        mask = (labels >= lo) & (labels <= hi)
        out[mask] = np.clip(labels[mask].astype(np.int64) + step, lo, hi)
    return out


def level_blind(probabilities):
    """Keep P(tissue) per pixel; spread each tissue's mass evenly over its 9 levels."""
    out = probabilities.clone()
    for classes in (VERTEBRA, DISC):
        index = list(classes)
        out[index] = probabilities[index].sum(0, keepdim=True) / len(index)
    return out


def level_reversed(probabilities):
    """Same confident maps, level order reversed within each tissue (L5<->T9, L5/S1<->T9/T10)."""
    out = probabilities.clone()
    for classes in (VERTEBRA, DISC):
        index = list(classes)
        out[index] = probabilities[index[::-1]]
    return out


# ------------------------------------------------------------------------- scoring

def score(native, cd, keep_row=False):
    prediction = reconstruct(native, cd.record["slice_axis"], cd.record["undo_vertical_flip"],
                             cd.record["array_shape_zyx"])
    classes = volume_metrics(prediction, cd.target, cd.spacing_zyx, surfaces=False)
    anatomy = anatomical_diagnostics(prediction, cd.target)
    row = {"case": cd.case, "classes": classes, "anatomy": anatomy}
    case = aggregate_cases([row])["per_case"][0]
    numbering = numbering_metrics(anatomy["confusion_gt_rows_pred_columns"])
    discs = [r["dice"] for r in classes if r["class_id"] in DISC and r["dice"] is not None]
    out = {"case": cd.case, "dice": 100 * case["dice"], "union": 100 * case["dice_union_present"],
           "disc": 100 * float(np.mean(discs)) if discs else None,
           "cond_wrong": numbering["conditional_wrong_level_percent"],
           "wrong": numbering["wrong"], "tissue_correct": numbering["tissue_correct"]}
    out["catastrophic"] = bool((out["cond_wrong"] or 0) > CATASTROPHIC_PERCENT)
    if keep_row:
        out["_row"] = row
    return out


def slice_confusion(pred, gt):
    return np.bincount(gt.astype(np.int64).ravel() * 20 + pred.astype(np.int64).ravel(),
                       minlength=400).reshape(20, 20)


def plane_scores(pred, gt):
    """2D Dice (GT-present foreground classes) and conditional wrong-level % on one slice."""
    cm = slice_confusion(pred, gt)
    dices = []
    for c in range(1, 20):
        g, p = cm[c].sum(), cm[:, c].sum()
        if g:
            dices.append(2 * cm[c, c] / (g + p))
    numbering = numbering_metrics(cm)
    present_gt = {c for c in (*VERTEBRA, *DISC) if cm[c].sum() > 0}
    present_pred = {c for c in (*VERTEBRA, *DISC) if cm[:, c].sum() > 0}
    return dict(dice=100 * float(np.mean(dices)) if dices else None,
                cond_wrong=numbering["conditional_wrong_level_percent"],
                missing_levels=sorted(present_gt - present_pred), extra_levels=sorted(present_pred - present_gt))


def bootstrap(values, draws=10000, seed=0):
    values = np.asarray([v for v in values if v is not None], dtype=np.float64)
    if not len(values):
        return (float("nan"),) * 3
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, len(values), size=(draws, len(values)))].mean(1)
    return float(values.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def paired(per_run, variant, base, metric, exclude=()):
    """Case-level difference, averaged over runs within each case, then case bootstrap."""
    per_case = defaultdict(list)
    for rows in per_run.values():
        for case, values in rows.items():
            if case in exclude or variant not in values or base not in values:
                continue
            a, b = values[variant].get(metric), values[base].get(metric)
            if a is not None and b is not None:
                per_case[case].append(a - b)
    return bootstrap([np.mean(v) for v in per_case.values()])


def fmt(value, digits=2, signed=False):
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return "—"
    return f"{value:+.{digits}f}" if signed else f"{value:.{digits}f}"


def ci(triple, digits=3):
    return f"{fmt(triple[0], digits, True)} [{fmt(triple[1], digits, True)}, {fmt(triple[2], digits, True)}]"


def mean_of(rows, metric):
    values = [r[metric] for r in rows if r.get(metric) is not None]
    return float(np.mean(values)) if values else None


# --------------------------------------------------------------- ruler (rows = SI)
#
# SPIDER labels whole vertebrae, posterior arch included. In a sagittal slice the
# spinous process / lamina of level k lies behind the canal at the SI rows of
# level k-1 and is a separate 2D component, so SI rows identify the level only in
# the anterior column (vertebral bodies and discs). The ruler is therefore built
# from, and votes with, anterior pixels only; posterior pixels of a class follow
# the nearest anterior part of the same class.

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
    centre, _ = _fill_nearest(centre, count > 0)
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
    """No-anchor control: per SI row, the majority level of each tissue over the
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


def _row_distance(entries, rows):
    """Rows outside an entry's SI interval; overlapping intervals (tilted bodies) tie-break
    by the distance to the entry's centroid."""
    return np.stack([np.maximum(0, np.maximum(e["lo"] - rows, rows - e["hi"])) + 1e-3 * np.abs(rows - e["centroid"])
                     for e in entries])


def rectify(labels, ruler, scale=1.0):
    """Renumber predicted vertebrae/discs by the ruler (rows = SI); tissue masks never change.

    For each predicted class, every anterior-column component votes: its pixels
    take the ruler level of their tissue whose SI interval is nearest to their row,
    and the component takes the majority. A component smaller than min_pixels, or
    with less than RECTIFY_COVERAGE of its pixels within RECTIFY_MARGIN rows of the
    ruler, keeps the class. Each remaining component of the class (posterior arch)
    follows the anterior component of the same class nearest to most of its
    pixels; a class without anterior pixels keeps its label.
    """
    out = labels.copy()
    rows = np.arange(labels.shape[0])
    front = np.ones(labels.shape, dtype=bool) if ruler["anterior"] is None else ruler["anterior"]
    for tissue, classes in TISSUES:
        own = [e for e in ruler["entries"] if e["tissue"] == tissue]
        if not own:
            continue
        distance = _row_distance(own, rows)
        nearest = np.array([e["cls"] for e in own])[distance.argmin(0)]
        covered = np.floor(distance.min(0)) <= RECTIFY_MARGIN * scale
        for c in classes:
            mask = labels == c
            if not mask.any():
                continue
            units, n = ndi.label(mask & front, structure=EIGHT)
            if n == 0:
                continue
            new = np.full(n + 1, c, dtype=labels.dtype)
            for k, box in enumerate(ndi.find_objects(units), 1):
                r = np.nonzero(units[box] == k)[0] + box[0].start
                ok = covered[r]
                if len(r) >= min_pixels(scale) and ok.mean() >= RECTIFY_COVERAGE:
                    new[k] = np.bincount(nearest[r][ok], minlength=20).argmax()
            if n == 1:
                out[mask] = new[1]
                continue
            # Each remaining component (posterior arch) follows the anterior component
            # nearest to the majority of its pixels.
            _, (ir, ic) = ndi.distance_transform_edt(units == 0, return_indices=True)
            owner = units[ir, ic]
            out[units > 0] = new[units[units > 0]]
            rest, _ = ndi.label(mask & (units == 0), structure=EIGHT)
            for k, box in enumerate(ndi.find_objects(rest), 1):
                inside = rest[box] == k
                out[box][inside] = new[np.bincount(owner[box][inside], minlength=n + 1).argmax()]
    return out


def ruler_weights(entries, n_rows, sigma):
    """p_ruler(level | row, tissue) as per-class row weights (20, rows); 1 where uncovered."""
    weights = np.ones((20, n_rows))
    rows = np.arange(n_rows)
    for tissue, classes in TISSUES:
        own = [e for e in entries if e["tissue"] == tissue]
        if not own:
            continue
        w = np.zeros((len(classes), n_rows))
        for e in own:
            d = np.maximum(0, np.maximum(e["lo"] - rows, rows - e["hi"]))
            w[classes.index(e["cls"])] = np.maximum(w[classes.index(e["cls"])], np.exp(-d ** 2 / (2 * sigma ** 2)))
        total = w.sum(0)
        covered = w.max(0) >= 1e-3
        w = np.where(covered, w / np.maximum(total, 1e-12), 1.0)
        weights[list(classes)] = w
    return weights


def soft_rectify(probabilities, ruler, sigma, lam=SOFT_LAMBDA):
    """B1: q = P(tissue) * p(level | tissue) * p_ruler^lam on the anterior column,
    tissue mass kept, posterior pixels unchanged. (20, rows=SI, cols)."""
    weights = ruler_weights(ruler["entries"], probabilities.shape[1], sigma) ** lam
    w = np.broadcast_to(weights[:, :, None], probabilities.shape)
    if ruler["anterior"] is not None:
        w = np.where(ruler["anterior"][None], w, 1.0)
    q = probabilities * w
    for _, classes in TISSUES:
        index = list(classes)
        mass = probabilities[index].sum(0)
        q[index] = q[index] / np.maximum(q[index].sum(0), 1e-12) * mass
    return q


def pseudo_quality(probabilities, gt, confidence, background_confidence):
    """Counts on the masked_pseudo_loss selection of one slice (any common layout)."""
    certainty, pseudo = probabilities.max(0), probabilities.argmax(0)
    selected = np.where(pseudo != 0, certainty >= confidence, certainty >= background_confidence)
    family = np.array([0] + [1] * 9 + [2] + [3] * 9)
    numbered = selected & np.isin(gt, (*VERTEBRA, *DISC)) & (family[gt] == family[pseudo])
    return np.array([selected.size, selected.sum(), (selected & (pseudo == gt)).sum(),
                     numbered.sum(), (numbered & (pseudo != gt)).sum()], dtype=np.int64)


# ------------------------------------------------------------------------------ Z0

def _fill_nearest(values, present):
    """Replace entries without support by the nearest supported entry (index distance)."""
    index = np.nonzero(present)[0]
    if not len(index):
        return values, False
    positions = np.arange(len(values))
    k = np.clip(np.searchsorted(index, positions), 1, len(index) - 1) if len(index) > 1 else np.zeros_like(positions)
    if len(index) > 1:
        left, right = index[k - 1], index[k]
        k = np.where(np.abs(positions - left) <= np.abs(right - positions), left, right)
    else:
        k = np.full_like(positions, index[0])
    return values[k], True


def _majority(labels, mask, groups, n_groups):
    counts = np.zeros((n_groups, 20), dtype=np.int64)
    np.add.at(counts, (groups[mask], labels[mask]), 1)
    return counts.argmax(1), counts.sum(1) > 0, counts


def _centreline(labels, spacing):
    points = []
    for c in (*VERTEBRA, *DISC):
        r, col = np.nonzero(labels == c)
        if len(r):
            points.append((r.mean() * spacing[0], col.mean() * spacing[1]))
    points.sort()
    return np.array(points) if len(points) >= 2 else None


def _arclength(points_mm, line):
    """Signed arclength of the projection on a polyline; the ends extend linearly."""
    a, b = line[:-1], line[1:]
    seg = b - a
    length = np.linalg.norm(seg, axis=1)
    start = np.concatenate(([0.0], np.cumsum(length)[:-1]))
    rel = points_mm[:, None, :] - a[None]
    t = (rel * seg[None]).sum(-1) / np.maximum(length ** 2, 1e-12)[None]
    lower = np.full(len(seg), 0.0)
    upper = np.full(len(seg), 1.0)
    lower[0], upper[-1] = -np.inf, np.inf
    t = np.clip(t, lower[None], upper[None])
    foot = a[None] + t[..., None] * seg[None]
    distance = np.linalg.norm(points_mm[:, None, :] - foot, axis=-1)
    k = distance.argmin(1)
    return start[k] + t[np.arange(len(points_mm)), k] * length[k]


def transfer_methods(anchor, cd):
    """Per tissue, functions mapping (rows, cols) of target pixels to transferred levels."""
    rows_n, cols_n = anchor.shape
    spacing = cd.inplane_mm
    grid_rows = np.arange(rows_n)
    bins = np.minimum((grid_rows * 28) // rows_n, 27)
    line = _centreline(anchor, spacing)
    out = {}
    for tissue, classes in TISSUES:
        mask = np.isin(anchor, classes)
        if not mask.any():
            out[tissue] = None
            continue
        row_index = np.broadcast_to(grid_rows[:, None], anchor.shape)
        row_major, row_ok, row_counts = _majority(anchor, mask, row_index, rows_n)
        row_major, _ = _fill_nearest(row_major, row_ok)
        bin_major, bin_ok, _ = _majority(anchor, mask, np.broadcast_to(bins[:, None], anchor.shape), 28)
        bin_major, _ = _fill_nearest(bin_major, bin_ok)
        _, nearest = ndi.distance_transform_edt(~mask, sampling=spacing, return_indices=True)
        nearest_label = anchor[nearest[0], nearest[1]]
        ambiguous_rows = (row_counts[:, list(classes)] > 0).sum(1) >= 2
        methods = {"T1": lambda r, c, m=row_major: m[r],
                   "T1s8": lambda r, c, m=bin_major: m[bins[r]],
                   "T2": lambda r, c, m=nearest_label: m[r, c]}
        if line is not None:
            ar, ac = np.nonzero(mask)
            s_anchor = _arclength(np.stack((ar * spacing[0], ac * spacing[1]), 1), line)
            order = np.argsort(s_anchor)
            s_sorted, s_labels = s_anchor[order], anchor[ar, ac][order]

            def along(r, c, s_sorted=s_sorted, s_labels=s_labels):
                s = _arclength(np.stack((r * spacing[0], c * spacing[1]), 1).astype(np.float64), line)
                k = np.clip(np.searchsorted(s_sorted, s), 1, len(s_sorted) - 1) if len(s_sorted) > 1 \
                    else np.zeros(len(s), dtype=np.int64)
                if len(s_sorted) > 1:
                    k = np.where(np.abs(s - s_sorted[k - 1]) <= np.abs(s_sorted[k] - s), k - 1, k)
                return s_labels[k]
            methods["T3"] = along
        else:
            methods["T3"] = methods["T2"]
        out[tissue] = dict(methods=methods, levels=set(np.unique(anchor[mask]).tolist()),
                           ambiguous_rows=ambiguous_rows, tissue_rows=row_ok)
    return out


METHODS = ("T1", "T1s8", "T2", "T3")


def run_z0(runs, out):
    first = runs[0]
    anchors = {"GT": lambda cd: cd.r_gt, "middle": lambda cd: cd.middle}
    for run in runs:
        anchors[f"A({run.label})"] = (lambda cd, run=run: run.anchor(cd.case))
    # counts[anchor][method][tissue][bin or class] = [correct, total]
    counts = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: np.zeros(2, np.int64)))))
    extra = defaultdict(lambda: defaultdict(lambda: np.zeros(4, np.int64)))   # unreachable, total, ambiguous px, ambiguous rows/rows
    per_case = []
    for case, cd in sorted(first.cases.items()):
        for kind, pick in anchors.items():
            r = pick(cd)
            transfer = transfer_methods(cd.png[r], cd)
            front = anterior_mask(cd.png[r])
            case_counts = defaultdict(lambda: np.zeros(2, np.int64))
            for i in range(cd.n):
                if i == r:
                    continue
                gt = cd.png[i]
                bucket = distance_bin(abs(i - r) * cd.slice_mm)
                for tissue, classes in TISSUES:
                    rr, cc = np.nonzero(np.isin(gt, classes))
                    if not len(rr):
                        continue
                    truth = gt[rr, cc]
                    info = transfer[tissue]
                    extra[kind][tissue] += [0, len(rr), 0, 0]
                    if info is None:
                        extra[kind][tissue][0] += len(rr)
                        for method in METHODS:
                            counts[kind][method][tissue][bucket] += [0, len(rr)]
                            counts[kind][method][tissue]["all"] += [0, len(rr)]
                            case_counts[method] += [0, len(rr)]
                        continue
                    extra[kind][tissue][0] += int((~np.isin(truth, list(info["levels"]))).sum())
                    extra[kind][tissue][2] += int(info["ambiguous_rows"][rr].sum())
                    for method in METHODS:
                        good = info["methods"][method](rr, cc) == truth
                        for key in (bucket, "all"):
                            counts[kind][method][tissue][key] += [good.sum(), len(good)]
                        for c in (1, 11):
                            sel = truth == c
                            if sel.any():
                                counts[kind][method][tissue][f"class{c}"] += [good[sel].sum(), sel.sum()]
                        if tissue == "vertebra" and front is not None:
                            anterior = front[rr, cc]
                            for part, sel in (("anterior", anterior), ("posterior", ~anterior)):
                                counts[kind][method][tissue][part] += [good[sel].sum(), sel.sum()]
                        case_counts[method] += [good.sum(), len(good)]
            for tissue, _ in TISSUES:
                info = transfer[tissue]
                if info is not None:
                    extra[kind][tissue][3] += int(info["ambiguous_rows"].sum())
            per_case.append({"anchor": kind, "case": case, "anchor_index": r, "slices": cd.n,
                             **{m: 100 * case_counts[m][0] / case_counts[m][1] if case_counts[m][1] else None
                                for m in METHODS}})
    acc = lambda v: 100 * v[0] / v[1] if v[1] else None
    results = {"per_case": per_case, "accuracy": {}}
    lines = ["## Z0 几何上限（只读 valid 标签）", "",
             "完美锚定片把编号传给其他片的准确率（%，目标片 GT 椎体/椎间盘像素）。T1 = 同一 SI 行多数票（行内无该组织时取最近行），"
             "T1s8 = 224 网格 stride-8 行带，T2 = 平面内最近同组织像素（物理间距），T3 = 投影到椎体/椎间盘质心连线的弧长后取最近。"
             "椎体再按锚片椎管中线分为前柱（椎体，椎间盘一侧）与后部附件（棘突、椎板等）。"
             "锚 GT = GT 椎管最大片（部署规则用在 GT 上），middle = 索引中点，A(运行) = 该运行冻结 A 缓存的选片。"
             "注意：T2/T3 只能修正平面内形状差异，片间整体 SI 平移（侧弯、斜切）任何一种传递方式都修不了。", ""]
    for kind in anchors:
        lines += [f"### 锚 = {kind}", "",
                  "| 组织 | 分层 | " + " | ".join(METHODS) + " | T2−T1 | T3−T1 |", "|---|---|" + "---:|" * (len(METHODS) + 2)]
        results["accuracy"][kind] = {}
        for tissue, _ in TISSUES:
            keys = ["all", *BINS, "class1" if tissue == "vertebra" else "class11"]
            if tissue == "vertebra":
                keys += ["anterior", "posterior"]
            for key in keys:
                values = {m: acc(counts[kind][m][tissue][key]) for m in METHODS}
                results["accuracy"][kind].setdefault(tissue, {})[key] = values
                if all(v is None for v in values.values()):
                    continue
                d2 = None if values["T2"] is None or values["T1"] is None else values["T2"] - values["T1"]
                d3 = None if values["T3"] is None or values["T1"] is None else values["T3"] - values["T1"]
                label = {"class1": "L5 椎体", "class11": "L5/S1 椎间盘", "anterior": "前柱（椎体）",
                         "posterior": "后部附件"}.get(key, key)
                lines.append(f"| {tissue} | {label} | " + " | ".join(fmt(values[m]) for m in METHODS)
                             + f" | {fmt(d2, 2, True)} | {fmt(d3, 2, True)} |")
            e = extra[kind][tissue]
            lines.append(f"| {tissue} | 锚缺该节（上限损失）% | {fmt(acc([e[0], e[1]]))} | | | | | |")
        lines.append("")
    gt_all = results["accuracy"]["GT"]
    verdict = []
    for tissue, _ in TISSUES:
        for key in ("all", "class1" if tissue == "vertebra" else "class11"):
            v = gt_all.get(tissue, {}).get(key, {})
            if v and v.get("T1") is not None:
                gain = max(x for x in (v.get("T2"), v.get("T3")) if x is not None) - v["T1"]
                verdict.append((tissue, key, gain))
    lines += ["**判定（锚 = GT）**：T2 或 T3 比 T1 高 ≥ 2pp（整体或 L5/S1）才值得做二维/沿脊柱坐标（P3）。",
              "", "| 组织 | 分层 | max(T2,T3) − T1 (pp) | ≥ 2pp |", "|---|---|---:|---|"]
    for tissue, key, gain in verdict:
        lines.append(f"| {tissue} | {key} | {gain:+.2f} | {'是' if gain >= 2 else '否'} |")
    lines.append("")
    _write(out / "z0", results, lines, per_case, ["anchor", "case", "anchor_index", "slices", *METHODS])
    return lines


# ------------------------------------------------------------------------------ Z1

def run_z1(runs, out):
    lines = ["## Z1 选片审计（冻结 A 缓存 + valid 标签）", "",
             "r_A = A 选片，r_GT = GT 椎管最大片，Δ = |r_A − r_GT|。A@r_A = A 在自己锚片上的 2D Dice / 条件错号率；"
             "缺节 = GT 有、A 没有的编号类。无标签信号：fit 改动 = 标尺拟合需要改类的前柱像素比例（锚片无椎管则直接报警），跳节/丢弃 = 拟合跳过的节数/多出的连通域，"
             "偏中 = |r_A − 中点| / 片数，节数差 = 锚片节数与候选片中位节数之差。", ""]
    results, rows_csv = {}, []
    for run in runs:
        rows = []
        for case, cd in sorted(run.cases.items()):
            r = run.anchor(case)
            candidates = run.cache.candidates[case]
            a_labels = run.a_labels(case)
            a_native = labels_to_native(a_labels, cd)
            at_a, at_gt = plane_scores(a_native[r], cd.png[r]), plane_scores(a_native[cd.r_gt], cd.png[cd.r_gt])
            _, fit = fit_ruler(a_labels[r].T, run.scale)
            counts = [len({c for c in (*VERTEBRA, *DISC) if (a_labels[i] == c).sum() >= min_pixels(run.scale)})
                      for i in range(cd.n)]
            canal_rank = sorted(range(cd.n), key=lambda i: -cd.gt_canal[i]).index(r) + 1
            row = {"run": run.label, "case": case, "slices": cd.n, "r_A": r, "r_GT": cd.r_gt, "middle": cd.middle,
                   "delta_slices": abs(r - cd.r_gt), "delta_mm": abs(r - cd.r_gt) * cd.slice_mm,
                   "candidates": len(candidates), "r_A_gt_canal_rank": canal_rank,
                   "gt_canal_ratio": cd.gt_canal[r] / max(cd.gt_canal) if max(cd.gt_canal) else None,
                   "A_dice_at_rA": at_a["dice"], "A_cond_wrong_at_rA": at_a["cond_wrong"],
                   "A_missing_at_rA": at_a["missing_levels"], "A_extra_at_rA": at_a["extra_levels"],
                   "A_dice_at_rGT": at_gt["dice"], "A_cond_wrong_at_rGT": at_gt["cond_wrong"],
                   "fit_changed": fit["changed_fraction"], "fit_skipped": fit["skipped_levels"],
                   "fit_dropped": fit["dropped_components"], "offcenter": abs(r - cd.middle) / cd.n,
                   "level_count_gap": counts[r] - float(np.median([counts[i] for i in candidates]))}
            row["bad_anchor"] = bool(row["delta_slices"] > 1 or (row["A_cond_wrong_at_rA"] or 0) > 1
                                     or len(row["A_missing_at_rA"]) >= 2)
            row["anchor_canal"] = fit["canal_found"]
            row["flag"] = bool(not fit["canal_found"] or (row["fit_changed"] or 0) > 0.05 or row["fit_skipped"] > 0
                               or row["fit_dropped"] > 0
                               or row["offcenter"] > 0.25 or abs(row["level_count_gap"]) >= 2)
            rows.append(row)
        results[run.label] = rows
        rows_csv += rows
        bad = [r for r in rows if r["bad_anchor"]]
        flagged = [r for r in rows if r["flag"]]
        hit = [r for r in bad if r["flag"]]
        lines += [f"### {run.label}", "",
                  f"Δ ≤ 1 片的病例 {sum(r['delta_slices'] <= 1 for r in rows)}/{len(rows)}；坏锚（Δ>1、或锚片条件错号 >1%、或缺 ≥2 节）"
                  f" {len(bad)} 例：{', '.join(r['case'] for r in bad) or '无'}；无标签信号报警 {len(flagged)} 例，"
                  f"其中命中坏锚 {len(hit)}/{len(bad)}。", "",
                  "| 病例 | 片数 | r_A | r_GT | 中点 | Δ mm | 候选 | A@r_A Dice | A@r_A 错号% | 缺节 | A@r_GT 错号% | fit 改动 | 跳节/丢弃 | 偏中 | 节数差 | 坏锚 | 报警 |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---|---:|---:|---|---|"]
        for r in rows:
            lines.append(f"| {r['case']} | {r['slices']} | {r['r_A']} | {r['r_GT']} | {r['middle']} | {r['delta_mm']:.1f} | "
                         f"{r['candidates']} | {fmt(r['A_dice_at_rA'])} | {fmt(r['A_cond_wrong_at_rA'])} | "
                         f"{','.join(map(str, r['A_missing_at_rA'])) or '—'} | {fmt(r['A_cond_wrong_at_rGT'])} | "
                         f"{fmt(r['fit_changed'], 3)} | {r['fit_skipped']}/{r['fit_dropped']} | {r['offcenter']:.2f} | "
                         f"{r['level_count_gap']:+.1f} | {'是' if r['bad_anchor'] else ''} | {'是' if r['flag'] else ''} |")
        lines.append("")
    lines += ["**判定**：各种子 Δ ≤ 1 片的病例 ≥ 19/21，且锚片条件错号 < 1%（126/170 除外），则选片不是问题，P2 降级。"
              "无标签信号若能命中坏锚而很少误报，可作为 B1 的可靠性门。", ""]
    _write(out / "z1", results, lines, rows_csv, list(rows_csv[0].keys()) if rows_csv else [])
    return lines


# ------------------------------------------------------------------------------ Z2

def run_z2(runs, out, sensitive):
    per_run, catastrophes, ranks, extra = {}, defaultdict(lambda: defaultdict(int)), defaultdict(list), {}
    for run in runs:
        rows = {}
        for case, cd in sorted(run.cases.items()):
            r = run.anchor(case)
            order = run.canal_order(case)
            ensembles = {"E_top3": order[:3], "E_top5": order[:5], "E_all": list(run.cache.candidates[case])}
            sweep = sorted(set(run.cache.candidates[case]) | {r, cd.r_gt, cd.middle} | set(order[:5]))
            sums = {k: None for k in ensembles}
            scores = {}
            for a in sweep:
                logits = run.logits(case, a)
                if a == r:
                    _, native = run.baseline(case)
                else:
                    _, native = predictions(logits, cd)
                scores[a] = score(native, cd)
                probs = logits.float().softmax(1)
                for key, members in ensembles.items():
                    if a in members:
                        sums[key] = probs if sums[key] is None else sums[key] + probs
                del logits, probs
            values = {"base": scores[r], "GT_slice": scores[cd.r_gt], "middle": scores[cd.middle]}
            best = max(sweep, key=lambda a: scores[a]["dice"])
            worst = min(sweep, key=lambda a: scores[a]["dice"])
            values["oracle_best"], values["worst"] = scores[best], scores[worst]
            for key, total in sums.items():
                values[key] = score(predictions(total, cd)[1], cd)
            dices = sorted((scores[a]["dice"] for a in sweep), reverse=True)
            ranks[run.label].append(dices.index(scores[r]["dice"]) + 1)
            extra[(run.label, case)] = {"sweep": {int(a): scores[a] for a in sweep}, "r_A": r, "r_GT": cd.r_gt,
                                        "middle": cd.middle, "best": int(best), "spread": dices[0] - dices[-1],
                                        "anchors": len(sweep)}
            for key, value in values.items():
                catastrophes[run.label][key] += int(value["catastrophic"])
            rows[case] = values
            print(f"  z2 {run.label} {case}: {len(sweep)} anchors", flush=True)
        per_run[run.label] = rows
    variants = ("base", "GT_slice", "middle", "E_top3", "E_top5", "E_all", "oracle_best", "worst")
    lines = ["## Z2 换锚与多锚集成（推理，零训练）", "",
             "base = 部署规则（A 椎管最大片）。oracle_best / worst = 每例在全部扫描锚中 Dice 最高/最低的一张（只作上限/下限，不可部署）。"
             "E_top3/E_top5 = A 椎管面积前 3/5 张作锚的 softmax 平均，E_all = 全部训练候选片。", "",
             "| 运行 | " + " | ".join(variants) + " | base 排名中位数 |", "|---|" + "---:|" * (len(variants) + 1)]
    for label, rows in per_run.items():
        means = [mean_of([rows[c][v] for c in rows], "dice") for v in variants]
        lines.append(f"| {label} | " + " | ".join(fmt(m, 3) for m in means) + f" | {np.median(ranks[label]):.0f} |")
    lines += ["", "严重错号（条件错号率 >5%）例数：", "", "| 运行 | " + " | ".join(variants) + " |",
              "|---|" + "---:|" * len(variants)]
    for label in per_run:
        lines.append(f"| {label} | " + " | ".join(str(catastrophes[label][v]) for v in variants) + " |")
    lines += _paired_table(per_run, variants[1:6], "base", sensitive)
    spread = sorted(((v["spread"], k) for k, v in extra.items()), reverse=True)[:8]
    lines += ["", "换锚影响最大的病例（各锚 Dice 的极差）：", "", "| 运行 | 病例 | 极差 pp | r_A | 最好锚 | r_GT | 锚数 |",
              "|---|---|---:|---:|---:|---:|---:|"]
    for value, (label, case) in spread:
        e = extra[(label, case)]
        lines.append(f"| {label} | {case} | {value:.2f} | {e['r_A']} | {e['best']} | {e['r_GT']} | {e['anchors']} |")
    lines += ["", "**判定**：新规则（E_top3/E_top5/E_all/GT_slice）在 3/3 种子为正，且去掉敏感病例后区间不含 0，才替换现规则；"
              "否则只作为 126 类病例的鲁棒性证据。", ""]
    results = {"per_run": per_run, "sweeps": {f"{k[0]}|{k[1]}": v for k, v in extra.items()},
               "catastrophic": catastrophes}
    _write(out / "z2", results, lines, _flat(per_run), ["run", "case", "variant", "dice", "union", "disc", "cond_wrong", "catastrophic"])
    return lines


def _paired_table(per_run, variants, base, sensitive):
    lines = ["", f"相对 {base} 的配对差（先在病例内平均各运行，再按病例 bootstrap 10000 次）：", "",
             "| 变体 | 主 Dice Δpp 全部病例 | 去掉 " + ",".join(sensitive) + " | union Δpp | 逐运行 Dice Δ |",
             "|---|---|---|---|---|"]
    for v in variants:
        per = " / ".join(fmt(mean_of([rows[c][v] for c in rows], "dice") - mean_of([rows[c][base] for c in rows], "dice"), 2, True)
                         for rows in per_run.values())
        lines.append(f"| {v} | {ci(paired(per_run, v, base, 'dice'))} | {ci(paired(per_run, v, base, 'dice', sensitive))} | "
                     f"{ci(paired(per_run, v, base, 'union'))} | {per} |")
    return lines


def _flat(per_run):
    rows = []
    for label, cases in per_run.items():
        for case, values in cases.items():
            for variant, value in values.items():
                rows.append({"run": label, "case": case, "variant": variant,
                             **{k: value.get(k) for k in ("dice", "union", "disc", "cond_wrong", "catastrophic")}})
    return rows


# ------------------------------------------------------------------------------ Z3

def run_z3(runs, out, sensitive):
    per_run, follow = {}, {}
    for run in runs:
        rows, follows = {}, defaultdict(lambda: np.zeros(3, np.int64))
        names = sorted(run.cases)
        for position, case in enumerate(names):
            cd = run.cases[case]
            r = run.anchor(case)
            labels224, base_native = run.baseline(case)
            values = {"base": score(base_native, cd)}
            a_r = run.a_probs(case, r)
            other = run.cases[names[(position + 1) % len(names)]]
            r_other = run.anchor(other.case)
            variants = {
                "GT_at_rA": dict(case_probability=one_hot(cd.gt224[r])),
                "GT_slice_GT_labels": dict(case_image=run.image(case, cd.r_gt), case_probability=one_hot(cd.gt224[cd.r_gt])),
                "A_at_GT_slice": dict(case_image=run.image(case, cd.r_gt), case_probability=run.a_probs(case, cd.r_gt)),
                "shift_up": dict(case_probability=shift_levels(a_r, 1)),
                "shift_down": dict(case_probability=shift_levels(a_r, -1)),
                "uniform": dict(case_probability=torch.full_like(a_r, 1 / 20)),
                "level_blind": dict(case_probability=level_blind(a_r)),
                "level_reversed": dict(case_probability=level_reversed(a_r)),
                "other_case": dict(case_image=run.image(other.case, r_other),
                                   case_probability=run.a_probs(other.case, r_other)),
            }
            if len(names) < 2:
                variants.pop("other_case")
            for key, kwargs in variants.items():
                _, native = predictions(run.logits(case, r, **kwargs), cd)
                values[key] = score(native, cd)
                if key in ("shift_up", "shift_down"):
                    step = 1 if key == "shift_up" else -1
                    for b, s in zip(base_native, native):
                        numbered = np.isin(b, (*VERTEBRA, *DISC))
                        expected = shift_labels(b, step)
                        movable = numbered & (expected != b)
                        follows[key] += [movable.sum(), (movable & (s == expected)).sum(), (movable & (s == b)).sum()]
            rows[case] = values
            print(f"  z3 {run.label} {case}", flush=True)
        per_run[run.label] = rows
        follow[run.label] = {k: dict(pixels=int(v[0]), follow_percent=100 * v[1] / v[0] if v[0] else None,
                                     unchanged_percent=100 * v[2] / v[0] if v[0] else None)
                             for k, v in follows.items()}
    variants = ("base", "GT_at_rA", "GT_slice_GT_labels", "A_at_GT_slice", "shift_up", "shift_down",
                "level_blind", "level_reversed", "uniform", "other_case")
    lines = ["## Z3 锚标签干预（推理，零训练）", "",
             "只替换病例参考分支的输入；目标三联片和 i±1 分支不变。GT_* 读 valid 标签，只作上限。shift = A 概率整体平移一节（端点截断）。"
             "level_blind = 每像素保留组织概率（椎体/椎管/椎间盘/背景），组织内 9 个节段均分（抹掉节段身份）；"
             "level_reversed = 组织内节段顺序反转（L5↔T9，L5/S1↔T9/T10），概率图仍然很确定。", "",
             "| 运行 | " + " | ".join(variants) + " |", "|---|" + "---:|" * len(variants)]
    for label, rows in per_run.items():
        lines.append(f"| {label} | " + " | ".join(fmt(mean_of([rows[c][v] for c in rows if v in rows[c]], "dice"), 3)
                                                  for v in variants) + " |")
    lines += ["", "严重错号例数：", "", "| 运行 | " + " | ".join(variants) + " |", "|---|" + "---:|" * len(variants)]
    for label, rows in per_run.items():
        lines.append(f"| {label} | " + " | ".join(str(sum(rows[c][v]["catastrophic"] for c in rows if v in rows[c]))
                                                  for v in variants) + " |")
    lines += _paired_table(per_run, variants[1:], "base", sensitive)
    lines += ["", "跟随率：基线预测为编号类且平移后会变的像素中，平移锚后预测恰好同向移动一节的比例 / 保持不变的比例。", "",
              "| 运行 | 上移 跟随% | 上移 不变% | 下移 跟随% | 下移 不变% |", "|---|---:|---:|---:|---:|"]
    for label, f in follow.items():
        up, down = f.get("shift_up", {}), f.get("shift_down", {})
        lines.append(f"| {label} | {fmt(up.get('follow_percent'))} | {fmt(up.get('unchanged_percent'))} | "
                     f"{fmt(down.get('follow_percent'))} | {fmt(down.get('unchanged_percent'))} |")
    sens = {label: {v: rows[c][v]["dice"] for c in sensitive if c in rows for v in ("base", "GT_at_rA", "GT_slice_GT_labels")
                    if v in rows[c]} for label, rows in per_run.items()}
    lines += ["", f"敏感病例（{', '.join(sensitive)}）的 Dice：", ""]
    for label in per_run:
        for c in sensitive:
            if c in per_run[label]:
                v = per_run[label][c]
                lines.append(f"- {label} {c}：base {fmt(v['base']['dice'])}，GT_at_rA {fmt(v['GT_at_rA']['dice'])}，"
                             f"GT_slice_GT_labels {fmt(v['GT_slice_GT_labels']['dice'])}")
    lines += ["", "**判定**：GT_slice_GT_labels 比 base 高 < 0.3pp 且救不回 126，则“把锚做准”（P5/P6）在此标注量下不做；"
              "平移跟随率 ≥ 50% 说明错锚会直接传播，B1 必须带可靠性门。"
              "level_blind 与 level_reversed 都与 base 相差 < 0.3pp、而 uniform 大跌，说明病例分支只用锚片的组织布局、不用节段编号；"
              "level_blind 大跌而 level_reversed 不跌，说明它要的是“确定的概率图”而不是正确的编号。", ""]
    results = {"per_run": per_run, "follow": follow, "sensitive": sens}
    _write(out / "z3", results, lines, _flat(per_run), ["run", "case", "variant", "dice", "union", "disc", "cond_wrong", "catastrophic"])
    return lines


# ------------------------------------------------------------------------------ Z4

def run_z4(runs, out, sensitive):
    per_run, fits, soft = {}, {}, {}
    for run in runs:
        rows = {}
        quality = defaultdict(lambda: np.zeros(5, np.int64))
        for case, cd in sorted(run.cases.items()):
            r = run.anchor(case)
            a_labels = run.a_labels(case)
            joint_labels, joint_native = run.baseline(case)
            rulers = {}
            rulers["R_A"], fit_a = fit_ruler(a_labels[r].T, run.scale)
            rulers["R_GT"], fit_gt = fit_ruler(cd.gt224[cd.r_gt].T, run.scale)
            rulers["R_vol"] = consensus_ruler([lab.T for lab in a_labels])
            fits[f"{run.label}|{case}"] = {"R_A": fit_a, "R_GT": fit_gt}
            values = {}
            for source, labels in (("A", np.stack(a_labels)), ("JOINT", joint_labels)):
                native = labels_to_native(labels, cd) if source == "A" else joint_native
                values[f"{source}_raw"] = score(native, cd)
                numbered = np.isin(labels, (*VERTEBRA, *DISC))
                for name, ruler in rulers.items():
                    fixed = np.stack([rectify(lab.T, ruler, run.scale).T for lab in labels])
                    values[f"{source}+{name}"] = score(labels_to_native(fixed, cd), cd)
                    values[f"{source}+{name}"]["changed"] = (100 * float((fixed != labels)[numbered].mean())
                                                             if numbered.any() else 0.0)
            for i in range(cd.n):
                p = run.a_probs(case, i).numpy().transpose(0, 2, 1)          # (20, rows=SI, cols=AP)
                gt = cd.gt224[i].T
                quality["raw"] += pseudo_quality(p, gt, run.cfg.confidence, run.cfg.background_confidence)
                for name in ("R_A", "R_GT"):
                    for sigma in SOFT_SIGMAS:
                        q = soft_rectify(p, rulers[name], sigma * run.scale)
                        quality[f"{name}_s{sigma:g}"] += pseudo_quality(q, gt, run.cfg.confidence,
                                                                        run.cfg.background_confidence)
            rows[case] = values
            print(f"  z4 {run.label} {case}", flush=True)
        per_run[run.label] = rows
        soft[run.label] = {k: dict(coverage=100 * v[1] / v[0], accuracy=100 * v[2] / v[1] if v[1] else None,
                                   cond_wrong=100 * v[4] / v[3] if v[3] else None) for k, v in quality.items()}
    variants = ("A_raw", "A+R_A", "A+R_GT", "A+R_vol", "JOINT_raw", "JOINT+R_A", "JOINT+R_GT", "JOINT+R_vol")
    lines = ["## Z4 编号标尺后处理（零训练）", "",
             "R_A = 从 A 锚片预测拟合的标尺（可部署），R_GT = 从 GT 锚片（GT 椎管最大片）拟合（上限），R_vol = 全卷多数票、不用锚（对照）。"
             "标尺只取前柱（椎管中线的椎间盘一侧：椎体与椎间盘），后部附件（棘突、椎板）不参与建尺和投票；"
             "每个预测类别的前柱连通域按标尺投票改号，同类的后部像素跟随最近的前柱连通域，组织掩膜不变。"
             "JOINT 列是所给检查点（参考臂）。", "",
             "| 运行 | " + " | ".join(variants) + " |", "|---|" + "---:|" * len(variants)]
    for label, rows in per_run.items():
        lines.append(f"| {label} | " + " | ".join(fmt(mean_of([rows[c][v] for c in rows], "dice"), 3) for v in variants) + " |")
    lines += ["", "严重错号例数：", "", "| 运行 | " + " | ".join(variants) + " |", "|---|" + "---:|" * len(variants)]
    for label, rows in per_run.items():
        lines.append(f"| {label} | " + " | ".join(str(sum(rows[c][v]["catastrophic"] for c in rows)) for v in variants) + " |")
    lines += ["", "改号比例（224 网格上被标尺改了类别的预测编号像素 %，病例均值）：", "",
              "| 运行 | " + " | ".join(v for v in variants if "+" in v) + " |", "|---|" + "---:|" * 6]
    for label, rows in per_run.items():
        lines.append(f"| {label} | " + " | ".join(fmt(mean_of([rows[c][v] for c in rows], "changed"), 3)
                                                  for v in variants if "+" in v) + " |")
    lines += _paired_table(per_run, ("A+R_A", "A+R_GT", "A+R_vol"), "A_raw", sensitive)
    lines += _paired_table(per_run, ("JOINT_raw",), "A+R_A", sensitive)
    lines += _paired_table(per_run, ("JOINT+R_A", "JOINT+R_vol"), "JOINT_raw", sensitive)
    typical = defaultdict(list)
    for label, rows in per_run.items():
        clean = [c for c in rows if not rows[c]["A_raw"]["catastrophic"] and (rows[c]["A_raw"]["cond_wrong"] or 0) <= 1]
        typical[label] = (len(clean), mean_of([rows[c]["A+R_A"] for c in clean], "dice"), mean_of([rows[c]["A_raw"] for c in clean], "dice"))
    lines += ["", "A 本身不错号（条件错号 ≤1%）的病例上，标尺是否伤害正常病例：", "", "| 运行 | 病例数 | A+R_A − A_raw (pp) |", "|---|---:|---:|"]
    for label, (n, fixed, raw) in typical.items():
        lines.append(f"| {label} | {n} | {fmt(None if fixed is None else fixed - raw, 3, True)} |")
    lines += ["", "B1 软校正预检：A 概率在 valid 上按训练的置信度门（前景 ≥ confidence，背景 ≥ background_confidence）"
              "选出的伪标签像素，校正前后的覆盖率、准确率、条件错号率（224 网格对 legacy-nearest GT）。", "",
              "| 运行 | 变体 | 覆盖 % | 准确 % | 条件错号 % |", "|---|---|---:|---:|---:|"]
    for label, table in soft.items():
        for key, v in table.items():
            lines.append(f"| {label} | {key} | {fmt(v['coverage'])} | {fmt(v['accuracy'], 3)} | {fmt(v['cond_wrong'], 3)} |")
    lines += ["", "**判定**：A+R_A 消除 A 的严重错号中 ≥ 4/5、与 JOINT_raw 的全例均值差 ≤ 0.2pp，则 P1 成为主线，JOINT 必须报告此对照；"
              "在正常病例上掉 > 0.2pp 说明硬重编号太粗，改用软版本。R_vol 与 R_A 接近说明“锚”本身不是关键，卷级一致性才是。", ""]
    results = {"per_run": per_run, "ruler_fit": fits, "soft_precheck": soft,
               "settings": dict(min_pixels=RULER_MIN_PIXELS, gap_penalty=RULER_GAP_PENALTY, margin=RECTIFY_MARGIN,
                                coverage=RECTIFY_COVERAGE, sigmas=SOFT_SIGMAS, lam=SOFT_LAMBDA)}
    _write(out / "z4", results, lines, _flat(per_run), ["run", "case", "variant", "dice", "union", "disc", "cond_wrong", "catastrophic"])
    return lines


# ------------------------------------------------------------------------------ Z5

def _z5_cases(per_case, anchors):
    """Per-case conditional wrong-level % per distance bin, and each case's share of wrong pixels."""
    info = {}
    for src, cases in per_case.items():
        wrong = {case: {b: numbering_metrics(cm)["wrong"] for b, cm in bins.items()} for case, bins in cases.items()}
        total = sum(sum(w.values()) for w in wrong.values())
        near = sum(w.get("0_5mm", 0) for w in wrong.values())
        rows = []
        for case, bins in cases.items():
            row = {"case": case, "anchor_index": anchors[case][0], "slices": anchors[case][1],
                   "share": 100 * sum(wrong[case].values()) / total if total else None,
                   "share_0_5mm": 100 * wrong[case].get("0_5mm", 0) / near if near else None}
            for b in ("anchor", *BINS):
                row[b] = numbering_metrics(bins[b])["conditional_wrong_level_percent"] if b in bins else None
            rows.append(row)
        rows.sort(key=lambda r: -(r["share"] or 0))
        macro = {b: mean_of(rows, b) for b in ("anchor", *BINS)}
        info[src] = ([r for r in rows if (r["share"] or 0) >= 1], macro)
    return info


def run_z5(runs, out):
    table, cases_table = {}, {}
    for run in runs:
        acc = {src: defaultdict(lambda: np.zeros((20, 20), np.int64)) for src in ("A", "JOINT")}
        back = {src: defaultdict(lambda: np.zeros((20, 20), np.int64)) for src in ("A", "JOINT")}
        per_case = {src: defaultdict(lambda: defaultdict(lambda: np.zeros((20, 20), np.int64))) for src in ("A", "JOINT")}
        anchors = {}
        for case, cd in sorted(run.cases.items()):
            r = run.anchor(case)
            a_native = labels_to_native(run.a_labels(case), cd)
            _, joint_native = run.baseline(case)
            front = anterior_mask(cd.png[r])         # canal line of the anchor's GT labels (diagnostic)
            anchors[case] = (r, cd.n)
            for i in range(cd.n):
                bucket = "anchor" if i == r else distance_bin(abs(i - r) * cd.slice_mm)
                for src, native in (("A", a_native), ("JOINT", joint_native)):
                    cm_slice = slice_confusion(native[i], cd.png[i])
                    acc[src][bucket] += cm_slice
                    per_case[src][case][bucket] += cm_slice
                    if front is not None and front.shape == cd.png[i].shape:
                        back[src][bucket] += slice_confusion(native[i][~front], cd.png[i][~front])
        table[run.label] = {}
        cases_table[run.label] = _z5_cases(per_case, anchors)
        for src, buckets in acc.items():
            total_wrong = sum(numbering_metrics(cm)["wrong"] for cm in buckets.values())
            total_gt = sum(numbering_metrics(cm)["numbered_gt"] for cm in buckets.values())
            for bucket in ("anchor", *BINS):
                cm = buckets.get(bucket)
                if cm is None:
                    continue
                m = numbering_metrics(cm)
                fg = range(1, 20)
                tp = sum(cm[c, c] for c in fg)
                dice = 200 * tp / (cm[1:, :].sum() + cm[:, 1:].sum()) if cm[1:, :].sum() + cm[:, 1:].sum() else None
                family = np.array([0] + [1] * 9 + [2] + [3] * 9)
                fc = np.zeros((4, 4), dtype=np.int64)
                np.add.at(fc, (family[:, None].repeat(20, 1), family[None, :].repeat(20, 0)), cm)
                tissue = {}
                for t, name in ((1, "vertebra"), (2, "canal"), (3, "disc")):
                    denominator = fc[t].sum() + fc[:, t].sum()
                    tissue[name] = 200 * fc[t, t] / denominator if denominator else None
                    tissue[f"ratio_{name}"] = fc[:, t].sum() / fc[t].sum() if fc[t].sum() else None
                tissue["on_background"] = 100 * fc[0, 1:].sum() / fc[:, 1:].sum() if fc[:, 1:].sum() else None
                mb = numbering_metrics(back[src][bucket])
                table[run.label][(src, bucket)] = dict(
                    posterior_numbered=100 * mb["numbered_gt"] / m["numbered_gt"] if m["numbered_gt"] else None,
                    posterior_wrong=100 * mb["wrong"] / m["wrong"] if m["wrong"] else None,
                    numbered_share=100 * m["numbered_gt"] / total_gt if total_gt else None,
                    wrong_share=100 * m["wrong"] / total_wrong if total_wrong else None,
                    cond_wrong=m["conditional_wrong_level_percent"], micro_fg_dice=dice,
                    gt_fg_pixels=int(cm[1:].sum()), pred_fg_pixels=int(cm[:, 1:].sum()),
                    **{f"tissue_dice_{k}": v for k, v in tissue.items()})
    lines = ["## Z5 按离锚距离分层的错误（零训练）", "",
             "距离 = |i − r_A| × 片间距。编号像素占比 = 该层 GT 编号像素占全部的比例；错号占比 = 该层错号像素占全部错号像素的比例。", "",
             "组织 Dice = 不分节段的椎体/椎管/椎间盘 micro Dice；预测/GT 前景 = 该层预测前景像素数 / GT 前景像素数（>1 = 多分）。"
             "后部 = 锚片 GT 椎管中线背离椎间盘一侧（后部附件），两列分别是后部占该层 GT 编号像素、占该层错号像素的比例。", "",
             "| 运行 | 模型 | 分层 | 编号像素占比 % | 错号占比 % | 条件错号 % | 后部占编号 % | 后部占错号 % | 前景 micro Dice % | 椎体 | 椎管 | 椎间盘 | 预测/GT 前景 |",
             "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for label, rows in table.items():
        for (src, bucket), v in rows.items():
            ratio = v["pred_fg_pixels"] / v["gt_fg_pixels"] if v["gt_fg_pixels"] else None
            lines.append(f"| {label} | {src} | {bucket} | {fmt(v['numbered_share'])} | {fmt(v['wrong_share'])} | "
                         f"{fmt(v['cond_wrong'], 3)} | {fmt(v['posterior_numbered'])} | {fmt(v['posterior_wrong'])} | "
                         f"{fmt(v['micro_fg_dice'])} | {fmt(v['tissue_dice_vertebra'])} | "
                         f"{fmt(v['tissue_dice_canal'])} | {fmt(v['tissue_dice_disc'])} | {fmt(ratio, 3)} |")
    lines += ["", "分组织的预测/GT 像素比（>1 = 多分），以及预测前景中落在 GT 背景上的比例：", "",
              "| 运行 | 模型 | 分层 | 椎体 预测/GT | 椎管 预测/GT | 椎间盘 预测/GT | 落在背景 % |", "|---|---|---|---:|---:|---:|---:|"]
    for label, rows in table.items():
        for (src, bucket), v in rows.items():
            lines.append(f"| {label} | {src} | {bucket} | {fmt(v['tissue_dice_ratio_vertebra'], 3)} | "
                         f"{fmt(v['tissue_dice_ratio_canal'], 3)} | {fmt(v['tissue_dice_ratio_disc'], 3)} | "
                         f"{fmt(v['tissue_dice_on_background'])} |")
    for label, info in cases_table.items():
        lines += ["", f"{label}：逐病例条件错号 %（各层），按该模型全部错号像素的占比排序，只列占比 ≥ 1% 的病例；"
                      "末行“病例均值”= 每例等权，对照上表的像素合并值。", ""]
        for src, (rows, macro) in info.items():
            lines += [f"**{src}**", "", "| 病例 | 锚/片数 | 占全部错号 % | 占 0–5mm 错号 % | anchor | 0_5mm | 5_15mm | over15mm |",
                      "|---|---|---:|---:|---:|---:|---:|---:|"]
            for row in rows:
                lines.append(f"| {row['case']} | {row['anchor_index']}/{row['slices']} | {fmt(row['share'])} | {fmt(row['share_0_5mm'])} | "
                             + " | ".join(fmt(row[b], 3) for b in ("anchor", *BINS)) + " |")
            lines += ["| 病例均值 | | | | " + " | ".join(fmt(macro[b], 3) for b in ("anchor", *BINS)) + " |", ""]
    lines += ["", "**判定**：>15 mm 层的错号占比 ≥ 50% 才做相对锚的内外侧坐标（P4）。"
              "0–5 mm 层若被 1–2 个病例占满（病例均值不再是最高层），“锚片附近错号多”只是个例。", ""]
    results = {label: {f"{src}|{bucket}": v for (src, bucket), v in rows.items()} for label, rows in table.items()}
    results = {"pooled": results, "cases": cases_table}
    _write(out / "z5", results, lines, [], [])
    return lines


# --------------------------------------------------------------------------- output

def _write(folder, results, lines, rows, columns):
    folder.mkdir(parents=True, exist_ok=True)
    write_json(folder / "results.json", _jsonable(results))
    (folder / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if rows and columns:
        with open(folder / "rows.csv", "w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
            writer.writeheader()
            for row in rows:
                writer.writerow({k: row.get(k) for k in columns})


def _jsonable(value):
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items() if not str(k).startswith("_")}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def verify_baseline(run, tolerance_pp=0.01):
    """The deployed baseline of this script must equal levelkey's evaluate_volumes.

    Identical arithmetic gives identical per-case rows. Should a non-deterministic
    kernel flip a few argmax ties, per-case Dice may differ by at most
    tolerance_pp; anything larger stops the run.
    """
    official = evaluate_volumes(run.model, run.dataset, run.records, run.device, networks=[run.network],
                                batch_size=run.cfg.eval_batch_size)[run.network]
    mine = aggregate_cases([score(run.baseline(c)[1], run.cases[c], keep_row=True)["_row"]
                            for c in [r["case"] for r in run.records]])
    if official["per_case"] == mine["per_case"]:
        return 100 * official["overall"]["dice"], 0.0
    gap = max(abs(a["dice"] - b["dice"]) for a, b in zip(official["per_case"], mine["per_case"])) * 100
    if [a["case"] for a in official["per_case"]] != [b["case"] for b in mine["per_case"]] or gap > tolerance_pp:
        raise AssertionError(f"{run.label}: baseline differs from evaluate_volumes by up to {gap:.4f} pp; "
                             "do not trust this run")
    return 100 * official["overall"]["dice"], gap


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("diagnostic", choices=("z0", "z1", "z2", "z3", "z4", "z5", "all"))
    parser.add_argument("--run", type=parse_run, action="append", required=True,
                        help="ARM:SEED=checkpoint of a reference-conditioned arm (JOINT-pos recommended)")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--no-verify", action="store_true", help="skip the baseline == evaluate_volumes check")
    parser.add_argument("--sensitive-cases", default="SPIDER_126,SPIDER_170",
                        help="cases also excluded in the paired intervals (comma separated)")
    args = parser.parse_args(argv)
    keys = [(arm, seed) for arm, seed, _ in args.run]
    if len(set(keys)) != len(keys):
        parser.error("duplicate ARM:SEED")
    selected = ("z0", "z1", "z2", "z3", "z4", "z5") if args.diagnostic == "all" else (args.diagnostic,)
    need_model = any(z in selected for z in ("z2", "z3", "z4", "z5"))
    device = resolve_device(args.device) if need_model else torch.device("cpu")
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    sensitive = tuple(c for c in args.sensitive_cases.split(",") if c)
    cases, runs = {}, []
    for arm, seed, path in args.run:
        print(f"loading {arm}:{seed} {path}", flush=True)
        run = Run(arm, seed, path, device, need_model, cases)
        if seed.isdigit() and int(seed) != run.cfg.seed:
            print(f"WARNING: {arm}:{seed} has config seed {run.cfg.seed}", flush=True)
        if runs and (run.cfg.root_path, run.cfg.image_size) != (runs[0].cfg.root_path, runs[0].cfg.image_size):
            parser.error("all --run checkpoints must share root_path and image_size (labels are read once)")
        runs.append(run)
    header = ["# 锚定片零训练诊断（valid）", "",
              "检查点：" + "；".join(f"{r.label} = {r.path}（step {r.step}，网络 {r.network}）" for r in runs), ""]
    if need_model and not args.no_verify:
        for run in runs:
            dice, gap = verify_baseline(run)
            same = "逐例完全一致" if gap == 0 else f"逐例 Dice 最大差 {gap:.4f} pp（非确定性核，容差 0.01 pp）"
            header.append(f"- {run.label}：基线与 evaluate_volumes {same}，主 Dice {dice:.3f}%。")
        header.append("")
    sections = []
    with torch.inference_mode():
        for z in selected:
            print(f"== {z}", flush=True)
            if z == "z0":
                sections += run_z0(runs, out)
            elif z == "z1":
                sections += run_z1(runs, out)
            elif z == "z2":
                sections += run_z2(runs, out, sensitive)
            elif z == "z3":
                sections += run_z3(runs, out, sensitive)
            elif z == "z4":
                sections += run_z4(runs, out, sensitive)
            elif z == "z5":
                sections += run_z5(runs, out)
    name = "report.md" if args.diagnostic == "all" else f"report_{args.diagnostic}.md"
    (out / name).write_text("\n".join(header + sections) + "\n", encoding="utf-8")
    print(f"wrote {out / name}")


if __name__ == "__main__":
    main()

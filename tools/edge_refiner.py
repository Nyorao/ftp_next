"""Native-resolution edge-band refiner on top of a frozen arm (default JOINT-pos-TA = LevelKey).

Train (GPU, minutes; only the arm's own labelled training files, read from its split.json):
    python tools/edge_refiner.py train --study "$STUDY" --budget 10 --arm JOINT-pos-TA \
        --geometry-manifest "$GEO" --device cuda:0 --name edge [--neighbours]
Evaluate on valid (writes a score.py-format arm "<arm>+<name>-cc" next to score.py's output; with
--level-rules nearest component also "<arm>+<name>"):
    python tools/edge_refiner.py evaluate --study "$STUDY" --budget 10 --arm JOINT-pos-TA \
        --refiners edge --geometry-manifest "$GEO" --device cuda:0 [--level-rules nearest component] [--ceiling]

Why. boundary_sources (2026-12-10, for_next pct10) put most of JOINT-pos-TA's own boundary loss on
the background side of discs (bg->disc +2.63 of 5.76 points, +0.18 mm in 18/21 cases) and on
low-contrast edges (52%); a global background scale did not move it (leave-one-out +0.06), so the
correction has to depend on position and on the native image.

What it does. Each slice is resampled to an isotropic grid (--grid-mm, default 0.5 mm). A small
U-Net reads the native image (with --neighbours also slices i-1 and i+1) and the arm's V7 tissue
maps (background, vertebra, canal, disc; per tissue the maximum over its level classes, so the
tissue argmax equals the tissue of the arm's 20-class argmax) and outputs a correction to the
log tissue maps. Its last layer starts at zero: an untrained refiner returns the arm's labels
exactly. Only pixels within --band-mm of the arm's own tissue edges may change. A pixel whose
tissue changes to vertebra or disc takes the level label of a pixel of that tissue in the arm's
prediction of the same slice, so numbering stays the arm's; a tissue the arm did not predict in
that slice is never created. Level rules (--level-rules; default component, chosen 2026-12-11 on
for_next pct10 valid: Dice +0.08 [+0.04, +0.12] over nearest, ASSD and HD95 lower, 532 -> 16
disconnected pieces):
  nearest    the nearest arm pixel of that tissue (Euclidean, in-plane mm).
  component  only an arm pixel of that tissue in the same connected component of the refined
             tissue map (8-connected, per slice), nearest within it; a changed pixel whose
             component holds no arm pixel of that tissue keeps the arm's label. Arm "<arm>+<name>-cc".
             Added 2026-12-11 after nearest raised HD95 (3.93 -> 4.19) and wrong-level (0.54 -> 0.66%):
             a pixel next to a disc can be nearest to the vertebra across the disc space.

Training never sees a network output (as CascadePSP, Cheng et al., CVPR 2020: perturbed ground
truth, no model outputs): the arm trained on its labelled slices, so its outputs there are
over-confident. The input is the GT tissue map with every connected component shifted by
U(-max_shift, +max_shift) mm plus low-frequency boundary noise, pushed through the network grid
of that slice (area down to the 224 grid, random blur and temperature, linear back), i.e. made
to look like a 224-grid softmax. Only the run's labelled files are used, so the refined arm uses
no label the arm did not. Settings are fixed before any valid result; the last iterate is
evaluated (no selection on valid).

Evaluate asserts that the unrefined labels reproduce score.py --upsample offset_linear exactly
(when that results.json exists), writes <study>/evaluation/<ckpt>_valid_offset_linear/pctXX/
<arm>+<name>/{results.json,predictions/} in score.py's format (error_decomposition.py,
boundary_sources.py and grading_gates.py then accept --arms <arm> <arm>+<name>) and
edge_refiner_<arm>.md with the paired change, how the changed voxels moved (right / right
tissue wrong level / wrong tissue, before and after) and the connected components the
refinement created per slice and class that touch no arm component of that class (and the arm
components it removed whole). --ceiling also runs every refiner on the 224 ceiling (reference
labels -> torch nearest to the network grid -> offset_linear back, as score.py's ceiling rows):
how far the refiner undoes the 224 round trip when the input has no network error. Pre-set
(2026-12-11): ceiling + refiner >= 96.86 (half of the 384 ceiling gain 94.91 -> 98.81) -> the
224 grid no longer limits the refined pipeline and 384 retraining is deprioritised; below ->
384 stays the next resolution lever. Pre-set reading: refined - arm main Dice >= +0.5
with case-bootstrap CI > 0, and bg->disc own boundary down in boundary_sources -> keep the
refiner as the detail module; CI spanning 0 -> the synthetic perturbations do not transfer to
the arm's real errors; then 384 retraining is the remaining resolution lever.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage as ndi
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

FAMILY = np.array([0] + [1] * 9 + [2] + [3] * 9)
TISSUES = ("background", "vertebra", "canal", "disc")
GROUPS = [np.flatnonzero(FAMILY == t).tolist() for t in range(4)]
SETTINGS = {"grid_mm": 0.5, "band_mm": 2.0, "patch": 128, "margin": 24, "crop_margin_mm": 40.0,
            "max_shift_mm": 1.5, "noise_mm": 0.75, "noise_scale_mm": 8.0, "blur_max": 0.6,
            "gamma": (0.7, 2.5), "identity_probability": 0.1, "width": 32}


# ------------------------------------------------------------------ geometry ---

def label_edges(labels):
    """Pixels with a 4-neighbour of another label (both sides of every label change)."""
    edge = np.zeros(labels.shape, dtype=bool)
    rows, cols = labels[1:] != labels[:-1], labels[:, 1:] != labels[:, :-1]
    edge[1:] |= rows
    edge[:-1] |= rows
    edge[:, 1:] |= cols
    edge[:, :-1] |= cols
    return edge


def edge_band(labels, sampling, band_mm):
    """Pixels within band_mm (in-plane, physical) of a label edge."""
    edge = label_edges(labels)
    if not edge.any():
        return np.zeros(labels.shape, dtype=bool)
    return ndi.distance_transform_edt(~edge, sampling=sampling) <= band_mm


def in_plane(spacing_zyx, axis):
    return tuple(float(s) for i, s in enumerate(spacing_zyx) if i != axis)


def cranial_rows(undo_vertical_flip):
    """Row direction towards the head in a native slice: PNG rows always run head to foot."""
    return 1 if undo_vertical_flip else -1


def grid_size(shape, sampling, grid_mm):
    return tuple(max(1, int(round(n * s / grid_mm))) for n, s in zip(shape, sampling))


def resample(array, size):
    """[C, h, w] float tensor -> [C, *size], bilinear on pixel centres (same physical extent)."""
    return F.interpolate(array[None].float(), size=tuple(size), mode="bilinear", align_corners=False)[0]


def normalise(image):
    """Per-slice robust z-score of a native intensity slice."""
    image = np.asarray(image, dtype=np.float32)
    low, high = np.percentile(image, (1, 99))
    image = np.clip(image, low, high)
    return (image - image.mean()) / max(float(image.std()), 1e-6)


def network_shape(image_size):
    """The network grid in volume-slice orientation (the dataset resizes the transposed PNG)."""
    size = (image_size, image_size) if isinstance(image_size, int) else tuple(image_size)
    return size[1], size[0]


def tissue_maps(maps):
    """[20, h, w] class maps -> [4, h, w]: per tissue the maximum over its classes.

    argmax over these equals FAMILY[argmax over the 20 classes], ties included (both orders are
    background < vertebrae < canal < discs)."""
    return torch.stack([maps[group].amax(0) for group in GROUPS])


# ----------------------------------------------------------------- network ---

class Block(nn.Sequential):
    def __init__(self, cin, cout):
        super().__init__(nn.Conv2d(cin, cout, 3, padding=1), nn.GroupNorm(8, cout), nn.ReLU(inplace=True),
                         nn.Conv2d(cout, cout, 3, padding=1), nn.GroupNorm(8, cout), nn.ReLU(inplace=True))


class EdgeRefiner(nn.Module):
    """U-Net (strides 1/2/4/8) on [images, tissue maps]; returns a correction to log tissue maps."""

    def __init__(self, image_channels, width=32):
        super().__init__()
        c = (width, 2 * width, 4 * width, 8 * width)
        self.image_channels = image_channels
        self.encoder = nn.ModuleList([Block(image_channels + 4, c[0]), Block(c[0], c[1]),
                                      Block(c[1], c[2]), Block(c[2], c[3])])
        self.decoder = nn.ModuleList([Block(c[3] + c[2], c[2]), Block(c[2] + c[1], c[1]),
                                      Block(c[1] + c[0], c[0])])
        self.head = nn.Conv2d(c[0], 4, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def features(self, images, coarse):
        x = torch.cat([images, coarse], 1)
        h, w = x.shape[-2:]
        x = F.pad(x, (0, (-w) % 8, 0, (-h) % 8), mode="replicate")
        skips = []
        for index, block in enumerate(self.encoder):
            if index:
                x = F.max_pool2d(x, 2)
            x = block(x)
            skips.append(x)
        for block, skip in zip(self.decoder, reversed(skips[:-1])):
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = block(torch.cat([x, skip], 1))
        return x[..., :h, :w]

    def forward(self, images, coarse, cranial=None):
        """``cranial`` (row direction towards the head, see make_sample) is used by relation_query.py only."""
        return self.head(self.features(images, coarse))


def build_model(image_channels, width, query=None):
    """The plain refiner, or with ``query`` (a payload of tools/relation_query.py) its gated version."""
    if query is None:
        return EdgeRefiner(image_channels, width)
    from tools.relation_query import QueryRefiner
    return QueryRefiner(image_channels, width, query)


def refined_logits(model, images, coarse, cranial=None):
    """Training/grid logits: log of the input tissue maps plus the learned correction."""
    return torch.log(coarse.clamp_min(1e-4)) + model(images, coarse, cranial)


# ------------------------------------------------------- synthetic inputs ---

def smooth_noise(shape, scale_px, rng):
    """Zero-mean, roughly unit-variance field that varies over ~scale_px pixels."""
    coarse = tuple(max(2, int(math.ceil(n / max(scale_px, 1.0))) + 1) for n in shape)
    field = torch.from_numpy(rng.standard_normal(coarse).astype(np.float32))[None, None]
    return F.interpolate(field, size=shape, mode="bicubic", align_corners=True)[0, 0].numpy()


def perturb(tissue, grid_mm, rng, max_shift_mm, noise_mm, noise_scale_mm, shift=None):
    """Shift every connected component of every tissue by its own offset (mm) plus smooth noise.

    Signed distances are half-pixel corrected, so a shift of s mm moves an axis-aligned edge by
    s mm (to the pixel). Where shifted tissues overlap, the one reached deeper wins; a pixel
    outside every shifted tissue is background. ``shift`` fixes all offsets (tests)."""
    distances = np.full((3, *tissue.shape), np.inf, dtype=np.float32)
    for k, value in enumerate((1, 2, 3)):
        mask = tissue == value
        if not mask.any():
            continue
        if mask.all():
            distances[k] = -np.inf
            continue
        outside, nearest = ndi.distance_transform_edt(~mask, return_indices=True)
        inside = ndi.distance_transform_edt(mask)
        signed = np.where(mask, 0.5 - inside, outside - 0.5) * grid_mm
        components, count = ndi.label(mask)
        offsets = (np.full(count + 1, shift, dtype=np.float32) if shift is not None
                   else rng.uniform(-max_shift_mm, max_shift_mm, count + 1).astype(np.float32))
        offset = offsets[components[nearest[0], nearest[1]]]
        amplitude = 0.0 if shift is not None else rng.uniform(0.0, noise_mm)
        noise = amplitude * smooth_noise(tissue.shape, noise_scale_mm / grid_mm, rng) if amplitude else 0.0
        distances[k] = signed - offset - noise
    best = distances.argmin(0)
    return np.where(distances.min(0) < 0, best + 1, 0).astype(np.uint8)


def emulate_coarse(tissue, network_px, rng, blur_max, gamma):
    """Hard tissue labels -> 224-grid-like softmax maps [4, h, w] on the same grid.

    network_px = grid pixels per network pixel along each axis."""
    h, w = tissue.shape
    onehot = F.one_hot(torch.from_numpy(tissue.astype(np.int64)), 4).permute(2, 0, 1).float()[None]
    small = (max(2, int(round(h / network_px[0]))), max(2, int(round(w / network_px[1]))))
    down = F.interpolate(onehot, size=small, mode="area")
    sigma = rng.uniform(0.0, blur_max)
    if sigma > 0.05:
        down = torch.from_numpy(ndi.gaussian_filter(down.numpy(), sigma=(0, 0, sigma, sigma)))
    probabilities = (torch.log(down.clamp_min(1e-4)) * rng.uniform(*gamma)).softmax(1)
    up = F.interpolate(probabilities, size=(h, w), mode="bilinear", align_corners=False)[0]
    return up / up.sum(0, keepdim=True)


def crop_pad(array, y0, x0, size):
    """[..., H, W] window at (y0, x0) of size x size; outside the array is zero."""
    out = np.zeros(array.shape[:-2] + (size, size), dtype=array.dtype)
    h, w = array.shape[-2:]
    ys, xs = max(0, y0), max(0, x0)
    ye, xe = min(h, y0 + size), min(w, x0 + size)
    if ys < ye and xs < xe:
        out[..., ys - y0:ye - y0, xs - x0:xe - x0] = array[..., ys:ye, xs:xe]
    return out


def make_sample(item, settings, rng):
    """One training patch: images [C, P, P], coarse [4, P, P], target [P, P], band [P, P], cranial.

    cranial = +1 if the head lies towards larger rows of the patch, -1 if towards smaller rows."""
    patch, margin, grid_mm = settings["patch"], settings["margin"], settings["grid_mm"]
    full = patch + 2 * margin
    tissue, images, edges = item["tissue"], item["images"], item["edges"]
    if len(edges) and rng.random() < 0.9:
        cy, cx = (int(v) for v in edges[rng.integers(len(edges))])
    else:
        cy, cx = int(rng.integers(tissue.shape[0])), int(rng.integers(tissue.shape[1]))
    cy += int(rng.integers(-patch // 4, patch // 4 + 1))
    cx += int(rng.integers(-patch // 4, patch // 4 + 1))
    y0, x0 = cy - full // 2, cx - full // 2
    target = crop_pad(tissue, y0, x0, full)
    image = crop_pad(images, y0, x0, full).astype(np.float32)
    perturbed = target if rng.random() < settings["identity_probability"] else perturb(
        target, grid_mm, rng, settings["max_shift_mm"], settings["noise_mm"], settings["noise_scale_mm"])
    coarse = emulate_coarse(perturbed, item["network_px"], rng, settings["blur_max"], settings["gamma"])
    band = edge_band(coarse.argmax(0).numpy(), (grid_mm, grid_mm), settings["band_mm"])
    inner = slice(margin, margin + patch)
    image, coarse = image[:, inner, inner], coarse[:, inner, inner].numpy()
    target, band = target[inner, inner], band[inner, inner]
    cranial = item.get("cranial", -1)
    for axis in (-1, -2):
        if rng.random() < 0.5:
            cranial = -cranial if axis == -2 else cranial
            image, coarse = np.flip(image, axis), np.flip(coarse, axis)
            target, band = np.flip(target, axis), np.flip(band, axis)
    image = image * rng.uniform(0.9, 1.1) + rng.uniform(-0.1, 0.1)
    return (torch.from_numpy(image.copy()), torch.from_numpy(coarse.copy()),
            torch.from_numpy(target.astype(np.int64)), torch.from_numpy(band.copy()), cranial)


class PatchStream(torch.utils.data.IterableDataset):
    def __init__(self, items, settings, seed):
        self.items, self.settings, self.seed = items, settings, seed

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        rng = np.random.default_rng([self.seed, 0 if info is None else info.id + 1])
        while True:
            yield make_sample(self.items[int(rng.integers(len(self.items)))], self.settings, rng)


# ------------------------------------------------------------- training data ---

def train_spacing(manifest, case):
    rows = [r for r in manifest["records"] if r["case"] == case and r["split"] == "train"]
    if len(rows) != 1:
        raise ValueError(f"{case}: need exactly one train record in the geometry manifest")
    geometry = rows[0]["verified_geometry"]
    return tuple(reversed(geometry["spacing_xyz_mm"])), geometry


def prepare_slice(images, label, sampling, image_size, settings):
    """Native slices -> grid item cropped around the foreground, or None without foreground."""
    tissue = FAMILY[label]
    if not (tissue > 0).any():
        return None
    grid_mm = settings["grid_mm"]
    size = grid_size(label.shape, sampling, grid_mm)
    channels = resample(torch.from_numpy(np.stack([normalise(i) for i in images])), size).numpy()
    onehot = F.one_hot(torch.from_numpy(tissue.astype(np.int64)), 4).permute(2, 0, 1)
    tissue_grid = resample(onehot, size).argmax(0).numpy().astype(np.uint8)
    network = network_shape(image_size)
    network_px = tuple(n * s / (m * grid_mm) for n, s, m in zip(label.shape, sampling, network))
    rows, cols = np.nonzero(tissue_grid)
    if not len(rows):
        return None
    pad = int(round(settings["crop_margin_mm"] / grid_mm))
    y0, y1 = max(0, rows.min() - pad), min(size[0], rows.max() + pad + 1)
    x0, x1 = max(0, cols.min() - pad), min(size[1], cols.max() + pad + 1)
    tissue_grid = tissue_grid[y0:y1, x0:x1]
    return {"images": channels[:, y0:y1, x0:x1].astype(np.float16), "tissue": tissue_grid,
            "network_px": network_px, "edges": np.argwhere(label_edges(tissue_grid)).astype(np.int32)}


def labelled_items(run, manifest, settings, neighbours):
    """Grid items of every labelled training slice of the run (its split.json), and their cases."""
    import SimpleITK as sitk
    from levelkey.data.volume import layout_from_reference, parse_name
    config = json.loads((run / "config.json").read_text())
    split = json.loads((run / "split.json").read_text())
    png_root = Path(config["root_path"])
    volume_root = Path(config.get("volume_root") or png_root.parent / "mha")
    by_case = {}
    for name in split["labeled_files"]:
        case, index, count = parse_name(name)
        by_case.setdefault(case, [count, []])[1].append(index)
    items = []
    for case, (count, indices) in sorted(by_case.items()):
        for folder in ("image", "label"):
            if not (volume_root / "train" / folder / f"{case}.mha").is_file():
                raise FileNotFoundError(f"{volume_root / 'train' / folder / f'{case}.mha'} missing: the refiner "
                                        "trains on the native train volumes of the labelled cases")
        label_image = sitk.ReadImage(str(volume_root / "train" / "label" / f"{case}.mha"))
        label = sitk.GetArrayFromImage(label_image).astype(np.int64)
        image = sitk.GetArrayFromImage(sitk.ReadImage(str(volume_root / "train" / "image" / f"{case}.mha")))
        if image.shape != label.shape:
            raise ValueError(f"{case}: image {image.shape} and label {label.shape} differ")
        spacing, geometry = train_spacing(manifest, case)
        if list(label_image.GetSize()) != geometry["size_xyz"]:
            raise ValueError(f"{case}: label size differs from the verified geometry")
        axis, flip = layout_from_reference(label, count)
        sampling = in_plane(spacing, axis)
        for index in sorted(indices):
            stack = [image.take(index, axis)]
            if neighbours:
                stack += [image.take(max(0, index - 1), axis), image.take(min(count - 1, index + 1), axis)]
            item = prepare_slice(stack, label.take(index, axis), sampling, config["image_size"], settings)
            if item is not None:
                item["cranial"] = cranial_rows(flip)
                items.append(item)
        print(f"{case}: {len(indices)} labelled slices, in-plane {[round(s, 3) for s in sampling]} mm",
              flush=True)
    if not items:
        raise ValueError(f"{run}: no labelled slice with foreground")
    return items, sorted(by_case), config


def train(args):
    from levelkey.utils import resolve_device
    device = resolve_device(args.device)
    torch.manual_seed(args.seed)
    run = args.study.resolve() / f"pct{args.budget}" / args.arm
    manifest = json.loads(args.geometry_manifest.read_text())
    settings = {**SETTINGS, "patch": args.patch, "margin": args.margin}
    items, cases, config = labelled_items(run, manifest, settings, args.neighbours)
    channels = 3 if args.neighbours else 1
    query = getattr(args, "query", None)   # set by tools/relation_query.py
    model = build_model(channels, settings["width"], query).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: 0.5 * (1 + math.cos(math.pi * min(step, args.steps) / max(args.steps, 1))))
    output = run.parent / "refiners" / args.name
    output.mkdir(parents=True, exist_ok=True)
    log = (output / "train_log.jsonl").open("w")
    loader = (torch.utils.data.DataLoader(PatchStream(items, settings, args.seed), batch_size=args.batch,
                                          num_workers=args.workers) if args.steps else [])
    start, totals, seen = time.time(), np.zeros(4), 0
    model.train()
    for step, batch in zip(range(1, args.steps + 1), loader):
        images, coarse, target, band, cranial = (t.to(device) for t in batch)
        logits = refined_logits(model, images, coarse, cranial)
        loss_map = F.cross_entropy(logits, target, reduction="none")
        weight = band.float()
        loss = (loss_map * weight).sum() / weight.sum().clamp_min(1.0)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        schedule.step()
        with torch.no_grad():
            totals += [float(loss), float(((logits.argmax(1) == target) & band).sum()),
                       float(((coarse.argmax(1) == target) & band).sum()), float(band.sum())]
            seen += 1
        if step % args.log_every == 0 or step == args.steps:
            # band accuracy of the refined vs the perturbed input tissue (synthetic inputs, not valid)
            row = {"step": step, "loss": totals[0] / seen, "band_accuracy_refined": totals[1] / max(totals[3], 1),
                   "band_accuracy_input": totals[2] / max(totals[3], 1), "seconds": round(time.time() - start, 1)}
            log.write(json.dumps(row) + "\n")
            log.flush()
            print(json.dumps(row), flush=True)
            totals[:], seen = 0, 0
    log.close()
    torch.save({"format": "edge_refiner_v1", "query": query, "state_dict": model.state_dict(), "image_channels": channels,
                "neighbours": bool(args.neighbours), "settings": settings, "steps": args.steps,
                "batch": args.batch, "lr": args.lr, "seed": args.seed, "arm": args.arm, "run": str(run),
                "labelled_cases": cases, "labelled_slices_used": len(items),
                "image_size": config["image_size"]}, output / "refiner.pt")
    print(f"Written: {output / 'refiner.pt'} ({len(items)} labelled slices of {len(cases)} cases)")


# --------------------------------------------------------------- inference ---

def load_refiner(path, device):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload.get("format") != "edge_refiner_v1":
        raise ValueError(f"{path}: not an edge_refiner_v1 checkpoint")
    model = build_model(payload["image_channels"], payload["settings"]["width"], payload.get("query"))
    model.load_state_dict(payload["state_dict"], strict=True)
    return model.to(device).eval(), payload


LEVEL_RULES = {"nearest": "", "component": "-cc"}   # rule -> suffix of the evaluated arm name
EIGHT = np.ones((3, 3), dtype=bool)


def relabel(labels, refined_tissue, band, sampling, rule="nearest"):
    """Arm labels with the refined tissue inside the band; levels from the arm's same tissue (``rule``)."""
    if rule not in LEVEL_RULES:
        raise ValueError(f"level rule must be one of {tuple(LEVEL_RULES)}")
    base_tissue = FAMILY[labels]
    out = labels.copy()
    change = band & (refined_tissue != base_tissue)
    out[change & (refined_tissue == 0)] = 0
    out[change & (refined_tissue == 2)] = 10
    final = np.where(change, refined_tissue, base_tissue)
    for tissue in (1, 3):
        wanted = change & (refined_tissue == tissue)
        source = base_tissue == tissue
        if not wanted.any() or not source.any():
            continue   # never create a tissue the arm did not predict in this slice
        if rule == "nearest":
            _, (rows, cols) = ndi.distance_transform_edt(~source, sampling=sampling, return_indices=True)
            out[wanted] = labels[rows[wanted], cols[wanted]]
            continue
        components, _ = ndi.label(final == tissue, structure=EIGHT)
        for index, box in enumerate(ndi.find_objects(components), 1):
            if box is None:
                continue
            inside = components[box] == index
            want = wanted[box] & inside
            known = source[box] & inside
            if not want.any() or not known.any():
                continue   # no arm pixel of this tissue connected: the pixel keeps the arm's label
            _, (rows, cols) = ndi.distance_transform_edt(~known, sampling=sampling, return_indices=True)
            region = out[box]
            region[want] = labels[box][rows[want], cols[want]]
    return out


def tissue_logits(model, payload, maps, images, sampling, device, cranial=-1):
    """Refined tissue logits [4, H, W] on the native grid (maps: [4, H, W] on device)."""
    shape = tuple(maps.shape[1:])
    size = grid_size(shape, sampling, payload["settings"]["grid_mm"])
    stack = torch.from_numpy(np.stack([normalise(i) for i in images])).to(device)
    coarse = resample(maps / maps.sum(0, keepdim=True).clamp_min(1e-6), size)
    coarse = coarse / coarse.sum(0, keepdim=True).clamp_min(1e-6)
    delta = model(resample(stack, size)[None], coarse[None], torch.tensor([cranial], device=maps.device))[0]
    return torch.log(maps.clamp_min(1e-4)) + resample(delta, shape)


def refine_tissue(model, payload, labels, maps, images, sampling, device, cranial=-1):
    """Refined tissue [H, W] and the arm's edge band [H, W] (labels: arm argmax; maps: [4, H, W] on device)."""
    refined = tissue_logits(model, payload, maps, images, sampling, device, cranial).argmax(0).cpu().numpy()
    return refined, edge_band(FAMILY[labels], sampling, payload["settings"]["band_mm"])


def refine_slice(model, payload, labels, maps, images, sampling, device, rule="nearest"):
    """labels [H, W] (arm argmax), maps [4, H, W] tissue maps on device, images: native slices."""
    refined, band = refine_tissue(model, payload, labels, maps, images, sampling, device)
    return relabel(labels, refined, band, sampling, rule)


def ceiling_maps(png_label, image_size):
    """Reference PNG labels (transposed layout) -> torch nearest to the network grid -> float64 class maps
    [20, *shape] on the PNG grid (offset_linear) and their argmax, = OffsetLinear.labels (score.py ceiling)."""
    from levelkey.evaluation.upsample import offset_linear_matrix
    label = torch.as_tensor(png_label)
    small = F.interpolate(label[None, None].float(), size=image_size, mode="nearest")[0, 0].numpy().astype(np.int64)
    shape = tuple(png_label.shape)
    rows = offset_linear_matrix(shape[0], small.shape[0])
    cols = offset_linear_matrix(shape[1], small.shape[1])
    maps = np.zeros((20, *shape))
    for c in np.unique(small):
        maps[c] = rows @ (small == c).astype(np.float64) @ cols.T
    return maps, maps.argmax(0).astype(np.uint8)   # ties -> lower class, as OffsetLinear.labels


MOVES = ("right->wrong level", "right->wrong tissue", "wrong->right", "wrong->wrong level", "wrong->wrong tissue")


def moved_voxels(base, prediction, target):
    """Changed voxels by (before, after): right / right tissue but wrong level / wrong tissue."""
    moved = prediction != base
    before = base[moved] == target[moved]
    after_right = prediction[moved] == target[moved]
    after_tissue = FAMILY[prediction[moved]] == FAMILY[target[moved]]
    level = after_tissue & ~after_right
    wrong_tissue = ~after_tissue
    return np.array([int((before & level).sum()), int((before & wrong_tissue).sum()), int(after_right.sum()),
                     int((~before & level).sum()), int((~before & wrong_tissue).sum())], dtype=np.int64)


def new_components(base, prediction, target, axis):
    """Per slice and foreground class: components of the prediction that touch no arm component of
    that class -> [count, voxels, voxels equal to the reference]."""
    out = np.zeros(3, dtype=np.int64)
    for k in range(base.shape[axis]):
        b, p, t = base.take(k, axis), prediction.take(k, axis), target.take(k, axis)
        moved = p != b
        if not moved.any():
            continue
        for c in np.unique(p[moved]):
            if c == 0:
                continue
            components, count = ndi.label(p == c, structure=EIGHT)
            kept = np.unique(components[(b == c) & (components > 0)])
            fresh = np.setdiff1d(np.arange(1, count + 1), kept)
            if fresh.size:
                mask = np.isin(components, fresh)
                out += [fresh.size, int(mask.sum()), int((mask & (t == c)).sum())]
    return out


def case_dice(confusion):
    gt, pred, hit = confusion.sum(1), confusion.sum(0), np.diag(confusion)
    present = np.flatnonzero(gt[1:]) + 1
    return 100 * float(np.mean(2 * hit[present] / (gt[present] + pred[present])))


def evaluate(args):
    import SimpleITK as sitk
    from levelkey.cli.score import (_network_outputs, check_scoring_metadata, comparison_protocol,
                                    evaluation_directory, scoring_metadata, verified_spacing)
    from levelkey.data.volume import save_volume
    from levelkey.evaluation.scoring import (OffsetLinear, aggregate, bootstrap, case_rows, policy,
                                             tissue_and_confusion)
    from levelkey.data.dataset import _read_transposed
    from levelkey.evaluation.volumes import prepare_validation
    from levelkey.training.engine import load_model
    from levelkey.utils import file_hash, resolve_device, seed_everything, write_json
    device = resolve_device(args.device)
    study = args.study.resolve()
    run = study / f"pct{args.budget}" / args.arm
    refiners, outputs = {}, {}
    for name in args.refiners:
        model, payload = load_refiner(run.parent / "refiners" / name / "refiner.pt", device)
        if Path(payload["run"]).name != args.arm:
            raise ValueError(f"refiner {name} was trained on {payload['run']}, not {args.arm}")
        refiners[name] = (model, payload)
        for rule in dict.fromkeys(args.level_rules):
            outputs[name + LEVEL_RULES[rule]] = (name, rule)
    checkpoint = run / f"{args.checkpoint}.pt"
    arm_model, cfg, state = load_model(checkpoint, device)
    network = args.network or cfg.primary_network
    seed_everything(cfg)
    dataset, records = prepare_validation(cfg, split="valid")
    indices = {name: index for index, name in enumerate(dataset.names)}
    volume_root = Path(getattr(cfg, "volume_root", None) or Path(cfg.root_path).parent / "mha")
    manifest = json.loads(args.geometry_manifest.read_text())
    evaluation = evaluation_directory(study, args.checkpoint, "offset_linear", network) / f"pct{args.budget}"
    scored = evaluation / args.arm / "results.json"
    expected = None
    if scored.exists():
        base_result = json.loads(scored.read_text())
        check_scoring_metadata(scored, base_result, manifest, "offset_linear")
        if base_result["network"] != network or base_result["checkpoint_sha256"] != file_hash(checkpoint):
            raise ValueError(f"{scored}: incompatible network or checkpoint")
        expected = {c["case"]: c for c in base_result["cases"]}
    if expected is None:
        print(f"WARNING {scored} missing: unrefined labels not cross-checked against score.py", flush=True)
    linear = OffsetLinear()
    base_cases, cases = [], {key: [] for key in outputs}
    changed = {key: np.zeros(3, dtype=np.int64) for key in outputs}   # changed, became right, became wrong
    moves = {key: np.zeros(len(MOVES), dtype=np.int64) for key in outputs}
    fragments = {key: np.zeros(3, dtype=np.int64) for key in outputs}
    removed = {key: np.zeros(3, dtype=np.int64) for key in outputs}
    ceiling_base, ceiling_cases = [], {key: [] for key in outputs}
    ceiling_scored = evaluation.parent / f"ceiling_{cfg.image_size if isinstance(cfg.image_size, int) else cfg.image_size[0]}" / "results.json"
    ceiling_expected = ({c["case"]: c for c in json.loads(ceiling_scored.read_text())["cases"]}
                        if args.ceiling and ceiling_scored.exists() else None)
    if args.ceiling and ceiling_expected is None:
        print(f"WARNING {ceiling_scored} missing: ceiling labels not cross-checked against score.py", flush=True)
    arm_model.eval()
    with torch.inference_mode():
        for number, record in enumerate(records, 1):
            label_image = sitk.ReadImage(record["reference"])
            target = sitk.GetArrayFromImage(label_image).astype(np.int64)
            spacing, geometry = verified_spacing(record, manifest, label_image)
            image = sitk.GetArrayFromImage(sitk.ReadImage(str(volume_root / "valid" / "image" / f"{record['case']}.mha")))
            if image.shape != target.shape:
                raise ValueError(f"{record['case']}: image {image.shape} and label {target.shape} differ")
            axis, flip = record["slice_axis"], record["undo_vertical_flip"]
            sampling = in_plane(spacing, axis)
            count = target.shape[axis]
            base_slices, refined = [], {key: [] for key in outputs}
            ceiling_slices, ceiling_refined = [], {key: [] for key in outputs}
            for k, (scores, shape, logits) in enumerate(_network_outputs(arm_model, dataset, indices, record, device,
                                                                         network, cfg.eval_batch_size)):
                probabilities = scores.float().softmax(0) if logits else scores
                maps = linear.interpolate(probabilities, shape).transpose(1, 2)   # PNG orientation
                if flip:
                    maps = maps.flip(1)                                             # volume orientation
                labels = maps.argmax(0).cpu().numpy().astype(np.uint8)
                base_slices.append(labels)
                tissue = tissue_maps(maps)
                for name, (model, payload) in refiners.items():
                    stack = [image.take(k, axis)]
                    if payload["neighbours"]:
                        stack += [image.take(max(0, k - 1), axis), image.take(min(count - 1, k + 1), axis)]
                    refined_tissue, band = refine_tissue(model, payload, labels, tissue, stack, sampling, device,
                                                         cranial_rows(flip))
                    for key, (source, rule) in outputs.items():
                        if source == name:
                            refined[key].append(relabel(labels, refined_tissue, band, sampling, rule))
                if args.ceiling:
                    png = _read_transposed(dataset.root / "label" / record["slice_names"][k], torch.long).numpy()
                    if tuple(png.shape) != tuple(shape):
                        raise ValueError(f"{record['slice_names'][k]}: label {png.shape} != image {shape}")
                    c_maps, c_labels = ceiling_maps(png, cfg.image_size)
                    c_maps = torch.from_numpy(c_maps).float().transpose(1, 2)
                    c_labels = c_labels.T
                    if flip:
                        c_maps, c_labels = c_maps.flip(1), c_labels[::-1]
                    c_labels = np.ascontiguousarray(c_labels)
                    ceiling_slices.append(c_labels)
                    c_tissue = tissue_maps(c_maps.to(device))
                    for name, (model, payload) in refiners.items():
                        stack = [image.take(k, axis)]
                        if payload["neighbours"]:
                            stack += [image.take(max(0, k - 1), axis), image.take(min(count - 1, k + 1), axis)]
                        refined_tissue, band = refine_tissue(model, payload, c_labels, c_tissue, stack, sampling,
                                                             device, cranial_rows(flip))
                        for key, (source, rule) in outputs.items():
                            if source == name:
                                ceiling_refined[key].append(relabel(c_labels, refined_tissue, band, sampling, rule))
            base = np.stack(base_slices, axis=axis).astype(np.int64)
            if base.shape != target.shape:
                raise ValueError(f"{record['case']}: prediction {base.shape} != reference {target.shape}")
            if expected is not None:
                confusion = np.bincount(target.ravel() * 20 + base.ravel(), minlength=400).reshape(20, 20)
                for row in expected[record["case"]]["classes"]:
                    c = row["class_id"]
                    got = (int(confusion[c].sum()), int(confusion[:, c].sum()), int(confusion[c, c]))
                    want = (row["gt_voxels"], row["pred_voxels"], row["intersection_voxels"])
                    if got != want:
                        raise AssertionError(f"{record['case']} class {c}: unrefined counts {got} differ from "
                                             f"score.py offset_linear {want}")
            tissue_b, confusion_b = tissue_and_confusion(base, target)
            base_cases.append({"case": record["case"], "slices": record["slice_count"],
                               "spacing_zyx_mm": list(spacing), "classes": case_rows(base, target, spacing),
                               "tissue_dice": tissue_b, "confusion": confusion_b})
            if args.ceiling:
                upper = np.stack(ceiling_slices, axis=axis).astype(np.int64)
                if ceiling_expected is not None:
                    confusion = np.bincount(target.ravel() * 20 + upper.ravel(), minlength=400).reshape(20, 20)
                    for row in ceiling_expected[record["case"]]["classes"]:
                        c = row["class_id"]
                        got = (int(confusion[c].sum()), int(confusion[:, c].sum()), int(confusion[c, c]))
                        want = (row["gt_voxels"], row["pred_voxels"], row["intersection_voxels"])
                        if got != want:
                            raise AssertionError(f"{record['case']} class {c}: ceiling counts {got} differ from "
                                                 f"score.py ceiling {want}")
                ceiling_base.append({"case": record["case"], "confusion": tissue_and_confusion(upper, target)[1]})
                for name in outputs:
                    refined_upper = np.stack(ceiling_refined[name], axis=axis).astype(np.int64)
                    ceiling_cases[name].append({"case": record["case"],
                                                "tissue_dice": tissue_and_confusion(refined_upper, target)[0],
                                                "confusion": tissue_and_confusion(refined_upper, target)[1]})
            for name in outputs:
                prediction = np.stack(refined[name], axis=axis).astype(np.int64)
                moved = prediction != base
                changed[name] += [int(moved.sum()), int((moved & (prediction == target)).sum()),
                                  int((moved & (base == target)).sum())]
                moves[name] += moved_voxels(base, prediction, target)
                fragments[name] += new_components(base, prediction, target, axis)
                removed[name] += new_components(prediction, base, target, axis)   # arm pieces gone whole
                tissue_r, confusion_r = tissue_and_confusion(prediction, target)
                cases[name].append({"case": record["case"], "slices": record["slice_count"],
                                    "spacing_zyx_mm": list(spacing), "classes": case_rows(prediction, target, spacing),
                                    "tissue_dice": tissue_r, "confusion": confusion_r})
                reference = sitk.GetImageFromArray(prediction.astype(np.uint8))
                reference.SetSpacing(geometry["spacing_xyz_mm"])
                reference.SetOrigin(geometry["origin_xyz"])
                reference.SetDirection(geometry["direction"])
                folder = evaluation / f"{args.arm}+{name}" / "predictions"
                folder.mkdir(parents=True, exist_ok=True)
                save_volume(folder / f"{record['case']}.mha", prediction.astype(np.uint8), reference)
            print(f"{record['case']} {number}/{len(records)}", flush=True)
    steps_per_epoch = json.loads((run / "split.json").read_text())["steps_per_epoch"]
    summary = {"arm": args.arm, "checkpoint": args.checkpoint, "base": aggregate(base_cases)["overall"],
               "base_case_dice": {c["case"]: case_dice(c["confusion"]) for c in base_cases},
               "base_per_group": aggregate(base_cases)["per_group"],
               "checked_against_score": expected is not None, "refiners": {},
               "ceiling": None if not args.ceiling else {
                   "checked_against_score": ceiling_expected is not None, "folder": ceiling_scored.parent.name,
                   "case_dice": {c["case"]: case_dice(c["confusion"]) for c in ceiling_base}}}
    total = int(sum(c["confusion"].sum() for c in base_cases))
    for name, (source, rule) in outputs.items():
        model, payload = refiners[source]
        result = {**scoring_metadata(manifest), "comparison_protocol": comparison_protocol(run),
                  "run": str(run), "checkpoint": str(checkpoint), "checkpoint_sha256": file_hash(checkpoint),
                  "checkpoint_kind": args.checkpoint, "step": state["step"],
                  "epoch": state["step"] / steps_per_epoch, "max_steps": cfg.max_steps, "network": network,
                  "split": "valid", "valid_selected": args.checkpoint == "best", "image_size": cfg.image_size,
                  "slice_context": cfg.slice_context, "reference_condition": cfg.reference_condition,
                  "counts_match_training_validation": False, "upsample": "offset_linear",
                  "policy": {**policy("offset_linear"),
                             "edge_refiner": f"tools/edge_refiner.py on the arm's offset_linear maps, "
                                             f"level rule {rule}"},
                  "refiner": {key: payload[key] for key in ("neighbours", "settings", "steps", "batch", "lr", "seed",
                                                             "labelled_cases", "labelled_slices_used")},
                  "refiner_sha256": file_hash(run.parent / "refiners" / source / "refiner.pt"),
                  "refiner_name": source, "level_rule": rule,
                  **aggregate(cases[name]),
                  "cases": [{**c, "confusion": c["confusion"].tolist()} for c in cases[name]]}
        write_json(evaluation / f"{args.arm}+{name}" / "results.json", result)
        base_dice = np.array([summary["base_case_dice"][c["case"]] for c in cases[name]])
        dice = np.array([case_dice(c["confusion"]) for c in cases[name]])
        diff = dice - base_dice
        low, high = bootstrap(diff) if len(diff) > 1 else (float(diff[0]), float(diff[0]))
        summary["refiners"][name] = {
            "neighbours": payload["neighbours"], "level_rule": rule, "overall": result["overall"],
            "per_group": result["per_group"],
            "moves": dict(zip(MOVES, (int(v) for v in moves[name]))),
            "new_components": {"count": int(fragments[name][0]), "voxels": int(fragments[name][1]),
                               "voxels_equal_reference": int(fragments[name][2])},
            "removed_components": {"count": int(removed[name][0]), "voxels": int(removed[name][1]),
                                   "voxels_equal_reference": int(removed[name][2])},
            "case_dice": {c["case"]: d for c, d in zip(cases[name], dice)},
            "delta": float(diff.mean()), "ci": [low, high], "better": int((diff > 0).sum()),
            "worse": int((diff < 0).sum()), "changed_voxels": int(changed[name][0]),
            "changed_percent": 100 * changed[name][0] / max(total, 1),
            "became_right": int(changed[name][1]), "became_wrong": int(changed[name][2])}
        if args.ceiling:
            upper = np.array([summary["ceiling"]["case_dice"][c["case"]] for c in ceiling_cases[name]])
            refined_upper = np.array([case_dice(c["confusion"]) for c in ceiling_cases[name]])
            gain = refined_upper - upper
            low, high = bootstrap(gain) if len(gain) > 1 else (float(gain[0]), float(gain[0]))
            disc = [c["tissue_dice"]["disc"] for c in ceiling_cases[name] if c["tissue_dice"]["disc"] is not None]
            summary["refiners"][name]["ceiling"] = {
                "dice": float(refined_upper.mean()), "delta": float(gain.mean()), "ci": [low, high],
                "better": int((gain > 0).sum()), "worse": int((gain < 0).sum()),
                "disc_tissue_dice_case_mean": float(100 * np.mean(disc)) if disc else None}
    lines = report(summary)
    text = "\n".join(lines) + "\n"
    report_name = f"edge_refiner_{args.arm}{args.report_suffix}"
    (evaluation / f"{report_name}.md").write_text(text)
    (evaluation / f"{report_name}.json").write_text(json.dumps(summary))
    print(text)
    print(f"Written: {evaluation / f'{report_name}.md'}")


def report(summary):
    base = summary["base"]
    lines = [f"# Edge-band refiner on {summary['arm']} ({summary['checkpoint']}.pt, valid, V7 offset_linear)", "",
             "Refined arm = the arm's labels with the refiner's tissue inside the arm's own edge band; levels "
             "from the arm. Δ = refined - arm per case, 95% case bootstrap. "
             + ("Unrefined labels equal score.py offset_linear (checked)." if summary["checked_against_score"]
                else "WARNING: unrefined labels not checked against score.py."), "",
             "| arm | i±1 | levels | Dice | Δ [95% CI] | better/worse cases | vertebra | canal | disc | HD95 | wrongLv% "
             "| changed voxels % | became right | became wrong |",
             "|---|---|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
             f"| {summary['arm']} | – | – | {100 * base['dice']:.2f} | – | – | {tissue(base, 'vertebra')} | "
             f"{tissue(base, 'canal')} | {tissue(base, 'disc')} | {number(base.get('hd95_mm'))} | "
             f"{number(base.get('pooled_conditional_wrong_level_percent'))} | – | – | – |"]
    for name, row in summary["refiners"].items():
        o = row["overall"]
        lines.append(f"| {summary['arm']}+{name} | {'yes' if row['neighbours'] else 'no'} | {row['level_rule']} | "
                     f"{100 * o['dice']:.2f} | "
                     f"{row['delta']:+.2f} [{row['ci'][0]:+.2f}, {row['ci'][1]:+.2f}] | {row['better']}/{row['worse']} | "
                     f"{tissue(o, 'vertebra')} | {tissue(o, 'canal')} | {tissue(o, 'disc')} | {number(o.get('hd95_mm'))} | "
                     f"{number(o.get('pooled_conditional_wrong_level_percent'))} | {row['changed_percent']:.3f} | "
                     f"{row['became_right']} | {row['became_wrong']} |")
    groups = ("vertebrae", "canal", "discs")

    def hd95(rows, group):
        value = next((r.get("hd95_mm") for r in rows if r["structure"] == group), None)
        return number(value)
    lines += ["", "HD95 (mm) by structure group (detected pairs):", "",
              "| arm | " + " | ".join(groups) + " |", "|---|" + "---:|" * len(groups),
              f"| {summary['arm']} | " + " | ".join(hd95(summary["base_per_group"], g) for g in groups) + " |"]
    for name, row in summary["refiners"].items():
        lines.append(f"| {summary['arm']}+{name} | " + " | ".join(hd95(row["per_group"], g) for g in groups) + " |")
    lines += ["", "Changed voxels by (before -> after) against the reference. 'wrong level' = right tissue, "
              "wrong level label; only the level rule decides those.", "",
              "| arm | level rule | " + " | ".join(MOVES) + " | new components | their voxels | of which = GT |",
              "|---|---|" + "---:|" * (len(MOVES) + 3)]
    for name, row in summary["refiners"].items():
        fresh = row["new_components"]
        lines.append(f"| {summary['arm']}+{name} | {row['level_rule']} | "
                     + " | ".join(str(row["moves"][m]) for m in MOVES)
                     + f" | {fresh['count']} | {fresh['voxels']} | {fresh['voxels_equal_reference']} |")
    lines += ["", "New components = connected pieces (per slice, per class, 8-connected) of the refined labels "
              "that touch no piece of the same class in the arm's labels. Removed components = pieces of the "
              "arm's labels that no longer touch any refined piece of their class (deleted whole).", "",
              "| arm | removed components | their voxels | of which = GT |", "|---|---:|---:|---:|"]
    for name, row in summary["refiners"].items():
        gone = row["removed_components"]
        lines.append(f"| {summary['arm']}+{name} | {gone['count']} | {gone['voxels']} | {gone['voxels_equal_reference']} |")
    if summary.get("ceiling"):
        upper = summary["ceiling"]["case_dice"]
        lines += ["", "## Refiner on the network-grid ceiling", "",
                  "Input = reference labels -> torch nearest to the network grid -> offset_linear back (score.py's "
                  "ceiling rows" + (", counts checked" if summary["ceiling"]["checked_against_score"] else
                                    ", WARNING: not checked against score.py") + "); same refiner, same band and "
                  "level rule. Δ = refined ceiling - ceiling per case, 95% case bootstrap.", "",
                  "| input | Dice | Δ [95% CI] | better/worse cases | disc tissue Dice (case mean) |",
                  "|---|---:|---|---|---:|",
                  f"| {summary['ceiling']['folder']} | {np.mean(list(upper.values())):.2f} | – | – | – |"]
        for name, row in summary["refiners"].items():
            c = row.get("ceiling")
            if c:
                lines.append(f"| {summary['ceiling']['folder']}+{name} | {c['dice']:.2f} | {c['delta']:+.2f} [{c['ci'][0]:+.2f}, "
                             f"{c['ci'][1]:+.2f}] | {c['better']}/{c['worse']} | "
                             f"{number(c['disc_tissue_dice_case_mean'])} |")
        lines += ["", "Pre-set (2026-12-11): refined ceiling >= 96.86 (half of the 384 ceiling gain, 94.91 -> 98.81) "
                  "-> the 224 grid no longer limits the refined pipeline, deprioritise 384 retraining; below -> "
                  "384 stays the next resolution lever. Best case for the refiner: its input has no network error."]
    lines.append("")
    lines += ["", "Per case main Dice (arm / refined):", "",
              "| case | " + summary["arm"] + " | " + " | ".join(summary["refiners"]) + " |",
              "|---|---:|" + "---:|" * len(summary["refiners"])]
    for case, value in sorted(summary["base_case_dice"].items()):
        lines.append(f"| {case} | {value:.2f} | " + " | ".join(
            f"{row['case_dice'][case]:.2f}" for row in summary["refiners"].values()) + " |")
    lines += ["", "Reading (pre-set): Δ >= +0.5 with CI > 0 and bg->disc own boundary down "
              "(boundary_sources.py --arms <arm> <arm>+<name>) -> keep the refiner; CI spanning 0 -> the "
              "synthetic perturbations do not transfer; 384 retraining is the remaining resolution lever. "
              "i±1 counts only if its Δ beats the same refiner without neighbours (paired). "
              "Level rule (set 2026-12-11 before any -cc result): component (-cc) replaces nearest if its Dice is "
              "within 0.1 of nearest and its HD95 and wrongLv% are not above the unrefined arm; otherwise keep "
              "nearest and report its HD95 / wrongLv cost."]
    return lines


def tissue(overall, name):
    value = overall.get(f"tissue_dice_{name}")
    return "–" if value is None else f"{100 * value:.2f}"


def number(value):
    return "–" if value is None else f"{value:.2f}"


# --------------------------------------------------------------------- CLI ---

def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("train", "evaluate"):
        p = sub.add_parser(command)
        p.add_argument("--study", type=Path, required=True)
        p.add_argument("--budget", type=int, choices=(10, 20), required=True)
        p.add_argument("--arm", default="JOINT-pos-TA")
        p.add_argument("--device", default="auto")
        p.add_argument("--geometry-manifest", type=Path, default=ROOT / "data/spider_image_geometry_manifest.json")
    t = sub.choices["train"]
    t.add_argument("--name", default="edge", help="refiner directory under pctXX/refiners/")
    t.add_argument("--neighbours", action="store_true", help="also read native slices i-1 and i+1")
    t.add_argument("--steps", type=int, default=6000)
    t.add_argument("--batch", type=int, default=16)
    t.add_argument("--lr", type=float, default=1e-3)
    t.add_argument("--patch", type=int, default=SETTINGS["patch"], help="grid pixels (0.5 mm each)")
    t.add_argument("--margin", type=int, default=SETTINGS["margin"], help="context for the perturbation")
    t.add_argument("--workers", type=int, default=4)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--log-every", type=int, default=100)
    e = sub.choices["evaluate"]
    e.add_argument("--refiners", nargs="+", default=["edge"])
    e.add_argument("--level-rules", nargs="+", choices=tuple(LEVEL_RULES), default=["component"],
                   help="component (default since 2026-12-11) -> <arm>+<name>-cc; nearest -> <arm>+<name> "
                        "(both from one refiner pass)")
    e.add_argument("--ceiling", action="store_true",
                   help="also refine the 224 ceiling (GT through the network grid); report only, no arm folder")
    e.add_argument("--report-suffix", default="", help="appended to the report name edge_refiner_<arm>")
    e.add_argument("--checkpoint", choices=("last", "best"), default="last")
    e.add_argument("--network", choices=("teacher1", "student1"))
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.command == "train":
        if args.steps < 0 or args.batch < 1:
            raise ValueError("steps >= 0 and batch >= 1")
        train(args)
    else:
        evaluate(args)


if __name__ == "__main__":
    main()

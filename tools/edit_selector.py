"""Step 3: does the structure on the other side of an edge help to choose which edits to keep?

    python tools/edit_selector.py --study 42=<study42> --study 43=<study43> --study 44=<study44> \
        --budget 10 --arm JOINT-pos-TA-K0 --refiner edge-k0 --checkpoint best \
        --geometry-manifest "$GEO" --device cuda:0 --output-dir outputs/edit_selector_k0

The edge refiner breaks about 4 right pixels for every 6 it repairs. This check trains small selectors
that keep or refuse each changed pixel, leaving one case out, and compares what they may look at. It
trains neither the segmentation network nor the refiner, and reads no text. Valid cases only.

Input. The arm and its refiner are run once more (GPU, as edge_refiner.py evaluate) because the saved
predictions hold labels only; the result must reproduce the saved volumes. The features of the changed
pixels are kept under <output-dir>/features, so a second run needs no GPU.

Feature blocks (all from the image and the predictions, never from the GT):
  confidence  arm and refiner probabilities and margins of the old and the new tissue, image value,
              gradient and local contrast, distance to the arm's edge, size and mean margin of the
              connected changed piece, direction of the edit, lateral position of the slice
  one side    where the pixel lies on the edited structure itself: position in its component, direction
              of its edge against the posterior axis, image value of the structure
  two sides   the nearest OTHER structure: which one, distance, whether it lies across the edge, width
              of the strip between the two, its image value, whether the edit makes the two touch,
              whether the two levels are anatomical neighbours
Selectors:
  confidence  confidence
  one_side    confidence + one side
  two_sides   confidence + one side + two sides
  shuffled    as two_sides, but the "two sides" rows are swapped between edits of the same case and
              direction: same size, no information about the pixel
Each selector is the mean of 3 small networks (2 x 16 units), fitted per seed on the other 20 cases. The
loss is weighted by the main Dice points at stake, so "keep if the output is positive" aims at Dice.
Accuracy on the case left out never influences any setting; settings are fixed here.

Pre-set rule (CRITERIA, decide(); fixed before any real result, do not edit afterwards). The relation
goes on only if two_sides beats confidence by >= 0.3 main Dice points, with the case bootstrap CI > 0,
in every seed, with HD95 not more than 0.05 mm higher, AND beats shuffled with CI > 0.

Limits. The selectors learn from 20 fully labelled valid cases, more than the 17 labelled training
cases a real module would have, and from true predictions on unseen cases: a favourable setting. A
failure therefore counts against a relation query; a pass does not show that text is needed. The
features describe the relation by geometry and intensity; a learned query could read other cues.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import torch
from scipy import ndimage as ndi
from torch.nn import functional as F

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")   # repeatable selectors on CUDA
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import boundary_sources as bs  # noqa: E402
import edge_refiner as er  # noqa: E402
import error_decomposition as ed  # noqa: E402
import interface_ledger as il  # noqa: E402

CRITERIA = {"dice_gain_min": 0.3, "hd95_increase_max": 0.05}
SETTINGS = {"width": 16, "steps": 600, "batch": 4096, "lr": 3e-3, "weight_decay": 1e-2, "networks": 3, "seed": 0}
FAMILY = ed.FAMILY
FAR_MM = 10.0
VERSION = 1                 # of the feature definition below
SELECTORS = ("confidence", "one_side", "two_sides", "shuffled")
NAMES = {"base": "不细化", "refined": "全部接受（现有细化）", "refined_gap": "现有细化 + “留缝”规则（不训练）",
         "confidence": "只看置信度", "one_side": "加单侧结构信息", "two_sides": "再加对侧结构（双向关系）",
         "shuffled": "对照：对侧信息打乱", "perfect": "完美选择（上限）"}
EIGHT = np.ones((3, 3), dtype=bool)
CROSS = ndi.generate_binary_structure(2, 1)


# ---------------------------------------------------------------- features ---

def adjacent_levels(first, second):
    """Vertebra v and disc d touch in the spine: disc 11 lies below vertebra 1, disc 12 between 2 and 1, ..."""
    disc, vertebra = np.maximum(first, second), np.minimum(first, second)
    level = disc - 10
    return (FAMILY[disc] == 3) & (FAMILY[vertebra] == 1) & ((vertebra == level) | (vertebra == level - 1))


def slice_features(base, refined, maps, logits, image, sampling, posterior, lateral):
    """Changed pixels of one slice -> (rows, cols, {block: [pixels, features]}).

    base, refined: labels [H, W]; maps: arm tissue maps [4, H, W]; logits: refined tissue logits;
    image: native slice; posterior: unit vector towards the canal or None; lateral: -1 ... 1."""
    moved = base != refined
    rows, cols = np.nonzero(moved)
    if not len(rows):
        return rows, cols, {"confidence": np.zeros((0, 0)), "one": np.zeros((0, 0)), "two": np.zeros((0, 0))}
    at = (rows, cols)
    every = np.arange(len(rows))
    tissue = FAMILY[base]
    old, new = tissue[at], FAMILY[refined][at]
    scale = np.asarray(sampling, dtype=float)
    p = maps / np.maximum(maps.sum(0, keepdims=True), 1e-6)
    log_p = np.log(np.maximum(p, 1e-4))
    q = np.exp(logits - logits.max(0, keepdims=True))
    q /= q.sum(0, keepdims=True)
    values = er.normalise(image).astype(float)
    smooth = ndi.gaussian_filter(values, 1.0 / scale)
    window = np.maximum(1, np.round(5.0 / scale).astype(int))
    local = ndi.uniform_filter(values, window)
    spread = np.sqrt(np.maximum(ndi.uniform_filter(values ** 2, window) - local ** 2, 0))
    gradient = np.hypot(*np.gradient(smooth, *sampling))
    p_at, q_at, log_at = p[:, rows, cols], q[:, rows, cols], log_p[:, rows, cols]
    arm_margin = log_at[new, every] - log_at[old, every]
    margin_map = np.zeros(base.shape)
    margin_map[at] = logits[new, rows, cols] - logits[old, rows, cols]
    pieces, count = ndi.label(moved, structure=EIGHT)
    size = np.bincount(pieces.ravel(), minlength=count + 1)
    mean_margin = np.bincount(pieces.ravel(), weights=margin_map.ravel(), minlength=count + 1) / np.maximum(size, 1)
    piece = pieces[at]
    direction = np.zeros((len(rows), 16))
    direction[every, old * 4 + new] = 1
    confidence = np.column_stack([
        p_at.T, q_at.T, arm_margin, margin_map[at], margin_map[at] - arm_margin, q_at.max(0),
        np.minimum(bs.edge_distance_mm(tissue, sampling)[at], FAR_MM), np.log(size[piece] * scale.prod()),
        mean_margin[piece], values[at], smooth[at], smooth[at] - local[at], spread[at], gradient[at],
        np.full(len(rows), lateral), np.full(len(rows), abs(lateral)), direction])

    fields = il.tissue_fields(tissue, sampling)
    own = np.where(new > 0, new, old)
    axis = np.zeros(2) if posterior is None else np.asarray(posterior, dtype=float)
    across = np.array([-axis[1], axis[0]])
    one = np.zeros((len(rows), 11))
    two = np.zeros((len(rows), 16))
    two[:, :4] = FAR_MM
    position = np.stack(at) * scale[:, None]
    for t in np.unique(own):
        if t not in fields:
            continue   # the refiner never creates a tissue the arm lacks in the slice
        chosen = own == t
        pixel = (rows[chosen], cols[chosen])
        d_own, _, nearest = fields[t]
        anchor = (nearest[0][pixel], nearest[1][pixel])
        parts, number = ndi.label(tissue == t, structure=EIGHT)
        part = parts[anchor] - 1
        index = np.arange(1, number + 1)
        centre = np.array(ndi.center_of_mass(tissue == t, parts, index)) * scale
        area = ndi.sum_labels(np.ones(base.shape), parts, index) * scale.prod()
        offset = position[:, chosen].T - centre[part]
        root = np.sqrt(area[part])
        # Outward normal of the structure, from the arm's own probability map.
        slope = np.stack(np.gradient(ndi.gaussian_filter(p[t], 1.0 / scale), *sampling))[:, pixel[0], pixel[1]]
        normal = -(slope / np.maximum(np.hypot(*slope), 1e-9)).T
        value_own = smooth[anchor]
        one[chosen] = np.column_stack([
            offset @ axis / root, offset @ across / root, np.abs(offset @ across) / root, normal @ axis,
            normal @ across, np.abs(normal @ across), np.log(area[part]), np.minimum(d_own[pixel], FAR_MM),
            value_own, smooth[pixel] - value_own, np.full(chosen.sum(), float(posterior is not None))])
        best = np.full(chosen.sum(), np.inf)
        block = two[chosen]
        for other, (d, v, near) in fields.items():
            if other == t:
                continue
            distance = d[pixel]
            block[:, other] = np.minimum(distance, FAR_MM)
            closer = distance < best
            best = np.minimum(best, distance)
            far_end = (near[0][pixel], near[1][pixel])
            value = smooth[far_end]
            facing = (normal * v[:, pixel[0], pixel[1]].T).sum(1) / np.maximum(distance, 1e-9)
            row = np.column_stack([
                np.minimum(distance, FAR_MM), np.minimum(distance + d_own[pixel], 2 * FAR_MM), facing,
                np.full(len(distance), float(other == 1)), np.full(len(distance), float(other == 2)),
                np.full(len(distance), float(other == 3)), value, smooth[pixel] - value, value - value_own,
                adjacent_levels(base[anchor], base[far_end]).astype(float), p[other][pixel]])
            block[closer, 4:15] = row[closer]
        foreign = np.isin(FAMILY[refined], [o for o in (1, 2, 3) if o != t])
        block[:, 15] = ndi.binary_dilation(foreign, structure=CROSS)[pixel]
        block[:, 0] = np.minimum(best, FAR_MM)
        two[chosen] = block
    return rows, cols, {"confidence": confidence, "one": one, "two": two}


def edit_gain(base, refined, target, moved):
    """First-order main Dice points of keeping each changed voxel of a case."""
    weight = bs.case_weights(base, target)
    b, r, g = base[moved], refined[moved], target[moved]
    return np.where(r == g, weight[r], -weight[r]) - np.where(b == g, weight[b], -weight[b])


# -------------------------------------------------------------- extraction ---

def extract(study, seed, args, manifest, folder):
    """Rerun the arm and the refiner of one study and write one feature file per case."""
    from levelkey.cli.score import _network_outputs, verified_spacing
    from levelkey.evaluation.scoring import OffsetLinear
    from levelkey.evaluation.volumes import prepare_validation
    from levelkey.training.engine import load_model
    from levelkey.utils import file_hash, resolve_device, seed_everything
    run = study / f"pct{args.budget}" / args.arm
    refiner_path = run.parent / "refiners" / args.refiner / "refiner.pt"
    checkpoint = run / f"{args.checkpoint}.pt"
    refined_arm = f"{args.arm}+{args.refiner}-cc"
    scored = {"base": il.load_scores(study, args.budget, args.arm, args.checkpoint, seed),
              "refined": il.load_scores(study, args.budget, refined_arm, args.checkpoint, seed)}
    digest, refiner_digest = file_hash(checkpoint), file_hash(refiner_path)
    for kind, (path, result) in scored.items():
        if result["checkpoint_sha256"] != digest:
            raise ValueError(f"{path}: scored from another checkpoint than {checkpoint}")
    if scored["refined"][1]["refiner_sha256"] != refiner_digest:
        raise ValueError(f"{refined_arm}: the saved predictions come from another refiner")
    key = json.dumps({"version": VERSION, "checkpoint": digest, "refiner": refiner_digest}, sort_keys=True)
    cases = [c["case"] for c in scored["base"][1]["cases"]]
    if {c["case"] for c in scored["refined"][1]["cases"]} != set(cases):
        raise ValueError(f"seed {seed}: the arm and the refined arm were scored on different cases")

    def ready(case):
        path = folder / f"{case}.npz"
        if not path.is_file():
            return False
        with np.load(path) as saved:
            return str(saved["key"]) == key
    if all(ready(case) for case in cases):
        print(f"seed {seed}: features found in {folder}", flush=True)
        return scored
    device = resolve_device(args.device)
    refiner, payload = er.load_refiner(refiner_path, device)
    if Path(payload["run"]).name != args.arm:
        raise ValueError(f"refiner {args.refiner} was trained on {payload['run']}, not {args.arm}")
    model, cfg, _ = load_model(checkpoint, device)
    seed_everything(cfg)
    dataset, records = prepare_validation(cfg, split="valid")
    if {r["case"] for r in records} != set(cases):
        raise ValueError(f"seed {seed}: scored cases differ from the valid slices")
    indices = {name: index for index, name in enumerate(dataset.names)}
    volume_root = Path(getattr(cfg, "volume_root", None) or Path(cfg.root_path).parent / "mha")
    linear = OffsetLinear()
    folder.mkdir(parents=True, exist_ok=True)
    model.eval()
    with torch.inference_mode():
        for record in records:
            case, axis = record["case"], record["slice_axis"]
            label = sitk.ReadImage(record["reference"])
            target = sitk.GetArrayFromImage(label).astype(np.int64)
            spacing, _ = verified_spacing(record, manifest, label)
            sampling = er.in_plane(spacing, axis)
            image = sitk.GetArrayFromImage(sitk.ReadImage(str(volume_root / "valid" / "image" / f"{case}.mha")))
            volumes = {}
            for kind, (path, result) in scored.items():
                volumes[kind] = sitk.GetArrayFromImage(
                    sitk.ReadImage(str(path / "predictions" / f"{case}.mha"))).astype(np.int64)
                rows = next(c for c in result["cases"] if c["case"] == case)["classes"]
                ed.check_counts(case, volumes[kind], target, rows)
            base, refined = volumes["base"], volumes["refined"]
            directions = il.posterior_directions(base, axis, sampling)
            count = target.shape[axis]
            places, blocks, off = [], [], 0
            for k, (scores, shape, is_logits) in enumerate(_network_outputs(
                    model, dataset, indices, record, device, args.network, cfg.eval_batch_size)):
                probabilities = scores.float().softmax(0) if is_logits else scores
                maps = linear.interpolate(probabilities, shape).transpose(1, 2)
                if record["undo_vertical_flip"]:
                    maps = maps.flip(1)
                b, r = base.take(k, axis), refined.take(k, axis)
                off += int((maps.argmax(0).cpu().numpy() != b).sum())
                tissue = er.tissue_maps(maps)
                stack = [image.take(k, axis)]
                if payload["neighbours"]:
                    stack += [image.take(max(0, k - 1), axis), image.take(min(count - 1, k + 1), axis)]
                logits = er.tissue_logits(refiner, payload, tissue, stack, sampling, device).cpu().numpy()
                off += int((logits.argmax(0)[b != r] != FAMILY[r][b != r]).sum())
                rows, cols, found = slice_features(b, r, tissue.cpu().numpy(), logits, stack[0], sampling,
                                                   directions.get(0), 2 * k / max(count - 1, 1) - 1)
                if len(rows):
                    place = np.empty((3, len(rows)), dtype=np.int64)
                    place[[a for a in range(3) if a != axis]] = rows, cols
                    place[axis] = k
                    places.append(place)
                    blocks.append(found)
            changed = int((base != refined).sum())
            if off > 1e-3 * max(changed, 1):
                raise ValueError(f"seed {seed} {case}: {off} pixels differ from the saved predictions "
                                 f"({changed} changed pixels); rerun edge_refiner.py evaluate first")
            place = np.concatenate(places, 1) if places else np.zeros((3, 0), dtype=np.int64)
            if place.shape[1] != changed:
                raise AssertionError(f"{case}: {place.shape[1]} feature rows for {changed} changed voxels")
            np.savez_compressed(folder / f"{case}.npz", key=key, place=place, axis=axis, not_reproduced=off, **{
                name: np.concatenate([f[name] for f in blocks]).astype(np.float32) if blocks
                else np.zeros((0, 1), np.float32) for name in ("confidence", "one", "two")})
            print(f"seed {seed} {case}: {changed} changed voxels", flush=True)
    return scored


# --------------------------------------------------------------- selectors ---

def shuffle_rows(block, groups, rng):
    """Rows of block swapped at random within equal groups."""
    out = block.copy()
    order = np.argsort(groups, kind="stable")
    for rows in np.split(order, np.flatnonzero(np.diff(groups[order])) + 1):
        out[rows] = block[rng.permutation(rows)]
    return out


def leave_one_out(features, gain, case, device="cpu", settings=SETTINGS):
    """Score of every edit from networks that never saw its case (keep if > 0).

    All folds are trained at once on shared batches; a fold gives its own case weight 0."""
    names = np.unique(case)
    if len(names) < 2:
        raise ValueError("leave-one-case-out needs at least two cases")
    fold = np.searchsorted(names, case)
    x = torch.as_tensor(np.asarray(features, dtype=np.float32), device=device)
    x = ((x - x.mean(0)) / x.std(0).clamp_min(1e-6)).clamp(-8, 8)     # no labels involved
    stake = np.abs(gain)
    stake = np.minimum(stake, np.percentile(stake, 99))
    stake = torch.as_tensor(stake / max(stake.mean(), 1e-12), dtype=torch.float32, device=device)
    keep = torch.as_tensor(gain > 0, dtype=torch.float32, device=device)
    fold = torch.as_tensor(fold, device=device)
    generator = torch.Generator().manual_seed(settings["seed"])
    copies, width = settings["networks"], settings["width"]
    count = len(names) * copies
    held = torch.arange(count, device=device) % len(names)
    sizes = ((x.shape[1], width), (width, width), (width, 1))
    weights = [(torch.randn(count, a, b, generator=generator) * (2 / a) ** 0.5).to(device).requires_grad_()
               for a, b in sizes]
    biases = [torch.zeros(count, 1, b, device=device, requires_grad=True) for _, b in sizes]

    def forward(batch, nets=slice(None)):
        h = torch.einsum("bi,nij->nbj", batch, weights[0][nets]) + biases[0][nets]
        for w, b in zip(weights[1:], biases[1:]):
            h = torch.baddbmm(b[nets], F.relu(h), w[nets])
        return h[..., 0]
    optimizer = torch.optim.AdamW([*weights, *biases], lr=settings["lr"], weight_decay=settings["weight_decay"])
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, settings["steps"])
    for _ in range(settings["steps"]):
        pick = torch.randint(len(x), (settings["batch"],), generator=generator).to(device)
        weight = stake[pick] * (fold[pick] != held[:, None])
        loss = F.binary_cross_entropy_with_logits(forward(x[pick]), keep[pick].expand(count, -1), reduction="none")
        loss = ((loss * weight).sum(1) / weight.sum(1).clamp_min(1e-6)).sum()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        schedule.step()
    out = np.zeros(len(gain))
    with torch.inference_mode():
        for f in range(len(names)):
            rows = torch.nonzero(fold == f)[:, 0]
            nets = torch.nonzero(held == f)[:, 0]
            for part in rows.split(65536):
                out[part.cpu().numpy()] = forward(x[part], nets).mean(0).cpu().numpy()
    return out


def select_all(blocks, gain, case, device="cpu", settings=SETTINGS):
    """{selector: score per edit}; blocks: {"confidence", "one", "two"} -> [edits, features]."""
    c, one, two = blocks["confidence"], blocks["one"], blocks["two"]
    direction = c[:, -16:].argmax(1)
    groups = np.unique(case, return_inverse=True)[1] * 16 + direction
    swapped = shuffle_rows(two, groups, np.random.default_rng(settings["seed"]))
    inputs = {"confidence": [c], "one_side": [c, one], "two_sides": [c, one, two], "shuffled": [c, one, swapped]}
    return {name: leave_one_out(np.concatenate(parts, 1), gain, case, device, settings)
            for name, parts in inputs.items()}


# ---------------------------------------------------------------- decision ---

def decide(gain, gain_ci, by_seed, hd95_change, control_ci):
    """go / control (gain, but not from the other structure) / stop."""
    if not (gain >= CRITERIA["dice_gain_min"] and gain_ci[0] > 0 and min(by_seed) > 0
            and hd95_change <= CRITERIA["hd95_increase_max"]):
        return "stop"
    return "go" if control_ci[0] > 0 else "control"


VERDICTS = {
    "go": "通过：对侧结构的信息能帮助选择，可以进入第 4 步的小模块。这还不说明需要文本。",
    "control": "不通过：总增益够了，但打乱对侧信息后也差不多，增益不是来自双向关系。",
    "stop": "不通过：加入两侧结构后，没有达到预设的增益。停止用双向关系做选择。",
}


# --------------------------------------------------------------------- run ---

def run_seed(seed, study, args, manifest, folder):
    """{case: {method: {"dice", "hd95"}}} and per-case edit counts of one seed."""
    from levelkey.evaluation.scoring import case_rows, mean
    from levelkey.utils import resolve_device
    scored = extract(study, seed, args, manifest, folder)
    config = ed.study_config(study, args.budget, [args.arm])
    volume_root = Path(config.get("volume_root") or Path(config["root_path"]).parent / "mha")
    cases = [c["case"] for c in scored["base"][1]["cases"]]
    volumes, blocks, gains, owner, missed = {}, {"confidence": [], "one": [], "two": []}, [], [], 0
    for case in cases:
        target = sitk.GetArrayFromImage(sitk.ReadImage(str(volume_root / "valid" / "label" / f"{case}.mha"))).astype(np.int64)
        base, refined = (sitk.GetArrayFromImage(sitk.ReadImage(str(scored[k][0] / "predictions" / f"{case}.mha"))).astype(np.int64)
                         for k in ("base", "refined"))
        with np.load(folder / f"{case}.npz") as saved:
            place, axis = tuple(saved["place"]), int(saved["axis"])
            missed += int(saved["not_reproduced"])
            if len(place[0]) != int((base != refined).sum()) or (base[place] == refined[place]).any():
                raise ValueError(f"seed {seed} {case}: stored features do not match the predictions")
            if len(place[0]):
                for name in blocks:
                    blocks[name].append(saved[name])
        volumes[case] = (target, base, refined, place, axis)
        gains.append(edit_gain(base, refined, target, place))
        owner += [case] * len(place[0])
    gain, owner = np.concatenate(gains), np.array(owner)
    device = resolve_device(args.device) if torch.cuda.is_available() else "cpu"
    torch.use_deterministic_algorithms(True, warn_only=True)
    scores = select_all({k: np.concatenate(v) for k, v in blocks.items()}, gain, owner, device)
    out = {}
    for case, (target, base, refined, place, axis) in volumes.items():
        rows = {k: next(c for c in scored[k][1]["per_case"] if c["case"] == case) for k in ("base", "refined")}
        spacing = next(c for c in scored["base"][1]["cases"] if c["case"] == case)["spacing_zyx_mm"]
        weight = bs.case_weights(base, target)
        perfect = il.select(base, refined, target, weight, axis, spacing, il.CRITERIA["gap_mm"])[0]["perfect"]
        entry = {k: {"dice": bs.main_dice(v, target), "hd95": rows[k]["hd95_mm"]}
                 for k, v in (("base", base), ("refined", refined))}
        entry["perfect"] = {"dice": bs.main_dice(perfect, target), "hd95": None}
        entry["refined_gap"] = {"dice": bs.main_dice(il.open_gap(refined, axis), target), "hd95": None}
        for name in SELECTORS:
            kept = scores[name][owner == case] > 0
            chosen = base.copy()
            index = tuple(p[kept] for p in place)
            chosen[index] = refined[index]
            entry[name] = {"dice": bs.main_dice(chosen, target), "kept": float(kept.mean()) if len(kept) else None,
                           "hd95": mean(r["hd95_mm"] for r in case_rows(chosen, target, spacing))}
        out[case] = entry
        print(f"seed {seed} {case}: scored", flush=True)
    return out, missed


def summarise(results):
    from levelkey.evaluation.scoring import bootstrap
    seeds, cases = list(results), list(next(iter(results.values())))
    methods = ("base", "refined", "refined_gap", *SELECTORS, "perfect")
    dice = {m: np.array([[results[s][c][m]["dice"] for c in cases] for s in seeds]) for m in methods}

    def hd95(method):
        values = [[results[s][c][method]["hd95"] for c in cases] for s in seeds]
        return np.array([[np.nan if v is None else v for v in row] for row in values], dtype=float)
    distance = {m: hd95(m) for m in methods}

    def compare(first, second):
        diff = dice[first] - dice[second]
        case_mean = diff.mean(0)
        return {"mean": float(diff.mean()), "by_seed": diff.mean(1).tolist(), "ci": bootstrap(case_mean),
                "better": int((case_mean > 0).sum()), "worse": int((case_mean < 0).sum())}
    room = dice["perfect"].mean() - dice["refined"].mean()
    out = {"seeds": seeds, "cases": cases, "dice": {m: dice[m].mean(1) for m in methods},
           "hd95": {m: np.nanmean(distance[m], 1) if np.isfinite(distance[m]).any() else None for m in methods},
           "against_refined": {m: compare(m, "refined") for m in methods if m != "refined"},
           "captured": {m: float((dice[m].mean() - dice["refined"].mean()) / room) if room > 0 else None for m in SELECTORS},
           "kept": {m: float(np.mean([results[s][c][m]["kept"] for s in seeds for c in cases
                                      if results[s][c][m]["kept"] is not None])) for m in SELECTORS},
           "steps": {"one_side - confidence": compare("one_side", "confidence"),
                     "two_sides - one_side": compare("two_sides", "one_side"),
                     "two_sides - confidence": compare("two_sides", "confidence"),
                     "two_sides - shuffled": compare("two_sides", "shuffled")},
           "per_case": {m: dice[m].mean(0) for m in methods}}
    out["hd95_change"] = float(np.nanmean(distance["two_sides"] - distance["confidence"]))
    main = out["steps"]["two_sides - confidence"]
    out["decision"] = decide(main["mean"], main["ci"], main["by_seed"], out["hd95_change"],
                             out["steps"]["two_sides - shuffled"]["ci"])
    return out


def report(s, arm, refiner, checkpoint, missed):
    def signed(row):
        return f"{row['mean']:+.2f} [{row['ci'][0]:+.2f}, {row['ci'][1]:+.2f}]"
    head = " | ".join(f"seed {x}" for x in s["seeds"])
    width = len(s["seeds"])
    lines = [f"# 第 3 步：关系信息能不能选对改动（{arm}+{refiner}-cc，{checkpoint}.pt，{len(s['cases'])} 例验证病例）", "",
             "每个种子按病例留一训练小选择器，逐像素决定保留或拒绝边缘细化的改动。单位为主 Dice 点，"
             "区间按病例重抽样，先对种子取平均。没有用文本。", "", "## 结论", "", f"- {VERDICTS[s['decision']]}"]
    chosen = s["against_refined"]["confidence"]
    lines.append("- 只看置信度的选择" + ("比全部接受更好" if chosen["ci"][0] > 0 else "没有明确好过全部接受")
                 + f"：{signed(chosen)}。")
    lines += ["", "## 各做法", "", f"| 做法 | {head} | 平均 Dice | 相对现有细化 [95% 区间] | 占完美选择空间 | 保留改动 | HD95（mm） |",
              "|---|" + "---:|" * (width + 5)]
    for m, name in NAMES.items():
        against = "–" if m == "refined" else signed(s["against_refined"][m])
        captured = f"{100 * s['captured'][m]:.0f}%" if s["captured"].get(m) is not None else "–"
        kept = f"{100 * s['kept'][m]:.0f}%" if m in s["kept"] else "–"
        far = "–" if s["hd95"][m] is None else f"{np.mean(s['hd95'][m]):.2f}"
        lines.append(f"| {name} | " + " | ".join(f"{v:.2f}" for v in s["dice"][m])
                     + f" | {np.mean(s['dice'][m]):.2f} | {against} | {captured} | {kept} | {far} |")
    lines += ["", "## 逐项增益", "", f"| 比较 | {head} | 平均 [95% 区间] | 变好/变差病例 |", "|---|" + "---:|" * (width + 2)]
    names = {"one_side - confidence": "单侧 − 置信度", "two_sides - one_side": "双侧 − 单侧",
             "two_sides - confidence": "双侧 − 置信度（用于判定）", "two_sides - shuffled": "双侧 − 打乱（用于判定）"}
    for key, name in names.items():
        row = s["steps"][key]
        lines.append(f"| {name} | " + " | ".join(f"{v:+.2f}" for v in row["by_seed"])
                     + f" | {signed(row)} | {row['better']}/{row['worse']} |")
    lines += ["", f"HD95 变化（双侧 − 置信度）：{s['hd95_change']:+.2f} mm。", "",
              f"预设标准：双侧 − 置信度 ≥ {CRITERIA['dice_gain_min']:g} 点，区间下界 > 0，每个种子都 > 0，HD95 增加不超过 "
              f"{CRITERIA['hd95_increase_max']:g} mm，并且双侧 − 打乱的区间下界 > 0。", "",
              "## 每例（三种子平均 Dice）" if width == 3 else "## 每例（种子平均 Dice）", "",
              "| 病例 | 现有细化 | 只看置信度 | 双侧 | 打乱 | 完美选择 |", "|---|---:|---:|---:|---:|---:|"]
    for i, case in enumerate(s["cases"]):
        lines.append(f"| {case} | " + " | ".join(f"{s['per_case'][m][i]:.2f}" for m in
                                                 ("refined", "confidence", "two_sides", "shuffled", "perfect")) + " |")
    lines += ["", "## 读数限制", "",
              "- 选择器用 20 例完整标注的验证病例训练，比真实模块能用的 17 例标注训练病例条件更好。不通过更可信，通过则偏乐观。",
              "- 关系用几何和图像强度描述。通过也不说明需要文本。",
              f"- 重新推理时有 {missed} 个像素与保存的预测不一致（允许不超过改动像素的千分之一）。"]
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--study", type=il.study_argument, action="append", required=True, metavar="SEED=DIRECTORY")
    parser.add_argument("--budget", type=int, choices=(10, 20), required=True)
    parser.add_argument("--arm", default="JOINT-pos-TA-K0")
    parser.add_argument("--refiner", default="edge-k0", help="refiner name given to edge_refiner.py train")
    parser.add_argument("--checkpoint", choices=("last", "best"), required=True)
    parser.add_argument("--geometry-manifest", type=Path, default=ROOT / "data/spider_image_geometry_manifest.json")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    args.network = "teacher1"
    studies = dict(args.study)
    if len(studies) != len(args.study) or len(set(studies.values())) != len(studies):
        parser.error("every seed needs its own --study directory")
    manifest = ed.read_json(args.geometry_manifest)
    results, missed = {}, 0
    for seed, study in studies.items():
        results[seed], count = run_seed(seed, study, args, manifest, args.output_dir / "features" / f"seed{seed}")
        missed += count
    if len({tuple(r) for r in results.values()}) != 1:
        raise ValueError("Scored cases differ between the studies")
    summary = summarise(results)
    text = report(summary, args.arm, args.refiner, args.checkpoint, missed)
    (args.output_dir / "report.md").write_text(text)
    (args.output_dir / "selector.json").write_text(json.dumps(bs.to_json(
        {"criteria": CRITERIA, "settings": SETTINGS, "summary": summary, "results": results})))
    print(text)
    print(f"Files: {args.output_dir}")


if __name__ == "__main__":
    main()

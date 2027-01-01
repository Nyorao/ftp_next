"""Where do an arm's lost Dice points go? Numbering, whole structures, far errors, or boundaries.

    python tools/error_decomposition.py --study "$STUDY" --budget 10 \
        --geometry-manifest "$SPIDER_DIR/spider_image_geometry_manifest.json" [--arms MT JOINT-pos-TA]

Reads the predictions that scripts/score.py saved
(<study>/evaluation/<checkpoint>_valid[_offset_linear]/pctXX/<arm>/predictions/*.mha; pass the same
--upsample as score.py), the native label
volumes, and the frozen-A cache manifest (only to locate the anchor slice). No GPU, no
checkpoint. Prints and writes <study>/evaluation/<checkpoint>_valid/pctXX/error_decomposition.md.

Main Dice (case mean over GT-present classes, then mean over cases) loses
100 - Dice points. For class c, 1 - Dice_c = (FP_c + FN_c) / (|GT_c| + |pred_c|), so every
wrong voxel (pred p != GT g) is split exactly: its FN side goes to class g, its FP side
to class p (only while p is GT-present; other classes are not in main Dice). Each side
gets one category, first match wins, all in the 2D sagittal slice:

  numbering   p and g are the same tissue (vertebra or disc) at different levels
  structure   FN side: the GT component of g's tissue has no voxel predicted as that
              tissue (whole structure missed); FP side: the predicted component of p's
              tissue touches no GT voxel of that tissue (whole spurious structure)
  boundary    within --band native pixels of a GT label edge (any label change)
  far         the rest: partial errors more than --band pixels from any GT edge

The points add up exactly to 100 - Dice per arm (asserted), and the counts must match the
arm's results.json (asserted). Rows are also split by the slice's distance from the
frozen-A anchor slice (max predicted canal; the reference slice of JOINT-pos), so that
lateral errors show up. The ceiling row pushes the GT through the same 224 round trip
(score.py's ceiling_<size>, same --upsample): what the conversion alone costs and where.

How to read it: a coarse region prior (where each class lies) can only fix "structure" and
"far" points; finer resolution or boundary refinement targets "boundary" beyond the
ceiling's own boundary loss; "numbering" is the level-assignment problem.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import SimpleITK as sitk
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from levelkey.data.reference_cache import group_names, select_reference  # noqa: E402
from levelkey.data.volume import group_complete_slices  # noqa: E402

FAMILY = np.array([0] + [1] * 9 + [2] + [3] * 9)
TISSUE_NAMES = ("vertebra", "canal", "disc")
SIDES = ("FN", "FP")
# Distance edges (native pixels) for the non-numbering, non-structure voxels; --band picks one.
EDGES = (1, 2, 3, 5, 8)
CATEGORIES = ("numbering", "structure") + tuple(f"d<={e}" for e in EDGES) + (f"d>{EDGES[-1]}",)
BINS = ("0-5mm", "5-15mm", ">15mm")
EIGHT = np.ones((3, 3), dtype=bool)
SHAPE = (len(SIDES), len(CATEGORIES), len(BINS), 20)


def distance_bin(mm):
    return 0 if mm <= 5 else 1 if mm <= 15 else 2


def label_edges(labels):
    """Both sides of in-plane label changes under 4-connectivity."""
    edge = np.zeros(labels.shape, dtype=bool)
    rows, cols = labels[1:] != labels[:-1], labels[:, 1:] != labels[:, :-1]
    edge[1:] |= rows
    edge[:-1] |= rows
    edge[:, 1:] |= cols
    edge[:, :-1] |= cols
    return edge


def edge_distance(gt):
    """In-plane distance (native pixels) of every pixel to the nearest GT label edge."""
    edge = label_edges(gt)
    if not edge.any():
        return np.full(gt.shape, np.inf)
    return ndi.distance_transform_edt(~edge)


def unmatched(source, other):
    """Voxels of source-tissue 2D components that share no voxel with the same tissue in other."""
    out = np.zeros(source.shape, dtype=bool)
    for tissue in (1, 2, 3):
        mask = source == tissue
        if not mask.any():
            continue
        components, n = ndi.label(mask, structure=EIGHT)
        touched = np.bincount(components[other == tissue], minlength=n + 1) > 0
        touched[0] = True
        out |= ~touched[components]
    return out


def decompose_case(prediction, target, slice_axis, slice_mm, anchor):
    """Lost Dice of one case: (SIDES, CATEGORIES, BINS, class) in Dice points of that case.

    Returns (loss, dice_points, gt_fg_per_bin). loss.sum() == 100 - dice_points.
    """
    if prediction.shape != target.shape:
        raise ValueError("prediction and target shapes differ")
    gt_counts = np.bincount(target.ravel(), minlength=20)
    pred_counts = np.bincount(prediction.ravel(), minlength=20)
    intersection = np.bincount(target[prediction == target].ravel(), minlength=20)
    present = np.flatnonzero(gt_counts[1:]) + 1
    if not len(present):
        raise ValueError("case without foreground")
    denominator = (gt_counts + pred_counts).astype(np.float64)
    weight = np.zeros(20)
    weight[present] = 100.0 / (denominator[present] * len(present))
    dice = float(np.mean(2 * intersection[present] / denominator[present])) * 100
    loss = np.zeros(SHAPE)
    gt_fg = np.zeros(len(BINS), dtype=np.int64)
    for index in range(target.shape[slice_axis]):
        gt = np.take(target, index, axis=slice_axis).astype(np.int64)
        pred = np.take(prediction, index, axis=slice_axis).astype(np.int64)
        b = distance_bin(abs(index - anchor) * slice_mm)
        gt_fg[b] += int((gt > 0).sum())
        wrong = gt != pred
        if not wrong.any():
            continue
        tg, tp = FAMILY[gt], FAMILY[pred]
        distance = edge_distance(gt)
        level = (tg == tp) & (tg > 0)
        far_category = len(CATEGORIES) - 1
        band = np.searchsorted(np.asarray(EDGES, dtype=float), distance, side="left") + 2
        band = np.minimum(band, far_category)
        for side, (cls, structure) in enumerate(((gt, unmatched(tg, tp)), (pred, unmatched(tp, tg)))):
            mask = wrong & (cls > 0)
            if not mask.any():
                continue
            category = np.where(level, 0, np.where(structure, 1, band))[mask]
            classes = cls[mask]
            np.add.at(loss[side, :, b, :], (category, classes), weight[classes])
    return loss, dice, gt_fg


# ---------------------------------------------------------------- study I/O ---

def read_json(path):
    return json.loads(Path(path).read_text())


def native_slices(png_root, split):
    names = sorted(p.name for p in (Path(png_root) / split / "image").glob("*.png"))
    if not names:
        raise FileNotFoundError(f"no PNG images in {Path(png_root) / split / 'image'}")
    return group_complete_slices(names)


def anchors_from_cache(cache_dir, groups):
    manifest = read_json(Path(cache_dir) / "valid" / "manifest.json")
    cached = group_names(sorted(manifest["slices"]))
    out = {}
    for case, names in groups.items():
        if cached.get(case) != names:
            raise ValueError(f"{case}: cache slice list differs from the PNG slices")
        out[case] = select_reference([manifest["slices"][name] for name in names])
    return out


def find_cache(study, budget, arms, explicit):
    if explicit:
        return Path(explicit)
    for arm in arms:
        config = study / f"pct{budget}" / arm / "config.json"
        if config.exists():
            value = read_json(config).get("reference_cache")
            if value:
                return Path(value)
    return study / f"pct{budget}" / "cache"


def study_config(study, budget, arms):
    """config.json of the first listed arm that is a training run (a derived arm such as
    <arm>+edge from tools/edge_refiner.py has predictions and results.json but no run)."""
    for arm in arms:
        path = study / f"pct{budget}" / arm / "config.json"
        if path.exists():
            return read_json(path)
    raise FileNotFoundError(f"no config.json under {study / f'pct{budget}'} for any of {arms}")


def check_counts(case, prediction, target, expected):
    gt_counts = np.bincount(target.ravel(), minlength=20)
    pred_counts = np.bincount(prediction.ravel(), minlength=20)
    intersection = np.bincount(target[prediction == target].ravel(), minlength=20)
    for row in expected:
        c = row["class_id"]
        got = (int(gt_counts[c]), int(pred_counts[c]), int(intersection[c]))
        want = (row["gt_voxels"], row["pred_voxels"], row["intersection_voxels"])
        if got != want:
            raise ValueError(f"{case} class {c}: voxel counts {got} differ from results.json {want}; "
                             "the saved prediction is not the scored one")


def absent_class_voxels(prediction, target):
    gt = np.bincount(target.ravel(), minlength=20)
    pred = np.bincount(prediction.ravel(), minlength=20)
    absent = (gt == 0) & (pred > 0)
    absent[0] = False
    return int(pred[absent].sum()), int(absent.sum())


def run_study(args):
    from levelkey.cli.score import ceiling_case, verified_spacing
    from levelkey.evaluation.volumes import _audit_raw_case
    study = args.study.resolve()
    root = study / "evaluation" / (f"{args.checkpoint}_valid"
                                   + ("" if args.upsample == "nearest" else f"_{args.upsample}"))
    evaluation = root / f"pct{args.budget}"
    if not evaluation.is_dir():
        raise FileNotFoundError(f"{evaluation} missing: run scripts/score.py on this study first")
    arms = args.arms or sorted(p.parent.name for p in evaluation.glob("*/results.json"))
    for arm in arms:
        if not (evaluation / arm / "predictions").is_dir():
            raise FileNotFoundError(f"{evaluation / arm / 'predictions'} missing: score.py was run with "
                                    "--no-predictions, or the arm was not scored")
    config = study_config(study, args.budget, arms)
    png_root = Path(config["root_path"])
    volume_root = Path(config.get("volume_root") or png_root.parent / "mha")
    groups = native_slices(png_root, "valid")
    anchors = anchors_from_cache(find_cache(study, args.budget, arms, args.cache), groups)
    manifest = read_json(args.geometry_manifest)
    results = {arm: {c["case"]: c for c in read_json(evaluation / arm / "results.json")["cases"]} for arm in arms}
    ceiling_path = root / f"ceiling_{config['image_size']}" / "results.json"
    ceiling_expected = ({c["case"]: c for c in read_json(ceiling_path)["cases"]}
                        if ceiling_path.exists() else None)
    sources = ["ceiling", *arms]
    out = {s: {"loss": np.zeros(SHAPE), "dice": [], "cases": {}, "absent": [0, 0]} for s in sources}
    gt_fg_total = np.zeros(len(BINS), dtype=np.int64)
    for case, names in groups.items():
        record = _audit_raw_case(png_root, volume_root, "valid", case, names)
        image = sitk.ReadImage(record["reference"])
        target = sitk.GetArrayFromImage(image)
        spacing, _ = verified_spacing(record, manifest, image)
        slice_mm = float(spacing[record["slice_axis"]])
        volumes = {"ceiling": ceiling_case(SimpleNamespace(root=png_root / "valid"), record,
                                           config["image_size"], args.upsample)}
        if ceiling_expected is not None:
            check_counts(case, volumes["ceiling"], target, ceiling_expected[case]["classes"])
        for arm in arms:
            if case not in results[arm]:
                raise ValueError(f"{arm}: {case} not in results.json")
            volumes[arm] = sitk.GetArrayFromImage(sitk.ReadImage(str(evaluation / arm / "predictions" / f"{case}.mha")))
            check_counts(case, volumes[arm], target, results[arm][case]["classes"])
        for source, prediction in volumes.items():
            loss, dice, gt_fg = decompose_case(prediction, target, record["slice_axis"], slice_mm, anchors[case])
            if not np.isclose(loss.sum(), 100 - dice, atol=1e-6):
                raise AssertionError(f"{source} {case}: decomposition {loss.sum():.6f} != {100 - dice:.6f}")
            entry = out[source]
            entry["loss"] += loss
            entry["dice"].append(dice)
            entry["cases"][case] = {"dice": dice, "loss": loss}
            voxels, pairs = absent_class_voxels(prediction, target)
            entry["absent"][0] += voxels
            entry["absent"][1] += pairs
        gt_fg_total += gt_fg
        print(f"{case}: anchor slice {anchors[case]} of {len(names)}, slice spacing {slice_mm:.2f} mm", flush=True)
    n = len(groups)
    for source in sources:
        out[source]["loss"] /= n
        dice = float(np.mean(out[source]["dice"]))
        if not np.isclose(out[source]["loss"].sum(), 100 - dice, atol=1e-6):
            raise AssertionError(f"{source}: overall decomposition does not add up")
        out[source]["mean_dice"] = dice
    for arm in arms:
        reported = 100 * read_json(evaluation / arm / "results.json")["overall"]["dice"]
        if not np.isclose(reported, out[arm]["mean_dice"], atol=1e-6):
            raise AssertionError(f"{arm}: Dice {out[arm]['mean_dice']:.6f} != results.json {reported:.6f}")
    return out, sources, gt_fg_total, evaluation


# ------------------------------------------------------------------- report ---

def split(loss, band):
    """(numbering, structure, boundary <= band, far > band) points from a (CATEGORIES, ...) array."""
    cut = 2 + EDGES.index(band) + 1
    return (loss[0].sum(), loss[1].sum(), loss[2:cut].sum(), loss[cut:].sum())


def fmt(value, digits=2):
    return "–" if value is None else f"{value:.{digits}f}"


def report(out, sources, gt_fg_total, band, top, upsample="nearest"):
    head = "| source | Dice | lost | numbering | structure | boundary | far |"
    rule = "|---|---:|---:|---:|---:|---:|---:|"
    lines = [f"# Error decomposition (band = {band} native px, upsample = {upsample})", "",
             "Lost Dice points = 100 - Dice; columns add up to it. structure = whole 2D structures missed "
             "or spurious; far = partial errors beyond the band. ceiling = GT through the 224 round trip.", "",
             "## Overall", "", head, rule]
    for s in sources:
        loss = out[s]["loss"].sum(axis=(0, 2, 3))
        parts = split(loss, band)
        lines.append(f"| {s} | {fmt(out[s]['mean_dice'])} | {fmt(sum(parts))} | "
                     + " | ".join(fmt(p) for p in parts) + " |")
    lines += ["", "FN / FP sides (numbering, structure, boundary, far):", ""]
    for s in sources:
        sides = [split(out[s]["loss"][i].sum(axis=(1, 2)), band) for i in range(2)]
        lines.append(f"- {s}: FN " + " / ".join(fmt(p) for p in sides[0])
                     + "; FP " + " / ".join(fmt(p) for p in sides[1]))
    lines += ["", "Predicted classes absent from GT (not in main Dice): "
              + "; ".join(f"{s} {out[s]['absent'][1]} pairs / {out[s]['absent'][0]} voxels" for s in sources), ""]

    share = 100 * gt_fg_total / gt_fg_total.sum()
    lines += ["## By distance from the anchor slice", "",
              "GT foreground share per bin: " + ", ".join(f"{b} {fmt(v, 1)}%" for b, v in zip(BINS, share)), "",
              "| source | bin | lost | numbering | structure | boundary | far |", "|---|---|---:|---:|---:|---:|---:|"]
    for s in sources:
        for i, b in enumerate(BINS):
            parts = split(out[s]["loss"][:, :, i].sum(axis=(0, 2)), band)
            lines.append(f"| {s} | {b} | {fmt(sum(parts))} | " + " | ".join(fmt(p) for p in parts) + " |")

    lines += ["", "## By tissue", "", "| source | tissue | lost | numbering | structure | boundary | far |",
              "|---|---|---:|---:|---:|---:|---:|"]
    for s in sources:
        for t, name in enumerate(TISSUE_NAMES, 1):
            loss = out[s]["loss"][..., FAMILY == t].sum(axis=(0, 2, 3))
            parts = split(loss, band)
            lines.append(f"| {s} | {name} | {fmt(sum(parts))} | " + " | ".join(fmt(p) for p in parts) + " |")

    lines += ["", "## Boundary share vs band", "",
              "Points within each band (non-numbering, non-structure voxels):", "",
              "| source | " + " | ".join(f"<= {e} px" for e in EDGES) + f" | > {EDGES[-1]} px |",
              "|---|" + "---:|" * (len(EDGES) + 1)]
    for s in sources:
        cum = np.cumsum(out[s]["loss"].sum(axis=(0, 2, 3))[2:])
        lines.append(f"| {s} | " + " | ".join(fmt(v) for v in cum[:-1]) + f" | {fmt(cum[-1] - cum[-2])} |")

    lines += ["", f"## Cases with the most structure + far points (top {top} per arm)", "",
              "Points are within that case (case Dice + lost = 100).", "",
              "| source | case | Dice | numbering | structure | boundary | far | structure+far >15mm |",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
    for s in sources[1:]:
        rows = []
        for case, entry in out[s]["cases"].items():
            parts = split(entry["loss"].sum(axis=(0, 2, 3)), band)
            lateral = split(entry["loss"][:, :, 2].sum(axis=(0, 2)), band)
            rows.append((parts[1] + parts[3], case, entry["dice"], parts, lateral[1] + lateral[3]))
        for _, case, dice, parts, lateral in sorted(rows, reverse=True)[:top]:
            lines.append(f"| {s} | {case} | {fmt(dice)} | " + " | ".join(fmt(p) for p in parts)
                         + f" | {fmt(lateral)} |")
    return lines


def to_json(out, sources, gt_fg_total, band):
    data = {"band_px": band, "categories": CATEGORIES, "bins": BINS, "sides": SIDES,
            "gt_foreground_voxels_per_bin": gt_fg_total.tolist(), "sources": {}}
    for s in sources:
        data["sources"][s] = {
            "dice": out[s]["mean_dice"], "absent_class_pairs": out[s]["absent"][1],
            "absent_class_voxels": out[s]["absent"][0],
            "loss_side_category_bin_class": out[s]["loss"].tolist(),
            "per_case": {c: {"dice": e["dice"], "loss_category": e["loss"].sum(axis=(0, 2, 3)).tolist()}
                         for c, e in out[s]["cases"].items()}}
    return data


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--budget", type=int, choices=(10, 20), required=True)
    parser.add_argument("--arms", nargs="+", help="arms under evaluation/<ckpt>_valid/pctXX (default: all scored)")
    parser.add_argument("--checkpoint", choices=("last", "best"), default="last")
    parser.add_argument("--upsample", choices=("nearest", "offset_linear"), default="offset_linear",
                        help="which score.py evaluation to read (same flag as score.py)")
    parser.add_argument("--band", type=int, choices=EDGES, default=3, help="boundary band in native pixels")
    parser.add_argument("--cache", help="frozen-A cache dir (default: an arm's reference_cache, else pctXX/cache)")
    parser.add_argument("--geometry-manifest", type=Path, default=ROOT / "data/spider_image_geometry_manifest.json")
    parser.add_argument("--top", type=int, default=6)
    args = parser.parse_args(argv)
    out, sources, gt_fg_total, evaluation = run_study(args)
    lines = report(out, sources, gt_fg_total, args.band, args.top, args.upsample)
    text = "\n".join(lines) + "\n"
    (evaluation / "error_decomposition.md").write_text(text)
    (evaluation / "error_decomposition.json").write_text(json.dumps(to_json(out, sources, gt_fg_total, args.band)))
    print(text)
    print(f"Written: {evaluation / 'error_decomposition.md'}")


if __name__ == "__main__":
    main()

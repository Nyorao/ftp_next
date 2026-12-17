"""Where do the boundary errors come from? Zero-training readouts before any detail module.

    python tools/boundary_sources.py --study "$STUDY" --budget 10 --upsample offset_linear \
        --geometry-manifest "$SPIDER_DIR/spider_image_geometry_manifest.json" [--arms MT A JOINT-pos-TA]

CPU only, no checkpoint. Reads what error_decomposition.py reads (score.py's saved
predictions under <study>/evaluation/<ckpt>_valid[_offset_linear]/pctXX/<arm>/predictions,
the native valid labels, the frozen-A cache manifest for the anchor slice), the native
valid images (mha/valid/image) and the valid_step_*.json files each arm's training wrote.
Writes boundary_sources.{md,json} next to score.py's output.

"own" = arm minus ceiling (GT through the same 224 round trip), as in error_decomposition.
Wrong voxels are classified exactly as there (numbering, structure, boundary, far), except
that the boundary band is in millimetres (--band-mm, in-plane distance to a GT label edge).

S1 creep        Predicted / GT voxels per tissue on the valid cases at every training-time
                validation step (the log's own upsampling: nearest before 2026-12-11, offset_linear
                after; teacher1 and student1), plus voxels moved
                from GT background into foreground vs from foreground into background. Steps
                before the pseudo-label warm-up show the supervised loss alone.
S2 interfaces   Own boundary points by (GT tissue -> predicted tissue): into background,
                out of background, and between foreground tissues (disc/vertebra endplates,
                canal walls). A background scale can only move the background interfaces.
S3 offset       Uniform offset in mm that explains the net boundary area of each tissue
                against background (band FP - band FN area over the GT perimeter), per case
                sign, per class, and Spearman(class offset, class size) for the soft-Dice
                small-structure bias.
S4 position     Own boundary points by distance from the anchor slice and by the image
                gradient tercile (per case) of the nearest GT edge.
S5 neighbours   In each arm's own predicted-edge band of every interior slice, labels are
                replaced by the consensus of slices i-1 and i+1 where those two agree:
                GT neighbours (oracle: does neighbour information exist at all?) and the
                arm's own neighbours (a deployable vote). Main Dice change with a case
                bootstrap CI.

Pre-set readings (written before any real result) are printed at the end of the report.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import SimpleITK as sitk
from scipy import ndimage as ndi
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import error_decomposition as ed  # noqa: E402

FAMILY = ed.FAMILY
TISSUES = ("background", "vertebra", "canal", "disc")
BINS = ed.BINS
TERCILES = ("low", "mid", "high")
# Perimeters are Manhattan lengths: exact for edges along the image axes, up to sqrt(2) too long
# for 45-degree edges, so offsets are exact or underestimated (never inflated).
FG_PAIRS = ((1, 3), (1, 2), (3, 2))  # a->b = a pushes into b; b->a is its negative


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


def edge_distance_mm(labels, sampling, indices=False):
    """In-plane distance (mm) of every pixel to the nearest label edge (and that edge pixel)."""
    edge = label_edges(labels)
    if not edge.any():
        if indices:
            return np.full(labels.shape, np.inf), None
        return np.full(labels.shape, np.inf)
    return ndi.distance_transform_edt(~edge, sampling=sampling, return_indices=indices)


def pair_perimeter_mm(tissue, a, b, sampling):
    """Manhattan length (mm) of the 4-neighbour boundary between tissue a and tissue b."""
    sy, sx = sampling
    total = 0.0
    for first, second, length in ((tissue[1:], tissue[:-1], sx), (tissue[:, 1:], tissue[:, :-1], sy)):
        total += length * int((((first == a) & (second == b)) | ((first == b) & (second == a))).sum())
    return total


# ------------------------------------------------------------ per-slice core ---

def classify(gt, pred, distance, band_mm):
    """Boolean masks of the four error categories of error_decomposition, band in mm.

    Returns (wrong, numbering, structure_fn, structure_fp, boundary). The structure test is
    per side (FN: GT component missed; FP: predicted component spurious)."""
    tg, tp = FAMILY[gt], FAMILY[pred]
    wrong = gt != pred
    numbering = wrong & (tg == tp) & (tg > 0)
    structure_fn = wrong & ~numbering & ed.unmatched(tg, tp)
    structure_fp = wrong & ~numbering & ed.unmatched(tp, tg)
    near = distance <= band_mm
    return wrong, numbering, structure_fn, structure_fp, near


def slice_stats(gt, pred, sampling, band_mm, weight, edge_contrast=None, tercile_edges=None):
    """Own-loss ingredients of one sagittal slice.

    weight[c] = Dice points of one wrong voxel side of class c in this case (0 for classes
    absent from GT). Returns a dict of arrays; all point values add to the boundary category
    of error_decomposition when band_mm matches its band.
    """
    distance, nearest = edge_distance_mm(gt, sampling, indices=True)
    wrong, numbering, s_fn, s_fp, near = classify(gt, pred, distance, band_mm)
    tg, tp = FAMILY[gt], FAMILY[pred]
    out = {"interface": np.zeros((4, 4)), "net_bg": np.zeros((2, 4)), "net_pair": np.zeros(len(FG_PAIRS)),
           "class_net_bg": np.zeros(20), "tercile": np.zeros(3), "categories": np.zeros(4)}
    # FN side: GT class loses the voxel; FP side: predicted class gains it.
    fn_all, fp_all = wrong & (gt > 0), wrong & (pred > 0)
    fn_side = fn_all & ~numbering & ~s_fn & near
    fp_side = fp_all & ~numbering & ~s_fp & near
    # numbering / structure / boundary / far, exactly as error_decomposition (band in mm).
    for index, (fn_mask, fp_mask) in enumerate((
            (fn_all & numbering, fp_all & numbering),
            (fn_all & ~numbering & s_fn, fp_all & ~numbering & s_fp),
            (fn_side, fp_side),
            (fn_all & ~numbering & ~s_fn & ~near, fp_all & ~numbering & ~s_fp & ~near))):
        out["categories"][index] = weight[gt[fn_mask]].sum() + weight[pred[fp_mask]].sum()
    np.add.at(out["interface"], (tg[fn_side], tp[fn_side]), weight[gt[fn_side]])
    np.add.at(out["interface"], (tg[fp_side], tp[fp_side]), weight[pred[fp_side]])
    area = sampling[0] * sampling[1]
    # Net area against background per tissue (in mm^2): band voxels gained from background
    # minus band voxels lost to background (only voxels of the boundary category).
    gained = fp_side & (tg == 0)
    lost = fn_side & (tp == 0)
    for t in (1, 2, 3):
        out["net_bg"][0, t] = area * (int((gained & (tp == t)).sum()) - int((lost & (tg == t)).sum()))
        out["net_bg"][1, t] = pair_perimeter_mm(tg, t, 0, sampling)
    for index, (a, b) in enumerate(FG_PAIRS):
        # a pushes into b: GT b predicted a, minus GT a predicted b (boundary category only).
        out["net_pair"][index] = area * (int((fp_side & (tp == a) & (tg == b)).sum())
                                         - int((fn_side & (tg == a) & (tp == b)).sum()))
    gained_c = np.bincount(pred[gained], minlength=20)
    lost_c = np.bincount(gt[lost], minlength=20)
    out["class_net_bg"] = area * (gained_c - lost_c).astype(float)
    if edge_contrast is not None and nearest is not None:
        points = np.zeros(gt.shape)
        points[fn_side] += weight[gt[fn_side]]
        points[fp_side] += weight[pred[fp_side]]
        sel = points > 0
        contrast = edge_contrast[nearest[0][sel], nearest[1][sel]]
        which = np.searchsorted(tercile_edges, contrast, side="right")
        np.add.at(out["tercile"], np.minimum(which, 2), points[sel])
    return out


def class_perimeters(gt, sampling):
    """Manhattan perimeter (mm) of every GT class against background."""
    out = np.zeros(20)
    for c in np.unique(gt):
        if c:
            mask = np.where(gt == c, 1, np.where(gt == 0, 0, 2))
            out[c] = pair_perimeter_mm(mask, 1, 0, sampling)
    return out


def case_weights(prediction, target):
    gt_counts = np.bincount(target.ravel(), minlength=20)
    pred_counts = np.bincount(prediction.ravel(), minlength=20)
    present = np.flatnonzero(gt_counts[1:]) + 1
    weight = np.zeros(20)
    weight[present] = 100.0 / ((gt_counts[present] + pred_counts[present]) * len(present))
    return weight


def main_dice(prediction, target):
    gt_counts = np.bincount(target.ravel(), minlength=20)
    pred_counts = np.bincount(prediction.ravel(), minlength=20)
    hit = np.bincount(target[prediction == target].ravel(), minlength=20)
    present = np.flatnonzero(gt_counts[1:]) + 1
    return 100.0 * float(np.mean(2 * hit[present] / (gt_counts[present] + pred_counts[present])))


def slice_contrast(image, sampling, low, high):
    """Gradient magnitude (normalised intensity per mm), max over a 3x3 neighbourhood."""
    scaled = (image.astype(np.float64) - low) / max(high - low, 1e-6)
    gy, gx = np.gradient(scaled, *sampling)
    return ndi.maximum_filter(np.hypot(gy, gx), size=3)


def decompose(prediction, target, image, slice_axis, spacing_zyx, anchor, band_mm):
    """S2-S4 for one case and one source."""
    if prediction.shape != target.shape:
        raise ValueError("prediction and target shapes differ")
    weight = case_weights(prediction, target)
    sampling = tuple(s for i, s in enumerate(spacing_zyx) if i != slice_axis)
    slice_mm = float(spacing_zyx[slice_axis])
    low, high = (np.percentile(image, (1, 99)) if image is not None else (0.0, 1.0))
    acc = {"interface": np.zeros((4, 4)), "net_bg": np.zeros((2, 4)), "net_pair": np.zeros(len(FG_PAIRS)),
           "pair_perimeter": np.zeros(len(FG_PAIRS)), "class_net_bg": np.zeros(20),
           "class_perimeter": np.zeros(20), "tercile": np.zeros(3), "bin_points": np.zeros(len(BINS)),
           "categories": np.zeros(4)}
    contrasts = []
    if image is not None:
        for index in range(target.shape[slice_axis]):
            gt = np.take(target, index, axis=slice_axis).astype(np.int64)
            edge = label_edges(gt)
            if edge.any():
                contrasts.append(slice_contrast(np.take(image, index, axis=slice_axis), sampling, low, high)[edge])
    tercile_edges = (np.quantile(np.concatenate(contrasts), (1 / 3, 2 / 3)) if contrasts else None)
    for index in range(target.shape[slice_axis]):
        gt = np.take(target, index, axis=slice_axis).astype(np.int64)
        pred = np.take(prediction, index, axis=slice_axis).astype(np.int64)
        contrast = (slice_contrast(np.take(image, index, axis=slice_axis), sampling, low, high)
                    if tercile_edges is not None else None)
        s = slice_stats(gt, pred, sampling, band_mm, weight, contrast, tercile_edges)
        tissue = FAMILY[gt]
        b = ed.distance_bin(abs(index - anchor) * slice_mm)
        for key in ("interface", "net_bg", "net_pair", "class_net_bg", "tercile", "categories"):
            acc[key] += s[key]
        acc["bin_points"][b] += s["interface"].sum()
        for i, (a, c) in enumerate(FG_PAIRS):
            acc["pair_perimeter"][i] += pair_perimeter_mm(tissue, a, c, sampling)
        acc["class_perimeter"] += class_perimeters(gt, sampling)
    acc["dice"] = main_dice(prediction, target)
    if not np.isclose(acc["categories"].sum(), 100 - acc["dice"], atol=1e-6):
        raise AssertionError(f"categories {acc['categories'].sum():.6f} != 100 - Dice {100 - acc['dice']:.6f}")
    if not np.isclose(acc["categories"][2], acc["interface"].sum(), atol=1e-9):
        raise AssertionError("interface matrix does not add up to the boundary category")
    acc["class_gt_mm3"] = np.bincount(target.ravel(), minlength=20) * float(np.prod(spacing_zyx))
    return acc


# --------------------------------------------------------------- neighbours ---

def neighbour_vote(prediction, target, slice_axis, spacing_zyx, band_mm, source):
    """Replace labels in the prediction's own edge band of interior slices by the consensus
    of slices i-1 and i+1 (of the GT for source='gt', of the prediction for 'pred')."""
    pred = np.moveaxis(prediction, slice_axis, 0)
    gt = np.moveaxis(target, slice_axis, 0)
    reference = gt if source == "gt" else pred
    sampling = tuple(s for i, s in enumerate(spacing_zyx) if i != slice_axis)
    out = pred.copy()
    changed = 0
    for i in range(1, pred.shape[0] - 1):
        band = edge_distance_mm(pred[i].astype(np.int64), sampling) <= band_mm
        agree = reference[i - 1] == reference[i + 1]
        mask = band & agree & (reference[i - 1] != pred[i])
        out[i][mask] = reference[i - 1][mask]
        changed += int(mask.sum())
    return np.moveaxis(out, 0, slice_axis), changed


def neighbour_consistency(target, slice_axis, spacing_zyx, band_mm):
    """In each interior slice's GT edge band: share of pixels where GT(i-1) == GT(i+1), and of
    those, the share where it also equals GT(i)."""
    gt = np.moveaxis(target, slice_axis, 0)
    sampling = tuple(s for i, s in enumerate(spacing_zyx) if i != slice_axis)
    band_total = agree_total = same_total = 0
    for i in range(1, gt.shape[0] - 1):
        band = edge_distance_mm(gt[i].astype(np.int64), sampling) <= band_mm
        agree = band & (gt[i - 1] == gt[i + 1])
        band_total += int(band.sum())
        agree_total += int(agree.sum())
        same_total += int((agree & (gt[i - 1] == gt[i])).sum())
    return band_total, agree_total, same_total


# --------------------------------------------------------------------- creep ---

def creep_rows(run):
    """Per validation step: tissue pred/GT voxel ratios and background<->foreground moves."""
    rows = []
    for path in sorted(run.glob("valid_step_*.json"), key=lambda p: int(p.stem.split("_")[-1])):
        data = json.loads(path.read_text())
        step = int(path.stem.split("_")[-1])
        for network in ("teacher1", "student1"):
            if network not in data:
                continue
            confusion = np.zeros((20, 20))
            gt = np.zeros(20)
            pred = np.zeros(20)
            have_confusion = True
            for case in data[network]["cases"]:
                anatomy = case.get("anatomy") or {}
                if "confusion_gt_rows_pred_columns" in anatomy:
                    confusion += np.asarray(anatomy["confusion_gt_rows_pred_columns"])
                else:
                    have_confusion = False
                for row in case["classes"]:
                    gt[row["class_id"]] += row["gt_voxels"]
                    pred[row["class_id"]] += row["pred_voxels"]
            ratio = {}
            for t in (1, 2, 3):
                g = gt[FAMILY == t].sum()
                ratio[TISSUES[t]] = float(pred[FAMILY == t].sum() / g) if g else None
            fg = FAMILY > 0
            moves = ({"bg_to_fg": float(confusion[~fg][:, fg].sum() / max(gt[fg].sum(), 1)),
                      "fg_to_bg": float(confusion[fg][:, ~fg].sum() / max(gt[fg].sum(), 1))}
                     if have_confusion else {"bg_to_fg": None, "fg_to_bg": None})
            dice = data[network].get("overall", {}).get("dice")
            rows.append({"step": step, "network": network, "dice": None if dice is None else 100 * dice,
                         **{f"ratio_{k}": v for k, v in ratio.items()}, **moves})
    return rows


def phase(step, config):
    warmup, ramp = config.get("warmup_steps"), config.get("ramp_steps")
    if warmup is None or ramp is None:
        return "?"
    if step < warmup:
        return "supervised only"
    return "ramp" if step < warmup + ramp else "full"


# ---------------------------------------------------------------- study I/O ---

def run_study(args):
    from levelkey.cli.score import ceiling_case, verified_spacing
    from levelkey.evaluation.scoring import bootstrap
    from levelkey.evaluation.volumes import _audit_raw_case
    study = args.study.resolve()
    suffix = "" if args.upsample == "nearest" else f"_{args.upsample}"
    root = study / "evaluation" / f"{args.checkpoint}_valid{suffix}"
    evaluation = root / f"pct{args.budget}"
    if not evaluation.is_dir():
        raise FileNotFoundError(f"{evaluation} missing: run scripts/score.py on this study first")
    arms = args.arms or sorted(p.parent.name for p in evaluation.glob("*/results.json"))
    for arm in arms:
        if not (evaluation / arm / "predictions").is_dir():
            raise FileNotFoundError(f"{evaluation / arm / 'predictions'} missing: score.py was run with "
                                    "--no-predictions, or the arm was not scored")
    config = ed.study_config(study, args.budget, arms)
    png_root = Path(config["root_path"])
    volume_root = Path(config.get("volume_root") or png_root.parent / "mha")
    groups = ed.native_slices(png_root, "valid")
    anchors = ed.anchors_from_cache(ed.find_cache(study, args.budget, arms, args.cache), groups)
    manifest = ed.read_json(args.geometry_manifest)
    results = {arm: {c["case"]: c for c in ed.read_json(evaluation / arm / "results.json")["cases"]} for arm in arms}
    ceiling_path = root / f"ceiling_{config['image_size']}" / "results.json"
    ceiling_expected = ({c["case"]: c for c in ed.read_json(ceiling_path)["cases"]}
                        if ceiling_path.exists() else None)
    sources = ["ceiling", *arms]
    per_case = {s: {} for s in sources}
    votes = {arm: {} for arm in arms}
    consistency = np.zeros(3, dtype=np.int64)
    for case, names in groups.items():
        record = _audit_raw_case(png_root, volume_root, "valid", case, names)
        label = sitk.ReadImage(record["reference"])
        target = sitk.GetArrayFromImage(label).astype(np.int64)
        spacing, _ = verified_spacing(record, manifest, label)
        image_path = volume_root / "valid" / "image" / f"{case}.mha"
        image = sitk.GetArrayFromImage(sitk.ReadImage(str(image_path))) if image_path.exists() else None
        if image is not None and image.shape != target.shape:
            raise ValueError(f"{case}: image {image.shape} and label {target.shape} differ")
        volumes = {"ceiling": ceiling_case(SimpleNamespace(root=png_root / "valid"), record,
                                           config["image_size"], args.upsample).astype(np.int64)}
        if ceiling_expected is not None:
            ed.check_counts(case, volumes["ceiling"], target, ceiling_expected[case]["classes"])
        for arm in arms:
            if case not in results[arm]:
                raise ValueError(f"{arm}: {case} not in results.json")
            volumes[arm] = sitk.GetArrayFromImage(
                sitk.ReadImage(str(evaluation / arm / "predictions" / f"{case}.mha"))).astype(np.int64)
            ed.check_counts(case, volumes[arm], target, results[arm][case]["classes"])
        axis = record["slice_axis"]
        for source, prediction in volumes.items():
            per_case[source][case] = decompose(prediction, target, image, axis, spacing, anchors[case], args.band_mm)
        for arm in arms:
            base = per_case[arm][case]["dice"]
            votes[arm][case] = {"base": base}
            for kind in ("gt", "pred"):
                voted, changed = neighbour_vote(volumes[arm], target, axis, spacing, args.band_mm, kind)
                votes[arm][case][kind] = main_dice(voted, target)
                votes[arm][case][f"{kind}_changed"] = changed
        consistency += np.asarray(neighbour_consistency(target, axis, spacing, args.band_mm))
        print(f"{case}: {len(names)} slices, slice spacing {spacing[axis]:.2f} mm, "
              f"in-plane {[round(s, 3) for i, s in enumerate(spacing) if i != axis]} mm", flush=True)
    for arm in arms:
        reported = 100 * ed.read_json(evaluation / arm / "results.json")["overall"]["dice"]
        mean = float(np.mean([v["dice"] for v in per_case[arm].values()]))
        if not np.isclose(reported, mean, atol=1e-6):
            raise AssertionError(f"{arm}: Dice {mean:.6f} != results.json {reported:.6f}")
    vote_summary = {}
    for arm in arms:
        cases = sorted(votes[arm])
        base = np.array([votes[arm][c]["base"] for c in cases])
        vote_summary[arm] = {}
        for kind in ("gt", "pred"):
            diff = np.array([votes[arm][c][kind] for c in cases]) - base
            low, high = bootstrap(diff) if len(diff) > 1 else (float(diff[0]), float(diff[0]))
            vote_summary[arm][kind] = {"delta": float(diff.mean()), "ci": [low, high],
                                       "changed_voxels": int(sum(votes[arm][c][f"{kind}_changed"] for c in cases))}
    creep = {}
    for arm in arms:
        run = study / f"pct{args.budget}" / arm
        run_config = ed.read_json(run / "config.json") if (run / "config.json").exists() else {}
        rows = creep_rows(run)
        for row in rows:
            row["phase"] = phase(row["step"], run_config)
        creep[arm] = rows
    return {"per_case": per_case, "votes": votes, "vote_summary": vote_summary,
            "consistency": consistency.tolist(), "creep": creep, "sources": sources,
            "band_mm": args.band_mm}, evaluation


# ------------------------------------------------------------------ summary ---

def pooled(per_case, key):
    return sum(np.asarray(v[key], dtype=float) for v in per_case.values()) / len(per_case)


def offsets(per_case):
    """Pooled offset (mm) per tissue against background and per foreground pair."""
    net = sum(v["net_bg"] for v in per_case.values())
    tissue = {TISSUES[t]: float(net[0, t] / net[1, t]) if net[1, t] else None for t in (1, 2, 3)}
    pair_net = sum(v["net_pair"] for v in per_case.values())
    pair_len = sum(v["pair_perimeter"] for v in per_case.values())
    pairs = {f"{TISSUES[a]}->{TISSUES[b]}": float(pair_net[i] / pair_len[i]) if pair_len[i] else None
             for i, (a, b) in enumerate(FG_PAIRS)}
    signs = {}
    for t in (1, 2, 3):
        values = [v["net_bg"][0, t] / v["net_bg"][1, t] for v in per_case.values() if v["net_bg"][1, t]]
        signs[TISSUES[t]] = [int(sum(x > 0 for x in values)), len(values)]
    return tissue, pairs, signs


def class_offsets(per_case, own_base=None):
    """Per (case, class): offset against background (mm) and log GT volume; class means."""
    pairs = []
    for case, v in per_case.items():
        for c in range(1, 20):
            if v["class_perimeter"][c] > 0 and v["class_gt_mm3"][c] > 0:
                offset = v["class_net_bg"][c] / v["class_perimeter"][c]
                if own_base is not None and own_base[case]["class_perimeter"][c] > 0:
                    offset -= own_base[case]["class_net_bg"][c] / own_base[case]["class_perimeter"][c]
                pairs.append((case, c, offset, math.log(v["class_gt_mm3"][c])))
    return pairs


def size_correlation(pairs, draws=2000, seed=0):
    if len(pairs) < 4:
        return None, None
    rho = stats.spearmanr([p[2] for p in pairs], [p[3] for p in pairs]).statistic
    by_case = {}
    for p in pairs:
        by_case.setdefault(p[0], []).append(p)
    cases = sorted(by_case)
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(draws):
        pick = rng.choice(cases, len(cases))
        pool = [p for c in pick for p in by_case[c]]
        if len(pool) >= 4 and len({p[3] for p in pool}) > 1:
            values.append(stats.spearmanr([p[2] for p in pool], [p[3] for p in pool]).statistic)
    values = [v for v in values if np.isfinite(v)]
    ci = [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))] if values else None
    return float(rho), ci


def fmt(value, digits=2, sign=False):
    if value is None:
        return "–"
    return f"{value:+.{digits}f}" if sign else f"{value:.{digits}f}"


def report(out, upsample):
    per_case, sources = out["per_case"], out["sources"]
    arms = sources[1:]
    ceiling = per_case["ceiling"]
    lines = [f"# Boundary error sources (band = {out['band_mm']:g} mm, upsample = {upsample})", "",
             "own = arm - ceiling (GT through the same 224 round trip). Points are main-Dice points.", ""]

    lines += ["## S0 categories (band in mm)", "",
              "Same split as error_decomposition.py with the band in mm; columns add up to 100 - Dice.", "",
              "| source | Dice | numbering | structure | boundary | far | own boundary |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    base_categories = pooled(ceiling, "categories")
    for s in sources:
        categories = pooled(per_case[s], "categories")
        dice = float(np.mean([v["dice"] for v in per_case[s].values()]))
        own = None if s == "ceiling" else categories[2] - base_categories[2]
        lines.append(f"| {s} | {fmt(dice)} | " + " | ".join(fmt(v) for v in categories)
                     + f" | {fmt(own, sign=True)} |")
    lines.append("")
    lines += ["## S1 creep over training (training-time validation; nearest upsampling for runs trained before "
              "2026-12-11, offset_linear after)", "",
              "ratio = predicted / GT voxels of the tissue on all valid cases; bg->fg and fg->bg = voxels "
              "moved, as a fraction of GT foreground. 'supervised only' = before the pseudo-label warm-up.", ""]
    for arm in arms:
        rows = [r for r in out["creep"][arm] if r["network"] == "teacher1"]
        if not rows:
            lines += [f"- {arm}: no valid_step_*.json found", ""]
            continue
        best = max(rows, key=lambda r: -1 if r["dice"] is None else r["dice"])
        lines += [f"### {arm} (teacher1; best step {best['step']})", "",
                  "| step | phase | Dice | vertebra | canal | disc | bg->fg | fg->bg |",
                  "|---:|---|---:|---:|---:|---:|---:|---:|"]
        for r in rows:
            lines.append(f"| {r['step']} | {r['phase']} | {fmt(r['dice'])} | {fmt(r['ratio_vertebra'], 3)} | "
                         f"{fmt(r['ratio_canal'], 3)} | {fmt(r['ratio_disc'], 3)} | {fmt(r['bg_to_fg'], 3)} | "
                         f"{fmt(r['fg_to_bg'], 3)} |")
        lines.append("")

    lines += ["## S2 boundary points by interface", "",
              "Rows = GT tissue, columns = predicted tissue, both sides of every boundary-category voxel. "
              "into bg = GT background predicted as foreground (dilation); out of bg = foreground predicted "
              "as background; fg-fg = between foreground tissues.", "",
              "| source | boundary | into bg | out of bg | fg-fg | own into bg | own out of bg | own fg-fg |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    base = pooled(ceiling, "interface")

    def split3(matrix):
        into = matrix[0, 1:].sum()
        out_of = matrix[1:, 0].sum()
        fg = matrix[1:, 1:].sum()
        return into, out_of, fg
    for s in sources:
        matrix = pooled(per_case[s], "interface")
        parts = split3(matrix)
        own = [p - q for p, q in zip(parts, split3(base))] if s != "ceiling" else [None] * 3
        lines.append(f"| {s} | {fmt(matrix.sum())} | " + " | ".join(fmt(p) for p in parts) + " | "
                     + " | ".join(fmt(p, sign=True) for p in own) + " |")
    lines += ["", "Own points per interface (arm - ceiling):", "",
              "| source | " + " | ".join(f"{TISSUES[a]}->{TISSUES[b]}" for a in range(4) for b in range(4) if a != b)
              + " |", "|---|" + "---:|" * 12]
    for s in arms:
        own = pooled(per_case[s], "interface") - base
        lines.append(f"| {s} | " + " | ".join(fmt(own[a, b], sign=True) for a in range(4) for b in range(4)
                                              if a != b) + " |")

    lines += ["", "## S3 offset in mm (positive = predicted structure larger)", "",
              "Uniform offset that explains the net boundary-category area against background, per tissue "
              "(area / Manhattan perimeter: exact for edges along the image axes, up to 29% too small for "
              "45-degree edges; the sign is exact). cases+ = cases with a positive offset. "
              "Foreground pairs: a->b = a pushes into b.", "",
              "| source | vertebra | canal | disc | cases+ (V/C/D) | " + " | ".join(
                  f"{TISSUES[a]}->{TISSUES[b]}" for a, b in FG_PAIRS) + " |",
              "|---|---:|---:|---:|---|" + "---:|" * len(FG_PAIRS)]
    for s in sources:
        tissue, pairs, signs = offsets(per_case[s])
        lines.append(f"| {s} | {fmt(tissue['vertebra'], 3, True)} | {fmt(tissue['canal'], 3, True)} | "
                     f"{fmt(tissue['disc'], 3, True)} | "
                     + "/".join(f"{signs[k][0]}" for k in ("vertebra", "canal", "disc"))
                     + f" of {signs['vertebra'][1]} | " + " | ".join(fmt(v, 3, True) for v in pairs.values()) + " |")
    lines += ["", "Own offset vs class size (soft-Dice small-structure bias predicts rho < 0): Spearman over "
              "(case, class) pairs of own offset vs log GT volume, case bootstrap CI.", ""]
    size = {}
    for s in arms:
        rho, ci = size_correlation(class_offsets(per_case[s], ceiling))
        size[s] = {"rho": rho, "ci": ci}
        lines.append(f"- {s}: rho {fmt(rho, 2, True)}" + (f" [{ci[0]:+.2f}, {ci[1]:+.2f}]" if ci else ""))

    lines += ["", "## S4 position and contrast", "",
              "Own boundary points by distance from the anchor slice (GT foreground share per bin from the "
              "ceiling row's cases), and by the per-case gradient tercile of the nearest GT edge.", "",
              "| source | " + " | ".join(BINS) + " | " + " | ".join(f"{t} contrast" for t in TERCILES) + " |",
              "|---|" + "---:|" * (len(BINS) + 3)]
    base_bins = pooled(ceiling, "bin_points")
    base_terc = pooled(ceiling, "tercile")
    for s in arms:
        bins = pooled(per_case[s], "bin_points") - base_bins
        terc = pooled(per_case[s], "tercile") - base_terc
        lines.append(f"| {s} | " + " | ".join(fmt(v, sign=True) for v in bins) + " | "
                     + " | ".join(fmt(v, sign=True) for v in terc) + " |")

    band, agree, same = out["consistency"]
    lines += ["", "## S5 neighbour slices", "",
              f"GT self-consistency in the GT edge band of interior slices: neighbours agree on "
              f"{100 * agree / max(band, 1):.1f}% of band pixels; where they agree they equal the centre "
              f"slice on {100 * same / max(agree, 1):.1f}%.", "",
              "Labels in each arm's own predicted-edge band replaced by the i-1/i+1 consensus where it "
              "exists (interior slices). gt = oracle neighbours, pred = the arm's own neighbours.", "",
              "| arm | oracle gt Δ [95% CI] | voxels | own vote Δ [95% CI] | voxels |", "|---|---|---:|---|---:|"]
    for s in arms:
        v = out["vote_summary"][s]
        lines.append(f"| {s} | {v['gt']['delta']:+.2f} [{v['gt']['ci'][0]:+.2f}, {v['gt']['ci'][1]:+.2f}] | "
                     f"{v['gt']['changed_voxels']} | {v['pred']['delta']:+.2f} [{v['pred']['ci'][0]:+.2f}, "
                     f"{v['pred']['ci'][1]:+.2f}] | {v['pred']['changed_voxels']} |")
    lines += readings(out, size)
    out["size_correlation"] = size
    return lines


def readings(out, size, primary="JOINT-pos-TA"):
    """Pre-set rules, applied to the primary arm when it was scored."""
    per_case, sources = out["per_case"], out["sources"]
    arm = primary if primary in sources else sources[-1]
    ceiling = per_case["ceiling"]
    own = pooled(per_case[arm], "interface") - pooled(ceiling, "interface")
    total = own.sum()
    into, fgfg = own[0, 1:].sum(), own[1:, 1:].sum()
    tissue, _, signs = offsets(per_case[arm])
    base_tissue, _, _ = offsets(ceiling)
    own_offset = {k: None if tissue[k] is None or base_tissue[k] is None else tissue[k] - base_tissue[k]
                  for k in tissue}
    systematic = [k for k in ("vertebra", "canal", "disc")
                  if own_offset[k] is not None and own_offset[k] > 0 and signs[k][1]
                  and signs[k][0] >= 0.75 * signs[k][1]]
    rows = [r for r in out["creep"].get(arm, []) if r["network"] == "teacher1"]
    after = [r for r in rows if r["phase"] == "full"]
    creep = None
    if len(after) >= 2:
        grown = [k for k in ("vertebra", "canal", "disc")
                 if after[-1][f"ratio_{k}"] is not None and after[0][f"ratio_{k}"] is not None
                 and after[-1][f"ratio_{k}"] - after[0][f"ratio_{k}"] >= 0.02]
        creep = len(grown) >= 2
    s = size.get(arm, {})
    lateral = pooled(per_case[arm], "bin_points") - pooled(ceiling, "bin_points")
    terc = pooled(per_case[arm], "tercile") - pooled(ceiling, "tercile")
    votes = out["vote_summary"][arm]
    lines = ["", f"## Pre-set readings ({arm})", "",
             f"- Background side: own into-bg points {into:+.2f} of own boundary {total:+.2f} "
             f"({100 * into / total if total else 0:.0f}%). >= 50% -> the background scale "
             f"(boundary_bias.py) is the right knob. fg-fg {fgfg:+.2f} "
             f"({100 * fgfg / total if total else 0:.0f}%); >= 40% -> also needs an interface-specific fix.",
             f"- Systematic offset (own > 0 in >= 75% of cases): {', '.join(systematic) or 'none'}.",
             f"- Creep (teacher1 tissue ratio grows >= 0.02 from the first to the last full-weight step in "
             f">= 2 tissues): {'n/a' if creep is None else 'yes -> M1 pseudo-label gate' if creep else 'no'}.",
             f"- Soft-Dice size bias (rho CI < 0 and rho <= -0.3): "
             + ("n/a" if s.get("rho") is None else
                "yes -> M2" if s.get("ci") and s["ci"][1] < 0 and s["rho"] <= -0.3 else "no"),
             f"- Lateral: own points >15 mm {lateral[2]:+.2f} vs 0-5 mm {lateral[0]:+.2f}; "
             f"low-contrast tercile {terc[0]:+.2f} of {terc.sum():+.2f} "
             f"({100 * terc[0] / terc.sum() if terc.sum() else 0:.0f}%; >= 50% -> ambiguity-driven).",
             f"- Neighbours: oracle {votes['gt']['delta']:+.2f} (>= +1.0 with CI > 0 -> neighbour slices "
             f"carry boundary information; < +0.5 -> stop the cross-slice detail line); own vote "
             f"{votes['pred']['delta']:+.2f} (>= +0.3 with CI > 0 -> a post-processing baseline any "
             f"cross-slice module must beat)."]
    return lines


def to_json(out):
    def clean(value):
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, dict):
            return {str(k): clean(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [clean(v) for v in value]
        if isinstance(value, (np.floating, np.integer)):
            return value.item()
        return value
    return clean(out)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--budget", type=int, choices=(10, 20), required=True)
    parser.add_argument("--arms", nargs="+", help="arms scored by score.py (default: all scored)")
    parser.add_argument("--checkpoint", choices=("last", "best"), default="last")
    parser.add_argument("--upsample", choices=("nearest", "offset_linear"), default="offset_linear",
                        help="which score.py evaluation to read (same flag as score.py)")
    parser.add_argument("--band-mm", type=float, default=2.0, help="boundary band, in-plane mm from a GT edge")
    parser.add_argument("--cache", help="frozen-A cache dir (default: an arm's reference_cache, else pctXX/cache)")
    parser.add_argument("--geometry-manifest", type=Path, default=ROOT / "data/spider_image_geometry_manifest.json")
    args = parser.parse_args(argv)
    out, evaluation = run_study(args)
    lines = report(out, args.upsample)
    text = "\n".join(lines) + "\n"
    (evaluation / "boundary_sources.md").write_text(text)
    (evaluation / "boundary_sources.json").write_text(json.dumps(to_json(out)))
    print(text)
    print(f"Written: {evaluation / 'boundary_sources.md'}")


if __name__ == "__main__":
    main()

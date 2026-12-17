"""G3: can a disc's radiological grades tell where its contour should move? (zero training, CPU)

    python tools/grading_offset_gate.py --study "$STUDY" --budget 10 \
        --geometry-manifest "$SPIDER_DIR/spider_image_geometry_manifest.json" \
        [--arms JOINT-pos-TA+edge-cc] [--gradings /path/to/radiological_gradings.csv]

Why. A text token carries no position. All a per-disc grading text can add to a contour is a
per-disc condition such as "this disc is narrowed, pull its cranial and caudal edges in" or
"it bulges, push the posterior edge out". This tool measures the best such per-disc rule
on the arm's own predictions, without training anything. If grade-conditioned contour
offsets do not beat the same offsets chosen without grades, the gradings hold no contour
information a decoder could use; passing is a necessary condition only (a network might still
fail to learn it).

What it does. Volumes are put in the canonical (slice, AP, SI) layout of the geometry manifest
(AP increases posteriorly, SI caudally). Each GT-present disc of the arm's prediction
(scripts/score.py or tools/edge_refiner.py output) is moved, inside each sagittal slice, along
four directions (anterior, posterior, cranial, caudal) by --offsets-mm (positive = dilate into
background, negative = erode to background; converted to native pixels with the case's
spacing). Only background is exchanged, so no other class's Dice changes and the main-Dice
effect of a disc is Delta Dice_disc / n_present of its case. Each disc is moved alone, on the
original prediction.

For every partition of the discs (one group = no grades; Pfirrmann >= 4; narrowing; bulging;
LOW endplate; UP endplate; narrowing x bulging; disc level as a reference) the offsets are
chosen leave-one-case-out: per group and direction, the offset with the largest summed gain
on the other cases (directions chosen independently, ties to the smaller move), then applied
together to the held-out case's discs of that group. Gains are main-Dice points (case mean).
Null: the grades are permuted between discs of the same level (--shuffles times), which keeps
the level-grade association and the group sizes but breaks the disc-specific link.
Oracle: each disc's own best offsets (not held out): what perfect per-disc information could
give through offsets at all.

Pre-set rule (2026-12-14, before any real result): PASS if a grade partition gains
>= --min-gain (0.3) main-Dice points over the no-grade offsets, with the case-bootstrap
Bonferroni interval (over the 6 grade partitions) above 0, and above the 95th percentile of
its within-level shuffles. Otherwise FAIL: stop using grading text for boundaries.

Writes <evaluation>/grading_offset_gate.{md,json}; prints the report.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import SimpleITK as sitk

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import error_decomposition as ed  # noqa: E402
import grading_gates as gg  # noqa: E402
from levelkey.data.geometry import canonicalize, sagittal_plan  # noqa: E402

# (name, canonical axis, sign): AP axis 1 increases posteriorly, SI axis 2 caudally.
DIRECTIONS = (("anterior", 1, -1), ("posterior", 1, 1), ("cranial", 2, -1), ("caudal", 2, 1))
GRADE_PARTITIONS = ("pfirrmann>=4", "narrowing", "bulging", "low_endplate", "up_endplate",
                    "narrowing_x_bulging")
REFERENCE_PARTITIONS = ("level",)


# ------------------------------------------------------------------ geometry ---

def shifted(mask, axis, step):
    """out[i] = mask[i - step] along axis (content moves by +step), zero filled."""
    out = np.zeros_like(mask)
    n = mask.shape[axis]
    if abs(step) >= n:
        return out
    src = [slice(None)] * mask.ndim
    dst = [slice(None)] * mask.ndim
    if step >= 0:
        src[axis], dst[axis] = slice(0, n - step), slice(step, n)
    else:
        src[axis], dst[axis] = slice(-step, n), slice(0, n + step)
    out[tuple(dst)] = mask[tuple(src)]
    return out


def move(mask, free, moves):
    """Apply per-direction moves {(axis, sign): pixels} to a disc mask.

    Positive pixels dilate towards that side, only into `free` (background of the original
    prediction); negative pixels erode from that side (removed pixels become background).
    Every move reads the original mask.
    """
    keep = mask.copy()
    grow = np.zeros_like(mask)
    for (axis, sign), pixels in moves.items():
        if pixels < 0:
            for j in range(1, -pixels + 1):
                keep &= shifted(mask, axis, -sign * j)
        elif pixels > 0:
            for j in range(1, pixels + 1):
                grow |= shifted(mask, axis, sign * j)
    return keep | (grow & free & ~mask)


def to_pixels(mm, spacing):
    return int(np.sign(mm) * np.floor(abs(mm) / spacing + 0.5))


class Disc:
    """One GT-present disc of one case, cropped around its prediction and GT."""

    def __init__(self, case, level, n_present, prediction, target, spacing, margin_mm):
        cls = level + 10
        self.case, self.level, self.n_present = case, level, n_present
        pred, gt = prediction == cls, target == cls
        both = pred | gt
        margin = [0] + [int(np.ceil(margin_mm / s)) + 1 for s in spacing[1:]]
        box = []
        for axis in range(3):
            idx = np.flatnonzero(both.any(axis=tuple(a for a in range(3) if a != axis)))
            lo, hi = idx[0] - margin[axis], idx[-1] + 1 + margin[axis]
            box.append(slice(max(0, lo), min(both.shape[axis], hi)))
        box = tuple(box)
        self.pred, self.gt = pred[box], gt[box]
        self.free = prediction[box] == 0
        self.spacing = spacing
        self.gt_count = int(gt.sum())
        if int(self.gt.sum()) != self.gt_count or int(self.pred.sum()) != int(pred.sum()):
            raise AssertionError(f"{case} disc {level}: crop lost voxels")
        self.base = self.dice(self.pred)
        self._cache = {}

    def dice(self, mask):
        denominator = int(mask.sum()) + self.gt_count
        return 100.0 * 2 * int((mask & self.gt).sum()) / denominator if denominator else 100.0

    def gain(self, offsets_mm):
        """Main-Dice points (this case) for {direction name: mm}."""
        moves = {}
        for name, axis, sign in DIRECTIONS:
            pixels = to_pixels(offsets_mm.get(name, 0.0), self.spacing[axis])
            if pixels:
                moves[(axis, sign)] = pixels
        key = tuple(sorted(moves.items()))
        if key not in self._cache:
            value = self.dice(move(self.pred, self.free, moves)) if moves else self.base
            self._cache[key] = (value - self.base) / self.n_present
        return self._cache[key]


# ---------------------------------------------------------------- partitions ---

def grade_value(grades, *needles):
    name = gg.column(list(grades), *needles)
    return None if name is None else grades[name]


def group_of(partition, level, grades):
    if partition == "none":
        return "all"
    if partition == "level":
        return f"L{level}"
    keys = {"pfirrmann>=4": ("pfirr",), "narrowing": ("narrow",), "bulging": ("bulg",),
            "low_endplate": ("low", "endplate"), "up_endplate": ("up", "endplate")}
    if partition == "narrowing_x_bulging":
        a, b = grade_value(grades, "narrow"), grade_value(grades, "bulg")
        return None if a is None or b is None else f"n{int(a >= 0.5)}b{int(b >= 0.5)}"
    value = grade_value(grades, *keys[partition])
    if value is None:
        return None
    threshold = 4 if partition == "pfirrmann>=4" else 0.5
    return "high" if value >= threshold else "low"


def _pick(sums, offsets):
    """(directions, offsets) summed gains -> {direction: offset}; ties go to the smaller move."""
    order = np.argsort([abs(v) for v in offsets], kind="stable")
    return {name: offsets[order[int(np.argmax(sums[k, order]))]] for k, (name, _, _) in enumerate(DIRECTIONS)}


def choose(table, discs, groups, held_out, offsets):
    """Per group and direction: offset with the largest summed gain on the other cases."""
    groups = np.asarray(groups, dtype=object)
    cases = np.asarray([d.case for d in discs], dtype=object)
    chosen = {}
    for group in sorted(set(groups.tolist())):
        members = (groups == group) & (cases != held_out)
        chosen[group] = (_pick(table[members].sum(0), offsets) if members.any()
                         else {name: 0.0 for name, _, _ in DIRECTIONS})
    return chosen


def loo_case_gains(discs, groups, table, offsets, cases):
    """Held-out main-Dice gain per case (dict) for one grouping."""
    out = {}
    for case in cases:
        chosen = choose(table, discs, groups, case, offsets)
        out[case] = sum(d.gain(chosen[groups[i]]) for i, d in enumerate(discs) if d.case == case)
    return out


def direction_table(discs, offsets):
    """(discs, directions, offsets) main-Dice gain of moving one side of one disc."""
    return np.array([[[d.gain({name: v}) for v in offsets] for name, _, _ in DIRECTIONS] for d in discs])


def oracle_case_gains(discs, table, offsets, cases):
    out = dict.fromkeys(cases, 0.0)
    for i, d in enumerate(discs):
        best = _pick(table[i], offsets)
        out[d.case] += max(0.0, d.gain(best))
    return out


def bootstrap(values, draws, seed, alpha):
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, len(values), (draws, len(values)))].mean(1)
    return [float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))]


def within_level_permutation(levels, rng):
    order = np.arange(len(levels))
    for level in set(levels):
        idx = np.flatnonzero(np.asarray(levels) == level)
        order[idx] = idx[rng.permutation(len(idx))]
    return order


# ---------------------------------------------------------------------- run ---

def load_discs(args):
    study = args.study.resolve()
    root = study / "evaluation" / (f"{args.checkpoint}_valid"
                                   + ("" if args.upsample == "nearest" else f"_{args.upsample}"))
    evaluation = root / f"pct{args.budget}"
    arm = args.arm
    if not (evaluation / arm / "predictions").is_dir():
        raise FileNotFoundError(f"{evaluation / arm / 'predictions'} missing: score.py / edge_refiner.py "
                                "evaluate with predictions first")
    config = ed.study_config(study, args.budget, [arm.split("+")[0], arm])
    png_root = Path(config["root_path"])
    volume_root = Path(config.get("volume_root") or png_root.parent / "mha")
    groups = ed.native_slices(png_root, "valid")
    manifest = ed.read_json(args.geometry_manifest)
    records = {r["case"]: r for r in manifest["records"] if r["split"] == "valid"}
    allowed = {str(int(r["patient_id"])) for r in manifest["records"] if r["split"] in ("train", "valid")}
    path = gg.find_gradings(args.gradings, manifest)
    graded, _, csv_info = gg.read_gradings(path, allowed)
    results = gg.class_rows(evaluation, arm)
    discs, grades, missing = [], [], 0
    gt_discs = {}
    for case in sorted(groups):
        record = records[case]
        plan = record.get("sagittal_plan") or sagittal_plan(record["verified_geometry"])
        target_native = sitk.GetArrayFromImage(sitk.ReadImage(str(volume_root / "valid" / "label" / f"{case}.mha")))
        prediction_native = sitk.GetArrayFromImage(sitk.ReadImage(str(evaluation / arm / "predictions" / f"{case}.mha")))
        ed.check_counts(case, prediction_native, target_native, list(results[case].values()))
        target, prediction = canonicalize(target_native, plan), canonicalize(prediction_native, plan)
        spacing = tuple(float(s) for s in plan["canonical_spacing_mm"])
        present = {c for c, r in results[case].items() if 1 <= c <= 19 and r["gt_voxels"] > 0}
        pid = str(int(record["patient_id"]))
        gt_discs[case] = (pid, {c - 10 for c in present if c in gg.DISCS})
        for level in sorted(gt_discs[case][1]):
            g = graded.get(pid, {}).get(level - args.shift)
            if g is None:
                missing += 1
                continue
            discs.append(Disc(case, level, len(present), prediction, target, spacing, max(map(abs, args.offsets_mm))))
            grades.append(g)
        print(f"{case}: {sum(d.case == case for d in discs)} graded discs", flush=True)
    table, best_shift = gg.linkage(sorted(groups), gt_discs, graded)
    if best_shift != args.shift:
        print(f"WARNING: G1 linkage prefers shift {best_shift}, --shift is {args.shift}", flush=True)
    return evaluation, discs, grades, dict(csv=str(path), csv_info=csv_info, missing_gradings=missing,
                                           linkage_best_shift=best_shift)


def analyse(discs, grades, args):
    offsets = sorted(set([0.0, *args.offsets_mm]))
    cases = sorted({d.case for d in discs})
    table = direction_table(discs, offsets)
    levels = [d.level for d in discs]
    partitions = ("none",) + GRADE_PARTITIONS + REFERENCE_PARTITIONS
    gains = {}
    for partition in partitions:
        labels = [group_of(partition, d.level, g) for d, g in zip(discs, grades)]
        labels = [label if label is not None else "unknown" for label in labels]
        gains[partition] = loo_case_gains(discs, labels, table, offsets, cases)
    free = np.array([gains["none"][c] for c in cases])
    rng = np.random.default_rng(args.seed)
    permutations = [within_level_permutation(levels, rng) for _ in range(args.shuffles)]
    alpha_bonferroni = 0.05 / len(GRADE_PARTITIONS)
    out = {"offsets_mm": offsets, "cases": len(cases), "discs": len(discs),
           "free": {"gain": float(free.mean()), "ci95": bootstrap(free, args.bootstrap, args.seed, 0.05)},
           "oracle_per_disc": float(np.mean(list(oracle_case_gains(discs, table, offsets, cases).values()))),
           "partitions": {}}
    for partition in GRADE_PARTITIONS + REFERENCE_PARTITIONS:
        values = np.array([gains[partition][c] for c in cases])
        diff = values - free
        entry = {"gain": float(values.mean()), "minus_free": float(diff.mean()),
                 "ci95": bootstrap(diff, args.bootstrap, args.seed, 0.05),
                 "ci_bonferroni": bootstrap(diff, args.bootstrap, args.seed, alpha_bonferroni),
                 "groups": dict(sorted(_counts([group_of(partition, d.level, g) for d, g in zip(discs, grades)])))}
        if partition in GRADE_PARTITIONS:
            null = []
            for order in permutations:
                labels = [group_of(partition, levels[i], grades[order[i]]) or "unknown" for i in range(len(discs))]
                null.append(float(np.mean(list(loo_case_gains(discs, labels, table, offsets, cases).values()))))
            null = np.asarray(null)
            entry.update(shuffle_mean=float(null.mean()), shuffle_p95=float(np.quantile(null, 0.95)),
                         shuffle_share_at_least=float((null >= values.mean()).mean()))
            entry["pass"] = bool(entry["minus_free"] >= args.min_gain and entry["ci_bonferroni"][0] > 0
                                 and values.mean() > entry["shuffle_p95"])
        out["partitions"][partition] = entry
        # offsets each group would get with all cases (for reading only)
        labels = [group_of(partition, d.level, g) or "unknown" for d, g in zip(discs, grades)]
        entry["offsets_all_cases"] = choose(table, discs, labels, None, offsets)
    out["offsets_all_cases_free"] = choose(table, discs, ["all"] * len(discs), None, offsets)["all"]
    out["verdict"] = "PASS" if any(out["partitions"][p]["pass"] for p in GRADE_PARTITIONS) else "FAIL"
    return out


def _counts(labels):
    counts = defaultdict(int)
    for label in labels:
        counts[str(label)] += 1
    return counts.items()


def report(res, info, args):
    f = lambda x: f"{x:+.3f}"
    ci = lambda v: f"[{v[0]:+.3f}, {v[1]:+.3f}]"
    lines = [f"# G3 grading-conditioned contour offsets: {args.arm}", "",
             f"Discs {res['discs']} in {res['cases']} cases (gradings {info['csv']}; GT discs without a grading "
             f"skipped: {info['missing_gradings']}). Offsets (mm, + dilate into background / - erode): "
             f"{res['offsets_mm']}. Main-Dice points, leave-one-case-out, case bootstrap.", "",
             f"- No grades (one group): {f(res['free']['gain'])} {ci(res['free']['ci95'])}; offsets chosen on all "
             f"cases {res['offsets_all_cases_free']}",
             f"- Oracle, each disc's own best offsets (not held out): {f(res['oracle_per_disc'])}", "",
             "| partition | groups | gain | minus no-grade | 95% CI | Bonferroni CI | shuffle mean / p95 | "
             "share of shuffles >= | pass |", "|---|---|---|---|---|---|---|---|---|"]
    for name, e in res["partitions"].items():
        shuffle = (f"{f(e['shuffle_mean'])} / {f(e['shuffle_p95'])} | {e['shuffle_share_at_least']:.2f}"
                   if "shuffle_mean" in e else "reference | -")
        verdict = ("yes" if e["pass"] else "no") if "pass" in e else "-"
        lines.append(f"| {name} | {e['groups']} | {f(e['gain'])} | {f(e['minus_free'])} | {ci(e['ci95'])} | "
                     f"{ci(e['ci_bonferroni'])} | {shuffle} | {verdict} |")
    lines += ["", "Offsets per group chosen on all cases (for reading only):"]
    for name, e in res["partitions"].items():
        lines.append(f"- {name}: {e['offsets_all_cases']}")
    lines += ["", f"Pre-set rule: PASS if a grade partition gains >= {args.min_gain} main-Dice points over no-grade "
              "offsets, Bonferroni CI > 0, and above the 95th percentile of within-level shuffles.",
              f"**Verdict: {res['verdict']}**"]
    if info["linkage_best_shift"] != args.shift:
        lines.append(f"WARNING: G1 linkage prefers shift {info['linkage_best_shift']} (used {args.shift}).")
    return lines


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--budget", type=int, choices=(10, 20), required=True)
    parser.add_argument("--arm", default="JOINT-pos-TA+edge-cc")
    parser.add_argument("--checkpoint", choices=("last", "best"), default="last")
    parser.add_argument("--upsample", choices=("nearest", "offset_linear"), default="offset_linear")
    parser.add_argument("--geometry-manifest", type=Path, default=ROOT / "data/spider_image_geometry_manifest.json")
    parser.add_argument("--gradings", help="radiological_gradings.csv (default: next to the manifest's source images)")
    parser.add_argument("--shift", type=int, default=0, help="GT level = graded level + shift (G1 found 0)")
    parser.add_argument("--offsets-mm", type=float, nargs="+",
                        default=[-2.0, -1.5, -1.0, -0.5, 0.5, 1.0, 1.5, 2.0])
    parser.add_argument("--shuffles", type=int, default=50)
    parser.add_argument("--min-gain", type=float, default=0.3)
    parser.add_argument("--bootstrap", type=int, default=4000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    evaluation, discs, grades, info = load_discs(args)
    res = analyse(discs, grades, args)
    text = "\n".join(report(res, info, args)) + "\n"
    (evaluation / "grading_offset_gate.md").write_text(text)
    (evaluation / "grading_offset_gate.json").write_text(json.dumps({**res, **info, "arm": args.arm}, indent=1))
    print(text)
    print(f"Written: {evaluation / 'grading_offset_gate.md'}, grading_offset_gate.json")


if __name__ == "__main__":
    main()

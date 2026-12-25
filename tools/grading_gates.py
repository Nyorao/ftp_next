"""Zero-training gates for a grading-text-guided decoder: G1 level linkage, G2 disc errors vs gradings.

    python tools/grading_gates.py --study "$STUDY" --budget 10 --upsample offset_linear \
        --geometry-manifest "$SPIDER_DIR/spider_image_geometry_manifest.json" \
        [--gradings /path/to/radiological_gradings.csv] [--arms A JOINT-pos-TA]

The only case-specific text SPIDER has is the per-disc radiological grading table
(Modic, endplates, listhesis, herniation, narrowing, bulging, Pfirrmann). A decoder
that reads it can only help if (G1) its IVD levels are the mask's disc levels, and
(G2) the arm's own disc errors depend on those gradings. This tool answers both on
the 21 valid cases before any module code or training:

G1  Per valid case, the set of graded IVD levels vs the GT disc levels in the mask,
    for level shifts -1/0/+1 (raw labels > 200 lose 200). "equal" for most cases means
    the graded level set reveals the GT disc count: a text that lists graded levels
    leaks it, so a level-set-only control is mandatory.
G2  Per GT-present disc: the arm's class Dice, its own loss (arm - ceiling, in class
    Dice points; ceiling = GT through the same 224 round trip), split into numbering /
    structure / boundary / far and FN / FP (same rules as error_decomposition.py). For
    each grading column: Spearman rho(grade, own loss) with a case-cluster bootstrap
    CI, the same rho with disc size (GT voxels) partialled out, per-value means, and an
    optimistic ceiling: main-Dice points regained if every high-grade disc lost only the
    mean own loss of the low-grade discs.

Pre-set G2 rule (primary arm and primary column, default JOINT-pos-TA and Pfirrmann):
pass if the bootstrap 95% CI of rho(grade, own loss) is above 0 AND the equalisation
ceiling is >= 0.3 main-Dice points. Otherwise a grading-text decoder has no target.

G2b (added 2026-12-10, after G2 passed; written before its result): degeneration is
concentrated at the caudal levels, so a grade can be a proxy for the disc level, which
the decoder already knows (level embedding, LevelKey). Within-level versions of the
same two numbers: rho from ranks taken inside each GT level (pooled, case-cluster
bootstrap CI), and an equalisation ceiling where each high-grade disc is compared
with the low-grade discs of the same level only. Same thresholds: CI > 0 and >= 0.3.

Reads only what error_decomposition.py reads (score.py predictions, native valid
labels, frozen-A cache manifest) plus the gradings CSV of train/valid patients. Never
opens test masks or test gradings, never trains, no GPU. Writes
<evaluation>/grading_gates.{md,json} and grading_per_disc.csv next to score.py's output.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import error_decomposition as ed  # noqa: E402

DISCS = tuple(range(11, 20))
PARTS = ("numbering", "structure", "boundary", "far")
SHIFTS = (0, -1, 1)


# ----------------------------------------------------------------- gradings ---

def find_gradings(explicit, manifest):
    if explicit:
        path = Path(explicit)
        if not path.is_file():
            raise FileNotFoundError(path)
        return path
    roots = {Path(r["source_image"]).parent.parent for r in manifest["records"] if r.get("source_image")}
    for root in sorted(roots):
        for folder in (root, root.parent):
            if (folder / "radiological_gradings.csv").is_file():
                return folder / "radiological_gradings.csv"
    raise FileNotFoundError("radiological_gradings.csv not found next to the manifest's source images; "
                            "pass --gradings")


def column(header, *needles):
    for name in header:
        if all(n in name.lower().replace(" ", "").replace("_", "") for n in needles):
            return name
    return None


def number(text):
    try:
        value = float(str(text).strip())
    except ValueError:
        return None
    return value if np.isfinite(value) else None


def read_gradings(path, allowed_patients):
    """{patient_id: {level: {column: value}}} for allowed patients; level = IVD label (- 200 if > 200)."""
    with Path(path).open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"{path} is empty")
    header = list(rows[0])
    patient, level = column(header, "patient"), column(header, "ivd")
    if patient is None or level is None:
        raise ValueError(f"{path}: need a Patient and an IVD label column, got {header}")
    grade_columns = [h for h in header if h not in (patient, level)]
    out, skipped = defaultdict(dict), 0
    for row in rows:
        pid, raw = number(row[patient]), number(row[level])
        if pid is None or raw is None:
            skipped += 1
            continue
        pid = str(int(pid))
        if pid not in allowed_patients:
            continue
        lv = int(raw) - 200 if raw > 200 else int(raw)
        out[pid][lv] = {c: number(row[c]) for c in grade_columns}
    numeric = [c for c in grade_columns
               if len({g[c] for levels in out.values() for g in levels.values() if g[c] is not None}) >= 2]
    return dict(out), numeric, {"rows": len(rows), "unparsable_rows": skipped, "columns": header}


# ----------------------------------------------------------------------- G1 ---

def relation(graded, mask):
    if not graded:
        return "no_gradings"
    return ("equal" if graded == mask else "graded_subset_of_mask" if graded < mask else
            "graded_superset_of_mask" if graded > mask else "partial_overlap")


def linkage(cases, gt_discs, graded):
    """Counts per shift; GT level = graded level + shift."""
    table = {}
    for shift in SHIFTS:
        counts, examples = Counter(), []
        for case in cases:
            pid, mask = gt_discs[case]
            shifted = {lv + shift for lv in graded.get(pid, {})}
            kind = relation(shifted, mask)
            counts[kind] += 1
            if kind != "equal" and len(examples) < 8:
                examples.append({"case": case, "graded_plus_shift": sorted(shifted), "mask_disc_levels": sorted(mask)})
        table[shift] = {"counts": dict(counts), "examples": examples}
    best = max(SHIFTS, key=lambda s: (table[s]["counts"].get("equal", 0), s == 0))
    return table, best


# ----------------------------------------------------------------------- G2 ---

def class_rows(evaluation, arm):
    data = ed.read_json(evaluation / arm / "results.json")
    return {c["case"]: {r["class_id"]: r for r in c["classes"]} for c in data["cases"]}


def disc_split(loss, c, n_present, band):
    """(numbering, structure, boundary, far) and boundary FN/FP of class c, in class-Dice points."""
    per = loss[..., c] * n_present                       # (SIDES, CATEGORIES, BINS)
    parts = ed.split(per.sum(axis=(0, 2)), band)
    boundary_sides = [ed.split(per[i].sum(axis=1), band)[2] for i in range(2)]
    return parts, boundary_sides


def spearman(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    return float(stats.spearmanr(x, y).statistic)


def partial_spearman(x, y, z):
    """Spearman rho(x, y) with z partialled out (linear regression on ranks)."""
    if len(x) < 4 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    rx, ry, rz = (stats.rankdata(v) for v in (x, y, z))
    design = np.column_stack([np.ones_like(rz), rz])
    residual = [r - design @ np.linalg.lstsq(design, r, rcond=None)[0] for r in (rx, ry)]
    if np.ptp(residual[0]) == 0 or np.ptp(residual[1]) == 0:
        return None
    return float(np.corrcoef(*residual)[0, 1])


def cluster_bootstrap(rows, statistic, draws, seed):
    """95% CI of statistic(pool) over case-resampled pools; None when too few valid draws."""
    by_case = defaultdict(list)
    for r in rows:
        by_case[r["case"]].append(r)
    cases = sorted(by_case)
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(draws):
        pool = [r for i in rng.integers(0, len(cases), len(cases)) for r in by_case[cases[i]]]
        value = statistic(pool)
        if value is not None:
            values.append(value)
    if len(values) < draws // 2:
        return None
    return [float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))]


def pooled_rho(rows):
    return spearman([r["g"] for r in rows], [r["own_loss"] for r in rows])


def within_level_rho(rows):
    """Rank correlation with ranks taken inside each GT level, centred, then pooled.

    Levels whose grades or losses are constant contribute nothing (their centred ranks are 0).
    """
    by_level = defaultdict(list)
    for r in rows:
        by_level[r["level"]].append(r)
    xs, ys = [], []
    for group in by_level.values():
        if len(group) < 2:
            continue
        x = stats.rankdata([r["g"] for r in group])
        y = stats.rankdata([r["own_loss"] for r in group])
        xs.extend(x - x.mean())
        ys.extend(y - y.mean())
    xs, ys = np.asarray(xs), np.asarray(ys)
    if len(xs) < 3 or not xs.any() or not ys.any():
        return None
    return float((xs * ys).sum() / np.sqrt((xs ** 2).sum() * (ys ** 2).sum()))


def equalisation(rows, key, high, n_cases):
    """Main-Dice points regained if high-grade discs had the pooled mean own loss of the rest."""
    low = [r["own_loss"] for r in rows if r[key] < high]
    top = [r for r in rows if r[key] >= high]
    if not low or not top:
        return None
    reference = float(np.mean(low))
    gain = sum(max(0.0, r["own_loss"] - reference) / r["n_present"] for r in top) / n_cases
    positive = sum(max(0.0, r["own_loss"]) for r in rows)
    return {"low_mean_own": reference, "high_n": len(top), "low_n": len(low),
            "high_share_of_discs": len(top) / len(rows),
            "high_share_of_positive_own_loss": (sum(max(0.0, r["own_loss"]) for r in top) / positive
                                                if positive > 0 else None),
            "main_dice_points": gain}


def equalisation_within_level(rows, key, high, n_cases):
    """As equalisation(), but each high disc is compared with the low discs of its own level."""
    low = defaultdict(list)
    for r in rows:
        if r[key] < high:
            low[r["level"]].append(r["own_loss"])
    top = [r for r in rows if r[key] >= high]
    if not top:
        return None
    usable = [r for r in top if low.get(r["level"])]
    gain = sum(max(0.0, r["own_loss"] - float(np.mean(low[r["level"]]))) / r["n_present"]
               for r in usable) / n_cases
    return {"high_n": len(top), "high_with_same_level_reference": len(usable), "main_dice_points": gain}


def by_level(rows, key, high):
    out = {}
    for level in sorted({r["level"] for r in rows}):
        group = [r for r in rows if r["level"] == level]
        out[str(level)] = {"n": len(group), "mean_grade": float(np.mean([r[key] for r in group])),
                           "high_share": float(np.mean([r[key] >= high for r in group])),
                           "mean_own_loss": float(np.mean([r["own_loss"] for r in group])),
                           "mean_own_boundary": float(np.mean([r["own_boundary"] for r in group])),
                           "mean_gt_voxels": float(np.mean([r["gt_voxels"] for r in group]))}
    return out


def analyse(rows, columns, n_cases, draws, seed, high_rules):
    result = {}
    for col in columns:
        sub = [r for r in rows if r["grades"].get(col) is not None]
        if len(sub) < 3:
            continue
        flat = [dict(r, g=r["grades"][col]) for r in sub]
        groups = defaultdict(list)
        for r in flat:
            groups[r["g"]].append(r)
        entry = {
            "n_discs": len(flat),
            "rho_own": spearman([r["g"] for r in flat], [r["own_loss"] for r in flat]),
            "rho_own_ci": cluster_bootstrap(flat, pooled_rho, draws, seed),
            "rho_within_level": within_level_rho(flat),
            "rho_within_level_ci": cluster_bootstrap(flat, within_level_rho, draws, seed),
            "rho_level": spearman([r["g"] for r in flat], [r["level"] for r in flat]),
            "rho_own_size_partialled": partial_spearman(np.array([r["g"] for r in flat]),
                                                        np.array([r["own_loss"] for r in flat]),
                                                        np.array([r["gt_voxels"] for r in flat])),
            "rho_size": spearman([r["g"] for r in flat], [r["gt_voxels"] for r in flat]),
            "by_value": {str(v): {"n": len(g), "mean_arm_dice": float(np.mean([r["arm_dice"] for r in g])),
                                  "mean_own_loss": float(np.mean([r["own_loss"] for r in g])),
                                  "mean_own_boundary": float(np.mean([r["own_boundary"] for r in g])),
                                  "mean_numbering": float(np.mean([r["arm_numbering"] for r in g])),
                                  "mean_gt_voxels": float(np.mean([r["gt_voxels"] for r in g]))}
                         for v, g in sorted(groups.items())}}
        high = high_rules.get(col)
        if high is None:
            values = sorted(groups)
            high = values[len(values) // 2] if len(values) > 2 else values[-1]
        entry["high_threshold"] = high
        entry["equalisation"] = equalisation(flat, "g", high, n_cases)
        entry["equalisation_within_level"] = equalisation_within_level(flat, "g", high, n_cases)
        entry["by_level"] = by_level(flat, "g", high)
        result[col] = entry
    return result


def run(args):
    manifest = ed.read_json(args.geometry_manifest)
    records = {r["case"]: r for r in manifest["records"]}
    allowed = {str(int(r["patient_id"])) for r in manifest["records"] if r["split"] in ("train", "valid")}
    path = find_gradings(args.gradings, manifest)
    graded, columns, csv_info = read_gradings(path, allowed)
    out, sources, _, evaluation = ed.run_study(args)
    arms = sources[1:]
    rows_by_arm = {arm: class_rows(evaluation, arm) for arm in arms}
    cases = sorted(out["ceiling"]["cases"])
    gt_discs, n_present, gt_voxels = {}, {}, {}
    for case in cases:
        classes = rows_by_arm[arms[0]][case]
        present = {c for c, r in classes.items() if 1 <= c <= 19 and r["gt_voxels"] > 0}
        n_present[case] = len(present)
        gt_voxels[case] = {c: classes[c]["gt_voxels"] for c in present}
        gt_discs[case] = (str(int(records[case]["patient_id"])), {c - 10 for c in present if c in DISCS})
    table, shift = linkage(cases, gt_discs, graded)

    per_disc = {arm: [] for arm in arms}
    unmatched = Counter()
    for case in cases:
        pid, levels = gt_discs[case]
        n = n_present[case]
        ceiling_loss = out["ceiling"]["cases"][case]["loss"]
        for level in sorted(levels):
            c = level + 10
            grades = graded.get(pid, {}).get(level - shift)
            if grades is None:
                unmatched["gt_disc_without_grading"] += 1
                continue
            ceil_parts, _ = disc_split(ceiling_loss, c, n, args.band)
            for arm in arms:
                parts, (fn_b, fp_b) = disc_split(out[arm]["cases"][case]["loss"], c, n, args.band)
                r = rows_by_arm[arm][case][c]
                dice = 100 * 2 * r["intersection_voxels"] / (r["gt_voxels"] + r["pred_voxels"])
                if not np.isclose(100 - sum(parts), dice, atol=1e-6):
                    raise AssertionError(f"{arm} {case} class {c}: decomposition {100 - sum(parts):.6f} "
                                         f"!= results.json Dice {dice:.6f}")
                per_disc[arm].append({
                    "case": case, "patient": pid, "level": level, "class_id": c, "n_present": n,
                    "gt_voxels": gt_voxels[case][c], "arm_dice": dice, "ceiling_dice": 100 - sum(ceil_parts),
                    "own_loss": sum(parts) - sum(ceil_parts), "own_boundary": parts[2] - ceil_parts[2],
                    "arm_numbering": parts[0], "arm_structure": parts[1], "arm_boundary": parts[2],
                    "arm_far": parts[3], "arm_boundary_fn": fn_b, "arm_boundary_fp": fp_b, "grades": grades})
    primary_column = column(columns, *args.primary.lower().split()) if args.primary else None
    high_rules = {}
    if primary_column:
        high_rules[primary_column] = args.high
    analysis = {arm: analyse(per_disc[arm], columns, len(cases), args.bootstrap, args.seed, high_rules)
                for arm in arms}
    disc_own_total = {arm: sum(r["own_loss"] / r["n_present"] for r in per_disc[arm]) / len(cases) for arm in arms}
    primary_arm = args.primary_arm if args.primary_arm in arms else arms[-1]
    verdict = gate(analysis[primary_arm].get(primary_column), args.min_gain)
    verdict_within = gate(analysis[primary_arm].get(primary_column), args.min_gain, within=True)
    return dict(evaluation=evaluation, cases=cases, csv=str(path), csv_info=csv_info, columns=columns,
                linkage=table, shift=shift, per_disc=per_disc, unmatched=dict(unmatched), analysis=analysis,
                disc_own_total=disc_own_total, primary_arm=primary_arm, primary_column=primary_column,
                verdict=verdict, verdict_within_level=verdict_within, graded_counts=population(graded, records))


def gate(entry, min_gain, within=False):
    if entry is None:
        return {"pass": False, "reason": "primary grading column missing or constant"}
    if within:
        ci, eq = entry["rho_within_level_ci"], entry["equalisation_within_level"]
    else:
        ci, eq = entry["rho_own_ci"], entry["equalisation"]
    gain = None if eq is None else eq["main_dice_points"]
    ok_rho = ci is not None and ci[0] > 0
    ok_gain = gain is not None and gain >= min_gain
    return {"pass": bool(ok_rho and ok_gain), "rho_ci_above_zero": ok_rho, "equalisation_points": gain,
            "min_gain": min_gain, "reason": "" if ok_rho and ok_gain else
            ("own loss does not rise with the grade" if not ok_rho else "") +
            ("; " if not ok_rho and not ok_gain else "") +
            (f"equalisation ceiling < {min_gain} main-Dice points" if not ok_gain else "")}


def population(graded, records):
    counts = defaultdict(Counter)
    for r in records.values():
        if r["split"] not in ("train", "valid"):
            continue
        levels = graded.get(str(int(r["patient_id"])), {})
        counts[r["split"]][len(levels)] += 1
        if levels and sorted(levels) != list(range(min(levels), max(levels) + 1)):
            counts[r["split"]]["non_contiguous"] += 1
    return {split: dict(sorted(c.items(), key=str)) for split, c in counts.items()}


# ------------------------------------------------------------------- report ---

def fmt(value, digits=2):
    if value is None:
        return "-"
    return f"{value:.{digits}f}"


def report(res, args):
    lines = [f"# Grading-text gates (upsample = {args.upsample}, band = {args.band} px, "
             f"{len(res['cases'])} valid cases)", "",
             f"Gradings: `{res['csv']}` ({res['csv_info']['rows']} rows; columns {res['csv_info']['columns']}). "
             "Test patients are not read.", "",
             "## G1: graded IVD levels vs GT disc levels", "",
             "GT level = graded level + shift.", "",
             "| shift | equal | graded subset | graded superset | partial | no gradings |",
             "|---:|---:|---:|---:|---:|---:|"]
    for shift in SHIFTS:
        c = res["linkage"][shift]["counts"]
        lines.append(f"| {shift:+d} | {c.get('equal', 0)} | {c.get('graded_subset_of_mask', 0)} | "
                     f"{c.get('graded_superset_of_mask', 0)} | {c.get('partial_overlap', 0)} | "
                     f"{c.get('no_gradings', 0)} |")
    best = res["shift"]
    equal = res["linkage"][best]["counts"].get("equal", 0)
    lines += ["", f"Used shift {best:+d}: {equal}/{len(res['cases'])} cases have graded levels == GT disc levels."]
    if best != 0:
        lines.append("WARNING: the best shift is not 0; the IVD numbering differs from the mask's disc classes.")
    if equal >= 0.8 * len(res["cases"]):
        lines.append("=> The graded level set reveals the GT disc set. A text that lists graded levels leaks the "
                     "level count: the level-set-only control is mandatory and presence must not be encoded.")
    for ex in res["linkage"][best]["examples"]:
        lines.append(f"- {ex['case']}: graded {ex['graded_plus_shift']} vs mask {ex['mask_disc_levels']}")
    lines += ["", "Graded discs per patient (train / valid; test not read): "
              + "; ".join(f"{s}: {c}" for s, c in sorted(res["graded_counts"].items())),
              f"GT discs without a grading row: {res['unmatched'].get('gt_disc_without_grading', 0)}", "",
              "## G2: disc errors vs gradings", "",
              "own loss = arm - ceiling in class-Dice points of that disc (100 - Dice). rho = Spearman over discs; "
              "CI = case-cluster bootstrap; rho|size = disc GT voxels partialled out. Equalisation = main-Dice "
              "points regained if every disc at or above the threshold lost only the mean own loss of the rest "
              "(optimistic).", ""]
    for arm in res["analysis"]:
        lines += [f"### {arm}", "",
                  f"All GT discs together: own loss {fmt(res['disc_own_total'][arm])} main-Dice points "
                  f"({len(res['per_disc'][arm])} discs).", "",
                  "| column | discs | rho(grade, own) | 95% CI | rho given size | rho(grade, size) | high >= | "
                  "high discs | share of discs | share of own loss | equalisation pts |",
                  "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
        for col, e in res["analysis"][arm].items():
            eq = e["equalisation"] or {}
            ci = e["rho_own_ci"]
            lines.append(f"| {col} | {e['n_discs']} | {fmt(e['rho_own'])} | "
                         f"{'-' if ci is None else f'[{ci[0]:.2f}, {ci[1]:.2f}]'} | "
                         f"{fmt(e['rho_own_size_partialled'])} | {fmt(e['rho_size'])} | {fmt(e['high_threshold'], 0)} | "
                         f"{eq.get('high_n', '-')} | {fmt(eq.get('high_share_of_discs'))} | "
                         f"{fmt(eq.get('high_share_of_positive_own_loss'))} | {fmt(eq.get('main_dice_points'))} |")
        lines += ["", "Within level (G2b): ranks inside each GT disc level; equalisation against low-grade "
                  "discs of the same level.", "",
                  "| column | rho(grade, level) | rho within level | 95% CI | high discs with same-level reference | "
                  "equalisation within level pts |", "|---|---:|---:|---|---:|---:|"]
        for col, e in res["analysis"][arm].items():
            eq = e["equalisation_within_level"] or {}
            ci = e["rho_within_level_ci"]
            lines.append(f"| {col} | {fmt(e['rho_level'])} | {fmt(e['rho_within_level'])} | "
                         f"{'-' if ci is None else f'[{ci[0]:.2f}, {ci[1]:.2f}]'} | "
                         f"{eq.get('high_with_same_level_reference', '-')} / {eq.get('high_n', '-')} | "
                         f"{fmt(eq.get('main_dice_points'))} |")
        lines.append("")
        primary = res["primary_column"]
        if primary in res["analysis"][arm]:
            e = res["analysis"][arm][primary]
            lines += [f"{primary} by GT disc level (1 = most caudal):", "",
                      f"| level | discs | mean grade | share >= {fmt(e['high_threshold'], 0)} | own loss | "
                      "own boundary | GT voxels |", "|---:|---:|---:|---:|---:|---:|---:|"]
            for level, g in e["by_level"].items():
                lines.append(f"| {level} | {g['n']} | {fmt(g['mean_grade'])} | {fmt(g['high_share'])} | "
                             f"{fmt(g['mean_own_loss'])} | {fmt(g['mean_own_boundary'])} | "
                             f"{fmt(g['mean_gt_voxels'], 0)} |")
            lines.append("")
            lines += [f"{primary} by value:", "",
                      "| value | discs | arm Dice | own loss | own boundary | numbering | GT voxels |",
                      "|---:|---:|---:|---:|---:|---:|---:|"]
            for v, g in res["analysis"][arm][primary]["by_value"].items():
                lines.append(f"| {v} | {g['n']} | {fmt(g['mean_arm_dice'])} | {fmt(g['mean_own_loss'])} | "
                             f"{fmt(g['mean_own_boundary'])} | {fmt(g['mean_numbering'])} | "
                             f"{fmt(g['mean_gt_voxels'], 0)} |")
            lines.append("")
    v = res["verdict"]
    lines += ["## Verdict (pre-set rule)", "",
              f"Primary arm {res['primary_arm']}, column {res['primary_column']}: "
              f"{'PASS' if v['pass'] else 'FAIL'}. CI above 0: {v.get('rho_ci_above_zero')}; "
              f"equalisation {fmt(v.get('equalisation_points'))} pts (needs >= {v.get('min_gain')}). {v['reason']}"]
    w = res["verdict_within_level"]
    lines += ["", f"G2b within level: {'PASS' if w['pass'] else 'FAIL'}. CI above 0: {w.get('rho_ci_above_zero')}; "
              f"equalisation {fmt(w.get('equalisation_points'))} pts (needs >= {w.get('min_gain')}). {w['reason']}"]
    return lines


def write_csv(res, path):
    columns = res["columns"]
    keys = ("case", "patient", "level", "class_id", "n_present", "gt_voxels", "arm_dice", "ceiling_dice",
            "own_loss", "own_boundary", "arm_numbering", "arm_structure", "arm_boundary", "arm_far",
            "arm_boundary_fn", "arm_boundary_fp")
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("arm",) + keys + tuple(columns))
        for arm, rows in res["per_disc"].items():
            for r in rows:
                writer.writerow((arm,) + tuple(r[k] for k in keys) + tuple(r["grades"].get(c) for c in columns))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--budget", type=int, choices=(10, 20), required=True)
    parser.add_argument("--arms", nargs="+", help="arms under evaluation/<ckpt>_valid/pctXX (default: all scored)")
    parser.add_argument("--checkpoint", choices=("last", "best"), default="last")
    parser.add_argument("--upsample", choices=("nearest", "offset_linear"), default="offset_linear")
    parser.add_argument("--band", type=int, choices=ed.EDGES, default=3)
    parser.add_argument("--cache", help="frozen-A cache dir (as error_decomposition.py)")
    parser.add_argument("--geometry-manifest", type=Path, default=ROOT / "data/spider_image_geometry_manifest.json")
    parser.add_argument("--gradings", help="radiological_gradings.csv (default: next to the manifest's source images)")
    parser.add_argument("--primary", default="pfirr", help="substring of the primary grading column")
    parser.add_argument("--high", type=float, default=4, help="primary column value counted as high grade")
    parser.add_argument("--primary-arm", default="JOINT-pos-TA")
    parser.add_argument("--min-gain", type=float, default=0.3, help="G2 equalisation threshold, main-Dice points")
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    res = run(args)
    text = "\n".join(report(res, args)) + "\n"
    evaluation = res["evaluation"]
    (evaluation / "grading_gates.md").write_text(text)
    payload = {k: v for k, v in res.items() if k not in ("evaluation", "per_disc")}
    payload["linkage"] = {str(k): v for k, v in payload["linkage"].items()}
    (evaluation / "grading_gates.json").write_text(json.dumps(payload, indent=1, default=float))
    write_csv(res, evaluation / "grading_per_disc.csv")
    print(text)
    print(f"Written: {evaluation / 'grading_gates.md'}, grading_gates.json, grading_per_disc.csv")


if __name__ == "__main__":
    main()

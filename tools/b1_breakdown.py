"""Where does an arm's Dice change come from? Paired breakdown of a B1 (pseudo_ruler) run vs its base.

    python tools/b1_breakdown.py --study outputs/jointpos_mt_long_200e_seed42_for_next_20261207 \
        --pair pct10/A=pct10/A-B1 [--cases SPIDER_155 SPIDER_181]

Needs scripts/score.py results and the two run directories. Defaults to V7, teacher1,
valid. Use --upsample nearest for old scores. Writes b1_breakdown.md next to the tables.

B1 only renumbers vertebra/disc pseudo labels; it never changes tissue, canal or
background targets. A change that comes from B1's mechanism should therefore show
up as fewer wrong levels with level-blind tissue Dice unchanged, and canal Dice is a
built-in noise indicator. The training side shows how much B1 actually renumbered,
and the validation curve shows whether the difference persists or only exists at
the last checkpoint (a one-checkpoint difference cannot be told from run-to-run noise).
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from levelkey.cli.score import check_case_inventory, comparison_protocol, evaluation_directory  # noqa: E402
from levelkey.data.volume import CLASS_NAMES  # noqa: E402
from levelkey.evaluation.scoring import CATASTROPHIC_PERCENT, bootstrap  # noqa: E402

SHORT = ["bg"] + [n.split()[0] for n in CLASS_NAMES[1:10]] + ["canal"] + [n.split()[0] for n in CLASS_NAMES[11:]]

METRICS = (("dice", "Dice", 100), ("tissue_dice_vertebra", "tissue vertebra", 100),
           ("tissue_dice_disc", "tissue disc", 100), ("tissue_dice_canal", "tissue canal", 100),
           ("conditional_wrong_level_percent", "cond. wrong level %", 1),
           ("wrong_level_percent", "wrong level %", 1))


def read(path):
    return json.loads(Path(path).read_text())


def fmt(value, digits=2, signed=False):
    return "–" if value is None else (f"{value:+.{digits}f}" if signed else f"{value:.{digits}f}")


def paired(a, b, key, scale, exclude=()):
    diff = [scale * (b[c][key] - a[c][key]) for c in sorted(a)
            if c not in exclude and a[c][key] is not None and b[c][key] is not None]
    if not diff:
        return None, None, None, 0
    low, high = bootstrap(diff)
    return float(np.mean(diff)), low, high, len(diff)


def training_side(run, base):
    rows = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
    train = [r for r in rows if r["kind"] == "train"]
    base_train = [json.loads(line) for line in (base / "metrics.jsonl").read_text().splitlines()]
    base_train = [r for r in base_train if r["kind"] == "train"]
    warm = [r for r in train if r.get("unsupervised_weight", 0) > 0]
    out = {}
    for key in ("ruler_covered_fraction", "ruler_changed_fraction", "coverage_s1"):
        values = [r[key] for r in warm if key in r]
        out[key] = float(np.mean(values)) if values else None
    base_cov = [r["coverage_s1"] for r in base_train if r.get("unsupervised_weight", 0) > 0 and "coverage_s1" in r]
    out["base_coverage_s1"] = float(np.mean(base_cov)) if base_cov else None
    split = read(run / "split.json").get("pseudo_ruler", {})
    cases = split.get("cases", {})
    fits = [c["fit"].get("changed_fraction") for c in cases.values() if c.get("used")]
    fits = [f for f in fits if f is not None]
    out.update(ruler=split.get("ruler"), sigma=split.get("sigma_rows_at_224"),
               cases_with_ruler=split.get("cases_with_ruler"),
               cases_with_unlabeled=split.get("cases_with_unlabeled_slices"),
               fit_changed_median=float(np.median(fits)) if fits else None,
               fit_changed_over_5pct=int(sum(f > 0.05 for f in fits)))
    return out


def curve(run, upsample):
    values = {}
    for path in run.glob("valid_step_*.json"):
        block = read(path)["teacher1"]
        if block.get("upsample", "nearest") == upsample:
            values[int(path.stem.split("_")[-1])] = block["overall"]["dice"]
    return values


def where_labels_go(row, minimum=2.0):
    """'L1 94 / T12 5' for one GT row of a confusion matrix (percent of GT voxels)."""
    total = row.sum()
    order = np.argsort(row)[::-1]
    return " / ".join(f"{SHORT[k]} {100 * row[k] / total:.0f}" for k in order if 100 * row[k] / total >= minimum)


def case_detail(case, full_a, full_b):
    """Per-class Dice changes and where each numbered GT class goes, base vs B1."""
    ca = next(c for c in full_a["cases"] if c["case"] == case)
    cb = next(c for c in full_b["cases"] if c["case"] == case)
    lines = [f"### {case}", "", "| GT class | GT voxels | Dice base → B1 | base: GT voxels go to (%) | B1: GT voxels go to (%) |",
             "|---|---:|---:|---|---|"]
    ma, mb = np.asarray(ca["confusion"]), np.asarray(cb["confusion"])
    for ra, rb in zip(ca["classes"], cb["classes"]):
        k = ra["class_id"]
        if not ra["gt_voxels"] and not ra["pred_voxels"] and not rb["pred_voxels"]:
            continue
        dice = lambda r: "–" if r["dice"] is None else f"{100 * r['dice']:.1f}"
        go = lambda m: where_labels_go(m[k]) if m[k].sum() else f"(absent; predicted {int(m[:, k].sum())} vox)"
        lines.append(f"| {SHORT[k]} | {ra['gt_voxels']} | {dice(ra)} → {dice(rb)} | {go(ma)} | {go(mb)} |")
    return lines + [""]


def report(study, evaluation, base_name, b1_name, detail=(), *, checkpoint, upsample):
    lines = [f"## {base_name} → {b1_name}", ""]
    full_a, full_b = read(evaluation / base_name / "results.json"), read(evaluation / b1_name / "results.json")
    base_run, b1_run = study / base_name, study / b1_name
    protocol = comparison_protocol(base_run)
    if comparison_protocol(b1_run) != protocol:
        raise ValueError("The runs use different seeds, budgets, data or splits")
    for run, result in ((base_run, full_a), (b1_run, full_b)):
        if (result["checkpoint_kind"] != checkpoint or result.get("upsample", "nearest") != upsample
                or result["network"] != "teacher1" or result["split"] != "valid"
                or result.get("comparison_protocol", protocol) != protocol):
            raise ValueError(f"Score protocol differs at {run}")
        check_case_inventory(run, "valid", result["cases"], result["per_case"])
    a = {r["case"]: r for r in full_a["per_case"]}
    b = {r["case"]: r for r in full_b["per_case"]}
    if set(a) != set(b):
        raise ValueError("The two runs were scored on different cases")
    top = max(a, key=lambda c: abs(b[c]["dice"] - a[c]["dice"]))
    lines += ["| metric | mean A → B1 | Δ (95% CI) | Δ without " + top + " |", "|---|---:|---:|---:|"]
    for key, label, scale in METRICS:
        mean_a = np.mean([scale * a[c][key] for c in a if a[c][key] is not None])
        mean_b = np.mean([scale * b[c][key] for c in b if b[c][key] is not None])
        d, low, high, _ = paired(a, b, key, scale)
        d2, low2, high2, _ = paired(a, b, key, scale, exclude=(top,))
        lines.append(f"| {label} | {mean_a:.2f} → {mean_b:.2f} | {fmt(d, 2, True)} [{fmt(low, 2, True)}, {fmt(high, 2, True)}]"
                     f" | {fmt(d2, 2, True)} [{fmt(low2, 2, True)}, {fmt(high2, 2, True)}] |")
    cat = lambda rows: sorted(c for c in rows if (rows[c]["conditional_wrong_level_percent"] or 0) > CATASTROPHIC_PERCENT)
    lines += ["", f"Catastrophic (cond. wrong > {CATASTROPHIC_PERCENT:g}%): base {cat(a)}, B1 {cat(b)}", "",
              "Per case, sorted by Dice change (pp; cond. wrong in %):", "",
              "| case | Δ Dice | Δ tissue vert | Δ tissue disc | Δ tissue canal | cond. wrong A → B1 |",
              "|---|---:|---:|---:|---:|---:|"]
    for c in sorted(a, key=lambda c: b[c]["dice"] - a[c]["dice"], reverse=True):
        delta = lambda k: None if a[c][k] is None or b[c][k] is None else 100 * (b[c][k] - a[c][k])
        lines.append(f"| {c} | {fmt(delta('dice'), 2, True)} | {fmt(delta('tissue_dice_vertebra'), 2, True)} | "
                     f"{fmt(delta('tissue_dice_disc'), 2, True)} | {fmt(delta('tissue_dice_canal'), 2, True)} | "
                     f"{fmt(a[c]['conditional_wrong_level_percent'])} → {fmt(b[c]['conditional_wrong_level_percent'])} |")
    side = training_side(b1_run, base_run)
    lines += ["", "Training side (steps with pseudo-label weight > 0):", "",
              f"- ruler {side['ruler']}, sigma {side['sigma']}, rulers for {side['cases_with_ruler']}/"
              f"{side['cases_with_unlabeled']} cases with unlabeled slices; anchor fit changed A's own anchor "
              f"labels: median {fmt(None if side['fit_changed_median'] is None else 100 * side['fit_changed_median'])}%, "
              f"> 5% in {side['fit_changed_over_5pct']} cases",
              f"- pixels the ruler could act on: {fmt(None if side['ruler_covered_fraction'] is None else 100 * side['ruler_covered_fraction'])}% "
              f"of unlabeled pixels; teacher-numbered pixels among them whose argmax B1 changed: "
              f"{fmt(None if side['ruler_changed_fraction'] is None else 100 * side['ruler_changed_fraction'], 3)}%",
              f"- confident pseudo-label coverage: base {fmt(side['base_coverage_s1'], 4)}, B1 {fmt(side['coverage_s1'], 4)}"]
    ca, cb = curve(base_run, upsample), curve(b1_run, upsample)
    steps = sorted(set(ca) & set(cb))
    if steps:
        diffs = [100 * (cb[s] - ca[s]) for s in steps]
        half = [d for s, d in zip(steps, diffs) if s >= steps[-1] / 2]
        lines += ["", "Validation Dice during training (teacher1, pp, B1 − base):", "",
                  "| step | " + " | ".join(str(s) for s in steps) + " |", "|---|" + "---:|" * len(steps),
                  "| Δ | " + " | ".join(f"{d:+.2f}" for d in diffs) + " |", "",
                  f"Second half: mean {np.mean(half):+.2f} pp, B1 ahead at {sum(d > 0 for d in half)}/{len(half)} evaluations."]
    else:
        lines += ["", f"No shared training validation steps scored with {upsample}. Curve omitted."]
    lines.append("")
    for case in detail:
        lines += case_detail(case, full_a, full_b)
    return lines


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--pair", action="append", required=True, help="BASE=B1, run directories relative to --study")
    parser.add_argument("--checkpoint", choices=("last", "best"), default="last")
    parser.add_argument("--upsample", choices=("offset_linear", "nearest"), default="offset_linear")
    parser.add_argument("--output", type=Path, help="optional report path")
    parser.add_argument("--cases", nargs="*", default=(), help="also print per-class Dice and label destinations")
    args = parser.parse_args()
    study = args.study.resolve()
    evaluation = evaluation_directory(study, args.checkpoint, args.upsample, "teacher1")
    lines = [f"# B1 breakdown ({args.checkpoint}.pt, valid, teacher1, {args.upsample})", ""]
    for pair in args.pair:
        base, b1 = pair.split("=", 1)
        lines += report(study, evaluation, base, b1, args.cases,
                        checkpoint=args.checkpoint, upsample=args.upsample)
    text = "\n".join(lines)
    output = args.output or evaluation / "b1_breakdown.md"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(text)
    print(text)


if __name__ == "__main__":
    main()

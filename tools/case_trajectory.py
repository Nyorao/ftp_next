"""Are single structures of a valid case stable over training, or do they come and go? No training, no GPU.

    python tools/case_trajectory.py --study <study> \
        --pair JOINT-pos-TA=JOINT-pos-TA-RC --pair JOINT-pos-TA=JOINT-pos-TA-DS \
        --pair JOINT-pos-TA-K0=JOINT-pos-TA-K2v2-B --extra MT \
        --watch SPIDER_126:2,3,13 --watch SPIDER_160:8,18 --watch SPIDER_175:8,18

A run that lives elsewhere is given as --run JOINT-pos-TA-RC=/other/study/pct10/JOINT-pos-TA-RC.
Runs without validations are named in the report and skipped with their pairs.

Reads the native 20x20 confusion of every valid case from each run's valid_step_*.json
and, when present, score.py's results.json of last.pt. For every watched case and class
it prints one character per validation:

  Dice line   0..9 = Dice decile (9 = 90 or more)
  goes line   where most GT voxels of the class went: = own class, b background,
              - the next caudal level, + the next cranial level, x anything else

A class is "lost" at a validation when its Dice is below --lost (default 50). Only the
second half of training is judged, with the same steps for both runs of a pair:

  held       never lost          lost       always lost
  dropped    held, then lost up to the last validation without a recovery
  recovered  lost, then held up to the last validation
  flips      changes state at least twice

Reading of a pair: base loses it at >= 25 % of the validations = fluctuation; base at
<= 10 % and arm at >= 75 % = compatible with a module effect; anything between = undecided.

The last table puts a pair's difference next to the movement inside single runs: Dice
spread over the second half, number of (case, class) pairs of all cases that flip, and
the arm - base difference averaged over the second half instead of read at one checkpoint.

Limits: neighbouring validations of an EMA teacher are not independent and all arms share
one seed, so a stable curve does not prove that another seed would give the same result.
Runs trained before 2026-12-11 validated with nearest upsampling (shown per run); this
moves Dice by a few points, which matters for the difference table, not for "lost".
"""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.b1_breakdown import SHORT, where_labels_go  # noqa: E402

NUMBERED = tuple(range(1, 10)) + tuple(range(11, 20))
RARELY, OFTEN, MOSTLY = 0.10, 0.25, 0.75   # share of judged validations at which a structure is lost


def confusion_of(case):
    return np.asarray(case.get("confusion") or case["anatomy"]["confusion_gt_rows_pred_columns"], np.int64)


def class_dice(cm, c):
    """Percent, None when the case has no GT of this class."""
    if not cm[c].sum():
        return None
    return float(200 * cm[c, c] / (cm[c].sum() + cm[:, c].sum()))


def case_dice(cm):
    """Main metric of the project: mean over the GT-present foreground classes."""
    values = [class_dice(cm, c) for c in range(1, 20)]
    return float(np.mean([v for v in values if v is not None]))


def destination(cm, c):
    top = int(np.argmax(cm[c]))
    if top == c:
        return "="
    if top == 0:
        return "b"
    if top in NUMBERED and (top < 10) == (c < 10) and abs(top - c) == 1:
        return "+" if top > c else "-"
    return "x"


def load_run(run, network):
    """{step: {case: confusion}} and the upsampling method the validations used."""
    steps, methods = {}, set()
    for path in run.glob("valid_step_*.json"):
        data = json.loads(path.read_text())[network]
        steps[int(path.stem.rsplit("_", 1)[1])] = {c["case"]: confusion_of(c) for c in data["cases"]}
        methods.add(data.get("upsample", "nearest"))
    return dict(sorted(steps.items())), "/".join(sorted(methods))


def classify(lost):
    changes = sum(a != b for a, b in zip(lost, lost[1:]))
    if not changes:
        return "lost" if lost[0] else "held"
    if changes == 1:
        return "dropped" if lost[-1] else "recovered"
    return "flips"


def second_half(steps):
    return [s for s in steps if s > steps[-1] / 2]


def track(run, case, c, steps, threshold):
    dice = [class_dice(run[s][case], c) for s in steps]
    lost = [d < threshold for d in dice]
    return dict(state=classify(lost), lost=sum(lost), n=len(lost), low=min(dice), high=max(dice), last=dice[-1])


def verdict(base, arm):
    """Fixed before any result was seen; shares are of the judged validations."""
    base_share, arm_share = base["lost"] / base["n"], arm["lost"] / arm["n"]
    if not arm["lost"]:
        return "arm holds it"
    if base_share >= OFTEN:
        return "base loses it too: fluctuation"
    if base_share <= RARELY and arm_share >= MOSTLY:
        return "base holds it, arm does not: compatible with a module effect"
    return "undecided"


def flips_everywhere(run, steps, threshold):
    out = []
    for case in run[steps[0]]:
        for c in range(1, 20):
            if run[steps[0]][case][c].sum() and track(run, case, c, steps, threshold)["state"] != "held":
                out.append((case, c, track(run, case, c, steps, threshold)["state"]))
    return out


def scored_last(run, evaluation):
    """run = <study>/pct<budget>/<name>; score.py writes next to it."""
    path = run.parents[1] / "evaluation" / evaluation / run.parent.name / run.name / "results.json"
    if not path.exists():
        return None
    return {c["case"]: confusion_of(c) for c in json.loads(path.read_text())["cases"]}


def parse_watch(values):
    watch = {}
    for value in values:
        case, _, classes = value.partition(":")
        watch[case] = [int(c) for c in classes.split(",")]
        if not all(1 <= c <= 19 for c in watch[case]):
            raise ValueError(f"{value}: classes must be 1..19")
    return watch


def report(args):
    runs, missing = {}, {}
    folders = {name: Path(path) for name, path in (value.split("=", 1) for value in args.run)}
    pairs = [tuple(p.split("=", 1)) for p in args.pair]
    for name in [n for pair in pairs for n in pair] + args.extra:
        if name not in runs and name not in missing:
            folder = folders.setdefault(name, args.study / f"pct{args.budget}" / name).resolve()
            folders[name] = folder
            run, method = load_run(folder, args.network)
            if run:
                runs[name] = run, method
            else:
                missing[name] = "no valid_step_*.json in it" if folder.is_dir() else "no such folder"
    pairs = [pair for pair in pairs if not set(pair) & set(missing)]
    if not runs:
        raise FileNotFoundError(f"No run could be read: {missing}")
    watch = parse_watch(args.watch)
    lines = [f"# Case trajectories (pct{args.budget}, {args.network}, lost = Dice < {args.lost:g})", "",
             "| run | validations | steps | second half | upsample |", "|---|---:|---|---:|---|"]
    for name, (run, method) in runs.items():
        steps = list(run)
        lines.append(f"| {name} | {len(steps)} | {steps[0]}..{steps[-1]} | {len(second_half(steps))} | {method} |")
    lines += [f"\nSKIPPED {name}: {why} ({folders[name]})" for name, why in missing.items()]
    rows = []
    for case, classes in watch.items():
        for c in classes:
            lines += ["", f"## {case} {SHORT[c]} (class {c})", "", "```"]
            width = max(map(len, runs))
            for name, (run, _) in runs.items():
                steps = list(run)
                dice = [class_dice(run[s][case], c) for s in steps]
                if dice[0] is None:
                    raise ValueError(f"{case} has no GT voxels of class {c}")
                half = len(steps) - len(second_half(steps))
                cut = lambda text: text[:half] + "|" + text[half:]
                goes = "".join(destination(run[s][case], c) for s in steps)
                lines += [f"{name:<{width}}  Dice {cut(''.join(str(min(9, int(d // 10))) for d in dice))}",
                          f"{'':<{width}}  goes {cut(goes)}"]
                rows += [dict(run=name, case=case, class_id=c, name=SHORT[c], step=s, dice=round(d, 3), goes=g,
                              gt_voxels=int(run[s][case][c].sum()), pred_voxels=int(run[s][case][:, c].sum()),
                              to_own=int(run[s][case][c, c]), to_background=int(run[s][case][c, 0]))
                         for s, d, g in zip(steps, dice, goes)]
            lines += ["```", "", "| run | second half | lost | Dice min..max | last | last: GT voxels go to (%) |",
                      "|---|---|---:|---:|---:|---|"]
            for name, (run, _) in runs.items():
                steps = second_half(list(run))
                t = track(run, case, c, steps, args.lost)
                final, source = scored_last(folders[name], args.evaluation), "score"
                if final is None:
                    final, source = run[steps[-1]], "training validation"
                lines.append(f"| {name} | {t['state']} | {t['lost']}/{t['n']} | {t['low']:.1f}..{t['high']:.1f} | "
                             f"{class_dice(final[case], c):.1f} | {where_labels_go(final[case][c])} ({source}) |")
    lines += ["", "## Watched structures, base against arm (common steps of the second half)", "",
              "| base -> arm | structure | base | arm | reading |", "|---|---|---|---|---|"]
    for base, arm in pairs:
        steps = second_half(sorted(set(runs[base][0]) & set(runs[arm][0])))
        for case, classes in watch.items():
            for c in classes:
                a, b = (track(runs[n][0], case, c, steps, args.lost) for n in (base, arm))
                lines.append(f"| {base} -> {arm} | {case} {SHORT[c]} | {a['state']} {a['lost']}/{a['n']} | "
                             f"{b['state']} {b['lost']}/{b['n']} | {verdict(a, b)} |")
    lines += ["", "## How much does a single run move in the second half? (all valid cases)", "",
              "| run | mean Dice min..max (SD) | structures not held | of these flips | which |",
              "|---|---:|---:|---:|---|"]
    for name, (run, _) in runs.items():
        steps = second_half(list(run))
        means = [np.mean([case_dice(cm) for cm in run[s].values()]) for s in steps]
        moved = flips_everywhere(run, steps, args.lost)
        listed = ", ".join(f"{case.removeprefix('SPIDER_')} {SHORT[c]} {state}" for case, c, state in moved)
        lines.append(f"| {name} | {min(means):.2f}..{max(means):.2f} ({np.std(means, ddof=1) if len(means) > 1 else 0:.2f})"
                     f" | {len(moved)} | {sum(m[2] == 'flips' for m in moved)} | {listed or 'none'} |")
    lines += ["", "| arm - base | last | mean over second half | min..max | arm ahead | mean without watched cases |",
              "|---|---:|---:|---:|---:|---:|"]
    for base, arm in pairs:
        a, b = runs[base][0], runs[arm][0]
        steps = second_half(sorted(set(a) & set(b)))
        if set(a[steps[-1]]) != set(b[steps[-1]]):
            raise ValueError(f"{base} and {arm} were validated on different cases")
        delta = {s: {k: case_dice(b[s][k]) - case_dice(a[s][k]) for k in a[s]} for s in steps}
        mean = [np.mean(list(delta[s].values())) for s in steps]
        rest = [np.mean([v for k, v in delta[s].items() if k not in watch]) for s in steps]
        note = "" if runs[base][1] == runs[arm][1] else " (upsample differs)"
        lines.append(f"| {arm} - {base}{note} | {mean[-1]:+.2f} | {np.mean(mean):+.2f} | {min(mean):+.2f}..{max(mean):+.2f}"
                     f" | {sum(m > 0 for m in mean)}/{len(mean)} | {np.mean(rest):+.2f} |")
    return "\n".join(lines) + "\n", rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--budget", type=int, default=10)
    parser.add_argument("--pair", action="append", required=True, help="BASE=ARM, run names under pct<budget>")
    parser.add_argument("--run", action="append", default=[], help="NAME=folder of a run outside the study")
    parser.add_argument("--extra", nargs="*", default=[], help="further runs to show without a pair")
    parser.add_argument("--watch", action="append", required=True, help="CASE:class,class")
    parser.add_argument("--network", default="teacher1")
    parser.add_argument("--lost", type=float, default=50.0)
    parser.add_argument("--evaluation", default="last_valid_offset_linear", help="folder of score.py's last.pt results")
    parser.add_argument("--output-dir", type=Path, help="default <study>/evaluation/case_trajectory")
    args = parser.parse_args()
    text, rows = report(args)
    out = args.output_dir or args.study / "evaluation" / "case_trajectory"
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.md").write_text(text)
    with (out / "trajectory.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(text)
    print(f"written: {out}/report.md, {out}/trajectory.csv")


if __name__ == "__main__":
    main()

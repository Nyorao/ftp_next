"""Where does an arm's seed-to-seed spread come from? No training, no GPU.

    python tools/seed_variance.py --study 42=<study42> --study 43=<study43> --study 44=<study44> \
        --group pct10 --output-dir outputs/seed_variance_pct10

Each study is one seed's output directory of scripts/run_jointpos_mt_long.py. Score it first:

    python scripts/score.py --output-dir <study> --runs pct10/MT pct10/A pct10/JOINT-pos-TA

Reads <study>/evaluation/<checkpoint>_valid_offset_linear/<group>/<arm>/results.json and the
run's valid_step_*.json. An arm that a seed lacks is reported and left out for that seed;
differences between two arms use their common seeds only.

--split test reads the scores of score.py --split test instead (one look, design fixed before).

report.md holds six tables:

1. Scores of every seed, mean, sample SD (n - 1), SD ratio to MT and the one-sided F-test p
   (normal, independent seeds). With three seeds the F test needs an SD ratio above 4.4 for
   p < 0.05, so a smaller ratio is weak evidence.
2. Cases behind the spread. The seed variance of a mean over cases splits exactly into
   cov(case, mean) / cases; the share of a case is its part of the total. Shares sum to 100 %,
   a negative share means the case moves against the mean. "SD without" drops the case with
   the largest share, then the largest two.
3. Structures of those cases with the largest range over seeds, one value per seed.
4. History: best and last validation Dice, the drop between them, and the SD over the second
   half of training. A large drop points to late degradation, a small one to seeds that
   settle in different places. Read only within one upsampling method (shown per run).
5. Arm differences seed by seed. --candidate (default the fixed-reference arm K0) against
   --base (JOINT-pos-TA) also gets the rule fixed on 2026-12-28, before the K0 runs of the
   other seeds: "spread reduced" needs at least three common seeds, the candidate's SD at
   most half of the base's in both Dice and HD95, and a mean Dice at most 0.3 points lower.
   Two arms with the same true spread and independent seeds pass the SD half for one metric
   in 20 % of the cases, so passing is support, not proof.
6. The same differences case by case. Every case is first averaged over the common seeds; the
   bootstrap interval then resamples cases with these seeds held fixed, the t interval uses the
   seed means only (n = seeds). A claim about new patients needs the first, one about new
   seeds the second.

Limits: valid cases are also used to choose designs, seeds are few, and a case share says where the spread appears, not
what causes it. Every seed has its own frozen A, so the spread of JOINT-pos-TA includes A's.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import f as f_distribution, t as t_distribution

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools._studies import check_scores, studies_by_seed, study_argument, teacher_scores  # noqa: E402

METRICS = {"dice": ("Dice %", 100), "iou": ("IoU %", 100), "dice_union_present": ("union Dice %", 100),
           "hd95_mm": ("HD95 mm", 1), "assd_mm": ("ASSD mm", 1),
           "conditional_wrong_level_percent": ("wrong level %", 1), "catastrophic_cases": ("cases > 5% wrong", 1)}
SPLIT_METRICS = ("dice", "hd95_mm")
CASE_METRICS = tuple(m for m in METRICS if m != "catastrophic_cases")
MAX_SD_RATIO, MAX_DICE_LOSS = 0.5, 0.3


def read(path):
    return json.loads(Path(path).read_text())


def sd(values):
    return float(np.std(values, ddof=1)) if len(values) > 1 else float("nan")


def load(studies, group, arms, checkpoint, split="valid"):
    """{arm: {seed: results.json}} plus notes on what is missing."""
    runs, notes, sampling = {arm: {} for arm in arms}, [], {arm: {} for arm in arms}
    for seed, study in studies.items():
        for arm in arms:
            path = teacher_scores(study, checkpoint, split) / group / arm / "results.json"
            if not path.is_file():
                notes.append(f"seed {seed}: no scores of {arm} ({path})")
                continue
            result = read(path)
            run = study / group / arm
            rule = check_scores(path, result, seed, checkpoint, split, run)
            if rule is not None:
                sampling[arm].setdefault(rule, []).append(seed)
            if "comparison_protocol" not in result:
                # The first V7 study predates score receipts with an embedded split hash.
                from levelkey.cli.score import comparison_protocol
                if not (run / "config.json").is_file():
                    run = run.parent / Path(result["run"]).name
                result["comparison_protocol"] = comparison_protocol(run)
            runs[arm][seed] = result
    for arm, rules in sampling.items():
        if len(rules) > 1:
            raise ValueError(f"{arm} mixes reference_sampling rules between the seeds: {rules}")
    runs = {arm: by_seed for arm, by_seed in runs.items() if by_seed}
    cases = {tuple(sorted(r["case"] for r in result["per_case"]))
             for by_seed in runs.values() for result in by_seed.values()}
    if len(cases) != 1:
        raise ValueError("No scores found" if not cases else "Scored cases differ between the runs")
    protocols = {json.dumps({k: v for k, v in result["comparison_protocol"].items() if k in ("labelnum", "split_sha256")},
                            sort_keys=True)
                 for by_seed in runs.values() for result in by_seed.values() if "comparison_protocol" in result}
    if len(protocols) > 1:
        raise ValueError("Label budget or split differs between the runs")
    return runs, notes


def overall(result, metric):
    value = result["overall"].get(metric)
    return None if value is None else METRICS[metric][1] * value


def case_matrix(by_seed, metric):
    """seeds x cases in display units; cases without a value in any seed are dropped and returned."""
    names = sorted(r["case"] for r in next(iter(by_seed.values()))["per_case"])
    table = np.array([[np.nan if row[metric] is None else METRICS[metric][1] * row[metric]
                       for row in sorted(result["per_case"], key=lambda r: r["case"])]
                      for result in by_seed.values()], dtype=float)
    keep = np.isfinite(table).all(0)
    return table[:, keep], [n for n, k in zip(names, keep) if k], [n for n, k in zip(names, keep) if not k]


def shares(table):
    """Each case's part (%) of the seed variance of the case mean; None when the mean does not move."""
    means = table.mean(1)
    variance = means.var(ddof=1)
    if variance < 1e-12:
        return None
    centred = table - table.mean(0)
    return 100 * (centred * (means - means.mean())[:, None]).sum(0) / (len(table) - 1) / table.shape[1] / variance


def class_ranges(by_seed, case, metric, top):
    rows = []
    per_seed = [next(c for c in result["cases"] if c["case"] == case)["classes"] for result in by_seed.values()]
    for entries in zip(*per_seed):
        values = [None if e[metric] is None else METRICS[metric][1] * e[metric] for e in entries]
        known = [v for v in values if v is not None]
        if len(known) > 1:
            rows.append((max(known) - min(known), entries[0]["class_name"], values))
    return sorted(rows, key=lambda r: -r[0])[:top]


def history(run):
    """best / last validation Dice (%), drop and second-half SD from the training logs; None without logs."""
    rows, used = {}, set()
    for path in Path(run).glob("valid_step_*.json"):
        block = read(path)["teacher1"]
        used.add(block.get("upsample", "nearest"))
        rows[int(path.stem.rsplit("_", 1)[1])] = 100 * block["overall"]["dice"]
    if not rows:
        return None
    steps = sorted(rows)
    best = max(steps, key=lambda s: rows[s])
    return dict(upsample="/".join(sorted(used)), best_step=best, best=rows[best], last_step=steps[-1],
                last=rows[steps[-1]], drop=rows[best] - rows[steps[-1]],
                late_sd=sd([rows[s] for s in steps[len(steps) // 2:]]))


def verdict(base, candidate):
    """The rule fixed before the runs; base and candidate: {metric: values of the common seeds}."""
    if any(value is None for data in (base, candidate) for metric in SPLIT_METRICS for value in data[metric]):
        return "undecided: undefined Dice or HD95"
    if len(base["dice"]) < 3:
        return "undecided: fewer than three common seeds"
    ratios = {m: sd(candidate[m]) / sd(base[m]) if sd(base[m]) > 0 else float("inf") for m in SPLIT_METRICS}
    loss = float(np.mean(base["dice"]) - np.mean(candidate["dice"]))
    text = ", ".join(f"{METRICS[m][0].split()[0]} SD ratio {r:.2f}" for m, r in ratios.items())
    text += f", mean Dice {-loss:+.2f}"
    passed = all(r <= MAX_SD_RATIO for r in ratios.values()) and loss <= MAX_DICE_LOSS
    return ("spread reduced: " if passed else "NOT shown to reduce the spread: ") + text


def bootstrap(values, draws=10000, seed=0):
    """Same resampling as levelkey.evaluation.scoring.bootstrap; copied so that the tool needs no torch."""
    values, rng = np.asarray(values, dtype=float), np.random.default_rng(seed)
    means = values[rng.integers(0, len(values), (draws, len(values)))].mean(1)
    return np.percentile(means, [2.5, 97.5])


def paired_cases(first, second, metric):
    """Case differences first - second averaged over the common seeds; seeds: {seed: results.json}."""
    common = [s for s in first if s in second]
    a, names, dropped = case_matrix({s: first[s] for s in common}, metric)
    b, other, more = case_matrix({s: second[s] for s in common}, metric)
    keep = [n for n in names if n in other]
    if not keep:
        return None
    delta = a[:, [names.index(n) for n in keep]] - b[:, [other.index(n) for n in keep]]
    seed_means = delta.mean(1)
    half = (float(t_distribution.ppf(0.975, len(common) - 1)) * sd(seed_means) / len(common) ** 0.5
            if len(common) > 1 else float("nan"))
    return dict(cases=keep, delta=delta.mean(0), dropped=sorted(set(dropped + more)), seeds=common,
                mean=float(seed_means.mean()), over_cases=bootstrap(delta.mean(0)),
                over_seeds=(float(seed_means.mean() - half), float(seed_means.mean() + half)))


def number(value, digits=2, sign=False):
    return "-" if value is None or not np.isfinite(value) else f"{value:{'+' if sign else ''}.{digits}f}"


def table(header, rows):
    return ["| " + " | ".join(header) + " |", "|" + " --- |" * len(header),
            *("| " + " | ".join(str(c) for c in row) + " |" for row in rows), ""]


def report(runs, notes, studies, group, reference, base, candidate, top):
    seeds, lines, csv_rows = list(studies), ["# Seed spread", ""], []
    example = next(iter(next(iter(runs.values())).values()))
    lines += [f"{group}, {example['checkpoint_kind']}.pt, teacher1, {example['split']}, offset_linear.", ""]
    if example["checkpoint_kind"] == "best":
        lines += ["This checkpoint was selected on valid. Scores on that same split are optimistic.", ""]
    lines += [*(f"- MISSING {note}" for note in notes), ""] if notes else []

    lines += ["## 1. Scores per seed", ""]
    rows = []
    for metric, (name, _) in METRICS.items():
        for arm, by_seed in runs.items():
            values = {s: overall(r, metric) for s, r in by_seed.items()}
            known = [v for v in values.values() if v is not None]
            ratio = p = None
            if arm != reference and reference in runs:
                pairs = [(values[s], overall(r, metric)) for s, r in runs[reference].items()
                         if values.get(s) is not None and overall(r, metric) is not None]
                if len(pairs) > 1:
                    own, other = zip(*pairs)
                    if sd(other) > 0:
                        ratio = sd(own) / sd(other)
                        p = float(f_distribution.sf(ratio ** 2, len(pairs) - 1, len(pairs) - 1))
            rows.append([name, arm, *(number(values.get(s)) for s in seeds),
                         number(np.mean(known) if known else None), number(sd(known)), number(ratio), number(p, 3)])
    lines += table(["metric", "arm", *(f"seed {s}" for s in seeds), "mean", "SD", f"SD / {reference}", "F p"], rows)

    lines += ["## 2. Cases behind the spread", ""]
    rows, leaders = [], {}
    for metric in SPLIT_METRICS:
        for arm, by_seed in runs.items():
            if len(by_seed) < 2:
                continue
            values, names, dropped = case_matrix(by_seed, metric)
            if dropped:
                lines.append(f"- {arm}, {METRICS[metric][0]}: left out, undefined in a seed: {', '.join(dropped)}")
            part = shares(values) if names else None
            if part is None:
                continue
            order = np.argsort(-part)
            leaders[(metric, arm)] = [names[i] for i in order[:2]]
            without = [sd(np.delete(values, order[:k], 1).mean(1)) if len(names) > k else None for k in (1, 2)]
            rows.append([METRICS[metric][0], arm, number(sd(values.mean(1))), *(number(w) for w in without),
                         "; ".join(f"{names[i]} {part[i]:.0f}% ({' / '.join(number(v, 1) for v in values[:, i])})"
                                   for i in order[:top])])
            csv_rows += [dict(metric=metric, arm=arm, case=n, share_percent=part[i],
                              **{f"seed_{s}": values[k, i] for k, s in enumerate(by_seed)})
                         for i, n in enumerate(names)]
    lines += ["", *table(["metric", "arm", "SD", "SD without 1", "SD without 2",
                          "largest shares (values in seed order)"], rows)]

    lines += ["## 3. Structures of the two leading cases", ""]
    rows = []
    for (metric, arm), cases in leaders.items():
        for case in cases:
            for spread, name, values in class_ranges(runs[arm], case, metric, 3):
                rows.append([METRICS[metric][0], arm, case, name, number(spread, 1),
                             " / ".join(number(v, 1) for v in values)])
    lines += table(["metric", "arm", "case", "structure", "range", "values in seed order"], rows)

    lines += ["## 4. Training history (validation Dice in the log)", ""]
    rows = []
    for arm, by_seed in runs.items():
        for seed in by_seed:
            h = history(studies[seed] / group / arm)
            rows.append([arm, seed, "no logs", *["-"] * 4] if h is None else
                        [arm, seed, h["upsample"], f"{number(h['best'])} @ {h['best_step']}",
                         f"{number(h['last'])} @ {h['last_step']}", number(h["drop"]), number(h["late_sd"])])
    lines += table(["arm", "seed", "upsample", "best", "last", "drop", "SD of second half"], rows)

    lines += ["## 5. Differences within a seed", ""]
    rows = []
    pairs_of_arms = ((base, reference), (candidate, reference), (candidate, base))
    for first, second in pairs_of_arms:
        common = [s for s in seeds if s in runs.get(first, {}) and s in runs.get(second, {})]
        if not common:
            continue
        for metric in METRICS:
            pairs = [(overall(runs[first][s], metric), overall(runs[second][s], metric)) for s in common]
            values = {s: a - b for s, (a, b) in zip(common, pairs) if a is not None and b is not None}
            known = list(values.values())
            rows.append([f"{first} - {second}", METRICS[metric][0], *(number(values.get(s), sign=True) for s in seeds),
                         number(np.mean(known) if known else None, sign=True), number(sd(known))])
    lines += table(["difference", "metric", *(f"seed {s}" for s in seeds), "mean", "SD"], rows)
    paired, moved = [], []
    for first, second in pairs_of_arms:
        if not set(runs.get(first, {})) & set(runs.get(second, {})):
            continue
        for metric in CASE_METRICS:
            result = paired_cases(runs[first], runs[second], metric)
            if result is None:
                lines.append(f"- {first} - {second}, {metric}: no cases defined for both arms on all common seeds")
                continue
            interval = lambda pair: f"[{number(pair[0], sign=True)}, {number(pair[1], sign=True)}]"
            order = np.argsort(-np.abs(result["delta"]))
            paired.append([f"{first} - {second}", METRICS[metric][0], number(result["mean"], sign=True),
                           interval(result["over_cases"]), interval(result["over_seeds"]),
                           f"{(result['delta'] > 0).sum()}/{(result['delta'] < 0).sum()}",
                           number(np.median(result["delta"]), sign=True), str(len(result["cases"])),
                           ", ".join(result["dropped"]) or "-"])
            if metric in SPLIT_METRICS:
                moved.append([f"{first} - {second}", METRICS[metric][0],
                              "; ".join(f"{result['cases'][i]} {number(result['delta'][i], sign=True)}"
                                        for i in order[:top + 2])])
    lines += ["## 6. Paired over cases, averaged over the common seeds", ""]
    lines += table(["difference", "metric", "mean", "95% over cases", "95% over seeds (t)", "cases up/down",
                    "median case", "cases", "left out (undefined)"], paired)
    lines += table(["difference", "metric", "largest case differences"], moved)
    common = [s for s in seeds if s in runs.get(candidate, {}) and s in runs.get(base, {})]
    if common:
        picked = [{m: [overall(runs[arm][s], m) for s in common] for m in SPLIT_METRICS} for arm in (base, candidate)]
        lines += [f"**{candidate} against {base}** (seeds {', '.join(common)}): {verdict(*picked)}", ""]
    return "\n".join(lines), csv_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--study", type=study_argument, action="append", required=True, metavar="SEED=DIRECTORY")
    parser.add_argument("--group", default="pct10")
    parser.add_argument("--arms", nargs="+", default=["MT", "A", "JOINT-pos-TA", "JOINT-pos-TA-K0"])
    parser.add_argument("--reference", default="MT", help="arm whose SD is the denominator of the ratios")
    parser.add_argument("--base", default="JOINT-pos-TA")
    parser.add_argument("--candidate", default="JOINT-pos-TA-K0")
    parser.add_argument("--checkpoint", choices=("last", "best"), default="last")
    parser.add_argument("--split", choices=("valid", "test"), default="valid")
    parser.add_argument("--top", type=int, default=4, help="cases listed per arm in table 2")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    studies = studies_by_seed(parser, args.study)
    runs, notes = load(studies, args.group, args.arms, args.checkpoint, args.split)
    text, rows = report(runs, notes, studies, args.group, args.reference, args.base, args.candidate, args.top)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "report.md").write_text(text)
    if rows:
        fields = list(dict.fromkeys(key for row in rows for key in row))
        with (args.output_dir / "case_shares.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fields)
            writer.writeheader()
            writer.writerows(rows)
    print(text)
    print(f"Files: {args.output_dir}")


if __name__ == "__main__":
    main()

"""Why does tools/level_grades.py find 30% of the moved cases in one run and 70% in another? CPU, no inference.

    python tools/level_grades_why.py --study 43=<study43> --study 44=<study44> --output-dir <out> \
        [--checkpoints last best] [--labels best=<folder that holds pseudo_labels>]

The share found depends on two things: how far the margins of moved cases lie above those of rightly numbered cases
(the signal), and the alarm limit, which the 3 or 4 rightly numbered cases with the largest margins set alone.
  same limit   share found with one limit for all runs, the mean of theirs. Only the signal differs then
  AUC          a moved case has a larger margin than a rightly numbered one: no limit at all
  resampling   95% interval of a difference between two runs over the same resampled cases, limit set again
  folds        the same run with ten other splits into five folds
  parts        a difference = part of the limit + part of the signal (mean over both orders)
  tail         the rightly numbered cases with the largest margins, their margin in the other runs, and how well
               their discs were read: discs measured, discs of the chain, graded discs, order right on accepted pixels
  swap         readers learned from the other arm's measures: is it the reader or the measures of the case itself?
This explains a result that is already known. It changes no rule and no verdict of level_grades.py.
Writes grades_why.{md,json}.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools._studies import studies_by_seed, study_argument  # noqa: E402
from tools.level_consistency import fmt  # noqa: E402
from tools.level_grades import FALSE_ALARMS, auc, case_findings, case_measures, examine, grid_images, true_start  # noqa: E402
from tools.level_pseudo import ACCEPTED, case_counts, checked_runs, grid_labels, teacher_labels  # noqa: E402

DRAWS, SPLITS, TAIL = 1000, 10, 6


def arrays(row):
    """(cases, margins of the cases as they are, [case, 2] margins of the moved ones; -inf: moved the wrong way)."""
    cases = sorted(row["margins"])
    moved = np.array([[-np.inf if m is None else m for m in row["moved"][c]] for c in cases], float).reshape(-1, 2)
    return cases, np.array([row["margins"][c] for c in cases]), moved


def limit_of(margins):
    return max(0.0, float(np.quantile(margins, 1 - FALSE_ALARMS / 100, method="higher")))


def found(moved, limit):
    return 100 * float((moved > limit).mean())


def signal(margins, moved):
    values = np.concatenate((margins, moved.ravel()))
    return auc(values, np.arange(len(values)) >= len(margins))


def difference(a, b, rng, draws=DRAWS):
    """b minus a on the cases both have: the difference, its parts and its interval over resampled cases."""
    (names_a, right_a, moved_a), (names_b, right_b, moved_b) = arrays(a), arrays(b)
    common = sorted(set(names_a) & set(names_b))
    ia, ib = ([names.index(c) for c in common] for names in (names_a, names_b))
    right_a, moved_a, right_b, moved_b = right_a[ia], moved_a[ia], right_b[ib], moved_b[ib]

    def parts(pick):
        la, lb = limit_of(right_a[pick]), limit_of(right_b[pick])
        aa, ab, ba, bb = (found(m[pick], l) for m in (moved_a, moved_b) for l in (la, lb))
        return bb - aa, ((ab - aa) + (bb - ba)) / 2, ((ba - aa) + (bb - ab)) / 2
    whole = parts(np.arange(len(common)))
    drawn = [parts(rng.integers(0, len(common), len(common)))[0] for _ in range(draws)]
    return {"cases": len(common), "difference": whole[0], "limit_part": whole[1], "signal_part": whole[2],
            "interval": np.percentile(drawn, (2.5, 97.5)).tolist()}


def explain(runs, findings, quality, rng=None):
    """runs: {(arm, seed, checkpoint): (measured, truth)}; quality: {run: {case: dict}}."""
    rng = rng or np.random.default_rng(0)
    own, out = {}, {"runs": {}, "pairs": [], "swap": []}
    for key, (measured, truth) in runs.items():
        rows = [examine(measured, findings, truth, np.random.default_rng(i), controls=False) for i in range(SPLITS)]
        rows = [r and r["variants"]["own"] for r in rows]
        if all(rows):
            own[key] = rows[0]
            _, right, moved = arrays(rows[0])
            out["runs"]["/".join(key)] = {
                "limit": rows[0]["limit"], "found": rows[0]["found"], "auc": signal(right, moved),
                "right_middle": float(np.median(right)), "moved_middle": float(np.median(moved)),
                "folds": [min(r["found"] for r in rows), float(np.mean([r["found"] for r in rows])), max(r["found"] for r in rows)],
                "fold_limits": [min(r["limit"] for r in rows), max(r["limit"] for r in rows)]}
    if not own:
        return out
    shared = out["shared_limit"] = float(np.mean([r["limit"] for r in own.values()]))
    for key, row in own.items():
        entry = out["runs"]["/".join(key)]
        entry["found_shared"] = found(arrays(row)[2], shared)
        entry["tail"] = [{"case": c, "margin": row["margins"][c], **quality[key].get(c, {}),
                          "elsewhere": {"/".join(k): other["margins"].get(c) for k, other in own.items() if k != key}}
                         for c in sorted(row["margins"], key=lambda c: -row["margins"][c])[:TAIL]]
    keys = list(own)
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            if a[1] == b[1] and (a[0] == b[0]) != (a[2] == b[2]):            # same seed, one thing changed
                out["pairs"].append({"from": "/".join(a), "to": "/".join(b), **difference(own[a], own[b], rng)})
                if a[2] == b[2]:
                    for test, learn in ((a, b), (b, a)):
                        row = examine(runs[test][0], findings, runs[test][1], np.random.default_rng(0), source=runs[learn][0], controls=False)
                        if row and row["variants"]["own"]:
                            v = row["variants"]["own"]
                            out["swap"].append({"case_measures": "/".join(test), "reader": "/".join(learn),
                                                **{k: v[k] for k in ("limit", "found")}, "auc": signal(*arrays(v)[1:])})
    return out


def report(result):
    lines = ["# 不同运行的找回率为什么差这么多", "", "只解释已有结果，不改变 `level_grades.py` 的标准和判定。", "",
             f"所有运行共用的门槛是各自门槛的平均值 {fmt(result.get('shared_limit'))}。AUC 不用门槛，表示移动后的病例差值高于编号正确病例的概率。", "",
             "| 运行 | 门槛 | 找回 % | 共用门槛时找回 % | AUC | 正确病例差值中位数 | 移动后差值中位数 | 换 10 种分折：找回 %（最低 / 平均 / 最高） | 换分折：门槛 |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |"]
    for name, r in result["runs"].items():
        lines.append(f"| {name} | {fmt(r['limit'])} | {fmt(r['found'], 1)} | {fmt(r['found_shared'], 1)} | {fmt(r['auc'], 3)} | "
                     f"{fmt(r['right_middle'])} | {fmt(r['moved_middle'])} | {' / '.join(fmt(x, 1) for x in r['folds'])} | "
                     f"{' – '.join(fmt(x) for x in r['fold_limits'])} |")
    lines += ["", "## 差距拆成两部分", "", "后者减前者，只用两边都编号正确的病例。区间对病例重抽样，每次重新定门槛。", "",
              "| 从 | 到 | 病例 | 找回率差 | 来自门槛 | 来自信号 | 95% 区间 |", "| --- | --- | ---: | ---: | ---: | ---: | --- |"]
    for p in result["pairs"]:
        lines.append(f"| {p['from']} | {p['to']} | {p['cases']} | {fmt(p['difference'], 1, True)} | {fmt(p['limit_part'], 1, True)} | "
                     f"{fmt(p['signal_part'], 1, True)} | {fmt(p['interval'][0], 1, True)} 到 {fmt(p['interval'][1], 1, True)} |")
    lines += ["", "## 门槛由哪些病例决定", "", "编号正确、差值却最大的病例。前几例就决定了门槛。", "",
              "| 运行 | 病例 | 差值 | 测到的椎间盘 | 链上椎间盘 | 分级表 | 顺序正确 % | 同一病例在其他运行的差值 |",
              "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |"]
    for name, r in result["runs"].items():
        for t in r["tail"]:
            other = "，".join(f"{k} {fmt(v)}" for k, v in t["elsewhere"].items())
            lines.append(f"| {name} | {t['case']} | {fmt(t['margin'])} | {t.get('measured', '–')} | {t.get('chain', '–')} | "
                         f"{t.get('listed', '–')} | {fmt(t.get('order_right'), 1)} | {other} |")
    lines += ["", "## 互换读片回归", "", "| 病例测量来自 | 回归用谁的测量训练 | 门槛 | 找回 % | AUC |", "| --- | --- | ---: | ---: | ---: |"]
    for s in result["swap"]:
        lines.append(f"| {s['case_measures']} | {s['reader']} | {fmt(s['limit'])} | {fmt(s['found'], 1)} | {fmt(s['auc'], 3)} |")
    return lines


def folder_argument(value):
    name, sep, folder = value.partition("=")
    if not sep or not folder:
        raise argparse.ArgumentTypeError("expected CHECKPOINT=DIRECTORY")
    return name, Path(folder)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--study", type=study_argument, action="append", required=True, metavar="SEED=DIR")
    parser.add_argument("--group", default="pct10")
    parser.add_argument("--checkpoints", nargs="+", choices=("last", "best"), default=["last", "best"])
    parser.add_argument("--labels", type=folder_argument, action="append", default=[], metavar="CHECKPOINT=DIR",
                        help="output folder of the run that saved pseudo_labels for a checkpoint (default: --output-dir)")
    parser.add_argument("--main", default="JOINT-pos-TA-K0", help="fixed-reference LevelKey arm")
    parser.add_argument("--arms", nargs="*", default=["MT"], help="further arms")
    parser.add_argument("--gradings", help="radiological_gradings.csv (default: next to the source images)")
    parser.add_argument("--geometry-manifest", type=Path, help="default: the manifest in the run's config")
    parser.add_argument("--limit", type=int, help="first N unlabelled cases only, to try the command")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    studies, folders = studies_by_seed(parser, args.study), dict(args.labels)
    arms, sources, names = list(dict.fromkeys([args.main, *args.arms])), {}, None
    for args.checkpoint in args.checkpoints:
        configs, names, _ = checked_runs(args, studies, arms)
        names = names[:args.limit]
        for arm, seed in configs:
            folder = folders.get(args.checkpoint, args.output_dir) / "pseudo_labels" / f"{args.group}-{arm}-{seed}-{args.checkpoint}"
            missing = [c for c in names if not (folder / f"{c}.npz").is_file()]
            if missing or not (folder / "source.json").is_file():
                parser.error(f"{folder} does not hold the labels of all cases. Name the right folder with --labels {args.checkpoint}=DIR")
            sources[arm, seed, args.checkpoint] = folder
    config = configs[args.main, next(iter(studies))]
    findings, _, _ = case_findings(config, args, names)
    truth, images = grid_labels(config, names), dict(grid_images(config, names))
    runs, quality = {}, {}
    for key, folder in sources.items():
        arm, seed, checkpoint = key
        maps = teacher_labels(studies[seed] / args.group / arm, checkpoint, None, args.limit, names, folder)
        measured, starts, quality[key] = {}, {}, {}
        for case in names:
            label, accepted, (gt, spacing) = (maps[case] % ACCEPTED).astype(np.int64), maps[case] >= ACCEPTED, truth[case]
            measured[case] = case_measures(images[case], label, spacing)
            starts[case] = true_start(gt, label, accepted, spacing)
            row = case_counts(gt, label, accepted, spacing)
            wrong = row["wrong"] - row["best"]["fixed"] + row["best"]["broken"]
            quality[key][case] = {"measured": int(np.isfinite(measured[case][0]).any(1).sum()) if measured[case] else 0,
                                  "chain": row["discs"], "listed": len(findings[case]),
                                  "order_right": 100 * (1 - wrong / row["pixels"]) if row["pixels"] else None}
        runs[key] = measured, starts
        print(*key, "done", flush=True)
    result = explain(runs, findings, quality)
    lines = report(result)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "grades_why.md").write_text("\n".join(lines) + "\n")
    (args.output_dir / "grades_why.json").write_text(json.dumps(result, ensure_ascii=False) + "\n")
    print("\n".join(lines))
    return result


if __name__ == "__main__":
    main()

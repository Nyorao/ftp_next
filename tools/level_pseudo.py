"""Can whole-case numbering repair the pseudo labels a student learns from? One inference pass, no training.

    python tools/level_pseudo.py --study 43=<study43> --study 44=<study44> --output-dir <out>

tools/level_order.py showed on the valid cases that ordering the whole case and setting one start corrects
most level numbers AFTER training. That alone is post-processing, which MT can use just as well. The only
training-time use is to give the unlabelled cases corrected pseudo labels. This check asks if there is
anything to correct: the arm's EMA teacher labels every unlabelled training case, the training gate
(confidence, and the F1 tissue anchor if the arm has it) picks the pixels the student would see, and the same
rule, unchanged, renumbers the whole case. Hidden labels only judge the result.

Counted per accepted pixel whose tissue is right and which has a level (vertebrae and discs):
  vote   one order and one start for the whole case, the start the arm's own numbers of all slices agree on
  each   control: every structure takes its own majority number and may repeat one
Pixels behind the canal line keep their number, so arches stay wrong if they were. The row "labels" applies the
rule to the hidden labels themselves on the training grid: what it breaks there is the rule's own error.

Rules fixed on 2026-12-30, before any result. A training design with corrected pseudo labels needs all of
them for the main arm, rule "vote", in every seed:
  room     at least 0.5% of these pixels carry a wrong number
  repair   fixed minus broken pixels are at least 50% of the wrong ones
  harm     at most 0.5% of the right ones become wrong, and no case loses more than 10 points
  spread   more pixels are fixed than broken without the case that has most wrong pixels
Other arms are reported only. A trained 6000 steps, so it stands in for a weaker, earlier teacher.
Limits: final teacher, no augmentation; tissue errors are not touched; a pass says the labels get better, not
that the student does. That needs "trained on corrected labels" against "same numbering after training".
Writes pseudo.{md,json}.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools._studies import studies_by_seed, study_argument  # noqa: E402
from tools.level_consistency import FAMILY, NUMBERED, fmt, hardest, percent, pseudo_confusions, read_json, train_cache  # noqa: E402
from tools.level_order import renumber  # noqa: E402

MIN_ROOM, MIN_REPAIR, MAX_BROKEN, MAX_LOSS, BAD_CASE = 0.5, 50.0, 0.5, 10.0, 5.0
RULES = {"vote": "整例顺序加一个起点（主规则）", "each": "对照：每个结构各自投票"}


def grid_spacing(png, case, slices, size):
    """mm per (slice, row, column) of the training grid, from the header of the case's label volume."""
    import SimpleITK as sitk
    reader = sitk.ImageFileReader()
    reader.SetFileName(str(Path(png).parent / "mha/train/label" / f"{case}.mha"))
    reader.ReadImageInformation()
    shape, spacing = np.array(reader.GetSize()[::-1]), np.array(reader.GetSpacing()[::-1], float)
    axis = int(shape.argmin())
    if shape[axis] != slices:
        raise ValueError(f"{case}: {slices} slices, but the volume is {tuple(shape)}")
    return np.concatenate((spacing[[axis]], np.delete(spacing * shape, axis) / np.asarray(size, float)))


def label_counts(gt, spacing):
    return case_counts(gt, gt, np.ones(gt.shape, bool), spacing)


def case_counts(gt, label, accepted, spacing):
    """Accepted pixels with a level and the right tissue: how many are wrong, fixed and broken by each rule."""
    label = label.astype(np.int64)
    use = accepted & NUMBERED[gt] & (FAMILY[gt] == FAMILY[label])
    wrong = use & (label != gt)
    out = {"pixels": int(use.sum()), "wrong": int(wrong.sum())}
    for rule, volume in renumber(label, spacing, tuple(RULES)).items():
        bad = use & (volume != gt)
        out[rule] = {"fixed": int((wrong & ~bad).sum()), "broken": int((bad & ~wrong).sum())}
    return out


def pool(by_case):
    rows = list(by_case.values())
    pixels, wrong = sum(r["pixels"] for r in rows), sum(r["wrong"] for r in rows)
    out = {"cases": len(rows), "pixels": pixels, "wrong": wrong, "wrong_percent": percent(wrong, pixels),
           "bad_cases": sum(r["wrong"] > BAD_CASE / 100 * r["pixels"] for r in rows)}
    for rule in RULES:
        fixed, broken = (sum(r[rule][k] for r in rows) for k in ("fixed", "broken"))
        left = {c: r["wrong"] - r[rule]["fixed"] + r[rule]["broken"] for c, r in by_case.items()}
        change = {c: 100 * (r["wrong"] - left[c]) / r["pixels"] for c, r in by_case.items() if r["pixels"]}
        worst = min(sorted(change), key=change.get) if change else None
        out[rule] = {"fixed": fixed, "broken": broken, "net_percent": percent(fixed - broken, wrong),
                     "broken_percent": percent(broken, pixels - wrong), "left_percent": percent(sum(left.values()), pixels),
                     "bad_cases": sum(left[c] > BAD_CASE / 100 * r["pixels"] for c, r in by_case.items()),
                     "worst_case": worst, "worst_change": change.get(worst)}
    return out


def verdict(by_seed, without_hardest):
    rows = [(r, r["vote"]) for r in by_seed.values()]
    at_least = lambda value, limit: value is not None and value >= limit
    return {f"编号错误的像素至少占 {MIN_ROOM}%": all(at_least(r["wrong_percent"], MIN_ROOM) for r, _ in rows),
            f"净修正至少 {MIN_REPAIR:.0f}% 的错误像素": all(at_least(v["net_percent"], MIN_REPAIR) for _, v in rows),
            f"改错不超过原来正确的 {MAX_BROKEN}%": all(v["broken_percent"] is not None and v["broken_percent"] <= MAX_BROKEN for _, v in rows),
            f"没有病例下降超过 {MAX_LOSS:.0f} 个百分点": all(at_least(v["worst_change"], -MAX_LOSS) for _, v in rows),
            "去掉错误最多的病例后，改对仍多于改错": all(r["vote"]["fixed"] > r["vote"]["broken"] for r in without_hardest.values())}


def run(args, studies):
    from levelkey.utils import resolve_device
    device = resolve_device(args.device)
    arms = list(dict.fromkeys([args.main, *args.arms]))
    configs, unlabelled = {}, {}
    for arm in arms:                        # everything is checked before the first inference
        for seed, study in studies.items():
            folder = study / args.group / arm
            config = configs[arm, seed] = read_json(folder / "config.json")
            if str(config["seed"]) != seed:
                raise ValueError(f"{folder}: trained with seed {config['seed']}, given as {seed}")
            if arm == args.main and config.get("reference_sampling", "random") != "fixed":
                raise ValueError(f"{folder}: not a fixed-reference run. Studies from before 2026-12-29 call it JOINT-pos-TA-K0")
            if not (folder / f"{args.checkpoint}.pt").is_file():
                raise FileNotFoundError(folder / f"{args.checkpoint}.pt")
            train_cache(config)
            unlabelled[arm, seed] = sorted(read_json(folder / "split.json")["unlabeled_cases"])
    if len({tuple(v) for v in unlabelled.values()}) != 1:
        raise ValueError("The runs have different unlabelled cases")
    cases, labels = {arm: {seed: {} for seed in studies} for arm in arms}, {}
    for (arm, seed), config in configs.items():
        def keep(case, gt, label, accepted, rows=cases[arm][seed], png=config["root_path"]):
            spacing = grid_spacing(png, case, len(gt), gt.shape[1:])
            rows[case] = case_counts(gt, label, accepted, spacing)
            if case not in labels:
                labels[case] = label_counts(gt, spacing)
        pseudo_confusions(studies[seed] / args.group / arm, args.checkpoint, device, args.limit, keep)
    result = {"labels": pool(labels)}
    pooled = {arm: {seed: pool(rows) for seed, rows in by_seed.items()} for arm, by_seed in cases.items()}
    rest = {}
    for seed, rows in cases[args.main].items():
        skip = hardest(rows, "wrong")
        rest[seed] = {"case": skip, **pool({c: r for c, r in rows.items() if c != skip})}
    checks = verdict(pooled[args.main], rest)
    result.update({"checkpoint": args.checkpoint, "group": args.group, "limit": args.limit, "arms": pooled,
                   "without_hardest": rest, "cases": cases,
                   "verdict": {"passed": all(checks.values()) and args.limit is None, "checks": checks}})
    return result, report(result, args)


def report(result, args):
    lines = [f"# 整例编号能修正多少伪标签（{args.group}，{args.checkpoint}.pt 的 EMA 教师，不训练）", "",
             "只统计无标注训练病例中已被训练规则采用、组织判对、带节段编号的像素。隐藏真值只用来判断对错。", ""]
    if args.limit is not None:
        lines += [f"**只跑了前 {args.limit} 个病例，不能用来判定。**", ""]
    lines += ["| 方法 | 种子 | 编号方式 | 病例 | 像素 | 原来编号错 % | 编号后错 % | 净修正 % | 改错 % | "
              f"错号超过 {BAD_CASE:.0f}% 的病例 | 下降最多的病例 | 变化 |", "| --- | --- | --- |" + " ---: |" * 6 + " --- | --- | ---: |"]
    named = [("真值", "–", result["labels"])] + [(arm, seed, row) for arm, by_seed in result["arms"].items() for seed, row in by_seed.items()]
    named += [(f"{args.main} 去掉 {row['case']}", seed, row) for seed, row in result["without_hardest"].items()]
    for name, seed, row in named:
        for rule, label in RULES.items():
            v = row[rule]
            lines.append(f"| {name} | {seed} | {label} | {row['cases']} | {row['pixels']} | {fmt(row['wrong_percent'])} | "
                         f"{fmt(v['left_percent'])} | {fmt(v['net_percent'], 1)} | {fmt(v['broken_percent'])} | "
                         f"{row['bad_cases']} → {v['bad_cases']} | {v['worst_case'] or '–'} | {fmt(v['worst_change'], 1, True)} |")
    lines += ["", f"## 错误最多的病例（{args.main}）", "", "| 种子 | 病例 | 原来编号错 % | 编号后错 % | 占该种子全部错误 % |",
              "| --- | --- | ---: | ---: | ---: |"]
    for seed, rows in result["cases"][args.main].items():
        total = sum(r["wrong"] for r in rows.values())
        for case, r in sorted(rows.items(), key=lambda item: (-item[1]["wrong"], item[0]))[:8]:
            if r["wrong"]:
                left = r["wrong"] - r["vote"]["fixed"] + r["vote"]["broken"]
                lines.append(f"| {seed} | {case} | {fmt(percent(r['wrong'], r['pixels']), 1)} | {fmt(percent(left, r['pixels']), 1)} | "
                             f"{fmt(percent(r['wrong'], total), 1)} |")
    lines += ["", f"## 判定（{args.main}，主规则，每个种子都要满足）", ""]
    lines += [f"- {'通过' if ok else '未通过'}：{name}" for name, ok in result["verdict"]["checks"].items()]
    lines += ["", "**结论：" + ("可以设计“用整例编号修正伪标签”的训练。" if result["verdict"]["passed"] else "不进入训练设计。") + "** "
              "通过只说明伪标签变好。训练是否有用，要与“训练后再做同样的编号”比较。"]
    return lines


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--study", type=study_argument, action="append", required=True, metavar="SEED=DIR")
    parser.add_argument("--group", default="pct10")
    parser.add_argument("--checkpoint", choices=("last", "best"), default="last")
    parser.add_argument("--main", default="JOINT-pos-TA-K0", help="fixed-reference LevelKey arm")
    parser.add_argument("--arms", nargs="*", default=["MT", "A"], help="further arms")
    parser.add_argument("--limit", type=int, help="first N unlabelled cases only, to try the command")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    result, lines = run(args, studies_by_seed(parser, args.study))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "pseudo.md").write_text("\n".join(lines) + "\n")
    (args.output_dir / "pseudo.json").write_text(json.dumps(result, ensure_ascii=False) + "\n")
    print("\n".join(lines))
    return result


if __name__ == "__main__":
    main()

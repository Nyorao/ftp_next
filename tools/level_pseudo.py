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
rule to the hidden labels themselves on the training grid: what it breaks there is the rule's own error. It
runs first, on the CPU, and the script stops before any inference if more than 5% break: that is a bug, not a
result. (The first version read the training grid with SI and AP swapped and broke 21.9% of the labels; its
numbers after numbering are void. The rules below did not change.)

Rules fixed on 2026-12-30, before any result. A training design with corrected pseudo labels needs all of
them for the main arm, rule "vote", in every seed:
  room     at least 0.5% of these pixels carry a wrong number
  repair   fixed minus broken pixels are at least 50% of the wrong ones
  harm     at most 0.5% of the right ones become wrong, and no case loses more than 10 points
  spread   more pixels are fixed than broken without the case that has most wrong pixels
RESULT (user, 2026-12-31, seeds 43/44): not met. Net repair 24.0/12.8%, broken 1.42%, SPIDER_166 loses 36 and 41
points. The number of badly named cases halves, but where most slices are shifted together the vote shifts the
whole case. Whole-case numbering by votes therefore stays post-processing.

A second question, added after that result and before its own: can the TEXT of a case fix the start? The graded
disc levels of radiological_gradings.csv say how many discs the case has and which is the lowest:
  list      if the chain has exactly as many disc places as the list spans, the lowest one gets the lowest
            listed number. Otherwise the chain is not confirmed and the case keeps its predicted numbers
  end       control without text: the lowest disc is 1, or 2 if a vertebra lies below it
  shuffled  control: "list" with another case's list
  best      upper bound, not usable: the start that suits the hidden labels best
Rules, again for the main arm in every seed: the five above for "list"; its net repair is at least 10 points
above that of vote, end and shuffled, or the text is not what helps; and the list equals the labelled discs in
at least 95% of the labelled training cases (truth of labelled cases only). The question was raised by errors
seen on these same cases, so a pass is a reason for one training run, not evidence for the paper. Lists are used
in training only, and a method that uses them is "semi-supervised with report-level weak labels".

RESULT of it (user, 2026-12-31): not met. Net repair -48.3/-49.3%: on the labels themselves the list confirms only 85
of 151 chains. The lists are not the reason (level_filter.py: 149 of 151 equal the labelled discs), the chain does not
count every disc, and an equal count does not say that no disc is missing at one end and added at the other. Even the
best start would break 0.91/0.78% and cost one case 30 points. Renumbering pseudo labels is closed; whether the same
order can tell which pixels to leave OUT is tools/level_filter.py.

Other arms are reported only. A trained 6000 steps, so it stands in for a weaker, earlier teacher.
Limits: final teacher, no augmentation; tissue errors are not touched; a pass says the labels get better, not
that the student does. That needs "trained on corrected labels" against "same numbering after training".
Writes pseudo.{md,json} and pseudo_labels/, the teachers' labels, so that a second run needs no inference.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools._studies import studies_by_seed, study_argument  # noqa: E402
from tools.level_consistency import (FAMILY, LIST_MATCH, NUMBERED, derangement, fmt, graded_lists, hardest,  # noqa: E402
                                     labelled_discs, percent, pseudo_confusions, read_json, train_cache)
from tools.level_order import each_numbers, place_map, voted_start, with_numbers  # noqa: E402

MIN_ROOM, MIN_REPAIR, MAX_BROKEN, MAX_LOSS, BAD_CASE = 0.5, 50.0, 0.5, 10.0, 5.0
MAX_LABELS_BROKEN = 5.0
ACCEPTED = 32          # added to the class of an accepted pixel in the saved label maps
RULES = {"vote": "整例顺序加一个起点（主规则）", "each": "对照：每个结构各自投票",
         "list": "分级表核对后定起点", "end": "对照：最低的椎间盘记为 1", "shuffled": "对照：换成别人的分级表",
         "best": "上限：起点取真值最合适的"}
MIN_GAIN = 10.0


def upright_grid(volume):
    """[slice, AP, SI] as the dataset reads slices (PNG transposed) -> [slice, SI, AP] with row 0 cranial."""
    return volume.transpose(0, 2, 1)


def grid_spacing(png, case, slices, size):
    """mm per (slice, SI, AP) of the upright training grid, from the header of the case's label volume."""
    import SimpleITK as sitk
    reader = sitk.ImageFileReader()
    reader.SetFileName(str(Path(png).parent / "mha/train/label" / f"{case}.mha"))
    reader.ReadImageInformation()
    shape, spacing = np.array(reader.GetSize()[::-1]), np.array(reader.GetSpacing()[::-1], float)
    axis = int(shape.argmin())
    if shape[axis] != slices:
        raise ValueError(f"{case}: {slices} slices, but the volume is {tuple(shape)}")
    return np.concatenate((spacing[[axis]], np.delete(spacing * shape, axis) / np.asarray(size, float)))


def grid_labels(config, cases):
    """{case: (hidden labels [slice, SI, AP], voxel size in mm)} on the training grid."""
    from levelkey.data.dataset import SpiderSliceDataset
    from levelkey.data.volume import group_complete_slices
    from tools.e1_alignment_checks import hidden_label
    dataset = SpiderSliceDataset(config["root_path"], "train", config["image_size"], augment=False)
    groups, index = group_complete_slices(dataset.names), {n: i for i, n in enumerate(dataset.names)}
    out = {}
    for case in cases:
        gt = upright_grid(np.stack([hidden_label(dataset, index[n]).numpy() for n in groups[case]])).astype(np.uint8)
        out[case] = gt, grid_spacing(config["root_path"], case, len(gt), gt.shape[1:])
    return out


def teacher_labels(run, checkpoint, device, limit, cases, folder):
    """{case: upright [slice, SI, AP] class, + ACCEPTED where the student would see it}, from disk if saved before."""
    from levelkey.utils import file_hash
    meta = {"checkpoint": file_hash(run / f"{checkpoint}.pt")}
    files, stamp = {c: folder / f"{c}.npz" for c in cases}, folder / "source.json"
    if stamp.is_file() and read_json(stamp) != meta:
        raise ValueError(f"{folder} holds the labels of other weights. Use another --output-dir")
    if not (stamp.is_file() and all(f.is_file() for f in files.values())):
        folder.mkdir(parents=True, exist_ok=True)
        stamp.write_text(json.dumps(meta) + "\n")

        def keep(case, gt, label, accepted, _):
            np.savez_compressed(files[case], labels=upright_grid(label.astype(np.uint8) + ACCEPTED * accepted.astype(np.uint8)))
        pseudo_confusions(run, checkpoint, device, limit, keep)
    out = {}
    for case, path in files.items():
        with np.load(path) as saved:
            out[case] = saved["labels"]
    return out


def label_counts(gt, spacing, listed=(), other=()):
    return case_counts(gt, gt, np.ones(gt.shape, bool), spacing, listed, other)


def listed_start(chain, listed):
    """The start a list of disc levels gives, or None if it does not confirm the number of disc places."""
    if chain is None or not listed or len(chain.points) != max(listed) - min(listed) + 1:
        return None
    return min(listed) - 1


def case_counts(gt, label, accepted, spacing, listed=(), other=()):
    """Accepted pixels with a level and the right tissue: how many are wrong, fixed and broken by each rule."""
    gt, label = gt.astype(np.int64), label.astype(np.int64)
    use = accepted & NUMBERED[gt] & (FAMILY[gt] == FAMILY[label])
    wrong = use & (label != gt)
    places, chain, tables = place_map(label, spacing)
    known = chain is not None
    shifts = (gt - 10 * (gt > 10) - places)[use & (places > -90)]
    values, counts = np.unique(shifts, return_counts=True)
    starts = {"vote": voted_start(chain, tables) if known else None, "end": int(chain.below) if known else None,
              "list": listed_start(chain, listed), "shuffled": listed_start(chain, other),
              "best": int(values[counts.argmax()]) if len(values) else None}
    out = {"pixels": int(use.sum()), "wrong": int(wrong.sum()), "discs": len(chain.points) if known else 0,
           "listed": len(listed), "starts": starts}
    for rule in RULES:
        if rule == "each":
            volume = with_numbers(label, places, each_numbers(label, places, tables))
        else:
            volume = label if starts[rule] is None else with_numbers(label, places, places + starts[rule])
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
                     "worst_case": worst, "worst_change": change.get(worst),
                     "used": sum(rule == "each" or r["starts"][rule] is not None for r in rows)}
    return out


def verdict(by_seed, without_hardest, rule="vote"):
    rows = [(r, r[rule]) for r in by_seed.values()]
    at_least = lambda value, limit: value is not None and value >= limit
    return {f"编号错误的像素至少占 {MIN_ROOM}%": all(at_least(r["wrong_percent"], MIN_ROOM) for r, _ in rows),
            f"净修正至少 {MIN_REPAIR:.0f}% 的错误像素": all(at_least(v["net_percent"], MIN_REPAIR) for _, v in rows),
            f"改错不超过原来正确的 {MAX_BROKEN}%": all(v["broken_percent"] is not None and v["broken_percent"] <= MAX_BROKEN for _, v in rows),
            f"没有病例下降超过 {MAX_LOSS:.0f} 个百分点": all(at_least(v["worst_change"], -MAX_LOSS) for _, v in rows),
            "去掉错误最多的病例后，改对仍多于改错": all(r[rule]["fixed"] > r[rule]["broken"] for r in without_hardest.values())}


def list_verdict(by_seed, without_hardest, matched, labelled):
    def gains(row):
        return all(None not in (row["list"]["net_percent"], row[k]["net_percent"]) and
                   row["list"]["net_percent"] >= row[k]["net_percent"] + MIN_GAIN for k in ("vote", "end", "shuffled"))
    return {**verdict(by_seed, without_hardest, "list"),
            f"净修正比投票、最低盘和换表都至少高 {MIN_GAIN:.0f} 个百分点": all(gains(r) for r in by_seed.values()),
            f"有标注病例的分级表与真值椎间盘一致：{matched}/{labelled}（至少 {100 * LIST_MATCH:.0f}%）":
                labelled > 0 and matched >= LIST_MATCH * labelled}


def checked_runs(args, studies, arms):
    """({(arm, seed): config}, unlabelled cases, labelled cases); everything a run needs is checked before inference."""
    configs, splits = {}, {}
    for arm in arms:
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
            split = read_json(folder / "split.json")
            splits[arm, seed] = tuple(tuple(sorted(split[k])) for k in ("unlabeled_cases", "labeled_cases"))
    if len(set(splits.values())) != 1:
        raise ValueError("The runs have different labelled or unlabelled cases")
    return configs, *map(list, next(iter(splits.values())))


def case_lists(args, config, unlabelled, labelled):
    """(graded lists, their file, labelled cases whose list equals the labelled discs, {case: donor of another list})."""
    from levelkey.data.volume import group_complete_slices
    lists, source = graded_lists(args.geometry_manifest or config["context_geometry_manifest"], args.gradings, labelled + unlabelled)
    png = Path(config["root_path"])
    groups = group_complete_slices(sorted(p.name for p in (png / "train/image").glob("*.png")))
    matched = sum(lists[c] == labelled_discs(png, groups[c]) for c in labelled)
    return lists, source, matched, derangement(unlabelled, np.random.default_rng(0)) if len(unlabelled) > 1 else {}


def run(args, studies):
    from levelkey.utils import resolve_device
    device = resolve_device(args.device)
    arms = list(dict.fromkeys([args.main, *args.arms]))
    configs, everyone, labelled = checked_runs(args, studies, arms)
    names = everyone[:args.limit]
    config = configs[args.main, next(iter(studies))]
    truth = grid_labels(config, names)
    lists, source, matched, swap = case_lists(args, config, everyone, labelled)
    texts = {case: (lists[case], lists.get(swap.get(case), [])) for case in names}
    label_rows = {case: label_counts(*value, *texts[case]) for case, value in truth.items()}
    result = {"labels": pool(label_rows), "label_cases": label_rows}
    broken = result["labels"]["vote"]["broken_percent"]
    print(f"labels themselves: {fmt(broken)}% broken", flush=True)
    if broken is not None and broken > MAX_LABELS_BROKEN:
        raise RuntimeError(f"The rule breaks {broken:.1f}% of the labels themselves: a bug, not a result. Nothing was inferred")
    cases = {arm: {seed: {} for seed in studies} for arm in arms}
    for arm, seed in configs:
        maps = teacher_labels(studies[seed] / args.group / arm, args.checkpoint, device, args.limit, names,
                              args.output_dir / "pseudo_labels" / f"{args.group}-{arm}-{seed}-{args.checkpoint}")
        cases[arm][seed] = {case: case_counts(truth[case][0], maps[case] % ACCEPTED, maps[case] >= ACCEPTED, truth[case][1],
                                               *texts[case])
                            for case in names}
    pooled = {arm: {seed: pool(rows) for seed, rows in by_seed.items()} for arm, by_seed in cases.items()}
    rest = {}
    for seed, rows in cases[args.main].items():
        skip = hardest(rows, "wrong")
        rest[seed] = {"case": skip, **pool({c: r for c, r in rows.items() if c != skip})}
    checks = verdict(pooled[args.main], rest)
    result.update({"checkpoint": args.checkpoint, "group": args.group, "limit": args.limit, "arms": pooled,
                   "without_hardest": rest, "cases": cases,
                   "verdict": {"passed": all(checks.values()) and args.limit is None, "checks": checks}})
    checks = list_verdict(pooled[args.main], rest, matched, len(labelled))
    result["list"] = {"passed": all(checks.values()) and args.limit is None, "checks": checks, "gradings": source,
                      "lists": lists, "labelled_equal": [matched, len(labelled)]}
    return result, report(result, args)


def report(result, args):
    lines = [f"# 整例编号能修正多少伪标签（{args.group}，{args.checkpoint}.pt 的 EMA 教师，不训练）", "",
             "只统计无标注训练病例中已被训练规则采用、组织判对、带节段编号的像素。隐藏真值只用来判断对错。", ""]
    if args.limit is not None:
        lines += [f"**只跑了前 {args.limit} 个病例，不能用来判定。**", ""]
    lines += ["| 方法 | 种子 | 编号方式 | 病例 | 像素 | 用上的病例 | 原来编号错 % | 编号后错 % | 净修正 % | 改错 % | "
              f"错号超过 {BAD_CASE:.0f}% 的病例 | 下降最多的病例 | 变化 |", "| --- | --- | --- |" + " ---: |" * 7 + " --- | --- | ---: |"]
    named = [("真值", "–", result["labels"])] + [(arm, seed, row) for arm, by_seed in result["arms"].items() for seed, row in by_seed.items()]
    named += [(f"{args.main} 去掉 {row['case']}", seed, row) for seed, row in result["without_hardest"].items()]
    for name, seed, row in named:
        for rule, label in RULES.items():
            v = row[rule]
            lines.append(f"| {name} | {seed} | {label} | {row['cases']} | {row['pixels']} | {v['used']} | {fmt(row['wrong_percent'])} | "
                         f"{fmt(v['left_percent'])} | {fmt(v['net_percent'], 1)} | {fmt(v['broken_percent'])} | "
                         f"{row['bad_cases']} → {v['bad_cases']} | {v['worst_case'] or '–'} | {fmt(v['worst_change'], 1, True)} |")
    lines += ["", f"## 错误最多的病例（{args.main}）", "", "| 种子 | 病例 | 原来编号错 % | 投票后错 % | 分级表后错 % | 上限错 % | 占该种子全部错误 % | "
              "投票起点差 | 链上椎间盘 / 分级表 |", "| --- | --- |" + " ---: |" * 5 + " ---: | --- |"]
    for seed, rows in result["cases"][args.main].items():
        total = sum(r["wrong"] for r in rows.values())
        for case, r in sorted(rows.items(), key=lambda item: (-item[1]["wrong"], item[0]))[:8]:
            if r["wrong"]:
                left = lambda rule: fmt(percent(r["wrong"] - r[rule]["fixed"] + r[rule]["broken"], r["pixels"]), 1)
                off = None if None in (r["starts"]["vote"], r["starts"]["best"]) else r["starts"]["vote"] - r["starts"]["best"]
                lines.append(f"| {seed} | {case} | {fmt(percent(r['wrong'], r['pixels']), 1)} | {left('vote')} | {left('list')} | "
                             f"{left('best')} | {fmt(percent(r['wrong'], total), 1)} | {'–' if off is None else f'{off:+d}'} | "
                             f"{r['discs']} / {r['listed']} |")
    worst = [(c, r) for c, r in sorted(result["label_cases"].items(), key=lambda item: (-item[1]["vote"]["broken"], item[0]))
             if r["vote"]["broken"] > MAX_BROKEN / 100 * r["pixels"]][:8]
    if worst:
        lines += ["", "真值本身被改错最多的病例：" + "、".join(
            f"{c}（{fmt(percent(r['vote']['broken'], r['pixels']), 1)}%）" for c, r in worst) + "。"]
    lines += ["", f"## 判定（{args.main}，主规则，每个种子都要满足）", ""]
    lines += [f"- {'通过' if ok else '未通过'}：{name}" for name, ok in result["verdict"]["checks"].items()]
    lines += ["", "**结论（投票）：" + ("可以设计“用整例编号修正伪标签”的训练。" if result["verdict"]["passed"] else "不进入训练设计。") + "** "
              "通过只说明伪标签变好。训练是否有用，要与“训练后再做同样的编号”比较。"]
    lines += ["", f"## 分级表能不能定准起点（{args.main}，每个种子都要满足）", "",
              "分级表给出一例有几个椎间盘、最低的是哪个。链上的个数与它一致才改编号，否则整例保留原编号。"
              "这个问题是看到投票结果后才提出的，用的是同一批病例。", ""]
    lines += [f"- {'通过' if ok else '未通过'}：{name}" for name, ok in result["list"]["checks"].items()]
    lines += ["", "**结论（分级表）：" + ("可以提出一次训练对照。" if result["list"]["passed"] else "不进入训练设计。") + "**"]
    return lines


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--study", type=study_argument, action="append", required=True, metavar="SEED=DIR")
    parser.add_argument("--group", default="pct10")
    parser.add_argument("--checkpoint", choices=("last", "best"), default="last")
    parser.add_argument("--main", default="JOINT-pos-TA-K0", help="fixed-reference LevelKey arm")
    parser.add_argument("--arms", nargs="*", default=["MT", "A"], help="further arms")
    parser.add_argument("--gradings", help="radiological_gradings.csv (default: next to the source images)")
    parser.add_argument("--geometry-manifest", type=Path, help="default: the manifest in the run's config")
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

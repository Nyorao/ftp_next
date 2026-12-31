"""Which pseudo labels should a student not learn from? Whole-case order and the case's text as filters. No training.

    python tools/level_filter.py --study 43=<study43> --study 44=<study44> --output-dir <out>

tools/level_pseudo.py closed the RENUMBERING of pseudo labels: where most slices of a case are shifted together, a
vote shifts the rest as well. Leaving a pixel out of the loss is the weaker use of the same information: a wrong
decision costs one label instead of adding a wrong one. Only pixels the training gate accepts and that carry a
level are looked at. Nothing is renumbered.

  order     leave a pixel out if its number differs from the one the whole case gives it (tools/level_order.py)
  each      control: it differs from the majority number of its own structure (agreement over slices only)
  text      leave it out if its level is not in the graded disc list of the case (radiological_gradings.csv)
  both      order or text
  shuffled  control: text with another case's list
  confidence, for every filter: leave out as many pixels, the least certain ones of all cases

Rules fixed on 2026-12-31, before this script had any result, for the main arm in every seed.
  order     of the pixels left out, the share that is wrong (any mistake) is at least twice that of the confidence
            control; at least 30% of the wrong levels are found; at most 2% of the right pixels are lost; and all
            three hold without the case that has most wrong levels
  text      the rule of "level_consistency.py list": at least 0.5% of the accepted foreground is left out, at least
            90% of that is wrong, and the list equals the labelled discs in 16 of the 17 labelled cases
KNOWN BEFOREHAND from level_pseudo.py: order finds at least 46% of the wrong levels at about 1.4% of the right pixels,
so only the comparison with confidence is open. It is the third question put to the same 151 cases. A pass is
a reason for one training run (filter against dropping as many pixels by confidence), not evidence for the paper.
RESULT (user, 2026-12-31, seeds 43/44): neither filter met its rules. order: 69.3/62.5% of the pixels left out are
wrong, 1.50/1.52 times the confidence control (2 needed); it finds 56.3/49.6% of the wrong levels at 1.42% of the
right pixels, but nothing in the cases shifted as a whole. text: all it removes is wrong, but that is 0.05/0.06% of
the foreground (0.5% needed). Whole-case order stays inference post-processing.
Limits: final teacher, no augmentation; a case shifted as a whole keeps its wrong majority.
Writes filter.{md,json} and filter_labels/, so that a second run needs no inference.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools._studies import studies_by_seed, study_argument  # noqa: E402
from tools.level_consistency import (FAMILY, LIST_MATCH, MIN_REMOVED, MIN_WRONG, NUMBERED, allowed_classes, fmt,  # noqa: E402
                                     list_effect, percent, pseudo_confusions, read_json)
from tools.level_order import each_numbers, place_map, voted_start, with_numbers  # noqa: E402
from tools.level_pseudo import (ACCEPTED, MAX_LABELS_BROKEN, case_lists, checked_runs, grid_labels, label_counts,  # noqa: E402
                                pool, upright_grid)

FILTERS = {"order": "整例顺序不符", "each": "对照：与本结构多数编号不符", "text": "不在分级表里",
           "both": "顺序不符或不在表里", "shuffled": "对照：换成别人的分级表"}
MIN_RATIO, MIN_FOUND, MAX_LOST = 2.0, 30.0, 2.0


def teacher_labels(run, checkpoint, device, limit, cases, folder):
    """{case: (upright labels, + ACCEPTED where the gate lets them through; doubt of every pixel in pool_mask order)}."""
    from levelkey.utils import file_hash
    meta = {"checkpoint": file_hash(run / f"{checkpoint}.pt")}
    files, stamp = {c: folder / f"{c}.npz" for c in cases}, folder / "source.json"
    if stamp.is_file() and read_json(stamp) != meta:
        raise ValueError(f"{folder} holds the labels of other weights. Use another --output-dir")
    if not (stamp.is_file() and all(f.is_file() for f in files.values())):
        folder.mkdir(parents=True, exist_ok=True)
        stamp.write_text(json.dumps(meta) + "\n")

        def keep(case, gt, label, accepted, certainty):
            maps = upright_grid(label.astype(np.uint8) + ACCEPTED * accepted.astype(np.uint8))
            np.savez_compressed(files[case], labels=maps, doubt=1 - upright_grid(certainty)[pool_mask(maps)].astype(np.float32))
        pseudo_confusions(run, checkpoint, device, limit, keep)
    out = {}
    for case, path in files.items():
        with np.load(path) as saved:
            out[case] = saved["labels"], saved["doubt"]
    return out


def pool_mask(maps):
    """Accepted pixels whose predicted class has a level."""
    return (maps >= ACCEPTED) & NUMBERED[maps % ACCEPTED]


def case_pixels(gt, maps, doubt, spacing, listed, other):
    """One case: its pool of pixels, as flat arrays, and the accepted confusion for the list rule."""
    gt, label = gt.astype(np.int64), (maps % ACCEPTED).astype(np.int64)
    accepted, use = maps >= ACCEPTED, pool_mask(maps)
    places, chain, tables = place_map(label, spacing)
    order = label if chain is None else with_numbers(label, places, places + voted_start(chain, tables))
    each = with_numbers(label, places, each_numbers(label, places, tables))
    own = label[use]
    out = {"wrong": own != gt[use], "level": (own != gt[use]) & (FAMILY[own] == FAMILY[gt[use]]), "doubt": doubt,
           "order": order[use] != own, "each": each[use] != own, "text": ~allowed_classes(listed)[own],
           "shuffled": ~allowed_classes(other)[own]}
    out["both"] = out["order"] | out["text"]
    confusion = np.bincount(gt[accepted] * 20 + label[accepted], minlength=400).reshape(20, 20)
    return out, confusion


def least_certain(doubt, count):
    out = np.zeros(len(doubt), bool)
    if count:
        out[np.argsort(-doubt, kind="stable")[:count]] = True
    return out


def effect(pixels, dropped):
    """What leaving these pixels out removes and leaves."""
    wrong, level = pixels["wrong"], pixels["level"]
    kept = ~dropped
    return {"dropped": int(dropped.sum()), "dropped_percent": percent(int(dropped.sum()), len(dropped)),
            "wrong_percent": percent(int((dropped & wrong).sum()), int(dropped.sum())),
            "found_percent": percent(int((dropped & level).sum()), int(level.sum())),
            "lost_percent": percent(int((dropped & ~wrong).sum()), int((~wrong).sum())),
            "left_percent": percent(int((kept & level).sum()), int(kept.sum()))}


def seed_effects(by_case):
    """{filter: {own, confidence}} over the pooled pixels of all cases, with the counts before any filter."""
    keys = ("wrong", "level", "doubt", *FILTERS)
    pixels = {k: np.concatenate([p[k] for p in by_case.values()]) for k in keys}
    out = {"cases": len(by_case), "pixels": len(pixels["wrong"]), "wrong_percent": percent(int(pixels["wrong"].sum()), len(pixels["wrong"])),
           "level_percent": percent(int(pixels["level"].sum()), len(pixels["level"])), "filters": {}}
    for name in FILTERS:
        out["filters"][name] = {"own": effect(pixels, pixels[name]),
                                "confidence": effect(pixels, least_certain(pixels["doubt"], int(pixels[name].sum())))}
    return out


def order_checks(row):
    own, other = row["filters"]["order"]["own"], row["filters"]["order"]["confidence"]
    known = None not in (own["wrong_percent"], other["wrong_percent"], own["found_percent"], own["lost_percent"])
    return (known and own["wrong_percent"] >= MIN_RATIO * other["wrong_percent"], known and own["found_percent"] >= MIN_FOUND,
            known and own["lost_percent"] <= MAX_LOST)


def verdict(by_seed, without_hardest):
    rows = [order_checks(row) for row in by_seed.values()]
    return {f"丢弃的像素中判错比例至少是按置信度丢弃的 {MIN_RATIO:.0f} 倍": all(r[0] for r in rows),
            f"至少找到 {MIN_FOUND:.0f}% 的错号像素": all(r[1] for r in rows),
            f"丢掉的正确像素不超过 {MAX_LOST:.0f}%": all(r[2] for r in rows),
            "去掉错号最多的病例后，以上三项仍成立": all(all(order_checks(row)) for row in without_hardest.values())}


def text_verdict(effects, matched, labelled):
    own = [e["own"] for e in effects.values()]
    at_least = lambda value, limit: value is not None and value >= limit
    return {f"剔除的像素至少占已采用前景的 {MIN_REMOVED}%": all(at_least(e["removed_percent"], MIN_REMOVED) for e in own),
            f"剔除的像素中至少 {MIN_WRONG:.0f}% 判错": all(at_least(e["removed_wrong_percent"], MIN_WRONG) for e in own),
            f"有标注病例的分级表与真值椎间盘一致：{matched}/{labelled}": labelled > 0 and matched >= LIST_MATCH * labelled}


def run(args, studies):
    from levelkey.utils import resolve_device
    device = resolve_device(args.device)
    arms = list(dict.fromkeys([args.main, *args.arms]))
    configs, everyone, labelled = checked_runs(args, studies, arms)
    names, config = everyone[:args.limit], configs[args.main, next(iter(studies))]
    lists, source, matched, swap = case_lists(args, config, everyone, labelled)
    truth = grid_labels(config, names)
    broken = pool({case: label_counts(*value) for case, value in truth.items()})["vote"]["broken_percent"]
    print(f"labels themselves: {fmt(broken)}% broken", flush=True)
    if broken is not None and broken > MAX_LABELS_BROKEN:
        raise RuntimeError(f"The order breaks {broken:.1f}% of the labels themselves: a bug, not a result. Nothing was inferred")
    truth_discs = {c: sorted(int(v) - 10 for v in np.unique(truth[c][0]) if v > 10) for c in names}
    result = {"checkpoint": args.checkpoint, "group": args.group, "limit": args.limit, "labels_broken_percent": broken,
              "gradings": source, "lists": lists, "labelled_equal": [matched, len(labelled)],
              "unlabelled_equal": [sum(lists[c] == truth_discs[c] for c in names), len(names)],
              "unlabelled_missing": sum(bool(set(truth_discs[c]) - set(lists[c])) for c in names),
              "arms": {arm: {} for arm in arms}, "without_hardest": {}, "list": {arm: {} for arm in arms}, "cases": {}}
    for arm, seed in configs:
        maps = teacher_labels(studies[seed] / args.group / arm, args.checkpoint, device, args.limit, names,
                              args.output_dir / "filter_labels" / f"{args.group}-{arm}-{seed}-{args.checkpoint}")
        pixels, confusions = {}, {}
        for case in names:
            pixels[case], confusions[case] = case_pixels(truth[case][0], *maps[case], truth[case][1], lists[case],
                                                         lists.get(swap.get(case), []))
        result["arms"][arm][seed] = seed_effects(pixels)
        result["list"][arm][seed] = {k: v for k, v in list_effect(confusions, lists).items() if k != "per_case"}
        if arm == args.main:
            skip = max(sorted(pixels), key=lambda c: int(pixels[c]["level"].sum()))
            if len(pixels) > 1:
                result["without_hardest"][seed] = {"case": skip, **seed_effects({c: p for c, p in pixels.items() if c != skip})}
            result["cases"][seed] = {c: {"pixels": len(p["wrong"]), "level": int(p["level"].sum()),
                                         "order": effect(p, p["order"])} for c, p in pixels.items()}
    checks = verdict(result["arms"][args.main], result["without_hardest"])
    complete = args.limit is None and bool(result["without_hardest"])
    result["verdict"] = {"passed": all(checks.values()) and complete, "checks": checks}
    checks = text_verdict(result["list"][args.main], matched, len(labelled))
    result["text"] = {"passed": all(checks.values()) and args.limit is None, "checks": checks}
    return result, report(result, args)


def report(result, args):
    lines = [f"# 只丢弃、不改号：哪些伪标签不该学（{args.group}，{args.checkpoint}.pt 的 EMA 教师，不训练）", "",
             "只看无标注训练病例中已被训练规则采用、带节段编号的伪标签像素。“错号”指组织对、编号错；“判错”还包括组织错。"
             "每种方法都与“按置信度丢弃同样多的像素”比较。隐藏真值只用来判断对错。", ""]
    if args.limit is not None:
        lines += [f"**只跑了前 {args.limit} 个病例，不能用来判定。**", ""]
    lines += ["| 方法 | 种子 | 丢弃依据 | 丢弃 % | 其中判错 % | 按置信度：其中判错 % | 找到的错号 % | 按置信度：找到的错号 % | "
              "丢掉的正确像素 % | 错号占比：原来 → 丢弃后 % |", "| --- | --- | --- |" + " ---: |" * 6 + " --- |"]
    named = [(arm, seed, row) for arm, by_seed in result["arms"].items() for seed, row in by_seed.items()]
    named += [(f"{args.main} 去掉 {row['case']}", seed, row) for seed, row in result["without_hardest"].items()]
    for name, seed, row in named:
        for key, label in FILTERS.items():
            own, other = row["filters"][key]["own"], row["filters"][key]["confidence"]
            lines.append(f"| {name} | {seed} | {label} | {fmt(own['dropped_percent'])} | {fmt(own['wrong_percent'], 1)} | "
                         f"{fmt(other['wrong_percent'], 1)} | {fmt(own['found_percent'], 1)} | {fmt(other['found_percent'], 1)} | "
                         f"{fmt(own['lost_percent'])} | {fmt(row['level_percent'])} → {fmt(own['left_percent'])} |")
    lines += ["", f"## 错号最多的病例（{args.main}，按整例顺序丢弃）", "", "| 种子 | 病例 | 错号像素 | 找到 % | 丢掉的正确像素 % | 丢弃后错号 % |",
              "| --- | --- | ---: | ---: | ---: | ---: |"]
    for seed, rows in result["cases"].items():
        for case, r in sorted(rows.items(), key=lambda item: (-item[1]["level"], item[0]))[:8]:
            if r["level"]:
                own = r["order"]
                lines.append(f"| {seed} | {case} | {r['level']} | {fmt(own['found_percent'], 1)} | {fmt(own['lost_percent'], 1)} | "
                             f"{fmt(own['left_percent'], 1)} |")
    lines += ["", f"## 判定：整例顺序（{args.main}，每个种子都要满足）", ""]
    lines += [f"- {'通过' if ok else '未通过'}：{name}" for name, ok in result["verdict"]["checks"].items()]
    lines += ["", "**结论（顺序）：" + ("可以提出一次训练对照。" if result["verdict"]["passed"] else "不进入训练设计。") + "**"]
    equal, total = result["unlabelled_equal"]
    lines += ["", f"## 判定：文本清单（{args.main}，每个种子都要满足）", "",
              f"无标注病例中，分级表与真值椎间盘完全一致的有 {equal}/{total} 例；表里漏掉真值椎间盘的有 {result['unlabelled_missing']} 例（仅诊断）。", "",
              "| 方法 | 种子 | 剔除的前景 % | 其中判错 % | 打乱清单：剔除 % | 打乱清单：其中判错 % |", "| --- | --- |" + " ---: |" * 4]
    for arm, by_seed in result["list"].items():
        for seed, row in by_seed.items():
            own, other = row["own"], row["shuffled"] or {}
            lines.append(f"| {arm} | {seed} | {fmt(own['removed_percent'], 3)} | {fmt(own['removed_wrong_percent'], 1)} | "
                         f"{fmt(other.get('removed_percent'), 3)} | {fmt(other.get('removed_wrong_percent'), 1)} |")
    lines += [""] + [f"- {'通过' if ok else '未通过'}：{name}" for name, ok in result["text"]["checks"].items()]
    lines += ["", "**结论（文本）：" + ("可以进入训练对照。" if result["text"]["passed"] else "不进入训练。") + "**"]
    return lines


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--study", type=study_argument, action="append", required=True, metavar="SEED=DIR")
    parser.add_argument("--group", default="pct10")
    parser.add_argument("--checkpoint", choices=("last", "best"), default="last")
    parser.add_argument("--main", default="JOINT-pos-TA-K0", help="fixed-reference LevelKey arm")
    parser.add_argument("--arms", nargs="*", default=["MT"], help="further arms")
    parser.add_argument("--gradings", help="radiological_gradings.csv (default: next to the source images)")
    parser.add_argument("--geometry-manifest", type=Path, help="default: the manifest in the run's config")
    parser.add_argument("--limit", type=int, help="first N unlabelled cases only, to try the command")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    result, lines = run(args, studies_by_seed(parser, args.study))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "filter.md").write_text("\n".join(lines) + "\n")
    (args.output_dir / "filter.json").write_text(json.dumps(result, ensure_ascii=False) + "\n")
    print("\n".join(lines))
    return result


if __name__ == "__main__":
    main()

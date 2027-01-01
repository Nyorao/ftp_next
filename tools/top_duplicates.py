"""How often does the top level of a case get the number of the level below it, and since when? No training, no GPU.

    python tools/top_duplicates.py --study 43=<study43> --study 44=<study44> --output-dir <out>

Reads the 20x20 confusion of every valid case from valid_step_*.json (teacher1). For each GT vertebra and
disc of a case at each validation, its voxels that were found as the right tissue vote for one number:

  =  right         the number is its own
  d  duplicate     the number belongs to another GT structure that also carries it (two structures, one number)
  s  shifted       the number belongs to another GT structure that does not carry it, or to none in the case
  b  lost          less than FOUND of its voxels have the right tissue: missed, so it has no number

"Top" = the highest GT structure of its tissue in the case. Every GT structure is judged against the labels,
so this measures errors; it is not a rule that could run without labels.

Since when: the first validation from which the top vertebra is a duplicate up to the last one. "Learned, then
lost" needs at least LEARNED validations before it at which the top vertebra was right.

Fixed on 2027-01-01, before any result of seed 44 (seed 43 was already seen in part, K0 only):
  the loss is a general problem of this training, worth a design of its own, only if K0 has at least 3 cases
  "learned, then lost" in seed 44 too. Otherwise it is a matter of a few cases of seed 43.
  MT with as many cases as K0: the reference branches neither cause it nor solve it.
Writes top_duplicates.{md,json}.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools._studies import studies_by_seed, study_argument  # noqa: E402
from tools.b1_breakdown import SHORT, where_labels_go  # noqa: E402
from tools.case_trajectory import class_dice, load_run  # noqa: E402

FOUND, LEARNED, ENOUGH = 0.2, 2, 3
FAMILIES = {"vertebra": range(1, 10), "disc": range(11, 20)}
RIGHT, DUPLICATE, SHIFTED, LOST = "=dsb"
FULL_WEIGHT = 1800           # step at which the pseudo-label loss has its full weight


def states(cm):
    """{GT class: state} of one case."""
    out = {}
    for family in FAMILIES.values():
        low, high = family.start, family.stop
        number = {}
        for c in family:
            row = cm[c, low:high]
            if cm[c].sum():
                number[c] = low + int(row.argmax()) if row.sum() >= FOUND * cm[c].sum() else None
        for c, k in number.items():
            out[c] = (LOST if k is None else RIGHT if k == c else
                      DUPLICATE if any(other == k for x, other in number.items() if x != c) else SHIFTED)
            if out[c] == DUPLICATE and number.get(k) != k:      # two structures share a number that is wrong for both
                out[c] = SHIFTED
    return out


def top(cm, family):
    present = [c for c in FAMILIES[family] if cm[c].sum()]
    return max(present) if present else None


def onset(states_of_top):
    """Index of the first validation of the final unbroken run of duplicates, None if the last is no duplicate."""
    index = None
    for i in reversed(range(len(states_of_top))):
        if states_of_top[i] != DUPLICATE:
            break
        index = i
    return index


def study_run(run):
    """Per case: the top structures, one state per validation, and what a loss costs."""
    steps, out = list(run), {}
    for case in run[steps[-1]]:
        maps = [run[s][case] for s in steps]
        found = [states(cm) for cm in maps]
        vertebra, disc = top(maps[-1], "vertebra"), top(maps[-1], "disc")
        line = "".join(f[vertebra] for f in found)
        start = onset(line)
        row = dict(vertebra=vertebra, disc=disc, vertebra_states=line,
                   disc_states="" if disc is None else "".join(f[disc] for f in found),
                   inner_duplicates=[c for c, s in found[-1].items() if s == DUPLICATE and c not in (vertebra, disc)],
                   shifted=[c for c, s in found[-1].items() if s == SHIFTED],
                   goes=where_labels_go(maps[-1][vertebra]), disc_goes="" if disc is None else where_labels_go(maps[-1][disc]),
                   since=None if start is None else steps[start],
                   right_before=0 if start is None else line[:start].count(RIGHT), cost=0.0)
        row["learned"] = start is not None and row["right_before"] >= LEARNED
        if row["learned"]:
            held = max(i for i in range(start) if line[i] == RIGHT)
            classes = sum(bool(maps[-1][c].sum()) for c in range(1, 20))
            row["cost"] = sum(class_dice(maps[held], c) - class_dice(maps[-1], c) for c in (vertebra, disc) if c) / classes
        out[case] = row
    return steps, out


def name(case):
    return case.removeprefix("SPIDER_")


def report(runs, main, budget):
    lines = [f"# 顶端重号：最上面的椎体拿了下面一节的编号（pct{budget}，验证集，教师网络）", "",
             "`=` 编号正确，`d` 与另一节重号，`s` 错位但没有重号，`b` 大部分漏成背景。只读训练时的整卷验证。", "",
             "## 1. 末步有多少例", "",
             "| 方法 | 种子 | 病例 | 顶端椎体重号 | 其中先学会后丢 | 从未稳定学会 | 顶端椎间盘不正确 | 其他位置重号的病例 | 有错位的病例 | 先学会后丢造成的平均 Dice 损失 |",
             "| --- | ---: | ---: | --- | --- | --- | ---: | ---: | ---: | ---: |"]
    listed = lambda rows: f"{len(rows)}" + (f"（{'、'.join(map(name, rows))}）" if rows else "")
    for (arm, seed), (steps, rows) in runs.items():
        duplicate = [c for c, r in rows.items() if r["since"] is not None]
        learned = [c for c in duplicate if rows[c]["learned"]]
        lines.append(f"| {arm} | {seed} | {len(rows)} | {listed(duplicate)} | {listed(learned)} | "
                     f"{listed([c for c in duplicate if c not in learned])} | "
                     f"{sum(r['disc_states'][-1:] not in ('', RIGHT) for r in rows.values())} | "
                     f"{sum(bool(r['inner_duplicates']) for r in rows.values())} | {sum(bool(r['shifted']) for r in rows.values())} | "
                     f"{np.mean([r['cost'] for r in rows.values()]):.2f} |")
    lines += ["", "损失按“最后一次编号正确时”与末步相比，只算顶端椎体和顶端椎间盘，再对全部病例平均。这是粗略的上限。", "",
              f"## 2. 每次验证有几例顶端椎体重号（伪标签权重在 {FULL_WEIGHT} 步升满）", ""]
    for (arm, seed), (steps, rows) in runs.items():
        counts = [sum(r["vertebra_states"][i] == DUPLICATE for r in rows.values()) for i in range(len(steps))]
        lines += [f"- {arm}，seed {seed}：" + "，".join(f"{s}:{n}" for s, n in zip(steps, counts))]
    lines += ["", "## 3. 出现过顶端重号的病例", ""]
    cases = sorted({c for _, rows in runs.values() for c, r in rows.items() if DUPLICATE in r["vertebra_states"]})
    for case in cases:
        rows = [(arm, seed, steps, table[case]) for (arm, seed), (steps, table) in runs.items() if case in table]
        first = rows[0][3]
        lines += [f"### {case}（{SHORT[first['vertebra']]}{'，' + SHORT[first['disc']] if first['disc'] else ''}）", "", "```"]
        for arm, seed, steps, row in rows:
            since = "-" if row["since"] is None else f"{row['since']} 步起"
            lines += [f"{arm:<16} {seed} 椎体   {row['vertebra_states']}  {since}；末步 {row['goes']}",
                      f"{'':<16} {'':<{len(str(seed))}} 椎间盘 {row['disc_states']}  末步 {row['disc_goes']}"]
        lines += ["```", ""]
    lines += ["## 按事先写好的规则", ""]
    for (arm, seed), (_, rows) in runs.items():
        if arm == main:
            count = sum(r["learned"] for r in rows.values())
            lines.append(f"- {arm}，seed {seed}：先学会后丢 {count} 例，{'达到' if count >= ENOUGH else '不到'} {ENOUGH} 例"
                         + ("（seed 43 已经看过，不算检验）。" if str(seed) == "43" else "。"))
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--study", action="append", required=True, type=study_argument, help="SEED=folder, once per seed")
    parser.add_argument("--budget", type=int, default=10)
    parser.add_argument("--main", default="JOINT-pos-TA-K0")
    parser.add_argument("--others", nargs="*", default=["MT"])
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    runs, studies = {}, studies_by_seed(parser, args.study)
    for arm in (args.main, *args.others):
        for seed, study in studies.items():
            folder = study / f"pct{args.budget}" / arm
            config = folder / "config.json"
            if config.is_file() and str(json.loads(config.read_text())["seed"]) != seed:
                raise ValueError(f"{folder} was not trained with seed {seed}")
            run = load_run(folder, "teacher1")[0]
            if not run:
                raise FileNotFoundError(f"No valid_step_*.json in {folder}")
            runs[arm, seed] = study_run(run)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    text = report(runs, args.main, args.budget)
    (args.output_dir / "top_duplicates.md").write_text(text)
    (args.output_dir / "top_duplicates.json").write_text(json.dumps(
        {f"{arm}-{seed}": dict(steps=steps, cases=rows) for (arm, seed), (steps, rows) in runs.items()}, ensure_ascii=False) + "\n")
    print(text)
    print(f"written: {args.output_dir}/top_duplicates.md")


if __name__ == "__main__":
    main()

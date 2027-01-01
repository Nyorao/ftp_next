"""Where does the outlet's lead over K0 sit, and what is lost late in training? No training, no GPU.

    python tools/outlet_gap.py --study outputs/detail_outlet_6k_seed43 --long outputs/<long study of the seed>

Reads only what training already wrote (metrics.jsonl and valid_step_*.json, teacher1), also while
the control is still running. Three tables:

  1  supervised loss of the 224 output, outlet arm against K0 on the same batches. Both arms carry
     this loss, the outlet's own 448 loss is left out: a lower value means the main network itself
     fits faster
  2  the lead at equal steps, split into a level part and a tissue part
  3  the change between --early and the last step, split in the same way, with the classes that
     lost most. --long adds the study's K0 run at the nearest steps (another length and another
     learning-rate curve: shows whether the same cases fall, not by how much)

The split. Every voxel with the right tissue (vertebra, disc) but the wrong level is moved to its
true level and Dice is computed again. level part = Dice as it is - repaired Dice (<= 0),
tissue part = repaired Dice; the two add up to Dice exactly. The outlet cannot change levels, so a
gain in the level part comes mainly from the main network (edge pixels it wins back in a wrongly
numbered structure carry the wrong level and move this part a little). The tissue part holds edges and structures
missed as background together and may come from either, so it does not prove edge repair.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.b1_breakdown import SHORT, where_labels_go  # noqa: E402
from tools.case_trajectory import case_dice, class_dice, load_run  # noqa: E402

OUTLET, CONTROL = "K0-6k-outlet", "K0-6k"
LONG = "JOINT-pos-TA-K0"
WATCH = ("SPIDER_170", "SPIDER_175", "SPIDER_181")
WINDOWS = ((1, 100), (101, 250), (251, 500), (501, 1000), (1001, 1500), (1501, 3000), (3001, 6000))
LARGE = 3.0      # points; a case that moves this much in any run is listed next to WATCH


def repaired(cm):
    """Right tissue, wrong level -> true level."""
    out = cm.copy()
    for low, high in ((1, 10), (11, 20)):
        block = cm[low:high, low:high]
        out[low:high, low:high] = np.diag(block.sum(1))
    return out


def parts(cm):
    """(Dice, tissue part, level part) of one case, points."""
    total, tissue = case_dice(cm), case_dice(repaired(cm))
    return np.array([total, tissue, total - tissue])


def nearest(steps, target):
    return min(steps, key=lambda s: abs(s - target))


def losses(run):
    """{step: (supervised loss of the 224 output, names of the batch's references)}"""
    out = {}
    path = run / "metrics.jsonl"
    for line in path.read_text().splitlines() if path.exists() else ():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:      # the last line of a run that is still writing
            continue
        if row.get("kind") == "train":
            detail = row.get("detail")
            value = detail["supervised_main"] if detail else row["supervised_s1"]
            out[row["step"]] = value, (tuple(row["reference_names"]), tuple(row["reference_indices"]))
    return out


def loss_table(outlet, control):
    common = sorted(set(outlet) & set(control))
    if not common:
        return ["没有共同的训练步，跳过。"]
    same = np.mean([outlet[s][1] == control[s][1] for s in common])
    lines = [f"共同训练步 {len(common)}，批次的参考片相同的比例 {100 * same:.1f}%。", "",
             "| 步数 | K0 | 加小出口 | 相对变化 |", "| --- | ---: | ---: | ---: |"]
    for low, high in WINDOWS:
        steps = [s for s in common if low <= s <= high]
        if steps:
            a, b = (np.mean([run[s][0] for s in steps]) for run in (control, outlet))
            lines.append(f"| {steps[0]}–{steps[-1]} | {a:.4f} | {b:.4f} | {100 * (b / a - 1):+.1f}% |")
    return lines


def lead_table(outlet, control):
    lines = ["| 步数 | 总差值 | 组织部分 | 节段部分 | 节段部分变好 / 变差病例 | 去掉三例后总差值 |",
             "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for step in sorted(set(outlet) & set(control)):
        if set(outlet[step]) != set(control[step]):
            raise ValueError(f"The arms were validated on different cases at step {step}")
        delta = {k: parts(outlet[step][k]) - parts(control[step][k]) for k in outlet[step]}
        mean = np.mean(list(delta.values()), 0)
        level = [d[2] for d in delta.values()]
        rest = np.mean([d[0] for k, d in delta.items() if k not in WATCH])
        lines.append(f"| {step} | {mean[0]:+.2f} | {mean[1]:+.2f} | {mean[2]:+.2f} | "
                     f"{sum(v > 0.05 for v in level)} / {sum(v < -0.05 for v in level)} | {rest:+.2f} |")
    return lines


def late_table(runs, early, late):
    lines, moved = [], {}
    for name, run in runs.items():
        first, last = nearest(run, early), nearest(run, late)
        if last < late * 0.9:
            lines += [f"{name}：只到第 {max(run)} 步，跑完后再看。", ""]
            continue
        moved[name] = first, last, {k: parts(run[last][k]) - parts(run[first][k]) for k in run[last]}
    cases = sorted(set(WATCH) | {k for *_, d in moved.values() for k, v in d.items() if abs(v[0]) >= LARGE})
    for name, (first, last, delta) in moved.items():
        mean = np.mean(list(delta.values()), 0)
        lines += [f"### {name}，{first} → {last} 步", "",
                  "| 病例 | 开始 | 结束 | 总变化 | 组织部分 | 节段部分 | 掉得最多的类别（Dice；结束时 GT 体素去向 %） |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | --- |"]
        for case in cases:
            if case not in delta:
                continue
            a, b = runs[name][first][case], runs[name][last][case]
            drop = sorted((class_dice(b, c) - class_dice(a, c), c) for c in range(1, 20) if a[c].sum())
            worst = "；".join(f"{SHORT[c]} {class_dice(a, c):.0f}→{class_dice(b, c):.0f}（{where_labels_go(b[c])}）"
                             for d, c in drop[:3] if d <= -5)
            d = delta[case]
            lines.append(f"| {case} | {case_dice(a):.2f} | {case_dice(b):.2f} | {d[0]:+.2f} | {d[1]:+.2f} | {d[2]:+.2f} "
                         f"| {worst or '无（都小于 5 点）'} |")
        lines += [f"| 全部 {len(delta)} 例平均 | | | {mean[0]:+.2f} | {mean[1]:+.2f} | {mean[2]:+.2f} | |", ""]
    return lines


def report(args):
    folder = args.study / f"pct{args.budget}"
    runs = {name: load_run(folder / name, "teacher1")[0] for name in (OUTLET, CONTROL)}
    for name, run in runs.items():
        if not run:
            raise FileNotFoundError(f"No valid_step_*.json in {folder / name}")
    lines = ["# 小出口：早期优势与后期下降的来源", "",
             "只读训练时的整卷验证（教师网络）。总变化 = 组织部分 + 节段部分。小出口不能改节段，节段部分主要来自主干（编错号的结构补回边缘时会带来小幅变化）。",
             "", "## 1. 主干 224 输出的监督损失（同一批数据，不含小出口自己的损失）", ""]
    lines += loss_table(losses(folder / OUTLET), losses(folder / CONTROL))
    lines += ["", "## 2. 相同步数下，加小出口 − K0", ""] + lead_table(runs[OUTLET], runs[CONTROL])
    if args.long:
        path = args.long / f"pct{args.budget}" / LONG
        runs["K0-long"] = load_run(path, "teacher1")[0]
        if not runs["K0-long"]:
            raise FileNotFoundError(f"No valid_step_*.json in {path}")
    lines += ["", f"## 3. 从第 {args.early} 步到第 {args.late} 步", ""] + late_table(runs, args.early, args.late)
    return "\n".join(lines).rstrip() + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--long", type=Path, help="long study of the same seed, for its K0 run")
    parser.add_argument("--budget", type=int, default=10)
    parser.add_argument("--early", type=int, default=2000)
    parser.add_argument("--late", type=int, default=6000)
    args = parser.parse_args()
    text = report(args)
    out = args.study / "outlet_gap.md"
    out.write_text(text)
    print(text)
    print(f"written: {out}")


if __name__ == "__main__":
    main()

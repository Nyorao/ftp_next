"""Render the paired Dice comparisons from the three local SPIDER validation studies."""

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / "outputs"
BASE = "jointpos_mt_long_200e_seed42_for_next_20261207"
E1 = "disc_alignment_pct10_s42_20261215"
TA = "JOINT-pos-TA"


def comparisons():
    pairs = {}
    for study in (BASE, E1):
        csv_path = OUT / study / "evaluation/last_valid_offset_linear/paired.csv"
        with csv_path.open(encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row["group"] == "pct10" and row["metric"] == "dice":
                    if int(row["cases"]) != 21 or int(row["excluded_cases"]) != 0:
                        raise ValueError("Expected all 21 matched validation cases")
                    pairs[row["arm_b"], row["arm_a"]] = (
                        float(row["b_minus_a"]), float(row["ci95_low"]),
                        float(row["ci95_high"]), int(row["cases_b_better"]),
                    )
    path = OUT / "disc_prompts_pct10_s42_20261214/valid_paired/results.json"
    prompts = json.loads(path.read_text(encoding="utf-8"))
    if len(prompts["cases"]) != 21:
        raise ValueError("Expected 21 cases in the boundary prompt study")

    def prompt_diff(stats):
        d = stats["dice"]
        return d["delta"], *d["ci95"], d["positive"]

    return [
        ("LevelKey", "单片 MT", pairs[TA, "MT"]),
        ("A + B1 编号标尺", "三片 A", pairs["A-B1", "A"]),
        ("LevelKey + edge-cc", "LevelKey", pairs[TA + "+edge-cc", TA]),
        ("edge-cc + 纯视觉", "edge-cc", prompt_diff(prompts["visual_minus_edge_cc"])),
        ("edge-cc + 文本提示", "edge-cc + 纯视觉", prompt_diff(prompts["text_minus"]["visual"])),
        ("E1 正确等级 O", "原版 B（LevelKey）", pairs["O", "B"]),
        ("K0 固定参考片", "LevelKey", pairs[TA + "-K0", TA]),
    ]


def render():
    rows = comparisons()
    ink, secondary, teal, slate = "#142F41", "#465F70", "#007668", "#63778C"
    plt.rcParams.update({"font.family": ["DejaVu Sans", "Droid Sans Fallback"], "pdf.fonttype": 42})
    fig = plt.figure(figsize=(11.6, 5.0), facecolor="white")
    ax = fig.add_axes([.364, .18, .307, .56])
    ax.set(xlim=(-1.05, 6.55), ylim=(len(rows) - .5, -.5), yticks=[])
    ax.set_xticks(range(-1, 7))
    ax.tick_params(axis="x", length=0, labelsize=9, colors=secondary, pad=5)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.grid(axis="x", color="#E4EAED", linewidth=.7)
    ax.axvline(0, color="#8499A6", linewidth=1.1)

    def label(x, y, s, size=10.5, color=ink, align="left", bold=False):
        fig.text(x, y, s, ha=align, va="center", fontsize=size, color=color,
                 fontweight="bold" if bold else "normal")

    def signed(x):
        return f"{x:+.3f}".replace("-", "−")

    label(.031, .928, "整卷主 Dice 的病例配对比较", 17, bold=True)
    label(.031, .848, "SPIDER for_next    /    10% 标注    /    seed 42    /    21 例验证    /    末步教师模型与 V7 放大", 10, secondary)
    for x, header, align in [(.031, "实验组", "left"), (.212, "对照组", "left"),
                             (.517, "实验组减对照组（百分点）", "center"),
                             (.752, "均值", "right"), (.835, "95% 区间", "center"),
                             (.944, "改善例数", "center")]:
        label(x, .783, header, 9.6, secondary, align, True)
    for i in range(len(rows) + 1):
        y = .74 - .56 * i / len(rows)
        fig.add_artist(Line2D([.031, .975], [y, y], transform=fig.transFigure,
                              color="#DCE5E9", linewidth=.65))
    for i, (arm, control, (mean, lo, hi, improved)) in enumerate(rows):
        color = teal if lo > 0 else slate
        y = .74 - .56 * (i + .5) / len(rows)
        label(.031, y, arm, bold=i == 0)
        label(.212, y, control, color=secondary)
        label(.752, y, signed(mean), 11, color, "right", True)
        label(.835, y, f"[{signed(lo)}, {signed(hi)}]", 9.6, ink, "center")
        label(.944, y, f"{improved} / 21", 10.5, ink, "center")
        ax.plot([lo, hi], [i, i], color=color, lw=2, marker="|", ms=7, mew=1.4)
        ax.plot(mean, i, "o", color=color, ms=7, mec="white", mew=.7)
    label(.031, .052, "圆点为平均差，横线为病例配对 bootstrap 95% 区间。绿色表示整个区间高于零。区间反映病例差异，未计入不同种子间的波动。", 9.4, secondary)
    fig.savefig(HERE / "paired_dice.pdf")
    fig.savefig(HERE / "paired_dice.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    render()

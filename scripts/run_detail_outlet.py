"""6000-step test of the high-resolution outlet: K0 with the outlet, then a matched K0 without it.

    python scripts/run_detail_outlet.py --study outputs/<long study> --device cuda:0

Both arms copy the study's JOINT-pos-TA protocol (seed, labelled cases, frozen A and its cache are
read from the study, nothing is written there) with the fixed reference slice, 6000 steps and
validation every 500 steps. They differ only in ``detail_outlet``:

    K0-6k-outlet   K0 + levelkey/models/detail.py in student and EMA teacher
    K0-6k          K0

Runs go to outputs/detail_outlet_6k_seed<seed>/pct<budget>/. After both arms, scripts/score.py scores
last.pt and best.pt (V7, native 3D, with predictions) and report.md states the paired change.
Rerun the same command to resume. --arms outlet trains and scores the first arm only.

Rules fixed on 2026-12-30, before any real result (last.pt, mean over seeds 42/43/44):
  passed     Dice at least +0.5 points, case interval above 0, every seed positive, HD95 not more
             than 0.05 mm worse
  one seed   only shows whether something is broken; an outlet below K0 stops the plan
"""
import argparse
import csv
from dataclasses import replace
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from levelkey.config import load_config  # noqa: E402
from scripts._study import check_pair, prepare_config, run_stage, summary, train, verify_cache  # noqa: E402

OUTLET, CONTROL = "K0-6k-outlet", "K0-6k"
STEPS, EVAL_EVERY = 6000, 500
METRICS = ("dice", "disc_dice", "hd95_mm", "assd_mm", "conditional_wrong_level_percent")


def prepare(args):
    study = args.study.resolve()
    base = load_config(study / f"pct{args.budget}/configs/JOINT-pos-TA.json")
    if (base.reference_sources != "case_neighbors" or base.pseudo_anchor != "tissue" or base.pseudo_ruler != "none"
            or base.disc_alignment != "none" or base.detail_outlet):
        raise ValueError("The base protocol is not the LevelKey main arm JOINT-pos-TA")
    verify_cache(base.reference_teacher, base.reference_cache)
    if not (Path(base.reference_cache) / "train/manifest.json").is_file():
        raise FileNotFoundError(f"{base.reference_cache}/train is missing. Unpack train.tar.zst first "
                                "(docs/comparison_experiments.md, section 恢复 10% 训练缓存)")
    directory = study.parent / f"detail_outlet_6k_seed{base.seed}" / f"pct{args.budget}"
    shared = dict(reference_sampling="fixed", max_steps=STEPS, eval_every=EVAL_EVERY, checkpoint_every=0)
    arms = {}
    for name, outlet in ((OUTLET, True), (CONTROL, False)):
        cfg = replace(base, output_dir=str(directory / name), detail_outlet=outlet, **shared).validate()
        arms[name] = cfg, prepare_config(directory, cfg)
    return directory, arms


def score(directory, cfg, names, device):
    for checkpoint in ("last", "best"):
        run_stage(directory, f"score_{checkpoint}", ["scripts/score.py", "--output-dir", str(directory.parent),
                  "--checkpoint", checkpoint, "--network", "teacher1", "--upsample", "offset_linear",
                  "--geometry-manifest", str(Path(cfg.context_geometry_manifest).resolve()),
                  "--runs", *(f"{directory.name}/{name}" for name in names)], device)


def report(directory, arms):
    lines = ["# 小出口 6000 步测试", "", f"种子 {arms[CONTROL][0].seed}，{directory.name}，验证集，教师网络，整卷 3D。",
             "差值为“加小出口 − K0”。单个种子只用来检查有没有明显问题，不能判定通过。", ""]
    for checkpoint in ("last", "best"):
        path = directory.parent / "evaluation" / f"{checkpoint}_valid_offset_linear" / "paired.csv"
        with path.open() as stream:
            rows = [row for row in csv.DictReader(stream) if row["group"] == directory.name
                    and {row["arm_a"], row["arm_b"]} == {OUTLET, CONTROL}]
        lines += [f"## {checkpoint}.pt", "", "| 指标 | K0 | 加小出口 | 差值 | 95% 区间 | 变好 / 变差病例 |",
                  "| --- | ---: | ---: | ---: | --- | ---: |"]
        for row in rows:
            if row["metric"] not in METRICS or not row.get("b_minus_a"):
                continue
            values = {k: float(row[k]) for k in ("mean_a", "mean_b", "b_minus_a", "ci95_low", "ci95_high")}
            better, worse = row["cases_b_better"], row["cases_b_worse"]
            if row["arm_a"] == OUTLET:
                values = dict(mean_a=values["mean_b"], mean_b=values["mean_a"], b_minus_a=-values["b_minus_a"],
                              ci95_low=-values["ci95_high"], ci95_high=-values["ci95_low"])
                better, worse = worse, better
            lines.append("| {} ({}) | {mean_a:.2f} | {mean_b:.2f} | {b_minus_a:+.2f} | [{ci95_low:+.2f}, {ci95_high:+.2f}] "
                         "| {} / {} |".format(row["metric"], row["unit"], better, worse, **values))
        lines.append("")
    lines += ["## 训练中的验证 Dice", "", "| 组 | 最高（步数） | 末步 |", "| --- | ---: | ---: |"]
    for name in (CONTROL, OUTLET):
        row = summary(arms[name][0])
        lines.append(f"| {name} | {100 * row['best_dice']:.2f}（{row['best_step']}） | {100 * row['last_dice']:.2f} |")
    path = directory / "report.md"
    path.write_text("\n".join(lines) + "\n")
    print(path.read_text(), flush=True)
    print(f"Report {path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--study", type=Path, required=True, help="long-study directory with the frozen A and its cache")
    parser.add_argument("--budget", type=int, choices=(10, 20), default=10)
    parser.add_argument("--arms", nargs="+", choices=("outlet", "control"), default=["outlet", "control"])
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--prepare-only", action="store_true", help="write the configs and stop")
    args = parser.parse_args()
    directory, arms = prepare(args)
    print(f"Runs {directory}", flush=True)
    if args.prepare_only:
        return
    names = [name for name, key in ((OUTLET, "outlet"), (CONTROL, "control")) if key in args.arms]
    for name in names:
        train(directory, *arms[name], args.device)
    finished = [name for name in (CONTROL, OUTLET) if (Path(arms[name][0].output_dir) / "last.pt").exists()]
    if len(finished) == 2:
        check_pair(arms[CONTROL][0], arms[OUTLET][0])
        score(directory, arms[CONTROL][0], finished, args.device)
        report(directory, arms)
    else:
        print(summary(arms[names[0]][0]), flush=True)


if __name__ == "__main__":
    main()

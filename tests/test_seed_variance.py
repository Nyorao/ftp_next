"""Known per-seed, per-case scores must come back as the right spread, case shares and verdict."""
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import seed_variance as sv  # noqa: E402

CASES = ("SPIDER_001", "SPIDER_126", "SPIDER_160")


def write_scores(study, arm, seed, dice, hd95, budget=344, split="valid"):
    """dice (0..1) and hd95 (mm) per case; one structure carries the case value."""
    metrics = lambda d, h: dict(dice=d, iou=d, dice_union_present=d, hd95_mm=h, assd_mm=h,
                                conditional_wrong_level_percent=0.)
    rows = [dict(case=c, **metrics(d, h)) for c, d, h in zip(CASES, dice, hd95)]
    known = [h for h in hd95 if h is not None]
    result = dict(checkpoint_kind="last", split=split, upsample="offset_linear", network="teacher1",
                  comparison_protocol=dict(seed=seed, labelnum=budget, split_sha256="x", root_path=f"/{seed}"),
                  overall=metrics(float(np.mean(dice)), float(np.mean(known))), per_case=rows,
                  cases=[dict(case=c, classes=[dict(class_name="L5", dice=d, hd95_mm=h),
                                               dict(class_name="canal", dice=.9, hd95_mm=1.)])
                         for c, d, h in zip(CASES, dice, hd95)])
    path = study / f"evaluation/last_{split}_offset_linear/pct10" / arm
    path.mkdir(parents=True)
    (path / "results.json").write_text(json.dumps(result))


def build(tmp_path, k0_seeds=(42, 43, 44)):
    for seed, moved in zip((42, 43, 44), (.90, .60, .87)):
        study = tmp_path / f"s{seed}"
        write_scores(study, "MT", seed, (.80, .80, .80 + (seed - 43) / 100), (5., 5., 5. + (seed - 43)))
        write_scores(study, "JOINT-pos-TA", seed, (.90, moved, .90), (3., 3. + 100 * (.9 - moved), 3.))
        if seed in k0_seeds:
            write_scores(study, "JOINT-pos-TA-K0", seed, (.90, .85 + (seed - 43) / 100, .90), (3., 4. + (seed - 43), 3.))
        run = study / "pct10/JOINT-pos-TA"
        run.mkdir(parents=True)
        for step, dice in ((430, .70), (860, .85), (1290, .80), (1720, .75)):
            (run / f"valid_step_{step}.json").write_text(json.dumps(dict(
                teacher1=dict(overall=dict(dice=dice), upsample="offset_linear"))))


def run_tool(tmp_path, *extra):
    studies = [a for s in (42, 43, 44) for a in ("--study", f"{s}={tmp_path / f's{s}'}")]
    return subprocess.run([sys.executable, str(ROOT / "tools/seed_variance.py"), *studies,
                           "--output-dir", str(tmp_path / "out"), *extra], capture_output=True, text=True)


def test_shares_split_the_variance_exactly():
    table = np.random.default_rng(0).normal(80, 5, (3, 21))
    part = sv.shares(table)
    assert part.sum() == pytest.approx(100)
    table[:, 4] = (0, 60, 99)
    assert sv.shares(table).argmax() == 4
    assert sv.shares(np.ones((3, 5))) is None


def test_report_names_the_moving_case_and_the_reduced_spread(tmp_path):
    build(tmp_path)
    run = run_tool(tmp_path)
    assert run.returncode == 0, run.stderr
    text = (tmp_path / "out/report.md").read_text()
    # Case means 90 / 80 / 89: SD 5.51; MT 79.67 / 80 / 80.33: SD 0.33.
    assert "| Dice % | JOINT-pos-TA | 90.00 | 80.00 | 89.00 | 86.33 | 5.51 | 16.52 | 0.004 |" in text
    assert "| Dice % | JOINT-pos-TA | 5.51 | 0.00 | 0.00 | SPIDER_126 100% (90.0 / 60.0 / 87.0)" in text
    assert "| Dice % | JOINT-pos-TA | SPIDER_126 | L5 | 30.0 | 90.0 / 60.0 / 87.0 |" in text
    assert "| JOINT-pos-TA | 43 | offset_linear | 85.00 @ 860 | 75.00 @ 1720 | 10.00 | 3.54 |" in text
    assert "seed 42: no scores of A " in text and "| MT | 42 | no logs |" in text
    assert "| JOINT-pos-TA-K0 - JOINT-pos-TA | Dice % | -2.00 | +8.33 | -0.33 | +2.00 | 5.55 |" in text
    assert "(seeds 42, 43, 44): spread reduced: Dice SD ratio 0.06, HD95 SD ratio 0.06, mean Dice +2.00" in text
    assert len((tmp_path / "out/case_shares.csv").read_text().splitlines()) == 1 + 3 * 2 * 3


def test_missing_candidate_seed_is_undecided(tmp_path):
    build(tmp_path, k0_seeds=(42, 43))
    run = run_tool(tmp_path)
    assert run.returncode == 0, run.stderr
    assert "(seeds 42, 43): undecided: fewer than three common seeds" in run.stdout


def test_verdict_needs_both_metrics_and_the_mean():
    base = dict(dice=[80., 85., 90.], hd95_mm=[3., 6., 9.])
    good = dict(dice=[84., 85., 86.], hd95_mm=[5., 6., 7.])
    assert sv.verdict(base, good).startswith("spread reduced")
    assert sv.verdict(base, dict(good, hd95_mm=[3., 6., 9.])).startswith("NOT")
    assert sv.verdict(base, dict(good, dice=[83., 84., 85.])).startswith("NOT")


@pytest.mark.parametrize("change, message", [(dict(seed=7), "trained with seed 7"), (dict(budget=713), "Label budget")])
def test_foreign_scores_are_refused(tmp_path, change, message):
    build(tmp_path, k0_seeds=(42, 43))
    values = dict(dict(seed=44, budget=344), **change)
    write_scores(tmp_path / "s44", "JOINT-pos-TA-K0", values["seed"], (.9, .9, .9), (3., 3., 3.), values["budget"])
    run = run_tool(tmp_path)
    assert run.returncode and message in run.stderr


def test_undefined_distance_drops_the_case_from_the_split(tmp_path):
    build(tmp_path, k0_seeds=())
    write_scores(tmp_path / "s42", "JOINT-pos-TA-K0", 42, (.9, .9, .9), (3., 3., None))
    write_scores(tmp_path / "s43", "JOINT-pos-TA-K0", 43, (.9, .8, .9), (3., 9., 3.))
    run = run_tool(tmp_path)
    assert run.returncode == 0, run.stderr
    assert "JOINT-pos-TA-K0, HD95 mm: left out, undefined in a seed: SPIDER_160" in run.stdout


def test_paired_cases_average_seeds_before_resampling(tmp_path):
    build(tmp_path)
    runs, _ = sv.load({str(s): tmp_path / f"s{s}" for s in (42, 43, 44)}, "pct10",
                      ["JOINT-pos-TA", "JOINT-pos-TA-K0"], "last")
    result = sv.paired_cases(runs["JOINT-pos-TA-K0"], runs["JOINT-pos-TA"], "dice")
    # Only SPIDER_126 moves: K0 84 / 85 / 86 against 90 / 60 / 87.
    assert result["cases"] == list(CASES) and result["delta"] == pytest.approx([0, 6, 0])
    assert result["mean"] == pytest.approx(2) and result["over_cases"] == pytest.approx([0, 6])
    # Seed means -2 / 8.333 / -0.333: SD 5.55, t(2) = 4.303.
    assert result["over_seeds"] == pytest.approx((2 - 13.78, 2 + 13.78), abs=0.02)


def test_split_test_reads_its_own_directory(tmp_path):
    build(tmp_path)
    assert run_tool(tmp_path, "--split", "test").returncode
    for seed in (42, 43, 44):
        write_scores(tmp_path / f"s{seed}", "MT", seed, (.5, .6, .7), (1., 2., 3.), split="test")
    run = run_tool(tmp_path, "--split", "test")
    assert run.returncode == 0, run.stderr
    assert "| Dice % | MT | 60.00 | 60.00 | 60.00 |" in run.stdout and "| Dice % | JOINT" not in run.stdout


def test_same_arm_name_with_another_reference_rule_is_refused(tmp_path):
    build(tmp_path)
    for seed in (42, 43, 44):  # configs without the key are random
        (tmp_path / f"s{seed}/pct10/JOINT-pos-TA/config.json").write_text("{}")
    assert run_tool(tmp_path).returncode == 0
    (tmp_path / "s44/pct10/JOINT-pos-TA/config.json").write_text(json.dumps(dict(reference_sampling="fixed")))
    run = run_tool(tmp_path)
    assert run.returncode != 0 and "JOINT-pos-TA mixes reference_sampling" in run.stderr

"""Pure-function checks of tools/e1_alignment_checks.py (no data, no checkpoints)."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("e1_alignment_checks", ROOT / "tools/e1_alignment_checks.py")
tool = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tool)


def volume():
    target = np.zeros((3, 20, 20), np.uint8)
    target[:, 4:8, 4:12] = 1
    target[:, 8:11, 4:12] = 11
    return target


def test_case_metrics_identity_and_dilation():
    target = volume()
    same, confusion = tool.case_metrics(target.copy(), target, (3.0, 1.0, 1.0), 0)
    assert same["dice"] == 100 and same["disc_dice"] == 100 and same["contour_1mm"] == 100
    assert same["bg_as_disc_pct"] == 0 and (confusion == tool.confusion_of(target, target)).all()
    fat = target.copy()
    fat[:, 11, 4:12] = 11                        # one background row becomes disc
    got, _ = tool.case_metrics(fat, target, (3.0, 1.0, 1.0), 0)
    assert got["bg_as_disc_voxels"] == 3 * 8 and got["disc_as_bg_voxels"] == 0
    assert got["bg_as_disc_pct"] == pytest.approx(100 * 24 / (3 * 3 * 8))
    assert got["disc_recall"] == 100 and got["disc_precision"] < 100
    # a 1-pixel shift at 1 mm in-plane spacing still matches within 1 mm; at 2 mm it does not
    coarse, _ = tool.case_metrics(fat, target, (3.0, 2.0, 2.0), 0)
    assert got["contour_1mm"] == 100 and coarse["contour_1mm"] < 100


def test_check_counts_detects_difference():
    target = volume()
    confusion = tool.confusion_of(target, target)
    rows = [{"class_id": 11, "gt_voxels": int((target == 11).sum()), "pred_voxels": int((target == 11).sum()),
             "intersection_voxels": int((target == 11).sum())}]
    tool.check_counts(confusion, rows, "ok")
    rows[0]["pred_voxels"] += 1
    with pytest.raises(AssertionError):
        tool.check_counts(confusion, rows, "bad")


def entry(step, disc, supervised=1.0):
    predicted = [0] * 20
    predicted[11] = disc
    predicted[1] = 100
    return {"kind": "train", "step": step, "loss": supervised, "supervised_s1": supervised, "unsupervised_s1": 0.5,
            "foreground_coverage_s1": 0.1, "predicted_pixels_per_class_s1": predicted,
            "selected_pixels_per_class_s1": predicted}


def test_read_train_log_keeps_last_duplicate(tmp_path):
    lines = [entry(1, 10), {"kind": "valid", "step": 1}, entry(2, 10), entry(2, 11)]
    (tmp_path / "metrics.jsonl").write_text("\n".join(json.dumps(x) for x in lines) + "\n{broken")
    rows, audit = tool.read_train_log(tmp_path)
    assert sorted(rows) == [1, 2] and rows[2]["predicted_pixels_per_class_s1"][11] == 11
    assert audit == {"duplicates": 1, "conflicting_duplicates": 1, "unparsed_tail": 1}


def test_windows_and_reading():
    reference = {s: entry(s, 1000) for s in range(1, 41)}
    # identical for steps 1-10, then 0.2% larger discs, then 1% larger from step 21 on
    other = {s: entry(s, 1000 if s <= 10 else 1002 if s <= 20 else 1010, 1.1 if s > 20 else 1.0)
             for s in range(1, 41)}
    assert tool.prefix_mismatches(reference, other, 10) == []
    assert tool.prefix_mismatches(reference, other, 12) == [11, 12]
    windows = tool.window_table(reference, other, 10)
    assert [w["first_step"] for w in windows] == [1, 11, 21, 31]
    assert windows[0]["disc_ratio"] == 1 and windows[2]["disc_ratio"] == pytest.approx(1.01)
    assert windows[0]["vertebra_ratio"] == 1
    reading = tool.read_logs(windows, ramp_end=10, threshold=1.005)
    assert reading["post_windows"] == 3 and reading["inflated_share"] == pytest.approx(2 / 3)
    assert not reading["pseudo_labels_inflated"] and reading["onset_first_step"] == 21
    assert tool.read_logs(windows, ramp_end=20, threshold=1.005)["pseudo_labels_inflated"]
    assert tool.read_logs(windows, ramp_end=20, threshold=1.005)["supervised_interference"]


def test_persistent_onset():
    assert tool.persistent_onset([1, 0, 1, 1], lambda v: v > 0) == 2
    assert tool.persistent_onset([1, 1, 0], lambda v: v > 0) is None
    assert tool.persistent_onset([1, 1], lambda v: v > 0) == 0


def test_read_trajectory_rules():
    steps = [1720, 3440, 5160, 6880, 8600, 10320, 12040, 13760, 15480, 17200]
    diffs = [0, -0.4, -0.5, -0.1, -0.6, -0.5, -0.4, -0.5, -0.6, -0.5]
    reading = tool.read_trajectory(steps, diffs, 0.2, 3000, 5160, 10320)
    assert reading["post_checkpoints"] == 9 and reading["negative"] == 9 and reading["needed"] == 7
    assert reading["stable_gap"] and reading["onset_step"] == 8600 and reading["timing"] == "intermediate"
    noisy = tool.read_trajectory(steps, diffs, 0.6, 3000, 5160, 10320)
    assert not noisy["stable_gap"] and noisy["not_separable_from_noise"]
    early = tool.read_trajectory(steps, [0] + [-0.5] * 9, 0.1, 3000, 5160, 10320)
    assert early["timing"] == "early" and early["onset_step"] == 3440


def test_paired_and_leave_one_out():
    reference = {c: {"x": 1.0} for c in "abcd"}
    other = {"a": {"x": 2.0}, "b": {"x": 0.0}, "c": {"x": 3.0}, "d": {"x": None}}
    d = tool.paired(reference, other, "x")
    assert d["n"] == 3 and d["mean"] == pytest.approx(2 / 3) and d["higher"] == 2
    scales = (0.5, 1.0, 2.0)
    per_case = {c: {0.5: {"m": 1.0}, 1.0: {"m": 1.0}, 2.0: {"m": v}} for c, v in zip("abc", (5.0, 5.0, 0.0))}
    chosen, _ = tool.leave_one_out(per_case, scales, "m")
    # without c the other two favour w=2; without a (or b) the mean at w=2 is 2.5 > 1
    assert chosen == {"a": 2.0, "b": 2.0, "c": 2.0}
    flat = {c: {w: {"m": 1.0} for w in scales} for c in "ab"}
    assert set(tool.leave_one_out(flat, scales, "m")[0].values()) == {1.0}     # ties -> w closest to 1


def test_read_calibration():
    before = {"mean": -0.6, "ci": [-1.0, -0.2]}
    assert tool.read_calibration(before, {"mean": -0.2, "ci": [-0.5, 0.1]})["calibration_shift"]
    assert not tool.read_calibration(before, {"mean": -0.4, "ci": [-0.8, 0.1]})["calibration_shift"]
    assert not tool.read_calibration(before, {"mean": -0.1, "ci": [-0.2, -0.01]})["calibration_shift"]
    assert tool.read_calibration({"mean": 0.3, "ci": [0, 1]}, {"mean": 0.1, "ci": [0, 1]})["shrink"] is None


def test_boundary_band():
    plane = np.zeros((20, 20), np.uint8)
    plane[8:12, 4:16] = 11
    plane[0:3, :] = 1                              # vertebra far away: never in the band
    band = tool.boundary_band(plane, (1.0, 1.0), 2.0)
    assert not band[plane == 1].any()
    assert band[10, 10] and band[6, 10] and not band[4, 10]      # 2 px from the interface at 1 mm, 4 px out
    coarse = tool.boundary_band(plane, (2.0, 2.0), 2.0)   # interface rows 7/8; one 2 mm pixel beyond still counts
    assert coarse[6, 10] and not coarse[5, 10] and coarse[9, 10]
    assert not tool.boundary_band(np.zeros((5, 5), np.uint8), (1.0, 1.0)).any()


def test_ranking_metrics_match_brute_force():
    rng = np.random.default_rng(0)
    p = np.round(rng.random(300), 2)               # ties on purpose
    y = rng.random(300) < 0.3 + 0.4 * p
    pos, neg = p[y], p[~y]
    brute = np.mean((pos[:, None] > neg[None]) + 0.5 * (pos[:, None] == neg[None]))
    assert tool.roc_auc(p, y) == pytest.approx(brute)
    thresholds = np.unique(p)[::-1]
    precision = [y[p >= t].mean() for t in thresholds]
    recall = [y[p >= t].sum() / y.sum() for t in thresholds]
    ap = np.sum(np.diff(np.r_[0, recall]) * precision)
    assert tool.average_precision(p, y) == pytest.approx(ap)
    first = next(i for i, r in enumerate(recall) if r >= 0.9)
    assert tool.precision_at_recall(p, y, 0.9) == pytest.approx(precision[first])
    assert tool.roc_auc(p, np.ones_like(y)) is None and tool.precision_at_recall(p, np.zeros_like(y), 0.9) is None


def test_probability_summary_calibration():
    y = np.array([1, 1, 0, 0], bool)
    perfect = tool.probability_summary(np.array([1., 1., 0., 0.]), y, {"r90": 0.9}, y)
    assert perfect["auroc"] == 1 and perfect["brier"] == 0 and perfect["ece"] == 0 and perfect["argmax_precision"] == 1
    soft = tool.probability_summary(np.array([.6, .6, .4, .4]), y, {"r90": 0.9}, y)
    assert soft["auroc"] == 1 and soft["brier"] == pytest.approx(0.16) and soft["nll"] == pytest.approx(-np.log(.6))
    assert soft["ece"] == pytest.approx(0.4) and sum(soft["reliability"]["count"]) == 4
    assert sum(soft["distribution"]["disc"]) == 2


def test_read_boundary():
    d = lambda mean, low: {"mean": mean, "ci": [low, mean + 1]}
    assert tool.read_boundary({"auroc": d(0.0, -0.004), "nll": d(0.1, 0.01), "brier": d(0.1, 0.01)}, 0.005)["pattern"]
    assert not tool.read_boundary({"auroc": d(0.0, -0.006), "nll": d(0.1, 0.01), "brier": d(0.1, 0.01)}, 0.005)["pattern"]
    assert not tool.read_boundary({"auroc": d(0.0, 0.0), "nll": d(0.1, -0.01), "brier": d(0.1, 0.01)}, 0.005)["pattern"]

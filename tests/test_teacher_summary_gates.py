"""tools/teacher_summary_gates.py: summaries, masked argmax and the metrics behind the gates."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import teacher_summary_gates as tsg  # noqa: E402
from levelkey.data.volume import volume_metrics  # noqa: E402


def counts_for(*classes, pixels=30):
    row = np.zeros(20, dtype=np.int64)
    row[list(classes)] = pixels
    return row


def test_presence_rule_and_summary():
    counts = np.stack([counts_for(1, 2, 11, 12), counts_for(1, 2, 3, 11, 12), counts_for(1, 11, 13, pixels=5)])
    present = tsg.presence(counts, 20, 2)
    assert present[0] and present[10]                       # always allowed
    assert present[[1, 2, 11, 12]].all() and not present[3]  # 3 on one slice only
    assert not present[13]                                  # too few pixels
    s = tsg.summary(present)
    assert s["levels"] == [1, 2, 11, 12] and s["top_vertebra"] == 2 and s["top_disc"] == 2
    truth = tsg.summary(tsg.presence(counts, 1, 1))
    c = tsg.compare(s, truth)
    assert not c["exact"] and c["missing"] == [3, 13] and c["top_vertebra_error"] == -1 and c["top_disc_error"] == -1
    assert tsg.summary(tsg.presence(np.zeros((2, 20)), 1, 1))["top_vertebra"] == 0


def test_label_counts_match_torch_nearest(tmp_path):
    rng = np.random.default_rng(0)
    label = rng.integers(0, 20, (77, 53)).astype(np.uint16)
    path = tmp_path / "SPIDER_001_0_1.png"
    Image.fromarray(label).save(path)
    native, small = tsg.label_counts(path, 32)
    assert (native == np.bincount(label.astype(np.int64).ravel(), minlength=20)).all()
    # The dataset transposes first, then resizes with torch nearest.
    resized = F.interpolate(torch.from_numpy(label.T.astype(np.float32))[None, None], size=(32, 32), mode="nearest")
    assert (small == np.bincount(resized.long().ravel().numpy(), minlength=20)).all()


def test_masked_argmax_keeps_allowed_winners():
    torch.manual_seed(0)
    maps = torch.rand(20, 9, 7)
    allowed = np.zeros(20, dtype=bool)
    allowed[[0, 3, 10, 12]] = True
    free, masked = maps.argmax(0), tsg.masked_argmax(maps, allowed)
    assert set(masked.unique().tolist()) <= {0, 3, 10, 12}
    keep = torch.as_tensor(allowed)[free]
    assert (masked[keep] == free[keep]).all()
    restricted = maps[[0, 3, 10, 12]].argmax(0)
    assert (masked == torch.tensor([0, 3, 10, 12])[restricted]).all()
    assert (tsg.masked_argmax(maps, np.ones(20, dtype=bool)) == free).all()


def test_slice_labels_nearest_matches_score_path():
    torch.manual_seed(1)
    scores = torch.randn(20, 8, 8)
    shape = (13, 11)
    labels = tsg.slice_labels(tsg.slice_maps(scores, True, shape, "nearest", None), shape, np.ones(20, bool), "nearest")
    expected = F.interpolate(scores.argmax(0).float()[None, None], size=shape, mode="nearest")[0, 0]
    assert (labels == expected.numpy().astype(np.int64).T).all()


def test_slice_allowed():
    gt = np.array([[0, 1, 1], [10, 12, 0]])
    exact = tsg.slice_allowed(gt, False)
    assert np.flatnonzero(exact).tolist() == [0, 1, 10, 12]
    tissue = tsg.slice_allowed(gt, True)
    assert np.flatnonzero(tissue).tolist() == list(range(20))
    only_vertebra = tsg.slice_allowed(np.array([[0, 4]]), True)
    assert np.flatnonzero(only_vertebra).tolist() == [0, *range(1, 10)]


def test_confusion_metrics_match_volume_metrics():
    rng = np.random.default_rng(2)
    target = rng.choice([0, 1, 2, 10, 11], size=(6, 7, 3))
    prediction = rng.choice([0, 1, 2, 3, 10, 12], size=(6, 7, 3))
    m = tsg.confusion_metrics(tsg.confusion(target, prediction))
    rows = volume_metrics(prediction, target, (1.0, 1.0, 1.0), surfaces=False)
    assert m["dice"] == pytest.approx(100 * np.mean([r["dice"] for r in rows if r["dice"] is not None]))
    assert m["dice_union_present"] == pytest.approx(
        100 * np.mean([r["dice_union_present"] for r in rows if r["dice_union_present"] is not None]))
    assert m["fp_pairs"] == [3, 12] and m["missed_pairs"] == [11]


def test_derangements_and_population():
    cases = [f"SPIDER_{i:03d}" for i in range(5)]
    for donors in tsg.derangements(cases, 6):
        assert sorted(donors.values()) == cases and all(k != v for k, v in donors.items())
    assert tsg.derangements(cases[:1], 3) == []
    entries = [{"gt_any": {"levels": levels}} for levels in ([1, 2, 11], [1, 2, 3, 11], [1, 11, 12])]
    pop = tsg.population_set(entries)
    assert np.flatnonzero(pop).tolist() == [0, 1, 2, 10, 11]


def test_gates_read_paired_differences():
    per_case = {}
    for i in range(8):
        base = 80.0 + i
        per_case[f"c{i}"] = {v: {"dice": base, "dice_union_present": base, "wrong_level_percent": 0.0}
                             for v in ("base", "a_anchor", "a_avail", "pop", "shuffle", "gt_slice_tissue", "gt_slice")}
        per_case[f"c{i}"]["gt_vol"] = {"dice": base + 1.0, "dice_union_present": base}
        per_case[f"c{i}"]["a_vol"] = {"dice": base + (0.5 if i % 2 else 0.4), "dice_union_present": base}
    accuracy = {"train labelled": {"a_vol": {"cases": 3, "exact_percent": 100.0}},
                "train unlabelled": {"a_vol": {"cases": 9, "exact_percent": 70.0}}}
    gates = tsg.gate_results(per_case, accuracy, k_count=1)
    assert gates["G-a ceiling (gt_vol - base)"]["pass"]
    assert gates["G-c redundancy (a_vol - a_avail)"]["delta"] == pytest.approx(0.45)
    assert gates["G-c redundancy (a_vol - a_avail)"]["pass"]
    assert not gates["slice bound (gt_slice - base)"]["pass"]
    assert gates["G-e train shift (labelled - unlabelled exact %)"]["flag"]
    assert "train a text module" in "\n".join(tsg.gate_lines(gates))
    per_case["c0"]["a_vol"]["dice"] = 70.0       # one large loss: mean below the margin
    assert not tsg.gate_results(per_case, accuracy, 1)["G-c redundancy (a_vol - a_avail)"]["pass"]


def test_shift_oracle_undoes_a_whole_column_shift():
    target = np.zeros((40, 10, 2), dtype=np.int64)
    layout = [(1, 30, 36), (11, 27, 30), (2, 20, 27), (12, 17, 20), (3, 10, 17), (13, 7, 10), (4, 0, 7)]
    for cls, top, bottom in layout:
        target[top:bottom, :8] = cls
    target[:, 8:] = 10
    cranial = target.copy()                       # every level labelled one level too cranial
    level = (target >= 1) & (target <= 9) | (target >= 11)
    cranial[level] += 1
    cm = tsg.confusion(target, cranial)
    oracle = tsg.shift_oracle(cm)
    assert oracle["d"] == 1 and oracle["dice_best"] == pytest.approx(100.0) and oracle["gain"] > 50
    assert oracle["wrong_level_best"] == pytest.approx(0.0)
    assert (tsg.shift_confusion(cm, 0) == cm).all() and tsg.shift_confusion(cm, 2).sum() == cm.sum()
    same = tsg.shift_oracle(tsg.confusion(target, target))
    assert same["d"] == 0 and same["gain"] == 0
    section = tsg.shift_section({"JOINT-pos-TA": {"c1": cm, "c2": tsg.confusion(target, target)},
                                 "A": {"c1": cm, "c2": tsg.confusion(target, target)}}, "JOINT-pos-TA")
    assert section["shifted_cases"] == ["c1"] and section["teacher_split"]["same"] == ["c1"]
    assert section["pass"] and section["ceiling"] == pytest.approx(oracle["gain"] / 2)
    small = {"JOINT-pos-TA": {"c1": cm, "c2": cm}}
    noisy = tsg.shift_section(small, "JOINT-pos-TA", min_gain=1e9)       # nothing counts as a shift case
    assert noisy["ceiling"] == 0 and noisy["ceiling_all_cases"] > 50 and not noisy["pass"]
    section = tsg.shift_section({"JOINT-pos-TA": {"c1": cm}, "A": {"c1": tsg.confusion(target, target)}},
                                "JOINT-pos-TA")
    assert section["teacher_split"]["a_correct"] == ["c1"]
    assert "A has d* = 0" in "\n".join(tsg.shift_lines(section, "JOINT-pos-TA"))

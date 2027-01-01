"""tools/level_grades_robust.py: measures and limits that a stray canal piece cannot spoil."""
import numpy as np
import pytest

from test_level_grades import patients
from test_level_order import SPACING, spine
from test_level_pseudo import shifted_slices
from tools import level_grades as lg
from tools import level_grades_robust as lr


def painted():
    labels = spine(slices=15)
    image = np.full(labels.shape, 60.0)
    image[labels == 10] = 200
    for k in range(1, 8):
        image[labels == 10 + k] = 40 + 15 * k
    return image, labels


def test_a_false_canal_far_away_changes_nothing():
    image, labels = painted()
    clean, start, shares = lr.robust_measures(image, labels, SPACING)
    assert start == 0 and clean.shape == (7, 2 * lg.MEASURES) and shares[0] > .99 > .01 > shares[1]
    spoiled = labels.copy()
    spoiled[[1, 13], :, :15] = 10                                           # large, on side slices
    spoiled[5:10, 150:, 128:139] = 10                                       # and far behind the canal on middle slices
    out = lr.robust_measures(image, spoiled, SPACING)[0]
    assert np.allclose(out, clean, equal_nan=True)
    old = lg.case_measures(image, spoiled, SPACING)[0]
    assert np.nanmax(np.abs(old - lg.case_measures(image, labels, SPACING)[0])) > 20       # the fault of the first version


def test_slices_are_neighbours():
    canal = np.zeros((12, 10, 10), bool)
    canal[2:9, :4], canal[11] = True, True
    assert list(lr.middle_slices(canal)) in ([2, 3, 4, 5, 6], [3, 4, 5, 6, 7], [4, 5, 6, 7, 8])
    assert list(lr.middle_slices(canal[:3])) == [0, 1, 2]


def with_shares(measured, share=.97):
    return {c: (x, s, {s - 1: (1 - share) / 2, s: share, s + 1: (1 - share) / 2}) for c, (x, s) in measured.items()}


def test_one_absurd_measure_does_not_decide(monkeypatch):
    monkeypatch.setattr(lr, "SPLITS", 3)
    monkeypatch.setattr(lr, "SHUFFLES", 3)
    measured, findings, truth = patients(np.random.default_rng(0), noise=1.0)
    row = lr.examine(with_shares(measured), findings, truth)
    for i in range(6):
        measured[f"SPIDER_{i:03}"][0][2, 3] = 5000.0
    spoiled = lr.examine(with_shares(measured), findings, truth)
    assert row["own"]["found"] > 80 and spoiled["own"]["found"] > row["own"]["found"] - 10
    assert max(row["controls"].values()) < 40
    assert row["curve"] == sorted(row["curve"]) and row["interval"][0] <= row["interval"][1]
    assert row["curve"][row["own"]["false"]] == pytest.approx(row["own"]["found"])


def test_votes_and_findings_move_split_cases_only(monkeypatch):
    monkeypatch.setattr(lr, "SPLITS", 2)
    monkeypatch.setattr(lr, "SHUFFLES", 2)
    measured, findings, truth = patients(np.random.default_rng(0), noise=1.0, shifted={"SPIDER_003": 1, "SPIDER_007": -1})
    values = with_shares(measured, .999999)
    for case, off in (("SPIDER_003", 1), ("SPIDER_007", -1)):
        values[case] = (*measured[case], {off - 1: .4, off: .6, off + 1: .4} | {off: .6})
    row = lr.examine(values, findings, truth)
    errors = {c: (100, {s: 0 if s == 0 else 100 for s in range(v[1] - 1, v[1] + 2)}) for c, v in values.items()}
    use = lr.use_of(row, values, truth, errors)
    assert use["fixed"] == ["SPIDER_003", "SPIDER_007"] and not use["broken"]
    assert use["vote_wrong"] == 5 and use["text_wrong"] == use["best_wrong"] == 0


def test_start_errors_count_the_neighbouring_starts():
    labels = spine()
    pixels, wrong = lr.start_errors(labels, shifted_slices(labels, range(len(labels))), np.ones(labels.shape, bool), SPACING)
    assert set(wrong) == {0, 1, 2} and wrong[0] < wrong[1] <= pixels and wrong[0] < .4 * pixels      # arches keep theirs


def test_verdict_needs_all_and_every_seed():
    def row(found=60, mean=60, control=10, fixed=3, broken=1, vote=3.5, text=2.5):
        return {"own": {"found": found}, "curve_mean": mean, "controls": {"usual": control, "other": 0, "levels": 0},
                "use": {"fixed": ["x"] * fixed, "broken": ["y"] * broken, "vote_wrong": vote, "text_wrong": text}}
    passed = lambda main, fresh: all(lr.verdict({"K0": main, "A": fresh}, "K0", "A").values())
    good = {"43": row(), "44": row()}
    assert passed(good, good)
    for bad in (row(found=49), row(mean=49), row(control=41), row(fixed=1), row(text=3.1), row(text=None), None):
        assert not passed({"43": row(), "44": bad}, good)
    assert not passed(good, {"43": row(), "44": row(found=49)}) and not passed(good, {}) and not passed({}, good)

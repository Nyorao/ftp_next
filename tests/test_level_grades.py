"""tools/level_grades.py: does the pattern of graded discs reveal a case that is numbered one level off?"""
import numpy as np
import pytest

from test_level_order import SPACING, spine
from test_level_pseudo import shifted_slices
from tools import level_grades as lg
from tools import level_grades_why as why


def patients(rng, count=40, levels=7, usual=False, noise=.3, shifted=()):
    """Image measures that show the findings with noise. usual: every patient has the same pattern."""
    measured, findings, truth = {}, {}, {}
    one = rng.integers(0, 2, (levels, 8)).astype(float)
    mix = rng.normal(size=(8, 2 * lg.MEASURES))
    for i in range(count):
        case = f"SPIDER_{i:03}"
        y = one if usual else rng.integers(0, 2, (levels, 8)).astype(float)
        y = np.where(rng.random(y.shape) < .1, 1 - y, y) if usual else y
        findings[case] = {k + 1: row for k, row in enumerate(y)}
        measured[case] = y @ mix + noise * rng.normal(size=(levels, 2 * lg.MEASURES)), shifted.get(case, 0) if shifted else 0
        truth[case] = 0
    return measured, findings, truth


def test_patient_pattern_finds_moved_and_really_shifted_cases():
    real = {"SPIDER_003": 1, "SPIDER_007": -1}
    out = lg.examine(*patients(np.random.default_rng(0), shifted=real), np.random.default_rng(0))["variants"]
    own = out["own"]
    assert own["right"] == 38 and own["found"] > 95 and own["false"] <= 1 and own["kept"] == 100
    assert {c: r["off"] for c, r in own["real"].items()} == real and all(r["found"] for r in own["real"].values())
    assert out["other"]["found"] < 30 and out["levels"]["found"] < 40 and out["usual"]["found"] < 40
    assert all(lg.verdict({"43": {"variants": out}}).values())


def test_a_pattern_all_patients_share_is_not_credited_to_the_patient():
    out = lg.examine(*patients(np.random.default_rng(1), usual=True), np.random.default_rng(0))["variants"]
    assert out["own"]["found"] > 90 and out["other"]["found"] > 80 and out["usual"]["found"] > 80
    checks = lg.verdict({"43": {"variants": out}})
    assert not checks[f"比平均分级和别人的分级都至少高 {lg.MIN_GAIN:.0f} 个百分点"]
    assert not checks["真实偏移的病例至少一半找到且方向正确"]                     # none in this set


def test_images_without_the_findings_find_nothing():
    rng = np.random.default_rng(2)
    measured, findings, truth = patients(rng)
    measured = {c: (rng.normal(size=x.shape), v) for c, (x, v) in measured.items()}
    out = lg.examine(measured, findings, truth, np.random.default_rng(0))
    assert out["variants"]["own"]["found"] < 25
    assert all(abs(r["same_level"] - .5) < .15 for name, r in out["reading"].items() if name != "Pfirrman grade")


def test_measures_follow_the_image_and_ignore_the_predicted_numbers():
    labels = spine()
    image = np.full(labels.shape, 60.0)
    image[labels == 10] = 200
    grade = dict(zip(range(11, 18), (40, 160, 80, 120, 100, 140, 60)))
    for c, value in grade.items():
        image[labels == c] = value
    x, start = lg.case_measures(image, labels, SPACING)
    assert start == 0 and x.shape == (7, 2 * lg.MEASURES)
    assert np.allclose(x[:, 3], np.array(list(grade.values())) / 200)               # disc signal over canal signal
    assert np.allclose(np.median(x[:, lg.MEASURES:], 0), 0)                         # against the patient's median disc
    height = x[:, 0]
    assert np.all((height > 5) & (height < 11))
    moved, start = lg.case_measures(image, shifted_slices(labels, range(len(labels))), SPACING)
    assert start == 1 and np.array_equal(moved, x)
    assert lg.true_start(labels, shifted_slices(labels, range(len(labels))), np.ones(labels.shape, bool), SPACING) == 0
    flipped, _ = lg.case_measures(image[:, :, ::-1], labels[:, :, ::-1], SPACING)
    assert np.allclose(flipped, x, atol=.35)                                        # front and back come from the canal
    assert lg.case_measures(image, np.zeros_like(labels), SPACING) is None


def test_findings_table_and_missing_values():
    row = {c: 0.0 for c in lg.FINDINGS}
    table = lg.findings_table({0: row, 1: {**row, "Modic": 2.0, "Pfirrman grade": None}, 2: {}, 12: row})
    assert set(table) == {1} and table[1][0] == 1 and np.isnan(table[1][lg.PFIRRMANN])
    rng = np.random.default_rng(3)
    x, y = rng.normal(size=(50, 4)), rng.integers(0, 2, (50, 8)).astype(float)
    y[:, 3], y[0, 1], x[0, 0] = 0, np.nan, np.nan                                   # a finding nobody has, and gaps
    scores = lg.Reader(x, y).scores(np.vstack((x[:2], np.full((1, 4), np.nan))), y[:5])
    assert scores.shape == (3, 5) and np.isfinite(scores).all() and not scores[2].any()


def test_auc_inside_groups():
    score, yes = np.array([1.0, 2, 3, 4]), np.array([False, True, False, True])
    assert lg.auc(score, yes) == .75 and lg.auc(score, yes, [0, 0, 1, 1]) == 1 and lg.auc(score, yes, [0, 1, 2, 3]) is None


def test_verdict_needs_every_seed():
    def row(own=60, other=30, levels=30, real=(True, False), usual=30):
        return {"variants": {"own": {"found": own, "real": {i: {"found": f} for i, f in enumerate(real)}},
                             "usual": {"found": usual}, "other": {"found": other}, "levels": {"found": levels}}}
    passed = lambda *rows: all(lg.verdict({str(i): r for i, r in enumerate(rows)}).values())
    assert passed(row(), row(50)) and not passed(row(), row(49)) and not passed(row(), None) and not passed()
    assert not passed(row(other=41)) and not passed(row(usual=41)) and not passed(row(levels=41)) and not passed(row(real=(True, False, False)))
    assert not passed(row(real=()))


def test_a_gap_that_only_the_limit_makes_is_named_as_such():
    cases = [f"c{i}" for i in range(100)]
    rng = np.random.default_rng(0)
    margins, moved = rng.normal(-3, 1, 100), rng.normal(4, 2, (100, 2))
    row = lambda m, v: {"margins": dict(zip(cases, m)), "moved": {c: list(x) for c, x in zip(cases, v)}}
    tail = margins.copy()
    tail[:4] = 6                                                        # four cases alone lift the limit
    out = why.difference(row(tail, moved), row(margins, moved), np.random.default_rng(0), 200)
    assert out["difference"] > 50 and out["signal_part"] == 0 and out["limit_part"] == out["difference"]
    assert out["interval"][0] <= out["difference"] <= out["interval"][1] + 1e-9
    out = why.difference(row(margins, moved - 2), row(margins, moved), np.random.default_rng(0), 20)
    assert out["limit_part"] == 0 and out["signal_part"] == out["difference"] > 0


def test_explain_compares_runs_that_differ_in_one_thing():
    measured, findings, truth = patients(np.random.default_rng(0), noise=2)
    keys = [(arm, "43", ckpt) for ckpt in ("last", "best") for arm in ("K0", "MT")]
    out = why.explain({k: (measured, truth) for k in keys}, findings, {k: {} for k in keys})
    assert len(out["runs"]) == 4 and len(out["pairs"]) == 4 and len(out["swap"]) == 4
    assert all(p["difference"] == p["limit_part"] == p["signal_part"] == 0 for p in out["pairs"])
    assert len({r["found"] for r in out["runs"].values()} | {s["found"] for s in out["swap"]}) == 1
    first = lg.examine(measured, findings, truth, np.random.default_rng(0))["variants"]["own"]
    run = out["runs"]["K0/43/last"]
    assert run["found"] == first["found"] and .5 < run["auc"] <= 1 and len(run["tail"]) == why.TAIL
    assert why.found(why.arrays(first)[2], first["limit"]) == pytest.approx(first["found"])
    assert any("K0/43/last" in line for line in why.report(out)) and why.report(why.explain({}, {}, {}))

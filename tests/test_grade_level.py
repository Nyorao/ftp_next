"""tools/grade_level.py: disc measures, gradings, held-out matching and the soft proposal. Synthetic, CPU."""
import csv
import itertools

import numpy as np
import pytest

from test_level_grades import patients
from test_level_grades_robust import painted
from test_level_order import SPACING, spine
from test_level_pseudo import shifted_slices
from tools import grade_level as gl
from tools import level_grades_robust as lr
from tools.level_grades import FINDINGS, MEASURES


# --------------------------------------------------------------- measures ---

def test_measures_need_no_number_and_survive_a_false_canal():
    image, labels = painted()
    clean = gl.measure_case(image, labels, SPACING)
    assert clean["start"] == 0 and clean["measures"].shape == (7, 2 * MEASURES) and np.isfinite(clean["measures"]).all()
    assert clean["measures"][:, 3] == pytest.approx([(40 + 15 * k) / 200 for k in range(1, 8)])
    assert clean["measures"][:, 0] == pytest.approx([8] * 7, abs=.5)                        # mm; area over the 5-95% length
    assert np.nanmedian(clean["measures"][:, MEASURES:], 0) == pytest.approx(0)
    moved = gl.measure_case(image, shifted_slices(labels, range(len(labels))), SPACING)
    assert moved["start"] == 1 and np.array_equal(moved["measures"], clean["measures"])
    spoiled = labels.copy()
    spoiled[5:10, 150:, 128:139] = 10                                                       # far behind the canal
    spoiled[[1, 13], :, :15] = 10                                                           # and in front, on side slices
    assert np.allclose(gl.measure_case(image, spoiled, SPACING)["measures"], clean["measures"], equal_nan=True)


def test_axes_and_spacing_are_not_interchangeable():
    image, labels = painted()
    wide = gl.measure_case(image, labels, np.array([4., 1., .5]))["measures"]
    square = gl.measure_case(image, labels, SPACING)["measures"]
    assert wide[:, 1] == pytest.approx(square[:, 1] / 2, rel=.1) and wide[:, 0] == pytest.approx(square[:, 0], rel=.1)
    mirrored = gl.measure_case(image[:, :, ::-1], labels[:, :, ::-1], SPACING)["measures"]    # the canal tells front from back
    assert np.allclose(mirrored, square, atol=.6)


def test_the_run_of_slices_belongs_to_the_disc():
    image, labels = painted()
    labels[3:7][labels[3:7] == 10] = 0                                                      # canal only on slices 7..11
    out = gl.measure_case(image, labels, SPACING)
    assert all(d["slices"] == [7, 8, 9, 10, 11] and d["available"] == 5 for d in out["discs"])
    assert list(gl.best_run(np.array([1, 1, 1, 1, 1, 1, 1]))) == [0, 1, 2, 3, 4] and list(gl.best_run(np.array([3, 0]))) == [0, 1]
    single = labels.copy()
    single[8:][single[8:] == 10] = 0
    out = gl.measure_case(image, single, SPACING)
    assert not np.isfinite(out["measures"]).any() and all("fewer than 2" in d["reason"] for d in out["discs"])
    gone = labels.copy()
    gone[gone == 14] = 0                                                                    # one disc missed in the whole case
    out = gl.measure_case(image, gone, SPACING)
    assert out["discs"][3]["reason"] == "no disc tissue" and np.isfinite(out["measures"][[0, 1, 2, 4, 5, 6]]).any(1).all()


def test_no_chain_is_a_named_fallback():
    image, labels = painted()
    for broken in (np.zeros_like(labels), np.where(labels == 10, 0, labels), np.where(labels > 11, 0, labels)):
        out = gl.measure_case(image, broken, SPACING)
        assert out["start"] is None and out["reason"] and "measures" not in out


def test_canal_piece_must_cross_the_disc():
    canal = np.zeros((60, 60), bool)
    canal[2:12, 10:30], canal[28:32, 10:20] = True, True                                    # larger one ends 18 mm above
    along, back = np.indices(canal.shape).astype(float)
    piece = gl.canal_piece(canal, along - 30, back)
    assert piece.sum() == 40 and piece[28:32, 10:20].all()
    assert not gl.canal_piece(canal, along - 20, back)[:12].any()
    assert not gl.canal_piece(canal, along - 30, back - 45).any()                           # in front of the disc


# --------------------------------------------------------------- gradings ---

def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["Patient", "IVD label", *FINDINGS])
        writer.writerows(rows)
    return path


def test_rows_are_used_whole_or_named(tmp_path):
    good = [2, 0, 1, 0, 0, 1, 1, 4]
    path = write_csv(tmp_path / "g.csv", [
        [7, 1, *good], [7, 202, *good], [7, 2, *good], [7, 3, *good], [7, 3, *good[:-1], 5], [7, 4, *good[:-1], ""],
        [7, 5, *good[:-1], 6], [7, 12, *good], [7, "x", *good], [99, 1, *good]])
    rows, audit = gl.graded_rows(path, {"SPIDER_001": "7", "SPIDER_002": "8"})
    assert set(rows["SPIDER_001"]) == {1, 2} and rows["SPIDER_001"][1].tolist() == [1, *good[1:]]
    assert audit["dropped"] == {"conflicting duplicate rows": 1, "incomplete": 1, "value outside its scale": 1,
                                "level outside 1..9": 1, "unreadable patient or level": 1}
    assert audit["cases_without_rows"] == ["SPIDER_002"] and audit["used"] == 2
    with pytest.raises(ValueError, match="share a patient"):
        gl.graded_rows(path, {"a": "7", "b": "7"})


def test_texts_name_facts_only_and_keep_them_apart():
    example = ("Pfirrmann grade V. Modic changes and spondylolisthesis are present. Disc space narrowing and bulging are "
               "present. No disc herniation. No upper or lower endplate changes.")
    assert gl.medical_text([1, 0, 0, 1, 0, 1, 1, 5]) == example
    rows = [(*flags, grade) for flags in itertools.product((0, 1), repeat=7) for grade in range(1, 6)]
    for write in (gl.medical_text, gl.neutral_text):
        assert len({write(r) for r in rows}) == len(rows)
    assert not any(w in gl.neutral_text(r).lower() for r in rows[:9] for w in ("disc", "modic", "grade", "pfirrmann", "canal"))


# --------------------------------------------------------------- matching ---

def test_own_scores_equal_the_earlier_split_scores():
    measured, findings, _ = patients(np.random.default_rng(0), count=20, noise=1.0)
    measured["SPIDER_004"][0][2] = np.nan
    del findings["SPIDER_005"][3]
    cases = sorted(measured)
    out = gl.cross_scores({c: x for c, (x, _) in measured.items()}, {c: s for c, (_, s) in measured.items()}, findings)
    rng = np.random.default_rng(0)
    donors = [lr.derangement(cases, rng) for _ in range(lr.SHUFFLES)]
    orders = [{c: rng.permutation(sorted(findings[c])).tolist() for c in cases} for _ in range(lr.SHUFFLES)]
    for split in (0, 7):
        old = lr.split_scores(measured, findings, cases, donors, orders, split)
        for name, pick in (("own", ()), ("usual", ()), (("other", 3), (3,)), (("levels", 5), (5,))):
            new = out["scores"][name if isinstance(name, str) else name[0]][(split, *pick)]
            assert np.allclose(new, [[old[name][c][d] for d in gl.OFFSETS] for c in cases], atol=1e-8)
    assert len(out["fits"]) == lr.SPLITS * lr.FOLDS and len({tuple(sorted(f.items())) for f in out["folds"]}) == lr.SPLITS


def test_a_held_out_case_never_reaches_its_reader(monkeypatch):
    """Change one case's image and gradings: whatever was fitted in the folds that hold it out stays the same."""
    measured, findings, _ = patients(np.random.default_rng(1), count=12)
    lift = np.random.default_rng(2).normal(size=(8, 40))                                    # numbers -> 40-d "text"
    tables = {c: {n: row @ lift for n, row in t.items()} for c, t in findings.items()}
    fitted = []

    class Spy(gl.ClippedReader):
        def __init__(self, x, y):
            super().__init__(x, y)
            fitted.append((self.middle, self.spread, self.weights, self.near, self.any, y))
    monkeypatch.setattr(gl, "ClippedReader", Spy)
    x, starts = {c: v for c, (v, _) in measured.items()}, dict.fromkeys(measured, 0)
    before = gl.cross_scores(x, starts, tables, project=True)
    first, victim = fitted[:], "SPIDER_003"
    fitted.clear()
    gl.cross_scores({**x, victim: x[victim] * 50 + 7}, starts, {**tables, victim: {n: v * 9 - 3 for n, v in tables[victim].items()}}, project=True)
    held = [before["folds"][f["split"]][victim] == f["fold"] for f in before["fits"]]
    same = [all(np.array_equal(a, b) for a, b in zip(p, q)) for p, q in zip(first, fitted)]
    assert sum(held) == gl.SPLITS and all(s for s, h in zip(same, held) if h) and not any(s for s, h in zip(same, held) if not h)
    for split, partner in enumerate(before["partners"]):                                    # donors: same fold, never oneself
        assert all(c != d and before["folds"][split][c] == before["folds"][split][d] for c, d in partner.items())


def test_projection_reports_its_rank_and_keeps_the_scores_of_a_linear_code():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, (60, 3)) @ rng.normal(size=(3, 512))
    view = gl.Projection(y)
    assert view.rank == 3 and view.explained == pytest.approx(1) and np.all(view(y)[:, 3:] == 0)
    measured, findings, truth = patients(rng, count=20, noise=1.0)
    x, starts = {c: v for c, (v, _) in measured.items()}, dict.fromkeys(measured, 0)
    out = gl.cross_scores(x, starts, {c: {n: row @ rng.normal(size=(8, 1)) * np.ones(16) for n, row in t.items()} for c, t in findings.items()}, project=True)
    assert all(f["rank"] == 1 for f in out["fits"]) and np.isfinite(out["scores"]["own"]).all()


# --------------------------------------------------------------- proposal ---

VOTES = {-1: .1, 0: .5, 1: .4}


def scores_for(picks):
    """One split per entry: a clear lead for start +1, 0 or -1."""
    out = np.zeros((len(picks), 5))
    for i, d in enumerate(picks):
        out[i, gl.OFFSETS.index(d)] = 5
    return out


@pytest.mark.parametrize("supporting, alpha", [(10, 0), (11, .05), (18, .4), (20, .5)])
def test_weight_follows_the_support_of_the_splits(supporting, alpha):
    values = scores_for([1] * supporting + [0] * (20 - supporting))
    values[:supporting, gl.OFFSETS.index(1)] = 50                                           # the mean always says +1
    p = gl.propose(0, VOTES, values, np.ones(5, bool), [set(range(1, 7))] * 20)
    assert p["offset"] == 1 and p["support"] == supporting / 20 and p["alpha"] == pytest.approx(alpha)
    assert (p["reason"] is None) == (alpha > 0) and p["discs"] == [1, 2, 3, 4, 5]


def test_ties_borders_and_missing_evidence_keep_the_label():
    levels = [set(range(1, 7))] * 4
    everything, up = np.ones(5, bool), scores_for([1] * 4)
    assert gl.propose(0, {-1: .1, 0: .5, 1: .5}, np.zeros((4, 5)), everything, levels)["reason"] == "tie"
    assert gl.propose(0, VOTES, np.zeros((4, 5)), everything, levels)["reason"] == "voted start kept"
    two = scores_for([2] * 4)                                                               # two levels away is never considered
    assert gl.propose(0, VOTES, two, everything, levels)["offset"] == 0
    assert gl.propose(0, VOTES, up, everything, [{1, 2}] * 4)["reason"].startswith("fewer than two discs")
    assert gl.propose(0, VOTES, up, np.array([1, 0, 0, 0, 0], bool), levels)["reason"].startswith("fewer than two discs")
    picks = scores_for([1, 1, 1, 0])
    picks[0] = 0                                                                            # a tie inside one split is no support
    p = gl.propose(0, {-1: .1, 0: .45, 1: .45}, picks, everything, levels)
    assert p["picks"] == [None, 1, 1, 0] and p["support"] == .5 and p["alpha"] == 0
    assert gl.propose(0, VOTES, up, everything, [{1, 2, 3}, {1, 2, 3}, {5}, {6}])["discs"] == [1, 2]


def test_maps_change_neighbouring_levels_of_the_same_structure_only():
    labels = spine()
    places, chain, _ = gl.place_map(labels, SPACING)
    labels[4][labels[4] == 13] = 14                                                         # own class differs from the vote
    for offset in (1, -1):
        p = dict(start=0, offset=offset, alpha=.4, discs=[1, 2, 3])
        base, alt, alpha = gl.proposal_maps(labels, places, p)
        used = alpha > 0
        numbers = [n for n in (1, 2, 3) if 1 <= n + offset <= 9]
        assert set(np.unique(base[used])) == {*numbers, *(10 + n for n in numbers)}
        assert np.all(alt[used].astype(int) - base[used] == offset) and np.all(alpha[used] == np.float32(.4))
        assert not base[~used].any() and not alt[~used].any() and not alpha[4][labels[4] == 14].any()
        assert np.array_equal(base[used], labels[used]) and not used[places == gl.place_map(labels, SPACING)[0].min()].any()
    assert not gl.proposal_maps(labels, places, dict(p, alpha=0.0))[2].any()
    top = np.where((labels > 0) & (labels != 10), labels + 2, labels)                        # level 9 has no neighbour above
    base, alt, _ = gl.proposal_maps(top, places, dict(start=2, offset=1, alpha=.5, discs=list(range(1, 8))))
    assert base.max() == 18 and alt.max() == 19 and 9 not in base

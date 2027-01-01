"""tools/level_filter.py: which accepted pseudo labels are left out, against dropping as many by confidence."""
import numpy as np
import pytest

from test_level_order import SPACING, spine
from test_level_pseudo import shifted_slices
from tools import level_filter as lf


def pixels_of(labels, prediction, doubt=None, listed=range(1, 8), other=range(1, 8)):
    maps = (prediction + lf.ACCEPTED).astype(np.uint8)
    use = lf.pool_mask(maps)
    doubt = np.zeros(int(use.sum()), np.float32) if doubt is None else doubt[use]
    return lf.case_pixels(labels, maps, doubt, SPACING, list(listed), list(other))


def test_order_finds_shifted_slices_and_leaves_right_ones_alone():
    labels = spine()
    prediction = shifted_slices(labels, (2, 3))
    pixels, confusion = pixels_of(labels, prediction)
    assert confusion.sum() == labels.size and pixels["wrong"].sum() == (prediction != labels).sum()
    row = lf.effect(pixels, pixels["order"])
    assert row["wrong_percent"] == 100 and row["lost_percent"] == 0 and row["found_percent"] > 70
    assert row["left_percent"] < 100 * pixels["level"].mean()
    clean, _ = pixels_of(labels, labels)
    assert not any(clean[name].any() for name in lf.FILTERS)


def test_a_case_shifted_as_a_whole_is_not_found_by_order_but_by_the_list():
    labels = spine()
    pixels, _ = pixels_of(labels, shifted_slices(labels, range(len(labels))))
    assert not pixels["order"].any() and pixels["text"].any() and pixels["wrong"][pixels["text"]].all()
    assert np.array_equal(pixels["both"], pixels["order"] | pixels["text"])


def test_only_accepted_pixels_with_a_predicted_level_count():
    labels = spine()
    maps = labels.astype(np.uint8)
    maps[:4] += lf.ACCEPTED
    use = lf.pool_mask(maps)
    assert not use[4:].any() and use[:4].sum() == lf.NUMBERED[labels[:4]].sum()


def test_confidence_control_takes_the_same_number_of_least_certain_pixels():
    labels = spine()
    prediction = shifted_slices(labels, (2,))
    doubt = np.where(prediction != labels, .1, .2).astype(np.float32)              # confident mistakes
    row = lf.seed_effects({"a": pixels_of(labels, prediction, doubt)[0]})
    own, other = (row["filters"]["order"][k] for k in ("own", "confidence"))
    assert own["dropped"] == other["dropped"] > 0 and other["wrong_percent"] == 0
    assert lf.least_certain(np.array([.1, .3, .2]), 2).tolist() == [False, True, True]
    assert not lf.least_certain(np.array([.1]), 0).any()


def test_verdict_rules():
    def row(wrong=60, control=20, found=50, lost=1.4):
        return {"filters": {"order": {"own": {"wrong_percent": wrong, "found_percent": found, "lost_percent": lost},
                                      "confidence": {"wrong_percent": control}}}}
    passed = lambda r, rest=None: all(lf.verdict({"43": r}, {"43": rest or r}).values())
    assert passed(row()) and passed(row(control=30))
    assert not passed(row(control=31)) and not passed(row(found=29)) and not passed(row(lost=2.1))
    assert not passed(row(), row(found=10)) and not passed(row(wrong=None))
    text = lambda removed, wrong, matched=16: all(lf.text_verdict(
        {"43": {"own": {"removed_percent": removed, "removed_wrong_percent": wrong}}}, matched, 17).values())
    assert text(.5, 90) and not text(.4, 95) and not text(1, 89) and not text(1, 95, 15) and not text(0, None)


def test_doubt_follows_the_saved_order(tmp_path, monkeypatch):
    """Transposed grids in, upright labels out, and every doubt still belongs to its pixel."""
    labels = spine()[:, ::2, ::2]
    certainty = np.random.default_rng(0).random(labels.shape).astype(np.float32)
    calls = []

    def infer(run, checkpoint, device, limit, per_case):
        calls.append(run)
        turned = lambda x: x.transpose(0, 2, 1)
        per_case("a", turned(labels), turned(labels), np.ones(turned(labels).shape, bool), turned(certainty))
    monkeypatch.setattr(lf, "pseudo_confusions", infer)
    (tmp_path / "last.pt").write_bytes(b"x")
    for _ in range(2):
        maps, doubt = lf.teacher_labels(tmp_path, "last", "cpu", None, ["a"], tmp_path / "saved")["a"]
    assert len(calls) == 1 and np.array_equal(maps % lf.ACCEPTED, labels)
    assert doubt == pytest.approx(1 - certainty[lf.pool_mask(maps)])
    (tmp_path / "last.pt").write_bytes(b"y")
    with pytest.raises(ValueError, match="other weights"):
        lf.teacher_labels(tmp_path, "last", "cpu", None, ["a"], tmp_path / "saved")

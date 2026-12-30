"""tools/level_order.py: the order comes from tissue alone and the case has one start."""
import numpy as np
import pytest

from tools import level_order as lo

SPACING = np.array([4.0, 1.0, 1.0])


def spine(levels=7, slices=9, lean=0.25):
    """[slice, SI, AP] labels, row 0 cranial: disc 1 lowest, gaps shrink cranially, canal behind, arches behind it."""
    labels = np.zeros((slices, 330, 140), np.int64)
    bottom = 315
    for k in range(1, levels + 1):
        gap = 42 - 2 * k
        shift = int(lean * (315 - bottom))
        inner = slice(1, slices - 1)
        labels[inner, bottom - 7:bottom, 20 + shift:52 + shift] = 10 + k
        labels[:, bottom - gap + 1:bottom - 8, 20 + shift:52 + shift] = k
        labels[2:-2, bottom - gap + 14:bottom + 4, 80 + shift:95 + shift] = k       # arch, lower than its body
        bottom -= gap
    for row in range(330):
        shift = int(lean * (315 - row))
        labels[3:-3, row, 58 + shift:70 + shift] = 10
    return labels


def right(items, key):
    placed = [x for x in items if x["place"] is not None]
    assert placed
    return np.mean([x[key] == x["level"] for x in placed])


def test_order_and_start_need_no_number():
    labels = spine()
    scrambled = labels.copy()
    rng = np.random.default_rng(0)
    for plane in scrambled:                                     # numbers are noise, tissue is right
        for family in (range(1, 8), range(11, 18)):
            order = rng.permutation(list(family))
            plane[np.isin(plane, family)] = order[plane[np.isin(plane, family)] - family[0]]
    for volume in (labels, scrambled):
        items, starts = lo.order_items(volume, labels, SPACING)
        assert starts["end"] == starts["best"] == 0
        assert right(items, "end") == right(items, "best") == 1


def test_missing_inner_disc_leaves_a_hole_and_missing_lowest_disc_moves_the_start():
    labels = spine()
    inner = np.where(labels == 14, 0, labels)
    items, _ = lo.order_items(inner, labels, SPACING)
    assert right(items, "end") == 1
    fused = np.where(labels == 14, 4, labels)                   # the disc is called bone
    assert right(lo.order_items(fused, labels, SPACING)[0], "end") == 1
    lowest = np.where(labels == 11, 0, labels)
    items, starts = lo.order_items(lowest, labels, SPACING)
    assert starts == {"vote": 1, "end": 1, "best": 1} and right(items, "vote") == 1


def test_fragments_small_false_discs_and_arches():
    labels = spine()
    volume = labels.copy()
    volume[:, :, 34:38][labels[:, :, 34:38] == 11] = 0          # lowest disc split in two
    volume[4:6, 322:326, 30:36] = 12                            # small false disc below the sacral end
    items, starts = lo.order_items(volume, labels, SPACING)
    assert starts["vote"] == starts["end"] == 0 and right(items, "vote") == 1


def test_large_false_disc_below_the_spine_misleads_the_lowest_disc_rule_but_not_the_vote():
    labels = spine()
    volume = np.pad(labels, ((0, 0), (0, 40), (0, 0)))
    target = volume.copy()
    volume[1:-1, 345:352, 12:40] = 11
    items, starts = lo.order_items(volume, target, SPACING)
    assert starts["end"] - starts["best"] == 1 and starts["vote"] == starts["best"] and right(items, "vote") == 1


def test_whole_case_vote_overrules_a_minority_and_follows_a_majority():
    labels = spine()
    shifted = np.where((labels > 0) & (labels != 10), labels + 1, labels)
    volume = labels.copy()
    volume[2:5] = shifted[2:5]
    items, starts = lo.order_items(volume, labels, SPACING)
    assert starts["vote"] == 0 and right(items, "vote") == 1 and right(items, "own") < 1
    volume = shifted.copy()
    volume[2:5] = labels[2:5]
    items, starts = lo.order_items(volume, labels, SPACING)
    assert starts["vote"] == 1 and right(items, "vote") == 0 and right(items, "end") == 1


def test_no_canal_or_one_disc_keeps_the_arms_numbers():
    labels = spine()
    for volume in (np.where(labels == 10, 0, labels), np.where(labels > 11, 0, labels)):
        items, starts = lo.order_items(volume, labels, SPACING)
        assert starts == {} and items and all(x["vote"] == x["own"] and x["place"] is None for x in items)


def test_upright_undoes_axis_and_flip():
    labels = spine()
    native = np.moveaxis(labels[:, ::-1], 0, 2)
    record = {"slice_axis": 2, "undo_vertical_flip": True, "geometry": {"spacing_xyz_mm": [4.0, 0.7, 0.5]}}
    volume, spacing = lo.upright(native, record)
    assert (volume == labels).all() and spacing.tolist() == [4.0, 0.5, 0.7]


@pytest.mark.parametrize("gone", [(2, 3), (3, 4), (3, 5), (4, 6), (5, 6)])
def test_two_discs_missing_in_the_whole_case(gone):
    labels = spine(8)
    volume = np.where(np.isin(labels, [10 + k for k in gone]), 0, labels)
    assert right(lo.order_items(volume, labels, SPACING)[0], "end") == 1


def test_specks_and_two_discs_joined_on_one_slice():
    labels = spine()
    volume = labels.copy()
    rng = np.random.default_rng(1)
    for _ in range(25):
        i, y, x = rng.integers(0, 9), rng.integers(0, 320), rng.integers(0, 130)
        volume[i, y:y + 6, x:x + 6] = rng.integers(1, 20)
    rows = [np.nonzero(labels[4] == c)[0] for c in (13, 14)]
    volume[4, rows[1].min():rows[0].max(), 50:54] = 13
    assert right(lo.order_items(volume, labels, SPACING)[0], "vote") == 1


def test_audit_and_verdict():
    audit = {"a": lo.audit_case(spine(), SPACING), "b": lo.audit_case(spine(6), SPACING)}
    assert set(audit["a"].values()) == {100.0} and lo.audit_verdict(audit)
    assert not lo.audit_verdict({**audit, "c": {}})
    assert not lo.audit_verdict({**audit, "c": dict(audit["a"], clean_end=89.0)})
    row = lambda **change: {"vote": dict(dict(fixed_percent=50, broken_percent=.5, worst_change=-10, fixed=2, broken=1), **change)}
    assert all(lo.valid_verdict({"43": row(), "44": row()}, {"43": row(), "44": row()}).values())
    for change in (dict(fixed_percent=49), dict(broken_percent=.6), dict(worst_change=-11), dict(broken=2)):
        assert sum(lo.valid_verdict({"43": row(), "44": row(**change)}, {"43": row(), "44": row(**change)}).values()) == 3


def test_summary_counts_fixed_broken_and_the_worst_case():
    item = lambda level, own, new: dict(level=level, own=own, place=1, vote=new, end=new, best=new)
    out = lo.summary({"a": [item(1, 1, 1), item(2, 3, 2)], "b": [item(1, 1, 2), item(2, 2, 2)]})
    assert (out["items"], out["wrong"]) == (4, 1)
    vote = out["vote"]
    assert (vote["fixed"], vote["broken"], vote["worst_case"], vote["worst_change"]) == (1, 1, "b", -50)
    assert vote["broken_percent"] == pytest.approx(100 / 3)

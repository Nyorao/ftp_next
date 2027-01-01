"""tools/level_pseudo.py: whole-case renumbering of accepted pseudo labels."""
import numpy as np
import pytest
from PIL import Image
import SimpleITK as sitk

from test_level_order import SPACING, spine
from tools import level_pseudo as lp
from tools.level_order import each_numbers, place_map, voted_start, with_numbers


def renumber(volume, spacing):
    places, chain, tables = place_map(volume, spacing)
    vote = places + (voted_start(chain, tables) if chain else 0)
    return {"vote": with_numbers(volume, places, vote), "each": with_numbers(volume, places, each_numbers(volume, places, tables))}


def shifted_slices(labels, slices):
    out = labels.copy()
    for i in slices:
        plane = out[i]
        plane[(plane > 0) & (plane < 9)] += 1
        plane[(plane > 10) & (plane < 19)] += 1
    return out


def test_renumber_repairs_bodies_and_discs_and_never_the_tissue():
    labels = spine()
    prediction = shifted_slices(labels, (2, 3))
    before = prediction.copy()
    out = renumber(prediction, SPACING)
    assert np.array_equal(prediction, before)
    for volume in out.values():
        assert np.array_equal(lp.FAMILY[volume], lp.FAMILY[labels])
    front = np.zeros(labels.shape, bool)
    for i, plane in enumerate(labels):                      # bodies and discs lie left of the arches
        for c in np.unique(plane[(plane > 0) & (plane != 10)]):
            cols = np.nonzero(plane == c)[1]
            front[i] |= (plane == c) & (np.arange(plane.shape[1]) < cols.min() + 32)
    assert np.array_equal(out["vote"][front], labels[front])
    arches = lp.NUMBERED[labels] & ~front
    assert np.array_equal(out["vote"][arches], prediction[arches])      # behind the canal: number kept


def test_case_counts_use_accepted_pixels_with_the_right_tissue_only():
    labels = spine()
    prediction = shifted_slices(labels, (2,))
    prediction[4][labels[4] == 3] = 0                       # tissue error: not counted
    accepted = np.ones(labels.shape, bool)
    accepted[3] = False
    row = lp.case_counts(labels, prediction, accepted, SPACING)
    use = accepted & lp.NUMBERED[labels] & (prediction != 0)
    assert row["pixels"] == use.sum() and row["wrong"] == (use & (prediction != labels)).sum()
    assert row["vote"]["fixed"] > .7 * row["wrong"] and row["vote"]["broken"] == 0
    assert lp.case_counts(labels, prediction, np.zeros_like(accepted), SPACING)["pixels"] == 0


def test_tilted_ends_go_with_their_body_and_joined_bodies_are_split():
    labels = spine()
    for plane in labels:                                    # upper back corners lean over the next disc
        for c in range(1, 7):
            rows, cols = np.nonzero((plane == c) & (np.arange(plane.shape[1]) < 60))
            if len(rows):
                back = cols.max()
                plane[rows.min() - 5:rows.min(), back - 4:back + 1] = c
    out = renumber(labels, SPACING)["vote"]
    assert np.array_equal(out, labels)
    prediction = labels.copy()
    plane = prediction[4]
    plane[plane == 14] = 4                                  # the disc between 3 and 4 is missed on one slice
    plane[plane == 3] = 4
    front = np.arange(labels.shape[2]) < 45
    out = renumber(prediction, SPACING)["vote"][4]
    assert (out == labels[4])[(labels[4] == 3) & front].mean() > .9


def test_no_canal_leaves_the_labels_alone():
    labels = spine()
    labels[labels == 10] = 0
    assert all(np.array_equal(v, labels) for v in renumber(labels, SPACING).values())


def test_grid_spacing_scales_the_native_header(tmp_path):
    folder = tmp_path / "mha/train/label"
    folder.mkdir(parents=True)
    image = sitk.GetImageFromArray(np.zeros((448, 336, 17), np.uint8))      # SI, AP, slice
    image.SetSpacing((4.0, 0.8, 0.5))
    sitk.WriteImage(image, str(folder / "SPIDER_001.mha"))
    assert lp.grid_spacing(tmp_path / "png", "SPIDER_001", 17, (224, 224)) == pytest.approx([4.0, 1.0, 1.2])
    with pytest.raises(ValueError, match="slices"):
        lp.grid_spacing(tmp_path / "png", "SPIDER_001", 16, (224, 224))


def test_grid_labels_have_the_spine_upright(tmp_path):
    """PNG and volume of one spine through the dataset's own reader: the rule must leave the labels alone."""
    labels = spine()
    folders = [tmp_path / "png/train" / kind for kind in ("image", "label")]
    volumes = tmp_path / "mha/train/label"
    for folder in (*folders, volumes):
        folder.mkdir(parents=True)
    for i, plane in enumerate(labels):
        for folder in folders:
            Image.fromarray(plane.astype(np.uint8)).save(folder / f"SPIDER_001_{i:03d}_{len(labels):03d}.png")
    image = sitk.GetImageFromArray(np.moveaxis(labels, 0, 2)[::-1].astype(np.uint8))        # stored upside down
    image.SetSpacing((SPACING[0], SPACING[2], SPACING[1]))
    sitk.WriteImage(image, str(volumes / "SPIDER_001.mha"))
    gt, spacing = lp.grid_labels({"root_path": str(tmp_path / "png"), "image_size": 224}, ["SPIDER_001"])["SPIDER_001"]
    assert spacing == pytest.approx([SPACING[0], SPACING[1] * 330 / 224, SPACING[2] * 140 / 224])
    rows = [np.nonzero(gt == c)[1].mean() for c in range(11, 18)]
    assert rows == sorted(rows, reverse=True)                                               # disc 1 lowest
    row = lp.label_counts(gt, spacing)
    assert row["pixels"] > 0 and row["vote"]["broken"] == row["each"]["broken"] == 0
    swapped = lp.label_counts(lp.upright_grid(gt), spacing)
    assert swapped["vote"]["broken"] > .05 * swapped["pixels"]                              # the first version's mistake


def test_verdict_rules():
    case = lambda pixels, wrong, fixed, broken: {"pixels": pixels, "wrong": wrong, **{
        rule: {"fixed": fixed, "broken": broken} for rule in lp.RULES}, "starts": dict.fromkeys(lp.RULES, 0)}
    def passed(rows, rest=None):
        return all(lp.verdict({"43": lp.pool(rows)}, {"43": lp.pool(rest or rows)}).values())
    good = {"a": case(10000, 200, 150, 10), "b": case(10000, 0, 0, 0)}
    assert passed(good)
    assert not passed({"a": case(10000, 40, 40, 0)})                      # nothing to repair
    assert not passed({"a": case(10000, 200, 90, 0)})                     # repairs under half
    assert not passed({"a": case(100000, 2000, 1900, 600)})               # breaks over 0.5%
    assert not passed({**good, "c": case(100, 0, 0, 11)})                 # one case loses 11 points
    assert not passed(good, {"b": good["b"]})                             # all of it from one case
    row = lp.pool(good)
    assert row["wrong_percent"] == 1 and row["vote"]["net_percent"] == 70 and row["vote"]["left_percent"] == pytest.approx(.3)


def test_list_fixes_a_case_shifted_as_a_whole_only_if_the_disc_count_agrees():
    labels = spine(7)
    shifted = shifted_slices(labels, range(len(labels)))
    accepted = np.ones(labels.shape, bool)
    true, longer = list(range(1, 8)), list(range(1, 9))
    row = lp.case_counts(labels, shifted, accepted, SPACING, true, longer)
    assert row["starts"]["vote"] == 1 and row["starts"]["list"] == row["starts"]["best"] == row["starts"]["end"] == 0
    assert row["starts"]["shuffled"] is None and row["shuffled"] == {"fixed": 0, "broken": 0}
    assert row["vote"]["fixed"] == 0 and row["list"]["fixed"] > .7 * row["wrong"] and row["list"]["broken"] == 0
    missed = np.where(labels == 14, 0, labels)              # an inner disc is gone: the hole counts as a place
    assert lp.case_counts(labels, missed, accepted, SPACING, true)["starts"]["list"] == 0
    lowest = np.where(labels == 11, 0, labels)              # the lowest is gone: not confirmed, nothing changes
    row = lp.case_counts(labels, lowest, accepted, SPACING, true)
    assert row["starts"]["list"] is None and row["list"] == {"fixed": 0, "broken": 0}
    assert lp.listed_start(None, true) is None
    assert lp.case_counts(np.where(labels == 11, 0, labels), lowest, accepted, SPACING, true[1:])["starts"]["list"] == 1


def test_list_verdict_needs_a_gain_over_every_control():
    def row(listed, vote=20, end=20, shuffled=20):
        fixed = {"list": listed, "vote": vote, "end": end, "shuffled": shuffled}
        return lp.pool({c: {"pixels": 10000, "wrong": 100, "starts": dict.fromkeys(lp.RULES, 0),
                            **{k: {"fixed": fixed.get(k, 0), "broken": 0} for k in lp.RULES}} for c in "ab"})
    passed = lambda r, matched=17: all(lp.list_verdict({"43": r}, {"43": r}, matched, 17).values())
    assert passed(row(60)) and not passed(row(60), 15)
    assert not passed(row(45)) and not passed(row(60, end=55)) and not passed(row(60, shuffled=51))

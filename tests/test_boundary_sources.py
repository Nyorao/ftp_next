"""tools/boundary_sources.py: interface split, mm offsets, neighbour votes and the creep reader."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import boundary_sources as bs  # noqa: E402
import error_decomposition as ed  # noqa: E402


def phantom(slices=5):
    target = np.zeros((64, 64, slices), dtype=np.int64)
    target[8:28, 10:30] = 2       # vertebra
    target[28:34, 10:30] = 11     # disc, touching both vertebrae (endplates)
    target[34:54, 10:30] = 1      # vertebra
    target[8:54, 40:46] = 10      # canal
    return target


def run(prediction, target, spacing=(1.0, 1.0, 4.0), band_mm=3.0, image=None):
    # Arrays are (row, col, slice): slice_axis = 2, so spacing[2] is the slice spacing.
    return bs.decompose(prediction, target, image, slice_axis=2, spacing_zyx=spacing, anchor=2, band_mm=band_mm)


def test_dilation_into_background_is_positive_and_lands_in_the_into_bg_cells():
    target = phantom()
    prediction = target.copy()
    canal = target == 10
    grown = np.stack([bs.ndi.binary_dilation(canal[:, :, k]) for k in range(target.shape[2])], axis=2)
    prediction[grown & (target == 0)] = 10
    acc = run(prediction, target)
    assert acc["categories"].sum() == pytest.approx(100 - acc["dice"])
    assert acc["interface"][0, 2] == pytest.approx(acc["interface"].sum())   # GT bg -> predicted canal only
    offset = acc["net_bg"][0, 2] / acc["net_bg"][1, 2]
    assert offset == pytest.approx(1.0)   # one 1 mm pixel along axis-aligned edges
    assert acc["net_bg"][0, 1] == 0 and acc["net_bg"][0, 3] == 0


def test_erosion_is_negative_and_anisotropic_spacing_is_used():
    target = phantom()
    prediction = target.copy()
    prediction[8, 10:30] = 0      # vertebra loses its top row (row spacing 0.5 mm)
    prediction[53, 10:30] = 0     # lower vertebra loses its bottom row
    acc = run(prediction, target, spacing=(0.5, 1.0, 4.0))
    assert acc["interface"][1, 0] == pytest.approx(acc["interface"].sum())
    assert acc["net_bg"][0, 1] == pytest.approx(-2 * 20 * 5 * 0.5)          # mm^2, 5 slices
    assert acc["net_bg"][0, 1] / acc["net_bg"][1, 1] < 0


def test_endplate_shift_is_a_foreground_interface_error():
    target = phantom()
    prediction = target.copy()
    prediction[27, 10:30] = 11    # disc grows one row into the upper vertebra
    acc = run(prediction, target)
    assert acc["interface"][1, 3] == pytest.approx(acc["interface"].sum())
    assert acc["interface"][0, 1:].sum() == 0 and acc["interface"][1:, 0].sum() == 0
    assert acc["net_pair"][0] < 0  # vertebra -> disc negative: the disc pushes into the vertebra
    assert acc["net_bg"][0].sum() == 0


def test_categories_match_error_decomposition_when_the_band_matches():
    target = phantom()
    prediction = target.copy()
    prediction[prediction[:, :, 1] == 2, 1] = 3          # numbering
    prediction[0:4, 50:60, 3] = 10                       # spurious structure
    prediction[38:40, 10:12, 4] = 0                      # boundary
    prediction[14:20, 16:22, 0] = 0                      # far hole
    acc = run(prediction, target, spacing=(1.0, 1.0, 4.0), band_mm=3.0)
    loss, dice, _ = ed.decompose_case(prediction.astype(np.uint8), target.astype(np.uint8), 2, 4.0, 2)
    assert acc["dice"] == pytest.approx(dice)
    assert acc["categories"] == pytest.approx(np.array(ed.split(loss.sum(axis=(0, 2, 3)), 3)))


def test_contrast_terciles_split_the_boundary_points():
    target = np.zeros((64, 64, 5), dtype=np.int64)
    target[8:54, 10:30] = 1                   # one bright vertebra block
    target[20:26, 40:43] = 10                 # a small, faint canal: under a third of the GT edges
    image = np.where(target == 1, 100.0, np.where(target == 10, 20.0, 0.0))
    prediction = target.copy()
    prediction[20:26, 39, :] = 10             # the faint canal grows into background
    acc = run(prediction, target, image=image)
    assert acc["tercile"].sum() == pytest.approx(acc["interface"].sum())
    assert acc["tercile"][0] == pytest.approx(acc["tercile"].sum())


def test_neighbour_votes_fix_a_centre_slice_error_only_with_consistent_neighbours():
    target = phantom()
    prediction = target.copy()
    prediction[34:54, 30, 2] = 1              # vertebra one column too wide on the centre slice only
    fixed, changed = bs.neighbour_vote(prediction, target, 2, (1.0, 1.0, 4.0), 3.0, "pred")
    assert changed == 20 and np.array_equal(fixed, target)
    oracle, _ = bs.neighbour_vote(prediction, target, 2, (1.0, 1.0, 4.0), 3.0, "gt")
    assert np.array_equal(oracle, target)
    prediction[34:54, 30, :] = 1              # the same error on every slice: the own vote keeps it
    kept, changed = bs.neighbour_vote(prediction, target, 2, (1.0, 1.0, 4.0), 3.0, "pred")
    assert changed == 0 and np.array_equal(kept, prediction)
    band, agree, same = bs.neighbour_consistency(target, 2, (1.0, 1.0, 4.0), 3.0)
    assert band > 0 and agree == band and same == agree


def test_creep_reader(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "config.json").write_text(json.dumps({"warmup_steps": 1500, "ramp_steps": 3000}))
    for step, extra in ((1000, 0), (6000, 30)):
        confusion = np.zeros((20, 20), dtype=int)
        confusion[0, 0], confusion[1, 1], confusion[0, 1] = 1000, 100, extra
        classes = [{"class_id": c, "gt_voxels": int(confusion[c].sum()), "pred_voxels": int(confusion[:, c].sum())}
                   for c in range(1, 20)]
        case = {"case": "c", "classes": classes, "anatomy": {"confusion_gt_rows_pred_columns": confusion.tolist()}}
        data = {"teacher1": {"overall": {"dice": 0.9}, "cases": [case]}}
        (run_dir / f"valid_step_{step}.json").write_text(json.dumps(data))
    rows = bs.creep_rows(run_dir)
    assert [r["step"] for r in rows] == [1000, 6000]
    assert rows[0]["ratio_vertebra"] == pytest.approx(1.0) and rows[1]["ratio_vertebra"] == pytest.approx(1.3)
    assert rows[1]["bg_to_fg"] == pytest.approx(0.3) and rows[1]["fg_to_bg"] == 0
    assert bs.phase(1000, {"warmup_steps": 1500, "ramp_steps": 3000}) == "supervised only"
    assert bs.phase(6000, {"warmup_steps": 1500, "ramp_steps": 3000}) == "full"

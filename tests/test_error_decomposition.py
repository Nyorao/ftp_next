"""tools/error_decomposition.py: exact split of lost Dice into numbering / structure / boundary / far."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import SimpleITK as sitk

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import error_decomposition as ed  # noqa: E402
from levelkey.data.volume import volume_metrics  # noqa: E402


def main_dice(prediction, target):
    rows = volume_metrics(prediction, target, (1.0, 1.0, 1.0), surfaces=False)
    return 100 * float(np.mean([r["dice"] for r in rows if r["dice"] is not None]))


def phantom(slices=6):
    target = np.zeros((64, 64, slices), dtype=np.uint8)
    target[8:28, 10:30] = 2       # vertebra L4
    target[30:36, 10:30] = 11     # disc L5/S1 (any disc class will do)
    target[38:58, 10:30] = 1      # vertebra L5
    target[8:58, 34:40] = 10      # canal
    return target


def category_points(loss, band=3):
    return dict(zip(("numbering", "structure", "boundary", "far"),
                    ed.split(loss.sum(axis=(0, 2, 3)), band)))


@pytest.mark.parametrize("edit, expected", [
    ("shift", "boundary"), ("renumber", "numbering"), ("spurious", "structure"),
    ("missed", "structure"), ("hole", "far"),
])
def test_each_error_type_lands_in_its_category(edit, expected):
    target = phantom()
    prediction = target.copy()
    if edit == "shift":
        prediction[38:58, 10:30, 1] = 0
        prediction[39:59, 10:30, 1] = 1
    elif edit == "renumber":
        prediction[prediction[:, :, 2] == 2, 2] = 3
    elif edit == "spurious":
        prediction[0:5, 50:60, 4] = 10
    elif edit == "missed":
        prediction[30:36, 10:30, 3] = 0
    elif edit == "hole":
        prediction[12:24, 14:26, 5] = 0
    loss, dice, _ = ed.decompose_case(prediction, target, slice_axis=2, slice_mm=4.0, anchor=0)
    assert dice == pytest.approx(main_dice(prediction, target))
    assert loss.sum() == pytest.approx(100 - dice)
    points = category_points(loss)
    assert points[expected] == pytest.approx(100 - dice)
    assert sum(v for k, v in points.items() if k != expected) == pytest.approx(0, abs=1e-12)


def test_points_add_up_and_follow_the_anchor_distance():
    target = phantom()
    prediction = target.copy()
    prediction[0:5, 50:60, 5] = 10            # spurious canal 20 mm from the anchor
    prediction[prediction[:, :, 0] == 2, 0] = 3  # renumbering at the anchor
    prediction[38:58, 10:30, 2] = 0           # whole L5 missed 8 mm away
    loss, dice, gt_fg = ed.decompose_case(prediction, target, slice_axis=2, slice_mm=4.0, anchor=0)
    assert loss.sum() == pytest.approx(100 - dice)
    by_bin = loss.sum(axis=(0, 1, 3))
    assert by_bin[0] == pytest.approx(ed.split(loss[:, :, 0].sum(axis=(0, 2)), 3)[0])  # numbering only
    assert ed.split(loss[:, :, 1].sum(axis=(0, 2)), 3)[1] == pytest.approx(by_bin[1])    # structure only
    assert ed.split(loss[:, :, 2].sum(axis=(0, 2)), 3)[1] == pytest.approx(by_bin[2])
    assert gt_fg.tolist() == [int((target[:, :, :2] > 0).sum()), int((target[:, :, 2:4] > 0).sum()),
                              int((target[:, :, 4:] > 0).sum())]


def test_study_reader_matches_score_outputs(spider_data, tmp_path):
    from levelkey.evaluation.scoring import aggregate, case_rows, tissue_and_confusion
    study = tmp_path / "study"
    case, count, size = "SPIDER_003", 2, 32
    names = [f"{case}_{i}_{count}.png" for i in range(count)]
    label_path = spider_data.parent / "mha" / "valid" / "label" / f"{case}.mha"
    image = sitk.ReadImage(str(label_path))
    target = sitk.GetArrayFromImage(image)
    for arm in ("MT", "JOINT-pos-TA"):
        (study / "pct10" / arm).mkdir(parents=True)
        config = {"root_path": str(spider_data), "image_size": size,
                  "reference_cache": str(study / "pct10" / "cache") if arm != "MT" else ""}
        (study / "pct10" / arm / "config.json").write_text(json.dumps(config))
    cache = study / "pct10" / "cache" / "valid"
    cache.mkdir(parents=True)
    slices = {n: {"canal_area": 0, "foreground_area": 5} for n in names}
    (cache / "manifest.json").write_text(json.dumps({"slices": slices}))
    geometry = {"records": [{"case": case, "split": "valid", "metadata_fields_requiring_correction": [],
                             "verified_geometry": {"size_xyz": list(image.GetSize()),
                                                   "spacing_xyz_mm": list(image.GetSpacing())}}]}
    manifest = tmp_path / "geometry.json"
    manifest.write_text(json.dumps(geometry))
    evaluation = study / "evaluation" / "last_valid" / "pct10"
    predictions = {"MT": target.copy(), "JOINT-pos-TA": target.copy()}
    predictions["MT"][0:3, 0:3, 1] = 1        # spurious L5 far from any vertebra
    predictions["JOINT-pos-TA"][target == 3] = 2  # renumbered vertebra
    for arm, prediction in predictions.items():
        rows = case_rows(prediction, target, (1.0, 1.0, 1.0))
        tissue, confusion = tissue_and_confusion(prediction, target)
        cases = [{"case": case, "classes": rows, "tissue_dice": tissue, "confusion": confusion}]
        out = aggregate(cases)
        (evaluation / arm / "predictions").mkdir(parents=True)
        (evaluation / arm / "results.json").write_text(json.dumps(
            {**out, "cases": [{**cases[0], "confusion": confusion.tolist()}]}, default=float))
        sitk.WriteImage(sitk.GetImageFromArray(prediction), str(evaluation / arm / "predictions" / f"{case}.mha"))
    ed.main(["--study", str(study), "--budget", "10", "--upsample", "nearest", "--geometry-manifest", str(manifest)])
    report = (evaluation / "error_decomposition.md").read_text()
    data = json.loads((evaluation / "error_decomposition.json").read_text())
    assert set(data["sources"]) == {"ceiling", "MT", "JOINT-pos-TA"}
    mt = np.asarray(data["sources"]["MT"]["loss_side_category_bin_class"])
    ta = np.asarray(data["sources"]["JOINT-pos-TA"]["loss_side_category_bin_class"])
    assert category_points(mt)["structure"] == pytest.approx(100 - data["sources"]["MT"]["dice"])
    assert data["sources"]["MT"]["dice"] < 100 and data["sources"]["JOINT-pos-TA"]["dice"] < 100
    assert category_points(ta)["numbering"] == pytest.approx(100 - data["sources"]["JOINT-pos-TA"]["dice"])
    assert "## By distance from the anchor slice" in report

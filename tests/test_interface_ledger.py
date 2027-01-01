"""tools/interface_ledger.py: places of the background->disc loss, edit selectors, verdicts, study I/O."""
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import pytest
import SimpleITK as sitk

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

import boundary_sources as bs  # noqa: E402
import interface_ledger as il  # noqa: E402

SPACING = (1.0, 1.0, 4.0)      # arrays are (row, column, slice); columns grow towards the canal


def phantom(slices=3, side=64):
    """Vertebrae and disc 11 with a 1 mm unlabelled strip on each side of the disc, 2 mm to the canal."""
    target = np.zeros((side, side, slices), dtype=np.int64)
    target[8:27, 10:30] = 2
    target[28:34, 10:30] = 11
    target[35:54, 10:30] = 1
    target[8:54, 32:38] = 10
    return target


def place_points(prediction, target, gaps=(4.0,)):
    points, geometry = il.ledger({"arm": prediction}, target, 2, SPACING, gaps)
    return dict(zip(il.PLACES, points["arm"]["place"][0])), points["arm"], geometry


def grown(target, rows, cols):
    prediction = target.copy()
    region = prediction[rows, cols]
    region[region == 0] = 11
    return prediction


@pytest.mark.parametrize("rows, cols, place", [
    (slice(27, 28), slice(12, 28), "strip_vertebra"),
    (slice(30, 32), slice(30, 32), "strip_canal"),
    (slice(29, 33), slice(8, 10), "anterior"),
])
def test_each_place_gets_its_own_points(rows, cols, place):
    target = phantom()
    prediction = grown(target, rows, cols)
    assert (prediction != target).any()
    points, arm, _ = place_points(prediction, target)
    assert points[place] > 0
    assert points[place] == pytest.approx(sum(points.values()))
    assert arm["strip"][0, 3] == pytest.approx(points["strip_vertebra"] + points["strip_canal"])


def test_posterior_edge_beyond_the_gap_and_missing_canal():
    target = phantom()
    target[:, 32:38] = 0
    target[8:54, 45:50] = 10                      # canal 16 mm behind the disc: no strip
    prediction = grown(target, slice(29, 33), slice(30, 32))
    points, _, _ = place_points(prediction, target)
    assert points["posterior"] == pytest.approx(sum(points.values())) and points["posterior"] > 0
    target[target == 10] = 0                      # no canal anywhere in the case
    prediction = grown(target, slice(29, 33), slice(30, 32))
    points, _, _ = place_points(prediction, target)
    assert points["unknown"] == pytest.approx(sum(points.values())) and points["unknown"] > 0


def test_lateral_slices_borrow_the_direction_of_the_case():
    target = phantom()
    target[:, :, 0][target[:, :, 0] == 10] = 0    # no canal in slice 0
    prediction = target.copy()
    prediction[29:33, 8:10, 0] = 11
    points, _, _ = place_points(prediction, target)
    assert points["anterior"] == pytest.approx(sum(points.values())) and points["anterior"] > 0


def test_corner_beside_disc_and_vertebra_is_not_a_strip():
    target = phantom()
    prediction = target.copy()
    prediction[27:28, 9:10] = 11                  # in front of the gap: both structures lie behind it
    points, _, _ = place_points(prediction, target)
    assert points["strip_vertebra"] == 0 and sum(points.values()) > 0


def test_gap_width_decides_what_counts_as_a_strip():
    target = phantom()
    prediction = grown(target, slice(30, 32), slice(30, 32))   # 2-pixel gap = 3 mm between centres
    points, _ = il.ledger({"arm": prediction}, target, 2, SPACING, (2.0, 3.0))
    canal = il.PLACES.index("strip_canal")
    assert points["arm"]["place"][0, canal] == 0 and points["arm"]["place"][1, canal] > 0


def test_total_equals_boundary_sources_on_random_errors():
    rng = np.random.default_rng(0)
    target = phantom()
    prediction = target.copy()
    edge = np.stack([bs.edge_distance_mm(target[:, :, k], (1.0, 1.0)) <= 3 for k in range(3)], axis=2)
    flip = edge & (rng.random(target.shape) < 0.2)
    prediction[flip] = rng.choice([0, 1, 2, 10, 11], int(flip.sum()))
    prediction[2:5, 55:60] = 11                   # spurious structure: not a boundary error
    points, arm, _ = place_points(prediction, target)
    reference = bs.decompose(prediction, target, None, 2, SPACING, 1, il.BAND_MM)["interface"]
    assert reference[0, 3] > 0
    assert sum(points.values()) == pytest.approx(reference[0, 3])
    assert arm["into"][1:] == pytest.approx(reference[0, 1:])


def test_geometry_reports_strips_and_outline():
    _, _, geometry = place_points(phantom(), phantom())
    assert geometry["outline"][1] == 0 and geometry["outline"][2] == 0 and geometry["outline"][0] > 0
    touching = phantom()
    touching[27, 10:30], touching[34, 10:30] = 2, 1
    _, _, geometry = place_points(touching, touching)
    assert geometry["outline"][1] == pytest.approx(3 * 2 * 20)
    assert geometry["near"][0][il.PLACES.index("strip_vertebra")] == 0


def edited():
    """Base with a disc grown into the front and into a strip; the refiner repairs both and breaks others."""
    target = phantom()
    base = target.copy()
    base[29:33, 8:10] = 11                        # front: repaired by the refiner
    base[27, 12:20] = 11                          # strip: repaired by the refiner
    base[8:10, 10:14] = 11                        # wrong tissue inside the vertebra
    refined = target.copy()
    refined[8:10, 10:14] = 0                      # wrong -> background
    refined[40:44, 10:12] = 0                     # breaks the front of a vertebra
    refined[34, 14:20] = 11                       # breaks a strip
    return base, refined, target


def test_selectors():
    base, refined, target = edited()
    weight = bs.case_weights(base, target)
    chosen, counts = il.select(base, refined, target, weight, 2, SPACING, 4.0)
    dice = {k: bs.main_dice(v, target) for k, v in chosen.items()}
    assert counts.tolist() == [3 * (8 + 8), 3 * (8 + 6), 3 * 8, 0]
    expected = target.copy()
    expected[8:10, 10:14] = 0
    assert np.array_equal(chosen["perfect"], expected) and np.array_equal(chosen["piece"], expected)
    # Only the broken strip lies between two structures; the broken front stays broken.
    front = refined.copy()
    front[34, 14:20] = 0
    assert np.array_equal(chosen["relation"], front)
    assert np.array_equal(chosen["no_disc_growth"], front)
    assert dice["perfect"] > dice["relation"] > bs.main_dice(refined, target)


def test_perfect_is_never_below_the_other_selectors_on_random_edits():
    rng = np.random.default_rng(1)
    target = phantom()

    def noisy(share):
        out = target.copy()
        flip = rng.random(target.shape) < share
        out[flip] = rng.choice([0, 1, 2, 10, 11], int(flip.sum()))
        return out
    for _ in range(5):
        base, refined = noisy(0.05), noisy(0.05)
        chosen, counts = il.select(base, refined, target, bs.case_weights(base, target), 2, SPACING, 4.0)
        dice = {k: bs.main_dice(v, target) for k, v in chosen.items()}
        assert dice["perfect"] >= max(bs.main_dice(base, target), bs.main_dice(refined, target))
        assert dice["perfect"] >= dice["relation"] and dice["perfect"] >= dice["no_disc_growth"]
        assert counts.sum() == (base != refined).sum()


def test_gap_rule_only_moves_disc_pixels_beside_a_vertebra():
    target = phantom()
    assert np.array_equal(il.open_gap(target, 2), target)
    prediction = target.copy()
    prediction[27, 10:30] = 11                    # closes the upper strip
    prediction[30:32, 30:32] = 11                 # reaches the canal: another relation, left alone
    expected = prediction.copy()
    expected[27, 10:30] = 0
    assert np.array_equal(il.open_gap(prediction, 2), expected)
    first = np.moveaxis(prediction, 2, 0)
    assert np.array_equal(il.open_gap(first, 0), np.moveaxis(expected, 2, 0))
    outline = il.disc_outline(prediction, 2, SPACING)
    assert outline[1] == 3 * 20 and outline[2] == 3 * 2


def test_verdicts():
    assert il.decide((0.30, [0.40, 0.30, 0.20])) == {"strip": "stop"}
    assert il.decide((0.40, [0.50, 0.40, 0.30]))["strip"] == "unclear"
    assert il.decide((0.40, [0.50, None, 0.40]))["strip"] == "unclear"
    assert il.decide((0.40, [0.45, 0.40, 0.35]), (0.6, [0.6]), (0.2, [0.2])) == {
        "strip": "go", "selection": "go", "relation": "stop"}
    assert il.CRITERIA == {"gap_mm": 4.0, "strip_share_min": 1 / 3, "selection_headroom_min": 0.5,
                           "relation_headroom_min": 0.3}


def write_arm(folder, volumes, target, seed, digest="abc"):
    from levelkey.evaluation.scoring import aggregate, case_rows, tissue_and_confusion
    (folder / "predictions").mkdir(parents=True)
    rows = []
    for case, volume in volumes.items():
        sitk.WriteImage(sitk.GetImageFromArray(volume.astype(np.uint8)), str(folder / "predictions" / f"{case}.mha"))
        tissue, confusion = tissue_and_confusion(volume, target)
        rows.append({"case": case, "slices": target.shape[2], "spacing_zyx_mm": list(SPACING),
                     "classes": case_rows(volume, target, SPACING), "tissue_dice": tissue, "confusion": confusion})
    result = {"checkpoint_kind": "best", "upsample": "offset_linear", "network": "teacher1", "split": "valid",
              "checkpoint_sha256": digest, "comparison_protocol": {"seed": int(seed)}, **aggregate(rows),
              "cases": [{**r, "confusion": r["confusion"].tolist()} for r in rows]}
    (folder / "results.json").write_text(json.dumps(result))


def test_command_reads_saved_scores(tmp_path, capsys):
    base, refined, target = edited()
    png, names, records = tmp_path / "data" / "png", ("SPIDER_001", "SPIDER_002"), []
    for folder in ("image", "label"):
        (png / "valid" / folder).mkdir(parents=True)
        (png.parent / "mha" / "valid" / folder).mkdir(parents=True)
    for case in names:
        for folder in ("image", "label"):
            image = sitk.GetImageFromArray(target.astype(np.uint8))
            image.SetSpacing(SPACING[::-1])
            sitk.WriteImage(image, str(png.parent / "mha" / "valid" / folder / f"{case}.mha"))
            for k in range(3):                    # no class 3: the PNG rows are stored upside down
                Image.fromarray(target[::-1, :, k].astype(np.uint8)).save(png / "valid" / folder / f"{case}_{k}_3.png")
        records.append({"case": case, "split": "valid", "metadata_fields_requiring_correction": [],
                        "verified_geometry": {"size_xyz": list(image.GetSize()), "spacing_xyz_mm": list(image.GetSpacing()),
                                              "origin_xyz": list(image.GetOrigin()), "direction": list(image.GetDirection())}})
    manifest = tmp_path / "geometry.json"
    manifest.write_text(json.dumps({"records": records}))
    for seed in ("42", "43"):
        study = tmp_path / f"study{seed}"
        (study / "pct10/K0").mkdir(parents=True)
        (study / "pct10/K0/config.json").write_text(json.dumps({"root_path": str(png), "image_size": 64}))
        scores = study / "evaluation/best_valid_offset_linear/pct10"
        write_arm(scores / "K0", dict.fromkeys(names, base), target, seed)
        write_arm(scores / "K0+edge-cc", dict.fromkeys(names, refined), target, seed)
    command = ["--budget", "10", "--arm", "K0", "--checkpoint", "best", "--geometry-manifest", str(manifest),
               "--output-dir", str(tmp_path / "out"), "--study", f"42={tmp_path / 'study42'}",
               "--study", f"43={tmp_path / 'study43'}"]
    before = {p: p.read_bytes() for p in tmp_path.glob("study*/**/*") if p.is_file()}
    il.main([*command, "--refined", "K0+edge-cc"])
    saved = json.loads((tmp_path / "out/ledger.json").read_text())
    summary = saved["summary"]
    # Image size = native size: the ceiling is exact, so own points are the arm's points.
    assert summary["dice"]["refined"][0] == pytest.approx(bs.main_dice(refined, target))
    assert summary["headroom"]["perfect"]["mean"] > summary["headroom"]["relation"]["mean"] > 0
    direct, _ = il.ledger({"arm": base}, target, 2, SPACING)
    assert np.allclose(summary["place"], direct["arm"]["place"])
    assert summary["gap_rule"]["base"]["mean"] == pytest.approx(
        bs.main_dice(il.open_gap(base, 2), target) - bs.main_dice(base, target))
    assert summary["touch"]["ceiling"] == 0 and summary["touch"]["base"][0] > 0
    assert set(summary["decision"]) == {"strip", "selection", "relation"}
    text = (tmp_path / "out/report.md").read_text()
    assert "结论" in text
    header, rule = text.split("必须胜过它。")[1].split("\n\n")[2].splitlines()[:2]
    assert header.count("|") == rule.count("|") == 6
    il.main(command)
    assert "检查 2 未运行" in capsys.readouterr().out
    assert before == {p: p.read_bytes() for p in tmp_path.glob("study*/**/*") if p.is_file()}   # read-only
    result = tmp_path / "study43/evaluation/best_valid_offset_linear/pct10/K0+edge-cc/results.json"
    result.write_text(result.read_text().replace('"abc"', '"other"'))
    with pytest.raises(ValueError, match="not made from the scored checkpoint"):
        il.main([*command, "--refined", "K0+edge-cc"])

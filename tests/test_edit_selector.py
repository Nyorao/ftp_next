"""tools/edit_selector.py: features, leave-one-case-out selectors, the pre-set rule, and the whole command."""
import json
from pathlib import Path
import shutil
import sys
from unittest import mock

import numpy as np
from PIL import Image
import pytest
import SimpleITK as sitk
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools"), str(ROOT / "tests")]

import boundary_sources as bs  # noqa: E402
import edge_refiner as er  # noqa: E402
import edit_selector as es  # noqa: E402

FAST = {**es.SETTINGS, "steps": 250, "batch": 512, "networks": 2}


def phantom(side=64):
    target = np.zeros((side, side), dtype=np.int64)
    target[8:27, 10:30] = 2
    target[29:34, 10:30] = 12     # L4/L5 disc, below L4 (class 2) and above L5 (class 1)
    target[36:54, 10:30] = 1
    target[8:54, 34:40] = 10
    return target


def soft(labels):
    return np.stack([es.ndi.gaussian_filter((es.FAMILY[labels] == t).astype(float), 1) for t in range(4)])


def features(base, refined, image=None, posterior=(0.0, 1.0)):
    maps = soft(base)
    logits = np.log(np.maximum(soft(refined), 1e-4))
    image = np.random.default_rng(0).normal(size=base.shape) if image is None else image
    return es.slice_features(base, refined, maps, logits, image, (1.0, 1.0), posterior, 0.0)


def test_two_sided_features_describe_the_other_structure():
    base = phantom()
    refined = base.copy()
    refined[28, 15] = 12          # disc grows into the upper strip: touches nothing yet, L4 is 2 mm away
    refined[31, 9] = 12           # front edge: nothing across the edge
    rows, cols, blocks = features(base, refined)
    assert list(zip(rows, cols)) == [(28, 15), (31, 9)]
    upper, front = blocks["two"]
    # columns: 0 nearest other, 1-3 per tissue, 4 distance, 5 strip width, 6 facing, 7-9 which, 13 neighbours, 15 touches
    assert upper[0] == upper[1] == upper[4] == pytest.approx(2) and upper[5] == pytest.approx(3)
    assert upper[6] == pytest.approx(1, abs=0.05) and front[6] < 0.2
    assert upper[7:10].tolist() == [1, 0, 0] and upper[13] == 1
    assert upper[15] == 0 and upper[3] == es.FAR_MM
    refined[27, 15] = 12
    _, _, blocks = features(base, refined)
    assert blocks["two"][0][15] == 1
    # posterior axis: the front edge looks away from the canal
    assert blocks["one"][-1][3] < -0.9
    assert all(np.isfinite(b).all() for b in blocks.values())


def test_features_survive_missing_neighbours_and_canal():
    base = np.zeros((40, 40), dtype=np.int64)
    base[10:20, 10:20] = 3
    refined = base.copy()
    refined[10, 10:20] = 0
    rows, _, blocks = features(base, refined, posterior=None)
    assert len(rows) == 10 and (blocks["two"][:, 0] == es.FAR_MM).all() and not blocks["two"][:, 4:].any()
    assert all(np.isfinite(b).all() for b in blocks.values())
    assert len(features(base, base)[0]) == 0


def test_anatomical_neighbours():
    disc, vertebra = np.array([11, 11, 12, 12, 12, 19, 13]), np.array([1, 2, 1, 2, 3, 9, 10])
    expected = [True, False, True, True, False, True, False]
    assert es.adjacent_levels(disc, vertebra).tolist() == expected
    assert es.adjacent_levels(vertebra, disc).tolist() == expected


def test_shuffle_keeps_groups_and_moves_rows():
    groups = np.repeat([0, 1, 2], 50)
    block = np.column_stack([groups, np.arange(150)])
    out = es.shuffle_rows(block, groups, np.random.default_rng(0))
    assert (out[:, 0] == groups).all() and sorted(out[:, 1]) == list(range(150)) and (out[:, 1] != block[:, 1]).mean() > 0.9


def planted(use_relation, cases=6, edits=500):
    """Edits whose value depends on a confidence feature and, optionally, on a relation feature."""
    rng = np.random.default_rng(0)
    n = cases * edits
    c, one, two = rng.normal(size=(n, 5)), rng.normal(size=(n, 3)), rng.normal(size=(n, 3))
    direction = np.eye(16)[rng.integers(0, 2, n)]
    signal = c[:, 0] + (2 * two[:, 1] if use_relation else 0) + 0.3 * rng.normal(size=n)
    gain = np.sign(signal) * rng.uniform(0.5, 1.5, n)
    return ({"confidence": np.hstack([c, direction]), "one": one, "two": two}, gain,
            np.repeat([f"case{i}" for i in range(cases)], edits))


@pytest.mark.parametrize("use_relation", [True, False])
def test_selectors_find_a_planted_relation_and_invent_none(use_relation):
    blocks, gain, case = planted(use_relation)
    scores = es.select_all(blocks, gain, case, settings=FAST)
    value = {name: gain[s > 0].sum() / gain[gain > 0].sum() for name, s in scores.items()}
    assert value["confidence"] > 0.2
    if use_relation:
        assert value["two_sides"] > 0.8 and value["two_sides"] - max(value["confidence"], value["shuffled"]) > 0.25
    else:
        assert abs(value["two_sides"] - value["confidence"]) < 0.08


def test_left_out_case_does_not_teach_its_own_networks():
    blocks, gain, case = planted(False, cases=3)
    first = es.leave_one_out(blocks["confidence"], gain, case, settings=FAST)
    again = es.leave_one_out(blocks["confidence"], gain, case, settings=FAST)
    assert np.array_equal(first, again)
    altered = gain.copy()
    own = case == "case1"
    altered[own] = -altered[own]          # same stakes, opposite answers in the left-out case
    changed = es.leave_one_out(blocks["confidence"], altered, case, settings=FAST)
    assert np.allclose(changed[own], first[own], atol=1e-5) and not np.allclose(changed[~own], first[~own], atol=1e-2)


def test_edit_gain_matches_the_dice_change_of_a_single_voxel():
    target = np.repeat(phantom()[:, :, None], 3, axis=2)
    base = target.copy()
    base[28, 10:30] = 12
    refined = base.copy()
    refined[28, 15, 1], refined[40, 15, 1] = 0, 0          # one right, one wrong
    moved = tuple(np.array(np.nonzero(base != refined)))
    gain = es.edit_gain(base, refined, target, moved)
    for i, (sign) in enumerate((1, -1)):
        single = base.copy()
        single[tuple(m[i] for m in moved)] = 0
        change = bs.main_dice(single, target) - bs.main_dice(base, target)
        assert np.sign(gain[i]) == np.sign(change) == sign and abs(gain[i]) / abs(change) < 3


def test_rule():
    assert es.decide(0.4, (0.1, 0.7), [0.5, 0.4, 0.3], 0.0, (0.1, 0.5)) == "go"
    assert es.decide(0.4, (0.1, 0.7), [0.5, 0.4, 0.3], 0.0, (-0.1, 0.5)) == "control"
    for change in ({"gain": 0.2}, {"gain_ci": (-0.1, 0.7)}, {"by_seed": [0.9, 0.4, -0.1]}, {"hd95_change": 0.2}):
        values = {"gain": 0.4, "gain_ci": (0.1, 0.7), "by_seed": [0.5, 0.4, 0.3], "hd95_change": 0.0,
                  "control_ci": (0.1, 0.5), **change}
        assert es.decide(**values) == "stop"
    assert es.CRITERIA == {"dice_gain_min": 0.3, "hd95_increase_max": 0.05}


def test_command_after_score_and_edge_refiner(tmp_path, monkeypatch, spider_data, two_cpu_threads):
    """Real score.py and edge_refiner.py outputs of a tiny run; only the network scores are replaced."""
    import test_smoke as ts
    from dataclasses import replace
    from levelkey.cli import score
    from levelkey.config import load_config
    from levelkey.training.engine import run_experiment
    monkeypatch.chdir(tmp_path)
    mha = spider_data.parent / "mha" / "valid"
    for folder in ("image", "label"):
        shutil.copy(mha / folder / "SPIDER_003.mha", mha / folder / "SPIDER_005.mha")
        for k in range(2):
            shutil.copy(spider_data / "valid" / folder / f"SPIDER_003_{k}_2.png",
                        spider_data / "valid" / folder / f"SPIDER_005_{k}_2.png")
    records = []
    for case in ("SPIDER_003", "SPIDER_005"):
        image = sitk.ReadImage(str(mha / "label" / f"{case}.mha"))
        records.append({"case": case, "split": "valid", "metadata_fields_requiring_correction": [],
                        "verified_geometry": {"size_xyz": list(image.GetSize()), "spacing_xyz_mm": list(image.GetSpacing()),
                                              "origin_xyz": list(image.GetOrigin()), "direction": list(image.GetDirection())}})
    manifest = tmp_path / "geometry.json"
    manifest.write_text(json.dumps({"records": records}))
    study = tmp_path / "study"
    (study / "pct10").mkdir(parents=True)

    def outputs(model, dataset, indices, record, device, network, batch_size):
        """Blurred labels moved by one pixel, as logits on the 32 x 32 network grid."""
        for name in record["slice_names"]:
            with Image.open(dataset.root / "label" / name) as stored:
                label = torch.from_numpy(np.array(stored).astype(np.int64)).T
            maps = torch.nn.functional.one_hot(label.roll(1, 0), 20).permute(2, 0, 1).float()[None]
            small = torch.nn.functional.interpolate(maps, size=(32, 32), mode="bilinear", align_corners=False)[0]
            yield torch.log(small.clamp_min(1e-3)), tuple(label.shape), True
    with mock.patch("levelkey.data.case_context.verify_dataset_geometry", side_effect=ts.fake_geometry), \
            mock.patch("levelkey.cli.score._network_outputs", side_effect=outputs):
        cfg = ts.prepare_assets(ts.shrink(load_config(ROOT / "configs/reference_joint/seed42/JOINT-pos-TA.yaml"),
                                          spider_data, study / "pct10/K0"), study / "pct10")
        run_experiment(replace(cfg, reference_sampling="fixed").validate(), "cpu")
        (study / "pct10/K0/valid_step_2.json").unlink()     # holds the counts of the real scores
        score.main(["--output-dir", str(study), "--device", "cpu", "--geometry-manifest", str(manifest),
                    "--runs", "pct10/K0"])
        torch.manual_seed(0)
        refiner = er.EdgeRefiner(1, 8)
        torch.nn.init.normal_(refiner.head.weight, std=2.0)
        (study / "pct10/refiners/edge").mkdir(parents=True)
        torch.save({"format": "edge_refiner_v1", "state_dict": refiner.state_dict(), "image_channels": 1,
                    "neighbours": False, "settings": {**er.SETTINGS, "width": 8}, "steps": 0, "batch": 1, "lr": 0.0,
                    "seed": 0, "arm": "K0", "run": str(study / "pct10/K0"), "labelled_cases": [],
                    "labelled_slices_used": 0, "image_size": 32}, study / "pct10/refiners/edge/refiner.pt")
        shared = ["--study", str(study), "--budget", "10", "--arm", "K0", "--geometry-manifest", str(manifest)]
        er.main(["evaluate", *shared, "--refiners", "edge", "--device", "cpu"])
        before = {p: p.read_bytes() for p in study.rglob("*") if p.is_file()}
        command = ["--study", f"42={study}", *shared[2:], "--refiner", "edge", "--checkpoint", "last",
                   "--device", "cpu", "--output-dir", str(tmp_path / "out")]
        monkeypatch.setattr(es, "SETTINGS", FAST)
        monkeypatch.setattr(es.select_all, "__defaults__", ("cpu", FAST))
        es.main(command)
        first = json.loads((tmp_path / "out/selector.json").read_text())
        with mock.patch("levelkey.training.engine.load_model", side_effect=AssertionError("extracted twice")):
            es.main(command)
    assert before == {p: p.read_bytes() for p in study.rglob("*") if p.is_file()}     # read-only
    assert json.loads((tmp_path / "out/selector.json").read_text()) == first
    row = first["results"]["42"]["SPIDER_003"]
    assert row["perfect"]["dice"] > row["refined"]["dice"] != row["base"]["dice"]
    # Both cases are copies, so the other case teaches the right answers.
    assert row["base"]["dice"] < row["confidence"]["dice"] <= row["perfect"]["dice"] + 1e-9
    text = (tmp_path / "out/report.md").read_text()
    assert "## 结论" in text and "有 0 个像素与保存的预测不一致" in text
    (study / "pct10/refiners/edge/refiner.pt").write_bytes(b"other")
    with pytest.raises(ValueError, match="another refiner"):
        es.main(command)

"""tools/level_consistency.py: slice agreement of the level numbers and the effect of a level list."""
import csv
from dataclasses import replace
import json
from unittest import mock

import numpy as np
import pytest
import SimpleITK as sitk
import torch

from tools import level_consistency as lc
from tools import level_filter, level_grades, level_grades_robust, level_grades_why
from tools import level_order
from tools import level_pseudo


def column(slices=4):
    """[SI, AP, slice]: vertebrae 1 and 2 with disc 11 below 1 and disc 12 between them."""
    target = np.zeros((60, 20, slices), dtype=np.uint8)
    target[2:20, 3:13], target[22:26, 3:13] = 2, 12
    target[28:46, 3:13], target[48:52, 3:13] = 1, 11
    return target


def test_perfect_and_one_renumbered_slice():
    target = column()
    row = lc.case_consistency(target, target, 2)
    assert row["different"] == row["same_wrong"] == row["mixed"] == row["disagreement"] == 0
    assert row["structures"] == 4
    prediction = target.copy()
    prediction[..., 1][target[..., 1] == 2] = 3          # one inner slice: two of three pairs differ
    row = lc.case_consistency(prediction, target, 2)
    pixels = {c: int((target[..., 0] == c).sum()) for c in (1, 2, 11, 12)}
    assert row["different"] == pytest.approx(100 * 2 * pixels[2] / (3 * sum(pixels.values())))
    assert row["disagreement"] == pytest.approx(row["different"])
    assert row["same_wrong"] == 0 and row["mixed_structures"] == [2] and row["wrong_structures"] == []


def test_consistent_mistake_is_not_reported_as_agreement_with_the_truth():
    target = column()
    prediction = np.where(target == 2, 3, target)
    row = lc.case_consistency(prediction, target, 2)
    assert row["different"] == 0 and row["same_wrong"] > 0
    assert row["mixed_structures"] == [] and row["wrong_structures"] == [2]


def test_tissue_errors_and_axis_do_not_count_as_numbering():
    target = column()
    prediction = target.copy()
    prediction[..., 2][target[..., 2] == 1] = 0
    prediction[..., 0][target[..., 0] == 12] = 1
    row = lc.case_consistency(prediction, target, 2)
    assert row["different"] == row["same_wrong"] == 0
    moved = lc.case_consistency(np.moveaxis(prediction, 2, 0), np.moveaxis(target, 2, 0), 0)
    assert moved == row


def test_compare_averages_seeds_and_names_the_leading_case():
    rows = lambda values: {f"c{i}": {"m": v} for i, v in enumerate(values)}
    base = {"43": rows([4, 4, 4, None]), "44": rows([6, 4, 4, 1]), "42": rows([90, 90, 90, 90])}
    other = {"43": rows([0, 3, 4, 1]), "44": rows([0, 3, 4, 1])}
    out = lc.compare(base, other, "m")
    assert out["seeds"] == ["43", "44"] and out["cases"] == 3
    assert out["delta"] == pytest.approx(-2) and out["leading_case"] == "c0"
    assert out["without_leading"] == pytest.approx(-.5) and (out["lower"], out["higher"]) == (2, 0)
    assert out["per_seed"] == {"43": pytest.approx(-5 / 3), "44": pytest.approx(-7 / 3)}
    good = dict(delta=-1, ci=[-2, -.1], per_seed={"43": -1, "44": -1}, without_leading=-.5)
    assert lc.consistency_verdict(good, {"delta": 0})[0]
    for change in (dict(ci=[-2, .1]), dict(per_seed={"43": -1, "44": 1}), dict(without_leading=.1)):
        assert not lc.consistency_verdict({**good, **change}, {"delta": 0})[0]
    assert not lc.consistency_verdict(good, {"delta": .1})[0]


def test_allowed_classes_keep_one_vertebra_above_the_top_disc():
    allowed = lc.allowed_classes([1, 2, 3])
    assert np.flatnonzero(allowed).tolist() == [0, 1, 2, 3, 4, 10, 11, 12, 13]
    assert np.flatnonzero(lc.allowed_classes([])).tolist() == [0, 10]
    assert np.flatnonzero(lc.allowed_classes([9])).tolist() == [0, 8, 9, 10, 19]


def test_list_effect_counts_removed_and_wrong_pixels():
    first, second = np.zeros((2, 20, 20), dtype=np.int64)
    first[1, 1], first[0, 14], first[13, 13], first[13, 14], first[14, 0] = 70, 6, 10, 3, 50
    second[14, 14], second[0, 1] = 40, 5
    lists = {"a": [1, 2, 3], "b": [1, 2, 3, 4]}
    out = lc.list_effect({"a": first, "b": second}, lists, shuffles=3)
    own = out["own"]
    assert (own["accepted"], own["wrong"], own["removed"], own["removed_wrong"]) == (134, 14, 9, 9)
    assert own["removed_wrong_percent"] == 100 and own["share_of_wrong_percent"] == pytest.approx(900 / 14)
    # Swapped lists remove the true disc of b instead.
    assert out["shuffled"]["removed_percent"] == pytest.approx(100 * 40 / 134)
    assert out["shuffled"]["removed_wrong_percent"] == 0
    assert not lc.list_verdict(15, 17, {"43": out})[0] and lc.list_verdict(16, 17, {"43": out})[0]


def test_accepted_pseudo_labels_equal_the_training_loss():
    from levelkey.config import ExperimentConfig
    from levelkey.data.tissue_anchor import FAMILY, anchor_keep
    from levelkey.training.losses import masked_pseudo_loss
    cfg = ExperimentConfig(root_path="unused", output_dir="unused")
    torch.manual_seed(0)
    probabilities = (torch.randn(20, 24, 24) * 6).softmax(0)
    tissue = torch.tensor(FAMILY)[probabilities.argmax(0)]
    tissue[:12] = torch.randint(0, 4, (12, 24))
    for anchor in (None, tissue):
        keep = None if anchor is None else anchor_keep(probabilities[None], anchor[None], cfg)[0]
        _, metrics = masked_pseudo_loss(torch.zeros(1, 20, 24, 24), probabilities[None], cfg.confidence,
                                        cfg.background_confidence, cfg.background_weight, keep=keep)
        label, accepted = lc.accepted_pseudo_labels(probabilities, anchor, cfg)
        counts = torch.bincount(label[accepted], minlength=20).tolist()
        assert counts == metrics["selected_pixels_per_class"] and 0 < sum(counts) < 576


def stack(slices=9):
    """[slice, SI, AP] labels of column()."""
    return np.moveaxis(column(slices), 2, 0).astype(np.int64)


def test_distance_counts_find_a_lone_slice_and_miss_a_run_of_equal_mistakes():
    target = stack()
    area = int((target[0] == 2).sum())
    lone = target.copy()
    lone[4][target[4] == 2] = 3
    row = lc.distance_counts(lone, target, 1)                   # slice 4 and its two right neighbours are flagged
    assert (row["wrong"], row["flagged"], row["flagged_wrong"]) == (area, 3 * area, area)
    run = target.copy()
    run[3:6][target[3:6] == 2] = 3
    assert lc.distance_counts(run, target, 1)["flagged_wrong"] == 2 * area      # the middle of the run is missed
    assert lc.distance_counts(run, target, 3)["flagged_wrong"] == 3 * area
    everywhere = np.where(target == 2, 3, target)
    assert lc.distance_counts(everywhere, target, 2)["flagged"] == 0


def test_whole_case_corrects_a_bad_reference_slice_and_segments_must_agree():
    target = stack()
    source = target.copy()
    source[:, 5:50, 14:17] = 10                                 # canal, largest on slice 4: the reference
    source[4, 5:50, 14:18] = 10
    assert lc.reference_slice(source) == 4
    source[4][target[4] == 2] = 3
    main = target.copy()
    main[7][target[7] == 2] = 3
    items = lc.evidence_items(main, source, target)
    assert len(items) == 9 * 4 and [len(g) for g in lc.thirds(source)] == [3, 3, 3]
    row = lc.evidence_summary(items)
    assert row["wrong"] == 1
    assert row["reference"]["correct_when_main_wrong"] == 0 and row["whole"]["correct_when_main_wrong"] == 100
    assert row["segments"]["found"] == row["segments"]["precision"] == 100 and row["segments"]["silent"] == 0
    assert row["label_reference"]["correct"] == row["label_whole"]["correct"] == 100
    source[3:6][target[3:6] == 2] = 3                           # one whole group disagrees: no common answer
    row = lc.evidence_summary(lc.evidence_items(main, source, target))
    assert row["segments"]["silent"] == 25 and row["segments"]["found"] == 0
    assert row["whole"]["correct_when_main_wrong"] == 100


def test_evidence_verdict_needs_every_seed_and_one_common_distance():
    good, bad = {"found": 50, "precision": 70}, {"found": 90, "precision": 69}
    distance = {"43": {k: good if k in (2, 3) else bad for k in lc.STEPS},
                "44": {k: good if k in (3, 4) else bad for k in lc.STEPS}}
    level = lambda correct, fixed: {"correct": correct, "correct_when_main_wrong": fixed}
    seed = lambda gain, segments: {"reference": level(90, 20), "whole": level(90, 20 + gain), "segments": segments}
    out = lc.evidence_verdict(distance, {"43": seed(10, good), "44": seed(30, good)})
    assert out["distance"]["steps"] == [3] and all(v["passed"] for v in out.values())
    distance["44"][3] = bad
    out = lc.evidence_verdict(distance, {"43": seed(9, good), "44": seed(30, bad)})
    assert not any(v["passed"] for v in out.values())


def test_missing_cache_of_a_later_seed_stops_before_any_inference(tmp_path, monkeypatch):
    for seed in (43, 44):
        run, cache = tmp_path / f"s{seed}/pct10/JOINT-pos-TA-K0", tmp_path / f"s{seed}/cache"
        run.mkdir(parents=True)
        run.joinpath("config.json").write_text(json.dumps(
            {"seed": seed, "reference_condition": "joint", "reference_cache": str(cache)}))
        if seed == 43:
            (cache / "train").mkdir(parents=True)
            (cache / "train/manifest.json").write_text("{}")
    monkeypatch.setattr(lc, "pseudo_confusions", lambda *a: pytest.fail("inference started"))
    with pytest.raises(FileNotFoundError, match="s44"):
        lc.main(["list", "--study", f"43={tmp_path / 's43'}", "--study", f"44={tmp_path / 's44'}",
                 "--output-dir", str(tmp_path / "out"), "--device", "cpu"])


def test_both_commands_on_trained_runs(tmp_path, monkeypatch, spider_data, two_cpu_threads):
    from levelkey.cli import score
    from levelkey.config import load_config
    from levelkey.training.engine import run_experiment
    from test_smoke import ROOT, fake_geometry, prepare_assets, shrink
    monkeypatch.chdir(tmp_path)
    study = tmp_path / "study"
    group = study / "pct10"
    group.mkdir(parents=True)
    records = []
    for path in sorted((spider_data.parent / "mha").glob("*/label/*.mha")):
        image = sitk.ReadImage(str(path))
        records.append({"case": path.stem, "split": path.parent.parent.name, "patient_id": int(path.stem[-3:]),
                        "metadata_fields_requiring_correction": [],
                        "verified_geometry": {"size_xyz": list(image.GetSize()), "spacing_xyz_mm": list(image.GetSpacing()),
                                              "origin_xyz": list(image.GetOrigin()), "direction": list(image.GetDirection())}})
    manifest = tmp_path / "geometry.json"
    manifest.write_text(json.dumps({"records": records}))
    gradings = tmp_path / "radiological_gradings.csv"
    with gradings.open("w", newline="") as stream:
        csv.writer(stream).writerows([["Patient", "IVD label", "Pfirrman grade"], [1, 1, 2], [2, 0, 1], [2, 1, 2],
                                      [2, 202, 3], [3, 5, 1]])
    configs = ROOT / "configs/reference_joint/seed42"
    with mock.patch("levelkey.data.case_context.verify_dataset_geometry", side_effect=fake_geometry):
        main = prepare_assets(shrink(load_config(configs / "JOINT-pos-TA.yaml"), spider_data,
                                     group / "JOINT-pos-TA-K0"), group)
        run_experiment(main, "cpu")
        base = shrink(load_config(configs / "A.yaml"), spider_data, group / "MT")
        run_experiment(replace(base, slice_context="none").validate(), "cpu")
        score.main(["--output-dir", str(study), "--device", "cpu", "--geometry-manifest", str(manifest),
                    "--runs", "pct10/MT", "pct10/A", "pct10/JOINT-pos-TA-K0"])
        common = ["--study", f"42={study}", "--output-dir", str(tmp_path / "out")]
        result = lc.main(["slices", *common])
        assert set(result["arms"]) == {"MT", "A", "JOINT-pos-TA-K0"} and not result["verdict"]["supported"]
        assert result["labels"]["SPIDER_003"]["different"] == 0
        result = lc.main(["evidence", *common])
        assert set(result["distance"]) == {"MT", "A", "JOINT-pos-TA-K0"} and result["evidence"]["42"]["items"] >= 0
        result = level_order.main(["--study", f"42={study}", "--output-dir", str(tmp_path / "order")])
        assert set(result["arms"]) == {"MT", "JOINT-pos-TA-K0"} and not result["verdict"]["passed"]
        assert {p.name for p in (tmp_path / "order").iterdir()} == {"order.md", "order.json"}
        texts = ["--gradings", str(gradings), "--geometry-manifest", str(manifest)]
        result = level_pseudo.main(["--study", f"42={study}", "--output-dir", str(tmp_path / "pseudo"), "--device", "cpu", *texts])
        assert set(result["arms"]) == {"MT", "A", "JOINT-pos-TA-K0"} and not result["verdict"]["passed"]
        assert set(result["cases"]["MT"]["42"]) == {"SPIDER_002"}
        assert {p.name for p in (tmp_path / "pseudo").iterdir()} == {"pseudo.md", "pseudo.json", "pseudo_labels"}
        with mock.patch.object(level_pseudo, "pseudo_confusions", side_effect=AssertionError("inference again")):
            again = level_pseudo.main(["--study", f"42={study}", "--output-dir", str(tmp_path / "pseudo"), "--device", "cpu", *texts])
            assert again == result
            with mock.patch.object(level_pseudo, "pool", return_value={"vote": {"broken_percent": 9.0}}), \
                    pytest.raises(RuntimeError, match="bug"):
                level_pseudo.main(["--study", f"42={study}", "--output-dir", str(tmp_path / "stop"), "--device", "cpu", *texts])
        result = level_filter.main(["--study", f"42={study}", "--output-dir", str(tmp_path / "filter"), "--device", "cpu", *texts])
        assert set(result["arms"]) == {"MT", "JOINT-pos-TA-K0"} and not result["verdict"]["passed"] and not result["text"]["passed"]
        assert {p.name for p in (tmp_path / "filter").iterdir()} == {"filter.md", "filter.json", "filter_labels"}
        filtered = result["list"]
        with mock.patch.object(level_pseudo, "pseudo_confusions", side_effect=AssertionError("inference again")):
            result = level_grades.main(["--study", f"42={study}", "--output-dir", str(tmp_path / "pseudo"), "--device", "cpu", *texts])
        assert set(result["arms"]) == {"MT", "JOINT-pos-TA-K0"} and not result["verdict"]["passed"]
        result = level_grades_robust.main(["--study", f"42={study}", "--output-dir", str(tmp_path / "pseudo"), *texts])
        assert set(result["arms"]) == {"MT", "A", "JOINT-pos-TA-K0"} and not result["verdict"]["passed"]
        level_grades_why.main(["--study", f"42={study}", "--output-dir", str(tmp_path / "why"), "--checkpoints", "last",
                               "--labels", f"last={tmp_path / 'pseudo'}", *texts])
        assert (tmp_path / "why/grades_why.md").is_file()
        assert "Modic" in result["missing_columns"] and (tmp_path / "pseudo/grades.md").is_file()
        result = lc.main(["list", *common, "--device", "cpu", "--arms", "MT", "--gradings", str(gradings),
                          "--geometry-manifest", str(manifest)])
    assert result["lists"] == {"SPIDER_001": [1], "SPIDER_002": [1, 2]}
    assert set(result["confusions"]) == {"JOINT-pos-TA-K0:42", "MT:42"}
    assert all(filtered[arm]["42"]["own"] == result["effects"][arm]["42"]["own"] for arm in filtered)       # one rule, two scripts
    # Thresholds are 0 here, so MT accepts every pixel; each row sum is the hidden label on the 32 grid.
    confusion = np.array(result["confusions"]["MT:42"]["SPIDER_002"])
    assert confusion.sum() == 4 * 32 * 32 and set(np.flatnonzero(confusion.sum(1))) == {0, 1, 3}
    assert np.array(result["confusions"]["JOINT-pos-TA-K0:42"]["SPIDER_002"]).sum() <= confusion.sum()
    assert {f"{n}.{e}" for n in ("slices", "evidence", "list") for e in ("md", "json")} == {p.name for p in (tmp_path / "out").iterdir()}
    volume = study / "evaluation/last_valid_offset_linear/pct10/MT/predictions/SPIDER_003.mha"
    image = sitk.ReadImage(str(volume))
    changed = sitk.GetArrayFromImage(image)
    changed[:4] = 7
    sitk.WriteImage(sitk.GetImageFromArray(changed), str(volume))
    with pytest.raises(ValueError, match="not the scored one"):
        lc.main(["slices", *common])

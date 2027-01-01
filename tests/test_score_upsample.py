"""Network grid -> native grid: offset_linear (V7 of tools/evaluate_upsampling.py) is the protocol of
training validation, scripts/score.py and the predictor; nearest stays available for old runs."""
from dataclasses import replace
import json
import sys
from pathlib import Path
from unittest import mock

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tests"))

from levelkey.evaluation.scoring import OffsetLinear, offset_linear_matrix  # noqa: E402


@pytest.mark.parametrize("native, small", [(384, 224), (448, 224), (293, 224), (610, 224), (384, 384), (40, 32)])
def test_offset_linear_matrix_matches_the_ceiling_tool(native, small):
    import resolution_ceiling
    assert np.array_equal(offset_linear_matrix(native, small), resolution_ceiling.offset_linear_matrix(native, small))


def test_ceiling_path_matches_resolution_ceiling_v7():
    import resolution_ceiling
    from torch.nn import functional as F
    rng = np.random.default_rng(0)
    label = np.zeros((293, 384), dtype=np.uint8)
    for k in range(12):
        r, c = rng.integers(0, 260), rng.integers(0, 350)
        label[r:r + rng.integers(4, 30), c:c + rng.integers(4, 30)] = rng.integers(1, 20)
    small = F.interpolate(torch.as_tensor(label)[None, None].float(), size=224, mode="nearest")[0, 0]
    ours = OffsetLinear().labels(small.numpy().astype(np.int64), label.shape)
    theirs = resolution_ceiling.convert(label, 224, resolution_ceiling.Mats())["V7_offset_logit"]
    assert np.array_equal(ours, theirs)


def test_score_offset_linear_equals_evaluate_upsampling_v7(tmp_path, monkeypatch, spider_data, two_cpu_threads):
    import SimpleITK as sitk
    import test_smoke as ts
    import evaluate_upsampling as eu
    import error_decomposition as ed
    from levelkey.cli import score
    from levelkey.config import load_config
    from levelkey.training.engine import run_experiment
    monkeypatch.chdir(tmp_path)
    budget = tmp_path / "study" / "pct10"
    budget.mkdir(parents=True)
    with mock.patch("levelkey.data.case_context.verify_dataset_geometry", side_effect=ts.fake_geometry):
        cfg = ts.prepare_assets(ts.shrink(load_config(ROOT / "configs/reference_joint/seed42/JOINT-pos-TA.yaml"),
                                          spider_data, budget / "JOINT-pos-TA"), budget)
        run_experiment(cfg, "cpu")
        a = ts.shrink(load_config(ROOT / "configs/reference_joint/seed42/A.yaml"), spider_data, budget / "MT")
        run_experiment(replace(a, slice_context="none").validate(), "cpu")
        image = sitk.ReadImage(str(spider_data.parent / "mha/valid/label/SPIDER_003.mha"))
        manifest = tmp_path / "geometry.json"
        manifest.write_text(json.dumps({"records": [{
            "case": "SPIDER_003", "split": "valid", "metadata_fields_requiring_correction": [],
            "verified_geometry": {"size_xyz": list(image.GetSize()), "spacing_xyz_mm": list(image.GetSpacing()),
                                  "origin_xyz": list(image.GetOrigin()), "direction": list(image.GetDirection())}}]}))
        common = ["--output-dir", str(tmp_path / "study"), "--device", "cpu", "--geometry-manifest", str(manifest)]
        score.main(common + ["--upsample", "nearest"])
        score.main(common)                                   # default: offset_linear
        v7 = eu.evaluate_run(budget / "JOINT-pos-TA/last.pt", None, None, torch.device("cpu"), False)
        ed.main(["--study", str(tmp_path / "study"), "--budget", "10", "--upsample", "offset_linear",
                 "--geometry-manifest", str(manifest)])
        import boundary_bias
        boundary_bias.main(["--study", str(tmp_path / "study"), "--budget", "10", "--arms", "MT", "JOINT-pos-TA",
                            "--device", "cpu", "--geometry-manifest", str(manifest)])
        import boundary_sources
        boundary_sources.main(["--study", str(tmp_path / "study"), "--budget", "10",
                               "--geometry-manifest", str(manifest)])
        # Edge refiner: needs the labelled train cases in the manifest.
        import edge_refiner
        records = json.loads(manifest.read_text())["records"]
        for case in ("SPIDER_001", "SPIDER_002"):
            train = sitk.ReadImage(str(spider_data.parent / f"mha/train/label/{case}.mha"))
            records.append({"case": case, "split": "train", "metadata_fields_requiring_correction": [],
                            "verified_geometry": {"size_xyz": list(train.GetSize()),
                                                  "spacing_xyz_mm": list(train.GetSpacing()),
                                                  "origin_xyz": list(train.GetOrigin()),
                                                  "direction": list(train.GetDirection())}})
        manifest.write_text(json.dumps({"records": records}))
        refine = ["--study", str(tmp_path / "study"), "--budget", "10", "--arm", "JOINT-pos-TA", "--device", "cpu",
                  "--geometry-manifest", str(manifest)]
        edge_refiner.main(["train", *refine, "--name", "zero", "--steps", "0"])
        edge_refiner.main(["train", *refine, "--name", "nb", "--neighbours", "--steps", "2", "--batch", "2",
                           "--patch", "32", "--margin", "8", "--workers", "0", "--log-every", "1"])
        edge_refiner.main(["evaluate", *refine, "--refiners", "zero", "nb", "--level-rules", "nearest", "component",
                           "--ceiling"])
        boundary_sources.main(["--study", str(tmp_path / "study"), "--budget", "10", "--arms", "MT", "JOINT-pos-TA",
                               "JOINT-pos-TA+nb", "--geometry-manifest", str(manifest)])
        ed.main(["--study", str(tmp_path / "study"), "--budget", "10", "--upsample", "offset_linear",
                 "--arms", "JOINT-pos-TA+zero", "JOINT-pos-TA", "--geometry-manifest", str(manifest)])
        score.main(common + ["--upsample", "offset_linear"])   # tables pick up the refined arms
    evaluation = tmp_path / "study" / "evaluation"
    nearest = json.loads((evaluation / "last_valid/pct10/JOINT-pos-TA/results.json").read_text())
    linear = json.loads((evaluation / "last_valid_offset_linear/pct10/JOINT-pos-TA/results.json").read_text())
    assert nearest["upsample"] == "nearest" and linear["upsample"] == "offset_linear"
    # Training validation now runs offset_linear; both scorings were checked against that log.
    for result in (nearest, linear):
        assert result["counts_match_training_validation"] is True
        assert result["training_validation_upsample"] == "offset_linear"
    log = json.loads((budget / "JOINT-pos-TA" / f"valid_step_{linear['step']}.json").read_text())["teacher1"]
    assert log["upsample"] == "offset_linear"
    counts = ("class_id", "gt_voxels", "pred_voxels", "intersection_voxels")
    for case, logged in zip(linear["cases"], log["cases"], strict=True):
        assert case["case"] == logged["case"]
        assert [[row[k] for k in counts] for row in case["classes"]] == \
               [[row[k] for k in counts] for row in logged["classes"]]
    assert log["overall"]["dice"] == pytest.approx(linear["overall"]["dice"])
    assert 100 * nearest["overall"]["dice"] == pytest.approx(v7["variants"]["V1_floor_nearest"]["dice"])
    assert 100 * linear["overall"]["dice"] == pytest.approx(v7["variants"]["V7_offset_logit"]["dice"])
    for arm in ("MT", "JOINT-pos-TA"):
        assert (evaluation / f"last_valid_offset_linear/pct10/{arm}/predictions/SPIDER_003.mha").is_file()
    ceiling = json.loads((evaluation / "last_valid_offset_linear/ceiling_32/results.json").read_text())
    assert ceiling["upsample"] == "offset_linear"
    assert (evaluation / "last_valid_offset_linear/pct10/error_decomposition.md").is_file()
    sweep = json.loads((evaluation / "last_valid_offset_linear/pct10/boundary_bias.json").read_text())
    ta = sweep["arms"]["JOINT-pos-TA"]
    assert ta["checked_against_score"] is True
    assert ta["per_case"]["SPIDER_003"]["1.0"]["dice"] == pytest.approx(100 * linear["per_case"][0]["dice"])
    ratios = [ta["per_case"]["SPIDER_003"][str(w)]["fg_ratio"] for w in sweep["scales"]]
    assert ratios == sorted(ratios, reverse=True)  # a larger background scale never grows foreground
    assert len(ta["loo"]["chosen"]) == 1
    coverage = ta["coverage_summary"]
    assert set(coverage) == {str(m) for m in boundary_bias.MARGINS}
    assert all(row["oracle_dice"] >= ta["per_case"]["SPIDER_003"]["1.0"]["dice"] - 1e-9 for row in coverage.values())
    sources = json.loads((evaluation / "last_valid_offset_linear/pct10/boundary_sources.json").read_text())
    assert {"ceiling", "MT", "JOINT-pos-TA"} <= set(sources["per_case"])
    case = sources["per_case"]["JOINT-pos-TA"]["SPIDER_003"]
    assert case["dice"] == pytest.approx(100 * linear["per_case"][0]["dice"])
    assert sum(case["categories"]) == pytest.approx(100 - case["dice"])
    steps = [r["step"] for r in sources["creep"]["JOINT-pos-TA"] if r["network"] == "teacher1"]
    assert steps and steps == sorted(steps)
    assert sources["creep"]["JOINT-pos-TA+nb"] == []
    refined = json.loads((evaluation / "last_valid_offset_linear/pct10/edge_refiner_JOINT-pos-TA.json").read_text())
    assert refined["checked_against_score"] is True
    assert refined["refiners"]["zero"]["changed_voxels"] == 0          # zero head = the arm, exactly
    assert refined["refiners"]["zero"]["delta"] == 0.0
    assert refined["refiners"]["zero-cc"]["changed_voxels"] == 0
    assert refined["refiners"]["zero"]["removed_components"]["count"] == 0
    assert refined["ceiling"]["checked_against_score"] is True
    upper = json.loads((evaluation / "last_valid_offset_linear/ceiling_32/results.json").read_text())
    assert refined["ceiling"]["case_dice"]["SPIDER_003"] == pytest.approx(100 * upper["per_case"][0]["dice"])
    assert refined["refiners"]["zero-cc"]["ceiling"]["delta"] == 0.0     # zero head on the ceiling = ceiling
    assert "ceiling" in refined["refiners"]["nb-cc"]
    assert not (evaluation / "last_valid_offset_linear/pct10/ceiling_32+zero").exists()
    assert refined["refiners"]["zero"]["new_components"]["count"] == 0
    assert refined["refiners"]["nb-cc"]["level_rule"] == "component"
    assert sum(refined["refiners"]["nb"]["moves"].values()) == refined["refiners"]["nb"]["changed_voxels"]
    cc = json.loads((evaluation / "last_valid_offset_linear/pct10/JOINT-pos-TA+nb-cc/results.json").read_text())
    assert cc["level_rule"] == "component" and cc["refiner_name"] == "nb"
    zero = json.loads((evaluation / "last_valid_offset_linear/pct10/JOINT-pos-TA+zero/results.json").read_text())
    assert [c["classes"] for c in zero["cases"]] == [c["classes"] for c in linear["cases"]]
    assert refined["refiners"]["nb"]["neighbours"] is True
    assert set(sources["per_case"]) >= {"JOINT-pos-TA+nb"}
    log = (tmp_path / "study/pct10/refiners/nb/train_log.jsonl").read_text().splitlines()
    assert [json.loads(line)["step"] for line in log] == [1, 2]
    overall = (evaluation / "last_valid_offset_linear/overall.csv").read_text()
    assert "JOINT-pos-TA+nb" in overall and "JOINT-pos-TA+zero" in overall

    # Runs trained before 2026-12-11: no "upsample" key in the log, nearest counts. Both scorings
    # still check against it; a log that claims nearest but holds other counts is refused.
    import shutil
    mt = {method: json.loads((evaluation / f"{folder}/pct10/MT/results.json").read_text())
          for method, folder in (("nearest", "last_valid"), ("offset_linear", "last_valid_offset_linear"))}
    network, log_path = mt["nearest"]["network"], budget / "MT" / f"valid_step_{mt['nearest']['step']}.json"
    legacy = json.loads(log_path.read_text())
    for block in legacy.values():
        del block["upsample"]

    def write_legacy(method):
        for logged, case in zip(legacy[network]["cases"], mt[method]["cases"], strict=True):
            logged["classes"] = [{k: row[k] for k in counts} for row in case["classes"]]
        log_path.write_text(json.dumps(legacy))
        for folder in ("last_valid", "last_valid_offset_linear"):
            shutil.rmtree(evaluation / f"{folder}/pct10/MT", ignore_errors=True)

    write_legacy("nearest")
    with mock.patch("levelkey.data.case_context.verify_dataset_geometry", side_effect=ts.fake_geometry):
        score.main(common + ["--runs", "pct10/MT"])
        score.main(common + ["--runs", "pct10/MT", "--upsample", "nearest"])
        for folder in ("last_valid", "last_valid_offset_linear"):
            rescored = json.loads((evaluation / f"{folder}/pct10/MT/results.json").read_text())
            assert rescored["counts_match_training_validation"] is True
            assert rescored["training_validation_upsample"] == "nearest"
        assert [c["classes"] for c in mt["nearest"]["cases"]] != [c["classes"] for c in mt["offset_linear"]["cases"]]
        write_legacy("offset_linear")
        with pytest.raises(ValueError, match="not the training prediction"):
            score.main(common + ["--runs", "pct10/MT"])


def test_slice_labels_methods():
    from torch.nn import functional as F
    from levelkey.evaluation.upsample import slice_labels
    torch.manual_seed(0)
    logits = torch.randn(20, 32, 24)
    shape = (77, 61)
    linear = OffsetLinear()
    nearest = slice_labels(logits, shape, "nearest", True, linear)
    expected = F.interpolate(logits.argmax(0).float()[None, None], size=shape, mode="nearest")[0, 0]
    assert nearest.dtype == np.uint8 and np.array_equal(nearest, expected.numpy().astype(np.uint8))
    # Logits are softmaxed first; probabilities are used as given. Same labels either way.
    from_logits = slice_labels(logits, shape, "offset_linear", True, linear)
    from_probabilities = slice_labels(logits.softmax(0), shape, "offset_linear", False, linear)
    assert np.array_equal(from_logits, from_probabilities)
    assert np.array_equal(from_logits, linear(logits.softmax(0), shape).numpy().astype(np.uint8))
    with pytest.raises(ValueError):
        slice_labels(logits, shape, "bilinear", True, linear)


def test_predictor_uses_offset_linear_by_default():
    from levelkey.data.geometry import canonicalize, restore_native, sagittal_plan
    from levelkey.inference.predictor import predict_volume, prepare_slice

    class Toy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            torch.manual_seed(1)
            self.conv = torch.nn.Conv2d(1, 20, 5, padding=2)

        def forward(self, images):
            return self.conv(images).softmax(1)

    model = Toy().eval()
    rng = np.random.default_rng(0)
    array = rng.normal(size=(3, 50, 41)).astype(np.float32)          # zyx
    plan = sagittal_plan({"size_xyz": [41, 50, 3], "spacing_xyz_mm": [0.7, 0.7, 4.0],
                          "direction": [0, 0, 1, 1, 0, 0, 0, 1, 0], "origin_xyz": [0, 0, 0]})
    canonical = canonicalize(array, plan)
    linear, expected = OffsetLinear(), []
    with torch.inference_mode():
        for value in canonical:
            probabilities = model(prepare_slice(value, 32)[None])[0]
            expected.append(linear(probabilities, canonical.shape[1:]).numpy().astype(np.uint8))
    expected = restore_native(np.stack(expected), plan)
    assert np.array_equal(predict_volume(model, array, plan, 32, "cpu", batch_size=2), expected)
    nearest = predict_volume(model, array, plan, 32, "cpu", batch_size=2, upsample="nearest")
    assert nearest.shape == expected.shape and not np.array_equal(nearest, expected)


def test_leave_one_out_never_uses_the_scored_case():
    import boundary_bias
    scales = [0.5, 1.0, 2.0]
    # Case c0 alone prefers w=0.5 strongly; the other cases prefer w=2.
    dice = {"c0": [99.0, 50.0, 10.0], "c1": [70.0, 80.0, 90.0], "c2": [70.0, 80.0, 90.0]}
    per_case = {c: {w: {"dice": v} for w, v in zip(scales, values)} for c, values in dice.items()}
    cases, table, chosen, loo = boundary_bias.leave_one_out(per_case, scales)
    assert cases == ["c0", "c1", "c2"]
    assert chosen[0] == 2.0 and loo[0] == 10.0      # c0 is scored with the w chosen on c1, c2
    assert chosen[1] == 0.5 and loo[1] == 70.0     # others c0, c2: means 84.5 / 65 / 50 -> w=0.5


def test_uncertainty_coverage_oracle_only_touches_low_margin_voxels():
    import boundary_bias
    target = np.zeros((4, 4, 2), dtype=np.int64)
    target[1:3, 1:3] = 1
    prediction = target.copy()
    prediction[0, 0, 0] = 1          # confident error
    prediction[3, 3, 1] = 1          # uncertain error
    margin = np.ones(target.shape, dtype=np.float32)
    margin[3, 3, 1] = 0.05
    out = boundary_bias.uncertainty_coverage(prediction, target, margin, margins=(0.1,))[0.1]
    assert (out["touched"], out["wrong"], out["covered"]) == (1, 2, 1)
    assert out["confusion"][0, 1] == 1 and out["confusion"].sum() == target.size

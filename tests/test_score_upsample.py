"""score.py --upsample offset_linear: same logits as the nearest scoring, V7 of tools/evaluate_upsampling.py."""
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
        score.main(common)
        score.main(common + ["--upsample", "offset_linear"])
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
        edge_refiner.main(["evaluate", *refine, "--refiners", "zero", "nb"])
        boundary_sources.main(["--study", str(tmp_path / "study"), "--budget", "10", "--arms", "MT", "JOINT-pos-TA",
                               "JOINT-pos-TA+nb", "--geometry-manifest", str(manifest)])
        ed.main(["--study", str(tmp_path / "study"), "--budget", "10", "--upsample", "offset_linear",
                 "--arms", "JOINT-pos-TA+zero", "JOINT-pos-TA", "--geometry-manifest", str(manifest)])
        score.main(common + ["--upsample", "offset_linear"])   # tables pick up the refined arms
    evaluation = tmp_path / "study" / "evaluation"
    nearest = json.loads((evaluation / "last_valid/pct10/JOINT-pos-TA/results.json").read_text())
    linear = json.loads((evaluation / "last_valid_offset_linear/pct10/JOINT-pos-TA/results.json").read_text())
    assert nearest["upsample"] == "nearest" and linear["upsample"] == "offset_linear"
    assert linear["counts_match_training_validation"] is True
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
    zero = json.loads((evaluation / "last_valid_offset_linear/pct10/JOINT-pos-TA+zero/results.json").read_text())
    assert [c["classes"] for c in zero["cases"]] == [c["classes"] for c in linear["cases"]]
    assert refined["refiners"]["nb"]["neighbours"] is True
    assert set(sources["per_case"]) >= {"JOINT-pos-TA+nb"}
    log = (tmp_path / "study/pct10/refiners/nb/train_log.jsonl").read_text().splitlines()
    assert [json.loads(line)["step"] for line in log] == [1, 2]
    overall = (evaluation / "last_valid_offset_linear/overall.csv").read_text()
    assert "JOINT-pos-TA+nb" in overall and "JOINT-pos-TA+zero" in overall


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

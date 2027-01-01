"""score.py --split test: same voxel counts as evaluate.py --split test, own directory, valid scores untouched."""
import json
from pathlib import Path
import sys
from unittest import mock

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]


def geometry_manifest(data, path):
    import SimpleITK as sitk
    records = []
    for split, case in (("valid", "SPIDER_003"), ("test", "SPIDER_004")):
        image = sitk.ReadImage(str(data.parent / f"mha/{split}/label/{case}.mha"))
        records.append({"case": case, "split": split, "metadata_fields_requiring_correction": [],
                        "verified_geometry": {"size_xyz": list(image.GetSize()), "spacing_xyz_mm": list(image.GetSpacing()),
                                              "origin_xyz": list(image.GetOrigin()), "direction": list(image.GetDirection())}})
    path.write_text(json.dumps({"records": records}))
    return path


def test_test_split_matches_evaluate(tmp_path, monkeypatch, spider_data, two_cpu_threads):
    import test_smoke as ts
    from dataclasses import replace
    from levelkey.cli import evaluate, score
    from levelkey.config import load_config
    from levelkey.training.engine import run_experiment
    monkeypatch.chdir(tmp_path)
    study, configs = tmp_path / "study", ROOT / "configs/reference_joint/seed42"
    budget = study / "pct10"
    budget.mkdir(parents=True)
    manifest = geometry_manifest(spider_data, tmp_path / "geometry.json")
    with mock.patch("levelkey.data.case_context.verify_dataset_geometry", side_effect=ts.fake_geometry):
        cfg = ts.prepare_assets(ts.shrink(load_config(configs / "JOINT-pos-TA.yaml"), spider_data,
                                          budget / "JOINT-pos-TA-K0"), budget)
        run_experiment(replace(cfg, reference_sampling="fixed").validate(), "cpu")
        run_experiment(replace(ts.shrink(load_config(configs / "A.yaml"), spider_data, budget / "MT"),
                               slice_context="none").validate(), "cpu")
        command = ["--output-dir", str(study), "--device", "cpu", "--geometry-manifest", str(manifest),
                   "--runs", "pct10/MT", "pct10/JOINT-pos-TA-K0"]
        score.main(command)
        valid = {p: p.read_bytes() for p in (study / "evaluation").rglob("*.json")}
        score.main([*command, "--split", "test"])
        assert all(p.read_bytes() == content for p, content in valid.items())
        assert not (budget / "cache/test").exists()
        for arm in ("MT", "JOINT-pos-TA-K0"):
            ours = json.loads((study / f"evaluation/last_test_offset_linear/pct10/{arm}/results.json").read_text())
            assert ours["split"] == "test" and [c["case"] for c in ours["cases"]] == ["SPIDER_004"]
            theirs = evaluate.evaluate_checkpoint(budget / arm / "last.pt", None, "test", ["teacher1"], "cpu")
            for mine, other in zip(ours["cases"][0]["classes"], theirs["networks"]["teacher1"]["cases"][0]["classes"],
                                   strict=True):
                assert all(mine[k] == other[k] for k in ("class_id", "gt_voxels", "pred_voxels", "intersection_voxels"))
        with mock.patch("levelkey.training.engine.load_model", side_effect=AssertionError("rescored")):
            score.main([*command, "--split", "test"])
        # A valid result can never be read as a test result.
        target = study / "evaluation/last_test_offset_linear/pct10/MT/results.json"
        target.write_bytes((study / "evaluation/last_valid_offset_linear/pct10/MT/results.json").read_bytes())
        with pytest.raises(ValueError, match="incompatible split"):
            score.main([*command, "--split", "test"])

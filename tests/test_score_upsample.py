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

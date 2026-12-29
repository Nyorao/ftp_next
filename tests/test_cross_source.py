"""Swapping the frozen A at inference: own-A cells equal score.py, foreign cells differ, splits are exact."""
from dataclasses import replace
import json
from pathlib import Path
import sys
from unittest import mock

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
from tools import cross_source as cs  # noqa: E402


def test_split_names_the_driver():
    source_only = [[1, 5, 9]] * 3
    student_only = np.transpose(source_only)
    own_only = np.eye(3)
    assert cs.split_squares(source_only) == pytest.approx(dict(source=100, student=0, interaction=0))
    assert cs.split_squares(student_only)["student"] == pytest.approx(100)
    assert cs.split_squares(own_only)["interaction"] == pytest.approx(100)
    assert cs.split_squares(np.ones((3, 3))) is None and cs.split_squares([[1, np.nan], [2, 3]]) is None
    assert cs.driver(cs.split_squares(source_only)) == "frozen A at inference"
    assert cs.driver(cs.split_squares(student_only)) == "what the student learned"
    assert cs.driver(cs.split_squares(own_only)) == "mixed"


def test_pure_noise_shares():
    rng = np.random.default_rng(0)
    shares = [cs.split_squares(rng.normal(size=(3, 3))) for _ in range(4000)]
    assert np.mean([s["source"] for s in shares]) == pytest.approx(25, abs=1.5)
    assert np.mean([s["interaction"] for s in shares]) == pytest.approx(50, abs=1.5)


def test_cross_inference_end_to_end(tmp_path, monkeypatch, spider_data, two_cpu_threads, capsys):
    import SimpleITK as sitk
    import test_smoke as ts
    from levelkey.cli import score
    from levelkey.config import load_config
    from levelkey.training.engine import run_experiment
    monkeypatch.chdir(tmp_path)
    image = sitk.ReadImage(str(spider_data.parent / "mha/valid/label/SPIDER_003.mha"))
    manifest = tmp_path / "geometry.json"
    manifest.write_text(json.dumps({"records": [{
        "case": "SPIDER_003", "split": "valid", "metadata_fields_requiring_correction": [],
        "verified_geometry": {"size_xyz": list(image.GetSize()), "spacing_xyz_mm": list(image.GetSpacing()),
                              "origin_xyz": list(image.GetOrigin()), "direction": list(image.GetDirection())}}]}))
    base = load_config(ROOT / "configs/reference_joint/seed42/JOINT-pos-TA.yaml")
    with mock.patch("levelkey.data.case_context.verify_dataset_geometry", side_effect=ts.fake_geometry):
        for seed in (42, 43):
            budget = tmp_path / f"s{seed}/pct10"
            budget.mkdir(parents=True)
            cfg = ts.prepare_assets(replace(ts.shrink(base, spider_data, budget / "JOINT-pos-TA"), seed=seed), budget)
            run_experiment(cfg, "cpu")
            if seed == 42:
                score.main(["--output-dir", str(tmp_path / "s42"), "--device", "cpu", "--runs", "pct10/JOINT-pos-TA",
                            "--geometry-manifest", str(manifest)])
        command = ["--study", f"42={tmp_path / 's42'}", "--study", f"43={tmp_path / 's43'}", "--device", "cpu",
                   "--geometry-manifest", str(manifest), "--output-dir", str(tmp_path / "out"), "--cases", "SPIDER_003"]
        cs.main([*command, "--only-student", "43"])
        assert len(list((tmp_path / "out/cells").glob("student43_*.json"))) == 3
        assert not (tmp_path / "out/report.md").exists()
        cs.main(command)
        text = (tmp_path / "out/report.md").read_text()
        assert "student 42 with its own A: identical to its saved scores" in text
        assert "student 43 with its own A: NOT compared" in text
        assert "## SPIDER_003" in text and "| Dice % | 42 | mean |" in text
        assert "| IoU % | 42 |" in text
        cells = {p.name: json.loads(p.read_text()) for p in (tmp_path / "out/cells").iterdir()}
        assert len(cells) == 6 and len({c["identity"]["source"] for c in cells.values()}) == 3
        # A finished cell is reused, a tampered score file is noticed.
        with mock.patch.object(cs, "score_cell", side_effect=AssertionError("recomputed")):
            cs.main(command)
        saved = next((tmp_path / "s42/evaluation").rglob("JOINT-pos-TA/results.json"))
        result = json.loads(saved.read_text())
        result["cases"][0]["classes"][0]["pred_voxels"] += 1
        saved.write_text(json.dumps(result))
        with pytest.raises(ValueError, match="own-A prediction differs"):
            cs.main(command)
        with pytest.raises(ValueError, match="trained with seed 42"):
            cs.main([a.replace("42=", "44=") for a in command])


def test_foreign_source_reaches_the_network(tmp_path):
    """MeanSource averages the caches and re-selects the reference slice from the average."""
    import torch

    class Cache:
        def __init__(self, areas):
            self.groups, self.manifest_hash = {"SPIDER_001": ["a", "b"]}, str(areas)
            self.maps = {}
            for name, area in zip("ab", areas):
                p = torch.zeros(20, 1, 10)
                p[0], p[10, 0, :area], p[0, 0, :area] = 1, 1, 0
                self.maps[name] = p

        def read(self, name):
            return self.maps[name]
    mean = cs.MeanSource([Cache((8, 1)), Cache((8, 9)), Cache((1, 9))])
    assert mean.read("a")[10, 0].tolist() == pytest.approx([1] + [2 / 3] * 7 + [0, 0])
    assert mean.selected == {"SPIDER_001": 1}

"""tools/area_fraction_check.py: footprint geometry, estimates, decision table and a tiny end-to-end run."""
from pathlib import Path
import json
import sys
from unittest import mock

import numpy as np
import pytest
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tests"))

import area_fraction_check as afc  # noqa: E402


@pytest.mark.parametrize("native", [293, 384, 448, 610, 672])
def test_footprint_is_centred_on_the_label_sampling_position(native):
    weights = afc.footprint_matrix(native, 224)
    assert weights.shape == (224, native)
    assert np.allclose(weights.sum(1), 1.0) and (weights >= 0).all()
    # Centre of mass (native index) of each network pixel = floor(j * s) on average, away from the border.
    shift = weights @ np.arange(native) - afc.floor_index(native, 224)
    assert abs(shift[3:-3].mean()) < 0.02 and np.abs(shift[3:-3]).max() < 1.0


def test_refine_matrix_reproduces_a_ramp():
    fine = afc.refine_matrix(16, 4) @ np.arange(16.0)
    expected = (np.arange(16)[:, None] + (np.arange(4) + 0.5) / 4 - 0.5).reshape(-1)
    assert np.allclose(fine, np.clip(expected, 0, 15))


def test_esl_keeps_the_smallest_sufficient_class_set():
    p = torch.tensor([0.60, 0.36, 0.03, 0.01]).view(4, 1, 1)
    assert afc.esl(p)[:, 0, 0].tolist() == pytest.approx([0.60 / 0.96, 0.36 / 0.96, 0.0, 0.0])
    sure = torch.tensor([0.97, 0.01, 0.01, 0.01]).view(4, 1, 1)
    assert afc.esl(sure)[:, 0, 0].tolist() == [1.0, 0.0, 0.0, 0.0]


def native_disc(seed, height=14):
    """Rounded, tilted disc (class 14) between two vertebrae (4, 5) on a 448 grid."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[:448, :448] + 0.0
    y, x = y - 224 - rng.uniform(-2, 2), x - 224 - rng.uniform(-2, 2)
    t = np.deg2rad(rng.uniform(5, 15))
    u, v = x * np.cos(t) + y * np.sin(t), -x * np.sin(t) + y * np.cos(t)
    labels = np.zeros((448, 448), dtype=np.int64)
    labels[(np.abs(u) < 60) & (np.abs(v) < 60)] = 4
    labels[(np.abs(u) < 60) & (v > 0) & (v < 60)] = 5
    labels[(np.abs(u) < 60) & (np.abs(v) < height / 2 + 4)] = 0
    labels[(np.abs(u / 60) ** 4 + np.abs(v / (height / 2)) ** 4) <= 1] = 14
    return torch.from_numpy(labels)


def class_fractions(native, grids):
    onehot = F.one_hot(native, 20).permute(2, 0, 1).float()
    return grids.apply(afc.footprint_matrix, onehot, (448, 224), (448, 224))


def rows_from(teacher):
    grids, rows = afc.Grids(), []
    for seed in range(4):
        native = native_disc(seed)
        totals = afc.CaseTotals(f"case{seed}")
        totals.add(*afc.slice_measures(teacher(class_fractions(native, grids)), native, grids, 0.80, 0.95))
        rows.append(totals.row())
    return rows


def test_exact_fractions_make_the_plain_probability_enough():
    summary = afc.summarise(rows_from(lambda fraction: fraction))
    means = summary["populations"]["band"]["means"]
    assert means["probability"] < 1e-5 and means["hard"] > 0.02
    assert means["probability"] < means["fine4"] < means["hard"]
    assert set(summary["calibration"]["band"].values()) == {1.0}
    assert summary["mixed_precision"] > 0.95 and summary["truly_mixed_discarded"] > 0.5
    checks, outcome = afc.decide(summary)
    assert checks["soft"] and not checks["fine"] and outcome == "soft"


def test_overconfident_fractions_are_recovered_by_calibration():
    def sharpen(fraction):
        powered = fraction.clamp_min(1e-12) ** 2
        return powered / powered.sum(0, keepdim=True)
    summary = afc.summarise(rows_from(sharpen))
    means = summary["populations"]["band"]["means"]
    assert set(summary["calibration"]["band"].values()) == {0.5}
    assert means["calibrated"] < 1e-3 < means["probability"]


def fake_summary(precision=0.9, discarded=0.2, soft=(0.3, -0.01), fine=(0.2, -0.01), remaining=0.6, coverage=0.95, width=0.4):
    comparisons = [{"gain": soft[0], "high": soft[1]}, {"gain": fine[0], "high": fine[1]}]
    return {"mixed_precision": precision, "discarded_mixed": discarded,
            "populations": {"band": {"comparisons": comparisons, "remaining": remaining,
                                     "means": {"coverage2": coverage, "width2": width}}}}


@pytest.mark.parametrize("change, outcome", [
    ({}, "bounds"),
    ({"soft": (0.1, -0.01)}, "bounds"),
    ({"fine": (0.05, -0.01)}, "highres"),
    ({"fine": (0.2, 0.001)}, "highres"),
    ({"coverage": 0.85}, "highres"),
    ({"width": 0.6}, "highres"),
    ({"width": 0.6, "remaining": 0.4}, "soft"),
    ({"width": 0.6, "remaining": 0.4, "soft": (0.1, -0.01)}, "stop"),
    ({"precision": 0.6}, "stop"),
    ({"discarded": 0.04}, "stop"),
])
def test_decision_table(change, outcome):
    assert afc.decide(fake_summary(**change))[1] == outcome


def test_end_to_end_on_a_tiny_checkpoint(tmp_path, monkeypatch, spider_data, two_cpu_threads):
    import test_smoke as ts
    from levelkey.config import load_config
    from levelkey.training.engine import run_experiment
    monkeypatch.chdir(tmp_path)
    with mock.patch("levelkey.data.case_context.verify_dataset_geometry", side_effect=ts.fake_geometry):
        cfg = ts.prepare_assets(ts.shrink(load_config(ROOT / "configs/reference_joint/seed42/JOINT-pos-TA.yaml"),
                                          spider_data, tmp_path / "TA"), tmp_path)
        run_experiment(cfg, "cpu")
        arguments = ["--checkpoint", str(tmp_path / "TA/last.pt"), "--output-dir", str(tmp_path / "out"),
                     "--device", "cpu"]
        afc.main(arguments)
        with pytest.raises(FileExistsError):
            afc.main(arguments)
    result = json.loads((tmp_path / "out/results.json").read_text())
    assert [row["case"] for row in result["cases"]] == ["SPIDER_003"]
    assert result["network"] == "teacher1" and result["outcome"] in afc.OUTCOMES
    text = (tmp_path / "out/report.md").read_text()
    assert afc.OUTCOMES[result["outcome"]] in text and "教师概率直接当占比" in text

"""The high-resolution outlet (levelkey/models/detail.py): off = unchanged, on = trains, resumes, scores, predicts."""
from argparse import Namespace
from dataclasses import replace
import json

import numpy as np
import pytest
import torch

from levelkey.config import ExperimentConfig, load_config
from levelkey.evaluation.upsample import OffsetLinear, slice_labels
from levelkey.models.detail import BAND, TISSUE_SIZES, DetailOutlet, edge_band, repeat2, upsample2
from levelkey.models.unet import StudentTeacherSystem
from test_smoke import CONFIG_DIR, prepare_assets, shrink, start_and_resume, workspace  # noqa: F401

MAIN = CONFIG_DIR / "reference_joint/seed42/JOINT-pos-TA.yaml"


def outlet_config(data, tmp):
    return prepare_assets(replace(shrink(load_config(MAIN), data, tmp / "run"), detail_outlet=True), tmp)


def test_config_key_is_absent_when_off_and_needs_a_reference_arm():
    cfg = load_config(MAIN)
    assert "detail_outlet" not in cfg.to_dict()
    on = replace(cfg, detail_outlet=True).validate()
    assert ExperimentConfig.from_dict(on.to_dict()) == on
    with pytest.raises(ValueError, match="detail_outlet"):
        replace(load_config(MAIN.with_name("A.yaml")), detail_outlet=True).validate()


def test_outlet_leaves_every_other_initial_weight_unchanged():
    cfg = replace(load_config(MAIN), base_channels=4, max_channels=32)
    plain, extended = StudentTeacherSystem(cfg), StudentTeacherSystem(replace(cfg, detail_outlet=True))
    state = extended.state_dict()
    added = {k for k in state if k not in plain.state_dict()}
    assert added and all(".detail_outlet." in k for k in added)
    assert all(torch.equal(v, state[k]) for k, v in plain.state_dict().items())
    assert any(".detail_outlet." in k for k, _ in extended.teachers.named_parameters())
    size = StudentTeacherSystem(replace(load_config(MAIN), detail_outlet=True)).students[0].detail_outlet
    assert sum(p.numel() for p in size.parameters()) == 35028


def test_upsample2_follows_the_label_positions():
    row = torch.arange(5.)[None, None, None].expand(1, 1, 5, 5)
    fine = upsample2(row)
    assert fine.shape == (1, 1, 10, 10)
    assert fine[0, 0, 0].tolist() == [0, .5, 1, 1.5, 2, 2.5, 3, 3.5, 4, 4]
    assert repeat2(torch.arange(4).reshape(1, 2, 2))[0].tolist() == [[0, 0, 1, 1], [0, 0, 1, 1], [2, 2, 3, 3], [2, 2, 3, 3]]
    # The label of coarse pixel i is the label of fine pixel 2i (torch nearest = floor).
    native = torch.randint(0, 20, (1, 1, 97, 61)).float()
    coarse = torch.nn.functional.interpolate(native, size=(32, 32), mode="nearest")
    twice = torch.nn.functional.interpolate(native, size=(64, 64), mode="nearest")
    assert torch.equal(coarse, twice[..., ::2, ::2])


def outputs():
    torch.manual_seed(0)
    logits = torch.nn.functional.interpolate(torch.randn(2, 20, 4, 4) * 4, size=(32, 32), mode="bilinear")
    return DetailOutlet(4, 8), torch.randn(2, 1, 64, 64), torch.randn(2, 4, 32, 32), logits


def test_untrained_outlet_returns_the_interpolated_prediction():
    outlet, image, features, logits = outputs()
    fine = outlet(image, features, logits)
    assert torch.allclose(fine.softmax(1), upsample2(logits.softmax(1)), atol=3e-5)
    for before, after in zip(logits, fine):
        labels = [slice_labels(v, (71, 59), "offset_linear", True, OffsetLinear()) for v in (before, after)]
        assert np.mean(labels[0] != labels[1]) < .02   # the two grids round the constant offset differently


def test_correction_acts_only_in_the_band_and_never_renumbers():
    outlet, image, features, logits = outputs()
    base = outlet(image, features, logits)
    torch.nn.init.normal_(outlet.head.weight, std=2.)
    change = outlet(image, features, logits) - base
    band = edge_band(upsample2(logits.softmax(1)))
    assert 0 < band.mean() < 1 and change.abs().max() > 0
    assert (change * (1 - band)).abs().max() == 0
    for part in change.split(TISSUE_SIZES, 1):
        assert torch.allclose(part, part[:, :1].expand_as(part), atol=1e-5)
    straight = torch.zeros(1, 20, 16, 16); straight[:, 0, :, :8] = 1; straight[:, 3, :, 8:] = 1
    assert edge_band(straight)[0, 0, 0].nonzero().flatten().tolist() == list(range(8 - BAND, 8 + BAND))


def test_fine_view_matches_the_target_geometry(workspace):  # noqa: F811
    from levelkey.data.dataset import build_training_data
    tmp, data = workspace
    cfg = outlet_config(data, tmp)
    fine, _, manifest = build_training_data(cfg)
    plain, _, _ = build_training_data(replace(cfg, detail_outlet=False))
    assert manifest["detail_outlet"]["grid"] == 64
    moved = 0
    for epoch in range(3):
        fine.set_epoch(epoch); plain.set_epoch(epoch)
        for index in range(len(plain)):
            a, b = plain[index], fine[index]
            assert all(torch.equal(v, b[k]) if torch.is_tensor(v) else v == b[k] for k, v in a.items())
            assert b["detail_image"].shape == (1, 64, 64) and abs(float(b["detail_image"].mean())) < 1e-4
            if not a["is_labeled"]:
                assert (b["detail_label"] == -100).all()
                continue
            # A shifted or rotated copy would disagree far beyond the outline pixels.
            pooled = b["detail_label"][::2, ::2]
            foreground = (a["label"] > 0) | (pooled > 0)
            assert (pooled == a["label"])[foreground].float().mean() > .8
            moved += 1
    assert moved


def test_trains_resumes_scores_and_predicts_the_same_volume(workspace, monkeypatch):  # noqa: F811
    from levelkey.cli.score import predict_case
    from levelkey.evaluation.volumes import evaluate_volumes, prepare_validation
    from levelkey.training.engine import load_model
    tmp, data = workspace
    cfg = outlet_config(data, tmp)
    start_and_resume(cfg, tmp, monkeypatch)
    rows = [json.loads(line) for line in (tmp / "run/metrics.jsonl").read_text().splitlines()]
    detail = [row["detail"] for row in rows if row["kind"] == "train"]
    assert detail[-1]["head_norm"] > 0 and all(np.isfinite(v) for row in detail for v in row.values())
    model, loaded, _ = load_model(tmp / "run/last.pt", "cpu")
    assert loaded.detail_outlet
    dataset, records = prepare_validation(loaded)
    logged = json.loads((tmp / "run/valid_step_2.json").read_text())["teacher1"]
    assert evaluate_volumes(model, dataset, records, "cpu")["teacher1"]["overall"] == logged["overall"]
    indices = {name: i for i, name in enumerate(dataset.names)}
    volume = predict_case(model, dataset, indices, records[0], torch.device("cpu"), "teacher1", 2)["offset_linear"]
    assert list(volume.shape) == records[0]["array_shape_zyx"]
    counts = {row["class_id"]: row["pred_voxels"] for row in logged["cases"][0]["classes"]}
    assert all(int((volume == c).sum()) == n for c, n in counts.items() if c)


def test_predictor_supplies_the_fine_slice(workspace, monkeypatch):  # noqa: F811
    """The deployment path reads the raw plane, and gives the validation labels for the same pixels."""
    from levelkey.data.dataset import _read_transposed
    from levelkey.evaluation.volumes import _context_case_slices, prepare_validation
    from levelkey.inference import predictor
    from levelkey.training.engine import load_model, run_experiment
    from levelkey.utils import file_hash
    tmp, data = workspace
    cfg = outlet_config(data, tmp)
    run_experiment(replace(cfg, max_steps=1, eval_every=1), "cpu")
    model, loaded, _ = load_model(tmp / "run/last.pt", "cpu")
    model.eval()
    dataset, records = prepare_validation(loaded)
    names = records[0]["slice_names"]
    planes = np.stack([_read_transposed(dataset.root / "image" / n, torch.float32).numpy() for n in names])
    monkeypatch.setattr(predictor, "legacy_gray8", lambda value: np.asarray(value))
    monkeypatch.setattr(predictor, "canonicalize", lambda array, plan: array)
    monkeypatch.setattr(predictor, "restore_native", lambda labels, plan: labels)
    single, _, _ = predictor.load_single_network(tmp / "run/last.pt", "cpu")
    labels = predictor.predict_volume(single, planes, dict(flip_canonical_axes=[]), 32, "cpu", 2,
                                      reference_teacher_sha256=file_hash(cfg.reference_teacher))
    slices = _context_case_slices(model, dataset, {n: i for i, n in enumerate(dataset.names)}, records[0], "cpu",
                                  "teacher1", 2, "offset_linear", OffsetLinear())
    assert np.mean(labels != np.stack([s.T for s in slices])) < 1e-3


def test_reading_without_the_fine_slice_is_refused(workspace):  # noqa: F811
    from levelkey.inference.reference import iter_reference_logits
    tmp, data = workspace
    student = StudentTeacherSystem(outlet_config(data, tmp)).students[0].eval()
    with pytest.raises(ValueError, match="read_detail"):
        next(iter_reference_logits(student, 1, None, None, "cpu", reference_index=0))


def test_driver_pairs_two_arms_that_differ_only_in_the_outlet(tmp_path):
    from levelkey.utils import file_hash, write_json
    from scripts import run_detail_outlet as driver
    study = tmp_path / "study"
    teacher, cache = study / "pct10/A/last.pt", study / "pct10/cache"
    teacher.parent.mkdir(parents=True); teacher.write_bytes(b"frozen A")
    write_json(cache / "receipt.json", dict(teacher_sha256=file_hash(teacher)))
    base = replace(load_config(MAIN), seed=43, max_steps=17200, reference_sampling="random", checkpoint_every=1720,
                   reference_teacher=str(teacher), reference_cache=str(cache), output_dir=str(study / "pct10/JOINT-pos-TA"))
    write_json(study / "pct10/configs/JOINT-pos-TA.json", base.validate().to_dict())
    args = Namespace(study=study, budget=10)
    with pytest.raises(FileNotFoundError, match="train.tar.zst"):
        driver.prepare(args)
    write_json(cache / "train/manifest.json", {})
    for _ in range(2):   # a rerun accepts its own configs
        directory, arms = driver.prepare(args)
    assert directory == tmp_path / "detail_outlet_6k_seed43/pct10"
    a, b = (arms[name][0].to_dict() for name in (driver.CONTROL, driver.OUTLET))
    assert {k for k in b if a.get(k) != b[k]} == {"output_dir", "detail_outlet"}
    assert (a["max_steps"], a["reference_sampling"], a["warmup_steps"], a["ramp_steps"]) == (6000, "fixed", 600, 1200)
    assert not (study / "pct10/K0-6k").exists()


def test_driver_report_states_outlet_minus_control(tmp_path, monkeypatch):
    from levelkey.cli.score import write_csv
    from levelkey.evaluation.scoring import PAIRED, paired_rows
    from scripts import run_detail_outlet as driver
    directory = tmp_path / "pct10"
    directory.mkdir()

    def arm(name, dice, distance):
        return dict(arm=name, per_case=[dict(dict.fromkeys(PAIRED, distance), case=c, dice=dice, disc_dice=dice)
                                        for c in ("a", "b", "c")])
    rows = paired_rows("pct10", arm(driver.OUTLET, .86, 4.), arm(driver.CONTROL, .85, 5.))   # alphabetical or not
    for checkpoint in ("last", "best"):
        folder = tmp_path / f"evaluation/{checkpoint}_valid_offset_linear"
        folder.mkdir(parents=True)
        write_csv(folder / "paired.csv", rows)
    monkeypatch.setattr(driver, "summary", lambda cfg: dict(best_dice=.86, best_step=500, last_dice=.85))
    driver.report(directory, {name: (load_config(MAIN), None) for name in (driver.OUTLET, driver.CONTROL)})
    text = (directory / "report.md").read_text()
    assert "| dice (pp) | 85.00 | 86.00 | +1.00 | [+1.00, +1.00] | 3 / 0 |" in text
    assert "| hd95_mm (mm) | 5.00 | 4.00 | -1.00 | [-1.00, -1.00] | 3 / 0 |" in text
    assert text.count("conditional_wrong_level_percent") == 2

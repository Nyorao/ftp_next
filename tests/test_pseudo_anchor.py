"""F1 tissue anchor (levelkey/data/tissue_anchor.py).

Covers the keep rule (tissue, never level), its CutMix routing, the loss with
and without a keep mask, the per-sample anchor field in the target affine, the
config switch, and JOINT-pos training through scripts/train.py (start, pause,
resume), alone and together with the B1 ruler. The LevelKey main arm: the
shipped JOINT-pos-TA.yaml differs from JOINT-pos.yaml only by the anchor, the
long-study driver trains it by default (JOINT-pos only as the --with-no-anchor
ablation) with the config run_pseudo_anchor.py writes for an older study.

Not covered: CUDA, real SPIDER data, any statement about segmentation quality.
Bit-identity of the switched-off path against the previous commit is checked
outside the suite (a tiny JOINT-pos run on both checkouts).
"""
from dataclasses import replace
import json
from pathlib import Path
from unittest import mock

import numpy as np
import pytest
import torch

from levelkey.data import tissue_anchor as ta
from test_pseudo_ruler import CONFIGS, SLICES, FakeCache, doctor_train_cache, spine_data  # noqa: F401

FAMILY = torch.tensor(ta.FAMILY)


class Gate:
    confidence, background_confidence = 0.8, 0.95


def one_hot_target(labels, value=0.9):
    target = torch.full((*labels.shape[:1], 20, *labels.shape[1:]), (1 - value) / 19)
    return target.scatter_(1, labels[:, None], value)


def test_family_matches_the_evaluation_tissues():
    from levelkey.evaluation.volumes import anatomical_diagnostics
    prediction = np.arange(20)[None].repeat(2, 0)
    tissue = anatomical_diagnostics(prediction, prediction)["tissue_dice"]
    assert set(tissue) == {"vertebra", "canal", "disc"}
    assert ta.FAMILY == tuple([0] + [1] * 9 + [2] + [3] * 9)
    p = torch.rand(2, 20, 3, 4).softmax(1)
    t = ta.tissue_probabilities(p)
    assert torch.allclose(t.sum(1), torch.ones(2, 3, 4)) and torch.allclose(t[:, 2], p[:, 10])
    assert torch.allclose(t[:, 1], p[:, 1:10].sum(1)) and torch.allclose(t[:, 3], p[:, 11:].sum(1))


def test_keep_compares_tissue_and_ignores_levels():
    teacher = torch.tensor([[[3, 7, 10, 0, 12, 0, 5, 10]]])          # (1, 1, 8)
    anchor = torch.tensor([[[1, 1, 2, 0, 3, 1, 0, -1]]], dtype=torch.int8)
    keep, metrics = ta.anchor_keep(one_hot_target(teacher), anchor, Gate)
    # 3 and 7 are both vertebrae: a level difference is never a reason to drop.
    assert keep.tolist() == [[[True, True, True, True, True, False, False, True]]]
    assert metrics["anchor_known_fraction"] == 7 / 8
    assert metrics["anchor_excluded_fraction"] == 2 / 8
    assert metrics["anchor_foreground_on_a_background_fraction"] == 1 / 8      # class 5 on A background
    assert metrics["anchor_background_on_a_foreground_fraction"] == 1 / 8      # background on A vertebra
    # 0.9 passes the foreground gate (0.8) but not the background gate (0.95).
    assert metrics["anchor_excluded_selected_fraction"] == 1 / 8
    assert metrics["anchor_excluded_selected_pixels_per_class"][5] == 1
    assert sum(metrics["anchor_excluded_selected_pixels_per_class"]) == 1
    same, _ = ta.anchor_keep(one_hot_target(teacher), FAMILY[teacher].to(torch.int8), Gate)
    assert same.all(), "a teacher that agrees with A in tissue keeps every pixel"
    with pytest.raises(ValueError):
        ta.anchor_keep(one_hot_target(teacher), anchor[0], Gate)


def test_keep_mask_follows_the_cutmix_routing():
    from levelkey.training.augment import aligned_cutmix
    generator = torch.Generator().manual_seed(1)
    images = torch.rand(4, 3, 16, 16, generator=generator)
    target = torch.rand(4, 20, 16, 16, generator=generator).softmax(1)
    keep = torch.rand(4, 16, 16, generator=generator) > 0.5
    for seed in range(12):
        _, mixed, donor, mask = aligned_cutmix(images, target, seed, 0.5, return_routing=True)
        _, both = aligned_cutmix(images, torch.cat([target, keep[:, None].float()], 1), seed, 0.5)
        routed = ta.route_keep(keep, donor, mask)
        assert torch.equal(both[:, :20], mixed) and torch.equal(both[:, 20].bool(), routed)


def test_loss_with_keep_only_removes_pixels():
    from levelkey.training.losses import masked_pseudo_loss
    generator = torch.Generator().manual_seed(2)
    logits = torch.randn(3, 20, 10, 12, generator=generator, requires_grad=True)
    target = torch.randn(3, 20, 10, 12, generator=generator).mul(4).softmax(1)
    base, base_metrics = masked_pseudo_loss(logits, target, 0.5, 0.6, 0.25)
    same, same_metrics = masked_pseudo_loss(logits, target, 0.5, 0.6, 0.25, keep=torch.ones(3, 10, 12, dtype=torch.bool))
    assert torch.equal(base, same) and base_metrics == same_metrics
    keep = torch.rand(3, 10, 12, generator=generator) > 0.3
    loss, metrics = masked_pseudo_loss(logits, target, 0.5, 0.6, 0.25, keep=keep)
    loss.backward()
    assert (logits.grad.abs().sum(1)[~keep] == 0).all()
    assert metrics["selected_pixels"] < base_metrics["selected_pixels"]
    assert metrics["predicted_pixels_per_class"] == base_metrics["predicted_pixels_per_class"]
    with pytest.raises(ValueError):
        masked_pseudo_loss(logits, target, keep=keep.float())


def test_anchor_field_follows_the_target_affine(spine_data):  # noqa: F811
    from levelkey.data.dataset import SpiderSliceDataset
    names = sorted(p.name for p in (spine_data / "train/image").glob("*.png"))
    plain = SpiderSliceDataset(spine_data, "train", 64, names=names)                    # labels, no augmentation
    augmented = SpiderSliceDataset(spine_data, "train", 64, names=names, labeled_names=names[:SLICES],
                                   augment=True, seed=3)
    wrapped = ta.TissueAnchorDataset(augmented, FakeCache(plain))
    wrapped.set_epoch(2)
    agreement, padded = [], 0
    for index in range(len(names)):
        sample, reference = wrapped[index], augmented[index]
        for key, value in reference.items():
            assert (torch.equal(value, sample[key]) if torch.is_tensor(value) else value == sample[key]), key
        anchor = sample["anchor_tissue"]
        assert anchor.dtype == torch.int8 and anchor.shape == (64, 64)
        if sample["is_labeled"]:
            assert (anchor == -1).all()
            continue
        # The same affine applied to the label (nearest) gives the tissue A should report.
        _, warped = augmented._geometry(torch.zeros(1, 64, 64), plain[index]["label"], index)
        known = anchor >= 0
        agreement.append((anchor[known].long() == FAMILY[warped][known]).float().mean())
        padded += int((~known).sum())
    assert min(agreement) > 0.95, "bilinear vs nearest differ only on tissue boundaries"
    assert padded > 0, "the fixture must exercise affine padding (neutral pixels)"


def test_config_switch():
    from levelkey.config import ExperimentConfig, load_config
    joint, a = load_config(CONFIGS / "JOINT-pos.yaml"), load_config(CONFIGS / "A.yaml")
    assert "pseudo_anchor" not in joint.to_dict(), "configs written before F1 stay byte-identical"
    on = replace(joint, pseudo_anchor="tissue").validate()
    assert on.to_dict()["pseudo_anchor"] == "tissue"
    assert ExperimentConfig.from_dict(on.to_dict()) == on
    assert ExperimentConfig.from_dict(joint.to_dict()).pseudo_anchor == "none"
    with pytest.raises(ValueError):
        replace(a, pseudo_anchor="tissue").validate()
    with pytest.raises(ValueError):
        replace(joint, pseudo_anchor="level").validate()


@pytest.mark.parametrize("ruler", ["none", "anchor"])
def test_train_py_with_tissue_anchor(ruler, spine_data, tmp_path, monkeypatch, two_cpu_threads):  # noqa: F811
    from test_smoke import fake_geometry, prepare_assets, shrink, start_and_resume
    from levelkey.config import load_config
    monkeypatch.chdir(tmp_path)
    with mock.patch("levelkey.data.case_context.verify_dataset_geometry", side_effect=fake_geometry):
        joint = replace(shrink(load_config(CONFIGS / "JOINT-pos.yaml"), spine_data, tmp_path / "joint"),
                        image_size=64, max_samples=4 * SLICES, labelnum=SLICES)
        joint = prepare_assets(joint, tmp_path)          # 1-step frozen A + its cache
        doctor_train_cache(Path(joint.reference_cache), spine_data, 64)
        extra = {} if ruler == "none" else dict(pseudo_ruler=ruler, pseudo_ruler_teacher=joint.reference_teacher,
                                                 pseudo_ruler_cache=joint.reference_cache)
        cfg = replace(joint, output_dir=str(tmp_path / "JOINT-pos-TA"), pseudo_anchor="tissue", **extra).validate()
        start_and_resume(cfg, tmp_path, monkeypatch)
    output = Path(cfg.output_dir)
    split = json.loads((output / "split.json").read_text())
    assert split["pseudo_anchor"]["anchor"] == "tissue" and ("pseudo_ruler" in split) == (ruler != "none")
    rows = [json.loads(line) for line in (output / "metrics.jsonl").read_text().splitlines()]
    train = [row for row in rows if row["kind"] == "train"]
    for row in train:
        assert 0.5 < row["anchor_known_fraction"] <= 1
        # A 1-step teacher disagrees with label-derived A almost everywhere.
        assert row["anchor_excluded_selected_fraction"] > 0.1 and row["coverage_s1"] < 0.9
        assert sum(row["anchor_excluded_selected_pixels_per_class"]) > 0
        if ruler != "none":
            assert row["ruler_samples"] == 2


def test_driver_pairs_the_arm_with_joint_pos(spine_data, tmp_path, monkeypatch, two_cpu_threads):  # noqa: F811
    """scripts/run_pseudo_anchor.py on a tiny study: only pseudo_anchor/checkpoint_every change."""
    import importlib.util
    import types
    from test_smoke import fake_geometry, prepare_assets, run_train_py, shrink
    from levelkey.config import load_config
    from levelkey.training.engine import run_experiment
    from levelkey.utils import write_json
    spec = importlib.util.spec_from_file_location("run_pseudo_anchor", CONFIGS.parents[2] / "scripts/run_pseudo_anchor.py")
    driver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(driver)
    monkeypatch.chdir(tmp_path)
    study = tmp_path / "study"
    directory = study / "pct10"

    def in_process(command, **kwargs):
        run_train_py(monkeypatch, *command[3:])
        return types.SimpleNamespace(returncode=0, check_returncode=lambda: None)

    with mock.patch("levelkey.data.case_context.verify_dataset_geometry", side_effect=fake_geometry):
        joint = replace(shrink(load_config(CONFIGS / "JOINT-pos.yaml"), spine_data, directory / "JOINT-pos"),
                        image_size=64, max_samples=4 * SLICES, labelnum=SLICES, max_steps=4, eval_every=2)
        joint = prepare_assets(joint, directory)
        (directory / "configs").mkdir()
        write_json(directory / "configs/JOINT-pos.json", joint.to_dict())
        run_experiment(joint, "cpu")
        monkeypatch.setattr(driver.subprocess, "run", in_process)
        monkeypatch.setattr(driver.sys, "argv", ["run_pseudo_anchor.py", "--study", str(study), "--budget", "10",
                                                 "--checkpoint-every", "2", "--device", "cpu"])
        driver.main()
    saved = json.loads((directory / "configs/JOINT-pos-TA.json").read_text())
    base = joint.to_dict()
    assert {k for k in saved if saved[k] != base.get(k)} == {"output_dir", "pseudo_anchor", "checkpoint_every"}
    comparison = json.loads((directory / "JOINT-pos-TA/comparison.json").read_text())
    assert comparison["base"]["run"] == "JOINT-pos" and comparison["TA"]["run"] == "JOINT-pos-TA"
    assert comparison["TA"]["best_step"] in (2, 4) and (directory / "JOINT-pos-TA/step_2.pt").is_file()


# ------------------------------------------------- LevelKey main arm (F1 fixed in) ---

@pytest.mark.parametrize("seed", [42, 43, 44])
def test_main_arm_config_is_joint_pos_plus_the_anchor(seed):
    """JOINT-pos-TA.yaml = JOINT-pos.yaml + pseudo_anchor; both build the same frozen-A cache."""
    from levelkey.cli.build_cache import source_base
    from levelkey.config import load_config
    configs = CONFIGS.parent / f"seed{seed}"
    main, ablation = load_config(configs / "JOINT-pos-TA.yaml"), load_config(configs / "JOINT-pos.yaml")
    main_values, ablation_values = main.validate().to_dict(), ablation.validate().to_dict()
    assert main.pseudo_anchor == "tissue" and ablation.pseudo_anchor == "none"
    assert {k for k in main_values if main_values[k] != ablation_values.get(k)} == {"output_dir", "pseudo_anchor"}
    assert set(ablation_values) - set(main_values) == set()
    assert Path(main.output_dir).name == "JOINT-pos-TA" and Path(ablation.output_dir).name == "JOINT-pos"
    # The cache builder derives A's protocol from either config (it used to refuse the anchored one).
    assert replace(source_base(main), output_dir="") == replace(source_base(ablation), output_dir="")


def load_long_study_driver():
    import importlib.util
    spec = importlib.util.spec_from_file_location("run_jointpos_mt_long",
                                                  CONFIGS.parents[2] / "scripts/run_jointpos_mt_long.py")
    driver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(driver)
    return driver


def fake_long_study(tmp_path, driver, monkeypatch):
    """A 168-case inventory with the shipped budgets; build_training_data replaced (no images)."""
    train = [f"SPIDER_{i:03d}" for i in range(168)]
    valid = [f"SPIDER_{i:03d}" for i in range(200, 221)]
    spider = tmp_path / "data" / "spider"
    (spider / "splits").mkdir(parents=True)
    for percent, cases, _ in driver.BUDGETS:
        (spider / "splits" / f"pct{percent}.json").write_text(json.dumps(dict(
            labeled_cases=train[:cases], labeled_files=[], unlabeled_files=[], validation_cases=valid,
            split_cases=dict(train=train, valid=valid, test=[]))))

    def build(cfg):
        cases = {slices: cases for _, cases, slices in driver.BUDGETS}[cfg.labelnum]
        split = dict(split_cases=dict(train=train, valid=valid, test=[]), available_training_slices=3732,
                     validation_cases=valid, case_disjoint_labeled_unlabeled=True, labeled_cases=train[:cases],
                     labeled_files=[], unlabeled_files=[])
        return None, range(cfg.labelnum // 4), split          # sampler: only len() is read

    monkeypatch.setattr(driver, "build_training_data", build)
    return tmp_path / "data"


@pytest.mark.parametrize("with_no_anchor", [False, True])
def test_long_study_trains_the_main_arm_by_default(with_no_anchor, tmp_path, monkeypatch):
    driver = load_long_study_driver()
    data = fake_long_study(tmp_path, driver, monkeypatch)
    jobs = driver.prepare(tmp_path / "study", data, seed=43, with_no_anchor=with_no_anchor)
    for (percent, _, slices), job in zip(driver.BUDGETS, jobs):
        directory, _, mt, teacher, main, ablation, a200 = job
        written = sorted(p.stem for p in (directory / "configs").iterdir())
        assert written == sorted(["MT", "A", "JOINT-pos-TA"] + (["JOINT-pos"] if with_no_anchor else []))
        assert a200 is None and (ablation is not None) == with_no_anchor
        epoch = slices // 4
        assert main.pseudo_anchor == "tissue" and main.checkpoint_every == 20 * epoch
        assert main.reference_sampling == "fixed"
        assert main.max_steps == mt.max_steps == 200 * epoch and main.seed == teacher.seed == 43
        assert main.reference_teacher == str(directory / "A/last.pt")
        if with_no_anchor:
            values, base = main.to_dict(), ablation.to_dict()
            assert {k for k in values if values[k] != base.get(k)} == {"output_dir", "pseudo_anchor",
                                                                       "checkpoint_every"}
            assert ablation.checkpoint_every == 0


def test_long_study_keeps_random_protocol_when_extending_old_budget(tmp_path, monkeypatch):
    driver = load_long_study_driver()
    data = fake_long_study(tmp_path, driver, monkeypatch)
    study = tmp_path / "study"
    driver.prepare(study, data, budgets=(10,), reference_sampling="random")
    config = study / "pct10/configs/JOINT-pos-TA.json"
    before = config.read_bytes()
    assert "reference_sampling" not in json.loads(before)
    old, new = driver.prepare(study, data, with_no_anchor=True)
    assert old[4].reference_sampling == old[5].reference_sampling == "random"
    assert new[4].reference_sampling == new[5].reference_sampling == "fixed"
    with pytest.raises(ValueError, match="Conflicting reference sampling"):
        driver.prepare(study, data, reference_sampling="fixed")
    assert config.read_bytes() == before


def test_long_study_main_arm_matches_run_pseudo_anchor(tmp_path, monkeypatch):
    """Studies that already hold JOINT-pos-TA from run_pseudo_anchor.py are resumed, not refused."""
    import importlib.util
    from levelkey.config import ExperimentConfig
    from levelkey.utils import file_hash
    driver = load_long_study_driver()
    data = fake_long_study(tmp_path, driver, monkeypatch)
    study = tmp_path / "study"
    driver.prepare(study, data, budgets=(10,), with_no_anchor=True)
    directory = study / "pct10"
    written = json.loads((directory / "configs/JOINT-pos-TA.json").read_text())
    (directory / "configs/JOINT-pos-TA.json").unlink()
    ablation = ExperimentConfig.from_dict(json.loads((directory / "configs/JOINT-pos.json").read_text()))
    Path(ablation.reference_teacher).parent.mkdir(parents=True)
    Path(ablation.reference_teacher).write_bytes(b"frozen A")
    Path(ablation.reference_cache).mkdir(parents=True)
    (Path(ablation.reference_cache) / "receipt.json").write_text(
        json.dumps(dict(teacher_sha256=file_hash(ablation.reference_teacher))))
    spec = importlib.util.spec_from_file_location("run_pseudo_anchor", CONFIGS.parents[2] / "scripts/run_pseudo_anchor.py")
    add_on = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(add_on)
    args = add_on.argparse.Namespace(study=study, budget=10, checkpoint_every=20 * 86)
    add_on.prepare(args)
    assert json.loads((directory / "configs/JOINT-pos-TA.json").read_text()) == written
    driver.prepare(study, data, budgets=(10,), with_no_anchor=True)     # no "Existing protocol differs"


def test_long_study_refuses_the_removed_flag(monkeypatch, tmp_path):
    driver = load_long_study_driver()
    monkeypatch.setattr(driver.sys, "argv", ["run_jointpos_mt_long.py", "--output-dir", str(tmp_path / "s"),
                                             "--with-anchor", "--prepare-only"])
    with pytest.raises(SystemExit):
        driver.main()
    assert not (tmp_path / "s").exists()

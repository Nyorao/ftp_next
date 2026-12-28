"""Losses, data isolation, training start/resume, evaluation, scoring and single-volume inference."""
import hashlib
from pathlib import Path

import numpy as np
import pytest
import SimpleITK as sitk
import torch

from levelfield.anatomy import compose
from levelfield.config import ExperimentConfig, load_config
from levelfield.data.dataset import build_training_data
from levelfield.training.engine import load_model, run_experiment
from levelfield.training.losses import decoupled_pseudo_loss, masked_pseudo_loss
from levelfield.utils import read_json, write_json

ROOT = Path(__file__).resolve().parents[1]
ARMS = ("levelfield", "levelfield_nofield", "mt")


# ---------------------------------------------------------------- losses ---

def random_factors(scale=1.0):
    tissue = (torch.randn(2, 4, 8, 8) * scale).requires_grad_()
    chain = (torch.randn(2, 18, 8, 8) * scale).requires_grad_()
    return tissue, chain, compose(tissue.log_softmax(1), chain)


def test_decoupled_loss_equals_joint_loss_when_all_gates_open():
    torch.manual_seed(0)
    _, _, student = random_factors()
    # A teacher whose best class always lies in its best tissue, so both losses pick one label.
    teacher = torch.nn.functional.one_hot(torch.randint(0, 20, (2, 8, 8)), 20).movedim(-1, 1) * 0.9 + 0.005
    joint, _ = masked_pseudo_loss(student, teacher, 0.0, 0.0, 0.25)
    split, _ = decoupled_pseudo_loss(student, teacher, 0.0, 0.0, 0.25)
    assert torch.allclose(joint, split, atol=1e-5)


def test_uncertain_level_teaches_tissue_only_with_zero_level_gradient():
    tissue, chain, student = random_factors()
    teacher = torch.full((2, 20, 8, 8), 0.001)
    teacher[:, 3], teacher[:, 4] = 0.5, 0.482                   # surely vertebra, L3 or L2
    dropped, _ = masked_pseudo_loss(student, teacher)
    loss, metrics = decoupled_pseudo_loss(student, teacher)
    assert dropped == 0 and loss > 0
    assert metrics["tissue_only_coverage"] == 1 and metrics["level_coverage"] == 0
    loss.backward()
    assert tissue.grad.abs().sum() > 0
    assert chain.grad.abs().max() < 1e-8


def test_contradicted_level_is_not_taught_but_its_tissue_is(tiny, monkeypatch):
    """field_training=agree: pseudo labels keep every tissue probability and lose only levels."""
    from levelfield.anatomy import chain_mass, tissue_mass
    from levelfield.models.system import StudentTeacherSystem
    from levelfield.training.engine import pseudo_labels
    cfg = tiny("levelfield", monkeypatch)
    data, _, _ = build_training_data(cfg)
    batch = torch.utils.data.default_collate([data[i] for i in (0, 11, 13)])
    unlabeled = ~batch["is_labeled"]
    model = StudentTeacherSystem(cfg)
    plain, _ = pseudo_labels(model, batch, unlabeled, cfg, "cpu", False)
    agree, metrics = pseudo_labels(model, batch, unlabeled, cfg, "cpu", True)
    relabel, _ = pseudo_labels(model, batch, unlabeled, tiny("levelfield", monkeypatch, field_training="relabel"), "cpu", True)
    for other in (agree, relabel):
        assert torch.allclose(tissue_mass(other), tissue_mass(plain), atol=1e-5)
    assert 0 < metrics["field_disagreement"] <= 1
    for parity in (0, 1):
        own, field, target = (chain_mass(v)[:, parity::2] for v in (plain, relabel, agree))
        same = own.argmax(1) == field.argmax(1)
        flat = target.amax(1) - target.amin(1) < 1e-6
        assert flat[~same].all() and torch.allclose(target.movedim(1, -1)[same], field.movedim(1, -1)[same], atol=1e-6)


# ------------------------------------------------------------------ data ---

def test_context_comes_from_the_same_unlabeled_case(tiny, monkeypatch):
    cfg = tiny("levelfield", monkeypatch, context_slices=3)
    data, sampler, split = build_training_data(cfg)
    assert split["labeled_cases"] == ["SPIDER_001", "SPIDER_002"] and split["case_disjoint_labeled_unlabeled"]
    opened = []
    from levelfield.data import dataset as module
    original = module._read_transposed
    monkeypatch.setattr(module, "_read_transposed", lambda path, dtype: opened.append(Path(path)) or original(path, dtype))
    for index in range(10, 20):
        opened.clear()
        sample = data[index]
        assert not sample["is_labeled"] and (sample["label"] == -100).all()
        assert all(path.parent.name == "image" for path in opened), "an unlabeled annotation was opened"
        case, own, _ = sample["file_name"].rsplit("_", 2)
        slices = [int(path.name.split("_")[2]) for path in opened[1:]]
        assert all(path.name.startswith(case + "_") for path in opened)
        assert int(own) not in slices and len(set(slices)) == 3
        assert sample["context_offset"].tolist() == [i - int(own) for i in slices]
    # Context never changes the target itself.
    plain, _, _ = build_training_data(tiny("mt", monkeypatch))
    assert torch.equal(plain[12]["image"], data[12]["image"])


# -------------------------------------------------------------- pipeline ---

@pytest.mark.parametrize("name", ARMS)
def test_shipped_config_trains_and_resumes_bit_exactly(name, tiny, monkeypatch, tmp_path):
    whole = run_experiment(tiny(name, monkeypatch, output_dir=str(tmp_path / "whole")), "cpu")
    cfg = tiny(name, monkeypatch, output_dir=str(tmp_path / "split"))
    paused = run_experiment(cfg, "cpu", stop_after=1)
    assert paused["status"] == "paused" and paused["step"] == 1
    resumed = run_experiment(cfg, "cpu", resume=tmp_path / "split/last.pt")
    assert resumed["status"] == "completed"
    for key in ("final_student1_hash", "final_teacher1_hash", "final_validation"):
        assert resumed[key] == whole[key], key
    expected = {"student1", "teacher1"} | ({"student1_local", "teacher1_local"} if name == "levelfield" else set())
    assert set(whole["final_validation"]) == expected
    if name == "levelfield":
        prior = read_json(tmp_path / "whole/field_prior.json")
        assert prior["fitted"] and prior["cases"] == 2 and prior["polynomial_level_agreement"] > 0.95


@pytest.fixture
def study(tiny, monkeypatch, tmp_path):
    for name, arm in (("levelfield", "LevelField"), ("levelfield_nofield", "LevelField-nofield"), ("mt", "MT")):
        root = tmp_path / ("old" if arm == "MT" else "study")
        run_experiment(tiny(name, monkeypatch, max_steps=1, eval_every=1, output_dir=str(root / "pct10" / arm)), "cpu")
    records = []
    for split in ("train", "valid", "test"):
        for path in sorted((Path(load_config(ROOT / "configs/mt.yaml").root_path).parent / "mha" / split / "image").glob("*.mha")):
            image = sitk.ReadImage(str(path))
            digest = hashlib.sha256(sitk.GetArrayFromImage(image).tobytes()).hexdigest()
            geometry = dict(size_xyz=list(image.GetSize()), spacing_xyz_mm=list(image.GetSpacing()),
                            origin_xyz=list(image.GetOrigin()), direction=list(image.GetDirection()))
            records.append(dict(case=path.stem, split=split, converted_image=str(path), verified_geometry=geometry,
                                converted_image_array_sha256=digest, metadata_fields_requiring_correction=[]))
    write_json(tmp_path / "geometry.json", dict(records=records))
    return tmp_path


def test_scoring_pairs_new_arms_with_a_baseline_from_another_study(study):
    from levelfield.cli.score import main
    common = ["--geometry-manifest", str(study / "geometry.json"), "--device", "cpu"]
    main(["--output-dir", str(study / "old"), *common])
    old = study / "old/evaluation/last_valid_offset_linear"
    main(["--output-dir", str(study / "study"), *common, "--baselines", str(old), "--baseline-arms", "pct10/MT"])
    table = (study / "study/evaluation/last_valid_offset_linear/paired.csv").read_text()
    assert "MT,LevelField," in table and "LevelField-nofield,LevelField," in table
    main(["--output-dir", str(study / "study"), *common, "--network", "teacher1_local"])
    result = read_json(study / "study/evaluation/last_valid_offset_linear_teacher1_local/pct10/LevelField/results.json")
    assert result["case_field"] is False and result["counts_match_training_validation"]


def test_study_restarts_a_run_that_died_before_its_first_checkpoint(tiny, monkeypatch, tmp_path):
    from scripts import run_study
    cfg = tiny("mt", monkeypatch, output_dir=str(tmp_path / "pct10/MT"), max_steps=1, eval_every=1)
    write_json(tmp_path / "MT.json", cfg.to_dict())
    write_json(tmp_path / "pct10/MT/config.json", {})
    scores = run_study.train(cfg, tmp_path / "MT.json", "cpu")
    assert set(scores) == {"student1", "teacher1"}
    assert len(list((tmp_path / "pct10").glob("MT.aborted_*"))) == 1


def test_field_check_runs_on_saved_predictions(study, tiny, monkeypatch):
    import sys
    sys.path.insert(0, str(ROOT))
    from levelfield.cli.score import main as score
    from tools import field_check
    score(["--output-dir", str(study / "old"), "--geometry-manifest", str(study / "geometry.json"), "--device", "cpu"])
    monkeypatch.setattr(field_check, "load_config", lambda path: tiny("levelfield", monkeypatch))
    evaluation = study / "old/evaluation/last_valid_offset_linear"
    field_check.main(["--evaluation", str(evaluation), "--arms", "pct10/MT", "--output", str(study / "check"), "--workers", "2"])
    summary = read_json(study / "check/rows.json")["summary"]
    same = ["--evaluation", str(evaluation), "--arms", "pct10/MT", "--workers", "2", "--votes", "pct10/MT"]
    field_check.main([*same, "--output", str(study / "check_votes")])
    assert read_json(study / "check_votes/rows.json")["summary"] == summary       # voting for itself, said explicitly
    assert "Votes of the other slices: saved labels of pct10/MT." in (study / "check_votes/report.md").read_text()
    assert [row["mode"] for row in summary] == ["base", "field", "field_seen", "majority", "vote", "field_gt"]
    report = (study / "check/report.md").read_text()
    assert "Is the curve needed?" in report and "corrected %" in report
    assert "Relabels blocked by field_seen" in report and "| all | pct10/MT | number of levels |" in report
    for row in read_json(study / "check/rows.json")["rows"]:         # union Dice counts exactly the listed levels
        if row["dice_union_present"]:
            extra = row["reference_classes"] * (row["dice"] / row["dice_union_present"] - 1)
            assert extra == pytest.approx(len(row["absent_levels"]), abs=1e-6)
    scored = read_json(evaluation / "pct10/MT/results.json")["overall"]["dice"]
    assert summary[0]["dice"] == pytest.approx(100 * scored)


def test_majority_control_differs_from_the_field_only_by_the_curve():
    import sys
    sys.path.insert(0, str(ROOT))
    from levelfield.models.field import CaseField
    from phantom import make_case
    from tools import field_check
    field, truth = CaseField(), make_case(3)[1]
    wrong = truth.copy()
    wrong[2] = np.where((truth[2] > 0) & (truth[2] != 10) & (truth[2] % 10 < 9), truth[2] + 1, truth[2])
    votes = field_check.votes_of(field, wrong)
    result = field_check.renumber(field, wrong, votes)
    for i in range(len(wrong)):
        others = torch.tensor([j for j in range(len(wrong)) if j != i])
        posterior = field.infer(votes[others][None], (others - i)[None])
        same = field_check.same_strength(field, wrong, i, posterior, field_check.log_one_hot(wrong[i:i + 1]),
                                         field_check.curve_position)
        assert np.array_equal(same, result[i])
    majority = field_check.renumber(field, wrong, votes, "majority")
    numbered = (truth[2] > 0) & (truth[2] != 10)
    assert (wrong[2] != truth[2])[numbered].mean() > 0.9
    assert (majority[2] == truth[2])[numbered].mean() > 0.95      # unlike the weak vote
    levels = field_check.level_changes(wrong, majority, truth)
    assert all(row["wrong_slices"] == (row["corrected"] > 0) for row in levels)


def test_field_seen_never_introduces_a_level_the_other_slices_lack():
    import sys
    sys.path.insert(0, str(ROOT))
    from levelfield.models.field import CaseField
    from phantom import make_case
    from tools import field_check
    field, full = CaseField(), make_case(3)[1]
    top = int(full[full < 10].max())
    truth = np.where((full == top) | (full == top + 10), 0, full)       # the reference stops one level lower
    base = truth.copy()                                                # slice 4 segments it, one number too low
    base[4] = np.where(full[4] == top, top - 1, np.where(full[4] == top + 10, top + 9, base[4]))
    votes = field_check.votes_of(field, base)
    free = field_check.renumber(field, base, votes)
    limited = field_check.renumber(field, base, votes, "field_seen")
    assert np.array_equal(free > 0, limited > 0)
    assert [a["level"] for a in field_check.absent_levels(free, base, truth)]
    assert field_check.absent_levels(limited, base, truth) == []
    blocked = field_check.blocked_relabels(free, limited, truth)
    assert blocked and {b["kind"] for b in blocked} == {"absent"}
    assert {b["kind"] for b in field_check.blocked_relabels(free, limited, full)} == {"correct"}
    changed = limited[4] != base[4]
    assert set(np.unique(limited[4][changed])) <= set(np.unique(np.delete(base, 4, 0)))


def test_votes_can_come_from_another_model():
    import sys
    sys.path.insert(0, str(ROOT))
    from levelfield.models.field import CaseField
    from phantom import make_case
    from tools import field_check
    field, truth = CaseField(), make_case(3)[1]
    numbered = (truth > 0) & (truth != 10)
    wrong = np.where(numbered & (truth % 10 < 9), truth + 1, truth)                # every slice one level off
    own, other = field_check.votes_of(field, wrong), field_check.votes_of(field, truth)
    for rule in ("field", "field_seen", "majority"):
        alone = field_check.renumber(field, wrong, own, rule)
        helped = field_check.renumber(field, wrong, other, rule, truth)
        assert (alone == truth)[numbered].mean() < 0.2 < 0.9 < (helped == truth)[numbered].mean(), rule
        assert np.array_equal(helped > 0, wrong > 0)


def test_curve_rule():
    import sys
    sys.path.insert(0, str(ROOT))
    from tools.field_check import judge_curve

    def verdict(delta):
        rows = [dict(case=str(i), arm="a", mode=mode, dice=0.8 + (d / 100 if mode == "field" else 0))
                for i, d in enumerate(delta) for mode in ("field", "majority")]
        return judge_curve(rows, "a")["verdict"]
    assert verdict([1.0] * 10) == "curve supported"
    assert verdict([0.01, 0.0, 0.02] * 3 + [-0.02, 0.02, 6.0]) == "rests on one case"
    assert verdict([-1.0] * 10) == "curve not needed"
    assert verdict([1.0, -0.9] * 5) == "not shown"


def test_volume_inference_matches_png_validation(study, tmp_path):
    """predict.py starts from the MHA volume, validation from PNGs: same weights, same labels."""
    from levelfield.cli.predict import main
    from levelfield.cli.score import main as score
    score(["--output-dir", str(study / "study"), "--geometry-manifest", str(study / "geometry.json"), "--device", "cpu",
           "--runs", "pct10/LevelField"])
    rows = read_json(study / "geometry.json")["records"]
    case = next(r for r in rows if r["split"] == "valid")
    receipt = main(["--checkpoint", str(study / "study/pct10/LevelField/last.pt"), "--input", case["converted_image"],
                    "--output", str(tmp_path / "out.mha"), "--device", "cpu"])
    assert receipt["case_field"] is True and receipt["annotation_files_read"] == 0
    volume = sitk.GetArrayFromImage(sitk.ReadImage(str(tmp_path / "out.mha")))
    saved = study / f"study/evaluation/last_valid_offset_linear/pct10/LevelField/predictions/{case['case']}.mha"
    assert np.array_equal(volume, sitk.GetArrayFromImage(sitk.ReadImage(str(saved))))


# --------------------------------------------------------- compatibility ---

def test_levelkey_mean_teacher_config_loads_and_other_arms_are_refused(dataset):
    old = dict(schema_version=3, root_path=str(dataset), output_dir="x", method="mean_teacher", slice_context="none",
               reference_condition="none", reference_windows=[2, 1], labelnum=344, amp=False, pseudo_ruler="none")
    cfg = ExperimentConfig.from_dict(old).validate()
    assert (cfg.decoder, cfg.case_field, cfg.decoupled_loss) == ("flat", False, False)
    with pytest.raises(ValueError, match="claud_research"):
        ExperimentConfig.from_dict(dict(old, slice_context="adaptive"))


def test_checkpoint_carries_the_field_prior(tiny, monkeypatch):
    cfg = tiny("levelfield", monkeypatch, max_steps=1, eval_every=1)
    run_experiment(cfg, "cpu")
    model, _, _ = load_model(Path(cfg.output_dir) / "last.pt", "cpu")
    prior = read_json(Path(cfg.output_dir) / "field_prior.json")
    assert int(model.field.prior_fits) == prior["slices"]
    assert np.allclose(model.field.prior_mean.numpy(), prior["mean"])

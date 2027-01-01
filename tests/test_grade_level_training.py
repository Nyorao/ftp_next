"""grade_level in training: loss, routing, cache checks, and a run with it against the same run without it. CPU."""
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from levelkey.config import ExperimentConfig, load_config
from levelkey.data import grade_level as grade
from levelkey.data.tissue_anchor import FAMILY
from levelkey.training.losses import masked_pseudo_loss
from levelkey.utils import file_hash, write_json
from test_smoke import CONFIG_DIR, prepare_assets, run_train_py, shrink, workspace, write_config  # noqa: F401

MAIN = CONFIG_DIR / "reference_joint/seed42/JOINT-pos-TA.yaml"
TISSUE = torch.tensor(FAMILY)


# ------------------------------------------------------------------- loss ---

def pixels():
    """Four pixels: disc 12 -> 13 accepted, vertebra 3 -> 2 accepted, disc 12 -> 13 rejected, background."""
    torch.manual_seed(0)
    label = torch.tensor([[[12, 3, 12, 0]]])
    certainty = torch.tensor([[[.9, .9, .5, .99]]])
    target = ((1 - certainty) / 19)[:, None].expand(-1, 20, -1, -1).clone().scatter_(1, label[:, None], certainty[:, None])
    alt, alpha = torch.tensor([[[13, 2, 13, 0]]]), torch.tensor([[[.4, .5, .4, 0.]]])
    return torch.randn(1, 20, 1, 4), target, alt, alpha


def test_soft_target_is_the_stated_mixture_with_the_old_denominator():
    logits, target, alt, alpha = pixels()
    log_p = logits.log_softmax(1)[0, :, 0]
    base, coverage = masked_pseudo_loss(logits, target)
    soft, soft_coverage = masked_pseudo_loss(logits, target, soft=(alt, alpha, False))
    expected = -(.6 * log_p[12, 0] + .4 * log_p[13, 0] + .5 * log_p[3, 1] + .5 * log_p[2, 1] + .25 * log_p[0, 3]) / 4
    assert soft.item() == pytest.approx(expected.item(), abs=1e-6) and coverage == soft_coverage
    tissue, _ = masked_pseudo_loss(logits, target, soft=(alt, alpha, True))
    disc, bone = log_p[11:, 0].logsumexp(0), log_p[1:10, 1].logsumexp(0)
    expected = -(.6 * log_p[12, 0] + .4 * disc + .5 * log_p[3, 1] + .5 * bone + .25 * log_p[0, 3]) / 4
    assert tissue.item() == pytest.approx(expected.item(), abs=1e-6) and base > 0


def test_only_the_two_level_logits_get_another_gradient():
    logits, target, alt, alpha = pixels()

    def gradient(**options):
        x = logits.clone().requires_grad_()
        masked_pseudo_loss(x, target, **options)[0].backward()
        return x.grad[0, :, 0] * 4                                  # undo the mean over four pixels
    change = gradient(soft=(alt, alpha, False)) - gradient()
    expected = torch.zeros(20, 4)
    expected[12, 0], expected[13, 0], expected[3, 1], expected[2, 1] = .4, -.4, .5, -.5
    assert torch.allclose(change, expected, atol=1e-6)
    tissue = gradient(soft=(alt, alpha, True)) - gradient()
    for pixel, family in ((0, 3), (1, 1)):                          # the tissue as a whole is neither pushed nor pulled
        assert tissue[TISSUE == family, pixel].sum().abs() < 1e-6 and tissue[TISSUE != family, pixel].abs().max() < 1e-6
    assert not tissue[:, 2:].any()


def test_zero_weights_and_empty_batches():
    logits, target, alt, alpha = pixels()
    for only in (False, True):
        results = []
        for soft in (None, (alt, torch.zeros_like(alpha), only)):
            x = logits.clone().requires_grad_()
            loss, _ = masked_pseudo_loss(x, target, soft=soft)
            loss.backward()
            results.append((loss.detach(), x.grad))
        assert torch.equal(results[0][0], results[1][0]) and torch.equal(results[0][1], results[1][1])
        x = logits.clone().requires_grad_()
        loss, _ = masked_pseudo_loss(x, target, keep=torch.zeros(1, 1, 4, dtype=torch.bool), soft=(alt, alpha, only))
        loss.backward()
        assert loss.item() == 0 and x.grad is not None and not x.grad.any()                 # rejected stays rejected
    with pytest.raises(ValueError):
        masked_pseudo_loss(logits, target, soft=(alt[..., :2], alpha[..., :2], False))


def test_a_proposal_acts_only_where_the_teacher_still_says_base_and_a_agrees():
    _, target, _, _ = pixels()
    target = target[..., [0, 0, 0, 0, 1]]                            # the teacher says 12, 12, 12, 12, 3
    base, alt = torch.tensor([[[12, 11, 13, 12, 3]]]), torch.tensor([[[13, 12, 14, 13, 4]]])
    alpha, anchor = torch.full((1, 1, 5), .4), torch.tensor([[[3, 3, 3, 1, -1]]], dtype=torch.int8)
    out, weight, stats = grade.usable_proposals(target, base.byte(), alt.byte(), alpha, anchor)
    assert weight.tolist() == [[[pytest.approx(.4), 0, 0, 0, 0]]] and out.dtype == torch.long
    assert stats == dict(proposed=5, teacher_already_alt=1, teacher_elsewhere=1, not_anchored=2, usable=1)


def test_a_mixed_in_region_keeps_its_donors_proposal():
    from levelkey.training.augment import aligned_cutmix
    torch.manual_seed(1)
    n, size = 4, 16
    label = torch.randint(1, 9, (n, size, size))
    target = torch.full((n, 20, size, size), .1 / 19).scatter_(1, label[:, None], .9)
    alpha = torch.arange(1, n + 1).view(n, 1, 1).expand(n, size, size) / 10.
    seed = next(s for s in range(50) if aligned_cutmix(torch.zeros(n, 1, size, size), target, s, 1., return_routing=True)[3].any())
    _, mixed, donor, mask = aligned_cutmix(torch.zeros(n, 1, size, size), target, seed, 1., return_routing=True)
    alt, moved = (grade.route_proposal(v, donor, mask) for v in (label + 1, alpha))
    assert torch.equal(alt, mixed.argmax(1) + 1)                                            # moves exactly with the target
    inside = mask[:, 0] > 0
    assert all(set(moved[i][inside[i]].tolist()) == {alpha[donor[i], 0, 0].item()} and set(moved[i][~inside[i]].tolist()) == {alpha[i, 0, 0].item()}
               for i in range(n))
    stats = grade.activity(mixed, alt, moved, None, donor, mask, load_config(MAIN), [f"SPIDER_{i:03}_0_1.png" for i in range(n)])
    assert stats["active"] == n * size * size == stats["active_up"] and stats["active_from_donor"] == int(inside.sum())
    assert stats["active_pixels_per_case"] == {f"SPIDER_{i:03}": size * size for i in range(n)}     # credited to the source
    assert stats["alpha_weight_share"] == pytest.approx(moved.mean().item())


# ----------------------------------------------------------------- config ---

def test_config_is_unchanged_when_off_and_strict_when_on():
    cfg = load_config(MAIN)
    assert not any(k.startswith("grade") for k in cfg.to_dict())
    on = dict(grade_level="S", grade_cache="/x", grade_cache_sha256="0" * 64, grade_start_step=8600, labeled_cases=("SPIDER_001",))
    good = replace(cfg, **on).validate()
    assert ExperimentConfig.from_dict(good.to_dict()).validate() == good
    for change in (dict(grade_cache=""), dict(grade_cache_sha256="1"), dict(reference_sampling="random"), dict(pseudo_anchor="none"),
                   dict(detail_outlet=True), dict(labeled_cases=()), dict(grade_level="X"), dict(grade_start_step=-1), dict(grade_level="none")):
        with pytest.raises(ValueError):
            replace(good, **change).validate()
    from levelkey.cli.build_cache import source_base
    assert source_base(good).grade_level == "none"                                          # frozen A never sees it


# -------------------------------------------------------------- whole runs ---

def make_cache(root, cfg, split, proposals, **changes):
    """A sealed table as build_grade_cache.py writes it. proposals {name: (base, alt, alpha)}."""
    (root / "maps").mkdir(parents=True)
    slices = dict.fromkeys(split["unlabeled_files"])
    for name, (base, alt, alpha) in proposals.items():
        path = root / "maps" / f"{name}.npz"
        np.savez_compressed(path, base=base, alt=alt, alpha=alpha)
        slices[name] = file_hash(path)
    write_json(root / "manifest.json", dict(dict(version=grade.VERSION, complete=True, representation="S", seed=cfg.seed, axes="AP,SI",
        image_size=[cfg.image_size] * 2, unlabeled_files=split["unlabeled_files"], slices=slices, snapshot=dict(step=0),
        reference_teacher_sha256=file_hash(cfg.reference_teacher), geometry_manifest_sha256="g" * 64), **changes))
    return replace(cfg, grade_level="S", grade_cache=str(root), grade_cache_sha256=file_hash(root / "manifest.json"), grade_start_step=1)


def everywhere(size, rng, alpha):
    """Every pixel proposes something, half of it on vertebrae."""
    base = rng.integers(1, 9, (size, size)).astype(np.uint8) + 10 * rng.integers(0, 2, (size, size)).astype(np.uint8)
    values = np.full((size, size), alpha, np.float32)
    return (base, base + 1, values) if alpha else (np.zeros_like(base), np.zeros_like(base), values)


@pytest.fixture
def study(workspace, monkeypatch):  # noqa: F811
    """A tiny fixed-reference LevelKey protocol with its frozen A, cache and split."""
    from levelkey.data.dataset import build_training_data
    from unittest import mock
    from test_smoke import fake_geometry
    tmp, data = workspace

    def geometry(dataset, path):
        positions, receipt = fake_geometry(dataset, path)
        return positions, dict(receipt, manifest_sha256="g" * 64)
    with mock.patch("levelkey.data.case_context.verify_dataset_geometry", side_effect=geometry):
        cfg = shrink(load_config(MAIN), data, tmp / "off")
        cfg = replace(prepare_assets(replace(cfg, labeled_cases=("SPIDER_001",), max_steps=4, eval_every=4), tmp), cutmix_probability=1.)
        yield tmp, cfg, build_training_data(cfg)[2]


def run(cfg, tmp, name, **options):
    from levelkey.training.engine import run_experiment
    cfg = replace(cfg, output_dir=str(tmp / name)).validate()
    result = run_experiment(cfg, "cpu", **options)
    rows = [json.loads(line) for line in (tmp / name / "metrics.jsonl").read_text().splitlines()]
    return result, [r for r in rows if r["kind"] == "train"]


def test_all_zero_table_trains_exactly_like_no_table(study):
    tmp, cfg, split = study
    zero = make_cache(tmp / "zero", cfg, split, {n: everywhere(32, np.random.default_rng(0), 0) for n in split["unlabeled_files"][:2]})
    (off, off_rows), (on, on_rows) = run(cfg, tmp, "off"), run(zero, tmp, "on")
    assert "grade_level" not in json.loads((tmp / "off/config.json").read_text()) and "grade_level" not in json.loads((tmp / "off/split.json").read_text())
    grades = [r.pop("grade", None) for r in on_rows]
    assert off_rows == on_rows and off["final_validation"] == on["final_validation"]
    assert [off[k] for k in ("final_student1_hash", "final_teacher1_hash")] == [on[k] for k in ("final_student1_hash", "final_teacher1_hash")]
    assert grades[0] is None and all(g["active"] == 0 for g in grades[1:])                  # step 1 comes before the start


@pytest.mark.parametrize("arm", ["S", "tissue-only"])
def test_active_table_starts_on_time_resumes_exactly_and_is_not_needed_afterwards(arm, study, monkeypatch):
    import shutil
    from levelkey.inference.predictor import load_single_network
    from levelkey.training.engine import load_model
    tmp, cfg, split = study
    rng = np.random.default_rng(0)
    on = make_cache(tmp / "table", cfg, split, {n: everywhere(32, rng, .4) for n in split["unlabeled_files"]})
    on = replace(on, grade_level=arm)
    _, off_rows = run(cfg, tmp, "off")
    whole, rows = run(on, tmp, "whole")
    assert off_rows[0] == rows[0] and "grade" not in rows[0]                                # identical up to the start
    assert sum(r["grade"]["active"] for r in rows[1:]) > 0 and off_rows[-1]["loss"] != rows[-1]["loss"]
    first = rows[1]
    assert first["selected_pixels_s1"] == off_rows[1]["selected_pixels_s1"] and first["supervised_s1"] == off_rows[1]["supervised_s1"]
    run(on, tmp, "parts", stop_after=2)
    run_train_py(monkeypatch, "--resume", tmp / "parts/last.pt", "--device", "cpu")
    parts = json.loads((tmp / "parts/result.json").read_text())
    assert parts["final_teacher1_hash"] == whole["final_teacher1_hash"] and parts["final_student1_hash"] == whole["final_student1_hash"]
    shutil.rmtree(tmp / "table")
    model, loaded, _ = load_model(tmp / "whole/last.pt", "cpu")
    assert loaded.grade_level == arm and not any("grade" in k for k in model.state_dict())
    load_single_network(tmp / "whole/last.pt", "cpu")
    from levelkey.cli.evaluate import main as evaluate
    monkeypatch.setattr("sys.argv", ["evaluate.py", "--checkpoint", str(tmp / "whole/last.pt"), "--device", "cpu"])
    evaluate()


def test_other_tables_and_damaged_files_are_refused(study):
    from levelkey.data.dataset import build_training_data
    tmp, cfg, split = study
    name, rng = split["unlabeled_files"][0], np.random.default_rng(0)
    maps = {name: everywhere(32, rng, .4)}
    for i, changes in enumerate((dict(seed=7), dict(image_size=[64, 64]), dict(representation="T"), dict(complete=False), dict(axes="SI,AP"),
                                 dict(reference_teacher_sha256="0" * 64), dict(geometry_manifest_sha256="0" * 64), dict(snapshot=dict(step=2)),
                                 dict(unlabeled_files=split["unlabeled_files"][::-1]))):
        with pytest.raises(ValueError):
            build_training_data(make_cache(tmp / f"bad{i}", cfg, split, maps, **changes))
    on = make_cache(tmp / "good", cfg, split, maps)
    with pytest.raises(ValueError, match="pinned"):
        build_training_data(replace(on, grade_cache_sha256="0" * 64))
    training, _, manifest = build_training_data(on)
    assert manifest["grade_level"]["train_only"] is True
    index = training.slices.names.index(name)
    assert training[index]["grade_alpha"].any() and not training[index + 1]["grade_alpha"].any() and not training[0]["grade_alpha"].any()
    build = lambda: build_training_data(on)[0]
    path = tmp / f"good/maps/{name}.npz"
    path.write_bytes(path.read_bytes()[:-1] + b"x")
    with pytest.raises(ValueError, match="changed"):
        build()[index]
    path.unlink()
    with pytest.raises(FileNotFoundError):
        build()[index]
    base, alt, alpha = maps[name]
    for wrong in ((base, base + 2, alpha), (np.full_like(base, 9), np.full_like(base, 10), alpha), (base, alt, alpha + .2), (base, alt, alpha * 0),
                  (base.astype(np.int64), alt, alpha), (base[:8], alt[:8], alpha[:8])):
        with pytest.raises(ValueError):
            grade.check_maps("x", *wrong, (32, 32))


def test_maps_move_with_the_target(study):
    from levelkey.data.dataset import build_training_data
    tmp, cfg, split = study
    base = np.ones((32, 32), np.uint8)
    base[8:20, 4:24] = 5
    maps = {n: (base, base + 1, np.full((32, 32), .4, np.float32)) for n in split["unlabeled_files"]}
    plain, graded = build_training_data(cfg)[0], build_training_data(make_cache(tmp / "table", cfg, split, maps))[0]
    slices, padded = graded.slices, 0
    for epoch in (0, 3):
        plain.set_epoch(epoch); graded.set_epoch(epoch)
        for index in range(len(graded)):
            old, new = plain[index], graded[index]
            for key, value in old.items():
                assert torch.equal(value, new[key]) if torch.is_tensor(value) else value == new[key], key
            if new["is_labeled"]:
                assert not new["grade_base"].any() and not new["grade_alpha"].any()
                continue
            _, warped = slices._geometry(torch.zeros(1, 32, 32), torch.from_numpy(base).long(), index)
            assert torch.equal(new["grade_base"].long(), warped) and torch.equal(new["grade_alpha"] > 0, warped > 0)
            padded += int((warped == 0).sum())
    assert padded > 0

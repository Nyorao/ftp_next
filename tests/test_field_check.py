"""tools/field_check.py and the case field it uses, on synthetic spines."""
import json

import numpy as np
from PIL import Image
import pytest
import SimpleITK as sitk
import torch
from torch.nn import functional as F

from levelkey.utils import write_json
from tools import field_check
from tools.case_count import POSITION, count_audit, count_case
from tools.case_field import (
    CANAL_CLASS, CHAIN_CLASS, CLASS_TISSUE, CaseField, chain_mass, compose, decide, decompose, tissue_mass,
)


def make_case(seed, size=96, slices=9, levels=(6, 8), arch=True):
    """Return images [slices, size, size] uint8 and labels [slices, size, size] uint8."""
    rng = np.random.default_rng(seed)
    count = int(rng.integers(levels[0], levels[1] + 1))
    caudal = size * rng.uniform(0.80, 0.93)                      # row of the L5/S1 disc
    pitch = size * rng.uniform(0.105, 0.125) * np.linspace(1.12, 0.88, count + 1)
    middle, bow = size * rng.uniform(0.36, 0.46), size * rng.uniform(-0.05, 0.05)
    tilt = rng.uniform(-0.35, -0.15) * np.linspace(1, -0.6, count + 1)
    scoliosis = rng.uniform(-0.25, 0.25)
    rows, cols = np.mgrid[:size, :size].astype(float)
    images, labels = [], []
    for index in range(slices):
        lateral = (index - (slices - 1) / 2) / ((slices - 1) / 2)
        label = np.zeros((size, size), np.uint8)
        width = size * 0.13 * np.sqrt(max(0.0, 1 - 0.75 * lateral ** 2))
        edge = caudal + scoliosis * lateral * pitch[0]
        centres = []
        for level in range(count):
            fraction = level / max(1, count - 1)
            ap = middle + bow * np.sin(np.pi * fraction)
            slope = tilt[level]
            disc, body = 0.26 * pitch[level], 0.74 * pitch[level]
            local = rows + slope * (cols - ap)
            across = np.abs(cols - ap) <= width
            label[across & (local <= edge) & (local > edge - disc)] = 11 + level
            label[across & (local <= edge - disc) & (local > edge - disc - body)] = 1 + level
            centres.append((edge - disc - body / 2, ap, slope))
            edge -= disc + body
        if abs(lateral) < 0.5:
            behind = middle + width + size * 0.05
            wave = bow * np.sin(np.pi * np.clip((caudal - rows) / (caudal - edge), 0, 1))
            label[(np.abs(cols - behind - wave) <= size * 0.035) & (rows > edge) & (rows < caudal + 4)
                  & (label == 0)] = CANAL_CLASS
        if arch and abs(lateral) < 0.9:
            for level, (row, ap, _) in enumerate(centres):       # spinous / articular process
                centre = (row + 0.45 * pitch[level], ap + width + size * 0.16)
                blob = ((rows - centre[0]) / (0.27 * pitch[level])) ** 2 + ((cols - centre[1]) / (size * 0.06)) ** 2
                label[(blob <= 1) & (label == 0)] = 1 + level
        tissue = np.zeros((size, size))
        tissue[(label >= 1) & (label <= 9)] = 110
        tissue[label == CANAL_CLASS] = 190
        tissue[label >= 11] = 60 + 30 * rng.random()
        sacrum = (rows + tilt[0] * (cols - middle) > caudal + 1) & (np.abs(cols - middle - 3) < width) & (label == 0)
        tissue[sacrum] = 230 * max(0.0, 1 - 1.4 * abs(lateral)) + 30
        noise = rng.normal(0, 14, (size, size))
        images.append(np.clip(tissue + 25 + noise, 0, 255).astype(np.uint8))
        labels.append(label)
    return np.stack(images), np.stack(labels)


def one_hot(labels):
    return F.one_hot(torch.from_numpy(labels.astype(np.int64)).transpose(-1, -2), 20).movedim(-1, 1).float()


@pytest.fixture(scope="module")
def field():
    model, rows, groups = CaseField(), [], []
    for seed in range(100, 108):
        votes = model.pool(chain_mass(one_hot(make_case(seed)[1])))
        keep = votes.sum((1, 2)) > 4
        rows.append(model.fit_one(votes[keep]))
        groups += [seed] * int(keep.sum())
    assert model.set_prior(torch.cat(rows), groups)
    return model


def leave_one_out(field, probabilities):
    index = torch.arange(len(probabilities))
    dz = index[None] - index[:, None]
    votes = field.pool(chain_mass(probabilities))
    return field.infer(votes[None].expand(len(index), -1, -1, -1), dz, dz != 0)


def shift_levels(one, amount):
    """Move every numbered class of a [20,H,W] map by `amount` levels."""
    moved = one.clone()
    moved[list(CHAIN_CLASS)] = one[list(CHAIN_CLASS)].roll(2 * amount, 0)
    return moved


def test_exact_votes_reproduce_every_level(field):
    truth = one_hot(make_case(7)[1])
    blank = truth * 0.98 + 0.02 / 20                            # tissue known, levels known
    tissue, _ = decompose(blank.log())
    unknown = compose(tissue, torch.zeros(len(truth), 18, 96, 96))   # tissue known, levels erased
    result = field.number(unknown, leave_one_out(field, truth))
    numbered = truth[:, 0] + truth[:, 10] == 0
    assert (result.argmax(1) == truth.argmax(1))[numbered].float().mean() > 0.985


def test_contradicting_slice_is_corrected_and_consensus_is_kept(field):
    truth = one_hot(make_case(8)[1])
    wrong = truth.clone()
    wrong[3] = shift_levels(truth[3], 1)
    posterior = leave_one_out(field, wrong)
    result = field.number((wrong * 0.98 + 0.001).log(), posterior).argmax(1)
    labels = truth.argmax(1)
    numbered = (labels != 0) & (labels != 10)
    assert (wrong.argmax(1) == labels)[3][numbered[3]].float().mean() == 0
    assert (result == labels)[3][numbered[3]].float().mean() > 0.98
    assert (result == labels)[numbered].float().mean() > 0.98
    # The slice that disagrees raises the outlier share seen by the others, not by itself.
    assert posterior["outlier"][3] < posterior["outlier"][[0, 1, 2, 4, 5]].min()


def test_field_never_changes_tissue(field):
    torch.manual_seed(1)
    logits = (3 * F.avg_pool2d(torch.randn(6, 20, 100, 100), 5, 1)).log_softmax(1)
    result = field.number(logits, leave_one_out(field, one_hot(make_case(9, slices=6)[1])))
    assert torch.allclose(tissue_mass(result.exp()), tissue_mass(logits.exp()), atol=1e-5)
    before, after = (torch.stack([decide(p, True) for p in v.exp()]) for v in (logits, result))
    tissue = torch.tensor(CLASS_TISSUE)
    assert not torch.equal(before, after)
    assert torch.equal(tissue[before], tissue[after]), "the predicted tissue map moved"


def test_no_context_means_no_change(field):
    logits = torch.randn(2, 20, 96, 96).log_softmax(1)
    votes = torch.zeros(2, 3, 144, 18)
    empty = field.number(logits, field.infer(votes, torch.ones(2, 3)))
    assert torch.allclose(empty, logits, atol=1e-5)
    votes = field.pool(chain_mass(one_hot(make_case(9)[1])))[None, :3].expand(2, -1, -1, -1)
    masked = field.infer(votes, torch.ones(2, 3), torch.zeros(2, 3, dtype=torch.bool))
    assert torch.allclose(field.number(logits, masked), logits, atol=1e-5)


def test_context_order_does_not_matter_and_padding_is_ignored(field):
    votes = field.pool(chain_mass(one_hot(make_case(10)[1])))[None, :5]
    dz, order = torch.tensor([[-2, -1, 1, 2, 3]]), torch.tensor([3, 0, 4, 2, 1])
    first = field.infer(votes, dz)
    second = field.infer(votes[:, order], dz[:, order])
    padded = field.infer(torch.cat((votes, votes[:, :2] * 7), 1), torch.cat((dz, dz[:, :2]), 1),
                         torch.arange(7)[None] < 5)
    for other in (second, padded):
        assert torch.allclose(first["theta"], other["theta"], atol=1e-8)
        assert torch.allclose(first["outlier"], other["outlier"], atol=1e-10)


def test_consistent_context_wins_even_if_wrong(field):
    """Documented limit: the field follows the majority of the case, right or wrong."""
    truth = one_hot(make_case(8)[1])
    wrong = torch.stack([one if i == 4 else shift_levels(one, 1) for i, one in enumerate(truth)])
    result = field.number((wrong * 0.98 + 0.001).log(), leave_one_out(field, wrong)).argmax(1)[4]
    labels = truth.argmax(1)[4]
    inner = (labels >= 2) & (labels <= 5)
    assert (result == labels)[inner].float().mean() < 0.5


def test_field_has_no_trainable_parameter(field):
    assert not list(field.parameters())


# ---------------------------------------------------------- field_check.py ---

def test_majority_control_differs_from_the_field_only_by_the_curve():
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
    def verdict(delta):
        rows = [dict(case=str(i), arm="a", mode=mode, dice=0.8 + (d / 100 if mode == "field" else 0))
                for i, d in enumerate(delta) for mode in ("field", "majority")]
        return field_check.judge_curve(rows, "a")["verdict"]
    assert verdict([1.0] * 10) == "curve supported"
    assert verdict([0.01, 0.0, 0.02] * 3 + [-0.02, 0.02, 6.0]) == "rests on one case"
    assert verdict([-1.0] * 10) == "curve not needed"
    assert verdict([1.0, -0.9] * 5) == "not shown"


def write_study(root):
    """Two labelled training cases as PNGs, two valid references and two arms of saved predictions."""
    png = root / "slice_png_order"
    names = []
    for split, seeds in (("train", (1, 2)), ("valid", (3, 4))):
        for folder in ("image", "label"):
            (png / split / folder).mkdir(parents=True)
        (root / "mha" / split / "label").mkdir(parents=True)
        for seed in seeds:
            images, labels = make_case(seed)
            for index in range(len(labels)):
                name = f"SPIDER_{seed:03d}_{index}_{len(labels)}.png"
                Image.fromarray(images[index]).save(png / split / "image" / name)
                Image.fromarray(labels[index].astype(np.uint16)).save(png / split / "label" / name)
                names += [name] * (split == "train")
            if split == "valid":
                volume = np.moveaxis(labels, 0, 2)
                write = lambda array, path: sitk.WriteImage(sitk.GetImageFromArray(array), str(path))
                write(volume, root / "mha/valid/label" / f"SPIDER_{seed:03d}.mha")
                wrong = volume.copy()
                numbered = (volume[..., 2] > 0) & (volume[..., 2] != 10) & (volume[..., 2] % 10 < 9)
                wrong[..., 2][numbered] += 1
                for arm, array in (("A", volume), ("JOINT-pos-TA", wrong)):
                    folder = root / "evaluation/pct10" / arm / "predictions"
                    folder.mkdir(parents=True, exist_ok=True)
                    write(array, folder / f"SPIDER_{seed:03d}.mha")
    (root / "splits").mkdir()
    write_json(root / "splits/pct10.json", dict(labeled_cases=["SPIDER_001", "SPIDER_002"], labeled_files=names))
    return png


def test_check_runs_on_saved_predictions(tmp_path):
    png = write_study(tmp_path)
    same = ["--evaluation", str(tmp_path / "evaluation"), "--arms", "pct10/JOINT-pos-TA", "--root-path", str(png), "--workers", "1"]
    field_check.main([*same, "--output", str(tmp_path / "own")])
    field_check.main([*same, "--output", str(tmp_path / "votes"), "--votes", "pct10/A"])
    result = json.loads((tmp_path / "own/rows.json").read_text())
    summary = {row["mode"]: row for row in result["summary"]}
    assert tuple(summary) == field_check.MODES and result["prior"]["cases"] == 2
    assert summary["field"]["dice"] > summary["base"]["dice"] + 5 and summary["field"]["wrong_level"] < 1
    for row in result["rows"]:                                    # union Dice counts exactly the listed levels
        extra = row["reference_classes"] * (row["dice"] / row["dice_union_present"] - 1)
        assert extra == pytest.approx(len(row["absent_levels"]), abs=1e-6)
    report = (tmp_path / "own/report.md").read_text()
    for heading in ("Is the curve needed?", "Paired differences", "blocked by field_seen", "reference of the case lacks",
                    "Does counting help?"):
        assert heading in report
    assert "Votes of the other slices: saved labels of pct10/A." in (tmp_path / "votes/report.md").read_text()
    with pytest.raises(SystemExit):                               # never overwrites a report
        field_check.main([*same, "--output", str(tmp_path / "own")])


def test_prior_needs_the_matching_label_budget(tmp_path):
    png = write_study(tmp_path)
    write_json(tmp_path / "other.json", dict(labeled_cases=["SPIDER_001"], labeled_files=["SPIDER_001_0_9.png"]))
    with pytest.raises(ValueError, match="does not match"):
        field_check.labelled_slices(png, tmp_path / "other.json")


# ---------------------------------------------------------- case_count.py ---

def moved(label, chosen, steps):
    """Labels whose chain positions selected by chosen(position) move by whole levels."""
    position = POSITION[label]
    target = np.clip(position + 2 * steps, position % 2, 16 + position % 2)
    return np.where((position >= 0) & chosen(position), np.array(CHAIN_CLASS)[target], label)


def network_layout(seed):
    return make_case(seed)[1].transpose(0, 2, 1)                 # [slices, AP, SI] as to_slices returns


ERRORS = {
    "none": lambda t: t,
    "level repeated, the rest one too low (as in 170)": lambda t: moved(t, lambda p: p >= 7, -1),
    "one vertebra three levels off (as in 126)": lambda t: moved(t, lambda p: p == 5, 3),
    "repeated level and the disc between is missed": lambda t: np.where(t == 14, 0, moved(t, lambda p: p >= 7, -1)),
    "two touching vertebrae with one number": lambda t: np.where(t == 14, 3, moved(t, lambda p: p >= 7, -1)),
    "a missed vertebra": lambda t: np.where(t == 4, 0, t),
    "the lowest disc is missed": lambda t: np.where(t == 11, 0, t),
}


@pytest.mark.parametrize("error", ERRORS)
@pytest.mark.parametrize("start", ["network", "end"])
def test_counting_recovers_the_chain(error, start):
    for seed in (0, 1, 4, 8):
        truth = network_layout(seed)
        audit = count_audit(count_case(ERRORS[error](truth), (1.0, 1.0), start)[1], truth)
        assert audit["counted"] == audit["structures"] > 80, seed


def test_counting_leaves_consistent_labels_alone():
    truth = network_layout(4)
    counted, _ = count_case(truth, (1.0, 1.0))
    assert np.array_equal(counted, np.where(truth == 10, 0, truth))
    counted, _ = count_case(moved(truth, lambda p: p >= 7, -1), (1.0, 1.0))
    assert np.isin(counted[counted != truth], [0]).mean() > 0.95  # no vote rather than a wrong one


def test_counting_limits():
    truth = network_layout(1)
    whole = moved(truth, lambda p: p >= 0, 1)                    # every slice one level off, start included
    network, end = (count_audit(count_case(whole, (1.0, 1.0), s)[1], truth) for s in ("network", "end"))
    assert network["counted"] == 0 and end["counted"] == end["structures"]
    extra = truth.copy()                                         # a false vertebra below L5/S1
    for plane in extra:
        ap, si = np.nonzero(plane == 11)
        plane[int(ap.mean()) - 6:int(ap.mean()) + 6, si.max() + 1:si.max() + 8] = 1
    network, end = (count_audit(count_case(extra, (1.0, 1.0), s)[1], truth) for s in ("network", "end"))
    assert network["counted"] == network["structures"] and end["counted"] < 0.2 * end["structures"]


def test_counting_uses_millimetres_and_survives_empty_predictions():
    truth = network_layout(4)
    stretched = truth.repeat(2, axis=2)                          # SI voxels half as large
    audit = count_audit(count_case(stretched, (0.5, 1.0))[1], stretched)
    assert audit["counted"] == audit["structures"]
    for empty in (np.zeros_like(truth), np.where(truth == 10, 10, 0), np.where(truth == 3, 3, 0)):
        counted, _ = count_case(empty, (1.0, 1.0))
        assert not counted[empty == 0].any()


def test_count_mode_fixes_a_repeated_level_that_the_field_keeps(field):
    truth = network_layout(4)
    wrong = moved(truth, lambda p: p >= 7, -1)
    numbered = POSITION[truth] >= 0
    follow = field_check.renumber(field, wrong, field_check.votes_of(field, wrong))
    counted, _ = count_case(wrong, (1.0, 1.0))
    result = field_check.renumber(field, wrong, field_check.votes_of(field, counted), "field", counted)
    assert np.array_equal(result > 0, wrong > 0)
    assert (follow == truth)[numbered].mean() < 0.6 < 0.9 < (result == truth)[numbered].mean()


def test_count_rule():
    def passed(count, union=0.0):
        rows = [dict(case=str(i), arm="a", mode=mode, dice=0.8 + (d / 100 if mode == "count" else 0),
                     dice_union_present=0.7 + (union / 100 if mode == "count" else 0))
                for i, d in enumerate(count) for mode in ("base", "field", "count")]
        return field_check.judge_count(rows, "a")["passed"]
    assert passed([5.0, 0.1, -2.0]) and not passed([5.0, -2.0, -2.0]) and not passed([0.5, -0.9, 0.1])
    assert not passed([5.0, 0.1, 0.1], union=-0.1)

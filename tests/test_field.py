"""The coordinate field and the parity decoder: the properties README and paper text rely on."""
import numpy as np
import pytest
import torch
from torch.nn import functional as F

from levelfield.anatomy import (
    CHAIN_CLASS, CLASS_TISSUE, DISC_POSITIONS, VERTEBRA_POSITIONS, chain_mass, compose, decompose, tissue_mass,
)
from levelfield.data.volume import CLASS_NAMES
from levelfield.evaluation.upsample import decide
from levelfield.models.field import CaseField
from levelfield.models.parity import ParityUNet, linear_matrix
from levelfield.models.unet import UNet
from phantom import make_case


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


def test_chain_order_is_the_anatomical_order():
    assert [CLASS_NAMES[c] for c in CHAIN_CLASS[:5]] == [
        "L5/S1 disc", "L5 vertebra", "L4/L5 disc", "L4 vertebra", "L3/L4 disc"]
    assert CLASS_NAMES[CHAIN_CLASS[-1]] == "T9 vertebra" and CLASS_NAMES[CHAIN_CLASS[-2]] == "T9/T10 disc"
    assert sorted(CHAIN_CLASS) == [c for c in range(1, 20) if c != 10]
    assert {CLASS_TISSUE[CHAIN_CLASS[s]] for s in VERTEBRA_POSITIONS} == {1}
    assert {CLASS_TISSUE[CHAIN_CLASS[s]] for s in DISC_POSITIONS} == {3}


def test_chain_mass_follows_chain_class():
    p = torch.randn(2, 20, 3, 3)
    assert torch.equal(chain_mass(p), p[:, list(CHAIN_CLASS)])


def test_compose_and_decompose_are_inverse():
    logits = torch.randn(2, 20, 6, 5).log_softmax(1)
    assert torch.allclose(compose(*decompose(logits)), logits, atol=1e-5)


def test_level_logits_cannot_move_tissue():
    tissue = torch.randn(1, 4, 8, 8).log_softmax(1)
    a, b = (compose(tissue, torch.randn(1, 18, 8, 8) * 5).exp() for _ in range(2))
    assert torch.allclose(tissue_mass(a), tissue_mass(b), atol=1e-6)
    assert torch.allclose(a.sum(1), torch.ones(1, 8, 8), atol=1e-5)


def test_parity_unet_shares_the_baseline_initialization():
    torch.manual_seed(0)
    flat = UNet(20, 4, 16)
    torch.manual_seed(0)
    parity = ParityUNet(20, 4, 16)
    for name, value in flat.state_dict().items():
        if name.startswith(("encoders", "decoders")):
            assert torch.equal(value, parity.state_dict()[name])
    output = parity(torch.randn(2, 1, 64, 64))
    assert output.shape == (2, 20, 64, 64)
    assert torch.allclose(output.exp().sum(1), torch.ones(2, 64, 64), atol=1e-5)


def test_linear_matrix_equals_interpolate():
    x = torch.randn(1, 3, 8, 8)
    ours = linear_matrix(8, 64) @ x @ linear_matrix(8, 64).T
    assert torch.allclose(ours, F.interpolate(x, scale_factor=8, mode="bilinear", align_corners=False), atol=1e-5)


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

"""Supervised AP alignment uses training-fold cases and a frozen text bank."""
import numpy as np
import pytest
import torch

from tools import train_row_alignment as align


def test_ap_signs_need_visible_unambiguous_anchor():
    mask = np.zeros((4, 200), dtype=int)
    mask[:, 85:92] = 1
    mask[:, 96:106] = 10
    mask[:, 110:120] = 9
    mask[0, 80:83] = 11
    mask[1, 65] = 10
    mask[2, 85:92] = 0
    mask[3, 96:106] = 0
    x = [4, 75, 81, 87, 100, 115]
    grid = np.array([[[i, j] for j in x] for i in range(len(mask))])
    classes, signs = align.targets(mask, grid, np.ones(2))
    assert classes[0].tolist() == [-1, 0, 3, 1, 2, -1]
    assert signs[0, 2:].tolist() == [[0, 0, 1], [1, 0, 0], [0, 1, 0], [-1, 0, 0]]
    assert classes[2, 4] == -1 and not signs[2, 4].any()
    assert (classes[[1, 3]] == -1).all() and not signs[[1, 3]].any()


def sample():
    rng = np.random.default_rng(7)
    names = np.eye(8, dtype=np.float32)[:4]
    rel = np.eye(8, dtype=np.float32)[4:]
    rel[0] = 0
    bank = dict(name=names, rel=rel)
    classes = np.tile(np.arange(4), (4, 1))
    truth = np.eye(4)[classes]
    data = {c: dict(features=rng.normal(size=(4,4,8)).astype(np.float32), classes=classes,
                    signs=truth[..., 1:], truth=truth) for c in 'abc'}
    return data, bank


def test_no_held_out_features_or_labels_in_fit():
    data, bank = sample()
    splits = list(align.folds(data))
    assert splits == [('a', ['b', 'c']), ('b', ['a', 'c']), ('c', ['a', 'b'])]
    with pytest.raises(ValueError):
        list(align.folds(['a', 'a']))
    model, _ = align.fit(data, splits[0][1], bank, 5., 'cpu', steps=3)
    data['a'] = None
    other, _ = align.fit(data, splits[0][1], bank, 5., 'cpu', steps=3)
    for k,v in model.state_dict().items():
        assert torch.equal(v, other.state_dict()[k])
    assert model.delta.weight.abs().sum() > 0


def test_only_relationship_changes():
    data, bank = sample()
    model, _ = align.fit(data, ['a','b'], bank, 5., 'cpu', steps=2)
    base = {key: np.full((4,4,4), .25) for key in ('T0','T1','T2','T3','neutral','joint','uniform')}
    scores = align.predict(model, data['c']['features'], base)
    for k in base:
        assert np.array_equal(base[k], scores[k]) == (k not in ('T2','T3'))
    assert np.array_equal(scores['frozen'], base['T3'])
    np.testing.assert_allclose(3*scores['T3']-2*base['T1'], 2*scores['T2']-base['T0'])
    np.testing.assert_allclose(scores['T3'].sum(-1),1.)


def test_cache_rejects_changes_to_the_original_response():
    rel = np.zeros((4,512))
    features = np.zeros((28,28,512))
    scores = {k:np.full((28,28,4),.25) for k in ('T0','T1','T2','T3')}
    assert align.cache.check_baseline(features, {'rel':rel}, 42., scores) == 0.
    scores['T3'][0,0,1] += .01
    with pytest.raises(ValueError):
        align.cache.check_baseline(features, {'rel':rel}, 42., scores)

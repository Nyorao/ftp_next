"""Small label and attention fixtures for the K2 validation diagnostic."""
import numpy as np
import pytest

from tools.probe_k2_row_attention import G, N, cell_labels, matched_rows, measure, project, tissue_logits


def test_cells_are_ap_major_and_preserve_partial_pixels():
    label = np.zeros((2*G, 3*G), dtype=np.uint16)
    label[2:4, 9:12] = 10
    label[2, 9] = 11
    gt = cell_labels(label)
    np.testing.assert_allclose(gt.sum(1), 1)
    assert gt[3*G+1, 10] == pytest.approx(5/6)
    assert gt[3*G+1, 11] == pytest.approx(1/6)
    assert gt[G+3, 0] == 1


def test_same_and_window_are_separate_and_preserve_each_head():
    height = np.arange(N) % G
    rows = np.maximum(0, height-2)[:, None] + np.arange(5)[None, :]
    legal = (rows < G) & (np.abs(rows-height[:, None]) <= 2)
    keys = rows.clip(max=G-1)[:, :, None] + G*np.arange(G)
    # Give each head a different row profile. Shift only the same-row AP distribution.
    mass = (1+np.arange(4)[:, None, None]*np.arange(5)) * legal[None, :, :]
    mass = mass / mass.sum(-1, keepdims=True)
    before = np.repeat(mass[..., None]/G, G, axis=-1)
    after = before.copy()
    center = rows == height[:, None]
    after[:, center] = 0
    after[:, center, 3] = mass[:, center]
    ref = np.eye(20)[np.where(np.arange(N)//G == 3, 10, 0)]
    w = np.stack([before, after]).reshape(2, 4, N, 5*G)
    same, window, err = project(w, keys.reshape(N, -1), legal.repeat(G, axis=1), ref)
    assert err < 1e-12
    np.testing.assert_allclose(same[0, :, 10], 1/G)
    np.testing.assert_allclose(same[1, :, 10], 1)
    expected = mass[:, center].mean(0)
    np.testing.assert_allclose(window[1, :, 10], expected + (1-expected)/G)
    np.testing.assert_allclose(window[0, :, 10], 1/G)


def test_area_weighting_and_rows_without_candidate():
    q = np.array([[.75, .25, 1.]])
    shares = np.array([[[[.9, .1], [.7, .3], [1., 0.]],
                        [[.5, .5], [.9, .1], [1., 0.]]]])
    row = measure('example', 'all', 'same', 'bone', 1, q, shares)
    assert row['eligible_pct'] == pytest.approx(50)
    assert row['before_pct'] == pytest.approx(15)
    assert row['after_pct'] == pytest.approx(40)
    assert row['improved_query_pct'] == pytest.approx(75)
    assert measure('example', 'all', 'window', 'bone', 1, q, shares, False)['delta_pp'] == pytest.approx(12.5)


def test_pairing_holds_both_rows_fixed_and_excludes_reference():
    gt = np.zeros((2, N, 20))
    gt[:, 2, 10] = gt[:, G+2, 11] = 1
    gt[1, 3, 10] = gt[1, G+3, 11] = 1  # absent on reference
    same = np.zeros((2, 2, N, 20))
    same[:, 0, :, 10] = .1
    same[:, 1, 2, 10] = .2
    same[:, 1, G+2, 10] = .3
    logits = np.zeros((N, G))
    # At height 2, key AP=0 belongs to canal, AP=1 to disc.
    logits[2, :2] = [3., 4.]
    logits[G+2, :2] = [5., 7.]
    means = tissue_logits(logits, gt[0])
    results = list(matched_rows('example', dict(gt=gt, same=same, ref=0,
                                                same_tissue_logits=np.stack((means, means)))))
    rows = {r['subset']: r for r in results if r['target'] == 'canal'}
    assert rows['all']['pairs'] == 2 and rows['nonself']['pairs'] == 1
    assert rows['nonself']['own_advantage_pp'] == pytest.approx(-10)
    assert rows['nonself']['own_logit_margin'] == pytest.approx(-1.)
    assert next(r for r in results if r['target']=='disc')['own_logit_margin'] == pytest.approx(2.)
    assert all('own_logit_margin' not in r for r in matched_rows('old', dict(gt=gt, same=same, ref=0)))

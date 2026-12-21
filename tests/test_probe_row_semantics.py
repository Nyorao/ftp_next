"""Offline checks of the row-retrieval protocol. No model downloads or SPIDER data."""
import numpy as np
import pytest
import torch

from tools import probe_row_semantics as row


def test_ap_pairs_keep_direction_common_view_and_same_tissue():
    # 140 mm SI, 200 mm AP. Only rows 10..17 have complete 96 mm crops.
    spacing = np.array([.5, 1.])
    labels = np.zeros((280, 201), int)
    labels[:, 95:106] = 10
    labels[:, 84] = 1
    labels[:, 116] = 9
    pairs, same = row.ap_pairs(labels, spacing)
    assert len(pairs) == 8 and same.all()
    assert (pairs[:, 0, 0] == pairs[:, 1, 0]).all()
    np.testing.assert_allclose(pairs[:, :, 1], np.tile([84., 116.], (8, 1)))
    labels[:, 116] = 0
    assert not row.ap_pairs(labels, spacing)[1].any()
    labels[:, 100] = 0
    assert not len(row.ap_pairs(labels, spacing)[0])


def test_coverage_keeps_thin_disc_and_maps_axes():
    labels = np.zeros((280, 560), int)
    labels[0, 20:40] = 19
    fractions = row.coverage(labels)
    assert fractions.shape == (28, 28, 4)
    np.testing.assert_allclose(fractions.sum(-1), 1.)
    assert fractions[0, 1, 3] == pytest.approx(.1)
    assert fractions[1, 0, 3] == 0
    g = row.grid_mm(labels.shape, np.array([1., .5]))
    assert not row.probe.nearest_label(labels, g, np.array([1., .5])).any()


def test_direction_sign_and_ties():
    d, length = row.unit_difference(np.array([1., 0]), np.array([0., 1]))
    assert length == pytest.approx(2**.5)
    with pytest.raises(ValueError, match='Degenerate'):
        row.unit_difference(d, d)
    x = np.array([[d, -d], [d, d]])
    scores = row.direction_metrics({96: x}, np.array([True, False]), {k: d for k in row.DIRECTIONS})
    assert scores['medical_96_same'] == 1
    assert scores['plain_96_all'] == .75
    reversed_scores = row.direction_metrics({96: x[:, ::-1]}, np.array([True, False]),
                                            {k: d for k in row.DIRECTIONS})
    assert reversed_scores['screen_96_same'] == 0


def test_all_keys_and_edge_sensitivity():
    labels = np.tile([1, 10, 11, 0], (2, 1))
    truth = np.eye(4)[np.asarray(row.FAMILY)[labels]]
    edges = np.array([[True, True, True, False], [False]*4])
    pairs = {96: np.array([[0, 2, 1]])}
    uniform = row.row_metrics(np.full_like(truth, .25), truth, pairs, edges)
    assert uniform['M'] == uniform['top1'] == .25
    assert uniform['interior'] == pytest.approx(1/3)
    assert uniform['pair_96'] == .5
    assert row.row_metrics(truth, truth, pairs, edges)['M'] > .99
    assert row.row_metrics(truth, truth, pairs, edges)['pair_96'] == 1.
    assert row.row_metrics(truth[:, ::-1], truth, pairs, edges)['M'] < .01


def test_relation_only_changes_t2_and_t3():
    rng = np.random.default_rng(42)
    images = {f: rng.normal(size=(3, 8, 6)) for f in row.SCALES}
    texts = {k: rng.normal(size=(4, 6)) for k in ('name', 'attr', 'rel', 'joint')}
    a = row.tissue_scores(images, texts, 1.)
    b = row.tissue_scores(images, {**texts, 'rel': -texts['rel']}, 1.)
    for name in a:
        np.testing.assert_allclose(a[name].sum(-1), 1.)
        assert np.allclose(a[name], b[name]) == (name not in ('T2', 'T3'))
    np.testing.assert_allclose(a['neutral'], (2*a['T1'] + .25)/3)


def test_route_uses_case_mean_only():
    # Differences of +0.2 and -0.2 tie exactly. No inspecting other prompts or CI.
    cases = {k: {f'{method}_M': .25 for method in ['T0', 'T1', 'T2', 'T3', 'neutral', 'joint', 'uniform']}
             for k in ('A', 'B')}
    cases['A']['T3_M'] = .45
    cases['B']['T3_M'] = .05
    assert row.decision(cases)['next_step'] == 'supervised_relation_alignment'
    cases['B']['T3_M'] += 1e-8
    result = row.decision(cases)
    assert result['next_step'] == 'K0_K2'
    assert result['paired_M']['T3-T1']['lo'] < 0


def test_frozen_pipeline_to_summary(monkeypatch, tmp_path):
    class Tower:
        info = {'weights_sha256': 'test'}
        device = torch.device('cpu')

        def __call__(self, patches):
            return torch.nn.functional.normalize(torch.stack((patches[:, 0, 112, 112],
                torch.ones(len(patches))), dim=-1), dim=-1)

    labels = np.zeros((140, 201), int)
    labels[:, 95:106] = 10
    labels[:, 67:81] = 11
    labels[:, 55:66] = 1
    image = np.tile(np.linspace(0., 1., 201), (140, 1))
    receipt = {k+'_sha256': k for k in ('teacher', 'cache_manifest')}
    receipt['geometry'] = dict(manifest_sha256='geom')
    (tmp_path/'split.json').write_text('{}')
    monkeypatch.setattr(row, 'references', lambda *_: iter([('sample', 'x', image, labels, np.ones(2))]))
    monkeypatch.setattr(row, 'study', lambda _: ({'run': tmp_path, 'split': {'reference_conditioning': receipt}},
                                                {'x': {'image_sha256': 'test'}}))
    fake_bank = {k: np.array([1., 0.]) for k in row.DIRECTIONS}
    fake_bank.update({k: np.zeros((4, 2)) for k in ('name', 'attr', 'rel', 'joint')})
    monkeypatch.setattr(row, 'text_features', lambda _: (fake_bank, dict(tower=dict(weights_sha256='test', logit_scale=1))))
    monkeypatch.setattr(row.probe, 'load_tower', lambda _: Tower())
    monkeypatch.setattr(row.probe, 'render_patches', lambda im, xy, *args:
                        torch.tensor(xy[:, 1]/200, dtype=torch.float32)[:, None, None, None].expand(-1, 1, 224, 224))
    out = tmp_path/'out'
    monkeypatch.setattr(row.sys, 'argv', ['probe', 'run', '--study', str(tmp_path), '--out', str(out)])
    row.main()
    result = row.read_json(out/'summary.json')
    assert result['next_step'] == 'supervised_relation_alignment'
    assert not result['direction_above_chance']
    assert (out/'directions.csv').exists()
    with pytest.raises(SystemExit):
        row.main()

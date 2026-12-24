"""K2v2: a separate same-row column branch on frozen text responses."""
from dataclasses import replace
import hashlib
import json

import numpy as np
from PIL import Image
import pytest
import torch
from torch.nn import functional as F

from levelkey.config import ExperimentConfig, load_config
from levelkey.data.row_features import fields_for_model, read_bundle, reuse_responses
from levelkey.models.column_attention import ColumnAttention
from levelkey.models.reference import ReferenceContextUNet, si_coordinates, spatial_resize
from levelkey.training.row_ranking import ranking_loss
from levelkey.utils import file_hash
from test_smoke import CONFIG_DIR, prepare_assets, shrink, start_and_resume, workspace  # noqa: F401
from tools import probe_column_attention as probe


def responses(b, h, w, seed=0):
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(b, 2, 4, h, w, generator=generator).mul(3).softmax(2).flatten(1, 2)


def coordinates(b, h, w):
    return si_coordinates(b, (h, w)), torch.ones(b, 1, h, w)


def test_only_the_same_height_and_only_differences():
    h, w = 5, 6
    module = ColumnAttention(16)
    si, valid = coordinates(1, h, w)
    valid[..., 2, :] = 0          # one AP column of the reference is outside its image
    legal = module.same_height(si, si, torch.ones_like(valid), valid, w)
    index = torch.arange(h * w)
    # [AP, SI] flattened: the SI height is the last axis.
    same = (index[:, None] % w == index[None] % w) & (index[None] // w != 2)
    assert torch.equal(legal[0], same)
    logits, _ = module.scores(responses(1, h, w, 1), responses(1, h, w, 2))
    weights, difference = module.attention(logits, legal)
    torch.testing.assert_close(weights.sum(-1), torch.ones(1, h * w))
    torch.testing.assert_close(difference.sum(-1), torch.zeros(1, h * w), atol=1e-6, rtol=0)
    assert not weights[~legal].any() and not difference[~legal].any()
    empty, zero = module.attention(logits, torch.zeros_like(legal))
    assert not empty.any() and not zero.any()


def test_equal_columns_add_nothing_even_with_an_open_gate():
    module = ColumnAttention(16)
    torch.nn.init.constant_(module.gate, 2.)
    si, valid = coordinates(2, 4, 4)
    value, active = torch.randn(2, 16, 4, 4), torch.ones(2, 1, 4, 4)
    flat = torch.full((2, 8, 4, 4), .25)
    out = module(value, si, si, valid, valid, responses(2, 4, 4), flat, active)
    torch.testing.assert_close(out, torch.zeros_like(out), atol=1e-6, rtol=0)
    out = module(value, si, si, valid, valid, responses(2, 4, 4), responses(2, 4, 4, 5), active)
    assert out.abs().max() > 1e-3
    # Samples own their reference: changing sample 1 leaves sample 0 alone.
    other = value.clone(); other[1] = 0.
    again = module(other, si, si, valid, valid, responses(2, 4, 4), responses(2, 4, 4, 5), active)
    assert torch.equal(again[0], out[0]) and not torch.equal(again[1], out[1])


def test_height_follows_the_rotated_coordinate():
    size = 28
    theta = np.deg2rad(8)
    y, x = torch.meshgrid(torch.arange(size), torch.arange(size), indexing='ij')
    si = ((x - 13.5) * np.cos(theta) + (y - 13.5) * np.sin(theta) + 14)[None, None].float() / size
    valid = torch.ones_like(si)
    legal = ColumnAttention.same_height(si, si, valid, valid, size)[0]
    center = 14 * size + 14
    rows = si.flatten() * size
    assert ((rows[legal[center]] - rows[center]).abs() <= .5 + 1e-4).all()
    # The band crosses tensor columns, and still spans the image from front to back.
    keys = legal[center].nonzero().flatten()
    assert len(set((keys % size).tolist())) > 2 and len(set((keys // size).tolist())) == size


def model_and_inputs(row_module=None, cross=False):
    torch.manual_seed(3)
    options = dict(row_bundle='x', row_bundle_sha256='a' * 64, row_module='column', row_cross_match=cross)
    model = ReferenceContextUNet(20, 4, 32, reference_sources='case_neighbors',
                                 **(options if row_module else {})).train()
    torch.manual_seed(5)
    si, valid = coordinates(2, 32, 32)
    reference = dict(image=torch.randn(2, 1, 32, 32), probabilities=torch.rand(2, 20, 32, 32), si=si, valid=valid,
                     neighbor_image=torch.randn(2, 2, 32, 32), neighbor_probabilities=torch.rand(2, 2, 20, 32, 32),
                     neighbor_valid=torch.ones(2, 2, 32, 32))
    if row_module:
        reference.update(row_query=responses(2, 4, 4, 1), row_key=responses(2, 4, 4, 2))
    return model, torch.randn(2, 3, 32, 32), reference


def test_k0_is_unchanged_until_the_new_gate_opens():
    k0, image, reference = model_and_inputs()
    k2, image2, reference2 = model_and_inputs('column', cross=True)
    assert torch.equal(image, image2)
    mine, base = k2.state_dict(), k0.state_dict()
    assert all(torch.equal(mine[k], v) for k, v in base.items())
    assert {k.split('.')[0] for k in mine.keys() - base.keys()} == {'column_attention'}
    assert k2.reference_adapters[0].row_mixer is None
    assert torch.equal(k0(image, reference), k2(image, reference2))
    with torch.no_grad():
        k2.column_attention.gate.fill_(1.)
        k2.column_attention.output.weight.mul_(50)
    assert not torch.equal(k0(image, reference), k2(image, reference2))


@pytest.mark.parametrize('cross', [False, True])
def test_ranking_loss_trains_only_the_semantic_scores(cross):
    model, image, reference = model_and_inputs('column', cross)
    module = model.column_attention
    module.ranking_rows = {0: None}
    # Sample 0 is labeled. Sample 1 is mixed with a donor, a second call that must not replace it.
    mix = torch.zeros(2, 1, 32, 32); mix[1, :, :16] = 1
    reference.update(donor=torch.tensor([0, 0]), mix=mix)
    with torch.no_grad():
        logits = module.scores(reference['row_query'], reference['row_key'])[0]
    model(image, reference)
    assert set(module.ranking_rows) == {0} and torch.equal(module.ranking_rows[0][0], logits[0])
    label = torch.zeros(2, 32, 32, dtype=torch.long)
    label[:, 8:16], label[:, 16:24], label[:, 24:] = 1, 10, 11
    loss, stats = ranking_loss(module.ranking_rows, label, label, detailed=True)
    assert stats['valid_pairs'] == 4 * 3 * 2
    loss.backward()
    touched = {n for n, p in model.named_parameters() if p.grad is not None and p.grad.abs().sum() > 0}
    expected = {f'column_attention.{side}_mix.{kind}' for side in ('query', 'key') for kind in ('weight', 'bias')}
    assert touched == expected | ({'column_attention.cross_matrix'} if cross else set())


def test_config_switch():
    base = load_config(CONFIG_DIR/'reference_joint/seed42/JOINT-pos-TA.yaml')
    assert 'row_module' not in base.to_dict()
    with pytest.raises(ValueError, match='row_module'):
        replace(base, row_module='column').validate()
    old = replace(base, reference_sampling='fixed', row_bundle='b', row_bundle_sha256='a' * 64, row_cache='c',
                  labeled_cases=('SPIDER_001',)).validate()
    assert 'row_module' not in old.to_dict()
    new = replace(old, row_module='column').validate()
    assert ExperimentConfig.from_dict(json.loads(json.dumps(new.to_dict()))).validate() == new
    from levelkey.cli.build_cache import source_base
    assert source_base(new).row_module == 'mixer'


def bundle(path, version, **changes):
    pack = dict(version=version, model='m', scale=80., grid=28, fields_mm=[12, 48, 96], teacher_sha256='t',
                cache_sha256='c', geometry_sha256='g', vision=dict(weights_sha256='w', batch=version),
                name=torch.eye(4), attr=torch.eye(4), **(dict(projection={}) if version == 1 else {}))
    torch.save(dict(pack, **changes), path)
    return path, file_hash(path)


def test_k2_responses_are_reused_without_the_projected_field(tmp_path):
    old, new = bundle(tmp_path/'old.pt', 1), bundle(tmp_path/'new.pt', 2)
    folder = tmp_path/'cache'/old[1]/'train'
    folder.mkdir(parents=True)
    arrays = {'a_0_2.png.s.q': np.random.rand(8, 28, 28).astype(np.float32),
              'a_1_2.png.s.ref': np.random.rand(16, 28, 28).astype(np.float32)}
    for tag, array in arrays.items():
        np.savez(folder/f'{tag}.npz', fields=array, digest=hashlib.sha256(tag.encode() + array.tobytes()).hexdigest())
    assert reuse_responses(tmp_path/'cache', *old, *new) == 2
    assert reuse_responses(tmp_path/'cache', *old, *new) == 0
    for tag, array in arrays.items():
        with np.load(tmp_path/'cache'/new[1]/'train'/f'{tag}.npz') as f:
            assert np.array_equal(f['fields'], array[:12])
            assert str(f['digest']) == hashlib.sha256(tag.encode() + f['fields'].tobytes()).hexdigest()
    key = fields_for_model(torch.from_numpy(arrays['a_1_2.png.s.ref'][:12]), True)
    assert key.shape[0] == 8 and np.array_equal(key[:4], arrays['a_1_2.png.s.ref'][8:12])
    other = bundle(tmp_path/'other.pt', 2, name=torch.eye(4) * 2)
    assert reuse_responses(tmp_path/'cache', *old, *other) is None
    with pytest.raises(ValueError, match='Incompatible'):
        read_bundle(*bundle(tmp_path/'bad.pt', 2, projection={}))


@pytest.mark.parametrize('arm', ['K2v2', 'K2v2-A', 'K2v2-B'])
def test_arms_train_resume_and_log(workspace, monkeypatch, arm):
    tmp, data = workspace
    for path in (data/'train/label').glob('SPIDER_001_*.png'):
        mask = np.zeros((40, 48), dtype=np.uint16)
        mask[:, :16], mask[:, 16:32], mask[:, 32:] = 1, 10, 11
        Image.fromarray(mask).save(path)
    run = tmp/arm
    cfg = shrink(load_config(CONFIG_DIR/'reference_joint/seed42/JOINT-pos-TA.yaml'), data, run)
    cfg = prepare_assets(replace(cfg, labeled_cases=('SPIDER_001',)), tmp)
    ranked, cross = arm != 'K2v2', arm == 'K2v2-B'
    cfg = replace(cfg, reference_sampling='fixed', row_bundle='synthetic', row_bundle_sha256='a' * 64,
                  row_cache=str(tmp/'row_cache'), row_module='column', cutmix_probability=1.,
                  row_ranking_weight=.1 if ranked else 0., row_cross_match=cross).validate()

    class Cache:
        def __init__(self, *args):
            pass

        def read(self, name, reference, device=None):
            mask = (torch.arange(16).reshape(4, 4)//4 + 1) % 4
            prob = F.one_hot(mask, 4).permute(2, 0, 1).float()
            return torch.cat([prob, prob.roll(1, 0) if reference else prob.flip(1)])
    monkeypatch.setattr('levelkey.data.row_features.RowCache', Cache)
    start_and_resume(cfg, tmp, monkeypatch)
    rows = [json.loads(line) for line in (run/'metrics.jsonl').read_text().splitlines()]
    train = [r for r in rows if r['kind'] == 'train']
    assert train[0]['semantic_gate'] != 0          # logged after the first update
    for row in train:
        semantics = row['row_semantics']
        assert semantics['column_change']['n'] > 0 and semantics['column_change']['mean'] > 0
        assert ('cross_logit_abs' in semantics) == cross and ('row_ranking' in row) == ranked
        total = row['supervised_s1'] + row['unsupervised_weight'] * row['unsupervised_s1']
        assert row['loss'] == pytest.approx(total + (.1 * row['row_ranking']['loss'] if ranked else 0), abs=1e-6)
    assert train[0]['row_semantics']['query_name']['mean'] == pytest.approx(.5)
    valid = json.loads((run/'valid_step_2.json').read_text())['teacher1']
    assert all(c['row_semantics']['column_change']['n'] and 'nonself' in c['row_semantics'] for c in valid['cases'])
    with np.load(run/'row_step_2.npz') as sample:
        assert sample['difference'].sum() == pytest.approx(0, abs=1e-6)
        assert ('cross_logit_delta' in sample.files) == cross
    from levelkey.training.engine import load_model
    model = load_model(run/'last.pt', 'cpu')[0]
    assert (model.teachers[0].column_attention.cross_matrix is not None) == cross


def synthetic_rows(seed, confuse):
    """Three-tissue rows whose canal cells are read as disc by the name prompt when `confuse`."""
    generator = torch.Generator().manual_seed(seed)
    truth = F.one_hot(torch.arange(12) // 3, 4).float().expand(6, -1, -1)
    name = truth.clone()
    if confuse:
        name[..., 6:9, :] = F.one_hot(torch.tensor(3), 4).float()
    def field(x, noise):
        return (4 * x + noise * torch.randn(x.shape, generator=generator)).softmax(-1)
    def cells():
        return torch.cat((field(name, .5), field(truth, 1.)), -1).transpose(1, 2).unsqueeze(-1)
    return dict(query=cells(), key=cells(), q_truth=truth, k_truth=truth)


def test_probe_fit_transfers_to_an_unseen_case():
    cases = [synthetic_rows(i, True) for i in range(4)]
    start = probe.score(ColumnAttention(8), cases[0])
    assert start['canal_equal_own'] == pytest.approx(25.)
    for cross in (False, True):
        module, loss = probe.fit(cases[1:], cross, 150, torch.device('cpu'))
        after = probe.score(module, cases[0])
        assert after['margin_canal_over_disc'] > start['margin_canal_over_disc']
        assert after['canal_attention_own'] > start['canal_attention_own']


def test_entry_builds_a_mask_free_bundle_and_reuses_k2_responses(workspace, capsys):
    from levelkey.data.dataset import build_training_data
    from levelkey.data.reference_cache import group_names
    from scripts import run_column_attention as entry
    tmp, data = workspace
    study, probe_dir = tmp/'study', tmp/'probe'
    configs = study/'pct10/configs'
    configs.mkdir(parents=True), probe_dir.mkdir()
    cases = {'SPIDER_001': 'train', 'SPIDER_002': 'train', 'SPIDER_003': 'valid'}
    geometry = tmp/'geometry.json'
    geometry.write_text(json.dumps(dict(records=[dict(case=c, split=s, converted_image_array_sha256=c.lower())
                                                 for c, s in cases.items()])))
    cfg = shrink(load_config(CONFIG_DIR/'reference_joint/seed42/JOINT-pos-TA.yaml'), data, study/'pct10/K0')
    cfg = prepare_assets(replace(cfg, labeled_cases=('SPIDER_001',)), tmp)
    base = replace(cfg, reference_sampling='fixed', context_geometry_manifest=str(geometry)).validate()
    (configs/'JOINT-pos-TA-K0.json').write_text(json.dumps(base.to_dict()))
    vision = dict(weights_sha256='w', timm_model='vit', revision='r', device='cuda:0', batch=32)
    (probe_dir/'vision.json').write_text(json.dumps(vision))
    (probe_dir/'protocol.json').write_text(json.dumps(dict(mode='run', grid=28, fields_mm=[12, 48, 96], prompts=dict(
        tower=dict(model='m', logit_scale=85., weights_sha256='w')))))
    text = {k: np.eye(4, 6) + i for i, k in enumerate(('name', 'attr', 'rel'))}
    np.savez(probe_dir/'text.npz', **text)

    # A K2 bundle of the same study with its response cache for every training slice.
    from levelkey.data.dataset import SpiderSliceDataset
    from levelkey.data.reference_cache import ReferencePredictionCache
    predictions = ReferencePredictionCache(tmp/'cache/train', SpiderSliceDataset(data, 'train', 32),
                                           file_hash(base.reference_teacher))
    old = bundle(configs/'JOINT-pos-TA-K2.pt', 1, scale=85., teacher_sha256=file_hash(base.reference_teacher),
                 cache_sha256=predictions.manifest_hash, geometry_sha256=file_hash(geometry), vision=vision,
                 **{k: torch.from_numpy(text[k]) for k in ('name', 'attr')})
    folder = study/'pct10/row_cache'/old[1]/'train'
    folder.mkdir(parents=True)
    for case, names in group_names(list(predictions.manifest['slices'])).items():
        for i, name in enumerate(names):
            chosen = i == predictions.selected[case]
            tag = f'{name}.{case.lower()}.{"ref" if chosen else "q"}'
            array = np.random.rand(16 if chosen else 8, 28, 28).astype(np.float32)
            np.savez(folder/f'{tag}.npz', fields=array,
                     digest=hashlib.sha256(tag.encode() + array.tobytes()).hexdigest())

    for arm in entry.ARMS:
        _, made, path = entry.prepare(study, probe_dir, 10, arm)
        assert load_config(path) == made and made.row_module == 'column'
        assert (made.row_ranking_weight, made.row_cross_match) == {
            'K2v2': (0., False), 'K2v2-A': (.1, False), 'K2v2-B': (.1, True)}[arm]
        saved = read_bundle(made.row_bundle, made.row_bundle_sha256)
        assert 'projection' not in saved and 'rel' not in saved and 'train_cases' not in saved
    assert 'Reused 8 frozen responses' in capsys.readouterr().out
    with pytest.raises(ValueError, match='one ranking weight'):
        entry.prepare(study, probe_dir, 10, 'K2v2-B', .2)
    # The real cache reader serves every sample without the vision tower.
    dataset, _, manifest = build_training_data(made)
    for i in range(len(dataset)):
        sample = dataset[i]
        assert sample['reference_row_query'].shape == sample['reference_row_key'].shape == (8, 4, 4)
    assert manifest['row_ranking']['cross_match'] is True


def test_encoder_skips_the_projection():
    from levelkey.data.row_features import RowEncoder
    def make(version):
        torch.manual_seed(0)
        encoder = RowEncoder.__new__(RowEncoder)
        encoder.device, encoder.mean, encoder.std = torch.device('cpu'), torch.zeros(1), torch.ones(1)
        head = torch.randn(6, 9)
        encoder.head, encoder.trunk = head, lambda x: F.adaptive_avg_pool2d(x, 3).mean(1).flatten(1)
        encoder.pack = dict(grid=3, scale=5., name=torch.randn(4, 6).double(), attr=torch.randn(4, 6).double())
        if version == 1:
            encoder.pack['projection'] = {'mean': torch.zeros(6), 'delta.weight': torch.randn(7, 6),
                                          'delta.bias': torch.zeros(7), 'basis': torch.randn(7, 6),
                                          'texts': torch.randn(8, 6)}
        return encoder
    plane = np.random.default_rng(1).random((40, 50))
    old, new = (make(v)(plane, (1., 1.), True) for v in (1, 2))
    assert old.shape == (16, 3, 3) and new.shape == (12, 3, 3)
    assert torch.equal(new, old[:12])
    assert torch.equal(make(2)(plane, (1., 1.), False), new[:8])
    assert make(2)(np.zeros((40, 50)), (1., 1.), True).shape == (12, 3, 3)

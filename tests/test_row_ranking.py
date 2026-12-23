"""K2-A/B: score correction, label isolation, pair balance and end-to-end replay."""
from dataclasses import replace
import json

import numpy as np
from PIL import Image
import pytest
import torch
from torch.nn import functional as F

from levelkey.config import ExperimentConfig, load_config
from levelkey.models.row_semantics import RowMixer, RowRecorder, foreground_contrasts, mix_rows
from levelkey.training.row_ranking import ranking_loss, pairwise_ranking
from test_smoke import CONFIG_DIR, prepare_assets, shrink, start_and_resume, workspace  # noqa: F401


def test_ranking_config_is_opt_in_and_removed_for_frozen_a():
    from levelkey.cli.build_cache import source_base
    base = load_config(CONFIG_DIR/'reference_joint/seed42/JOINT-pos-TA.yaml')
    assert not {'row_ranking_weight','row_cross_match'} & base.to_dict().keys()
    with pytest.raises(ValueError,match='requires K2'):
        replace(base,row_ranking_weight=.1).validate()
    k2 = replace(base,reference_sampling='fixed',row_bundle='test',row_bundle_sha256='a'*64,
                 row_cache='cache',labeled_cases=('SPIDER_001',)).validate()
    assert not {'row_ranking_weight','row_cross_match'} & k2.to_dict().keys()
    with pytest.raises(ValueError,match='K2-B'):
        replace(k2,row_cross_match=True).validate()
    for invalid in [-.1, float('nan'), float('inf'), True]:
        with pytest.raises(ValueError,match='row_ranking_weight'):
            replace(k2,row_ranking_weight=invalid).validate()
    a = source_base(replace(k2,row_ranking_weight=.1,row_cross_match=True).validate())
    assert not a.row_ranking_weight and not a.row_cross_match and not a.row_bundle


def test_direction_balance_majority_and_empty():
    # Two bone->canal pairs have margin 1, one canal->bone has margin -1.
    # A tied target is ignored, as is a missing target class on the reference row.
    query = torch.tensor([[1.,0,0], [1.,0,0], [0,1.,0], [.5,.5,0], [0,0,1.]])
    scores = torch.tensor([[2.,1.,20.]]*5, requires_grad=True)
    present = torch.tensor([[True, True, False]]*5)
    loss, count, margin = pairwise_ranking(query, scores, present)
    torch.testing.assert_close(loss, F.softplus(torch.tensor([1.,-1.])).mean())
    assert count.tolist() == [[0,2,0],[1,0,0],[0,0,0]]
    assert margin[0,1] == 1 and margin[1,0] == -1
    loss.backward()
    assert scores.grad[0,0] < 0 and scores.grad[0,1] > 0 and scores.grad[2,1] < 0
    assert not scores.grad[3:].any() and not scores.grad[:,2].any()
    scores.grad = None
    empty, count, _ = pairwise_ranking(query, scores, torch.zeros_like(present))
    empty.backward()
    assert not count.any() and empty == 0 and not scores.grad.any()


def test_area_weighting_and_invalid_slots():
    # Non-leading labeled sample. Keys 0 and 1 have bone areas 1 and 1/2.
    target = torch.full((2,8,32), -100)
    target[1].fill_(0)
    target[1,:,:8] = 1
    reference = target.clone()
    reference[1,:,8:12] = 3
    reference[1,:,16:24] = 10
    reference[1,:,24:] = 11
    scores = torch.tensor([[3., 0., 1., 50.]]*4, requires_grad=True)
    indices = torch.arange(4).expand(4,-1)
    same = indices != 3
    loss, stats = ranking_loss({1:(scores,indices,same)}, target, reference, detailed=True)
    assert stats['valid_pairs'] == 1
    assert stats['pairs']['vertebra_vs_canal'] == dict(count=1,margin=1.)
    assert stats['pairs']['vertebra_vs_disc']['margin'] is None
    torch.testing.assert_close(loss, F.softplus(torch.tensor(-1.)))
    loss.backward()
    assert scores.grad[0,0] == pytest.approx(2*scores.grad[0,1].item())
    assert scores.grad[0,3] == 0 and not scores.grad[1:].any()


def test_corrected_logits_preserve_original_gate_and_row_totals():
    base = torch.tensor([[[.1,.2,.3,.4,0.]], [[.2,.3,.1,.4,0.]]])
    groups = torch.tensor([[[1,0],[1,0],[0,1],[0,1],[0,0]]], dtype=torch.float32)
    legal = groups.sum(-1).bool()
    sim = torch.tensor([[.5,.7,.2,.1,.9]])
    args = (base,sim,groups,legal,torch.tensor([-.4]),torch.tensor(.7))
    old,old_gate,_,mass = mix_rows(*args)
    logits = torch.tensor([[101.,103.,-101.,-103.,500.]],requires_grad=True)
    new,gate,_,_ = mix_rows(*args,corrected_logits=logits)
    assert torch.equal(old_gate,gate) and not torch.equal(old,new)
    assert not new[...,4].any()
    torch.testing.assert_close(torch.bmm(new.permute(1,0,2),groups),mass)
    for j in (0,2):
        s = slice(j,j+2)
        expected = (1-gate[0,j//2])*base[:,:,s]+gate[0,j//2]*base[:,:,s].sum(-1,keepdim=True)*logits[:,s].softmax(-1)
        torch.testing.assert_close(new[:,:,s],expected)
    new[0,0,0].backward()
    assert torch.isfinite(logits.grad).all() and logits.grad[0,0] > 0


def test_cross_matrix_uses_unfused_fields_and_original_si():
    torch.manual_seed(711)
    a, b = RowMixer(8,2), RowMixer(8,2,cross_match=True)
    assert b.load_state_dict(a.state_dict(),strict=False).missing_keys == ['cross_matrix']
    assert b.cross_matrix.shape == (6,9)
    x = torch.randn(1,4,8)
    def fields(n):
        return torch.rand(1,4,n,4).softmax(-1).flatten(-2).transpose(1,2).reshape(1,4*n,2,2)
    q, k = fields(2), fields(3)
    active = torch.ones(1,4)
    idx = torch.arange(4).expand(4,4)
    si = torch.tensor([.49,.51,.49,.51])
    legal = torch.ones_like(idx,dtype=torch.bool)
    legal[0,2] = False
    base = legal.float().expand(4,-1,-1)
    base = base / base.sum(-1,keepdim=True)
    def run(m):
        prep = m.prepare(x,x,(q,k,active))
        m.ranking_rows = {0:None}
        w = m(prep,0,base,idx,legal,si,si,2,torch.ones(4))
        return w,m.ranking_rows[0]
    w0,(s0,_,same) = run(a)
    w1,(s1,_,_) = run(b)
    assert torch.equal(w0,w1) and torch.equal(s0,s1)
    assert same.tolist() == [[True,False,False,False],[False,True,False,True],
                             [True,False,True,False],[False,True,False,True]]
    s1[1,3].backward()
    assert b.cross_matrix.grad.abs().sum() > 0
    assert b.query_mix.weight.grad.abs().sum() > 0
    with torch.no_grad():
        b.cross_matrix[1,7] = 2.
    b.recorder = RowRecorder(visualize=True)
    _,(s2,_,_) = run(b)
    u = foreground_contrasts(q.flatten(2).transpose(1,2).reshape(4,2,4))
    v = foreground_contrasts(k.flatten(2).transpose(1,2).reshape(4,3,4))
    torch.testing.assert_close(s2-s0,2*u[:,1,None]*v[None,:,7])
    center = int(b.recorder.example['query_index'])
    np.testing.assert_allclose(b.recorder.example['cross_logit_delta'],(s2-s0)[center].detach(),atol=1e-6)


@pytest.mark.parametrize('cross',[False, True])
def test_ranked_resume_and_logs(workspace,monkeypatch,cross):
    tmp,data = workspace
    # Make three real foreground columns at each SI row on the labeled case.
    for path in (data/'train/label').glob('SPIDER_001_*.png'):
        mask = np.zeros((40,48),dtype=np.uint16)
        mask[:,:16],mask[:,16:32],mask[:,32:] = 1,10,11
        Image.fromarray(mask).save(path)
    run = tmp/('K2-B' if cross else 'K2-A')
    base = shrink(load_config(CONFIG_DIR/'reference_joint/seed42/JOINT-pos-TA.yaml'),data,run)
    base = prepare_assets(replace(base,labeled_cases=('SPIDER_001',)),tmp)
    cfg = replace(base,reference_sampling='fixed',row_bundle='synthetic',row_bundle_sha256='a'*64,
                  row_cache=str(tmp/'row_cache'),cutmix_probability=1.,row_ranking_weight=.1,
                  row_cross_match=cross).validate()
    assert ExperimentConfig.from_dict(cfg.to_dict()).validate() == cfg
    class Cache:
        def __init__(self,*args):
            pass
        def read(self,name,reference,device=None):
            mask = (torch.arange(16).reshape(4,4)//4+1)%4
            prob = F.one_hot(mask,4).permute(2,0,1).float()
            return torch.cat([prob,prob.flip(1),prob.roll(1,0)] if reference else [prob,prob.flip(1)])
    monkeypatch.setattr('levelkey.data.row_features.RowCache',Cache)
    # Removing all unlabeled masks must not break either the loss or CutMix.
    for path in (data/'train/label').glob('SPIDER_002_*.png'):
        path.unlink()
    from levelkey.data.dataset import build_training_data
    ds,_,manifest = build_training_data(cfg)
    assert manifest['row_ranking']['cross_match'] == cross
    for i in range(4):
        item = ds[i]
        assert torch.equal(item['row_reference_label'],item['label'])
    assert (ds[4]['row_reference_label']==-100).all()
    start_and_resume(cfg,tmp,monkeypatch)
    rows = [json.loads(s) for s in (run/'metrics.jsonl').read_text().splitlines()]
    for row in (r for r in rows if r['kind']=='train'):
        stats = row['row_ranking']
        assert stats['valid_pairs'] == sum(v['count'] for v in stats['pairs'].values()) > 0
        assert row['loss'] == pytest.approx(row['supervised_s1']+row['unsupervised_weight']*row['unsupervised_s1']
                                           +.1*stats['loss'],abs=1.e-6)
        assert row['row_semantics']['g']['n'] > 0
        assert ('cross_matrix_norm' in stats) == cross
    from levelkey.training.engine import load_model
    model,loaded,_ = load_model(run/'last.pt','cpu')
    assert loaded.row_cross_match == cross
    matrix = model.teachers[0].reference_adapters[0].row_mixer.cross_matrix
    assert (matrix is not None and matrix.abs().sum()>0) if cross else matrix is None
    with np.load(run/'row_step_2.npz') as sample:
        assert {'gate','before','after','keys','query_beta','key_beta'} <= set(sample.files)
        assert ('cross_logit_delta' in sample.files)==cross
    valid = json.loads((run/'valid_step_2.json').read_text())['teacher1']
    for case in valid['cases']:
        m = case['row_semantics']
        assert 'nonself' in m and len(m['tv_per_head'])==len(m['match_per_head'])==4
        assert ('cross_logit_delta' in m) == cross

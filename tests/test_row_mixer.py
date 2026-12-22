"""K2 gating, routing, split integrity and tiny end-to-end training."""
from dataclasses import replace
import json

import numpy as np
import pytest
import torch

from levelkey.config import load_config
from levelkey.data.row_features import fields_for_model, warp_fields
from levelkey.models.row_semantics import RowMixer, mix_rows
from levelkey.models.reference import si_coordinates
from test_smoke import CONFIG_DIR, prepare_assets, shrink, start_and_resume, workspace  # noqa: F401


def test_head_mass_zero_support_and_tissue_ranking():
    legal = torch.tensor([[True, True, True, False], [False]*4])
    membership = torch.tensor([0,0,1,1])
    groups = ((membership[:,None] == torch.arange(2)) & legal[...,None]).float()
    base = torch.tensor([[[.25,.25,.5,0.],[0.]*4],[[.1,.1,.8,0.],[0.]*4]])
    sim = torch.tensor([[0.,1.,.3,.9],[1.]*4])
    def apply(sim, bias):
        return mix_rows(base, sim, groups, legal, torch.full((2,),bias), torch.tensor(0.))[0]
    assert torch.equal(apply(sim,-1000.),base)
    for scores,preferred in ((sim,1),(sim[:,[1,0,2,3]],0)):
        weights = apply(scores,1.)
        assert (weights[:,0,preferred]>weights[:,0,1-preferred]).all()
        torch.testing.assert_close(weights[:,:,:2].sum(2),base[:,:,:2].sum(2))
        torch.testing.assert_close(weights[:,:,2:],base[:,:,2:])
        assert not weights[:,1].any() and not weights[:,:,3].any()


def test_query_key_layout_and_affine():
    values = torch.arange(16.)[:,None,None].expand(16,4,4).clone()
    assert fields_for_model(values, True)[:,0,0].tolist() == [8,9,10,11,4,5,6,7,12,13,14,15]
    assert torch.equal(fields_for_model(values, False), values[:8])
    si = si_coordinates(1,(32,32))[0]
    ap = si.transpose(-1,-2)
    grid = torch.arange(16.).view(1,4,4)
    torch.testing.assert_close(warp_fields(grid,si,ap,(4,4)), grid)
    torch.testing.assert_close(warp_fields(grid,si,1-ap,(4,4)), grid.flip(1))


def test_asymmetric_betas_and_patient_isolation():
    mixer = RowMixer(8,2)
    x = torch.rand(2,4,8)
    q, k = torch.rand(2,8,2,2), torch.rand(2,12,2,2)
    first = mixer.prepare(x,x,(q,k,None))
    assert torch.allclose(first[3],torch.full_like(first[3],.5))
    assert torch.allclose(first[4],torch.full_like(first[4],1/3))
    k[1] = 0.
    second = mixer.prepare(x,x,(q,k,None))
    assert torch.equal(first[0],second[0]) and torch.equal(first[1][0],second[1][0])
    assert not torch.equal(first[1][1],second[1][1])


def test_k2_resume_and_gate_logs(workspace,monkeypatch):
    tmp,data = workspace
    cfg = shrink(load_config(CONFIG_DIR/'reference_joint/seed42/JOINT-pos-TA.yaml'),data,tmp/'k2')
    cfg = prepare_assets(replace(cfg,labeled_cases=('SPIDER_001',)),tmp)
    cfg = replace(cfg, reference_sampling='fixed', row_bundle='synthetic', row_bundle_sha256='a'*64,
                  row_cache=str(tmp/'row_cache'),cutmix_probability=1.).validate()
    class Cache:
        def __init__(self,*args):
            pass
        def read(self,name,reference,device=None):
            # Synthetic nonuniform probability fields in the same AP, SI order.
            index = int(name.split('_')[1])
            mask = (torch.arange(16).reshape(4,4)+index)%4
            prob = torch.nn.functional.one_hot(mask,4).permute(2,0,1).float()
            return torch.cat([prob,prob.flip(1),prob.flip(2)] if reference else [prob,prob.flip(1)])
    monkeypatch.setattr('levelkey.data.row_features.RowCache',Cache)
    start_and_resume(cfg,tmp,monkeypatch)
    metrics = [json.loads(v) for v in (tmp/'k2/metrics.jsonl').read_text().splitlines()]
    first = metrics[0]['row_semantics']
    assert first['g']['n'] and first['g']['mean'] == pytest.approx(.26894143)
    assert first['key_relation']['mean'] == pytest.approx(1/3)
    assert max(first['tv_per_head']) > 0
    summary = json.loads((tmp/'k2/valid_step_2.json').read_text())['teacher1']
    assert all(c['row_semantics']['g']['n'] for c in summary['cases'])
    assert (tmp/'k2/row_step_2.npz').is_file()

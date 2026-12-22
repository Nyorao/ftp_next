"""K2. Redistribute each head's existing SI-row mass over legal AP positions."""
import numpy as np
import torch
from torch import nn


def mix_rows(base, similarity, groups, legal, gate_logits, evidence_gain):
    """base [heads,query,key], groups [query,key,local SI bin].

    Use small dense groups (at most 2*window+3) so deterministic CUDA runs
    need no atomic scatter operations. Invalid slots belong to no group.
    """
    def group_sum(value):
        return torch.bmm(value.unsqueeze(1), groups).squeeze(1)

    strength = (similarity / .1).exp() * legal
    normalizer = group_sum(strength)
    counts = groups.sum(1)
    valid = counts > 0
    evidence = (normalizer.clamp_min(1) / counts.clamp_min(1)).log()
    gate = torch.sigmoid(gate_logits[:, None] + evidence_gain * evidence) * valid
    mass = torch.bmm(base.permute(1,0,2), groups)
    ratio = mass * (gate / normalizer.clamp_min(1e-12))[:, None]
    extra = torch.bmm(ratio, groups.transpose(1,2)).permute(1,0,2)
    per_slot = (groups * gate[:,None]).sum(-1)
    return base * (1-per_slot) + extra * strength, gate, valid, mass


class RowMixer(nn.Module):
    def __init__(self, channels, window):
        super().__init__()
        self.window = window
        self.query_mix = nn.Linear(channels, 2)
        self.key_mix = nn.Linear(channels, 3)
        self.gate = nn.Linear(channels + 1, 1)
        self.evidence_gain = nn.Parameter(torch.zeros(()))
        for layer in (self.query_mix, self.key_mix, self.gate):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)
        nn.init.constant_(self.gate.bias, -1.)
        self.recorder = None

    def prepare(self, query_image, key_image, fields):
        qfield, kfield, active = fields
        def fuse(x, image, layer):
            beta = layer(image).softmax(-1)
            parts = x.flatten(2).transpose(1,2).reshape(*beta.shape, 4)
            return (beta[...,None] * parts).sum(-2), beta
        q, qb = fuse(qfield, query_image, self.query_mix)
        k, kb = fuse(kfield, key_image, self.key_mix)
        score = self.gate(torch.cat((query_image, q.amax(-1, keepdim=True)), -1)).squeeze(-1)
        return q, k, score, qb, kb, active

    def forward(self, prepared, b, base, indices, legal, query_y, key_y, rows, key_valid):
        q, k, score, qb, kb, active = prepared
        similarity = (q[b,:,None] * k[b,indices]).sum(-1)
        relative = (key_y[indices]*rows).floor() - (query_y[:,None]*rows).floor()
        bins = torch.arange(-self.window-1, self.window+2, device=base.device)
        groups = ((relative[...,None] == bins) & legal[...,None]).to(base.dtype)
        weights, gate, valid, mass = mix_rows(base, similarity, groups, legal, score[b], self.evidence_gain)
        if self.recorder is not None:
            self.recorder.add(b, active[b], legal, key_valid, base, weights, gate, valid, mass,
                              qb[b], kb[b], similarity, q[b], k[b], indices)
        return weights


def distribution(values):
    x = np.concatenate(values).astype(np.float64, copy=False)
    if not len(x):
        return dict(n=0)
    p10, p50, p90 = np.percentile(x, (10,50,90))
    return dict(n=len(x), mean=float(x.mean()), std=float(x.std()), p10=float(p10),
                p50=float(p50), p90=float(p90), below_005=float((x < .05).mean()),
                above_095=float((x > .95).mean()))


class RowRecorder:
    """Detached diagnostics for one training log or one whole validation case."""
    def __init__(self, visualize=False, self_pairs=None):
        self.values = {}
        self.heads = []
        self.visualize = visualize
        self.example = None
        self.source = None
        self.self_pairs = self_pairs
        self.views = []

    @torch.no_grad()
    def add(self, batch, active, legal, key_valid, before, after, gate, valid, mass,
            qb, kb, similarity, query, key, indices):
        used = (active > 0) & valid.any(1)
        if not used.any():
            return
        def add(name, x):
            self.values.setdefault(name, []).append(x.cpu().numpy())
        add('g', gate[valid & used[:,None]])
        add('mass_weighted_g', (mass.mean(1) * gate).sum(1)[used])
        for prefix, beta, keep, names in (
                ('query', qb, used, ('name','attr')),
                ('key', kb, key_valid > .999, ('name','attr','relation'))):
            for i, name in enumerate(names):
                add(prefix+'_'+name, beta[keep, i])
        tv = .5*(after-before).abs().sum(2)
        entropy = -(after*after.clamp_min(1e-12).log()).sum(2)
        match = (after*similarity).sum(2)
        self.heads.append(torch.stack((tv, entropy, match))[:,:,used].cpu().numpy())
        if self.self_pairs is not None:
            index = batch if self.source is None else int(self.source[batch])
            self.views.append(dict(source_index=index, self_reference=bool(self.self_pairs[index]),
                                   queries=int(used.sum()), tv=float(tv[:,used].mean()),
                                   g=float((mass.mean(1)*gate).sum(1)[used].mean())))
        if self.visualize and self.example is None:
            n = len(query)
            pixel = int(np.sqrt(n))//2
            center = pixel*int(np.sqrt(n))+pixel
            ok = legal[center]
            self.example = {k:v.cpu().numpy() for k,v in dict(
                query=query, key=key, query_beta=qb, key_beta=kb, gate=gate,
                valid_rows=valid, query_index=indices.new_tensor(center), keys=indices[center,ok],
                before=before[:,center,ok], after=after[:,center,ok]).items()}

    def summary(self):
        if not self.heads:
            return dict(g=dict(n=0))
        result = {k:distribution(v) for k,v in self.values.items()}
        tv, entropy, match = np.concatenate(self.heads, axis=2).mean(axis=2, dtype=np.float64)
        result.update(tv_per_head=tv.tolist(), entropy_per_head=entropy.tolist(), match_per_head=match.tolist())
        if self.views:
            result['views'] = self.views
            other = [v for v in self.views if not v['self_reference']]
            if other:
                result['nonself'] = {key:float(np.average([v[key] for v in other],
                                      weights=[v['queries'] for v in other])) for key in ('tv', 'g')}
        return result

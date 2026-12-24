"""K2v2: frozen text responses decide the AP columns, in an E3 branch of their own.

The position-keyed branches (case slice, slices i-1/i+1) choose SI rows and
weight every AP column of a row equally. This branch covers only what they
leave out: how the columns of one row differ. For a target cell i and the n
reference cells j at the same height,

    A_i. = softmax_j(q_i . k_j / 0.1  [+ u_i' B v_j, K2v2-B])
    D_ij = A_ij - 1/n                      (sums to zero over the row)
    residual_i = tanh(gate) * W_o sum_j D_ij W_v V_j

q and k mix the frozen name and attribute responses of a cell. The mixing
weights are read from the same responses, never from segmentation features, so
the row-ranking loss of K2v2-A/B trains this branch only. Responses that do not
tell the columns apart give D = 0 and leave K0 unchanged.
"""
import numpy as np
import torch
from torch import nn

from levelkey.models.row_semantics import TEMPERATURE, distribution, foreground_contrasts

SCALES = ("name", "attr")


class ColumnAttention(nn.Module):
    def __init__(self, channels, cross_match=False, dimension=128):
        super().__init__()
        self.dimension = dimension
        self.query_mix = nn.Linear(4 * len(SCALES), len(SCALES))
        self.key_mix = nn.Linear(4 * len(SCALES), len(SCALES))
        for layer in (self.query_mix, self.key_mix):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)
        size = 3 * len(SCALES)
        self.cross_matrix = nn.Parameter(torch.zeros(size, size)) if cross_match else None
        self.value = nn.Linear(channels, dimension, bias=False)
        # No bias: equal columns must add exactly zero.
        self.output = nn.Conv2d(dimension, channels, 1, bias=False)
        self.gate = nn.Parameter(torch.zeros(()))
        self.attention_macs = 0
        self.recorder = None
        # Labeled student rows for the ranking loss: {sample index: None -> scores}.
        self.ranking_rows = None

    def new_recorder(self, **options):
        return ColumnRecorder(**options)

    def scores(self, query, key):
        """Response fields [B, 8, AP, SI] -> logits [B, queries, keys] and their parts."""
        def fuse(field, layer):
            x = field.flatten(2).transpose(1, 2)
            beta = layer(x).softmax(-1)
            parts = x.unflatten(-1, (len(SCALES), 4))
            return (beta[..., None] * parts).sum(-2), beta, foreground_contrasts(parts)
        q, query_beta, u = fuse(query, self.query_mix)
        k, key_beta, v = fuse(key, self.key_mix)
        logits, correction = q @ k.transpose(1, 2) / TEMPERATURE, None
        if self.cross_matrix is not None:
            correction = u @ self.cross_matrix @ v.transpose(1, 2)
            logits = logits + correction
        return logits, dict(query=q, key=k, query_beta=query_beta, key_beta=key_beta, correction=correction)

    @staticmethod
    def same_height(query_si, key_si, query_valid, key_valid, rows):
        """Pairs within half an E3 row, measured on the SI coordinate that follows the affine."""
        near = (query_si.flatten(1)[:, :, None] - key_si.flatten(1)[:, None]).abs() * rows <= .5 + 1e-5
        return near & (query_valid.flatten(1)[:, :, None] > .999) & (key_valid.flatten(1)[:, None] > .999)

    @staticmethod
    def attention(logits, legal):
        """Column distribution of each query and its difference from equal weights."""
        weights = logits.masked_fill(~legal, -1e9).softmax(-1) * legal
        equal = legal / legal.sum(-1, keepdim=True).clamp_min(1)
        return weights, weights - equal

    def forward(self, value, query_si, key_si, query_valid, key_valid, query, key, active):
        """`active` marks the target cells whose output is used (CutMix routing), for logs and loss."""
        b, _, h, w = value.shape
        logits, parts = self.scores(query, key)
        legal = self.same_height(query_si, key_si, query_valid, key_valid, w)
        weights, difference = self.attention(logits, legal)
        active = active.flatten(1) > 0
        if self.ranking_rows is not None:
            keys = torch.arange(h * w, device=value.device).expand(h * w, -1)
            for i, row in self.ranking_rows.items():
                # The first call is the sample's own patient. The CutMix donor call
                # serves unlabeled targets and must not replace it.
                if row is None:
                    self.ranking_rows[i] = logits[i], keys, legal[i] & active[i, :, None]
        read = difference @ self.value(value.flatten(2).transpose(1, 2))
        self.attention_macs += 2 * b * (h * w) ** 2 * self.dimension
        if self.recorder is not None:
            self.recorder.add(active, legal, weights, difference, parts)
        return self.gate.tanh() * self.output(read.transpose(1, 2).reshape(b, self.dimension, h, w))


class ColumnRecorder:
    """Detached statistics for one training log or one whole validation case."""
    def __init__(self, visualize=False, self_pairs=None):
        self.visualize, self.self_pairs = visualize, self_pairs
        self.source = None      # batch position -> index into self_pairs
        self.values, self.views, self.example = {}, [], None

    @torch.no_grad()
    def add(self, active, legal, weights, difference, parts):
        used = active & legal.any(-1)
        if not used.any():
            return
        change = .5 * difference.abs().sum(-1)
        stats = dict(column_change=change,
                     entropy=-(weights * weights.clamp_min(1e-12).log()).sum(-1),
                     match=(weights * (parts["query"] @ parts["key"].transpose(1, 2))).sum(-1))
        for i, name in enumerate(SCALES):
            stats["query_" + name] = parts["query_beta"][..., i]
            stats["key_" + name] = parts["key_beta"][..., i]
        if parts["correction"] is not None:
            stats["cross_logit_abs"] = (parts["correction"].abs() * legal).sum(-1) / legal.sum(-1).clamp_min(1)
        for name, value in stats.items():
            self.values.setdefault(name, []).append(value[used].cpu().numpy())
        if self.self_pairs is not None:
            for i in used.any(-1).nonzero().flatten().tolist():
                index = i if self.source is None else int(self.source[i])
                self.views.append(dict(source_index=index, self_reference=bool(self.self_pairs[index]),
                                       queries=int(used[i].sum()), column_change=float(change[i][used[i]].mean())))
        if self.visualize and self.example is None:
            first = int(used.any(-1).nonzero()[0])
            size = int(np.sqrt(len(used[first])))
            center = size // 2 * size + size // 2
            keys = legal[first, center]
            example = dict(query=parts["query"][first], key=parts["key"][first],
                           query_beta=parts["query_beta"][first], key_beta=parts["key_beta"][first],
                           column_change=change[first], query_index=torch.tensor(center),
                           keys=keys.nonzero().flatten(), attention=weights[first, center, keys],
                           difference=difference[first, center, keys])
            if parts["correction"] is not None:
                example["cross_logit_delta"] = parts["correction"][first, center, keys]
            self.example = {name: value.cpu().numpy() for name, value in example.items()}

    def summary(self):
        result = {name: distribution(values) for name, values in self.values.items()}
        result.setdefault("column_change", dict(n=0))
        if self.views:
            result["views"] = self.views
            other = [v for v in self.views if not v["self_reference"]]
            if other:
                result["nonself"] = dict(column_change=float(np.average(
                    [v["column_change"] for v in other], weights=[v["queries"] for v in other])))
        return result

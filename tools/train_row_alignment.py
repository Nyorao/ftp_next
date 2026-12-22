"""Q15 C. Leave one labelled reference case out, fit only a visual residual for R.

No held-out case participates in fitting, normalization, class weighting or
checkpoint selection. Frozen T0/T1/neutral/joint scores come from the original probe.
"""
from pathlib import Path
import argparse
import os
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from levelkey.utils import file_hash, read_json, write_json
from tools import cache_row_alignment as cache, probe_row_semantics as row

STEPS = 100
LR = 0.001
DECAY = 0.01


def targets(labels, grid, spacing):
    """Class of the matching relation (or -1 to ignore), signed AP labels.

    Never assign a direction without a single visible canal segment. For a
    canal centre the second landmark must be anterior bone visible on this row.
    Posterior bone/disc centres supervise only the negative sign, never the
    canonical anterior prompt. Background has no sign.
    """
    family = np.asarray(row.FAMILY)[labels]
    classes = np.full(grid.shape[:2], -1, dtype=np.int64)
    signs = np.zeros((*classes.shape, 3), dtype=np.float32)
    half = row.half_span(96)
    for i, points in enumerate(grid):
        tissues = family[int(np.rint(points[0, 0] / spacing[0]))]
        canal = np.flatnonzero(tissues == 2)
        if not len(canal) or np.any(np.diff(canal) != 1):
            continue
        start, end = canal[[0, -1]] * spacing[1]
        bone = np.flatnonzero(tissues[:canal[0]] == 1)
        for j, x in enumerate(points[:, 1]):
            if max(abs(x - start), abs(x - end)) > half:
                continue
            c = tissues[int(np.rint(x / spacing[1]))]
            if c == 2 and (not len(bone) or x - bone[-1]*spacing[1] > half):
                continue
            if c in (1, 3) and x > end:
                signs[i, j, c-1] = -1.
                continue
            classes[i, j] = c
            if c:
                signs[i, j, c-1] = 1.
    return classes, signs


class Projection(nn.Module):
    """Residual in the span of four frozen name and three signed text vectors."""

    def __init__(self, mean, names, relations, scale):
        super().__init__()
        texts = torch.cat((names, relations[1:]))
        basis = torch.linalg.qr(texts.T.double(), mode='reduced').Q.T.float()
        self.register_buffer('mean', mean)
        self.register_buffer('basis', basis)
        self.register_buffer('texts', torch.cat((names, relations)) * scale)
        self.delta = nn.Linear(mean.numel(), len(basis))
        nn.init.zeros_(self.delta.weight)
        nn.init.zeros_(self.delta.bias)

    def forward(self, x):
        projected = F.normalize(x + self.delta(x - self.mean) @ self.basis, dim=-1)
        return (projected @ self.texts.T).chunk(2, dim=-1)


def balanced(truth):
    """Inverse square-root prevalence, estimated from the training fold only."""
    weights = truth / truth.sum(0).clamp_min(1).sqrt()
    return weights / weights.sum().clamp_min(1)


def fit(data, train_cases, bank, scale, device, steps=STEPS):
    def combine(key):
        return torch.as_tensor(np.concatenate([data[c][key].reshape(-1, data[c][key].shape[-1])
                                               for c in train_cases]), device=device, dtype=torch.float32)
    features, fractions, signs = map(combine, ('features', 'truth', 'signs'))
    classes = torch.as_tensor(np.concatenate([data[c]['classes'].ravel() for c in train_cases]), device=device)
    if not (classes > 0).any() or not signs.any():
        raise ValueError('No reliable training relations')
    tissue = balanced(fractions)
    matched = balanced(F.one_hot(classes.clamp_min(0), 4).float() * (classes >= 0)[:, None])
    signed = balanced(signs.abs())
    model = Projection(features.mean(0).cpu(), torch.Tensor(bank['name']), torch.Tensor(bank['rel']), scale).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=DECAY)
    trace = []
    for step in range(1, steps + 1):
        names, relations = model(features)
        appearance = -(names.log_softmax(-1) * tissue).sum()
        identity = -(relations.log_softmax(-1) * matched).sum()
        direction = (F.softplus(-signs * relations[:, 1:]) * signed).sum()
        loss = appearance + identity + direction
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step == 1 or step % 20 == 0 or step == steps:
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite alignment loss')
            trace.append(dict(step=step, tissue=appearance.item(), matched=identity.item(),
                              signed=direction.item(), total=loss.item()))
    return model.eval().cpu(), trace


@torch.no_grad()
def predict(model, features, baseline):
    """Prediction is completely label free. Only R changes."""
    logits = model(torch.from_numpy(features))[1]
    response = logits.double().softmax(-1).numpy()
    if not np.isfinite(response).all():
        raise ValueError('Nonfinite alignment response')
    return dict(baseline, T2=(baseline['T0'] + response)/2,
                T3=(2*baseline['T1'] + response)/3, frozen=baseline['T3'])


def load(args):
    receipt = read_json(args.cache/'manifest.json')
    args.baseline = Path(receipt['baseline'])
    protocol, inputs, stats = cache.inputs(args)
    if (receipt['protocol_sha256'] != file_hash(args.baseline/'protocol.json')
            or receipt['text_sha256'] != file_hash(args.baseline/'text.npz')
            or sorted(receipt['cases']) != sorted(protocol['cases'])):
        raise ValueError('Frozen alignment cache mismatch')
    with np.load(args.baseline/'text.npz') as text:
        bank = {k: text[k] for k in ('name', 'rel')}
    scale = protocol['prompts']['tower']['logit_scale']
    data = {}
    for case, _, labels, spacing, grid in cache.references(args, protocol, inputs, stats):
        rec = receipt['cases'][case]
        path = args.cache/f'{case}.npy'
        original = args.baseline/f'{case}_scores.npz'
        if rec['sha256'] != file_hash(path) or rec['scores_sha256'] != file_hash(original):
            raise ValueError(f'{case}: frozen inputs have changed')
        features = np.load(path)
        with np.load(original) as scores:
            baseline = dict(scores)
        cache.check_baseline(features, bank, scale, baseline)
        classes, signs = targets(labels, grid, spacing)
        data[case] = dict(features=features, baseline=baseline, classes=classes, signs=signs,
                          truth=row.coverage(labels), interior=row.complete(grid, labels.shape, spacing, 96),
                          pairs={f: row.disc_canal_pairs(labels, grid, spacing, f) for f in (48, 96)})
    return data, bank, scale


def folds(cases):
    if len(cases) < 2 or len(set(cases)) != len(cases):
        raise ValueError('Expected distinct cases for leave-one-case-out')
    for case in sorted(cases):
        yield case, sorted(set(cases) - {case})


def run(args, data, bank, scale):
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    provenance = dict(seed=42, budget=10, pid=os.getpid(), device=args.device,
                      physical_gpu=os.environ.get('CUDA_VISIBLE_DEVICES'), train_sha256=file_hash(__file__),
                      cache_sha256=file_hash(args.cache/'manifest.json'), cache=str(args.cache.resolve()),
                      steps=STEPS, lr=LR, decay=DECAY, cases=sorted(data), method='leave_one_case_out')
    write_json(out/'protocol.json', provenance)
    records, training = {}, {}
    for i, (held, train) in enumerate(folds(data), 1):
        model, trace = fit(data, train, bank, scale, args.device)
        sample = data[held]
        scores = predict(model, sample['features'], sample['baseline'])
        np.savez(out/f'{held}_scores.npz', **scores)
        records[held] = {f'{method}_{k}': v for method, s in scores.items()
                         for k, v in row.row_metrics(s, sample['truth'], sample['pairs'], sample['interior']).items()}
        training[held] = dict(train=train, trace=trace, positive=(sample['signs'] > 0).sum((0, 1)).tolist(),
                              negative=(sample['signs'] < 0).sum((0, 1)).tolist())
        torch.save(model.state_dict(), out/f'{held}_heldout.pt')
        print(f'fold {i}/{len(data)} held={held} step={STEPS} loss={trace[-1]["total"]:.5f} '
              f'T3-T1={records[held]["T3_M"] - records[held]["T1_M"]:+.6f}', flush=True)
        write_json(out/'status.json', dict(status='running', pid=os.getpid(), fold=i, step=STEPS))
    row.per_case_csv(out/'retrieval.csv', records)
    write_json(out/'folds.json', training)
    result = row.decision(records)
    boot, metrics, _ = row.summarize(records)
    for key in ('frozen', 'T0'):
        result['paired_M']['T3-'+key] = boot.paired(metrics['T3_M'], metrics[key+'_M'])
    result['passed'] = result['paired_M']['T3-T1']['mean'] > 0
    result['next_step'] = 'K0_K2' if result['passed'] else 'diagnose_prompts_and_matching'
    result['evaluation'] = 'labelled_train_case_held_out'
    write_json(out/'summary.json', result)
    print('Held-out T3-T1:', result['paired_M']['T3-T1'], 'Next:', result['next_step'], flush=True)
    if result['passed']:
        # Only for subsequent deployment. Never use this fit to report held-out scores.
        model, trace = fit(data, sorted(data), bank, scale, args.device)
        torch.save(model.state_dict(), out/'projection.pt')
        write_json(out/'refit.json', dict(train=sorted(data), trace=trace, sha256=file_hash(out/'projection.pt')))
    status = dict(status='completed', pid=os.getpid(), fold=len(data), step=STEPS, passed=result['passed'])
    write_json(out/'result.json', status)
    write_json(out/'status.json', status)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--spider', type=Path, default=Path('/data/zhp/dataset_spine_for_next/spider'))
    p.add_argument('--device', default='cpu')
    args = p.parse_args()
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(42)
    data, bank, scale = load(args)
    run(args, data, bank, scale)


if __name__ == '__main__':
    main()

"""Where K2v2's column attention looks, from its cached frozen responses alone.

The K2v2 scores never read segmentation features, so its attention and its
ranking loss can be computed without running the segmentation network.

    # before training: can the ranking loss help on a case it has not seen?
    python tools/probe_column_attention.py fit --config <study>/pct10/configs/JOINT-pos-TA-K2v2.json --out NEW_DIR
    # after training: attention of the EMA teacher in last.pt on the valid cases
    python tools/probe_column_attention.py valid --run <study>/pct10/JOINT-pos-TA-K2v2-A --out NEW_DIR

fit leaves out one labelled training case at a time, fits the parameters that
K2v2-A (granularity mix) and K2v2-B (mix + cross matrix) train with the ranking
loss, and scores the held-out case. It is an upper guide, not a prediction of
training: full-batch, no augmentation, no segmentation loss.

Unaugmented slices, so one tensor row is one SI height. The reference slice
itself is not used as a target. Masks are read for the loss and the scores only.
"""
import argparse
import csv
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from levelkey.config import load_config
from levelkey.data.dataset import SpiderSliceDataset, _read_transposed
from levelkey.data.reference_cache import ReferencePredictionCache
from levelkey.data.row_features import RowCache
from levelkey.data.tissue_anchor import TISSUES
from levelkey.evaluation.scoring import bootstrap
from levelkey.models.column_attention import ColumnAttention
from levelkey.training.engine import load_model
from levelkey.training.row_ranking import foreground_fractions, pairwise_ranking
from levelkey.utils import file_hash, seed_everything, write_json

FOREGROUND = TISSUES[1:]


def load_rows(cfg, split, device, cases=None):
    """case -> one batch entry per target SI row: responses [N, 8, AP, 1], tissues [N, AP, 4]."""
    dataset = SpiderSliceDataset(cfg.root_path, split, cfg.image_size)
    cache = ReferencePredictionCache(Path(cfg.reference_cache)/split, dataset, file_hash(cfg.reference_teacher),
                                     verify_images=False)
    responses = RowCache(cfg, split, cache)
    responses.device = device

    def tissues(names):
        labels = torch.stack([F.interpolate(_read_transposed(dataset.root/'label'/n, torch.long)[None, None].float(),
                                            size=dataset.image_size, mode='nearest')[0, 0].long() for n in names])
        part = foreground_fractions(labels)
        grid = cfg.image_size // 8
        return torch.cat((1 - part.sum(-1, keepdim=True), part), -1).reshape(len(names), grid, grid, 4)

    def by_row(field):
        return field.permute(0, 3, 1, 2).flatten(0, 1).unsqueeze(-1)
    result = {}
    for case in cases or sorted(cache.groups):
        names, chosen = cache.groups[case], cache.selected[case]
        targets = [n for i, n in enumerate(names) if i != chosen]
        if not targets:
            continue
        query = torch.stack([responses.read(n, False) for n in targets])
        key = responses.read(names[chosen], True)[None].expand(len(targets), -1, -1, -1)
        q_truth = tissues(targets)
        k_truth = tissues([names[chosen]]).expand_as(q_truth)
        rows = dict(query=by_row(query), key=by_row(key), q_truth=q_truth.transpose(1, 2).flatten(0, 1),
                    k_truth=k_truth.transpose(1, 2).flatten(0, 1))
        result[case] = {k: v.to(device) for k, v in rows.items()}
    return result


def row_logits(module, rows):
    """Logits and the area-weighted mean per reference tissue, as in the ranking loss."""
    logits = module.scores(rows['query'], rows['key'])[0]
    area = rows['k_truth'][..., 1:]
    total = area.sum(1, keepdim=True)
    means = logits @ area / total.clamp_min(1e-8)
    return logits, means, (total > 0).expand_as(means)


def fit(rows, cross, steps, device):
    """Train what the ranking loss reaches in K2v2-A or K2v2-B."""
    rows = {k: torch.cat([r[k] for r in rows]) for k in rows[0]}
    useful = ((rows['q_truth'][..., 1:] > .5).any(-1).any(-1)
              & ((rows['k_truth'][..., 1:].sum(1) > 0).sum(-1) > 1))
    rows = {k: v[useful] for k, v in rows.items()}
    module = ColumnAttention(8, cross_match=cross).to(device)
    parameters = [*module.query_mix.parameters(), *module.key_mix.parameters()]
    if cross:
        parameters.append(module.cross_matrix)
    optimizer = torch.optim.AdamW(parameters, lr=.01, weight_decay=1e-4)
    for _ in range(steps):
        _, means, present = row_logits(module, rows)
        loss = pairwise_ranking(rows['q_truth'][..., 1:], means, present)[0]
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    return module, float(loss.detach())


@torch.no_grad()
def score(module, rows):
    """Percent of attention per reference tissue, for queries of each GT tissue."""
    logits, means, present = row_logits(module, rows)
    weights, _ = module.attention(logits, torch.ones_like(logits, dtype=torch.bool))
    share = weights @ rows['k_truth']
    equal = rows['k_truth'].mean(1, keepdim=True).expand_as(share)
    result = {}
    for c, name in enumerate(TISSUES):
        # A query counts when its own tissue exists in the reference row.
        use = rows['q_truth'][..., c] * (equal[..., c] > 0)
        if not use.sum():
            continue
        for label, value in (('equal', equal), ('attention', share)):
            average = (value * use[..., None]).sum((0, 1)) / use.sum()
            result[f'{name}_{label}_own'] = 100 * float(average[c])
            result[f'{name}_{label}_wrong_fg'] = 100 * float(average[1:].sum() - (average[c] if c else 0))
    _, count, margin = pairwise_ranking(rows['q_truth'][..., 1:], means, present)
    for i, own in enumerate(FOREGROUND):
        for j, other in enumerate(FOREGROUND):
            if count[i, j]:
                result[f'margin_{own}_over_{other}'] = float(margin[i, j])
    return result


def report(out, scores, extra):
    """scores: arm -> case -> metrics. Case means with a case bootstrap."""
    lines, summary = [], {}
    for arm, cases in scores.items():
        summary[arm] = {}
        for metric in sorted({m for row in cases.values() for m in row}):
            values = [row[metric] for row in cases.values() if metric in row]
            low, high = bootstrap(values)
            summary[arm][metric] = dict(cases=len(values), mean=float(np.mean(values)), ci95=[low, high],
                                        positive=int(sum(v > 0 for v in values)))
        lines.extend(dict(arm=arm, case=case, **row) for case, row in cases.items())
        print(arm)
        for name in FOREGROUND:
            m = {k: summary[arm].get(f'{name}_{k}', dict(mean=float('nan')))['mean']
                 for k in ('equal_own', 'attention_own', 'equal_wrong_fg', 'attention_wrong_fg')}
            print(f"  {name:8} own {m['equal_own']:6.2f} -> {m['attention_own']:6.2f} %   "
                  f"wrong foreground {m['equal_wrong_fg']:6.2f} -> {m['attention_wrong_fg']:6.2f} %")
        for metric, row in summary[arm].items():
            if metric.startswith('margin_'):
                print(f"  {metric:32} {row['mean']:+.3f} [{row['ci95'][0]:+.3f}, {row['ci95'][1]:+.3f}] "
                      f"positive {row['positive']}/{row['cases']}")
    with (out/'per_case.csv').open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, list(dict.fromkeys(k for line in lines for k in line)))
        writer.writeheader()
        writer.writerows(lines)
    write_json(out/'summary.json', dict(extra, targets='all slices except the reference', summary=summary))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('stage', choices=('fit', 'valid'))
    parser.add_argument('--config', type=Path, help='fit: any K2v2 config of the study')
    parser.add_argument('--run', type=Path, help='valid: a trained K2v2 run directory')
    parser.add_argument('--steps', type=int, default=300)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    if (args.config if args.stage == 'fit' else args.run) is None:
        parser.error('fit needs --config, valid needs --run')
    device = torch.device(args.device)
    if args.stage == 'fit':
        cfg = load_config(args.config)
        seed_everything(cfg)
        rows = load_rows(cfg, 'train', device, sorted(cfg.labeled_cases))
        scores = {'K2v2': {}, 'K2v2-A': {}, 'K2v2-B': {}}
        start = ColumnAttention(8).to(device)
        for case in rows:
            others = [rows[c] for c in rows if c != case]
            scores['K2v2'][case] = score(start, rows[case])
            for arm, cross in (('K2v2-A', False), ('K2v2-B', True)):
                module, loss = fit(others, cross, args.steps, device)
                scores[arm][case] = score(module, rows[case])
                print(f'held out {case} {arm} training loss {loss:.4f}', flush=True)
        extra = dict(stage='fit', steps=args.steps, config=str(args.config), bundle=cfg.row_bundle_sha256)
    else:
        model, cfg, state = load_model(args.run/'last.pt', device)
        module = model.teachers[0].column_attention
        if module is None:
            raise ValueError('Expected a K2v2 checkpoint')
        rows = load_rows(cfg, 'valid', device)
        scores = {args.run.name: {case: score(module, value) for case, value in rows.items()}}
        extra = dict(stage='valid', step=state['step'], checkpoint_sha256=file_hash(args.run/'last.pt'),
                     semantic_gate=float(module.gate.tanh()))
    args.out.mkdir(parents=True, exist_ok=False)
    report(args.out, scores, extra)


if __name__ == '__main__':
    main()

"""Measure K2's real before/after E3 attention on valid, without intervening.

    python tools/probe_k2_row_attention.py capture --study STUDY --arm K2-B --out NEW_DIR --device cuda:0
    python tools/probe_k2_row_attention.py score --out NEW_DIR

Only the case reference branch in the normal last.pt teacher1 forward is observed.
Native labels are used for scoring, never for selecting slices or computing weights.
"""
import argparse
import csv
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import SimpleITK as sitk
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from levelkey.cli.score import predict_case
from levelkey.data.tissue_anchor import FAMILY, TISSUES
from levelkey.data.volume import CLASS_NAMES
from levelkey.evaluation.volumes import prepare_validation
from levelkey.models.row_semantics import TEMPERATURE
from levelkey.training.engine import load_model
from levelkey.utils import file_hash, read_json, seed_everything, write_json

G = 28
N = G * G
TISSUE_MAP = np.eye(4)[list(FAMILY)]


def cell_labels(png):
    """Native PNG [SI, AP] to model order [AP * G + SI, 20], by pixel centre."""
    y, x = [((np.arange(n) + .5) * G / n).astype(int) for n in png.shape]
    index = (x[None, :] * G + y[:, None]) * 20 + png
    counts = np.bincount(index.ravel(), minlength=N*20).reshape(N, 20)
    if not counts.sum(1).all():
        raise ValueError('Empty cell')
    return counts / counts.sum(1, keepdims=True)


def project(weights, keys, legal, reference):
    """Compute query x label shares, separately for SI=0 and for the whole window.

    weights [before/after, heads, queries, slots]. In unaugmented valid data the
    set of candidate columns depends only on SI, not the AP index of the query.
    """
    if weights.shape != (2, 4, N, 5*G) or keys.shape != (N, 5*G):
        raise ValueError('Expected E3 with four heads and a two-row radius')
    if not np.isfinite(weights).all() or weights.min() < 0 or weights[:, :, ~legal].any():
        raise ValueError('Invalid attention')
    np.testing.assert_allclose(weights.sum(-1), 1, atol=2e-6)
    if not (keys.reshape(G, G, -1) == keys[:G]).all():
        raise ValueError('Unexpected candidate layout')
    # Check every legal slot against the SI window, including the image edges.
    si = np.arange(N) % G
    delta = keys % G - si[:, None]
    row_error = 0.
    for d in range(-2, 3):
        select = legal & (delta == d)
        idx = np.flatnonzero((si+d >= 0) & (si+d < G))
        expected = np.arange(G)[None, :] * G + si[idx, None] + d
        np.testing.assert_array_equal(keys[select].reshape(-1, G), expected)
        w = weights[:, :, select].reshape(2, 4, len(idx), G)
        mass = w.sum(-1, dtype=np.float64)
        row_error = max(row_error, float(np.abs(mass[0]-mass[1]).max()))
        if d == 0:
            if not (mass > 0).all():
                raise ValueError('Cannot condition on a zero-mass row')
            # Each head gets equal weight, even when their SI weights differ.
            conditional = (w/mass[..., None]).mean(1)
    if row_error > 3e-6 or np.any(legal & (np.abs(delta) > 2)):
        raise ValueError('Row mass changed or invalid SI window')
    np.testing.assert_allclose(conditional[0], 1/G, atol=1e-7)
    # Matrix products batched by SI height. Retain original row and head
    # masses in "window"; normalize only the exact same row in "same".
    def retrieve(w, bank):
        query = w.reshape(2, G, G, -1).transpose(0, 2, 1, 3)
        hit = (query @ bank).transpose(0, 2, 1, 3).reshape(2, N, 20)
        np.testing.assert_allclose(hit.sum(2), 1, atol=2e-6)
        return hit.astype(np.float32)
    same = retrieve(conditional, reference.reshape(G, G, 20).transpose(1, 0, 2))
    window = retrieve(weights.mean(1, dtype=np.float64), reference[keys[:G]])
    return same, window, row_error


def tissue_logits(logits, reference):
    """Same-height pre-softmax mean per tissue, normalized for tissue area."""
    area = (reference @ TISSUE_MAP).reshape(G, G, 4).transpose(1, 0, 2)
    total = area.sum(axis=1, keepdims=True)
    weights = np.divide(area, total, out=np.zeros_like(area), where=total > 0)
    by_si = logits.reshape(G, G, G).transpose(1, 0, 2)
    return (by_si @ weights).transpose(1, 0, 2).reshape(N, 4).astype(np.float32)


class Recorder:
    """Collect untouched weights from the existing RowMixer recorder hook."""
    def __init__(self, ref):
        self.ref = ref
        self.data = {}
        self.source = self.self_pairs = None

    def add(self, batch, active, legal, key_valid, before, after, gate, valid, mass,
            qb, kb, similarity, query, key, indices, *, correction=None):
        if not active.any():
            return  # padded microbatch slot
        idx = self.source[batch]
        if (idx in self.data or self.self_pairs[idx] != (idx == self.ref)
                or not active.all() or not valid[:, 3].all()):
            raise ValueError('Slice, self-reference or row mask mismatch')
        logits = similarity / TEMPERATURE
        if correction is not None:
            logits = logits + correction
        si = torch.arange(N, device=indices.device) % G
        same = legal & (indices % G == si[:, None])
        self.data[idx] = (torch.stack((before, after)).cpu().numpy(),
                          indices.cpu().numpy(), legal.cpu().numpy(),
                          gate[:, 3].cpu().numpy(), logits[same].reshape(N, G).cpu().numpy())

    def save(self, target, names, label_dir, expected):
        if sorted(self.data) != list(range(len(names))):
            raise ValueError('Missing or duplicated slice')
        # The forward has finished and the native predictions have been checked.
        grids = []
        for name in names:
            with Image.open(label_dir/name) as f:
                grids.append(cell_labels(np.array(f)))
        same, window, gates, tv, scores = [], [], [], [], []
        worst = 0.
        for idx in range(len(names)):
            w, keys, valid, gate, logits = self.data.pop(idx)
            s, v, error = project(w, keys, valid, grids[self.ref])
            scores.append(tissue_logits(logits, grids[self.ref]))
            worst = max(worst, error)
            same.append(s)
            window.append(v)
            gates.append(gate)
            tv.append(.5*np.abs(w[1]-w[0]).sum(-1).mean(-1, dtype=np.float64))
        # This tests the observed attention independently of segmentation Dice.
        np.testing.assert_allclose(np.mean(tv, axis=0), expected['tv_per_head'], atol=1e-6)
        np.savez_compressed(target, names=names, ref=self.ref, gt=np.asarray(grids, dtype=np.float32),
                            same=same, window=window, same_gate=gates, same_tissue_logits=scores)
        return dict(slices=len(names), reference=names[self.ref], queries=len(names)*N,
                    max_row_mass_error=worst, mean_tv=float(np.mean(tv)),
                    prediction_mismatches=0, sha256=file_hash(target))


@torch.inference_mode()
def capture(study, out, device, name='K2'):
    arm = Path('pct10')/f'JOINT-pos-TA-{name}'
    run = study/arm
    scored = study/'evaluation/last_valid_offset_linear'/arm
    results = read_json(scored/'results.json')
    checkpoint = run/'last.pt'
    if (results['checkpoint_sha256'] != file_hash(checkpoint) or
            (results['split'], results['network'], results['upsample'], results['checkpoint_kind'])
            != ('valid', 'teacher1', 'offset_linear', 'last')):
        raise ValueError('Wrong validation or checkpoint')
    model, cfg, state = load_model(checkpoint, device)
    if not (cfg.row_bundle and state['step'] == cfg.max_steps == results['step']):
        raise ValueError('Expected completed K2')
    seed_everything(cfg)
    model.eval()
    mixer = model.teachers[0].reference_adapters[0].row_mixer
    out.mkdir(parents=True, exist_ok=False)
    valid = read_json(run/f"valid_step_{state['step']}.json")['teacher1']
    expected = {c['case']: c['row_semantics'] for c in valid['cases']}
    saved = {c['case']: c['prediction_sha256'] for c in results['cases']}
    dataset, records = prepare_validation(cfg, split='valid')
    if set(expected) != set(saved) or set(saved) != {r['case'] for r in records}:
        raise ValueError('Inconsistent case lists')
    indices = {name: i for i, name in enumerate(dataset.names)}
    info = {}
    for n, rec in enumerate(records, 1):
        case = rec['case']
        observer = Recorder(dataset.reference_cache.selected[case])
        mixer.recorder = observer
        try:
            pred = predict_case(model, dataset, indices, rec, device, 'teacher1', cfg.eval_batch_size,
                                methods=('offset_linear',))['offset_linear']
        finally:
            mixer.recorder = None
        path = scored/'predictions'/f'{case}.mha'
        if saved[case] != file_hash(path):
            raise ValueError(f'{case}: saved prediction changed')
        np.testing.assert_array_equal(pred, sitk.GetArrayFromImage(sitk.ReadImage(str(path))))
        info[case] = observer.save(out/f'{case}.npz', rec['slice_names'],
                                   dataset.root/'label', expected[case])
        print(f"{n}/{len(records)} {case} queries={info[case]['queries']} "
              f"mass_error={info[case]['max_row_mass_error']:.3g} prediction_matches=True", flush=True)
    write_json(out/'capture.json', dict(arm=name, step=state['step'], checkpoint=str(checkpoint.resolve()),
               checkpoint_sha256=results['checkpoint_sha256'], seed=cfg.seed, split='valid', network='teacher1',
               upsample='offset_linear', mean_dice=results['overall']['dice'], cases=info))


def measure(case, subset, scope, source, target, query, shares, present_only=True):
    """Weight a query by its target GT fraction, then average within one case.

    shares [slices, before/after, positions, reference tissues (or labels)].
    Exclusion uses GT availability in the original uniform row, never the
    rearranged model's preferences.
    """
    eligible = shares[:, 0, :, target] > 0 if present_only else np.ones_like(query, dtype=bool)
    weights = query * eligible
    n = weights.sum()
    if n == 0:
        return None
    avg = np.einsum('sq,stqc->tc', weights, shares, optimize=True) / n
    np.testing.assert_allclose(avg.sum(-1), 1, atol=2e-6)
    before, after = avg[:, target]
    change = shares[:, 1, :, target] - shares[:, 0, :, target]
    row = dict(case=case, subset=subset, scope=scope, query=source,
               total_equivalent_queries=query.sum(), eligible_equivalent_queries=n,
               eligible_pct=100*n/query.sum(), before_pct=100*before, after_pct=100*after,
               delta_pp=100*(after-before), improved_query_pct=100*weights[change > 1e-7].sum()/n)
    if shares.shape[-1] == 4:
        for k, name in enumerate(TISSUES):
            row['before_'+name] = 100*avg[0, k]
            row['after_'+name] = 100*avg[1, k]
    return row


def case_rows(case, data):
    gt = data['gt'].astype(np.float64)
    ref = int(data['ref'])
    same = data['same'].astype(np.float64)
    window = data['window'].astype(np.float64) @ TISSUE_MAP
    tissue = gt @ TISSUE_MAP
    within = same @ TISSUE_MAP
    # The baseline must equal the unweighted native tissue fraction in
    # exactly this SI row, regardless of target slice and AP column.
    expected = gt[ref].reshape(G, G, 20).mean(0)
    np.testing.assert_allclose(same[:, 0], np.broadcast_to(expected[np.arange(N) % G],
                                                          same[:, 0].shape), atol=1e-6)
    for subset, take in (('all', np.ones(len(gt), dtype=bool)),
                         ('nonself', np.arange(len(gt)) != ref),
                         ('self', np.arange(len(gt)) == ref)):
        for k, name in enumerate(TISSUES):
            q = tissue[..., k] * take[:, None]
            yield measure(case, subset, 'same', name, k, q, within)
            yield measure(case, subset, 'same_all_rows', name, k, q, within, False)
            yield measure(case, subset, 'window', name, k, q, window, False)
            yield measure(case, subset, 'majority', name, k, (q > .5).astype(float), within)
        if subset != 'self':
            for c, name in enumerate(CLASS_NAMES[1:], 1):
                q = gt[..., c] * take[:, None]
                yield measure(case, subset, 'by_label_tissue', name, FAMILY[c], q, within)
                yield measure(case, subset, 'by_label_exact', name, c, q, same)


def paired(rows):
    """Paired percentile interval, resampling patients rather than queries."""
    x = np.array([[r['before_pct'], r['after_pct']] for r in rows])
    d = x[:, 1] - x[:, 0]
    low, high = None, None
    if len(x) > 1:
        ids = np.random.default_rng(42).integers(0, len(x), (10000, len(x)))
        low, high = np.percentile(d[ids].mean(1), [2.5, 97.5])
    return dict(cases=len(d), before_pct=x[:, 0].mean(), after_pct=x[:, 1].mean(),
                delta_pp=d.mean(), ci95_low=low, ci95_high=high,
                improved=int((d > 1e-5).sum()), declined=int((d < -1e-5).sum()))


def save_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)


def matched_rows(case, data):
    """Hold patient, target slice, SI and reference keys fixed while comparing real queries."""
    gt = data['gt'].astype(float) @ TISSUE_MAP
    q = gt.reshape(-1, G, G, 4)
    attn = (data['same'].astype(float) @ TISSUE_MAP).reshape(-1, 2, G, G, 4)
    # Only use distinct Query cells with a strict GT majority of their own tissue.
    dominant = q > .5
    scores = (data['same_tissue_logits'].reshape(q.shape)
              if 'same_tissue_logits' in data else None)
    candidates = q[int(data['ref'])].sum(axis=0) > 0
    nonself = np.arange(len(q)) != int(data['ref'])
    for a, b in ((1, 2), (1, 3), (2, 3)):
        eligible = ((dominant[..., a].any(1) & dominant[..., b].any(1))
                    & (candidates[:, a] & candidates[:, b])[None, :])
        for subset, valid in [('all', eligible), ('nonself', eligible & nonself[:, None])]:
            if not valid.any():
                continue
            for target, other in ((a, b), (b, a)):
                def share(c):
                    weights = dominant[..., c]
                    mass = (attn[..., target] * weights[:, None]).sum(2)
                    return 100*(mass / np.maximum(1, weights.sum(1))[:, None]).transpose(0, 2, 1)[valid].mean(0)
                own, alt = share(target), share(other)
                np.testing.assert_allclose(own[0], alt[0], atol=1e-5)
                row = dict(case=case, subset=subset, target=TISSUES[target], other_query=TISSUES[other],
                           pairs=int(valid.sum()), baseline_pct=own[0], own_pct=own[1], other_pct=alt[1],
                           own_advantage_pp=own[1]-alt[1])
                if scores is not None:
                    weights = dominant[..., target]
                    diff = scores[..., target] - scores[..., other]
                    # [slice, AP, SI]. Average the Query columns, keeping SI.
                    by_row = (diff * weights).sum(1) / np.maximum(1, weights.sum(1))
                    row['own_logit_margin'] = by_row[valid].mean()
                yield row


def foreground_rows(rows):
    """Conditional tissue shares computed within case, before case averaging."""
    for row in rows:
        if row['query'] not in TISSUES[1:]:
            continue
        def conditional(stage):
            total = sum(row[stage+'_'+c] for c in TISSUES[1:])
            return 100*row[stage+'_'+row['query']]/total
        before, after = conditional('before'), conditional('after')
        yield dict(case=row['case'], subset=row['subset'], scope=row['scope'], query=row['query'],
                   before_pct=before, after_pct=after, delta_pp=after-before)


def matched_summary(rows):
    groups = {}
    for r in rows:
        groups.setdefault((r['subset'], r['target'], r['other_query']), []).append(r)
    for (subset, target, other), values in groups.items():
        stats = paired([dict(before_pct=r['other_pct'], after_pct=r['own_pct']) for r in values])
        row = dict(subset=subset, target=target, other_query=other, cases=stats['cases'],
                   pairs=sum(r['pairs'] for r in values),
                   baseline_pct=np.mean([r['baseline_pct'] for r in values]),
                   own_pct=stats['after_pct'], other_pct=stats['before_pct'],
                   own_advantage_pp=stats['delta_pp'], ci95_low=stats['ci95_low'],
                   ci95_high=stats['ci95_high'], own_higher=stats['improved'], own_lower=stats['declined'])
        if 'own_logit_margin' in values[0]:
            gap = paired([dict(before_pct=0., after_pct=r['own_logit_margin']) for r in values])
            row.update(own_logit_margin=gap['delta_pp'], margin_ci95_low=gap['ci95_low'],
                       margin_ci95_high=gap['ci95_high'])
        yield row


def score(out):
    receipt = read_json(out/'capture.json')
    rows, summary, transfers, matched = [], [], [], []
    for case, info in receipt['cases'].items():
        path = out/f'{case}.npz'
        if file_hash(path) != info['sha256']:
            raise ValueError(f'{case}: saved arrays changed')
        with np.load(path, allow_pickle=False) as data:
            current = [r for r in case_rows(case, data) if r is not None]
            matched.extend(matched_rows(case, data))
        rows.extend(current)
        for subset, scope in sorted({(r['subset'], r['scope']) for r in current}):
            group = [r for r in current if (r['subset'], r['scope']) == (subset, scope)
                     and r['query'] in TISSUES[1:]]
            if len(group) == 3:
                rows.append(dict(case=case, subset=subset, scope=scope, query='foreground_macro',
                                 **{k: np.mean([r[k] for r in group])
                                    for k in ('before_pct', 'after_pct', 'delta_pp')}))
    groups = {}
    conditional = []
    for row in rows:
        groups.setdefault((row['subset'], row['scope'], row['query']), []).append(row)
    for (subset, scope, query), values in groups.items():
        key = dict(subset=subset, scope=scope, query=query)
        result = dict(**key, **paired(values))
        if query != 'foreground_macro':
            result.update(eligible_pct=np.mean([r['eligible_pct'] for r in values]),
                          improved_query_pct=np.mean([r['improved_query_pct'] for r in values]),
                          equivalent_queries=sum(r['eligible_equivalent_queries'] for r in values))
        summary.append(result)
        if query in TISSUES:
            if query != 'background':
                conditional.append(dict(**key, **paired(list(foreground_rows(values)))))
            for target in TISSUES:
                movement = [dict(before_pct=r['before_'+target], after_pct=r['after_'+target])
                            for r in values]
                transfers.append(dict(**key, target=target, **paired(movement)))
        if scope == 'same':
            print(f"{subset:8} {query:18} n={result['cases']:2} "
                  f"{result['before_pct']:.3f} -> {result['after_pct']:.3f} "
                  f"({result['delta_pp']:+.3f} pp)")
    save_csv(out/'per_case.csv', rows)
    save_csv(out/'summary.csv', summary)
    save_csv(out/'transfers.csv', transfers)
    comparison = list(matched_summary(matched))
    save_csv(out/'matched.csv', comparison)
    save_csv(out/'matched_per_case.csv', matched)
    save_csv(out/'foreground_only.csv', conditional)
    write_json(out/'summary.json', dict(bootstrap=dict(seed=42, draws=10000, unit='case'),
               cases=len(receipt['cases']), slices=sum(c['slices'] for c in receipt['cases'].values()),
               queries=sum(c['queries'] for c in receipt['cases'].values()),
               metrics=summary, transfers=transfers, foreground_only=conditional, matched=comparison))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('capture', 'score'))
    parser.add_argument('--study', type=Path)
    parser.add_argument('--arm', choices=('K2', 'K2-A', 'K2-B'), default='K2')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    if args.stage == 'capture':
        if not args.study:
            parser.error('--study is required for capture')
        capture(args.study, args.out, torch.device(args.device), args.arm)
    else:
        score(args.out)


if __name__ == '__main__':
    main()

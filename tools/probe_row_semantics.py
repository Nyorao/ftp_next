"""Frozen BiomedCLIP probes on the 17 labelled SPIDER train references.

See docs/row_semantics_plan_20261221.md for the protocol. 'check' verifies
data, samples and texts. 'run' also scores AP directions and full SI rows.
No training, validation labels, hidden labels or patient-specific prompts.
"""
import argparse
import csv
from pathlib import Path
import sys

import numpy as np
from PIL import Image
from scipy.special import softmax
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from levelkey.data.reference_cache import group_names, select_reference
from levelkey.data.tissue_anchor import FAMILY, TISSUES
from levelkey.inference.predictor import legacy_gray8
from levelkey.utils import file_hash, read_json, write_json
from tools import probe_disc_boundary_directions as probe
from tools.disc_prompts import encode_sentences

GRID = 28
OFFSET_MM = 16.
SCALES = (12, 48, 96)
TEMPERATURE = 0.1
DIRECTIONS = dict(medical=('anterior to', 'posterior to'),
                  plain=('in front of', 'behind'), screen=('to the left of', 'to the right of'))
# Indexed by the same four tissue families as the anchor. No AP sign for background.
NAMES = ('surrounding soft tissue', 'part of a vertebra', 'the spinal canal', 'an intervertebral disc')
ATTRIBUTES = ('surrounding tissue with heterogeneous texture', 'bone with a dark cortical outline',
              'a canal with fluid signal and nerve roots', 'disc tissue with a layered appearance')
COMBINED = ('heterogeneous soft tissue surrounding the spine',
            'a vertebral body with a dark cortical outline anterior to the spinal canal',
            'the spinal canal with fluid and nerve roots posterior to the vertebral body',
            'a layered intervertebral disc anterior to the spinal canal')
RELATIONS = (None, ('the vertebral body', 'anterior to', 'posterior to', 'the spinal canal'),
             ('the spinal canal', 'posterior to', 'anterior to', 'the vertebral body'),
             ('the intervertebral disc', 'anterior to', 'posterior to', 'the spinal canal'))


def prompts():
    texts = {}
    for kind, words in DIRECTIONS.items():
        for side, word in zip(('front', 'back'), words):
            texts[f'{kind}_{side}'] = f'The center of this sagittal MRI patch is {word} the spinal canal.'
    for c, (name, attr, rel) in enumerate(zip(NAMES, ATTRIBUTES, RELATIONS)):
        prefix = 'The center of this sagittal T2 MRI patch shows '
        texts[f'name{c}'] = prefix + name + '.'
        texts[f'attr{c}'] = prefix + attr + '.'
        if rel:
            subject, positive, negative, anchor = rel
            for sign, word in (('pos', positive), ('neg', negative)):
                texts[f'{sign}{c}'] = f'{prefix}{subject} {word} {anchor}.'
        texts[f'joint{c}'] = prefix + COMBINED[c] + '.'
    return texts


def unit_difference(a, b):
    direction, length = probe.unit(a - b)
    if not np.isfinite(direction).all():
        raise ValueError('Degenerate direction in paired prompts')
    return direction, length


def text_features(hub):
    probe.check_revisions(hub, False)
    sentences = prompts()
    vec, info = encode_sentences(hub, list(sentences.values()))
    if info['truncated'] or not np.isfinite(info['logit_scale']) or info['logit_scale'] <= 0:
        raise ValueError('Invalid tokenizer output or logit scale')
    lookup = dict(zip(sentences, vec.double().numpy()))
    bank = {k: np.stack([lookup[f'{k}{c}'] for c in range(4)]) for k in ('name', 'attr', 'joint')}
    norms = {}
    for key in DIRECTIONS:
        bank[key], norms[key] = unit_difference(lookup[key+'_front'], lookup[key+'_back'])
    bank['rel'] = np.zeros_like(bank['name'])
    for c in (1, 2, 3):
        bank['rel'][c], norms[TISSUES[c]] = unit_difference(lookup[f'pos{c}'], lookup[f'neg{c}'])
    return bank, dict(tower=info, difference_norms=norms, sentences=sentences)


def grid_mm(shape, spacing):
    centers = np.moveaxis(np.indices((GRID, GRID)), 0, -1)
    return ((centers + .5) * np.asarray(shape) / GRID - .5) * spacing


def coverage(labels):
    """Fraction of each tissue in each E3 cell, by native pixel centres."""
    y, x = [np.floor((np.arange(n) + .5) * GRID / n).astype(int) for n in labels.shape]
    cell = y[:, None] * GRID + x
    values = cell * 4 + np.asarray(FAMILY)[labels]
    counts = np.bincount(values.ravel(), minlength=GRID*GRID*4).reshape(GRID, GRID, 4)
    if not counts.sum(-1).all():
        raise ValueError('Native image smaller than the E3 grid')
    return counts / counts.sum(-1, keepdims=True)


def half_span(fov):
    return fov * (1 - 1 / probe.PATCH) / 2


def complete(centers, shape, spacing, fov):
    span = half_span(fov)
    return ((centers >= span) & (centers <= (np.asarray(shape)-1)*spacing - span)).all(-1)


def ap_pairs(labels, spacing):
    """One matched pair per usable SI row. No valid/test images are used."""
    pairs, same = [], []
    for y in grid_mm(labels.shape, spacing)[:, 0, 0]:
        row = int(np.rint(y / spacing[0]))
        canal = np.flatnonzero(labels[row] == 10)
        if not len(canal) or np.any(np.diff(canal) != 1):
            continue
        ends = canal[[0, -1]] * spacing[1]
        x = ends.mean() + np.array([-OFFSET_MM, OFFSET_MM])
        centers = np.column_stack(([row*spacing[0]] * 2, x))
        if not complete(centers, labels.shape, spacing, 96).all():
            continue
        if np.max(np.abs(x[:, None] - ends)) > half_span(48):
            continue
        tissue = np.asarray(FAMILY)[probe.nearest_label(labels, centers, spacing)]
        if 2 in tissue:
            continue
        pairs.append(centers)
        same.append(tissue[0] == tissue[1])
    return np.asarray(pairs, float).reshape(-1, 2, 2), np.asarray(same, bool)


def disc_canal_pairs(labels, grid, spacing, fov):
    """Diagnostic only. Score these pairs using full-grid predictions."""
    cell = probe.nearest_label(labels, grid, spacing)
    inside = complete(grid, labels.shape, spacing, fov)
    disc = (cell >= 11) & (cell <= 19) & inside
    canal = (cell == 10) & inside
    x = grid[:, :, 1]
    paired = disc[:, :, None] & canal[:, None, :] & (abs(x[:, :, None]-x[:, None, :]) <= half_span(fov))
    return np.argwhere(paired)


def study(args):
    inputs = probe.study_inputs(args)
    rc = inputs['split']['reference_conditioning']
    base = inputs['run'].parent
    if (args.budget != 10 or read_json(inputs['run']/'config.json')['seed'] != 42 or
            len(inputs['labelled']) != 17 or inputs['labelled_slices'] != 344):
        raise ValueError('This protocol is fixed to seed 42, pct10, 17 labelled cases / 344 slices')
    cache = base / 'cache/train/manifest.json'
    if (file_hash(base/'A/last.pt') != rc['teacher_sha256'] or
            file_hash(cache) != rc['cache_manifest_sha256'] or
            file_hash(inputs['manifest_path']) != rc['geometry']['manifest_sha256']):
        raise ValueError('Study, cache or geometry provenance mismatch')
    manifest = read_json(cache)
    if (manifest['teacher_sha256'] != rc['teacher_sha256'] or
            manifest['split'] != 'train' or not manifest['complete']):
        raise ValueError('Invalid train cache')
    return inputs, manifest['slices']


def references(args, inputs, stats):
    files = group_names(inputs['split']['labeled_files'])
    png = args.spider / 'slice_png_order/train'
    for case in inputs['labelled']:
        names = files[case]
        idx = select_reference([stats[n] for n in names])
        name = names[idx]
        record = inputs['records']['train', case]
        image_path, label_path, _ = probe.source_paths(inputs, 'z1', case)
        image, plan = probe.read_canonical(image_path, record, 'image', check_hash=True)
        mask, _ = probe.read_canonical(label_path, record, 'label')
        k = len(names)-1-idx if 0 in plan['flip_canonical_axes'] else idx
        with Image.open(png/'image'/name) as img, Image.open(png/'label'/name) as lab:
            if (file_hash(png/'image'/name) != stats[name]['image_sha256'] or
                    not np.array_equal(legacy_gray8(image[k]).T, np.asarray(img)) or
                    not np.array_equal(mask[k].T, np.asarray(lab))):
                raise ValueError(f'{name}: acquisition order or geometry mismatch')
        plane = probe.normalise01(image[k].T)
        if plane is None:
            raise ValueError(f'{case}: constant reference')
        yield case, name, plane, mask[k].T, np.asarray(probe.plane_spacing(plan))


def direction_metrics(pair_features, same, bank):
    """Score AP contrast within each pair for all three templates."""
    result = {}
    for fov, x in pair_features.items():
        for key in DIRECTIONS:
            correct = probe.win((x[:, 0] - x[:, 1]) @ bank[key])
            for label, use in [('same', same), ('all', np.ones_like(same))]:
                if use.any():
                    result[f'{key}_{fov}_{label}'] = float(correct[use].mean())
    return result


def tissue_scores(features, bank, scale):
    """[SI, AP, embedding] to fixed four-tissue responses for each ablation."""
    def response(fov, key):
        return softmax(scale * (features[fov] @ bank[key].T), axis=-1)

    # Even the no-relation controls see the wide field of view.
    name = (response(48, 'name') + response(96, 'name')) / 2
    attr = response(12, 'attr')
    rel = response(96, 'rel')
    return dict(T0=name, T1=(name + attr)/2, T2=(name + rel)/2, T3=(name + attr + rel)/3,
                joint=response(96, 'joint'), neutral=(name + attr + .25)/3,
                uniform=np.full_like(name, .25))


def row_metrics(scores, fractions, pairs, interior):
    """A query for each tissue searches ALL AP positions. GT enters scoring only."""
    if scores.shape != fractions.shape or not np.isfinite(scores).all():
        raise ValueError('Invalid tissue scores')
    weights = softmax(scores / TEMPERATURE, axis=1)
    mass = (weights * fractions).sum(1)
    # Sensitivity check: restrict the search to keys with full 96 mm coverage.
    keep = interior[:, :, None]
    restricted = weights * keep
    restricted /= np.maximum(restricted.sum(1, keepdims=True), 1e-12)
    inner_mass = (restricted * fractions).sum(1)
    best = scores >= scores.max(axis=1, keepdims=True) - probe.TIE
    top = (best * fractions).sum(1) / best.sum(1)
    result = {}
    for c, tissue in enumerate(TISSUES):
        present = fractions[:, :, c].sum(1) > 0
        if present.any():
            result[f'M_{tissue}'] = float(mass[present, c].mean())
            result[f'top1_{tissue}'] = float(top[present, c].mean())
        inside = (fractions[:, :, c] * interior).sum(1) > 0
        if inside.any():
            result[f'interior_{tissue}'] = float(inner_mass[inside, c].mean())
    for metric in ('M', 'top1', 'interior'):
        foreground = [f'{metric}_{k}' for k in TISSUES[1:]]
        if all(k in result for k in foreground):
            result[metric] = float(np.mean([result[k] for k in foreground]))
    for fov, indices in pairs.items():
        if len(indices):
            row, d, c = indices.T
            disc = probe.win(scores[row, d, 3] - scores[row, c, 3])
            canal = probe.win(scores[row, c, 2] - scores[row, d, 2])
            result[f'pair_{fov}'] = float((disc + canal).mean()/2)
    return result


def summarize(cases):
    """Paired differences across cases, never treating cells as independent."""
    boot = probe.Bootstrap(sorted(cases))
    values = {k: {c: v[k] for c, v in cases.items() if k in v}
              for k in sorted({k for v in cases.values() for k in v})}
    return boot, values, {k: boot.interval(v) for k, v in values.items()}


def decision(rows):
    boot, scores, summary = summarize(rows)
    pairs = [('T3', 'T1'), ('T2', 'T0'), ('T1', 'T0'), ('T3', 'neutral'),
             ('T3', 'uniform'), ('joint', 'T3')]
    deltas = {f'{a}-{b}': boot.paired(scores[f'{a}_M'], scores[f'{b}_M']) for a, b in pairs}
    primary = deltas['T3-T1']
    if primary['n'] != len(rows):
        raise ValueError('Missing case(s) in the primary comparison')
    route = 'K0_K2' if primary['mean'] > 0 else 'supervised_relation_alignment'
    secondary = {key: boot.paired(scores.get('T3_'+key, {}), scores.get('T1_'+key, {}))
                 for key in ('interior', 'top1', 'pair_48', 'pair_96', 'M_disc', 'M_canal', 'M_vertebra')}
    return dict(retrieval=summary, paired_M=deltas, secondary_T3_minus_T1=secondary,
                primary='T3-T1', next_step=route)


def embed(tower, image, spacing, centers, fov, batch):
    flat = centers.reshape(-1, 2)
    chunks = []
    for i in range(0, len(flat), batch):
        patches = probe.render_patches(image, flat[i:i+batch], fov, spacing, tower.device)
        chunks.append(tower(patches).double().numpy())
    vectors = np.concatenate(chunks).reshape(*centers.shape[:-1], -1)
    if not np.allclose(np.linalg.norm(vectors, axis=-1), 1., atol=1e-4):
        raise ValueError('Invalid image embedding norm')
    return vectors


def per_case_csv(path, records):
    fields = sorted({k for v in records.values() for k in v})
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, ['case', *fields])
        writer.writeheader()
        for case, metrics in sorted(records.items()):
            writer.writerow(dict(case=case, **metrics))


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=('check', 'run'))
    p.add_argument('--study', type=Path, required=True)
    p.add_argument('--spider', type=Path, default=Path('/data/zhp/dataset_spine_for_next/spider'))
    p.add_argument('--hub', type=Path, default=Path.home()/'.cache/huggingface/hub')
    p.add_argument('--device', default='cpu')
    p.add_argument('--batch', type=int, default=32)
    p.add_argument('--out', type=Path, required=True)
    p.set_defaults(arm='JOINT-pos-TA', budget=10, geometry_manifest=None)
    args = p.parse_args()
    if args.batch < 1 or (args.out.exists() and (not args.out.is_dir() or any(args.out.iterdir()))):
        p.error('Use a positive batch size and a fresh output directory')
    inputs, stats = study(args)
    bank, text = text_features(args.hub)
    data, inventory = {}, {}
    for case, name, image, labels, spacing in references(args, inputs, stats):
        pts, same = ap_pairs(labels, spacing)
        grid = grid_mm(labels.shape, spacing)
        pairs = {f: disc_canal_pairs(labels, grid, spacing, f) for f in (48, 96)}
        truth = coverage(labels)
        interior = complete(grid, labels.shape, spacing, 96)
        data[case] = (image, spacing, pts, same, grid, pairs, truth, interior)
        inventory[case] = dict(reference=name, image_sha256=stats[name]['image_sha256'],
                               label_sha256=probe.array_hash(labels), spacing_si_ap=spacing.tolist(),
                               directions=len(pts), same=int(same.sum()),
                               pairs_48=len(pairs[48]), pairs_96=len(pairs[96]),
                               padded_96=int((~interior).sum()),
                               rows_inside=((truth * interior[:, :, None]).sum(1) > 0).sum(0).tolist(),
                               rows_present=(truth.sum(1) > 0).sum(0).tolist())
    totals = {k: sum(v[k] for v in inventory.values())
              for k in ('directions', 'same', 'pairs_48', 'pairs_96', 'padded_96')}
    if not all(v['same'] for v in inventory.values()):
        raise ValueError('Empty same-tissue AP sample in a case')
    provenance = inputs['split']['reference_conditioning']
    receipt = dict(mode=args.mode, study=str(args.study.resolve()), seed=42, budget=10, grid=GRID,
                   fields_mm=SCALES, ap_offset_mm=OFFSET_MM, temperature=TEMPERATURE,
                   tissues=TISSUES, prompts=text, cases=inventory, counts=totals,
                   probe_sha256=file_hash(__file__), split_sha256=file_hash(inputs['run']/'split.json'),
                   cache_sha256=provenance['cache_manifest_sha256'], teacher_sha256=provenance['teacher_sha256'],
                   geometry_sha256=provenance['geometry']['manifest_sha256'])
    out = args.out
    write_json(out/'protocol.json', receipt)
    np.savez(out/'text.npz', **bank)
    print(f'{len(data)} training references: {totals}', flush=True)
    if args.mode == 'check':
        return

    tower = probe.load_tower(args)
    if tower.info['weights_sha256'] != text['tower']['weights_sha256']:
        raise ValueError('Text and image towers are from different checkpoints')
    write_json(out/'vision.json', dict(device=args.device, batch=args.batch, **tower.info))
    direction, rows = {}, {}
    for case, (image, spacing, centers, same, *_) in data.items():
        features = {f: embed(tower, image, spacing, centers, f, args.batch) for f in (48, 96)}
        direction[case] = direction_metrics(features, same, bank)
        print(f'directions {case}', flush=True)
    per_case_csv(out/'directions.csv', direction)
    direction_summary = summarize(direction)[2]
    write_json(out/'directions.json', direction_summary)
    for case, (image, spacing, _, _, grid, pairs, truth, interior) in data.items():
        features = {f: embed(tower, image, spacing, grid, f, args.batch) for f in SCALES}
        methods = tissue_scores(features, bank, text['tower']['logit_scale'])
        np.savez(out/f'{case}_scores.npz', **methods)
        rows[case] = {f'{name}_{metric}': value for name, scores in methods.items()
                      for metric, value in row_metrics(scores, truth, pairs, interior).items()}
        print(f'retrieval {case}', flush=True)
    per_case_csv(out/'retrieval.csv', rows)
    result = decision(rows)
    result['direction_above_chance'] = direction_summary['medical_96_same']['mean'] > .5
    write_json(out/'summary.json', result)
    print('T3-T1:', result['paired_M']['T3-T1'], 'Next:', result['next_step'])


if __name__ == '__main__':
    main()

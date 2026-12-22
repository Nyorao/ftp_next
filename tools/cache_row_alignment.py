"""Cache the frozen 96 mm image vectors for the labelled row-alignment experiment."""
from pathlib import Path
import argparse
import sys

import numpy as np
from scipy.special import softmax
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from levelkey.utils import file_hash, read_json, write_json
from tools import probe_row_semantics as row


def inputs(args):
    protocol = read_json(args.baseline / 'protocol.json')
    if (protocol['mode'] != 'run' or protocol['probe_sha256'] != file_hash(row.__file__)
            or protocol['prompts']['sentences'] != row.prompts() or protocol['grid'] != row.GRID
            or protocol['temperature'] != row.TEMPERATURE or protocol['fields_mm'] != list(row.SCALES)
            or protocol['seed'] != 42 or protocol['budget'] != 10):
        raise ValueError('Expected a complete seed 42 pct10 baseline with the current prompts and grid')
    args.study = Path(protocol['study'])
    args.budget, args.arm, args.geometry_manifest = 10, 'JOINT-pos-TA', None
    data, stats = row.study(args)
    rc = data['split']['reference_conditioning']
    if (sorted(data['labelled']) != sorted(protocol['cases']) or
            file_hash(data['run']/'split.json') != protocol['split_sha256'] or
            rc['teacher_sha256'] != protocol['teacher_sha256'] or
            rc['geometry']['manifest_sha256'] != protocol['geometry_sha256'] or
            rc['cache_manifest_sha256'] != protocol['cache_sha256']):
        raise ValueError('Input study does not match the frozen baseline')
    return protocol, data, stats


def references(args, protocol, data, stats):
    for case, name, image, labels, spacing in row.references(args, data, stats):
        original = protocol['cases'][case]
        if (original['reference'] != name or stats[name]['image_sha256'] != original['image_sha256']
                or original['label_sha256'] != row.probe.array_hash(labels)
                or original['spacing_si_ap'] != spacing.tolist()):
            raise ValueError(f'{case}: reference changed')
        yield case, image, labels, spacing, row.grid_mm(labels.shape, spacing)


def check_baseline(features, texts, scale, scores):
    """Both reconstructions of R must match the original image/text scores."""
    if features.shape != (row.GRID, row.GRID, 512) or not np.isfinite(features).all():
        raise ValueError('Invalid 96 mm vectors')
    relation = softmax(scale * (features.astype(float) @ texts['rel'].T), axis=-1)
    errors = [np.max(abs(relation - r)) for r in (
        3 * scores['T3'] - 2 * scores['T1'], 2 * scores['T2'] - scores['T0'])]
    if not np.isfinite(errors).all() or max(errors) > 1e-4:
        raise ValueError(f'Cannot reproduce the frozen relation response: {errors}')
    return float(max(errors))


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--baseline', type=Path, required=True)
    p.add_argument('--spider', type=Path, default=Path('/data/zhp/dataset_spine_for_next/spider'))
    p.add_argument('--hub', type=Path, default=Path.home()/'.cache/huggingface/hub')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--device', default='cpu')
    args = p.parse_args()
    protocol, data, stats = inputs(args)
    args.out.mkdir(parents=True, exist_ok=False)
    info = read_json(args.baseline/'vision.json')
    args.batch = info['batch']
    tower = row.probe.load_tower(args)
    if tower.info != {k: v for k, v in info.items() if k not in ('device', 'batch')}:
        raise ValueError('Vision tower differs from the baseline')
    manifest = dict(baseline=str(args.baseline.resolve()), cache_script=file_hash(__file__),
                    protocol_sha256=file_hash(args.baseline/'protocol.json'),
                    text_sha256=file_hash(args.baseline/'text.npz'), vision=info, cases={})
    with np.load(args.baseline/'text.npz') as texts:
        for case, image, _, spacing, grid in references(args, protocol, data, stats):
            vectors = row.embed(tower, image, spacing, grid, 96, args.batch).astype(np.float32)
            source = args.baseline/f'{case}_scores.npz'
            with np.load(source) as scores:
                error = check_baseline(vectors, texts, protocol['prompts']['tower']['logit_scale'], scores)
            dest = args.out/f'{case}.npy'
            np.save(dest, vectors)
            manifest['cases'][case] = dict(sha256=file_hash(dest), scores_sha256=file_hash(source),
                                           max_relation_error=error)
            print(case, 'max_relation_error', error, flush=True)
    if sorted(manifest['cases']) != sorted(protocol['cases']):
        raise ValueError('Missing cases in the 96 mm cache')
    write_json(args.out/'manifest.json', manifest)
    print('Completed', len(manifest['cases']), 'cases')


if __name__ == '__main__':
    main()

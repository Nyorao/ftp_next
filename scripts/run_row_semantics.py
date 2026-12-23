"""Train one fixed-reference E3 arm (K2, K2-A or K2-B) and score completed arms on valid."""
import argparse
from dataclasses import replace
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from levelkey.config import load_config
from levelkey.data.row_features import read_bundle
from levelkey.utils import file_hash, read_json, write_json
from scripts.run_pseudo_anchor import train

NAME = 'JOINT-pos-TA-K2'
ARMS = {'K2': NAME, 'K2-A': NAME+'-A', 'K2-B': NAME+'-B'}


def prepare(study, alignment, arm='K2', ranking_weight=None):
    directory = study.resolve()/'pct10'
    name = ARMS[arm]
    if arm == 'K2' and ranking_weight is not None:
        raise ValueError('Only K2-A and K2-B accept a ranking weight')
    if arm != 'K2' and ranking_weight is None:
        ranking_weight = 0.1
    if ranking_weight is not None and ranking_weight <= 0:
        raise ValueError('Row ranking requires a positive weight')
    base = load_config(directory/'configs/JOINT-pos-TA-K0.json')
    source = alignment.resolve()
    report, receipt = read_json(source/'summary.json'), read_json(source/'protocol.json')
    folds = read_json(source/'folds.json')
    cases = sorted(base.labeled_cases)
    if (not report['passed'] or report['paired_M']['T3-T1']['mean'] <= 0 or
            report['paired_M']['T3-T1']['n'] != 17 or read_json(source/'result.json')['status'] != 'completed'
            or receipt['seed'] != base.seed or receipt['budget'] != 10 or sorted(folds) != cases
            or any(sorted(folds[c]['train']) != [n for n in cases if n != c] for c in cases)):
        raise ValueError('K2 needs a completed positive held-out comparison on this split')
    refit = read_json(source/'refit.json')
    cache = Path(receipt['cache'])/'manifest.json'
    if (refit['train'] != cases or refit['sha256'] != file_hash(source/'projection.pt')
            or file_hash(cache) != receipt['cache_sha256']):
        raise ValueError('Projection or alignment provenance changed')
    features = read_json(cache)
    frozen = Path(features['baseline'])
    protocol = read_json(frozen/'protocol.json')
    if (file_hash(frozen/'text.npz') != features['text_sha256']
            or file_hash(frozen/'protocol.json') != features['protocol_sha256']
            or protocol['teacher_sha256'] != file_hash(base.reference_teacher)
            or protocol['geometry_sha256'] != file_hash(base.context_geometry_manifest)
            or protocol['cache_sha256'] != file_hash(Path(base.reference_cache)/'train/manifest.json')
            or protocol['prompts']['tower']['weights_sha256'] != features['vision']['weights_sha256']):
        raise ValueError('The alignment study does not match the K0 teacher, cache, text or geometry')
    pack = dict(version=1, seed=base.seed, train_cases=cases, projection_sha256=refit['sha256'],
                text_sha256=features['text_sha256'], protocol_sha256=features['protocol_sha256'],
                vision=features['vision'], model=protocol['prompts']['tower']['model'],
                scale=protocol['prompts']['tower']['logit_scale'],
                **{k:protocol[k] for k in ('grid','fields_mm','teacher_sha256','cache_sha256','geometry_sha256')})
    bundle = directory/'configs'/f'{NAME}.pt'
    config = directory/'configs'/f'{name}.json'
    if not bundle.exists():
        if any((directory/'configs'/f'{n}.json').exists() for n in ARMS.values()):
            raise ValueError('Restore the K2 bundle paired with the existing config')
        with np.load(frozen/'text.npz') as texts:
            tensors = {key:torch.from_numpy(texts[key]) for key in ('name','attr')}
        projection = torch.load(source/'projection.pt', map_location='cpu', weights_only=True)
        torch.save(dict(pack, **tensors, projection=projection), bundle)
    digest = file_hash(bundle)
    saved = read_bundle(bundle, digest)
    if any(saved[k] != v for k,v in pack.items()):
        raise ValueError('Existing K2 bundle belongs to a different experiment')
    cfg = replace(base, output_dir=str(directory/name), row_bundle=str(bundle), row_bundle_sha256=digest,
                  row_cache=str(directory/'row_cache'), row_ranking_weight=ranking_weight or 0.,
                  row_cross_match=arm == 'K2-B').validate()
    if config.exists() and read_json(config) != cfg.to_dict():
        raise ValueError('Existing K2 config changed')
    if not config.exists():
        write_json(config, cfg.to_dict())
    return directory, base, cfg, config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', type=Path, required=True)
    parser.add_argument('--alignment', type=Path, required=True)
    parser.add_argument('--arm', choices=ARMS, default='K2')
    parser.add_argument('--ranking-weight', type=float, help='K2-A/B only, default 0.1')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    directory, base, cfg, config = prepare(args.study, args.alignment, args.arm, args.ranking_weight)
    print(args.arm, 'configuration', config, flush=True)
    if args.prepare_only:
        return
    train(directory, cfg, config, args.device)
    # K0 starts first. The primary comparison uses only both completed final checkpoints.
    for arm in (base, cfg):
        result = Path(arm.output_dir)/'result.json'
        if (not result.exists() or read_json(result)['status'] != 'completed'
                or read_json(result)['step'] != arm.max_steps):
            print('Awaiting completed run:', arm.output_dir, 'Rerun the same command to score.')
            return
    runs = ['pct10/JOINT-pos-TA-K0', 'pct10/'+ARMS[args.arm]]
    if args.arm != 'K2':
        for name in ARMS.values():
            result = directory/name/'result.json'
            if name != ARMS[args.arm] and result.exists():
                status = read_json(result)
                if status['status'] == 'completed' and status['step'] == cfg.max_steps:
                    runs.append('pct10/'+name)
    subprocess.run([sys.executable, '-u', 'scripts/score.py', '--output-dir', str(directory.parent),
                    '--checkpoint', 'last', '--network', 'teacher1', '--device', args.device,
                    '--geometry-manifest', cfg.context_geometry_manifest, '--runs',
                    *runs], cwd=ROOT, check=True)


if __name__ == '__main__':
    main()

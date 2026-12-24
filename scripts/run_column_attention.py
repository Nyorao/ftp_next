"""Train one K2v2 arm (separate same-row column attention at E3) and score it against K0 on valid.

    python scripts/run_column_attention.py --study outputs/<study> --probe outputs/<row probe>/run --arm K2v2

K2v2    frozen text responses weight the reference columns, no extra supervision
K2v2-A  adds the same-row foreground ranking loss on labelled targets
K2v2-B  adds the 6 x 6 cross matrix to K2v2-A

--probe is the finished zero-training run of tools/probe_row_semantics.py. Only
its text vectors and encoder identity are used. No projection is fitted, and no
mask is read to build the bundle. If the study has a K2 response cache for the
same text and encoder, its frozen responses are copied instead of recomputed.
Rerun the same command to resume, or to score a finished run.
"""
import argparse
from dataclasses import replace
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from levelkey.config import load_config  # noqa: E402
from levelkey.data.row_features import read_bundle, reuse_responses  # noqa: E402
from levelkey.utils import file_hash, read_json, write_json  # noqa: E402
from scripts.run_pseudo_anchor import train  # noqa: E402

CONTROL = 'JOINT-pos-TA-K0'
ARMS = {arm: f'JOINT-pos-TA-{arm}' for arm in ('K2v2', 'K2v2-A', 'K2v2-B')}
WEIGHT = 0.1


def frozen_bundle(base, probe, path):
    """Name and attribute text vectors, encoder identity and the frozen inputs of this study."""
    protocol, vision = read_json(probe/'protocol.json'), read_json(probe/'vision.json')
    tower = protocol['prompts']['tower']
    if protocol['mode'] != 'run' or tower['weights_sha256'] != vision['weights_sha256']:
        raise ValueError('Expected a finished row probe with one BiomedCLIP checkpoint')
    pack = dict(version=2, model=tower['model'], scale=tower['logit_scale'], vision=vision,
                text_sha256=file_hash(probe/'text.npz'), grid=protocol['grid'], fields_mm=protocol['fields_mm'],
                teacher_sha256=file_hash(base.reference_teacher),
                cache_sha256=file_hash(Path(base.reference_cache)/'train/manifest.json'),
                geometry_sha256=file_hash(base.context_geometry_manifest))
    if not path.exists():
        with np.load(probe/'text.npz') as text:
            torch.save(dict(pack, **{k: torch.from_numpy(text[k]) for k in ('name', 'attr')}), path)
    digest = file_hash(path)
    saved = read_bundle(path, digest)
    if any(saved[k] != v for k, v in pack.items()):
        raise ValueError(f'{path} was built from other inputs')
    return digest


def prepare(study, probe, budget, arm, weight=None):
    directory = study.resolve()/f'pct{budget}'
    configs = directory/'configs'
    base = load_config(configs/f'{CONTROL}.json')
    if arm == 'K2v2':
        if weight is not None:
            raise ValueError('K2v2 has no ranking loss')
        weight = 0.
    elif weight is None:
        weight = WEIGHT
    elif weight <= 0:
        raise ValueError('K2v2-A and K2v2-B need a positive ranking weight')
    bundle, cache = configs/f'{ARMS["K2v2"]}.pt', directory/'row_cache'
    digest = frozen_bundle(base, probe.resolve(), bundle)
    cfg = replace(base, output_dir=str(directory/ARMS[arm]), row_bundle=str(bundle), row_bundle_sha256=digest,
                  row_cache=str(cache), row_module='column', row_ranking_weight=weight,
                  row_cross_match=arm == 'K2v2-B').validate()
    for other in ('K2v2-A', 'K2v2-B'):
        path = configs/f'{ARMS[other]}.json'
        if weight and path.exists() and read_json(path)['row_ranking_weight'] != weight:
            raise ValueError('K2v2-A and K2v2-B must share one ranking weight')
    config = configs/f'{ARMS[arm]}.json'
    if config.exists() and read_json(config) != cfg.to_dict():
        raise ValueError(f'Existing protocol differs at {config}')
    write_json(config, cfg.to_dict())
    previous = configs/'JOINT-pos-TA-K2.pt'
    if previous.exists():
        copied = reuse_responses(cache, previous, file_hash(previous), bundle, digest)
        print('K2 response cache does not match, recomputing' if copied is None
              else f'Reused {copied} frozen responses of K2', flush=True)
    return directory, cfg, config


def completed(run, steps):
    path = run/'result.json'
    if not path.exists():
        return False
    result = read_json(path)
    return result['status'] == 'completed' and result['step'] == steps


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--study', type=Path, required=True, help='study with a K0 config (run_fixed_reference.py)')
    parser.add_argument('--probe', type=Path, required=True, help='finished tools/probe_row_semantics.py run')
    parser.add_argument('--budget', type=int, choices=(10, 20), default=10)
    parser.add_argument('--arm', choices=ARMS, required=True)
    parser.add_argument('--ranking-weight', type=float, help=f'K2v2-A/B only, default {WEIGHT}')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--prepare-only', action='store_true', help='write the bundle, cache and config, then stop')
    args = parser.parse_args()
    directory, cfg, config = prepare(args.study, args.probe, args.budget, args.arm, args.ranking_weight)
    print(args.arm, 'configuration', config, flush=True)
    if args.prepare_only:
        return
    train(directory, cfg, config, args.device)
    done = [name for name in (CONTROL, 'JOINT-pos-TA-K2', *ARMS.values())
            if completed(directory/name, cfg.max_steps)]
    if CONTROL not in done or ARMS[args.arm] not in done:
        print('Awaiting', CONTROL, 'or', ARMS[args.arm], 'Rerun the same command to score.')
        return
    subprocess.run([sys.executable, '-u', 'scripts/score.py', '--output-dir', str(directory.parent),
                    '--checkpoint', 'last', '--network', 'teacher1', '--device', args.device,
                    '--geometry-manifest', cfg.context_geometry_manifest,
                    '--runs', *(f'{directory.name}/{name}' for name in done)], cwd=ROOT, check=True)


if __name__ == '__main__':
    main()

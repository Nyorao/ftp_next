"""Evaluate a completed epoch-200 EMA on whole native validation volumes."""
import argparse
import csv
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from PIL import Image
import SimpleITK as sitk
from scipy.ndimage import binary_erosion
from scipy.spatial import cKDTree
import torch
from torch.nn import functional as F

OUT = Path(__file__).resolve().parent
RUN = OUT.parent
sys.path.insert(0, str(RUN / 'code'))
from freqssl.engine import seed_everything, write_json
from freqssl.evaluation import prepare_validation, _context_case_slices
from freqssl.inference import load_single_network, read_volume, prediction_image
from freqssl.reference_data import file_hash
from spider_volume import aggregate_cases, reconstruct, save_volume, volume_metrics, METRICS


def read(path):
    return json.loads(path.read_text())


def single_slices(model, ds, idx, names, size):
    slices = []
    for start in range(0, len(names), size):
        batch = names[start:start + size]
        images = torch.stack([ds.read_image(idx[n]) for n in batch]).cuda()
        probs = model(images)
        if not torch.isfinite(probs).all():
            raise ValueError('Non-finite probabilities')
        for labels, name in zip(probs.argmax(1), batch, strict=True):
            with Image.open(ds.root / 'image' / name) as image:
                native = F.interpolate(labels[None, None].float(), size=image.size, mode='nearest')
            slices.append(native[0, 0].cpu().numpy().T.astype(np.uint8))
    return slices


def background_metrics(pred, gt, spacing):
    p, g = pred == 0, gt == 0
    intersection = int((p & g).sum())
    npred, ngt = int(p.sum()), int(g.sum())
    surfaces = [mask ^ binary_erosion(mask) for mask in (p, g)]
    # Coincident surface voxels have distance zero. Only query noncoincident points.
    distances = []
    for a, b in (surfaces, surfaces[::-1]):
        query = np.argwhere(a & ~b)
        values = np.zeros(int(a.sum()))
        if len(query):
            tree = cKDTree(np.argwhere(b) * spacing)
            values[:len(query)] = tree.query(query * spacing)[0]
        distances.append(values)
    return dict(class_id=0, class_name='background',
                dice=2 * intersection / (npred + ngt), iou=intersection / (npred + ngt - intersection),
                hd95_mm=float(np.percentile(np.concatenate(distances), 95)), asd_mm=float(distances[0].mean()))


@torch.inference_mode()
def score(budget, arm):
    run = RUN / budget / arm
    checkpoint = run / 'last.pt'
    result = read(run / 'result.json')
    step = read(run / 'split.json')['steps_per_epoch'] * 200
    if result['status'] != 'completed' or result['step'] != step:
        raise ValueError(f'{run} has not completed epoch 200')
    model, cfg, receipt = load_single_network(checkpoint, 'cuda:0', 'teacher1')
    if receipt['checkpoint_step'] != step or cfg.max_steps != step:
        raise ValueError('Wrong checkpoint step')
    digest = file_hash(checkpoint)
    seed_everything(cfg)
    dataset, records = prepare_validation(cfg, split='valid')
    final = read(run / f'valid_step_{step}.json')['teacher1']
    recorded = {case['case']: case['classes'] for case in final['cases']}
    manifest = read(RUN / 'code/data/spider_image_geometry_manifest.json')
    geometry = {r['case']: r for r in manifest['records'] if r['split'] == 'valid'}
    if len(records) != 21 or {r['case'] for r in records} != set(recorded) or set(geometry) != set(recorded):
        raise ValueError('Validation cases differ')
    idx = {n: i for i, n in enumerate(dataset.names)}
    target_dir = OUT / budget / arm
    volumes = target_dir / 'predictions'
    volumes.mkdir(parents=True, exist_ok=True)
    cases, bg = [], []
    for rec in records:
        case = rec['case']
        if cfg.slice_context == 'none':
            slices = single_slices(model, dataset, idx, rec['slice_names'], cfg.eval_batch_size)
        else:
            container = SimpleNamespace(teachers=[model.backbone], students=[model.backbone])
            slices = _context_case_slices(container, dataset, idx, rec, 'cuda:0', 'teacher1', cfg.eval_batch_size)
        target = sitk.GetArrayFromImage(sitk.ReadImage(rec['reference']))
        prediction = reconstruct(slices, rec['slice_axis'], rec['undo_vertical_flip'], target.shape)
        image_path = Path(rec['reference']).parent.parent / 'image' / (case + '.mha')
        _, _, provenance = read_volume(image_path, geometry[case])
        geo = provenance['output_geometry']
        spacing = tuple(reversed(geo['spacing_xyz_mm']))
        rows = volume_metrics(prediction, target, spacing, surfaces=True)
        for row, expected in zip(rows, recorded[case], strict=True):
            for key in ('class_id', 'gt_voxels', 'pred_voxels', 'intersection_voxels'):
                if row[key] != expected[key]:
                    raise ValueError(f'{case} class {row["class_id"]} {key} differs from final validation')
        save_volume(volumes / (case + '.mha'), prediction, prediction_image(prediction, geo))
        cases.append(dict(case=case, slices=len(slices), spacing_zyx_mm=spacing, classes=rows))
        bg.append(dict(case=case, **background_metrics(prediction, target, spacing)))
        print(budget, arm, case, len(cases), flush=True)
    metrics = aggregate_cases(cases)
    for key in ('dice', 'iou'):
        if metrics['overall'][key] != final['overall'][key]:
            raise ValueError(f'Final {key} mismatch')
    metrics['per_class'].insert(0, dict(class_id=0, class_name='background',
        gt_present_cases=len(bg), valid_surface_cases=len(bg),
        **{key:float(np.mean([r[key] for r in bg])) for key in METRICS}))
    write_json(target_dir / 'results.json', dict(**metrics, cases=cases, background_by_case=bg,
               checkpoint=str(checkpoint), sha256=digest, split='valid', epoch=200, step=step,
               network='teacher1', counts_match_training_validation=True))


def summarize():
    tables = {level: [] for level in ('overall', 'per_class', 'per_case')}
    for path in sorted(OUT.glob('pct*/*/results.json')):
        data = read(path)
        for level, table in tables.items():
            rows = [data[level]] if level == 'overall' else data[level]
            for row in rows:
                entry = dict(labeled_percent=int(path.parents[1].name[3:]), model=path.parent.name)
                for k in ('case','class_id','class_name'):
                    if k in row:
                        entry[k] = row[k]
                for k in METRICS:
                    if k in ('dice','iou'):
                        entry[k + '_pct'] = 100 * row[k] if row[k] is not None else None
                    else:
                        entry[k] = row[k]
                for k in ('cases','gt_present_class_case_pairs','valid_surface_class_case_pairs','gt_present_cases','valid_surface_cases'):
                    if k in row:
                        entry[k] = row[k]
                table.append(entry)
    for name, rows in tables.items():
        if rows:
            tmp = OUT / (name + '.csv.tmp')
            with tmp.open('w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            tmp.replace(OUT / (name + '.csv'))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('budget', choices=('pct10','pct20'))
    p.add_argument('arm', choices=('MT','JOINT-pos'))
    args = p.parse_args()
    score(args.budget, args.arm)
    summarize()
    from report import render
    render()

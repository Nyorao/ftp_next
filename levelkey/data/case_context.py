"""Check that PNG slices match their verified source volume (no labels read).

Before training and evaluation, the reference arms (KV-pos/NB-pos/JOINT-pos)
verify that each case's PNG slices are exactly the slices of its source volume
from the geometry manifest, in acquisition order. This is a provenance check:
the returned relative positions are not used by these arms. The B/C
case-context arms that once lived here were removed on 2026-12-02.
"""
import hashlib
import json
from pathlib import Path

import torch


def relative_position(index, count, reverse=False):
    if count < 1 or not 0 <= index < count:
        raise ValueError('Invalid slice index')
    p = 2*index/(count-1)-1 if count > 1 else 0.
    return -p if reverse else p


def verify_dataset_geometry(dataset, manifest_path):
    """Bind acquisition PNG order to verified image bytes; never opens labels."""
    from levelkey.data.geometry import canonicalize
    from levelkey.inference.predictor import read_volume, prepare_slice
    from levelkey.data.volume import group_complete_slices
    path = Path(manifest_path)
    payload = path.read_bytes()
    records = [r for r in json.loads(payload)['records'] if r['split'] == dataset.split]
    lookup = {r['case']:r for r in records}
    if len(lookup) != len(records):
        raise ValueError('Duplicate geometry cases')
    indices = {name:i for i,name in enumerate(dataset.names)}
    positions, receipts = {}, {}
    for case,names in group_complete_slices(dataset.names).items():
        if case not in lookup:
            raise ValueError(f'Missing geometry for {dataset.split}/{case}')
        record = lookup[case]
        array, plan, receipt = read_volume(record['converted_image'], record)
        reverse = 0 in plan['flip_canonical_axes']
        ordered = canonicalize(array,plan)
        if reverse:
            ordered = ordered[::-1]
        if len(ordered) != len(names):
            raise ValueError('Geometry slice count mismatch')
        for i,name in enumerate(names):
            if not torch.equal(prepare_slice(ordered[i],dataset.image_size), dataset.read_image(indices[name])):
                raise ValueError(f'PNG/geometry order mismatch: {name}')
            positions[name] = relative_position(i,len(names),reverse)
        receipts[case] = dict(image_sha256=receipt['input_array_sha256'],
            reverse_physical_order=reverse, spacing_mm=plan['canonical_spacing_mm'][0],
            ordered_png_inputs_exact=True)
    return positions, dict(manifest_sha256=hashlib.sha256(payload).hexdigest(),
                           cases=receipts, annotation_files_read=0)

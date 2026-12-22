"""Frozen BiomedCLIP response fields for K2. Inputs are verified images only.

Rows of probe arrays are SI. In the model, and in this disk cache, the axes
are [channel, AP, SI]. Store two target fields on every slice, plus the wide
name and aligned relationship fields on each selected reference.
"""
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from levelkey.data.geometry import canonicalize
from levelkey.data.volume import parse_name
from levelkey.utils import file_hash, read_json


def read_bundle(path, digest):
    if not digest or file_hash(path) != digest:
        raise ValueError('K2 alignment bundle changed')
    pack = torch.load(path, map_location='cpu', weights_only=True)
    if pack['version'] != 1 or pack['grid'] != 28 or pack['fields_mm'] != [12, 48, 96]:
        raise ValueError('Incompatible K2 alignment bundle')
    return pack


def sample_grid(plane, spacing, grid, fov, device):
    """Physical crops in [SI, AP] with replicate padding, as in the frozen probe."""
    shape = np.asarray(plane.shape)
    centers = np.indices((grid, grid)).reshape(2, -1).T
    centers = ((centers + .5) * shape / grid - .5) * spacing
    offsets = ((np.arange(224) + .5) / 224 - .5) * fov
    axes = 2 * (centers[:, :, None] + offsets) / spacing[:, None] / (shape[:, None]-1) - 1
    axes = torch.as_tensor(axes, device=device, dtype=torch.float32)
    for block in axes.split(32):
        x, y = torch.broadcast_tensors(block[:, 1, None, :], block[:, 0, :, None])
        yield torch.stack((x, y), -1)


class RowEncoder:
    def __init__(self, pack, device):
        import timm
        self.device = device
        vision = pack['vision']
        folder = Path.home()/'.cache/huggingface/hub'/('models--'+pack['model'].replace('/', '--'))
        path = folder/'snapshots'/vision['revision']/'open_clip_pytorch_model.bin'
        if file_hash(path) != vision['weights_sha256'] or timm.__version__ != vision['timm_version']:
            raise ValueError('K2 requires the original BiomedCLIP checkpoint and timm version')
        state = torch.load(path, map_location='cpu', weights_only=True)
        with torch.random.fork_rng(devices=[]):
            model = timm.create_model(vision['timm_model'], pretrained=False, num_classes=0, global_pool='token')
        model.load_state_dict({k.removeprefix('visual.trunk.'):v for k,v in state.items()
                               if k.startswith('visual.trunk.')}, strict=True)
        self.trunk = model.eval().requires_grad_(False).to(device)
        self.head = state['visual.head.proj.weight'].float().to(device)
        self.mean, self.std = [torch.tensor(vision[k], device=device).view(1,3,1,1) for k in ('mean','std')]
        self.pack = pack

    def vectors(self, source, spacing, fov):
        blocks = []
        for grid in sample_grid(source, spacing, self.pack['grid'], fov, self.device):
            patches = F.grid_sample(source[None, None].expand(len(grid),1,-1,-1), grid,
                                    padding_mode='border', align_corners=True)
            features = self.trunk((patches - self.mean)/self.std)
            blocks.append(F.normalize(features.float() @ self.head.T, dim=-1).cpu())
        return torch.cat(blocks)

    @torch.inference_mode()
    def __call__(self, plane_ap_si, spacing_ap_si, reference):
        image = np.asarray(plane_ap_si.T, dtype=np.float64)
        spacing = np.asarray(spacing_ap_si[::-1], dtype=np.float64)
        grid = self.pack['grid']
        low, high = np.percentile(image, (1,99))
        if not high > low:
            return torch.full((16 if reference else 8, grid, grid), .25)
        source = torch.as_tensor(np.clip((image-low)/(high-low), 0, 1), device=self.device, dtype=torch.float32)
        scale = self.pack['scale']
        def prob(fov, name):
            vec = self.vectors(source, spacing, fov)
            return (scale * (vec.double() @ self.pack[name].T)).softmax(-1).float()
        name, attr = prob(48, 'name'), prob(12, 'attr')
        fields = [name, attr]
        if reference:
            wide = self.vectors(source, spacing, 96)
            wide_name = (scale * (wide.double() @ self.pack['name'].T)).softmax(-1).float()
            p = self.pack['projection']
            residual = F.linear(wide - p['mean'], p['delta.weight'], p['delta.bias']) @ p['basis']
            relation = (F.normalize(wide + residual, dim=-1) @ p['texts'][4:].T).softmax(-1)
            fields.extend(((name + wide_name)/2, relation))
        return torch.cat(fields, -1).view(grid, grid, -1).permute(2,1,0).contiguous()


@lru_cache(maxsize=1)
def encoder(path, digest, device):
    return RowEncoder(read_bundle(path, digest), device)


def fields_for_model(value, reference):
    """Query uses N48,A12. Key uses mean(N48,N96),A12,aligned R96."""
    if not reference:
        return value[:8]
    if value.shape[0] != 16:
        raise ValueError('Missing 96 mm reference response')
    return torch.cat((value[8:12], value[4:8], value[12:16]))


class RowCache:
    def __init__(self, cfg, split, cache=None):
        self.path, self.digest = cfg.row_bundle, cfg.row_bundle_sha256
        pack = read_bundle(self.path, self.digest)
        if sorted(cfg.labeled_cases) != pack['train_cases'] or cfg.seed != pack['seed']:
            raise ValueError('K2 projection does not match the labelled cases or seed')
        if file_hash(cfg.context_geometry_manifest) != pack['geometry_sha256']:
            raise ValueError('K2 geometry changed')
        if cache is not None and (pack['teacher_sha256'] != cache.manifest['teacher_sha256']
                or (split == 'train' and pack['cache_sha256'] != cache.manifest_hash)):
            raise ValueError('K2 frozen teacher or training cache mismatch')
        self.records = {r['case']:r for r in read_json(cfg.context_geometry_manifest)['records']
                        if r['split'] == split}
        self.cache = cache
        self.root = Path(cfg.row_cache)/self.digest/split
        self.root.mkdir(parents=True, exist_ok=True)
        self.device = torch.device('cpu')
        self.created = 0
        self.seconds = 0.

    @lru_cache(maxsize=2)
    def volume(self, case):
        from levelkey.inference.predictor import read_volume
        record = self.records[case]
        raw, plan, _ = read_volume(record['converted_image'], record)
        ordered = canonicalize(raw, plan)
        if 0 in plan['flip_canonical_axes']:
            ordered = ordered[::-1]
        return ordered, plan['canonical_spacing_mm'][1:]

    def read(self, name, reference, device=None):
        case, index, count = parse_name(name)
        selected = index == self.cache.selected[case] if self.cache is not None else reference
        if reference and not selected:
            raise ValueError('Unexpected case reference')
        stamp = self.records[case]['converted_image_array_sha256']
        tag = f'{name}.{stamp}.{"ref" if selected else "q"}'
        path = self.root/(tag+'.npz')
        if path.exists():
            with np.load(path) as f:
                array = f['fields']
                if str(f['digest']) != hashlib.sha256(tag.encode()+array.tobytes()).hexdigest():
                    raise ValueError(f'Corrupt row features for {name}')
        else:
            start = time.monotonic()
            volume, spacing = self.volume(case)
            if len(volume) != count:
                raise ValueError('Row cache slice count mismatch')
            extract = encoder(self.path, self.digest, torch.device(device or self.device))
            array = extract(volume[index], spacing, selected).numpy()
            if not np.isfinite(array).all():
                raise ValueError('Nonfinite row responses')
            tmp = path.with_suffix(f'.{os.getpid()}.tmp')
            with tmp.open('wb') as stream:
                np.savez(stream, fields=array, digest=hashlib.sha256(tag.encode()+array.tobytes()).hexdigest())
            tmp.replace(path)
            self.created += 1
            self.seconds += time.monotonic()-start
            if self.created <= 2 or self.created % 25 == 0:
                print(f'K2 {self.root.name} cached={self.created} last={name} seconds={self.seconds:.1f}', flush=True)
        if array.shape != (16 if selected else 8, 28, 28) or array.dtype != np.float32:
            raise ValueError('Unexpected row feature shape or dtype')
        return fields_for_model(torch.from_numpy(array), reference)


def warp_fields(fields, si, ap, shape):
    # Both coordinate maps already went through the exact target affine.
    coords = F.adaptive_avg_pool2d(torch.cat((si, ap))[None], shape)
    return F.grid_sample(fields[None], coords.permute(0,2,3,1)*2 - 1,
                         align_corners=False, padding_mode='border')[0]

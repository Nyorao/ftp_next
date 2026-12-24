"""Image-only frozen-teacher caches and budget-checked reference sampling."""
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset

from levelkey.data.dataset import _case_id, _read_transposed
from levelkey.models.reference import si_coordinates
from levelkey.utils import file_hash


def canonical_probabilities(value):
    """The declared FP16 storage roundtrip is also used at fresh deployment."""
    value = value.detach().half().float()
    if not torch.isfinite(value).all() or (value < 0).any():
        raise ValueError('Invalid frozen teacher probabilities')
    return value / value.sum(-3, keepdim=True).clamp_min(1e-8)


def probability_statistics(value):
    prediction = value.argmax(0)
    return dict(canal_area=int((prediction == 10).sum()), foreground_area=int((prediction != 0).sum()))


def select_reference(statistics):
    if not statistics:
        raise ValueError('A reference requires a nonempty case')
    middle = (len(statistics) - 1) // 2
    if max(row['canal_area'] for row in statistics) == 0:
        return middle
    return max(range(len(statistics)), key=lambda i: (statistics[i]['canal_area'], -abs(i - middle), -i))


def candidate_references(statistics):
    maximum = max(row['foreground_area'] for row in statistics)
    candidates = [i for i, row in enumerate(statistics)
                  if row['foreground_area'] > 0 and row['foreground_area'] >= .1 * maximum]
    return candidates or [select_reference(statistics)]


def group_names(names):
    groups = {}
    for name in names:
        groups.setdefault(_case_id(name), []).append(name)
    for case, values in groups.items():
        values.sort(key=lambda n: int(n.rsplit('_', 2)[1]))
        count = int(values[0].rsplit('_', 1)[1].split('.')[0])
        if len(values) != count or [int(n.rsplit('_', 2)[1]) for n in values] != list(range(count)):
            raise ValueError(f'Incomplete reference image pool: {case}')
    return groups


class ReferencePredictionCache:
    def __init__(self, root, dataset, teacher_sha256, *, verify_images=True):
        self.root = Path(root)
        path = self.root / 'manifest.json'
        self.manifest_hash = file_hash(path)
        self.manifest = json.loads(path.read_text())
        m = self.manifest
        if (m.get('version') != 1 or m.get('complete') is not True or m['split'] != dataset.split
                or m['image_size'] != list(dataset.image_size)
                or m['teacher_sha256'] != teacher_sha256 or set(m['slices']) != set(dataset.names)):
            raise ValueError('Reference cache provenance, geometry or inventory mismatch')
        self.groups = group_names(dataset.names)
        self.selected, self.candidates = {}, {}
        for case, names in self.groups.items():
            stats = [m['slices'][name] for name in names]
            self.selected[case], self.candidates[case] = select_reference(stats), candidate_references(stats)
        if verify_images:
            for name in dataset.names:
                if file_hash(dataset.root / 'image' / name) != m['slices'][name]['image_sha256']:
                    raise ValueError(f'Reference image changed: {name}')
        self.checked = set()

    def read(self, name):
        row = self.manifest['slices'][name]
        path = self.root / 'probabilities' / (name + '.npy')
        if name not in self.checked:
            if file_hash(path) != row['probability_sha256']:
                raise ValueError(f'Reference probability changed: {name}')
            self.checked.add(name)
        value = np.load(path, allow_pickle=False)
        if value.dtype != np.float16 or value.shape != (20, *self.manifest['image_size']):
            raise ValueError(f'Invalid reference probability shape/dtype: {name}')
        value = torch.from_numpy(value.astype(np.float32))
        if not torch.isfinite(value).all() or (value < 0).any() or (value.sum(0) <= 0).any():
            raise ValueError(f'Invalid reference probabilities: {name}')
        return value / value.sum(0, keepdim=True)


@torch.inference_mode()
def build_prediction_cache(checkpoint, dataset, destination, device='cpu', batch_size=8):
    """Read image pixels only, even when dataset also has authorized targets."""
    from levelkey.utils import write_json
    from levelkey.inference.predictor import load_single_network
    from levelkey.inference.context_cache import iter_cached_logits
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    (destination / 'probabilities').mkdir()
    started = time.monotonic()
    model, cfg, receipt = load_single_network(checkpoint, device, 'teacher1')
    if cfg.slice_context != 'adaptive' or cfg.reference_condition != 'none':
        raise ValueError('Reference source must be the unconditioned A model')
    if tuple(dataset.image_size) != (cfg.image_size, cfg.image_size):
        raise ValueError('Reference source preprocessing resolution differs')
    m = dict(version=1, complete=False, split=dataset.split, image_size=list(dataset.image_size),
             teacher_sha256=file_hash(checkpoint), teacher=receipt, slices={},
             precision='FP16 stored; FP32 class renormalization on read', annotation_files_read=0,
             torch_version=str(torch.__version__), numeric_settings=dict(
                 cudnn_allow_tf32=torch.backends.cudnn.allow_tf32,
                 cuda_matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32,
                 deterministic_algorithms=torch.are_deterministic_algorithms_enabled()))
    write_json(destination / 'status.json', dict(status='running', annotation_files_read=0))
    indices = {name: i for i, name in enumerate(dataset.names)}
    try:
        for case, names in group_names(dataset.names).items():
            for start, logits in iter_cached_logits(model.backbone, len(names),
                    lambda i: dataset.read_image(indices[names[i]]), device, batch_size):
                # Save the original FP16 roundtrip, normalize only after loading.
                stored = logits.float().softmax(1).half().cpu()
                for offset, value in enumerate(stored):
                    name = names[start + offset]
                    path = destination / 'probabilities' / (name + '.npy')
                    temporary = path.with_suffix('.tmp')
                    with temporary.open('wb') as stream:
                        np.save(stream, value.numpy(), allow_pickle=False)
                    temporary.replace(path)
                    m['slices'][name] = dict(probability_statistics(canonical_probabilities(value)),
                        image_sha256=file_hash(dataset.root / 'image' / name), probability_sha256=file_hash(path))
            write_json(destination / 'status.json', dict(status='running', case=case, slices=len(m['slices'])))
        m.update(complete=True, seconds=time.monotonic() - started)
        write_json(destination / 'manifest.json', m)
        write_json(destination / 'status.json', dict(status='completed', slices=len(m['slices']), seconds=m['seconds']))
    except BaseException as error:
        write_json(destination / 'status.json', dict(status='failed', error=repr(error)))
        raise
    return m


class ReferenceTrainingDataset(Dataset):
    """Wrap the original target path so target geometry/randomness are unchanged.

    The case reference is drawn per sample from the case's candidate slices
    (foreground area >= 10% of the case maximum, the target excluded when
    possible) with its own random stream; the frozen-A probabilities come from
    the cache. NB-pos/JOINT-pos also attach slices i-1 and i+1.
    """
    def __init__(self, base, cfg, cache):
        self.base, self.cfg, self.cache = base, cfg, cache
        self.lookup = {name: i for i, name in enumerate(base.names)}
        if cfg.row_bundle:
            from levelkey.data.row_features import RowCache
            self.row_cache = RowCache(cfg, 'train', cache)

    def __len__(self):
        return len(self.base)

    def __getattr__(self, name):
        if name == 'base':
            raise AttributeError(name)
        return getattr(self.base, name)

    def set_epoch(self, epoch):
        self.base.set_epoch(epoch)

    def _image(self, name):
        image = _read_transposed(self.base.root / 'image' / name, torch.float32)[None, None]
        return F.interpolate(image, size=self.base.image_size, mode='bilinear', align_corners=False)[0]

    def _ranking_label(self, name):
        if name not in self.base.labeled_names:
            raise ValueError(f'Row ranking requires a labeled reference: {name}')
        label = _read_transposed(self.base.root / 'label' / name, torch.long)
        if torch.any((label < 0) | (label >= 20)):
            raise ValueError(f'Unexpected reference labels: {name}')
        return F.interpolate(label[None, None].float(), size=self.base.image_size, mode='nearest')[0, 0].long()

    def __getitem__(self, index):
        sample = self.base[index]
        name = self.base.names[index]
        case = _case_id(name)
        names = self.cache.groups[case]
        target_index = names.index(name)
        if self.cfg.reference_sampling == 'fixed':
            # The inference rule, even when the target is the reference slice.
            reference_index = self.cache.selected[case]
        else:
            candidates = [i for i in self.cache.candidates[case] if i != target_index]
            candidates = candidates or self.cache.candidates[case]
            rng = np.random.default_rng(np.random.SeedSequence([self.cfg.seed, self.base.epoch, index, 71349]))
            reference_index = int(rng.choice(candidates))
        reference_name = names[reference_index]
        probabilities = self.cache.read(reference_name)
        si = si_coordinates(1, self.base.image_size)[0]
        valid = torch.ones_like(si)
        parts = [probabilities, si, valid]
        channels = [('probabilities', 20), ('si', 1), ('valid', 1)]
        if self.cfg.row_bundle:
            parts.append(si.transpose(-1, -2))
            channels.append(('ap', 1))
        image = torch.cat([self._image(reference_name)])
        auxiliary = torch.cat(parts)
        ref_label = None
        if self.cfg.row_ranking_weight and sample['is_labeled']:
            ref_label = self._ranking_label(reference_name)
        image, ref_label, auxiliary = self.base._geometry(image, ref_label, index, auxiliary, 'bilinear')
        if self.cfg.row_ranking_weight:
            # Loss-only field. Never place reference annotations in the model input.
            sample['row_reference_label'] = (ref_label if ref_label is not None
                                              else torch.full_like(sample['label'], -100))
        image = torch.cat([(v-v.mean())/v.std(unbiased=False).clamp_min(1e-6) for v in image.split(1)])
        cursor, fields = 0, {}
        for key, count in channels:
            fields[key] = auxiliary[cursor:cursor+count]; cursor += count
        validity = fields['valid']
        for key in fields:
            if key != 'valid':
                fields[key] = fields[key] / validity.clamp_min(1e-8)
        if self.cfg.row_bundle:
            from levelkey.data.row_features import warp_fields
            raw = torch.cat((self.row_cache.read(name, False), self.row_cache.read(reference_name, True)))
            size = tuple(s//8 for s in self.base.image_size)
            warped = warp_fields(raw, fields['si'], fields.pop('ap'), size)
            fields['row_query'], fields['row_key'] = warped[:8], warped[8:]
        sample.update({'reference_' + key: value for key, value in fields.items()})
        sample.update(reference_image=image, reference_name=reference_name,
                      reference_index=reference_index, reference_is_target=reference_name == name)
        if self.cfg.reference_sources in ('neighbors', 'case_neighbors'):
            sample.update(self._neighbors(names, target_index, index))
        return sample

    def _neighbors(self, names, target_index, index):
        """Slices i-1/i+1 with frozen-teacher probabilities, in the target affine.

        A separate geometry call reuses the same per-sample random stream, so
        the case-reference fields above are unchanged bit for bit. A slot
        outside the volume is zero with zero validity; it is never replaced by
        the target or by the other neighbour.
        """
        shape = self.base.image_size
        slots = (target_index - 1, target_index + 1)
        present = [0 <= j < len(names) for j in slots]
        images = [self._image(names[j]) if ok else torch.zeros(1, *shape) for j, ok in zip(slots, present)]
        probabilities = [self.cache.read(names[j]) if ok else torch.zeros(20, *shape) for j, ok in zip(slots, present)]
        image, _, auxiliary = self.base._geometry(torch.cat(images), None, index,
                                                  torch.cat(probabilities + [torch.ones(1, *shape)]), 'bilinear')
        image = torch.cat([(v-v.mean())/v.std(unbiased=False).clamp_min(1e-6) for v in image.split(1)])
        support = auxiliary[-1:]
        flags = torch.tensor(present, dtype=torch.float32)[:, None, None]
        probabilities = auxiliary[:-1].reshape(len(slots), 20, *shape) / support.clamp_min(1e-8)
        return dict(reference_neighbor_image=image * flags,
                    reference_neighbor_probabilities=probabilities * flags[:, None],
                    reference_neighbor_valid=support * flags,
                    reference_neighbor_present=torch.tensor(present))

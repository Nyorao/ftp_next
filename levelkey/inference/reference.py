"""Volume inference for the reference arms: one case reference bank per volume.

At inference the case reference is fixed per volume (``select_reference``:
largest predicted canal area, ties toward the middle slice); training draws it
at random from the candidate slices instead.
"""
import time

import torch

from levelkey.models.reference import si_coordinates
from levelkey.data.reference_cache import canonical_probabilities, probability_statistics, select_reference
from levelkey.utils import file_hash
from levelkey.inference.profiling import ConvCounter


@torch.inference_mode()
def iter_reference_logits(backbone, count, read_image, read_probability, device, batch_size=8,
                          *, reference_index=None, stats=None, read_row=None):
    if backbone.training or count < 1 or batch_size < 1:
        raise ValueError('Reference cache requires eval mode and a nonempty case')
    if reference_index is None:
        reference_index = select_reference([probability_statistics(read_probability(i)) for i in range(count)])
    if not 0 <= reference_index < count:
        raise ValueError('Invalid reference index')
    use_case = backbone.uses_case_reference
    use_neighbors = backbone.uses_neighbor_reference
    cache = {}
    micro = backbone.inference_microbatch
    counters = dict(real_slices_encoded=0, encoder_slots=0, output_slots=0, reference_index=reference_index)
    if use_neighbors:
        counters.update(neighbor_values_encoded=0, neighbor_value_slots=0)
    neighbor_cache, neighbors_until = {}, 0
    def encode_neighbors(stop):
        # Fixed, aligned chunks keep neighbour arithmetic independent of the
        # output microbatch; each slice's value is computed once per call.
        nonlocal neighbors_until
        while neighbors_until < stop:
            indices = list(range(neighbors_until, min(count, neighbors_until + micro)))
            images = torch.stack([read_image(i) for i in indices]).to(device)
            probabilities = torch.stack([read_probability(i) for i in indices]).to(device)
            values = backbone.encode_neighbor_values(images, probabilities)
            for j, index in enumerate(indices):
                neighbor_cache[index] = [v[j] for v in values]
            counters['neighbor_values_encoded'] += len(indices)
            counters['neighbor_value_slots'] += micro
            neighbors_until += len(indices)
    def encode(indices):
        images = torch.stack([read_image(i) for i in indices]).to(device)
        values = backbone.encode(images)
        counters['real_slices_encoded'] += len(indices)
        counters['encoder_slots'] += micro * ((len(indices) + micro - 1) // micro)
        for j, index in enumerate(indices):
            cache[index] = [v[j] for v in values]
    bank = None
    if use_case:
        image = read_image(reference_index)[None].to(device)
        probability = read_probability(reference_index)[None].to(device)
        si = si_coordinates(1, image.shape[-2:], device)
        valid = torch.ones_like(si)
        encode([reference_index])
        encoded = [v[None] for v in cache[reference_index]]
        bank = backbone.prepare_reference(image, probability, si, valid, encoded)
        if getattr(backbone, 'row_bundle', ''):
            if read_row is None:
                raise ValueError('Missing image-only K2 features at inference')
            bank[0]['row_key'] = read_row(reference_index, True)[None].to(device)
    encoded_until = 0
    # Fixed output microbatches preserve arithmetic independently of caller batching.
    for start in range(0, count, micro):
        end = min(count, start + micro)
        while encoded_until < min(count, end + 1):
            stop = min(count, encoded_until + micro)
            missing = [i for i in range(encoded_until, stop) if i not in cache]
            if missing:
                encode(missing)
            encoded_until = stop
        triplets = []
        for level in range(5):
            if level < 2:
                centers = torch.stack([cache[i][level] for i in range(start, end)])
                value = centers[:, None].expand(-1, 3, -1, -1, -1)
            else:
                value = torch.stack([torch.stack([cache[min(count-1, max(0, i+d))][level]
                                                  for d in (-1, 0, 1)]) for i in range(start, end)])
            triplets.append(backbone._pad(value))
        shape = triplets[0].shape[-2:]
        coords = si_coordinates(micro, shape, device)
        valid = torch.ones_like(coords); valid[end-start:] = 0
        local_bank = (None if bank is None else backbone.select_bank(bank, torch.zeros(micro, device=device, dtype=torch.long)))
        if getattr(backbone, 'row_bundle', ''):
            q = torch.stack([read_row(i, False) for i in range(start,end)])
            local_bank[0]['row_query'] = backbone._pad(q.to(device))
            recorder = backbone.reference_adapters[0].row_mixer.recorder
            if recorder is not None:
                recorder.self_pairs = [i == reference_index for i in range(count)]
                recorder.source = list(range(start,end))
        neighbor_bank = None
        if use_neighbors:
            encode_neighbors(min(count, end + 1))
            template = neighbor_cache[start]
            values = [value.new_zeros((micro, 2, *value.shape)) for value in template]
            support = valid.new_zeros((micro, 2, *shape))
            for row, i in enumerate(range(start, end)):
                for slot, j in enumerate((i - 1, i + 1)):
                    if 0 <= j < count:
                        for level, value in enumerate(neighbor_cache[j]):
                            values[level][row, slot] = value
                        support[row, slot] = 1
            neighbor_bank = backbone.neighbor_bank(values, coords, support)
        features = backbone.decode_reference(triplets, local_bank, coords, valid, neighbor_bank=neighbor_bank)
        logits = backbone.project(features)[:end-start]
        if not torch.isfinite(logits).all():
            raise FloatingPointError('Nonfinite reference inference')
        counters['output_slots'] += micro
        yield start, logits
        cache = {i: value for i, value in cache.items() if i >= end-1 or (bank is not None and i == reference_index)}
        neighbor_cache = {i: value for i, value in neighbor_cache.items() if i >= end-1}
    if stats is not None:
        stats.update(counters)


@torch.inference_mode()
def load_frozen_source(checkpoint, device, expected_hash):
    from levelkey.inference.predictor import load_single_network
    if not expected_hash or file_hash(checkpoint) != expected_hash:
        raise ValueError('Frozen reference source changed')
    source, cfg, receipt = load_single_network(checkpoint, device, 'teacher1')
    if cfg.reference_condition != 'none' or cfg.slice_context != 'adaptive':
        raise ValueError('Reference source must be the unconditioned A network')
    receipt.update(checkpoint_sha256=expected_hash, annotation_files_read=0)
    return source, receipt


@torch.inference_mode()
def source_probabilities(source, count, read_image, device, batch_size):
    """One case, with the same FP16 roundtrip and CPU normalization as the disk cache."""
    from levelkey.inference.context_cache import iter_cached_logits
    probabilities = []
    for _, logits in iter_cached_logits(source.backbone, count, read_image, device, batch_size):
        stored = logits.float().softmax(1).half().cpu()
        probabilities.extend(canonical_probabilities(value) for value in stored)
    return probabilities


@torch.inference_mode()
def frozen_source_predictions(checkpoint, count, read_image, device, expected_hash='', batch_size=8):
    started = time.monotonic()
    source, receipt = load_frozen_source(checkpoint, device, expected_hash)
    counter = ConvCounter(source.backbone)
    try:
        probabilities = source_probabilities(source, count, read_image, device, batch_size)
    finally:
        counter.close()
    if str(device).startswith('cuda'):
        torch.cuda.synchronize(device)
    receipt.update(seconds=time.monotonic()-started, conv_macs=sum(counter.macs.values()))
    return probabilities, receipt

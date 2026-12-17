"""Volume-only cache optimization; learned layers and checkpoint keys are unchanged."""

import torch

from levelkey.models.slice_context import ContextUNet


@torch.inference_mode()
def iter_cached_logits(backbone, count, read_slice, device, batch_size=8):
    """Yield (start, logits) for one volume, encoding every slice once.

    Prefetching finishes a full encoder microbatch whenever possible; the tail
    may need padding. GroupNorm is per example; the original fixed
    encoder/fusion/decoder batch shapes and slice order are preserved. The
    cache is bounded by output batch size plus a small prefetch window and
    never crosses patients.
    """
    if not isinstance(backbone, ContextUNet) or backbone.training:
        raise ValueError("Cached context inference requires an eval ContextUNet")
    if count < 1 or batch_size < 1:
        raise ValueError("A nonempty volume and positive batch_size are required")
    cache, encoded_until = {}, 0
    microbatch = backbone.inference_microbatch

    def encode_indices(indices):
        if not indices:
            return
        images = torch.stack([read_slice(i) for i in indices]).to(device)
        encoded = backbone.encode(images)
        for row, index in enumerate(indices):
            cache[index] = [v[row] for v in encoded]

    for start in range(0, count, batch_size):
        end = min(count, start + batch_size)
        needed_until = min(count, end + 1)
        while encoded_until < needed_until:
            stop = min(count, encoded_until + microbatch)
            encode_indices([i for i in range(encoded_until, stop) if i not in cache])
            encoded_until = stop
        triplets = []
        for level in range(5):
            if level < 2:
                # _decode_triplets uses only [:, 1] at these two levels. An
                # expanded view avoids materializing two unused neighbor maps.
                centers = torch.stack([cache[i][level] for i in range(start, end)])
                triplets.append(centers[:, None].expand(-1, 3, -1, -1, -1))
            else:
                triplets.append(torch.stack([torch.stack([
                    cache[j][level] for j in [min(count - 1, max(0, i + d)) for d in (-1, 0, 1)]])
                    for i in range(start, end)]))
        logits = backbone.project(backbone.context_features(triplets))
        yield start, logits
        cache = {i: values for i, values in cache.items() if i >= end - 1}

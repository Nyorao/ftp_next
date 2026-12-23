"""Supervise the E3 case branch on ordered foreground pairs in the same SI bin."""
import torch
from torch.nn import functional as F

from levelkey.data.tissue_anchor import TISSUES


def foreground_fractions(labels):
    """[B, H, W] of augmented SPIDER IDs -> [B, E3 cells, 3], AP-major."""
    foreground = torch.stack(((labels >= 1) & (labels <= 9), labels == 10,
                              (labels >= 11) & (labels <= 19)), dim=1)
    return F.avg_pool2d(foreground.float(), kernel_size=8).flatten(2).transpose(1, 2)


def pairwise_ranking(query, means, present):
    """Average softplus(other - own) per directed pair, then over supported pairs.

    Each argument ends in three tissue channels. Only a strict foreground
    majority gives a Query its identity. The two reference tissues need
    nonzero support, even at a mixed boundary cell.
    """
    valid = (query > .5) & present
    pairs = valid.unsqueeze(-1) & present.unsqueeze(-2)
    pairs = pairs & ~torch.eye(3, dtype=torch.bool, device=query.device)
    margin = means.unsqueeze(-1) - means.unsqueeze(-2)
    pairs, margin = pairs.reshape(-1, 3, 3), margin.reshape(-1, 3, 3)
    count = pairs.sum(0)
    losses = (F.softplus(-margin) * pairs).sum(0) / count.clamp_min(1)
    loss = losses.sum() / (count > 0).sum().clamp_min(1)
    average = (margin.detach() * pairs).sum(0) / count.clamp_min(1)
    return loss, count, average


def ranking_loss(captured, labels, reference_labels, *, detailed=False):
    """Read only labeled student scores, keeping the entire gradient path to the logits."""
    if not captured or any(row is None for row in captured.values()):
        raise RuntimeError("Missing labeled E3 scores for row ranking")
    # The keys are the original sample indices, not positions in a compacted batch.
    selected = list(captured)
    query = foreground_fractions(labels[selected])
    keys = foreground_fractions(reference_labels[selected])
    means, present = [], []
    for key, (logits, indices, same) in zip(keys, captured.values()):
        area = key[indices] * same[..., None]
        total = area.sum(1)
        means.append((logits[..., None] * area).sum(1) / total.clamp_min(1e-8))
        present.append(total > 0)
    loss, count, margin = pairwise_ranking(query, torch.stack(means), torch.stack(present))
    stats = dict(loss=float(loss.detach()), valid_pairs=int(count.sum()))
    if detailed:
        n, delta = count.tolist(), margin.tolist()
        stats['pairs'] = {
            f'{c}_vs_{d}': dict(count=n[i][j], margin=delta[i][j] if n[i][j] else None)
            for i, c in enumerate(TISSUES[1:]) for j, d in enumerate(TISSUES[1:]) if i != j
        }
    return loss, stats

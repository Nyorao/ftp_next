"""SPIDER class IDs as (tissue, level) pairs and as positions on the spine chain.

SPIDER counts from the caudal end: vertebra 1 = L5 ... 9 = T9, disc 11 = L5/S1 ...
19 = T9/T10, 10 = canal. Along the spine the two numbered tissues alternate:

    chain   0       1    2       3    4       5   ...  16       17
            L5/S1   L5   L4/L5   L4   L3/L4   L3  ...  T9/T10   T9

so discs sit at even and vertebrae at odd chain positions. Two structures of the same
tissue are always two chain units apart, with the other tissue between them.
"""
import torch

NUM_CLASSES = 20
CHAIN_LENGTH = 18
BACKGROUND, VERTEBRA, CANAL, DISC = range(4)
TISSUES = ("background", "vertebra", "canal", "disc")
CANAL_CLASS = 10

# chain position -> class ID (0 -> 11, 1 -> 1, 2 -> 12, ...)
CHAIN_CLASS = tuple(11 + s // 2 if s % 2 == 0 else (s + 1) // 2 for s in range(CHAIN_LENGTH))
DISC_POSITIONS = tuple(range(0, CHAIN_LENGTH, 2))
VERTEBRA_POSITIONS = tuple(range(1, CHAIN_LENGTH, 2))
# class ID -> tissue
CLASS_TISSUE = tuple([BACKGROUND] + [VERTEBRA] * 9 + [CANAL] + [DISC] * 9)


def _chain(p):
    """Interleave disc and vertebra channels: p[:, CHAIN_CLASS] without advanced indexing, whose
    deterministic CUDA backward is slow."""
    return torch.stack((p[:, 11:20], p[:, 1:10]), 2).flatten(1, 2)


def tissue_mass(probabilities):
    """20-class probabilities [N,20,H,W] -> tissue probabilities [N,4,H,W]."""
    p = probabilities
    return torch.stack((p[:, 0], p[:, 1:10].sum(1), p[:, CANAL_CLASS], p[:, 11:20].sum(1)), 1)


def chain_mass(probabilities):
    """20-class probabilities -> mass at each chain position [N,18,H,W] (background and canal dropped)."""
    return _chain(probabilities)


def compose(tissue_log, chain_logits):
    """log p(class) = log p(tissue) + log p(level | tissue).

    tissue_log: log-probabilities [N,4,H,W]; chain_logits: [N,18,H,W]. The level
    distribution of a tissue is a softmax over that tissue's nine chain positions only,
    so nothing added to chain_logits can move probability between tissues.
    """
    vertebra = chain_logits[:, 1::2].log_softmax(1) + tissue_log[:, VERTEBRA:VERTEBRA + 1]
    disc = chain_logits[:, 0::2].log_softmax(1) + tissue_log[:, DISC:DISC + 1]
    return torch.cat((tissue_log[:, :1], vertebra, tissue_log[:, CANAL:CANAL + 1], disc), 1)


def decompose(log_probabilities):
    """Inverse of compose up to a per-tissue constant: (tissue_log [N,4], chain_logits [N,18])."""
    p = log_probabilities
    tissue = torch.stack((p[:, 0], p[:, 1:10].logsumexp(1), p[:, CANAL_CLASS], p[:, 11:20].logsumexp(1)), 1)
    return tissue, _chain(p)

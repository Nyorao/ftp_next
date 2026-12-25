"""Supervised loss and the two pseudo-label losses (joint for the baseline, decoupled for LevelField)."""

from __future__ import annotations

import math

import torch
from torch import Tensor
from torch.nn import functional as F

from levelfield.anatomy import (
    BACKGROUND, DISC, NUM_CLASSES, VERTEBRA, chain_mass, decompose, tissue_mass,
)


def _check_logits(logits: Tensor) -> None:
    if logits.ndim != 4 or min(logits.shape) == 0 or logits.shape[1] < 2:
        raise ValueError("Logits must have nonempty shape (N, C, H, W) with C >= 2")


def segmentation_loss(logits: Tensor, labels: Tensor) -> Tensor:
    """Equal-weight cross entropy and squared-denominator soft Dice.

    Dice pools the batch and spatial dimensions, then averages over all classes,
    including background. Call only on genuinely labeled images: ignored or
    unlabeled target values are intentionally unsupported.
    """
    _check_logits(logits)
    if labels.shape != (logits.shape[0], *logits.shape[2:]):
        raise ValueError("Labels must have shape (N, H, W) matching logits")
    if labels.is_floating_point() or labels.is_complex():
        raise ValueError("Labels must contain integer class indices")
    labels = labels.long()
    values = logits.float()
    # PyTorch 2.0 CUDA fused NLL reduction rejects strict determinism. This
    # equivalent CE keeps all computation on-device and uses valid class IDs.
    cross_entropy = -values.log_softmax(1).gather(1, labels[:, None]).mean()
    probabilities = values.softmax(dim=1)
    targets = F.one_hot(labels, num_classes=logits.shape[1]).permute(0, 3, 1, 2).float()
    dimensions = (0, 2, 3)
    intersection = (probabilities * targets).sum(dim=dimensions)
    denominator = probabilities.square().sum(dim=dimensions) + targets.square().sum(dim=dimensions)
    dice = (2.0 * intersection + 1e-5) / (denominator + 1e-5)
    return 0.5 * cross_entropy + 0.5 * (1.0 - dice.mean())


def masked_pseudo_loss(
    logits: Tensor,
    teacher_probabilities: Tensor,
    confidence: float = 0.8,
    background_confidence: float = 0.95,
    background_weight: float = 0.25,
) -> tuple[Tensor, dict[str, float | int | list[int]]]:
    """Use detached hard pseudo labels, with stricter/background-weighted gating.

    The reduction denominator is *all* image pixels, including rejected ones.
    Thus a tiny accepted set cannot receive the same total weight as a complete
    pseudo-labeled image. An empty mask returns a differentiable zero.

    Coverage values all use the total pixel count as denominator, so foreground
    and background coverage sum to overall coverage. Counts and fractions refer
    to the teacher's predictions, never to hidden ground truth.
    """
    _check_logits(logits)
    if teacher_probabilities.shape != logits.shape:
        raise ValueError("Teacher probabilities and student logits must have identical shapes")
    if not math.isfinite(confidence) or not 0.0 <= confidence <= 1.0:
        raise ValueError("confidence must be finite and between 0 and 1")
    if not math.isfinite(background_confidence) or not 0.0 <= background_confidence <= 1.0:
        raise ValueError("background_confidence must be finite and between 0 and 1")
    if not math.isfinite(background_weight) or background_weight < 0.0:
        raise ValueError("background_weight must be finite and nonnegative")

    teacher = teacher_probabilities.detach().float()
    certainty, pseudo_labels = teacher.max(dim=1)
    foreground = pseudo_labels != 0
    selected_foreground = foreground & (certainty >= confidence)
    selected_background = ~foreground & (certainty >= background_confidence)
    weights = selected_foreground.float() + background_weight * selected_background.float()
    per_pixel_loss = -logits.float().log_softmax(1).gather(1, pseudo_labels[:, None]).squeeze(1)
    loss = (per_pixel_loss * weights).mean()

    total_pixels = pseudo_labels.numel()
    # A single small scalar transfer for reporting; image tensors stay on-device.
    foreground_pixels, accepted_foreground, accepted_background = torch.stack(
        (foreground.sum(), selected_foreground.sum(), selected_background.sum())
    ).tolist()
    accepted_pixels = accepted_foreground + accepted_background
    selected = selected_foreground | selected_background
    # Equality/reduction also supports strict CUDA determinism on torch 2.0;
    # CUDA bincount is rejected even for these integer diagnostic counts.
    class_membership = pseudo_labels[..., None] == torch.arange(logits.shape[1], device=logits.device)
    per_class_selected = (class_membership & selected[..., None]).sum((0, 1, 2)).tolist()
    per_class_predicted = class_membership.sum((0, 1, 2)).tolist()
    metrics: dict[str, float | int | list[int]] = {
        "coverage": accepted_pixels / total_pixels,
        "foreground_coverage": accepted_foreground / total_pixels,
        "background_coverage": accepted_background / total_pixels,
        "selected_pixels": accepted_pixels,
        "selected_foreground_pixels": accepted_foreground,
        "selected_background_pixels": accepted_background,
        "predicted_foreground_fraction": foreground_pixels / total_pixels,
        "selected_pixels_per_class": per_class_selected,
        "predicted_pixels_per_class": per_class_predicted,
    }
    return loss, metrics


def decoupled_pseudo_loss(log_probabilities, teacher_probabilities, confidence=0.8,
                          background_confidence=0.95, background_weight=0.25):
    """Hard pseudo labels with separate gates for tissue and level.

    Cross entropy splits exactly: -log p(class) = -log p(tissue) - log p(level | tissue).
    Each term gets its own gate, so a pixel whose tissue is certain but whose level is not
    still teaches the tissue instead of being dropped, and an uncertain level is never
    pushed. When both gates open the pixel's loss equals that of masked_pseudo_loss.
    With the parity decoder the tissue term has zero gradient on the level logits; on a flat
    20-way softmax the same term would sharpen whatever level is currently ahead.
    """
    _check_logits(log_probabilities)
    if teacher_probabilities.shape != log_probabilities.shape or log_probabilities.shape[1] != NUM_CLASSES:
        raise ValueError("Expected matching 20-class student and teacher maps")
    teacher = teacher_probabilities.detach().float()
    student_tissue, student_chain = decompose(log_probabilities)
    tissue_confidence, tissue = tissue_mass(teacher).max(1)
    foreground = tissue != BACKGROUND
    accepted_foreground = foreground & (tissue_confidence >= confidence)
    accepted_background = ~foreground & (tissue_confidence >= background_confidence)
    weights = accepted_foreground.float() + background_weight * accepted_background.float()
    tissue_loss = -(student_tissue.gather(1, tissue[:, None])[:, 0] * weights).mean()

    chain = chain_mass(teacher)
    level_loss, level_accepted = log_probabilities.sum() * 0.0, torch.zeros_like(foreground)
    for value, parity in ((VERTEBRA, 1), (DISC, 0)):
        levels = chain[:, parity::2]
        level_confidence, level = (levels / levels.sum(1, keepdim=True).clamp_min(1e-12)).max(1)
        accepted = accepted_foreground & (tissue == value) & (level_confidence >= confidence)
        level_log = student_chain[:, parity::2].log_softmax(1).gather(1, level[:, None])[:, 0]
        level_loss = level_loss - (level_log * accepted).mean()
        level_accepted = level_accepted | accepted
    numbered = accepted_foreground & ((tissue == VERTEBRA) | (tissue == DISC))
    values = torch.stack([v.float().mean() for v in (
        accepted_foreground | accepted_background, accepted_foreground, accepted_background,
        level_accepted, numbered & ~level_accepted)]).tolist()
    metrics = dict(zip(("coverage", "foreground_coverage", "background_coverage",
                        "level_coverage", "tissue_only_coverage"), values))
    metrics.update(tissue_loss=float(tissue_loss.detach()), level_loss=float(level_loss.detach()))
    return tissue_loss + level_loss, metrics


def linear_ramp(step: int, warmup: int, ramp_steps: int) -> float:
    """Remain zero before warmup, then linearly reach one over ramp_steps."""
    if warmup < 0 or ramp_steps < 0:
        raise ValueError("warmup and ramp_steps must be nonnegative")
    if step < warmup:
        return 0.0
    if ramp_steps == 0:
        return 1.0
    return min(1.0, max(0.0, (step - warmup) / ramp_steps))

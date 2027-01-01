"""Supervised loss and the confidence-masked Mean Teacher pseudo-label loss."""

from __future__ import annotations

import math

import torch
from torch import Tensor
from torch.nn import functional as F

from levelkey.data.tissue_anchor import FAMILY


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
    keep: Tensor | None = None,
    soft: tuple[Tensor, Tensor, bool] | None = None,
) -> tuple[Tensor, dict[str, float | int | list[int]]]:
    """Use detached hard pseudo labels, with stricter/background-weighted gating.

    The reduction denominator is *all* image pixels, including rejected ones.
    Thus a tiny accepted set cannot receive the same total weight as a complete
    pseudo-labeled image. An empty mask returns a differentiable zero.

    ``keep`` (bool, N x H x W) removes pixels from the accepted set before
    weighting (F1 tissue anchor); coverage then counts the kept pixels only.
    None leaves the loss exactly as before.

    ``soft`` = (alt, alpha, tissue_only), alt and alpha (N x H x W): on accepted
    pixels the target is (1 - alpha) on the pseudo label and alpha on the class
    alt, or, with tissue_only, alpha on the pseudo label's tissue as a whole.
    Selection, weights and denominator do not change. None skips it entirely.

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
    if keep is not None:
        if keep.shape != pseudo_labels.shape or keep.dtype != torch.bool:
            raise ValueError("keep must be a bool mask of shape (N, H, W)")
        selected_foreground = selected_foreground & keep
        selected_background = selected_background & keep
    weights = selected_foreground.float() + background_weight * selected_background.float()
    log_probabilities = logits.float().log_softmax(1)
    per_pixel_loss = -log_probabilities.gather(1, pseudo_labels[:, None]).squeeze(1)
    loss = (per_pixel_loss * weights).mean()
    if soft is not None:
        alt, alpha, tissue_only = soft
        if alt.shape != pseudo_labels.shape or alpha.shape != pseudo_labels.shape:
            raise ValueError("Soft targets must have shape (N, H, W)")
        alpha = alpha.detach()
        if tissue_only:
            family = torch.tensor(FAMILY, device=logits.device)
            outside = family[None, :, None, None] != family[pseudo_labels][:, None]
            other = log_probabilities.masked_fill(outside, -math.inf).logsumexp(1)
        else:
            other = log_probabilities.gather(1, torch.where(alpha > 0, alt, pseudo_labels)[:, None]).squeeze(1)
        loss = loss - (weights * alpha * (per_pixel_loss + other)).mean()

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


def linear_ramp(step: int, warmup: int, ramp_steps: int) -> float:
    """Remain zero before warmup, then linearly reach one over ramp_steps."""
    if warmup < 0 or ramp_steps < 0:
        raise ValueError("warmup and ramp_steps must be nonnegative")
    if step < warmup:
        return 0.0
    if ramp_steps == 0:
        return 1.0
    return min(1.0, max(0.0, (step - warmup) / ramp_steps))

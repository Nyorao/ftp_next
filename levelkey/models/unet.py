"""2D U-Net backbone and the Mean Teacher student/EMA-teacher pair.

One student is trained; its EMA teacher produces pseudo labels. The student
architecture is the plain U-Net, the triplet ContextUNet (A), or A plus the
reference branches (KV-pos, NB-pos, JOINT-pos).
"""

from __future__ import annotations

import copy
import math
from collections.abc import Iterator
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F


METHODS = frozenset({"supervised", "mean_teacher"})


def _group_count(channels: int) -> int:
    # At least two channels per group also permits batch size 1 at a 1 x 1
    # bottleneck, unlike GroupNorm with one channel per group.
    for groups in range(min(8, channels // 2), 0, -1):
        if channels % groups == 0:
            return groups
    return 1


class _ConvBlock(nn.Sequential):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        groups = _group_count(out_channels)
        super().__init__(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.GroupNorm(groups, out_channels),
            nn.LeakyReLU(negative_slope=0.01, inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.GroupNorm(groups, out_channels),
            nn.LeakyReLU(negative_slope=0.01, inplace=True),
        )


class _UpBlock(nn.Module):
    def __init__(self, in_channels: int, skip_channels: int) -> None:
        super().__init__()
        self.project = nn.Conv2d(in_channels, skip_channels, 3, padding=1, bias=False)
        self.fuse = _ConvBlock(2 * skip_channels, skip_channels)

    def forward(self, features: Tensor, skip: Tensor) -> Tensor:
        features = F.interpolate(features, size=skip.shape[-2:], mode="nearest")
        features = self.project(features)
        return self.fuse(torch.cat((skip, features), dim=1))


class UNet(nn.Module):
    """Single-channel, four-downsampling U-Net with no pretrained components."""

    def __init__(self, num_classes: int, base_channels: int, max_channels: int) -> None:
        super().__init__()
        if num_classes < 2:
            raise ValueError("num_classes must include background and at least one foreground class")
        if base_channels < 2 or max_channels < 2:
            raise ValueError("base_channels and max_channels must be at least 2")
        self.num_classes = num_classes
        self.widths = tuple(min(base_channels * 2**level, max_channels) for level in range(5))
        self.encoders = nn.ModuleList(
            _ConvBlock(1 if level == 0 else self.widths[level - 1], channels)
            for level, channels in enumerate(self.widths)
        )
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.decoders = nn.ModuleList(
            _UpBlock(self.widths[level], self.widths[level - 1])
            for level in range(4, 0, -1)
        )
        self.head = nn.Conv2d(self.widths[0], num_classes, kernel_size=1)
        self.apply(self._initialize)

    @staticmethod
    def _initialize(module: nn.Module) -> None:
        if isinstance(module, nn.Conv2d):
            nn.init.kaiming_normal_(
                module.weight, a=0.01, mode="fan_out", nonlinearity="leaky_relu"
            )
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def encode(self, images: Tensor) -> list[Tensor]:
        """Unfused single-slice features; reusable during volume inference."""
        if images.ndim != 4 or images.shape[1] != 1:
            raise ValueError("UNet inputs must have shape (N, 1, H, W)")
        if min(images.shape[-2:]) < 16:
            raise ValueError("UNet inputs require H and W >= 16 for four downsampling stages")
        skips = []
        features = images
        for level, encoder in enumerate(self.encoders):
            if level:
                features = self.pool(features)
            features = encoder(features)
            skips.append(features)
        return skips

    def decode_features(self, skips: list[Tensor]) -> Tensor:
        features = skips[-1]
        for decoder, skip in zip(self.decoders, reversed(skips[:-1])):
            features = decoder(features, skip)
        return features

    def forward_features(self, images: Tensor) -> Tensor:
        """Last decoder features, with no additional parameters or buffers."""
        return self.decode_features(self.encode(images))

    def forward(self, images: Tensor) -> Tensor:
        return self.head(self.forward_features(images))

    def forward_with_features(self, images: Tensor) -> tuple[Tensor, Tensor]:
        features = self.forward_features(images)
        return self.head(features), features


class StudentTeacherSystem(nn.Module):
    """One student and its frozen EMA teacher.

    The ModuleList layout (``students.0`` / ``teachers.0``) is kept so that
    checkpoints written before the 2026-12-02 cleanup load with strict=True.
    Apply shared spatial augmentation before calling this module so pseudo
    labels remain aligned.
    """

    def __init__(self, cfg: Any) -> None:
        super().__init__()
        if cfg.method not in METHODS:
            raise ValueError(f"Unknown method {cfg.method!r}; expected one of {sorted(METHODS)}")
        self.method = str(cfg.method)
        self.ema_decay = float(cfg.ema_decay)
        if not math.isfinite(self.ema_decay) or not 0.0 <= self.ema_decay <= 1.0:
            raise ValueError("ema_decay must be finite and between 0 and 1")
        # Parameters are initialized on CPU, without reseeding the caller's
        # CPU state or any CUDA generator used by the data/training pipeline.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(int(cfg.seed))
            student = build_backbone(cfg)
        self.students = nn.ModuleList([student])
        self.teachers = nn.ModuleList(copy.deepcopy(student) for student in self.students)
        self.teachers.requires_grad_(False)
        self.teachers.eval()
        self.register_buffer("ema_updates", torch.zeros((), dtype=torch.long))

    def train(self, mode: bool = True) -> StudentTeacherSystem:
        super().train(mode)
        self.teachers.eval()
        return self

    def student_parameters(self) -> Iterator[nn.Parameter]:
        """Return only trainable student parameters for optimizer construction."""
        return self.students.parameters()

    def student_logits(self, images: Tensor) -> Tensor:
        return self.students[0](images)

    @torch.no_grad()
    def teacher_logits(self, images: Tensor) -> Tensor:
        return self.teachers[0](images)

    @torch.no_grad()
    def predict_proba(self, images: Tensor, network: str) -> Tensor:
        predict = {"student1": self.student_logits, "teacher1": self.teacher_logits}.get(network)
        if predict is None:
            raise ValueError(f"Unknown prediction network {network!r}")
        return predict(images).float().softmax(dim=1)

    @torch.no_grad()
    def update_teachers(self) -> float:
        """Update each teacher from its paired student after an optimizer step.

        The first update copies the trained student (decay 0). Subsequent
        updates ramp to the requested EMA decay, avoiding a long contribution
        from the randomly initialized teacher. The update count is checkpointed.
        """
        decay = min(self.ema_decay, 1.0 - 1.0 / (int(self.ema_updates.item()) + 1))
        for student, teacher in zip(self.students, self.teachers):
            for teacher_parameter, student_parameter in zip(teacher.parameters(), student.parameters()):
                teacher_parameter.mul_(decay).add_(student_parameter.detach(), alpha=1.0 - decay)
            # This U-Net has no running-statistic buffers. Copying any future
            # buffers keeps integer counters well-defined and pairing explicit.
            for teacher_buffer, student_buffer in zip(teacher.buffers(), student.buffers()):
                teacher_buffer.copy_(student_buffer)
        self.ema_updates.add_(1)
        self.teachers.eval()
        return decay


def build_backbone(cfg: Any) -> nn.Module:
    """U-Net, triplet ContextUNet (A), or A with reference branches.

    The caller owns the RNG state; construction order is part of the
    initialization and must not change.
    """
    architecture, extra = UNet, {}
    if cfg.slice_context != "none":
        from levelkey.models.slice_context import ContextUNet
        architecture = ContextUNet
        extra["mode"] = cfg.slice_context
    if cfg.reference_condition != "none":
        from levelkey.models.reference import ReferenceContextUNet
        architecture = ReferenceContextUNet
        extra.update(reference_windows=cfg.reference_windows, reference_sources=cfg.reference_sources)
        if cfg.row_bundle:
            extra.update(row_bundle=cfg.row_bundle, row_bundle_sha256=cfg.row_bundle_sha256,
                         row_cross_match=cfg.row_cross_match, row_module=cfg.row_module)
    return architecture(num_classes=int(cfg.num_classes), base_channels=int(cfg.base_channels),
                        max_channels=int(cfg.max_channels), **extra)

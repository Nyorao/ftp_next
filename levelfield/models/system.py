"""Student, EMA teacher and the case field, as one checkpointed module."""
import copy
import math

import torch
from torch import nn

from levelfield.anatomy import chain_mass
from levelfield.models.field import CaseField
from levelfield.models.parity import ParityUNet
from levelfield.models.unet import UNet


def build_backbone(cfg):
    architecture = {"flat": UNet, "parity": ParityUNet}[cfg.decoder]
    return architecture(num_classes=cfg.num_classes, base_channels=cfg.base_channels,
                        max_channels=cfg.max_channels)


def check_network(cfg, network):
    if network not in network_names(cfg):
        raise ValueError(f"This checkpoint offers {network_names(cfg)}, not {network!r}")
    return network


def network_names(cfg):
    """Networks a checkpoint can be scored as; *_local is the same weights without the case field."""
    names = ["student1"] + (["teacher1"] if cfg.method == "mean_teacher" else [])
    return names + ([f"{name}_local" for name in names] if cfg.case_field else [])


class StudentTeacherSystem(nn.Module):
    """One student and its frozen EMA teacher; keys students.0 / teachers.0 as in earlier checkpoints."""

    def __init__(self, cfg):
        super().__init__()
        self.tissue_first = cfg.decoder == "parity"       # how class maps are read (evaluation/upsample.py)
        self.ema_decay = float(cfg.ema_decay)
        if not math.isfinite(self.ema_decay) or not 0.0 <= self.ema_decay <= 1.0:
            raise ValueError("ema_decay must be finite and between 0 and 1")
        # Parameters are initialized on CPU without touching the caller's RNG streams.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(int(cfg.seed))
            student = build_backbone(cfg)
        self.students = nn.ModuleList([student])
        self.teachers = nn.ModuleList([copy.deepcopy(student)])
        self.teachers.requires_grad_(False)
        self.teachers.eval()
        self.field = CaseField() if cfg.case_field else None
        self.register_buffer("ema_updates", torch.zeros((), dtype=torch.long))

    def train(self, mode=True):
        super().train(mode)
        self.teachers.eval()
        return self

    def student_parameters(self):
        return self.students.parameters()

    def backbone(self, network):
        network = network.removesuffix("_local")
        if network not in ("student1", "teacher1"):
            raise ValueError(f"Unknown prediction network {network!r}")
        return (self.students if network == "student1" else self.teachers)[0]

    @torch.no_grad()
    def teacher_logits(self, images):
        return self.teachers[0](images)

    @torch.no_grad()
    def predict_case(self, read_slice, count, network, device, batch_size=8):
        """Class probabilities [count, 20, H, W] of a whole volume.

        read_slice(i) returns the normalized (1, H, W) input of slice i. Every slice goes
        through the network once. With the case field, each slice is then re-numbered from
        the votes of all other slices of the volume.
        """
        backbone = self.backbone(network)
        outputs = []
        for start in range(0, count, batch_size):
            images = torch.stack([read_slice(i) for i in range(start, min(count, start + batch_size))])
            outputs.append(backbone(images.to(device)).float())
        scores = torch.cat(outputs)
        if self.field is None or network.endswith("_local"):
            return scores.softmax(1)
        return self.renumber_case(scores.log_softmax(1)).exp()

    @torch.no_grad()
    def renumber_case(self, log_probabilities):
        votes = self.field.pool(chain_mass(log_probabilities.exp()))
        index = torch.arange(len(votes), device=votes.device)
        offsets = index[None] - index[:, None]
        outputs = []
        for part in index.split(8):          # leave-one-slice-out, a few targets at a time
            posterior = self.field.infer(votes[None].expand(len(part), -1, -1, -1),
                                         offsets[part], offsets[part] != 0)
            outputs.append(self.field.number(log_probabilities[part], posterior))
        return torch.cat(outputs)

    @torch.no_grad()
    def update_teachers(self):
        """EMA step; the first update copies the student, later ones ramp to ema_decay."""
        decay = min(self.ema_decay, 1.0 - 1.0 / (int(self.ema_updates.item()) + 1))
        for teacher, student in zip(self.teachers.parameters(), self.students.parameters()):
            teacher.mul_(decay).add_(student.detach(), alpha=1.0 - decay)
        self.ema_updates.add_(1)
        return decay

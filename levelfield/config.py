"""One explicit, step-based protocol: the Mean Teacher baseline, LevelField and its ablation."""
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path

import yaml

from levelfield.paths import expand

METHODS = ("supervised", "mean_teacher")

# Keys that checkpoints of the LevelKey code base (branch claud_research) carry. A plain
# single-slice Mean Teacher run from there has all of them switched off and can be loaded and
# scored here; anything else needs that branch.
LEVELKEY_SWITCHES = {
    "slice_context": "none", "reference_condition": "none", "pseudo_ruler": "none",
    "pseudo_anchor": "none", "disc_alignment": "none", "row_bundle": "", "row_ranking_weight": 0.0,
}
LEVELKEY_PARAMETERS = frozenset({
    "schema_version", "context_geometry_manifest", "reference_teacher", "reference_teacher_sha256",
    "reference_cache", "reference_windows", "reference_sources", "reference_sampling",
    "row_bundle_sha256", "row_cache", "row_module", "row_cross_match", "pseudo_ruler_teacher",
    "pseudo_ruler_teacher_sha256", "pseudo_ruler_cache", "pseudo_ruler_sigma", "disc_targets",
    "disc_targets_sha256", "amp",
})


@dataclass
class ExperimentConfig:
    root_path: str
    output_dir: str
    method: str = "mean_teacher"
    # flat = 20-way head (the baseline); parity = tissue at stride 1 x level at stride 8.
    decoder: str = "parity"
    # Pseudo labels gated on the whole class, or separately on tissue and level.
    decoupled_loss: bool = True
    # Case-level coordinate field. At inference it re-numbers every slice from all other slices.
    case_field: bool = True
    # What it does to the teacher's pseudo labels, read from context_slices other slices:
    # agree = a level is taught only where slice and field agree, the tissue always;
    # relabel = the level is replaced by the field's.
    field_training: str = "agree"
    context_slices: int = 4
    checkpoint_every: int = 0
    num_classes: int = 20
    image_size: int = 224
    base_channels: int = 32
    max_channels: int = 256
    labelnum: int = 344
    max_samples: int = 3732
    batch_size: int = 8
    labeled_bs: int = 4
    num_workers: int = 0
    seed: int = 42
    max_steps: int = 17200
    eval_every: int = 430
    log_every: int = 25
    base_lr: float = 0.0003
    weight_decay: float = 0.0001
    ema_decay: float = 0.99
    warmup_steps: int = 600
    ramp_steps: int = 1200
    unsupervised_weight: float = 1.0
    confidence: float = 0.80
    background_confidence: float = 0.95
    background_weight: float = 0.25
    noise_std: float = 0.08
    gain_std: float = 0.15
    cutmix_probability: float = 0.5
    grad_clip: float = 12.0
    deterministic: bool = True
    cpu_threads: int = 4
    eval_batch_size: int = 8
    max_seconds: float = 604800.0
    labeled_cases: tuple[str, ...] = ()

    def __post_init__(self):
        if (not isinstance(self.labeled_cases, (list, tuple))
                or any(not isinstance(case, str) or not case for case in self.labeled_cases)
                or len(set(self.labeled_cases)) != len(self.labeled_cases)):
            raise ValueError("labeled_cases must be a list of unique case identifiers")
        self.labeled_cases = tuple(self.labeled_cases)

    @classmethod
    def from_dict(cls, values):
        values = dict(values)
        if "schema_version" in values:      # written by the LevelKey code base
            for key, off in LEVELKEY_SWITCHES.items():
                if values.pop(key, off) != off:
                    raise ValueError(f"{key} belongs to a LevelKey arm; load this checkpoint on branch claud_research")
            values = {key: value for key, value in values.items() if key not in LEVELKEY_PARAMETERS}
            values.update(decoder="flat", decoupled_loss=False, case_field=False)
        return cls(**values)

    def validate(self):
        if self.method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}")
        if self.decoder not in ("flat", "parity"):
            raise ValueError("decoder must be flat or parity")
        for name in ("decoupled_loss", "case_field", "deterministic"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} must be true or false")
        if self.field_training not in ("agree", "relabel"):
            raise ValueError("field_training must be agree or relabel")
        if self.case_field and self.method == "mean_teacher" and not self.decoupled_loss:
            raise ValueError("case_field needs decoupled_loss: a rejected level must still teach its tissue")
        if self.decoupled_loss and self.decoder != "parity":
            raise ValueError("decoupled_loss needs the parity decoder (separate tissue and level logits)")
        if self.method == "supervised" and self.decoupled_loss:
            raise ValueError("Supervised training has no pseudo-label loss")
        for name in ("num_classes", "base_channels", "max_channels", "max_steps", "eval_every",
                     "log_every", "cpu_threads", "eval_batch_size", "context_slices"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        if type(self.checkpoint_every) is not int or self.checkpoint_every < 0:
            raise ValueError("checkpoint_every must be nonnegative")
        if self.num_classes != 20:
            raise ValueError("The SPIDER volume metric protocol requires num_classes=20")
        if self.image_size < 32 or self.image_size % 16:
            raise ValueError("image_size must be >=32 and divisible by 16")
        if not 0 < self.labeled_bs < self.batch_size:
            raise ValueError("Require 0 < labeled_bs < batch_size")
        if not self.labeled_bs <= self.labelnum < self.max_samples:
            raise ValueError("Invalid labeled/unlabeled sample budget")
        if self.max_samples - self.labelnum < self.batch_size - self.labeled_bs:
            raise ValueError("Unlabeled pool is smaller than one batch")
        if self.base_channels < 2 or self.max_channels < self.base_channels or self.num_workers < 0 or self.seed < 0:
            raise ValueError("Invalid channels, worker count or seed")
        for name in ("base_lr", "grad_clip", "max_seconds"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be finite and positive")
        for name in ("weight_decay", "unsupervised_weight", "noise_std", "gain_std", "warmup_steps", "ramp_steps"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        for name in ("confidence", "background_confidence", "background_weight", "cutmix_probability"):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"{name} must be in [0,1]")
        if not 0 <= self.ema_decay < 1:
            raise ValueError("ema_decay must be in [0,1)")
        return self

    @property
    def primary_network(self):
        return "student1" if self.method == "supervised" else "teacher1"

    def to_dict(self):
        return dict(asdict(self), labeled_cases=list(self.labeled_cases))


def load_config(path):
    values = yaml.safe_load(Path(path).read_text())
    if not isinstance(values, dict):
        raise ValueError("Configuration must be a YAML mapping")
    values = expand(values)
    split = values.pop("labeled_split", None)
    if split is not None:
        # Whole-case label budget from the dataset's own split file (splits/pct10.json).
        inventory = json.loads(Path(split).read_text())
        values.update(labeled_cases=inventory["labeled_cases"], labelnum=len(inventory["labeled_files"]))
    return ExperimentConfig.from_dict(values).validate()

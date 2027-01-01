"""One explicit, step-based protocol: Mean Teacher A and its reference arms (KV-pos, NB-pos, JOINT-pos)."""

from dataclasses import asdict, dataclass
import math
from pathlib import Path

import yaml

from levelkey.paths import expand


METHODS = ("supervised", "mean_teacher")
GRADE_ARMS = ("S", "T", "G", "S-shuffle", "T-shuffle", "tissue-only")

# Options of experiment arms removed on 2026-12-02 (frequency/dual students,
# ordinal routing, text and prompt guidance, case context B/C, the row/KV/GT/
# cycle reference variants). Checkpoints and YAMLs written before then still
# carry these keys. A switch loads only at its "off" value; the parameters of a
# switched-off arm had no effect and are dropped. The removed code is in git
# history (commit 0061779). reference_sampling came back on 2026-12-21 with its
# old meaning (fixed = the inference reference, cache.selected).
RETIRED_SWITCHES = {
    "case_reference": "none", "context_position": "none",
    "reference_gt": False, "reference_cycle_weight": 0.0,
    "prompt_source": "none", "internal_text": "none", "text_bank": "",
    "text_alignment_weight": 0.0, "training_split": "",
    "pseudo_dice_weight": 0.0, "region_weight": 0.0,
}
# Only the retired runs serialized these keys. Check the more specific K2v2 key first.
STOPPED_ARMS = {"row_module": "K2v2", "row_column_weight": "RC/DS", "row_bundle": "K2/K2-A/K2-B"}
RETIRED_PARAMETERS = frozenset({
    "prompt_cache", "prompt_weight", "prompt_route", "prompt_gate",
    "text_adapter_dim", "text_fusion_layout", "text_layer_mode", "text_feature_kind",
    "encoder_text_stage", "encoder_text_stages", "text_routing_mode", "text_residual_mode",
    "text_alignment_balance", "region_grids", "frequency_strength",
    "ordinal_tissue_weight", "ordinal_chain_threshold", "ordinal_interval_mass",
    "ordinal_max_interval", "ordinal_bins", "ordinal_use_chain", "ordinal_use_routing",
})


@dataclass
class ExperimentConfig:
    root_path: str
    output_dir: str = "outputs/freqssl_v3"
    schema_version: int = 3
    method: str = "mean_teacher"
    # Triplet input (slices i-1, i, i+1) fused by center-residual fusion (CRF).
    slice_context: str = "none"
    context_geometry_manifest: str = ""
    # Reference branches on top of the adaptive triplet (A): "position" keys.
    reference_condition: str = "none"
    reference_teacher: str = ""
    reference_teacher_sha256: str = ""
    reference_cache: str = ""
    reference_windows: tuple[int, int] = (2, 1)
    # case = KV-pos, neighbors = NB-pos, case_neighbors = JOINT-pos.
    reference_sources: str = "case"
    # Shipped case-reference protocols explicitly set fixed (the inference slice,
    # even for self-pairs). Missing keys must still mean random for old checkpoints.
    reference_sampling: str = "random"
    # B1: rectify the EMA teacher's pseudo labels with a per-volume level ruler
    # from the frozen A cache (levelkey/data/level_ruler.py). anchor = A's anchor
    # slice, volume = row-wise majority over all slices of the case.
    pseudo_ruler: str = "none"
    pseudo_ruler_teacher: str = ""
    pseudo_ruler_teacher_sha256: str = ""
    pseudo_ruler_cache: str = ""
    pseudo_ruler_sigma: float = 8.0      # rows on the 224 grid; smaller = stronger ruler
    # F1: use a pseudo-label pixel only where its tissue (background / vertebra /
    # canal / disc) equals the frozen A's on the same slice (reference cache);
    # levelkey/data/tissue_anchor.py. Reference arms only. On in the LevelKey main
    # arm (JOINT-pos-TA.yaml); off = the JOINT-pos ablation, and configs written
    # before F1 stay byte-identical (to_dict drops the key when off).
    pseudo_anchor: str = "none"
    # Train-only E1 disc supervision. The frozen mapping is not needed at inference.
    disc_alignment: str = "none"
    disc_targets: str = ""
    disc_targets_sha256: str = ""
    # High-resolution outlet on the last decoder features of student and teacher
    # (levelkey/models/detail.py). to_dict drops the key when off.
    detail_outlet: bool = False
    # Train-only soft level targets from a sealed table of graded discs
    # (levelkey/data/grade_level.py), used from this many completed updates on.
    # Fixed-reference LevelKey only. to_dict drops the keys when off.
    grade_level: str = "none"
    grade_cache: str = ""
    grade_cache_sha256: str = ""
    grade_start_step: int = 0
    checkpoint_every: int = 0
    num_classes: int = 20
    image_size: int = 224
    base_channels: int = 32
    max_channels: int = 256
    labelnum: int = 1496
    max_samples: int = 3732
    batch_size: int = 8
    labeled_bs: int = 4
    num_workers: int = 0
    seed: int = 42
    max_steps: int = 30000
    eval_every: int = 1000
    log_every: int = 25
    base_lr: float = 0.0003
    weight_decay: float = 0.0001
    ema_decay: float = 0.99
    warmup_steps: int = 1500
    ramp_steps: int = 3000
    unsupervised_weight: float = 1.0
    confidence: float = 0.80
    background_confidence: float = 0.95
    background_weight: float = 0.25
    noise_std: float = 0.08
    gain_std: float = 0.15
    cutmix_probability: float = 0.5
    grad_clip: float = 12.0
    amp: bool = False
    deterministic: bool = True
    cpu_threads: int = 4
    eval_batch_size: int = 8
    max_seconds: float = 86400.0
    labeled_cases: tuple[str, ...] = ()

    def __post_init__(self):
        self.reference_windows = tuple(self.reference_windows)
        if (not isinstance(self.labeled_cases, (list, tuple))
                or any(not isinstance(case, str) or not case for case in self.labeled_cases)
                or len(set(self.labeled_cases)) != len(self.labeled_cases)):
            raise ValueError("labeled_cases must be a list of unique case identifiers")
        self.labeled_cases = tuple(self.labeled_cases)

    @classmethod
    def from_dict(cls, values):
        """Build from a YAML mapping or a saved config, accepting retired keys at their off values."""
        values = dict(values)
        for key, arm in STOPPED_ARMS.items():
            if key in values:
                raise ValueError(f"{key} belongs to {arm}, removed on 2026-12-25; use the code at commit 5ff4725")
        for key, off in RETIRED_SWITCHES.items():
            if key in values and values.pop(key) != off:
                raise ValueError(f"{key} belongs to an experiment arm removed on 2026-12-02; "
                                 "use the code at commit 0061779")
        for key in RETIRED_PARAMETERS:
            values.pop(key, None)
        return cls(**values)

    def validate(self):
        if self.schema_version != 3 or self.method not in METHODS:
            raise ValueError("Expected schema_version=3 and a supported method")
        if self.slice_context not in ("none", "mean", "adaptive"):
            raise ValueError("slice_context must be none, mean or adaptive")
        if self.reference_condition not in ("none", "position"):
            raise ValueError("reference_condition must be none or position")
        if (len(self.reference_windows) != 2 or
                any(type(w) is not int or w < 1 for w in self.reference_windows)):
            raise ValueError("Reference windows must be two positive integer radii")
        if self.reference_condition != "none":
            if self.method != "mean_teacher" or self.slice_context != "adaptive":
                raise ValueError("Reference conditioning requires adaptive Mean Teacher")
            if not self.reference_teacher or not self.context_geometry_manifest:
                raise ValueError("Reference conditioning requires a frozen teacher and verified geometry")
        elif self.reference_cache or self.reference_teacher:
            raise ValueError("Reference options require an enabled reference condition")
        if self.reference_sources not in ("case", "neighbors", "case_neighbors"):
            raise ValueError("reference_sources must be case, neighbors or case_neighbors")
        if self.reference_sources != "case" and self.reference_condition != "position":
            raise ValueError("Neighbour references require reference_condition=position")
        if self.reference_sampling not in ("random", "fixed"):
            raise ValueError("reference_sampling must be random or fixed")
        if self.reference_sampling == "fixed" and (self.reference_condition != "position"
                                                    or self.reference_sources == "neighbors"):
            raise ValueError("reference_sampling=fixed needs a case reference branch")
        if self.pseudo_ruler not in ("none", "anchor", "volume"):
            raise ValueError("pseudo_ruler must be none, anchor or volume")
        if self.pseudo_ruler != "none":
            if self.method != "mean_teacher":
                raise ValueError("pseudo_ruler rectifies Mean Teacher pseudo labels")
            if not self.pseudo_ruler_teacher or not self.pseudo_ruler_cache:
                raise ValueError("pseudo_ruler requires the frozen A teacher and its probability cache")
        elif self.pseudo_ruler_teacher or self.pseudo_ruler_teacher_sha256 or self.pseudo_ruler_cache:
            raise ValueError("Pseudo-ruler options require pseudo_ruler anchor or volume")
        if self.pseudo_anchor not in ("none", "tissue"):
            raise ValueError("pseudo_anchor must be none or tissue")
        if self.pseudo_anchor != "none" and self.reference_condition != "position":
            raise ValueError("pseudo_anchor reads the frozen A of a reference arm (reference_condition=position)")
        if self.disc_alignment not in ("none", "O", "O-shuffle", "M", "G", "R"):
            raise ValueError("Unknown disc alignment arm")
        if self.disc_alignment != "none":
            if (self.pseudo_anchor != "tissue" or self.reference_sources != "case_neighbors"
                    or self.pseudo_ruler != "none" or not self.labeled_cases):
                raise ValueError("Disc alignment requires whole-case JOINT-pos-TA")
            if not self.disc_targets or len(self.disc_targets_sha256) != 64:
                raise ValueError("Disc alignment requires a pinned train-only target file")
        elif self.disc_targets or self.disc_targets_sha256:
            raise ValueError("Disc targets supplied without an alignment arm")
        if type(self.detail_outlet) is not bool:
            raise ValueError("detail_outlet must be true or false")
        if self.detail_outlet and (self.reference_condition != "position" or self.pseudo_ruler != "none"
                                   or self.disc_alignment != "none"):
            raise ValueError("detail_outlet extends a reference arm without pseudo_ruler or disc_alignment")
        if self.grade_level not in ("none", *GRADE_ARMS):
            raise ValueError("Unknown grade_level arm")
        if type(self.grade_start_step) is not int or not 0 <= self.grade_start_step:
            raise ValueError("grade_start_step must be a nonnegative integer")
        if self.grade_level != "none":
            if (self.reference_sources != "case_neighbors" or self.reference_sampling != "fixed"
                    or self.pseudo_anchor != "tissue" or self.pseudo_ruler != "none" or self.disc_alignment != "none"
                    or self.detail_outlet or not self.labeled_cases):
                raise ValueError("grade_level requires whole-case JOINT-pos-TA with the fixed reference and no other module")
            if not self.grade_cache or len(self.grade_cache_sha256) != 64:
                raise ValueError("grade_level requires a pinned grade cache")
        elif self.grade_cache or self.grade_cache_sha256 or self.grade_start_step:
            raise ValueError("Grade options supplied without a grade_level arm")
        if not math.isfinite(self.pseudo_ruler_sigma) or self.pseudo_ruler_sigma <= 0:
            raise ValueError("pseudo_ruler_sigma must be finite and positive")
        if type(self.checkpoint_every) is not int or self.checkpoint_every < 0:
            raise ValueError("checkpoint_every must be nonnegative")
        for name in ("num_classes", "base_channels", "max_channels", "max_steps", "eval_every",
                     "log_every", "cpu_threads", "eval_batch_size"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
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
            raise ValueError("Invalid channels or worker count")
        if self.amp:
            raise ValueError("The v3 protocol uses float32; amp must be false")
        for name in ("base_lr", "grad_clip", "max_seconds"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be finite and positive")
        for name in ("weight_decay", "unsupervised_weight", "noise_std", "gain_std",
                     "warmup_steps", "ramp_steps"):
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
        values = asdict(self)
        values["reference_windows"] = list(self.reference_windows)
        if self.labeled_cases:
            values["labeled_cases"] = list(self.labeled_cases)
        else:
            values.pop("labeled_cases")
        if self.reference_sampling == "random":
            # Configs written before 2026-12-21 have no such key; keep them byte-identical.
            values.pop("reference_sampling")
        if self.pseudo_anchor == "none":
            # Configs written before F1 have no such key; keep them byte-identical.
            values.pop("pseudo_anchor")
        if self.disc_alignment == "none":
            for key in ("disc_alignment", "disc_targets", "disc_targets_sha256"):
                values.pop(key)
        if not self.detail_outlet:
            values.pop("detail_outlet")
        if self.grade_level == "none":
            for key in ("grade_level", "grade_cache", "grade_cache_sha256", "grade_start_step"):
                values.pop(key)
        return values


def load_config(path):
    values = yaml.safe_load(Path(path).read_text())
    if not isinstance(values, dict):
        raise ValueError("Configuration must be a YAML mapping")
    return ExperimentConfig.from_dict(expand(values)).validate()

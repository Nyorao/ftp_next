"""Frozen A identity and supervision shared by the cache builder, reference arms and B1."""
from pathlib import Path

import torch

from levelkey.utils import file_hash, read_json


SPLIT_FIELDS = ("labeled_files", "unlabeled_files", "validation_cases")


def _run_split(checkpoint, config):
    # A relocated checkpoint can travel with its split, or still point to the original run.
    paths = [Path(checkpoint).parent / "split.json"]
    if config.get("output_dir"):
        paths.append(Path(config["output_dir"]) / "split.json")
    for path in paths:
        if path.is_file():
            return read_json(path)
    return None


def reference_digest(checkpoint, payload):
    """Resolve the actual frozen teacher, including format-3 runs predating the checkpoint field."""
    config = payload["config"]
    recorded = payload.get("reference_teacher_sha256")
    configured = config.get("reference_teacher_sha256")
    if recorded and configured and recorded != configured:
        raise ValueError("Conflicting frozen A hashes in checkpoint")
    if recorded or configured:
        return recorded or configured
    split = _run_split(checkpoint, config) or {}
    return split.get("reference_conditioning", {}).get("teacher_sha256", "")


def check_teacher(cfg, training_split, *, ruler=False):
    teacher = Path(cfg.pseudo_ruler_teacher if ruler else cfg.reference_teacher)
    expected = cfg.pseudo_ruler_teacher_sha256 if ruler else cfg.reference_teacher_sha256
    digest = file_hash(teacher)
    if expected and digest != expected:
        raise ValueError("Pseudo-label ruler teacher changed" if ruler else "Frozen reference teacher changed")
    payload = torch.load(teacher, map_location="cpu", weights_only=True)
    saved = payload["config"]
    if (payload.get("format_version") != 3 or saved.get("method") != "mean_teacher"
            or saved.get("slice_context") != "adaptive" or saved.get("reference_condition", "none") != "none"
            or saved.get("pseudo_ruler", "none") != "none" or saved.get("seed") != cfg.seed
            or saved.get("image_size") != cfg.image_size):
        raise ValueError(f"Reference cache provenance mismatch: expected frozen A of seed {cfg.seed} "
                         f"and resolution {cfg.image_size}")
    if (saved.get("labelnum") != cfg.labelnum or saved.get("max_samples") != cfg.max_samples
            or set(saved.get("labeled_cases", ())) != set(cfg.labeled_cases)):
        raise ValueError("Frozen A and target have different annotation budgets or labeled cases")
    split = _run_split(teacher, saved)
    if split is None:
        raise FileNotFoundError(f"Cannot verify frozen A supervision. Restore split.json beside {teacher}")
    if Path(split["root_path"]).resolve() != Path(training_split["root_path"]).resolve():
        raise ValueError("Frozen A and target have different dataset roots")
    for key in SPLIT_FIELDS:
        if split[key] != training_split[key]:
            raise ValueError(f"{key} differ from the frozen A run")
    return dict(teacher=str(teacher.resolve()), teacher_sha256=digest, teacher_step=payload["step"],
                teacher_seed=saved["seed"], split_checked=True)

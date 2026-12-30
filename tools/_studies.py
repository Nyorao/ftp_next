"""Argument and score-file checks shared by the multi-study diagnostics. No model imports."""
import argparse
import json
from pathlib import Path


def study_argument(value):
    seed, sep, directory = value.partition("=")
    if not sep or not seed.isdigit() or not directory:
        raise argparse.ArgumentTypeError("expected SEED=DIRECTORY")
    return seed, Path(directory).resolve()


def studies_by_seed(parser, arguments):
    studies = dict(arguments)
    if len(studies) != len(arguments) or len(set(studies.values())) != len(studies):
        parser.error("every seed needs its own --study directory")
    return studies


def teacher_scores(study, checkpoint, split="valid"):
    """Keep legacy student scores in the plain directory separate from teacher1."""
    base = study / "evaluation" / f"{checkpoint}_{split}_offset_linear"
    alternate = base.with_name(base.name + "_teacher1")
    return alternate if alternate.is_dir() else base


def check_scores(path, result, seed, checkpoint, split, run):
    """Check the scored arm and fall back to its run metadata for legacy results."""
    if (result["checkpoint_kind"] != checkpoint or result.get("upsample") != "offset_linear"
            or result["network"] != "teacher1" or result.get("split") != split):
        raise ValueError(f"{path}: other checkpoint, split, network or upsampling method")
    cases = sorted(row["case"] for row in result["cases"])
    if not cases or len(set(cases)) != len(cases) or cases != sorted(r["case"] for r in result["per_case"]):
        raise ValueError(f"{path}: empty, duplicate or inconsistent score cases")
    # A refiner has no separate training config. Its receipt points to the base arm.
    if not (run / "config.json").is_file() and result.get("run"):
        run = run.parent / Path(result["run"]).name
    config_path = run / "config.json"
    cfg = json.loads(config_path.read_text()) if config_path.is_file() else {}
    protocol = result.get("comparison_protocol", {})
    recorded = [meta["seed"] for meta in (protocol, cfg) if "seed" in meta]
    if not recorded:
        raise ValueError(f"{path}: cannot verify the seed without the run config or score protocol")
    for actual in recorded:
        if str(actual) != seed:
            raise ValueError(f"{path}: trained with seed {actual}, given as {seed}")
    if "labelnum" in cfg and cfg["labelnum"] != protocol.get("labelnum", cfg["labelnum"]):
        raise ValueError(f"{path}: label budget differs from the run")
    sampling = result.get("reference_sampling")
    if config_path.is_file() and cfg.get("reference_condition") != "none" and cfg.get("reference_sources") != "neighbors":
        rule = cfg.get("reference_sampling", "random")
        if sampling is not None and sampling != rule:
            raise ValueError(f"{path}: reference_sampling differs from the run")
        sampling = rule
    return sampling


def parse_seeded_run(text):
    try:
        key, path = text.split("=", 1)
        arm, seed = key.split(":", 1)
    except ValueError:
        raise argparse.ArgumentTypeError(f"--run must be ARM:SEED=PATH, got {text!r}")
    if not arm or not seed or not path:
        raise argparse.ArgumentTypeError(f"--run must be ARM:SEED=PATH, got {text!r}")
    return arm, seed, Path(path)

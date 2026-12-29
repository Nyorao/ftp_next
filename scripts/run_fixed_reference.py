"""Add K0 to a historical random-reference study. New LevelKey studies already use fixed references.

    python scripts/run_fixed_reference.py --study outputs/<study> --budget 10

Copies <study>/pct<budget>/configs/JOINT-pos-TA.json (same seed, split, frozen A,
cache, steps and schedule) and only sets reference_sampling=fixed: every
training sample reads the slice that inference uses (max frozen-A canal area,
select_reference), also when that slice is the target itself. Validation
already used that slice. The run goes to pct<budget>/JOINT-pos-TA-K0 next to
JOINT-pos-TA, so scripts/score.py pairs them:

    python scripts/score.py --output-dir <study> --runs pct10/JOINT-pos-TA pct10/JOINT-pos-TA-K0

K0 minus JOINT-pos-TA measures the change of reference selection alone.
The training log's reference_self_pairs counts samples whose
reference is the target. Rerun the same command to resume from last.pt or to
print the comparison of a finished run. Log: pct<budget>/logs/JOINT-pos-TA-K0.log.
"""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from levelkey.config import load_config  # noqa: E402
from levelkey.utils import file_hash, write_json  # noqa: E402
from scripts.run_pseudo_anchor import read, summary, train  # noqa: E402

NAME = "JOINT-pos-TA-K0"


def prepare(args):
    directory = args.study.resolve() / f"pct{args.budget}"
    base = load_config(directory / "configs" / "JOINT-pos-TA.json")
    if base.reference_sampling == "fixed":
        raise ValueError("JOINT-pos-TA already uses fixed references. K0 is only for a random main arm.")
    if (base.reference_sampling != "random" or base.reference_sources != "case_neighbors"
            or base.pseudo_anchor != "tissue" or base.pseudo_ruler != "none" or base.disc_alignment != "none"):
        raise ValueError("The base protocol is not the LevelKey main arm JOINT-pos-TA")
    receipt = read(Path(base.reference_cache) / "receipt.json")
    if receipt["teacher_sha256"] != file_hash(base.reference_teacher):
        raise ValueError(f"{base.reference_cache} was not built from {base.reference_teacher}")
    cfg = replace(base, output_dir=str(directory / NAME), reference_sampling="fixed").validate()
    config = directory / "configs" / f"{NAME}.json"
    if config.exists() and read(config) != cfg.to_dict():
        raise ValueError(f"Existing protocol differs at {config}")
    write_json(config, cfg.to_dict())
    return directory, base, cfg, config


def self_reference_fraction(run):
    """Share of training samples whose case reference is the target slice."""
    pairs = samples = 0
    for line in (Path(run) / "metrics.jsonl").read_text().splitlines():
        row = json.loads(line)
        if row.get("kind") == "train" and "reference_self_pairs" in row:
            pairs += row["reference_self_pairs"]
            samples += len(row["reference_indices"])
    return pairs / samples if samples else None


def compare(directory, base, cfg):
    rows = dict(random=summary(base), fixed=summary(cfg))
    rows["last_difference_pp"] = 100 * (rows["fixed"]["last_dice"] - rows["random"]["last_dice"])
    rows["self_reference_fraction"] = dict(random=self_reference_fraction(base.output_dir),
                                           fixed=self_reference_fraction(cfg.output_dir))
    rows["note"] = ("valid, teacher1, single seed, training-log Dice; judge with scripts/score.py on last.pt. "
                    "self_reference_fraction counts logged steps only (every log_every steps)")
    write_json(Path(cfg.output_dir) / "comparison.json", rows)
    print(json.dumps(rows, indent=2), flush=True)
    print("Full metrics and the paired CI:\n"
          f"  python scripts/score.py --output-dir {directory.parent} --runs "
          f"{directory.name}/{Path(base.output_dir).name} {directory.name}/{NAME}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--study", type=Path, required=True, help="long-study directory with a finished JOINT-pos-TA")
    parser.add_argument("--budget", type=int, choices=(10, 20), required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--prepare-only", action="store_true", help="write the config and stop")
    args = parser.parse_args()
    directory, base, cfg, config = prepare(args)
    print(f"Config {config}", flush=True)
    if args.prepare_only:
        return
    train(directory, cfg, config, args.device)
    compare(directory, base, cfg)


if __name__ == "__main__":
    main()
